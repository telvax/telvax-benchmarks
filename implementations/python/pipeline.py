#!/usr/bin/env python3
"""Core Python/Polars reference for the fraud detection pipeline."""
import argparse
import hashlib
import json
import math
import resource
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import f1_score, log_loss, roc_auc_score

RISK = ("NG", "RU")
FEATURES = [
    "log_amount", "hour", "is_risk_country", "is_crypto", "is_new_device",
    "customer_count", "customer_amount_mean", "merchant_count", "amount_z",
]


def sha_matrix(arr: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(np.round(arr, 9).astype(np.float64).tobytes())
    return h.hexdigest()


def sigmoid(z: np.ndarray) -> np.ndarray:
    return np.where(z >= 0, 1.0 / (1.0 + np.exp(-np.abs(z))), np.exp(z) / (1.0 + np.exp(z)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--l2", type=float, default=0.0001)
    args = ap.parse_args()

    t0 = time.perf_counter()
    raw = pl.read_parquet(args.parquet)
    t_ingest = time.perf_counter() - t0
    rows_read = raw.height

    t = time.perf_counter()
    clean = (
        raw.filter(
            pl.col("amount").is_not_null()
            & (pl.col("amount") > 0)
            & pl.col("country_code").is_not_null()
        )
        .unique(subset=["transaction_id"], keep="first", maintain_order=True)
    )
    t_clean = time.perf_counter() - t

    t = time.perf_counter()
    clean = clean.with_columns([
        pl.col("amount").log1p().alias("log_amount"),
        ((pl.col("transaction_timestamp") // 3600) % 24).cast(pl.Float64).alias("hour"),
        pl.col("country_code").is_in(list(RISK)).cast(pl.Float64).alias("is_risk_country"),
        (pl.col("payment_method") == "crypto").cast(pl.Float64).alias("is_crypto"),
        (pl.col("device_id").is_not_null() & (pl.col("device_id") > 300000)).cast(pl.Float64).alias("is_new_device"),
    ])
    cust = clean.group_by("customer_id").agg([
        pl.len().cast(pl.Float64).alias("customer_count"),
        pl.col("amount").mean().alias("customer_amount_mean"),
    ])
    merch = clean.group_by("merchant_id").agg(pl.len().cast(pl.Float64).alias("merchant_count"))
    clean = clean.join(cust, on="customer_id").join(merch, on="merchant_id")
    mean_a = clean["amount"].mean()
    std_a = clean["amount"].std(ddof=0)
    clean = clean.with_columns(((pl.col("amount") - mean_a) / std_a).alias("amount_z"))
    X_all = clean.select(FEATURES).to_numpy().astype(np.float64)
    y_all = clean["is_fraud"].to_numpy().astype(np.float64)
    t_feat = time.perf_counter() - t
    rows_clean = clean.height

    t = time.perf_counter()
    n_train = int(rows_clean * 0.8)
    X_tr, y_tr = X_all[:n_train], y_all[:n_train]
    X_te, y_te = X_all[n_train:], y_all[n_train:]
    mu = X_tr.mean(axis=0)
    sd = X_tr.std(axis=0)
    sd = np.where(sd == 0, 1.0, sd)
    X_tr = (X_tr - mu) / sd
    X_te = (X_te - mu) / sd
    t_split = time.perf_counter() - t

    d = X_tr.shape[1]
    w = np.zeros(d, dtype=np.float64)
    b = 0.0
    t = time.perf_counter()
    for _ in range(args.epochs):
        for s in range(0, n_train, args.batch_size):
            xb = X_tr[s:s + args.batch_size]
            yb = y_tr[s:s + args.batch_size]
            p = sigmoid(xb @ w + b)
            err = p - yb
            n = xb.shape[0]
            w -= args.lr * (xb.T @ err / n + args.l2 * w)
            b -= args.lr * err.mean()
    t_train = time.perf_counter() - t

    t = time.perf_counter()
    prob = sigmoid(X_te @ w + b)
    pred = (prob >= 0.5).astype(np.int64)
    t_infer = time.perf_counter() - t

    t = time.perf_counter()
    auc = roc_auc_score(y_te, prob)
    f1 = f1_score(y_te, pred)
    ll = log_loss(y_te, np.clip(prob, 1e-15, 1 - 1e-15))
    t_eval = time.perf_counter() - t

    total = time.perf_counter() - t0
    scale = 1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / scale
    out = {
        "language": "python",
        "mode": "core",
        "scales": {"rows_read": rows_read, "rows_clean": rows_clean, "rows_train": n_train, "rows_test": X_te.shape[0]},
        "times_s": {
            "ingestion": t_ingest, "cleaning": t_clean, "features": t_feat,
            "split_scale": t_split, "training": t_train, "inference": t_infer,
            "evaluation": t_eval, "total": total,
        },
        "inference_throughput_tps": X_te.shape[0] / max(t_infer, 1e-9),
        "peak_rss_mb": peak_mb,
        "quality": {"auc": auc, "f1": f1, "log_loss": ll},
        "checksums": {"features": sha_matrix(X_all), "predictions": sha_matrix(prob)},
        "versions": {"python": "3.12.3", "numpy": np.__version__, "polars": pl.__version__},
    }
    text = json.dumps(out, indent=2) + "\n"
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)


if __name__ == "__main__":
    main()
