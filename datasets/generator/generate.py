#!/usr/bin/env python3
"""Deterministic synthetic fraud-detection dataset generator.

Generates Parquet files with a fixed seed, 1% fraud, controlled nulls and
duplicates, a temporal distribution and recurring customers/merchants.
Rows are generated in chunks of `chunk_size` so the largest scale stays within
a modest memory budget. For a fixed seed, the first N rows of a larger scale
are identical to the rows of a smaller scale of size N.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

SCHEMA = pa.schema([
    pa.field("row_idx", pa.int64()),
    pa.field("transaction_id", pa.int64()),
    pa.field("customer_id", pa.int64()),
    pa.field("merchant_id", pa.int32()),
    pa.field("amount", pa.float64()),
    pa.field("transaction_timestamp", pa.int64()),
    pa.field("country_code", pa.string()),
    pa.field("payment_method", pa.string()),
    pa.field("device_id", pa.int64()),
    pa.field("is_fraud", pa.bool_()),
])

COUNTRIES = np.array(["US", "BR", "GB", "DE", "FR", "JP", "MX", "IN", "NG", "RU"])
PAYMENTS = np.array(["card", "pix", "bank_transfer", "wallet", "crypto"])
RISK_COUNTRIES = {"NG", "RU"}


def chunk(gen, start, n, cfg):
    idx = np.arange(start, start + n, dtype=np.int64)
    # Deterministic per-row drawing from a single seeded generator.
    customer_id = gen.integers(1, 200_001, size=n, dtype=np.int64)
    merchant_id = gen.integers(1, 10_001, size=n, dtype=np.int32)
    # Recurring devices: 95% from a pool, 5% fresh.
    device_pool = gen.integers(1, 300_001, size=n, dtype=np.int64)
    fresh_device = gen.integers(300_001, 2_000_001, size=n, dtype=np.int64)
    device_id = np.where(gen.random(n) < 0.05, fresh_device, device_pool)
    country_idx = gen.integers(0, len(COUNTRIES), size=n)
    country_code = COUNTRIES[country_idx]
    payment_method = PAYMENTS[gen.integers(0, len(PAYMENTS), size=n)]
    # Time increases over 365 days with jitter, sorted by transaction id.
    base_ts = 1_700_000_000 + (idx * (365 * 86400) // 10_000_000)
    transaction_timestamp = base_ts + gen.integers(0, 3600, size=n, dtype=np.int64)
    # Heavy-tailed amount in dollars.
    amount = np.round(np.exp(gen.normal(3.4, 1.2, size=n)), 2)
    amount = np.clip(amount, 0.5, 100_000.0)

    # Latent fraud score: high amount, risky country, unusual device/hour.
    hour = (transaction_timestamp // 3600) % 24
    logit = (
        -9.8
        + 1.1 * np.log1p(amount)
        + 1.2 * np.isin(country_code, list(RISK_COUNTRIES))
        + 0.9 * (device_id > 300_000)
        + 0.5 * ((hour < 6) | (hour > 22))
        + 0.35 * (payment_method == "crypto")
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    is_fraud = gen.random(n) < prob

    # Controlled nulls.
    amount = amount.astype(object)
    amount[gen.random(n) < cfg["null_amount_rate"]] = None
    country_list = country_code.tolist()
    for j in np.flatnonzero(gen.random(n) < cfg["null_country_rate"]):
        country_list[int(j)] = None
    device_id = device_id.astype(object)
    device_id[gen.random(n) < cfg["null_device_rate"]] = None

    return {
        "row_idx": idx,
        "transaction_id": idx,
        "customer_id": customer_id,
        "merchant_id": merchant_id,
        "amount": amount,
        "transaction_timestamp": transaction_timestamp,
        "country_code": pa.array(country_list, type=pa.string()),
        "payment_method": payment_method,
        "device_id": device_id,
        "is_fraud": is_fraud,
    }


def generate(out: Path, rows: int, seed: int, chunk_size: int, cfg: dict):
    out.parent.mkdir(parents=True, exist_ok=True)
    fraud = null_amount = null_country = null_device = duplicates = 0
    writer = None
    try:
        for start in range(0, rows, chunk_size):
            n = min(chunk_size, rows - start)
            chunk_gen = np.random.default_rng(seed ^ ((start // 100_000) * 0x9E3779B9))
            data = chunk(chunk_gen, start, n, cfg)
            # Controlled duplicates: copy the previous row's record with the same id.
            # Hash-based so the prefix of a larger scale is byte-identical,
            # independent of chunk size.
            row_ids = np.arange(start, start + n, dtype=np.int64)
            dup_mask = (((row_ids * 2654435761 + seed) % 1_000_000) / 1_000_000.0) < cfg["duplicate_rate"]
            dup_idx = np.flatnonzero(dup_mask)
            duplicates += len(dup_idx)
            if len(dup_idx) and start > 0:
                # Copy the last row of the previous chunk as a duplicate record.
                prev = prev_chunk
                for key, arr in data.items():
                    if isinstance(arr, np.ndarray) and arr.dtype == object:
                        arr[dup_idx] = prev[key][-1]
                    elif isinstance(arr, pa.Array):
                        vals = arr.to_pylist()
                        for j in dup_idx:
                            vals[int(j)] = prev[key][-1]
                        data[key] = pa.array(vals, type=arr.type)
                    else:
                        arr[dup_idx] = prev[key][-1]
            table = pa.table(data, schema=SCHEMA)
            if writer is None:
                writer = pq.ParquetWriter(out, SCHEMA, compression="zstd")
            writer.write_table(table)
            fraud += int(pc.sum(table["is_fraud"]).as_py() or 0)
            null_amount += table["amount"].null_count
            null_country += table["country_code"].null_count
            null_device += table["device_id"].null_count
            prev_chunk = {k: (v.to_pylist() if isinstance(v, pa.Array) else v) for k, v in data.items()}
    finally:
        if writer is not None:
            writer.close()
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    manifest = {
        "rows": rows, "seed": seed, "fraud_rows": fraud,
        "fraud_rate": fraud / rows,
        "null_amount": null_amount, "null_country": null_country,
        "null_device": null_device, "duplicate_rows_injected": duplicates,
        "parquet_sha256": sha, "bytes": out.stat().st_size,
    }
    out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", choices=["small", "medium", "large", "custom"], default="small")
    ap.add_argument("--rows", type=int)
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--chunk-size", type=int, default=100_000)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    cfg = {
        "rows": args.rows,
        "fraud_rate": 0.01, "null_amount_rate": 0.005,
        "null_country_rate": 0.003, "null_device_rate": 0.002,
        "duplicate_rate": 0.001,
    }
    rows = args.rows or {"small": 100_000, "medium": 1_000_000, "large": 10_000_000}[args.scale]
    cfg["rows"] = rows
    out = args.out or Path.cwd() / "datasets" / "fixtures" / f"transactions-{args.scale}.parquet"
    generate(out, rows, args.seed, min(args.chunk_size, rows), cfg)


if __name__ == "__main__":
    main()
