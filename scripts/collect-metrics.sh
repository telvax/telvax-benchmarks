#!/usr/bin/env python3
"""Aggregate per-run benchmark JSON files into median/min/max summary."""
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "raw"
OUT = ROOT / "results" / "aggregated"
OUT.mkdir(parents=True, exist_ok=True)

METRICS = [
    ("times_s.total", "total_s"),
    ("times_s.ingestion", "ingestion_s"),
    ("times_s.cleaning", "cleaning_s"),
    ("times_s.features", "features_s"),
    ("times_s.training", "training_s"),
    ("times_s.inference", "inference_s"),
    ("inference_throughput_tps", "throughput_tps"),
    ("peak_rss_mb", "peak_rss_mb"),
    ("quality.auc", "auc"),
    ("quality.f1", "f1"),
    ("quality.log_loss", "log_loss"),
]


def get(d, path):
    for k in path.split("."):
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


groups = defaultdict(list)
for p in sorted(RAW.glob("*-run*.json")):
    parts = p.stem.split("-")
    # names are <lang>-<scale>-run<N>.json
    lang, scale = parts[0], parts[1]
    groups[(lang, scale)].append(json.loads(p.read_text()))

rows = []
for (lang, scale), runs in sorted(groups.items()):
    rec = {"language": lang, "scale": scale, "runs": len(runs)}
    for path, label in METRICS:
        vals = [v for r in runs if (v := get(r, path)) is not None]
        if not vals:
            continue
        rec[label] = {
            "median": statistics.median(vals),
            "min": min(vals),
            "max": max(vals),
        }
    rec["checksums"] = runs[0].get("checksums", {})
    rows.append(rec)

(OUT / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
with (OUT / "summary.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["language", "scale", "runs"] + [l for _, l in METRICS])
    for r in rows:
        writer.writerow([r["language"], r["scale"], r["runs"]] + [r.get(l, {}).get("median", "") for _, l in METRICS])
print(f"aggregated {len(rows)} groups into {OUT/'summary.json'} and {OUT/'summary.csv'}")
