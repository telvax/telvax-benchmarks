#!/usr/bin/env python3
"""Compare aggregated benchmark results against the Python reference."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
rows = json.loads((ROOT / "results" / "aggregated" / "summary.json").read_text())
for scale in sorted({r["scale"] for r in rows}):
    ref = next((r for r in rows if r["language"] == "python" and r["scale"] == scale), None)
    if ref is None:
        continue
    print(f"=== {scale} (Python total {ref['total_s']['median']:.4f} s, RSS {ref['peak_rss_mb']['median']:.1f} MB) ===")
    for r in sorted((x for x in rows if x["scale"] == scale), key=lambda x: x["language"]):
        dt = (r["auc"]["median"] - ref["auc"]["median"])
        df1 = (r["f1"]["median"] - ref["f1"]["median"])
        dl = (r["log_loss"]["median"] - ref["log_loss"]["median"])
        speed = ref["total_s"]["median"] / r["total_s"]["median"] if r["total_s"]["median"] else 0
        print(f"  {r['language']:<8} total={r['total_s']['median']:8.3f}s ({speed:6.2f}x) rss={r['peak_rss_mb']['median']:7.1f}MB dAUC={dt:+.6f} dF1={df1:+.6f} dLL={dl:+.6f}")
