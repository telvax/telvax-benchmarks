#!/usr/bin/env python3
"""Compare aggregated benchmark results against the Python reference."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--summary",
    default=str(ROOT / "results" / "aggregated" / "summary.json"),
    help="path to an aggregated results JSON (default: x86-64 summary.json)",
)
parser.add_argument(
    "--tolerance",
    type=float,
    default=1e-6,
    help="maximum allowed absolute delta on AUC, F1 and log loss",
)
parser.add_argument(
    "--report-only",
    action="store_true",
    help="print the comparison without failing on a parity mismatch",
)
args = parser.parse_args()

summary = Path(args.summary)
if not summary.is_absolute():
    summary = ROOT / summary
rows = json.loads(summary.read_text())
failures = []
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
        if r["language"] == "python":
            continue
        for key in ("features", "predictions"):
            got = r.get("checksums", {}).get(key)
            want = ref.get("checksums", {}).get(key)
            if got and want and got != want:
                failures.append(f"{r['language']}/{scale}: {key} checksum mismatch ({got} != {want})")
        for label, delta in (("auc", dt), ("f1", df1), ("log_loss", dl)):
            if abs(delta) > args.tolerance:
                failures.append(f"{r['language']}/{scale}: {label} delta {delta:+.9f} exceeds tolerance {args.tolerance}")

if failures:
    print("PARITY FAILED:")
    for f in failures:
        print(f"  {f}")
    if not args.report_only:
        sys.exit(1)
else:
    print(f"PARITY OK: {summary} matches Python reference within {args.tolerance}")
