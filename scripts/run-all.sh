#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SCALES="${*:-small medium large}"
WARMUP=2
MEASURED=7
RAW_DIR="${RAW_DIR:-$ROOT/results/raw}"
mkdir -p "$RAW_DIR" "$ROOT/results/aggregated"
for scale in $SCALES; do
  parquet="$ROOT/datasets/fixtures/transactions-$scale.parquet"
  if [ ! -f "$parquet" ]; then
    echo "missing $parquet; run scripts/generate-data.sh $scale" >&2
    continue
  fi
  for lang in python telvax rust julia mojo; do
    case "$lang" in
      python) ;;
      telvax) ;;
      rust) ;;
      mojo) ;;
      julia) ;;
      *) echo "SKIP $lang/$scale: implementation not yet added"; continue ;;
    esac
    for i in $(seq 1 "$WARMUP"); do
      "$ROOT/scripts/run-one.sh" "$lang" "$scale" >/dev/null
      cp "$RAW_DIR/$lang-$scale.json" "$RAW_DIR/$lang-$scale-warmup$i.json"
    done
    for i in $(seq 1 "$MEASURED"); do
      "$ROOT/scripts/run-one.sh" "$lang" "$scale" >/dev/null
      cp "$RAW_DIR/$lang-$scale.json" "$RAW_DIR/$lang-$scale-run$i.json"
    done
  done
done
"$ROOT/scripts/collect-metrics.sh"
