#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LANGUAGE="${1:?usage: run-one.sh <language> <scale>}"
SCALE="${2:?usage: run-one.sh <language> <scale>}"
PARQUET="$ROOT/datasets/fixtures/transactions-$SCALE.parquet"
OUT="$ROOT/results/raw/$LANGUAGE-$SCALE.json"
case "$LANGUAGE" in
  python)
    /usr/bin/time -f 'wall=%e maxrss_kb=%M' "$ROOT/.venv/bin/python" \
      "$ROOT/implementations/python/pipeline.py" --parquet "$PARQUET" --out "$OUT"
    ;;
  *) echo "unsupported language: $LANGUAGE" >&2; exit 2 ;;
esac
