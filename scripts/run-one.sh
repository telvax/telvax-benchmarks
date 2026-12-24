#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LANGUAGE="${1:?usage: run-one.sh <language> <scale>}"
SCALE="${2:?usage: run-one.sh <language> <scale>}"
PARQUET="$ROOT/datasets/fixtures/transactions-$SCALE.parquet"
OUT_DIR="${RAW_DIR:-$ROOT/results/raw}"
OUT="$OUT_DIR/$LANGUAGE-$SCALE.json"
mkdir -p "$OUT_DIR"
if [ ! -f "$PARQUET" ]; then
  echo "missing $PARQUET; run scripts/generate-data.sh $SCALE" >&2
  exit 2
fi
PY="$ROOT/.venv/bin/python"
[ -x "$PY" ] || PY="$(command -v python3)"
MEASURE="$ROOT/scripts/measure.py"
case "$LANGUAGE" in
  python)
    "$PY" "$ROOT/implementations/python/pipeline.py" --parquet "$PARQUET" --out "$OUT"
    ;;
  telvax)
    if [ -n "${TELVAX_BIN:-}" ]; then
      TVX="$TELVAX_BIN"
    elif command -v telvax >/dev/null 2>&1; then
      TVX="$(command -v telvax)"
    elif [ -x "$HOME/telvax-src/target/debug/telvax" ]; then
      TVX="$HOME/telvax-src/target/debug/telvax"
    else
      echo "telvax binary not found; set TELVAX_BIN" >&2
      exit 3
    fi
    "$PY" "$MEASURE" "$OUT" -- "$TVX" run "$ROOT/implementations/telvax/pipeline.tvx" main "$PARQUET" "${EPOCHS:-20}" "$OUT"
    ;;
  rust|julia|mojo)
    "$PY" "$MEASURE" "$OUT" -- "$ROOT/implementations/$LANGUAGE/run.sh" --parquet "$PARQUET" --out "$OUT"
    ;;
  *) echo "unsupported language: $LANGUAGE" >&2; exit 2 ;;
esac
