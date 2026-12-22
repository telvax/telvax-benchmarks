#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SCALE="${1:-small}"
"$ROOT/.venv/bin/python" "$ROOT/datasets/generator/generate.py" --scale "$SCALE" --out "$ROOT/datasets/fixtures/transactions-$SCALE.parquet"
