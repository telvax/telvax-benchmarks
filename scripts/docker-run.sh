#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
docker run --rm -it --gpus all \
  --shm-size=8g \
  -v "$ROOT/datasets/fixtures:/workspace/benchmark/datasets/fixtures" \
  -v "$ROOT/results:/workspace/benchmark/results" \
  -e CHECK_ENV=1 \
  telvax-benchmark:latest "$@"
