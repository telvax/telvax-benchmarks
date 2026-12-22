#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
if [ -n "${JULIA:-}" ]; then
  JULIA_BIN="$JULIA"
elif command -v julia >/dev/null 2>&1; then
  JULIA_BIN="$(command -v julia)"
elif [ -x "$HOME/.local/julia/bin/julia" ]; then
  JULIA_BIN="$HOME/.local/julia/bin/julia"
elif [ -x /opt/julia/bin/julia ]; then
  JULIA_BIN=/opt/julia/bin/julia
else
  echo "julia not found; set JULIA or install Julia 1.11.5" >&2
  exit 3
fi
export JULIA_NUM_THREADS=1
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
exec "$JULIA_BIN" --project="$ROOT/implementations/julia" "$ROOT/implementations/julia/pipeline.jl" "$@"
