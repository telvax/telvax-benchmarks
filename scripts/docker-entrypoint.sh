#!/usr/bin/env bash
set -euo pipefail
export PATH="/opt/venv/bin:/opt/telvax/bin:/root/.cargo/bin:/opt/julia/bin:$PATH"
if [ "${CHECK_ENV:-0}" = "1" ]; then
  /workspace/benchmark/scripts/check-env.sh
fi
if [ "$#" -eq 0 ]; then set -- bash; fi
exec "$@"
