#!/usr/bin/env bash
# Run the official benchmark protocol on ARM64 without touching x86-64 results.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SCALES="${*:-small}"

export PATH="$HOME/.cargo/bin:$HOME/.local/node22/bin:$HOME/.local/julia/bin:$HOME/mojo-venv/bin:$PATH"
export EPOCHS="${EPOCHS:-20}"
export RAW_DIR="$ROOT/results/raw-arm64"
export SUMMARY_FILE="$ROOT/results/aggregated/summary-arm64.json"

missing=()
command -v cargo >/dev/null 2>&1 || missing+=("rust")
command -v rustc >/dev/null 2>&1 || missing+=("rust")
command -v julia >/dev/null 2>&1 || missing+=("julia")
command -v mojo >/dev/null 2>&1 || missing+=("mojo")
command -v python3 >/dev/null 2>&1 || missing+=("python3")
if [ "${#missing[@]}" -gt 0 ]; then
  echo "No-op: required toolchains missing on this runner: ${missing[*]}"
  exit 0
fi

if [ -z "${TELVAX_BIN:-}" ]; then
  if [ -n "${CARGO_TARGET_DIR:-}" ] && [ -x "${CARGO_TARGET_DIR}/debug/telvax" ]; then
    export TELVAX_BIN="${CARGO_TARGET_DIR}/debug/telvax"
  elif [ -x "$HOME/telvax-bench-cache/cargo-target/debug/telvax" ]; then
    export TELVAX_BIN="$HOME/telvax-bench-cache/cargo-target/debug/telvax"
  else
    echo "telvax binary not found; set TELVAX_BIN or CARGO_TARGET_DIR" >&2
    exit 3
  fi
fi

mkdir -p "$RAW_DIR" "$ROOT/results/aggregated"
rm -f "$RAW_DIR"/*.json

echo "=== ARM64 benchmark: scales=[$SCALES] telvax=$TELVAX_BIN ==="
echo "toolchains: rustc $(rustc --version), julia $(julia --version), mojo $(mojo --version)"
"$TELVAX_BIN" --version

"$ROOT/scripts/run-all.sh" $SCALES

TELVAX_COMMIT="${TELVAX_COMMIT:-}" \
ROOT="$ROOT" \
SCALES="$SCALES" \
python3 - <<'PY'
import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

root = Path(os.environ["ROOT"])
scales = os.environ["SCALES"]
commit = os.environ.get("TELVAX_COMMIT", "")
if not commit:
    src = Path.home() / "telvax-bench-cache" / "telvax-src-pinned"
    if src.is_dir():
        try:
            commit = subprocess.check_output(["git", "-C", str(src), "rev-parse", "HEAD"], text=True).strip()
        except subprocess.CalledProcessError:
            pass
meta = {
    "arch": platform.machine(),
    "date": datetime.now(timezone.utc).isoformat(),
    "telvax_commit": commit,
    "scale": scales,
    "protocol": "2 warm-up + 7 measured runs, median of 7, all 5 languages",
    "os": platform.platform(),
    "runner": "self-hosted,linux,arm64,telvax-bench",
    "summary": "results/aggregated/summary-arm64.json",
    "raw": "results/raw-arm64/",
}
out = root / "results" / "aggregated" / "arm64-meta.json"
out.write_text(json.dumps(meta, indent=2) + "\n")
print(f"wrote {out}")
PY

"$ROOT/scripts/check-parity.py" --summary "$SUMMARY_FILE"
