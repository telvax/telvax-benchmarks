#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
TARGET_DIR="${CARGO_TARGET_DIR:-$DIR/target}"
BIN="$TARGET_DIR/release/telvax-bench-rust"
if [ ! -x "$BIN" ]; then
  export PATH="${HOME:-/root}/.cargo/bin:$PATH"
  export CARGO_INCREMENTAL=0
  export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-4}"
  (cd "$DIR" && cargo build --release --offline) \
    || (cd "$DIR" && cargo build --release)
fi
exec "$BIN" "$@"
