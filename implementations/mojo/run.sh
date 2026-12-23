#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SCRIPT="$ROOT/implementations/mojo/pipeline.mojo"

if [ -n "${MOJO_BIN:-}" ] && [ -x "$MOJO_BIN" ]; then
  MOJO="$MOJO_BIN"
elif command -v mojo >/dev/null 2>&1; then
  MOJO="$(command -v mojo)"
elif [ -x "$HOME/mojo-venv/bin/mojo" ]; then
  MOJO="$HOME/mojo-venv/bin/mojo"
elif [ -x "$HOME/.modular/pkg/packages.modular.com_mojo/bin/mojo" ]; then
  MOJO="$HOME/.modular/pkg/packages.modular.com_mojo/bin/mojo"
else
  echo "mojo compiler not found; install mojo (pip install mojo) or set MOJO_BIN" >&2
  exit 3
fi

# Mojo Python interop loads the system CPython and needs pyarrow (Parquet
# decoding) and numpy (zero-copy NumPy buffer views) on PYTHONPATH.
py_has_pyarrow() {
  local py="$1"
  [ -x "$py" ] || return 1
  "$py" -c "import pyarrow, numpy" >/dev/null 2>&1
}

if [ -n "${MOJO_PYTHONPATH:-}" ]; then
  export PYTHONPATH="${MOJO_PYTHONPATH}${PYTHONPATH:+:$PYTHONPATH}"
fi

if ! py_has_pyarrow "$(command -v python3 || true)"; then
  for py in "${MOJO%/bin/mojo}/bin/python3" \
            "${VIRTUAL_ENV:-/nonexistent}/bin/python3" \
            "$ROOT/.venv/bin/python" \
            "$(command -v python3 || true)"; do
    if site="$("$py" -c "import pyarrow, os; print(os.path.dirname(os.path.dirname(pyarrow.__file__)))" 2>/dev/null)"; then
      export PYTHONPATH="${site}${PYTHONPATH:+:$PYTHONPATH}"
      break
    fi
  done
fi

if [ "$(uname -s)" = "Darwin" ]; then
  BIN="$ROOT/implementations/mojo/.build/pipeline"
  mkdir -p "$(dirname "$BIN")"
  if [ ! -x "$BIN" ] || [ "$SCRIPT" -nt "$BIN" ]; then
    "$MOJO" build "$SCRIPT" -o "$BIN" -debug-level=line-tables
  fi
  exec "$BIN" "$@"
fi
exec "$MOJO" run "$SCRIPT" "$@"
