#!/usr/bin/env bash
set -euo pipefail
echo "=== Host / CUDA ==="
uname -a
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true
echo "=== Telvax ==="
telvax --version
echo "=== Python / libs ==="
python - <<'PY'
import sys, numpy, pyarrow, polars, sklearn
print("python", sys.version.split()[0], "numpy", numpy.__version__,
      "pyarrow", pyarrow.__version__, "polars", polars.__version__,
      "sklearn", sklearn.__version__)
try:
    import torch
    print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
          torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
except ImportError:
    print("torch MISSING")
PY
echo "=== Julia / Mojo ==="
command -v julia && julia --version || echo "julia not installed"
command -v mojo && mojo --version || echo "mojo not installed"
