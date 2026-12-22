#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
docker build \
  --build-arg CUDA_IMAGE="${CUDA_IMAGE:-nvidia/cuda:13.0.0-devel-ubuntu24.04}" \
  --build-arg INSTALL_JULIA="${INSTALL_JULIA:-1}" \
  --build-arg INSTALL_MOJO="${INSTALL_MOJO:-0}" \
  -t telvax-benchmark:latest "$ROOT"
