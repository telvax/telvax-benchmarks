# Telvax ML Benchmark — Fraud Detection Pipeline

Deterministic benchmark for data engineering + ML: ingestion, cleaning, feature
engineering, logistic regression with SGD, batch inference and evaluation over
100k / 1M / 10M synthetic transactions.

## Status

Phase 1: dataset generator and benchmark protocol. Implementations and result
charts will be added only after real executions.

## Protocol

- Seed: `20261222`. Two warm-up runs, seven measured runs, median result plus
  min/max, and one clean-process run for startup.
- Same rows, features, train/test split, hyperparameters and tolerance across
  languages. Compile time is reported separately from execution time.
- Two modalities: idiomatic (best libraries) and core (equivalent algorithms
  implemented directly).

## Environment

Results must be tagged with CPU, RAM, OS, thread count, language version and
library versions. ARM64 (Mac Studio M4) results are never mixed with x86-64.

## Generate data

```sh
scripts/generate-data.sh small    # 100k rows
scripts/generate-data.sh medium   # 1M rows
scripts/generate-data.sh large    # 10M rows
```

Each Parquet file has a `.manifest.json` with row count, fraud rate, null
counts, injected duplicates and SHA-256.

## Docker / bare x86-64 GPU machine

The `Dockerfile` builds a self-contained image with CUDA 13, Python (Polars,
NumPy, scikit-learn, PyTorch cu130), Rust nightly + the pinned Telvax CLI,
and optionally Julia and Mojo.

### Bare machine prerequisites (Ubuntu 24.04)

Install the NVIDIA driver recommended for the RTX 5090 (CUDA 13 needs driver
>= 580), then Docker and the NVIDIA Container Toolkit:

```sh
sudo apt-get update && sudo apt-get install -y docker.io
curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.repo \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

### Build and run

```sh
git clone https://github.com/telvax/telvax-benchmarks.git
cd telvax-benchmarks
./scripts/docker-build.sh
./scripts/docker-run.sh scripts/check-env.sh
./scripts/docker-run.sh scripts/generate-data.sh large
./scripts/docker-run.sh scripts/run-all.sh
```

If the host driver is older than CUDA 13:

```sh
CUDA_IMAGE=nvidia/cuda:12.8.0-devel-ubuntu24.04 ./scripts/docker-build.sh
```

To include Mojo (Modular installer may require a token):

```sh
INSTALL_MOJO=1 ./scripts/docker-build.sh
```

The Telvax commit and Python/Julia versions are pinned in the Dockerfile for
reproducibility. Results are written to the mounted `results/` directory.
