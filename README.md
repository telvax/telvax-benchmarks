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

## Automatic runs

A GitHub Actions self-hosted ARM64 runner (`telvax-bench-arm64`, labels
`self-hosted,linux,arm64,telvax-bench`) runs on the Ubuntu ARM64 server as a
systemd service (`.github/workflows/benchmark.yml`). It executes the official
protocol — 2 warm-up + 7 measured runs, median of 7, all five languages — on
`release: published`, weekly on Monday 06:17 UTC, and via `workflow_dispatch`.
The workflow checks out the `TELVAX_TAG` pinned in `Dockerfile`, reuses the
server's cargo target and fixture caches, and checks parity against Python on
every run.

ARM64 results land in `results/aggregated/summary-arm64.json`,
`results/aggregated/summary-arm64.csv` and `results/aggregated/arm64-meta.json`,
with per-run files in `results/raw-arm64/`. They are kept separate from the
x86-64/RTX 5090 table (`results/aggregated/summary.json` and `results/raw/`),
which the runner never modifies. Results are committed to `main` only when they
change.

To re-run manually on the server:

```sh
cd /home/ubuntu/telvax-benchmarks
./scripts/run-arm64.sh small medium
```

or dispatch the workflow with `gh workflow run benchmark.yml -f scales='small medium'`.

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

## Results — small (100k rows, 2 vCPU / 11 GB server, 2 warm-up + 7 measured, median)

| Language | Total | vs Python | Peak RAM | AUC | F1 | Log loss |
|---|---:|---:|---:|---:|---:|---:|
| Rust | 0.139 s | 1.22x | 42 MB | 0.830499 | 0.008734 | 0.261214 |
| Python | 0.170 s | 1.00x | 254 MB | 0.830499 | 0.008734 | 0.261214 |
| Mojo | 0.411 s | 0.41x | 347 MB | 0.830499 | 0.008734 | 0.261214 |
| Julia | 8.232 s | 0.02x | 682 MB | 0.830499 | 0.008734 | 0.261214 |
| Telvax 1.1.0-rc.2 (baseline) | 40.908 s | 0.00x | 336 MB | 0.813009 | 0.000000 | 0.155128 |

Python, Rust, Julia and Mojo have **exact SHA-256 parity** on the feature
matrix and predictions (small and medium). Telvax v1.1.0-rc.2 matches the
features and first SGD mini-batch to ~1e-11, but its native `std.tensor.matmul`
accumulation order differs from BLAS and amplifies over 20 epochs; see
`docs/parity.md` for the full diagnosis. These are real measurements, not
projections.

Raw per-run data: `results/raw/`; aggregated: `results/aggregated/summary.{json,csv}`;
comparison: `scripts/check-parity.py`. Medium (1M) and large (10M) are meant
for the x86-64 host with RTX 5090 / Ryzen 7800X / 32 GB via Docker:

```sh
scripts/generate-data.sh medium
./scripts/docker-run.sh scripts/run-all.sh medium large
```

### Medium (1M rows, same 2 vCPU / 11 GB server, 2 warm-up + 7 measured, median)

| Language | Total | vs Python | Peak RAM | AUC / F1 / log loss |
|---|---:|---:|---:|---|
| Rust | 1.679 s | 1.05x | 315 MB | exact parity |
| Python | 1.771 s | 1.00x | 948 MB | reference |
| Mojo | 2.270 s | 0.78x | 724 MB | exact parity |
| Julia | 17.053 s | 0.10x | 1191 MB | exact parity |

Telvax medium and all `large` (10M) results are reserved for the x86-64 host
with RTX 5090 / Ryzen 7800X / 32 GB via Docker.

### Telvax final (commit `9657cf4`, #639–#679; zero-annotation light syntax, median of 7)

| Language | Total | vs Python | Peak RAM | AUC / F1 / log loss | Checksums |
|---|---:|---:|---:|---|---|
| Rust | **0.139 s** | **1.22x** | **42.1 MB** | exact parity | exact |
| **Telvax final** | **0.152 s** | **1.12x** | **66.0 MB** | exact parity | exact |
| Python | 0.170 s | 1.00x | 253.8 MB | reference | reference |
| Mojo | 0.411 s | 0.41x | 347.3 MB | exact parity | exact |
| Julia | 8.232 s | 0.02x | 682.2 MB | exact parity | exact |

Telvax went from **40.908 s / 336.1 MB** on v1.1.0-rc.2 (AUC 0.813009 / F1 0.000000) to **0.1522 s / 66.0 MB** (**~268x faster**), **beating Python
on every headline metric**: total time 1.11x, peak RAM 74.2% lower,
inference throughput **54.6M rows/s vs 26.0M (2.10x)** — with exact
SHA-256 parity on features (`6538b82d…39f1`) and predictions
(`54081006…f801`) and exact AUC 0.830499 / F1 0.008734 / log loss 0.261214.
Only Rust is faster in total (0.139 s / 42.1 MB). See `docs/parity.md`.
