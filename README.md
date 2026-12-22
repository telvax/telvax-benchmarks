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
