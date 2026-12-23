# Parity status

Reference: `implementations/python/pipeline.py` (Polars + NumPy + scikit-learn
metrics), seed `20261222`, contract in `docs/spec.md`.

## Exact checksum parity (small and medium)

| Language | features SHA-256 | predictions SHA-256 | AUC / F1 / log loss |
|---|---|---|---|
| Python | reference | reference | reference |
| Rust | exact | exact | machine epsilon |
| Julia | exact | exact | machine epsilon |
| Mojo | exact | exact | machine epsilon |

These implementations use Polars-compatible pairwise summation and the same
stable sigmoid / rank-based AUC formulas.

## Telvax (final, commit `fcdea0f` / #639–#672)

v1.1.0-rc.2 (`f97e7a3`, `telvax --version` prints `1.0.0`) had AUC 0.813009 /
F1 0.000000 and 40.908 s / 336.1 MB. After #639–#646, #663 and #669–#672
(pairwise-128 accumulation, native streaming SGD, Arrow-native feature SQL,
zero-copy compact columns and vectorized kernels, native `standardize` and
`std.metrics`, zero-copy Parquet ingestion, optimized dev profile), the final
measurement on small (median of 7, 2 vCPU / 11 GB) is:

- **0.1835 s / 90.0 MB** vs Python **0.1698 s / 253.8 MB** (RAM −64.5%)
- **exact SHA-256 parity**: features `6538b82d…39f1`, predictions `54081006…f801`
- **exact AUC 0.830499 / F1 0.008734 / log loss 0.261214**
- beats Python on ingestion, training, inference, evaluation and inference
  throughput (36.8M vs 26.0M rows/s, 1.42x); features (0.0407 vs 0.0305 s)
  and startup/JSON keep total at 1.08x Python, short of the <=0.170 s and 1.5x
  throughput goals documented in `telvax/telvax#668`.
