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

## Telvax (final, commit `9657cf4` / #639–#679)

v1.1.0-rc.2 (`f97e7a3`, `telvax --version` prints `1.0.0`) had AUC 0.813009 /
F1 0.000000, 40.908 s and 336.1 MB. After the two benchmark optimization
waves (#639–#646, #663, #669–#678: pairwise-128 accumulation, native
streaming SGD, Arrow-native feature SQL, zero-copy compact columns and
vectorized kernels, native `standardize` and `std.metrics`, zero-copy Parquet
ingestion, optimized dev profile, fused prediction, startup/HIR/checksum/JSON
fusion), the final verified small measurement (median of 7, 2 vCPU / 11 GB) is:

- **0.1522 s / 66.0 MB** vs Python **0.1698 s / 253.8 MB** — **1.12x faster**
  and **74.0% less RAM**
- **inference throughput 54.6M rows/s vs 26.0M (2.10x)**
- **exact SHA-256 parity**: features `6538b82d…39f1`, predictions `54081006…f801`
- **exact AUC 0.830499 / F1 0.008734 / log loss 0.261214**

All five languages have exact quality and checksum parity. Only Rust (0.139 s
/ 42.1 MB) beats Telvax on total time and RAM in this small workload. Medium
(1M) and large (10M) Telvax runs remain for the RTX 5090 / Ryzen 7800X host
via the Dockerfile pinned to `9657cf4`. The Telvax source uses zero type
annotations (RFC 0056 / #679: default-value, call-site, Parquet/SQL schema and
structural-record inference).
