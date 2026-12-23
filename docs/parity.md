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

## Telvax (final, commit `569f664` / #639–#663)

v1.1.0-rc.2 corresponds to `f97e7a3` (`telvax --version` prints `1.0.0`; the
release version is injected by the release workflow). The baseline rc.2 core
pipeline diverged from BLAS accumulation (AUC 0.813009 vs 0.830499).

After #639 (pairwise-128 accumulation), #642 (native streaming SGD), #640
(`std.bytes.from_floats`), #641 (native sort), #643 (O(1) append), #645
(Arrow-native SQL feature pipeline) and #663 (zero-copy compact columns,
compiled vectorized kernels and bytecode-compiled f64 expressions), Telvax
reaches **exact SHA-256 parity on features and predictions** and exact
AUC/F1/log loss on small:

- features `6538b82ddfa949a00bd93ecb167841aaf1382be0926e5eadf045b391003239f1`
- predictions `54081006254d793e15ce9adaafc745d43966f3fb93edb87f28450a838724f801`
- AUC 0.830499 / F1 0.008734 / log loss 0.261214

Measured small (median of 7): **0.523 s / 123.7 MB** vs baseline rc.2
**40.908 s / 336.1 MB** and Python **0.170 s / 253.8 MB**. Peak RAM meets
the −30% goal; total time (3.1x Python) and inference throughput (1.27x vs
1.5x target) remain documented gaps in `telvax/telvax#638`.
