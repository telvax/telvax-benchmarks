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

## Telvax (updated; v1.1.0-rc.2 baseline + #639–#646)

v1.1.0-rc.2 corresponds to commit `f97e7a3` (`telvax --version` prints `1.0.0`
because the release version is injected by the release workflow, not by
`Cargo.toml`). The baseline rc.2 core pipeline had a numerical divergence from
BLAS accumulation order (AUC 0.813009 vs 0.830499, F1 0.000000 vs 0.008734,
log loss 0.155128 vs 0.261214).

After #639 (pairwise-128 deterministic accumulation), #642 (native streaming
`std.ml.fit_logistic_sgd`), #640 (`std.bytes.from_floats`), #641 (native sort
with Float keys), #643 (amortized O(1) append) and #645 (Arrow-native lowering
of the canonical feature SQL), the Telvax pipeline reaches **exact SHA-256
parity on features and predictions** and exact AUC/F1/log loss on small:

- features: `6538b82ddfa949a00bd93ecb167841aaf1382be0926e5eadf045b391003239f1`
- predictions: `54081006254d793e15ce9adaafc745d43966f3fb93edb87f28450a838724f801`
- AUC 0.830499 / F1 0.008734 / log loss 0.261214

Measured small (median of 7): **24.080 s / 303.6 MB** vs baseline rc.2
40.908 s / 336.1 MB (stages: features 0.67 s, split+standardize ~16 s,
training 0.85 s, inference 0.008 s).

Remaining performance gap to the benchmark goals (total <= 0.170 s, RAM <= 178 MB,
throughput >= 1.5x) is tracked in **telvax/telvax#638** and RFC 0047 §4:
split+standardize and inference still materialize `List[Row]` and
`List[List[Float]]` copies instead of zero-copy `Column[Float]` / `Tensor[f64, N]`
views and batch streaming.
