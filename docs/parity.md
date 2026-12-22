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

## Telvax (v1.1.0-rc.2, core mode)

Telvax v1.1.0-rc.2 corresponds to commit `f97e7a3` (`telvax --version` prints
`1.0.0` because the release version is injected by the release workflow, not
by `Cargo.toml`).

- Cleaning, 9 features, temporal split and train-only standardization match
  Python to ~3.4e-12 (verified on the first 4096 standardized rows).
- The first SGD mini-batch gradient matches Python to ~1e-11.
- Over 20 epochs, the different floating-point accumulation order of Telvax's
  native `std.tensor.matmul` vs BLAS amplifies that 1e-11 difference into a
  different optimization trajectory: on small, AUC 0.8130 vs 0.8305, F1 0.0000
  vs 0.0087, log loss 0.1551 vs 0.2612. This is a real numerical difference,
  reported as-is and outside the configured `auc_tolerance`/`f1_tolerance`.
- Telvax does not currently expose raw float64 bytes for the SHA-256 checksum
  of features/predictions, so its checksums are not comparable to the other
  four languages.

### Performance findings while building the Telvax pipeline

- `xtr = xtr + [x]` in a 79k-row loop was O(n^2) (579 s); replaced with a
  single-pass `std.iter.map` (15 s).
- `std.iter.sort_by` with an interpreted comparator cost 432 s for 19,827 rows;
  replaced with `std.iter.sort_by_key` over `int(prob * 1e9)` (1.1 s).
- Core SGD uses native `Tensor[f64, 4096, 9]` matmul/sigmoid/transpose with
  zero-padded last batch and 0.5 targets for padded rows.
