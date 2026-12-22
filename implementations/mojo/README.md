# Mojo core implementation

`pipeline.mojo` implements `docs/spec.md` directly in Mojo 1.3 core code:
cleaning, the 9 features, temporal 80/20 split, train-only standardization,
mini-batch logistic regression SGD, inference, rank-based AUC with average
ties, F1, log loss, and SHA-256 checksums. No external ML library is used.

## Exact dependencies

The only non-Mojo dependency is **Parquet decoding**, done through Mojo 1.3
Python interop:

- **Mojo 1.3.0** (`421b1046`), with the `std.*` standard-library layout and
  `def`-only syntax (`pip install mojo==1.3.0`; Mojo >= 1.0 is required).
- **CPython 3.12.3** (Mojo Python interop supports CPython 3.10–3.14).
- **pyarrow 27.0.0** — `pyarrow.parquet.read_table` plus `pyarrow.compute`
  dictionary encoding of string columns and null filling, used only to turn
  Parquet columns into contiguous NumPy buffers.
- **numpy 2.5.5** — required by `std.python.numpy.from_numpy_array` for
  zero-copy views of those buffers.

`run.sh` discovers the `mojo` binary (`MOJO_BIN`, `PATH`,
`~/mojo-venv/bin/mojo`, or the Modular installer path) and adds the
site-packages directory containing `pyarrow` and `numpy` to `PYTHONPATH` when
needed. The Mojo Python interop loads the host CPython shared library, so both
packages must be installed in an environment visible to that interpreter.

In the benchmark Docker image (`INSTALL_MOJO=1`), install Mojo into the same
environment as PyArrow, for example:

```sh
pip install mojo==1.3.0 pyarrow numpy
# or, with the Modular installer:
curl -fsSL https://get.modular.com | sh - && modular install mojo
PYTHONPATH=/opt/venv/lib/python3.12/site-packages mojo run \
  implementations/mojo/pipeline.mojo --parquet <parquet> --out <json>
```

## Usage

```sh
./implementations/mojo/run.sh \
  --parquet datasets/fixtures/transactions-small.parquet \
  --out results/raw/mojo-small.json
```

`run.sh` is the entry point used by `scripts/run-one.sh mojo <scale>` and
accepts the same CLI options as `implementations/python/pipeline.py`
(`--parquet`, `--out`, and optional `--epochs`, `--lr`, `--batch-size`,
`--l2`). Output JSON uses the same keys as the Python reference with
`language: "mojo"`, `mode: "core"`.

## Implementation notes

- Ingestion converts each Parquet column to a NumPy array in bulk, then
  copies it into Mojo `List`s; string columns are dictionary-encoded by Arrow
  so all string comparisons (`NG`/`RU`, `crypto`) happen on a small Mojo
  dictionary, not per row through Python.
- Cleaning uses a Mojo `Dict` for first-occurrence deduplication in file order.
- Float reductions for `amount_z` replicate the deterministic 16-lane striped
  sum and 128-element `VarState` accumulation of the Polars reference so the
  rounded feature matrix checksum matches bit-for-bit.
- SHA-256 is implemented in Mojo (`Sha256`) over IEEE-754 little-endian
  float64 bytes after rounding to 9 decimals.
- Peak RSS is read from `resource.getrusage(RUSAGE_SELF)` via Python interop;
  `scripts/measure.py` additionally records child peak RSS.

## Verification

Verified on this Linux aarch64 host with Mojo 1.3.0, CPython 3.12.3,
pyarrow 27.0.0, numpy 2.5.5:

- `transactions-small.parquet` (100k rows): identical `scales`, identical
  `checksums.features` and `checksums.predictions` vs
  `implementations/python/pipeline.py`; AUC/F1/log loss agree to < 2e-16.
- `transactions-medium.parquet` (1M rows): identical `scales`, identical
  `checksums.features` and `checksums.predictions`; AUC/F1 agree exactly and
  log loss agrees to < 2e-14.
- `scripts/run-one.sh mojo small` completes and produces the expected JSON.

The 10M-row `large` scale was not run (fixture not generated on this host).
Docker `INSTALL_MOJO=1` was not built here.
