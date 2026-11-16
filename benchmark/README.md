# Performance benchmarks

## Production JAX, callback and FFI comparison

[`scripts/benchmark_full_likelihood.py`](../scripts/benchmark_full_likelihood.py)
compares the configured `jax`, `rust_callback` and `rust_ffi` backends through
`assemble_runtime` and `HybridModel`. Python/JAX constructs the physical matrices;
Rust supplies whitening and its pullback. The driver measures complete likelihoods,
gradients and bounded NUTS runs on CPU with float64, including native call overhead.

Build the extension in release mode in this checkout's environment before timing:

```bash
VIRTUAL_ENV="$PWD/.venv" PYO3_PYTHON="$PWD/.venv/bin/python" \
  uv tool run maturin develop --release --features ffi \
  --manifest-path rust_core/Cargo.toml
```

For a small diagnostic run, using a new output path:

```bash
VECLIB_MAXIMUM_THREADS=1 .venv/bin/python scripts/benchmark_full_likelihood.py \
  --cases small --repeat 21 --warmup 32 --draws 16 --max-depth 5 \
  --output benchmark/results/full-likelihood-NEW.json
```

The driver checks backend agreement before timing, separates preparation and
compilation from warm calls, rotates timing order, and synchronizes JAX results.
Artifacts record the loaded binary and source hashes. Short, depth-capped NUTS
runs are compute diagnostics, not posterior-convergence evidence. Backends adapt
independently, so compare leapfrog work as well as wall time. Existing artifacts
are never overwritten.

[`scripts/whitening_benchmark.py`](../scripts/whitening_benchmark.py) supplies the
shared synthetic workloads, exact pulsar block-size fixtures and timing summaries.
It has no benchmark CLI. Fixture dimensions describe real data geometry; the
observations and design values are synthetic.

## Native timing examples

Rust timers live in examples rather than the Python extension:

```bash
cargo run --release --manifest-path rust_core/Cargo.toml \
  --example benchmark_whitening -- 1 16 64 256
```

[`benchmark_whitening.rs`](../rust_core/examples/benchmark_whitening.rs) compares
complete KF and dense whitening on the same synthetic sequence. Dense moments,
Cholesky and triangular solves are rebuilt each evaluation. Setup and numerical
checks are outside timing; outputs are allocated and dropped inside timing.
These are native kernel timings, excluding JAX and the full likelihood.

For controls that isolate solver/copying costs on the shared fixtures:

```bash
.venv/bin/python scripts/benchmark_solver_backends.py \
  --cases baseline --repeat 51 --warmups 5 \
  --output benchmark/results/solver-controls-NEW.json
```

The exporter invokes the timed Rust
[`benchmark_solver_backends.rs`](../rust_core/examples/benchmark_solver_backends.rs)
example. Its native timings also exclude Python/JAX integration costs.

## Canonical JAX workload sweep

[`scripts/benchmark_kf_runtime.py`](../scripts/benchmark_kf_runtime.py) measures
complete JAX likelihood/value-and-gradient evaluations through the synthetic
`SpinPulsar -> assemble_runtime -> HybridModel` path, varying observation
count, block size and design width. It also supports paired state-coordinate
comparisons. It writes one schema-v6 JSON artifact; `--output` is required
and existing artifacts are not overwritten.

Inspect `--help` for the sweep controls. Run the default seven-case,
one-factor sweep from the repository root:

```bash
.venv/bin/python scripts/benchmark_kf_runtime.py \
  --output benchmark/results/canonical-NEW.json
```

## Verification and historical results

```bash
.venv/bin/python -m pytest -q tests/test_native_whitening.py \
  tests/test_skf_innov_whitening.py tests/test_whitening_benchmark.py \
  tests/test_benchmark_full_likelihood.py
```

Native tests must run against a freshly built extension; skips do not establish
callback/FFI correctness. There are no machine-dependent speed assertions.

[HISTORY.md](HISTORY.md) preserves the earlier timing results, provenance and
interpretation. Prepared whitening classes, native physical-parameter benchmark
bindings and their Python profiling drivers were retired on 2026-11-15. Historical
commands refer to their original Git revisions. Result artifacts remain unchanged.
