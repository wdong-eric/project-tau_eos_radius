# Benchmarking On OzSTAR

## Phase-Only State-Space GP Benchmark

`scripts/benchmark_kf_runtime.py` compares the phase-only two-component
likelihood implementations on single-channel and padded multi-channel data:

- sequential and parallel Kalman likelihoods
- an explicitly materialized state-space covariance
- dense state-space plus low-rank Fourier GP covariance
- innovation-whitened low-rank Fourier GP covariance
- likelihood-only and `value_and_grad` runtimes

Run a local CPU benchmark:

```bash
uv run python scripts/benchmark_kf_runtime.py \
  --device cpu \
  --output-json /private/tmp/timkf_phase_gp_cpu.json
```

Run on an OzSTAR GPU compute node with the CUDA extra installed:

```bash
uv run python scripts/benchmark_kf_runtime.py \
  --device gpu \
  --output-json /private/tmp/timkf_phase_gp_gpu.json
```

Add the 1000-epoch, 60-mode cases explicitly:

```bash
uv run python scripts/benchmark_kf_runtime.py --device gpu --include-stress
```

The default output path is under `/private/tmp`; machine-specific result files
are not committed automatically.

## Parallel KF Benchmark

This directory contains a standalone benchmark for the synthetic narrowband parallel-KF notebook workflow in [parallel_kf-2Cdm-nb-injection.ipynb](/Users/Eric.Dong/Downloads/project-tau_eos_radius/notebooks/parallel_kf-2Cdm-nb-injection.ipynb).

## Files

- `benchmark/bench_parallel_kf.py`
  Rebuilds the notebook's synthetic dataset, prepares the JAX model, and benchmarks:
  - `prepare_only`
  - `skf_states`
  - `pkf_states`
  - `skf_likelihood`
  - `pkf_likelihood`
  - `e2e_skf_likelihood`
  - `e2e_pkf_likelihood`
- `benchmark/ozstar_gpu_bench.sbatch`
  Template `sbatch` script for a GPU compute node.

## Why Use This Instead Of The Notebook

- It runs on a compute node rather than the login node.
- It warms up each benchmark first.
- It forces JAX synchronization before stopping the timer.
- It writes machine-readable JSON results for later comparison.

## Local Usage

Run from the repository root:

```bash
uv run python benchmark/bench_parallel_kf.py --device auto --n_warmup 5 --n_iter 20
```

Benchmark CPU explicitly:

```bash
uv run python benchmark/bench_parallel_kf.py --device cpu --device_index 0
```

Benchmark GPU explicitly:

```bash
uv run python benchmark/bench_parallel_kf.py --device gpu --device_index 0
```

Save results to a custom path:

```bash
uv run python benchmark/bench_parallel_kf.py --out benchmark/results/my-run.json
```

## OzSTAR Usage

1. Edit `benchmark/ozstar_gpu_bench.sbatch` so the `source .../activate_venv.sh` line points at your environment.
2. Submit from the repository root:

```bash
mkdir -p benchmark/logs benchmark/results
sbatch benchmark/ozstar_gpu_bench.sbatch
```

3. Inspect the Slurm log:

```bash
tail -f benchmark/logs/pkf-bench-<jobid>.out
```

4. Compare saved JSON outputs in `benchmark/results/`.

## Interpreting The Benchmarks

- `prepare_only` measures model tensor construction without running the filter.
- `skf_*` and `pkf_*` measure steady-state filtering work on one prepared input.
- `e2e_*` measures `prepare(...) + filter`, which is closer to real end-to-end likelihood evaluation.

For fair CPU/GPU comparisons:

- use the same `--seed`, `--n_warmup`, and `--n_iter`
- compare runs on compute nodes, not the login node
- compare `steady-state` and `end-to-end` separately
