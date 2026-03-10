# NUTS Integration Guide

## What is available now
- `run_numpyro_nuts(...)` in `timkf.sampling.nuts`
- `run_nuts(..., backend='numpyro'|'numpyro_model')` unified entrypoint
- `KFPosterior` helper in `timkf.sampling.posterior`
- All NUTS runners return ArviZ `InferenceData` with:
  - `posterior` group (`theta` for vector backends),
  - `sample_stats.lp`,
  - `sample_stats.acceptance_rate`.
- Functional sampler utilities in `timkf.observations.builders`:
  - `make_phase_dm_static_pack(...)`
  - `build_dense_R(...)`

## Key requirement
NUTS needs gradients of log density. Provide a JAX-differentiable
`logdensity_fn(theta)` to the NUTS runner.

## NumPyro multi-core chains (HPC CPU)
- `run_numpyro_nuts(...)` now supports:
  - `chain_method='parallel'|'sequential'|'vectorized'`
  - `group_by_chain=True|False`
- For CPU multi-chain jobs, `run_numpyro_nuts` sets
  `numpyro.set_host_device_count(num_chains)` and can return
  chain-preserving samples with shape `(num_chains, num_samples, ndim)`.

## Minimal workflow
1. Build a JAX-differentiable `logdensity_fn(theta)` for your parameterization.
2. Run `run_nuts(logdensity_fn=..., initial_position=..., backend=..., ...)`.

For higher-throughput sampling, prefer the functional path:
1. Precompute a static pack (`make_phase_dm_static_pack`).
2. Build your own `logdensity_fn(theta)` (parameterization-specific).
3. Sample with `run_nuts`.

`KFPosterior` can still be used as a bookkeeping helper, but full end-to-end
autodiff through all model assembly paths is not guaranteed yet.

## Backend choice
- `numpyro`: mature diagnostics and multi-chain workflows through `MCMC`.
- Requires the core condition: logdensity must be JAX-differentiable.
- If your model path uses Python/NumPy-only assembly inside `logdensity_fn`,
  move that assembly outside the traced function or keep those parameters fixed.

## Installation
Sampler dependencies (`numpyro`, `arviz`, `xarray`) are listed in
`pyproject.toml`.

Install when needed:

```bash
pip install numpyro arviz xarray
```
