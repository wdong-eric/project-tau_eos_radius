# NUTS Integration Guide

## What is available
- `run_numpyro_model_nuts(...)` in `psrspin.sampling.nuts`
- All NUTS runners return ArviZ `InferenceData` with:
  - `posterior` samples from NumPyro sample sites,
  - `sample_stats.lp`,
  - `sample_stats.acceptance_rate`.

## Required model style
Use a declarative NumPyro `model_fn`:
- priors with `numpyro.sample(...)`,
- likelihood contribution with `numpyro.factor("loglike", ...)`.

`logdensity_fn(theta)` support has been removed from this package.

## NumPyro multi-core chains (HPC CPU)
- Supported `chain_method`: `parallel`, `sequential`, `vectorized`.
- Optional `acceptance_prob` maps to NumPyro `target_accept_prob`.
- `run_numpyro_model_nuts` enables x64. For `parallel`, the caller or execution
  environment must expose at least one local JAX device per chain before JAX is
  initialized; the wrapper checks the visible device count and fails clearly.
- Chain-preserving samples are returned in `InferenceData.posterior`.

## Minimal workflow
1. Build `model_fn` from priors + likelihood.
2. Call `run_numpyro_model_nuts(model_fn=..., init_values=..., ...)`.
3. Save `InferenceData` (`samples.nc`) and post-process with ArviZ/diagnostics.

## Installation
Sampler dependencies (`numpyro`, `arviz`, `xarray`) are listed in
`pyproject.toml`.

Install when needed:

```bash
pip install numpyro arviz xarray
```
