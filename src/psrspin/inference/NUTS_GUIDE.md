# NUTS Integration Guide

## What is available
- `run_numpyro_model_nuts(...)` in `psrspin.inference.nuts`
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
- Optional `dense_mass=True` adapts a full mass matrix; the default is diagonal.
- `run_numpyro_model_nuts` enables x64. For `parallel`, the caller or execution
  environment must expose at least one local JAX device per chain before JAX is
  initialized; the wrapper checks the visible device count and fails clearly.
- Chain-preserving samples are returned in `InferenceData.posterior`.

## Checkpoints

Configured NUTS runs atomically update `nuts_checkpoint.pkl` in the run
directory after every `checkpoint_every` posterior draws per chain. Rerunning
an interrupted run with the same configuration and output directory resumes
from the latest completed chunk.

Warmup is not checkpointed. An interruption during warmup restarts warmup,
while an interruption during posterior sampling resumes from the preceding
completed checkpoint. The final checkpoint remains alongside `samples.nc`
after a successful run.
The mass-matrix setting is part of checkpoint identity: changing it requires
a fresh run. Older checkpoints retain their original diagonal interpretation.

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

## Initialization experiments

The opt-in Pathfinder adapter, comparison runner, configs, tests, and findings
are maintained in [experiments/nuts_initialization](../../../experiments/nuts_initialization/README.md).
Pathfinder is not part of the installed `psrspin` API and does not change the
default initializer. The production runner retains `init_params` for explicit
starting positions and `dense_mass=False` by default.
