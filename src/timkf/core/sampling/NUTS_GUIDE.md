# NUTS Integration Guide

## What is available now
- `run_blackjax_nuts(...)` in `timkf.core.sampling.nuts`
- `KFPosterior` helper in `timkf.core.sampling.posterior`

## Key requirement
NUTS needs gradients of log density. Provide a JAX-differentiable
`logdensity_fn(theta)` to the NUTS runner.

## Minimal workflow
1. Build a JAX-differentiable `logdensity_fn(theta)` for your parameterization.
2. Run `run_blackjax_nuts(logdensity_fn, initial_position, ...)`.

`KFPosterior` can still be used as a bookkeeping helper, but full end-to-end
autodiff through all model assembly paths is not guaranteed yet.

## Installation
`blackjax` is listed under the `inference` optional dependency group in
`pyproject.toml`.

Install when needed:

```bash
pip install blackjax
```
