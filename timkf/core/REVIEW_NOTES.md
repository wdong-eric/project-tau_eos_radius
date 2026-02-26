# Refactor Review Notes

This note explains the current structure after the DM/multiband refactor.

## Why this change
The old code mixed two concerns in backend numeric classes:
- process dynamics construction (`F/Q/B`), and
- observation construction (`y/H/R`).

That made variable channel count per epoch hard to reason about.

## Current split
- Dynamics (backend-specific):
  - `timkf/core/models/two_component/phase_dm/numerics/numpy_impl.py`
  - `timkf/core/models/two_component/phase_dm/numerics/jax_impl.py`
- Epoch-local observations (backend-agnostic):
  - `timkf/core/observations/builders.py`
  - `timkf/core/observations/series.py`
- Orchestration (model contract used by KF):
  - `timkf/core/models/two_component/phase_dm/phase_dm.py`
- Filtering engine:
  - `timkf/core/kalman/kalman.py`

## Important behavior
- Observation dimension can vary by epoch (`m_t` is ragged).
- For each epoch, the builder emits:
  - `y_t: (m_t,)`
  - `H_t: (m_t, n_states)`
  - `R_t: (m_t, m_t)`
- DM enters measurement through `beta = Omega_ref * K_DM / nu^2`.
- `KalmanFilterStandard.run_jaxscan` still requires fixed observation dimension.
- `KalmanFilterStandard.get_likelihood_jaxscan` is the JAX-native likelihood entrypoint
  for gradient samplers.

## Sampling hooks
- `timkf/core/sampling/posterior.py`: `KFPosterior` adapter for vector->dict params.
- `timkf/core/sampling/nuts.py`: `run_blackjax_nuts` (optional dependency).
- `timkf/core/sampling/NUTS_GUIDE.md`: setup notes and limitations.
- `timkf/pipeline/analysis_core.py`: `run_nuts(...)` now takes an explicit
  differentiable `logdensity_fn` and runs BlackJAX NUTS.
- Bilby integration has been removed; pipeline priors are now native specs in
  `timkf/pipeline/prior_handling.py`.

## Legacy paths removed/retired
- Removed old duplicate DM observation constructors inside numeric classes.
- Numeric classes are now dynamics-focused to reduce ambiguity.

## Primary call path
1. Create model `TwoComponentPhaseModelWithDM(...)`.
2. Build KF `kf = KalmanFilterStandard(model)`.
3. Evaluate with parameters `kf.get_likelihood(params)` or `kf.get_states(params)`.
