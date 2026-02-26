# Core Architecture (Current)

## Data Flow
1. Model builds **dynamics only**: `F_t`, `Q_t`, `B_t`.
2. Observation builder builds **epoch-local observations**:
   - `y_t` shape `(m_t,)`
   - `H_t` shape `(m_t, n_state)`
   - `R_t` shape `(m_t, m_t)`
   where `m_t` can vary by epoch.
3. `KalmanFilterStandard` consumes `ObservationSeries` and runs predict/update per epoch.

## Key Modules
- `timkf/core/observations/series.py`
  - `EpochObservation`, `ObservationSeries`
- `timkf/core/observations/builders.py`
  - `build_phase_dm_observation_series(...)`
- `timkf/core/models/two_component/phase_dm/phase_dm.py`
  - orchestrates dynamics + observation construction
- `timkf/core/kalman/kalman.py`
  - filter implementation with model-driven and matrix-driven entry points
- `timkf/core/sampling/*`
  - posterior adapter + optional NUTS runner
- `timkf/pipeline/analysis_core.py`
  - explicit log-density NUTS runner + prior utilities

## Entry Points
- Model-driven:
  - `kf = KalmanFilterStandard(model)`
  - `kf.get_likelihood(params)`
- Matrix-driven:
  - `kf = KalmanFilterStandard(y, n_states, F, B, Q, R, H, x0, P0)`

## Notes
- `run_jaxscan` currently supports fixed measurement dimension only.
- NUTS support is exposed via `run_blackjax_nuts`; it requires a differentiable
  JAX log-density path (see `sampling/NUTS_GUIDE.md`).
- Some backward-compatible aliases still exist in `phase_dm/numerics/*`; the
  primary path is `initialise_KFmatricesFQB` + observation builders.
