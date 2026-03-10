# Package Architecture (Current)

## Data Flow
1. Model builds **dynamics only**: `F_t`, `Q_t`, `B_t`.
2. Observation builder builds **epoch-local observations**:
   - `y_t` shape `(m_t,)`
   - `H_t` shape `(m_t, n_state)`
   - `R_t` shape `(m_t, m_t)`
   where `m_t` can vary by epoch.
3. Hybrid observation execution:
   - ragged path: `ObservationSeries` (debug/flexible path),
   - dense sampler path: fixed-shape padded `(y, H, R)` tensors from a cached template.
4. `KalmanFilterStandard` consumes either representation and runs predict/update.

## Key Modules
- `timkf/observations/series.py`
  - `EpochObservation`, `ObservationSeries`
- `timkf/observations/builders.py`
  - `prepare_phase_dm_observation_template(...)`
  - `materialize_phase_dm_observation_series(...)`
  - `materialize_phase_dm_observation_dense(...)`
  - `build_phase_dm_observation_series(...)` (compatibility helper)
- `timkf/models/two_component/phase_dm/phase_dm.py`
  - orchestrates dynamics + observation construction
  - supports `obs_mode in {'auto','dense_sampler','ragged'}`
- `timkf/kalman/kalman.py`
  - filter implementation with model-driven and matrix-driven entry points
- `timkf/sampling/*`
  - posterior adapter + optional NUTS runner
- `timkf/pipeline/analysis_core.py`
  - log-density workflow runner (pipeline-level NUTS wrapper)
- `timkf/pipeline/prior_handling.py`
  - native prior specs + logdensity builder (`prior_specs` is source of truth)

## Entry Points
- Model-driven:
  - `kf = KalmanFilterStandard(model)`
  - `kf.get_likelihood(params)`
- Matrix-driven:
  - `kf = KalmanFilterStandard(y, n_states, F, B, Q, R, H, x0, P0)`

## Notes
- `run_jaxscan` supports fixed-shape observations. For ragged inputs, use the
  dense sampler path (template + padded arrays) when running NUTS.
- Top-level NUTS support (`timkf/sampling/nuts.py`) exposes:
  - `backend='numpyro'` for `logdensity_fn(theta)`,
  - `backend='numpyro_model'` via `model_fn`.
- Pipeline `AnalysisRunner.run_nuts(...)` currently wraps NumPyro backends
  with explicit `logdensity_fn`.
- Canonical sampler artifact is ArviZ `InferenceData` persisted as NetCDF
  (`samples.nc`) and loaded via diagnostics IO helpers.
- Prior handling is prior-spec driven:
  - `delta/fixed` priors are treated as fixed parameters,
  - non-delta priors are sampled automatically.
