# Package Architecture (Current)

## Data Flow
1. `PulsarDataLoader` dispatches real TOAs into `NarrowbandTOAPayload` or `WidebandTOAPayload`.
2. `TwoComponentPhaseModelWithDM(...)` converts those epoch-local observations into one padded cache.
3. `model.prepare(params)` combines the cached observation tensors with dynamics, process noise, and initial-state construction.
4. `PreparedKFInputs` carries padded `y/H/R/F/B/Q/x0/P0` tensors into the filter.
5. `model.loglike(params)` runs the canonical sampling likelihood path through `KalmanFilterStandard`.
6. `timkf.sampling` wraps the resulting log-likelihood in a NumPyro NUTS workflow, and `timkf.diagnostics` consumes the resulting posterior/state outputs.

## Key Modules
- `timkf/__init__.py`
  - package-level dtype selection (`NP_LONGDOUBLE_TYPE`) after platform checks.
- `timkf/observations/builders.py`
  - padded observation template/cache construction only.
- `timkf/models/two_component/phase_dm/phase_dm.py`
  - explicit `prepare(params) -> PreparedKFInputs` model contract.
  - model-structure controls for `dm_process` and `tie_initial_spin_offsets`.
- `timkf/kalman/kalman.py`
  - padded Kalman execution and JAX scan helpers.
  - `PreparedKFInputs` immutable runtime pack.
- `timkf/kalman/gp_likelihood.py`
  - experimental JAX-only dense state-space covariance and innovation-whitened
    low-rank GP likelihoods.
  - consumes the existing `PreparedKFInputs` contract and is not selected by
    production model or pipeline APIs.
- `timkf/pipeline/data_loader.py`
  - narrowband/wideband loading facade for real TOA data.
- `timkf/pipeline/toa_proproc/narrowband.py`
  - narrowband TOA preprocessing into epoch-local payloads.
- `timkf/pipeline/toa_proproc/wideband.py`
  - wideband TOA preprocessing into phase+DM payloads.
- `timkf/pipeline/toa_proproc/toa_preprocessing.py`
  - shared TOA sorting, system-tag normalization, and libstempo extraction helpers.
- `timkf/pipeline/prior_handling.py`
  - canonical prior specs with direct parameter names.
- `timkf/sampling/nuts.py`
  - declarative NumPyro/NUTS runner and diagnostics summarizers.
- `timkf/simulation/two_component_dm.py`
  - synthetic latent-state and observation generation for the same model contract.
- `timkf/diagnostics/plots.py`
  - posterior/state plotting helpers built on padded-observation outputs.

## Canonical Parameter Names
- Core dynamics:
  - `tau`, `lag`, `x_s`, `Qtot`, `fqs`, `Qdm`
  - `tau_dm` only when `dm_process="ou"`
- Initial-state terms:
  - `delta_phic_0`, `delta_phis_0`, `delta_omgc_0`, `delta_dm_0`, `delta_omgc_dot`
  - `delta_omgs_0` only when `tie_initial_spin_offsets=false`
- Noise terms:
  - narrowband uses per-system `EFAC_<system>`, `EQUAD_<system>`, `jitter_<system>`
  - wideband uses per-system `EFAC_<system>`, `EQUAD_<system>`, `DMEFAC_<system>`, `DMEQUAD_<system>`

## Main Entry Points
- Real data:
  - `payload = PulsarDataLoader(...).load(..., data_mode="nb" | "wb")`
- Package facade:
  - `timkf.pipeline` re-exports the loader, CLI, prior helpers, TOA payload types, and Slurm helpers.
  - `timkf.models`, `timkf.kalman`, `timkf.sampling`, `timkf.simulation`, and `timkf.diagnostics` each expose the primary public entry points for their area.
- Likelihood evaluation:
  - `model = TwoComponentPhaseModelWithDM(..., dm_process=..., tie_initial_spin_offsets=...)`
  - `ll = model.loglike(params)`
  - For tensor inspection and state diagnostics:
  - `prepared = model.prepare(params)`
  - `ll = KalmanFilterStandard(prepared).get_likelihood()`
- Sampling:
  - `idata = run_numpyro_model_nuts(model_fn, ...)`
- Runtime benchmark:
  - `uv run python scripts/benchmark_kf_runtime.py --repeat 7 --include-stress`
- Experimental full-sampler comparison:
  - `uv run python scripts/run_phase_gp_backend_study.py --output-directory /path/to/results`
