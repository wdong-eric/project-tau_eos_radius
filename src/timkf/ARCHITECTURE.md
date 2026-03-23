# Package Architecture (Current)

## Data Flow
1. `TwoComponentPhaseModelWithDM` builds a padded observation template once from epoch-local inputs.
2. `model.prepare(params)` combines cached observations with dynamics and initial-state construction.
3. `PreparedKFInputs` carries padded `y/H/R/F/B/Q/x0/P0` tensors into the filter.
4. `KalmanFilterStandard` runs the padded KF loop or the JAX scan likelihood path.

## Key Modules
- `timkf/observations/builders.py`
  - padded observation template/cache construction only.
- `timkf/models/two_component/phase_dm/phase_dm.py`
  - explicit `prepare(params) -> PreparedKFInputs` model contract.
- `timkf/kalman/kalman.py`
  - padded Kalman execution and JAX scan helpers.
  - `PreparedKFInputs` immutable runtime pack.
- `timkf/pipeline/prior_handling.py`
  - canonical prior specs with direct parameter names.

## Canonical Parameter Names
- `tau`, `lag`, `ratio`, `Qc`, `Qs`, `Qdm`
- `EFAC`, `EQUAD`, `jitter`
- `delta_phic_0`, `delta_phis_0`, `delta_omgc_0`, `delta_omgs_0`, `delta_dm_0`, `delta_omgc_dot`

## Entry Point
- Prepare once per parameter point:
  - `prepared = model.prepare(params)`
  - `kf = KalmanFilterStandard(prepared)`
  - `ll = kf.get_likelihood()`
