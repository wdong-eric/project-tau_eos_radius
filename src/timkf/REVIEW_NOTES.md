# Refactor Review Notes

## What Changed
- The code now uses one internal observation representation: padded tensors.
- The model/KF interface is explicit: `model.prepare(params)` returns `PreparedKFInputs`.
- The Kalman filter no longer accepts overloaded constructors or model objects.
- Alias-heavy transform/runtime-spec plumbing has been removed in favor of canonical parameter names.
- The model constructor now accepts direct arguments instead of a separate config object.
- Real-data ingestion is now split into `pipeline.data_loader` plus `pipeline.toa_proproc.{narrowband,wideband,toa_preprocessing}` instead of one mixed data-handling module.

## Why This Is Simpler
- One observation path means no ragged-vs-padded branching through the likelihood code.
- The model no longer mutates compatibility fields like `data/H/R/F/Q/B/x0/P0` during evaluation.
- Priors and likelihoods speak the same parameter language, so there is no extra transform layer to debug.

## Primary Call Path
1. Optionally load real TOAs through `PulsarDataLoader(...).load(...)`.
2. Build `TwoComponentPhaseModelWithDM(...)`.
3. Prepare padded KF inputs with `prepared = model.prepare(params)`.
4. Evaluate with `KalmanFilterStandard(prepared).get_likelihood()` or `.get_states()`.
