# State-space Pulsar INference (SPIN) architecture

`psrspin` implements a canonical single-pulsar runtime around a complete
state-space formulation.

## Data and likelihood flow

1. `load_run_config` validates one versioned TOML file and resolves its paths.
2. Observational runs use PINT to evaluate `.par/.tim` once. Synthetic work
   constructs a `TimingDataset` and passes it directly to `assemble_runtime`.
   Sampling never calls PINT.
3. Discovery supplies EFAC/T2EQUAD, singleton-inclusive ECORR, Fourier
   responses, power-law coefficient covariances, and Woodbury algebra.
4. `TwoComponentTimingModel` or `OneComponentTimingModel` supplies only the
   physical state dynamics used by `HybridLikelihood`.
5. One Kalman scan produces the whitened residual and combined whitened design
   matrix; the normalized likelihood includes every retained TOA.
6. `ParameterRegistry` assigns every public likelihood parameter one owner and
   one proper prior or fixed value. It creates the same NumPyro model for NUTS
   and local jaxns.

```text
PINT .par/.tim ---------> TimingDataset
synthetic construction -> TimingDataset
CONFIG.toml + TimingDataset
  -> Discovery measurement blocks + marginalized linear components
  -> physical 2C or 1C dynamics
  -> HybridLikelihood
  -> ParameterRegistry
  -> NumPyro NUTS or local jaxns
```

## Public contracts

- `psrspin.timing_dataset.TimingDataset`: validated, repository-owned timing
  products with
  exact ordered `row_id`, explicit SSB and pulse-emission clocks, units,
  provenance, input hashes, and one derived dataset fingerprint.
- `psrspin.parameters.ParameterRegistry`: exact likelihood-coordinate names;
  no aliases, derived defaults, or hidden prior transforms.
- `psrspin.likelihood.HybridLikelihood`: one JAX-float64 normalized likelihood.
- `psrspin.config.RunConfig`: strict schema v1 with unknown fields rejected.
- `psrspin.simulation.simulate_hybrid_residuals`: one fixed-linearization residual
  simulator using the assembled physical dynamics, Discovery measurement terms,
  and marginalized linear components in dataset row-ID order.

The physical two-component state is
`(delta_phic, delta_omgc, delta_omgs)`. Its public parameters are `tau`, `lag`,
`delta_omgc_dot`, `ratio`, `Q_xitot`, `p_xic`, `delta_phic_0`,
`delta_omgc_0`, and `delta_lag_0`. Discovery parameter names are retained
exactly as produced by its pinned factories. Here `lag` is the equilibrium lag:
phase-only data are exactly invariant to it, so schema-v1 inference requires it
to be fixed. It remains in the dynamics only to locate the hidden
superfluid-frequency coordinate. In the deterministic `Q_xitot=0` limit,
`ratio` must also be fixed when recovering `delta_lag_0`, because the crust mean
identifies only their product `x_s * delta_lag_0`.

## Command and artifacts

```bash
psrspin run CONFIG.toml
```

The CLI is for observational runs and requires a PINT `.par/.tim` input.
Synthetic code instead calls `assemble_runtime(config, dataset)`. Only output
location and progress display can be overridden on the command line.
Scientific and sampler settings remain in the resolved TOML.

Each run records:

- `resolved_config.toml`
- `run_metadata.json`
- `samples.nc`
- `sampler_diagnostics.json`
- for jaxns, `ns_results.json`, `nested_checkpoint.json`, and `evidence.json`

Observational runs additionally snapshot the configured `.par` file and every
timing file recorded by PINT as exact bytes under `inputs/`. Timing-file
`INCLUDE` paths retain their ordinary relative, non-symlink topology. Absolute
`INCLUDE` paths and paths whose meaning depends on a symlink remain tied to the
source tree because snapshot bytes are never rewritten; the canonical inputs
currently use no `INCLUDE`. The snapshot is published atomically and has no
separate manifest. In the persisted
`resolved_config.toml`, the PINT input paths are relative to the output
directory and `output.directory = "."`, so the file is an output-local replay
recipe. `run_metadata.json` separately records the original resolved configured
`.par` and `.tim` paths. Synthetic runs assembled from an in-memory
`TimingDataset` do not create `inputs/`.

The v2 run identity binds the resolved inference configuration, dataset
fingerprint, exact registry, installed software, pinned Discovery revision, and
a hash of the `psrspin` Python sources. Existing nested results are reused only
when that identity matches. A run-directory lock prevents concurrent writers,
and final artifacts replace their destinations atomically. Nested evidence is
marked complete only when jaxns reports the requested `dlogZ` termination
criterion. The current configuration and dataset fingerprints include resolved
input paths. Reloading the output-local replay recipe therefore creates a new
run identity even when its snapshotted bytes are unchanged; it must use a new
output directory and cannot resume the original checkpoint. Redesigning this
path-sensitive identity is deferred while the fingerprint contract is under
review. For the same reason, `run_metadata.json["config_fingerprint"]` and the
NetCDF `psrspin_config_fingerprint` attribute identify the resolved launch
configuration, not the rewritten output-local TOML beside them.

## State-space ownership

- `psrspin.statespace.models`: JAX/x64 physical 2C/1C dynamics and initial
  conditions.
- `psrspin.statespace.filtering`: JAX padded Kalman filtering and innovation
  whitening.
- `psrspin.statespace`: the stable facade for the complete state-space
  formulation, including its physical models and filtering operations.
- `psrspin.adapters`: the isolated PINT and pinned-Discovery boundaries.
- `psrspin.sampling`: backend execution only; priors come from the registry.
- `psrspin.simulation`: residual-space injection through the canonical assembled
  likelihood; it is not a native-TOA writer.
- `psrspin.reference`: independent NumPy/SciPy three-/four-state Van Loan and
  dense-covariance checks, never a selectable production backend.

The active package contains no compatibility imports for the archived
four-/five-state, NumPy, libstempo, or local-GP paths. Their complete snapshots
and replacement map live in `archive/legacy_timkf/README.md`.
