# State-space Pulsar INference (SPIN) architecture

`psrspin` implements a canonical single-pulsar runtime around a complete
state-space formulation.

## Data and likelihood flow

1. `load_run_config` validates one versioned TOML file and resolves its paths.
2. PINT evaluates `.par/.tim` once, or `TimingDataset` loads an already
   versioned Feather cache. Sampling never calls PINT.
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
CONFIG.toml
  -> TimingDataset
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
  provenance, input hashes, and one derived artifact fingerprint.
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

Only output location and progress display can be overridden on the command
line. Scientific and sampler settings remain in the resolved TOML.

Each run records:

- `resolved_config.toml`
- `timing_dataset.feather`
- `run_metadata.json`
- `samples.nc`
- `sampler_diagnostics.json`
- for jaxns, `ns_results.json`, `nested_checkpoint.json`, and `evidence.json`

The v2 run identity binds the resolved inference configuration, dataset
fingerprint, exact registry, installed software, pinned Discovery revision, and
a hash of the `psrspin` Python sources. Existing nested results are reused only
when that identity matches. A run-directory lock prevents concurrent writers,
and final artifacts replace their destinations atomically. Nested evidence is
marked complete only when jaxns reports the requested `dlogZ` termination
criterion. Timing-dataset caches use the `psrspin.TimingDataset` Feather v3
identity and are not read through a legacy-format compatibility path.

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
