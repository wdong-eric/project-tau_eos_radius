# State-space Pulsar INference (SPIN) architecture

`psrspin` implements a canonical single-pulsar runtime around a complete
state-space formulation.

## Data and likelihood flow

1. `load_run_config` validates one versioned TOML file and resolves its paths.
2. Observational runs use PINT to evaluate `.par/.tim` once. Synthetic work
   constructs a `TimingDataset` and passes it directly to `assemble_runtime`.
   Sampling never calls PINT.
3. `TimingObservationModel` combines Discovery EFAC/T2EQUAD and
   singleton-inclusive ECORR with the parameter-independent timing-block
   geometry. Discovery also supplies Fourier responses, power-law coefficient
   covariances, and Woodbury algebra to the separate linear model.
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
  -> TimingObservationModel + marginalized linear components
  -> physical 2C or 1C dynamics
  -> HybridLikelihood
  -> ParameterRegistry
  -> NumPyro NUTS or local jaxns
```

## Public contracts

- `psrspin.timing_dataset.TimingDataset`: repository-owned timing products with
  ordered arrays, explicit SSB and pulse-emission clocks, units, and one scalar
  reference spin frequency. Its compact `validate()` method checks the
  scientific contract at the dataset boundary; the PINT loader calls it once
  before returning.
- `psrspin.parameters.ParameterRegistry`: exact likelihood-coordinate names;
  no aliases, derived defaults, or hidden prior transforms.
- `psrspin.observations.TimingObservationModel`: the one public owner of
  Discovery measurement noise and timing-block geometry.
- `psrspin.likelihood.HybridLikelihood`: one JAX-float64 normalized likelihood,
  owning its observation, linear, and physical models.
- `psrspin.runtime.RuntimeComponents`: the five top-level runtime products:
  `config`, `dataset`, `likelihood`, `registry`, and `numpyro_model`. Scientific
  collaborators are reached through `likelihood`, not duplicated here.
- `psrspin.config.RunConfig`: strict schema v1 with unknown fields rejected.
  Its fixed measurement-convention literals document the T2EQUAD and
  singleton-inclusive `enterprise=False` ECORR choices in every resolved run;
  they do not select alternate internal paths.
- `psrspin.simulation.simulate_hybrid_residuals`: one fixed-linearization residual
  simulator using the assembled physical dynamics, Discovery measurement terms,
  and marginalized linear components in dataset array order.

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
psrspin corner RUN_DIRECTORY [--save-to PATH] [--parameters NAME [NAME ...]]
```

The `run` command executes an observational configuration and requires PINT
`.par/.tim` input. Synthetic workflows instead call
`assemble_runtime(config, dataset)`. Only output location and progress display
can be overridden for `run`; scientific and sampler settings remain in TOML.

The `corner` command post-processes any completed run directory containing
`resolved_config.toml` and `samples.nc`. It displays the figure interactively
unless `--save-to` is supplied, and `--parameters` optionally selects a subset.

Each run records:

- `resolved_config.toml`
- `samples.nc`
- `sampler_diagnostics.json`
- for NUTS, `nuts_checkpoint.pkl`
- for jaxns, `ns_results.json`, `nested_checkpoint.json`, and `evidence.json`

Observational runs additionally copy the configured top-level `.par` and `.tim`
files as exact bytes under `inputs/`. The current workflow does not use nested
timing-file `INCLUDE` trees, so the runtime does not implement speculative tree
discovery or path rewriting. In the persisted `resolved_config.toml`, the PINT
input paths name those copies relative to the output directory and
`output.directory = "."`, making it an output-local replay recipe. Synthetic
runs assembled from an in-memory `TimingDataset` do not create `inputs/`.

An output directory is a trusted single-run workspace: the user must not point
unrelated runs or concurrent writers at the same directory. The runtime does
not add a lock, dataset fingerprint, or second resume-identity protocol around
that convention. It enforces the pinned Discovery revision and logs that
revision together with the main dataset and block dimensions. Final artifacts
are published atomically. Jaxns retains its native checkpoint/results files and
their schema-v3 sampler-compatibility checks; the checkpoint metadata contains
no separate run identity. Nested evidence is marked complete only when jaxns
reports the requested `dlogZ` termination criterion.

## State-space ownership

- `psrspin.statespace.models`: JAX/x64 physical 2C/1C dynamics and initial
  conditions.
- `psrspin.statespace.filtering`: JAX padded Kalman filtering and innovation
  whitening.
- `psrspin.statespace`: the stable facade for the complete state-space
  formulation, including its physical models and filtering operations.
- `psrspin.observations`: the public timing-observation facade combining
  Discovery measurement noise with timing-block geometry.
- `psrspin.adapters`: the isolated PINT and pinned-Discovery boundaries.
- `psrspin.sampling`: backend execution only; priors come from the registry.
- `psrspin.simulation`: residual-space injection through the canonical assembled
  likelihood; it is not a native-TOA writer.
- `psrspin.reference`: independent NumPy/SciPy three-/four-state Van Loan and
  dense-covariance checks, never a selectable production backend.

The active package contains no compatibility imports for the archived
four-/five-state, NumPy, libstempo, or local-GP paths. Their complete snapshots
and replacement map live in `archive/legacy_timkf/README.md`.
