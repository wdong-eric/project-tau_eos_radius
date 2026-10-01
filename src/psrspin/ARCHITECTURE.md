# State-space Pulsar INference (SPIN) architecture

`psrspin` implements a canonical single-pulsar runtime around a complete
state-space formulation.

## Data and likelihood flow

1. `load_run_config` validates one versioned TOML file and resolves its paths.
2. Observational runs use PINT to evaluate `.par/.tim` once. Synthetic work
   constructs `SpinPulsar` and passes it directly to `assemble_runtime`.
   Sampling never calls PINT.
3. `TimingObservationModel` combines Discovery EFAC/EQUAD and
   singleton-inclusive ECORR with the parameter-independent timing-block
   geometry. Discovery also supplies Fourier responses, power-law coefficient
   covariances, and Woodbury algebra to the separate linear model.
4. `TwoComponentTimingModel` or `OneComponentTimingModel` supplies only the
   physical state dynamics used by `HybridModel`.
5. One Kalman scan produces the whitened residual and combined whitened design
   matrix; the normalized likelihood includes every retained TOA.
6. `ParameterRegistry` assigns every public likelihood parameter one owner and
   one proper prior or fixed value. It creates the same NumPyro model for NUTS
   and local jaxns.

```text
PINT .par/.tim ---------> SpinPulsar
synthetic construction -> SpinPulsar
CONFIG.toml + SpinPulsar
  -> TimingObservationModel + marginalized linear components
  -> physical 2C or 1C dynamics
  -> HybridModel
  -> ParameterRegistry
  -> NumPyro NUTS or local jaxns
```

## Public contracts

- `psrspin.observations.SpinPulsar`: a Discovery `Pulsar` plus the physical
  pulse-emission clock, reference spin frequency, and optional timing-column
  units. Construction validates their shared row order and scientific contract.
  `pulsar.toas` holds the relative SSB clock; `state_time_s` holds the relative
  pulse-emission clock. `pulsar.flags` preserves PINT's resolved flags in this
  same row order, with `None` for missing values. The measurement view checks
  coverage of the selected flag. No live PINT objects are retained.
- `psrspin.parameters.ParameterRegistry`: exact likelihood-coordinate names;
  no aliases, derived defaults, or hidden prior transforms.
- `psrspin.observations.TimingObservationModel`: the one public owner of
  Discovery measurement noise and timing-block geometry.
- `psrspin.observations.design.DiscoveryLinearModel`: Fourier and Gaussian
  timing design columns with a proper coefficient covariance, plus separate
  improper-flat timing columns. `linear_components.timing` defaults to
  `improper_flat_marginalized`; the explicit `gaussian_marginalized` alternative
  requires matching labels, units, and a proper covariance.
- `psrspin.hybrid.HybridModel`: one assembled physical, measurement, and linear
  design model with a JAX-float64 normalized likelihood.
- `psrspin.runtime.RuntimeComponents`: the five top-level runtime products:
  `config`, `spin_pulsar`, `hybrid_model`, `registry`, and `numpyro_model`.
  Scientific collaborators are reached through `hybrid_model`, not duplicated
  here.
- `psrspin.config.RunConfig`: strict schema v2 with unknown fields rejected;
  schema-v1 run configurations are unsupported.
  `measurement.selection_flag` selects the exact flag key used to group
  measurement noise. `measurement.equad_convention` declares `t2equad`
  (`EFAC^2 * (sigma_TOA^2 + EQUAD^2)`) or `tnequad`
  (`EFAC^2 * sigma_TOA^2 + EQUAD^2`). The runtime forwards this validated
  configuration to Discovery's measurement factory. ECORR stays separate
  with `enterprise=False` singleton supports. PINT environment settings come
  from the `.par` file or pinned-PINT defaults.
  Measurement priors and fixed values live under `[measurement.parameters]` as
  case-sensitive full-name glob patterns. Runtime assembly requires exactly one
  match for each measurement name and at least one use of each pattern. It
  merges that expansion with the exact physical/linear declarations under
  `[parameters]`, rejecting overlap. Resolved TOML preserves the original
  patterns; the registry receives exact names in model order.
- `psrspin.hybrid.HybridModel.simulate_hybrid_residuals`: one fixed-linearization
  residual simulator using the assembled physical dynamics, Discovery
  measurement terms, and marginalized linear components in dataset array order.

## Two-component state coordinates

`physical.state_coordinates` selects the three-state representation:

| Setting | State | Equilibrium `lag` parameter |
| --- | --- | --- |
| `phic_omgc_omgs` (default when omitted) | `(delta_phic, delta_omgc, delta_omgs)` | Required and fixed |
| `phic_omgc_xsdlag` | `(delta_phic, delta_omgc, a)` | Omitted |

Here `a = x_s * (lag - delta_omgc + delta_omgs)` and
`x_s = ratio / (1 + ratio)`. The scaled departure has units of rad/s and starts
at `a_0 = x_s * delta_lag_0`. Equilibrium `lag` locates the original hidden
frequency coordinate; phase-only data cannot identify it. It drops out of the
scaled-departure dynamics. The registry rejects a `lag` declaration in that mode.

The scaled representation has an upper-triangular transition matrix. Its process
covariance remains correlated, including crust-frequency/departure noise
cross terms. Transforming the complete dynamics and initial prior preserves the
observable distribution and likelihood; triangular structure alone does not
establish a speedup. The [benchmark guide](../../benchmark/README.md) records the
local comparison. `resolved_config.toml` records the selected coordinates, and
the recovery-study preflight labels its saved physical-design summary with them.
Simulated state columns follow this setting; the third column is not always a
superfluid frequency. Equal random seeds need not produce identical realizations
across coordinate choices because covariance factorizations can differ.

The common explicit physical parameters are `tau`, `ratio`, `Q_xitot`, and
`Q_c = Q_xic / x_c**2`. A sampled `Q_xitot` has a conditional log-uniform
lower bound `max(low, Q_c / (1 + ratio)**2)` to keep superfluid noise
non-negative. The declared priors on `Q_c` and `ratio` retain their marginals.
The `phase_spin_spindown` mode either retains `delta_phic_0`, `delta_omgc_0`, and
`delta_omgc_dot` as explicit parameters or integrates their physical response
columns under an improper flat prior after KF whitening. The two-component-only
`initial_delta_lag` mode selects one of three priors independently of the state
coordinates:

- `explicit_parameter` conditions on `delta_lag_0`, with `P0 = 0`.
- `stationary_marginalized` integrates a zero-mean Gaussian departure with its
  stationary variance.
- `scaled_stationary_marginalized` multiplies that stationary variance by
  `initial_lag_variance_multiplier`, a nonnegative dimensionless parameter.

An explicit `delta_lag_0` always retains its physical rad/s units and prior.
With marginalization, the conditional `P0` has only its third diagonal entry
nonzero. In scaled coordinates its stationary value is
`tau * (ratio**2 * Q_xic + Q_xis) / 2`, evaluated directly to avoid division by
`x_s**2`. The multiplier, when selected, is applied once to this variance.
Phase and common-spin uncertainty handled by sampling or external marginalization
is not counted again in `P0`. Stationarity here refers to the relaxing departure,
not the full phase/frequency process.

Discovery parameter names are retained exactly as produced by its pinned
factories. In the deterministic `Q_xitot=0` limit,
`ratio` must also be fixed when recovering an explicit `delta_lag_0`, because
the crust mean identifies only their product `x_s * delta_lag_0`.

## Command and artifacts

```bash
psrspin run CONFIG.toml
psrspin corner RUN_DIRECTORY [--save-to PATH] [--parameters NAME [NAME ...]]
```

The `run` command executes an observational configuration and requires PINT
`.par/.tim` input. Synthetic workflows instead call
`assemble_runtime(config, spin_pulsar)`. Only output location and progress display
can be overridden for `run`; scientific and sampler settings remain in TOML.

The `corner` command post-processes completed schema-v2 run directories containing
`resolved_config.toml` and `samples.nc`. It resolves each plotted name from the
exact physical/linear declarations or the measurement pattern matcher, without
rerunning PINT or requiring unused patterns to appear in the selected samples.
It displays the figure interactively unless `--save-to` is supplied, and
`--parameters` optionally selects a subset.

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
runs assembled from in-memory `SpinPulsar` do not create `inputs/`.

An output directory is a trusted single-run workspace: the user must not point
unrelated runs or concurrent writers at the same directory. The runtime does
not add a lock, dataset fingerprint, or second resume-identity protocol around
that convention. It enforces the pinned Discovery revision and logs that
revision together with the main dataset and block dimensions. Final artifacts
are published atomically. Jaxns retains its native checkpoint/results files and
their schema-v3 sampler-compatibility checks; the checkpoint metadata contains
no separate run identity. Nested evidence is marked complete only when jaxns
reports the requested `dlogZ` termination criterion.

Jaxns runs with active improper-flat components emit a warning and still save
their computed evidence. Absolute evidence depends on arbitrary improper-prior
normalization. Comparisons require cancellation under the same prior measure and
normalization conventions; matching component names alone does not establish
this.

## Package ownership

- `psrspin.statespace.models`: JAX/x64 physical 2C/1C dynamics and initial
  conditions.
- `psrspin.statespace.filtering`: JAX padded Kalman filtering and innovation
  whitening.
- `psrspin.statespace`: the stable facade for the complete state-space
  formulation, including its physical models and filtering operations.
- `psrspin.observations`: canonical timing data, one-shot PINT preprocessing,
  pinned-Discovery measurement noise and marginalized design construction, and
  timing-block observation geometry.
- `psrspin.inference`: NUTS and nested-sampling execution plus posterior
  plotting; priors come from the registry.
- `psrspin.hybrid`: the assembled model, normalized likelihood, and
  residual-space injection; it is not a native-TOA writer.
- `psrspin.reference`: independent NumPy/SciPy three-/four-state Van Loan and
  dense-covariance checks, never a selectable production backend.

The active package contains no compatibility imports for the archived
four-/five-state, NumPy, libstempo, or local-GP paths. Their complete snapshots
and replacement map live in `archive/legacy_timkf/README.md`.
