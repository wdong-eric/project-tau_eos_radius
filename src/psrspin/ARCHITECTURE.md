# State-space Pulsar INference (SPIN) architecture

`psrspin` implements a canonical single-pulsar runtime around a complete
state-space formulation.

## Data and likelihood flow

1. `load_run_config` validates one versioned TOML file and resolves its paths.
2. Observational runs read prepared Feather input, or use Enterprise with PINT
   or Tempo2 to evaluate `.par/.tim` once, export Feather, and read it. Synthetic work
   constructs `SpinPulsar` and passes it directly to `assemble_runtime`.
   Sampling never calls either timing engine.
3. `TimingObservationModel` combines Discovery EFAC/EQUAD and
   singleton-inclusive ECORR with the parameter-independent timing-block
   geometry. Discovery also supplies Fourier responses, power-law coefficient
   covariances, and Woodbury algebra to the separate linear model.
4. `TwoComponentTimingModel` or `OneComponentTimingModel` supplies only the
   physical state dynamics used by `HybridModel`.
5. One Kalman scan produces the whitened residual and combined whitened design
   matrix; the likelihood includes every retained TOA, including the first
   measurement block. Zero padding adds no realized observations.
6. `ParameterRegistry` assigns every public likelihood parameter one owner and
   one proper prior or fixed value. Its NumPyro builder serves NUTS and its
   native JAXNS builder serves local nested sampling. Both preserve the declared
   joint base-prior density and the same covariance-support rejection in the likelihood.

```text
.par/.tim -> Enterprise (PINT or Tempo2) -> Feather -> SpinPulsar
prepared Feather ---------------------------------> SpinPulsar
synthetic construction ---------------------------> SpinPulsar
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
  pulse-emission clock. `pulsar.flags` preserves the timing engine's flags in this
  same row order, with `None` for missing values. The measurement view checks
  coverage of the selected flag. No live timing-engine objects are retained.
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
  design model with a JAX-float64 marginal log likelihood. Gaussian normalization
  is included when all marginalized priors are proper. Improper-flat terms are
  integrated relative to their declared coefficient measure, leaving an
  arbitrary absolute normalization. Priors on explicit parameters are applied
  by the registry-built inference model.
- `psrspin.runtime.RuntimeComponents`: the four top-level runtime products:
  `config`, `spin_pulsar`, `hybrid_model`, and `registry`. Execution uses the
  registry to construct only the selected backend's model.
  Scientific collaborators are reached through `hybrid_model`, not duplicated
  here.
- `psrspin.config.RunConfig`: strict schema v3 with unknown fields rejected;
  older run configurations require explicit migration.
  `measurement.selection_flag` selects the exact flag key used to group
  EFAC/EQUAD noise. `measurement.equad_convention` declares `t2equad`
  (`EFAC^2 * (sigma_TOA^2 + EQUAD^2)`) or `tnequad`
  (`EFAC^2 * sigma_TOA^2 + EQUAD^2`). The runtime forwards this validated
  configuration to Discovery's measurement factory with ECORR disabled.
  Required `measurement.ecorr_selection` declarations select exact flag/value
  pairs or all observed values of a flag, with a separate amplitude per pair.
  An empty list disables ECORR. Epochs follow Enterprise's rule independently
  within each selection using relative barycentric TOAs, a strict one-second
  window anchored on the epoch's first TOA, and `nmin=1` to retain singletons.
  Setup builds row supports directly, avoiding a transient dense TOA-by-epoch
  matrix. Within-support row order matches the original dense-column extraction;
  tests compare the compact construction against Enterprise itself.
  Overlapping supports add covariance, and ECORR parameter names include both
  flag and value: `{pulsar}_{flag}_{value}_log10_ecorr`. Timing settings come from the
  `.par` file and the selected engine's loading behavior through Enterprise.
  Measurement priors and fixed values live under `[measurement.parameters]` as
  case-sensitive full-name glob patterns. Runtime assembly requires exactly one
  match for each measurement name and at least one use of each pattern. It
  merges that expansion with the exact physical/linear declarations under
  `[parameters]`, rejecting overlap. Resolved TOML preserves the original
  patterns; the registry receives exact names in model order.
- `psrspin.hybrid.HybridModel.simulate_hybrid_residuals`: one fixed-linearization
  residual simulator using the assembled physical dynamics, Discovery
  measurement terms, and marginalized linear components in dataset array order.

## Torque covariance and priors

Two-component configurations require `physical.torque_noise.covariance`, a
symmetric 2-by-2 matrix of expression strings. Its coordinates are `(xi_c, xi_s)`,
the stochastic torques divided by total inertia; entries are continuous-time
intensities in `rad^2 s^-3`. Noise parameter names are chosen by the configuration
and declared under `[parameters]`, alongside `tau`, `ratio`, and other physical
parameters. For example, the former independent-noise parametrization is:

```toml
[physical.torque_noise]
covariance = [
    ["Q_c / (1 + ratio)**2", "0"],
    ["0", "Q_xitot - Q_c / (1 + ratio)**2"],
]
```

SymPy simplifies expressions and checks symbolic symmetry at setup. Runtime
assembly compiles a JAX evaluator once; sampling evaluates it numerically.
The physical builders receive `TwoComponentParamSet(tau, ratio, C_xi)` and use
the full covariance, including its off-diagonal entry, in both coordinate systems.

All parameter declarations define the joint base prior `p0(z)`. The physical
prior is `p_phys(z) = p0(z) * indicator[C_xi(z) is PSD] / alpha`, where `alpha`
is the covariance-valid probability under `p0`. Conditioning can change the
noise and ratio marginals; no parameter receives an automatic conditional bound.
`HybridModel.log_likelihood` checks finite numerical PSD support before physical
likelihood evaluation, using `jax.lax.cond` to return `-inf` for invalid proposals.
Singular and zero covariances are allowed, with the roundoff convention documented
in `_factor_torque_covariance`. Prior-mass estimation uses this same criterion.

NUTS optionally accepts `[sampler.reparameterization]` with one sampled `parameter`
and expression-valued `lower` and/or `upper` bounds. The registry compiles these
once, draws the selected uniform or log-uniform parameter last, and intersects
the evaluated bounds with its numeric base-prior interval. A `log(w)` factor,
where `w` is the retained base-prior mass, preserves the joint-conditioned target.
Users must ensure their bounds cover every covariance-valid value at each parent
setting; coverage is not inferred. Empty intervals receive `-inf`, and the
covariance guard still applies. JAXNS and `alpha` estimation use the base priors.

The hard support boundary can cause NUTS divergences; correct rejection does not
establish adequate mixing. Check sampler diagnostics for each configuration.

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
`tau * (ratio**2 * C11 - 2 * ratio * C12 + C22) / 2`, where `Cij` are entries of
`C_xi`. The implementation evaluates this through nonnegative factorized torque
contributions to reduce cancellation. The original-coordinate variance divides
this value by `x_s**2`. The multiplier, when selected, is applied once.
Phase and common-spin uncertainty handled by sampling or external marginalization
is not counted again in `P0`. Stationarity here refers to the relaxing departure,
not the full phase/frequency process.

Discovery parameter names are retained exactly as produced by its pinned
factories. In the deterministic `C_xi=0` limit,
`ratio` must also be fixed when recovering an explicit `delta_lag_0`, because
the crust mean identifies only their product `x_s * delta_lag_0`.

## Input configuration and migration

Direct input evaluates the chosen timing engine and writes the full prepared
dataset to `feather_path` on every load:

```toml
schema_version = 3

[input]
kind = "partim"
timing_engine = "pint" # or "tempo2"
parfile = "data/source.par"
timfile = "data/source.tim"
feather_path = "prepared/source.feather"
allow_reduced_precision = false
ignore_first_days = 0.0
```

For production on OzSTAR, preprocess once and replace the input section with:

```toml
[input]
kind = "feather"
path = "prepared/source.feather"
ignore_first_days = 0.0
```

All paths are relative to the TOML file unless absolute. Feather input requires
the psrspin metadata written by `export_pint_feather` or `export_tempo2_feather`;
an ordinary Enterprise Feather file is insufficient. Precision is established
during preprocessing, so `allow_reduced_precision` belongs only to partim input.
Repeated Tempo2 loads can crash in the current OzSTAR image; use a fresh Python
process for each Tempo2 export. Feather reads do not construct a native pulsar.

Both inputs apply `ignore_first_days` after loading the full prepared dataset.
The cut retains complete measurement blocks and rebases both clocks. Exported
files remain uncut so saved runs apply the same cut exactly once.

To migrate a schema-v2 run config, set `schema_version = 3`, retain its existing
par/tim fields, and add `kind = "partim"`, `timing_engine = "pint"`, and an explicit
`feather_path`. Alternatively, prepare Feather and replace the entire input
section as above. Two-component configs, including in-memory configurations,
also require the explicit torque covariance shown above. Keeping the old noise
expressions preserves the likelihood parametrization, but joint prior conditioning
changes the prior from the former conditional-bound convention.
There is no automatic migration, including for completed-run configs used by
`corner`. Migrating a config does not certify numerical equivalence to an old
timing evaluation. Preserve historical results and configs before migrating;
do not treat newly generated Feather as the original run's input snapshot.
Study-manifest and checkpoint schema versions are independent of this run schema.

## Command and artifacts

```bash
psrspin run CONFIG.toml
psrspin corner RUN_DIRECTORY [--save-to PATH] [--parameters NAME [NAME ...]]
```

The `run` command executes an observational configuration with partim or Feather
input. Synthetic workflows instead call `assemble_runtime(config, spin_pulsar)`.
Output location, progress display, and `ignore_first_days` can be overridden for
`run`; other scientific and sampler settings remain in TOML.

The `corner` command post-processes completed schema-v3 run directories containing
`resolved_config.toml` and `samples.nc`. It resolves each plotted name from the
exact physical/linear declarations or the measurement pattern matcher, without
loading timing inputs or requiring unused patterns to appear in the selected samples.
It displays the figure interactively unless `--save-to` is supplied, and
`--parameters` optionally selects a subset.

Each run records:

- `resolved_config.toml`
- `samples.nc`
- `sampler_diagnostics.json`
- for NUTS, `nuts_checkpoint.pkl`
- for JAXNS, `ns_results.pkl`, a `nested_checkpoint/` directory, and `evidence.json`

Execution has two private responsibilities within `runtime.py`:
`_persist_run_inputs` owns first-run snapshots and the saved-cutoff check, while
`_jaxns_evidence` owns interpretation of base-prior evidence and its physical-support
correction. This keeps replay rules and scientific normalization out of sampler
dispatch without adding a separate execution framework. `run_configured_runtime`
retains backend dispatch and final publication, including saving nonconverged
results before raising. Both the CLI and recovery-study runner use this same path.

Observational runs copy the full prepared Feather file as exact bytes under
`inputs/`. Direct partim runs also retain the top-level `.par` and `.tim` files
for provenance, without discovering or rewriting nested `INCLUDE` trees. The
persisted `resolved_config.toml` uses Feather input with a path relative to the
output directory, preserves `ignore_first_days`, and sets `output.directory =
"."`. Replay therefore reads the saved timing products without invoking a timing
engine. Synthetic runs assembled from in-memory `SpinPulsar` do not create
`inputs/`.

NUTS uses its existing warmup/posterior checkpoint variants as the resume phase.
`_run_warmup` continues adaptation from the saved full HMC state, and
`_sample_posterior` continues NumPyro's RNG stream through `post_warmup_state`.
Completed posterior checkpoints return without sampling or rewriting the file.
The warmup kernel is reused for posterior sampling except with multiple
vectorized chains, where NumPyro initializes a batched transition separately.
New checkpoints use pickle protocol 5 to avoid copying contiguous NumPy buffers
into temporary bytes; the checkpoint classes, metadata compatibility check, and
atomic single-file publication are unchanged, and protocol-4 files still load.
Measured setup, sampling, and serialization costs are recorded separately in
[`benchmark/README.md`](../../benchmark/README.md#nuts-checkpoint-flow-2026-11-07).

An output directory is a trusted single-run workspace: the user must not point
unrelated runs or concurrent writers at the same directory. The runtime does
not add a lock, dataset fingerprint, or second resume-identity protocol around
that convention. It enforces the pinned Discovery revision and logs that
revision together with the main dataset and block dimensions. Final artifacts
are published atomically. JAXNS owns native checkpoint publication, schema and
checksum checks, and continuation. The caller is responsible for compatible
model and sampler settings. Existing weighted results are loaded without
rerunning the sampler or rewriting `ns_results.pkl`.

`root_alloc_degree_per_dim` times the sampled dimension sets the initial root
population. `allocation_target` selects where additional sampling is allocated.
`dlogz` is the remaining-evidence fraction used to bound each depth pass;
`logz_uncertainty` is the outer classic log-evidence uncertainty target.
`unlimited_samples=True` lets native buffers grow without a finite sample cap.
`checkpoint_every_s` controls the minimum time between periodic checkpoints at
completed depth boundaries. `posterior_samples` controls the final equal-weight
resample count, not the nested exploration effort or independent-sample count.

Nested output is marked converged when JAXNS returns no hard-stop reason and
the classic estimated log-evidence uncertainty meets the configured target.
That precision estimate does not certify that all likelihood modes were found.
Diagnostic artifacts are written before an unmet goal raises an error.

JAXNS retains covariance-invalid draws with zero likelihood, so its raw evidence
is `Z_base`. `evidence.json` preserves `log_z_mean` and `log_z_uncert` and adds
`log_z_phys = log_z_mean - log(alpha)`. For two-component runs, independent base-prior
draws estimate `alpha` using covariance evaluations only; `prior_mass` records
the estimate, accepted count, draw count, and seed (`sampler.seed + 2`).
`prior_mass_est_draws` defaults to 100,000. One-component runs use analytic
`alpha = 1`. Zero accepted draws leave `log_z_phys` null and emit a warning;
they do not establish that the true probability is zero. The correction is a
point estimate: alpha uncertainty is not currently estimated or propagated,
and `log_z_uncert` remains the raw JAXNS uncertainty. Posterior samples and
normalized weights need no correction; NetCDF evidence attributes remain raw.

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
- `psrspin.observations`: canonical timing data, Enterprise PINT/Tempo2 preprocessing
  and Feather persistence,
  pinned-Discovery measurement noise and marginalized design construction, and
  timing-block observation geometry.
- `psrspin.inference`: NUTS and native JAXNS execution, weighted-result loading,
  posterior resampling, and NUTS diagnostics; priors come from the registry.
- `psrspin.hybrid`: the assembled model, marginal log likelihood, and
  residual-space injection; it is not a native-TOA writer.
- `psrspin.reference`: independent NumPy/SciPy three-/four-state Van Loan and
  dense-covariance checks, never a selectable production backend.

The active package contains no compatibility imports for the archived
four-/five-state, NumPy, libstempo, or local-GP paths. Their complete snapshots
and replacement map live in `archive/legacy_timkf/README.md`.
