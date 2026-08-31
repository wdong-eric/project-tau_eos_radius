# `psrspin` simplification decisions

This is a compact decision log for the ongoing module walkthrough. Completed
items remain here as implementation history rather than being deleted.

## Completed

### Hybrid-model consolidation

**Status:** Completed on 2026-09-01; supersedes the earlier standalone
`HybridLikelihood` and simulator boundaries recorded below.

- Use `HybridModel` as the assembled physical, measurement, and linear-design
  owner for both normalized likelihood evaluation and residual simulation.
- Construct `ParameterRegistry` with `from_hybrid_model()` and evaluate the
  NumPyro factor through `HybridModel.log_likelihood()`.
- Use `SimulationResult.simulated_physical_states` in memory and in schema-v2
  injection artifacts. Historical schema-v1 artifacts remain untouched.
- Remove the superseded `psrspin.likelihood` and `psrspin.simulation` modules
  after migrating all active callers and tests.

### Validation ownership

**Status:** Completed on 2026-08-18.

- Keep `HybridLikelihood` as the stable public likelihood boundary.
- Check exact likelihood-parameter ownership once at that boundary.
- Keep the distinct `ParameterRegistry` check that configuration covers the
  declared parameters.
- Remove repeated exact-parameter-set checks from trusted internal collaborators.

### Fixed measurement-convention record

**Status:** Retained on 2026-08-23.

- Keep the fixed `equad_convention = "t2equad"` and
  `ecorr_convention = "enterprise_false_singletons"` literals in every resolved
  configuration as explicit scientific declarations.
- They do not select alternate code paths. Their small amount of configuration
  boilerplate is justified because it makes the run's measurement convention
  visible without inspecting the adapter implementation.

### Dead analysis and convenience APIs

**Status:** Completed on 2026-08-23.

- Remove the legacy `load_saved_idata()` path, which expected the retired
  vector-valued `posterior.theta` representation; callers can use
  `arviz.from_netcdf()` directly.
- Remove the unused `idata_theta_to_2d()`,
  `ParameterRegistry.draw_initial_values()`, and
  `format_nuts_diagnostics_summary()` helpers with their tests and exports.
- Retain `make_cornerplot()` and `summarize_nuts_diagnostics()`, which are used
  by active runtime and recovery workflows.

### Standalone Kalman-filter API

**Status:** Completed on 2026-08-18 by confirming and testing the retained API.

- Keep `KalmanFilterStandard.get_likelihood()` even though the production hybrid
  runtime calls the lower-level innovation-whitening scan directly.

### Prepared Kalman inputs

**Status:** Completed on 2026-08-18.

- Remove the unused `PreparedKFInputs.mask` field after its callers and tests are
  reviewed.

### Row alignment

**Status:** Superseded by the trusted canonical-array decision on 2026-08-23.

- The array positions in `TimingDataset` are the canonical row order. PINT
  establishes that order once, and transformations retain or explicitly index
  it.
- Remove `row_id`, its downstream copies/comparisons, and row-order hashes. They
  duplicated positional alignment without entering the likelihood.

### Marginalized linear-component terminology

**Status:** Completed on 2026-08-18.

- Reserve `M` for the retained timing-model design matrix.
- Use \(\Psi=(\Psi_{\rm DM},\Psi_{\rm chrom},\Psi_{\rm ach})\) for the Fourier
  design matrices.
- Use \(T=(\Psi,M)\), in the implementation's canonical coefficient order, for
  the combined design matrix.
- Prefer `linear_model`, `design_matrix`, and `whitened_design_matrix` over
  model-facing `low_rank`, `basis`, and `G` names.
- Retain "low rank" only where it literally describes the Woodbury/numerical
  representation.

Implemented renames are:

- `DiscoveryLowRankAdapter` -> `DiscoveryLinearModel`
- `low_rank_adapter` -> `linear_model`
- `evaluate_basis()` -> `evaluate_design_matrix()`
- `basis` -> `design_matrix`
- `G` when it means \(WT\) -> `whitened_design_matrix`
- `low_rank_coefficients` -> `latent_coefficients`
- `low_rank_residual_s` -> `linear_component_residual_s`
- configuration `low_rank` -> `linear_components`
- active benchmark schema v3 uses `linear_model`, `design_matrix`, and
  `n_design_coeffs`; schema-v1 and schema-v2 measurements remain
  historical artifacts

### Naming precision

**Status:** Completed on 2026-08-18.

- Keep the aggregate `DiscoveryLinearModel`, `build_discovery_linear_model`,
  `.linear_model`, and `[linear_components]` names because the aggregate contains
  both Fourier GP and retained timing-design terms.
- Name Fourier counts explicitly as `n_dm_fourier_modes`,
  `n_chromatic_fourier_modes`, and
  `n_achromatic_robustness_fourier_modes`; each mode contributes two latent
  sine/cosine coefficients.
- Use `n_design_coeffs` for the complete coefficient dimension, including
  any retained timing coefficients.
- Prefer `kf_inputs`, `measurement_blocks`, `measurement_block_layout`, and
  `woodbury_inputs` where those are the exact objects.
- Use `measurement_noise_model` and `physical_model` for runtime assembly locals,
  and `physical_state_by_block` for simulated latent states.

### Linear-model container semantics

**Status:** Completed on 2026-08-21.

- Make `TimingPrior` and `DiscoveryLinearModel` shallow-frozen dataclasses with
  identity-based equality semantics (`eq=False`).
- No production consumer rebinds their fields or compares instances by value.
  The generated equality previously ignored `TimingPrior.covariance` and raised
  an ambiguous NumPy truth-value error for distinct `DiscoveryLinearModel`
  instances.
- Preserve ordinary array ownership: freezing prevents attribute rebinding but
  does not add deep read-only wrappers around arrays or external Discovery
  objects.
- Forward the linear-parameter mapping directly to both pinned Discovery
  callables. Their live implementations only index named parameters, and the
  canonical likelihood already supplies an ordinary dictionary, so an extra
  `dict(...)` copy before coefficient-covariance evaluation protected no
  external contract.

### Linear-model coefficient counts

**Status:** Completed on 2026-08-22.

- Let `LinearComponentsConfig` solely validate that each Fourier-mode count is a
  nonnegative strict integer. The internal Discovery builder trusts those
  canonical values instead of repeating type/range checks or coercing them with
  `int(...)`.
- Derive `DiscoveryLinearModel.n_design_coeffs` as a read-only property:
  twice the sum of the three Fourier-mode counts plus the number of retained
  timing labels. Remove the redundant stored field and constructor arguments.

### Timing-prior covariance validation

**Status:** Completed on 2026-08-22.

- Let `TimingPriorConfig` solely validate covariance shape, finite values,
  symmetry, and positive definiteness. The internal Discovery builder trusts
  the resulting `TimingPrior` instead of repeating those intrinsic checks.
- Convert the validated configuration covariance to a float64 NumPy array once
  in `assemble_runtime()`. Type `TimingPrior.covariance` accordingly, and do not
  recoerce its tuple coordinates or covariance inside the builder.
- Keep the builder's cross-object checks: a timing prior is present exactly when
  retained timing columns exist, and its labels and units exactly match the
  `TimingDataset` coordinates.
- The configuration and dataset dimension checks are equivalent after exact
  label matching: the prior covariance dimension equals its label count, while
  `TimingDataset` guarantees that its label count equals the timing-design
  column count.

### Fourier time-span validation

**Status:** No additional check, decided on 2026-08-22.

- Canonical psrspin inference does not analyze a single observation epoch; the
  physical timing and KF boundaries already require at least two epochs.
- Do not add a positive-span guard to the internal Discovery linear-model
  builder for that excluded case.
- Do not express this as a `TimingDataset` invariant: the dataset owns rows and
  their clocks, while observation epochs are defined later by measurement
  grouping.

### Parameter scalar coercion

**Status:** Completed on 2026-08-22.

- Trust scientific callers to supply finite parameter scalars. Let
  `ParameterSpec` own prior-field presence, bound ordering, and positive
  log-uniform support without adding a separate finiteness check.
- Validate those semantic conditions using the supplied numeric scalars
  directly. Do not temporarily coerce parameter values or bounds with
  `float(...)` in `ParameterSpec` or `ParameterDomain`.

### Configuration finiteness

**Status:** Retained on 2026-08-22.

- Keep `allow_inf_nan=False` as the single schema-wide finiteness rule on the
  strict Pydantic configuration base. This is an unobtrusive external TOML
  boundary check and applies uniformly to all floating-point configuration
  fields.
- Do not add field-by-field finiteness validators in configuration models or
  repeat the same check in trusted internal domain objects.

### Parameter-configuration validation path

**Status:** Simplified on 2026-08-22.

- Keep invalid uniform and log-uniform bounds as configuration-load errors.
- Reuse each parameter configuration's `to_specification()` method from its
  model validator so construction and validation share one `ParameterSpec`
  conversion path.
- Trust Pydantic's declared `dict[str, ParameterConfig]` key type before the
  parameter-name validator. Keep only the locally owned nonblank and
  reserved-prefix checks instead of repeating `isinstance(name, str)`.
- Let `ParameterRegistry` own whether the declaration mapping exactly covers a
  likelihood, including the completely empty case. The configuration model
  retains only its intrinsic nonblank and reserved-prefix name checks.

### Runtime composition container

**Status:** Simplified on 2026-08-22.

- Keep `RuntimeComponents` shallow-frozen because it is a completed assembly
  product whose collaborators should not be rebound.
- Use identity equality (`eq=False`): value equality across datasets, NumPy
  arrays, external Discovery objects, and callables is neither supported nor
  used by production consumers.

### Sampler-configuration ownership

**Status:** Reviewed on 2026-08-23.

- Keep both strict sampler models and the `backend`-discriminated union. Every
  declared field is used by the canonical runtime; standalone sampling
  functions retain their own public-boundary validation.
- Keep `max_samples >= num_live_points`: the current jaxns integration stores
  final live points in arrays allocated by `max_samples`, so a smaller capacity
  is operationally invalid even though jaxns does not raise at construction.
- Treat `posterior_samples` as only the final equal-weight resample count;
  `checkpoint_every` is measured in nested samples, and jaxns may round its
  live-point count and sample capacity upward.
- Allow nonnegative TOML int64 seeds, reserving the top value because nested
  posterior resampling uses `seed + 1`.
- Do not print NumPyro's summary unconditionally inside the NUTS runner. It is
  an unsolicited side effect, fails for otherwise valid one-to-three-draw smoke
  runs, and duplicates persisted runtime diagnostics.

### Parameter-registry likelihood contract

**Status:** Completed on 2026-08-22.

- `ParameterRegistry.from_likelihood()` trusts its declared `HybridLikelihood`
  input to supply canonical parameter-name tuples, required fixed names, and
  parameter domains.
- Remove `tuple(...)` and `dict(...)` copies and missing-attribute `getattr(...)`
  fallbacks that existed only for incomplete test doubles. Lightweight test and
  documentation stand-ins must declare the complete parameter contract.
- Compare the likelihood's canonical parameter-name tuple directly when binding
  a NumPyro model; retain the exact-order check without normalizing its input.
- Retain registry checks that join separate owners: exact specification names,
  required fixed parameters, and prior support within model domains.

### Canonical dataset and Discovery-boundary validation

**Status:** Completed on 2026-08-18.

- Require `TimingDataset` in `build_discovery_measurement_adapter()` and access
  its already validated fields directly.
- Do not repeat row dimensionality, common-length, dtype, finiteness,
  positivity, backend-label, or sky-position checks owned by `TimingDataset`.
- Do not silently strip backend labels or reorder dataset rows in the adapter.
- Trust the pinned Discovery implementation in general, while retaining the
  few cheap checks for semantics introduced at this boundary:
  - the translated Discovery clock is finite and remains more than one second
    above Discovery's masked zero rows;
  - global and per-backend quantized epoch membership is unchanged;
  - the returned ECORR support matrix has the expected shape, is binary, and
    assigns every row to exactly one nonempty support;
  - evaluated diagonal and ECORR coefficient arrays have their expected static
    shapes.
- Keep `validate_evaluation()` and dense covariance oracles as explicit eager
  acceptance tools, outside the differentiable likelihood path.
- Remove the unused ECORR coefficient-ownership probe and its retained
  `ecorr_parameter_index_by_coefficient` metadata, along with separately stored
  ECORR parameter names, clock-translation metadata, convention booleans, and
  the alternate `evaluate(validate=...)` mode.

**Result:** canonical scientific data is validated once by `TimingDataset`; the
adapter checks only its local clock transformation and the minimum untyped
Discovery contracts needed before compacting or consuming those outputs.

### Ordinary array ownership

**Status:** Completed on 2026-08-18.

- Use normal writable NumPy copies owned by the canonical dataset instead of
  bytes-backed read-only arrays.
- Remove `_immutable*` and `_readonly*` helpers, manual
  `np.frombuffer(array.tobytes(), ...)` protection, and tests whose only purpose
  was to prove that arrays could not be made writable.
- Copy external arrays where ownership, dtype, shape, or memory layout requires
  it; downstream typed collaborators trust the canonical object rather than
  copying it again.
- Keep scientific validation, unit and shape checks, covariance checks, and
  tests for values and transformation-owned row ordering.

### Timing-block validation ownership

**Status:** Completed on 2026-08-18.

- Require `TimingDataset`, `DiscoveryMeasurementAdapter`, and
  `DiscoveryMeasurementEvaluation` at the internal boundaries.
- Trust dataset and Discovery checks already owned upstream; do not repeat their
  finiteness, positivity, shape, backend, ECORR-partition, symmetry, or SPD
  validation inside block construction.
- Retain checks introduced by this transformation: ordered row alignment,
  union/group membership, finite and strictly increasing weighted block times,
  complete row permutation, ECORR support containment, response padding shape,
  compact-covariance oracle equality, and inert padded channels.
- Remove the unused one-shot `build_timing_measurement_blocks()` wrapper,
  configurable `phase_state_index`, implicit `validate=` mode, and test-only
  immutability scaffolding. The canonical physical phase remains state column 0.
- Keep evaluated padded tensors and the explicit covariance-oracle view in
  `TimingMeasurementBlocks`; keep fixed grouping and dataset metadata only on
  `TimingMeasurementBlockLayout` instead of copying it into every evaluation.

### Repository-wide trust and dead-API cleanup

**Status:** Completed on 2026-08-18.

- Type canonical internal collaborators instead of accepting arbitrary duck-typed
  objects, and remove downstream revalidation of already typed `RunConfig`,
  `TimingDataset`, and `HybridLikelihood` objects.
- Preserve exact nonblank pulsar and backend identifiers; validate them without
  silently stripping or normalizing their values.
- Return ordinary newly constructed dictionaries from registry/config accessors
  rather than wrapping disposable copies in `MappingProxyType`.
- Keep `KalmanFilterStandard.get_likelihood()` and `run_pkf()`. Remove the unused
  `get_states()` alias, unused device-transfer mode, unused timing-model dimension
  attributes, and duplicate local JAX-x64 configuration.
- At the retained standalone Kalman boundary, check exact static tensor shapes
  and realized observation dimensions before reshaping. At the untyped Discovery
  linear-model boundary, check only the returned design-matrix and coefficient-
  covariance shapes; do not duplicate numerical value or SPD checks in the
  traced likelihood.

### Timing-block layout representation

**Status:** Completed on 2026-08-21.

- Keep `row_indices_by_block` and `_padded_row_index`; they directly contain
  canonical dataset array positions.
- Keep the KF-facing `obs_dim_by_epoch` name, but document explicitly that each
  entry describes a final physical measurement block, which can join multiple
  Discovery global epochs through the union with backend-specific ECORR
  connectivity.
- Make `TimingMeasurementBlockLayout` a frozen dataclass because no production
  consumer rebinds its fields and rebinding source fields after construction
  would desynchronize its padded caches. This is deliberately shallow:
  repository-owned NumPy arrays retain ordinary ownership rather than gaining
  deep read-only wrappers.
- Remove the unused retained `backend_flags_by_block` field, its test, and its
  benchmark-memory accounting. Backend information remains owned by
  `TimingDataset` and the Discovery measurement adapter.
- Remove the shape-derived `_padded_identity` cache and construct the small
  identity directly while evaluating the padded covariance.
- Keep the stored `n_rows` field as a convenient layout quantity. The canonical
  builder sets it directly from `TimingDataset.n_rows`.
- Require callers to pass `n_states` explicitly to `evaluate()`, without a
  default or a lossy integer coercion. The canonical likelihood supplies its
  physical model's integer `N_STATES` constant.
- Retain `residual_s_by_block`. Store the fixed reference angular frequency once
  as the `TimingDataset.omega_ref_rad_s` scalar instead of repeating it per row
  or block.
- Make the eager acceptance validator compare output cardinality and tensor
  shapes with the fixed layout, and compare each complete padded covariance
  with its realized diagonal-plus-ECORR block and identity padding. This catches
  both truncated outputs and covariance between two nominally inert channels.
- Keep the connected-component block policy and the fixed v1 convention of one
  physical state at one weighted time per block. The possible equivalence with
  smaller sequential updates for block-diagonal measurement covariance is
  recorded in `DEFERRED-first_pass_questions.md` and is not part of this
  cleanup.
- Cover the grouping contract with regressions for a transitive ECORR bridge,
  equal weighted state times, and deliberately distinct state and SSB clocks.

### Module structure

**Status:** Completed on 2026-08-18.

- Flatten the forwarding-only `data/timing.py` and `simulation/timing.py`
  packages to top-level `timing_dataset.py` and `simulation.py` modules.
- Keep `observations/` because the planned wideband path is a genuine semantic
  sibling. Retain `timing_blocks.py` as shared block representation/evaluation
  until the wideband builder's scientific contract is implemented.
- Define `psrspin.statespace` as the complete state-space formulation, not only
  the Kalman implementation. Organize it into the genuine `models/` and
  `filtering/` subpackages, and expose the supported model and filtering API
  through the root `psrspin.statespace` facade.
- Keep `models/one_component.py` and `models/two_component.py` unprefixed: they
  contain the core physical equations. Keep `filtering/_kalman_core.py` private
  because it is an implementation detail behind the public filtering API.
- Remove the singleton `numerics/` directories now that their contents have
  clear physical-model or filtering homes.
- Keep `reference`, `sampling`, `adapters`, and `statespace` as genuine
  multi-module namespaces. Use plural `sampling`; do not introduce a top-level
  `gp` namespace for an aggregate that also contains retained timing terms.
- Move the sole padding sentinel beside its only transformation as
  `timing_blocks.PADDED_VARIANCE_S2`; remove the otherwise empty `constants.py`.

### Active software identity

**Status:** Completed on 2026-08-18.

- Use `psrspin`—State-space Pulsar INference (SPIN)—as the sole active
  distribution name, Python import namespace, CLI command, private-name prefix,
  and new artifact identifier.
- Provide no `timkf` import or runtime compatibility alias. Keep
  `archive/legacy_timkf/`, committed historical benchmark results, and existing
  output artifacts unchanged as historical evidence.
- At this migration stage, treat the identity change as an explicit schema
  break: new Feather datasets, run metadata, and benchmark artifacts received
  new schema versions and `psrspin` identifiers rather than silently relabelling
  old files. Later decisions removed active Feather persistence and run metadata;
  those schemas now describe historical artifacts only.
- Benchmark schema v3 and scientific run-config schema v1 remain active.
- Rename the outer numerical namespace from `kalman/` to `statespace/`, while
  retaining precise algorithm names such as `KalmanFilterStandard` and
  `KFResult`. The later module-structure pass established `statespace` as the
  complete formulation and moved the private kernel to
  `statespace/filtering/_kalman_core.py`.
- Name the two Discovery adapters by responsibility:
  `discovery_measurement.py` owns EFAC/EQUAD/ECORR measurement covariance, while
  `discovery_linear_model.py` owns Fourier and retained timing-design terms.

### Canonical timing input and dataset persistence

**Status:** Completed on 2026-08-23.

- Use `.par` and `.tim` files through PINT as the sole configured observational
  input. Remove `FeatherInputConfig`, the Feather loading branch, and the now
  redundant `input.kind = "pint"` selector.
- Allow `RunConfig.input` to be absent only for callers that already own an
  in-memory `TimingDataset`; those callers use `assemble_runtime(config,
  dataset)`. `load_timing_dataset()` and `build_runtime()` require configured
  PINT input and fail clearly when it is absent.
- Do not persist `timing_dataset.feather` as a run artifact. Remove the complete
  Feather schema, reader, writer, validation tests, runtime artifact checks, and
  direct `pyarrow` dependency. Exact replay without PINT is not a product
  requirement.
- Snapshot only the configured top-level `.par` and `.tim` files as exact bytes
  under `inputs/`. The canonical inputs use no `INCLUDE`; do not implement a
  speculative nested-tree copier until a real workflow requires it.
- Persist `resolved_config.toml` as an output-local PINT replay recipe: its
  `.par` and top-level `.tim` paths are relative to that artifact directory and
  `output.directory = "."`.
- Do not create `inputs/` for synthetic runs assembled from an in-memory
  `TimingDataset`; their reproducibility still belongs to the simulation
  configuration and seeds.
- Treat each output directory as one trusted run workspace. Remove dataset and
  configuration fingerprints, the outer resume identity, run-directory lock,
  staged artifact plan, and `run_metadata.json`; the user must not repurpose a
  directory or run concurrent writers into it.
- Keep jaxns checkpoint/resume behavior and its native sampler-compatibility
  checks. Use one small shared atomic-destination context manager for checkpoint,
  nested-result, and final-artifact publication; do not wrap it in one-off text
  or artifact-planning helpers.
- Remove the unused custom `run_identity` field and bump the checkpoint metadata
  schema from v2 to v3. Existing v2 checkpoints are deliberately incompatible;
  native seed, parameter, dimension, sampler-setting, and device checks remain.
- Enforce the pinned Discovery revision at runtime and log it together with the
  main scientific dimensions and block spans. HPC production runs can capture
  this through ordinary logging.
- Remove the now-unconsumed `ParameterRegistry.metadata()` serializer together
  with `run_metadata.json`; ownership remains directly inspectable through the
  registry entries and `owner_by_name`.
- Reproducing an observational run therefore requires PINT, the snapshotted
  `.par`/`.tim` inputs, and the recorded environment; reproducing a synthetic
  run requires its simulation configuration and seeds rather than a private
  dataset serialization format.

## Verification

- The complete default test suite passes: 201 passed and 4 intentionally
  deselected.
- The opt-in hybrid sampler checks pass: 4 passed.
- All 26 executable package doctests pass.
- Dense-versus-innovation likelihood and gradient tests remain passing.
- The `psrspin` CLI and editable distribution load successfully; no `timkf`
  import alias or executable remains in the synchronized active environment.
- The edited sources and tests compile and pass scoped whitespace checks. A
  repository-wide whitespace check still reports pre-existing Mathematica and
  manuscript whitespace outside this migration.

## Next review

- No further runtime-identity or diagnostics cleanup is pending from this pass.
  Review only the separately deferred scientific or public sampler choices below.

The completed positional-row, validation, KF-input, terminology, ownership, and
module-structure decisions remain canonical unless new scientific evidence
changes their contracts.

## Deferred: separate API or scientific decisions

### Sampler compatibility modes

**Status:** Deferred on 2026-08-18.

- `sampling/nested.py` still supports overlapping posterior-resampling modes and
  legacy string coercions; `sampling/nuts.py` still exposes both model-coordinate
  initial values and a lower-level backend initialization path.
- Simplifying those is an external research-API choice, not a safe validation
  cleanup, so review the desired public sampler surface separately.

### Diagnostic plotting range

**Status:** Deferred on 2026-08-18 for scientific review.

- `diagnostics/plots.py` currently uses posterior extrema when explicit prior
  support is absent. Decide whether that quantity should be renamed as a plot
  range or whether callers must supply the actual registry prior bounds before
  changing paper-facing plots.

### Wideband measurement ownership

**Status:** Deferred on 2026-08-18 for scientific review.

- The future wideband physical-state path will use one scalar TOA row per epoch,
  rather than the current multi-row narrowband/ECORR block policy.
- Explicitly decide where the independent PINT `pp_dm`/`pp_dme` measurement and
  its units/design terms are modeled; one physical TOA row must not silently
  discard that information.
- Explicitly decide whether singleton-epoch ECORR is omitted, rejected, or
  retained as diagonal variance before implementing `observations/wideband.py`.
