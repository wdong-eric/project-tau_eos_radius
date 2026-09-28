# Rust numerical core: implementation handoff

## Current checkpoint — 2026-09-15

The supplied-dynamics whitening slice is implemented and compared with JAX and dense Cholesky. The next stage is Rust-native two-component dynamics. Its module declaration exists, but `rust_core/src/state_space_models/two_component.rs` is still empty. Resume with the small parameter-representation slice below; do not restart whitening or treat the physical model as already ported.

- Development worktree: `/Users/Eric.Dong/Downloads/project-tau_eos_radius-rust`, branch `rust-core`.
- Current HEAD: `6ac09b5c259b95e1ec316229f3f061d3a22a5f9b`, `feat(rust-core): expose rust whitening to python via PyO3`.
- Original Python scientific reference: `37179a2a19d507e205255132db825ecaf2093c07`, `feat(psrspin): allow a shifted state coordinates: opt-in (phic, omgc, x_s * delta_lag) coordinates`.
- This worktree now has its own `.venv`: Python 3.11.9, editable `psrspin` resolves to this worktree, and importing `psrspin` enables JAX x64. The optional `psrspin_core` extension is installed separately.
- Original checkout: `/Users/Eric.Dong/Downloads/project-tau_eos_radius`. Use it only as a read-only reference. Its earlier branch/status snapshot is not a current assertion. This worktree has no local `AGENTS.md`; read current conversation instructions and the original checkout's `AGENTS.md` for guidance.
- At the start of this documentation update, the index contained this handoff, the draft benchmark, the `lib.rs` model-module declaration, and the empty two-component file. The whitening/binding/test changes listed below are committed. This handoff update does not stage or commit anything; refresh `git status` before acting on the snapshot.

Historical profiling inputs may be read from the original directory, with fresh results written only under the Rust worktree. Do not assume an example TOML is ready for real-data execution.

## Collaboration mode and accepted implementation decisions

- Continue in **code-guide mode**: Eric is the primary author. Inspect the exact live files after each "done", run the smallest meaningful check, explain any correction, then give one small dependency-ordered slice. Do not edit implementation files unless he explicitly delegates that work. The earlier delegation covered the benchmark; this handoff update was separately authorized.
- Explain unfamiliar Rust/PyO3 syntax with concrete shapes and examples. Prefer existing functions, notation, and minimal APIs; avoid broad validation or abstractions without a demonstrated need.
- The old `rusty_kf`/`rust_kf` draft directory was removed intentionally. If old pieces are copied back, evaluate and improve them against the current goal; they are not an immutable compatibility requirement.
- Keep `StateMoments` and `StateTransition` in `kalman.rs`, and `EpochObservation` in `observation.rs`. Pure numerical helpers live in `kalman.rs`; public methods orchestrate filtering. `predict_state` and `predict_covariance` are `pub(crate)` so the dense reference can reuse them. That reuse is accepted, with helper tests and hand-computed dense moments retained; do not repeatedly demand duplicated propagation equations.
- The dense builder borrows validated `EpochObservation` objects, even though its equations use only `H`, `R`, and row counts. It trusts constructor-owned shape invariants. Borrowing does not copy the unused observations/design.
- The first observation uses `(x0, P0)` at that epoch. Callers supply exactly `E - 1` transitions; the Rust loop internally prepends identity evolution with zero drive and process covariance.
- Filtering returns innovations/Cholesky factors or whitening outputs. Gaussian likelihood accumulation can live in the caller's epoch loop, outside the Kalman step; proper/flat coefficient marginalization remains a later complete-likelihood responsibility.
- A separate numerical no-design whitening case was explicitly deferred by Eric. Zero-column design is accepted by the observation constructor and tested there; do not claim full no-design whitening parity, or reopen that optional test as a blocker without new evidence.
- Benchmark and Python binding use **three latent states**, matching the physical model. The Rust core itself remains generic over state dimension and scalar type.

## Completed stages and present implementation

| Stage | State and evidence |
|---|---|
| Native filtering and innovation whitening | Committed in `12eb176`. Actual variable-size observation blocks, design propagation, packed outputs, Joseph covariance update, and returned numerical errors. |
| Dense unconditional observation moments | Committed in `2e1f073`. Complete mean/covariance across real rows, including cross-epoch covariance; checked against hand-computed moments and native whitening. |
| Synthetic Rust timing example | `rust_core/examples/benchmark_whitening.rs` exists as a staged draft. Three states, two observations per epoch, two design columns. Exact benchmark details remain open to refinement. |
| Optional Python binding | Committed in `6ac09b5`. PyO3/NumPy conversions, shape checks, `ValueError` translation, and `psrspin_core.run_whitening`. |
| Persistent Python comparison | Also in `6ac09b5`. Three-state fixture; JAX versus realized dense Cholesky and Rust versus JAX compare all three whitening outputs. |
| Native two-component model | Module declared in staged `lib.rs`; source file empty. Parameter representation was proposed but has not been implemented. |

The matrix implementation uses `nalgebra` 0.35.0 with fixed-size state matrices and dynamic observation/design dimensions. Storage aliases use `Scalar` where required; arithmetic uses `RealField`. The toolchain checked at this checkpoint is `rustc 1.97.1`, Rust edition 2024. Keep this working numerical-library choice for the current stages.

The binding uses optional `pyo3` 0.29.2 and `numpy` 0.29 behind Cargo feature `python`. `rust_core/pyproject.toml` selects Maturin and enables that feature; the root Python build backend is unchanged. Cargo package name is `psrspin-core`, but `[lib] name = "psrspin_core"` is required for the Python module name, with crate types `rlib` and `cdylib`. Omitting that library name previously caused Maturin's minus-sign module-name error.

No differentiation backend, complete parameter gradient, or JAX-native integration has been implemented. The scalar-generic code preserves room to explore differentiation; `RealField` alone does not establish compatibility or correct derivatives through every operation. Validate the derivative mechanism and parameter-coordinate contract before claiming a value-and-gradient evaluator. There is no AD dependency in the current manifest.

### Current numerical interfaces

- `EpochObservation::new(y, h, r, design)` validates nonempty rows and compatible observation shapes.
- `StateTransition::new(f, q, b)` stores one between-epoch transition. `StateTransition::identity()` supports the first-epoch convention.
- `KalmanFilter::run_whitening(self, epochs, transitions)` consumes a fresh filter and returns `Result<(z, design, logdet), String>`. It validates sequence length and common design-column count, packs successive real rows, and adds epoch context to failures. Cholesky/solve failures are returned rather than panicking.
- `reference::materialize_state_space_observation_moments(x0, p0, transitions, epochs)` returns unconditional observation mean and covariance over realized rows. It is a numerical reference, not the production whitening path.
- `likelihood.rs::log_likelihood` is only an `f64` Gaussian vector calculation given a covariance Cholesky factor. It is not the complete hybrid/proper/flat marginalized likelihood.

Python entry point:

```python
z, whitened_design, logdet = psrspin_core.run_whitening(
    x0, p0, transitions, epochs
)
```

| Argument/output | Contract |
|---|---|
| `x0`, `p0` | NumPy `float64`, shapes `(3,)`, `(3, 3)` |
| `transitions` | List of `E - 1` tuples `(F, Q, b)`, shapes `(3, 3)`, `(3, 3)`, `(3,)` |
| `epochs` | List of `E` tuples `(y, H, R, design)`, shapes `(m_i,)`, `(m_i, 3)`, `(m_i, m_i)`, `(m_i, K)` |
| Outputs | NumPy `float64` arrays `(N,)`, `(N, K)`, and scalar `logdet`, with `N = sum(m_i)` |

The adapter copies NumPy inputs into Rust-owned storage by logical indices, so it handles NumPy memory layouts without assuming nalgebra's column order. The output design is also copied by indices to preserve row/column meaning. Core errors become Python `ValueError`. This is a supplied-dynamics comparison boundary with conversion/allocation overhead on each call, not yet the eventual prepared-likelihood interface.

The persistent fixture in `tests/test_skf_innov_whitening.py` has five epochs with block sizes `[1, 2, 1, 2, 1]`, seven realized observations, three states and three design columns, nonzero initial mean/covariance, deterministic drives, and correlated process/measurement covariance. The Rust test converts JAX arrays to NumPy, crops both axes of each `R` block, and selects realized rows from the padded JAX outputs. It asserts packed output shapes and compares residuals, design and log determinant at `rtol=atol=1e-10`. Its optional import is inside the Rust test, so missing native installation does not skip the pure-Python references.

### Benchmark status

The draft example checks numerical agreement outside timing, warms both routes, calibrates batches independently, and reports median microseconds per complete whitening evaluation. Every dense evaluation rebuilds unconditional moments, Cholesky, solves and determinant; every KF evaluation starts from the initial state. Setup is excluded; output allocation/drop is included. It uses synthetic dynamics and uniform blocks, not physical two-component dynamics or a full likelihood/gradient. No universal crossover or production speedup has been established.

`clap` 4.6.6 with `derive` is already a dev-dependency, but the example still uses its original manual argument parser. Converting that parser and incorporating physical models can wait until the benchmark is revisited. Do not add timing assertions to correctness tests or treat a tiny dense-matrix timing advantage as a KF correctness failure.

```bash
cargo run --release --manifest-path rust_core/Cargo.toml --example benchmark_whitening -- 1 16 64 256
```

## Accepted direction

The motivation is to process actual variable-size measurement blocks without JAX padding, with explicit control over allocations and numerical operations. A language change alone is not evidence of a speedup.

The target core owns the complete repeated likelihood evaluation and its parameter gradient: physical dynamics and initial state, parameter-dependent noise and coefficient covariance, any parameter-dependent design scaling, innovation whitening, proper and improper-flat marginalization, determinants, and Gaussian normalization. The implementation should eventually accept prepared fixed data plus parameters and return a scalar likelihood or likelihood plus parameter gradient.

Keep Python/PINT/Discovery for scientific input preparation, fixed timing linearization, model selection, grouping metadata, and fixed unwhitened bases. Keep parameter priors, sampler coordinate transforms/Jacobians, sampling, adaptation, persistence, and diagnostics outside the Rust core initially. In particular, the GP coefficient prior inside the marginalized likelihood is distinct from the sampler's prior over physical/noise parameters.

Sampling migration is deferred until the native value-and-gradient evaluator is correct and benchmarked. Preserving NumPyro will require a JAX-compatible native operation and differentiation rules; an ordinary Python binding alone does not supply those. JAXNS also requires JAX-compatible execution. Decide the derivative and integration strategy early, but do not implement a new sampler as part of the first milestone.

The conceptual interface discussed was `prepare_likelihood(prepared_data, model_specification)` once, then `log_likelihood(theta)` or `value_and_grad(theta)`. These are design sketches, not mandated public names or a request for a generic backend framework. Keep the production JAX path available as a reference throughout the experiment.

## Fixed and variable design quantities

- Retained PINT timing, DM, and achromatic Fourier design matrices are fixed for a prepared dataset and selected model. Construct and transfer them once.
- DM amplitude and temporal PSD slope remain sampled. They change `Phi_DM(A, gamma)` in `C_DM = T_DM Phi_DM T_DM.T`, not the fixed `T_DM`.
- The DM radio-frequency scaling is `(nu_ref / nu_i)^2`. Its exponent 2 is distinct from the sampled temporal PSD slope `gamma`.
- For a free chromatic exponent, cache the underlying Fourier matrix and observing-frequency ratios; apply `(nu_ref / nu_i)^alpha` in the repeated evaluator, including its parameter derivative.
- Every design column must still be whitened using the current physical and measurement covariance. A fixed unwhitened basis does not imply a fixed whitened basis.
- Preserve the pinned Discovery normalization, coefficient ordering, frequency grid, exact parameter names, and EQUAD convention when porting any calculations it currently supplies. Preparation ownership need not dictate the language executing a repeated formula.

## Updated two-component contract

Read `src/psrspin/ARCHITECTURE.md`, `statespace/models/two_component.py`, `statespace/models/models.py`, and `config.py` at the reference commit. Older discussions mentioning `make_KFmats_FQB_2C_xi3` are obsolete: there are now explicit coordinate-named builders.

- `physical.state_coordinates="phic_omgc_omgs"` remains the default. It uses `(delta_phi_c, delta_omega_c, delta_omega_s)` and requires fixed equilibrium `lag`.
- `"phic_omgc_xsdlag"` uses `(delta_phi_c, delta_omega_c, a)`, where `a = x_s * (lag - delta_omega_c + delta_omega_s)`. This mode omits equilibrium `lag` from its required parameters.
- `x_s = ratio / (1 + ratio)`. The physical initial departure remains `delta_lag_0` in both representations; the new third initial mean is `x_s * delta_lag_0`. Do not reinterpret the prior as a prior directly on `a`.
- Explicit, stationary-marginalized, and scaled-stationary-marginalized initial departure modes remain distinct. The variance multiplier is distinct from coordinate scaling by `x_s`.
- The scaled stationary variance has a direct, numerically stable implementation. Preserve it instead of forming an overflowing unscaled variance and multiplying afterward.
- Flat phase/common-spin/spin-down responses have zero third row in scaled-departure coordinates. Their observed polynomial design remains the same. Do not also put these flat-prior degrees of freedom into `P0`.
- Preserve the small-`dt/tau` transition and covariance formulas, their Taylor branches, correlated process noise, and supported limiting behavior. Do not silently choose a different coordinate system for an existing configuration.

## Scientific invariants for removing padding

Use packed real rows with explicit block offsets or another comparably simple representation. Preserve the existing block partition, chronological order, row alignment, and ECORR support relationships. Removing padding does not authorize averaging TOAs, changing the one-state-per-block convention, or breaking correlated blocks into independent observations.

Preserve the first-epoch initialization convention, the observation sign and seconds/radians conversion, deterministic means, physical parameter ownership, proper coefficient covariance, flat-prior normalization convention, and realized observation count. Whiten both residuals and every design column through the same filter. Do not construct a global whitening matrix, or replace the globally transformed GP covariance with epoch-local corrections.

Start with the existing stable Cholesky/solve operations on actual block sizes. Treat further covariance-structure optimizations or streamed sufficient statistics as later measured changes, not prerequisites. Retain independent dense and Van Loan references. Validate numerical agreement with asserted tolerances, not printed differences or successful sampler startup.

## Remaining stages and immediate next slice

The reference environment, numerical-library choice, and agreed synthetic whitening comparison are established. Continue in this order:

1. **Rust-native two-component model — next.** Build the common parameter representation, stable scalar kernels, coordinate-specific `F`, `Q`, and `b`, then initial moments and stationary variances. Preserve both supported coordinate systems and compare with the existing Python and independent Van Loan/noise-integral references. Feed native model outputs into the already-working whitening core.
2. **Complete likelihood.** Compose whitening with proper GP/timing coefficient marginalization and improper-flat columns, preserving all normalization terms. Move the remaining parameter-dependent noise/design evaluation into the core to reach the accepted boundary. Validate pure-KF and hybrid cases and the existing initial-state/flat-timing modes.
3. **Complete parameter gradient.** Establish a working differentiation mechanism, then validate derivatives through every parameter-dependent contribution, including initialization and basis scaling. Compare with JAX/dense gradients and independent directional checks over scientifically relevant parameter regimes. Account for likelihood-coordinate derivatives separately from sampler transformations and priors; resolve scalar/backend compatibility early enough to inform the model port.
4. **Performance and sampler integration.** Benchmark setup, warm likelihood, warm value-and-gradient, and memory separately with identical data, precision, model, parameters, and block structure. Include binding overhead in end-to-end evaluator timing and compare heterogeneous real-block shapes. Only then integrate with the existing sampler and assess effective samples per second and convergence before considering a native sampler. Current work is CPU-based; accelerator support has not been promised.

The **last proposed code-guide slice, not yet implemented**, is:

- In `rust_core/src/state_space_models/two_component.rs`, add `TwoComponentParamSet<T>` with public `ratio`, `q_xitot`, and `p_xic` fields, following the canonical Python representation. `#[derive(Debug, Clone)]` is sufficient; no constructor or extra validation layer was requested.
- Add methods under `impl<T: RealField> TwoComponentParamSet<T>`. The fields alone do not need an arithmetic bound. Methods borrow `&self`, use `T::one()`, and clone scalar fields when needed rather than imposing `Copy`.
- Implement `x_c = 1 / (1 + ratio)`, `x_s = ratio / (1 + ratio)`, `q_xic = q_xitot * p_xic`, and `q_xis = q_xitot * (1 - p_xic)`. Preserve the direct `x_s` formula instead of `1 - x_c`, which loses precision for tiny ratios.
- The inline `pub mod state_space_models { pub mod two_component; }` declaration is already present in `lib.rs`; inspect it rather than adding it twice. Check this slice with `cargo check --manifest-path rust_core/Cargo.toml --locked --offline`.

After reviewing those methods, guide the shared `_transition_kernels_2C` port from `src/psrspin/statespace/models/two_component.py`: `u = dt / tau`, decay, relaxation using `expm1`, and integrated relaxation with the existing small-`u` Taylor branch. Preserve the Python thresholds and coefficients, including the separate wider Taylor interval needed later by the process-covariance kernel. Do not replace stable formulas with subtractive equivalents or silently change physical coordinates.

These are stages of one target, not separate permanent execution modes. Keep changes scoped to the Rust worktree, preserve the existing scientific interfaces, use small reviewable commits, and follow a concise dependency-ordered plan. Ask about choices that materially change scientific meaning; make routine implementation choices from evidence without repeated permission requests. No extra agents are requested by this handoff.

## Source and verification map

| Responsibility | Current source / reference |
|---|---|
| Rust filter, state moments/transitions, packed whitening | `rust_core/src/kalman.rs` |
| Rust observation shape boundary | `rust_core/src/observation.rs` |
| Rust unconditional dense reference | `rust_core/src/reference.rs` |
| Optional NumPy/PyO3 boundary | `rust_core/src/python.rs`, `rust_core/pyproject.toml`, `rust_core/Cargo.toml` |
| Persistent Rust/JAX/dense comparison | `tests/test_skf_innov_whitening.py` |
| Next Rust model file, currently empty | `rust_core/src/state_space_models/two_component.rs` |
| Hybrid composition and flat projection | `src/psrspin/hybrid.py` |
| Innovation whitening and Kalman updates | `src/psrspin/statespace/filtering/whitening.py`, `_kalman_core.py`, `kalman.py` |
| Observation layout, full measurement covariance | `src/psrspin/observations/timing_blocks.py`, `measurement_noise.py` |
| Fixed/variable bases and coefficient covariance | `src/psrspin/observations/design.py` |
| Physical dynamics and initialization | `src/psrspin/statespace/models/two_component.py`, `models.py` |
| Independent covariance / likelihood references | `src/psrspin/reference/dense_likelihood.py`, `two_component_van_loan.py` |
| Parameter priors and sampler boundary | `src/psrspin/parameters.py`, `inference/nuts.py`, `inference/nested.py` |
| Existing timing harness | `scripts/benchmark_kf_runtime.py`, `benchmark/README.md` |

## Verification record and reproducible commands

During this handoff update, from the Rust worktree:

```bash
.venv/bin/python -m pytest -q tests/test_two_component_numerics.py tests/test_two_component_van_loan.py tests/test_timing_models.py tests/test_skf_innov_whitening.py tests/test_hybrid_likelihood.py -rs
# 166 passed in 21.95s; no skips, including the installed Rust extension test.

cargo test --manifest-path rust_core/Cargo.toml --lib --locked --offline --target-dir /private/tmp/psrspin-rust-binding-check
# 5 passed: prediction, epoch observation construction, per-epoch whitening,
# single-epoch run, and multi-epoch whitening versus dense moments.
```

Earlier in this same session, a fresh Maturin wheel built from the Rust sources was explicitly imported from a temporary extraction directory, and `tests/test_skf_innov_whitening.py` passed all **3 tests** in 1.32s. This separately checked the current binding rather than relying only on an older installed binary. The three persistent tests are JAX/dense agreement, dense exclusion of padded rows, and Rust/JAX agreement at `1e-10`.

An additional temporary binding check exercised a two-epoch, three-state case with Fortran-layout and reversed-stride arrays, compared all outputs with NumPy dense Cholesky at `1e-12`, and checked that a wrong-length `x0` raises `ValueError`. That check was not added as a persistent test; distinguish it from the committed coverage.

These are focused numerical and implementation checks, not full-repository validation, physical recovery/convergence evidence, or production performance results. Do not repeat all checks merely to start the next small slice; select checks for the code actually changed.

For the existing environment, the focused comparison command is:

```bash
.venv/bin/python -m pytest -q tests/test_skf_innov_whitening.py -rs
# Expect 3 passed with the native extension available, not 2 passed + 1 skipped.
```

For a new environment only, establish this worktree's Python installation with `uv sync --locked`, then install the optional native package. To rebuild the installed binding after Rust edits:

```bash
uv pip install --python .venv/bin/python --reinstall --no-deps -e ./rust_core
.venv/bin/python -c "import psrspin_core; print(psrspin_core.__file__); print(psrspin_core.run_whitening)"
```

Use the explicit `.venv/bin/python` for comparison tests so an automatic environment sync does not remove the separately installed extension. If testing without modifying that environment, build a Maturin wheel and explicitly import its temporary extraction ahead of site-packages:

```bash
maturin build --manifest-path rust_core/Cargo.toml --features python --interpreter .venv/bin/python --locked --offline --out /private/tmp/psrspin-binding-review-wheels --target-dir /private/tmp/psrspin-rust-binding-runtime
```

`maturin` must be available as an executable for that alternative; the session used a cached Maturin 1.15.0 executable from uv's build environment. Sandbox restrictions previously blocked uv's default cache write, so the temporary-wheel route was used for verification. Use writable cache/build locations when needed; offline commands require cached dependencies. Give any modified scratch crate its own target directory to avoid mistaking cached scratch test binaries for live-source verification.

Eric uses VS Code. If inlay hints disappear only in the feature-gated `python.rs`, the prior diagnosis was rust-analyzer running with no Cargo features. Enable `"rust-analyzer.cargo.features": ["python"]` in workspace settings and restart rust-analyzer. This was suggested, not automatically written into the repository.

Inspect failures before assuming they were introduced by Rust. `tests/test_observations_design.py`, `test_observations_measurement_noise.py`, and `test_timing_blocks_scaling.py` protect adapter conventions as those pieces are ported. Run `uv run mypy` when changing the configured Python boundaries, and focused Rust tests for native changes. Keep scientific recovery/convergence checks distinct from implementation comparisons and performance timing.

The historical real-config profiler and JSONs under the original checkout's `profiling/` predate the coordinate update. They are useful context, not verified timings for this baseline; check compatibility before reusing that harness. Never silently relax precision or change the scientific configuration to obtain a timing.

## Suggested opening request for the next chat

> Work in `/Users/Eric.Dong/Downloads/project-tau_eos_radius-rust` on `rust-core`. Read `HANDOFF-rust-core.md` and the applicable repository guidance, then inspect the live files and Git status. Continue in code-guide mode: I remain the primary author, and you review each update and give one small next slice. Supplied-dynamics whitening, the optional PyO3 binding, and the Rust/JAX/dense comparison are already working. We are about to start the Rust-native two-component model; its module is declared but its file was empty at handoff. Start with the proposed `TwoComponentParamSet<T>` slice, or review it if I have since written it, then move to stable transition kernels. Preserve both physical coordinate contracts and the complete-likelihood/value-and-gradient goal. Treat copied old drafts as revisable, preserve staged work, and do not restart completed stages or implement the whole model for me unless I ask.
