# Historical performance benchmarks

Result-artifact links point to files tracked in this repository. Historical
artifacts that are not tracked are identified by filename only and are not
distributed with a checkout. Where the original raw files are unavailable,
this is noted alongside the summary.

These notes preserve measurements and experiment descriptions recorded before the
2026-11-15 binding cleanup. Commands and APIs below describe those historical
revisions, including retired prepared bindings and profiling drivers; recover
the corresponding source from Git history to reproduce them. They are not
instructions for the current checkout. See [README.md](README.md) for current
entry points. Recorded numbers have not been remeasured during cleanup.

## Rust versus JAX whitening

`scripts/benchmark_rust_jax.py` (historical `scripts/benchmark_rust_jax.py`) compares
Rust's ordinary and prepared Python APIs with compiled JAX `innovation_whiten`
on **CPU, float64**, using identical supplied dynamics and observation data.
This is a small numerical/API benchmark. It also profiles the binding and runs
a changing-parameter noise slice including necessary array preparation. A second
parameter workload rebuilds the full two-component dynamics in each Rust/JAX
evaluation. Neither workload includes GP marginalization, a complete likelihood,
gradients, or a sampler. The separate [gradient benchmark](#whitening-gradients-2026-10-28)
adds scalar objectives and all five parameter derivatives.
The [full-likelihood benchmark](#full-likelihood-and-nuts-configured-runtimes)
measures canonical marginalization and NumPyro NUTS with JAX, Rust callback and
Rust FFI whitening.

First build the extension in **release** mode into this checkout's environment:

```bash
VIRTUAL_ENV="$PWD/.venv" uv tool run maturin develop --release \
  --manifest-path rust_core/Cargo.toml
```

Then run the full sweep or select a few named cases:

```bash
.venv/bin/python scripts/benchmark_rust_jax.py \
  --output benchmark/results/rust-jax-MACHINE.json

.venv/bin/python scripts/benchmark_rust_jax.py \
  --cases tiny baseline uneven_blocks long --repeat 51 --warmups 5 \
  --output benchmark/results/rust-jax-MACHINE-selected.json

.venv/bin/python -m pytest tests/test_benchmark_rust_jax.py \
  tests/test_skf_innov_whitening.py -q
```

Existing output files are never overwritten. Tests that need the optional Rust
extension skip if it is unavailable; the benchmark itself fails with build
instructions. An already installed extension is not proof of a release build:
rebuild before measuring. The artifact records the loaded binary's path and
SHA-256, script SHA-256, Git state, compiler/runtime versions, and device.

The baseline has 1,024 observations, blocks of four, and 16 design columns.
Except for the combined tiny smoke case and the two pulsar-dimension cases,
each named scenario changes one baseline setting:

| Cases | Change from baseline |
| --- | --- |
| `tiny` | 16 observations, scalar blocks, zero design columns |
| `short`, `long` | 128 or 8,192 observations |
| `scalar_blocks`, `wide_blocks` | Blocks of 1 or 16 at fixed observation count |
| `uneven_blocks` | Repeated block sizes `(1, 1, 2, 12)`; same observations and epochs as baseline, 66.7% padded rows in JAX |
| `no_design`, `many_columns` | 0 or 128 design columns |
| `original_coordinates` | `phic_omgc_omgs` instead of `phic_omgc_xsdlag` |
| `weak_process`, `strong_process` | Process intensity multiplied by 0.001 or 1,000 |
| `j0437_dimensions`, `j0740_dimensions` | Observation counts, ordered block sizes and total design-column counts matched to the local prepared pulsars; all numerical values remain synthetic |

All cases use the existing two-component model, stationary initial departure
variance, irregular cadence across ten reference tau, nonzero residuals and initial mean,
and unequal white variances plus correlated noise within each block. The design
contains synthetic Fourier responses, without a coefficient prior. Changing the
observation count also changes cadence; changing the block size at fixed
observation count changes the number of epochs. These are controlled synthetic
workloads, not a real-data or posterior-recovery study.

Five routes are timed separately:

- **Rust views:** tuples contain slices of shared NumPy buffers, as in the
  existing Rust/JAX parity test.
- **Rust owned:** the same numerical inputs are copied into independent,
  contiguous NumPy arrays during setup. This exposes how input storage affects
  the current binding. It still copies inputs into Rust storage on every call.
- **Rust prepared:** fixed inputs are copied into Rust once. Each call copies
  complete `P0/Q/R` replacements into reusable native buffers and runs a fresh
  filter. Warm timings still include covariance transfers and NumPy outputs.
- **Rust native noise:** the prepared object also retains immutable `P0/Q/R`
  templates. Python passes two variance multipliers; Rust constructs the current
  covariances in its reusable buffers before running the same fresh filter.
- **JAX:** all numerical arrays are dynamic JIT arguments already resident on
  the CPU device. Every returned array is synchronized. It retains padded
  outputs, whereas Rust returns packed rows; packing JAX outputs is outside
  timing, as the production JAX path consumes padded arrays.

All Rust routes include the Python binding, validation, filtering, output
allocations, and NumPy outputs. Warm timings exclude one-time data setup;
parameter-evaluation timings include the preparation needed when sampled noise
parameters change. `common_setup_s` records shared synthetic data/design and
physical dynamics construction. `preparation_s` records each backend's one-time
data preparation, including initial Python copies, Rust cache construction, or
JAX transfers and synchronization. JAX lowering, compilation and first call
are recorded separately. The persistent JAX compilation cache
is disabled; per-case compilation is measured within one process, not as a
fresh-interpreter startup benchmark. Rust build time is excluded.

Before timing every case, all Rust routes must match JAX's residuals, design
responses, and log determinant at `rtol=atol=1e-10`. Small tests also compare
against the dense observation-covariance Cholesky oracle, check padding and
coordinate equivalence, and verify that changed dynamics affect the compiled
result. These checks protect numerical equivalence, not performance rankings.

Warm calls rotate backend order and save every sample, median, and p10/p90 in
milliseconds per complete whitening call. `jax_over_rust_owned > 1` in the JSON
means Rust with owned inputs was faster. Use spreads alongside ratios; close or overlapping timings
are not evidence of a meaningful speed difference. Keep the machine otherwise
idle when measuring. GPU execution and native Rust gradients are outside this
benchmark's scope.

### Binding profile and parameter evaluations (schema v6)

`rust_core/src/python.rs::_profile_whitening` explicitly invokes the same initial
argument extraction used by `run_whitening`, then reuses its input conversion,
core, and output conversion. Transitions and epochs initially contain only
Python object references; their NumPy arrays are borrowed, copied, and released
one item at a time inside the conversion loops. This is a private diagnostic entry point. The
normal entry point has no timers, and its total timings are measured separately
from the instrumented calls. JSON `binding_profiles` contains:

| Phase | Included work |
| --- | --- |
| `extract` | Initial-state borrows and Python container references, without epoch/transition array borrows |
| `copy_to_rust` | Per-item array extraction, read-borrow acquisition, shape checks, nalgebra allocations/copies, and borrow release |
| `construct_covariances` | Native-noise route only: validate two multipliers and scale original `P0/Q/R` into reusable buffers |
| `construct_dynamics` | Full-dynamics route only: validate five parameters, rebuild `F/Q/B/x0/P0`, and scale `R` |
| `core` | Directly timed `KalmanFilter.run_whitening`, including its output allocations |
| `output_to_numpy` | NumPy result allocation/conversion and native result disposal |
| `drop_inputs` | Disposal of native transition/epoch inputs |
| `wrapper_and_timers` | Remaining call, timing, reporting, and NumPy output disposal overhead |
| `native_total` | Directly measured filtering core plus native covariance or dynamics construction, when present |
| `binding_total` | Profiled wall time minus `native_total` |

Thus core time is measured directly, not estimated by subtracting a separate
microbenchmark. Phase timings are separate samples from the uninstrumented API
totals; medians of phases need not sum exactly to a median total. The shared
conversion helpers preserve existing binding validation and numerical behavior.
The prepared object's private `_profile_whitening` method measures the same
phases, but `copy_to_rust` updates only `P0/Q/R` and there is no `drop_inputs`
phase: the fixed arrays and covariance buffers persist. The core routine and
output conversion are shared with the ordinary binding.
The scalar method's `_profile_whitening_scaled` measures covariance construction
separately from filtering and binding overhead. Its `extract` phase handles just
two numbers; no input NumPy arrays are borrowed. These profiles use `(1, 1)`,
while the uninstrumented sampling workload alternates both parameter points.
Before the fix (schema v2), all epoch/transition borrows were acquired in
`extract`; they now occur in `copy_to_rust`. Compare the **sum of these two
phases**, or total binding overhead, across versions. A fall in `extract` alone
would not establish an improvement. The uninstrumented API and parameter-evaluation
timing boundaries remain identical across versions.

The additional `parameter_evaluations` workload alternates two parameter points:
`(Q_xitot multiplier, measurement covariance multiplier) = (1, 1), (1.7, 0.8)`.
With tau, ratio, and component noise fraction fixed, both process covariance `Q`
and stationary initial covariance `P0` scale linearly with `Q_xitot`. The second
parameter scales each complete realized `R` block, including correlated noise.
This is an explicitly defined two-parameter slice, not independent sampling of
every physical and white-noise parameter.

The ordinary Rust route caches independent Python arrays for fixed `F`, `B`,
`x0`, `y`, `H`, and design; the prepared route owns their copies in Rust.
**Every timed matrix-input evaluation computes and allocates fresh independent
`Q`, `P0`, and `R` arrays**, constructs arguments, copies changing arrays into Rust, and
disposes of temporary arrays and returned outputs. Ordinary calls also recopy
fixed data and rebuild all epoch/transition tuples. Prepared calls pass only
the three covariance arguments; Rust reuses its input storage.
Multiplication writes directly into the new arrays, avoiding an unnecessary
extra `.copy()`. JAX performs the identical scaling and whitening inside
one compiled call, with resident base arrays and a dynamic two-element parameter
argument. Padding retains unit variance under the measurement scaling.
The `rust_native_noise` route passes the same two multipliers to Rust, which
writes scaled original covariances directly into native storage. Its timer
includes parameter unpacking, scalar extraction, native covariance construction,
filtering, NumPy output conversion and disposal. It performs no per-evaluation
NumPy covariance allocation or array transfer.
Both parameter points are checked against each other across implementations;
tests additionally compare the result with a freshly rebuilt physical model.

Since schema v4, the benchmark also saves setup-inclusive accounting under
`parameter_evaluations.lifecycle`. For each backend it adds shared fixture
construction, backend preparation, and either its first evaluation or the sum
of all measured evaluation samples (schemas v4/v5). Schema v6 charges the measured
first call followed by `repeat-1` warmed samples, so first-call overhead is
included in the sequence total as well. The amortized cost divides that total
by `repeat`. Backend preparation includes parameter-point creation and, for
JAX, their device transfer and the sampling target's lowering/compilation.
The separate fixed-input JAX compilation is not charged to the sampling route.
These totals combine measured phases; they are not separate cold-process runs.
Validation, warmups, other benchmark routes, interpreter imports, Rust build
time and final cached-object destruction are excluded. Schema v5 includes the
prepared constructor's extra original-covariance copies in both prepared routes'
setup costs; the scalar route needs no covariance-argument lists. Per-evaluation temporary
and output disposal is included. The two parameter points already reside on
the host/device during warm calls, as in the previous benchmark.

This two-parameter workload measures repeated noise evaluation at fixed dynamics.
The separate `dynamics_evaluations` workload below also varies tau, ratio and
component noise fraction. Free chromatic exponents, other parameter-dependent
design changes, full likelihoods and complete sampling runs remain outside scope.

### Full two-component dynamics and design whitening

```python
prepared = psrspin_core.PreparedTwoComponentWhitening(
    dts, epochs,  # epochs contain (y, H, R_base, design)
    state_coordinates="phic_omgc_xsdlag",
    delta_phic_0=1e-4, delta_omgc_0=1e-9,
    delta_omgc_dot=-1e-15, lag=0.0,
)
z, whitened_design, logdet = prepared.run_whitening(
    tau, ratio, Q_xitot, p_xic, measurement_covariance_multiplier,
)
```

This prepared object caches only cadence, observations, measurement-covariance
templates, design and fixed mean/drive parameters. It uses the existing Rust
two-component kernels to rebuild `F/Q/B` and `x0/P0` on every evaluation. It
supports both existing state-coordinate conventions with
`initial_delta_lag="stationary_marginalized"`: the initial departure mean is
zero and its stationary variance changes with the physical parameters.
`tau` and `dts` are in seconds, `ratio=x_s/x_c`, and `Q_xitot` is an **absolute**
total-inertia-normalized torque-noise intensity in rad²/s³, not a multiplier.
`Q_xic=Q_xitot*p_xic` and `Q_xis=Q_xitot*(1-p_xic)`.
The final argument scales the constructor's full realized `R` matrices.
Tau/ratio must be positive; intensity and measurement scale are nonnegative;
`p_xic` lies in `[0,1]`; all are finite. Singular innovations raise the existing
Cholesky error. Work buffers are overwritten from the new parameters every call.

For each of the same cases, `dynamics_evaluations` alternates the reference
point `(86400, 0.25, Q_ref, 0.4, 1)` and
`(56160, 0.8, 1.7*Q_ref, 0.7, 0.8)`, where
`Q_ref=1e-24*case.process_noise_scale`. **The observation times never change
with tau.** JAX calls its canonical physical kernels and whitening inside one
compiled target; cadence, fixed mean/drive values, observations and design are
dynamic JIT inputs. Rust receives just the five physical/noise scalars.
Both recompute the stationary initial covariance and whiten residuals and all
design columns every time. The covariance-only prepared interface cannot vary
`F`, so it is retained in the original workload rather than compared as though
it performed the same five-parameter calculation.

The common timing/accounting helper includes all per-evaluation preparation,
filtering and output costs. `backend_preparation_s` charges Rust for epoch-view
creation, fixed-data/cadence copies, R templates and transition work buffers;
JAX pays for input/point transfers, synchronization, lowering and compilation.
`lifecycle` adds shared fixture setup and reports setup plus first evaluation
and setup plus a `repeat`-evaluation sequence: the measured first call followed
by `repeat-1` warmed samples (`samples_ms[1:]`). This charges first-call overhead
once, instead of treating every evaluation as already warmed. Common fixture setup also contains
the baseline JAX dynamics used by the older benchmark routes; the totals are
shared-fixture accounting, not a minimal fresh-process startup experiment.
The separate instrumented `rust_profile` alternates both points and reports
native dynamics construction, filtering, output conversion and remaining
binding/timer overhead. Scalar extraction belongs to the latter here.

All nonzero-column cases include **design whitening**, not just residual
whitening: the filter advances its auxiliary `3 x K` design-response state and
solves for every column at every epoch. Standard cases use `K=16` (eight
sine/cosine pairs), `many_columns` uses `K=128`, and both `tiny` and `no_design`
use `K=0`. Thus the baseline returns a `1024 x 16` whitened design, long returns
`8192 x 16`, and many_columns returns `1024 x 128`. JAX keeps padded
`(n_epochs, max_block_size, K)` arrays; Rust returns packed `N x K` arrays.
Schema v6 records both shapes explicitly.

### J0437 and J0740 dimension fixtures

The two additional cases use the snapshot in
[`fixtures/pulsar_dimensions.json`](fixtures/pulsar_dimensions.json), extracted
on 2026-10-27 from the local main project's configured prepared Feather files.
It records input/config hashes, grouping/design source hashes, timing labels,
and the complete ordered block sizes. The canonical
`SpinPulsar.from_feather` / `build_timing_observation_model` path established the
block dimensions; no TOAs were cut (`ignore_first_days=0`).

| Source | N | Blocks | Max block | Timing columns | DM Fourier columns | Physical flat columns | Total K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| J0437-4715.tempo2.feather | 11637 | 2075 | 31 | 42 | 60 | 3 | 105 |
| J0740+6620.pint.jaxns.feather | 13401 | 358 | 59 | 19 | 60 | 3 | 82 |

The configs request 30 DM frequencies, hence 60 sine/cosine columns. Timing
preparation excludes `Offset/F0/F1`, and the physical model contributes those
three improper-flat responses. The counts include all columns passed to the
production whitening step. The benchmark preserves these counts and block-size
sequences, while retaining its synthetic ten-reference-tau cadence, residuals,
covariance model and sine/cosine design values. It does not import the actual
PINT/Tempo2 timing derivatives, DM frequency weights or priors into its timed
calculation. This measures realistic **dimensions and padding**, not real-data
likelihood accuracy. The snapshot makes these cases runnable without access to
the original data files. Reading the snapshot occurs during module import,
outside timed setup, as recorded in the artifact.

### Prepared covariance and noise-parameter interfaces

```python
import psrspin_core

# One-time copies; transitions contain (F, Q, B), epochs contain (y, H, R, design).
prepared = psrspin_core.PreparedWhitening(x0, P0, transitions, epochs)

# Construct these new covariances for each proposed parameter point.
z, whitened_design, logdet = prepared.run_whitening(P0_new, Q_new, R_new)

# For the two-noise-parameter slice, construct all covariances in Rust instead.
z, whitened_design, logdet = prepared.run_whitening_scaled(1.7, 0.8)
```

`Q_new` is a sequence of one float64 `(3, 3)` array per transition. `R_new`
contains one float64 `(m_i, m_i)` array per realized epoch, without padded rows.
`P0_new` has shape `(3, 3)`. Strided arrays and shared-parent views are accepted;
each borrow is released before the next matrix is borrowed. No caller-owned
arrays or NumPy borrow guards are retained by the object.

The fixed fields are `x0/F/B/y/H/design`, including the epoch layout and state
coordinate convention. Rebuild the object if any of these change. The constructor
uses the ordinary argument format to allocate and seed its covariance buffers.
Matrix-input evaluations must replace **all** `P0/Q/R`, including after a failed call.
Failed updates may partially write private scratch buffers, but a filter runs
only after all replacements succeed. No posterior filter state, factorization,
or output is cached. Returned NumPy arrays remain independent of subsequent calls.
This interface is suitable for the noise slice above; it does not automatically
track dependencies of arbitrary physical or GP parameters.

`run_whitening_scaled(process_scale, measurement_scale)` uses
`P0 = process_scale * P0_base`, `Q = process_scale * Q_base`, and
`R = measurement_scale * R_base`. The bases are the constructor's original
matrices; matrix-input calls never redefine them. Both arguments must be finite
and nonnegative. They multiply covariances, not noise standard deviations.
Zero process noise is allowed; a singular innovation still raises the existing
Cholesky error. The method always starts from the bases and a fresh filter,
including after a failed evaluation. Only realized measurement blocks are stored,
so there is no padded variance to scale in Rust.

### Full likelihood and NUTS: configured runtimes

The current [driver](../scripts/benchmark_full_likelihood.py) constructs three
independent CPU runtimes through `config.backend.whitening`: `jax`,
`rust_callback`, and `rust_ffi`. It uses the production whitening interface and
all nine floating inputs, including current observations, responses and design
columns. Each native pullback recomputes its tape; copies and call overhead are
included. Every route retains canonical padding through whitening and uses the
same realized rows for marginalization.

Schema v2 records `configs` and synchronized `preparation_s` for each backend,
four backend-labelled likelihood/gradient checks, nine warm timing series, and
three NUTS runs. `whitening_calls` counts `pure_callback` and `ffi_call` nodes in
the traced value-and-gradient graph; these are not dynamic call frequencies.
Preparation and compilation run in one process and can share JAX caches, so
they are not independent cold-start measurements. All routes use the same
parameter coordinates and NumPyro starting point. NUTS adapts each chain
independently, so its leapfrog work can differ between backends.

After installing a release extension with the `ffi` feature into `.venv`, run
the current benchmark with a new output path:

```bash
VECLIB_MAXIMUM_THREADS=1 .venv/bin/python scripts/benchmark_full_likelihood.py \
  --repeat 21 --warmup 32 --draws 16 --max-depth 5 \
  --output benchmark/results/full-likelihood-sampler-NEW.json
```

The short, depth-capped NUTS runs remain compute diagnostics rather than
posterior-convergence checks.

#### Validation results, 2026-11-13

These runs used CPU float64, a release native extension, macOS arm64,
JAX 0.10.2, NumPyro 0.21.0 and NumPy 2.4.6, with
`VECLIB_MAXIMUM_THREADS=1`; `OMP_NUM_THREADS` and `XLA_FLAGS` were unset.
The pulsar-dimension fixtures retain observation counts, ordered block sizes
and design widths, while epochs, residuals and design values are synthetic.
Gaussian timing priors are also synthetic. These are not fits to observed
pulsar data.

The original reports are preserved unchanged:

- [Three-case reference run, warmup 32](results/full-likelihood-three-backends-20261113.json).
- [J0437 dimensions, warmup 256](results/full-likelihood-j0437-warmup256-20261113.json).
- [Baseline and J0740 dimensions, warmup 256](results/full-likelihood-baseline-j0740-warmup256-20261113.json).

All three reports record the same 28 source and native-binary SHA-256 hashes.
For each case, the backends share the same configuration except for
`backend.whitening`. NUTS uses seed `20261102`, target acceptance 0.9,
maximum tree depth 5 and 16 retained transitions. The follow-up runs change
warmup from 32 to 256 while retaining the case configuration and other settings.

**Numerical agreement.** Likelihood values and all nine parameter gradients
are compared at the prior centre and a one-percent displacement. Gradients
use dimensionless coordinates `u_i = theta_i / parameter_scales_i`; central
differences use a step of `1e-5` in each coordinate. The largest absolute
differences across the two points and both native backends are:

| Fixture | Likelihood versus JAX | Gradient versus JAX | Gradient versus finite differences |
| --- | ---: | ---: | ---: |
| baseline | 7.28e-12 | 4.55e-13 | 2.58e-6 |
| J0437 dimensions | 2.91e-11 | 2.27e-13 | 3.03e-5 |
| J0740 dimensions | 1.46e-10 | 6.82e-13 | 3.47e-5 |

All comparisons pass the driver's declared tolerances. The NumPyro potential
and its gradient also pass the cross-backend checks at the shared starting
point. Traced value-and-gradient graphs contain two `pure_callback` nodes for
the callback route, two `ffi_call` nodes for FFI, and neither for JAX. These
counts describe graph structure, not dynamic call frequencies.

**Computation time.** The following medians all come from the three-case
reference report: 21 interleaved, synchronized calls after three warm calls
per target, excluding preparation and compilation. The NumPyro potential
includes priors, parameter transforms and their Jacobians.

| Fixture | JAX potential + gradient (ms) | Callback (ms) | FFI (ms) | JAX / FFI |
| --- | ---: | ---: | ---: | ---: |
| baseline | 2.456 | 1.906 | 1.501 | 1.64x |
| J0437 dimensions | 159.438 | 65.064 | 57.570 | 2.77x |
| J0740 dimensions | 61.241 | 59.654 | 56.845 | 1.08x |

FFI improves computation time in these fixtures, with gains depending on the
layout. J0437 has 64,325 padded rows for 11,637 observations; J0740 has 21,122
for 13,401. Rust constructs each internal measurement block from its realized
rows, then restores padded outputs. Padding is a plausible contributor to the
different gains, but epoch counts and design widths also change, so these
measurements do not isolate its contribution.

**Warmup comparison.** Each arrow denotes warmup 32 to 256. Diagnostics cover
only the 16 retained transitions, not the warmup transitions. Callback and FFI
have identical samples and non-timing sampler diagnostics in these runs and
share rows in this table.

| Fixture | Backend | Divergences | Mean accept_prob | Final step size | Total leapfrog steps |
| --- | --- | ---: | ---: | ---: | ---: |
| baseline | JAX | 1 -> 0 | 0.814 -> 0.882 | 0.4919 -> 0.3070 | 148 -> 216 |
| baseline | Callback / FFI | 1 -> 1 | 0.814 -> 0.953 | 0.4919 -> 0.3579 | 148 -> 148 |
| J0437 dimensions | JAX | 2 -> 0 | 0.395 -> 0.954 | 0.4704 -> 0.3164 | 138 -> 208 |
| J0437 dimensions | Callback / FFI | 2 -> 0 | 0.395 -> 0.927 | 0.4704 -> 0.2734 | 138 -> 200 |
| J0740 dimensions | JAX | 1 -> 0 | 0.368 -> 0.976 | 0.4215 -> 0.2693 | 166 -> 208 |
| J0740 dimensions | Callback / FFI | 1 -> 0 | 0.368 -> 0.977 | 0.4215 -> 0.2833 | 166 -> 212 |

All recorded depth-limit counts are zero. Longer warmup improves the observed
short-chain diagnostics, but the native baseline runs retain one divergence,
at retained transition 5. Step sizes and mass matrices adapt independently,
so total sampler times can include different leapfrog work. Use the fixed-point
timings above or inspect `wall_ms_per_leapfrog` with its sampler overhead;
raw time per draw does not measure effective-sample throughput.

**Baseline divergence follow-up.** An additional diagnostic, outside the three
saved reports, compared all 16 native baseline states at identical unconstrained
coordinates. The largest native-versus-JAX differences were 1.09e-11 in the
potential and 2.72e-15 in its gradient. Rebuilding the FFI chain with the same
settings reproduced its state after 256 warmup and four retained transitions
(NumPyro iteration 260). Holding its position, random key, step size and mass
matrix fixed, and refreshing the cached potential and gradient for each
backend, reproduced the fifth transition's divergence in all three backends:
15 leapfrog steps and `accept_prob` approximately 0.932139.

This divergence is reproducible with pure JAX from the same state and is not
evidence of a Rust-specific numerical failure. High mean acceptance does not
exclude a divergence within a trajectory. The residual baseline divergence
remains a sampler-diagnostic limitation. These synthetic single-chain runs
support the tested backend integration and measured computation gains; they
do not establish posterior convergence, recovery or effective-sample speedups.

The historical measurements below belong to the earlier benchmark bridge and
do not describe the current driver.

### Full likelihood and NUTS, 2026-11-02 (historical)

The driver used for these measurements compared the canonical
`HybridModel.log_likelihood` and `ParameterRegistry.make_numpyro_model` using
either JAX whitening or the benchmark-only
`_PreparedWhiteningVjpBenchmark`.
Both include stationary initial-lag marginalization, improper-flat
phase/spin/spindown marginalization, a DM Fourier GP and proper Gaussian timing
coefficients. Nine parameters vary: `tau`, `ratio`, `Q_xitot`, `p_xic`, EFAC,
`log10_t2equad`, `log10_ecorr`, DM `log10_A` and DM `gamma`.

The fixtures preserve the ordered block sizes and total design widths from the
whitening benchmark. Residuals, epochs, frequencies and timing responses are
synthetic; the timing coefficients have an explicitly synthetic diagonal prior
with a one-microsecond standard deviation. These are complete likelihoods for
these fixtures, not fits to observed pulsar data or their timing priors.

| Fixture | Observations | Epochs | DM columns | Gaussian timing columns | Flat columns |
| --- | ---: | ---: | ---: | ---: | ---: |
| baseline | 1,024 | 256 | 12 | 1 | 3 |
| J0437 dimensions | 11,637 | 2,075 | 60 | 42 | 3 |
| J0740 dimensions | 13,401 | 358 | 60 | 19 | 3 |

The bridge uses standard JAX
[custom VJPs](https://docs.jax.dev/en/latest/301/custom-jvp-vjp.html)
and [pure callbacks](https://docs.jax.dev/en/latest/_autosummary/jax.pure_callback.html),
so canonical dynamics, measurement construction, Discovery marginalization,
priors, transforms and NumPyro stay in JAX. Fixed observations, responses and
design matrices are copied to Rust once. The callback receives dynamic
`x0/P0/F/Q/B/R`; its pullback returns their adjoints through the existing matrix
VJPs. This fixture has fixed designs; the bridge does not implement derivatives
of parameter-dependent designs or observations.

The pullback recomputes the recorded forward pass from its inputs, avoiding a
hidden forward-call tape handle. Timings include that recomputation, array
copies and both callbacks. Rust returns realized rows; the canonical Woodbury
kernel is rebuilt for that row count, while JAX keeps inert padded rows.
Consequently the comparison includes the benefit of compact rows in subsequent
marginalization, not only the difference between whitening implementations.
This is a Rust-whitening integration benchmark, not a fully native Rust
likelihood or sampler.

Warm likelihood measurements use 21 interleaved synchronized calls after three
warmups. The constrained gradient uses dimensionless coordinates
`u_i = theta_i / prior_center_i`, with scales and parameter order saved in the
artifact. The exact NumPyro potential gradient additionally includes priors,
unconstraining transforms and their Jacobians. Values and all nine gradients
are checked at the prior center and a one-percent displacement; central
differences use a `1e-5` step in each normalized coordinate. Traced callback
counts verify that the Rust gradient route actually invokes both callbacks.

Sampler timing uses standard
[NumPyro NUTS](https://num.pyro.ai/en/latest/mcmc.html#numpyro.infer.hmc.NUTS)
transitions, with 32 warmup transitions, 16 retained transitions, target
acceptance 0.9 and maximum tree depth 5. Each backend adapts its own single
chain from the same initial point and seed. Initializing and compiling the
transition are timed separately from warmup and sampling. Each transition is
synchronized; sampler wall time per leapfrog also includes loop and diagnostic
collection overhead. Tree lengths, divergences, acceptance, step size, mass
matrix and unconstrained draws are retained. These short runs measure compute
cost and are not convergence or posterior-recovery validation.

The measured sweep (`results/full-likelihood-sampler-rust-callback-accelerate-one-thread-local-20261102.json`)
used CPU float64, Accelerate with `VECLIB_MAXIMUM_THREADS=1`, macOS arm64,
JAX 0.10.2, NumPyro 0.21.0 and NumPy 2.4.6. Other thread controls were unset.

**Warm medians, milliseconds per evaluation.** Each gradient includes the value
and all nine derivatives. "Rust" means the callback route described above.

| Fixture | JAX likelihood | Rust likelihood | JAX likelihood + gradient | Rust likelihood + gradient | JAX potential + gradient | Rust potential + gradient |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 0.790 | 0.650 | 3.172 | 2.209 | 3.662 | 2.247 |
| J0437 dimensions | 60.394 | 14.151 | 215.715 | 58.539 | 196.262 | 56.996 |
| J0740 dimensions | 17.811 | 13.126 | 61.700 | 53.984 | 60.257 | 53.965 |

Full likelihood-gradient speedups are 1.44, 3.69 and 1.14 times. For J0437,
the JAX/Rust likelihood-gradient p10-p90 ranges are 190.177-249.130 and
55.692-70.466 ms; for J0740 they are 59.442-68.830 and 53.363-56.825 ms.
These are sample percentiles from one local run, not confidence intervals.

**NUTS sampling after warmup.** Both backends happened to take identical
per-transition leapfrog counts, so total-work comparisons here are matched.

| Fixture | Total leapfrogs per backend | JAX median transition (ms) | Rust median transition (ms) | JAX wall ms/leapfrog | Rust wall ms/leapfrog | Total sampling speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 264 | 32.074 | 32.152 | 2.150 | 2.177 | 0.99 |
| J0437 dimensions | 206 | 2,555.683 | 830.590 | 174.709 | 55.899 | 3.13 |
| J0740 dimensions | 224 | 872.961 | 782.417 | 59.884 | 52.192 | 1.15 |

The standalone evaluation gain does not imply a sampler gain for small inputs:
the baseline chains take 0.568 and 0.575 seconds for 16 transitions. J0437 takes
35.990 versus 11.515 seconds; J0740 takes 13.414 versus 11.691 seconds. A
compiled NUTS transition evaluates gradients inside its loop and amortizes
dispatch differently from standalone calls, so per-leapfrog costs need not
equal the isolated potential-gradient timings.

All six chains have zero recorded divergences. Each backend reaches the depth
cap in 1/16 baseline, 0/16 J0437 and 2/16 J0740 transitions. Mean acceptance is
0.979, 0.611 and 0.708 respectively, essentially identical between backends.
In particular the two large fixtures fall below the 0.9 target after only 32
warmup transitions; these runs do not establish sampling efficiency per
independent posterior draw.

**One-time and warmup components, seconds.** Target compilation includes the
likelihood, its gradient and the exact NumPyro potential-gradient targets.

| Fixture | Common preparation | Rust input preparation | Target compile JAX / Rust | Model initialization JAX / Rust | NUTS initialization JAX / Rust | NUTS compile JAX / Rust | Warmup JAX / Rust |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 1.141 | 0.012 | 1.455 / 1.001 | 4.196 / 0.094 | 0.505 / 0.076 | 1.089 / 1.032 | 1.016 / 1.151 |
| J0437 dimensions | 1.507 | 0.032 | 2.714 / 1.402 | 5.610 / 1.386 | 1.075 / 0.270 | 1.677 / 1.074 | 81.035 / 26.059 |
| J0740 dimensions | 1.631 | 0.026 | 2.808 / 1.237 | 5.290 / 1.144 | 0.682 / 0.141 | 1.387 / 1.012 | 28.421 / 25.004 |

These are in-process components, not independent cold starts. JAX model
initialization runs first and the Rust route can reuse common JAX caches;
initialization differences should not be interpreted as backend speedups.
Imports, extension compilation and validation are outside these components.

All three fixtures pass full-likelihood and nine-gradient agreement at both
parameter points, finite differences and exact NumPyro potential-gradient
agreement. Maximum absolute normalized-gradient disagreement is `6.83e-13`;
maximum finite-difference discrepancy is `3.47e-5`. The focused integration test
also exercises both sampler routes, callback tracing, work accounting and
refusal to overwrite results. All 14 recorded source/binary hashes match the
measured files. Observed-data posteriors, longer-chain convergence and
OzSTAR/OpenBLAS remain unmeasured.

### Native reverse-mode gradients, 2026-11-02

The gradient driver (historical `scripts/benchmark_whitening_gradients.py`) now includes
`rust_reverse_5`, using the native `_PreparedReverseGradientBenchmark` binding.
It records one f64 BLAS whitening pass, applies the explicit matrix VJPs, and
contracts the dynamics and initial-state adjoints with `DualSVec64<5>`
sensitivities. The same five normalized parameters, two parameter points and
diagnostic scalar objective are used for every gradient route. The design-energy
term keeps all design columns active; the residual-only control passes zero
design columns. This remains a differentiation benchmark, not a marginalized
PTA likelihood or NUTS benchmark.

Schema v3 retains the earlier value, scalar-forward, vector-forward and JAX
controls, giving ten routes in total. It also records each route's gradient
vectors, the reverse native profile, the profiled Python wall duration, and
separate Rust base/cache preparation costs. Provenance includes hashes of the
matrix VJP implementation and the loaded extension, as well as the driver,
physics, filter and ordered pulsar dimension fixture.

Warm wall timings include parameter seeding, dynamics and measurement-noise
construction, forward recording, reverse computation, temporary tape
allocation/release, binding overhead and returned-output disposal. The native
timer covers the same numerical evaluation while excluding Python argument
extraction and result conversion. Its separate profiling batch reports native
time and the remaining binding/timer time; these samples are distinct from the
interleaved throughput measurements.

Preparation and JAX compilation are excluded from warm timings. Each Rust route
is charged the shared base constructor plus only its own cache constructor.
For reverse mode, this includes copied fixed f64 inputs and both f64 and dual
transition buffers. The value-only route retains the scalar-dual cache cost of
its existing wrapper. The explicitly labeled lifecycle totals add shared
fixture preparation, backend preparation, the measured first evaluation and
50 warm samples for a 51-evaluation sequence. They combine measured components;
they are not independent process cold starts. Imports, extension builds,
validation, warmups and final prepared-object destruction are excluded.

The [full sweep](results/whitening-gradients-reverse-accelerate-one-thread-local-20261102.json)
ran all 14 cases and both workloads with 51 interleaved samples and five
warmups, CPU float64, Accelerate and `VECLIB_MAXIMUM_THREADS=1`. The environment
was macOS arm64, JAX 0.10.2 and NumPy 2.4.6. Every comparison below uses controls
rerun in this artifact, rather than historical prototype measurements.
J0437 retains 11,637 observations in 2,075 ordered blocks of size 1–31 with 105
design columns. J0740 retains 13,401 observations in 358 ordered blocks of size
1–59 with 82 columns. Both sequences include odd and even block sizes; the
numerical observations and design entries remain synthetic. Rust uses realized
rows, while JAX uses the existing padded representation.

**All-output warm medians, milliseconds per value and five gradients.**

| Case | Scalar forward BLAS | Vector forward BLAS | Vector forward nalgebra | Rust reverse | JAX reverse |
| --- | ---: | ---: | ---: | ---: | ---: |
| tiny | 0.042 | 0.024 | 0.023 | 0.026 | 0.144 |
| short | 0.256 | 0.219 | 0.181 | 0.097 | 0.462 |
| baseline | 2.212 | 1.870 | 1.519 | 0.816 | 2.977 |
| long | 18.148 | 15.500 | 12.609 | 7.116 | 23.958 |
| scalar_blocks | 4.173 | 3.455 | 2.686 | 2.079 | 8.356 |
| wide_blocks | 2.062 | 1.909 | 1.958 | 0.562 | 1.455 |
| uneven_blocks | 2.420 | 2.095 | 1.862 | 0.917 | 4.706 |
| no_design | 1.045 | 0.703 | 0.683 | 0.510 | 1.943 |
| many_columns | 10.355 | 9.042 | 7.333 | 2.857 | 4.000 |
| original_coordinates | 2.334 | 1.873 | 1.524 | 0.824 | 2.994 |
| weak_process | 2.314 | 1.896 | 1.537 | 0.824 | 2.945 |
| strong_process | 2.319 | 1.869 | 1.510 | 0.821 | 2.953 |
| j0437_dimensions | 94.196 | 85.247 | 84.934 | 30.147 | 154.800 |
| j0740_dimensions | 114.294 | 104.205 | 147.906 | 32.823 | 51.889 |

Rust reverse is 2.83 times faster than vector forward BLAS for J0437 and 3.17
times faster for J0740. Against JAX reverse, the factors are 5.13 and 1.58.
It is faster than all four full-gradient Rust forward controls in 13 of the
14 all-output cases; the tiny case still favors vector forward mode. The
scalar nalgebra, JAX forward, value-only and one-direction controls are retained
in the JSON. These results measure the diagnostic objective, not posterior
sampling throughput.

**Residual-only warm medians, milliseconds.**

| Case | Vector forward BLAS | Rust reverse | JAX reverse |
| --- | ---: | ---: | ---: |
| baseline | 0.705 | 0.513 | 1.958 |
| many_columns | 0.704 | 0.511 | 1.957 |
| j0437_dimensions | 12.238 | 6.895 | 70.150 |
| j0740_dimensions | 40.542 | 14.171 | 31.143 |

Zero-column workloads are faster because they omit design whitening and its
derivatives. Reverse mode is not uniformly best: the residual-only
`scalar_blocks` case takes 1.460 ms in reverse versus 1.377 ms with vector
nalgebra. The all-output controls remain necessary for the 105/82-column
pulsar workloads.

The all-output reverse p10–p90 ranges are 29.895–31.063 ms for J0437 and
32.661–33.139 ms for J0740. Corresponding JAX reverse ranges are
154.340–157.267 ms and 51.682–52.272 ms. These are sample percentiles from one
local sweep, not confidence intervals. The separate reverse profiling batches
have native medians of 29.531 and 32.449 ms, with median binding/timer remainders
of 3.416 and 4.208 microseconds. Binding overhead is small compared with native
work; the separate profile medians should not replace the throughput samples.

**All-output startup components, milliseconds.** JAX backend preparation
includes transfers and compilation; common fixture setup is separate.

| Case | Common fixture | Rust base | Reverse cache | JAX reverse backend |
| --- | ---: | ---: | ---: | ---: |
| baseline | 448.767 | 0.290 | 0.057 | 417.221 |
| many_columns | 439.929 | 0.432 | 0.139 | 426.091 |
| j0437_dimensions | 466.608 | 4.324 | 1.697 | 565.821 |
| j0740_dimensions | 445.702 | 2.769 | 1.374 | 540.863 |

**All-output lifecycle totals, milliseconds, including preparation.**

| Case | Rust reverse setup + first | JAX reverse setup + first | Rust reverse setup + 51 | JAX reverse setup + 51 |
| --- | ---: | ---: | ---: | ---: |
| baseline | 449.985 | 871.379 | 491.058 | 1020.207 |
| many_columns | 443.511 | 872.721 | 587.283 | 1073.394 |
| j0437_dimensions | 506.403 | 1238.866 | 2021.867 | 9105.412 |
| j0740_dimensions | 483.252 | 1048.310 | 2130.610 | 3677.789 |

All 28 workloads pass value and gradient agreement at both parameter points,
including finite differences at steps `1e-4` and `3e-5`. Maximum absolute
reverse/JAX gradient disagreement is `1.33e-15`; maximum reverse/finite-difference
discrepancy is `3.75e-9`. The focused CLI and binding checks pass three tests,
covering both objectives, all ten routes, reverse cache preparation accounting,
profile timing decomposition, lifecycle units and refusal to overwrite an
existing artifact. All 11 recorded source/binary hashes were verified against
the files used for this sweep. OzSTAR/OpenBLAS remains unmeasured; the subsequent
full-likelihood and sampler experiment is reported separately above.

Reproduce the full sweep after rebuilding the release extension:

```bash
VECLIB_MAXIMUM_THREADS=1 .venv/bin/python scripts/benchmark_whitening_gradients.py \
  --repeat 51 --warmups 5 \
  --output benchmark/results/whitening-gradients-reverse-NEW.json
```

### Vector forward mode, 2026-10-29

The new full sweep (`results/whitening-gradients-vector-accelerate-one-thread-local-20261029.json`)
adds Rust `DualSVec64<5>` to the same 14 cases, two objectives and two parameter
points as the gradient experiment below. All nine routes were rerun together
with 51 interleaved samples and five warmups, CPU float64, and
`VECLIB_MAXIMUM_THREADS=1`. J0437 retains the real ordered block sizes and 105
design columns; J0740 retains its real ordered block sizes and 82 columns.
Numerical inputs are still synthetic. The all-output objective is still the
normalized residual likelihood plus diagnostic design energy, returning a
scalar and its five derivatives, not the Jacobian of all whitened outputs.

The private `_PreparedVectorGradientBenchmark` caches its own vector-dual inputs.
Both forward implementations share the dynamics/objective code in
[gradient_benchmark.rs](../rust_core/src/python/gradient_benchmark.rs).
Production filtering and its default solver are unchanged. The experimental
vector BLAS adapter computes

```text
X = solve(L, B)
T_d = B'_d - L'_d X, d = 0,...,4
[X'_0 | ... | X'_4] = solve(L, [T_0 | ... | T_4])
```

Thus one primal solve and one packed tangent solve replace the ten BLAS calls
made across five separate scalar-dual passes for each nonempty design solve.
Only the lower triangle of each `L'_d` contributes. Empty design matrices skip
this adapter immediately. The other control uses nalgebra directly on the
five-component dual scalar.

**Full-sweep warm medians, milliseconds.** Every column includes the value and
all five derivatives; "separate" means five filter traversals and "vector"
means one traversal carrying all five tangent components.

| Case | Separate BLAS | Separate nalgebra | Vector BLAS | Vector nalgebra | JAX reverse | JAX forward |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| tiny | 0.042 | 0.033 | 0.020 | 0.020 | 0.148 | 0.182 |
| short | 0.248 | 0.211 | 0.215 | 0.178 | 0.446 | 0.755 |
| baseline | 2.121 | 1.931 | 1.821 | 1.509 | 2.869 | 5.217 |
| long | 17.440 | 15.193 | 15.038 | 12.465 | 22.815 | 40.747 |
| scalar_blocks | 4.145 | 3.344 | 3.339 | 2.611 | 8.168 | 8.860 |
| wide_blocks | 2.095 | 2.502 | 1.875 | 1.945 | 1.414 | 2.871 |
| uneven_blocks | 2.412 | 2.429 | 2.041 | 1.835 | 4.608 | 8.590 |
| no_design | 1.026 | 0.958 | 0.680 | 0.681 | 1.921 | 3.230 |
| many_columns | 9.668 | 8.092 | 8.789 | 7.199 | 3.881 | 9.951 |
| original_coordinates | 2.257 | 1.950 | 1.822 | 1.503 | 2.897 | 5.148 |
| weak_process | 2.245 | 1.930 | 1.814 | 1.500 | 2.842 | 5.169 |
| strong_process | 2.251 | 1.933 | 1.840 | 1.516 | 2.882 | 5.184 |
| j0437_dimensions | 89.822 | 88.596 | 84.177 | 83.572 | 153.820 | 544.688 |
| j0740_dimensions | 122.005 | 167.529 | 110.829 | 159.050 | 53.298 | 253.568 |

Vector BLAS reduces J0437 from 89.822 to 84.177 ms (6.3%) and the full-sweep
J0740 median from 122.005 to 110.829 ms (9.2%). It does not close J0740's gap
to JAX reverse. Nalgebra remains preferable for several small-block and
many-column cases; batching derivatives does not make BLAS uniformly faster.

Sharing the primal removes repeated primal arithmetic and traversals, but the
five tangent components still require arithmetic throughout Cholesky, state
updates and whitening. The BLAS adapter still extracts and reconstructs dual
matrices and forms five correction products. Vector duals also use wider
storage. These are structural reasons to expect a smaller gain than fivefold;
this sweep does not separately time each contribution. The f64 controls and
all original gradient controls are retained in the JSON. Use controls from
this run rather than attributing differences from yesterday's timings solely
to vector differentiation.

**Residual-only controls from the full sweep, milliseconds.**

| Case | Separate BLAS | Vector BLAS | Vector nalgebra | JAX reverse |
| --- | ---: | ---: | ---: | ---: |
| baseline | 0.997 | 0.658 | 0.676 | 1.925 |
| many_columns | 1.048 | 0.678 | 0.679 | 1.921 |
| j0437_dimensions | 16.103 | 11.955 | 11.891 | 69.828 |
| j0740_dimensions | 47.349 | 42.125 | 42.022 | 31.334 |

**Preparation-inclusive accounting, all-output workloads, milliseconds.**
Each Rust route includes base preparation plus only its own scalar- or
vector-dual cache construction. This charges fixed-data copies, tangent storage
and transition buffers. Each evaluation includes parameter-dependent dynamics,
initial covariance and R reconstruction, whitening, objective/gradient reduction,
solve scratch allocation, binding work and returned-output disposal. Python
passes five scalars. JAX is charged transfers and its own route's compilation.

| Case | Shared setup | Scalar Rust setup | Vector Rust setup | JAX reverse setup | Vector BLAS setup + first | JAX setup + first | Vector BLAS setup + 51 | JAX setup + 51 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 437.03 | 0.36 | 0.44 | 408.85 | 439.32 | 851.20 | 530.01 | 995.11 |
| many_columns | 422.62 | 0.58 | 0.77 | 437.21 | 432.11 | 866.17 | 873.12 | 1060.97 |
| j0437_dimensions | 445.53 | 5.42 | 8.89 | 556.63 | 541.05 | 1177.16 | 4767.43 | 8864.09 |
| j0740_dimensions | 491.84 | 4.86 | 9.22 | 547.80 | 607.95 | 1101.90 | 6619.06 | 3867.44 |

Totals use the measured first evaluation plus 50 warm samples, retaining
outliers rather than substituting 51 medians. Shared fixture preparation
includes baseline JAX dynamics; these are in-process totals, not independent
cold starts. Imports, extension compilation, validation, warmups and prepared
object destruction are excluded, as in the preceding experiment. Both Rust
cache types coexist during this comparative benchmark, but each lifecycle is
charged only the preparation its own route needs.

**J0740 confirmation and variability.** The full-sweep J0740 samples varied:
separate BLAS p10-p90 was 114.113-129.145 ms, vector BLAS 103.647-120.988 ms,
and JAX reverse 51.294-57.244 ms. A 471.753 ms vector outlier also affects its
sequence total. The separate confirmation (`results/whitening-gradients-vector-j0740-confirmation-local-20261029.json`)
retains the same 51 samples, five warmups and all nine controls; neither run
is discarded.

| J0740 workload | Separate BLAS median | Vector BLAS median | JAX reverse median | Separate BLAS setup + 51 | Vector BLAS setup + 51 | JAX setup + 51 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| all_outputs | 114.322 | 110.105 | 51.460 | 6335.652 | 6126.350 | 3737.774 |
| residual_only | 44.653 | 40.017 | 30.598 | 2778.998 | 2524.463 | 2567.675 |

The confirmation all-output p10-p90 ranges are 114.262-114.472 ms for separate
BLAS, 109.314-110.347 ms for vector BLAS, and 51.327-51.571 ms for JAX reverse.
Its vector gain is 3.7%, compared with 9.2% in the full sweep; the exact gain
is sensitive to execution context. These ranges are sample percentiles, not
confidence intervals. JAX reverse remains about twice as fast per all-output
evaluation in both runs; including setup over 51 evaluations, its advantage is
about 1.6-1.7 times. Residual-only warm
throughput also favors JAX, but its compilation makes the confirmation's short
51-call total nearly equal (Rust 2.524 s, JAX 2.568 s). This is not a NUTS
transition benchmark.

Separately instrumented vector native/binding medians in the full sweep are
83.827 ms / 4.791 microseconds for J0437 and 106.948 ms / 3.750 microseconds for
J0740. The binding remainder includes timer overhead. The confirmation's
J0740 native median is 103.505 ms with a 4.000-microsecond remainder; this
sequential profiling batch is distinct from interleaved throughput measurements
and should not be substituted for them. The remaining gradient cost is native
computation, not Python array borrowing.

All 28 full-sweep workloads and both confirmation workloads pass value and
five-gradient agreement against JAX and two-step finite differences at both
parameter points. Maximum AD disagreement is `8.33e-16`; maximum finite-difference
error is `3.75e-9`. The existing Python benchmark integration suite passes
40 tests and the Rust library suite passes 15. The release extension SHA256 is
`4c69785b917471d31b4eb3fddad8e26cdb7d1242a063ac46d8a00d9b32bac5b4`;
both artifacts' recorded source and binary hashes match the files used here.
These measurements use Accelerate; OzSTAR/OpenBLAS remains unmeasured.

Rebuild the extension and use the existing gradient driver to repeat either
experiment, choosing a new output path:

```bash
VECLIB_MAXIMUM_THREADS=1 .venv/bin/python scripts/benchmark_whitening_gradients.py \
  --repeat 51 --warmups 5 \
  --output benchmark/results/whitening-gradients-vector-NEW.json
# Add --cases j0740_dimensions for the focused confirmation.
```

### Whitening gradients, 2026-10-28

The gradient sweep (`results/whitening-gradients-accelerate-one-thread-local-20261028.json`)
uses all 14 existing cases, both physical parameter points, 51 interleaved samples
and five warmups. All runs use CPU float64 and `VECLIB_MAXIMUM_THREADS=1` for
both Rust and JAX. The other thread controls are unset, as recorded in the JSON.
The driver (historical `scripts/benchmark_whitening_gradients.py`) calls a private
[prepared benchmark binding](../rust_core/src/python/gradient_benchmark.rs),
which reuses the existing Rust physical builders, filter and solver implementations.
The release extension SHA256 is
`ec2552acb9f7dd30fece119883beae63051b42df9123e91cc16dda41d4efec88`.

**Define the differentiated work.** Let `z` be the whitened residual, `G` the
whitened design, `N` the realized observation count and `K` the design width.
The all-output objective is

```text
f = -[z^T z + log|C| + N log(2 pi) + w ||G||_F^2] / (2 N)
w = sigma_reference^2 / max(K, 1)
sigma_reference = 2 pi * 100 Hz * 1 microsecond
```

The design-energy term is a diagnostic that keeps every column and its
parameter dependence in the calculation. It is not GP marginalization or a
physical prior on timing coefficients. The residual-only control gives both
backends zero design columns, reducing `f` to the mean Gaussian residual log
likelihood. Both return a scalar value and its five-component gradient, not a
Jacobian of every whitening output. Padding contributes zero residual/design
and zero log determinant; the normalization uses the realized `N` on both sides.

The derivative coordinates are
`u = [tau/reference_tau, ratio, Q_xitot/reference_Q, p_xic, R_multiplier]`,
where `reference_tau=86400 s` and `reference_Q=1e-24*case.process_noise_scale`.
They are dimensionless scaled coordinates, not logarithms. To recover derivatives
with respect to physical tau and Q_xitot, divide the corresponding components
by their reference scales. The two points are `[1, .25, 1, .4, 1]` and
`[.65, .8, 1.7, .7, .8]`, matching the preceding full-dynamics sweep.

The current Rust BLAS autodiff implementation supports `Dual64`, which carries
one derivative direction. A full gradient therefore runs the filter five times,
rebuilding dynamics, initial covariance and R each time. The primal value is
returned from these passes without a sixth f64 evaluation. A tau-only control
measures one pass. JAX reverse uses `jit(value_and_grad(f))`; its forward control
uses `jit(jacfwd(f, has_aux=True))` with the value returned as auxiliary output.
JAX batches the five forward directions; Rust's current path processes them
sequentially. These controls compare available implementations, not an abstract
language speed or every possible Rust differentiation strategy.

**All-output objective: warm medians in milliseconds.** The gradient columns
include both the objective value and all five derivatives.

| Case | Rust value | JAX value | Rust BLAS gradient | Rust nalgebra gradient | JAX reverse gradient | JAX forward gradient |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| tiny | 0.008 | 0.080 | 0.041 | 0.033 | 0.149 | 0.183 |
| short | 0.034 | 0.157 | 0.265 | 0.220 | 0.456 | 0.758 |
| baseline | 0.212 | 0.745 | 2.235 | 1.938 | 2.936 | 5.221 |
| long | 1.815 | 5.542 | 17.479 | 15.226 | 23.486 | 40.787 |
| scalar_blocks | 0.471 | 1.676 | 4.201 | 3.384 | 8.190 | 8.867 |
| wide_blocks | 0.182 | 0.401 | 2.028 | 2.508 | 1.452 | 2.845 |
| uneven_blocks | 0.245 | 1.209 | 2.422 | 2.420 | 4.645 | 8.605 |
| no_design | 0.131 | 0.475 | 1.045 | 0.965 | 1.930 | 3.291 |
| many_columns | 0.845 | 1.220 | 9.720 | 8.091 | 3.900 | 9.907 |
| original_coordinates | 0.221 | 0.771 | 2.275 | 1.961 | 3.018 | 5.191 |
| weak_process | 0.211 | 0.739 | 2.244 | 1.931 | 2.935 | 5.168 |
| strong_process | 0.212 | 0.747 | 2.240 | 1.934 | 2.908 | 5.175 |
| j0437_dimensions | 6.671 | 40.453 | 90.307 | 88.974 | 154.236 | 545.744 |
| j0740_dimensions | 8.530 | 14.151 | 114.061 | 155.024 | 51.466 | 233.115 |

The ranking changes when gradients are required. Rust BLAS is 1.71x faster than
JAX reverse for J0437, while JAX reverse is 2.22x faster for J0740 and 2.49x for
many_columns. J0437's Rust/JAX p10–p90 ranges are 90.065–91.773 and
153.881–155.581 ms; J0740's are 113.955–115.960 and 51.331–52.467 ms.
These are sample percentiles, not confidence intervals. J0437 retains 105
columns and J0740 82, with their unchanged real ordered block sizes. Their
synthetic numerical values and JAX padding remain as described below.

The same-run value controls are the appropriate baseline. Unlike the previous
whitening benchmark, this workload reduces outputs to a scalar inside Rust/JAX;
it does not return the full whitened design matrix to Python. Directly dividing
by the previous run's whitening-only timings would mix different output work.

**Why f64 gains do not carry over unchanged.** For J0437, one dual BLAS direction
takes 18.239 ms and five take 90.307 ms; for J0740 they take 22.957 and
114.061 ms. Five directions cost almost five times one direction. Relative to
same-run f64 values, the complete Rust gradients cost about 13.5x and 13.4x;
JAX reverse costs about 3.8x and 3.6x. Reverse mode shares the primal evaluation
across the five scalar-input derivatives. The JAX forward controls take 545.744
and 233.115 ms, so the advantage on J0740 is specific to the measured reverse
path, not a universal advantage for JAX autodiff.

Within Rust, BLAS reduces J0740's gradient from 155.024 to 114.061 ms (26%),
but offers no useful gain for J0437 and is slower than nalgebra on many_columns
and baseline. The current dual solve extracts primal/tangent matrices, runs two
f64 triangular solves, forms `B' - L' X`, and reconstructs dual outputs. Those
allocations and the correction product are additional work that the ordinary
f64 BLAS call does not perform. Their exact individual costs were not profiled;
the whole-backend controls establish the net effect. Even zero-design calls
currently enter the dual adapter and extract L before the f64 helper's empty-RHS
return, explaining why BLAS/nalgebra differences can remain in that control.
No solver optimization or automatic backend switching was added in this sweep.

Separately measured native/binding medians for five-direction BLAS gradients:

| Case | Native dynamics + whitening + objective + gradients | Binding and timer remainder |
| --- | ---: | ---: |
| baseline | 2.239 ms | 0.375 microseconds |
| many_columns | 9.713 ms | 0.375 microseconds |
| j0437_dimensions | 89.717 ms | 4.042 microseconds |
| j0740_dimensions | 113.852 ms | 3.917 microseconds |

The J0740 reversal is in native differentiated computation, rather than Python
array borrowing or result conversion. The profiler is a separate timing batch;
its medians need not sum to the uninstrumented median, and the small remainder
includes timer overhead as well as binding work.

**Residual-only control: value plus all five gradients, milliseconds.**

| Case | Rust BLAS | Rust nalgebra | JAX reverse | JAX forward |
| --- | ---: | ---: | ---: | ---: |
| baseline | 0.997 | 0.922 | 1.949 | 3.317 |
| many_columns | 1.055 | 0.966 | 1.952 | 3.271 |
| j0437_dimensions | 16.039 | 15.063 | 69.369 | 173.875 |
| j0740_dimensions | 44.669 | 43.186 | 30.758 | 92.475 |

Removing design work lowers costs substantially. JAX reverse still wins on
J0740, while Rust wins on J0437. This control is useful for detecting misleading
benchmarks whose scalar objective accidentally lets the compiler remove design
whitening. The all-output gradients differ from residual-only gradients in
every case with nonzero design width.

**Preparation and sampling-style evaluation costs.** Rust caches f64 and dual
fixed inputs once; construction copies observations/design and initializes zero
tangents and transition buffers. The f64 value control is charged the same
benchmark object's dual preparation too. Each gradient call includes parameter
extraction/scaling, five updates of parameter-dependent dynamics/R, fresh filters,
all solve scratch allocation, scalar reduction and result conversion/disposal.
There are no omitted per-proposal covariance arrays to prepare in Python: only
five scalars are passed. JAX setup includes fixed-input transfers and compilation
of the particular value/gradient route, not compilation of the other controls.

All-output workload, milliseconds. Totals include shared fixture setup, backend
preparation, measured first execution and 50 warmed evaluations.

| Case | Shared setup | Rust backend setup incl. dual copies | JAX reverse setup incl. compile | Rust BLAS setup + first | JAX setup + first | Rust BLAS setup + 51 | JAX setup + 51 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 524.21 | 0.35 | 431.69 | 526.80 | 961.32 | 637.01 | 1108.04 |
| many_columns | 479.52 | 0.64 | 478.14 | 489.90 | 964.21 | 979.70 | 1160.34 |
| j0437_dimensions | 490.86 | 6.47 | 611.53 | 591.50 | 1313.71 | 5130.88 | 9062.73 |
| j0740_dimensions | 431.14 | 4.45 | 567.98 | 550.79 | 1062.11 | 6288.33 | 3651.60 |

For many_columns, JAX wins warm throughput but Rust still wins this short
51-evaluation total because JAX compilation is charged once. For J0740, JAX
already wins the preparation-inclusive total. In long sampling runs, warm
value-and-gradient throughput becomes the dominant comparison. Shared fixture
construction includes baseline JAX dynamics; JAX caches are cleared after each
case. These are measured in-process accounting totals, not independent cold
processes. Imports, extension builds, validation, warmups and final destruction
of prepared objects are excluded. No claim about NUTS transition time follows
without the actual likelihood, priors and number of gradient evaluations.

All 28 case/workload combinations pass scalar agreement at `rtol=atol=1e-10`,
five-gradient cross-backend agreement at `rtol=2e-7, atol=2e-9`, and central
finite differences for every coordinate at both parameter points and step sizes
`1e-4` and `3e-5`. Maximum AD disagreement is `8.33e-16`; maximum finite-difference
error is `3.76e-9`. These tolerances apply to the normalized objective and scaled
coordinates above. The sweep itself contains the numerical assertions so reruns
fail before reporting timings for an inconsistent derivative.
After rebuilding the extension, the existing Python benchmark integration suite
passes 40 tests and the Rust library suite passes 15 tests.

Rebuild the release extension using the command at the top of this document,
then run:

```bash
VECLIB_MAXIMUM_THREADS=1 .venv/bin/python scripts/benchmark_whitening_gradients.py \
  --repeat 51 --warmups 5 \
  --output benchmark/results/whitening-gradients-NEW.json
```

The private `_PreparedGradientBenchmark` binding is an instrument for this
comparison. It does not register a JAX derivative for the existing NumPy API,
integrate Rust with NumPyro, or implement a full marginalized likelihood.
In this 2026-10-28 sweep, vector-valued Rust dual numbers, Rust reverse mode,
default-thread gradient performance and OzSTAR/OpenBLAS were not measured.
The 2026-10-29 follow-up above adds vector forward mode.

### BLAS sweep and threading controls, 2026-10-28

The BLAS implementation passes the complete 14-case sweep, including fixed
inputs, two-noise sampling-style calls with fresh covariance copies, and native
five-parameter dynamics. All routes whiten the residual and every design column.
Each run uses CPU float64, the release extension, five warmups and 51 interleaved
samples per route. Software versions, the benchmark script and ordered pulsar
block fixture match the 2026-10-27 baseline. The new extension SHA256 is
`ecf6fc748bed4addc97edcf01805f1e281128101e4672723297ba7d9ac3d2725`;
its linked libraries and symbols confirm Apple Accelerate and `cblas_dtrsm`.

Two full sweeps are retained: default Accelerate settings (`results/rust-jax-blas-local-20261028.json`)
and Accelerate limited to one thread (`results/rust-jax-blas-accelerate-one-thread-local-20261028.json`).
The default run had `VECLIB_MAXIMUM_THREADS`, `OMP_NUM_THREADS`,
`OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` and `XLA_FLAGS` unset. The second run
sets only `VECLIB_MAXIMUM_THREADS=1`, for the entire Python process, including
JAX. This execution context is recorded here because the main sweep's JSON does
not capture thread environment variables. No production default was changed.

Warm full-dynamics medians, milliseconds. Each call varies tau, ratio, Q_xitot,
p_xic and measurement covariance scale; all parameter-dependent construction,
residual/design whitening, binding work and output disposal are timed.

| Case | Previous nalgebra Rust | BLAS default | BLAS one thread | JAX with same thread setting | JAX / BLAS one thread |
| --- | ---: | ---: | ---: | ---: | ---: |
| tiny | 0.007 | 0.007 | 0.007 | 0.057 | 7.60 |
| short | 0.034 | 0.032 | 0.030 | 0.109 | 3.70 |
| baseline | 0.245 | 0.233 | 0.219 | 0.718 | 3.27 |
| long | 2.196 | 1.967 | 1.855 | 5.234 | 2.82 |
| scalar_blocks | 0.502 | 0.511 | 0.478 | 1.605 | 3.36 |
| wide_blocks | 0.240 | 0.187 | 0.183 | 0.367 | 2.00 |
| uneven_blocks | 0.295 | 0.259 | 0.254 | 1.160 | 4.57 |
| no_design | 0.125 | 0.136 | 0.136 | 0.448 | 3.30 |
| many_columns | 1.065 | 1.701 | 0.902 | 1.118 | 1.24 |
| original_coordinates | 0.252 | 0.213 | 0.219 | 0.707 | 3.23 |
| weak_process | 0.243 | 0.214 | 0.215 | 0.697 | 3.24 |
| strong_process | 0.250 | 0.216 | 0.213 | 0.686 | 3.22 |
| j0437_dimensions | 11.139 | 11.840 | 7.504 | 41.039 | 5.47 |
| j0740_dimensions | 14.857 | 9.172 | 9.709 | 15.025 | 1.55 |

The previous column comes from the saved 2026-10-27 run; it is a historical
comparison, not a same-process isolation of the solver change. Dedicated
confirmation runs reproduce the main effects. With default settings,
confirmation medians (`results/rust-jax-blas-confirmation-local-20261028.json`)
are 1.674, 11.894 and 9.405 ms for many_columns, J0437 and J0740. With one
Accelerate thread, confirmation medians (`results/rust-jax-blas-accelerate-one-thread-confirmation-local-20261028.json`)
are 0.917, 7.261 and 8.774 ms; matching JAX medians are 1.121, 39.897 and
13.772 ms. The J0740 Rust p10–p90 range is 9.288–10.275 ms in the full sweep
and 8.659–9.085 ms in confirmation. This between-run variation also affects
JAX; the speed ratio stays near 1.55–1.57. Percentiles describe samples, not
confidence intervals. The one-thread JAX many_columns result also improves
from 1.771 to 1.118 ms, so comparing it only with default-setting JAX would
overstate Rust's advantage.

**Separating allocation from solver selection.** The new
[Python exporter](../scripts/benchmark_solver_backends.py) feeds the existing
canonical fixtures into a [native control runner](../rust_core/examples/benchmark_solver_backends.rs).
Three monomorphized filters run in one process with rotating execution order:
nalgebra with the former extra RHS allocation/copy, nalgebra in place, and BLAS
in place. Everything else uses the current filter. Parsing and model preparation
are outside these timers; fresh initial moments, filtering and output allocation
and disposal are inside. All three outputs agree at `rtol=atol=1e-10`.

Whole-core median milliseconds from default controls (`results/solver-backend-controls-local-20261028.json`)
and one-thread controls (`results/solver-backend-controls-accelerate-one-thread-local-20261028.json`):

| Case | Default: copying nalgebra | Default: in-place nalgebra | Default: BLAS | One thread: copying nalgebra | One thread: in-place nalgebra | One thread: BLAS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| many_columns | 0.925 | 0.898 | 1.564 | 0.944 | 0.922 | 0.818 |
| j0437_dimensions | 9.172 | 8.831 | 11.027 | 8.914 | 8.838 | 6.189 |
| j0740_dimensions | 12.521 | 12.312 | 7.731 | 12.592 | 12.420 | 7.587 |

The source, executable and serialized-input hashes match between the two control
runs. Removing the extra copy saves about 1–4% on these cases. Under default
settings, BLAS improves the wider J0740 blocks by about 37% against in-place
nalgebra, but regresses J0437 and many_columns. Changing only the threading
setting lowers BLAS core time by 44% for J0437 and 48% for many_columns, while
nalgebra is nearly unchanged. This implicates Accelerate's threading policy as
a major source of the default-setting cost. The exact internal worker count and
scheduling were not profiled. Repeated small solves offer little work over which
to amortize threading overhead: J0437 has 2075 blocks, including 1688 four-row
blocks; many_columns has 256 four-row blocks. J0740 has 358 blocks averaging
37.43 rows. With one thread, BLAS beats same-process in-place nalgebra by about
30%, 11% and 39% for J0437, many_columns and J0740, respectively.

The default controls also include no_design, baseline and wide_blocks. With no
design, all three timings are about 0.13 ms and their sample ranges overlap;
the changed design solve is skipped. The historical no_design difference in
the full sweep therefore should not be attributed to BLAS solve cost. Only
the design triangular solve uses the new backend; other matrix operations
still use the existing implementation.

**Sampling-style copying costs remain included.** Two-noise warm medians under
the one-thread setting, milliseconds:

| Case | Ordinary Rust + fresh NumPy covariance preparation | Prepared Rust + fresh NumPy covariance preparation | Rust native noise | JAX noise |
| --- | ---: | ---: | ---: | ---: |
| baseline | 0.582 | 0.450 | 0.216 | 0.717 |
| long | 4.743 | 3.714 | 1.865 | 5.340 |
| many_columns | 1.320 | 1.136 | 0.907 | 1.115 |
| j0437_dimensions | 11.819 | 10.166 | 7.279 | 40.228 |
| j0740_dimensions | 11.439 | 10.193 | 9.334 | 14.893 |

The first two columns include per-evaluation covariance allocations, Python
containers, copies into Rust and disposal. Native noise takes two scalars and
updates native buffers; the five-parameter table additionally rebuilds dynamics
in Rust. Each route's initial copies and preparation are charged once in its
JSON lifecycle totals. Noise-only and full-dynamics measurements use different
parameter points and separate timing batches; small differences between them
do not establish that rebuilding dynamics is free or accelerates the solve.

Full-dynamics preparation-inclusive accounting for the one-thread full sweep,
milliseconds:

| Case | Shared fixture setup | Rust backend setup | JAX backend setup incl. compile | Rust setup + first | JAX setup + first | Rust setup + 51 evaluations | JAX setup + 51 evaluations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| j0437_dimensions | 382.87 | 3.46 | 221.64 | 393.55 | 646.03 | 773.99 | 2714.73 |
| j0740_dimensions | 437.68 | 2.63 | 274.82 | 450.23 | 728.81 | 941.98 | 1492.37 |

These totals charge common setup, backend preparation, the measured first call
and 50 warmed calls. Rust backend setup includes copying fixed observations,
design, cadence and noise templates. JAX setup includes transfers and compilation.
Common fixture setup includes baseline JAX model construction and is affected
by the earlier in-process shape cache; it is shared accounting, not minimal
independent cold-process startup. Imports, extension builds, validation runs,
warmups and final prepared-object disposal are outside these lifecycle totals.

Separately instrumented full-dynamics phase medians under the one-thread setting:

| Case | Dynamics / initial state / R | Filtering core | NumPy output | Other binding / timers |
| --- | ---: | ---: | ---: | ---: |
| many_columns | 0.0076 | 0.7807 | 0.1098 | 0.0011 |
| j0437_dimensions | 0.1988 | 6.6867 | 0.5832 | 0.0083 |
| j0740_dimensions | 0.7023 | 8.3336 | 0.5693 | 0.0165 |

The core still dominates; aggregate binding medians are 0.593 ms for J0437 and
0.585 ms for J0740. Independently measured phase medians need not sum to the
uninstrumented timing. The matched backend controls use fixed baseline dynamics,
so their core medians also need not equal these alternating-parameter profiles.

All 14 cases pass numerical agreement for fixed inputs and both parameter
points in each sampling-style slice, including every whitened design column.
Maximum full-dynamics absolute errors are `6.7e-16` for residuals, `1.6e-12`
for design and `1.75e-10` for the summed log determinant; the latter passes
the combined `rtol=atol=1e-10` criterion. These cases retain real ordered block
sizes, with 105 design columns for J0437 and 82 for J0740, but synthetic
numerical values. JAX still uses padded blocks and Rust realized blocks, as
documented below. This sweep measures f64 whitening, not full likelihoods,
gradients or an actual sampler. OzSTAR/OpenBLAS performance remains unmeasured;
the Accelerate threading result does not prescribe an OpenBLAS thread setting.

Reproduce in fresh processes, choosing new output names:

```bash
.venv/bin/python scripts/benchmark_rust_jax.py \
  --repeat 51 --warmups 5 --output /tmp/rust-jax-blas-default.json
VECLIB_MAXIMUM_THREADS=1 .venv/bin/python scripts/benchmark_rust_jax.py \
  --repeat 51 --warmups 5 --output /tmp/rust-jax-blas-one-thread.json
.venv/bin/python scripts/benchmark_solver_backends.py \
  --repeat 51 --warmups 5 --output /tmp/solver-controls-default.json
VECLIB_MAXIMUM_THREADS=1 .venv/bin/python scripts/benchmark_solver_backends.py \
  --cases many_columns j0437_dimensions j0740_dimensions \
  --repeat 51 --warmups 5 --output /tmp/solver-controls-one-thread.json
```

The default reproduction assumes the environment variables listed above are
unset. The control driver builds its release example and records source/input
hashes, all samples and thread settings. The main sweep uses the installed
release extension and records its hash. Confirmation sweeps use the same main
command with `--cases many_columns j0437_dimensions j0740_dimensions`.

### J0740 core profile and block verification, 2026-10-27

Before profiling, both input files were reloaded with the main project's
`SpinPulsar.from_feather` and `build_timing_observation_model`, using their saved
measurement configurations. **Every ordered block size matches the benchmark
fixture exactly. No correction was necessary.** Input, config and relevant
source hashes also match the fixture. The
verification artifact (`results/pulsar-block-verification-20261027.json`)
contains the complete size histograms and comparison results.

| Pulsar | Real rows | Blocks | Min–max rows/block | Mean rows/block |
| --- | ---: | ---: | ---: | ---: |
| J0437 | 11637 | 2075 | 1–31 | 5.61 |
| J0740 | 13401 | 358 | 1–59 | 37.43 |

These are the production physical measurement blocks: connected components
of Discovery global epochs and the configured ECORR supports, ordered by
nominal-error-weighted state time. Their sizes are not uniform. J0437 has 1688
four-row blocks, with other sizes retained; J0740 has a broad distribution.
The benchmark uses each full sequence once. It does not replace real blocks
by equal widths, the average, or the maximum. Only the JAX storage is padded.
The new regression checks compare the prepared workload's complete ordered
`obs_dim_by_epoch` against each fixture, in addition to its total and maximum.
The focused numerical and fixture suite passes 43 tests.

Profiling uses the **unchanged release binary** from the preceding benchmark.
`scripts/profile_rust_whitening.py` (historical `scripts/profile_rust_whitening.py`)
supports repeated native sampling and matched design-column controls. The latter
reuse the existing five-parameter benchmark, alternate the same two physical
points, check numerical agreement, synchronize JAX, and retain setup accounting.

J0740 column controls, 51 samples and five warmups; all timings in ms:

| Design columns | Rust full evaluation | JAX full evaluation | Rust core only |
| --- | ---: | ---: | ---: |
| 0 | 3.819 | 7.065 | 3.118 |
| 16 | 5.750 | 8.955 | 4.953 |
| 82 (realistic count) | 13.920 | 14.076 | 12.536 |
| 128 | 20.319 | 17.041 | 18.064 |

The observation/block sequence, covariance construction, residual and cadence
stay fixed across these controls. Additional columns extend the same synthetic
basis. Removing columns changes the whitening workload; this is a diagnostic,
not a valid substitute for the requested model. All eight parameter-point
comparisons pass the benchmark's `rtol=atol=1e-10` checks. Core times come from
separate instrumented calls, so their differences are not an exact additive
decomposition of the full-evaluation medians.

The native sample captures 3785 stacks inside `KalmanFilter::run_whitening`.
Inclusive shares of those core samples are:

| Operation | Core sample share |
| --- | ---: |
| Design whitening, `L * whitened_design = design_innovation` | 58.94% |
| Innovation covariance Cholesky factorization | 9.91% |
| Kalman gain Cholesky solve | 6.45% |
| Auxiliary gain × design-innovation product | 3.83% |
| Joseph update's gain × R product | 2.17% |
| Residual whitening solve | 0.82% |
| Other core arithmetic, allocation, copying, packing and cleanup | 17.89% |

The dominant design solve is distinguished from the residual solve by its
caller address. The saved disassembly shows the design call inside a loop over
columns, while the residual call occurs once. This agrees with nalgebra 0.35.0's
`linalg/solve.rs`: `solve_lower_triangular_mut` visits each right-hand-side
column separately and calls `solve_lower_triangular_vector_mut`, which performs
forward substitution with short `axpy` updates and diagonal checks. At 82 columns
and 358 epochs, this is 29,356 separate vector solves per evaluation. The wide
real blocks make that approximately quadratic-in-block-width work expensive.

The saved **optimized JAX HLO** instead contains a single `lapack_dtrsm_ffi`
custom call for the `59 x 82` design right-hand side in each scan step, plus
`lapack_dpotrf_ffi` for Cholesky. JAX therefore uses the BLAS matrix triangular
solve, whereas the current Rust route uses nalgebra's column-wise solve.
This is concrete evidence of different kernel choices, not a Python-versus-Rust
interpreter comparison. The sampling and column controls identify the dominant
Rust cost; they do not directly measure each individual JAX kernel's duration.

At K=82, the independent phase timers report 12.536 ms in the Rust core,
0.640 ms rebuilding dynamics/R, 0.475 ms converting outputs, and about 0.003 ms
in other binding/timer work. Repeating the experiment moves the small overall
Rust/JAX advantage across unity: this run's p10–p90 ranges are 13.646–14.775 ms
and 13.837–14.230 ms. The stable result is that design-column work erases the
clear Rust advantage seen at K=0/16, not that either backend always wins at K=82.

The first optimization target is the **multiple-right-hand-side triangular
solve**, with numerical parity and both pulsar shapes retained as acceptance
checks. Avoiding the extra `chol_s.l()` factor copy and reusing temporary buffers
may help, but the profile does not support treating those as the primary cause.
Any future f64 BLAS specialization must preserve the existing generic/dual-number
path. No production kernel or scientific model was changed by this profiling.

Reproduce the controls and collect a native macOS sample:

```bash
.venv/bin/python scripts/profile_rust_whitening.py --case j0740_dimensions \
  --output benchmark/results/j0740-controls-MACHINE.json

.venv/bin/python scripts/profile_rust_whitening.py --case j0740_dimensions \
  --sample-backend rust --seconds 30 \
  --output benchmark/results/j0740-sample-MACHINE.json
# In another terminal, use the PID printed by READY:
sample PID 5 1 -file benchmark/results/j0740-sample-MACHINE.txt
```

Sampling setup and correctness checks finish before `READY`. Sampler-perturbed
loop throughput is not used as a performance result. The runner also accepts
`--sample-backend jax` and saves optimized HLO beside sampling metadata. Outputs
are never overwritten. Evidence:
column controls (`results/j0740-column-controls-20261027.json`),
sampling metadata (`results/j0740-rust-sampling-20261027.json`),
raw native stacks (`results/j0740-rust-sampling-20261027.txt`),
classified core samples (`results/j0740-core-breakdown-20261027.json`),
JAX HLO (`results/j0740-rust-sampling-20261027.hlo.txt`),
Rust solve-loop disassembly (`results/j0740-triangular-solve-disassembly-20261027.txt`).
The numerical values and cadence remain synthetic; this profiles real block
dimensions and realistic column counts, not a complete real-data likelihood.

### Full-dynamics and pulsar-dimension results, 2026-10-27

The schema-v6 artifact (`results/rust-jax-full-dynamics-local-20261027.json`)
reruns all fixed-input and two-noise routes and adds the five-parameter workload
for all 14 cases. It uses the release extension, CPU float64, 51 interleaved
samples per route and five warmups, on macOS arm64 with Python 3.11.9,
NumPy 2.4.6, JAX/jaxlib 0.10.2 and Rust 1.97.1. The artifact records source,
extension and dimension-fixture hashes, all samples, preparation and phase timings.

**Full dynamics plus residual/design whitening**, warm median milliseconds:

| Case | Rust | JAX | JAX / Rust |
| --- | ---: | ---: | ---: |
| tiny | 0.007 | 0.054 | 7.61 |
| short | 0.034 | 0.121 | 3.52 |
| baseline | 0.245 | 0.691 | 2.82 |
| long | 2.196 | 5.218 | 2.38 |
| scalar_blocks | 0.502 | 1.623 | 3.23 |
| wide_blocks | 0.240 | 0.363 | 1.51 |
| uneven_blocks | 0.295 | 1.151 | 3.91 |
| no_design | 0.125 | 0.440 | 3.51 |
| many_columns | 1.065 | 1.735 | 1.63 |
| original_coordinates | 0.252 | 0.709 | 2.81 |
| weak_process | 0.243 | 0.688 | 2.83 |
| strong_process | 0.250 | 0.689 | 2.75 |
| j0437_dimensions | 11.139 | 39.908 | 3.58 |
| j0740_dimensions | 14.857 | 14.376 | 0.97 |

J0437's p10–p90 intervals are 10.836–11.740 ms (Rust) and 39.775–40.117 ms
(JAX). J0740's intervals overlap: 14.162–15.823 ms and 13.900–15.015 ms,
respectively. JAX's 3.3% median advantage on J0740 in this run is small relative
to that spread; it is not evidence of a robust winner. These are sample
percentiles, not confidence intervals.

The same run's two-noise controls remain useful for seeing what the prepared
interfaces save. These are medians in ms with parameter-dependent preparation
inside every evaluation:

| Case | Ordinary Rust + NumPy preparation | Prepared Rust + NumPy preparation | Rust native noise | JAX noise |
| --- | ---: | ---: | ---: | ---: |
| baseline | 0.571 | 0.452 | 0.241 | 0.691 |
| long | 4.999 | 4.010 | 2.206 | 5.340 |
| many_columns | 1.488 | 1.310 | 1.030 | 1.772 |
| j0437_dimensions | 15.225 | 13.618 | 10.821 | 40.127 |
| j0740_dimensions | 15.796 | 14.724 | 14.550 | 13.999 |

Rebuilding the full dynamics adds little relative to filtering these workloads.
It does not inherently accelerate the existing noise-only evaluator: the two
workloads use different parameter points and are measured in separate batches.
Small decreases such as long's 2.206 to 2.196 ms are timing variation, not a
speed benefit from doing more arithmetic. The material saving over Python
preparation is still removal of per-evaluation NumPy allocation, array borrowing,
copying and container construction.

Separately instrumented Rust full-dynamics phase medians, in ms:

| Case | Dynamics / initial state / R | Filtering core | NumPy output | Other binding / timers |
| --- | ---: | ---: | ---: | ---: |
| baseline | 0.0075 | 0.2304 | 0.0072 | 0.0010 |
| long | 0.0576 | 2.1020 | 0.0653 | 0.0012 |
| many_columns | 0.0076 | 0.9268 | 0.1110 | 0.0011 |
| j0437_dimensions | 0.1927 | 10.2575 | 0.5680 | 0.0075 |
| j0740_dimensions | 0.7008 | 13.2715 | 0.5945 | 0.0167 |

The filter remains the dominant cost; binding totals are about 0.579 ms for
J0437 and 0.614 ms for J0740. Phase medians are measured in a separate batch
and need not sum to the uninstrumented median. J0437's JAX layout has 64,325
rows for 11,637 real observations (81.9% padding); J0740 has 21,122 for 13,401
(36.6%). Rust operates on real blocks. J0740 also has much wider real blocks:
mean 37.43 versus 5.61 rows, and max 59 versus 31. Its sum of squared block
sizes is 603,905 versus 143,085; its sum of cubed block sizes is 29,142,477
versus 3,163,431. These are workload counts, not runtime predictions, but
explain why fewer epochs do not imply a cheaper filter or covariance update.
The speed ratios compare these concrete padded-JAX and variable-block-Rust
implementations, not languages independently of layout and kernels.

**Setup-inclusive accounting**, full-dynamics workload, milliseconds:

| Case | Shared setup | Rust backend setup | JAX backend setup incl. compilation | Rust setup + first | JAX setup + first | Rust setup + 51 evaluations | JAX setup + 51 evaluations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 348.34 | 0.23 | 118.56 | 348.84 | 468.35 | 361.22 | 503.03 |
| long | 363.23 | 1.87 | 131.78 | 367.45 | 501.10 | 477.36 | 762.25 |
| many_columns | 5.15 | 0.31 | 134.03 | 6.58 | 141.68 | 59.97 | 227.82 |
| j0437_dimensions | 359.72 | 3.40 | 192.29 | 373.85 | 594.78 | 935.79 | 2592.95 |
| j0740_dimensions | 404.42 | 2.42 | 180.19 | 420.72 | 599.77 | 1219.00 | 1345.35 |

Each 51-evaluation total includes the measured first execution and 50 warmed
calls, all initial backend copies and JAX lowering/compilation. This short
sequence can favor Rust overall even when warm throughput is comparable, as
for J0740. The shared fixture includes baseline JAX model construction; its
shape-dependent in-process compilation/cache state explains the much smaller
setup of later same-shape cases such as many_columns. These totals are not
independent fresh-process startup measurements or complete sampler runtimes.

All 14 cases agree for residuals, all whitened design columns and log determinant
at both physical parameter points using `rtol=atol=1e-10`. Maximum absolute
differences in the full-dynamics workload are `6.7e-16`, `2.1e-12`, and `1.75e-10`,
respectively; the latter is on a large summed log determinant and passes the
combined relative/absolute tolerance. The focused Python suite passes **41 tests**,
including dense-Cholesky checks on small cases, both coordinate systems,
independent changes in tau/ratio/p_xic, small/large dt/tau, fraction endpoints,
nonzero fixed lag, ownership and error recovery. This establishes implementation
parity over those checks, not real-data inference validity. The pulsar cases
match dimensions and block layouts; their design values and observations remain
synthetic, and no GP marginalization or sampler is timed.

### Native covariance-construction results, 2026-10-27

The schema-v5 artifact (`results/rust-jax-native-noise-local-20261027.json`)
reruns all 12 cases with a rebuilt release extension, five warmups and 51
samples per route on CPU/float64. The environment remains macOS arm64, Python
3.11.9, NumPy 2.4.6, JAX/jaxlib 0.10.2 and Rust 1.97.1. **38 focused Python
tests passed**, including comparison with rebuilt physical models in both
coordinate systems, noncompounding repeated scalings, zero process noise,
caller mutation, mixed scalar/matrix calls and recovery after invalid inputs
or a singular innovation. All benchmark output comparisons passed at
`rtol=atol=1e-10`. Script/binary hashes and all sample counts were checked.

Sampling-style medians below include all work that must happen **on each
evaluation**. Both matrix-input Rust routes construct new NumPy covariances
inside their timers; native-noise Rust constructs them internally from two
multipliers; JAX scales and filters inside its synchronized compiled call.
All Rust routes include NumPy output conversion and disposal.

| Case | Ordinary Rust (ms) | Prepared matrices (ms) | Native noise (ms) | JAX (ms) |
| --- | ---: | ---: | ---: | ---: |
| tiny | 0.035 | 0.020 | 0.006 | 0.044 |
| short | 0.081 | 0.060 | 0.032 | 0.120 |
| baseline | 0.605 | 0.484 | 0.259 | 0.698 |
| long | 4.997 | 4.042 | 2.273 | 5.313 |
| scalar_blocks | 1.812 | 1.368 | 0.502 | 1.590 |
| wide_blocks | 0.338 | 0.298 | 0.247 | 0.356 |
| uneven_blocks | 0.646 | 0.543 | 0.298 | 1.143 |
| no_design | 0.460 | 0.355 | 0.126 | 0.448 |
| many_columns | 2.095 | 1.844 | 1.503 | 1.849 |
| original_coordinates | 0.783 | 0.625 | 0.332 | 0.767 |
| weak_process | 0.787 | 0.626 | 0.333 | 0.733 |
| strong_process | 0.803 | 0.630 | 0.334 | 0.762 |

Against the prepared matrix route, native covariance construction gives
1.87x speedup for the baseline, 1.78x for long, 2.72x for scalar blocks and
2.82x for no design. Against JAX, the respective ratios are 2.69x, 2.34x,
3.17x and 3.55x. The gain is smaller for wide blocks and many design columns,
where more of the work is already in the numerical filter.

The profile at `(1, 1)` separates the unchanged filter from input handling and
native covariance arithmetic:

| Case / route | Covariance construction (ms) | Binding overhead (ms) | Filter core (ms) |
| --- | ---: | ---: | ---: |
| baseline / rust_prepared | Python; outside this profile | 0.050042 | 0.240792 |
| baseline / rust_native_noise | 0.004833 | 0.007542 | 0.242834 |
| long / rust_prepared | Python; outside this profile | 0.392500 | 2.162792 |
| long / rust_native_noise | 0.038334 | 0.059541 | 2.142167 |

The native path removes per-epoch Python multiplications, NumPy allocations,
argument-list construction, read-borrow registration and covariance transfers.
It writes every new covariance from immutable native templates directly into
existing buffers. The filtering algorithm and its output allocation remain
unchanged; the measured core is approximately the same across these routes.
Residual binding cost is mostly output conversion. Scalar extraction can be
below the timer resolution; a reported zero does not establish zero overhead.
Native covariance construction is excluded from `binding_total` and included
in `native_total`. This prevents relabeling useful arithmetic as binding work.

One-time preparation is included in the following separate accounting. Backend
setup includes view/container creation, all native template copies and work
buffers, and parameter-point creation. JAX setup includes transfers and sampling
compilation. The last four columns report
`(shared fixture setup + backend setup + sum of 51 evaluations) / 51`:

| Case | Shared fixture once (ms) | Native setup once (ms) | Ordinary Rust (ms/eval) | Prepared matrices (ms/eval) | Native noise (ms/eval) | JAX (ms/eval) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 350.718 | 0.395 | 7.494 | 7.370 | 7.148 | 9.299 |
| long | 372.637 | 2.816 | 12.463 | 11.441 | 9.651 | 14.452 |
| scalar_blocks | 353.079 | 1.218 | 8.787 | 8.328 | 7.451 | 9.890 |
| uneven_blocks | 4.589 | 0.374 | 0.749 | 0.642 | 0.396 | 3.051 |
| no_design | 4.396 | 0.319 | 0.557 | 0.450 | 0.220 | 2.130 |

For the baseline, backend preparation is 0.557 ms for ordinary Rust, 0.404 ms
for prepared matrices, 0.395 ms for native noise and 87.826 ms for JAX. Both
prepared routes now pay for immutable covariance templates at construction;
the scalar route saves only the Python covariance-argument list preparation
at startup. It does not receive free initialization. The shared 350.718 ms
fixture construction dominates a short, 51-evaluation session and is charged
equally to all routes. This is phase-based cost accounting with in-process
caches, not a fresh-process startup experiment. Setup plus first evaluation
and all raw samples are retained in the JSON. Build/import time, warmups,
validation and final cached-object destruction remain outside the scope.

Timings varied during this run. Baseline native-noise p10–p90 is
0.247–0.278 ms versus 0.466–0.499 ms for prepared matrices; long-case ranges
are 2.223–2.381 versus 3.939–4.260 ms. Many-column samples are broader:
1.341–1.671 ms native and 1.572–1.976 ms prepared, with overlapping ranges.
Use the interleaved comparisons from this artifact; differences from the
2026-10-22 run cannot all be attributed to code. Separately measured phase
medians need not add to uninstrumented call medians.

The original fixed-input sweep was also rerun; its medians are below. The
native-noise column includes constructing covariances from unit multipliers:

| Case | Rust views (ms) | Rust owned (ms) | Prepared matrices (ms) | Native noise (ms) | JAX (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| tiny | 0.019 | 0.016 | 0.008 | 0.005 | 0.034 |
| short | 0.060 | 0.056 | 0.039 | 0.033 | 0.111 |
| baseline | 0.438 | 0.418 | 0.294 | 0.258 | 0.696 |
| long | 4.579 | 4.519 | 3.094 | 2.797 | 5.615 |
| scalar_blocks | 1.167 | 1.129 | 0.654 | 0.505 | 1.644 |
| wide_blocks | 0.291 | 0.285 | 0.248 | 0.246 | 0.356 |
| uneven_blocks | 0.479 | 0.469 | 0.334 | 0.297 | 1.136 |
| no_design | 0.289 | 0.275 | 0.162 | 0.124 | 0.439 |
| many_columns | 1.421 | 1.437 | 1.219 | 1.108 | 1.767 |
| original_coordinates | 0.555 | 0.545 | 0.378 | 0.330 | 0.744 |
| weak_process | 0.557 | 0.550 | 0.378 | 0.336 | 0.735 |
| strong_process | 0.564 | 0.553 | 0.386 | 0.332 | 0.748 |

The scientific scope remains the same two variance multipliers at fixed
`tau/ratio/p_xic`, dynamics, initial mean and design. General physical-model
rebuilding, full likelihoods, gradients and sampler throughput are unmeasured.

### Prepared-interface results, 2026-10-22

The schema-v4 artifact (`results/rust-jax-prepared-local-20261022.json`) contains
all 12 scenarios, five warmups and 51 samples per route, using a rebuilt release
extension on macOS arm64, Python 3.11.9, NumPy 2.4.6, JAX/jaxlib 0.10.2 and
Rust 1.97.1. All numerical checks passed. The focused Python suite reports
**33 passed** and the Rust library suite **11 passed**. New tests cover fixed
input ownership, A/B/A evaluations with nonuniform covariance changes, shared
strided buffers, independent outputs and recovery after late invalid updates.

Fixed-input warm API medians, in milliseconds (prepared calls still transfer
all covariances on every call):

| Case | Rust views | Rust owned | Rust prepared | JAX |
| --- | ---: | ---: | ---: | ---: |
| tiny | 0.019 | 0.014 | 0.008 | 0.033 |
| short | 0.057 | 0.056 | 0.038 | 0.106 |
| baseline | 0.401 | 0.387 | 0.271 | 0.680 |
| long | 3.473 | 3.418 | 2.465 | 5.244 |
| scalar_blocks | 1.105 | 1.088 | 0.643 | 1.612 |
| wide_blocks | 0.277 | 0.268 | 0.234 | 0.360 |
| uneven_blocks | 0.444 | 0.430 | 0.311 | 1.141 |
| no_design | 0.302 | 0.291 | 0.171 | 0.451 |
| many_columns | 1.323 | 1.327 | 1.136 | 1.720 |
| original_coordinates | 0.410 | 0.404 | 0.276 | 0.690 |
| weak_process | 0.410 | 0.396 | 0.282 | 0.684 |
| strong_process | 0.411 | 0.399 | 0.278 | 0.686 |

Sampling-style warm medians below include **every evaluation's fresh NumPy
`P0/Q/R` construction, argument construction, copying into Rust, filtering,
output conversion and disposal**. JAX includes scaling inside its synchronized
compiled call. The final column separately reports one-time prepared setup:
Python view/container construction, native ownership copies, covariance argument
selection and parameter-point creation. Shared fixture construction is additional.

| Case | Ordinary Rust (ms) | Prepared Rust (ms) | JAX (ms) | Prepared setup once (ms) |
| --- | ---: | ---: | ---: | ---: |
| tiny | 0.031 | 0.019 | 0.043 | 0.158 |
| short | 0.077 | 0.057 | 0.117 | 0.054 |
| baseline | 0.564 | 0.448 | 0.682 | 0.330 |
| long | 4.805 | 3.900 | 5.214 | 2.812 |
| scalar_blocks | 1.699 | 1.316 | 1.619 | 1.197 |
| wide_blocks | 0.319 | 0.280 | 0.358 | 0.118 |
| uneven_blocks | 0.684 | 0.567 | 1.195 | 0.360 |
| no_design | 0.443 | 0.342 | 0.432 | 0.360 |
| many_columns | 1.521 | 1.345 | 1.727 | 0.402 |
| original_coordinates | 0.574 | 0.461 | 0.685 | 0.358 |
| weak_process | 0.568 | 0.460 | 0.685 | 0.341 |
| strong_process | 0.562 | 0.444 | 0.692 | 0.326 |

Prepared evaluation is 1.26x faster than ordinary Rust in the baseline and
1.23x in the long case. Scalar blocks change from ordinary Rust being slower
than JAX (1.699 versus 1.620 ms) to prepared Rust being faster (1.316 ms).
The no-design case also becomes clearly faster than JAX: 0.342 versus 0.432 ms.
Scalar-block p10–p90 ranges are 1.280–1.369 ms for prepared Rust and
1.609–1.629 ms for JAX; no-design ranges are 0.324–0.366 and 0.427–0.454 ms.
These comparisons use the same fresh run, rather than attributing changes
against an older run entirely to the code edit.

The direct profiles explain the gain:

| Case / route | Input extraction + copying (ms) | Total binding (ms) | Core (ms) |
| --- | ---: | ---: | ---: |
| baseline / rust_owned | 0.158 | 0.176 | 0.234 |
| baseline / rust_prepared | 0.041 | 0.049 | 0.230 |
| long / rust_owned | 1.259 | 1.397 | 2.077 |
| long / rust_prepared | 0.317 | 0.381 | 2.100 |

Core timing stays approximately unchanged. The prepared path avoids repeatedly
extracting, validating, allocating, copying and disposing of the fixed inputs,
and updates the existing covariance buffers. The sampling path also avoids
rebuilding tuples containing fixed fields. It still pays for NumPy covariance
allocations and Python loops: long-case sampling takes 3.900 ms versus 2.465 ms
for the prepared API with already-constructed covariances. That difference is
between two measured workloads, not a separately instrumented phase.

To include **all measured one-time preparation**, the following table reports
`(common fixture setup + backend setup + sum of 51 evaluation samples) / 51`.
JAX backend setup includes synchronized transfers and the sampling executable's
lowering/compilation. Values are amortized means, not the warm medians above.

| Case | Shared fixture once (ms) | Ordinary Rust (ms/eval) | Prepared Rust (ms/eval) | JAX (ms/eval) |
| --- | ---: | ---: | ---: | ---: |
| baseline | 325.271 | 6.953 | 6.833 | 8.797 |
| long | 337.085 | 11.482 | 10.549 | 13.579 |
| scalar_blocks | 326.053 | 8.163 | 7.743 | 9.317 |
| uneven_blocks | 4.363 | 0.779 | 0.660 | 3.594 |
| no_design | 4.696 | 0.550 | 0.443 | 2.139 |

For example, baseline backend preparation is 0.525 ms for ordinary Rust,
0.330 ms for prepared Rust and 88.520 ms for JAX, on top of the shared 325.271 ms
fixture build. Thus caching does not require a larger startup cost than the
independent-NumPy-input route in this case. Tiny-case prepared startup is higher
(0.158 versus 0.045 ms), so its warm-call advantage alone does not establish
a one-call advantage. The JSON also records setup plus first evaluation for
every case. Common setup includes eager JAX model construction and benefits
from earlier cases' in-process caches; it should not be interpreted as a
standalone cold-start scaling study. No sampler, full likelihood, or gradient
benchmark is implied by these covariance-only results.

### Cause of the previous shared-view penalty

The previous binding followed this source chain in **PyO3 0.29.2 / rust-numpy 0.29.0**:

1. `run_whitening` accepted `Vec<NumpyTransition>` and `Vec<NumpyEpoch>` whose
   members are `PyReadonlyArray`. PyO3 extracts each entire vector before calling
   the function, keeping all those read-borrow guards alive together.
2. `numpy/src/borrow/mod.rs` implements `PyReadonlyArray::extract` by calling
   `array.readonly()`, which registers the borrow.
3. `numpy/src/borrow/shared.rs::base_address` follows the NumPy base-object chain.
   Distinct slices of the same parent buffer land in the same borrow-table bucket.
4. `BorrowFlags::acquire` scans that bucket for every new distinct view using
   `same_base_arrays.iter().any(...)` to check for conflicting writers. Even when
   all existing borrowers are readers, this scans the previous entries.

For E distinct views into one parent buffer, registration therefore visits
roughly `0 + 1 + ... + (E-1)` previous entries: **O(E²)** bookkeeping. Independent
arrays have separate base objects, so this particular scan does not grow with E.
The benchmark records whether all supplied views are C-contiguous; the baseline,
long, and scalar-block cases are, so their large difference does not require
strided input access. The native filter receives owned nalgebra matrices in both
routes, and its measured cost is similar.

To inspect the exact installed source locally:

```bash
rg -n 'same_base_arrays|fn base_address' \
  "$HOME"/.cargo/registry/src/*/numpy-0.29.0/src/borrow/shared.rs
rg -n 'fn extract|array.readonly' \
  "$HOME"/.cargo/registry/src/*/numpy-0.29.0/src/borrow/mod.rs
```

The binding now collects `Vec<Bound<PyAny>>`, which holds Python references
without borrowing NumPy data. Each conversion loop extracts one typed transition
or epoch, copies through the existing helpers, and releases its array borrows
before proceeding. At most one item's 3 or 4 borrows coexist with the two fixed
initial-state borrows. This removes the epoch-dependent growth in the borrow
table while retaining dtype, shape, and read-borrow checks. The Rust filter,
physical model, and Python-visible call signature are unchanged.

### Binding fix: fresh before/after comparison, 2026-10-12

The fresh before-fix run (`results/rust-jax-before-fix-local-20261012.json`)
and after-fix run (`results/rust-jax-after-fix-local-20261012.json`) each cover all
12 cases with five warmups and 51 samples per timing category. Both used release
builds. The after-fix artifact uses schema v3 to document the moved phase boundary;
the numerical workload and sampling-style preparation are unchanged. The focused
test suite now reports **23 passed**, including shared strided buffers and late
dtype, shape, tuple, and design-width failures followed by successful calls.

Uninstrumented API medians, in milliseconds:

| Case | Shared views before | Shared views after | Owned arrays after | JAX after |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 0.826 | 0.403 | 0.392 | 0.686 |
| Long | 31.564 | 3.392 | 3.336 | 5.245 |
| Scalar blocks | 8.400 | 1.119 | 1.092 | 1.580 |
| Uneven blocks | 0.883 | 0.449 | 0.447 | 1.125 |
| No design | 0.616 | 0.270 | 0.264 | 0.437 |

Shared-view API time drops by about **9.3x** for the long case and **7.5x** for
scalar blocks. It is now close to the owned-array route. The directly measured
long-case core is 2.063 ms before and 1.997 ms after; no core numerical code was
changed. The large reduction is in binding work:

| Long case, shared views | Before (ms) | After (ms) |
| --- | ---: | ---: |
| Input preparation: `extract + copy_to_rust` | 30.661 | 1.319 |
| Total binding overhead | 30.812 | 1.452 |
| Native whitening core | 2.063 | 1.997 |

The combined input-preparation medians are computed by adding the paired phase
samples before taking their median. These profiles are collected separately
from uninstrumented API timings. With only one item's read borrows alive, the
borrow table no longer grows with epoch count, so shared-parent conflict scans
stay bounded per item. Copies, validation, allocation, and output conversion
remain part of the measured API cost.

The unchanged sampling-style workload includes new `Q/P0/R` arrays, Python
argument construction, the binding's own Rust copies, and disposal on every call:

| Case | Rust with preparation before (ms) | Rust with preparation after (ms) | JAX after (ms) |
| --- | ---: | ---: | ---: |
| Baseline | 0.568 | 0.554 | 0.694 |
| Long | 5.002 | 4.700 | 5.245 |
| Scalar blocks | 1.867 | 1.772 | 1.597 |
| Uneven blocks | 0.624 | 0.614 | 1.133 |
| No design | 0.445 | 0.430 | 0.429 |

This workload already used independent arrays for both cached data and changed
covariances, so it did not incur the large shared-parent scan before the fix.
Its copying/allocation and Python loop costs therefore remain. The changes are
modest: long-case Rust p10–p90 is 4.742–5.294 ms before and 4.581–4.894 ms after,
with overlap. JAX, whose code was unchanged, also shifts from 5.316 to 5.245 ms.
The runs are sequential, so not all small differences can be attributed to the
binding edit; the large shared-view speedup is much clearer evidence.

In the after-fix run, Rust with preparation is about 1.25x faster than JAX for
the baseline, 1.12x for the long case, and 1.85x for uneven blocks. It remains
slower for scalar blocks, and the no-design case remains a tie. This is still
the defined two-noise-parameter whitening slice, not a full likelihood/gradient
or sampler benchmark.

### Profiled local run, 2026-10-12 (schema v2)

The profiled 12-case artifact (`results/rust-jax-profile-local-20261012.json`)
uses the same CPU/software environment as the initial run below, with five
warmups and 51 samples per route. The release library was rebuilt with the
private profiler. All numerical checks passed; the focused test suite reported
**16 passed**.

For the long case (8,192 observations, 2,048 epochs, 16 design columns), direct
instrumentation gives these median milliseconds:

| Phase | Shared views | Independent arrays |
| --- | ---: | ---: |
| Argument extraction / read-borrow registration | 28.803 | 0.589 |
| Copy and validate inputs into Rust | 0.695 | 0.836 |
| **Rust whitening core** | **2.000** | **1.988** |
| Convert output to NumPy | 0.062 | 0.061 |
| Dispose of native inputs | 0.077 | 0.077 |
| Other wrapper/timer overhead | 0.002 | 0.001 |
| Profiled total | 31.631 | 3.569 |
| **Total binding overhead (wall minus core)** | **29.635** | **1.567** |

The view penalty is concentrated in extraction, before the numerical core.
From 256 to 2,048 epochs, shared-view extraction rises from 0.527 to 28.803 ms,
consistent with the quadratic source-level scan. Core time rises from 0.233 to
2.000 ms. All inputs in these two uniform-block cases are C-contiguous.

Including parameter-dependent preparation changes the performance comparison:

| Case | Rust including preparation (ms) | JAX scaling + whitening (ms) | JAX / Rust |
| --- | ---: | ---: | ---: |
| Baseline | 0.562 | 0.696 | 1.24 |
| Long | 4.808 | 5.323 | 1.11 |
| Scalar blocks | 1.840 | 1.606 | 0.87 |
| Uneven blocks | 0.624 | 1.152 | 1.85 |
| No design | 0.438 | 0.435 | 0.99 |

For the long case, p10–p90 intervals are 4.711–5.003 ms (Rust) and
5.258–5.382 ms (JAX). The scalar-block result reverses the earlier comparison:
repeated input preparation makes Rust slower. The no-design intervals overlap,
so that result is effectively a tie in this run. The artifact contains the
complete 12-case profiles, parameter-point checks, and raw timing samples.

### Initial local run, 2026-10-12 (schema v1)

The saved 12-case result (`results/rust-jax-local-20261012.json`) used macOS ARM64,
JAX/jaxlib 0.10.2, Rust 1.97.1 with a release build, five warmups, and 51 measured
calls per route per case. All cases passed numerical comparisons. Median
milliseconds per whitening call were:

| Case | Rust views | Rust owned | JAX | JAX / Rust owned |
| --- | ---: | ---: | ---: | ---: |
| Tiny | 0.019 | 0.015 | 0.034 | 2.28 |
| Short | 0.063 | 0.058 | 0.106 | 1.85 |
| Baseline | 0.801 | 0.409 | 0.686 | 1.68 |
| Long | 31.904 | 3.703 | 5.318 | 1.44 |
| Scalar blocks | 8.133 | 1.240 | 1.615 | 1.30 |
| Wide blocks | 0.302 | 0.276 | 0.361 | 1.31 |
| Uneven blocks | 0.887 | 0.466 | 1.129 | 2.42 |
| No design | 0.606 | 0.290 | 0.431 | 1.49 |
| Many columns | 1.729 | 1.354 | 1.717 | 1.27 |
| Original coordinates | 0.813 | 0.437 | 0.682 | 1.56 |
| Weak process | 0.815 | 0.437 | 0.700 | 1.60 |
| Strong process | 0.815 | 0.425 | 0.686 | 1.61 |

Input storage changes the conclusion: for the long case, Rust with shared-buffer
views was about six times slower than JAX, while Rust with independent arrays
was about 1.44 times faster. Both Rust routes execute the same numerical core.
This initial run identified input handling as a substantial part of the API
cost but did not isolate the mechanism. The schema-v2 investigation above
provides that breakdown. No production filtering or binding code was changed
for this initial schema-v1 comparison.

## Canonical likelihood benchmark

[`scripts/benchmark_kf_runtime.py`](../scripts/benchmark_kf_runtime.py) measures
the same synthetic
`SpinPulsar -> assemble_runtime -> HybridModel` path used by
inference. It writes one schema-v6 JSON artifact; `--output` is required and an
existing artifact is not overwritten.

The assembled runtime retains only `config`, `spin_pulsar`, `hybrid_model`,
and `registry`. Benchmark calculations therefore reach the
physical, linear-design, and public measurement collaborators through the
hybrid model. The low-level Discovery adapter and timing-block storage are
accessed privately only to support benchmark instrumentation and preprocessing
diagnostics.

Run the default seven-case, one-factor sweep from the repository root:

```bash
uv run python scripts/benchmark_kf_runtime.py \
  --output benchmark/results/canonical-MACHINE.json
```

The baseline is `(N_TOA, block size, K) = (2048, 4, 64)`. The default sweep
changes only one coordinate at a time: `N_TOA = 512, 2048, 8192`, block size
`= 1, 4, 16`, and `K = 16, 64, 256`, with duplicate baseline cases removed.
`K` is the even number of Discovery DM-GP coefficients, so the number passed to
Discovery as Fourier modes is `K / 2`. Add `--include-zero-k` for a pure-KF
control. The three sweep lists and baseline coordinates are CLI-overridable for
small checks; every case requires exact divisibility, at least two blocks, and
`K < N_TOA`.

Use `--compare-state-coordinates` to add a scaled-departure counterpart of the
baseline. The original uses `phic_omgc_omgs`; the additional case uses
`phic_omgc_xsdlag`. Each case records its state coordinates in the JSON artifact.
Their sampled parameters, priors, data, and dimensions match; the original
alone carries fixed `lag=0`. The flag adds only the baseline counterpart, not
counterparts of every dimension-sweep case.

For just the coordinate pair at `(2048, 4, 64)`, run:

```bash
uv run python scripts/benchmark_kf_runtime.py \
  --compare-state-coordinates \
  --n-toas 2048 --block-sizes 4 --fourier-coefficients 64 \
  --warmups 10 --repeat 100 \
  --output benchmark/results/state-coordinates-MACHINE-k64.json
```

For a pure-KF pair, also set `--base-fourier-coefficients 0` and replace
`--fourier-coefficients 64` with `--fourier-coefficients 0`, using a fresh output
path. Compare synchronized warm execution medians separately for `likelihood`
and `value_and_grad`; inspect the raw timings and p10/p90 spread alongside the
ratio. These measure complete evaluations, not NUTS transitions or posterior
draws. The triangular state matrix alone does not establish a speedup.

The local Apple M3 Pro comparison on 2026-09-12 used JAX/jaxlib 0.10.2,
float64, 2,048 TOAs, block size 4, 10 warmups, and 100 measured executions per
target. Raw timings, compilation costs, evaluation points, and environment
metadata are saved in the [pure-KF artifact](results/state-coordinates-local-k0-20260912.json)
and [KF+GP artifact](results/state-coordinates-local-k64-20260912.json).

| Target | K | Original median (ms) | Scaled-departure median (ms) |
| --- | ---: | ---: | ---: |
| Likelihood | 0 | 0.853 | 0.859 |
| Likelihood and gradient | 0 | 3.871 | 3.804 |
| Likelihood | 64 | 2.413 | 2.422 |
| Likelihood and gradient | 64 | 8.340 | 8.230 |

Both pairs produced identical reported likelihood values and matching sampled
parameter order and evaluation points, excluding the original's fixed `lag`.
The gradient medians were about 1–2% lower in the scaled coordinates, while
likelihood-only medians were slightly higher. All paired p10–p90 ranges overlap:
this run does not establish a meaningful warm-execution speedup. These are
synthetic evaluations at one parameter point, not measurements of posterior
sampling efficiency. Coordinate-equivalence tests additionally compare the full
gradients for small pure-KF and KF+GP fixtures.

Each fixture has one pulsar and backend, constant uncertainty and reference
spin frequency, alternating 800/1400 MHz rows, no retained timing columns, and
deterministic nonzero residuals. Every observing epoch contains exactly the
requested number of simultaneous rows, and the full baseline is exactly
`10 tau`. Consequently, changing block size also changes the number of physical
epochs and ECORR supports (`N_TOA / block size`); it is not merely a
padding benchmark. The artifact records the realized TOA, block, support,
padded-row, and coefficient counts so this meaning is auditable.

For each case, the controller starts three fresh subprocesses:

- `preprocessing` times `build_discovery_measurement_adapter`, including direct
  construction of compact ECORR supports using Enterprise's epoch rule. The
  retained row-index and epoch-to-selection arrays have their bytes reported
  separately and summed. Singleton epochs are retained. No dense ECORR basis
  is constructed, and schema v6 removes its obsolete instrumentation and field.
- `likelihood` separately times JAX lowering, executable compilation, first
  execution, untimed warmups, and synchronized raw warm executions.
- `value_and_grad` measures the same stages for differentiation with respect to
  every sampled public parameter in its constrained likelihood coordinate. It
  does not include a sampler's unconstraining transform, prior density, or
  Jacobian.

Both inference workers assemble the canonical runtime before their measured
phase. They report executable `memory_analysis()` fields, device metadata, and
host RSS before/after assembly, compilation, and first execution. The explicit
logical-byte inventory includes the fixed pulsar/layout arrays, both flattened
ECORR covariance-index arrays, the epoch-to-selection index array, and evaluated
`N_TOA`-by-`K` combined design matrix. Structural checks
require one primal KF scan and reject JAXPR avals shaped `(N_TOA, N_TOA)` or
`(N_TOA**2,)` in both the primal likelihood and the evaluated likelihood or
value-and-gradient target. This exact-shape audit checks that neither a stored
whitening matrix nor an inference covariance with those shapes appears in the
traced computation; it is complemented by compiled-memory and retained-array
measurements rather than treated as a general symbolic complexity proof.

The parent polls child RSS using `/proc` when available and `ps` otherwise.
Preprocessing RSS is sampled during measurement-adapter construction; inference RSS
is sampled after runtime assembly. RSS includes the interpreter, loaded
libraries, allocator slack, and possibly pages retained from preprocessing. It
does not measure accelerator memory, is polling-frequency dependent, and may be
unavailable on restricted systems. The named-array inventory excludes Python
object overhead and opaque Discovery closures; executable memory fields depend
on backend support. Every cold target also receives an empty, private JAX
compilation-cache directory. Therefore compare only artifacts produced on
explicitly recorded hardware/software configurations, and do not infer scaling
slopes from unreported or mixed machines.

The dense covariance implementation is not a scaling benchmark; it remains a
small-data scientific oracle under `psrspin.reference`. Historical four-/five-
state, local-GP, and libstempo benchmark code is under
`archive/legacy_timkf/benchmark/`, with historical results retained under
`benchmark/results/`.

Schema-v1 artifacts use an older row-identity and model terminology, while
schema-v2 artifacts use the former `timkf` software identity. Schema v5 replaces
the Discovery ECORR matrix report with the Enterprise quantization matrix and
accounts for the new retained index arrays. The benchmark report version is
separate from the inference configuration's schema version 3. Earlier artifacts
remain historical measurements and are not rewritten; this includes the
archived `tooarrana2` schema-v1 result in `benchmark/results/`.

### Compact ECORR setup, 2026-11-07

The previous adapter called Enterprise's `create_quantization_matrix`, allocated
an `N_selected x N_epochs` float64 basis, and scanned every column to recover
row supports. The observation and inference layers consume only those supports.
The replacement constructs the same supports directly with a sorted, anchored
epoch scan, requiring linear storage per selection instead of that dense basis.

Enterprise's installed 3.5.0 implementation remains the independent test oracle.
Its `quant2ind` helper still requires a dense input matrix; pinned Discovery's
`quantize` uses `> 1` to start a new epoch and would change exact-boundary
membership. Therefore neither existing helper supplies the required compact
result with the same semantics. The local construction fixes `dt=1`, `nmin=1`,
keeps independent selection order, and restores canonical row order within each
support. It runs once on NumPy input; the JAX likelihood path is unchanged.
Exact support comparisons cover singleton and tied TOAs, adjacent floating-point
values around one second, non-transitive epoch anchoring, unsorted barycentric
TOAs, and overlapping selections. Existing tests check covariance sums, gradients,
padding, and dense likelihood equivalence.

The matched canonical runs used Apple arm64 CPU, JAX/jaxlib 0.10.2, NumPy 2.4.6,
Enterprise 3.5.0, block size 4, and 64 GP coefficients. Both used 10 untimed
warmups and 100 synchronized executions per inference target. The preprocessing
times below are single fresh-process measurements, including setup imports;
they are not repeated-run medians. Raw stages, timing distributions, evaluation
points, and environment details are in the [before artifact](results/refactor-before-large-20261107.json)
and [after artifact](results/refactor-after-20261107.json).

| TOAs | Adapter setup before / after (ms) | Dense temporary removed | Warm likelihood before / after (ms) | Warm value + gradient before / after (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | 16.25 / 10.62 | 8 MiB | 2.363 / 2.369 | 7.786 / 7.701 |
| 8,192 | 149.31 / 15.36 | 128 MiB | 9.403 / 9.383 | 31.403 / 31.434 |

This establishes a setup improvement on these fixtures, approximately 9.7 times
faster for 8,192 TOAs. The removed memory is the measured old dense array's
logical size, not an RSS reduction. RSS was unavailable in this sandbox.
Retained runtime arrays and compiled temporary-buffer sizes are unchanged:
2,148,920 / 12,204,096 bytes for likelihood / gradient at 2,048 TOAs, and
8,488,952 / 48,300,096 bytes at 8,192 TOAs. Likelihood values and reported gradient
summaries match exactly. The warm timing ranges overlap; no per-evaluation or
effective-samples-per-second improvement is claimed.

Two bounded alternatives were measured and excluded from production: JAX scan
[rematerialization](results/refactor-remat-probe-20261107.json) reduced gradient temporary buffers from 12.20 to 10.52 MB but
increased the interleaved median from 7.66 to 10.49 ms; packing the residual and
design into [one triangular solve](results/refactor-packed-probe-20261107.json) increased its paired median from 7.63 to
9.02 ms without meaningful memory savings. These comparisons used the 2,048-TOA
fixture and 100 interleaved evaluations. Standard
[JAX rematerialization](https://docs.jax.dev/en/latest/gradient-checkpointing.html)
supports this computation/memory tradeoff, but documentation alone does not
establish a benefit for this likelihood. Physical covariance kernels, the Joseph
update, sampler transitions, and checkpoint storage were left unchanged.

### NUTS checkpoint flow, 2026-11-07

The NUTS coordinator now dispatches on the existing warmup/posterior checkpoint
types, with separate warmup and posterior collection functions. This removes
the nullable state/posterior combination and its casts. The coordinator shrinks
from 214 to 148 lines; the module grows by 65 lines, including phase signatures
and comments explaining resume invariants. The persisted NamedTuple classes and
metadata fields are unchanged.

The initialized warmup kernel is reused for single-chain, sequential, and
parallel sampling. Multi-chain vectorized MCMC still receives a fresh kernel:
NumPyro initializes its batched transition differently from the externally
mapped single-chain warmup transition. Continuation uses the documented
[`post_warmup_state` and saved RNG key](https://num.pyro.ai/en/stable/mcmc.html).
The compiled warmup runner and discarded initialization states also leave scope
before posterior collection. No transition, adaptation, tree-depth, acceptance,
or checkpoint-cadence setting changes.

Three fresh processes per version used the canonical synthetic hybrid fixture
with 128 TOAs, block size 4, eight Fourier coefficients, and sampled `tau` and
EFAC parameters; other parameters were fixed. Each run had two sequential
chains, 200 warmup and 200 posterior transitions per chain, seed 17, checkpoints
every 25 transitions, and no progress bar. Measurements used Apple arm64 CPU,
two logical JAX CPU devices, JAX/jaxlib 0.10.2, NumPyro 0.21.0, ArviZ 0.23.4,
and NumPy 2.4.6. Before/after runs were interleaved and no other verification
jobs ran concurrently with them.

| Measurement | Before median (range) | After median (range) |
| --- | ---: | ---: |
| Runner wall time, including warmup, compilation, conversion and checkpoint writes (s) | 23.00 (22.56–23.53) | 22.02 (21.92–22.34) |
| Kernel initialization calls | 3 | 2 |
| Total kernel initialization time (s) | 4.00 (3.92–4.04) | 2.97 (2.96–3.03) |
| First posterior chunk, both chains (s) | 3.11 (3.05–3.13) | 2.09 (2.09–2.14) |
| Within-run median of later posterior chunks (s) | 1.787 (1.769–1.827) | 1.805 (1.794–1.859) |
| Whole-process peak RSS (decimal GB) | 1.762 (1.748–1.765) | 1.544 (1.543–1.691) |

This fixture's median runner time decreases by 4.3%, mainly through avoided
initialization. Later chunk timing ranges overlap, so this does not establish
a steady sampling-speed improvement. Each chunk contains 25 transitions per
chain; these are not per-leapfrog timings. RSS is the process high-water mark
from `resource.getrusage`, including imports, runtime assembly, JAX compilation,
and final NetCDF export. It is not retained sampler storage or an allocation
attributed solely to serialization. These short synthetic runs do not establish
production convergence or performance on large observational datasets.

Checkpoint writes now use
[pickle protocol 5](https://docs.python.org/3.11/library/pickle.html), preserving
atomic single-file publication and loading of protocol-4 files. A separate
serialization-only stress fixture contains a `4 x 100000 x 16` float64 posterior
(51.2 MB of values plus 0.8 MB of draw coordinates). Across five alternating
protocol-4/protocol-5 comparisons, median extra `tracemalloc` peak allocation
falls from 52,014,356 to 15,883 bytes. Median dump time is 11.13 versus 9.41 ms,
with tracing enabled and writes to a temporary file; this excludes atomic
publication and is not a disk-throughput benchmark. The ordinary small hybrid
run spends only about 10 ms total saving its 16 checkpoints.

All array bytes, dimension coordinates, and final HMC-state leaves match across
the six hybrid profiles. Six additional cases resume checkpoints written by
the pre-refactor implementation: warmup and posterior phases for sequential,
vectorized, and parallel dense-mass chains. These also match an uninterrupted
old run exactly, including a changed checkpoint cadence and a shorter final
chunk. ArviZ creation timestamps naturally differ between independent runs.
The focused tests additionally cover diagonal mass, adaptation-window
boundaries, completed-file reuse, failed atomic writes, constrained and
unconstrained initial positions, deterministic sites, and observed data.
Verification passed 43 focused NUTS tests, three opt-in hybrid integration
tests, and mypy for all 33 configured source files. The optional experimental
Pathfinder integration test could not collect because BlackJAX is not installed
in this environment; no dependency changes were made.

The [summary and exact comparisons](results/nuts-20261107/summary.json), raw
profiles, checkpoints, source snapshot, and reproduction scripts are retained
under `results/nuts-20261107/` (ignored by the existing benchmark ignore rule).
From the repository root, with the locked environment installed:

```bash
XLA_FLAGS=--xla_force_host_platform_device_count=2 uv run --locked --no-sync python benchmark/results/nuts-20261107/probe.py /tmp/nuts-before --before --model hybrid
XLA_FLAGS=--xla_force_host_platform_device_count=2 uv run --locked --no-sync python benchmark/results/nuts-20261107/probe.py /tmp/nuts-after --model hybrid
XLA_FLAGS=--xla_force_host_platform_device_count=2 uv run --locked --no-sync python benchmark/results/nuts-20261107/cross_version.py /tmp/nuts-cross-version
uv run --locked --no-sync python benchmark/results/nuts-20261107/pickle_probe.py
```

Use fresh output paths for repeat profiles. Installed NumPyro source and JAX
compile logging showed repeated collection-loop compilation between chunks;
kernel reuse does not remove that cost. ArviZ conversion also remains unchanged.
Neither finding justified replacing NumPyro's collector or ArviZ's conversion
semantics with custom infrastructure in this refactor.
