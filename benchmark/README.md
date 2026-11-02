# Performance benchmarks

## Rust versus JAX whitening

[`scripts/benchmark_rust_jax.py`](../scripts/benchmark_rust_jax.py) compares
Rust's ordinary and prepared Python APIs with compiled JAX `innovation_whiten`
on **CPU, float64**, using identical supplied dynamics and observation data.
This is a small numerical/API benchmark. It also profiles the binding and runs
a changing-parameter noise slice including necessary array preparation. A second
parameter workload rebuilds the full two-component dynamics in each Rust/JAX
evaluation. Neither workload includes GP marginalization, a complete likelihood,
gradients, or a sampler. The separate [gradient benchmark](#native-reverse-mode-gradients-2026-11-02)
adds scalar objectives and all five parameter derivatives.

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

### Native reverse-mode gradients, 2026-11-02

The [gradient driver](../scripts/benchmark_whitening_gradients.py) now includes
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
the files used for this sweep. OzSTAR/OpenBLAS and full marginalized likelihood
or sampler performance remain unmeasured.

Reproduce the full sweep after rebuilding the release extension:

```bash
VECLIB_MAXIMUM_THREADS=1 .venv/bin/python scripts/benchmark_whitening_gradients.py \
  --repeat 51 --warmups 5 \
  --output benchmark/results/whitening-gradients-reverse-NEW.json
```

## Canonical likelihood benchmark

[`scripts/benchmark_kf_runtime.py`](../scripts/benchmark_kf_runtime.py) measures
the same synthetic
`SpinPulsar -> assemble_runtime -> HybridModel` path used by
inference. It writes one schema-v5 JSON artifact; `--output` is required and an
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

- `preprocessing` times `build_discovery_measurement_adapter`. A wrapper around
  Enterprise's `create_quantization_matrix` records the transient dense basis
  shape, dtype, and bytes for the fixture's single ECORR selection. The adapter
  retains compact row supports and an epoch-to-selection index array; their
  bytes are reported separately and summed. Singleton epochs are retained.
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
Preprocessing RSS is sampled during the dense-ECORR construction; inference RSS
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
