# Canonical likelihood benchmark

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

## Compact ECORR setup, 2026-11-07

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

## NUTS checkpoint flow, 2026-11-07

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
