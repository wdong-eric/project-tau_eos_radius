# Canonical likelihood benchmark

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
