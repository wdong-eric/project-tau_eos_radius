# Recorded pilot findings

These are historical feasibility results from 2026-10-05 and 2026-10-12,
preserved during the experiment relocation. No sampling was rerun for this
relocation. **Keep Pathfinder experimental and opt-in; keep dense mass off by
default.** None of the completed comparisons establishes production convergence
or a reliable efficiency improvement.

## 314-TOA comparisons

All six arms used the same synthetic realization: 157 weekly epochs, two
channels at 800/1400 MHz, a 1092-day span, simulation seed 20260824, sampler seed
731, two sequential chains, 200 retained draws per chain, and target acceptance
0.95. Measurement and DM hyperparameters were fixed; eight physical parameters
were sampled in the original coordinates with the conditional `Q_xitot` prior.
Pathfinder used 15 optimizer iterations and eight ELBO draws. Each process had
a 600-second cap; default ran before Pathfinder in each pair.

| Mass | Warmup | Initializer | Process time (s) | Divergences / 400 | Tree cap / 400 | Max R-hat | Min bulk / tail ESS |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Diagonal | 200 | Default | 429.99 | 11 | 46 | 1.052 | 45.92 / 88.58 |
| Diagonal | 200 | Pathfinder | 371.61 | 8 | 0 | 1.018 | 66.91 / 73.61 |
| Dense | 200 | Default | 272.64 | 6 | 0 | 1.063 | 49.52 / 69.18 |
| Dense | 200 | Pathfinder | 252.76 | 6 | 0 | 1.198 | 8.21 / 19.54 |
| Dense | 500 | Default | 477.83 | 15 | 0 | 1.099 | 26.29 / 59.19 |
| Dense | 500 | Pathfinder | 397.70 | 43 | 0 | 1.285 | 7.26 / 23.10 |

R-hat and ESS extrema above cover the eight sampled parameters. Derived
quantities can mix differently: dense Pathfinder at 200 warmup had R-hat 1.283
for `A_lag = ratio / (1 + ratio) * delta_lag_0`.

[pilot_results.csv](pilot_results.csv) retains full precision, separate assembly,
Pathfinder and NUTS timings, and bulk/tail ESS per full-process second.
Pathfinder initialization took 6.07, 6.12, and 5.86 seconds respectively.
Default initialization is included in NUTS time and was not separately timed.
`total_compute_s` includes assembly, initialization, warmup, sampling,
compilation and checkpoint writes; `process_wall_s` additionally includes
imports and final export. Efficiency ratios remain descriptive because the
draws are divergent and inadequately mixed.

Within each pair, scientific settings, input/source hashes, environment, and
injected arrays matched. Dense 200 versus dense 500 differed only in warmup;
Pathfinder starting-point diagnostics also matched. The diagonal-to-dense
comparison included the documented dense-mass runner change. All six executions
completed within budget. A single realization/seed and fixed run order cannot
establish a general speed benefit or that longer warmup is generally harmful.

## Inspection of the saved divergent states

[divergence_diagnosis.json](divergence_diagnosis.json) preserves the subsequent
analysis. At 500 warmup, 39/43 Pathfinder divergence-associated retained states
and 10/15 default states had `Q_c < 1e-29`. Within the saved draws, ratio and
initial lag were strongly anticorrelated (Spearman -0.873 and -0.791), and the
initial crust frequency was correlated with the lag-amplitude combination.
State-dependent curvature is the strongest supported explanation; a single
dense matrix does not remove it.

The 500-step metric/step-size combination was often more stable than the old
200-step combination evaluated at the same problematic states. These runs do
not show that more warmup intrinsically learned a worse metric. The conditional
prior's `max` boundary may contribute but does not explain every cluster.
Four saved-state checks found agreement between dense and Kalman likelihoods
to 4.55e-13 and finite-difference gradient error below 3.12e-8; those checks do
not exclude numerical problems elsewhere. Divergence markers are retained
states from failed transitions, not the exact integrator failure locations.

The proposed next diagnostic was to hold the target and learned dense metric
fixed at matched saved states and compare the existing step size with half
that value, without adaptation and with the same time cap. It was **not run**.
Any later nonlinear coordinate change must preserve the original joint prior,
conditional support and Jacobian. No further sampling is part of this archive.

## Real J0740 pilot and provenance

The real-data default arm ended without final samples; its termination cause
was unknown. Pathfinder initialization took 29.42 seconds, but its subsequent
NUTS run was stopped by the user during the first chain's warmup after roughly
82 minutes. Neither arm supplies a completed posterior or a usable efficiency
comparison. Their manifests retained stale `running` statuses; separate
termination observations record the actual outcomes.

[provenance.json](provenance.json) records settings, environment, original
source/input hashes, raw artifact locations and hashes, and the termination
observations. Bulk artifacts remain in ignored `results-pathfinder/` directories
and are not distributed by Git. These results describe the pre-relocation
sources. The tracked configs now use portable paths, and the synthetic study
retains only its first case; geometry, injected truth and scientific settings
are preserved. Hashes of the historical files therefore need not equal hashes
of the relocated files. Reproducing raw timing exactly requires the original
environment and artifacts; this table is not a new benchmark.
