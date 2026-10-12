# NUTS initialization experiment

Pathfinder is experimental and opt-in. It is not part of the installed
`psrspin` API. The recorded pilots do not establish a reliable sampling benefit;
see [findings](findings/README.md). Production initialization is unchanged, and
`run_numpyro_model_nuts(..., dense_mass=False)` remains the default.

## Contents

- `pathfinder.py`: one independent Pathfinder path and starting draw per chain.
- `run.py`: one fresh comparison arm using the existing production NUTS runner.
- `configs/`: the real-data pilot and portable 314-TOA injection/fit configs.
- `tests/`: adapter, runner, and relocation checks, invoked explicitly.
- `findings/`: small results table, provenance, and qualified conclusions.

The adapter uses NumPyro's exact unconstrained potential, including conditional
supports and transform Jacobians. It supplies starting positions only: normal
NUTS warmup still runs, and no Pathfinder covariance is passed to NUTS. Failed
paths or nonfinite starts raise explicitly. BlackJAX is imported only when the
adapter is called and remains a pinned optional dependency.

## Usage

From the repository root, install the optional dependency:

```bash
uv sync --locked --extra pathfinder
```

Run the module from the repository root so it can also import the tracked
`scripts.run_physical_recovery_study` synthetic-data helpers. This example runs
one arm; it does not impose a wall-time limit itself:

```bash
uv run --offline --locked --extra pathfinder python -m experiments.nuts_initialization.run \
  experiments/nuts_initialization/configs/synthetic-314/warmup200.toml \
  --synthetic-study experiments/nuts_initialization/configs/synthetic-314/study.toml \
  --simulation-seed 20260824 --seed 731 --method default \
  --pf-maxiter 15 --pf-elbo-draws 8 \
  --output results-pathfinder/new-comparison/default-731
```

For the paired arm, use `--method pathfinder` and a new output directory. Add
`--dense-mass` to both arms to reproduce the dense-mass setting; substitute
`warmup500.toml` to reproduce the longer-warmup setting. These are separate
comparisons, each with two sequential chains and 200 retained draws per chain.
The simulation seed is independent of the sampler seed. The study retains only
the original fixed-nuisance case; dataset geometry, injected truth, model,
priors, and coordinates are unchanged.

The historical protocol imposed a **600-second limit on each entire fresh
uv/Python process**, including imports, setup, simulation/preflight, compilation,
initialization, warmup, sampling, and export. Use an external process-group
supervisor to enforce that limit. Run methods sequentially, retain timeouts and
failures, and do not retry or resume them as fresh timing comparisons. The runner
rejects an existing output directory and records caught failures/interruption;
a hard kill must be recorded by the supervisor. Its internal `total_compute_s`
excludes imports and final export, so full-process time comes from the supervisor.

For the real pilot, use `configs/J0740-pathfinder-pilot.toml`, seed 17, and omit
the synthetic flags. Its paths refer to the ignored repository `data/` tree;
the original timing input bundle, including referenced files, is required.
Neither historical real-data arm completed, so no real-data speed claim is made.

## Verification and promotion

The default pytest suite searches `tests/`; experiment tests run explicitly.
Relocation, config, and source-archive checks do not sample or simulate:

```bash
uv run --offline --locked --extra pathfinder pytest experiments/nuts_initialization/tests/test_relocation.py
```

The full command below **does generate synthetic data, Pathfinder draws, and
NUTS samples**. It is an opt-in implementation check, not pulsar validation:

```bash
uv run --offline --locked --extra pathfinder pytest experiments/nuts_initialization/tests
```

Before promotion, compare representative injected and prepared real data with
enough warmup/draws for meaningful convergence checks. Predeclare datasets,
multiple seeds, alternating run order, compute budget, and a useful improvement
threshold. Check posterior agreement against a converged reference, divergences,
tree saturation, R-hat, and bulk/tail ESS. Compare ESS per total second including
initialization and warmup; matching unconverged chains are insufficient evidence.

## Storage

Track source, configs, tests, and compact findings. Write raw outputs under
`results-pathfinder/` (already ignored) or this directory's ignored `outputs/`.
Local ignore rules also exclude NetCDF, checkpoints, injection arrays, source
archives, logs, and generated figures. The findings record original artifact
locations and hashes; the large artifacts themselves remain outside Git.
