# Legacy `timkf` runtime

These files are historical reference only. They are not imported by the active
package and their old tests are not collected. The canonical single-pulsar path
is:

```text
timkf run CONFIG.toml
  -> TimingDataset
  -> Discovery measurement and low-rank adapters
  -> TwoComponentTimingModel or OneComponentTimingModel
  -> HybridLikelihood
  -> ParameterRegistry
  -> NumPyro NUTS or local jaxns
```

## Replacement map

| Archived path | Canonical replacement |
|---|---|
| `src/timkf/pipeline/cli.py` and `default.example.ini` | `timkf.cli`, `timkf.config`, and `configs/timkf.example.toml` |
| `src/timkf/pipeline/prior_handling.py` | exact-name `timkf.parameters.ParameterRegistry` |
| `src/timkf/pipeline/analysis_core.py` | `timkf.runtime` plus `timkf.sampling` |
| `scripts/run_single_model.py` and `scripts/mwe.py` | `timkf run CONFIG.toml` |
| `scripts/run_phase_gp_backend_study.py` | canonical `HybridLikelihood`; a new study must consume resolved TOML runs |
| `scripts/discovery_example.py` | `timkf.adapters.discovery` and `timkf.adapters.discovery_lowrank` |
| WTN wrapper | `OneComponentTimingModel` with fixed `Qc = 0` |
| mpmath two-component backend | `timkf.reference.two_component_van_loan` |
| four-state phase and five-state local-DM wrappers | reduced JAX `TwoComponentTimingModel` plus the independent projected four-state Van Loan reference |
| selectable NumPy dynamics and NumPy Kalman backend | the sole JAX/x64 runtime; NumPy/SciPy remains only under `timkf.reference` |
| libstempo loaders and TOA simulation | PINT `TimingDataset` ingestion and `timkf.simulation.simulate_hybrid_residuals` |
| phase/DM observation builders | Discovery-backed `TimingMeasurementBlockLayout` |
| local Fourier, power-law, and Woodbury likelihood code | pinned Discovery low-rank adapter and `HybridLikelihood` |
| dense local-GP checks | `timkf.reference.dense_hybrid_loglike` using Discovery's evaluated coefficient covariance |
| five-state phase/DM diagnostic plots | deferred three-state trajectory post-processing; generic ArviZ/corner utilities remain active |
| old KF/GP and parallel-DM benchmarks | config-driven `scripts/benchmark_kf_runtime.py` |
| Tempo2/libstempo container recipes | canonical PINT/Discovery/JAX `containers/timing_env.def` |
| old population and Slurm wrappers | deferred: generate one explicit TOML per target and submit `timkf run`; cross-pulsar orchestration is outside v1 |

The archived notebooks and tests document the corresponding old APIs. They are
kept beside the code so old results can still be interpreted, not as supported
entry points.

## Active scientific references are not archived

Independent validation code remains active under `src/timkf/reference/`: the
SciPy Van Loan construction checks the reduced three-state dynamics against a
projected four-state system, while the dense covariance likelihood checks the
production innovation-whitened likelihood and gradients. The canonical
residual simulator remains active under `src/timkf/simulation/` and is used by
the NUTS/jaxns recovery gate. These are live scientific consumers, not runtime
compatibility paths, so they do not belong in this archive.

Pytest is scoped to `tests/` and explicitly ignores `archive/`. Archived tests
preserve historical API behavior but are not part of current acceptance.
