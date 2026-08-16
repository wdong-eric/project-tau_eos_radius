from __future__ import annotations

import numpy as np
import pytest

from scripts.run_phase_gp_backend_study import (
    build_experiment_model,
    build_phase_gp_problem,
)


pytestmark = pytest.mark.sampler_slow


def _problem():
    return build_phase_gp_problem(n_epochs=8, n_modes=1, seed=20260713)


@pytest.mark.parametrize("backend", ("dense", "innovation"))
def test_full_parameter_phase_gp_nuts_smoke(backend):
    problem = _problem()
    runner, model_fn, _, _, prior_dict = build_experiment_model(
        problem,
        backend=backend,
        prior_name="truth_centered",
    )
    idata = runner.run_nuts(
        model_fn=model_fn,
        init_values={name: problem.truth_sampled[name] for name in prior_dict},
        num_warmup=10,
        num_samples=10,
        num_chains=1,
        chain_method="sequential",
        seed=19,
        acceptance_prob=0.9,
        progress_bar=False,
    )

    assert set(prior_dict).issubset(idata.posterior.data_vars)
    for name in prior_dict:
        assert np.isfinite(np.asarray(idata.posterior[name])).all()
    assert np.isfinite(np.asarray(idata.sample_stats["lp"])).all()


@pytest.mark.parametrize("backend", ("dense", "innovation"))
def test_full_parameter_phase_gp_nested_smoke(backend, tmp_path):
    problem = _problem()
    runner, model_fn, _, _, prior_dict = build_experiment_model(
        problem,
        backend=backend,
        prior_name="truth_centered",
    )
    results_path = tmp_path / f"{backend}_ns_results.json"
    idata = runner.run_nested(
        model_fn=model_fn,
        num_samples=8,
        seed=23,
        constructor_kwargs={
            "num_live_points": 32,
            "max_samples": 1000,
            "verbose": False,
        },
        termination_kwargs={"dlogZ": 1.0},
        results_path=str(results_path),
    )

    assert set(prior_dict).issubset(idata.posterior.data_vars)
    for name in prior_dict:
        assert np.isfinite(np.asarray(idata.posterior[name])).all()
    assert results_path.exists()
    assert results_path.with_name("nested_checkpoint.json").exists()
