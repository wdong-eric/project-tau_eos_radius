import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest
from numpyro.infer.util import initialize_model

from psrspin.inference import run_numpyro_model_nuts
from experiments.nuts_initialization.pathfinder import pathfinder_initial_params

pytest.importorskip("blackjax")


def _conditional_model():
    ratio = numpyro.sample("ratio", dist.LogUniform(1.0, 4.0))
    crust = numpyro.sample("Q_c", dist.LogUniform(1.0, 16.0))
    total = numpyro.sample("Q_xitot", dist.LogUniform(crust / (1 + ratio) ** 2, 8.0))
    numpyro.factor("likelihood", -0.5 * (jnp.log(total) - 0.5) ** 2)


@pytest.mark.parametrize("num_chains", [1, 2])
def test_pathfinder_starts_preserve_conditional_support_and_numpyro_energy(num_chains):
    result = pathfinder_initial_params(
        _conditional_model,
        rng_key=jax.random.PRNGKey(2),
        num_chains=num_chains,
        maxiter=15,
        num_elbo_draws=8,
    )
    info = initialize_model(jax.random.PRNGKey(3), _conditional_model)
    assert set(result.init_params) == {"ratio", "Q_c", "Q_xitot"}
    for leaf in result.init_params.values():
        assert leaf.shape == (() if num_chains == 1 else (num_chains,))
        assert leaf.dtype == jnp.float64
    for chain in range(num_chains):
        z = (
            result.init_params
            if num_chains == 1
            else jax.tree.map(lambda x: x[chain], result.init_params)
        )
        physical = info.postprocess_fn(z)
        assert 1 < physical["ratio"] < 4
        assert 1 < physical["Q_c"] < 16
        assert physical["Q_c"] / (1 + physical["ratio"]) ** 2 < physical["Q_xitot"] < 8
        np.testing.assert_allclose(
            info.potential_fn(z), result.potential_energy_by_chain[chain]
        )
        assert np.isfinite(result.elbo_by_chain[chain])


def _gaussian_model():
    theta = numpyro.sample("theta", dist.Normal(0.0, 1.0))
    numpyro.sample("observation", dist.Normal(theta, 1.0), obs=2.0)


def test_pathfinder_starts_work_with_existing_runner_and_known_posterior():
    initialization = pathfinder_initial_params(
        _gaussian_model,
        rng_key=jax.random.PRNGKey(81),
        num_chains=2,
        maxiter=10,
        num_elbo_draws=8,
    )
    # The exact posterior is Normal(1, sqrt(1/2)); this checks the target, not
    # whether an optimizer merely found a point with high likelihood.
    idata = run_numpyro_model_nuts(
        _gaussian_model,
        init_params=initialization.init_params,
        num_chains=2,
        chain_method="sequential",
        num_warmup=150,
        num_samples_per_chain=500,
        seed=19,
        progress_bar=False,
    )
    samples = np.asarray(idata.posterior.theta)
    assert samples.shape == (2, 500)
    assert abs(samples.mean() - 1.0) < 0.12
    assert abs(samples.var() - 0.5) < 0.12
    assert not np.asarray(idata.sample_stats.diverging).any()


def test_pathfinder_rejects_nonfinite_candidate(monkeypatch):
    from blackjax.vi import pathfinder

    monkeypatch.setattr(
        pathfinder, "sample", lambda *args: ({"theta": jnp.array(np.nan)}, 0.0)
    )
    with pytest.raises(RuntimeError, match="nonfinite start, energy, or gradient"):
        pathfinder_initial_params(
            _gaussian_model,
            rng_key=jax.random.PRNGKey(81),
            num_chains=1,
            maxiter=10,
            num_elbo_draws=8,
        )
