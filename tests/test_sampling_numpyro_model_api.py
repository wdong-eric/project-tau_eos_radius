import arviz as az
import jax.numpy as jnp
import numpy as np
import pytest

from psrspin.sampling import run_numpyro_model_nuts


def test_run_numpyro_model_nuts_smoke():
    numpyro = pytest.importorskip("numpyro")

    def model():
        theta = numpyro.sample("theta", numpyro.distributions.Normal(0.0, 1.0))
        # Standard normal target via factor term.
        numpyro.factor("ll", -0.5 * theta**2)

    out = run_numpyro_model_nuts(
        model,
        init_values={"theta": 0.1},
        num_warmup=10,
        num_samples=20,
        seed=0,
        progress_bar=False,
    )
    assert isinstance(out, az.InferenceData)
    assert out.attrs.get("backend") == "numpyro"
    assert "theta" in out.posterior
    theta = np.asarray(out.posterior["theta"])
    assert theta.shape == (1, 20)
    assert np.all(np.isfinite(theta))
    assert np.all(np.isfinite(np.asarray(out.sample_stats["lp"])))
    assert tuple(jnp.asarray(out.sample_stats["acceptance_rate"]).shape) == (1, 20)
    assert "n_steps" in out.sample_stats or "num_steps" in out.sample_stats


def test_run_numpyro_model_nuts_allows_short_smoke_runs():
    numpyro = pytest.importorskip("numpyro")

    def model():
        numpyro.sample("theta", numpyro.distributions.Normal(0.0, 1.0))

    out = run_numpyro_model_nuts(
        model,
        num_warmup=0,
        num_samples=2,
        seed=0,
        progress_bar=False,
    )

    assert tuple(out.posterior["theta"].shape) == (1, 2)


def test_run_numpyro_model_nuts_init_params_and_chain_method():
    numpyro = pytest.importorskip("numpyro")

    def model():
        numpyro.sample("theta", numpyro.distributions.Normal(0.0, 1.0))

    out = run_numpyro_model_nuts(
        model,
        init_params={"theta": jnp.asarray([[0.1], [-0.1]], dtype=jnp.float64)},
        num_warmup=5,
        num_samples=8,
        num_chains=2,
        chain_method="sequential",
        seed=7,
        progress_bar=False,
    )
    assert tuple(out.posterior["theta"].shape[:2]) == (2, 8)
    assert tuple(out.sample_stats["acceptance_rate"].shape) == (2, 8)


def test_run_numpyro_model_nuts_acceptance_prob():
    numpyro = pytest.importorskip("numpyro")

    def model():
        theta = numpyro.sample("theta", numpyro.distributions.Normal(0.0, 1.0))
        numpyro.factor("ll", -0.5 * theta**2)

    out = run_numpyro_model_nuts(
        model,
        init_values={"theta": 0.1},
        num_warmup=5,
        num_samples=8,
        acceptance_prob=0.95,
        seed=11,
        progress_bar=False,
    )
    assert isinstance(out, az.InferenceData)
    assert np.isfinite(np.asarray(out.sample_stats["lp"])).all()


def test_run_numpyro_model_nuts_rejects_invalid_num_chains():
    numpyro = pytest.importorskip("numpyro")

    def model():
        numpyro.sample("theta", numpyro.distributions.Normal(0.0, 1.0))

    with pytest.raises(ValueError, match="num_chains must be positive"):
        run_numpyro_model_nuts(
            model,
            num_warmup=5,
            num_samples=8,
            num_chains=0,
            seed=7,
            progress_bar=False,
        )


def test_run_numpyro_model_nuts_rejects_invalid_acceptance_prob():
    numpyro = pytest.importorskip("numpyro")

    def model():
        numpyro.sample("theta", numpyro.distributions.Normal(0.0, 1.0))

    with pytest.raises(ValueError, match="acceptance_prob"):
        run_numpyro_model_nuts(
            model,
            num_warmup=5,
            num_samples=8,
            acceptance_prob=1.1,
            seed=7,
            progress_bar=False,
        )
