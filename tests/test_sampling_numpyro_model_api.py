import arviz as az
import jax.numpy as jnp
import numpy as np
import pytest

from timkf.sampling import run_numpyro_model_nuts, run_nuts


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
    assert out.attrs.get("backend") == "numpyro_model"
    assert "theta" in out.posterior
    theta = np.asarray(out.posterior["theta"])
    assert theta.shape == (1, 20)
    assert np.all(np.isfinite(theta))
    assert np.all(np.isfinite(np.asarray(out.sample_stats["lp"])))
    assert tuple(jnp.asarray(out.sample_stats["acceptance_rate"]).shape) == (1, 20)

    out2 = run_nuts(
        backend="numpyro_model",
        model_fn=model,
        init_values={"theta": 0.1},
        num_warmup=10,
        num_samples=20,
        seed=0,
        progress_bar=False,
    )
    assert isinstance(out2, az.InferenceData)
    assert out2.attrs.get("backend") == "numpyro_model"
