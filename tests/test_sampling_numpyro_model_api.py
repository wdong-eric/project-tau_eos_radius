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
    assert "theta" in out.samples
    theta = np.asarray(out.samples["theta"])
    assert theta.shape == (20,)
    assert np.all(np.isfinite(theta))
    assert np.all(np.isfinite(np.asarray(out.logdensity)))
    assert out.backend == "numpyro_model"
    assert jnp.asarray(out.acceptance_rate).shape[0] == 20

    out2 = run_nuts(
        backend="numpyro_model",
        model_fn=model,
        init_values={"theta": 0.1},
        num_warmup=10,
        num_samples=20,
        seed=0,
        progress_bar=False,
    )
    assert out2.backend == "numpyro_model"
