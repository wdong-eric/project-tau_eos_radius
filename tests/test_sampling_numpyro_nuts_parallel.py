from __future__ import annotations

import arviz as az
import jax.numpy as jnp
import numpy as np
import pytest

from timkf.sampling import run_numpyro_nuts


def _gaussian_logdensity(theta: jnp.ndarray) -> jnp.ndarray:
    x = jnp.asarray(theta, dtype=jnp.float64)
    return -0.5 * jnp.sum(x**2)


def test_run_numpyro_nuts_group_by_chain_shape_parallel():
    pytest.importorskip("numpyro")

    out = run_numpyro_nuts(
        logdensity_fn=_gaussian_logdensity,
        initial_position=jnp.array([0.0, 0.0], dtype=jnp.float64),
        num_warmup=5,
        num_samples=8,
        num_chains=2,
        chain_method="parallel",
        group_by_chain=True,
        seed=0,
    )
    assert isinstance(out, az.InferenceData)
    assert out.attrs.get("backend") == "numpyro"
    assert tuple(out.posterior["theta"].shape) == (2, 8, 2)
    assert tuple(out.sample_stats["lp"].shape) == (2, 8)
    assert tuple(out.sample_stats["acceptance_rate"].shape) == (2, 8)
    assert np.isfinite(np.asarray(out.sample_stats["lp"])).all()


def test_run_numpyro_nuts_chain_method_sequential():
    pytest.importorskip("numpyro")

    out = run_numpyro_nuts(
        logdensity_fn=_gaussian_logdensity,
        initial_position=jnp.array([0.0], dtype=jnp.float64),
        num_warmup=5,
        num_samples=6,
        num_chains=2,
        chain_method="sequential",
        group_by_chain=True,
        seed=1,
    )
    assert tuple(out.posterior["theta"].shape) == (2, 6, 1)


def test_run_numpyro_nuts_invalid_num_chains_raises():
    pytest.importorskip("numpyro")
    with pytest.raises(ValueError, match="num_chains must be positive"):
        run_numpyro_nuts(
            logdensity_fn=_gaussian_logdensity,
            initial_position=jnp.array([0.0], dtype=jnp.float64),
            num_warmup=5,
            num_samples=5,
            num_chains=0,
            seed=0,
        )
