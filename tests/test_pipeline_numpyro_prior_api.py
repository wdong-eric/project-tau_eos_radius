import jax.numpy as jnp
import pytest

from timkf.pipeline.prior_handling import create_prior_specs, make_logdensity_fn


def test_make_logdensity_fn_from_prior_specs_smoke():
    specs = create_prior_specs(
        {
            "x": ("u", -2.0, 2.0),
            "sigma": ("logu", 1e-3, 1.0),
        }
    )
    def ll_fn(params):
        x = params["x"]
        sigma = params["sigma"]
        return -0.5 * (x / sigma) ** 2

    logdensity = make_logdensity_fn(
        prior_specs=specs,
        loglike_fn=ll_fn,
    )

    inside = logdensity(jnp.array([0.1, 0.1], dtype=jnp.float64))
    outside = logdensity(jnp.array([5.0, 0.1], dtype=jnp.float64))
    assert jnp.isfinite(inside)
    assert outside == -jnp.inf


def test_make_logdensity_fn_with_prior_regularizer():
    specs = create_prior_specs({"x": ("u", -5.0, 5.0)})

    def ll_fn(params):
        return jnp.array(0.0, dtype=jnp.float64)

    def regularizer(sampled_params, params):
        del params
        x = sampled_params["x"]
        return -0.5 * (x / 0.2) ** 2

    no_reg = make_logdensity_fn(
        prior_specs=specs,
        loglike_fn=ll_fn,
    )
    with_reg = make_logdensity_fn(
        prior_specs=specs,
        loglike_fn=ll_fn,
        prior_regularizer_fn=regularizer,
    )

    theta = jnp.array([1.0], dtype=jnp.float64)
    assert with_reg(theta) < no_reg(theta)


def test_make_logdensity_fn_auto_excludes_delta_and_injects_fixed():
    specs = create_prior_specs({"x": ("u", -5.0, 5.0), "efac": ("fixed", 2.0)})

    def ll_fn(params):
        # Loglike expects fixed parameter to be available in params.
        return -0.5 * (params["x"] - params["efac"]) ** 2

    logdensity = make_logdensity_fn(
        prior_specs=specs,
        loglike_fn=ll_fn,
    )

    inside = logdensity(jnp.array([2.0], dtype=jnp.float64))
    assert jnp.isfinite(inside)


def test_make_logdensity_fn_does_not_override_transformed_values_with_fixed():
    specs = create_prior_specs(
        {
            "log10EQUAD": ("u", -5.0, 0.0),
            "EQUAD": ("fixed", 0.0),
        },
    )

    def transform_fn(sampled):
        return {"EQUAD": 10 ** sampled["log10EQUAD"]}

    def ll_fn(params):
        # Should depend on transformed EQUAD, not fixed EQUAD.
        return -(params["EQUAD"] - 0.1) ** 2

    logdensity = make_logdensity_fn(
        prior_specs=specs,
        loglike_fn=ll_fn,
        transform_fn=transform_fn,
    )

    at_bad = logdensity(jnp.array([-2.0], dtype=jnp.float64))  # EQUAD = 1e-2
    at_good = logdensity(jnp.array([-1.0], dtype=jnp.float64))  # EQUAD = 1e-1
    assert at_good > at_bad
