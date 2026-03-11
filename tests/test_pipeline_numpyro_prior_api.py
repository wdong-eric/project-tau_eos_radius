import jax.numpy as jnp
import pytest

from timkf.pipeline.prior_handling import create_prior_specs, make_numpyro_model_fn


def test_make_numpyro_model_fn_injects_fixed_parameters():
    pytest.importorskip("numpyro")
    handlers = pytest.importorskip("numpyro.handlers")

    specs = create_prior_specs({"x": ("u", -5.0, 5.0), "EFAC": ("fixed", 2.0)})

    def ll_fn(params):
        return -0.5 * (params["x"] - params["EFAC"]) ** 2

    model_fn = make_numpyro_model_fn(prior_specs=specs, loglike_fn=ll_fn)
    trace = handlers.trace(
        handlers.seed(
            handlers.substitute(model_fn, data={"x": jnp.array(2.0)}),
            rng_seed=0,
        )
    ).get_trace()

    assert "x" in trace
    assert "EFAC" in trace
    assert trace["EFAC"]["type"] == "deterministic"
    assert "theta" in trace
    assert "loglike" in trace
    assert jnp.isfinite(jnp.asarray(trace["loglike"]["fn"].log_factor))


def test_make_numpyro_model_fn_weak_regularizer_is_optional():
    pytest.importorskip("numpyro")
    handlers = pytest.importorskip("numpyro.handlers")

    specs = create_prior_specs({"x": ("u", -5.0, 5.0)})

    def ll_fn(params):
        del params
        return jnp.array(0.0, dtype=jnp.float64)

    def weak_reg(sampled_params, params):
        del params
        return -0.5 * (sampled_params["x"] / 0.2) ** 2

    no_reg_model = make_numpyro_model_fn(prior_specs=specs, loglike_fn=ll_fn)
    with_reg_model = make_numpyro_model_fn(
        prior_specs=specs,
        loglike_fn=ll_fn,
        weak_prior_regularizer_fn=weak_reg,
    )

    no_reg_trace = handlers.trace(
        handlers.seed(
            handlers.substitute(no_reg_model, data={"x": jnp.array(1.0)}),
            rng_seed=0,
        )
    ).get_trace()
    with_reg_trace = handlers.trace(
        handlers.seed(
            handlers.substitute(with_reg_model, data={"x": jnp.array(1.0)}),
            rng_seed=0,
        )
    ).get_trace()

    assert "prior_reg" not in no_reg_trace
    assert "prior_reg" in with_reg_trace
    assert float(with_reg_trace["prior_reg"]["fn"].log_factor) == pytest.approx(-12.5)


def test_make_numpyro_model_fn_named_sites_and_theta_deterministic():
    numpyro = pytest.importorskip("numpyro")
    from numpyro.infer import MCMC, NUTS

    specs = create_prior_specs(
        {
            "x": ("u", -2.0, 2.0),
            "sigma": ("logu", 1e-3, 1.0),
            "EFAC": ("fixed", 2.0),
        }
    )

    def ll_fn(params):
        return -0.5 * ((params["x"] - params["EFAC"]) / params["sigma"]) ** 2

    model_fn = make_numpyro_model_fn(prior_specs=specs, loglike_fn=ll_fn)
    mcmc = MCMC(
        NUTS(model_fn),
        num_warmup=10,
        num_samples=15,
        num_chains=1,
        progress_bar=False,
    )
    mcmc.run(jnp.array([0, 1], dtype=jnp.uint32))

    samples = mcmc.get_samples(group_by_chain=True)
    assert "x" in samples
    assert "sigma" in samples
    assert "theta" in samples
    assert samples["x"].shape == (1, 15)
    assert samples["sigma"].shape == (1, 15)
    assert samples["theta"].shape == (1, 15, 2)
