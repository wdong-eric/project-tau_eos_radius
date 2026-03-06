import numpy as np
import jax.numpy as jnp

from timkf.pipeline.prior_handling import (
    create_prior_specs,
    get_sampled_param_names,
    make_log_prior_fn,
    sample_initial_position,
)


def test_create_prior_specs_and_log_prior():
    specs = create_prior_specs(
        {
            "tau": ("u", 1.0, 10.0),
            "Qc": ("logu", 1e-12, 1e-8),
        },
        fixed_params={"EFAC": 1.0},
    )

    assert specs["tau"].kind == "uniform"
    assert specs["Qc"].kind == "loguniform"
    assert specs["EFAC"].kind == "delta"
    assert get_sampled_param_names(specs) == ("tau", "Qc")

    logp = make_log_prior_fn(specs)
    inside = logp(jnp.array([5.0, 1e-10]))
    outside = logp(jnp.array([20.0, 1e-10]))

    assert jnp.isfinite(inside)
    assert outside == -jnp.inf


def test_sample_initial_position():
    specs = create_prior_specs(
        {
            "tau": ("u", 1.0, 2.0),
            "Qc": ("logu", 1e-12, 1e-8),
        }
    )
    x0 = sample_initial_position(specs, rng=np.random.default_rng(1))
    assert x0.shape == (2,)
    assert 1.0 <= x0[0] <= 2.0
    assert 1e-12 <= x0[1] <= 1e-8
