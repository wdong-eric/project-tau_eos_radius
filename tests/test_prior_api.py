import numpy as np
import jax.numpy as jnp
import configparser

from timkf.pipeline.prior_handling import (
    create_prior_specs,
    get_sampled_param_names,
    make_log_prior_fn,
    parse_prior_section,
    sample_initial_position,
)


def test_create_prior_specs_and_log_prior():
    specs = create_prior_specs(
        {
            "tau": ("u", 1.0, 10.0),
            "Qc": ("logu", 1e-12, 1e-8),
            "EFAC": ("fixed", 1.0),
        }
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


def test_parse_prior_section_parses_and_canonicalizes_names():
    cfg = configparser.ConfigParser()
    cfg.read_dict(
        {
            "priors": {
                "efac": "u, 0, 4",
                "log10equad": "u, -10, -1",
                "jitter": "fixed, 0.0",
            }
        }
    )
    parsed = parse_prior_section(
        cfg,
        name_map={"efac": "EFAC", "log10equad": "log10EQUAD"},
    )
    assert parsed["EFAC"] == ("u", 0.0, 4.0)
    assert parsed["log10EQUAD"] == ("u", -10.0, -1.0)
    assert parsed["jitter"] == ("fixed", 0.0)


def test_parse_prior_section_keeps_short_arity_without_validation():
    cfg = configparser.ConfigParser()
    cfg.read_dict({"priors": {"x": "u, 0"}})
    parsed = parse_prior_section(cfg)
    assert parsed["x"] == ("u", 0)


def test_parse_prior_section_supports_literal_spec_dict():
    cfg = configparser.ConfigParser()
    cfg.read_dict(
        {
            "priors": {
                "spec": "{'x': ('u', -1, 1), 'EFAC': ('fixed', 1.0)}",
            }
        }
    )
    parsed = parse_prior_section(cfg)
    assert parsed["x"] == ("u", -1, 1)
    assert parsed["EFAC"] == ("fixed", 1.0)
