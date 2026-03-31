from __future__ import annotations

import configparser

from timkf.pipeline.prior_handling import (
    load_prior_dict_from_config,
    persist_priors_to_config,
)


def test_load_prior_dict_from_config_uses_default_when_missing_section():
    cfg = configparser.ConfigParser()
    out = load_prior_dict_from_config(
        cfg,
        default_prior_dict={"x": ("u", -1.0, 1.0)},
    )
    assert out == {"x": ("u", -1.0, 1.0)}


def test_persist_priors_to_config_replaces_stale_spec_key():
    cfg = configparser.ConfigParser()
    cfg.read_dict({"priors": {"spec": "{'x': ('u', 0, 1)}"}})

    persist_priors_to_config(cfg, {"y": ("u", -1.0, 1.0)})

    assert cfg.has_section("priors")
    assert not cfg.has_option("priors", "spec")
    assert cfg.get("priors", "y") == "u, -1.0, 1.0"
