import configparser

from timkf.pipeline.prior_handling import (
    build_two_component_dm_transform_fn,
    canonicalize_prior_name,
    create_prior_specs,
    expand_noise_priors_by_system,
    get_sampled_param_names,
    parse_prior_section,
)


def test_create_prior_specs():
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


def test_canonicalize_prior_name_supports_shared_and_per_system_noise():
    assert canonicalize_prior_name("efac") == "EFAC"
    assert canonicalize_prior_name("dmefac") == "DMEFAC"
    assert canonicalize_prior_name("log10dmequad") == "log10DMEQUAD"
    assert (
        canonicalize_prior_name("log10equad_rcvr1_2_guppi")
        == "log10EQUAD_rcvr1_2_guppi"
    )


def test_expand_wideband_noise_priors_copies_shared_specs_to_each_system():
    expanded = expand_noise_priors_by_system(
        {
            "EFAC": ("u", 0.5, 2.0),
            "log10EQUAD": ("u", -10.0, -6.0),
            "DMEFAC": ("fixed", 1.0),
            "log10DMEQUAD": ("fixed", -4.0),
            "EFAC_rcvr_800_guppi": ("fixed", 1.5),
        },
        data_mode="wb",
        system_tags_unique=("rcvr1_2_guppi", "rcvr_800_guppi"),
    )

    assert "EFAC" not in expanded
    assert expanded["EFAC_rcvr1_2_guppi"] == ("u", 0.5, 2.0)
    assert expanded["EFAC_rcvr_800_guppi"] == ("fixed", 1.5)
    assert expanded["log10EQUAD_rcvr1_2_guppi"] == ("u", -10.0, -6.0)
    assert expanded["DMEFAC_rcvr_800_guppi"] == ("fixed", 1.0)
    assert expanded["log10DMEQUAD_rcvr1_2_guppi"] == ("fixed", -4.0)


def test_expand_wideband_noise_priors_accepts_legacy_system_keys_keyword():
    expanded = expand_noise_priors_by_system(
        {"EFAC": ("fixed", 1.0)},
        data_mode="wb",
        system_tags_unique=("rcvr1_2_guppi",),
    )

    assert expanded["EFAC_rcvr1_2_guppi"] == ("fixed", 1.0)


def test_expand_noise_priors_by_system_supports_narrowband_jitter_defaults():
    expanded = expand_noise_priors_by_system(
        {
            "EFAC": ("u", 0.5, 2.0),
            "log10EQUAD": ("u", -10.0, -6.0),
            "log10jitter": ("fixed", 0.0),
            "log10jitter_rcvr_800_guppi": ("fixed", 1e-6),
        },
        data_mode="nb",
        system_tags_unique=("rcvr1_2_guppi", "rcvr_800_guppi"),
    )

    assert "EFAC" not in expanded
    assert "log10EQUAD" not in expanded
    assert "log10jitter" not in expanded
    assert expanded["EFAC_rcvr1_2_guppi"] == ("u", 0.5, 2.0)
    assert expanded["log10EQUAD_rcvr_800_guppi"] == ("u", -10.0, -6.0)
    assert expanded["log10jitter_rcvr1_2_guppi"] == ("fixed", 0.0)
    assert expanded["log10jitter_rcvr_800_guppi"] == ("fixed", 1e-6)


def test_transform_fn_requires_tau_dm_for_ou_process():
    transform = build_two_component_dm_transform_fn(
        data_mode="nb",
        system_tags_unique=("GLOBAL",),
        dm_process="ou",
        tie_initial_spin_offsets=True,
    )

    try:
        transform(
            {
                "z_delta_omgc_0": 1.0,
                "z_delta_omgc_dot": 2.0,
                "tau": 10.0,
                "x_s": 0.1,
                "Qtot": 1e-10,
                "fqs": 0.2,
                "Qdm": 1e-8,
                "lag": 1e-5,
                "EFAC_GLOBAL": 1.0,
                "EQUAD_GLOBAL": 0.0,
            }
        )
    except ValueError as exc:
        assert "tau_dm" in str(exc)
    else:
        raise AssertionError("Expected tau_dm to be required for dm_process='ou'")


def test_transform_fn_rejects_delta_omgs_when_tied():
    transform = build_two_component_dm_transform_fn(
        data_mode="nb",
        system_tags_unique=("GLOBAL",),
        dm_process="rw",
        tie_initial_spin_offsets=True,
    )

    try:
        transform(
            {
                "z_delta_omgc_0": 1.0,
                "z_delta_omgc_dot": 2.0,
                "tau": 10.0,
                "x_s": 0.1,
                "Qtot": 1e-10,
                "fqs": 0.2,
                "Qdm": 1e-8,
                "lag": 1e-5,
                "delta_omgs_0": 0.0,
                "EFAC_GLOBAL": 1.0,
                "EQUAD_GLOBAL": 0.0,
            }
        )
    except ValueError as exc:
        assert "tie_initial_spin_offsets=True" in str(exc)
    else:
        raise AssertionError("Expected delta_omgs_0 to be rejected in tied mode")


def test_transform_fn_requires_delta_omgs_when_untied():
    transform = build_two_component_dm_transform_fn(
        data_mode="nb",
        system_tags_unique=("GLOBAL",),
        dm_process="rw",
        tie_initial_spin_offsets=False,
    )

    try:
        transform(
            {
                "z_delta_omgc_0": 1.0,
                "z_delta_omgc_dot": 2.0,
                "tau": 10.0,
                "x_s": 0.1,
                "Qtot": 1e-10,
                "fqs": 0.2,
                "Qdm": 1e-8,
                "lag": 1e-5,
                "EFAC_GLOBAL": 1.0,
                "EQUAD_GLOBAL": 0.0,
            }
        )
    except ValueError as exc:
        assert "delta_omgs_0" in str(exc)
    else:
        raise AssertionError("Expected delta_omgs_0 to be required in untied mode")
