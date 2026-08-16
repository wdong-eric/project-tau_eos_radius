import configparser

import pytest

from timkf.pipeline.prior_handling import (
    build_one_component_strn_transform_fn,
    build_one_component_wtn_transform_fn,
    build_two_component_dm_transform_fn,
    build_two_component_phase_transform_fn,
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
    assert canonicalize_prior_name("equad") == "EQUAD"
    assert canonicalize_prior_name("jitter") == "jitter"
    assert canonicalize_prior_name("log10qc") == "log10Qc"
    assert canonicalize_prior_name("log10q_xitot") == "log10Q_xitot"
    assert canonicalize_prior_name("p_xic") == "p_xic"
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


def test_expand_noise_priors_by_system_supports_physical_narrowband_noise():
    expanded = expand_noise_priors_by_system(
        {
            "EFAC": ("u", 0.5, 2.0),
            "EQUAD": ("fixed", 0.0),
            "jitter": ("fixed", 1e-8),
        },
        data_mode="nb",
        system_tags_unique=("UTMOST",),
    )

    assert expanded["EFAC_UTMOST"] == ("u", 0.5, 2.0)
    assert expanded["EQUAD_UTMOST"] == ("fixed", 0.0)
    assert expanded["jitter_UTMOST"] == ("fixed", 1e-8)


def test_one_component_strn_transform_maps_scaled_and_log10_parameters():
    transform = build_one_component_strn_transform_fn(system_tags_unique=("UTMOST",))

    params = transform(
        {
            "delta_phic_0": 0.0,
            "z_delta_omgc_0": 3.0,
            "z_delta_omgc_dot": -2.0,
            "log10Qc": -24.0,
            "EFAC_UTMOST": 1.2,
            "log10EQUAD_UTMOST": -7.0,
            "log10jitter_UTMOST": -8.0,
        }
    )

    assert float(params["delta_omgc_0"]) == pytest.approx(3.0e-9)
    assert float(params["delta_omgc_dot"]) == pytest.approx(-2.0e-18)
    assert float(params["Qc"]) == pytest.approx(1e-24)
    assert float(params["EQUAD_UTMOST"]) == pytest.approx(1e-7)
    assert float(params["jitter_UTMOST"]) == pytest.approx(1e-8)


def test_one_component_strn_transform_requires_per_system_jitter():
    transform = build_one_component_strn_transform_fn(system_tags_unique=("UTMOST",))

    with pytest.raises(ValueError, match="jitter_UTMOST"):
        transform(
            {
                "delta_phic_0": 0.0,
                "z_delta_omgc_0": 0.0,
                "z_delta_omgc_dot": 0.0,
                "Qc": 1e-24,
                "EFAC_UTMOST": 1.0,
                "EQUAD_UTMOST": 0.0,
            }
        )


def test_one_component_wtn_transform_omits_process_noise():
    transform = build_one_component_wtn_transform_fn(system_tags_unique=("UTMOST",))

    params = transform(
        {
            "delta_phic_0": 0.0,
            "z_delta_omgc_0": 3.0,
            "z_delta_omgc_dot": -2.0,
            "EFAC_UTMOST": 1.2,
            "log10EQUAD_UTMOST": -7.0,
            "log10jitter_UTMOST": -8.0,
        }
    )

    assert "Qc" not in params
    assert float(params["delta_omgc_0"]) == pytest.approx(3.0e-9)
    assert float(params["delta_omgc_dot"]) == pytest.approx(-2.0e-18)
    assert float(params["EQUAD_UTMOST"]) == pytest.approx(1e-7)
    assert float(params["jitter_UTMOST"]) == pytest.approx(1e-8)


def test_one_component_wtn_transform_rejects_qc_priors():
    transform = build_one_component_wtn_transform_fn(system_tags_unique=("UTMOST",))

    with pytest.raises(ValueError, match="fixes Qc=0"):
        transform(
            {
                "delta_phic_0": 0.0,
                "z_delta_omgc_0": 3.0,
                "z_delta_omgc_dot": -2.0,
                "log10Qc": -24.0,
                "EFAC_UTMOST": 1.2,
                "log10EQUAD_UTMOST": -7.0,
                "log10jitter_UTMOST": -8.0,
            }
        )


def test_two_component_phase_transform_has_no_dm_requirements():
    transform = build_two_component_phase_transform_fn(system_tags_unique=("UTMOST",))

    params = transform(
        {
            "delta_phic_0": 0.0,
            "delta_phis_0": 0.0,
            "z_delta_omgc_0": 1.0,
            "z_delta_omgc_dot": -1.0,
            "log10tau": 5.0,
            "lag": 1e-5,
            "ratio": 0.25,
            "log10Q_xitot": -24.0,
            "p_xic": 0.4,
            "EFAC_UTMOST": 1.0,
            "EQUAD_UTMOST": 0.0,
            "jitter_UTMOST": 0.0,
        }
    )

    assert "Qdm" not in params
    assert "delta_dm_0" not in params
    assert float(params["tau"]) == pytest.approx(1e5)
    assert float(params["ratio"]) == pytest.approx(0.25)
    assert float(params["x_c"]) == pytest.approx(0.8)
    assert float(params["x_s"]) == pytest.approx(0.2)
    assert float(params["Q_xitot"]) == pytest.approx(1e-24)
    assert float(params["p_xic"]) == pytest.approx(0.4)


def test_two_component_phase_transform_maps_legacy_qc_qs_to_xi_basis():
    transform = build_two_component_phase_transform_fn(system_tags_unique=("UTMOST",))

    params = transform(
        {
            "delta_phic_0": 0.0,
            "delta_phis_0": 0.0,
            "z_delta_omgc_0": 1.0,
            "z_delta_omgc_dot": -1.0,
            "tau": 5.0,
            "lag": 1e-5,
            "ratio": 0.25,
            "Qc": 2e-24,
            "Qs": 3e-24,
            "EFAC_UTMOST": 1.0,
            "EQUAD_UTMOST": 0.0,
            "jitter_UTMOST": 0.0,
        }
    )

    q_xic = 2e-24 * 0.8**2
    q_xis = 3e-24 * 0.2**2
    assert float(params["Q_xitot"]) == pytest.approx(q_xic + q_xis)
    assert float(params["p_xic"]) == pytest.approx(q_xic / (q_xic + q_xis))
    assert "Qc" not in params
    assert "Qs" not in params


def test_two_component_phase_transform_maps_legacy_log10_qc_qs_to_xi_basis():
    transform = build_two_component_phase_transform_fn(system_tags_unique=("UTMOST",))

    params = transform(
        {
            "delta_phic_0": 0.0,
            "delta_phis_0": 0.0,
            "z_delta_omgc_0": 1.0,
            "z_delta_omgc_dot": -1.0,
            "tau": 5.0,
            "lag": 1e-5,
            "ratio": 0.25,
            "log10Qc": -24.0,
            "log10Qs": -23.0,
            "EFAC_UTMOST": 1.0,
            "EQUAD_UTMOST": 0.0,
            "jitter_UTMOST": 0.0,
        }
    )

    q_xic = 1e-24 * 0.8**2
    q_xis = 1e-23 * 0.2**2
    assert float(params["Q_xitot"]) == pytest.approx(q_xic + q_xis)
    assert float(params["p_xic"]) == pytest.approx(q_xic / (q_xic + q_xis))
    assert "Qc" not in params
    assert "Qs" not in params


def test_two_component_phase_transform_requires_complete_xi_basis():
    transform = build_two_component_phase_transform_fn(system_tags_unique=("UTMOST",))

    with pytest.raises(ValueError, match="p_xic"):
        transform(
            {
                "delta_phic_0": 0.0,
                "delta_phis_0": 0.0,
                "z_delta_omgc_0": 1.0,
                "z_delta_omgc_dot": -1.0,
                "tau": 5.0,
                "lag": 1e-5,
                "ratio": 0.25,
                "Q_xitot": 1e-24,
                "EFAC_UTMOST": 1.0,
                "EQUAD_UTMOST": 0.0,
                "jitter_UTMOST": 0.0,
            }
        )

    with pytest.raises(ValueError, match="Q_xitot"):
        transform(
            {
                "delta_phic_0": 0.0,
                "delta_phis_0": 0.0,
                "z_delta_omgc_0": 1.0,
                "z_delta_omgc_dot": -1.0,
                "tau": 5.0,
                "lag": 1e-5,
                "ratio": 0.25,
                "p_xic": 0.4,
                "EFAC_UTMOST": 1.0,
                "EQUAD_UTMOST": 0.0,
                "jitter_UTMOST": 0.0,
            }
        )


def test_two_component_phase_transform_rejects_old_qtot_fqs_and_mixed_bases():
    transform = build_two_component_phase_transform_fn(system_tags_unique=("UTMOST",))
    base = {
        "delta_phic_0": 0.0,
        "delta_phis_0": 0.0,
        "z_delta_omgc_0": 1.0,
        "z_delta_omgc_dot": -1.0,
        "tau": 5.0,
        "lag": 1e-5,
        "ratio": 0.25,
        "EFAC_UTMOST": 1.0,
        "EQUAD_UTMOST": 0.0,
        "jitter_UTMOST": 0.0,
    }

    with pytest.raises(ValueError, match="no longer accept.*Qtot.*fqs"):
        transform({**base, "Qtot": 1e-24, "fqs": 0.4})

    with pytest.raises(ValueError, match="Do not mix"):
        transform({**base, "Q_xitot": 1e-24, "p_xic": 0.4, "Qc": 2e-24})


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
                "ratio": 0.25,
                "Q_xitot": 1e-10,
                "p_xic": 0.2,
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
                "ratio": 0.25,
                "Q_xitot": 1e-10,
                "p_xic": 0.2,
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
                "ratio": 0.25,
                "Q_xitot": 1e-10,
                "p_xic": 0.2,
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
