from __future__ import annotations

import configparser
import math

import pytest

from timkf.pipeline.analysis_core import AnalysisRunner


class _TempoParam:
    def __init__(self, err: float):
        self.err = err


class _TempoPsr:
    def __init__(self, f0_err: float, f1_err: float):
        self._m = {"F0": _TempoParam(f0_err), "F1": _TempoParam(f1_err)}

    def __getitem__(self, key: str):
        return self._m[key]


def _runner() -> AnalysisRunner:
    cfg = configparser.ConfigParser()
    return AnalysisRunner(cfg)


def test_setup_priors_defaults_to_scaled_spin_parameters():
    runner = _runner()
    psr = _TempoPsr(f0_err=1.0e-8, f1_err=2.0e-16)

    specs = runner.setup_priors(
        prior_dict_input={},
        tempo_psr=psr,
        omgc_0_ref=100.0,
        omgc_dot_ref=-1.0e-10,
        omgc0_scale=1.0e-6,
        omgc_dot_scale=1.0e-18,
    )

    assert "z_delta_omgc0" in specs
    assert "z_delta_omgc_dot" in specs
    assert "omgc_0" not in specs
    assert "omgc_dot" not in specs
    assert "EFAC" not in specs
    assert "EQUAD" not in specs
    assert "jitter" not in specs

    expected_z0 = (1.0e-8 * 2.0 * math.pi * 1.0e3) / 1.0e-6
    expected_z1 = (2.0e-16 * 2.0 * math.pi * 1.0e3) / 1.0e-18
    assert specs["z_delta_omgc0"].kind == "uniform"
    assert specs["z_delta_omgc_dot"].kind == "uniform"
    assert specs["z_delta_omgc0"].low == pytest.approx(-expected_z0)
    assert specs["z_delta_omgc0"].high == pytest.approx(expected_z0)
    assert specs["z_delta_omgc_dot"].low == pytest.approx(-expected_z1)
    assert specs["z_delta_omgc_dot"].high == pytest.approx(expected_z1)


def test_setup_priors_raw_mode_autofills_raw_spin_parameters():
    runner = _runner()
    psr = _TempoPsr(f0_err=1.0e-8, f1_err=2.0e-16)

    specs = runner.setup_priors(
        prior_dict_input={},
        tempo_psr=psr,
        omgc_0_ref=10.0,
        omgc_dot_ref=-3.0e-11,
        spin_prior_space="raw",
    )

    assert "omgc_0" in specs
    assert "omgc_dot" in specs
    assert "z_delta_omgc0" not in specs
    assert "z_delta_omgc_dot" not in specs


def test_setup_priors_scaled_mode_requires_positive_scales():
    runner = _runner()
    psr = _TempoPsr(f0_err=1.0e-8, f1_err=2.0e-16)

    with pytest.raises(ValueError, match="must be positive"):
        runner.setup_priors(
            prior_dict_input={},
            tempo_psr=psr,
            omgc_0_ref=10.0,
            omgc_dot_ref=-3.0e-11,
            omgc0_scale=0.0,
            omgc_dot_scale=1.0,
        )


def test_setup_priors_does_not_autofix_noise_when_log10_noise_is_sampled():
    runner = _runner()
    psr = _TempoPsr(f0_err=1.0e-8, f1_err=2.0e-16)

    specs = runner.setup_priors(
        prior_dict_input={
            "log10EQUAD": ("u", -10.0, -1.0),
            "log10jitter": ("u", -10.0, -1.0),
        },
        tempo_psr=psr,
        omgc_0_ref=10.0,
        omgc_dot_ref=-3.0e-11,
    )

    assert "log10EQUAD" in specs and specs["log10EQUAD"].kind == "uniform"
    assert "log10jitter" in specs and specs["log10jitter"].kind == "uniform"
    assert "EQUAD" not in specs
    assert "jitter" not in specs


def test_setup_priors_uses_delta_entries_for_fixed_parameters():
    runner = _runner()
    psr = _TempoPsr(f0_err=1.0e-8, f1_err=2.0e-16)

    specs = runner.setup_priors(
        prior_dict_input={
            "x": ("u", -1.0, 1.0),
            "EFAC": ("fixed", 1.0),
            "EQUAD": ("fixed", 0.0),
        },
        tempo_psr=psr,
        omgc_0_ref=10.0,
        omgc_dot_ref=-3.0e-11,
    )
    assert specs["x"].kind == "uniform"
    assert specs["EFAC"].kind == "delta" and specs["EFAC"].value == 1.0
    assert specs["EQUAD"].kind == "delta" and specs["EQUAD"].value == 0.0
