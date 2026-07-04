from __future__ import annotations

import math

import pytest

from timkf.pipeline.analysis_core import AnalysisRunner
from timkf.constants import Z_OMGC0, Z_OMGC_DOT


class _TempoParam:
    def __init__(self, err: float):
        self.err = err


class _TempoPsr:
    def __init__(self, f0_err: float, f1_err: float):
        self._m = {"F0": _TempoParam(f0_err), "F1": _TempoParam(f1_err)}

    def __getitem__(self, key: str):
        return self._m[key]


def _runner() -> AnalysisRunner:
    return AnalysisRunner()


def test_setup_priors_autofills_canonical_spin_parameters():
    runner = _runner()
    psr = _TempoPsr(f0_err=1.0e-8, f1_err=2.0e-16)

    with pytest.raises(ValueError, match="Missing required scaled spin priors"):
        runner.setup_priors(prior_dict_input={}, tempo_psr=psr, derive_missing_spin_priors=False)


def test_setup_priors_can_opt_in_to_autofill_canonical_spin_parameters():
    runner = _runner()
    psr = _TempoPsr(f0_err=1.0e-8, f1_err=2.0e-16)

    specs = runner.setup_priors(
        prior_dict_input={},
        tempo_psr=psr,
        derive_missing_spin_priors=True,
    )

    expected0 = 1.0e-8 * 2.0 * math.pi * 1.0e3 / Z_OMGC0
    expected1 = 2.0e-16 * 2.0 * math.pi * 1.0e3 / Z_OMGC_DOT
    assert specs["z_delta_omgc_0"].kind == "uniform"
    assert specs["z_delta_omgc_dot"].kind == "uniform"
    assert specs["z_delta_omgc_0"].low == pytest.approx(-expected0)
    assert specs["z_delta_omgc_0"].high == pytest.approx(expected0)
    assert specs["z_delta_omgc_dot"].low == pytest.approx(-expected1)
    assert specs["z_delta_omgc_dot"].high == pytest.approx(expected1)


def test_setup_priors_preserves_explicit_spin_parameters():
    runner = _runner()
    psr = _TempoPsr(f0_err=1.0e-8, f1_err=2.0e-16)

    specs = runner.setup_priors(
        prior_dict_input={
            "z_delta_omgc_0": ("u", -1.0, 1.0),
            "z_delta_omgc_dot": ("u", -2.0, 2.0),
        },
        tempo_psr=psr,
    )

    assert specs["z_delta_omgc_0"].low == -1.0
    assert specs["z_delta_omgc_0"].high == 1.0
    assert specs["z_delta_omgc_dot"].low == -2.0
    assert specs["z_delta_omgc_dot"].high == 2.0


def test_run_nested_forwards_to_sampling_runner(monkeypatch):
    runner = _runner()
    captured = {}

    def _fake_run_numpyro_model_nested(**kwargs):
        captured.update(kwargs)
        return "idata"

    monkeypatch.setattr(
        "timkf.pipeline.analysis_core.run_numpyro_model_nested",
        _fake_run_numpyro_model_nested,
    )

    out = runner.run_nested(
        model_fn=lambda: None,
        num_samples=25,
        posterior_resample_count="ess",
        seed=7,
        constructor_kwargs={"num_live_points": 123},
        termination_kwargs={"dlogZ": 1e-3},
        results_path="nested_results.json",
    )

    assert out == "idata"
    assert captured["num_samples"] == 25
    assert captured["posterior_resample_count"] == "ess"
    assert captured["seed"] == 7
    assert captured["constructor_kwargs"] == {"num_live_points": 123}
    assert captured["termination_kwargs"] == {"dlogZ": 1e-3}
    assert captured["results_path"] == "nested_results.json"
