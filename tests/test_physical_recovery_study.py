import importlib.util
from pathlib import Path

import arviz as az
import numpy as np
import pytest

ROOT = Path(__file__).parents[1]
MANIFEST = ROOT / "configs" / "studies" / "physical_recovery_5b1b" / "study.toml"
SCRIPT = ROOT / "scripts" / "run_physical_recovery_study.py"
SPEC = importlib.util.spec_from_file_location("physical_recovery_study", SCRIPT)
study_module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(study_module)


def test_study_dry_run_resolves_the_explicit_cadence_and_cases(tmp_path):
    result = study_module.run_study(
        MANIFEST,
        output_directory=tmp_path / "study-output",
        selected_cases=("stochastic_ratio_free",),
        dry_run=True,
    )

    assert result["n_rows"] == 45
    assert result["baseline_s"] == pytest.approx(1.6e5)
    assert len(result["dataset_spec_sha256"]) == 64
    assert len(result["dataset_fingerprint"]) == 64
    assert [case["name"] for case in result["cases"]] == [
        "stochastic_ratio_free"
    ]
    assert result["cases"][0]["sampled_names"] == [
        "delta_lag_0",
        "delta_omgc_dot",
        "ratio",
        "tau",
    ]
    config = study_module.load_run_config(
        ROOT
        / "configs"
        / "studies"
        / "physical_recovery_5b1b"
        / "stochastic_ratio_free.toml"
    )
    assert config.input is None
    assert not (tmp_path / "study-output").exists()


def test_study_rejects_incomplete_injection_truth(tmp_path):
    study = study_module.load_study(MANIFEST, output_directory=tmp_path)
    dataset = study_module._synthetic_dataset(study["dataset"])
    case = next(
        case for case in study["cases"] if case["name"] == "stochastic_ratio_free"
    )
    incomplete = {**case, "truth": dict(case["truth"])}
    incomplete["truth"].pop("ratio")

    with pytest.raises(ValueError, match=r"truth must match.*missing=.*ratio"):
        study_module._prepare_case(incomplete, dataset)


def test_recovery_summary_reports_native_and_derived_correlations(tmp_path):
    study = study_module.load_study(MANIFEST, output_directory=tmp_path)
    dataset = study_module._synthetic_dataset(study["dataset"])
    case = next(
        case for case in study["cases"] if case["name"] == "stochastic_ratio_free"
    )
    _, runtime, _, truth = study_module._prepare_case(case, dataset)

    rng = np.random.default_rng(20260817)
    shape = (2, 100)
    posterior = {
        "delta_lag_0": rng.normal(truth["delta_lag_0"], 1.0e-7, shape),
        "delta_omgc_dot": rng.normal(truth["delta_omgc_dot"], 1.0e-12, shape),
        "ratio": rng.normal(truth["ratio"], 0.02, shape),
        "tau": rng.lognormal(np.log(truth["tau"]), 0.03, shape),
    }
    idata = az.from_dict(
        posterior=posterior,
        sample_stats={
            "lp": np.full(shape, -10.0),
            "diverging": np.zeros(shape, dtype=bool),
        },
    )
    idata.attrs["psrspin_run_identity"] = "test-identity"

    summary = study_module.summarize_recovery(
        idata,
        runtime,
        truth,
        hdi_probability=0.94,
        correlation_pairs=case["correlation_pairs"],
    )

    derived = summary["truth_and_recovery"]
    assert derived["A_lag"]["truth"] == pytest.approx(4.0e-7)
    assert derived["kappa1"]["truth"] == pytest.approx(-0.5)
    assert derived["kappa2"]["truth"] == pytest.approx(0.625)
    assert derived["A_dot"]["truth"] == pytest.approx(-0.256)
    assert derived["ratio"]["prior_width_contraction"] is not None
    assert "ratio__delta_lag_0" in summary["correlations"]
    assert "ratio__delta_omgc_dot" in summary["correlations"]
    assert summary["finite_log_probability"]
    assert summary["run_identity"] == "test-identity"


def test_recovery_cornerplot_uses_registry_order_and_writes_png(
    tmp_path, monkeypatch
):
    study = study_module.load_study(MANIFEST, output_directory=tmp_path)
    dataset = study_module._synthetic_dataset(study["dataset"])
    case = next(
        case for case in study["cases"] if case["name"] == "stochastic_ratio_free"
    )
    _, runtime, _, truth = study_module._prepare_case(case, dataset)

    rng = np.random.default_rng(20260818)
    shape = (2, 64)
    idata = az.from_dict(
        posterior={
            "tau": rng.lognormal(np.log(truth["tau"]), 0.03, shape),
            "ratio": rng.normal(truth["ratio"], 0.02, shape),
            "delta_omgc_dot": rng.normal(
                truth["delta_omgc_dot"], 1.0e-12, shape
            ),
            "delta_lag_0": rng.normal(truth["delta_lag_0"], 1.0e-7, shape),
        },
        sample_stats={"diverging": np.zeros(shape, dtype=bool)},
    )
    output = tmp_path / "corner.png"
    captured = {}
    make_cornerplot = study_module.make_cornerplot

    def capture_cornerplot(**kwargs):
        captured.update(kwargs)
        return make_cornerplot(**kwargs)

    monkeypatch.setattr(study_module, "make_cornerplot", capture_cornerplot)

    study_module.save_recovery_cornerplot(idata, runtime, truth, output)

    assert output.stat().st_size > 0
    assert list(captured["idata"].posterior.data_vars) == list(
        runtime.registry.sampled_names
    )
    assert captured["prior_axis_scales"] == {"tau": "log"}
    assert captured["truths"] == {
        name: truth[name] for name in runtime.registry.sampled_names
    }
    assert captured["divergences"]
    assert captured["title_fmt"] == ".3g"
