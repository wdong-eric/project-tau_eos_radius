import importlib.util
import json
from pathlib import Path

import arviz as az
import numpy as np
import pytest

ROOT = Path(__file__).parents[1]
MANIFEST = ROOT / "configs" / "studies" / "physical_recovery_5b1b" / "study.toml"
FULL_IN_MEMORY_MANIFEST = (
    ROOT / "configs" / "studies" / "in_memory_pta_recovery_v1" / "study.toml"
)
SCRIPT = ROOT / "scripts" / "run_physical_recovery_study.py"
SPEC = importlib.util.spec_from_file_location("physical_recovery_study", SCRIPT)
study_module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(study_module)


def _factored_dataset_specification():
    return {
        "pulsar_name": "J1234+5678",
        "time_origin_mjd_tdb": "60000.0",
        "time_scale_s": 10.0,
        "normalized_epoch_times": [0.0, 0.5, 2.0],
        "epoch_uncertainty_scales": [1.0, 2.0, 0.5],
        "channel_frequencies_mhz": [800.0, 1400.0],
        "channel_nominal_uncertainties_s": [2.0e-6, 1.0e-6],
        "backend": "A",
        "reference_omega_rad_s": 100.0,
        "sky_position_icrs": [1.0, 0.0, 0.0],
    }


def test_synthetic_dataset_expands_epoch_channel_geometry_epoch_major():
    dataset = study_module._synthetic_dataset(_factored_dataset_specification())

    np.testing.assert_array_equal(
        dataset.state_time_s, [0.0, 0.0, 5.0, 5.0, 20.0, 20.0]
    )
    np.testing.assert_array_equal(dataset.ssb_toa_s, dataset.state_time_s)
    np.testing.assert_array_equal(
        dataset.frequency_mhz, [800.0, 1400.0, 800.0, 1400.0, 800.0, 1400.0]
    )
    np.testing.assert_array_equal(
        dataset.nominal_uncertainty_s,
        [2.0e-6, 1.0e-6, 4.0e-6, 2.0e-6, 1.0e-6, 0.5e-6],
    )
    np.testing.assert_array_equal(dataset.backend_flags, ["A"] * 6)


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        (
            {"normalized_epoch_times": []},
            "normalized_epoch_times must be a nonempty 1-dimensional array",
        ),
        (
            {"normalized_epoch_times": [0.0, 0.5, 0.5]},
            "normalized_epoch_times must be finite and strictly increasing",
        ),
        (
            {"epoch_uncertainty_scales": [1.0, 2.0]},
            "epoch_uncertainty_scales must have one value per",
        ),
        (
            {"epoch_uncertainty_scales": [1.0, 0.0, 1.0]},
            "epoch_uncertainty_scales must be finite and positive",
        ),
        (
            {"channel_nominal_uncertainties_s": [2.0e-6]},
            "channel_nominal_uncertainties_s must have one value per",
        ),
    ],
)
def test_synthetic_dataset_rejects_invalid_epoch_channel_geometry(updates, message):
    specification = {**_factored_dataset_specification(), **updates}

    with pytest.raises(ValueError, match=message):
        study_module._synthetic_dataset(specification)


def test_study_dry_run_resolves_the_explicit_cadence_and_cases(tmp_path):
    result = study_module.run_study(
        MANIFEST,
        output_directory=tmp_path / "study-output",
        selected_cases=("stochastic_ratio_free",),
        dry_run=True,
    )

    assert result["n_rows"] == 45
    assert result["baseline_s"] == pytest.approx(1.6e5)
    assert result["dataset"]["pulsar_name"] == "J1234+5678"
    assert [case["name"] for case in result["cases"]] == ["stochastic_ratio_free"]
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


def test_full_in_memory_study_has_the_declared_pta_geometry_and_ladder(
    tmp_path,
):
    study = study_module.load_study(
        FULL_IN_MEMORY_MANIFEST, output_directory=tmp_path / "full-output"
    )
    dataset = study_module._synthetic_dataset(study["dataset"])
    result = study_module.run_study(
        FULL_IN_MEMORY_MANIFEST,
        output_directory=tmp_path / "full-output",
        dry_run=True,
    )

    assert result["schema_version"] == 2
    assert len(result["injection"]["config_sha256"]) == 64
    assert all(len(case["fit_config_sha256"]) == 64 for case in result["cases"])
    assert result["n_rows"] == 314
    assert result["baseline_s"] == pytest.approx(1092.0 * 86400.0)
    np.testing.assert_array_equal(dataset.frequency_mhz[:4], [800, 1400] * 2)
    np.testing.assert_array_equal(dataset.backend_flags, ["A"] * 314)
    assert dataset.timing_design_matrix.shape == (314, 0)
    assert np.min(dataset.nominal_uncertainty_s) == pytest.approx(0.64e-6)
    assert np.max(dataset.nominal_uncertainty_s) == pytest.approx(1.44e-6)

    injection_config = study_module.load_run_config(study["injection"]["config"])
    injection_runtime = study_module.assemble_runtime(injection_config, dataset)
    for case in study["cases"]:
        fit_config = study_module.load_run_config(case["fit_config"])
        assert fit_config.measurement == injection_config.measurement
        assert fit_config.physical == injection_config.physical
        assert fit_config.linear_components == injection_config.linear_components
        ratio = fit_config.parameters["ratio"]
        assert (ratio.kind, ratio.low, ratio.high) == (
            "log_uniform",
            0.01,
            2.0,
        )
        process_noise = fit_config.parameters["Q_xitot"]
        assert (process_noise.kind, process_noise.low, process_noise.high) == (
            "log_uniform",
            1.0e-30,
            1.0e-25,
        )
        partition = fit_config.parameters["p_xic"]
        assert (partition.kind, partition.low, partition.high) == (
            "uniform",
            0.0,
            1.0,
        )
        assert fit_config.sampler.num_warmup == 1000
        assert fit_config.sampler.num_samples_per_chain == 2000
        assert fit_config.sampler.target_accept == pytest.approx(0.95)
    truth = study["injection"]["truth"]
    assert truth["Q_xitot"] == pytest.approx(1.0e-28)
    kf_inputs, _ = injection_runtime.likelihood.prepare(truth)
    assert np.max(np.abs(np.asarray(kf_inputs.Q))) > 0.0
    blocks = injection_runtime.likelihood.observation_model.row_indices_by_block
    assert len(blocks) == 157
    assert {rows.size for rows in blocks} == {2}
    assert injection_runtime.likelihood.linear_model.n_latent_coefficients == 60
    dm_design = np.asarray(
        injection_runtime.likelihood.linear_model.evaluate_design_matrix(truth)
    )
    assert np.linalg.matrix_rank(dm_design) == 60
    np.testing.assert_allclose(
        np.asarray(kf_inputs.R)[:, 0, 1],
        10.0 ** (2.0 * truth["J1234+5678_A_log10_ecorr"]),
    )

    sampled = {case["name"]: set(case["sampled_names"]) for case in result["cases"]}
    physical_covariance_names = {"ratio", "Q_xitot", "p_xic"}
    assert all(
        physical_covariance_names <= sampled_names for sampled_names in sampled.values()
    )
    assert {name: len(names) for name, names in sampled.items()} == {
        "physical_fixed_nuisance": 8,
        "measurement_free": 11,
        "measurement_dm_free": 13,
    }
    assert sampled["measurement_free"] - sampled["physical_fixed_nuisance"] == {
        "J1234+5678_A_efac",
        "J1234+5678_A_log10_t2equad",
        "J1234+5678_A_log10_ecorr",
    }
    assert sampled["measurement_dm_free"] - sampled["measurement_free"] == {
        "J1234+5678_dmGP_gamma",
        "J1234+5678_dmGP_log10_A",
    }

    cases = {case["name"]: case for case in result["cases"]}
    core_correlations = {
        ("ratio", "delta_lag_0"),
        ("tau", "Q_xitot"),
        ("ratio", "p_xic"),
        ("Q_xitot", "kappa1"),
        ("Q_xitot", "kappa2"),
    }
    assert all(
        core_correlations <= {tuple(pair) for pair in case["correlation_pairs"]}
        for case in cases.values()
    )
    assert (
        "Q_xitot",
        "J1234+5678_A_log10_t2equad",
    ) in {tuple(pair) for pair in cases["measurement_free"]["correlation_pairs"]}
    assert (
        "Q_xitot",
        "J1234+5678_dmGP_log10_A",
    ) in {tuple(pair) for pair in cases["measurement_dm_free"]["correlation_pairs"]}


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        (
            'name = "physical_fixed_nuisance"',
            'name = "../physical_fixed_nuisance"',
            "path-safe component",
        ),
        (
            "{ simulation_seed = 20260824, sampler_seed = 731 },",
            "{ simulation_seed = true, sampler_seed = 731 },",
            "simulation_seed must be an integer",
        ),
        (
            "{ simulation_seed = 20260824, sampler_seed = 731 },",
            "{ simulation_seed = 20260824, sampler_seed = 731.0 },",
            "sampler_seed must be an integer",
        ),
        (
            "realizations = [\n  { simulation_seed = 20260824, sampler_seed = 731 },\n]",
            "realizations = []",
            "must contain realizations",
        ),
        (
            "{ simulation_seed = 20260824, sampler_seed = 731 },",
            "{ simulation_seed = 20260824, sampler_seed = 731 },\n"
            "  { simulation_seed = 20260824, sampler_seed = 731 },",
            "duplicate study realization",
        ),
    ],
)
def test_study_rejects_ambiguous_run_identities(tmp_path, old, new, message):
    manifest = tmp_path / "invalid-identity.toml"
    source = FULL_IN_MEMORY_MANIFEST.read_text(encoding="utf-8")
    assert old in source
    manifest.write_text(source.replace(old, new, 1), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        study_module.load_study(manifest, output_directory=tmp_path / "output")


@pytest.mark.parametrize("value", ["false", "0.0", "1.0", '"0.94"'])
def test_study_rejects_invalid_hdi_probability(tmp_path, value):
    manifest = tmp_path / "invalid-hdi.toml"
    source = FULL_IN_MEMORY_MANIFEST.read_text(encoding="utf-8")
    manifest.write_text(
        source.replace("hdi_probability = 0.94", f"hdi_probability = {value}", 1),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="hdi_probability must be numeric"):
        study_module.load_study(manifest, output_directory=tmp_path / "output")


def test_study_rejects_unknown_correlation_names_before_sampling(tmp_path):
    study = study_module.load_study(
        FULL_IN_MEMORY_MANIFEST, output_directory=tmp_path / "output"
    )
    dataset = study_module._synthetic_dataset(study["dataset"])
    case = {
        **study["cases"][0],
        "correlation_pairs": [["tau", "misspelled_parameter"]],
    }

    with pytest.raises(ValueError, match="contains unknown names"):
        study_module._prepare_fit_case(case, dataset, study["injection"]["truth"])


def test_schema_v2_summary_merge_preserves_completed_runs():
    cases = [{"name": "first"}, {"name": "second"}]
    completed = {
        "case": "first",
        "simulation_seed": 314,
        "sampler_seed": 11,
        "truth_and_recovery": {"tau": {}},
    }
    simulated_first = {
        "case": "first",
        "simulation_seed": 314,
        "sampler_seed": 11,
        "status": "simulated",
    }
    simulated_second = {
        "case": "second",
        "simulation_seed": 314,
        "sampler_seed": 12,
        "status": "simulated",
    }
    injection = {"simulation_seed": 314}

    merged = study_module._merge_study_summary(
        {"cases": cases, "injections": [injection], "runs": [completed]},
        {
            "cases": cases,
            "injections": [injection],
            "runs": [simulated_first, simulated_second],
        },
    )

    assert merged["runs"] == [completed, simulated_second]
    assert not merged["simulation_only"]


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


def test_recovery_cornerplot_uses_registry_order_and_writes_png(tmp_path, monkeypatch):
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
            "delta_omgc_dot": rng.normal(truth["delta_omgc_dot"], 1.0e-12, shape),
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
