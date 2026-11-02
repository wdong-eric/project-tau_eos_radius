import hashlib
import importlib.util
import json
import tomllib
from copy import copy
from dataclasses import replace
from pathlib import Path

import arviz as az
import numpy as np
import pytest
import sympy
import tomlkit

from psrspin.config import (
    FeatherConfig,
    PartimInputConfig,
    RunConfig,
    TorqueNoiseConfig,
    resolved_config_toml,
)
from psrspin.statespace import TwoComponentTimingModel

ROOT = Path(__file__).parents[1]
MANIFEST = ROOT / "configs" / "studies" / "physical_recovery_5b1b" / "study.toml"
FULL_IN_MEMORY_MANIFEST = (
    ROOT / "configs" / "studies" / "in_memory_pta_recovery_v1" / "study.toml"
)
J0740_MANIFEST = ROOT / "configs/studies/j0740_residual_recovery_v1/study.toml"
SCRIPT = ROOT / "scripts" / "run_physical_recovery_study.py"
SPEC = importlib.util.spec_from_file_location("physical_recovery_study", SCRIPT)
study_module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(study_module)


@pytest.fixture
def independent_torque_model():
    noise = TorqueNoiseConfig(
        covariance=(
            ("Q_c / (1 + ratio)**2", "0"),
            ("0", "Q_xitot - Q_c / (1 + ratio)**2"),
        )
    )
    symbols = {
        name: sympy.Symbol(name, real=True) for name in ("Q_c", "Q_xitot", "ratio")
    }
    return TwoComponentTimingModel(
        np.array([0.0, 10.0]), torque_noise_covariance=noise.compile_covariance(symbols)
    )


@pytest.mark.parametrize("vectorized", [False, True])
def test_derived_noise_diagnostics_preserve_physical_partition(
    vectorized, independent_torque_model
):
    ratio = np.array([0.25, 1.0, 4.0]) if vectorized else 0.25
    total = 1.0e-24
    truth = {
        "ratio": ratio,
        "Q_xitot": np.full(3, total) if vectorized else total,
        "Q_c": total * 0.4 * (1.0 + ratio) ** 2,
        "delta_lag_0": 2.0e-6,
        "delta_omgc_dot": -3.0e-12,
    }
    derived = study_module._derived_parameters(
        independent_torque_model, truth, baseline_s=10.0
    )

    assert set(derived) == {"kappa1", "kappa2", "A_lag", "A_dot"}
    np.testing.assert_allclose(
        derived["kappa1"],
        [-0.5, -0.2, 1.0] if vectorized else -0.5,
        rtol=1.0e-14,
        atol=0.0,
    )
    np.testing.assert_allclose(
        derived["kappa2"],
        [0.625, 1.0, 7.0] if vectorized else 0.625,
        rtol=1.0e-14,
        atol=0.0,
    )
    np.testing.assert_allclose(
        derived["A_lag"],
        ratio / (1.0 + ratio) * 2.0e-6,
        rtol=1.0e-14,
        atol=0.0,
    )
    assert derived["A_dot"] == pytest.approx(-1.5e-10, rel=1.0e-14, abs=0.0)


@pytest.mark.parametrize("vectorized", [False, True])
def test_derived_zero_noise_omits_undefined_noise_diagnostics(
    vectorized, independent_torque_model
):
    zero = np.zeros(3) if vectorized else 0.0
    truth = {
        "ratio": np.full(3, 0.25) if vectorized else 0.25,
        "Q_xitot": zero,
        "Q_c": zero,
        "delta_lag_0": 2.0e-6,
    }
    with np.errstate(divide="raise", invalid="raise"):
        derived = study_module._derived_parameters(
            independent_torque_model, truth, baseline_s=10.0
        )
    assert set(derived) == {"A_lag"}
    np.testing.assert_allclose(derived["A_lag"], 4.0e-7, rtol=1.0e-14, atol=0.0)


@pytest.mark.parametrize("vectorized", [False, True])
@pytest.mark.parametrize("cross", [-0.5, 0.5])
def test_correlated_noise_diagnostics_reconstruct_phase_response(vectorized, cross):
    covariance = np.array([[0.4, cross], [cross, 0.9]])
    noise = TorqueNoiseConfig(
        covariance=tuple(tuple(str(value) for value in row) for row in covariance)
    )
    model = TwoComponentTimingModel(
        np.array([0.0, 10.0]), torque_noise_covariance=noise.compile_covariance({})
    )
    ratio = np.array([0.25, 1.0, 4.0]) if vectorized else 0.25
    derived = study_module._derived_parameters(model, {"ratio": ratio}, baseline_s=10.0)

    # Recover g(a).T C_xi g(b), including correlated torque noise.
    a, b, tau = 3.0, 7.0, 10.0
    fa, fb = tau * -np.expm1(-np.array([a, b]) / tau)
    ga = np.stack(np.broadcast_arrays(a + ratio * fa, a - fa), axis=-1)
    gb = np.stack(np.broadcast_arrays(b + ratio * fb, b - fb), axis=-1)
    expected = np.einsum("...i,ij,...j->...", ga, covariance, gb)
    actual = covariance.sum() * (
        a * b + derived["kappa1"] * (a * fb + b * fa) + derived["kappa2"] * fa * fb
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-13)


@pytest.mark.parametrize("vectorized", [False, True])
def test_pure_exchange_noise_omits_undefined_normalized_diagnostics(vectorized):
    noise = TorqueNoiseConfig(covariance=(("1", "-1"), ("-1", "1")))
    model = TwoComponentTimingModel(
        np.array([0.0, 10.0]), torque_noise_covariance=noise.compile_covariance({})
    )
    ratio = np.array([0.25, 1.0, 4.0]) if vectorized else 0.25
    with np.errstate(divide="raise", invalid="raise"):
        derived = study_module._derived_parameters(
            model, {"ratio": ratio}, baseline_s=10.0
        )
    assert derived == {}


def _factored_dataset_specification():
    return {
        "pulsar_name": "J1234+5678",
        "time_scale_s": 10.0,
        "normalized_epoch_times": [0.0, 0.5, 2.0],
        "epoch_uncertainty_scales": [1.0, 2.0, 0.5],
        "channel_frequencies_mhz": [800.0, 1400.0],
        "channel_nominal_uncertainties_s": [2.0e-6, 1.0e-6],
        "backend": "A",
        "reference_omega_rad_s": 100.0,
        "sky_position_icrs": [1.0, 0.0, 0.0],
    }


@pytest.mark.parametrize(
    "crust_name, total_name",
    [("Q_c", "Q_xitot"), ("crust_power", "total_power")],
    ids=("legacy_names", "custom_names"),
)
@pytest.mark.parametrize(
    "crust, total, total_kind, expected_error",
    [
        (16.0e-24, 3.0e-24, "log_uniform", "positive-semidefinite"),
        (16.0e-24, 4.0e-24, "log_uniform", None),
        (16.0e-24, 6.0e-24, "log_uniform", None),
        (2.0e-24, 1.0e-24, "log_uniform", "strictly inside"),
        (2.0e-24, 2.0e-24, "log_uniform", None),
        (2.0e-24, 8.0e-24, "log_uniform", "strictly inside"),
        (0.0, 0.0, "fixed", None),
        (16.0e-24, 3.0e-24, "fixed", "positive-semidefinite"),
    ],
    ids=(
        "negative-superfluid",
        "physical-boundary",
        "physical-interior",
        "configured-boundary",
        "configured-interior",
        "upper-boundary",
        "fixed-zero-covariance",
        "fixed-invalid-covariance",
    ),
)
def test_injected_truth_uses_base_bounds_and_covariance_support(
    crust_name, total_name, crust, total, total_kind, expected_error, tmp_path
):
    total_specification = (
        {"kind": "fixed", "value": total}
        if total_kind == "fixed"
        else {"kind": "log_uniform", "low": 1.0e-24, "high": 8.0e-24}
    )
    config = RunConfig.model_validate(
        {
            "schema_version": 3,
            "measurement": {
                "selection_flag": "be",
                "ecorr_selection": [{"kind": "all_values", "flag": "be"}],
                "equad_convention": "t2equad",
                "parameters": {
                    "*_efac": {"kind": "fixed", "value": 1.0},
                    "*_log10_t2equad": {"kind": "fixed", "value": -8.0},
                    "*_log10_ecorr": {"kind": "fixed", "value": -8.0},
                },
            },
            "physical": {
                "kind": "two_component",
                "state_coordinates": "phic_omgc_xsdlag",
                "phase_spin_spindown": "improper_flat_marginalized",
                "initial_delta_lag": "stationary_marginalized",
                "torque_noise": {
                    "covariance": [
                        [f"{crust_name} / (1 + ratio)**2", "0"],
                        ["0", f"{total_name} - {crust_name} / (1 + ratio)**2"],
                    ],
                },
            },
            "linear_components": {
                "n_dm_fourier_modes": 0,
                "n_chromatic_fourier_modes": 0,
                "n_achromatic_robustness_fourier_modes": 0,
            },
            "parameters": {
                "tau": {"kind": "fixed", "value": 10.0},
                "ratio": {"kind": "fixed", "value": 1.0},
                crust_name: {"kind": "fixed", "value": crust},
                total_name: total_specification,
            },
            "sampler": {
                "backend": "nuts",
                "seed": 0,
                "num_warmup": 0,
                "num_samples_per_chain": 1,
                "num_chains": 1,
                "chain_method": "sequential",
                "target_accept": 0.9,
                "checkpoint_every": 1,
            },
            "output": {"directory": "unused"},
        }
    )
    spin = study_module._synthetic_pulsar(_factored_dataset_specification())
    runtime = study_module.assemble_runtime(config, spin)
    truth = {**runtime.registry.fixed_values, total_name: total}
    if expected_error is None:
        study_module._validate_truth(runtime, truth, owner="test injection")
        path = tmp_path / "fit.toml"
        path.write_text(resolved_config_toml(config))
        _, prepared = study_module._prepare_fit_case(
            {"name": "test", "fit_config": path, "correlation_pairs": []}, spin, truth
        )
        if total_kind != "fixed":
            samples = np.linspace(total, 7.9e-24, 40).reshape(2, 20)
            idata = az.from_dict(
                posterior={total_name: samples},
                sample_stats={
                    "lp": np.zeros_like(samples),
                    "diverging": np.zeros_like(samples, dtype=bool),
                },
            )
            summary = study_module.summarize_recovery(
                idata,
                prepared,
                truth,
                hdi_probability=0.94,
                correlation_pairs=[(total_name, "kappa1")],
            )
            recovered = summary["truth_and_recovery"]
            assert recovered[total_name]["truth"] == total
            assert recovered[total_name]["prior_width_contraction"] is not None
            assert recovered["kappa1"]["truth"] == pytest.approx(crust / (2 * total) - 1)
            assert recovered["kappa2"]["truth"] == pytest.approx(1.0)
    else:
        with pytest.raises(ValueError, match=expected_error) as error:
            study_module._validate_truth(runtime, truth, owner="test injection")
        if expected_error == "strictly inside":
            assert total_name in str(error.value)
            assert "(1e-24, 8e-24)" in str(error.value)


def test_synthetic_dataset_expands_epoch_channel_geometry_epoch_major():
    spin_pulsar = study_module._synthetic_pulsar(_factored_dataset_specification())

    np.testing.assert_array_equal(
        spin_pulsar.state_time_s, [0.0, 0.0, 5.0, 5.0, 20.0, 20.0]
    )
    np.testing.assert_array_equal(spin_pulsar.pulsar.toas, spin_pulsar.state_time_s)
    np.testing.assert_array_equal(
        spin_pulsar.pulsar.freqs, [800.0, 1400.0, 800.0, 1400.0, 800.0, 1400.0]
    )
    np.testing.assert_array_equal(
        spin_pulsar.pulsar.toaerrs,
        [2.0e-6, 1.0e-6, 4.0e-6, 2.0e-6, 1.0e-6, 0.5e-6],
    )
    np.testing.assert_array_equal(spin_pulsar.pulsar.flags["be"], ["A"] * 6)


@pytest.mark.parametrize(
    "input_kind,timing_engine,allow_reduced_precision",
    [
        ("partim", "pint", False),
        ("partim", "pint", True),
        ("partim", "tempo2", False),
        ("feather", None, False),
    ],
)
def test_j0740_study_loads_geometry_and_declares_all_nuisance(
    monkeypatch, tmp_path, input_kind, timing_engine, allow_reduced_precision
):
    declaration = tomllib.loads(J0740_MANIFEST.read_text())
    if input_kind == "partim":
        input_files = {"parfile": "source.par", "timfile": "source.tim"}
        declaration["dataset"] = {
            "kind": input_kind,
            "timing_engine": timing_engine,
            "feather_path": "prepared/source.feather",
            **input_files,
        }
    else:
        input_files = {"path": "source.feather"}
        declaration["dataset"] = {"kind": input_kind, **input_files}
    expected_hashes = {}
    for name, filename in input_files.items():
        contents = f"fixture {filename}".encode()
        (tmp_path / filename).write_bytes(contents)
        expected_hashes[name] = hashlib.sha256(contents).hexdigest()
    declaration["injection"]["config"] = str(
        J0740_MANIFEST.parent / declaration["injection"]["config"]
    )
    for case in declaration["cases"]:
        case["fit_config"] = str(J0740_MANIFEST.parent / case["fit_config"])
    manifest = tmp_path / "study.toml"
    manifest.write_text(tomlkit.dumps(declaration))
    study = study_module.load_study(manifest)
    dataset = study["dataset"]
    if input_kind == "partim":
        assert isinstance(dataset, PartimInputConfig)
        assert dataset.timing_engine == timing_engine
        assert dataset.parfile == tmp_path / "source.par"
        assert dataset.timfile == tmp_path / "source.tim"
        assert dataset.feather_path == tmp_path / "prepared/source.feather"
    else:
        assert isinstance(dataset, FeatherConfig)
        assert dataset.path == tmp_path / "source.feather"
    old_study = study_module.load_study(FULL_IN_MEMORY_MANIFEST)
    source = study_module._synthetic_pulsar(old_study["dataset"])
    source.pulsar.name = "J0740+6620"
    source.pulsar.residuals[:] = 42.0
    source.pulsar.flags = {
        "f": np.where(
            np.arange(source.n_rows) < source.n_rows // 2,
            "Rcvr1_2_GUPPI",
            "Rcvr_800_GUPPI",
        )
    }
    labels = tuple(
        name
        for name in study["injection"]["flat_coefficients"]
        if not name.startswith("delta_")
    )
    source.pulsar.fitpars = labels
    source.pulsar.Mmat = np.zeros((source.n_rows, len(labels)))
    source.timing_design_units = ("native",) * len(labels)
    calls = []

    def load(input_config):
        calls.append(input_config)
        return source

    monkeypatch.setattr(study_module, "load_spin_pulsar", load)
    prepared = study_module._load_study_pulsar(study["dataset"])
    assert calls[-1] is dataset
    np.testing.assert_array_equal(source.pulsar.residuals, 42.0)
    np.testing.assert_array_equal(prepared.pulsar.residuals, 0.0)
    for name in ("toas", "freqs", "toaerrs", "Mmat"):
        np.testing.assert_array_equal(
            getattr(prepared.pulsar, name), getattr(source.pulsar, name)
        )
    np.testing.assert_array_equal(prepared.state_time_s, source.state_time_s)
    np.testing.assert_array_equal(prepared.pulsar.flags["f"], source.pulsar.flags["f"])
    result = study_module.run_study(
        manifest,
        output_directory=tmp_path / "new-study",
        dry_run=True,
        allow_reduced_precision=allow_reduced_precision,
    )
    if input_kind == "partim":
        assert calls[-1].allow_reduced_precision is allow_reduced_precision
        assert result["dataset"]["allow_reduced_precision"] is allow_reduced_precision
    assert result["dataset"]["kind"] == input_kind
    assert result["input_sha256"] == expected_hashes
    assert json.loads(json.dumps(result)) == result
    assert [len(case["sampled_names"]) for case in result["cases"]] == [4, 10, 12]
    assert result["timing_design_labels"] == list(labels)
    assert len(result["injection"]["flat_coefficients"]) == 20
    assert not (tmp_path / "new-study").exists()


@pytest.mark.parametrize("input_kind", ["partim", "feather"])
def test_study_rejects_an_unapplied_input_time_cut(tmp_path, input_kind):
    declaration = tomllib.loads(J0740_MANIFEST.read_text())
    if input_kind == "feather":
        declaration["dataset"] = {"kind": "feather", "path": "source.feather"}
    declaration["dataset"]["ignore_first_days"] = 1.0
    manifest = tmp_path / "study.toml"
    manifest.write_text(tomlkit.dumps(declaration))

    with pytest.raises(ValueError, match="dataset.ignore_first_days must be 0"):
        study_module.load_study(manifest)


@pytest.fixture(params=["phic_omgc_omgs", "phic_omgc_xsdlag"])
def marginalized_injection(request):
    study = study_module.load_study(FULL_IN_MEMORY_MANIFEST)
    spin = study_module._synthetic_pulsar(study["dataset"])
    spin.pulsar.Mmat = np.sin(2.0 * np.pi * spin.state_time_s / spin.state_time_s[-1])[
        :, None
    ]
    spin.pulsar.fitpars = ("PX",)
    spin.timing_design_units = ("s / mas",)
    config = study_module.load_run_config(study["injection"]["config"])
    omitted = {"delta_phic_0", "delta_omgc_0", "delta_omgc_dot", "delta_lag_0"}
    if request.param == "phic_omgc_xsdlag":
        omitted.add("lag")
    config = config.model_copy(
        update={
            "physical": config.physical.model_copy(
                update={
                    "initial_delta_lag": "stationary_marginalized",
                    "phase_spin_spindown": "improper_flat_marginalized",
                    "state_coordinates": request.param,
                }
            ),
            "parameters": {
                k: v for k, v in config.parameters.items() if k not in omitted
            },
        }
    )
    truth = {k: v for k, v in study["injection"]["truth"].items() if k not in omitted}
    runtime = study_module.assemble_runtime(config, spin)
    flat = dict.fromkeys(runtime.hybrid_model.improper_flat_component_names, 0.0)
    simulation = runtime.hybrid_model.simulate_hybrid_residuals(
        truth, seed=314, flat_coefficients=flat
    )
    pulsar = copy(spin.pulsar)
    pulsar.residuals = simulation.residual_s
    runtime = study_module.assemble_runtime(config, replace(spin, pulsar=pulsar))
    return runtime, truth, flat, simulation


def test_marginalized_preflight_preserves_whole_blocks_and_rows(marginalized_injection):
    runtime, truth, _, simulation = marginalized_injection
    reduced, rows = study_module._dense_validation_runtime(runtime, 16)
    assert (rows[0], rows[-1]) == (0, runtime.spin_pulsar.n_rows - 1)
    for block in runtime.hybrid_model.measurement_model.row_indices_by_block:
        assert np.isin(block, rows).all() or not np.isin(block, rows).any()
    assert reduced.spin_pulsar.n_rows == 32
    np.testing.assert_array_equal(
        reduced.spin_pulsar.pulsar.Mmat, runtime.spin_pulsar.pulsar.Mmat[rows]
    )
    np.testing.assert_array_equal(
        reduced.spin_pulsar.pulsar.residuals, simulation.residual_s[rows]
    )
    result = study_module._injection_preflight(
        runtime, truth, simulation, dense_validation_blocks=16
    )
    assert result["truth_log_likelihood"]["row_indices"] == rows.tolist()
    assert abs(result["truth_log_likelihood"]["difference"]) < 1.0e-7
    assert (
        result["physical_design"]["state_coordinates"]
        == runtime.config.physical.state_coordinates
    )
    assert set(result["two_component_van_loan_agreement"]) == {"F", "Q", "B"}
    assert result["decomposition_max_abs_error_s"] == 0.0


def test_marginalized_recovery_omits_integrated_quantities(marginalized_injection):
    runtime, truth, _, _ = marginalized_injection
    rng = np.random.default_rng(1234)
    posterior = {
        name: rng.uniform(0.9, 1.1, (2, 100)) * truth[name]
        for name in runtime.registry.sampled_names
    }
    idata = az.from_dict(
        posterior=posterior,
        sample_stats={
            "lp": np.zeros((2, 100)),
            "diverging": np.zeros((2, 100), dtype=bool),
        },
    )
    summary = study_module.summarize_recovery(
        idata,
        runtime,
        truth,
        hdi_probability=0.94,
        correlation_pairs=[["ratio", "Q_c"]],
    )
    assert set(summary["truth_and_recovery"]) == {
        "tau",
        "ratio",
        "Q_xitot",
        "Q_c",
        "kappa1",
        "kappa2",
    }
    assert summary["truth_and_recovery"]["Q_xitot"]["prior_width_contraction"] is not None
    assert summary["truth_and_recovery"]["Q_c"]["prior_width_contraction"] is not None


def test_marginalized_injection_saves_declared_flat_coefficients(
    tmp_path, marginalized_injection
):
    runtime, truth, flat, simulation = marginalized_injection
    saved = study_module._save_injection_artifacts(
        tmp_path,
        runtime,
        truth,
        simulation,
        simulation_seed=314,
        flat_coefficients=flat,
        dense_validation_blocks=16,
    )
    summary = json.loads((tmp_path / saved["injection_summary"]).read_text())
    assert summary["flat_coefficients"] == flat
    with np.load(tmp_path / saved["injection_components"], allow_pickle=False) as data:
        assert (
            tuple(data["flat_coefficient_names"])
            == runtime.hybrid_model.improper_flat_component_names
        )
        np.testing.assert_array_equal(
            data["flat_coefficients"],
            [flat[name] for name in data["flat_coefficient_names"]],
        )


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
        study_module._synthetic_pulsar(specification)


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
    spin_pulsar = study_module._synthetic_pulsar(study["dataset"])
    case = next(
        case for case in study["cases"] if case["name"] == "stochastic_ratio_free"
    )
    incomplete = {**case, "truth": dict(case["truth"])}
    incomplete["truth"].pop("ratio")

    with pytest.raises(ValueError, match=r"truth must match.*missing=.*ratio"):
        study_module._prepare_case(incomplete, spin_pulsar)


def test_full_in_memory_study_has_the_declared_pta_geometry_and_ladder(
    tmp_path,
):
    study = study_module.load_study(
        FULL_IN_MEMORY_MANIFEST, output_directory=tmp_path / "full-output"
    )
    spin_pulsar = study_module._synthetic_pulsar(study["dataset"])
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
    np.testing.assert_array_equal(spin_pulsar.pulsar.freqs[:4], [800, 1400] * 2)
    np.testing.assert_array_equal(spin_pulsar.pulsar.flags["be"], ["A"] * 314)
    assert spin_pulsar.pulsar.Mmat.shape == (314, 0)
    assert np.min(spin_pulsar.pulsar.toaerrs) == pytest.approx(0.64e-6)
    assert np.max(spin_pulsar.pulsar.toaerrs) == pytest.approx(1.44e-6)

    injection_config = study_module.load_run_config(study["injection"]["config"])
    injection_runtime = study_module.assemble_runtime(injection_config, spin_pulsar)
    for case in study["cases"]:
        fit_config = study_module.load_run_config(case["fit_config"])
        assert (
            fit_config.measurement.selection_flag
            == injection_config.measurement.selection_flag
        )
        assert (
            fit_config.measurement.equad_convention
            == injection_config.measurement.equad_convention
        )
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
        crust_diffusion = fit_config.parameters["Q_c"]
        assert (crust_diffusion.kind, crust_diffusion.low, crust_diffusion.high) == (
            "log_uniform",
            1.0e-30,
            1.0e-25,
        )
        assert fit_config.sampler.num_warmup == 1000
        assert fit_config.sampler.num_samples_per_chain == 2000
        assert fit_config.sampler.target_accept == pytest.approx(0.95)
    truth = study["injection"]["truth"]
    truth_runtime = study_module._fixed_truth_runtime(injection_runtime, truth)
    assert truth_runtime.registry.sampled_names == ()
    assert truth_runtime.registry.fixed_values == truth
    assert truth["Q_xitot"] == pytest.approx(1.0e-27, rel=1.0e-14, abs=0.0)
    # Preserve the injected torque split while changing its public coordinates.
    crust_torque = truth["Q_c"] / (1.0 + truth["ratio"]) ** 2
    np.testing.assert_allclose(
        [crust_torque, truth["Q_xitot"] - crust_torque],
        [2.0e-28, 8.0e-28],
        rtol=1.0e-14,
        atol=0.0,
    )
    kf_inputs, _ = injection_runtime.hybrid_model.prepare(truth)
    assert np.max(np.abs(np.asarray(kf_inputs.Q))) > 0.0
    blocks = injection_runtime.hybrid_model.measurement_model.row_indices_by_block
    assert len(blocks) == 157
    assert {rows.size for rows in blocks} == {2}
    assert injection_runtime.hybrid_model.linear_design_model.n_design_coeffs == 60
    dm_design = np.asarray(
        injection_runtime.hybrid_model.linear_design_model.evaluate_design_matrix(truth)
    )
    assert np.linalg.matrix_rank(dm_design) == 60
    np.testing.assert_allclose(
        np.asarray(kf_inputs.R)[:, 0, 1],
        10.0 ** (2.0 * truth["J1234+5678_be_A_log10_ecorr"]),
    )

    sampled = {case["name"]: set(case["sampled_names"]) for case in result["cases"]}
    physical_covariance_names = {"ratio", "Q_xitot", "Q_c"}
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
        "J1234+5678_be_A_log10_ecorr",
    }
    assert sampled["measurement_dm_free"] - sampled["measurement_free"] == {
        "J1234+5678_dmGP_gamma",
        "J1234+5678_dmGP_log10_A",
    }

    cases = {case["name"]: case for case in result["cases"]}
    core_correlations = {
        ("ratio", "delta_lag_0"),
        ("tau", "Q_xitot"),
        ("ratio", "Q_c"),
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


@pytest.fixture(params=["phic_omgc_omgs", "phic_omgc_xsdlag"])
def injection_artifact_case(tmp_path, request):
    study = study_module.load_study(MANIFEST, output_directory=tmp_path / "study")
    spin_pulsar = study_module._synthetic_pulsar(study["dataset"])
    case = next(
        case for case in study["cases"] if case["name"] == "stochastic_ratio_free"
    )
    _, _, truth_runtime, truth = study_module._prepare_case(case, spin_pulsar)
    if request.param == "phic_omgc_xsdlag":
        config = truth_runtime.config
        config = config.model_copy(
            update={
                "physical": config.physical.model_copy(
                    update={"state_coordinates": request.param}
                ),
                "parameters": {
                    name: spec
                    for name, spec in config.parameters.items()
                    if name != "lag"
                },
            }
        )
        truth = {name: value for name, value in truth.items() if name != "lag"}
        truth_runtime = study_module.assemble_runtime(config, spin_pulsar)
    simulation = truth_runtime.hybrid_model.simulate_hybrid_residuals(truth, seed=314)
    injected_pulsar = copy(spin_pulsar.pulsar)
    injected_pulsar.residuals = simulation.residual_s
    injected_runtime = study_module.assemble_runtime(
        truth_runtime.config,
        replace(spin_pulsar, pulsar=injected_pulsar),
    )
    np.testing.assert_array_equal(spin_pulsar.pulsar.residuals, 0.0)
    assert injected_runtime.spin_pulsar.pulsar.residuals is simulation.residual_s
    return injected_runtime, truth, simulation


def test_injection_artifact_schema_v2_uses_simulated_physical_states(
    tmp_path, injection_artifact_case
):
    runtime, truth, simulation = injection_artifact_case
    output = tmp_path / "injection"

    saved = study_module._save_injection_artifacts(
        output,
        runtime,
        truth,
        simulation,
        simulation_seed=314,
    )

    summary = json.loads(
        (output / saved["injection_summary"]).read_text(encoding="utf-8")
    )
    assert summary["schema_version"] == 2
    assert (
        summary["preflight"]["physical_design"]["state_coordinates"]
        == runtime.config.physical.state_coordinates
    )
    with np.load(output / saved["injection_components"], allow_pickle=False) as data:
        assert set(data.files) == {
            "residual_s",
            "simulated_physical_states",
            "physical_residual_s",
            "linear_component_residual_s",
            "measurement_noise_s",
            "latent_coefficients",
            "pulsar_name",
            "ssb_toa_s",
            "state_time_s",
            "nominal_uncertainty_s",
            "frequency_mhz",
            "backend_flags",
            "omega_ref_rad_s",
            "sky_position_icrs",
            "timing_design_matrix",
            "timing_design_labels",
            "timing_design_units",
        }
        np.testing.assert_array_equal(
            data["simulated_physical_states"], simulation.simulated_physical_states
        )


def test_reuse_identical_rejects_pre_v2_injection_artifacts(
    tmp_path, injection_artifact_case
):
    runtime, truth, simulation = injection_artifact_case
    output = tmp_path / "injection"
    saved = study_module._save_injection_artifacts(
        output,
        runtime,
        truth,
        simulation,
        simulation_seed=314,
    )
    components_path = output / saved["injection_components"]
    with np.load(components_path, allow_pickle=False) as data:
        arrays = {name: np.asarray(data[name]) for name in data.files}
    arrays["physical_state_by_block"] = arrays.pop("simulated_physical_states")
    np.savez_compressed(components_path, **arrays)

    summary_path = output / saved["injection_summary"]
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["schema_version"] = 1
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(FileExistsError, match="choose a fresh output directory"):
        study_module._save_injection_artifacts(
            output,
            runtime,
            truth,
            simulation,
            simulation_seed=314,
            reuse_identical=True,
        )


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
    spin_pulsar = study_module._synthetic_pulsar(study["dataset"])
    case = {
        **study["cases"][0],
        "correlation_pairs": [["tau", "misspelled_parameter"]],
    }

    with pytest.raises(ValueError, match="contains unknown names"):
        study_module._prepare_fit_case(case, spin_pulsar, study["injection"]["truth"])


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
    spin_pulsar = study_module._synthetic_pulsar(study["dataset"])
    case = next(
        case for case in study["cases"] if case["name"] == "stochastic_ratio_free"
    )
    _, runtime, _, truth = study_module._prepare_case(case, spin_pulsar)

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
    spin_pulsar = study_module._synthetic_pulsar(study["dataset"])
    case = next(
        case for case in study["cases"] if case["name"] == "stochastic_ratio_free"
    )
    _, runtime, _, truth = study_module._prepare_case(case, spin_pulsar)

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
