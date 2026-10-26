import importlib.util
import json
import sys
from pathlib import Path

import jax
import numpy as np
import pytest

ROOT = Path(__file__).parents[1]
SCRIPT = ROOT / "scripts" / "benchmark_kf_runtime.py"
SPEC = importlib.util.spec_from_file_location("benchmark_kf_runtime", SCRIPT)
benchmark = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(benchmark)


def test_coordinate_comparison_adds_only_a_baseline_counterpart():
    original = benchmark.build_case_specifications(include_zero_k=True)
    compared = benchmark.build_case_specifications(
        include_zero_k=True, compare_state_coordinates=True
    )
    assert len(original) == 8
    assert compared[:-1] == original
    assert all(case["state_coordinates"] == "phic_omgc_omgs" for case in original)
    assert compared[-1] == {
        **original[0],
        "case_id": "baseline_phic_omgc_xsdlag",
        "varied_axis": "state_coordinates",
        "state_coordinates": "phic_omgc_xsdlag",
    }


@pytest.mark.parametrize("compare", [False, True])
def test_cli_passes_coordinate_comparison_to_custom_baseline(
    tmp_path, monkeypatch, compare
):
    output = tmp_path / "comparison.json"
    argv = [
        str(SCRIPT),
        "--output",
        str(output),
        "--base-n-toas",
        "24",
        "--n-toas",
        "24",
        "--base-block-size",
        "3",
        "--block-sizes",
        "3",
        "--base-fourier-coefficients",
        "0",
        "--fourier-coefficients",
        "0",
    ]
    if compare:
        argv.append("--compare-state-coordinates")
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(
        benchmark, "run_benchmark", lambda cases, **settings: {"cases": cases}
    )
    benchmark.main()
    cases = json.loads(output.read_text())["cases"]
    assert len(cases) == (2 if compare else 1)
    assert cases[0]["state_coordinates"] == "phic_omgc_omgs"
    if compare:
        assert cases[1]["state_coordinates"] == "phic_omgc_xsdlag"
    for case in cases:
        assert (case["n_toas"], case["block_size"], case["n_design_coeffs"]) == (
            24,
            3,
            0,
        )


@pytest.fixture(scope="module", params=["phic_omgc_omgs", "phic_omgc_xsdlag"])
def canonical_case(request):
    case = benchmark._case(
        "test",
        varied_axis="none",
        n_toas=18,
        block_size=3,
        fourier_coefficients=4,
        state_coordinates=request.param,
    )
    spin_pulsar = benchmark._synthetic_pulsar(case)
    runtime = benchmark.assemble_runtime(benchmark._runtime_config(case), spin_pulsar)
    return case, spin_pulsar, runtime


def test_fixture_has_exact_simultaneous_blocks_without_padding(canonical_case):
    case, spin_pulsar, runtime = canonical_case
    dimensions = benchmark._actual_dimensions(runtime, case)

    assert dimensions == {
        "n_toas": 18,
        "n_measurement_blocks": 6,
        "measurement_block_sizes": [3],
        "n_ecorr_supports": 6,
        "ecorr_support_sizes": [3],
        "n_padded_rows": 18,
        "n_design_coeffs": 4,
        "n_dm_fourier_modes": 2,
    }
    for block, rows in enumerate(
        runtime.hybrid_model.measurement_model.row_indices_by_block
    ):
        np.testing.assert_array_equal(rows, np.arange(3 * block, 3 * block + 3))
        assert np.unique(spin_pulsar.state_time_s[rows]).size == 1
    np.testing.assert_array_equal(
        spin_pulsar.pulsar.freqs, np.resize([800.0, 1400.0], spin_pulsar.n_rows)
    )
    assert spin_pulsar.state_time_s[-1] == 10.0 * case["tau_s"]
    assert np.any(spin_pulsar.pulsar.residuals != 0.0)
    assert spin_pulsar.omega_ref_rad_s == pytest.approx(2.0 * np.pi * 100.0)


def test_fixture_uses_exact_measurement_parameters_and_dm_mode_count(
    canonical_case,
):
    _, spin_pulsar, runtime = canonical_case
    hybrid_model = runtime.hybrid_model

    assert runtime.config.input is None
    assert hybrid_model.physical_model.N_STATES == 3
    assert spin_pulsar.pulsar.Mmat.shape == (18, 0)
    assert hybrid_model.measurement_model.parameter_names == (
        "J1234+5678_A_efac",
        "J1234+5678_A_log10_t2equad",
        "J1234+5678_be_A_log10_ecorr",
    )
    assert hybrid_model.linear_design_model.parameter_names == (
        "J1234+5678_dmGP_gamma",
        "J1234+5678_dmGP_log10_A",
    )
    assert hybrid_model.linear_design_model.n_design_coeffs == 4
    assert set(runtime.registry.parameter_names) == (
        set(runtime.config.parameters) | set(hybrid_model.measurement_parameter_names)
    )


def test_primal_structure_has_one_scan_and_no_n_toa_squared_aval(canonical_case):
    case, _, runtime = canonical_case
    value, theta, point = benchmark._value_function(runtime)
    structure = benchmark._primal_structure(value, theta, n_toas=case["n_toas"])
    differentiated_structure = benchmark._target_structure(
        jax.value_and_grad(value),
        theta,
        target="value_and_grad",
        n_toas=case["n_toas"],
    )
    inventory = benchmark._retained_array_inventory(runtime, point)

    assert structure["primal_scan_count"] == 1
    assert structure["forbidden_n_toa_squared_aval_shapes"] == []
    assert not structure["materialized_whitening_matrix_detected"]
    assert differentiated_structure["evaluated_target"] == "value_and_grad"
    assert differentiated_structure["target_forbidden_n_toa_squared_aval_shapes"] == []
    assert inventory["groups"]["linear_model.design_matrix_at_evaluation_point"] == {
        "array_count": 1,
        "logical_nbytes": 18 * 4 * np.dtype(np.float64).itemsize,
        "shapes": ["(18, 4)"],
        "dtypes": ["float64"],
    }
    for name in (
        "layout.ecorr_covariance_flat_index",
        "layout.ecorr_covariance_coefficient_index",
    ):
        assert inventory["groups"][name]["shapes"] == ["(54,)"]
        assert inventory["groups"][name]["logical_nbytes"] == 54 * 8
    selection_indices = inventory["groups"][
        "measurement.ecorr_selection_index_by_support"
    ]
    assert selection_indices["shapes"] == ["(6,)"]
    assert selection_indices["logical_nbytes"] == 6 * 8
    assert "layout.residual_s_by_block" not in inventory["groups"]
    assert "layout.omega_ref_rad_s_by_block" not in inventory["groups"]
    assert {
        name for name in inventory["groups"] if name.startswith("measurement.")
    } == {
        "measurement.discovery_quantization_toa_s",
        "measurement.ecorr_support_rows",
        "measurement.ecorr_selection_index_by_support",
    }
    assert np.isfinite(np.asarray(jax.jit(value)(theta)))


@pytest.mark.parametrize("block_size", [1, 3])
def test_preprocessing_reports_enterprise_basis_and_compact_support_bytes(block_size):
    case = benchmark._case(
        "preprocessing",
        varied_axis="block_size",
        n_toas=18,
        block_size=block_size,
        fourier_coefficients=4,
    )
    report = benchmark._worker_preprocessing(case)
    n_epochs = 18 // block_size

    assert report["actual_dimensions"]["n_ecorr_supports"] == n_epochs
    assert report["actual_dimensions"]["ecorr_support_sizes"] == [block_size]
    assert report["transient_enterprise_ecorr_support_matrix"] == {
        "shape": [18, n_epochs],
        "dtype": "float64",
        "nbytes": 18 * n_epochs * 8,
    }
    assert report["compact_retained_ecorr_supports"] == {
        "support_row_index_bytes": 18 * 8,
        "selection_index_by_support_bytes": n_epochs * 8,
        "total_logical_bytes": (18 + n_epochs) * 8,
    }


@pytest.mark.parametrize("coordinates", ["phic_omgc_omgs", "phic_omgc_xsdlag"])
def test_controller_runs_fresh_targets_and_writes_versioned_json(
    tmp_path, monkeypatch, coordinates
):
    cases = [
        benchmark._case(
            "mock",
            varied_axis="none",
            n_toas=12,
            block_size=3,
            fourier_coefficients=4,
            state_coordinates=coordinates,
        )
    ]
    calls = []

    def fake_worker(case, target, **settings):
        calls.append((case["case_id"], target, settings))
        return {"target": target, "process_rss": {"method": "mock"}}

    monkeypatch.setattr(benchmark, "_run_worker_subprocess", fake_worker)
    report = benchmark.run_benchmark(
        cases, repeat=2, warmups=1, rss_poll_interval_s=0.01
    )
    output = tmp_path / "benchmark.json"
    benchmark._write_new_json(output, report)
    saved = json.loads(output.read_text())

    assert saved["schema_version"] == 5
    assert saved["artifact_type"] == "psrspin.canonical_runtime_benchmark"
    assert saved["case_specifications"] == cases
    assert saved["settings"]["worker_compilation_cache_policy"] == (
        "new_empty_private_directory_per_case_and_target"
    )
    assert isinstance(saved["environment"]["hostname"], str)
    assert saved["synthetic_fixture"]["name"] == "canonical_benchmark_v1"
    physical_memory = saved["environment"]["physical_memory_bytes"]
    assert physical_memory is None or physical_memory > 0
    assert set(saved["environment"]["cpu_model"]) == {"value", "source"}
    assert set(saved["cases"][0]["targets"]) == {
        "preprocessing",
        "likelihood",
        "value_and_grad",
    }
    assert [target for _, target, _ in calls] == [
        "preprocessing",
        "likelihood",
        "value_and_grad",
    ]
    assert all(call[2]["repeat"] == 2 for call in calls)


@pytest.mark.parametrize("fourier_coefficients", [0, 4])
def test_coordinate_fixtures_preserve_priors_likelihood_and_gradient(
    fourier_coefficients,
):
    old_case = benchmark._case(
        "original",
        varied_axis="none",
        n_toas=18,
        block_size=3,
        fourier_coefficients=fourier_coefficients,
    )
    new_case = benchmark._case(
        "departure",
        varied_axis="state_coordinates",
        n_toas=18,
        block_size=3,
        fourier_coefficients=fourier_coefficients,
        state_coordinates="phic_omgc_xsdlag",
    )
    assert old_case["state_coordinates"] == "phic_omgc_omgs"
    old_config = benchmark._runtime_config(old_case)
    new_config = benchmark._runtime_config(new_case)
    assert old_config.parameters["lag"].kind == "fixed"
    assert old_config.parameters["lag"].value == 0.0
    assert new_config.parameters == {
        name: spec for name, spec in old_config.parameters.items() if name != "lag"
    }
    assert new_config.measurement == old_config.measurement
    assert new_config.linear_components == old_config.linear_components

    spin = benchmark._synthetic_pulsar(old_case)
    old_runtime = benchmark.assemble_runtime(old_config, spin)
    new_runtime = benchmark.assemble_runtime(new_config, spin)
    assert (
        new_runtime.hybrid_model.physical_model.state_coordinates == "phic_omgc_xsdlag"
    )
    assert old_runtime.registry.sampled_names == new_runtime.registry.sampled_names
    old_value, old_theta, point = benchmark._value_function(old_runtime)
    new_value, new_theta, _ = benchmark._value_function(new_runtime)
    np.testing.assert_array_equal(new_theta, old_theta)
    # Preserve the physical benchmark point across the noise-coordinate migration.
    np.testing.assert_allclose(
        [point["ratio"], point["Q_xitot"], point["Q_c"]],
        [0.2, 1.0e-24, 5.76e-25],
        rtol=1.0e-14,
        atol=0.0,
    )
    crust_torque = point["Q_c"] / (1.0 + point["ratio"]) ** 2
    np.testing.assert_allclose(
        [crust_torque, point["Q_xitot"] - crust_torque],
        [4.0e-25, 6.0e-25],
        rtol=1.0e-14,
        atol=0.0,
    )

    old_result, old_gradient = jax.jit(jax.value_and_grad(old_value))(old_theta)
    new_result, new_gradient = jax.jit(jax.value_and_grad(new_value))(new_theta)
    assert np.isfinite(new_result)
    assert np.all(np.isfinite(new_gradient))
    np.testing.assert_allclose(new_result, old_result, rtol=0.0, atol=1.0e-9)
    np.testing.assert_allclose(new_gradient, old_gradient, rtol=1.0e-8, atol=1.0e-8)
