import importlib.util
import json
from pathlib import Path

import jax
import numpy as np
import pytest

ROOT = Path(__file__).parents[1]
SCRIPT = ROOT / "scripts" / "benchmark_kf_runtime.py"
SPEC = importlib.util.spec_from_file_location("benchmark_kf_runtime", SCRIPT)
benchmark = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(benchmark)


@pytest.fixture(scope="module")
def canonical_case():
    case = benchmark._case(
        "test",
        varied_axis="none",
        n_toas=18,
        block_size=3,
        fourier_coefficients=4,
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


def test_fixture_uses_exact_discovery_parameters_and_dm_mode_count(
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
        "J1234+5678_A_log10_ecorr",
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
    assert inventory["groups"]["layout.padded_ecorr_support_mask"]["shapes"] == [
        "(6, 3, 3)"
    ]
    assert "layout.residual_s_by_block" not in inventory["groups"]
    assert "layout.omega_ref_rad_s_by_block" not in inventory["groups"]
    assert {
        name for name in inventory["groups"] if name.startswith("measurement.")
    } == {
        "measurement.discovery_quantization_toa_s",
        "measurement.ecorr_support_rows",
    }
    assert np.isfinite(np.asarray(jax.jit(value)(theta)))


def test_controller_runs_fresh_targets_and_writes_versioned_json(tmp_path, monkeypatch):
    cases = [
        benchmark._case(
            "mock",
            varied_axis="none",
            n_toas=12,
            block_size=3,
            fourier_coefficients=4,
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

    assert saved["schema_version"] == 4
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
