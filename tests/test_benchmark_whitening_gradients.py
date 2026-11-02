"""Gradient benchmark agreement and accounting, without speed assertions."""

import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest


def test_gradient_cli_records_reverse_and_preparation(tmp_path, monkeypatch):
    pytest.importorskip("psrspin_core")
    script = Path(__file__).parents[1] / "scripts" / "benchmark_whitening_gradients.py"
    monkeypatch.syspath_prepend(str(script.parent))
    spec = importlib.util.spec_from_file_location("benchmark_whitening_gradients", script)
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    case = driver.benchmark.BenchmarkCase("gradient_test", 16, (2, 4, 10), 3)
    monkeypatch.setattr(driver.benchmark, "CASES", (case,))
    output = tmp_path / "gradients.json"
    monkeypatch.setattr(sys, "argv", [
        str(script), "--cases", case.name, "--repeat", "3", "--warmups", "1",
        "--output", str(output),
    ])
    driver.main()
    saved = output.read_bytes()
    artifact = json.loads(saved)
    assert artifact["schema_version"] == 3
    result, = artifact["results"]
    assert result["case"]["block_pattern"] == [2, 4, 10]
    assert [w["design_columns"] for w in result["workloads"]] == [3, 0]
    assert [w["workload"] for w in result["workloads"]] == ["all_outputs", "residual_only"]
    for workload in result["workloads"]:
        assert set(workload["timings"]) == {
            "rust_value", "rust_dual_blas_1", "rust_dual_blas_5", "rust_dual_nalgebra_5",
            "rust_vector_blas_5", "rust_vector_nalgebra_5", "rust_reverse_5",
            "jax_value", "jax_reverse_5", "jax_forward_5",
        }
        gradients = workload["gradients_by_backend"]["rust_reverse_5"]
        assert np.shape(gradients) == (2, 5)
        np.testing.assert_allclose(
            gradients, workload["gradients"], rtol=driver.GRAD_RTOL, atol=driver.GRAD_ATOL,
        )
        preparation_s = (
            workload["rust_base_preparation_s"] + workload["rust_cache_preparation_s"]["reverse"]
        )
        assert workload["backend_preparation_s"]["rust_reverse_5"] == pytest.approx(preparation_s)
        for name, timing in workload["timings"].items():
            assert len(timing["samples_ms"]) == 3
            cost = workload["lifecycle"][name]
            setup_ms = 1e3 * (workload["common_setup_s"] + workload["backend_preparation_s"][name])
            first_ms = 1e3 * workload["first_execution_s"][name]
            total_ms = setup_ms + first_ms + sum(timing["samples_ms"][1:])
            assert cost["evaluation_count"] == 3
            assert cost["one_time_preparation_ms"] == pytest.approx(setup_ms)
            assert cost["preparation_plus_first_evaluation_ms"] == pytest.approx(setup_ms + first_ms)
            assert cost["preparation_plus_evaluation_sequence_ms"] == pytest.approx(total_ms)
            assert cost["amortized_ms_per_evaluation"] == pytest.approx(total_ms / 3)
        profile = workload["rust_reverse_gradient_profile"]
        assert len(profile["native_value_and_grad"]["samples_ms"]) == 3
        np.testing.assert_allclose(
            np.array(profile["native_value_and_grad"]["samples_ms"])
            + profile["binding_and_timers"]["samples_ms"],
            profile["profiled_total"]["samples_ms"],
        )
    with pytest.raises(SystemExit):
        driver.main()
    assert output.read_bytes() == saved
