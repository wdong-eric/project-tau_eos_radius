"""Shared workload contracts and production-backend parity; no speed assertions."""

from dataclasses import replace
import importlib.util
from pathlib import Path
import sys

import jax
import numpy as np
import pytest

from psrspin.reference import materialize_state_space_observation_moments
from psrspin.statespace import innovation_whiten
from psrspin.statespace.filtering.rust_whitening import (
    make_whitener_callback,
    make_whitener_ffi,
)

SCRIPT = Path(__file__).parents[1] / "scripts" / "whitening_benchmark.py"
SPEC = importlib.util.spec_from_file_location("whitening_benchmark", SCRIPT)
benchmark = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = benchmark
SPEC.loader.exec_module(benchmark)


@pytest.fixture(params=[make_whitener_callback, make_whitener_ffi], ids=["callback", "ffi"])
def make_whitener(request):
    native = pytest.importorskip("psrspin_core")
    if request.param is make_whitener_ffi and not hasattr(native, "ffi_registrations"):
        pytest.skip("requires the native ffi feature")
    return request.param


@pytest.mark.parametrize("pulsar", benchmark.PULSAR_DIMENSIONS["pulsars"], ids=lambda p: p["name"])
def test_pulsar_fixture_preserves_every_real_block_in_order(pulsar):
    case = next(c for c in benchmark.CASES if c.name == pulsar["case_name"])
    kf, design = benchmark.prepare_case(replace(case, n_design_cols=0))
    np.testing.assert_array_equal(kf.obs_dim_by_epoch, pulsar["block_sizes"])
    assert kf.n_epochs == pulsar["n_epochs"]
    assert kf.max_obs_dim == pulsar["max_block_size"]
    assert sum(kf.obs_dim_by_epoch) == pulsar["n_toas"]
    assert design.shape == (pulsar["n_epochs"], pulsar["max_block_size"], 0)
    assert case.n_design_cols == (
        pulsar["n_timing_columns"] + pulsar["n_dm_columns"] + pulsar["n_physical_flat_columns"]
    )


@pytest.mark.parametrize(
    "case",
    [
        benchmark.BenchmarkCase("minimal", 2, (1,), 0),
        benchmark.BenchmarkCase("wide", 32, (16,), 32),
        benchmark.BenchmarkCase("uneven", 16, (1, 1, 2, 12), 3),
        benchmark.BenchmarkCase("original", 16, (4,), 3, "phic_omgc_omgs"),
        benchmark.BenchmarkCase("weak", 16, (4,), 0, process_noise_scale=1.0e-3),
        benchmark.BenchmarkCase("strong", 16, (4,), 3, process_noise_scale=1.0e3),
    ],
    ids=lambda case: case.name,
)
def test_native_jax_and_dense_agree(case, make_whitener):
    kf, design = benchmark.prepare_case(case)
    whiten = jax.jit(make_whitener(kf, design.shape[-1]))
    actual = whiten(kf.x0, kf.P0, kf.F, kf.Q, kf.B, kf.y, kf.H, kf.R, design)
    expected = innovation_whiten(kf, design)
    for a, e in zip(actual, expected, strict=True):
        np.testing.assert_allclose(a, e, rtol=benchmark.RTOL, atol=benchmark.ATOL)

    mask = np.arange(kf.max_obs_dim)[None, :] < kf.obs_dim_by_epoch[:, None]
    moments = materialize_state_space_observation_moments(kf)
    chol = np.linalg.cholesky(np.asarray(moments.covariance))
    dense = (
        np.linalg.solve(chol, kf.y[mask] - np.asarray(moments.mean)),
        np.linalg.solve(chol, design[mask]),
        2.0 * np.log(np.diag(chol)).sum(),
    )
    compact = (np.asarray(actual[0])[mask], np.asarray(actual[1])[mask], actual[2])
    for a, e in zip(compact, dense, strict=True):
        np.testing.assert_allclose(a, e, rtol=benchmark.RTOL, atol=benchmark.ATOL)
    np.testing.assert_array_equal(np.asarray(actual[0])[~mask], 0.0)
    np.testing.assert_array_equal(np.asarray(actual[1])[~mask], 0.0)


def test_compiled_target_responds_to_changed_dynamics(make_whitener):
    case = benchmark.BenchmarkCase("dynamic", 16, (4,), 3)
    kf, design = benchmark.prepare_case(case)
    whiten = jax.jit(make_whitener(kf, design.shape[-1]))
    outputs = []
    for scale in (1.0, 100.0):
        current, design = benchmark.prepare_case(replace(case, process_noise_scale=scale))
        result = whiten(
            current.x0, current.P0, current.F, current.Q, current.B,
            current.y, current.H, current.R, design,
        )
        expected = innovation_whiten(current, design)
        for a, e in zip(result, expected, strict=True):
            np.testing.assert_allclose(a, e, rtol=benchmark.RTOL, atol=benchmark.ATOL)
        outputs.append(result)
    assert not np.allclose(outputs[0][0], outputs[1][0])
    assert not np.isclose(outputs[0][2], outputs[1][2])


def test_coordinate_pair_has_the_same_observables():
    case = benchmark.BenchmarkCase("coordinates", 16, (1, 1, 2, 12), 3)
    kf, design = benchmark.prepare_case(case)
    original, _ = benchmark.prepare_case(replace(case, state_coordinates="phic_omgc_omgs"))
    for a, b in zip(
        innovation_whiten(kf, design), innovation_whiten(original, design), strict=True,
    ):
        np.testing.assert_allclose(a, b, rtol=benchmark.RTOL, atol=benchmark.ATOL)
