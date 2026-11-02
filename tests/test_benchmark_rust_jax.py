"""Numerical contracts for the comparison; no machine-dependent speed assertions."""

from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import sys

import jax
import numpy as np
import pytest

from psrspin.reference import materialize_state_space_observation_moments

SCRIPT = Path(__file__).parents[1] / "scripts" / "benchmark_rust_jax.py"
SPEC = importlib.util.spec_from_file_location("benchmark_rust_jax", SCRIPT)
benchmark = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = benchmark
SPEC.loader.exec_module(benchmark)


@pytest.mark.parametrize("pulsar", benchmark.PULSAR_DIMENSIONS["pulsars"], ids=lambda p: p["name"])
def test_pulsar_fixture_preserves_every_real_block_in_order(pulsar):
    case = next(c for c in benchmark.CASES if c.name == pulsar["case_name"])
    # Check the packed workload, including order; matching N/max alone is insufficient.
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
def test_rust_jax_and_dense_agree(case):
    native = pytest.importorskip("psrspin_core")
    kf, design = benchmark.prepare_case(case)
    jax_output = benchmark.innovation_whiten(kf, design)
    rust_output = native.run_whitening(*benchmark.rust_arguments(kf, design))
    benchmark.check_agreement(kf, design, jax_output, rust_output)
    args = benchmark.rust_arguments(kf, design)
    prepared = native.PreparedWhitening(*args)
    benchmark.check_agreement(
        kf, design, jax_output,
        prepared.run_whitening(*benchmark.covariance_arguments(args)),
    )
    benchmark.check_agreement(kf, design, jax_output, prepared.run_whitening_scaled(1.0, 1.0))
    physical = native.PreparedTwoComponentWhitening(
        np.diff(benchmark.epoch_times(case)), benchmark.rust_epochs(kf, design),
        state_coordinates=case.state_coordinates, **benchmark.FIXED_PARAMETERS,
    )
    benchmark.check_agreement(kf, design, jax_output, physical.run_whitening(
        benchmark.REFERENCE_TAU, 0.25, 1e-24 * case.process_noise_scale, 0.4, 1.0,
    ))

    mask = np.arange(kf.max_obs_dim)[None, :] < kf.obs_dim_by_epoch[:, None]
    moments = materialize_state_space_observation_moments(kf)
    chol = np.linalg.cholesky(np.asarray(moments.covariance))
    dense_output = (
        np.linalg.solve(chol, kf.y[mask] - np.asarray(moments.mean)),
        np.linalg.solve(chol, design[mask]),
        2.0 * np.log(np.diag(chol)).sum(),
    )
    benchmark.check_agreement(kf, design, jax_output, dense_output)
    # Padding must contribute neither a residual nor a design response.
    np.testing.assert_array_equal(np.asarray(jax_output[0])[~mask], 0.0)
    np.testing.assert_array_equal(np.asarray(jax_output[1])[~mask], 0.0)


def test_compiled_target_responds_to_changed_dynamics():
    native = pytest.importorskip("psrspin_core")
    case = benchmark.BenchmarkCase("dynamic", 16, (4,), 3)
    kf, design = benchmark.prepare_case(case)
    target = benchmark.jax_target(kf.obs_dim_by_epoch)
    outputs = []
    for scale in (1.0, 100.0):
        current, design = benchmark.prepare_case(replace(case, process_noise_scale=scale))
        leaves = {
            name: getattr(current, name)
            for name in ("y", "H", "R", "F", "B", "Q", "x0", "P0")
        }
        result = jax.block_until_ready(target(**leaves, design=design))
        reference = native.run_whitening(*benchmark.rust_arguments(current, design))
        benchmark.check_agreement(current, design, result, reference)
        outputs.append(result)
    assert not np.allclose(outputs[0][0], outputs[1][0])
    assert not np.isclose(outputs[0][2], outputs[1][2])


def test_coordinate_pair_has_the_same_observables():
    case = benchmark.BenchmarkCase("coordinates", 16, (1, 1, 2, 12), 3)
    kf, design = benchmark.prepare_case(case)
    original, _ = benchmark.prepare_case(
        replace(case, state_coordinates="phic_omgc_omgs")
    )
    for a, b in zip(
        benchmark.innovation_whiten(kf, design),
        benchmark.innovation_whiten(original, design),
        strict=True,
    ):
        np.testing.assert_allclose(a, b, rtol=benchmark.RTOL, atol=benchmark.ATOL)


@pytest.mark.parametrize("independent_inputs", [False, True])
def test_profile_matches_production_binding(independent_inputs):
    native = pytest.importorskip("psrspin_core")
    kf, design = benchmark.prepare_case(
        benchmark.BenchmarkCase("profile", 16, (1, 1, 2, 12), 3)
    )
    args = benchmark.rust_arguments(kf, design)
    if independent_inputs:
        args = benchmark.copy_rust_arguments(args)
    expected = native.run_whitening(*args)
    actual, timings = native._profile_whitening(*args)
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(a, b)
    assert set(timings) == {
        "extract", "copy_to_rust", "core", "output_to_numpy", "drop_inputs"
    }
    assert all(np.isfinite(value) and value >= 0.0 for value in timings.values())
    # Factoring conversion out of the production wrapper must preserve its errors.
    for call in (native.run_whitening, native._profile_whitening):
        with pytest.raises(ValueError, match="length 3"):
            call(np.zeros(2), *args[1:])


def test_binding_copies_shared_strided_buffers_by_logical_index():
    native = pytest.importorskip("psrspin_core")
    kf, design = benchmark.prepare_case(
        benchmark.BenchmarkCase("strided", 16, (1, 1, 2, 12), 3)
    )
    expected = native.run_whitening(*benchmark.rust_arguments(kf, design))
    names = ("y", "H", "R", "F", "B", "Q", "x0", "P0")
    arrays = [getattr(kf, name) for name in names] + [design]
    # Every argument shares one parent allocation and skips alternate elements.
    storage = np.empty(2 * sum(array.size for array in arrays))
    views, start = [], 0
    for array in arrays:
        stop = start + 2 * array.size
        view = storage[start:stop:2].reshape(array.shape)
        view[...] = array
        views.append(view)
        start = stop
    strided_kf = replace(kf, **dict(zip(names, views[:-1], strict=True)))
    args = benchmark.rust_arguments(strided_kf, views[-1])
    actual = native.run_whitening(*args)
    profiled, _ = native._profile_whitening(*args)
    prepared = native.PreparedWhitening(*args)
    covariance_args = benchmark.covariance_arguments(args)
    prepared_output = prepared.run_whitening(*covariance_args)
    prepared_profile, _ = prepared._profile_whitening(*covariance_args)
    scaled_output = prepared.run_whitening_scaled(1.0, 1.0)
    for result in (actual, profiled, prepared_output, prepared_profile, scaled_output):
        for a, b in zip(result, expected, strict=True):
            np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("invalid", [
    "transition_dtype", "transition_shape", "epoch_dtype", "epoch_shape",
    "design_width", "tuple_length",
])
def test_late_invalid_item_raises_and_allows_a_subsequent_valid_call(invalid):
    native = pytest.importorskip("psrspin_core")
    kf, design = benchmark.prepare_case(
        benchmark.BenchmarkCase("validation", 16, (1, 1, 2, 12), 3)
    )
    original = benchmark.rust_arguments(kf, design)
    expected = native.run_whitening(*original)
    x0, p0, transitions, epochs = original
    transitions, epochs = list(transitions), list(epochs)
    error = ValueError
    if invalid == "transition_dtype":
        f, q, b = transitions[-1]
        transitions[-1] = (f.astype(np.float32), q, b)
        error = TypeError
    elif invalid == "transition_shape":
        f, q, b = transitions[-1]
        transitions[-1] = (f[:2], q, b)
    elif invalid == "epoch_dtype":
        y, h, r, d = epochs[-1]
        epochs[-1] = (y.astype(np.float32), h, r, d)
        error = TypeError
    elif invalid == "epoch_shape":
        y, h, r, d = epochs[-1]
        epochs[-1] = (y, h, r[:, :-1], d)
    elif invalid == "design_width":
        y, h, r, d = epochs[-1]
        epochs[-1] = (y, h, r, d[:, :-1])
    else:
        epochs[-1] = epochs[-1][:-1]
    for call in (native.run_whitening, native._profile_whitening, native.PreparedWhitening):
        with pytest.raises(error):
            call(x0, p0, transitions, epochs)
    for a, b in zip(native.run_whitening(*original), expected, strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("coordinates", ["phic_omgc_omgs", "phic_omgc_xsdlag"])
def test_parameter_evaluation_matches_rebuilt_physical_model(coordinates):
    native = pytest.importorskip("psrspin_core")
    case = benchmark.BenchmarkCase("parameters", 16, (1, 1, 2, 12), 3, coordinates)
    kf, design = benchmark.prepare_case(case)
    cached = benchmark.copy_rust_arguments(benchmark.rust_arguments(kf, design))
    original_output = native.run_whitening(*cached)
    scales = np.array([1.7, 0.8])
    args = benchmark.scaled_rust_arguments(cached, scales)
    # Rebuild Q/P0 through the physical model independently of the scaling helper.
    rebuilt, _ = benchmark.prepare_case(replace(case, process_noise_scale=scales[0]))
    mask = np.arange(kf.max_obs_dim)[None, :] < kf.obs_dim_by_epoch[:, None]
    R = np.where(mask[:, :, None] & mask[:, None, :], rebuilt.R * scales[1], rebuilt.R)
    rebuilt = replace(rebuilt, R=R)
    expected = benchmark.innovation_whiten(rebuilt, design)
    benchmark.check_agreement(kf, design, expected, native.run_whitening(*args))
    prepared = native.PreparedWhitening(*cached)
    benchmark.check_agreement(kf, design, expected, prepared.run_whitening(
        *benchmark.scaled_covariances(benchmark.covariance_arguments(cached), scales)
    ))
    benchmark.check_agreement(kf, design, expected, prepared.run_whitening_scaled(*scales))
    leaves = {
        name: getattr(kf, name)
        for name in ("y", "H", "R", "F", "B", "Q", "x0", "P0")
    }
    evaluated = benchmark.sampling_target(kf.obs_dim_by_epoch, kf.max_obs_dim)(
        scales, **leaves, design=design
    )
    for a, b in zip(expected, evaluated, strict=True):
        np.testing.assert_allclose(a, b, rtol=benchmark.RTOL, atol=benchmark.ATOL)
    for a, b in zip(original_output, native.run_whitening(*cached), strict=True):
        np.testing.assert_array_equal(a, b)
    assert args[0] is cached[0]
    assert args[2][0][0] is cached[2][0][0]  # Fixed F is reused.
    assert args[2][0][1].base is None  # Changed Q has an independent allocation.
    assert args[3][0][2].base is None  # Changed R has an independent allocation.


def test_prepared_owns_fixed_inputs_and_resets_filter_for_each_evaluation():
    native = pytest.importorskip("psrspin_core")
    kf, design = benchmark.prepare_case(
        benchmark.BenchmarkCase("prepared", 16, (1, 1, 2, 12), 3)
    )
    original = benchmark.rust_arguments(kf, design)
    source = benchmark.copy_rust_arguments(original)
    prepared = native.PreparedWhitening(*source)
    # Caller mutation cannot change any Rust-owned fixed data.
    for group in (source[:2], *source[2], *source[3]):
        for array in group:
            array.fill(np.nan)
    changed = benchmark.copy_rust_arguments(original)
    changed[1][...] *= 2.0
    for i, (_, q, _) in enumerate(changed[2]):
        q[...] *= 1.5 + i
    for i, (_, _, r, _) in enumerate(changed[3]):
        r[...] += np.diag(np.arange(1, len(r) + 1)) * (i + 1) * 1e-7
    # Nonuniform matrix changes exercise every buffer; A/B/A catches stale state.
    retained = prepared.run_whitening(*benchmark.covariance_arguments(original))
    for arguments in (original, changed, original):
        expected = native.run_whitening(*arguments)
        for call in (prepared.run_whitening, prepared._profile_whitening):
            actual = call(*benchmark.covariance_arguments(arguments))
            if call == prepared._profile_whitening:
                actual, phases = actual
                assert set(phases) == {"extract", "copy_to_rust", "core", "output_to_numpy"}
                assert all(np.isfinite(v) and v >= 0.0 for v in phases.values())
            for a, b in zip(actual, expected, strict=True):
                np.testing.assert_array_equal(a, b)
        # Explicit covariance updates must not redefine the constructor templates.
        for a, b in zip(prepared.run_whitening_scaled(1.0, 1.0), retained, strict=True):
            np.testing.assert_array_equal(a, b)
    # Repeat and revisit points to catch compounded scaling, including zero Q/P0.
    for scales in ((1.0, 1.0), (1.7, 0.8), (1.7, 0.8), (0.0, 1.0), (1.0, 1.0)):
        expected = native.run_whitening(*benchmark.scaled_rust_arguments(original, scales))
        actual = prepared.run_whitening_scaled(*scales)
        profiled, phases = prepared._profile_whitening_scaled(*scales)
        assert set(phases) == {"extract", "construct_covariances", "core", "output_to_numpy"}
        assert all(np.isfinite(v) and v >= 0.0 for v in phases.values())
        for result in (actual, profiled):
            for a, b in zip(result, expected, strict=True):
                np.testing.assert_array_equal(a, b)
    for a, b in zip(retained, native.run_whitening(*original), strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("invalid", [
    "p0_shape", "q_count", "r_count", "q_dtype", "q_shape", "r_dtype", "r_shape", "not_pd",
])
def test_prepared_recovers_after_invalid_covariances(invalid):
    native = pytest.importorskip("psrspin_core")
    kf, design = benchmark.prepare_case(
        benchmark.BenchmarkCase("prepared_errors", 16, (1, 1, 2, 12), 3)
    )
    args = benchmark.rust_arguments(kf, design)
    prepared = native.PreparedWhitening(*args)
    covariances = benchmark.covariance_arguments(args)
    expected = native.run_whitening(*args)
    p0, q, r = benchmark.scaled_covariances(covariances, np.array([2.0, 3.0]))
    error = ValueError
    if invalid == "p0_shape":
        p0 = p0[:2]
    elif invalid == "q_count":
        q = q[:-1]
    elif invalid == "r_count":
        r = r[:-1]
    elif invalid == "q_dtype":
        q[-1] = q[-1].astype(np.float32)
        error = TypeError
    elif invalid == "q_shape":
        q[-1] = q[-1][:2]
    elif invalid == "r_dtype":
        r[-1] = r[-1].astype(np.float32)
        error = TypeError
    elif invalid == "r_shape":
        r[-1] = r[-1][:, :-1]
    else:
        r[-1] = -np.eye(len(r[-1]))
    for call in (prepared.run_whitening, prepared._profile_whitening):
        with pytest.raises(error):
            call(p0, q, r)
        actual = prepared.run_whitening(*covariances)
        for a, b in zip(actual, expected, strict=True):
            np.testing.assert_array_equal(a, b)
        for a, b in zip(prepared.run_whitening_scaled(1.0, 1.0), expected, strict=True):
            np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("scales", [(-1.0, 1.0), (1.0, -1.0), (np.nan, 1.0), (1.0, np.inf)])
def test_native_noise_rejects_invalid_multipliers(scales):
    native = pytest.importorskip("psrspin_core")
    kf, design = benchmark.prepare_case(benchmark.BenchmarkCase("invalid_noise", 2, (1,), 0))
    args = benchmark.rust_arguments(kf, design)
    prepared = native.PreparedWhitening(*args)
    for call in (prepared.run_whitening_scaled, prepared._profile_whitening_scaled):
        with pytest.raises(ValueError, match="finite and nonnegative"):
            call(*scales)
    for a, b in zip(prepared.run_whitening_scaled(1.0, 1.0), native.run_whitening(*args), strict=True):
        np.testing.assert_array_equal(a, b)


def test_native_noise_recovers_after_singular_innovation():
    native = pytest.importorskip("psrspin_core")
    kf, design = benchmark.prepare_case(benchmark.BenchmarkCase("singular_noise", 2, (1,), 0))
    args = benchmark.rust_arguments(kf, design)
    prepared = native.PreparedWhitening(*args)
    with pytest.raises(ValueError, match="not positive definite"):
        prepared.run_whitening_scaled(0.0, 0.0)
    for a, b in zip(prepared.run_whitening_scaled(1.0, 1.0), native.run_whitening(*args), strict=True):
        np.testing.assert_array_equal(a, b)


def test_prepared_constructor_validates_sequence_layout():
    native = pytest.importorskip("psrspin_core")
    kf, design = benchmark.prepare_case(benchmark.BenchmarkCase("layout", 2, (1,), 0))
    x0, p0, transitions, epochs = benchmark.rust_arguments(kf, design)
    with pytest.raises(ValueError, match="At least one epoch"):
        native.PreparedWhitening(x0, p0, [], [])
    with pytest.raises(ValueError, match="one less"):
        native.PreparedWhitening(x0, p0, [], epochs)
    # A single epoch and no transitions is valid in the Rust API.
    prepared = native.PreparedWhitening(x0, p0, [], epochs[:1])
    actual = prepared.run_whitening(p0, [], [epochs[0][2]])
    expected = native.run_whitening(x0, p0, [], epochs[:1])
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(a, b)
    for a, b in zip(prepared.run_whitening_scaled(1.0, 1.0), expected, strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("coordinates", ["phic_omgc_omgs", "phic_omgc_xsdlag"])
def test_native_dynamics_match_canonical_model_and_dense(coordinates):
    native = pytest.importorskip("psrspin_core")
    case = benchmark.BenchmarkCase("physical", 16, (1, 1, 2, 12), 3, coordinates)
    kf, design = benchmark.prepare_case(case)
    times = benchmark.epoch_times(case)
    dts = np.diff(times)
    fixed = dict(benchmark.FIXED_PARAMETERS, lag=2.3e-9)
    epochs = benchmark.copy_rust_arguments(benchmark.rust_arguments(kf, design))[3]
    storage = np.zeros(2 * len(dts))
    storage[::2] = dts
    prepared = native.PreparedTwoComponentWhitening(
        storage[::2], epochs, state_coordinates=coordinates, **fixed,
    )
    storage.fill(np.nan)
    for epoch in epochs:
        for array in epoch:
            array.fill(np.nan)
    model = benchmark.TwoComponentTimingModel(
        times, state_coordinates=coordinates, initial_delta_lag="stationary_marginalized",
        torque_noise_covariance=(
            ("Q_xitot", "p_xic"), benchmark.independent_torque_covariance,
        ),
    )
    target = benchmark.dynamics_target(kf.obs_dim_by_epoch, coordinates)
    base = np.array([benchmark.REFERENCE_TAU, 0.25, 1e-24, 0.4, 1.0])
    points = [base.copy()]
    # Vary each new parameter separately before changing all five together.
    for index, value in [(0, 0.65 * base[0]), (1, 0.8), (3, 0.7)]:
        point = base.copy()
        point[index] = value
        points.append(point)
    points.extend([
        np.array([0.65 * base[0], 0.8, 1.7e-24, 0.7, 0.8]),
        np.array([base[0] * 1e4, 0.25, 1e-24, 0.0, 1.0]),
        np.array([base[0] * 1e-3, 0.25, 1e-24, 1.0, 1.0]),
        base.copy(),
    ])
    mask = np.arange(kf.max_obs_dim)[None, :] < kf.obs_dim_by_epoch[:, None]
    results = []
    for point in points:
        tau, ratio, q_xitot, p_xic, measurement_scale = point
        F, Q, B, x0, P0 = map(np.asarray, model.prepare_dynamics({
            **fixed, "tau": tau, "ratio": ratio, "Q_xitot": q_xitot, "p_xic": p_xic,
        }))
        R = np.where(mask[:, :, None] & mask[:, None, :], kf.R * measurement_scale, kf.R)
        current = replace(kf, F=F, Q=Q, B=B, x0=x0, P0=P0, R=R)
        expected = benchmark.innovation_whiten(current, design)
        actual = prepared.run_whitening(*point)
        benchmark.check_agreement(current, design, expected, actual)
        compiled = jax.block_until_ready(target(
            point, dts, fixed, kf.y, kf.H, kf.R, design,
        ))
        benchmark.check_agreement(current, design, compiled, actual)
        profiled, phases = prepared._profile_whitening(*point)
        for a, b in zip(profiled, actual, strict=True):
            np.testing.assert_array_equal(a, b)
        assert set(phases) == {"construct_dynamics", "core", "output_to_numpy"}
        moments = materialize_state_space_observation_moments(current)
        chol = np.linalg.cholesky(np.asarray(moments.covariance))
        dense = (
            np.linalg.solve(chol, kf.y[mask] - np.asarray(moments.mean)),
            np.linalg.solve(chol, design[mask]),
            2 * np.log(np.diag(chol)).sum(),
        )
        benchmark.check_agreement(current, design, expected, dense)
        results.append(actual)
    for result in results[1:4]:
        assert not np.allclose(result[1], results[0][1], rtol=1e-10, atol=1e-10)
    for a, b in zip(results[0], results[-1], strict=True):
        np.testing.assert_array_equal(a, b)


def test_native_dynamics_reject_invalid_physical_parameters_and_recovers():
    native = pytest.importorskip("psrspin_core")
    case = benchmark.BenchmarkCase("domains", 2, (1,), 0)
    kf, design = benchmark.prepare_case(case)
    dts, epochs = np.diff(benchmark.epoch_times(case)), benchmark.rust_epochs(kf, design)
    keywords = dict(state_coordinates=case.state_coordinates, **benchmark.FIXED_PARAMETERS)
    for bad_dts in (np.array([0.0]), np.array([np.nan]), np.array([])):
        with pytest.raises(ValueError):
            native.PreparedTwoComponentWhitening(bad_dts, epochs, **keywords)
    with pytest.raises(ValueError, match="state_coordinates"):
        native.PreparedTwoComponentWhitening(dts, epochs, **dict(keywords, state_coordinates="unknown"))
    prepared = native.PreparedTwoComponentWhitening(dts, epochs, **keywords)
    base = np.array([benchmark.REFERENCE_TAU, 0.25, 1e-24, 0.4, 1.0])
    expected = prepared.run_whitening(*base)
    for index, bad in [(0, 0.0), (1, -1.0), (2, -1.0), (3, 1.1), (4, np.inf)]:
        point = base.copy()
        point[index] = bad
        with pytest.raises(ValueError):
            prepared.run_whitening(*point)
    with pytest.raises(ValueError, match="not positive definite"):
        prepared.run_whitening(base[0], base[1], 0.0, base[3], 0.0)
    for a, b in zip(prepared.run_whitening(*base), expected, strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("columns", [0, 3])
def test_reverse_gradient_wrapper_matches_forward_and_profiles(columns):
    native = pytest.importorskip("psrspin_core")
    case = benchmark.BenchmarkCase("reverse_wrapper", 16, (2, 4, 10), columns)
    kf, design = benchmark.prepare_case(case)
    base = native.PreparedTwoComponentWhitening(
        np.diff(benchmark.epoch_times(case)), benchmark.rust_epochs(kf, design),
        state_coordinates=case.state_coordinates, **benchmark.FIXED_PARAMETERS,
    )
    scales = [benchmark.REFERENCE_TAU, 0.7, 1e-24, 0.8, 1.3]
    weight = (2 * np.pi * 100 * 1e-6) ** 2 / max(columns, 1)
    reverse = native._PreparedReverseGradientBenchmark(base, scales, weight)
    forward = native._PreparedVectorGradientBenchmark(base, scales, weight)
    # Revisit A after B to exercise both persistent transition caches.
    for point in (
        [1.0, 0.25, 1.0, 0.4, 1.0],
        [0.65, 0.8, 1.7, 0.7, 0.8],
        [1.0, 0.25, 1.0, 0.4, 1.0],
    ):
        expected_value, expected_gradient = forward.value_and_grad(point, blas=False)
        value, gradient = reverse.value_and_grad(point)
        profiled, elapsed_ms = reverse.profile_value_and_grad(point)
        assert len(gradient) == 5
        np.testing.assert_allclose(value, expected_value, rtol=2e-7, atol=2e-9)
        np.testing.assert_allclose(gradient, expected_gradient, rtol=2e-7, atol=2e-9)
        np.testing.assert_array_equal(profiled[0], value)
        np.testing.assert_array_equal(profiled[1], gradient)
        assert np.isfinite(elapsed_ms) and elapsed_ms >= 0.0


def test_cli_records_timings_and_refuses_to_overwrite(tmp_path, monkeypatch):
    pytest.importorskip("psrspin_core")
    output = tmp_path / "benchmark.json"
    monkeypatch.setattr(sys, "argv", [
        str(SCRIPT), "--cases", "tiny", "--repeat", "3", "--warmups", "1",
        "--output", str(output),
    ])
    benchmark.main()
    saved = output.read_bytes()
    artifact = json.loads(saved)
    assert artifact["metadata"]["dtype"] == "float64"
    result, = artifact["results"]
    assert artifact["schema_version"] == 6
    assert set(result["timings"]) == {"jax", "rust_views", "rust_owned", "rust_prepared", "rust_native_noise"}
    for timing in result["timings"].values():
        assert len(timing["samples_ms"]) == 3
        assert 0.0 < timing["p10_ms"] <= timing["median_ms"] <= timing["p90_ms"]
    assert result["jax_compile_s"] >= 0.0
    for profile in result["binding_profiles"].values():
        assert len(profile["core"]["samples_ms"]) == 3
        np.testing.assert_allclose(
            np.array(profile["binding_total"]["samples_ms"])
            + np.array(profile["native_total"]["samples_ms"]),
            profile["profiled_total"]["samples_ms"],
        )
    native_profile = result["binding_profiles"]["rust_native_noise"]
    np.testing.assert_allclose(
        np.array(native_profile["core"]["samples_ms"])
        + np.array(native_profile["construct_covariances"]["samples_ms"]),
        native_profile["native_total"]["samples_ms"],
    )
    for sampling in (result["parameter_evaluations"], result["dynamics_evaluations"]):
        for errors in sampling["max_abs_error_by_point"].values():
            assert len(errors) == 2
        for name, timing in sampling["timings"].items():
            assert len(timing["samples_ms"]) == 3
            costs = sampling["lifecycle"][name]
            setup_ms = 1e3 * (sampling["common_setup_s"] + sampling["backend_preparation_s"][name])
            assert costs["evaluation_count"] == 3
            assert costs["one_time_preparation_ms"] == pytest.approx(setup_ms)
            first_ms = 1e3 * sampling["first_execution_s"][name]
            assert costs["preparation_plus_first_evaluation_ms"] == pytest.approx(setup_ms + first_ms)
            total_ms = setup_ms + first_ms + sum(timing["samples_ms"][1:])
            assert costs["preparation_plus_evaluation_sequence_ms"] == pytest.approx(total_ms)
            assert costs["amortized_ms_per_evaluation"] == pytest.approx(total_ms / 3)
    assert result["parameter_evaluations"]["backend_preparation_s"]["rust_native_noise"] >= result["prepared_constructor_s"]
    profile = result["dynamics_evaluations"]["rust_profile"]
    np.testing.assert_allclose(
        np.array(profile["binding_total"]["samples_ms"]) + profile["native_total"]["samples_ms"],
        profile["profiled_total"]["samples_ms"],
    )
    assert result["design_shape_realized"] == [16, 0]
    with pytest.raises(SystemExit):
        benchmark.main()
    assert output.read_bytes() == saved
