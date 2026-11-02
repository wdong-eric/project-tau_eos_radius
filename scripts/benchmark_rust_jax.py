"""Compare Rust's Python whitening API with synchronized, compiled JAX on CPU.

Run from the repository root; see benchmark/README.md for the release build.
Shared physical dynamics, backend preparation and compilation are recorded
separately from warm calls. Sampling-style totals also account for these costs.
Rust's per-call NumPy copies are included; JAX uses resident CPU device inputs.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np

from psrspin.statespace import PreparedKFInputs, innovation_whiten
from psrspin.statespace.models.models import TwoComponentTimingModel
from psrspin.statespace.models import two_component

ROOT = Path(__file__).resolve().parents[1]
RTOL = ATOL = 1.0e-10
REFERENCE_TAU = 86400.0
FIXED_PARAMETERS = {
    "delta_phic_0": 1.0e-4, "delta_omgc_0": 1.0e-9,
    "delta_omgc_dot": -1.0e-15, "lag": 0.0,
}


@dataclass(frozen=True)
class BenchmarkCase:
    name: str
    n_toas: int = 1024
    block_pattern: tuple[int, ...] = (4,)
    n_design_cols: int = 16
    state_coordinates: Literal[
        "phic_omgc_omgs", "phic_omgc_xsdlag"
    ] = "phic_omgc_xsdlag"
    process_noise_scale: float = 1.0

    def __post_init__(self):
        if not self.block_pattern or min(self.block_pattern) < 1:
            raise ValueError("block_pattern must contain positive block sizes")
        if self.n_toas <= 0 or self.n_toas % sum(self.block_pattern):
            raise ValueError("n_toas must be a positive multiple of the block pattern sum")
        if self.n_toas // sum(self.block_pattern) * len(self.block_pattern) < 2:
            raise ValueError("at least two measurement blocks are required")
        if self.n_design_cols < 0:
            raise ValueError("n_design_cols must be nonnegative")
        if not np.isfinite(self.process_noise_scale) or self.process_noise_scale <= 0:
            raise ValueError("process_noise_scale must be finite and positive")


BASELINE = BenchmarkCase("baseline")
DIMENSION_FIXTURE = ROOT / "benchmark" / "fixtures" / "pulsar_dimensions.json"
PULSAR_DIMENSIONS = json.loads(DIMENSION_FIXTURE.read_text())
CASES = (
    replace(BASELINE, name="tiny", n_toas=16, block_pattern=(1,), n_design_cols=0),
    replace(BASELINE, name="short", n_toas=128),
    BASELINE,
    replace(BASELINE, name="long", n_toas=8192),
    replace(BASELINE, name="scalar_blocks", block_pattern=(1,)),
    replace(BASELINE, name="wide_blocks", block_pattern=(16,)),
    replace(BASELINE, name="uneven_blocks", block_pattern=(1, 1, 2, 12)),
    replace(BASELINE, name="no_design", n_design_cols=0),
    replace(BASELINE, name="many_columns", n_design_cols=128),
    replace(BASELINE, name="original_coordinates", state_coordinates="phic_omgc_omgs"),
    replace(BASELINE, name="weak_process", process_noise_scale=1.0e-3),
    replace(BASELINE, name="strong_process", process_noise_scale=1.0e3),
    *(
        BenchmarkCase(
            row["case_name"], row["n_toas"], tuple(row["block_sizes"]), row["n_design_cols"],
        )
        for row in PULSAR_DIMENSIONS["pulsars"]
    ),
)


def epoch_times(case: BenchmarkCase) -> np.ndarray:
    """Fixed observing cadence; varying tau never changes the observed epochs."""
    n_blocks = case.n_toas // sum(case.block_pattern) * len(case.block_pattern)
    gaps = 1.0 + 0.4 * np.sin(np.arange(n_blocks - 1) * 0.73)
    times = np.concatenate(([0.0], np.cumsum(gaps)))
    times *= 10.0 * REFERENCE_TAU / times[-1]
    return times


def independent_torque_covariance(q_xitot, p_xic):
    """Preserve the benchmark's independent, total-inertia-normalized torques."""
    return jnp.diag(jnp.array(
        [q_xitot * p_xic, q_xitot * (1.0 - p_xic)], dtype=jnp.float64,
    ))


def prepare_case(case: BenchmarkCase) -> tuple[PreparedKFInputs, np.ndarray]:
    """Prepare phase observations in radians over ten tau with irregular cadence.

    R contains unequal white variances plus a common within-epoch component.
    Padded rows have zero response/data/design and independent unit variance,
    so they contribute neither information nor log determinant. Design columns
    are synthetic Fourier responses; no GP coefficient prior is applied here.
    """
    sizes = np.tile(case.block_pattern, case.n_toas // sum(case.block_pattern))
    n_blocks, width = sizes.size, int(sizes.max())
    times = epoch_times(case)
    model = TwoComponentTimingModel(
        times,
        initial_delta_lag="stationary_marginalized",
        state_coordinates=case.state_coordinates,
        torque_noise_covariance=(("Q_xitot", "p_xic"), independent_torque_covariance),
    )
    parameters = {
        "tau": REFERENCE_TAU, "ratio": 0.25,
        "Q_xitot": 1.0e-24 * case.process_noise_scale, "p_xic": 0.4,
        **FIXED_PARAMETERS,
    }
    F, Q, B, x0, P0 = map(np.asarray, model.prepare_dynamics(parameters))
    y = np.zeros((n_blocks, width))
    H = np.zeros((n_blocks, width, 3))
    R = np.tile(np.eye(width), (n_blocks, 1, 1))
    design = np.zeros((n_blocks, width, case.n_design_cols))
    sigma = 2.0 * np.pi * 100.0 * 1.0e-6  # 1 microsecond at 100 Hz, in radians.
    columns = np.arange(case.n_design_cols)
    for i, size in enumerate(sizes):
        phase = 2.0 * np.pi * times[i] / times[-1]
        row_scale = 1.0 + 0.05 * np.arange(size)
        y[i, :size] = sigma * (
            0.7 * np.sin(phase) + 0.2 * np.cos(2 * phase) * row_scale
        )
        H[i, :size, 0] = 1.0
        R[i, :size, :size] = sigma**2 * (np.diag(row_scale**2) + 0.2)
        basis = np.where(
            columns % 2 == 0,
            np.sin((columns // 2 + 1) * phase),
            np.cos((columns // 2 + 1) * phase),
        )
        design[i, :size] = row_scale[:, None] * basis
    return PreparedKFInputs(y, H, R, F, B, Q, x0, P0, sizes), design


def rust_arguments(kf: PreparedKFInputs, design: np.ndarray) -> tuple:
    """Pack realized rows once; the existing binding copies them each call."""
    transitions = list(zip(kf.F, kf.Q, kf.B, strict=True))
    return kf.x0, kf.P0, transitions, rust_epochs(kf, design)


def rust_epochs(kf: PreparedKFInputs, design: np.ndarray) -> list:
    """Views of realized observation blocks, shared by both prepared interfaces."""
    return [
        (kf.y[i, :m], kf.H[i, :m], kf.R[i, :m, :m], design[i, :m])
        for i, m in enumerate(kf.obs_dim_by_epoch)
    ]


def copy_rust_arguments(arguments: tuple) -> tuple:
    """Give every array its own allocation, outside repeated evaluations."""
    x0, p0, transitions, epochs = arguments
    return (
        x0.copy(), p0.copy(),
        [tuple(array.copy() for array in transition) for transition in transitions],
        [tuple(array.copy() for array in epoch) for epoch in epochs],
    )


def scaled_rust_arguments(arguments: tuple, scales: np.ndarray) -> tuple:
    """Allocate only noise-dependent inputs at one parameter point.

    At fixed tau/ratio/p_xic, Q and stationary P0 scale linearly with Q_xitot.
    The other parameter multiplies the complete realized measurement covariance.
    F, B, x0, y, H, and design remain cached independent arrays.
    """
    x0, p0, transitions, epochs = arguments
    process_scale, measurement_scale = scales
    return (
        x0, p0 * process_scale,
        [(f, q * process_scale, b) for f, q, b in transitions],
        [(y, h, r * measurement_scale, design) for y, h, r, design in epochs],
    )


def covariance_arguments(arguments: tuple) -> tuple:
    """Select the only changing inputs for the prepared covariance-only API."""
    _, p0, transitions, epochs = arguments
    return p0, [q for _, q, _ in transitions], [r for _, _, r, _ in epochs]


def scaled_covariances(arguments: tuple, scales: np.ndarray) -> tuple:
    """Include fresh NumPy P0/Q/R allocations in each prepared evaluation."""
    p0, q, r = arguments
    return p0 * scales[0], [a * scales[0] for a in q], [a * scales[1] for a in r]


def jax_target(obs_dim_by_epoch: np.ndarray):
    # Only row counts are static: passing every numerical leaf prevents the
    # compiler from folding the benchmark's fixed parameter point into constants.
    @jax.jit
    def whiten(y, H, R, F, B, Q, x0, P0, design):
        kf = PreparedKFInputs(y, H, R, F, B, Q, x0, P0, obs_dim_by_epoch)
        return innovation_whiten(kf, design)

    return whiten


def sampling_target(obs_dim_by_epoch: np.ndarray, width: int):
    whiten = jax_target(obs_dim_by_epoch)
    observed = np.arange(width)[None, :] < obs_dim_by_epoch[:, None]
    realized_covariance = observed[:, :, None] & observed[:, None, :]

    @jax.jit
    def evaluate(scales, y, H, R, F, B, Q, x0, P0, design):
        # Padding retains unit variance; it must not add a parameter-dependent logdet.
        R = jnp.where(realized_covariance, R * scales[1], R)
        return whiten(y, H, R, F, B, Q * scales[0], x0, P0 * scales[0], design)

    return evaluate


def dynamics_target(obs_dim_by_epoch: np.ndarray, state_coordinates: str):
    """Fuse canonical JAX physical builders and residual/design whitening."""
    whiten = jax_target(obs_dim_by_epoch)

    @jax.jit
    def evaluate(parameters, dts, fixed, y, H, R, design):
        tau, ratio, q_xitot, p_xic, measurement_scale = parameters
        noise = two_component.TwoComponentParamSet(
            tau, ratio, independent_torque_covariance(q_xitot, p_xic),
        )
        if state_coordinates == "phic_omgc_omgs":
            F, Q, B = two_component.make_KFmats_FQB_phic_omgc_omgs(
                dts, noise, fixed["delta_omgc_dot"], lag=fixed["lag"]
            )
            variance = two_component.stationary_lag_variance(noise)
            x0, P0 = two_component.make_initial_state_phic_omgc_omgs(
                fixed["delta_phic_0"], fixed["delta_omgc_0"], fixed["lag"], 0.0,
                lag_variance=variance,
            )
        elif state_coordinates == "phic_omgc_xsdlag":
            F, Q, B = two_component.make_KFmats_FQB_phic_omgc_xsdlag(
                dts, noise, fixed["delta_omgc_dot"]
            )
            variance = two_component.stationary_xsdlag_variance(noise)
            x0, P0 = two_component.make_initial_state_phic_omgc_xsdlag(
                fixed["delta_phic_0"], fixed["delta_omgc_0"], 0.0,
                x_s=noise.x_s, xsdlag_variance=variance,
            )
        else:
            raise ValueError(f"Unknown state_coordinates: {state_coordinates}")
        observed = np.arange(R.shape[1])[None, :] < obs_dim_by_epoch[:, None]
        scaled_R = jnp.where(observed[:, :, None] & observed[:, None, :], R * measurement_scale, R)
        return whiten(y, H, scaled_R, F, B, Q, x0, P0, design)

    return evaluate


def summarize_samples(samples: dict[str, list[float]]) -> dict:
    return {
        name: {
            "median_ms": float(np.median(values)),
            "p10_ms": float(np.percentile(values, 10)),
            "p90_ms": float(np.percentile(values, 90)),
            "samples_ms": values,
        }
        for name, values in samples.items()
    }


def run_parameter_evaluations(
    kf, design, leaves, owned_args, prepared, covariance_args, *,
    common_setup_s, preparation_s, repeat, warmups,
):
    """Time a two-parameter noise slice, including necessary input allocations."""
    import psrspin_core

    start = time.perf_counter()
    points = (np.array([1.0, 1.0]), np.array([1.7, 0.8]))
    point_setup_s = time.perf_counter() - start
    start = time.perf_counter()
    device_points = tuple(jax.device_put(point) for point in points)
    jax.block_until_ready(device_points)
    point_transfer_s = time.perf_counter() - start
    start = time.perf_counter()
    compiled = sampling_target(kf.obs_dim_by_epoch, kf.max_obs_dim).lower(
        device_points[0], **leaves
    ).compile()
    compile_s = time.perf_counter() - start
    calls = {
        "jax": lambda i: jax.block_until_ready(compiled(device_points[i], **leaves)),
        "rust_including_preparation": lambda i: psrspin_core.run_whitening(
            *scaled_rust_arguments(owned_args, points[i])
        ),
        "rust_prepared_including_preparation": lambda i: prepared.run_whitening(
            *scaled_covariances(covariance_args, points[i])
        ),
        "rust_native_noise": lambda i: prepared.run_whitening_scaled(*points[i]),
    }
    backend_preparation_s = {
        "jax": preparation_s["jax"] + point_setup_s + point_transfer_s + compile_s,
        "rust_including_preparation": preparation_s["rust_owned"] + point_setup_s,
        "rust_prepared_including_preparation": preparation_s["rust_prepared"] + point_setup_s,
        "rust_native_noise": preparation_s["rust_native_noise"] + point_setup_s,
    }
    measured = measure_parameter_calls(
        kf, design, calls, len(points), common_setup_s=common_setup_s,
        backend_preparation_s=backend_preparation_s, repeat=repeat, warmups=warmups,
    )
    timings = measured["timings"]
    return {
        "parameters": ["Q_xitot_multiplier", "measurement_covariance_multiplier"],
        "points": [point.tolist() for point in points],
        "jax_lower_and_compile_s": compile_s,
        **measured,
        "jax_over_rust": timings["jax"]["median_ms"] / timings["rust_including_preparation"]["median_ms"],
        "jax_over_rust_prepared": timings["jax"]["median_ms"] / timings["rust_prepared_including_preparation"]["median_ms"],
        "jax_over_rust_native_noise": timings["jax"]["median_ms"] / timings["rust_native_noise"]["median_ms"],
    }


def measure_parameter_calls(
    kf, design, calls, n_points, *, common_setup_s, backend_preparation_s, repeat, warmups,
):
    """Apply the same correctness, timing and startup accounting to both parameter slices."""
    first_s, outputs = {}, {}
    for name, call in calls.items():
        start = time.perf_counter()
        outputs[name] = call(0)
        first_s[name] = time.perf_counter() - start
    errors = {}
    for name in calls:
        if name != "jax":
            errors[name] = [check_agreement(kf, design, outputs["jax"], outputs[name])]
    del outputs
    for i in range(1, n_points):
        reference = calls["jax"](i)
        for name in errors:
            errors[name].append(check_agreement(kf, design, reference, calls[name](i)))
    del reference
    for i in range(warmups):
        for call in calls.values():
            call(i % n_points)
    samples = {name: [] for name in calls}
    names = list(calls)
    for i in range(repeat):
        offset = i % len(names)
        for name in names[offset:] + names[:offset]:
            start = time.perf_counter_ns()
            calls[name](i % n_points)
            samples[name].append((time.perf_counter_ns() - start) / 1.0e6)
    timings = summarize_samples(samples)
    # Charge the first call once, followed by repeat - 1 warmed evaluations.
    # Validation, warmups and the separate fixed-input benchmark are not charged.
    lifecycle = {}
    for name, values in samples.items():
        setup_ms = 1e3 * (common_setup_s + backend_preparation_s[name])
        total_ms = setup_ms + 1e3 * first_s[name] + sum(values[1:])
        lifecycle[name] = {
            "evaluation_count": repeat,
            "one_time_preparation_ms": setup_ms,
            "preparation_plus_first_evaluation_ms": setup_ms + 1e3 * first_s[name],
            "preparation_plus_evaluation_sequence_ms": total_ms,
            "amortized_ms_per_evaluation": total_ms / repeat,
        }
    return {
        "common_setup_s": common_setup_s,
        "backend_preparation_s": backend_preparation_s,
        "first_execution_s": first_s,
        "lifecycle": lifecycle,
        "max_abs_error_by_point": errors,
        "timings": timings,
    }


def profile_call(call) -> dict[str, float]:
    """Keep native model construction separate from Python binding overhead."""
    start = time.perf_counter_ns()
    output, phases = call()
    del output
    wall_ms = (time.perf_counter_ns() - start) / 1.0e6
    phases["wrapper_and_timers"] = wall_ms - sum(phases.values())
    phases["profiled_total"] = wall_ms
    phases["native_total"] = (
        phases["core"] + phases.get("construct_covariances", 0.0)
        + phases.get("construct_dynamics", 0.0)
    )
    phases["binding_total"] = wall_ms - phases["native_total"]
    return phases


def run_dynamics_evaluations(case, kf, design, *, common_setup_s, repeat, warmups):
    """Rebuild the complete physical dynamics at fixed observing times each call."""
    import psrspin_core

    start = time.perf_counter()
    dts = np.diff(epoch_times(case))
    q_reference = 1.0e-24 * case.process_noise_scale
    points = (
        np.array([REFERENCE_TAU, 0.25, q_reference, 0.4, 1.0]),
        np.array([0.65 * REFERENCE_TAU, 0.8, 1.7 * q_reference, 0.7, 0.8]),
    )
    common_setup_s += time.perf_counter() - start
    start = time.perf_counter()
    prepared = psrspin_core.PreparedTwoComponentWhitening(
        dts, rust_epochs(kf, design), state_coordinates=case.state_coordinates,
        **FIXED_PARAMETERS,
    )
    rust_setup_s = time.perf_counter() - start
    start = time.perf_counter()
    leaves = jax.device_put({
        "dts": dts, "fixed": FIXED_PARAMETERS,
        "y": kf.y, "H": kf.H, "R": kf.R, "design": design,
    })
    device_points = jax.device_put(points)
    jax.block_until_ready((leaves, device_points))
    jax_setup_s = time.perf_counter() - start
    start = time.perf_counter()
    compiled = dynamics_target(kf.obs_dim_by_epoch, case.state_coordinates).lower(
        device_points[0], **leaves
    ).compile()
    compile_s = time.perf_counter() - start
    calls = {
        "jax": lambda i: jax.block_until_ready(compiled(device_points[i], **leaves)),
        "rust_native_dynamics": lambda i: prepared.run_whitening(*points[i]),
    }
    measured = measure_parameter_calls(
        kf, design, calls, len(points), common_setup_s=common_setup_s,
        backend_preparation_s={"jax": jax_setup_s + compile_s, "rust_native_dynamics": rust_setup_s},
        repeat=repeat, warmups=warmups,
    )
    profile_samples = {}
    for i in range(repeat):
        phases = profile_call(lambda: prepared._profile_whitening(*points[i % len(points)]))
        for phase, elapsed in phases.items():
            profile_samples.setdefault(phase, []).append(elapsed)
    return {
        "parameters": ["tau_s", "ratio", "Q_xitot", "p_xic", "measurement_covariance_multiplier"],
        "points": [point.tolist() for point in points],
        "fixed_parameters": FIXED_PARAMETERS,
        "initial_delta_lag": "stationary_marginalized",
        "jax_lower_and_compile_s": compile_s,
        **measured,
        "rust_profile": summarize_samples(profile_samples),
        "jax_over_rust": measured["timings"]["jax"]["median_ms"] / measured["timings"]["rust_native_dynamics"]["median_ms"],
    }


def check_agreement(kf, design, jax_output, rust_output) -> dict[str, float]:
    mask = np.arange(kf.max_obs_dim)[None, :] < kf.obs_dim_by_epoch[:, None]
    z, G, logdet = jax_output
    reference = (np.asarray(z)[mask], np.asarray(G)[mask], np.asarray(logdet))
    expected_shapes = ((int(mask.sum()),), (int(mask.sum()), design.shape[-1]), ())
    errors = {}
    for name, actual, expected, shape in zip(
        ("z", "design", "logdet"), rust_output, reference, expected_shapes, strict=True
    ):
        actual = np.asarray(actual)
        assert actual.shape == expected.shape == shape
        assert np.all(np.isfinite(actual)) and np.all(np.isfinite(expected))
        np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=ATOL, err_msg=name)
        errors[name] = float(np.max(np.abs(actual - expected), initial=0.0))
    return errors


def run_case(case: BenchmarkCase, *, repeat: int = 31, warmups: int = 3) -> dict:
    import psrspin_core

    start = time.perf_counter()
    kf, design = prepare_case(case)
    common_setup_s = time.perf_counter() - start
    preparation_s = {}
    start = time.perf_counter()
    native_args = rust_arguments(kf, design)
    preparation_s["rust_views"] = time.perf_counter() - start
    # Shared-buffer NumPy views and independent arrays have different binding
    # costs. Prepare both once so this effect is visible beside the same kernel.
    start = time.perf_counter()
    owned_args = copy_rust_arguments(native_args)
    preparation_s["rust_owned"] = preparation_s["rust_views"] + time.perf_counter() - start
    start = time.perf_counter()
    prepared = psrspin_core.PreparedWhitening(*native_args)
    prepared_constructor_s = time.perf_counter() - start
    preparation_s["rust_native_noise"] = preparation_s["rust_views"] + prepared_constructor_s
    start = time.perf_counter()
    covariance_args = covariance_arguments(native_args)
    covariance_arguments_s = time.perf_counter() - start
    preparation_s["rust_prepared"] = preparation_s["rust_native_noise"] + covariance_arguments_s
    start = time.perf_counter()
    leaves = {
        name: jax.device_put(getattr(kf, name))
        for name in ("y", "H", "R", "F", "B", "Q", "x0", "P0")
    }
    leaves["design"] = jax.device_put(design)
    jax.block_until_ready(leaves)
    preparation_s["jax"] = time.perf_counter() - start
    start = time.perf_counter()
    lowered = jax_target(kf.obs_dim_by_epoch).lower(**leaves)
    lower_s = time.perf_counter() - start
    start = time.perf_counter()
    compiled = lowered.compile()
    compile_s = time.perf_counter() - start

    calls = {
        "jax": lambda: jax.block_until_ready(compiled(**leaves)),
        "rust_views": lambda: psrspin_core.run_whitening(*native_args),
        "rust_owned": lambda: psrspin_core.run_whitening(*owned_args),
        "rust_prepared": lambda: prepared.run_whitening(*covariance_args),
        "rust_native_noise": lambda: prepared.run_whitening_scaled(1.0, 1.0),
    }
    first_s, outputs = {}, {}
    for name, call in calls.items():
        start = time.perf_counter()
        outputs[name] = call()
        first_s[name] = time.perf_counter() - start
    errors = {
        name: check_agreement(kf, design, outputs["jax"], outputs[name])
        for name in ("rust_views", "rust_owned", "rust_prepared", "rust_native_noise")
    }
    del outputs
    for _ in range(warmups):
        for call in calls.values():
            call()

    samples = {name: [] for name in calls}
    names = list(calls)
    for i in range(repeat):
        # Rotate order to reduce systematic drift from temperature/load.
        offset = i % len(names)
        for name in names[offset:] + names[:offset]:
            start = time.perf_counter_ns()
            calls[name]()
            samples[name].append((time.perf_counter_ns() - start) / 1.0e6)
    timings = summarize_samples(samples)

    # Instrument separately so the headline API timings contain no phase timers.
    profile_calls = {
        "rust_views": lambda: psrspin_core._profile_whitening(*native_args),
        "rust_owned": lambda: psrspin_core._profile_whitening(*owned_args),
        "rust_prepared": lambda: prepared._profile_whitening(*covariance_args),
        "rust_native_noise": lambda: prepared._profile_whitening_scaled(1.0, 1.0),
    }
    profile_samples = {name: {} for name in profile_calls}
    for call in profile_calls.values():
        output, _ = call()
        check_agreement(kf, design, calls["jax"](), output)
    del output
    for i in range(repeat):
        names = list(profile_calls)
        offset = i % len(names)
        for name in names[offset:] + names[:offset]:
            phases = profile_call(profile_calls[name])
            for phase, elapsed in phases.items():
                profile_samples[name].setdefault(phase, []).append(elapsed)
    parameter_evaluations = run_parameter_evaluations(
        kf, design, leaves, owned_args, prepared, covariance_args,
        common_setup_s=common_setup_s, preparation_s=preparation_s,
        repeat=repeat, warmups=warmups,
    )
    dynamics_evaluations = run_dynamics_evaluations(
        case, kf, design, common_setup_s=common_setup_s, repeat=repeat, warmups=warmups,
    )
    return {
        "case": asdict(case),
        "design_shape_realized": [case.n_toas, case.n_design_cols],
        "design_shape_padded": list(design.shape),
        "design_basis": "synthetic sine/cosine columns, whitened on every call",
        "n_measurement_blocks": kf.n_epochs,
        "n_padded_rows": int(kf.y.size),
        "padding_fraction": 1.0 - case.n_toas / kf.y.size,
        "common_setup_s": common_setup_s,
        "preparation_s": preparation_s,
        "prepared_constructor_s": prepared_constructor_s,
        "prepared_constructor_and_covariance_arguments_s": prepared_constructor_s + covariance_arguments_s,
        "jax_lower_s": lower_s, "jax_compile_s": compile_s,
        "first_execution_s": first_s,
        "max_abs_error": errors,
        "timings": timings,
        "binding_profiles": {
            name: summarize_samples(samples) for name, samples in profile_samples.items()
        },
        "parameter_evaluations": parameter_evaluations,
        "dynamics_evaluations": dynamics_evaluations,
        "all_view_arrays_c_contiguous": all(
            array.flags.c_contiguous
            for group in (native_args[:2], *native_args[2], *native_args[3])
            for array in group
        ),
        "jax_over_rust_views": timings["jax"]["median_ms"] / timings["rust_views"]["median_ms"],
        "jax_over_rust_owned": timings["jax"]["median_ms"] / timings["rust_owned"]["median_ms"],
        "jax_over_rust_prepared": timings["jax"]["median_ms"] / timings["rust_prepared"]["median_ms"],
        "jax_over_rust_native_noise": timings["jax"]["median_ms"] / timings["rust_native_noise"]["median_ms"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=[case.name for case in CASES])
    parser.add_argument("--repeat", type=int, default=31)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeat < 1 or args.warmups < 1:
        parser.error("repeat and warmups must be positive")
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    try:
        import psrspin_core.psrspin_core as native
    except ImportError as error:
        parser.error(f"build the Rust extension first (benchmark/README.md): {error}")
    device = jax.devices("cpu")[0]
    if not jax.config.x64_enabled:
        raise RuntimeError("float64 is required for this comparison")
    cases = [case for case in CASES if args.cases is None or case.name in args.cases]
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(), "processor": platform.processor(),
        "python": sys.version, "jax": jax.__version__, "jaxlib": version("jaxlib"),
        "numpy": np.__version__,
        "rustc": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        "device": str(device), "device_kind": device.device_kind, "dtype": "float64",
        "rust_extension": native.__file__,
        "rust_extension_sha256": hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "dimension_fixture_sha256": hashlib.sha256(DIMENSION_FIXTURE.read_bytes()).hexdigest(),
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "git_status": subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True),
    }
    artifact = {
        "artifact_type": "psrspin.rust_jax_whitening_benchmark", "schema_version": 6,
        "scope": (
            "CPU whitening from supplied dynamics. Rust views share NumPy backing "
            "buffers; Rust owned inputs are independent contiguous arrays copied "
            "once during setup. Both Rust routes include binding copies on every "
            "call. Prepared Rust owns fixed inputs and updates P0/Q/R in reusable "
            "buffers on every call. JAX uses resident inputs and padded outputs. "
            "Fixed-input timings exclude model construction. All workloads exclude "
            "GP marginalization, gradients, and the sampler itself. "
            "Separate parameter_evaluations vary process and measurement noise "
            "and include Q/P0/R preparation inside each call's wall timer. "
            "The ordinary and prepared matrix-input routes include fresh NumPy "
            "allocations, argument construction, copying and disposal. "
            "JAX performs identical scaling inside the compiled evaluation. "
            "rust_native_noise passes only two variance multipliers, constructs "
            "P0/Q/R from immutable native templates into reusable buffers, then "
            "runs the same filter. Scalar extraction and NumPy outputs are included. "
            "dynamics_evaluations additionally vary tau/ratio/p_xic at fixed cadence, "
            "rebuilding F/Q/B/x0/P0 and scaling R inside each timed Rust or JAX call. "
            "All routes whiten both the residual and every design column."
        ),
        "preparation_scope": (
            "common_setup_s includes synthetic observations/design and physical dynamics. "
            "preparation_s measures backend data setup from that common fixture: views; "
            "views plus independent copies; views plus native prepared construction and "
            "covariance argument selection; or JAX device_put plus synchronization. "
            "rust_native_noise needs only views plus native construction, including "
            "all original-covariance template copies and work-buffer allocations. "
            "Parameter backend_preparation_s additionally includes parameter-point setup "
            "and, for JAX, point transfers and sampling-target lowering/compilation. "
            "lifecycle accounts for common setup + backend preparation + the measured "
            "first evaluation, followed by repeat-1 warmed evaluations (samples_ms[1:]). "
            "Validation/warmups/other benchmark routes are excluded. "
            "It is cost accounting from these phases, not a separate cold-process run. "
            "Imports, Rust build and final prepared-object destruction are excluded."
        ),
        "dynamics_preparation_scope": (
            "Shared fixture setup plus explicit dt/parameter-point setup is charged once. "
            "Rust backend setup includes realized epoch views, copying observations and "
            "cadence, R templates, and transition buffers; no baseline dynamics are passed. "
            "JAX backend setup includes fixed input/point transfers, synchronization and "
            "full dynamics-plus-whitening lowering/compilation. Warm calls include all "
            "parameter-dependent dynamics, stationary initial covariance, R scaling, "
            "residual/design whitening and outputs. The separate two-noise and fixed-input "
            "benchmarks are not charged again. Common fixture setup includes baseline "
            "JAX dynamics used by other routes; this is shared accounting, not minimal cold startup."
        ),
        "pulsar_dimensions_scope": (
            "j0437_dimensions and j0740_dimensions preserve observation counts, ordered "
            "measurement-block sizes, and combined design column counts from the local "
            "prepared datasets/configurations documented in benchmark/fixtures/pulsar_dimensions.json. "
            "Their cadence, residuals, covariances, and sine/cosine design values remain "
            "synthetic. These are dimension-matched workload tests, not real-data inference. "
            "Reading the dimension fixture occurs during module import, outside timed setup."
        ),
        "profile_scope": {
            "extract": "Initial-state borrows and Python container references; no epoch/transition array borrows",
            "copy_to_rust": "Per-item array extraction, borrow, validation, nalgebra allocation/copy, and release",
            "core": "KalmanFilter.run_whitening, including native output allocation",
            "output_to_numpy": "NumPy output conversion and native output disposal",
            "drop_inputs": "Disposal of owned native transition/epoch inputs",
            "wrapper_and_timers": "Remaining Python/PyO3 call, reporting, and timer overhead",
            "construct_covariances": "Noise multiplier validation and native template scaling into P0/Q/R buffers",
            "construct_dynamics": "Physical-parameter validation, F/Q/B and stationary x0/P0 rebuilding, plus R scaling",
            "native_total": "Filtering core plus native covariance or dynamics construction, when present",
            "binding_total": "Profiled wall time minus native_total; excludes native model arithmetic",
            "prepared": "Same phase names; copy_to_rust updates only P0/Q/R; no drop_inputs phase because storage persists",
            "native_noise": "Two scalar extractions, construct_covariances, core and output conversion; no array input copies",
        },
        "metadata": metadata, "repeat": args.repeat, "warmups": args.warmups,
        "rtol": RTOL, "atol": ATOL, "results": [],
    }
    print(
        "case                     N  blocks    K   pad%  "
        "Rust views ms  Rust owned ms  Prepared ms    JAX ms  Rust eval ms  Prep eval ms  Native eval ms  JAX eval ms  Dynamics Rust ms  Dynamics JAX ms",
        flush=True
    )
    # Keep on-disk compilation cache hits out of the reported compile cost.
    jax.config.update("jax_enable_compilation_cache", False)
    with jax.default_device(device):
        for case in cases:
            result = run_case(case, repeat=args.repeat, warmups=args.warmups)
            artifact["results"].append(result)
            print(
                f"{case.name:22s} {case.n_toas:5d} {result['n_measurement_blocks']:7d} "
                f"{case.n_design_cols:4d} {100 * result['padding_fraction']:6.1f} "
                f"{result['timings']['rust_views']['median_ms']:13.3f} "
                f"{result['timings']['rust_owned']['median_ms']:13.3f} "
                f"{result['timings']['rust_prepared']['median_ms']:12.3f} "
                f"{result['timings']['jax']['median_ms']:9.3f} "
                f"{result['parameter_evaluations']['timings']['rust_including_preparation']['median_ms']:13.3f} "
                f"{result['parameter_evaluations']['timings']['rust_prepared_including_preparation']['median_ms']:13.3f} "
                f"{result['parameter_evaluations']['timings']['rust_native_noise']['median_ms']:15.3f} "
                f"{result['parameter_evaluations']['timings']['jax']['median_ms']:12.3f} "
                f"{result['dynamics_evaluations']['timings']['rust_native_dynamics']['median_ms']:17.3f} "
                f"{result['dynamics_evaluations']['timings']['jax']['median_ms']:16.3f}",
                flush=True,
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(artifact, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Saved {args.output}; JAX/Rust ratios > 1 mean that Rust route was faster.")


if __name__ == "__main__":
    main()
