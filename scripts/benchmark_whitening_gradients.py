"""Compare prepared whitening value-and-gradient calls, including setup costs.

Uses the existing 14 fixtures and five physical parameters. The all-output
objective adds normalized design energy to a mean Gaussian log likelihood;
it is a differentiation diagnostic, not a marginalized PTA likelihood.
"""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib
import json
import os
from pathlib import Path
import platform
import subprocess
import time

import jax
import jax.numpy as jnp
import numpy as np
import psrspin_core

import benchmark_rust_jax as benchmark


POINTS = np.array([[1.0, 0.25, 1.0, 0.4, 1.0], [0.65, 0.8, 1.7, 0.7, 0.8]])
GRAD_RTOL, GRAD_ATOL = 2e-7, 2e-9


def jax_objective(case, scales, design_weight):
    dynamics = benchmark.dynamics_target(
        np.tile(case.block_pattern, case.n_toas // sum(case.block_pattern)),
        case.state_coordinates,
    )

    def objective(point, **leaves):
        z, design, logdet = dynamics(point * scales, **leaves)
        return -0.5 / case.n_toas * (
            jnp.sum(z * z) + logdet + case.n_toas * np.log(2 * np.pi)
            + design_weight * jnp.sum(design * design)
        )

    return objective


def run_workload(case, kf, design, common_setup_s, workload, repeat, warmups):
    # Zero columns on both sides let the residual-only control skip design work.
    if workload == "residual_only":
        design = design[..., :0]
    columns = design.shape[-1]
    weight = (2 * np.pi * 100 * 1e-6) ** 2 / max(columns, 1)
    start = time.perf_counter()
    dts = np.diff(benchmark.epoch_times(case))
    scales = np.array([benchmark.REFERENCE_TAU, 1.0, 1e-24 * case.process_noise_scale, 1.0, 1.0])
    points = [point.tolist() for point in POINTS]
    common_setup_s += time.perf_counter() - start

    start = time.perf_counter()
    base = psrspin_core.PreparedTwoComponentWhitening(
        dts, benchmark.rust_epochs(kf, design), state_coordinates=case.state_coordinates,
        **benchmark.FIXED_PARAMETERS,
    )
    base_setup_s = time.perf_counter() - start
    cache_setup_s = {}
    start = time.perf_counter()
    native = psrspin_core._PreparedGradientBenchmark(base, scales.tolist(), weight)
    cache_setup_s["scalar"] = time.perf_counter() - start
    start = time.perf_counter()
    vector_native = psrspin_core._PreparedVectorGradientBenchmark(base, scales.tolist(), weight)
    cache_setup_s["vector"] = time.perf_counter() - start
    start = time.perf_counter()
    reverse_native = psrspin_core._PreparedReverseGradientBenchmark(base, scales.tolist(), weight)
    cache_setup_s["reverse"] = time.perf_counter() - start
    start = time.perf_counter()
    leaves = jax.device_put({
        "dts": dts, "fixed": benchmark.FIXED_PARAMETERS,
        "y": kf.y, "H": kf.H, "R": kf.R, "design": design,
    })
    device_points = jax.device_put(POINTS)
    jax.block_until_ready((leaves, device_points))
    jax_setup_s = time.perf_counter() - start
    objective = jax_objective(case, scales, weight)

    def with_aux(point, **leaves):
        value = objective(point, **leaves)
        return value, value

    forward = jax.jacfwd(with_aux, has_aux=True)

    def value_forward(point, **leaves):
        gradient, value = forward(point, **leaves)
        return value, gradient

    targets = {
        "jax_value": objective,
        "jax_reverse_5": jax.value_and_grad(objective),
        "jax_forward_5": value_forward,
    }
    compile_s, compiled = {}, {}
    for name, target in targets.items():
        start = time.perf_counter()
        compiled[name] = jax.jit(target).lower(device_points[0], **leaves).compile()
        compile_s[name] = time.perf_counter() - start
    calls = {
        "rust_value": lambda i: native.value(points[i]),
        "rust_dual_blas_1": lambda i: native.value_and_grad(points[i], directions=1),
        "rust_dual_blas_5": lambda i: native.value_and_grad(points[i]),
        "rust_dual_nalgebra_5": lambda i: native.value_and_grad(points[i], blas=False),
        "rust_vector_blas_5": lambda i: vector_native.value_and_grad(points[i]),
        "rust_vector_nalgebra_5": lambda i: vector_native.value_and_grad(points[i], blas=False),
        "rust_reverse_5": lambda i: reverse_native.value_and_grad(points[i]),
        **{name: (lambda i, fn=fn: jax.block_until_ready(fn(device_points[i], **leaves)))
           for name, fn in compiled.items()},
    }
    first_s, outputs = {}, {}
    for name, call in calls.items():
        start = time.perf_counter()
        outputs[name] = call(0)
        first_s[name] = time.perf_counter() - start
    values, gradients, errors, finite_differences = [], [], [], []
    gradients_by_backend = {name: [] for name in calls if not name.endswith("value")}
    for i in range(len(points)):
        actual = outputs if i == 0 else {name: call(i) for name, call in calls.items()}
        value, gradient = actual["jax_reverse_5"]
        value, gradient = float(value), np.asarray(gradient)
        values.append(value)
        gradients.append(gradient.tolist())
        point_errors = {}
        for name, result in actual.items():
            v = result if name.endswith("value") else result[0]
            np.testing.assert_allclose(v, value, rtol=1e-10, atol=1e-10, err_msg=name)
            if not name.endswith("value"):
                g = np.asarray(result[1])
                expected = gradient[:1] if name.endswith("_1") else gradient
                np.testing.assert_allclose(g, expected, rtol=GRAD_RTOL, atol=GRAD_ATOL, err_msg=name)
                gradients_by_backend[name].append(g.tolist())
                point_errors[name] = float(np.max(np.abs(g - expected)))
        errors.append(point_errors)
        # Independent f64 evaluations test the full differentiated filter, not
        # just the custom triangular-solve derivative, at two step sizes.
        checks = []
        for h in (1e-4, 3e-5):
            finite = []
            for direction in np.eye(5):
                p = np.asarray(points[i])
                finite.append((native.value((p + h * direction).tolist())
                               - native.value((p - h * direction).tolist())) / (2 * h))
            np.testing.assert_allclose(finite, gradient, rtol=2e-5, atol=2e-8,
                                       err_msg=f"finite difference h={h}")
            checks.append({"step": h, "gradient": finite,
                           "max_abs_error": float(np.max(np.abs(finite - gradient)))})
        finite_differences.append(checks)
    del outputs
    for i in range(warmups):
        for call in calls.values():
            call(i % len(points))
    samples = {name: [] for name in calls}
    names = list(calls)
    for i in range(repeat):
        offset = i % len(names)
        for name in names[offset:] + names[:offset]:
            start = time.perf_counter_ns()
            calls[name](i % len(points))
            samples[name].append((time.perf_counter_ns() - start) / 1e6)
    profiles = {}
    for name, obj in [("scalar", native), ("vector", vector_native), ("reverse", reverse_native)]:
        samples_profile = {"native_value_and_grad": [], "binding_and_timers": [], "profiled_total": []}
        for i in range(repeat):
            start = time.perf_counter_ns()
            output, native_ms = obj.profile_value_and_grad(points[i % len(points)])
            del output
            wall_ms = (time.perf_counter_ns() - start) / 1e6
            samples_profile["native_value_and_grad"].append(native_ms)
            samples_profile["binding_and_timers"].append(wall_ms - native_ms)
            samples_profile["profiled_total"].append(wall_ms)
        profiles[name] = benchmark.summarize_samples(samples_profile)
    preparation = {}
    for name in calls:
        if name == "rust_reverse_5":
            preparation[name] = base_setup_s + cache_setup_s["reverse"]
        elif name.startswith("rust_vector"):
            preparation[name] = base_setup_s + cache_setup_s["vector"]
        elif name.startswith("rust"):
            preparation[name] = base_setup_s + cache_setup_s["scalar"]
        else:
            preparation[name] = jax_setup_s + compile_s[name]
    lifecycle = {}
    for name, elapsed in samples.items():
        setup_ms = 1e3 * (common_setup_s + preparation[name])
        total = setup_ms + 1e3 * first_s[name] + sum(elapsed[1:])
        lifecycle[name] = {
            "evaluation_count": repeat, "one_time_preparation_ms": setup_ms,
            "preparation_plus_first_evaluation_ms": setup_ms + 1e3 * first_s[name],
            "preparation_plus_evaluation_sequence_ms": total,
            "amortized_ms_per_evaluation": total / repeat,
        }
    return {
        "workload": workload, "design_columns": columns, "design_weight": weight,
        "physical_parameter_scales": scales.tolist(), "normalized_parameter_points": points,
        "common_setup_s": common_setup_s, "backend_preparation_s": preparation,
        "rust_base_preparation_s": base_setup_s, "rust_cache_preparation_s": cache_setup_s,
        "jax_compile_s": compile_s, "first_execution_s": first_s,
        "timings": benchmark.summarize_samples(samples), "lifecycle": lifecycle,
        "rust_blas_gradient_profile": profiles["scalar"],
        "rust_vector_gradient_profile": profiles["vector"],
        "rust_reverse_gradient_profile": profiles["reverse"],
        "objective_values": values, "gradients": gradients,
        "gradients_by_backend": gradients_by_backend,
        "gradient_max_abs_error_by_point": errors, "finite_difference_checks": finite_differences,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=[c.name for c in benchmark.CASES],
                        default=[c.name for c in benchmark.CASES])
    parser.add_argument("--repeat", type=int, default=21)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or min(args.repeat, args.warmups) < 1:
        parser.error("output must be new; repeat and warmups must be positive")
    root = benchmark.ROOT
    sources = [Path(__file__), Path(benchmark.__file__), benchmark.DIMENSION_FIXTURE,
               root / "rust_core/src/python/gradient_benchmark.rs", root / "rust_core/src/python.rs",
               root / "rust_core/src/kalman.rs", root / "rust_core/src/state_space_models/two_component.rs",
               root / "rust_core/src/linalg.rs", root / "rust_core/src/lib.rs",
               root / "rust_core/Cargo.lock",
               Path(importlib.import_module("psrspin_core.psrspin_core").__file__)]
    artifact = {
        "artifact_type": "psrspin.whitening_gradients", "schema_version": 3,
        "created_utc": datetime.now(timezone.utc).isoformat(), "platform": platform.platform(),
        "jax": jax.__version__, "numpy": np.__version__, "dtype": "float64",
        "device": str(jax.devices()[0]), "repeat": args.repeat, "warmups": args.warmups,
        "source_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        "git_status": subprocess.check_output(["git", "status", "--short"], cwd=root, text=True),
        "thread_environment": {key: os.environ.get(key) for key in (
            "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "XLA_FLAGS")},
        "parameters": ["tau / reference_tau", "ratio", "Q_xitot / reference_Q", "p_xic", "R_multiplier"],
        "scope": (
            "Mean Gaussian residual log likelihood plus, for all_outputs, a diagnostic "
            "term -sigma_reference^2*||whitened_design||_F^2/(2*N*max(K,1)). "
            "Not a GP-marginalized likelihood or sampler. All five derivatives are with respect "
            "to the recorded dimensionless parameter coordinates, not log parameters. "
            "Rust Dual64 uses five separate forward passes, including repeated primal work; "
            "the one-direction control differentiates tau only. Rust DualSVec64<5> uses one "
            "filter traversal with five tangent components. Its experimental BLAS adapter "
            "shares one primal solve and packs all five tangent RHS matrices into a second solve. "
            "Rust reverse records one f64 BLAS forward pass and applies explicit matrix VJPs, "
            "contracting small dynamics and initial-state sensitivities built with DualSVec64<5>. "
            "JAX forward batches five "
            "directions with jacfwd; JAX reverse uses value_and_grad. Warm timings include "
            "parameter seeding, dynamics/R reconstruction, whitening, scalar reduction, "
            "differentiation, bindings and returned value/gradient disposal. Reverse native "
            "timing also includes tape allocation and release; it excludes Python argument "
            "extraction and result conversion. Rust caches f64 and the selected scalar/vector "
            "dual inputs; each route is charged base preparation plus only its own cache "
            "preparation. Reverse preparation includes its fixed f64 input copies and both "
            "f64 and dual transition buffers. The value-only control retains the scalar-dual "
            "cache charge of its existing wrapper. Base and cache costs are also recorded "
            "separately. Warm timings exclude all preparation and JAX compilation. "
            "JAX setup includes transfers and route-specific compile. "
            "Shared fixture preparation includes baseline JAX dynamics. Imports/builds, "
            "validation, warmups and prepared-object destruction are excluded. Lifecycle "
            "totals charge setup, measured first call and repeat-1 warm samples. Each workload "
            "has separate preparation; JAX caches are cleared after each case."
        ),
        "gradient_rtol": GRAD_RTOL, "gradient_atol": GRAD_ATOL, "results": [],
    }
    for name in args.cases:
        case = next(c for c in benchmark.CASES if c.name == name)
        start = time.perf_counter()
        kf, design = benchmark.prepare_case(case)
        common_setup_s = time.perf_counter() - start
        workloads = []
        for workload in ("all_outputs", "residual_only"):
            print(f"Running {name}: {workload}", flush=True)
            result = run_workload(case, kf, design, common_setup_s, workload, args.repeat, args.warmups)
            workloads.append(result)
            print({k: round(v["median_ms"], 3) for k, v in result["timings"].items()}, flush=True)
        artifact["results"].append({"case": asdict(case), "workloads": workloads})
        jax.clear_caches()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(artifact, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
