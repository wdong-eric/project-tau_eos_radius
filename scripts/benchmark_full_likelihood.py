"""Compare canonical hybrid likelihood and bounded NUTS runs with Rust whitening.

Synthetic data retain the ordered benchmark block sizes and total design widths.
Independent CPU runtimes select JAX, Rust callback or Rust FFI whitening.
Discovery marginalization, parameter transforms, priors and NumPyro stay in JAX.
"""

import argparse
import hashlib
import importlib
import json
import os
import platform
import subprocess
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import benchmark_kf_runtime as canonical
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import whitening_benchmark as whitening
from numpyro.infer import NUTS
from numpyro.infer.initialization import init_to_value
from numpyro.infer.util import initialize_model

from psrspin.config import RunConfig
from psrspin.observations import SpinPulsar
from psrspin.runtime import assemble_runtime

CASES = {
    "small": whitening.BenchmarkCase("small", 32, (2, 4, 10), 7),
    **{
        c.name: c
        for c in whitening.CASES
        if c.name in ("baseline", "j0437_dimensions", "j0740_dimensions")
    },
}


def prepare_runtime(case, *, whitening_backend="jax"):
    """Use canonical DM priors and explicit synthetic Gaussian timing columns."""
    rows = {p["case_name"]: p for p in whitening.PULSAR_DIMENSIONS["pulsars"]}
    dm_columns = (
        rows[case.name]["n_dm_columns"]
        if case.name in rows
        else 2 * ((case.n_design_cols - 3) // 2)
    )
    timing_columns = case.n_design_cols - dm_columns - 3
    spec = canonical._case(
        case.name,
        varied_axis="ordered_blocks",
        n_toas=case.n_toas,
        block_size=1,
        fourier_coefficients=dm_columns,
        state_coordinates=case.state_coordinates,
    )
    source = canonical._synthetic_pulsar(spec)
    pulsar = source.pulsar
    sizes = np.tile(case.block_pattern, case.n_toas // sum(case.block_pattern))
    times = np.repeat(whitening.epoch_times(case), sizes)
    phase = 2 * np.pi * times / times[-1]
    pulsar.toas = times
    pulsar.residuals = 1e-6 * (0.7 * np.sin(phase) + 0.2 * np.cos(2 * phase))
    columns = np.arange(timing_columns)
    pulsar.Mmat = np.cos(phase[:, None] * (columns[None, :] + 1))
    pulsar.fitpars = tuple(f"synthetic_timing_{i}" for i in columns)
    spin = SpinPulsar(pulsar, times, source.omega_ref_rad_s, ("s",) * timing_columns)
    config = canonical._runtime_config(spec).model_dump(mode="python")
    config["physical"].update(
        phase_spin_spindown="improper_flat_marginalized",
        initial_delta_lag="stationary_marginalized",
    )
    for name in ("delta_phic_0", "delta_omgc_0", "delta_omgc_dot", "delta_lag_0"):
        config["parameters"].pop(name)
    if timing_columns:
        config["linear_components"]["timing"] = {
            "mode": "gaussian_marginalized",
            "labels": pulsar.fitpars,
            "units": spin.timing_design_units,
            "covariance": (1e-12 * np.eye(timing_columns)).tolist(),
        }
    config["backend"]["whitening"] = whitening_backend
    runtime = assemble_runtime(RunConfig.model_validate(config), spin)
    model = runtime.hybrid_model
    actual = [len(rows) for rows in model.measurement_model.row_indices_by_block]
    np.testing.assert_array_equal(actual, sizes)
    assert (
        model.linear_design_model.n_design_coeffs + model.n_improper_flat_coeffs
        == case.n_design_cols
    )
    return runtime


def measure_nuts(potential, initial, *, warmup, draws, max_depth, seed):
    """Time compiled NumPyro transitions; keep tree work and compilation explicit."""
    start = time.perf_counter()
    kernel = NUTS(
        potential_fn=potential, target_accept_prob=0.9, max_tree_depth=max_depth
    )
    state = jax.block_until_ready(
        kernel.init(jax.random.PRNGKey(seed), warmup, initial)
    )
    initialization_s = time.perf_counter() - start
    start = time.perf_counter()
    step = jax.jit(kernel.sample).lower(state, (), {}).compile()
    compile_s = time.perf_counter() - start
    start = time.perf_counter()
    for i in range(warmup):
        state = jax.block_until_ready(step(state, (), {}))
        if (i + 1) % 16 == 0:
            print(f"  NUTS warmup {i + 1}/{warmup}", flush=True)
    warmup_s = time.perf_counter() - start
    elapsed, steps, acceptance, divergences, samples = [], [], [], [], []
    start_sampling = time.perf_counter()
    for i in range(draws):
        start = time.perf_counter_ns()
        state = jax.block_until_ready(step(state, (), {}))
        elapsed.append((time.perf_counter_ns() - start) / 1e6)
        steps.append(int(state.num_steps))
        acceptance.append(float(state.accept_prob))
        divergences.append(bool(state.diverging))
        samples.append({k: float(v) for k, v in state.z.items()})
    sampling_s = time.perf_counter() - start_sampling
    return {
        "initialization_s": initialization_s,
        "compile_s": compile_s,
        "warmup_s": warmup_s,
        "sampling_s": sampling_s,
        "transition": whitening.summarize_samples({"transition": elapsed})[
            "transition"
        ],
        "num_steps": steps,
        "accept_prob": acceptance,
        "diverging": divergences,
        "divergence_count": sum(divergences),
        "depth_limit_count": sum(n >= 2**max_depth - 1 for n in steps),
        "total_leapfrog_steps": sum(steps),
        "wall_ms_per_leapfrog": 1e3 * sampling_s / sum(steps),
        "step_size": float(state.adapt_state.step_size),
        "inverse_mass_matrix": np.asarray(
            state.adapt_state.inverse_mass_matrix
        ).tolist(),
        "mass_matrix_parameter_order": sorted(state.z),
        "unconstrained_samples": samples,
    }


def run_case(case, *, repeat, warmup, draws, max_depth, seed):
    """Compare configured likelihoods and NUTS in shared parameter coordinates."""
    runtimes, preparation_s = {}, {}
    for backend in ("jax", "rust_callback", "rust_ffi"):
        start = time.perf_counter()
        runtime = prepare_runtime(case, whitening_backend=backend)
        _, _, initial_point = canonical._value_function(runtime)
        kf, proper = runtime.hybrid_model.prepare(initial_point)
        # Expose the dataclass buffers so timing waits for every prepared array.
        jax.block_until_ready((vars(kf), proper, runtime.hybrid_model._flat_design_mat))
        preparation_s[backend] = time.perf_counter() - start
        runtimes[backend] = runtime
        if backend == "jax":
            reference_kf = kf

    reference = runtimes["jax"]
    _, theta, point = canonical._value_function(reference)
    names = reference.registry.sampled_names
    scales = jnp.asarray([point[name] for name in names])
    normalized = theta / scales
    targets, potentials, initial_points, compile_s, initial_s = {}, {}, {}, {}, {}
    whitening_calls = {}
    for backend, runtime in runtimes.items():
        loglike, backend_theta, backend_point = canonical._value_function(runtime)
        assert runtime.registry.sampled_names == names
        np.testing.assert_array_equal(backend_theta, theta)
        assert backend_point == point

        # Bind this runtime before the loop advances to another backend.
        def value(x, loglike=loglike):
            return loglike(x * scales)

        start = time.perf_counter()
        graph = jax.make_jaxpr(jax.value_and_grad(value))(normalized)
        counts = {"pure_callback": 0, "ffi_call": 0}
        for inner in canonical._walk_jaxprs(graph):
            for equation in inner.eqns:
                primitive = equation.primitive.name
                if primitive in counts:
                    counts[primitive] += 1
        whitening_calls[backend] = counts
        targets[backend] = {
            "value": jax.jit(value).lower(normalized).compile(),
            "value_and_grad": jax.jit(jax.value_and_grad(value))
            .lower(normalized)
            .compile(),
        }
        compile_s[backend] = time.perf_counter() - start
        start = time.perf_counter()
        info = initialize_model(
            jax.random.PRNGKey(seed),
            runtime.registry.make_numpyro_model(runtime.hybrid_model),
            init_strategy=init_to_value(values={name: point[name] for name in names}),
        )
        jax.block_until_ready(info.param_info)
        initial_points[backend] = info.param_info.z
        potentials[backend] = info.potential_fn
        initial_s[backend] = time.perf_counter() - start
        start = time.perf_counter()
        targets[backend]["potential_and_grad"] = (
            jax.jit(jax.value_and_grad(info.potential_fn))
            .lower(info.param_info.z)
            .compile()
        )
        compile_s[backend] += time.perf_counter() - start

    checks = []
    for shift in (0.0, 0.01):
        x = normalized * (1 + shift)
        expected = targets["jax"]["value_and_grad"](x)
        finite = []
        for direction in np.eye(len(names)):
            h = 1e-5
            finite.append(
                float(
                    (
                        targets["jax"]["value"](x + h * direction)
                        - targets["jax"]["value"](x - h * direction)
                    )
                    / (2 * h)
                )
            )
        for backend in ("rust_callback", "rust_ffi"):
            actual = targets[backend]["value_and_grad"](x)
            jax.block_until_ready((expected, actual))
            np.testing.assert_allclose(
                actual[0], expected[0], rtol=1e-10, atol=1e-8, equal_nan=False
            )
            np.testing.assert_allclose(
                actual[1], expected[1], rtol=2e-6, atol=2e-7, equal_nan=False
            )
            np.testing.assert_allclose(
                actual[1], finite, rtol=2e-4, atol=2e-4, equal_nan=False
            )
            checks.append(
                {
                    "backend": backend,
                    "normalized_point": np.asarray(x).tolist(),
                    "value": float(actual[0]),
                    "jax_value": float(expected[0]),
                    "jax_gradient": np.asarray(expected[1]).tolist(),
                    "rust_gradient": np.asarray(actual[1]).tolist(),
                    "finite_difference_gradient": finite,
                }
            )
    expected = targets["jax"]["potential_and_grad"](initial_points["jax"])
    for backend in ("rust_callback", "rust_ffi"):
        for actual_initial, reference_initial in zip(
            jax.tree.leaves(initial_points[backend]),
            jax.tree.leaves(initial_points["jax"]),
            strict=True,
        ):
            np.testing.assert_array_equal(actual_initial, reference_initial)
        actual = targets[backend]["potential_and_grad"](initial_points["jax"])
        for a, b in zip(
            jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True
        ):
            np.testing.assert_allclose(a, b, rtol=2e-6, atol=2e-7, equal_nan=False)
    samples = {
        f"{backend}_{target}": [] for backend in targets for target in targets[backend]
    }
    calls = [
        (
            f"{backend}_{target}",
            fn,
            initial_points["jax"] if target == "potential_and_grad" else normalized,
        )
        for backend in targets
        for target, fn in targets[backend].items()
    ]
    for _, fn, x in calls:
        for _ in range(3):
            jax.block_until_ready(fn(x))
    for i in range(repeat):
        offset = i % len(calls)
        for name, fn, x in calls[offset:] + calls[:offset]:
            start = time.perf_counter_ns()
            jax.block_until_ready(fn(x))
            samples[name].append((time.perf_counter_ns() - start) / 1e6)
    nuts = {}
    for backend in runtimes:
        print(f"{case.name}: {backend} NUTS", flush=True)
        nuts[backend] = measure_nuts(
            potentials[backend],
            initial_points[backend],
            warmup=warmup,
            draws=draws,
            max_depth=max_depth,
            seed=seed,
        )
    return {
        "case": asdict(case),
        "sampled_parameters": list(names),
        "parameter_scales": np.asarray(scales).tolist(),
        "configs": {
            backend: runtime.config.model_dump(mode="json")
            for backend, runtime in runtimes.items()
        },
        "preparation_s": preparation_s,
        "compile_s": compile_s,
        "numpyro_initialization_s": initial_s,
        "checks": checks,
        "whitening_calls": whitening_calls,
        "timings": whitening.summarize_samples(samples),
        "nuts": nuts,
        "n_proper_columns": reference.hybrid_model.linear_design_model.n_design_coeffs,
        "n_flat_columns": reference.hybrid_model.n_improper_flat_coeffs,
        "n_epochs": len(reference_kf.obs_dim_by_epoch),
        "padded_rows": int(reference_kf.y.size),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cases",
        nargs="+",
        choices=CASES,
        default=["baseline", "j0437_dimensions", "j0740_dimensions"],
    )
    parser.add_argument("--repeat", type=int, default=21)
    parser.add_argument("--warmup", type=int, default=32)
    parser.add_argument("--draws", type=int, default=16)
    parser.add_argument("--max-depth", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261102)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (
        args.output.exists()
        or min(args.repeat, args.warmup, args.draws, args.max_depth) < 1
    ):
        parser.error("output must be new and counts must be positive")
    sources = [
        Path(__file__),
        Path(canonical.__file__),
        Path(whitening.__file__),
        whitening.DIMENSION_FIXTURE,
        whitening.ROOT / "src/psrspin/config.py",
        whitening.ROOT / "src/psrspin/hybrid.py",
        whitening.ROOT / "src/psrspin/parameters.py",
        whitening.ROOT / "src/psrspin/runtime.py",
        whitening.ROOT / "src/psrspin/observations/design.py",
        whitening.ROOT / "src/psrspin/statespace/models/models.py",
        whitening.ROOT / "src/psrspin/statespace/models/two_component.py",
        whitening.ROOT / "src/psrspin/statespace/filtering/kalman.py",
        whitening.ROOT / "src/psrspin/statespace/filtering/whitening.py",
        whitening.ROOT / "src/psrspin/statespace/filtering/_kalman_core.py",
        whitening.ROOT / "src/psrspin/statespace/filtering/rust_whitening.py",
        whitening.ROOT / "rust_core/src/lib.rs",
        whitening.ROOT / "rust_core/src/python.rs",
        whitening.ROOT / "rust_core/src/python/native_whitening.rs",
        whitening.ROOT / "rust_core/src/python/ffi.rs",
        whitening.ROOT / "rust_core/src/native_whitening.rs",
        whitening.ROOT / "rust_core/src/native_whitening/ffi.rs",
        whitening.ROOT / "rust_core/src/ffi/handlers.cc",
        whitening.ROOT / "rust_core/src/kalman.rs",
        whitening.ROOT / "rust_core/src/linalg.rs",
        whitening.ROOT / "rust_core/src/observation.rs",
        whitening.ROOT / "rust_core/build.rs",
        whitening.ROOT / "rust_core/cbindgen.toml",
        whitening.ROOT / "rust_core/Cargo.toml",
        whitening.ROOT / "rust_core/Cargo.lock",
        Path(importlib.import_module("psrspin_core.psrspin_core").__file__),
    ]
    report = {
        "artifact_type": "psrspin.full_likelihood_sampler_benchmark",
        "schema_version": 2,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "jax": jax.__version__,
        "numpyro": numpyro.__version__,
        "numpy": np.__version__,
        "device": str(jax.devices("cpu")[0]),
        "settings": {k: v for k, v in vars(args).items() if k != "output"},
        "thread_environment": {
            k: os.environ.get(k)
            for k in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "XLA_FLAGS")
        },
        "source_sha256": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources
        },
        "git_status": subprocess.check_output(
            ["git", "status", "--short"], cwd=whitening.ROOT, text=True
        ),
        "scope": "Synthetic canonical HybridModel with stationary initial lag, flat phase/spin/spindown, "
        "DM GP and synthetic Gaussian timing priors (1 microsecond coefficient standard deviation). "
        "Sampling follows the resolved parameter configuration. Rust replaces whitening only; "
        "JAX retains dynamics, measurement construction, Discovery marginalization, priors and NumPyro NUTS. "
        "Independent CPU runtimes select jax, rust_callback and rust_ffi through config.backend.whitening. "
        "Both Rust routes pass all nine current floating inputs and recompute the tape for the VJP; "
        "timings include their buffer handling and call overhead. All routes return canonical zero padding "
        "and marginalize over realized rows. Preparation includes runtime assembly and initial state-space "
        "arrays. Preparation and compilation are in-process costs with shared JAX caches, not cold starts. "
        "whitening_calls counts pure_callback and ffi_call nodes in the traced value-and-gradient graph, "
        "not dynamic executions. Warm timings exclude setup and compilation. "
        "NUTS includes independently adapted single chains with the same seed and initial "
        "point, but trajectory lengths may differ. Per-leapfrog wall cost includes sampler overhead. "
        "Short, depth-capped runs are performance diagnostics, not convergence or recovery validation.",
        "results": [],
    }
    with jax.default_device(jax.devices("cpu")[0]):
        for name in args.cases:
            print(f"Running {name}: full likelihood and sampler", flush=True)
            result = run_case(
                CASES[name],
                repeat=args.repeat,
                warmup=args.warmup,
                draws=args.draws,
                max_depth=args.max_depth,
                seed=args.seed,
            )
            report["results"].append(result)
            print(
                {
                    name: round(t["median_ms"], 3)
                    for name, t in result["timings"].items()
                },
                flush=True,
            )
            jax.clear_caches()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
