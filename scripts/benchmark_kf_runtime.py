from __future__ import annotations

import argparse
import dataclasses
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("JAX_ENABLE_X64", "1")

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np


_REPO_ROOT = Path(__file__).resolve().parents[1]
for _path in (_REPO_ROOT, _REPO_ROOT / "src"):
    _path_str = str(_path)
    if _path_str not in sys.path:
        sys.path.insert(0, _path_str)

from timkf.constants import SECONDS_PER_DAY
from timkf.kalman import KalmanFilterStandard
from timkf.kalman.gp_likelihood import (
    LowRankGPInputs,
    build_achromatic_fourier_basis,
    dense_low_rank_gp_loglike,
    innovation_low_rank_gp_loglike,
    power_law_coefficient_factor,
)
from timkf.models import TwoComponentPhaseModel


SYSTEMS = ("SYS_A", "SYS_B", "SYS_C")


def block(value):
    if hasattr(value, "block_until_ready"):
        value.block_until_ready()
    elif dataclasses.is_dataclass(value):
        for field in dataclasses.fields(value):
            block(getattr(value, field.name))
    elif isinstance(value, dict):
        for item in value.values():
            block(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            block(item)
    return value


def resolve_device(name: str, index: int):
    if name == "auto":
        try:
            gpu = jax.devices("gpu")
        except RuntimeError:
            gpu = []
        return gpu[index] if gpu else jax.devices("cpu")[index]
    return jax.devices(name)[index]


def make_times(n_epochs: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    dts = rng.uniform(2.0, 14.0, size=n_epochs - 1) * SECONDS_PER_DAY
    return np.concatenate(([0.0], np.cumsum(dts))).astype(np.float64)


def make_phase_inputs(n_epochs: int, max_channels: int, seed: int):
    rng = np.random.default_rng(seed)
    data = []
    variances = []
    tags = []
    for epoch in range(n_epochs):
        n_channels = 1 + (epoch % max_channels)
        data.append(
            rng.normal(0.0, 1.5e-4, size=n_channels).astype(np.float64)
        )
        sigma = 8.0e-5 * (1.0 + 0.08 * np.arange(n_channels))
        variances.append(np.asarray(sigma**2, dtype=np.float64))
        tags.append(
            np.asarray(
                [SYSTEMS[(epoch + row) % len(SYSTEMS)] for row in range(n_channels)],
                dtype=object,
            )
        )
    return {
        "times": make_times(n_epochs, seed + 1),
        "data": data,
        "meas_cov_diag": variances,
        "system_tag_by_epoch": tags,
    }


def base_params() -> dict[str, float]:
    params = {
        "tau": 1.0e6,
        "lag": 1.0e-5,
        "delta_omgc_dot": -5.0e-19,
        "ratio": 0.25,
        "Q_xitot": 1.0e-28,
        "p_xic": 0.6,
        "delta_phic_0": 2.0e-4,
        "delta_phis_0": -1.0e-4,
        "delta_omgc_0": 5.0e-10,
    }
    for index, system in enumerate(SYSTEMS):
        params[f"EFAC_{system}"] = 1.0 + 0.05 * index
        params[f"EQUAD_{system}"] = 10.0 ** (-5.2 + 0.1 * index)
        params[f"jitter_{system}"] = 10.0 ** (-5.5 + 0.1 * index)
    return params


def make_model(inputs):
    return TwoComponentPhaseModel(
        times=inputs["times"],
        data=inputs["data"],
        meas_cov_diag=inputs["meas_cov_diag"],
        omega_ref=100.0,
        system_tag_by_epoch=inputs["system_tag_by_epoch"],
        numeric_impl="jax",
        multi_channel=True,
        tie_initial_spin_offsets=True,
    )


def theta_from_params(params):
    return jnp.asarray(
        [
            np.log(params["tau"]),
            params["lag"],
            np.log(params["ratio"]),
            np.log(params["Q_xitot"]),
            np.log(params["p_xic"] / (1.0 - params["p_xic"])),
            np.log(10.0 ** -4.2),
            4.0,
        ],
        dtype=jnp.float64,
    )


def params_from_theta(theta, fixed):
    params = dict(fixed)
    params.update(
        {
            "tau": jnp.exp(theta[0]),
            "lag": theta[1],
            "ratio": jnp.exp(theta[2]),
            "Q_xitot": jnp.exp(theta[3]),
            "p_xic": jax.nn.sigmoid(theta[4]),
        }
    )
    return params


def memory_stats(compiled):
    stats = compiled.memory_analysis()
    if stats is None:
        return {}
    return {
        "argument_bytes": int(stats.argument_size_in_bytes),
        "output_bytes": int(stats.output_size_in_bytes),
        "temporary_bytes": int(stats.temp_size_in_bytes),
        "alias_bytes": int(stats.alias_size_in_bytes),
    }


def time_jitted(label: str, fn, args, *, repeat: int):
    print(f"  {label}: clearing JAX caches", flush=True)
    if hasattr(jax, "clear_caches"):
        jax.clear_caches()
    jitted = jax.jit(fn)
    print(f"  {label}: first execution and compilation", flush=True)
    t0 = time.perf_counter_ns()
    first = jitted(*args)
    block(first)
    first_ms = (time.perf_counter_ns() - t0) / 1.0e6
    print(f"  {label}: lowering, compiling, and collecting memory statistics", flush=True)
    compiled = jitted.lower(*args).compile()

    samples = []
    for iteration in range(repeat):
        print(f"  {label}: warm evaluation {iteration + 1}/{repeat}", flush=True)
        t0 = time.perf_counter_ns()
        block(compiled(*args))
        samples.append((time.perf_counter_ns() - t0) / 1.0e6)
    return {
        f"{label}_jit_first_ms": first_ms,
        f"{label}_jit_warm_median_ms": statistics.median(samples),
        f"{label}_memory": memory_stats(compiled),
    }


def benchmark_case(
    *,
    n_epochs: int,
    max_channels: int,
    n_modes: int,
    seed: int,
    repeat: int,
    device,
):
    inputs = make_phase_inputs(n_epochs, max_channels, seed)
    with jax.default_device(device):
        model = make_model(inputs)
        fixed = base_params()
        theta = jax.device_put(theta_from_params(fixed), device=device)
        prepared = model.prepare(fixed)
        span = inputs["times"][-1] - inputs["times"][0]
        frequencies = jax.device_put(
            jnp.arange(1, n_modes + 1, dtype=jnp.float64) / span,
            device=device,
        )
        basis = build_achromatic_fourier_basis(
            jnp.asarray(inputs["times"][1:]),
            frequencies,
            prepared.mask[1:],
        )
        zero_gp = LowRankGPInputs(
            basis=basis[:, :, :0],
            coefficient_factor=jnp.zeros((0, 0), dtype=jnp.float64),
        )

    def gp_from_theta(local_theta):
        return LowRankGPInputs(
            basis=basis,
            coefficient_factor=power_law_coefficient_factor(
                frequencies,
                jnp.exp(local_theta[5]),
                local_theta[6],
            ),
        )

    def skf(local_theta):
        params = params_from_theta(local_theta, fixed)
        return model.loglike(params, use_pkf=False)

    def pkf(local_theta):
        params = params_from_theta(local_theta, fixed)
        return model.loglike(params, use_pkf=True)

    def dense_state_space(local_theta):
        params = params_from_theta(local_theta, fixed)
        return dense_low_rank_gp_loglike(model.prepare(params), zero_gp)

    def dense_gp(local_theta):
        params = params_from_theta(local_theta, fixed)
        return dense_low_rank_gp_loglike(
            model.prepare(params), gp_from_theta(local_theta)
        )

    def innovation_gp(local_theta):
        params = params_from_theta(local_theta, fixed)
        return innovation_low_rank_gp_loglike(
            model.prepare(params), gp_from_theta(local_theta)
        )

    methods = {
        "skf": skf,
        "pkf": pkf,
        "dense_ss": dense_state_space,
        "dense_gp": dense_gp,
        "innovation_gp": innovation_gp,
    }
    result = {
        "case": f"phase_m{max_channels}",
        "n_epochs": n_epochs,
        "n_modes": n_modes,
        "realized_rows": int(np.sum(np.asarray(prepared.obs_dim_by_epoch[1:]))),
        "padded_rows": int((n_epochs - 1) * prepared.max_obs_dim),
        "max_obs_dim": int(prepared.max_obs_dim),
    }
    for label, method in methods.items():
        result.update(time_jitted(label, method, (theta,), repeat=repeat))
        result.update(
            time_jitted(
                f"{label}_value_grad",
                jax.value_and_grad(method),
                (theta,),
                repeat=repeat,
            )
        )
    return result


def print_table(results):
    columns = (
        ("case", "case"),
        ("n_epochs", "n"),
        ("n_modes", "modes"),
        ("padded_rows", "rows"),
        ("skf_jit_warm_median_ms", "skf"),
        ("pkf_jit_warm_median_ms", "pkf"),
        ("dense_ss_jit_warm_median_ms", "dense_ss"),
        ("dense_gp_jit_warm_median_ms", "dense_gp"),
        ("innovation_gp_jit_warm_median_ms", "inno_gp"),
        ("dense_gp_value_grad_jit_warm_median_ms", "dense_grad"),
        ("innovation_gp_value_grad_jit_warm_median_ms", "inno_grad"),
    )
    print(" | ".join(label for _, label in columns))
    print(" | ".join("---" for _ in columns))
    for row in results:
        values = []
        for key, _ in columns:
            value = row.get(key)
            values.append(f"{value:.3f}" if isinstance(value, float) else str(value))
        print(" | ".join(values))


def parse_epoch_list(value: str):
    epochs = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    if not epochs or any(epoch < 3 for epoch in epochs):
        raise argparse.ArgumentTypeError("--epochs requires comma-separated values >= 3")
    return epochs


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark phase-only state-space and GP likelihoods."
    )
    parser.add_argument(
        "--output-json",
        default="./benchmark/timkf_phase_gp_runtime_benchmark.json",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "gpu"), default="auto")
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--epochs", type=parse_epoch_list, default=(50, 200, 500))
    parser.add_argument("--n-modes", type=int, default=30)
    parser.add_argument("--repeat", type=int, default=7)
    parser.add_argument("--include-stress", action="store_true")
    args = parser.parse_args(argv)
    if args.n_modes <= 0:
        raise ValueError("--n-modes must be positive")
    if args.repeat <= 0:
        raise ValueError("--repeat must be positive")

    device = resolve_device(args.device, args.device_index)
    system = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "jax": jax.__version__,
        "jaxlib": getattr(jax.lib, "__version__", "unknown"),
        "jax_enable_x64": bool(jax.config.read("jax_enable_x64")),
        "devices": [str(item) for item in jax.devices()],
        "target_device": str(device),
        "numpy": np.__version__,
    }
    print(json.dumps(system, indent=2, sort_keys=True))

    cases = [(epoch, channels, args.n_modes) for epoch in args.epochs for channels in (1, 4)]
    if args.include_stress:
        cases.extend(((1000, 1, 60), (1000, 4, 60)))

    results = []
    for index, (n_epochs, max_channels, n_modes) in enumerate(cases):
        repeat = min(args.repeat, 3) if n_epochs >= 1000 else args.repeat
        print(
            f"running {index + 1}/{len(cases)}: n={n_epochs}, "
            f"max_channels={max_channels}, modes={n_modes}, repeat={repeat}",
            flush=True,
        )
        results.append(
            benchmark_case(
                n_epochs=n_epochs,
                max_channels=max_channels,
                n_modes=n_modes,
                seed=20260712 + index,
                repeat=repeat,
                device=device,
            )
        )

    print_table(results)
    output = {"system": system, "results": results}
    Path(args.output_json).write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"wrote_json={args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
