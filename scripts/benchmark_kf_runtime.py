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
from timkf.kalman.numerics._kalman_jax import JaxKalmanFilterBasics
from timkf.models import TwoComponentPhaseModelWithDM


SYSTEMS = ("SYS_A", "SYS_B", "SYS_C")
FREQS_MHZ = np.array(
    [600.0, 700.0, 900.0, 1200.0, 1400.0, 1800.0, 2200.0, 3000.0],
    dtype=np.float64,
)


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


def median_ms(fn, *, repeat: int, warmup: int = 2):
    for _ in range(warmup):
        block(fn())

    samples = []
    for _ in range(repeat):
        t0 = time.perf_counter_ns()
        block(fn())
        samples.append((time.perf_counter_ns() - t0) / 1.0e6)
    return statistics.median(samples)


def make_times(n_epochs: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    dts = rng.uniform(2.0, 14.0, size=n_epochs - 1) * SECONDS_PER_DAY
    return np.concatenate([[0.0], np.cumsum(dts)]).astype(np.float64)


def make_nb_inputs(n_epochs: int, max_channels: int, seed: int):
    rng = np.random.default_rng(seed)
    data = []
    variances = []
    freqs = []
    tags = []
    for epoch in range(n_epochs):
        n_chan = 1 + (epoch % max_channels)
        data.append(rng.normal(0.0, 1.5e-4, size=n_chan).astype(np.float64))
        variances.append(
            (5.0e-7 * (1.0 + 0.1 * np.arange(n_chan))).astype(np.float64)
        )
        freqs.append(np.roll(FREQS_MHZ, epoch % FREQS_MHZ.size)[:n_chan])
        tags.append(
            np.asarray(
                [SYSTEMS[(epoch + row) % len(SYSTEMS)] for row in range(n_chan)],
                dtype=object,
            )
        )

    return {
        "times": make_times(n_epochs, seed + 1),
        "data": data,
        "meas_cov_diag": variances,
        "nu_ep_MHz": freqs,
        "system_tag_by_epoch": tags,
        "data_mode": "nb",
    }


def make_wb_inputs(n_epochs: int, seed: int):
    rng = np.random.default_rng(seed)
    phase = rng.normal(0.0, 1.5e-4, size=n_epochs)
    dm = rng.normal(0.0, 2.0e-4, size=n_epochs)
    data = np.column_stack([phase, dm]).astype(np.float64)
    variances = np.column_stack(
        [
            np.full(n_epochs, 5.0e-7, dtype=np.float64),
            np.full(n_epochs, 2.0e-7, dtype=np.float64),
        ]
    )
    tags = np.asarray(
        [SYSTEMS[epoch % len(SYSTEMS)] for epoch in range(n_epochs)],
        dtype=object,
    )

    return {
        "times": make_times(n_epochs, seed + 1),
        "data": data,
        "meas_cov_diag": variances,
        "nu_ep_MHz": np.resize(FREQS_MHZ[:4], n_epochs).astype(np.float64),
        "system_tag_by_epoch": tags,
        "data_mode": "wb",
    }


def base_params(data_mode: str) -> dict[str, float]:
    params = {
        "tau": 1.0e6,
        "lag": 1.0e-5,
        "delta_omgc_dot": 0.0,
        "x_s": 0.2,
        "Qtot": 2.0e-30,
        "fqs": 0.5,
        "Qdm": 1.0e-26,
        "delta_phic_0": 0.0,
        "delta_phis_0": 0.0,
        "delta_omgc_0": 0.0,
        "delta_dm_0": 0.0,
    }
    for system in SYSTEMS:
        params[f"EFAC_{system}"] = 1.0
        params[f"EQUAD_{system}"] = 1.0e-5
        if data_mode == "nb":
            params[f"jitter_{system}"] = 1.0e-6
        else:
            params[f"DMEFAC_{system}"] = 1.0
            params[f"DMEQUAD_{system}"] = 1.0e-5
    return params


def make_model(inputs):
    return TwoComponentPhaseModelWithDM(
        times=inputs["times"],
        data=inputs["data"],
        meas_cov_diag=inputs["meas_cov_diag"],
        nu_ep_MHz=inputs["nu_ep_MHz"],
        omega_ref=100.0,
        data_mode=inputs["data_mode"],
        dm_process="rw",
        system_tag_by_epoch=inputs["system_tag_by_epoch"],
        numeric_impl="jax",
    )


def direct_backend_likelihood(prepared):
    backend = JaxKalmanFilterBasics(prepared.n_states)
    lls = backend.run_skf_likelihood(
        Fs=prepared.F,
        Bs=prepared.B,
        Hs=prepared.H,
        Qs=prepared.Q,
        Rs=prepared.R,
        ys=prepared.y,
        x0=prepared.x0,
        P0=prepared.P0,
        obs_dim_by_epoch=prepared.obs_dim_by_epoch,
    )
    return jnp.sum(lls)


def time_jitted(label: str, fn, args):
    if hasattr(jax, "clear_caches"):
        jax.clear_caches()
    jitted = jax.jit(fn)

    t0 = time.perf_counter_ns()
    block(jitted(*args))
    first_ms = (time.perf_counter_ns() - t0) / 1.0e6

    samples = []
    for _ in range(5):
        t0 = time.perf_counter_ns()
        block(jitted(*args))
        samples.append((time.perf_counter_ns() - t0) / 1.0e6)

    return {
        f"{label}_jit_first_ms": first_ms,
        f"{label}_jit_warm_median_ms": statistics.median(samples),
    }


def benchmark_case(n_epochs: int, mode: str, max_channels: int, seed: int, repeat: int):
    inputs = (
        make_wb_inputs(n_epochs, seed)
        if mode == "wb"
        else make_nb_inputs(n_epochs, max_channels, seed)
    )
    model = make_model(inputs)
    params = base_params(inputs["data_mode"])
    prepared = block(model.prepare(params))
    kf = block(KalmanFilterStandard(prepared))

    names = tuple(params)
    values = tuple(jnp.asarray(params[name], dtype=jnp.float64) for name in names)

    def full_loglike(param_values):
        local_params = {name: param_values[idx] for idx, name in enumerate(names)}
        return jnp.asarray(model.loglike(local_params))

    def full_pkf_loglike(param_values):
        local_params = {name: param_values[idx] for idx, name in enumerate(names)}
        return jnp.asarray(model.loglike(local_params, use_pkf=True))

    def direct_loglike(F, B, Q, R, x0, P0):
        backend = JaxKalmanFilterBasics(prepared.n_states)
        lls = backend.run_skf_likelihood(
            Fs=F,
            Bs=B,
            Hs=prepared.H,
            Qs=Q,
            Rs=R,
            ys=prepared.y,
            x0=x0,
            P0=P0,
            obs_dim_by_epoch=prepared.obs_dim_by_epoch,
        )
        return jnp.sum(lls)

    result = {
        "case": f"{mode}{'' if mode == 'wb' else max_channels}",
        "n_epochs": n_epochs,
        "realized_rows": int(np.sum(np.asarray(prepared.obs_dim_by_epoch))),
        "max_obs_dim": int(prepared.max_obs_dim),
        "prepare_ms": median_ms(lambda: model.prepare(params), repeat=repeat),
        "kf_init_ms": median_ms(lambda: KalmanFilterStandard(prepared), repeat=repeat),
        "model_loglike_ms": median_ms(lambda: model.loglike(params), repeat=repeat),
        "prepared_kf_loglike_ms": median_ms(
            lambda: KalmanFilterStandard(prepared).get_likelihood(),
            repeat=repeat,
        ),
        "prepared_kf_pkf_ms": median_ms(
            lambda: KalmanFilterStandard(prepared).get_likelihood(use_pkf=True),
            repeat=repeat,
        ),
        "direct_backend_ms": median_ms(
            lambda: direct_backend_likelihood(prepared),
            repeat=repeat,
        ),
    }
    result.update(time_jitted("model_loglike", full_loglike, (values,)))
    result.update(time_jitted("model_pkf", full_pkf_loglike, (values,)))
    result.update(
        time_jitted(
            "direct_backend",
            direct_loglike,
            (prepared.F, prepared.B, prepared.Q, prepared.R, prepared.x0, prepared.P0),
        )
    )
    return result


def print_table(results):
    columns = (
        ("case", "case"),
        ("n_epochs", "n"),
        ("realized_rows", "rows"),
        ("max_obs_dim", "m"),
        ("prepare_ms", "prepare"),
        ("kf_init_ms", "kf_init"),
        ("model_loglike_ms", "model_ll"),
        ("prepared_kf_loglike_ms", "prepared_ll"),
        ("prepared_kf_pkf_ms", "pkf_ll"),
        ("model_loglike_jit_first_ms", "jit_first"),
        ("model_loglike_jit_warm_median_ms", "jit_warm"),
        ("direct_backend_jit_warm_median_ms", "direct_jit"),
    )
    print(" | ".join(label for _, label in columns))
    print(" | ".join("---" for _ in columns))
    for row in results:
        values = []
        for key, _label in columns:
            value = row.get(key)
            values.append(f"{value:.3f}" if isinstance(value, float) else str(value))
        print(" | ".join(values))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark timkf Kalman likelihood runtime on synthetic TOA grids."
    )
    parser.add_argument(
        "--output-json",
        default="/private/tmp/timkf_kf_runtime_benchmark.json",
        help="Path for detailed JSON output.",
    )
    parser.add_argument("--repeat", type=int, default=7)
    parser.add_argument("--include-stress", action="store_true")
    args = parser.parse_args()

    print(
        json.dumps(
            {
                "python": sys.version.split()[0],
                "platform": platform.platform(),
                "jax": jax.__version__,
                "jaxlib": getattr(jax.lib, "__version__", "unknown"),
                "jax_enable_x64": bool(jax.config.read("jax_enable_x64")),
                "devices": [str(device) for device in jax.devices()],
                "numpy": np.__version__,
            },
            indent=2,
            sort_keys=True,
        )
    )

    cases = []
    for n_epochs in (50, 200, 1000):
        cases.append((n_epochs, "wb", 2))
        cases.append((n_epochs, "nb", 4))
    if args.include_stress:
        cases.append((1000, "nb", 8))

    results = []
    for idx, (n_epochs, mode, max_channels) in enumerate(cases):
        repeat = max(3, args.repeat if n_epochs < 1000 else min(args.repeat, 5))
        print(
            f"running {idx + 1}/{len(cases)}: "
            f"mode={mode}, n={n_epochs}, max_channels={max_channels}, repeat={repeat}",
            flush=True,
        )
        results.append(
            benchmark_case(
                n_epochs=n_epochs,
                mode=mode,
                max_channels=max_channels,
                seed=20260630 + idx,
                repeat=repeat,
            )
        )

    print_table(results)
    Path(args.output_json).write_text(
        json.dumps(results, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(f"wrote_json={args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
