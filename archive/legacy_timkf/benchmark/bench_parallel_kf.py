from __future__ import annotations

import argparse
import json
import platform
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import numpy as np

from timkf.constants import DEFAULT_SYSTEM_TAG, SECONDS_PER_DAY
from timkf.kalman import PreparedKFInputs, KalmanFilterStandard
from timkf.models import TwoComponentPhaseModelWithDM
from timkf.pipeline import build_two_component_dm_transform_fn
from timkf.simulation import simulate_two_component_dm_epochs


DAYS_PER_YEAR = 365.25
CADENCE_DAYS = 3.0
YEARS = 15.0
BAND_LOW_MHZ = 1200.0
BAND_HIGH_MHZ = 3600.0
N_CHANNELS = 16
MCHAN_LOW = 4
MCHAN_HIGH = 8
WHITE_NOISE_MEAS_PHASE = 9.0e-5
OMEGA_REF = 1090.7
OMEGA_DOT_REF = -1.08e-14
DATA_MODE = "nb"
DM_PROCESS = "ou"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark sequential and parallel Kalman filtering on a compute node."
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "gpu"],
        default="auto",
        help="Target device family. 'auto' prefers GPU when available.",
    )
    parser.add_argument(
        "--device_index",
        type=int,
        default=0,
        help="Index within the selected device family.",
    )
    parser.add_argument("--seed", type=int, default=20260304)
    parser.add_argument("--n_warmup", type=int, default=5)
    parser.add_argument("--n_iter", type=int, default=50)
    parser.add_argument(
        "--out",
        type=str,
        default="benchmark/results_parallel_kf.json",
        help="Path to JSON results file.",
    )
    return parser.parse_args()


def resolve_device(device_name: str, device_index: int):
    if device_name == "auto":
        gpu_devices = jax.devices("gpu")
        if gpu_devices:
            return gpu_devices[device_index]
        return jax.devices("cpu")[device_index]
    return jax.devices(device_name)[device_index]


def sync(value: Any) -> None:
    if hasattr(value, "block_until_ready"):
        value.block_until_ready()
        return
    if isinstance(value, (tuple, list)):
        for item in value:
            sync(item)


def compute_lag_est(omega_dot: float, tau: float = 1e7, x_s: float = 1e-4) -> float:
    return tau * np.abs(omega_dot) / x_s


def build_synthetic_epochs(rng: np.random.Generator):
    n_nominal = int(np.floor(YEARS * DAYS_PER_YEAR / CADENCE_DAYS))
    nominal_days = np.arange(n_nominal, dtype=np.float64) * CADENCE_DAYS

    visit_days = nominal_days + rng.uniform(
        -CADENCE_DAYS / 2, CADENCE_DAYS / 2, size=n_nominal
    )
    visit_days = np.sort(np.maximum(0.0, visit_days))
    visit_days = visit_days[rng.uniform(size=n_nominal) > 0.2]

    times = (visit_days - visit_days.min()) * SECONDS_PER_DAY
    n_obs = times.size

    nu_pool_MHz = np.linspace(
        BAND_LOW_MHZ, BAND_HIGH_MHZ, N_CHANNELS, dtype=np.float64
    )
    nu_ep = []
    var_diag = []
    for _ in range(n_obs):
        m_t = int(rng.integers(MCHAN_LOW, MCHAN_HIGH, endpoint=True))
        nu_t = np.sort(rng.choice(nu_pool_MHz, size=m_t, replace=False))
        sigma_t = (
            WHITE_NOISE_MEAS_PHASE
            * np.sqrt(1400.0 / nu_t)
            * rng.uniform(0.8, 1.2, size=m_t)
        )
        nu_ep.append(nu_t)
        var_diag.append(sigma_t**2)
    return times, nu_ep, var_diag


def build_truth_params():
    lag_est = compute_lag_est(OMEGA_DOT_REF, tau=1e6, x_s=0.1)
    truth_sampled = {
        "log10tau": 6.1,
        "x_s": 0.1,
        "log10Qtot": -24.2,
        "fqs": 0.8,
        "log10Qdm": -14.7,
        "lag": -lag_est,
        "z_delta_omgc_0": -0.5,
        "z_delta_omgc_dot": -1.0,
        "EFAC_GLOBAL": 0.6,
        "log10EQUAD_GLOBAL": -4.1,
        "log10jitter_GLOBAL": -4.3,
        "delta_phic_0": 0.0,
        "delta_phis_0": 0.0,
        "delta_dm_0": 0.0,
        "log10tau_dm": 7.1,
    }
    transform_fn = build_two_component_dm_transform_fn(data_mode=DATA_MODE)
    return {
        key: np.asarray(value, dtype=np.float64)
        for key, value in transform_fn(truth_sampled).items()
    }


def move_prepared_to_device(prepared: PreparedKFInputs, device) -> PreparedKFInputs:
    return replace(
        prepared,
        y=jax.device_put(prepared.y, device=device),
        H=jax.device_put(prepared.H, device=device),
        R=jax.device_put(prepared.R, device=device),
        F=jax.device_put(prepared.F, device=device),
        B=jax.device_put(prepared.B, device=device),
        Q=jax.device_put(prepared.Q, device=device),
        x0=jax.device_put(prepared.x0, device=device),
        P0=jax.device_put(prepared.P0, device=device),
        mask=jax.device_put(prepared.mask, device=device),
        obs_dim_by_epoch=jax.device_put(prepared.obs_dim_by_epoch, device=device),
    )


def build_problem(seed: int, device) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    times, nu_ep, var_diag = build_synthetic_epochs(rng)
    true_params = build_truth_params()

    sim = simulate_two_component_dm_epochs(
        times=times,
        nu_ep_MHz=nu_ep,
        meas_cov_diag=var_diag,
        params=true_params,
        omega_ref=OMEGA_REF,
        dm_process=DM_PROCESS,
        seed=seed,
    )
    y_resid = sim["y_by_epoch"]

    with jax.default_device(device):
        model = TwoComponentPhaseModelWithDM(
            times=times,
            data=y_resid,
            meas_cov_diag=var_diag,
            nu_ep_MHz=nu_ep,
            omega_ref=OMEGA_REF,
            data_mode=DATA_MODE,
            dm_process=DM_PROCESS,
            system_tag_by_epoch=[DEFAULT_SYSTEM_TAG] * len(times),
            numeric_impl="jax",
        )
        prepared = model.prepare(true_params)

    prepared = move_prepared_to_device(prepared, device)
    return {
        "model": model,
        "prepared": prepared,
        "true_params": true_params,
        "n_obs": int(len(times)),
        "span_years": float(times.max() / SECONDS_PER_DAY / DAYS_PER_YEAR),
        "channel_counts": [int(x.size) for x in nu_ep],
    }


def summarize_times(times: list[float], *, n_warmup: int) -> dict[str, float | int]:
    arr = np.asarray(times, dtype=np.float64)
    return {
        "n_warmup": int(n_warmup),
        "n_iter": int(arr.size),
        "mean_s": float(arr.mean()),
        "std_s": float(arr.std()),
        "median_s": float(np.median(arr)),
        "min_s": float(arr.min()),
        "max_s": float(arr.max()),
    }


def benchmark_callable(fn, *, n_warmup: int, n_iter: int) -> dict[str, float | int]:
    for _ in range(n_warmup):
        sync(fn())

    times = []
    for _ in range(n_iter):
        t0 = time.perf_counter()
        out = fn()
        sync(out)
        times.append(time.perf_counter() - t0)
    return summarize_times(times, n_warmup=n_warmup)


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device, args.device_index)
    problem = build_problem(seed=args.seed, device=device)
    model = problem["model"]
    prepared = problem["prepared"]
    true_params = problem["true_params"]

    def skf_states():
        return KalmanFilterStandard(prepared).run_skf().x_filt

    def pkf_states():
        return KalmanFilterStandard(prepared).run_pkf()[0]

    def skf_likelihood():
        return KalmanFilterStandard(prepared).get_likelihood(use_pkf=False)

    def pkf_likelihood():
        return KalmanFilterStandard(prepared).get_likelihood(use_pkf=True)

    def prepare_only():
        with jax.default_device(device):
            return model.prepare(true_params).F

    def e2e_skf_likelihood():
        with jax.default_device(device):
            prepared_local = model.prepare(true_params)
        prepared_local = move_prepared_to_device(prepared_local, device)
        return KalmanFilterStandard(prepared_local).get_likelihood(use_pkf=False)

    def e2e_pkf_likelihood():
        with jax.default_device(device):
            prepared_local = model.prepare(true_params)
        prepared_local = move_prepared_to_device(prepared_local, device)
        return KalmanFilterStandard(prepared_local).get_likelihood(use_pkf=True)

    results = {
        "system": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "jax": {
            "default_backend": jax.default_backend(),
            "devices": [str(dev) for dev in jax.devices()],
            "target_device": str(device),
        },
        "problem": {
            "seed": int(args.seed),
            "data_mode": DATA_MODE,
            "dm_process": DM_PROCESS,
            "n_obs": problem["n_obs"],
            "span_years": problem["span_years"],
            "channel_count_min": int(min(problem["channel_counts"])),
            "channel_count_median": int(np.median(problem["channel_counts"])),
            "channel_count_max": int(max(problem["channel_counts"])),
        },
        "benchmarks": {
            "prepare_only": benchmark_callable(
                prepare_only, n_warmup=args.n_warmup, n_iter=args.n_iter
            ),
            "skf_states": benchmark_callable(
                skf_states, n_warmup=args.n_warmup, n_iter=args.n_iter
            ),
            "pkf_states": benchmark_callable(
                pkf_states, n_warmup=args.n_warmup, n_iter=args.n_iter
            ),
            "skf_likelihood": benchmark_callable(
                skf_likelihood, n_warmup=args.n_warmup, n_iter=args.n_iter
            ),
            "pkf_likelihood": benchmark_callable(
                pkf_likelihood, n_warmup=args.n_warmup, n_iter=args.n_iter
            ),
            "e2e_skf_likelihood": benchmark_callable(
                e2e_skf_likelihood, n_warmup=args.n_warmup, n_iter=args.n_iter
            ),
            "e2e_pkf_likelihood": benchmark_callable(
                e2e_pkf_likelihood, n_warmup=args.n_warmup, n_iter=args.n_iter
            ),
        },
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n")

    print(json.dumps(results, indent=2))
    print(f"\nSaved benchmark results to {out_path}")


if __name__ == "__main__":
    main()
