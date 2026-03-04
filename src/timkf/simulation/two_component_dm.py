from __future__ import annotations

from typing import Any

import numpy as np

from ..core.models import ModelConfig, TwoComponentPhaseModelWithDM


def _sample_gaussian_psd(rng: np.random.Generator, cov: np.ndarray) -> np.ndarray:
    """Sample from N(0, cov) with PSD guard for near-singular numeric noise."""
    cov = np.asarray(cov, dtype=np.float64)
    cov = 0.5 * (cov + cov.T)
    evals, evecs = np.linalg.eigh(cov)
    evals = np.clip(evals, 0.0, None)
    z = rng.normal(size=evals.shape[0])
    return evecs @ (np.sqrt(evals) * z)


def simulate_two_component_dm_epochs(
    *,
    times: np.ndarray,
    nu_ep_MHz,
    measurement_cov_diag,
    model_config: ModelConfig,
    params: dict[str, Any],
    seed: int = 0,
) -> dict[str, Any]:
    """Simulate multiband epoch-local observations for the 2-component+DM model.

    Returns a dictionary containing injected latent states and observation tensors:
    - ``x_true``: (n_obs, 5)
    - ``y_by_epoch``: list[(m_t,)]
    - ``H_by_epoch`` / ``R_by_epoch``: list of per-epoch matrices
    - ``F`` / ``Q`` / ``B`` / ``x0`` / ``P0`` used for simulation
    """
    rng = np.random.default_rng(seed)
    times = np.asarray(times, dtype=np.float64)
    n_obs = times.shape[0]
    if n_obs < 2:
        raise ValueError("Need at least 2 observation epochs")

    if "phic_0" not in params or "phis_0" not in params:
        raise ValueError("params must include phic_0 and phis_0 for deterministic x0")

    # Use the model's own matrix construction to keep simulation/inference aligned.
    placeholder_data = [
        np.zeros_like(np.asarray(nu_t, dtype=np.float64)) for nu_t in nu_ep_MHz
    ]
    model = TwoComponentPhaseModelWithDM(
        model_config=model_config,
        times=times,
        data=placeholder_data,
        measurement_cov_diag=measurement_cov_diag,
        nu_ep_MHz=nu_ep_MHz,
    )

    sim_params = dict(params)
    model._prepare_KF_essentials(sim_params)

    F = np.asarray(model.F, dtype=np.float64)
    Q = np.asarray(model.Q, dtype=np.float64)
    B = np.asarray(model.B, dtype=np.float64)
    x0 = np.asarray(model.x0, dtype=np.float64)
    P0 = np.asarray(model.P0, dtype=np.float64)

    if getattr(model, "observation_series", None) is None:
        raise RuntimeError("Simulation currently expects ragged observation mode")

    H_by_epoch = [np.asarray(ep.H, dtype=np.float64) for ep in model.observation_series.epochs]
    R_by_epoch = [np.asarray(ep.R, dtype=np.float64) for ep in model.observation_series.epochs]

    x_true = np.zeros((n_obs, model.n_states), dtype=np.float64)
    x_true[0] = x0
    for t in range(1, n_obs):
        proc = _sample_gaussian_psd(rng, Q[t - 1])
        x_true[t] = F[t - 1] @ x_true[t - 1] + B[t - 1] + proc

    y_by_epoch: list[np.ndarray] = []
    for t in range(n_obs):
        meas = _sample_gaussian_psd(rng, R_by_epoch[t])
        y_by_epoch.append(H_by_epoch[t] @ x_true[t] + meas)

    return {
        "x_true": x_true,
        "y_by_epoch": y_by_epoch,
        "H_by_epoch": H_by_epoch,
        "R_by_epoch": R_by_epoch,
        "F": F,
        "Q": Q,
        "B": B,
        "x0": x0,
        "P0": P0,
    }
