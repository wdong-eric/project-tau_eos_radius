from __future__ import annotations

from typing import Any

import numpy as np

from ..models import TwoComponentPhaseModelWithDM
from ..observations import unpack_padded_epochs


def _sample_gaussian_psd(rng: np.random.Generator, cov: np.ndarray) -> np.ndarray:
    """Sample from N(0, cov) with PSD guard for near-singular numeric noise."""
    cov = np.asarray(cov, dtype=np.float64)
    cov = 0.5 * (cov + cov.T)
    evals, evecs = np.linalg.eigh(cov)
    evals = np.clip(evals, 0.0, None)
    z = rng.normal(size=evals.shape[0])
    return evecs @ (np.sqrt(evals) * z)


def _slice_padded_matrices(values, obs_dim_by_epoch) -> list[np.ndarray]:
    arr = np.asarray(values, dtype=np.float64)
    dims = np.asarray(obs_dim_by_epoch, dtype=np.int32)
    return [arr[idx, :m_t, :] for idx, m_t in enumerate(dims)]


def simulate_two_component_dm_epochs(
    *,
    times: np.ndarray,
    nu_ep_MHz,
    measurement_cov_diag,
    params: dict[str, Any],
    omega_ref: float,
    seed: int = 0,
) -> dict[str, Any]:
    """Simulate multiband epoch-local observations for the 2-component+DM model."""
    rng = np.random.default_rng(seed)
    times = np.asarray(times, dtype=np.float64)
    if times.shape[0] < 2:
        raise ValueError("Need at least 2 observation epochs")
    if "delta_phic_0" not in params or "delta_phis_0" not in params:
        raise ValueError(
            "params must include delta_phic_0 and delta_phis_0 for deterministic x0"
        )

    placeholder_data = [
        np.zeros_like(np.asarray(nu_t, dtype=np.float64)) for nu_t in nu_ep_MHz
    ]
    model = TwoComponentPhaseModelWithDM(
        times=times,
        data=placeholder_data,
        measurement_cov_diag=measurement_cov_diag,
        nu_ep_MHz=nu_ep_MHz,
        omega_ref=omega_ref,
        numeric_impl="numpy",
    )
    prepared = model.prepare(dict(params))

    F = np.asarray(prepared.F, dtype=np.float64)
    Q = np.asarray(prepared.Q, dtype=np.float64)
    B = np.asarray(prepared.B, dtype=np.float64)
    x0 = np.asarray(prepared.x0, dtype=np.float64)
    P0 = np.asarray(prepared.P0, dtype=np.float64)
    H_padded = np.asarray(prepared.H, dtype=np.float64)
    R_padded = np.asarray(prepared.R, dtype=np.float64)
    obs_dims = np.asarray(prepared.obs_dim_by_epoch, dtype=np.int32)

    x_true = np.zeros((times.shape[0], model.n_states), dtype=np.float64)
    x_true[0] = x0
    for epoch in range(1, times.shape[0]):
        proc = _sample_gaussian_psd(rng, Q[epoch - 1])
        x_true[epoch] = F[epoch - 1] @ x_true[epoch - 1] + B[epoch - 1] + proc

    y_by_epoch: list[np.ndarray] = []
    H_by_epoch = _slice_padded_matrices(H_padded, obs_dims)
    R_by_epoch = unpack_padded_epochs(R_padded, obs_dims)
    for epoch, (H_t, R_t) in enumerate(zip(H_by_epoch, R_by_epoch)):
        meas = _sample_gaussian_psd(rng, R_t)
        y_by_epoch.append(H_t @ x_true[epoch] + meas)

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
        "y_padded": np.asarray(prepared.y, dtype=np.float64),
        "obs_dim_by_epoch": obs_dims,
    }
