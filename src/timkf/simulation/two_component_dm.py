from __future__ import annotations

from typing import Any, Literal

import numpy as np

from timkf import NP_LONGDOUBLE_TYPE
from ..constants import DEFAULT_SYSTEM_TAG
from ..models import TwoComponentPhaseModelWithDM
from ..observations import unpack_padded_epochs


def sample_gaussian_psd(rng: np.random.Generator, cov: np.ndarray) -> np.ndarray:
    """Sample from N(0, cov) with PSD guard for near-singular numeric noise."""
    cov = np.asarray(cov, dtype=NP_LONGDOUBLE_TYPE)
    cov = 0.5 * (cov + cov.T)
    evals, evecs = np.linalg.eigh(cov)
    evals = np.clip(evals, 0.0, None)
    z = rng.normal(size=evals.shape[0])
    return evecs @ (np.sqrt(evals) * z)


def _slice_padded_matrices(values, obs_dim_by_epoch) -> list[np.ndarray]:
    arr = np.asarray(values, dtype=NP_LONGDOUBLE_TYPE)
    dims = np.asarray(obs_dim_by_epoch, dtype=np.int32)
    return [arr[idx, :m_t, :] for idx, m_t in enumerate(dims)]


def simulate_two_component_dm_epochs(
    *,
    times: np.ndarray,
    nu_ep_MHz,
    meas_cov_diag,
    params: dict[str, Any],
    omega_ref: float,
    dm_process: Literal["rw", "ou"],
    tie_initial_spin_offsets: bool = True,
    seed: int = 0,
) -> dict[str, Any]:
    """Simulate multiband epoch-local observations for the 2-component+DM model."""
    rng = np.random.default_rng(seed)
    times = np.asarray(times, dtype=NP_LONGDOUBLE_TYPE)
    if times.shape[0] < 2:
        raise ValueError("Need at least 2 observation epochs")
    if "delta_phic_0" not in params or "delta_phis_0" not in params:
        raise ValueError(
            "params must include delta_phic_0 and delta_phis_0 for deterministic x0"
        )

    placeholder_data = [
        np.zeros_like(np.asarray(nu_t, dtype=NP_LONGDOUBLE_TYPE)) for nu_t in nu_ep_MHz
    ]
    system_tag_by_epoch = [
        np.full(np.asarray(nu_t).shape, DEFAULT_SYSTEM_TAG, dtype=object)
        for nu_t in nu_ep_MHz
    ]
    model = TwoComponentPhaseModelWithDM(
        times=times,
        data=placeholder_data,
        meas_cov_diag=meas_cov_diag,
        nu_ep_MHz=nu_ep_MHz,
        omega_ref=omega_ref,
        data_mode="nb",
        dm_process=dm_process,
        system_tag_by_epoch=system_tag_by_epoch,
        numeric_impl="numpy",
        tie_initial_spin_offsets=tie_initial_spin_offsets,
    )
    prepared = model.prepare(dict(params))

    F = np.asarray(prepared.F, dtype=NP_LONGDOUBLE_TYPE)
    Q = np.asarray(prepared.Q, dtype=NP_LONGDOUBLE_TYPE)
    B = np.asarray(prepared.B, dtype=NP_LONGDOUBLE_TYPE)
    x0 = np.asarray(prepared.x0, dtype=NP_LONGDOUBLE_TYPE)
    P0 = np.asarray(prepared.P0, dtype=NP_LONGDOUBLE_TYPE)
    H_padded = np.asarray(prepared.H, dtype=NP_LONGDOUBLE_TYPE)
    R_padded = np.asarray(prepared.R, dtype=NP_LONGDOUBLE_TYPE)
    obs_dims = np.asarray(prepared.obs_dim_by_epoch, dtype=np.int32)

    x_true = np.zeros((times.shape[0], model.n_states), dtype=NP_LONGDOUBLE_TYPE)
    x_true[0] = x0
    for epoch in range(1, times.shape[0]):
        proc = sample_gaussian_psd(rng, Q[epoch - 1])
        x_true[epoch] = F[epoch - 1] @ x_true[epoch - 1] + B[epoch - 1] + proc

    y_by_epoch: list[np.ndarray] = []
    H_by_epoch = _slice_padded_matrices(H_padded, obs_dims)
    R_by_epoch = unpack_padded_epochs(R_padded, obs_dims)
    meas_noise_by_epoch = [sample_gaussian_psd(rng, R_t) for R_t in R_by_epoch]
    for epoch, (H_t, meas) in enumerate(zip(H_by_epoch, meas_noise_by_epoch)):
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
        "meas_noise_by_epoch": meas_noise_by_epoch,
        "y_padded": np.asarray(prepared.y, dtype=NP_LONGDOUBLE_TYPE),
        "obs_dim_by_epoch": obs_dims,
    }
