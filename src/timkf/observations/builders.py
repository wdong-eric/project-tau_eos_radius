from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import jax.numpy as jnp
import numpy as np

from timkf.constants import K_DM

# Placeholder variance for padded (invalid) channels in dense sampler tensors.
# These channels are inert via H=0 and y=0, so this value contributes only
# a parameter-independent constant to the likelihood while keeping S symmetric positive definite (SPD).
PADDED_R_DIAG = 1.0


def as_epoch_vectors(values) -> list[np.ndarray]:
    """Normalize epoch data into a list of 1D float64 arrays."""
    if isinstance(values, (list, tuple)):
        return [np.asarray(v, dtype=np.float64).reshape(-1) for v in values]

    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 1:
        return [np.asarray([v], dtype=np.float64) for v in arr]
    if arr.ndim == 2:
        return [arr[idx].reshape(-1) for idx in range(arr.shape[0])]
    raise ValueError(f"Expected 1D/2D array or list-of-arrays, got shape {arr.shape}")


def _broadcast_epoch_vectors(
    values, template: Sequence[np.ndarray]
) -> list[np.ndarray]:
    vecs = as_epoch_vectors(values)
    if len(vecs) != len(template):
        raise ValueError("Per-epoch inputs must match number of epochs")

    out: list[np.ndarray] = []
    for idx, (vec, target) in enumerate(zip(vecs, template)):
        if vec.size == 1 and target.size > 1:
            out.append(np.full(target.shape, float(vec[0]), dtype=np.float64))
            continue
        if vec.shape != target.shape:
            raise ValueError(
                f"Epoch {idx}: expected shape {target.shape}, got {vec.shape}"
            )
        out.append(vec.astype(np.float64, copy=False))
    return out


@dataclass(frozen=True)
class PhaseDMObservationDenseCache:
    """Dense observation template shared across parameter evaluations."""

    backend: str
    y_dense: np.ndarray
    H_dense: np.ndarray
    var_dense: np.ndarray
    mask_dense: np.ndarray
    obs_dim_by_epoch: np.ndarray
    nu_by_epoch: tuple[np.ndarray, ...]
    n_states: int
    eye_m: Any
    mask_outer: Any
    pad_diag: float = PADDED_R_DIAG


def prepare_phase_dm_observation_dense_cache(
    data,
    measurement_cov_diag,
    nu_ep_MHz,
    *,
    backend: str = "jax",
    omega_ref: float,
    n_states: int = 5,
    phase_state_index: int = 0,
    dm_state_index: int = 4,
) -> PhaseDMObservationDenseCache:
    """Precompute dense observation tensors once from epoch-local inputs."""
    y_by_epoch = as_epoch_vectors(data)
    if not y_by_epoch:
        raise ValueError("Observation data cannot be empty")
    var_by_epoch = _broadcast_epoch_vectors(measurement_cov_diag, y_by_epoch)
    nu_by_epoch = _broadcast_epoch_vectors(nu_ep_MHz, y_by_epoch)

    n_obs = len(y_by_epoch)
    obs_dim_by_epoch = np.asarray([y.size for y in y_by_epoch], dtype=np.int32)
    m_max = int(obs_dim_by_epoch.max())

    y_dense = np.zeros((n_obs, m_max), dtype=np.float64)
    H_dense = np.zeros((n_obs, m_max, n_states), dtype=np.float64)
    var_dense = np.full((n_obs, m_max), PADDED_R_DIAG, dtype=np.float64)
    mask_dense = np.zeros((n_obs, m_max), dtype=np.float64)

    for epoch, (y_t, var_t, nu_t) in enumerate(
        zip(y_by_epoch, var_by_epoch, nu_by_epoch)
    ):
        m_t = y_t.size
        beta = np.float64(omega_ref) * np.float64(K_DM) / (nu_t**2)
        y_dense[epoch, :m_t] = y_t
        var_dense[epoch, :m_t] = var_t
        mask_dense[epoch, :m_t] = 1.0
        H_dense[epoch, :m_t, phase_state_index] = 1.0
        H_dense[epoch, :m_t, dm_state_index] = beta

    m = int(y_dense.shape[1])
    if backend not in {"numpy", "jax"}:
        raise ValueError("backend must be one of {'numpy', 'jax'}")
    xp = jnp if backend == "jax" else np

    mask_dense = xp.asarray(mask_dense, dtype=xp.float64)
    return PhaseDMObservationDenseCache(
        y_dense=xp.asarray(y_dense, dtype=xp.float64),
        H_dense=xp.asarray(H_dense, dtype=xp.float64),
        var_dense=xp.asarray(var_dense, dtype=xp.float64),
        mask_dense=mask_dense,
        obs_dim_by_epoch=obs_dim_by_epoch,
        nu_by_epoch=tuple(xp.asarray(v, dtype=xp.float64) for v in nu_by_epoch),
        n_states=int(n_states),
        mask_outer=mask_dense[:, :, None] * mask_dense[:, None, :],
        eye_m=xp.eye(m, dtype=xp.float64),
        pad_diag=PADDED_R_DIAG,
        backend=backend,
    )


def materialize_R_dense(
    cache: PhaseDMObservationDenseCache,
    *,
    efac,
    equad,
    jitter=None,
):
    xp = jnp if cache.backend == "jax" else np
    efac_sq = xp.asarray(efac, dtype=xp.float64) ** 2
    equad_sq = xp.asarray(equad, dtype=xp.float64) ** 2
    jitter_sq = (
        xp.asarray(0.0, dtype=xp.float64)
        if jitter is None
        else xp.asarray(jitter, dtype=xp.float64) ** 2
    )

    valid_diag = (cache.var_dense + equad_sq) * efac_sq
    r_diag = valid_diag * cache.mask_dense + (1.0 - cache.mask_dense) * xp.asarray(
        cache.pad_diag, dtype=xp.float64
    )
    R_dense = r_diag[:, :, None] * cache.eye_m[None, :, :]
    if jitter is not None:
        R_dense = R_dense + jitter_sq * cache.mask_outer
    return R_dense


def unpack_dense_epochs(values, obs_dim_by_epoch) -> list[np.ndarray]:
    """Recover per-epoch valid slices from a padded dense tensor."""
    arr = np.asarray(values)
    dims = np.asarray(obs_dim_by_epoch, dtype=np.int32)
    out: list[np.ndarray] = []
    for epoch, m_t in enumerate(dims):
        if arr.ndim == 2:
            out.append(np.asarray(arr[epoch, :m_t], dtype=np.float64))
        elif arr.ndim == 3:
            if arr.shape[1] == arr.shape[2]:
                out.append(np.asarray(arr[epoch, :m_t, :m_t], dtype=np.float64))
            else:
                out.append(np.asarray(arr[epoch, :m_t, :], dtype=np.float64))
        else:
            raise ValueError(f"Expected 2D or 3D dense tensor, got ndim={arr.ndim}")
    return out
