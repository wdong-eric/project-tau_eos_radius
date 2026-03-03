from __future__ import annotations

from typing import Sequence

import numpy as np

from .series import ObservationSeries
from timkf.constants import K_DM


def _as_epoch_vectors(values) -> list[np.ndarray]:
    """Normalize mixed input forms into ``list[(m_t,)]`` epoch vectors."""
    if isinstance(values, (list, tuple)):
        return [np.asarray(v, dtype=np.float64).reshape(-1) for v in values]

    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 1:
        return [np.asarray([v], dtype=np.float64) for v in arr]
    if arr.ndim == 2:
        print(
            "Warning: interpreting 2D array as list of epoch vectors; ensure this is intended"
        )
        return [arr[i].reshape(-1) for i in range(arr.shape[0])]
    raise ValueError(f"Expected 1D/2D array or list-of-arrays, got shape {arr.shape}")


def _broadcast_epoch_vectors(
    values, template: Sequence[np.ndarray]
) -> list[np.ndarray]:
    """Broadcast scalar/per-epoch inputs onto a ragged epoch template."""
    vecs = _as_epoch_vectors(values)
    if len(vecs) != len(template):
        raise ValueError("Per-epoch inputs must match number of epochs")

    out: list[np.ndarray] = []
    for i, (v, t) in enumerate(zip(vecs, template)):
        if v.size == 1 and t.size > 1:
            out.append(np.full(t.shape, float(v[0]), dtype=np.float64))
            continue
        if v.shape != t.shape:
            raise ValueError(
                f"Epoch {i}: expected shape {t.shape}, got {v.shape} for broadcasted input"
            )
        out.append(v.astype(np.float64, copy=False))
    return out


def build_phase_dm_observation_series(
    data,
    measurement_cov_diag,
    nu_ep_MHz,
    *,
    omega_ref: float,
    efac: float,
    equad: float,
    jitter: float | None = None,
    n_states: int = 5,
    phase_state_index: int = 0,
    dm_state_index: int = 4,
) -> ObservationSeries:
    """Build epoch-local multiband observations for joint phase+DM filtering.

    Each epoch can carry a different number of channels.
    """

    y_by_epoch = _as_epoch_vectors(data)
    var_by_epoch = _broadcast_epoch_vectors(measurement_cov_diag, y_by_epoch)
    nu_by_epoch = _broadcast_epoch_vectors(nu_ep_MHz, y_by_epoch)

    H_by_epoch: list[np.ndarray] = []
    R_by_epoch: list[np.ndarray] = []

    for y_i, var_i, nu_i in zip(y_by_epoch, var_by_epoch, nu_by_epoch):
        m_i = y_i.size

        # White-noise correction per channel:
        #   sigma_i^2 -> EFAC^2 * (sigma_i^2 + EQUAD^2)
        r_diag = (var_i + equad**2) * (efac**2)
        R_i = np.diag(r_diag)
        if jitter is not None:
            # Within-epoch jitter term (added across all channels):
            #   R_i -> R_i + JITTER^2
            R_i = R_i + np.float64(jitter) * np.ones((m_i, m_i), dtype=np.float64)

        # Phase + phase delay caused by DM (first-order in spin frequency):
        #   y = phi_c + (Omega_ref * K_DM / nu^2) * DM + other noises
        beta = np.float64(omega_ref) * np.float64(K_DM) / (nu_i**2)
        H_i = np.zeros((m_i, n_states), dtype=np.float64)
        H_i[:, phase_state_index] = 1.0
        H_i[:, dm_state_index] = beta

        H_by_epoch.append(H_i)
        R_by_epoch.append(R_i)

    return ObservationSeries.from_ragged(y_by_epoch, H_by_epoch, R_by_epoch)
