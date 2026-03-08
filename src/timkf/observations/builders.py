from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import jax.numpy as jnp
import numpy as np

from .series import ObservationSeries
from timkf.constants import K_DM

# Placeholder variance for padded (invalid) channels in dense sampler tensors.
# These channels are inert via H=0 and y=0, so this value contributes only
# a parameter-independent constant to the likelihood while keeping S symmetric positive definite (SPD).
PADDED_R_DIAG = 1.0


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


@dataclass(frozen=True)
class PhaseDMObservationTemplate:
    """Static observation design for phase+DM measurements.

    This template stores all epoch-local structures that do not depend on sampled
    white-noise hyperparameters (EFAC/EQUAD/jitter), so they can be reused across
    repeated likelihood evaluations.
    """

    y_by_epoch: tuple[np.ndarray, ...]
    var_by_epoch: tuple[np.ndarray, ...]
    nu_by_epoch: tuple[np.ndarray, ...]
    H_by_epoch: tuple[np.ndarray, ...]
    y_dense: np.ndarray
    H_dense: np.ndarray
    var_dense: np.ndarray
    mask_dense: np.ndarray
    obs_dim_by_epoch: np.ndarray
    n_states: int


@dataclass(frozen=True)
class KFStaticPack:
    """Sampler-static tensors for functional KF log-density evaluation."""

    y: jnp.ndarray  # (T, M)
    H: jnp.ndarray  # (T, M, n_state)
    var_base: jnp.ndarray  # (T, M)
    mask: jnp.ndarray  # (T, M), 1=valid, 0=padded
    dt: jnp.ndarray  # (T-1,)
    n_state: int
    omega_ref: float
    pad_diag: float = PADDED_R_DIAG


def prepare_phase_dm_observation_template(
    data,
    measurement_cov_diag,
    nu_ep_MHz,
    *,
    omega_ref: float,
    n_states: int = 5,
    phase_state_index: int = 0,
    dm_state_index: int = 4,
) -> PhaseDMObservationTemplate:
    """Precompute static phase+DM observation structures once.

    The returned template supports both:
    - ragged reconstruction (for flexible/debug path), and
    - padded dense reconstruction (for sampler/JAX fixed-shape path).
    """
    y_by_epoch = _as_epoch_vectors(data)
    var_by_epoch = _broadcast_epoch_vectors(measurement_cov_diag, y_by_epoch)
    nu_by_epoch = _broadcast_epoch_vectors(nu_ep_MHz, y_by_epoch)

    H_by_epoch: list[np.ndarray] = []
    obs_dims: list[int] = []
    for y_i, nu_i in zip(y_by_epoch, nu_by_epoch):
        m_i = y_i.size
        obs_dims.append(m_i)
        beta = np.float64(omega_ref) * np.float64(K_DM) / (nu_i**2)
        H_i = np.zeros((m_i, n_states), dtype=np.float64)
        H_i[:, phase_state_index] = 1.0
        H_i[:, dm_state_index] = beta
        H_by_epoch.append(H_i)

    n_obs = len(y_by_epoch)
    m_max = max(obs_dims)
    y_dense = np.zeros((n_obs, m_max), dtype=np.float64)
    H_dense = np.zeros((n_obs, m_max, n_states), dtype=np.float64)
    var_dense = np.ones((n_obs, m_max), dtype=np.float64)
    mask_dense = np.zeros((n_obs, m_max), dtype=np.float64)
    for t, (y_t, h_t, v_t) in enumerate(zip(y_by_epoch, H_by_epoch, var_by_epoch)):
        m_t = y_t.size
        y_dense[t, :m_t] = y_t
        H_dense[t, :m_t, :] = h_t
        var_dense[t, :m_t] = v_t
        mask_dense[t, :m_t] = 1.0

    return PhaseDMObservationTemplate(
        y_by_epoch=tuple(np.asarray(v, dtype=np.float64) for v in y_by_epoch),
        var_by_epoch=tuple(np.asarray(v, dtype=np.float64) for v in var_by_epoch),
        nu_by_epoch=tuple(np.asarray(v, dtype=np.float64) for v in nu_by_epoch),
        H_by_epoch=tuple(np.asarray(v, dtype=np.float64) for v in H_by_epoch),
        y_dense=y_dense,
        H_dense=H_dense,
        var_dense=var_dense,
        mask_dense=mask_dense,
        obs_dim_by_epoch=np.asarray(obs_dims, dtype=np.int32),
        n_states=int(n_states),
    )


def make_phase_dm_static_pack(
    *,
    y_by_epoch,
    var_by_epoch,
    nu_by_epoch,
    dt,
    omega_ref: float,
    n_state: int = 5,
    phase_state_index: int = 0,
    dm_state_index: int = 4,
    pad_diag: float = PADDED_R_DIAG,
) -> KFStaticPack:
    """Create a fixed-shape static pack from ragged multiband data."""
    template = prepare_phase_dm_observation_template(
        y_by_epoch,
        var_by_epoch,
        nu_by_epoch,
        omega_ref=omega_ref,
        n_states=n_state,
        phase_state_index=phase_state_index,
        dm_state_index=dm_state_index,
    )
    dt_arr = jnp.asarray(dt, dtype=jnp.float64)
    if dt_arr.ndim != 1:
        raise ValueError(f"dt must be 1D, got shape {dt_arr.shape}")
    if dt_arr.shape[0] != template.y_dense.shape[0] - 1:
        raise ValueError(
            f"dt length must be n_obs-1 ({template.y_dense.shape[0] - 1}), got {dt_arr.shape[0]}"
        )
    return KFStaticPack(
        y=jnp.asarray(template.y_dense, dtype=jnp.float64),
        H=jnp.asarray(template.H_dense, dtype=jnp.float64),
        var_base=jnp.asarray(template.var_dense, dtype=jnp.float64),
        mask=jnp.asarray(template.mask_dense, dtype=jnp.float64),
        dt=dt_arr,
        n_state=int(n_state),
        omega_ref=float(omega_ref),
        pad_diag=float(pad_diag),
    )


def build_dense_R(
    *,
    var_base: jnp.ndarray,
    mask: jnp.ndarray,
    efac,
    equad,
    jitter,
    pad_diag: float,
) -> jnp.ndarray:
    """Materialize dense R from EFAC/EQUAD/jitter and static mask/variance."""
    efac_sq = jnp.asarray(efac, dtype=jnp.float64) ** 2
    equad_sq = jnp.asarray(equad, dtype=jnp.float64) ** 2
    jitter_sq = jnp.asarray(jitter, dtype=jnp.float64) ** 2
    r_diag_valid = (var_base + equad_sq) * efac_sq
    r_diag = r_diag_valid * mask + (1.0 - mask) * jnp.asarray(
        pad_diag, dtype=jnp.float64
    )
    m = r_diag.shape[1]
    eye_m = jnp.eye(m, dtype=jnp.float64)
    R = r_diag[:, :, None] * eye_m[None, :, :]
    R = R + jitter_sq * (mask[:, :, None] * mask[:, None, :])
    return R


def materialize_phase_dm_observation_series(
    template: PhaseDMObservationTemplate,
    *,
    efac: float,
    equad: float,
    jitter: float | None = None,
) -> ObservationSeries:
    """Build ragged ObservationSeries from a precomputed template and noise params."""
    R_by_epoch: list[np.ndarray] = []
    efac_sq = np.float64(efac) ** 2
    equad_sq = np.float64(equad) ** 2
    jitter_sq = None if jitter is None else np.float64(jitter) ** 2

    for v_t in template.var_by_epoch:
        r_diag = (v_t + equad_sq) * efac_sq
        R_t = np.diag(r_diag)
        if jitter_sq is not None:
            R_t = R_t + jitter_sq * np.ones((v_t.size, v_t.size), dtype=np.float64)
        R_by_epoch.append(R_t)

    return ObservationSeries.from_ragged(
        template.y_by_epoch, template.H_by_epoch, R_by_epoch
    )


def materialize_phase_dm_observation_dense(
    template: PhaseDMObservationTemplate,
    *,
    efac,
    equad,
    jitter=None,
    backend: str = "numpy",
):
    """Build fixed-shape dense (y, H, R) arrays for sampler-optimized paths.

    Invalid padded channels are masked by setting H=0 and y=0 in the template.
    Their R diagonal is fixed to ``PADDED_R_DIAG`` (finite positive constant),
    adding only a parameter-independent constant to log-likelihood.
    This is a numerical placeholder, not a physical noise model.
    """
    if backend not in {"numpy", "jax"}:
        raise ValueError("backend must be one of {'numpy', 'jax'}")

    if backend == "jax":
        import jax.numpy as xp
    else:
        xp = np

    mask = xp.asarray(template.mask_dense, dtype=xp.float64)
    var_dense = xp.asarray(template.var_dense, dtype=xp.float64)
    y_dense = xp.asarray(template.y_dense, dtype=xp.float64)
    H_dense = xp.asarray(template.H_dense, dtype=xp.float64)

    efac_sq = xp.asarray(efac, dtype=xp.float64) ** 2
    equad_sq = xp.asarray(equad, dtype=xp.float64) ** 2
    jitter_sq = (
        xp.asarray(0.0, dtype=xp.float64)
        if jitter is None
        else xp.asarray(jitter, dtype=xp.float64) ** 2
    )

    r_diag_valid = (var_dense + equad_sq) * efac_sq
    r_diag = r_diag_valid * mask + (1.0 - mask) * PADDED_R_DIAG
    m = int(template.y_dense.shape[1])
    eye_m = xp.eye(m, dtype=xp.float64)
    R_dense = r_diag[:, :, None] * eye_m[None, :, :]
    if jitter is not None:
        one = mask[:, :, None] * mask[:, None, :]
        R_dense = R_dense + jitter_sq * one

    return y_dense, H_dense, R_dense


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

    template = prepare_phase_dm_observation_template(
        data,
        measurement_cov_diag,
        nu_ep_MHz,
        omega_ref=omega_ref,
        n_states=n_states,
        phase_state_index=phase_state_index,
        dm_state_index=dm_state_index,
    )
    return materialize_phase_dm_observation_series(
        template,
        efac=efac,
        equad=equad,
        jitter=jitter,
    )
