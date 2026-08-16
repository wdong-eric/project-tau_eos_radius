from dataclasses import dataclass
from typing import Any, Sequence

import jax.numpy as jnp
import numpy as np

from timkf import NP_LONGDOUBLE_TYPE
from timkf.constants import (
    DEFAULT_SYSTEM_TAG,
    K_DM,
    OBS_KIND_DM_ID,
    OBS_KIND_PHASE_ID,
    OBS_KIND_TIMING_ID,
    PADDED_R_DIAG,
)


def as_epoch_vectors(values, dtype=NP_LONGDOUBLE_TYPE) -> list[np.ndarray]:
    """Normalize epoch data into a list of 1D arrays."""
    if isinstance(values, (list, tuple)):
        return [np.asarray(v, dtype=dtype).reshape(-1) for v in values]

    arr = np.asarray(values, dtype=dtype)
    if arr.ndim == 1:
        return [arr[idx : idx + 1].copy() for idx in range(arr.shape[0])]
    if arr.ndim == 2:
        return [arr[idx].reshape(-1) for idx in range(arr.shape[0])]
    raise ValueError(f"Expected 1D/2D array or list-of-arrays, got shape {arr.shape}")


def _broadcast_epoch_vectors(
    values, template: Sequence[np.ndarray], dtype=NP_LONGDOUBLE_TYPE
) -> list[np.ndarray]:
    vecs = as_epoch_vectors(values, dtype=dtype)
    if len(vecs) != len(template):
        raise ValueError("Per-epoch inputs must match number of epochs")

    out: list[np.ndarray] = []
    for idx, (vec, target) in enumerate(zip(vecs, template)):
        # Allow one scalar per epoch to stand in for "same value on every row"
        # while still rejecting accidental mismatched vector lengths.
        if vec.size == 1 and target.size > 1:
            vec = np.full(target.shape, vec.reshape(-1)[0], dtype=dtype)
        else:
            vec = vec.astype(dtype, copy=False)
        if vec.shape != target.shape:
            raise ValueError(
                f"Epoch {idx}: expected shape {target.shape}, got {vec.shape}"
            )
        out.append(vec)
    return out


def _normalize_system_tag_epoch_vectors(
    system_tag_by_epoch,
    template: Sequence[np.ndarray],
) -> list[np.ndarray]:
    if system_tag_by_epoch is None:
        raise ValueError(
            "system_tag_by_epoch is required. Provide explicit per-row system tags, "
            f"or pass explicit '{DEFAULT_SYSTEM_TAG}' tags if pooled noise is intended."
        )

    raw = _broadcast_epoch_vectors(system_tag_by_epoch, template, dtype=object)
    out: list[np.ndarray] = []
    for vec in raw:
        # Keep system tags row-aligned with the observation vectors so later
        # noise lookups can stay entirely in padded index space.
        normalized = [str(v).strip() for v in vec]
        if any(not value for value in normalized):
            raise ValueError(
                "system_tag_by_epoch cannot contain empty tags. "
                f"Pass explicit '{DEFAULT_SYSTEM_TAG}' tags if pooled noise is intended."
            )
        out.append(np.asarray(normalized, dtype=object).reshape(vec.shape))
    return out


def _encode_system_vectors(
    system_vectors: Sequence[np.ndarray],
) -> tuple[tuple[str, ...], dict[str, int]]:
    ordered: dict[str, None] = {}
    for vec in system_vectors:
        for value in np.asarray(vec, dtype=object).reshape(-1):
            key = str(value).strip()
            if not key:
                raise ValueError("System tags must be explicit and non-empty.")
            ordered.setdefault(key, None)
    # Preserve first-seen order so parameter names stay stable across repeated loads.
    system_tags_unique = tuple(ordered)
    return system_tags_unique, {key: idx for idx, key in enumerate(system_tags_unique)}


def _get_backend_namespace(backend: str):
    if backend not in {"numpy", "jax"}:
        raise ValueError("backend must be one of {'numpy', 'jax'}")
    return jnp if backend == "jax" else np


def beta_dm_from_nu(nu_mhz: np.ndarray, omega_ref: float):
    return NP_LONGDOUBLE_TYPE(omega_ref) * NP_LONGDOUBLE_TYPE(K_DM) / (nu_mhz**2)


@dataclass(frozen=True)
class PhaseDMObservationPaddedCache:
    """Padded observation template shared across parameter evaluations."""

    backend: str
    data_mode: str
    y_padded: np.ndarray
    H_padded: np.ndarray
    var_padded: np.ndarray
    mask_padded: np.ndarray
    obs_kind_padded: np.ndarray
    system_index_padded: np.ndarray
    obs_dim_by_epoch: np.ndarray
    nu_by_epoch: tuple[np.ndarray, ...]
    system_tags_unique: tuple[str, ...]
    n_states: int
    eye_m: Any
    mask_outer: Any
    pad_diag: float = PADDED_R_DIAG


def _finalize_padded_cache(
    *,
    backend: str,
    data_mode: str,
    y_padded: np.ndarray,
    H_padded: np.ndarray,
    var_padded: np.ndarray,
    mask_padded: np.ndarray,
    obs_kind_padded: np.ndarray,
    system_index_padded: np.ndarray,
    obs_dim_by_epoch: np.ndarray,
    nu_by_epoch: Sequence[np.ndarray],
    system_tags_unique: tuple[str, ...],
    n_states: int,
) -> PhaseDMObservationPaddedCache:
    xp = _get_backend_namespace(backend)
    mask_padded_xp = xp.asarray(mask_padded, dtype=xp.float64)
    m = int(y_padded.shape[1])
    return PhaseDMObservationPaddedCache(
        data_mode=data_mode,
        y_padded=xp.asarray(y_padded, dtype=xp.float64),
        H_padded=xp.asarray(H_padded, dtype=xp.float64),
        var_padded=xp.asarray(var_padded, dtype=xp.float64),
        mask_padded=mask_padded_xp,
        obs_kind_padded=xp.asarray(obs_kind_padded, dtype=xp.int32),
        system_index_padded=xp.asarray(system_index_padded, dtype=xp.int32),
        obs_dim_by_epoch=np.asarray(obs_dim_by_epoch, dtype=np.int32),
        nu_by_epoch=tuple(xp.asarray(v, dtype=xp.float64) for v in nu_by_epoch),
        system_tags_unique=system_tags_unique,
        n_states=int(n_states),
        mask_outer=mask_padded_xp[:, :, None] * mask_padded_xp[:, None, :],
        eye_m=xp.eye(m, dtype=xp.float64),
        pad_diag=xp.asarray(PADDED_R_DIAG, dtype=xp.float64),
        backend=backend,
    )


def prepare_phase_dm_observation_padded_cache_nb(
    data,
    meas_cov_diag,
    nu_ep_MHz,
    system_tag=None,
    *,
    backend: str = "jax",
    omega_ref: float,
    n_states: int = 5,
    phase_state_index: int = 0,
    dm_state_index: int = 4,
) -> PhaseDMObservationPaddedCache:
    """Precompute padded narrowband observation tensors from ragged epoch inputs."""
    y_by_epoch = as_epoch_vectors(data)
    if not y_by_epoch:
        raise ValueError("Observation data cannot be empty")

    var_by_epoch = _broadcast_epoch_vectors(meas_cov_diag, y_by_epoch)
    nu_by_epoch = _broadcast_epoch_vectors(nu_ep_MHz, y_by_epoch)
    system_tags_by_epoch = _normalize_system_tag_epoch_vectors(system_tag, y_by_epoch)
    system_tags_unique, key_to_index = _encode_system_vectors(system_tags_by_epoch)

    n_obs = len(y_by_epoch)
    obs_dim_by_epoch = np.asarray([y.size for y in y_by_epoch], dtype=np.int32)
    m_max = int(obs_dim_by_epoch.max())

    # All epochs share one padded representation so the Kalman code can
    # stay vectorized even when each epoch has a different number of channels.
    y_padded = np.zeros((n_obs, m_max), dtype=NP_LONGDOUBLE_TYPE)
    H_padded = np.zeros((n_obs, m_max, n_states), dtype=NP_LONGDOUBLE_TYPE)
    var_padded = np.full((n_obs, m_max), PADDED_R_DIAG, dtype=NP_LONGDOUBLE_TYPE)
    mask_padded = np.zeros((n_obs, m_max), dtype=NP_LONGDOUBLE_TYPE)
    obs_kind_padded = np.full((n_obs, m_max), OBS_KIND_PHASE_ID, dtype=np.int8)
    system_index_padded = np.zeros((n_obs, m_max), dtype=np.int32)

    for epoch, (y_t, var_t, nu_t, system_t) in enumerate(
        zip(y_by_epoch, var_by_epoch, nu_by_epoch, system_tags_by_epoch)
    ):
        m_t = y_t.size
        # Narrowband rows are all phase residuals, so the only chromatic coupling
        # is the usual beta(nu) coefficient in front of the latent DM state.
        beta = beta_dm_from_nu(nu_t, omega_ref=omega_ref)
        system_idx = np.asarray(
            [key_to_index[str(v).strip()] for v in system_t],
            dtype=np.int32,
        )

        y_padded[epoch, :m_t] = y_t
        var_padded[epoch, :m_t] = var_t
        mask_padded[epoch, :m_t] = 1.0
        H_padded[epoch, :m_t, phase_state_index] = 1.0
        H_padded[epoch, :m_t, dm_state_index] = beta
        system_index_padded[epoch, :m_t] = system_idx

    return _finalize_padded_cache(
        backend=backend,
        data_mode="nb",
        y_padded=y_padded,
        H_padded=H_padded,
        var_padded=var_padded,
        mask_padded=mask_padded,
        obs_kind_padded=obs_kind_padded,
        system_index_padded=system_index_padded,
        obs_dim_by_epoch=obs_dim_by_epoch,
        nu_by_epoch=nu_by_epoch,
        system_tags_unique=system_tags_unique,
        n_states=n_states,
    )


def prepare_phase_observation_padded_cache(
    data,
    meas_cov_diag,
    system_tag=None,
    *,
    backend: str = "jax",
    n_states: int = 2,
    phase_state_index: int = 0,
) -> PhaseDMObservationPaddedCache:
    """Precompute padded phase-only observation tensors from epoch inputs."""
    y_by_epoch = as_epoch_vectors(data)
    if not y_by_epoch:
        raise ValueError("Observation data cannot be empty")

    var_by_epoch = _broadcast_epoch_vectors(meas_cov_diag, y_by_epoch)
    system_tags_by_epoch = _normalize_system_tag_epoch_vectors(
        system_tag, y_by_epoch
    )
    system_tags_unique, key_to_index = _encode_system_vectors(system_tags_by_epoch)

    n_obs = len(y_by_epoch)
    obs_dim_by_epoch = np.asarray([y.size for y in y_by_epoch], dtype=np.int32)
    m_max = int(obs_dim_by_epoch.max())

    y_padded = np.zeros((n_obs, m_max), dtype=NP_LONGDOUBLE_TYPE)
    H_padded = np.zeros((n_obs, m_max, n_states), dtype=NP_LONGDOUBLE_TYPE)
    var_padded = np.full((n_obs, m_max), PADDED_R_DIAG, dtype=NP_LONGDOUBLE_TYPE)
    mask_padded = np.zeros((n_obs, m_max), dtype=NP_LONGDOUBLE_TYPE)
    obs_kind_padded = np.full((n_obs, m_max), OBS_KIND_PHASE_ID, dtype=np.int8)
    system_index_padded = np.zeros((n_obs, m_max), dtype=np.int32)

    for epoch, (y_t, var_t, system_t) in enumerate(
        zip(y_by_epoch, var_by_epoch, system_tags_by_epoch)
    ):
        m_t = y_t.size
        system_idx = np.asarray(
            [key_to_index[str(v).strip()] for v in system_t],
            dtype=np.int32,
        )

        y_padded[epoch, :m_t] = y_t
        var_padded[epoch, :m_t] = var_t
        mask_padded[epoch, :m_t] = 1.0
        H_padded[epoch, :m_t, phase_state_index] = 1.0
        system_index_padded[epoch, :m_t] = system_idx

    nu_by_epoch = tuple(
        np.empty(0, dtype=NP_LONGDOUBLE_TYPE) for _ in range(n_obs)
    )
    return _finalize_padded_cache(
        backend=backend,
        data_mode="phase",
        y_padded=y_padded,
        H_padded=H_padded,
        var_padded=var_padded,
        mask_padded=mask_padded,
        obs_kind_padded=obs_kind_padded,
        system_index_padded=system_index_padded,
        obs_dim_by_epoch=obs_dim_by_epoch,
        nu_by_epoch=nu_by_epoch,
        system_tags_unique=system_tags_unique,
        n_states=n_states,
    )


def prepare_timing_observation_padded_cache(
    residual_s,
    measurement_variance_s2,
    omega_ref_rad_s,
    system_tag=None,
    *,
    backend: str = "jax",
    n_states: int,
    phase_state_index: int = 0,
) -> PhaseDMObservationPaddedCache:
    """Precompute padded seconds-facing timing-observation tensors.

    The latent phase convention is ``delta_phi = phi - phi_ref`` in radians,
    while public timing residuals are in seconds.  Each realized row therefore
    uses ``H_phase = -1 / omega_ref``.  Measurement variances are supplied in
    seconds squared and are not modified by backend-noise parameters here.
    """
    if int(n_states) != n_states or int(n_states) <= 0:
        raise ValueError("n_states must be a positive integer")
    n_states = int(n_states)
    if int(phase_state_index) != phase_state_index or not (
        0 <= int(phase_state_index) < n_states
    ):
        raise ValueError("phase_state_index must identify a valid state column")
    phase_state_index = int(phase_state_index)

    y_by_epoch = as_epoch_vectors(residual_s)
    if not y_by_epoch:
        raise ValueError("Timing residual data cannot be empty")
    if any(y_t.size == 0 for y_t in y_by_epoch):
        raise ValueError("Each timing epoch must contain at least one realized row")

    variance_is_scalar = not isinstance(
        measurement_variance_s2, (list, tuple)
    ) and np.asarray(measurement_variance_s2).ndim == 0
    if variance_is_scalar:
        variance_value = np.asarray(measurement_variance_s2).item()
        var_by_epoch = [
            np.full(y_t.shape, variance_value, dtype=NP_LONGDOUBLE_TYPE)
            for y_t in y_by_epoch
        ]
    else:
        var_by_epoch = _broadcast_epoch_vectors(
            measurement_variance_s2, y_by_epoch
        )

    omega_is_scalar = not isinstance(omega_ref_rad_s, (list, tuple)) and np.asarray(
        omega_ref_rad_s
    ).ndim == 0
    if omega_is_scalar:
        omega_value = np.asarray(omega_ref_rad_s).item()
        omega_by_epoch = [
            np.full(y_t.shape, omega_value, dtype=NP_LONGDOUBLE_TYPE)
            for y_t in y_by_epoch
        ]
    else:
        omega_by_epoch = _broadcast_epoch_vectors(omega_ref_rad_s, y_by_epoch)
    if system_tag is None:
        system_tags_by_epoch = [
            np.full(y_t.shape, DEFAULT_SYSTEM_TAG, dtype=object)
            for y_t in y_by_epoch
        ]
    else:
        system_tags_by_epoch = _normalize_system_tag_epoch_vectors(
            system_tag, y_by_epoch
        )
    system_tags_unique, key_to_index = _encode_system_vectors(system_tags_by_epoch)

    for epoch, (y_t, var_t, omega_t) in enumerate(
        zip(y_by_epoch, var_by_epoch, omega_by_epoch)
    ):
        if not np.all(np.isfinite(y_t)):
            raise ValueError(f"Epoch {epoch}: residual_s must be finite")
        if not np.all(np.isfinite(var_t)) or np.any(var_t <= 0):
            raise ValueError(
                f"Epoch {epoch}: measurement_variance_s2 must be finite and positive"
            )
        if not np.all(np.isfinite(omega_t)) or np.any(omega_t <= 0):
            raise ValueError(
                f"Epoch {epoch}: omega_ref_rad_s must be finite and positive"
            )

    n_obs = len(y_by_epoch)
    obs_dim_by_epoch = np.asarray([y.size for y in y_by_epoch], dtype=np.int32)
    m_max = int(obs_dim_by_epoch.max())
    y_padded = np.zeros((n_obs, m_max), dtype=NP_LONGDOUBLE_TYPE)
    H_padded = np.zeros((n_obs, m_max, n_states), dtype=NP_LONGDOUBLE_TYPE)
    var_padded = np.full((n_obs, m_max), PADDED_R_DIAG, dtype=NP_LONGDOUBLE_TYPE)
    mask_padded = np.zeros((n_obs, m_max), dtype=NP_LONGDOUBLE_TYPE)
    obs_kind_padded = np.full(
        (n_obs, m_max), OBS_KIND_TIMING_ID, dtype=np.int8
    )
    system_index_padded = np.zeros((n_obs, m_max), dtype=np.int32)

    for epoch, (y_t, var_t, omega_t, system_t) in enumerate(
        zip(y_by_epoch, var_by_epoch, omega_by_epoch, system_tags_by_epoch)
    ):
        m_t = y_t.size
        system_idx = np.asarray(
            [key_to_index[str(v).strip()] for v in system_t], dtype=np.int32
        )
        y_padded[epoch, :m_t] = y_t
        var_padded[epoch, :m_t] = var_t
        mask_padded[epoch, :m_t] = 1.0
        H_padded[epoch, :m_t, phase_state_index] = -1.0 / omega_t
        system_index_padded[epoch, :m_t] = system_idx

    nu_by_epoch = tuple(
        np.empty(0, dtype=NP_LONGDOUBLE_TYPE) for _ in range(n_obs)
    )
    return _finalize_padded_cache(
        backend=backend,
        data_mode="timing",
        y_padded=y_padded,
        H_padded=H_padded,
        var_padded=var_padded,
        mask_padded=mask_padded,
        obs_kind_padded=obs_kind_padded,
        system_index_padded=system_index_padded,
        obs_dim_by_epoch=obs_dim_by_epoch,
        nu_by_epoch=nu_by_epoch,
        system_tags_unique=system_tags_unique,
        n_states=n_states,
    )


def prepare_phase_dm_observation_padded_cache_wb(
    phase_residual,
    var_phase,
    dm_residual,
    var_dm,
    nu_ep_MHz,
    system_tag,
    *,
    backend: str = "jax",
    omega_ref: float,
    n_states: int = 5,
    phase_state_index: int = 0,
    dm_state_index: int = 4,
) -> PhaseDMObservationPaddedCache:
    """Precompute padded wideband observation tensors from TOA-native inputs."""
    if system_tag is None:
        raise ValueError(
            "system_tag is required for wideband observations. "
            f"Pass explicit '{DEFAULT_SYSTEM_TAG}' tags if pooled noise is intended."
        )
    phase = np.asarray(phase_residual, dtype=NP_LONGDOUBLE_TYPE).reshape(-1)
    phase_var = np.asarray(var_phase, dtype=NP_LONGDOUBLE_TYPE).reshape(-1)
    dm = np.asarray(dm_residual, dtype=NP_LONGDOUBLE_TYPE).reshape(-1)
    dm_var = np.asarray(var_dm, dtype=NP_LONGDOUBLE_TYPE).reshape(-1)
    nu = np.asarray(nu_ep_MHz, dtype=NP_LONGDOUBLE_TYPE).reshape(-1)
    system_tags = np.asarray(system_tag, dtype=object).reshape(-1)

    n_obs = phase.shape[0]
    if n_obs == 0:
        raise ValueError("Wideband observation data cannot be empty")
    if not (
        phase_var.shape[0]
        == dm.shape[0]
        == dm_var.shape[0]
        == nu.shape[0]
        == system_tags.shape[0]
        == n_obs
    ):
        raise ValueError("Wideband TOA inputs must share the same length")

    system_tags = np.asarray([str(v).strip() for v in system_tags], dtype=object)
    if np.any(system_tags == ""):
        raise ValueError(
            "Wideband system_tag values must be explicit and non-empty. "
            f"Pass explicit '{DEFAULT_SYSTEM_TAG}' tags if pooled noise is intended."
        )
    system_tags_unique, key_to_index = _encode_system_vectors((system_tags,))
    system_idx = np.asarray([key_to_index[str(v)] for v in system_tags], dtype=np.int32)

    y_padded = np.zeros((n_obs, 2), dtype=NP_LONGDOUBLE_TYPE)
    H_padded = np.zeros((n_obs, 2, n_states), dtype=NP_LONGDOUBLE_TYPE)
    var_padded = np.full((n_obs, 2), PADDED_R_DIAG, dtype=NP_LONGDOUBLE_TYPE)
    mask_padded = np.ones((n_obs, 2), dtype=NP_LONGDOUBLE_TYPE)
    obs_kind_padded = np.empty((n_obs, 2), dtype=np.int8)
    system_index_padded = np.repeat(system_idx[:, None], 2, axis=1)
    obs_dim_by_epoch = np.full(n_obs, 2, dtype=np.int32)

    # Wideband TOAs become fixed [phase, DM] blocks, which removes the need for
    # parity-based interpretation elsewhere in the pipeline.
    beta = beta_dm_from_nu(nu, omega_ref=omega_ref)
    y_padded[:, 0] = phase
    y_padded[:, 1] = dm
    var_padded[:, 0] = phase_var
    var_padded[:, 1] = dm_var
    H_padded[:, 0, phase_state_index] = 1.0
    H_padded[:, 0, dm_state_index] = beta
    H_padded[:, 1, dm_state_index] = 1.0
    obs_kind_padded[:, 0] = OBS_KIND_PHASE_ID
    obs_kind_padded[:, 1] = OBS_KIND_DM_ID

    nu_by_epoch = tuple(
        np.asarray([nu_i, nu_i], dtype=NP_LONGDOUBLE_TYPE) for nu_i in nu
    )
    return _finalize_padded_cache(
        backend=backend,
        data_mode="wb",
        y_padded=y_padded,
        H_padded=H_padded,
        var_padded=var_padded,
        mask_padded=mask_padded,
        obs_kind_padded=obs_kind_padded,
        system_index_padded=system_index_padded,
        obs_dim_by_epoch=obs_dim_by_epoch,
        nu_by_epoch=nu_by_epoch,
        system_tags_unique=system_tags_unique,
        n_states=n_states,
    )


def materialize_R_padded(
    cache: PhaseDMObservationPaddedCache,
    *,
    efac,
    equad,
    jitter=None,
):
    xp = _get_backend_namespace(cache.backend)
    efac_sq = xp.asarray(efac, dtype=xp.float64) ** 2
    equad_sq = xp.asarray(equad, dtype=xp.float64) ** 2
    jitter_sq = (
        xp.asarray(0.0, dtype=xp.float64)
        if jitter is None
        else xp.asarray(jitter, dtype=xp.float64) ** 2
    )
    if getattr(jitter_sq, "ndim", 0) == 2:
        jitter_sq = jitter_sq[:, :, None]

    valid_diag = (cache.var_padded + equad_sq) * efac_sq
    r_diag = valid_diag * cache.mask_padded + (1.0 - cache.mask_padded) * cache.pad_diag
    R_padded = r_diag[:, :, None] * cache.eye_m[None, :, :]
    # add jitter. Note jitter_sq=0.0 if jitter is None
    R_padded = R_padded + jitter_sq * cache.mask_outer
    return R_padded


def unpack_padded_epochs(values, obs_dim_by_epoch) -> list[np.ndarray]:
    """Recover per-epoch valid slices from a padded tensor."""
    arr = np.asarray(values)
    dims = np.asarray(obs_dim_by_epoch, dtype=np.int32)
    if arr.ndim == 2:
        return [
            np.asarray(arr[epoch, :m_t], dtype=NP_LONGDOUBLE_TYPE)
            for epoch, m_t in enumerate(dims)
        ]
    if arr.ndim == 3:
        if arr.shape[1] == arr.shape[2]:
            return [
                np.asarray(arr[epoch, :m_t, :m_t], dtype=NP_LONGDOUBLE_TYPE)
                for epoch, m_t in enumerate(dims)
            ]
        return [
            np.asarray(arr[epoch, :m_t, :], dtype=NP_LONGDOUBLE_TYPE)
            for epoch, m_t in enumerate(dims)
        ]
    raise ValueError(f"Expected 2D or 3D padded tensor, got ndim={arr.ndim}")
