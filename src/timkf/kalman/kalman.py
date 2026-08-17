"""Canonical JAX/x64 Kalman-filter interface."""

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp

from .numerics._kalman_jax import JaxKalmanFilterBasics


@dataclass(frozen=True)
class KFResult:
    loglike: Any
    x_filt: Any
    P_filt: Any
    x_pred: Any
    P_pred: Any
    innovation: Any
    innovation_covariance: Any
    kalman_gain: Any


@dataclass(frozen=True)
class PreparedKFInputs:
    """Immutable padded inputs for one physical parameter point.

    ``x0`` and ``P0`` are prior moments at the first observation epoch, so the
    first row of ``y`` contributes to the likelihood.  ``F``, ``B``, and ``Q``
    contain the ``n_obs - 1`` propagations between observation epochs.
    """

    y: Any
    H: Any
    R: Any
    F: Any
    B: Any
    Q: Any
    x0: Any
    P0: Any
    mask: Any
    obs_dim_by_epoch: Any

    @property
    def n_obs(self) -> int:
        return int(self.y.shape[0])

    @property
    def n_states(self) -> int:
        return int(self.H.shape[-1])

    @property
    def max_obs_dim(self) -> int:
        return int(self.y.shape[1])


class KalmanFilterStandard:
    """JAX/x64 padded Kalman filter fed by :class:`PreparedKFInputs`."""

    _ATTRS_TO_SET_DEVICE = ("F", "B", "Q", "x0", "P0", "y", "H", "R")

    def __init__(self, prepared: PreparedKFInputs):
        self._load_prepared(prepared)
        self._kf = JaxKalmanFilterBasics(self.n_states)

    def _load_prepared(self, prepared: PreparedKFInputs) -> None:
        if prepared.n_obs < 2:
            raise ValueError("Need at least 2 observation epochs")

        self.n_obs = prepared.n_obs
        self.n_states = prepared.n_states
        self.max_meas_states = prepared.max_obs_dim
        self.obs_dim_by_epoch = jnp.asarray(prepared.obs_dim_by_epoch, dtype=jnp.int32)
        n_steps = self.n_obs - 1

        self.y = self._cast_array(prepared.y).reshape(
            (self.n_obs, self.max_meas_states)
        )
        self.H = self._cast_array(prepared.H).reshape(
            (self.n_obs, self.max_meas_states, self.n_states)
        )
        self.R = self._cast_array(prepared.R).reshape(
            (self.n_obs, self.max_meas_states, self.max_meas_states)
        )
        self.F = self._cast_array(prepared.F).reshape(
            (n_steps, self.n_states, self.n_states)
        )
        self.B = self._cast_array(prepared.B).reshape((n_steps, self.n_states))
        self.Q = self._cast_array(prepared.Q).reshape(
            (n_steps, self.n_states, self.n_states)
        )
        self.x0 = self._cast_array(prepared.x0).reshape((self.n_states,))
        self.P0 = self._cast_array(prepared.P0).reshape((self.n_states, self.n_states))
        self.mask = self._cast_array(prepared.mask).reshape(
            (self.n_obs, self.max_meas_states)
        )

    @staticmethod
    def _cast_array(values):
        return jnp.asarray(values, dtype=jnp.float64)

    def get_likelihood(self, *, use_pkf: bool = False):
        """Return the likelihood of every realized observation epoch."""
        if use_pkf:
            lls, _, _, _, _ = self._kf.run_pkf_likelihood(
                Fs=self.F,
                Bs=self.B,
                Hs=self.H,
                Qs=self.Q,
                Rs=self.R,
                ys=self.y,
                x0=self.x0,
                P0=self.P0,
                obs_dim_by_epoch=self.obs_dim_by_epoch,
            )
        else:
            lls = self._kf.run_skf_likelihood(
                Fs=self.F,
                Bs=self.B,
                Hs=self.H,
                Qs=self.Q,
                Rs=self.R,
                ys=self.y,
                x0=self.x0,
                P0=self.P0,
                obs_dim_by_epoch=self.obs_dim_by_epoch,
            )
        return jnp.sum(lls)

    def get_states(self) -> KFResult:
        return self.run_skf()

    def run_skf(self) -> KFResult:
        (
            loglike,
            x_filt,
            P_filt,
            x_pred,
            P_pred,
            innov,
            innov_cov,
            kalman_gain,
        ) = self._kf.run_skf(
            Fs=self.F,
            Bs=self.B,
            Hs=self.H,
            Qs=self.Q,
            Rs=self.R,
            ys=self.y,
            x0=self.x0,
            P0=self.P0,
            obs_dim_by_epoch=self.obs_dim_by_epoch,
        )
        return KFResult(
            loglike=loglike,
            x_filt=x_filt,
            P_filt=P_filt,
            x_pred=x_pred,
            P_pred=P_pred,
            innovation=innov,
            innovation_covariance=innov_cov,
            kalman_gain=kalman_gain,
        )

    def run_pkf(self, device=None):
        """Return parallel-scan filtered state means and covariances."""
        set_device(self, device)
        return self._kf.run_pkf(
            Fs=self.F,
            Bs=self.B,
            Hs=self.H,
            Qs=self.Q,
            Rs=self.R,
            ys=self.y,
            x0=self.x0,
            P0=self.P0,
        )


def set_device(model, device):
    for attr in KalmanFilterStandard._ATTRS_TO_SET_DEVICE:
        setattr(model, attr, jax.device_put(getattr(model, attr), device=device))
