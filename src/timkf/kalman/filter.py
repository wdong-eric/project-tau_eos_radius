"""Canonical JAX/x64 Kalman-filter interface."""

from dataclasses import dataclass
from typing import Any

import jax.numpy as jnp
import numpy as np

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
    """Padded inputs for one physical parameter point.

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

    def __init__(self, kf_inputs: PreparedKFInputs):
        self._load_kf_inputs(kf_inputs)
        self._kf = JaxKalmanFilterBasics(self.n_states)

    def _load_kf_inputs(self, kf_inputs: PreparedKFInputs) -> None:
        y_shape = np.shape(kf_inputs.y)
        H_shape = np.shape(kf_inputs.H)
        if len(y_shape) != 2 or len(H_shape) != 3:
            raise ValueError("KF inputs y and H must be rank 2 and 3, respectively")
        n_obs, max_obs_dim = y_shape
        n_states = H_shape[-1]
        if n_obs < 2:
            raise ValueError("Need at least 2 observation epochs")
        if max_obs_dim < 1 or n_states < 1:
            raise ValueError(
                "KF state and padded observation dimensions must be positive"
            )

        expected_shapes = {
            "H": (n_obs, max_obs_dim, n_states),
            "R": (n_obs, max_obs_dim, max_obs_dim),
            "F": (n_obs - 1, n_states, n_states),
            "B": (n_obs - 1, n_states),
            "Q": (n_obs - 1, n_states, n_states),
            "x0": (n_states,),
            "P0": (n_states, n_states),
            "obs_dim_by_epoch": (n_obs,),
        }
        for name, expected in expected_shapes.items():
            if np.shape(getattr(kf_inputs, name)) != expected:
                raise ValueError(f"KF input {name} must have shape {expected}")
        obs_dim_by_epoch = np.asarray(kf_inputs.obs_dim_by_epoch)
        if obs_dim_by_epoch.dtype.kind not in "iu":
            raise TypeError("obs_dim_by_epoch must contain integers")
        if np.any(obs_dim_by_epoch < 1) or np.any(obs_dim_by_epoch > max_obs_dim):
            raise ValueError("obs_dim_by_epoch must be between 1 and max_obs_dim")

        self.n_obs = n_obs
        self.n_states = n_states
        self.max_meas_states = max_obs_dim
        self.obs_dim_by_epoch = jnp.asarray(kf_inputs.obs_dim_by_epoch, dtype=jnp.int32)
        n_steps = self.n_obs - 1

        self.y = self._cast_array(kf_inputs.y).reshape(
            (self.n_obs, self.max_meas_states)
        )
        self.H = self._cast_array(kf_inputs.H).reshape(
            (self.n_obs, self.max_meas_states, self.n_states)
        )
        self.R = self._cast_array(kf_inputs.R).reshape(
            (self.n_obs, self.max_meas_states, self.max_meas_states)
        )
        self.F = self._cast_array(kf_inputs.F).reshape(
            (n_steps, self.n_states, self.n_states)
        )
        self.B = self._cast_array(kf_inputs.B).reshape((n_steps, self.n_states))
        self.Q = self._cast_array(kf_inputs.Q).reshape(
            (n_steps, self.n_states, self.n_states)
        )
        self.x0 = self._cast_array(kf_inputs.x0).reshape((self.n_states,))
        self.P0 = self._cast_array(kf_inputs.P0).reshape((self.n_states, self.n_states))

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

    def run_pkf(self):
        """Return parallel-scan filtered state means and covariances."""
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
