from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from timkf import NP_LONGDOUBLE_TYPE

from .numerics._kalman_jax import JaxKalmanFilterBasics
from .numerics._kalman_numpy import NumpyKalmanFilterBasics


@dataclass
class KFResult:
    loglike: np.ndarray
    x_filt: np.ndarray
    P_filt: np.ndarray
    x_pred: np.ndarray
    P_pred: np.ndarray
    residual: list[np.ndarray]
    S_hphr: list[np.ndarray]
    K_gain: list[np.ndarray]


@dataclass(frozen=True)
class PreparedKFInputs:
    """Immutable padded Kalman inputs for one parameter point.

    ``x0`` and ``P0`` are prior moments at the first observation epoch.  
    The first row of ``y`` is therefore part of the likelihood, while ``F``, ``B``, and ``Q`` describe the ``n_obs - 1`` propagations between observations.
    """

    numeric_impl: str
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
    """Standard padded Kalman filter fed by PreparedKFInputs."""

    _NUMERIC_BACKENDS = {
        "numpy": (NP_LONGDOUBLE_TYPE, np, NumpyKalmanFilterBasics),
        "jax": (jnp.float64, jnp, JaxKalmanFilterBasics),
    }
    _ATTRS_TO_SET_DEVICE = ("F", "B", "Q", "x0", "P0", "y", "H", "R")
    AVAILABLE_NUMERIC_IMPLS = list(_NUMERIC_BACKENDS)

    def __init__(self, prepared: PreparedKFInputs):
        self.numeric_impl = prepared.numeric_impl
        try:
            self.op_dtype, self.xp, self._kf_backend_type = self._NUMERIC_BACKENDS[
                self.numeric_impl
            ]
        except KeyError as exc:
            raise ValueError(
                f"Invalid numeric implementation: {self.numeric_impl}. "
                f"Available options are: {self.AVAILABLE_NUMERIC_IMPLS}"
            ) from exc
        self._load_prepared(prepared)
        self._set_backend()

    def _load_prepared(self, prepared: PreparedKFInputs) -> None:
        if prepared.n_obs < 2:
            raise ValueError("Need at least 2 observation epochs")

        self.n_obs = prepared.n_obs
        self.n_states = prepared.n_states
        self.max_meas_states = prepared.max_obs_dim
        self.obs_dim_by_epoch = self.xp.asarray(
            prepared.obs_dim_by_epoch, dtype=np.int32
        )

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

    def _set_backend(self) -> None:
        self._kf: JaxKalmanFilterBasics | NumpyKalmanFilterBasics = (
            self._kf_backend_type(self.n_states)
        )

    def _cast_array(self, values):
        return self.xp.asarray(values, dtype=self.op_dtype)

    def get_likelihood(self, loglike_burn: int = 0, *, use_pkf: bool = False):
        if use_pkf and self.numeric_impl == "jax":
            return self._run_pkf_likelihood_only(loglike_burn=loglike_burn)
        if self.numeric_impl == "jax":
            return self._run_skf_likelihood_only(loglike_burn=loglike_burn)
        results = self.run_skf()
        burn = self._normalize_loglike_burn(loglike_burn)
        ll_sum = self.xp.sum(results.loglike[burn:])
        return self.op_dtype(ll_sum)

    def get_states(self) -> KFResult:
        return self.run_skf()

    def run_skf(self) -> KFResult:
        kf_results = self._kf.run_skf(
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
        if self.numeric_impl == "jax":
            lls, x_filts, P_filts, x_preds, P_preds = kf_results
            residual, S_hphr, K_gain = None, None, None
        else:
            lls, x_filts, P_filts, x_preds, P_preds, residual, S_hphr, K_gain = (
                kf_results
            )
        return KFResult(
            loglike=lls,
            x_filt=x_filts,
            P_filt=P_filts,
            x_pred=x_preds,
            P_pred=P_preds,
            residual=residual,
            S_hphr=S_hphr,
            K_gain=K_gain,
        )

    def _normalize_loglike_burn(self, loglike_burn: int) -> int:
        burn = int(loglike_burn)
        if burn < 0:
            burn = max(self.n_obs + burn, 0)
        return burn

    def _run_skf_likelihood_only(self, *, loglike_burn: int = 0):
        burn = self._normalize_loglike_burn(loglike_burn)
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
        return jnp.sum(lls[burn:])

    def _run_pkf_likelihood_only(self, *, loglike_burn: int = 0):
        burn = self._normalize_loglike_burn(loglike_burn)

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
        return jnp.sum(lls[burn:])

    def run_pkf(self, device=None):
        """Run the parallel filtering scan and return filtered posterior moments.

        Returns:
            bs: Filtered state means at each observation epoch. These are the same
                quantities as `x_filt` from `run_skf()`.
            Cs: Filtered state covariances at each observation epoch. These are the
                same quantities as `P_filt` from `run_skf()`.
        """
        if self.numeric_impl != "jax":
            raise RuntimeError("run_pkf requires numeric_impl='jax'")

        set_device(self, device)
        x_filt, P_filt = self._kf.run_pkf(
            Fs=self.F,
            Bs=self.B,
            Hs=self.H,
            Qs=self.Q,
            Rs=self.R,
            ys=self.y,
            x0=self.x0,
            P0=self.P0,
        )
        return x_filt, P_filt


def set_device(model, device):
    for attr in KalmanFilterStandard._ATTRS_TO_SET_DEVICE:
        setattr(model, attr, jax.device_put(getattr(model, attr), device=device))
