"""Canonical JAX/x64 Kalman-filter interface."""

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from .._shapes import (
    IntegerByEpoch,
    MatrixMxMByEpoch,
    MatrixMxSByEpoch,
    MatrixSxMByEpoch,
    MatrixSxS,
    MatrixSxSByEpoch,
    MatrixSxSByTransition,
    Scalar,
    ScalarByEpoch,
    VectorMByEpoch,
    VectorS,
    VectorSByEpoch,
    VectorSByTransition,
)
from ._kalman_core import JaxKalmanFilterBasics


@dataclass(frozen=True)
class KFResult:
    loglike: ScalarByEpoch
    x_filt: VectorSByEpoch
    P_filt: MatrixSxSByEpoch
    x_pred: VectorSByEpoch
    P_pred: MatrixSxSByEpoch
    innovation: VectorMByEpoch
    innovation_covariance: MatrixMxMByEpoch
    kalman_gain: MatrixSxMByEpoch


@dataclass(frozen=True)
class PreparedKFInputs:
    """Padded inputs for one physical parameter point.

    ``x0`` and ``P0`` are prior moments at the first observation epoch, so the
    first row of ``y`` contributes to the likelihood.  ``F``, ``B``, and ``Q``
    contain the ``n_epochs - 1`` propagations between observation epochs.
    """

    y: VectorMByEpoch
    H: MatrixMxSByEpoch
    R: MatrixMxMByEpoch
    F: MatrixSxSByTransition
    B: VectorSByTransition
    Q: MatrixSxSByTransition
    x0: VectorS
    P0: MatrixSxS
    obs_dim_by_epoch: IntegerByEpoch

    @property
    def n_epochs(self) -> int:
        return int(self.y.shape[0])

    @property
    def n_states(self) -> int:
        return int(self.H.shape[-1])

    @property
    def max_obs_dim(self) -> int:
        return int(self.y.shape[1])

    def __post_init__(self) -> None:
        """Raise an exception if the shapes of the KF inputs are inconsistent."""
        y_shape = np.shape(self.y)
        H_shape = np.shape(self.H)
        if len(y_shape) != 2 or len(H_shape) != 3:
            raise ValueError("KF inputs y and H must be rank 2 and 3, respectively")
        n_epochs, max_obs_dim = y_shape
        n_states = H_shape[-1]
        if n_epochs < 2:
            raise ValueError("Need at least 2 observation epochs")
        if max_obs_dim < 1 or n_states < 1:
            raise ValueError(
                "KF state and padded observation dimensions must be positive"
            )

        expected_shapes = {
            "H": (n_epochs, max_obs_dim, n_states),
            "R": (n_epochs, max_obs_dim, max_obs_dim),
            "F": (n_epochs - 1, n_states, n_states),
            "B": (n_epochs - 1, n_states),
            "Q": (n_epochs - 1, n_states, n_states),
            "x0": (n_states,),
            "P0": (n_states, n_states),
            "obs_dim_by_epoch": (n_epochs,),
        }

        for name, expected in expected_shapes.items():
            if np.shape(getattr(self, name)) != expected:
                raise ValueError(f"KF input {name} must have shape {expected}")
        obs_dim_by_epoch = np.asarray(self.obs_dim_by_epoch)
        if obs_dim_by_epoch.dtype.kind not in "iu":
            raise TypeError("obs_dim_by_epoch must contain integers")
        if np.any(obs_dim_by_epoch < 1) or np.any(obs_dim_by_epoch > max_obs_dim):
            raise ValueError("obs_dim_by_epoch must be between 1 and max_obs_dim")


class KalmanFilterStandard:
    """JAX/x64 padded Kalman filter fed by :class:`PreparedKFInputs`."""

    def __init__(self, kf_inputs: PreparedKFInputs):
        self._load_kf_inputs(kf_inputs)
        self._kf: JaxKalmanFilterBasics = JaxKalmanFilterBasics(self.n_states)

    def _load_kf_inputs(self, kf_inputs: PreparedKFInputs) -> None:
        self.n_epochs: int = kf_inputs.n_epochs
        self.n_states: int = kf_inputs.n_states
        self.max_obs_dim: int = kf_inputs.max_obs_dim
        self.obs_dim_by_epoch: IntegerByEpoch = jnp.asarray(
            kf_inputs.obs_dim_by_epoch, dtype=jnp.int32
        )

        n_transitions = self.n_epochs - 1
        self.y: VectorMByEpoch = self._cast_array(kf_inputs.y).reshape(
            (self.n_epochs, self.max_obs_dim)
        )
        self.H: MatrixMxSByEpoch = self._cast_array(kf_inputs.H).reshape(
            (self.n_epochs, self.max_obs_dim, self.n_states)
        )
        self.R: MatrixMxMByEpoch = self._cast_array(kf_inputs.R).reshape(
            (self.n_epochs, self.max_obs_dim, self.max_obs_dim)
        )
        self.F: MatrixSxSByTransition = self._cast_array(kf_inputs.F).reshape(
            (n_transitions, self.n_states, self.n_states)
        )
        self.B: VectorSByTransition = self._cast_array(kf_inputs.B).reshape(
            (n_transitions, self.n_states)
        )
        self.Q: MatrixSxSByTransition = self._cast_array(kf_inputs.Q).reshape(
            (n_transitions, self.n_states, self.n_states)
        )
        self.x0: VectorS = self._cast_array(kf_inputs.x0).reshape((self.n_states,))
        self.P0: MatrixSxS = self._cast_array(kf_inputs.P0).reshape(
            (self.n_states, self.n_states)
        )

    @staticmethod
    def _cast_array(values):
        return jnp.asarray(values, dtype=jnp.float64)

    def get_likelihood(self, *, use_pkf: bool = False) -> Scalar:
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

    def run_pkf(self) -> tuple[VectorSByEpoch, MatrixSxSByEpoch]:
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
