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
    """Sequential-filter moments and diagnostics in observation-epoch order.

    ``loglike`` contains one conditional Gaussian log density per epoch;
    summing it gives the total log likelihood. ``x_pred`` and ``P_pred`` are
    moments before that epoch's observation, while ``x_filt`` and ``P_filt``
    condition on observations through that epoch. At epoch zero the predicted
    moments equal ``x0`` and ``P0``.

    ``innovation`` is ``y - H @ x_pred`` and ``innovation_covariance`` is its
    full covariance ``H @ P_pred @ H.T + R``. ``kalman_gain`` maps innovations
    to state updates. Array axes and padding follow :class:`PreparedKFInputs`;
    observation-shaped outputs retain the padded channels.
    """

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
    """Canonical padded arrays for a linear Gaussian state-space model.

    For ``E >= 2`` observation epochs, padded width ``M``, and ``S`` states,
    ``y`` has shape ``(E, M)``, ``H`` has shape ``(E, M, S)``, and ``R`` has
    shape ``(E, M, M)``. They specify observations, the state-to-observation
    response, and measurement covariance. In timing applications, ``y`` is in
    seconds, ``R`` in seconds squared, and ``H`` converts the physical state
    coordinates to seconds.

    ``x0`` and ``P0`` are prior moments at the first observation epoch, with
    shapes ``(S,)`` and ``(S, S)``. That epoch contributes to the likelihood
    without an initial propagation. ``F`` and ``Q`` have shape
    ``(E - 1, S, S)`` and ``B`` has shape ``(E - 1, S)``: transition ``i``
    advances state ``i`` to ``i + 1`` with mean ``F[i] @ x + B[i]`` and
    additional process covariance ``Q[i]``.

    ``obs_dim_by_epoch`` is an integer array of shape ``(E,)`` counting each
    epoch's leading realized channels. Remaining channels must have zero
    ``y`` and ``H`` rows, unit diagonal entries in ``R``, and zero covariance
    with every other channel. The filters use these inert arrays directly;
    the counts control the realized Gaussian normalization, not masking.

    Construction checks shapes and observation counts. Callers supply
    consistent units, finite values, valid covariances, and inert padding;
    innovation covariances must be positive definite for Cholesky solves.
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
        """Validate array shapes and realized observation counts."""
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

        self.y: VectorMByEpoch = self._cast_array(kf_inputs.y)
        self.H: MatrixMxSByEpoch = self._cast_array(kf_inputs.H)
        self.R: MatrixMxMByEpoch = self._cast_array(kf_inputs.R)
        self.F: MatrixSxSByTransition = self._cast_array(kf_inputs.F)
        self.B: VectorSByTransition = self._cast_array(kf_inputs.B)
        self.Q: MatrixSxSByTransition = self._cast_array(kf_inputs.Q)
        self.x0: VectorS = self._cast_array(kf_inputs.x0)
        self.P0: MatrixSxS = self._cast_array(kf_inputs.P0)

    @staticmethod
    def _cast_array(values):
        return jnp.asarray(values, dtype=jnp.float64)

    def get_likelihood(self, *, use_pkf: bool = False) -> Scalar:
        """Return the summed Gaussian log likelihood of realized observations.

        All observation epochs contribute, including epoch zero. Normalization
        uses ``obs_dim_by_epoch`` with the inert padding specified by
        :class:`PreparedKFInputs`. ``use_pkf=True`` selects the parallel scan;
        the default uses the sequential scan for the same statistical model.
        """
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
        """Return per-epoch moments and diagnostics from the sequential scan."""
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
