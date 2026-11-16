"""Innovation whitening for the production hybrid likelihood."""

from typing import Literal

import jax.numpy as jnp

from .._shapes import MatrixMxDByEpoch, Scalar, VectorMByEpoch
from ._kalman_core import JaxKalmanFilterBasics
from .kalman import PreparedKFInputs


def innovation_whiten(
    kf_inputs: PreparedKFInputs,
    design_matrix: MatrixMxDByEpoch,
    *,
    rowwise_or_blockwise: Literal["rowwise", "blockwise"] = "rowwise",
) -> tuple[VectorMByEpoch, MatrixMxDByEpoch, Scalar]:
    """Whiten residuals and design-matrix columns with an epoch Kalman scan.

    Parameters
    ----------
    kf_inputs : PreparedKFInputs
        State dynamics and observation arrays following the canonical epoch
        and inert-padding contract. The covariance includes initial-state,
        process, and measurement uncertainty.
    design_matrix : jax.Array or numpy.ndarray
        Linear responses of shape ``(n_epochs, max_obs_dim, n_design_coeffs)``
        in the same block and channel order as ``kf_inputs.y``. Padded rows
        must be zero. An empty final axis is allowed.
    rowwise_or_blockwise : {"rowwise", "blockwise"}, optional
        JAX epoch update, selected statically when tracing. The default
        ``"rowwise"`` Cholesky-whitens each measurement covariance ``R_i``
        and applies scalar unit-noise updates in the existing row order;
        it requires positive-definite ``R_i``. ``"blockwise"`` forms and
        Cholesky-factorizes the innovation covariance ``S_i`` for a joint
        epoch update; it requires positive-definite ``S_i``.

    Returns
    -------
    z : jax.Array, shape (n_epochs, max_obs_dim)
        Whitened innovations after subtracting each predicted observation
        mean. The first epoch uses the supplied ``x0`` and ``P0`` directly.
    whitened_design_matrix : jax.Array
        The input design shape, transformed by the same covariance-whitening
        operator. Both returned arrays retain zero-valued padded rows.
    logdet : scalar JAX array
        Sum of ``log(det(S_i))`` over innovation covariances ``S_i``. With
        canonical padding this equals the log determinant of the state-space
        observation covariance on realized rows.

    Notes
    -----
    Linear-coefficient marginalization and the Gaussian normalization term
    are applied by the caller. ``logdet`` is not itself a log likelihood.

    Both modes implement the same Gaussian whitening in exact arithmetic.
    Forming ``S_i = H_i @ P_pred @ H_i.T + R_i`` in blockwise mode can lose
    small measurement variances to roundoff. Rowwise mode avoids forming
    that sum by whitening ``R_i`` before the measurement updates.
    """
    design_matrix = jnp.asarray(design_matrix, dtype=jnp.float64)
    if design_matrix.ndim != 3 or design_matrix.shape[:2] != kf_inputs.y.shape:
        raise ValueError(
            "design_matrix must have shape (n_epochs, max_obs_dim, n_design_coeffs)"
        )

    backend = JaxKalmanFilterBasics(kf_inputs.n_states)
    return backend.run_skf_innovation_whitening(
        Fs=kf_inputs.F,
        Bs=kf_inputs.B,
        Hs=kf_inputs.H,
        Qs=kf_inputs.Q,
        Rs=kf_inputs.R,
        ys=kf_inputs.y,
        x0=kf_inputs.x0,
        P0=kf_inputs.P0,
        design_matrix=design_matrix,
        rowwise_or_blockwise=rowwise_or_blockwise,
    )
