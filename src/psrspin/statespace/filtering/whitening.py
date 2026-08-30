"""Innovation whitening for the production hybrid likelihood."""

import jax.numpy as jnp

from .._shapes import MatrixMxDByEpoch, Scalar, VectorMByEpoch
from ._kalman_core import JaxKalmanFilterBasics
from .kalman import PreparedKFInputs


def innovation_whiten(
    kf_inputs: PreparedKFInputs, design_matrix: MatrixMxDByEpoch
) -> tuple[VectorMByEpoch, MatrixMxDByEpoch, Scalar]:
    """Whiten residuals and design-matrix columns with one Kalman scan."""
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
    )
