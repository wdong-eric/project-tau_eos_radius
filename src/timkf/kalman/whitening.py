"""Innovation whitening for the production hybrid likelihood."""

import jax.numpy as jnp

from .kalman import PreparedKFInputs
from .numerics._kalman_jax import JaxKalmanFilterBasics


def innovation_whiten(kf_inputs: PreparedKFInputs, design_matrix):
    """Whiten residuals and design-matrix columns with one Kalman scan."""
    design_matrix = jnp.asarray(design_matrix, dtype=jnp.float64)
    if design_matrix.ndim != 3 or design_matrix.shape[:2] != kf_inputs.y.shape:
        raise ValueError(
            "design_matrix must have shape (n_obs, max_obs_dim, n_latent_coefficients)"
        )

    backend = JaxKalmanFilterBasics(int(kf_inputs.H.shape[-1]))
    return backend.run_skf_innovation_whitening(
        Fs=jnp.asarray(kf_inputs.F, dtype=jnp.float64),
        Bs=jnp.asarray(kf_inputs.B, dtype=jnp.float64),
        Hs=jnp.asarray(kf_inputs.H, dtype=jnp.float64),
        Qs=jnp.asarray(kf_inputs.Q, dtype=jnp.float64),
        Rs=jnp.asarray(kf_inputs.R, dtype=jnp.float64),
        ys=jnp.asarray(kf_inputs.y, dtype=jnp.float64),
        x0=jnp.asarray(kf_inputs.x0, dtype=jnp.float64),
        P0=jnp.asarray(kf_inputs.P0, dtype=jnp.float64),
        design_matrix=design_matrix,
    )
