"""Innovation whitening for the production hybrid likelihood."""

import jax.numpy as jnp

from .kalman import PreparedKFInputs
from .numerics._kalman_jax import JaxKalmanFilterBasics


def innovation_whiten(prepared: PreparedKFInputs, basis):
    """Whiten residuals and response columns with one Kalman scan."""
    basis = jnp.asarray(basis, dtype=jnp.float64)
    if basis.ndim != 3 or basis.shape[:2] != prepared.y.shape:
        raise ValueError("basis must have shape (n_obs, max_obs_dim, n_coefficients)")

    backend = JaxKalmanFilterBasics(int(prepared.H.shape[-1]))
    return backend.run_skf_innovation_whitening(
        Fs=jnp.asarray(prepared.F, dtype=jnp.float64),
        Bs=jnp.asarray(prepared.B, dtype=jnp.float64),
        Hs=jnp.asarray(prepared.H, dtype=jnp.float64),
        Qs=jnp.asarray(prepared.Q, dtype=jnp.float64),
        Rs=jnp.asarray(prepared.R, dtype=jnp.float64),
        ys=jnp.asarray(prepared.y, dtype=jnp.float64),
        x0=jnp.asarray(prepared.x0, dtype=jnp.float64),
        P0=jnp.asarray(prepared.P0, dtype=jnp.float64),
        basis=basis,
    )
