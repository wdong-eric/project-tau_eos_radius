"""Explicit dense covariance reference for the hybrid likelihood.

This route deliberately materializes the state-space observation covariance.
It is a numerical oracle, not the production algorithm.  Only realized timing
rows enter the dense matrix; padded Kalman rows are excluded explicitly.
"""

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import jax.scipy as jsp
import numpy as np

from psrspin.statespace import PreparedKFInputs


@dataclass(frozen=True)
class StateSpaceObservationMoments:
    """Mean vector and covariance matrix for realized observation rows."""

    mean: Any
    covariance: Any


def _realized_flat_indices(kf_inputs: PreparedKFInputs) -> np.ndarray:
    max_obs_dim = int(kf_inputs.y.shape[1])
    return np.concatenate(
        [
            epoch * max_obs_dim + np.arange(int(size), dtype=np.int32)
            for epoch, size in enumerate(np.asarray(kf_inputs.obs_dim_by_epoch))
        ]
    )


def materialize_state_space_observation_moments(
    kf_inputs: PreparedKFInputs,
) -> StateSpaceObservationMoments:
    """Materialize moments for the realized rows of every observation epoch."""
    Fs = jnp.asarray(kf_inputs.F, dtype=jnp.float64)
    Bs = jnp.asarray(kf_inputs.B, dtype=jnp.float64)
    Qs = jnp.asarray(kf_inputs.Q, dtype=jnp.float64)
    Hs = jnp.asarray(kf_inputs.H, dtype=jnp.float64)
    Rs = jnp.asarray(kf_inputs.R, dtype=jnp.float64)
    x0 = jnp.asarray(kf_inputs.x0, dtype=jnp.float64)
    P0 = jnp.asarray(kf_inputs.P0, dtype=jnp.float64)

    def predict_moments(carry, inputs):
        mean, covariance = carry
        F, B, Q = inputs
        mean = F @ mean + B
        covariance = F @ covariance @ F.T + Q
        return (mean, covariance), (mean, covariance)

    _, (propagated_means, propagated_covariances) = jax.lax.scan(
        predict_moments,
        (x0, P0),
        (Fs, Bs, Qs),
    )
    state_means = jnp.concatenate((x0[None, :], propagated_means), axis=0)
    state_covariances = jnp.concatenate(
        (P0[None, :, :], propagated_covariances), axis=0
    )
    observation_mean = jax.vmap(lambda H, mean: H @ mean)(Hs, state_means)

    n_obs, max_obs_dim = Hs.shape[:2]
    observation_covariance = jnp.zeros(
        (n_obs, max_obs_dim, n_obs, max_obs_dim), dtype=jnp.float64
    )

    def fill_column(j, covariance):
        H_j = Hs[j]
        state_cross = state_covariances[j]
        covariance = covariance.at[j, :, j, :].set(H_j @ state_cross @ H_j.T + Rs[j])

        def fill_later_row(i, carry):
            def update(value):
                covariance_inner, state_cross_inner = value
                state_cross_inner = Fs[i - 1] @ state_cross_inner
                block = Hs[i] @ state_cross_inner @ H_j.T
                covariance_inner = covariance_inner.at[i, :, j, :].set(block)
                covariance_inner = covariance_inner.at[j, :, i, :].set(block.T)
                return covariance_inner, state_cross_inner

            return jax.lax.cond(i > j, update, lambda value: value, carry)

        covariance, _ = jax.lax.fori_loop(
            0, n_obs, fill_later_row, (covariance, state_cross)
        )
        return covariance

    observation_covariance = jax.lax.fori_loop(
        0, n_obs, fill_column, observation_covariance
    )
    indices = jnp.asarray(_realized_flat_indices(kf_inputs))
    flat_size = int(n_obs * max_obs_dim)
    flat_covariance = observation_covariance.reshape((flat_size, flat_size))
    return StateSpaceObservationMoments(
        mean=observation_mean.reshape(-1)[indices],
        covariance=flat_covariance[indices[:, None], indices[None, :]],
    )


def dense_hybrid_loglike(
    kf_inputs: PreparedKFInputs, design_matrix: Any, coefficient_covariance: Any
):
    """Evaluate the state-space plus low-rank model by dense Cholesky."""
    design_matrix = jnp.asarray(design_matrix, dtype=jnp.float64)
    coefficient_covariance = jnp.asarray(coefficient_covariance, dtype=jnp.float64)
    if design_matrix.ndim != 3 or design_matrix.shape[:2] != kf_inputs.y.shape:
        raise ValueError(
            "design_matrix must have shape (n_obs, max_obs_dim, n_latent_coefficients)"
        )
    n_latent_coefficients = design_matrix.shape[-1]
    if coefficient_covariance.shape != (
        n_latent_coefficients,
        n_latent_coefficients,
    ):
        raise ValueError(
            "coefficient_covariance must have shape "
            f"({n_latent_coefficients}, {n_latent_coefficients})"
        )

    indices = jnp.asarray(_realized_flat_indices(kf_inputs))
    moments = materialize_state_space_observation_moments(kf_inputs)
    residual = jnp.asarray(kf_inputs.y, dtype=jnp.float64).reshape(-1)[indices]
    residual = residual - moments.mean
    n_padded = design_matrix.shape[0] * design_matrix.shape[1]
    realized_design_matrix = design_matrix.reshape((n_padded, n_latent_coefficients))[
        indices
    ]
    covariance = (
        moments.covariance
        + realized_design_matrix @ coefficient_covariance @ realized_design_matrix.T
    )

    chol = jnp.linalg.cholesky(covariance)
    whitened = jsp.linalg.solve_triangular(chol, residual, lower=True)
    logdet = 2.0 * jnp.sum(jnp.log(jnp.diag(chol)))
    normalizer = residual.size * jnp.log(2.0 * jnp.pi)
    return -0.5 * (whitened @ whitened + logdet + normalizer)
