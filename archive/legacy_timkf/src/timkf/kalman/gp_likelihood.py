from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import jax.scipy as jsp
import numpy as np

from .kalman import PreparedKFInputs
from .numerics._kalman_jax import JaxKalmanFilterBasics


@dataclass(frozen=True)
class LowRankGPInputs:
    """Low-rank observation GP aligned with every Kalman observation epoch.

    ``basis`` has shape ``(n_obs, max_obs_dim, n_coeff)``.
    ``coefficient_factor`` is a factor ``L`` such that the coefficient
    covariance is ``L @ L.T``.
    """

    basis: Any
    coefficient_factor: Any


@dataclass(frozen=True)
class StateSpaceObservationMoments:
    mean: Any
    covariance: Any


def build_achromatic_fourier_basis(times, frequencies, mask):
    """Build sine/cosine columns repeated across valid phase rows."""

    times = jnp.asarray(times, dtype=jnp.float64).reshape(-1)
    frequencies = jnp.asarray(frequencies, dtype=jnp.float64).reshape(-1)
    mask = jnp.asarray(mask, dtype=jnp.float64)
    if mask.shape[0] != times.shape[0]:
        raise ValueError("Fourier basis times and mask must have the same epochs.")
    angles = 2.0 * jnp.pi * times[:, None] * frequencies[None, :]
    epoch_basis = jnp.stack((jnp.sin(angles), jnp.cos(angles)), axis=-1).reshape(
        (times.shape[0], 2 * frequencies.shape[0])
    )
    return epoch_basis[:, None, :] * mask[:, :, None]


def power_law_coefficient_factor(frequencies, amplitude, gamma):
    """Return a diagonal Fourier coefficient factor for a power-law spectrum."""

    frequencies = jnp.asarray(frequencies, dtype=jnp.float64).reshape(-1)
    amplitude = jnp.asarray(amplitude, dtype=jnp.float64)
    gamma = jnp.asarray(gamma, dtype=jnp.float64)
    per_frequency_std = amplitude * (frequencies / frequencies[0]) ** (
        -0.5 * gamma
    )
    return jnp.diag(jnp.repeat(per_frequency_std, 2))


def _validate_inputs(prepared: PreparedKFInputs, gp: LowRankGPInputs) -> None:
    if prepared.numeric_impl != "jax":
        raise ValueError("State-space GP likelihoods require numeric_impl='jax'.")

    n_obs = int(prepared.y.shape[0])
    max_obs_dim = int(prepared.y.shape[1])
    basis_shape = tuple(gp.basis.shape)
    if len(basis_shape) != 3:
        raise ValueError(
            "LowRankGPInputs.basis must have shape "
            "(n_obs, max_obs_dim, n_coeff)."
        )
    if basis_shape[:2] != (n_obs, max_obs_dim):
        raise ValueError(
            "LowRankGPInputs.basis leading shape must match "
            f"({n_obs}, {max_obs_dim}), got {basis_shape[:2]}."
        )

    factor_shape = tuple(gp.coefficient_factor.shape)
    n_coeff = basis_shape[-1]
    if factor_shape != (n_coeff, n_coeff):
        raise ValueError(
            "LowRankGPInputs.coefficient_factor must have shape "
            f"({n_coeff}, {n_coeff}), got {factor_shape}."
        )

    try:
        basis_np = np.asarray(gp.basis)
        mask_np = np.asarray(prepared.mask, dtype=bool)
    except jax.errors.TracerArrayConversionError:
        return
    if np.any(basis_np[~mask_np] != 0.0):
        raise ValueError("Low-rank GP basis must be zero in padded observation rows.")


def _realized_observation_count(prepared: PreparedKFInputs):
    return jnp.sum(jnp.asarray(prepared.obs_dim_by_epoch, dtype=jnp.float64))


def innovation_whiten(prepared: PreparedKFInputs, basis):
    """Whiten residuals and response columns with one Kalman scan."""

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
        basis=jnp.asarray(basis, dtype=jnp.float64),
    )


def materialize_state_space_observation_moments(
    prepared: PreparedKFInputs,
) -> StateSpaceObservationMoments:
    """Materialize unconditional moments at every observation epoch."""

    if prepared.numeric_impl != "jax":
        raise ValueError("State-space covariance materialization requires JAX inputs.")

    Fs = jnp.asarray(prepared.F, dtype=jnp.float64)
    Bs = jnp.asarray(prepared.B, dtype=jnp.float64)
    Qs = jnp.asarray(prepared.Q, dtype=jnp.float64)
    Hs = jnp.asarray(prepared.H, dtype=jnp.float64)
    Rs = jnp.asarray(prepared.R, dtype=jnp.float64)
    x0 = jnp.asarray(prepared.x0, dtype=jnp.float64)
    P0 = jnp.asarray(prepared.P0, dtype=jnp.float64)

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

    n_obs = int(Hs.shape[0])
    max_obs_dim = int(Hs.shape[1])
    observation_covariance = jnp.zeros(
        (n_obs, max_obs_dim, n_obs, max_obs_dim),
        dtype=jnp.float64,
    )

    def fill_column(j, covariance):
        H_j = Hs[j]
        state_cross = state_covariances[j]
        diagonal = H_j @ state_cross @ H_j.T + Rs[j]
        covariance = covariance.at[j, :, j, :].set(diagonal)

        def fill_later_row(i, carry):
            def update_later_row(carry_inner):
                covariance_inner, state_cross_inner = carry_inner
                state_cross_inner = Fs[i - 1] @ state_cross_inner
                block = Hs[i] @ state_cross_inner @ H_j.T
                covariance_inner = covariance_inner.at[i, :, j, :].set(block)
                covariance_inner = covariance_inner.at[j, :, i, :].set(block.T)
                return covariance_inner, state_cross_inner

            return jax.lax.cond(i > j, update_later_row, lambda value: value, carry)

        covariance, _ = jax.lax.fori_loop(
            0,
            n_obs,
            fill_later_row,
            (covariance, state_cross),
        )
        return covariance

    observation_covariance = jax.lax.fori_loop(
        0,
        n_obs,
        fill_column,
        observation_covariance,
    )
    return StateSpaceObservationMoments(
        mean=observation_mean,
        covariance=observation_covariance,
    )


def _loading_matrix(gp: LowRankGPInputs):
    basis = jnp.asarray(gp.basis, dtype=jnp.float64)
    factor = jnp.asarray(gp.coefficient_factor, dtype=jnp.float64)
    return jnp.einsum("tmk,kl->tml", basis, factor)


def dense_low_rank_gp_loglike(
    prepared: PreparedKFInputs,
    gp: LowRankGPInputs,
):
    """Evaluate the dense state-space plus low-rank GP likelihood."""

    _validate_inputs(prepared, gp)
    moments = materialize_state_space_observation_moments(prepared)
    residual = (jnp.asarray(prepared.y, dtype=jnp.float64) - moments.mean).reshape(
        -1
    )
    covariance = moments.covariance.reshape((residual.size, residual.size))
    loading = _loading_matrix(gp).reshape((residual.size, -1))
    covariance = covariance + loading @ loading.T

    chol = jnp.linalg.cholesky(covariance)
    whitened = jsp.linalg.solve_triangular(chol, residual, lower=True)
    logdet = 2.0 * jnp.sum(jnp.log(jnp.diag(chol)))
    normalizer = _realized_observation_count(prepared) * jnp.log(2.0 * jnp.pi)
    return -0.5 * (whitened @ whitened + logdet + normalizer)


def innovation_low_rank_gp_loglike(
    prepared: PreparedKFInputs,
    gp: LowRankGPInputs,
):
    """Evaluate a low-rank GP after implicit Kalman innovation whitening."""

    _validate_inputs(prepared, gp)
    z, whitened_basis, base_logdet = innovation_whiten(prepared, gp.basis)

    z_flat = z.reshape(-1)
    factor = jnp.asarray(gp.coefficient_factor, dtype=jnp.float64)
    loading = jnp.einsum("tmk,kl->tml", whitened_basis, factor).reshape(
        (z_flat.size, -1)
    )
    coefficient_system = (
        jnp.eye(loading.shape[1], dtype=jnp.float64) + loading.T @ loading
    )
    chol = jnp.linalg.cholesky(coefficient_system)
    projection = loading.T @ z_flat
    solved_projection = jsp.linalg.cho_solve((chol, True), projection)
    quadratic = z_flat @ z_flat - projection @ solved_projection
    gp_logdet = 2.0 * jnp.sum(jnp.log(jnp.diag(chol)))
    normalizer = _realized_observation_count(prepared) * jnp.log(2.0 * jnp.pi)
    return -0.5 * (quadratic + base_logdet + gp_logdet + normalizer)
