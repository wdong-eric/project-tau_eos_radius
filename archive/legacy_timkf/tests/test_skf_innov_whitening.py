import jax
import jax.numpy as jnp
import jax.scipy as jsp
import numpy as np

from timkf.kalman.gp_likelihood import (
    LowRankGPInputs,
    materialize_state_space_observation_moments,
)
from timkf.kalman.kalman import (
    JaxKalmanFilterBasics,
    PreparedKFInputs,
)


def _prepared_inputs(*, q_scale=1.0) -> PreparedKFInputs:
    n_obs = 5
    n_states = 2
    max_obs_dim = 2
    obs_dim = np.asarray([1, 2, 1, 2, 1], dtype=np.int32)
    mask = np.zeros((n_obs, max_obs_dim), dtype=np.float64)
    H = np.zeros((n_obs, max_obs_dim, n_states), dtype=np.float64)
    R = np.zeros((n_obs, max_obs_dim, max_obs_dim), dtype=np.float64)
    y = np.zeros((n_obs, max_obs_dim), dtype=np.float64)
    for epoch, dim in enumerate(obs_dim):
        mask[epoch, :dim] = 1.0
        H[epoch, 0] = np.asarray([1.0, 0.1])
        y[epoch, 0] = 0.02 * (epoch + 1)
        R[epoch, 0, 0] = 0.2
        if dim == 2:
            H[epoch, 1] = np.asarray([0.7, -0.2])
            y[epoch, 1] = -0.01 * (epoch + 1)
            R[epoch, :2, :2] = np.asarray([[0.2, 0.03], [0.03, 0.3]])
        else:
            R[epoch, 1, 1] = 1.0

    dts = jnp.asarray([0.4, 0.7, 0.5, 1.1], dtype=jnp.float64)
    F = jax.vmap(
        lambda dt: jnp.asarray([[1.0, dt], [0.0, 0.85]], dtype=jnp.float64)
    )(dts)
    Q_base = jnp.asarray([[0.015, 0.002], [0.002, 0.01]], dtype=jnp.float64)
    Q = jnp.repeat(Q_base[None, :, :], n_obs - 1, axis=0) * q_scale
    B = jnp.asarray(
        [[0.01, -0.002], [0.005, 0.001], [-0.003, 0.002], [0.004, -0.001]],
        dtype=jnp.float64,
    )
    return PreparedKFInputs(
        numeric_impl="jax",
        y=jnp.asarray(y),
        H=jnp.asarray(H),
        R=jnp.asarray(R),
        F=F,
        B=B,
        Q=Q,
        x0=jnp.asarray([0.03, -0.01], dtype=jnp.float64),
        P0=jnp.asarray([[0.4, 0.05], [0.05, 0.2]], dtype=jnp.float64),
        mask=jnp.asarray(mask),
        obs_dim_by_epoch=obs_dim,
    )


def _gp_inputs(prepared: PreparedKFInputs) -> LowRankGPInputs:
    basis = np.zeros((prepared.n_obs, prepared.max_obs_dim, 3), dtype=np.float64)
    for epoch, dim in enumerate(np.asarray(prepared.obs_dim_by_epoch)):
        row = np.asarray(
            [1.0, np.sin(0.3 * (epoch + 1)), np.cos(0.3 * (epoch + 1))]
        )
        basis[epoch, :dim] = row
    return LowRankGPInputs(
        basis=jnp.asarray(basis),
        coefficient_factor=jnp.eye(3, dtype=jnp.float64),
    )


def test_materialized_state_space_likelihood_matches_sequential_kf():
    """Dense Cholesky whitening matches the sequential KF innovations."""
    prepared = _prepared_inputs()
    gp = _gp_inputs(prepared)
    kf = JaxKalmanFilterBasics(int(prepared.H.shape[-1]))

    moments = materialize_state_space_observation_moments(prepared)
    residual = jnp.asarray(prepared.y, dtype=jnp.float64) - moments.mean

    chol_covariance = jnp.linalg.cholesky(moments.covariance.reshape((10, 10)))
    residual = residual.reshape(-1)
    whitened_residuals = jsp.linalg.solve_triangular(
        chol_covariance, residual, lower=True
    )
    basis = jnp.asarray(gp.basis, dtype=jnp.float64).reshape((10, 3))
    whitened_gp = jsp.linalg.solve_triangular(chol_covariance, basis, lower=True)

    innovation_vectors, whitened_basis, innovation_logdet = (
        kf.run_skf_innovation_whitening(
            Fs=jnp.asarray(prepared.F, dtype=jnp.float64),
            Bs=jnp.asarray(prepared.B, dtype=jnp.float64),
            Hs=jnp.asarray(prepared.H, dtype=jnp.float64),
            Qs=jnp.asarray(prepared.Q, dtype=jnp.float64),
            Rs=jnp.asarray(prepared.R, dtype=jnp.float64),
            ys=jnp.asarray(prepared.y, dtype=jnp.float64),
            x0=jnp.asarray(prepared.x0, dtype=jnp.float64),
            P0=jnp.asarray(prepared.P0, dtype=jnp.float64),
            basis=jnp.asarray(gp.basis, dtype=jnp.float64),
        )
    )
    innovation_vectors = innovation_vectors.reshape(-1)
    whitened_basis = whitened_basis.reshape((10, 3))
    dense_logdet = 2.0 * jnp.sum(jnp.log(jnp.diag(chol_covariance)))

    np.testing.assert_allclose(
        innovation_vectors, whitened_residuals, rtol=1e-10, atol=1e-10
    )
    np.testing.assert_allclose(
        whitened_basis, whitened_gp, rtol=1e-10, atol=1e-10
    )
    np.testing.assert_allclose(
        innovation_logdet, dense_logdet, rtol=1e-10, atol=1e-10
    )
