import jax
import jax.numpy as jnp
import jax.scipy as jsp
import numpy as np

from psrspin.reference import materialize_state_space_observation_moments
from psrspin.statespace import PreparedKFInputs, innovation_whiten
from psrspin.statespace.filtering._kalman_core import step_epoch_whitening


def _kf_inputs(*, q_scale=1.0) -> PreparedKFInputs:
    n_epochs = 5
    max_obs_dim = 2
    obs_dim_by_epoch = np.asarray([1, 2, 1, 2, 1], dtype=np.int32)
    H = np.zeros((n_epochs, max_obs_dim, 2))
    R = np.zeros((n_epochs, max_obs_dim, max_obs_dim))
    y = np.zeros((n_epochs, max_obs_dim))
    for epoch, dimension in enumerate(obs_dim_by_epoch):
        H[epoch, 0] = [1.0, 0.1]
        y[epoch, 0] = 0.02 * (epoch + 1)
        R[epoch, 0, 0] = 0.2
        if dimension == 2:
            H[epoch, 1] = [0.7, -0.2]
            y[epoch, 1] = -0.01 * (epoch + 1)
            R[epoch, :2, :2] = [[0.2, 0.03], [0.03, 0.3]]
        else:
            R[epoch, 1, 1] = 1.0

    dts = jnp.asarray([0.4, 0.7, 0.5, 1.1])
    F = jax.vmap(lambda dt: jnp.array([[1.0, dt], [0.0, 0.85]]))(dts)
    Q = (
        jnp.repeat(jnp.array([[[0.015, 0.002], [0.002, 0.01]]]), n_epochs - 1, axis=0)
        * q_scale
    )
    return PreparedKFInputs(
        y=jnp.asarray(y),
        H=jnp.asarray(H),
        R=jnp.asarray(R),
        F=F,
        B=jnp.array([[0.01, -0.002], [0.005, 0.001], [-0.003, 0.002], [0.004, -0.001]]),
        Q=Q,
        x0=jnp.array([0.03, -0.01]),
        P0=jnp.array([[0.4, 0.05], [0.05, 0.2]]),
        obs_dim_by_epoch=obs_dim_by_epoch,
    )


def _design_matrix(kf_inputs):
    design_matrix = np.zeros((kf_inputs.n_epochs, kf_inputs.max_obs_dim, 3))
    for epoch, dimension in enumerate(kf_inputs.obs_dim_by_epoch):
        row = [1.0, np.sin(0.3 * (epoch + 1)), np.cos(0.3 * (epoch + 1))]
        design_matrix[epoch, :dimension] = row
    return jnp.asarray(design_matrix)


def _realized_indices(kf_inputs):
    width = kf_inputs.max_obs_dim
    return np.concatenate(
        [
            epoch * width + np.arange(dimension)
            for epoch, dimension in enumerate(kf_inputs.obs_dim_by_epoch)
        ]
    )


def test_one_scan_whitening_matches_realized_dense_cholesky():
    kf_inputs = _kf_inputs()
    design_matrix = _design_matrix(kf_inputs)
    moments = materialize_state_space_observation_moments(kf_inputs)
    indices = _realized_indices(kf_inputs)
    residual = kf_inputs.y.reshape(-1)[indices] - moments.mean
    realized_design_matrix = design_matrix.reshape((-1, design_matrix.shape[-1]))[
        indices
    ]
    chol = jnp.linalg.cholesky(moments.covariance)
    dense_z = jsp.linalg.solve_triangular(chol, residual, lower=True)
    dense_whitened_design_matrix = jsp.linalg.solve_triangular(
        chol, realized_design_matrix, lower=True
    )

    z, whitened_design_matrix, logdet = innovation_whiten(kf_inputs, design_matrix)
    z = z.reshape(-1)[indices]
    whitened_design_matrix = whitened_design_matrix.reshape(
        (-1, whitened_design_matrix.shape[-1])
    )[indices]
    dense_logdet = 2.0 * jnp.sum(jnp.log(jnp.diag(chol)))

    np.testing.assert_allclose(z, dense_z, rtol=1.0e-10, atol=1.0e-10)
    np.testing.assert_allclose(
        whitened_design_matrix,
        dense_whitened_design_matrix,
        rtol=1.0e-10,
        atol=1.0e-10,
    )
    np.testing.assert_allclose(logdet, dense_logdet, rtol=1.0e-10, atol=1.0e-10)


def test_epoch_whitening_preserves_small_measurement_variances():
    state_variance = 1.0e10
    measurement_variances = jnp.array([1.0e-12, 1.0e-12])
    residuals = jnp.array([1.0e-6, -2.0e-6])
    design_matrix = jnp.array([[1.0, 0.0], [1.0, 1.0]])

    _, (z, whitened_design_matrix, logdet) = jax.jit(step_epoch_whitening)(
        (jnp.zeros(1), jnp.array([[state_variance]]), jnp.zeros((1, 2))),
        (
            jnp.eye(1),
            jnp.zeros(1),
            jnp.zeros((1, 1)),
            residuals,
            jnp.ones((2, 1)),
            jnp.diag(measurement_variances),
            design_matrix,
        ),
    )

    # Forming S = p * ones((2, 2)) + diag(r) loses r at this scale.
    # Its analytic Cholesky factor preserves the small second pivot directly.
    r1, r2 = measurement_variances
    first_variance = state_variance + r1
    first_std = jnp.sqrt(first_variance)
    second_variance = r2 + state_variance * r1 / first_variance
    chol = jnp.array(
        [[first_std, 0.0], [state_variance / first_std, jnp.sqrt(second_variance)]]
    )
    expected_z = jsp.linalg.solve_triangular(chol, residuals, lower=True)
    expected_design = jsp.linalg.solve_triangular(chol, design_matrix, lower=True)
    expected_logdet = jnp.log(first_variance) + jnp.log(second_variance)

    # Allow the Joseph update's roundoff at this extreme variance ratio.
    np.testing.assert_allclose(z, expected_z, rtol=1.0e-9, atol=1.0e-9)
    np.testing.assert_allclose(
        whitened_design_matrix, expected_design, rtol=1.0e-9, atol=1.0e-9
    )
    np.testing.assert_allclose(logdet, expected_logdet, rtol=1.0e-9, atol=1.0e-9)


def test_dense_reference_excludes_padded_rows_explicitly():
    kf_inputs = _kf_inputs()
    moments = materialize_state_space_observation_moments(kf_inputs)
    n_realized = int(np.sum(kf_inputs.obs_dim_by_epoch))
    assert moments.mean.shape == (n_realized,)
    assert moments.covariance.shape == (n_realized, n_realized)
