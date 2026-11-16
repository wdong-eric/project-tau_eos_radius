from dataclasses import replace

import jax
import jax.numpy as jnp
import jax.scipy as jsp
import numpy as np
import pytest

from psrspin.reference import materialize_state_space_observation_moments
from psrspin.statespace import PreparedKFInputs, innovation_whiten
from psrspin.statespace.filtering._kalman_core import (
    step_epoch_whitening_blockwise,
    step_epoch_whitening_rowwise,
)


def _kf_inputs(*, q_scale=1.0) -> PreparedKFInputs:
    n_epochs = 5
    max_obs_dim = 2
    obs_dim_by_epoch = np.asarray([1, 2, 1, 2, 1], dtype=np.int32)
    H = np.zeros((n_epochs, max_obs_dim, 3))
    R = np.zeros((n_epochs, max_obs_dim, max_obs_dim))
    y = np.zeros((n_epochs, max_obs_dim))
    for epoch, dimension in enumerate(obs_dim_by_epoch):
        H[epoch, 0] = [1.0, 0.1, 0.2]
        y[epoch, 0] = 0.02 * (epoch + 1)
        R[epoch, 0, 0] = 0.2
        if dimension == 2:
            H[epoch, 1] = [0.7, -0.2, 0.3]
            y[epoch, 1] = -0.01 * (epoch + 1)
            R[epoch, :2, :2] = [[0.2, 0.03], [0.03, 0.3]]
        else:
            R[epoch, 1, 1] = 1.0

    dts = jnp.asarray([0.4, 0.7, 0.5, 1.1])
    F = jax.vmap(
        lambda dt: jnp.array(
            [
                [1.0, dt, 0.1 * dt],
                [0.0, 0.85, 0.05 * dt],
                [0.0, 0.0, 0.75],
            ]
        )
    )(dts)
    Q_base = jnp.array(
        [
            [0.015, 0.002, 0.001],
            [0.002, 0.010, 0.0015],
            [0.001, 0.0015, 0.008],
        ]
    )
    Q = jnp.repeat(Q_base[None, :, :], n_epochs - 1, axis=0) * q_scale
    return PreparedKFInputs(
        y=jnp.asarray(y),
        H=jnp.asarray(H),
        R=jnp.asarray(R),
        F=F,
        B=jnp.array(
            [
                [0.010, -0.002, 0.001],
                [0.005, 0.001, -0.002],
                [-0.003, 0.002, 0.003],
                [0.004, -0.001, -0.001],
            ]
        ),
        Q=Q,
        x0=jnp.array([0.03, -0.01, 0.02]),
        P0=jnp.array(
            [
                [0.4, 0.05, 0.02],
                [0.05, 0.2, 0.01],
                [0.02, 0.01, 0.3],
            ]
        ),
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


@pytest.fixture(
    params=[(1, 0), (1, 2), (2, 0), (2, 2)],
    ids=[
        "scalar-no-design",
        "scalar-design",
        "correlated-no-design",
        "correlated-design",
    ],
)
def epoch_whitening_case(request):
    n_measurements, n_design_cols = request.param
    kf_inputs = _kf_inputs()
    Xi_state = jnp.array([[0.12, -0.04], [-0.03, 0.08], [0.05, 0.02]])
    design_matrix_epoch = jnp.array([[0.4, -0.2], [0.7, 0.6]])
    carry = (kf_inputs.x0, kf_inputs.P0, Xi_state[:, :n_design_cols])
    inputs = (
        kf_inputs.F[0],
        kf_inputs.B[0],
        kf_inputs.Q[0],
        kf_inputs.y[1, :n_measurements],
        kf_inputs.H[1, :n_measurements],
        kf_inputs.R[1, :n_measurements, :n_measurements],
        design_matrix_epoch[:n_measurements, :n_design_cols],
    )
    return carry, inputs


def test_epoch_whitening_rowwise_matches_blockwise(epoch_whitening_case):
    carry, inputs = epoch_whitening_case
    actual = jax.jit(step_epoch_whitening_rowwise)(carry, inputs)
    expected = jax.jit(step_epoch_whitening_blockwise)(carry, inputs)
    # Include the auxiliary state and covariance, not just the whitened outputs.
    for a, e in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        assert a.shape == e.shape
        assert np.isfinite(a).all()
        np.testing.assert_allclose(a, e, rtol=1.0e-10, atol=1.0e-10, equal_nan=False)


def test_epoch_whitening_rowwise_matches_blockwise_gradients(epoch_whitening_case):
    carry, inputs = epoch_whitening_case
    x, P, Xi_state = carry
    F, B, Q, y, H, R, design_matrix_epoch = inputs
    carry_parameters = (x, jnp.linalg.cholesky(P), Xi_state)
    input_parameters = (
        F,
        B,
        jnp.linalg.cholesky(Q),
        y,
        H,
        jnp.linalg.cholesky(R),
        design_matrix_epoch,
    )
    output_weights = jax.tree.map(
        lambda value: 0.3 + 0.1 * jnp.arange(value.size).reshape(value.shape),
        step_epoch_whitening_blockwise(carry, inputs),
    )

    def objective(carry_parameters, input_parameters, step):
        x, P_factor, Xi_state = carry_parameters
        F, B, Q_factor, y, H, R_factor, design_matrix_epoch = input_parameters
        # Covariance derivatives must follow symmetric, positive-definite inputs.
        result = step(
            (x, P_factor @ P_factor.T, Xi_state),
            (
                F,
                B,
                Q_factor @ Q_factor.T,
                y,
                H,
                R_factor @ R_factor.T,
                design_matrix_epoch,
            ),
        )
        return sum(
            jnp.sum(weight * value)
            for weight, value in zip(
                jax.tree.leaves(output_weights), jax.tree.leaves(result), strict=True
            )
        )

    evaluate = jax.jit(
        jax.value_and_grad(objective, argnums=(0, 1)), static_argnums=(2,)
    )
    actual = evaluate(carry_parameters, input_parameters, step_epoch_whitening_rowwise)
    expected = evaluate(
        carry_parameters, input_parameters, step_epoch_whitening_blockwise
    )
    for a, e in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        assert a.shape == e.shape
        assert np.isfinite(a).all()
        np.testing.assert_allclose(a, e, rtol=1.0e-9, atol=1.0e-10, equal_nan=False)


@pytest.mark.parametrize("n_design_cols", [0, 3])
def test_sequence_whitening_modes_match_values_and_gradients(n_design_cols):
    kf_inputs = _kf_inputs()
    design_matrix = _design_matrix(kf_inputs)[..., :n_design_cols]

    def objective(q_scale, rowwise_or_blockwise):
        result = innovation_whiten(
            replace(kf_inputs, Q=q_scale * kf_inputs.Q),
            design_matrix,
            rowwise_or_blockwise=rowwise_or_blockwise,
        )
        z, whitened_design, logdet = result
        value = 0.5 * (jnp.sum(z**2) + jnp.sum(whitened_design**2) + logdet)
        return value, result

    evaluate = jax.jit(jax.value_and_grad(objective, has_aux=True), static_argnums=(1,))
    for q_scale in (0.7, 1.3):
        actual = evaluate(q_scale, "rowwise")
        expected = evaluate(q_scale, "blockwise")
        for a, e in zip(
            jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True
        ):
            assert a.shape == e.shape
            assert np.isfinite(a).all()
            np.testing.assert_allclose(a, e, rtol=1.0e-9, atol=1.0e-10, equal_nan=False)
    default = innovation_whiten(kf_inputs, design_matrix)
    (_, rowwise), _ = evaluate(1.0, "rowwise")
    for a, e in zip(default, rowwise, strict=True):
        np.testing.assert_allclose(a, e, rtol=1.0e-10, atol=1.0e-10, equal_nan=False)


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

    _, (z, whitened_design_matrix, logdet) = jax.jit(step_epoch_whitening_rowwise)(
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


@pytest.mark.parametrize("backend", ["rust_callback", "rust_ffi"])
def test_rust_whitening_matches_jax(backend):
    native = pytest.importorskip("psrspin_core")
    from psrspin.statespace.filtering.rust_whitening import (
        make_whitener_callback,
        make_whitener_ffi,
    )

    if backend == "rust_ffi" and not hasattr(native, "ffi_registrations"):
        pytest.skip("requires the native ffi feature")
    kf_inputs = _kf_inputs()
    design_matrix = _design_matrix(kf_inputs)
    make_whitener = (
        make_whitener_ffi if backend == "rust_ffi" else make_whitener_callback
    )
    whiten = jax.jit(make_whitener(kf_inputs, design_matrix.shape[-1]))
    actual = whiten(
        kf_inputs.x0,
        kf_inputs.P0,
        kf_inputs.F,
        kf_inputs.Q,
        kf_inputs.B,
        kf_inputs.y,
        kf_inputs.H,
        kf_inputs.R,
        design_matrix,
    )
    expected = innovation_whiten(kf_inputs, design_matrix)
    for a, e in zip(actual, expected, strict=True):
        assert a.shape == e.shape
        np.testing.assert_allclose(a, e, rtol=1.0e-10, atol=1.0e-10)
