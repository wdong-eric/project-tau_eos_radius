import jax
import jax.numpy as jnp
import jax.scipy as jsp
import numpy as np
import pytest

from psrspin.reference import materialize_state_space_observation_moments
from psrspin.statespace import PreparedKFInputs, innovation_whiten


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
    make_whitener = make_whitener_ffi if backend == "rust_ffi" else make_whitener_callback
    whiten = jax.jit(make_whitener(kf_inputs, design_matrix.shape[-1]))
    actual = whiten(
        kf_inputs.x0, kf_inputs.P0, kf_inputs.F, kf_inputs.Q, kf_inputs.B,
        kf_inputs.y, kf_inputs.H, kf_inputs.R, design_matrix,
    )
    expected = innovation_whiten(kf_inputs, design_matrix)
    for a, e in zip(actual, expected, strict=True):
        assert a.shape == e.shape
        np.testing.assert_allclose(a, e, rtol=1.0e-10, atol=1.0e-10)
