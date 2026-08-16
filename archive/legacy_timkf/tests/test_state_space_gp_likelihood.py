from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from timkf.kalman import KalmanFilterStandard, PreparedKFInputs
from timkf.kalman.gp_likelihood import (
    LowRankGPInputs,
    dense_low_rank_gp_loglike,
    innovation_low_rank_gp_loglike,
    materialize_state_space_observation_moments,
)
from timkf.models import TwoComponentPhaseModel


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


def _gp_inputs(prepared: PreparedKFInputs, *, amplitude=1.0) -> LowRankGPInputs:
    n_obs = prepared.y.shape[0]
    basis = np.zeros((n_obs, 2, 4), dtype=np.float64)
    phase = np.linspace(0.2, 1.1, n_obs)
    for epoch in range(n_obs):
        row = np.asarray(
            [
                np.sin(phase[epoch]),
                np.cos(phase[epoch]),
                np.sin(2.0 * phase[epoch]),
                np.cos(2.0 * phase[epoch]),
            ]
        )
        basis[epoch, : int(prepared.obs_dim_by_epoch[epoch])] = row
    factor = jnp.asarray(
        [
            [0.12, 0.0, 0.0, 0.0],
            [0.03, 0.09, 0.0, 0.0],
            [0.0, -0.02, 0.07, 0.0],
            [0.01, 0.0, 0.02, 0.05],
        ],
        dtype=jnp.float64,
    )
    return LowRankGPInputs(
        basis=jnp.asarray(basis),
        coefficient_factor=amplitude * factor,
    )


def _zero_gp(prepared: PreparedKFInputs) -> LowRankGPInputs:
    shape = (prepared.n_obs, prepared.max_obs_dim, 0)
    return LowRankGPInputs(
        basis=jnp.zeros(shape, dtype=jnp.float64),
        coefficient_factor=jnp.zeros((0, 0), dtype=jnp.float64),
    )


def test_materialized_state_space_likelihood_matches_sequential_kf():
    prepared = _prepared_inputs()
    moments = materialize_state_space_observation_moments(prepared)
    assert moments.mean.shape == (5, 2)
    assert moments.covariance.shape == (5, 2, 5, 2)
    dense_covariance = np.asarray(moments.covariance).reshape((10, 10))
    np.testing.assert_allclose(dense_covariance, dense_covariance.T, rtol=0.0, atol=1e-14)

    expected = KalmanFilterStandard(prepared).get_likelihood()
    dense = dense_low_rank_gp_loglike(prepared, _zero_gp(prepared))
    innovation = innovation_low_rank_gp_loglike(prepared, _zero_gp(prepared))
    np.testing.assert_allclose(dense, expected, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(innovation, expected, rtol=1e-9, atol=1e-9)


def test_dense_and_innovation_low_rank_gp_likelihoods_agree():
    prepared = _prepared_inputs()
    gp = _gp_inputs(prepared)
    dense = dense_low_rank_gp_loglike(prepared, gp)
    innovation = innovation_low_rank_gp_loglike(prepared, gp)
    np.testing.assert_allclose(dense, innovation, rtol=1e-9, atol=1e-9)


def test_low_rank_gp_rejects_nonzero_padded_basis_rows():
    prepared = _prepared_inputs()
    gp = _gp_inputs(prepared)
    bad_basis = np.asarray(gp.basis).copy()
    bad_basis[0, 1, 0] = 1.0
    bad_gp = LowRankGPInputs(
        basis=bad_basis,
        coefficient_factor=gp.coefficient_factor,
    )
    with pytest.raises(ValueError, match="padded observation rows"):
        dense_low_rank_gp_loglike(prepared, bad_gp)


def test_dense_and_innovation_gradients_agree_for_covariance_and_gp_scales():
    def likelihoods(theta):
        q_scale = jnp.exp(theta[0])
        amplitude = jnp.exp(theta[1])
        prepared = _prepared_inputs(q_scale=q_scale)
        gp = _gp_inputs(prepared, amplitude=amplitude)
        return jnp.stack(
            [
                dense_low_rank_gp_loglike(prepared, gp),
                innovation_low_rank_gp_loglike(prepared, gp),
            ]
        )

    theta = jnp.asarray([0.1, -0.2], dtype=jnp.float64)
    values = jax.jit(likelihoods)(theta)
    gradients = jax.jacrev(likelihoods)(theta)
    np.testing.assert_allclose(values[0], values[1], rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(gradients[0], gradients[1], rtol=1e-7, atol=1e-7)


def test_phase_only_two_component_parameter_and_gp_gradients_agree():
    times = np.asarray([0.0, 2.0, 5.0, 9.0, 14.0], dtype=np.float64)
    data = [
        np.asarray([1.0e-4]),
        np.asarray([2.0e-4, -1.0e-4]),
        np.asarray([1.5e-4]),
        np.asarray([-0.5e-4, 0.8e-4]),
        np.asarray([0.3e-4]),
    ]
    variances = [np.full(v.shape, 1.0e-6) for v in data]
    systems = [np.full(v.shape, "GLOBAL", dtype=object) for v in data]
    model = TwoComponentPhaseModel(
        times=times,
        data=data,
        meas_cov_diag=variances,
        omega_ref=100.0,
        system_tag_by_epoch=systems,
        numeric_impl="jax",
    )
    mask = np.asarray(
        model.prepare(
            {
                "tau": 100.0,
                "lag": 1.0e-6,
                "delta_omgc_dot": 1.0e-12,
                "ratio": 0.25,
                "Q_xitot": 1.0e-24,
                "p_xic": 0.4,
                "delta_phic_0": 0.0,
                "delta_phis_0": 0.0,
                "delta_omgc_0": 0.0,
                "EFAC_GLOBAL": 1.0,
                "EQUAD_GLOBAL": 0.0,
                "jitter_GLOBAL": 0.0,
            }
        ).mask
    )
    frequencies = np.arange(1, 3, dtype=np.float64) / (times[-1] - times[0])
    columns = []
    for frequency in frequencies:
        columns.extend(
            [
                np.sin(2.0 * np.pi * frequency * times),
                np.cos(2.0 * np.pi * frequency * times),
            ]
        )
    epoch_basis = np.stack(columns, axis=-1)
    basis = epoch_basis[:, None, :] * mask[:, :, None]

    def likelihoods(theta):
        p_xic = jax.nn.sigmoid(theta[3])
        params = {
            "tau": jnp.exp(theta[0]),
            "lag": theta[4],
            "delta_omgc_dot": 1.0e-12,
            "ratio": jnp.exp(theta[1]),
            "Q_xitot": jnp.exp(theta[2]),
            "p_xic": p_xic,
            "delta_phic_0": 0.0,
            "delta_phis_0": 0.0,
            "delta_omgc_0": 0.0,
            "EFAC_GLOBAL": 1.0,
            "EQUAD_GLOBAL": 0.0,
            "jitter_GLOBAL": 0.0,
        }
        prepared = model.prepare(params)
        phi = jnp.repeat(
            jnp.exp(2.0 * theta[5])
            * (jnp.asarray(frequencies) / frequencies[0]) ** (-theta[6]),
            2,
        )
        gp = LowRankGPInputs(
            basis=jnp.asarray(basis),
            coefficient_factor=jnp.diag(jnp.sqrt(phi)),
        )
        return jnp.stack(
            [
                dense_low_rank_gp_loglike(prepared, gp),
                innovation_low_rank_gp_loglike(prepared, gp),
            ]
        )

    theta = jnp.asarray(
        [
            np.log(100.0),
            np.log(0.25),
            np.log(1.0e-24),
            np.log(0.4 / 0.6),
            1.0e-6,
            np.log(1.0e-4),
            4.0,
        ],
        dtype=jnp.float64,
    )
    values = jax.jit(likelihoods)(theta)
    gradients = jax.jacrev(likelihoods)(theta)
    np.testing.assert_allclose(values[0], values[1], rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(gradients[0], gradients[1], rtol=1e-5, atol=1e-5)
