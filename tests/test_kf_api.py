import inspect
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from psrspin.statespace import KalmanFilterStandard, PreparedKFInputs


def _kf_inputs() -> PreparedKFInputs:
    n_epochs = 5
    n_states = 2
    max_obs_dim = 2
    return PreparedKFInputs(
        y=np.full((n_epochs, max_obs_dim), 0.3, dtype=np.float64),
        H=np.broadcast_to(
            np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float64),
            (n_epochs, max_obs_dim, n_states),
        ).copy(),
        R=np.broadcast_to(
            0.1 * np.eye(max_obs_dim),
            (n_epochs, max_obs_dim, max_obs_dim),
        ).copy(),
        F=np.broadcast_to(np.eye(n_states), (n_epochs - 1, n_states, n_states)).copy(),
        B=np.zeros((n_epochs - 1, n_states), dtype=np.float64),
        Q=np.broadcast_to(
            1.0e-6 * np.eye(n_states), (n_epochs - 1, n_states, n_states)
        ).copy(),
        x0=np.zeros(n_states, dtype=np.float64),
        P0=np.eye(n_states, dtype=np.float64),
        obs_dim_by_epoch=np.full(n_epochs, max_obs_dim, dtype=np.int32),
    )


def _zero_residual_kf_inputs() -> PreparedKFInputs:
    n_epochs = 2
    max_obs_dim = 2
    return PreparedKFInputs(
        y=np.zeros((n_epochs, max_obs_dim), dtype=np.float64),
        H=np.zeros((n_epochs, max_obs_dim, 1), dtype=np.float64),
        R=np.broadcast_to(
            np.eye(max_obs_dim), (n_epochs, max_obs_dim, max_obs_dim)
        ).copy(),
        F=np.ones((n_epochs - 1, 1, 1), dtype=np.float64),
        B=np.zeros((n_epochs - 1, 1), dtype=np.float64),
        Q=np.zeros((n_epochs - 1, 1, 1), dtype=np.float64),
        x0=np.zeros(1, dtype=np.float64),
        P0=np.zeros((1, 1), dtype=np.float64),
        obs_dim_by_epoch=np.full(n_epochs, max_obs_dim, dtype=np.int32),
    )


def test_kf_uses_one_jax_x64_api_and_includes_epoch_zero():
    kf = KalmanFilterStandard(_kf_inputs())
    result = kf.run_skf()

    assert result.loglike.shape == (5,)
    np.testing.assert_allclose(result.x_pred[0], kf.x0)
    np.testing.assert_allclose(result.P_pred[0], kf.P0)
    np.testing.assert_allclose(kf.get_likelihood(), jnp.sum(result.loglike))
    assert result.loglike.dtype == jnp.float64
    assert "loglike_burn" not in inspect.signature(kf.get_likelihood).parameters


def test_kf_run_skf_exposes_innovation_covariance_and_gain():
    result = KalmanFilterStandard(_kf_inputs()).run_skf()

    assert result.innovation.shape == (5, 2)
    assert result.innovation_covariance.shape == (5, 2, 2)
    assert result.kalman_gain.shape == (5, 2, 2)
    np.testing.assert_allclose(
        result.innovation_covariance,
        np.swapaxes(result.innovation_covariance, -1, -2),
        rtol=1.0e-14,
        atol=1.0e-14,
    )


def test_kf_likelihood_uses_realized_dimension_not_residual_value():
    expected = -2.0 * np.log(2.0 * np.pi)
    kf = KalmanFilterStandard(_zero_residual_kf_inputs())

    assert np.isclose(float(kf.get_likelihood()), expected)
    assert np.isclose(float(kf.get_likelihood(use_pkf=True)), expected)


def test_kf_likelihood_responds_to_first_observation():
    kf_inputs = _zero_residual_kf_inputs()
    shifted_y = np.asarray(kf_inputs.y).copy()
    shifted_y[0, 0] = 2.0

    baseline = KalmanFilterStandard(kf_inputs).get_likelihood()
    shifted = KalmanFilterStandard(replace(kf_inputs, y=shifted_y)).get_likelihood()

    assert np.isclose(float(shifted - baseline), -2.0)


def test_parallel_likelihood_and_states_match_sequential_filter():
    rng = np.random.default_rng(7)
    kf_inputs = _kf_inputs()
    H = rng.normal(
        0.0,
        0.2,
        size=(kf_inputs.n_epochs, kf_inputs.max_obs_dim, kf_inputs.n_states),
    )
    H[:, :, 0] += 1.0
    kf_inputs = replace(
        kf_inputs,
        y=rng.normal(0.0, 0.1, size=(kf_inputs.n_epochs, kf_inputs.max_obs_dim)),
        H=H,
    )
    kf = KalmanFilterStandard(kf_inputs)
    sequential = kf.run_skf()
    x_parallel, P_parallel = kf.run_pkf()

    np.testing.assert_allclose(
        kf.get_likelihood(use_pkf=True), jnp.sum(sequential.loglike)
    )
    np.testing.assert_allclose(x_parallel, sequential.x_filt)
    np.testing.assert_allclose(P_parallel, sequential.P_filt)


@pytest.mark.parametrize("process_variance", [0.0, 1.0])
def test_parallel_filter_preserves_small_measurement_variance(process_variance):
    measurement_variance = 1.0e-18
    inputs = PreparedKFInputs(
        y=np.array([[0.0], [2.0e-9]]),
        H=np.ones((2, 1, 1)),
        R=np.full((2, 1, 1), measurement_variance),
        F=np.ones((1, 1, 1)),
        B=np.zeros((1, 1)),
        Q=np.full((1, 1, 1), process_variance),
        x0=np.zeros(1),
        P0=np.ones((1, 1)),
        obs_dim_by_epoch=np.ones(2, dtype=np.int32),
    )
    kf = KalmanFilterStandard(inputs)
    sequential = kf.run_skf()
    x_parallel, P_parallel = kf.run_pkf()

    # Scalar conditioning written without subtracting nearly equal variances.
    first_variance = measurement_variance / (1.0 + measurement_variance)
    second_prediction_variance = first_variance + process_variance
    second_innovation_variance = second_prediction_variance + measurement_variance
    second_gain = second_prediction_variance / second_innovation_variance
    expected_mean = np.array([[0.0], [second_gain * 2.0e-9]])
    expected_covariance = np.array(
        [[[first_variance]], [[measurement_variance * second_gain]]]
    )
    expected_loglike = -0.5 * (
        2.0 * np.log(2.0 * np.pi)
        + np.log1p(measurement_variance)
        + np.log(second_innovation_variance)
        + (2.0e-9) ** 2 / second_innovation_variance
    )

    for mean, covariance in (
        (sequential.x_filt, sequential.P_filt),
        (x_parallel, P_parallel),
    ):
        np.testing.assert_allclose(mean, expected_mean, rtol=1.0e-13, atol=0.0)
        np.testing.assert_allclose(
            covariance, expected_covariance, rtol=1.0e-13, atol=0.0
        )
    np.testing.assert_allclose(
        np.sum(sequential.loglike), expected_loglike, rtol=1.0e-13, atol=0.0
    )
    np.testing.assert_allclose(
        kf.get_likelihood(use_pkf=True), expected_loglike, rtol=1.0e-13, atol=0.0
    )


def test_kf_likelihood_is_jax_traceable():
    kf = KalmanFilterStandard(_kf_inputs())

    gradient = jax.grad(lambda scale: scale * kf.get_likelihood())(
        jnp.asarray(1.0, dtype=jnp.float64)
    )

    assert np.isfinite(float(gradient))


@pytest.mark.parametrize(
    ("replacement", "message"),
    [
        (
            {"F": np.zeros((2, 4, 2), dtype=np.float64)},
            "KF input F must have shape",
        ),
        (
            {"obs_dim_by_epoch": np.array([2, 2, 0, 2, 2], dtype=np.int32)},
            "between 1 and max_obs_dim",
        ),
    ],
)
def test_prepared_kf_inputs_rejects_malformed_structure(replacement, message):
    with pytest.raises(ValueError, match=message):
        replace(_kf_inputs(), **replacement)
