import inspect

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from psrspin.statespace import OneComponentTimingModel, TwoComponentTimingModel


def _two_component_params(**overrides):
    params = {
        "tau": 20.0,
        "lag": 0.03,
        "delta_omgc_dot": -2.0e-6,
        "ratio": 4.0,
        "Q_xitot": 1.0e-9,
        "p_xic": 0.35,
        "delta_phic_0": 0.2,
        "delta_omgc_0": 4.0e-4,
        "delta_lag_0": -5.0e-3,
    }
    params.update(overrides)
    return params


def _one_component_params(**overrides):
    params = {
        "delta_phic_0": 0.2,
        "delta_omgc_0": 4.0e-4,
        "delta_omgc_dot": -2.0e-6,
        "Qc": 1.0e-9,
    }
    params.update(overrides)
    return params


def test_two_component_model_returns_reduced_jax_dynamics():
    model = TwoComponentTimingModel(np.asarray([0.0, 1.5, 5.0, 12.0]))
    params = _two_component_params()
    F, Q, B, x0, P0 = model.prepare_dynamics(params)

    assert F.shape == (3, 3, 3)
    assert Q.shape == (3, 3, 3)
    assert B.shape == (3, 3)
    assert F.dtype == jnp.float64
    np.testing.assert_allclose(
        x0,
        [
            params["delta_phic_0"],
            params["delta_omgc_0"],
            params["delta_omgc_0"] - params["lag"] + params["delta_lag_0"],
        ],
    )
    np.testing.assert_array_equal(P0, np.zeros((3, 3)))


def test_two_component_dynamics_are_jitted_and_differentiable():
    model = TwoComponentTimingModel(np.asarray([0.0, 1.5, 5.0]))
    fixed = _two_component_params()

    def final_phase(lag):
        params = {**fixed, "lag": lag}
        F, _, B, x0, _ = model.prepare_dynamics(params)
        x1 = F[0] @ x0 + B[0]
        return (F[1] @ x1 + B[1])[0]

    value = jax.jit(final_phase)(fixed["lag"])
    gradient = jax.grad(final_phase)(fixed["lag"])

    assert np.isfinite(float(value))
    assert np.isfinite(float(gradient))


def test_one_component_qc_zero_is_deterministic():
    model = OneComponentTimingModel(np.asarray([0.0, 2.0, 5.0]))
    F, Q, B, x0, P0 = model.prepare_dynamics(
        _one_component_params(
            delta_phic_0=0.0,
            delta_omgc_0=0.0,
            delta_omgc_dot=0.0,
            Qc=0.0,
        )
    )

    assert F.shape == (2, 2, 2)
    assert B.shape == (2, 2)
    np.testing.assert_array_equal(Q, np.zeros((2, 2, 2)))
    np.testing.assert_array_equal(x0, np.zeros(2))
    np.testing.assert_array_equal(P0, np.zeros((2, 2)))


def test_timing_model_simulation_draws_nonzero_initial_covariance(monkeypatch):
    model = OneComponentTimingModel(np.asarray([0.0, 1.0]))
    F = np.eye(2, dtype=np.float64)[None, :, :]
    Q = np.array([[[0.3, 0.05], [0.05, 0.2]]], dtype=np.float64)
    B = np.array([[0.1, -0.2]], dtype=np.float64)
    x0 = np.array([1.0, -1.0], dtype=np.float64)
    P0 = np.array([[0.5, 0.1], [0.1, 0.4]], dtype=np.float64)
    monkeypatch.setattr(
        model,
        "prepare_dynamics",
        lambda _params: (F, Q, B, x0, P0),
    )

    seed = 19
    expected_rng = np.random.default_rng(seed)
    expected_initial = expected_rng.multivariate_normal(
        mean=x0, cov=P0, check_valid="raise"
    )
    expected_process_noise = expected_rng.multivariate_normal(
        mean=np.zeros(2, dtype=np.float64), cov=Q[0], check_valid="raise"
    )
    expected = np.stack(
        (
            expected_initial,
            F[0] @ expected_initial + B[0] + expected_process_noise,
        )
    )

    simulated = model.simulate({}, rng=np.random.default_rng(seed))

    np.testing.assert_array_equal(simulated, expected)


def test_timing_models_require_strictly_increasing_finite_state_times():
    with pytest.raises(ValueError, match="strictly increasing"):
        OneComponentTimingModel(np.asarray([0.0, 0.0]))
    with pytest.raises(ValueError, match="finite"):
        TwoComponentTimingModel(np.asarray([0.0, np.inf]))
    with pytest.raises(ValueError, match="at least two"):
        TwoComponentTimingModel(np.asarray([0.0]))
