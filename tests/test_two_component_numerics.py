import jax
import numpy as np
import pytest

from psrspin.statespace.models import two_component


def test_two_component_module_exposes_only_the_reduced_state_path():
    assert hasattr(two_component, "make_KFmats_FQB_2C_xi3")
    assert hasattr(two_component, "make_initial_state_2C_xi3")
    assert not hasattr(two_component, "make_KFmats_FQB_2C_xi")
    assert not hasattr(two_component, "make_initial_state_2C_with_dm")


def test_initial_condition_uses_delta_lag_and_zero_covariance():
    delta_phic_0 = -0.25
    delta_omgc_0 = 3.5e-5
    lag = 1.2e-4
    delta_lag_0 = -7.0e-6
    x0, P0 = two_component.make_initial_state_2C_xi3(
        delta_phic_0, delta_omgc_0, lag, delta_lag_0
    )

    np.testing.assert_array_equal(
        np.asarray(x0),
        [delta_phic_0, delta_omgc_0, delta_omgc_0 - lag + delta_lag_0],
    )
    np.testing.assert_array_equal(np.asarray(P0), np.zeros((3, 3)))


@pytest.mark.parametrize("delta_lag_0", [0.0, 2.5e-4])
def test_reduced_state_mean_matches_analytic_transient(delta_lag_0):
    tau = 73.0
    lag = 1.7e-3
    ratio = 0.37
    x_s = ratio / (1.0 + ratio)
    x_c = 1.0 - x_s
    delta_phic_0 = -0.3
    delta_omgc_0 = 4.0e-4
    delta_omgc_dot = -8.0e-9
    dts = tau * np.array([1.0e-6, 0.07, 0.8, 4.0])

    F, _, B = two_component.make_KFmats_FQB_2C_xi3(
        dts=dts,
        tau=tau,
        lag=lag,
        omgc_dot=delta_omgc_dot,
        ratio=ratio,
        Q_xitot=0.0,
        p_xic=0.4,
    )
    state, _ = two_component.make_initial_state_2C_xi3(
        delta_phic_0, delta_omgc_0, lag, delta_lag_0
    )

    elapsed = 0.0
    for dt, transition, drive in zip(dts, np.asarray(F), np.asarray(B)):
        elapsed += dt
        state = transition @ state + drive
        u = elapsed / tau
        decay = np.exp(-u)
        relaxation = -np.expm1(-u)
        integrated_relaxation = u + np.expm1(-u)
        expected = np.array(
            [
                delta_phic_0
                + delta_omgc_0 * elapsed
                + 0.5 * delta_omgc_dot * elapsed**2
                + tau * x_s * delta_lag_0 * integrated_relaxation,
                delta_omgc_0
                + delta_omgc_dot * elapsed
                + x_s * delta_lag_0 * relaxation,
                delta_omgc_0
                - lag
                + delta_omgc_dot * elapsed
                + delta_lag_0 * (x_s + x_c * decay),
            ]
        )
        np.testing.assert_allclose(state, expected, rtol=2.0e-12, atol=2.0e-14)


def test_canonical_parameter_map_contains_only_inertia_noise_fields():
    params = two_component.TwoComponentParamSet.from_xi_fraction(
        ratio=0.25, Q_xitot=1.4e-24, p_xic=0.75
    )
    assert params._fields == ("ratio", "Q_xitot", "p_xic")
    assert params.x_c == pytest.approx(0.8)
    assert params.x_s == pytest.approx(0.2)
    assert params.Q_xic == pytest.approx(1.05e-24)
    assert params.Q_xis == pytest.approx(0.35e-24)


def test_reduced_dynamics_are_jittable_and_differentiable():
    dts = np.array([1.0e-4, 10.0, 1.0e5])

    def total(theta):
        F, Q, B = two_component.make_KFmats_FQB_2C_xi3(
            dts=dts,
            tau=jax.numpy.exp(theta),
            lag=2.0e-4,
            omgc_dot=-7.0e-12,
            ratio=0.25,
            Q_xitot=1.0e-24,
            p_xic=0.4,
        )
        return jax.numpy.sum(F) + jax.numpy.sum(Q) + jax.numpy.sum(B)

    value, gradient = jax.jit(jax.value_and_grad(total))(jax.numpy.log(73.0))
    assert np.isfinite(value)
    assert np.isfinite(gradient)
    assert gradient != 0.0
