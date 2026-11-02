import jax
import numpy as np
import pytest
from scipy.integrate import quad_vec
from scipy.linalg import expm

from psrspin.statespace.models import two_component


@pytest.mark.parametrize("u", [0.0, 1.0e-12, 0.03, 0.8, 4.0, 40.0])
@pytest.mark.parametrize("ratio", [1.0e-12, 0.37, 100.0])
def test_scaled_departure_transition_matches_drift_exponential(u, ratio):
    """The amplitude-state transition is inertia independent and retains the OU tail."""
    tau = 73.0
    params = two_component.TwoComponentParamSet(
        tau=tau,
        ratio=ratio,
        C_xi=np.diag([2.44e-24, 1.56e-24]),
    )
    F, _, _ = two_component.make_KFmats_FQB_phic_omgc_xsdlag(
        dts=np.array([tau * u]), params=params, omgc_dot=-8.0e-9
    )

    # In dimensionless time, use state (delta_phi_c / tau, delta_omega_c, a).
    drift = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]])
    scale = np.diag([tau, 1.0, 1.0])
    scale_inv = np.diag([1.0 / tau, 1.0, 1.0])
    expected = scale @ expm(u * drift) @ scale_inv
    np.testing.assert_allclose(np.asarray(F)[0], expected, rtol=2.0e-12, atol=0.0)


@pytest.mark.parametrize("ratio", [1.0e-12, 0.37, 100.0])
@pytest.mark.parametrize(
    "u", [0.0, 1.0e-12, 1.0e-8, 0.00099, 0.00101, 0.099, 0.101, 0.8, 4.0, 40.0]
)
def test_scaled_departure_covariance_matches_noise_integral(ratio, u):
    """Check both torque responses, including physical cross-covariance cancellation."""
    tau = 73.0
    Q_xitot = 4.0e-24
    # State (delta_phi_c / tau, delta_omega_c, a), time u = t / tau.
    drift = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]])
    torque_directions = np.array([[0.0, 0.0], [1.0 + ratio, 0.0], [-ratio, 1.0]])

    def noise_response_outer_products(fraction):
        responses = expm(u * fraction * drift) @ torque_directions
        crust, superfluid = responses.T
        return np.stack(
            [
                np.outer(crust, crust),
                np.outer(superfluid, superfluid),
                np.outer(crust, superfluid) + np.outer(superfluid, crust),
            ]
        )

    integrated, _ = quad_vec(
        noise_response_outer_products, 0.0, 1.0, epsabs=0.0, epsrel=1.0e-12
    )
    scale = np.diag([tau, 1.0, 1.0])
    crust, superfluid, cross = Q_xitot * tau * u * (scale @ integrated @ scale)
    noise_fractions = [0.0, 0.61, 1.0]
    if u > 0.0:
        # Independently locate each cross-covariance zero from the two responses.
        for row in (0, 1):
            noise_fractions.append(
                superfluid[row, 2] / (superfluid[row, 2] - crust[row, 2])
            )

    noise_cases = [(fraction, 0.0) for fraction in noise_fractions]
    noise_cases.extend((0.61, correlation) for correlation in (-1.0, -0.5, 0.5, 1.0))
    for crust_fraction, torque_correlation in noise_cases:
        Q_xic = Q_xitot * crust_fraction
        Q_xis = Q_xitot * (1.0 - crust_fraction)
        C12 = torque_correlation * np.sqrt(Q_xic * Q_xis)
        params = two_component.TwoComponentParamSet(
            tau=tau, ratio=ratio, C_xi=np.array([[Q_xic, C12], [C12, Q_xis]])
        )
        _, Q, _ = two_component.make_KFmats_FQB_phic_omgc_xsdlag(
            dts=np.array([tau * u]), params=params, omgc_dot=-8.0e-9
        )
        actual = np.asarray(Q)[0]
        expected = (Q_xic * crust + Q_xis * superfluid + C12 * cross) / Q_xitot
        np.testing.assert_array_equal(actual, actual.T)
        if u == 0.0:
            np.testing.assert_array_equal(actual, np.zeros((3, 3)))
            continue

        # Scale by the contributing terms, so an actual zero is not judged by
        # relative error against its nearly cancelling residual.
        contribution_scale = (
            Q_xic * np.abs(crust) + Q_xis * np.abs(superfluid) + np.abs(C12 * cross)
        ) / Q_xitot
        np.testing.assert_allclose(
            (actual - expected) / contribution_scale, 0.0, rtol=0.0, atol=1.0e-8
        )
        standard_deviation = np.sqrt(np.diag(actual))
        correlation = actual / np.outer(standard_deviation, standard_deviation)
        assert np.linalg.eigvalsh(correlation)[0] >= -2.0e-11


def test_two_component_module_exposes_only_the_reduced_state_path():
    assert hasattr(two_component, "make_KFmats_FQB_phic_omgc_omgs")
    assert hasattr(two_component, "make_KFmats_FQB_phic_omgc_xsdlag")
    assert hasattr(two_component, "make_initial_state_phic_omgc_omgs")
    assert not hasattr(two_component, "make_KFmats_FQB_2C_xi")
    assert not hasattr(two_component, "make_initial_state_2C_with_dm")


def test_initial_condition_uses_delta_lag_and_zero_covariance():
    delta_phic_0 = -0.25
    delta_omgc_0 = 3.5e-5
    lag = 1.2e-4
    delta_lag_0 = -7.0e-6
    x0, P0 = two_component.make_initial_state_phic_omgc_omgs(
        delta_phic_0, delta_omgc_0, lag, delta_lag_0
    )

    np.testing.assert_array_equal(
        np.asarray(x0),
        [delta_phic_0, delta_omgc_0, delta_omgc_0 - lag + delta_lag_0],
    )
    np.testing.assert_array_equal(np.asarray(P0), np.zeros((3, 3)))


@pytest.mark.parametrize("ratio", [1.0e-12, 0.37, 100.0])
@pytest.mark.parametrize(
    "crust_fraction, torque_correlation",
    [
        (0.0, 0.0),
        (0.61, 0.0),
        (1.0, 0.0),
        (0.61, -1.0),
        (0.61, 1.0),
    ],
)
@pytest.mark.parametrize(
    "delta_lag_0, multiplier", [(-7.0e-6, 0.0), (0.0, 0.0), (0.0, 1.0), (0.0, 100.0)]
)
def test_scaled_initial_state_preserves_physical_prior(
    ratio, crust_fraction, torque_correlation, delta_lag_0, multiplier
):
    tau = 73.0
    lag = 1.2e-4
    Q_xic = 4.0e-24 * crust_fraction
    Q_xis = 4.0e-24 * (1.0 - crust_fraction)
    C12 = torque_correlation * np.sqrt(Q_xic * Q_xis)
    params = two_component.TwoComponentParamSet(
        tau=tau,
        ratio=ratio,
        C_xi=np.array([[Q_xic, C12], [C12, Q_xis]]),
    )
    lag_variance = two_component.stationary_lag_variance(params)
    amplitude_variance = two_component.stationary_xsdlag_variance(params)
    # The scaled lag is driven by xi_s - ratio * xi_c.
    expected_amplitude_variance = 0.5 * tau * (
        ratio**2 * Q_xic - 2.0 * ratio * C12 + Q_xis
    )
    np.testing.assert_allclose(
        amplitude_variance,
        expected_amplitude_variance,
        rtol=2.0e-12,
        atol=0.0,
    )
    x_old, P_old = map(
        np.asarray,
        two_component.make_initial_state_phic_omgc_omgs(
            -0.25, 3.5e-5, lag, delta_lag_0, lag_variance=multiplier * lag_variance
        ),
    )
    x, P = map(
        np.asarray,
        two_component.make_initial_state_phic_omgc_xsdlag(
            -0.25,
            3.5e-5,
            delta_lag_0,
            x_s=params.x_s,
            xsdlag_variance=multiplier * amplitude_variance,
        ),
    )
    T = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -params.x_s, params.x_s]])
    offset = np.array([0.0, 0.0, params.x_s * lag])
    np.testing.assert_allclose(
        x, T @ x_old + offset, rtol=2.0e-12, atol=2.0e-19 * params.x_s
    )
    np.testing.assert_allclose(P, T @ P_old @ T.T, rtol=2.0e-12, atol=0.0)
    np.testing.assert_array_equal(x, [-0.25, 3.5e-5, params.x_s * delta_lag_0])
    np.testing.assert_array_equal(
        P, np.diag([0.0, 0.0, multiplier * amplitude_variance])
    )

    if multiplier == 1.0:
        # The relaxing coordinate retains its stationary variance after propagation.
        F, Q, _ = two_component.make_KFmats_FQB_phic_omgc_xsdlag(
            dts=tau * np.array([1.0e-8, 0.8, 40.0]),
            params=params,
            omgc_dot=0.0,
        )
        propagated_variance = (
            np.asarray(F)[:, 2, 2] ** 2 * P[2, 2] + np.asarray(Q)[:, 2, 2]
        )
        np.testing.assert_allclose(propagated_variance, P[2, 2], rtol=2.0e-12, atol=0.0)


def test_scaled_initial_state_requires_inertia_fraction():
    # Omitting x_s must not silently erase an explicitly supplied departure.
    with pytest.raises(TypeError, match="x_s"):
        two_component.make_initial_state_phic_omgc_xsdlag(-0.25, 3.5e-5, -7.0e-6)


@pytest.mark.parametrize("C12", [0.0, -5.0e-25, 5.0e-25, -1.0e-24, 1.0e-24])
def test_scaled_departure_builders_preserve_affine_dynamics(C12):
    """Both builders describe the same process under s = T x + offset."""
    tau = 73.0
    lag = 1.7e-3
    omgc_dot = -8.0e-9
    params = two_component.TwoComponentParamSet(
        tau=tau,
        ratio=0.37,
        C_xi=np.array(
            [
                [1.0e-24, C12],
                [C12, 1.0e-24],
            ]
        ),
    )
    dts = tau * np.array([0.0, 0.03, 0.8, 4.0])
    F_old, Q_old, B_old = map(
        np.asarray,
        two_component.make_KFmats_FQB_phic_omgc_omgs(
            dts=dts, params=params, lag=lag, omgc_dot=omgc_dot
        ),
    )
    F, Q, B = map(
        np.asarray,
        two_component.make_KFmats_FQB_phic_omgc_xsdlag(
            dts=dts, params=params, omgc_dot=omgc_dot
        ),
    )
    T = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -params.x_s, params.x_s]])
    T_inv = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 1.0 / params.x_s]])
    offset = np.array([0.0, 0.0, params.x_s * lag])
    np.testing.assert_allclose(F, T @ F_old @ T_inv, rtol=2.0e-12, atol=2.0e-14)
    np.testing.assert_allclose(Q, T @ Q_old @ T.T, rtol=2.0e-12, atol=0.0)
    np.testing.assert_allclose(
        B, B_old @ T.T + offset - F @ offset, rtol=2.0e-12, atol=2.0e-16
    )
    expected_B = np.column_stack(
        [0.5 * omgc_dot * dts**2, omgc_dot * dts, np.zeros_like(dts)]
    )
    np.testing.assert_allclose(B, expected_B, rtol=2.0e-15, atol=0.0)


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

    params = two_component.TwoComponentParamSet(
        tau=tau, ratio=ratio, C_xi=np.zeros((2, 2))
    )
    F, _, B = two_component.make_KFmats_FQB_phic_omgc_omgs(
        dts=dts,
        params=params,
        lag=lag,
        omgc_dot=delta_omgc_dot,
    )
    state, _ = two_component.make_initial_state_phic_omgc_omgs(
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


def test_canonical_parameters_preserve_torque_covariance():
    C_xi = np.array([[1.05e-24, -0.4e-24], [-0.4e-24, 0.35e-24]])
    params = two_component.TwoComponentParamSet(
        tau=73.0, ratio=0.25, C_xi=C_xi
    )
    np.testing.assert_array_equal(params.C_xi, C_xi)
    assert params.x_c == pytest.approx(0.8)
    assert params.x_s == pytest.approx(0.2)
    assert params.Q_xic == pytest.approx(1.05e-24, rel=1.0e-14, abs=0.0)
    assert params.Q_xis == pytest.approx(0.35e-24, rel=1.0e-14, abs=0.0)


@pytest.mark.parametrize(
    "builder, lag_kwargs",
    [
        (two_component.make_KFmats_FQB_phic_omgc_omgs, {"lag": 2.0e-4}),
        (two_component.make_KFmats_FQB_phic_omgc_xsdlag, {}),
    ],
)
def test_reduced_dynamics_are_jittable_and_differentiable(builder, lag_kwargs):
    dts = np.array([1.0e-4, 10.0, 1.0e5])

    def total(theta):
        params = two_component.TwoComponentParamSet(
            tau=jax.numpy.exp(theta),
            ratio=0.25,
            C_xi=np.array([[0.4e-24, -0.2e-24], [-0.2e-24, 0.6e-24]]),
        )
        F, Q, B = builder(dts=dts, params=params, omgc_dot=-7.0e-12, **lag_kwargs)
        return jax.numpy.sum(F) + jax.numpy.sum(Q) + jax.numpy.sum(B)

    value, gradient = jax.jit(jax.value_and_grad(total))(jax.numpy.log(73.0))
    assert np.isfinite(value)
    assert np.isfinite(gradient)
    assert gradient != 0.0
