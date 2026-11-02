import numpy as np
import pytest

from psrspin.reference import (
    make_two_component_fqb_van_loan,
    make_two_component_fqb_van_loan_four_state,
    project_four_state_to_observed_three_state,
)
from psrspin.statespace.models import two_component

PARAMS = {
    "lag": -2.5e-3,
    "omgc_dot": 7.0e-12,
    "ratio": 0.23 / 0.77,
    "C_xi": np.diag([2.44e-24, 1.56e-24]),
}


@pytest.mark.parametrize("tau", [0.02, 1234.5, 1.0e8])
@pytest.mark.parametrize("torque_correlation", [-1.0, -0.5, 0.0, 0.5, 1.0])
def test_projected_four_state_oracle_agrees_with_production(tau, torque_correlation):
    dts = tau * np.array([0.0, 1.0e-12, 2.0e-8, 3.0e-3, 0.07, 1.3, 40.0, 8.0e4])
    C_xi = PARAMS["C_xi"].copy()
    C12 = torque_correlation * np.sqrt(C_xi[0, 0] * C_xi[1, 1])
    C_xi[0, 1] = C_xi[1, 0] = C12
    reference_parameters = PARAMS | {"C_xi": C_xi}
    F4, Q4, B4 = make_two_component_fqb_van_loan_four_state(
        dts, tau=tau, **reference_parameters
    )
    F_reference, Q_reference, B_reference = project_four_state_to_observed_three_state(
        F4, Q4, B4
    )
    params = two_component.TwoComponentParamSet(
        tau=tau,
        ratio=PARAMS["ratio"],
        C_xi=C_xi,
    )
    F_production, Q_production, B_production = two_component.make_KFmats_FQB_phic_omgc_omgs(
        dts=dts, params=params, lag=PARAMS["lag"], omgc_dot=PARAMS["omgc_dot"]
    )

    assert F4.shape == (dts.size, 4, 4)
    assert Q4.shape == (dts.size, 4, 4)
    assert B4.shape == (dts.size, 4)
    np.testing.assert_allclose(
        F_reference, np.asarray(F_production), rtol=2.0e-11, atol=2.0e-13
    )
    np.testing.assert_allclose(
        Q_reference, np.asarray(Q_production), rtol=1.0e-8, atol=1.0e-39
    )
    np.testing.assert_allclose(
        B_reference, np.asarray(B_production), rtol=1.0e-10, atol=2.0e-15
    )


@pytest.mark.parametrize("crust_fraction", [0.0, 1.0e-6, 0.61, 1.0 - 1.0e-6, 1.0])
def test_process_covariance_matches_oracle_near_torque_endpoints(crust_fraction):
    _PARAMS = {
        "tau": 1e8,
        "ratio": 1.0,
        "lag": 0.0,
        "omgc_dot": 0.0,
    }
    switch = two_component.TAYLOR_THRESHOLD
    u = np.array(
        [1.0e-8, 9.9e-6, 1.01e-5, 0.99 * switch, 1.01 * switch, 0.099, 0.1, 0.101]
    )
    dts = u * _PARAMS["tau"]
    C_xi = 1.0e-24 * np.diag([crust_fraction, 1.0 - crust_fraction])
    F4, Q4, B4 = make_two_component_fqb_van_loan_four_state(
        dts, C_xi=C_xi, **_PARAMS
    )
    _, Q_ref, _ = project_four_state_to_observed_three_state(F4, Q4, B4)
    params = two_component.TwoComponentParamSet(
        tau=_PARAMS["tau"],
        ratio=_PARAMS["ratio"],
        C_xi=C_xi,
    )
    _, Q_production, _ = two_component.make_KFmats_FQB_phic_omgc_omgs(
        dts=dts, params=params, lag=_PARAMS["lag"], omgc_dot=_PARAMS["omgc_dot"]
    )
    np.testing.assert_allclose(np.asarray(Q_production), Q_ref, rtol=1.0e-8, atol=0.0)


def test_reduced_reference_is_exact_projection_of_full_oracle():
    dts = 73.0 * np.array([1.0e-7, 0.03, 2.0, 80.0])
    projected = project_four_state_to_observed_three_state(
        *make_two_component_fqb_van_loan_four_state(dts, tau=73.0, **PARAMS)
    )
    reduced = make_two_component_fqb_van_loan(dts, tau=73.0, **PARAMS)
    for direct, expected in zip(reduced, projected):
        np.testing.assert_array_equal(direct, expected)


def test_van_loan_covariances_are_symmetric_and_positive_semidefinite():
    dts = 73.0 * np.array([1.0e-12, 1.0e-7, 0.03, 2.0, 80.0, 8.0e4])
    _, covariances, _ = make_two_component_fqb_van_loan_four_state(
        dts, tau=73.0, **PARAMS
    )

    for covariance in covariances:
        np.testing.assert_array_equal(covariance, covariance.T)
        standard_deviation = np.sqrt(np.diag(covariance))
        correlation = covariance / np.outer(standard_deviation, standard_deviation)
        assert np.linalg.eigvalsh(correlation)[0] >= -2.0e-11


def test_van_loan_zero_interval_has_exact_identity_transition():
    F, Q, B = make_two_component_fqb_van_loan_four_state(
        np.array([0.0]), tau=73.0, **PARAMS
    )
    np.testing.assert_array_equal(F[0], np.eye(4))
    np.testing.assert_array_equal(Q[0], np.zeros((4, 4)))
    np.testing.assert_array_equal(B[0], np.zeros(4))


def test_van_loan_zero_torque_has_zero_process_covariance():
    dts = 73.0 * np.array([0.0, 1.0e-12, 0.03, 2.0, 8.0e4])
    parameters = PARAMS | {"C_xi": np.zeros((2, 2))}
    _, Q, _ = make_two_component_fqb_van_loan_four_state(
        dts, tau=73.0, **parameters
    )
    np.testing.assert_array_equal(Q, np.zeros((dts.size, 4, 4)))


@pytest.mark.parametrize(
    "C_xi",
    [
        pytest.param(np.diag([1.0, -0.5]), id="negative_diagonal"),
        pytest.param(
            np.array([[1.0, 2.0], [2.0, 1.0]]), id="excessive_cross_correlation"
        ),
    ],
)
def test_van_loan_rejects_invalid_torque_covariance(C_xi):
    with pytest.raises(ValueError, match="C_xi.*positive semidefinite"):
        make_two_component_fqb_van_loan_four_state(
            np.array([1.0]),
            tau=2.0,
            ratio=1.0,
            C_xi=C_xi,
            lag=0.0,
            omgc_dot=0.0,
        )
