import numpy as np
import pytest

from timkf.models.two_component.numerics import jax_impl
from timkf.reference import make_two_component_fqb_van_loan

PARAMS = {
    "lag": -2.5e-3,
    "d_omgc_dot": 7.0e-12,
    "ratio": 0.23 / 0.77,
    "Q_xitot": 4.0e-24,
    "p_xic": 0.61,
}


@pytest.mark.parametrize("tau", [0.02, 1234.5, 1e8])
def test_van_loan_reference_agrees_with_production_over_wide_intervals(tau):
    dts_over_tau = np.array(
        [0.0, 1.0e-12, 2.0e-8, 3.0e-3, 0.07, 1.3, 40.0, 8.0e4]
    )
    dts = tau * dts_over_tau

    F_reference, Q_reference, B_reference = make_two_component_fqb_van_loan(
        dts, tau=tau, **PARAMS
    )
    F_production, Q_production, B_production = (
        jax_impl.make_KFmats_FQB_2C_xi3(dts=dts, tau=tau, **PARAMS)
    )

    np.testing.assert_allclose(
        F_reference, np.asarray(F_production), rtol=2.0e-11, atol=2.0e-13
    )
    np.testing.assert_allclose(
        Q_reference, np.asarray(Q_production), rtol=1.0e-8, atol=1.0e-39
    )
    np.testing.assert_allclose(
        B_reference, np.asarray(B_production), rtol=1.0e-10, atol=2.0e-15
    )


def test_van_loan_covariances_are_symmetric_and_positive_semidefinite():
    tau = 73.0
    dts = tau * np.array([1.0e-12, 1.0e-7, 0.03, 2.0, 80.0, 8.0e4])
    _, covariances, _ = make_two_component_fqb_van_loan(
        dts, tau=tau, **PARAMS
    )

    for covariance in covariances:
        np.testing.assert_array_equal(covariance, covariance.T)
        standard_deviation = np.sqrt(np.diag(covariance))
        correlation = covariance / np.outer(standard_deviation, standard_deviation)
        assert np.linalg.eigvalsh(correlation)[0] >= -2.0e-11


def test_van_loan_zero_interval_has_exact_identity_transition():
    F, Q, B = make_two_component_fqb_van_loan(
        np.array([0.0]), tau=73.0, **PARAMS
    )

    np.testing.assert_array_equal(F[0], np.eye(3))
    np.testing.assert_array_equal(Q[0], np.zeros((3, 3)))
    np.testing.assert_array_equal(B[0], np.zeros(3))
