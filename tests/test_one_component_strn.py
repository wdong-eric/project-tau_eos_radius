import jax
import numpy as np

from psrspin.statespace.models import one_component


def test_one_component_strn_jax_fqb_matches_analytic_formula():
    dts = np.array([0.125, 3.0, 17.5, 123.0], dtype=np.float64)
    delta_omgc_dot = -2.5e-13
    Qc = 4.0e-24

    F, Q, B = one_component.make_KFmats_FQB_1C_STRN(
        dts=dts,
        delta_omgc_dot=delta_omgc_dot,
        Qc=Qc,
    )

    expected_F = np.zeros((dts.size, 2, 2), dtype=np.float64)
    expected_F[:, 0, 0] = 1.0
    expected_F[:, 0, 1] = dts
    expected_F[:, 1, 1] = 1.0
    expected_B = delta_omgc_dot * np.column_stack((0.5 * dts**2, dts))
    expected_Q = np.zeros((dts.size, 2, 2), dtype=np.float64)
    expected_Q[:, 0, 0] = Qc * dts**3 / 3.0
    expected_Q[:, 0, 1] = Qc * dts**2 / 2.0
    expected_Q[:, 1, 0] = expected_Q[:, 0, 1]
    expected_Q[:, 1, 1] = Qc * dts

    np.testing.assert_allclose(F, expected_F, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(B, expected_B, rtol=1.0e-14, atol=0.0)
    np.testing.assert_allclose(Q, expected_Q, rtol=1.0e-14, atol=0.0)


def test_one_component_strn_zero_qc_is_deterministic():
    _, Q, _ = one_component.make_KFmats_FQB_1C_STRN(
        dts=np.array([0.5, 4.0, 64.0]),
        delta_omgc_dot=1.0e-12,
        Qc=0.0,
    )

    np.testing.assert_array_equal(Q, np.zeros((3, 2, 2)))


def test_one_component_strn_dynamics_are_differentiable_in_qc():
    covariance = lambda Qc: one_component.make_KFmats_FQB_1C_STRN(
        dts=np.array([2.0]), delta_omgc_dot=0.0, Qc=Qc
    )[1][0, 1, 1]

    assert np.isclose(float(jax.grad(covariance)(3.0e-9)), 2.0)
