import numpy as np
import pytest

from timkf.kalman import KalmanFilterStandard, PreparedKFInputs
from timkf.models import OneComponentStochasticTorquePhaseModel
from timkf.models.one_component.strn.numerics import strn1c_jax
from timkf.models.one_component.wtn.phase import WTN1CPhaseModel


def test_one_component_strn_jax_fqb_matches_analytic_formula():
    dts = np.array([0.125, 3.0, 17.5, 123.0], dtype=np.float64)
    delta_omgc_dot = -2.5e-13
    Qc = 4.0e-24

    F, Q, B = strn1c_jax.make_KFmats_FQB_1C_STRN(
        dts=dts,
        delta_omgc_dot=delta_omgc_dot,
        Qc=Qc,
    )

    F_expected = np.zeros((dts.size, 2, 2), dtype=np.float64)
    F_expected[:, 0, 0] = 1.0
    F_expected[:, 0, 1] = dts
    F_expected[:, 1, 1] = 1.0

    B_expected = delta_omgc_dot * np.column_stack((0.5 * dts**2, dts))

    Q_expected = np.zeros((dts.size, 2, 2), dtype=np.float64)
    Q_expected[:, 0, 0] = Qc * dts**3 / 3.0
    Q_expected[:, 0, 1] = Qc * dts**2 / 2.0
    Q_expected[:, 1, 0] = Q_expected[:, 0, 1]
    Q_expected[:, 1, 1] = Qc * dts

    np.testing.assert_allclose(np.asarray(F), F_expected, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(np.asarray(B), B_expected, rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(np.asarray(Q), Q_expected, rtol=1e-14, atol=0.0)


def test_one_component_strn_zero_qc_reduces_to_deterministic_wtn_covariance():
    dts = np.array([0.5, 4.0, 64.0], dtype=np.float64)

    _F, Q, _B = strn1c_jax.make_KFmats_FQB_1C_STRN(
        dts=dts,
        delta_omgc_dot=1.0e-12,
        Qc=0.0,
    )

    np.testing.assert_array_equal(np.asarray(Q), np.zeros((dts.size, 2, 2)))


def _strn_model():
    times = np.array([0.0, 10.0, 30.0, 75.0], dtype=np.float64)
    y_by_epoch = [
        np.array([0.0], dtype=np.float64),
        np.array([1.0e-4, -1.5e-4], dtype=np.float64),
        np.array([2.0e-4], dtype=np.float64),
        np.array([2.5e-4], dtype=np.float64),
    ]
    var_by_epoch = [
        np.array([1.0e-6], dtype=np.float64),
        np.array([1.0e-6, 2.0e-6], dtype=np.float64),
        np.array([1.5e-6], dtype=np.float64),
        np.array([1.0e-6], dtype=np.float64),
    ]
    return OneComponentStochasticTorquePhaseModel(
        times=times,
        data=y_by_epoch,
        meas_cov_diag=var_by_epoch,
        numeric_impl="jax",
    )


def _strn_params():
    return {
        "delta_phic_0": 0.0,
        "delta_omgc_0": 0.0,
        "delta_omgc_dot": 1.0e-10,
        "Qc": 2.0e-18,
        "EFAC_GLOBAL": 1.0,
        "EQUAD_GLOBAL": 1.0e-7,
        "jitter_GLOBAL": 1.0e-8,
    }


def _wtn_model():
    times = np.array([0.0, 10.0, 30.0, 75.0], dtype=np.float64)
    y_by_epoch = [
        np.array([0.0], dtype=np.float64),
        np.array([1.0e-4, -1.5e-4], dtype=np.float64),
        np.array([2.0e-4], dtype=np.float64),
        np.array([2.5e-4], dtype=np.float64),
    ]
    var_by_epoch = [
        np.array([1.0e-6], dtype=np.float64),
        np.array([1.0e-6, 2.0e-6], dtype=np.float64),
        np.array([1.5e-6], dtype=np.float64),
        np.array([1.0e-6], dtype=np.float64),
    ]
    return WTN1CPhaseModel(
        times=times,
        data=y_by_epoch,
        meas_cov_diag=var_by_epoch,
        numeric_impl="jax",
    )


def test_one_component_strn_prepare_outputs_padded_inputs_for_kf():
    model = _strn_model()
    prepared = model.prepare(_strn_params())

    assert isinstance(prepared, PreparedKFInputs)
    assert prepared.y.shape == (4, 2)
    assert prepared.H.shape == (4, 2, 2)
    assert prepared.R.shape == (4, 2, 2)
    assert prepared.F.shape == (3, 2, 2)
    assert prepared.Q.shape == (3, 2, 2)
    assert prepared.B.shape == (3, 2)
    assert tuple(np.asarray(prepared.obs_dim_by_epoch)) == (1, 2, 1, 1)
    np.testing.assert_allclose(
        np.asarray(prepared.H)[:, :, 0], np.asarray(prepared.mask)
    )
    np.testing.assert_allclose(np.asarray(prepared.H)[:, :, 1], 0.0)


def test_one_component_strn_jax_parallel_likelihood_is_finite():
    model = _strn_model()
    prepared = model.prepare(_strn_params())
    ll = KalmanFilterStandard(prepared).get_likelihood(use_pkf=True)
    model_ll = model.loglike(_strn_params(), use_pkf=True)

    assert np.isfinite(float(ll))
    assert np.isclose(float(model_ll), float(ll))


def test_one_component_wtn_loglike_applies_fixed_zero_qc():
    model = _wtn_model()
    params = dict(_strn_params())
    params.pop("Qc")

    prepared = model.prepare(params)
    ll = KalmanFilterStandard(prepared).get_likelihood()

    assert np.isfinite(float(model.loglike(params)))
    assert np.isclose(float(model.loglike(params)), float(ll))
    with pytest.raises(ValueError, match="WTN fixes Qc=0"):
        model.loglike({**params, "Qc": 0.0})


def test_one_component_strn_rejects_non_jax_backend():
    with pytest.raises(ValueError, match="supports numeric_impl='jax'"):
        OneComponentStochasticTorquePhaseModel(
            times=np.array([0.0, 1.0], dtype=np.float64),
            data=np.array([0.0, 0.1], dtype=np.float64),
            meas_cov_diag=np.array([1.0e-6, 1.0e-6], dtype=np.float64),
            numeric_impl="numpy",
        )
