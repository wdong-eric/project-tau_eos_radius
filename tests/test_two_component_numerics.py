import numpy as np
import pytest

from timkf.kalman import KalmanFilterStandard, PreparedKFInputs
from timkf.models import TwoComponentPhaseModel
from timkf.models.two_component.numerics import jax_impl, numpy_impl
from timkf.models.two_component.param_maps import ParamSet2C


def test_two_component_numpy_and_jax_fqb_agree_for_asymmetric_xi_split():
    params = {
        "tau": 1234.5,
        "lag": 2.5e-3,
        "d_omgc_dot": -7e-12,
        "ratio": 0.23 / 0.77,
        "Q_xitot": 4e-24,
        "p_xic": 0.61,
    }
    dts = np.array([1e-3, 0.2, 50.0, 5000.0], dtype=np.float64)

    f_np, q_np, b_np = numpy_impl.make_KFmats_FQB_2C_xi(dts=dts, **params)
    f_jax, q_jax, b_jax = jax_impl.make_KFmats_FQB_2C_xi(dts=dts, **params)

    np.testing.assert_allclose(
        np.asarray(f_jax), np.asarray(f_np), rtol=1e-10, atol=0.0
    )
    np.testing.assert_allclose(
        np.asarray(q_jax), np.asarray(q_np), rtol=1e-10, atol=1e-28
    )
    np.testing.assert_allclose(
        np.asarray(b_jax), np.asarray(b_np), rtol=1e-10, atol=0.0
    )


def test_two_component_legacy_qc_qs_mapping_matches_explicit_xi_basis():
    legacy = dict(
        tau=987.0,
        lag=-1.7e-3,
        d_omgc_dot=3.1e-12,
        ratio=0.37,
        Qc=2.3e-24,
        Qs=7.1e-25,
    )
    params = ParamSet2C.from_legacy_qc_qs_ratio(
        Qc=legacy["Qc"],
        Qs=legacy["Qs"],
        ratio=legacy["ratio"],
    )
    canonical = dict(
        tau=legacy["tau"],
        lag=legacy["lag"],
        d_omgc_dot=legacy["d_omgc_dot"],
        ratio=params.ratio,
        Q_xitot=params.Q_xitot,
        p_xic=params.p_xic,
    )
    dts = np.array([2e-3, 0.4, 20.0, 2000.0], dtype=np.float64)

    for impl in (numpy_impl, jax_impl):
        f_legacy, q_legacy, b_legacy = impl.make_KFmats_FQB_2C_legacy_qc_qs(
            dts=dts, **legacy
        )
        f_xi, q_xi, b_xi = impl.make_KFmats_FQB_2C_xi(dts=dts, **canonical)

        np.testing.assert_allclose(
            np.asarray(f_legacy), np.asarray(f_xi), rtol=1e-12, atol=0.0
        )
        np.testing.assert_allclose(
            np.asarray(q_legacy), np.asarray(q_xi), rtol=1e-12, atol=1e-30
        )
        np.testing.assert_allclose(
            np.asarray(b_legacy), np.asarray(b_xi), rtol=1e-12, atol=0.0
        )


def test_two_component_mpmath_fqb_agree_for_asymmetric_xi_split_when_available():
    pytest.importorskip("mpmath")
    from timkf.models.two_component.numerics import mpmath_impl

    params = {
        "tau": 1234.5,
        "lag": 2.5e-3,
        "d_omgc_dot": -7e-12,
        "ratio": 0.23 / 0.77,
        "Q_xitot": 4e-24,
        "p_xic": 0.61,
    }
    dts = np.array([1e-3, 0.2, 50.0, 5000.0], dtype=np.float64)

    f_np, q_np, b_np = numpy_impl.make_KFmats_FQB_2C_xi(dts=dts, **params)
    f_mp, q_mp, b_mp = mpmath_impl.make_KFmats_FQB_2C_xi(
        dts=dts,
        tau=params["tau"],
        lag=params["lag"],
        omgc_dot=params["d_omgc_dot"],
        ratio=params["ratio"],
        Q_xitot=params["Q_xitot"],
        p_xic=params["p_xic"],
    )

    np.testing.assert_allclose(
        np.asarray(f_mp, dtype=np.float64), np.asarray(f_np), rtol=1e-10, atol=0.0
    )
    np.testing.assert_allclose(
        np.asarray(q_mp, dtype=np.float64), np.asarray(q_np), rtol=1e-10, atol=1e-28
    )
    np.testing.assert_allclose(
        np.asarray(b_mp, dtype=np.float64), np.asarray(b_np), rtol=1e-10, atol=0.0
    )


def test_two_component_param_set_exposes_lazy_dynamics_quantities():
    params = ParamSet2C.from_xi_fraction(
        ratio=0.25,
        Q_xitot=1.4e-24,
        p_xic=0.75,
        tau=10.0,
        lag=2.0,
        omgc_dot=-3.0,
    )

    assert params.x_c == pytest.approx(0.8)
    assert params.x_s == pytest.approx(0.2)
    assert params.Q_xic == pytest.approx(1.05e-24)
    assert params.Q_xis == pytest.approx(0.35e-24)
    assert params.Qc == pytest.approx(1.05e-24 / 0.8**2)
    assert params.Qs == pytest.approx(0.35e-24 / 0.2**2)
    assert params.tauc == pytest.approx(50.0)
    assert params.taus == pytest.approx(12.5)
    assert params.Nc == pytest.approx(-3.0 + 0.2 * 2.0 / 10.0)
    assert params.Ns == pytest.approx(-3.0 - 0.8 * 2.0 / 10.0)


def test_two_component_phase_model_prepares_phase_only_kf_inputs():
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
    system_by_epoch = [
        np.array(["UTMOST"]),
        np.array(["UTMOST", "UTMOST"]),
        np.array(["UTMOST"]),
        np.array(["UTMOST"]),
    ]
    model = TwoComponentPhaseModel(
        times=times,
        data=y_by_epoch,
        meas_cov_diag=var_by_epoch,
        omega_ref=100.0,
        system_tag_by_epoch=system_by_epoch,
        numeric_impl="jax",
    )

    params = {
        "delta_phic_0": 0.0,
        "delta_phis_0": 0.0,
        "delta_omgc_0": 0.0,
        "delta_omgc_dot": 1.0e-12,
        "tau": 100.0,
        "lag": 1.0e-6,
        "ratio": 0.25,
        "Q_xitot": 1.0e-24,
        "p_xic": 0.4,
        "EFAC_UTMOST": 1.0,
        "EQUAD_UTMOST": 0.0,
        "jitter_UTMOST": 0.0,
    }
    prepared = model.prepare(params)
    ll = KalmanFilterStandard(prepared).get_likelihood()

    assert isinstance(prepared, PreparedKFInputs)
    assert prepared.y.shape == (4, 2)
    assert prepared.H.shape == (4, 2, 4)
    assert prepared.F.shape == (3, 4, 4)
    assert prepared.Q.shape == (3, 4, 4)
    assert prepared.B.shape == (3, 4)
    assert np.isfinite(float(ll))
    assert np.isclose(float(model.loglike(params)), float(ll))
