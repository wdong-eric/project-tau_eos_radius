import numpy as np
import pytest

from timkf.models.two_component.numerics import jax_impl, numpy_impl


def test_two_component_numpy_and_jax_fqb_agree_for_asymmetric_split():
    params = {
        "tau": 1234.5,
        "lag": 2.5e-3,
        "d_omgc_dot": -7e-12,
        "x_s": 0.23,
        "Qtot": 4e-24,
        "fqs": 0.61,
    }
    dts = np.array([1e-3, 0.2, 50.0, 5000.0], dtype=np.float64)

    f_np, q_np, b_np = numpy_impl.make_KFmats_FQB_2C(dts=dts, **params)
    f_jax, q_jax, b_jax = jax_impl.make_KFmats_FQB_2C(dts=dts, **params)

    np.testing.assert_allclose(
        np.asarray(f_jax), np.asarray(f_np), rtol=1e-10, atol=0.0
    )
    np.testing.assert_allclose(
        np.asarray(q_jax), np.asarray(q_np), rtol=1e-10, atol=1e-28
    )
    np.testing.assert_allclose(
        np.asarray(b_jax), np.asarray(b_np), rtol=1e-10, atol=0.0
    )


def test_two_component_mpmath_fqb_agree_for_asymmetric_split_when_available():
    pytest.importorskip("mpmath")
    from timkf.models.two_component.numerics import mpmath_impl

    params = {
        "tau": 1234.5,
        "lag": 2.5e-3,
        "d_omgc_dot": -7e-12,
        "x_s": 0.23,
        "Qtot": 4e-24,
        "fqs": 0.61,
    }
    dts = np.array([1e-3, 0.2, 50.0, 5000.0], dtype=np.float64)

    f_np, q_np, b_np = numpy_impl.make_KFmats_FQB_2C(dts=dts, **params)
    f_mp, q_mp, b_mp = mpmath_impl.make_KFmats_FQB_2C(
        dts=dts,
        tau=params["tau"],
        lag=params["lag"],
        omgc_dot=params["d_omgc_dot"],
        x_s=params["x_s"],
        Qtot=params["Qtot"],
        fqs=params["fqs"],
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
