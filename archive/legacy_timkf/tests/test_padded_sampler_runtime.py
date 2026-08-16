from __future__ import annotations

import numpy as np

from timkf.constants import DEFAULT_SYSTEM_TAG
from timkf.kalman import KalmanFilterStandard
from timkf.models import TwoComponentPhaseModelWithDM


def _make_model() -> TwoComponentPhaseModelWithDM:
    times = np.array([0.0, 7.0 * 86400.0, 14.0 * 86400.0], dtype=np.float64)
    y_by_epoch = [
        np.array([0.0], dtype=np.float64),
        np.array([1e-4, -2e-4], dtype=np.float64),
        np.array([3e-4], dtype=np.float64),
    ]
    var_by_epoch = [
        np.array([1e-6], dtype=np.float64),
        np.array([1e-6, 2e-6], dtype=np.float64),
        np.array([1e-6], dtype=np.float64),
    ]
    nu_by_epoch = [
        np.array([1400.0], dtype=np.float64),
        np.array([1400.0, 800.0], dtype=np.float64),
        np.array([1400.0], dtype=np.float64),
    ]
    return TwoComponentPhaseModelWithDM(
        times=times,
        data=y_by_epoch,
        meas_cov_diag=var_by_epoch,
        nu_ep_MHz=nu_by_epoch,
        omega_ref=100.0,
        data_mode="nb",
        dm_process="rw",
        system_tag_by_epoch=[
            np.full(v.shape, DEFAULT_SYSTEM_TAG, dtype=object) for v in y_by_epoch
        ],
        numeric_impl="numpy",
    )


def _base_params() -> dict[str, float]:
    return {
        "tau": 1e6,
        "lag": 1e-5,
        "delta_omgc_dot": 0.0,
        "ratio": 0.25,
        "Q_xitot": 2e-30,
        "p_xic": 0.5,
        "Qdm": 1e-26,
        "EFAC_GLOBAL": 1.0,
        "EQUAD_GLOBAL": 1e-5,
        "jitter_GLOBAL": 1e-6,
        "delta_phic_0": 0.0,
        "delta_phis_0": 0.0,
        "delta_omgc_0": 0.0,
        "delta_dm_0": 0.0,
    }


def test_prepare_cache_reuse_and_padded_shapes():
    model = _make_model()
    params = _base_params()

    prepared1 = model.prepare(dict(params))
    ll1 = KalmanFilterStandard(prepared1).get_likelihood()
    assert np.isfinite(float(ll1))
    assert prepared1.y.shape == (3, 2)
    assert prepared1.H.shape == (3, 2, 5)
    assert prepared1.R.shape == (3, 2, 2)

    prepared2 = model.prepare(dict(params))
    ll2 = KalmanFilterStandard(prepared2).get_likelihood()
    assert np.isfinite(float(ll2))
    assert np.isclose(float(ll2), float(ll1))

    params["EFAC_GLOBAL"] = 1.1
    prepared3 = model.prepare(dict(params))
    ll3 = KalmanFilterStandard(prepared3).get_likelihood()
    assert np.isfinite(float(ll3))
    assert not np.isclose(float(ll3), float(ll2))
