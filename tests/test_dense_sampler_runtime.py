from __future__ import annotations

import numpy as np

from timkf.kalman import KalmanFilterStandard
from timkf.models import ModelConfig, TwoComponentPhaseModelWithDM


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
    cfg = ModelConfig(
        numeric_impl="numpy",
        IS_RESIDUAL=True,
        Omega_ref=100.0,
        Omega_dot_ref=-1e-10,
    )
    return TwoComponentPhaseModelWithDM(
        model_config=cfg,
        times=times,
        data=y_by_epoch,
        measurement_cov_diag=var_by_epoch,
        nu_ep_MHz=nu_by_epoch,
    )


def _base_params() -> dict[str, float]:
    return {
        "tau": 1e6,
        "lag": 1e-5,
        "delta_omgc_dot": 0.0,
        "ratio": 0.2,
        "Qc": 1e-30,
        "Qs": 1e-30,
        "Qdm": 1e-26,
        "EFAC": 1.0,
        "EQUAD": 1e-5,
        "jitter": 1e-6,
        "delta_phic_0": 0.0,
        "delta_phis_0": 0.0,
        "delta_omgc_0": 0.0,
        "delta_omgs_0": 0.0,
        "delta_dm_0": 0.0,
    }


def test_prepare_cache_reuse_and_dense_shapes():
    model = _make_model()
    params = _base_params()

    prepared1 = model.prepare(dict(params))
    ll1 = KalmanFilterStandard(prepared1).get_likelihood()
    counters1 = model.get_cache_counters()
    assert np.isfinite(float(ll1))
    assert counters1 == {
        "dynamics_rebuild": 1,
        "noise_rebuild": 1,
        "init_rebuild": 1,
    }
    assert prepared1.y.shape == (3, 2)
    assert prepared1.H.shape == (3, 2, 5)
    assert prepared1.R.shape == (3, 2, 2)

    prepared2 = model.prepare(dict(params))
    ll2 = KalmanFilterStandard(prepared2).get_likelihood()
    counters2 = model.get_cache_counters()
    assert np.isfinite(float(ll2))
    assert counters2 == counters1

    params["EFAC"] = 1.1
    prepared3 = model.prepare(dict(params))
    ll3 = KalmanFilterStandard(prepared3).get_likelihood()
    counters3 = model.get_cache_counters()
    assert np.isfinite(float(ll3))
    assert counters3["dynamics_rebuild"] == counters2["dynamics_rebuild"]
    assert counters3["noise_rebuild"] == counters2["noise_rebuild"] + 1
    assert counters3["init_rebuild"] == counters2["init_rebuild"] + 1
