import numpy as np

from timkf.kalman import KalmanFilterStandard
from timkf.models import ModelConfig, TwoComponentPhaseModelWithDM
from timkf.simulation import simulate_two_component_dm_epochs


def test_two_component_dm_injection_smoke():
    # Observation setup (fixed multiband per epoch for robust DM leverage).
    n_obs = 80
    times = np.arange(n_obs, dtype=np.float64)
    nu_fixed = np.array([700.0, 900.0, 1400.0, 2200.0], dtype=np.float64)
    nu_ep = [nu_fixed.copy() for _ in range(n_obs)]
    var_diag = [
        np.full(nu_fixed.shape[0], 5e-7, dtype=np.float64) for _ in range(n_obs)
    ]

    cfg = ModelConfig(
        numeric_impl="numpy",
        subtract_linear_trend=False,
        subtract_quadratic_trend=False,
        Omega_ref=120.0,
        Omega_dot_ref=0.0,
        IS_RESIDUAL=False,
    )

    # Parameters required by the current two-component + DM model contract.
    true_params = {
        "tau": 25.0,
        "lag": 2.5e-3,
        "delta_omgc_dot": -1e-10,
        "ratio": 8.0,
        "Qc": 2e-24,
        "Qs": 1e-24,
        "Qdm": 5e-8,
        "delta_omgc_0": 0.02,
        "delta_phic_0": 0.2,
        "delta_phis_0": 0.2,
        "delta_omgs_0": 0.0,
        "delta_dm_0": 0.0,
        "EFAC": 1.0,
        "EQUAD": 0.0,
        "jitter": 0.0,
    }

    sim = simulate_two_component_dm_epochs(
        times=times,
        nu_ep_MHz=nu_ep,
        measurement_cov_diag=var_diag,
        model_config=cfg,
        params=true_params,
        seed=20260303,
    )

    # Inference model on injected data.
    model = TwoComponentPhaseModelWithDM(
        model_config=cfg,
        times=times,
        data=sim["y_by_epoch"],
        measurement_cov_diag=var_diag,
        nu_ep_MHz=nu_ep,
    )
    prepared = model.prepare(true_params)
    kf = KalmanFilterStandard(prepared)
    ll = kf.get_likelihood()
    assert np.isfinite(float(ll))

    states = kf.get_states()
    dm_filt = np.asarray(states.x_filt)[:, 4]
    dm_true = np.asarray(sim["x_true"][1:, 4])
    corr = np.corrcoef(dm_filt, dm_true)[0, 1]

    # Smoke-level recovery check: filtered DM should track injected DM trend.
    assert np.isfinite(corr)
    assert corr > 0.2
