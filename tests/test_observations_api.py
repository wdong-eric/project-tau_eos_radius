import numpy as np

from timkf.core.observations import build_phase_dm_observation_series


def test_build_phase_dm_observation_series_ragged():
    y = [np.array([0.1]), np.array([0.2, 0.3]), np.array([0.4])]
    r = [np.array([1e-3]), np.array([1e-3, 2e-3]), np.array([3e-3])]
    nu = [np.array([1400.0]), np.array([1400.0, 700.0]), np.array([800.0])]

    obs = build_phase_dm_observation_series(
        y,
        r,
        omega_ref=100.0,
        efac=1.0,
        equad=0.0,
        nu_ep_MHz=nu,
    )

    assert obs.n_obs == 3
    assert obs.is_ragged
    assert obs.max_obs_dim == 2
    assert obs.epochs[1].H.shape == (2, 5)
    assert obs.epochs[1].R.shape == (2, 2)
