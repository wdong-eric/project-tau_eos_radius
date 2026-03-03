import numpy as np

from timkf.core.observations import (
    build_phase_dm_observation_series,
    prepare_phase_dm_observation_template,
    materialize_phase_dm_observation_dense,
)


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


def test_prepare_template_and_materialize_dense():
    y = [np.array([0.1]), np.array([0.2, 0.3]), np.array([0.4])]
    r = [np.array([1e-3]), np.array([1e-3, 2e-3]), np.array([3e-3])]
    nu = [np.array([1400.0]), np.array([1400.0, 700.0]), np.array([800.0])]

    template = prepare_phase_dm_observation_template(
        y,
        r,
        nu,
        omega_ref=100.0,
        n_states=5,
    )
    y_d, H_d, R_d = materialize_phase_dm_observation_dense(
        template,
        efac=1.2,
        equad=1e-4,
        jitter=1e-5,
        backend="numpy",
    )

    assert y_d.shape == (3, 2)
    assert H_d.shape == (3, 2, 5)
    assert R_d.shape == (3, 2, 2)
    # Padded invalid entry (epoch 0, channel 1) has fixed diagonal variance.
    assert np.isclose(R_d[0, 1, 1], 1.0)
