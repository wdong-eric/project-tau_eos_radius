import numpy as np

from timkf.observations import (
    prepare_phase_dm_observation_dense_cache,
)


def _example_inputs():
    y = [np.array([0.1]), np.array([0.2, 0.3]), np.array([0.4])]
    r = [np.array([1e-3]), np.array([1e-3, 2e-3]), np.array([3e-3])]
    nu = [np.array([1400.0]), np.array([1400.0, 700.0]), np.array([800.0])]
    return y, r, nu


def test_prepare_template_shapes_and_obs_dims():
    y, r, nu = _example_inputs()
    template = prepare_phase_dm_observation_dense_cache(
        y,
        r,
        nu,
        omega_ref=100.0,
        n_states=5,
    )

    assert template.y_dense.shape == (3, 2)
    assert template.H_dense.shape == (3, 2, 5)
    assert template.var_dense.shape == (3, 2)
    assert tuple(template.obs_dim_by_epoch.tolist()) == (1, 2, 1)
    assert template.mask_dense[1, 1] == 1.0
    assert template.mask_dense[0, 1] == 0.0
