import numpy as np

from timkf.core.sampling import (
    make_phase_dm_static_pack,
)


def test_make_phase_dm_static_pack_shapes():
    y = [np.array([0.1]), np.array([0.2, 0.3]), np.array([0.4])]
    r = [np.array([1e-3]), np.array([1e-3, 2e-3]), np.array([3e-3])]
    nu = [np.array([1400.0]), np.array([1400.0, 700.0]), np.array([800.0])]
    dt = np.array([1.0, 1.0], dtype=np.float64)

    sp = make_phase_dm_static_pack(
        y_by_epoch=y,
        var_by_epoch=r,
        nu_by_epoch=nu,
        dt=dt,
        omega_ref=100.0,
        n_state=5,
    )
    assert sp.y.shape == (3, 2)
    assert sp.H.shape == (3, 2, 5)
    assert sp.var_base.shape == (3, 2)
    assert sp.mask.shape == (3, 2)
    assert sp.dt.shape == (2,)

