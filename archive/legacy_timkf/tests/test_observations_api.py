import numpy as np

from timkf.observations import (
    materialize_R_padded,
    prepare_phase_dm_observation_padded_cache_nb,
    prepare_phase_dm_observation_padded_cache_wb,
)


def _example_inputs():
    y = [np.array([0.1]), np.array([0.2, 0.3]), np.array([0.4])]
    r = [np.array([1e-3]), np.array([1e-3, 2e-3]), np.array([3e-3])]
    nu = [np.array([1400.0]), np.array([1400.0, 700.0]), np.array([800.0])]
    system = [
        np.array(["GLOBAL"], dtype=object),
        np.array(["GLOBAL", "GLOBAL"], dtype=object),
        np.array(["GLOBAL"], dtype=object),
    ]
    return y, r, nu, system


def test_prepare_template_shapes_and_obs_dims():
    y, r, nu, system = _example_inputs()
    template = prepare_phase_dm_observation_padded_cache_nb(
        y,
        r,
        nu,
        system_tag=system,
        omega_ref=100.0,
        n_states=5,
        backend="numpy",
    )

    assert template.data_mode == "nb"
    assert template.y_padded.shape == (3, 2)
    assert template.H_padded.shape == (3, 2, 5)
    assert template.var_padded.shape == (3, 2)
    assert tuple(template.obs_dim_by_epoch.tolist()) == (1, 2, 1)
    assert template.mask_padded[1, 1] == 1.0
    assert template.mask_padded[0, 1] == 0.0


def test_prepare_template_wideband_builds_fixed_phase_dm_pairs():
    cache = prepare_phase_dm_observation_padded_cache_wb(
        phase_residual=np.array([0.1, 0.2], dtype=np.float64),
        var_phase=np.array([1e-3, 3e-3], dtype=np.float64),
        dm_residual=np.array([0.01, 0.02], dtype=np.float64),
        var_dm=np.array([2e-3, 4e-3], dtype=np.float64),
        nu_ep_MHz=np.array([1400.0, 700.0], dtype=np.float64),
        system_tag=np.array(["rcvr1_2_guppi", "rcvr_800_guppi"], dtype=object),
        omega_ref=100.0,
        n_states=5,
        backend="numpy",
    )

    H = np.asarray(cache.H_padded)
    assert cache.data_mode == "wb"
    assert cache.system_tags_unique == ("rcvr1_2_guppi", "rcvr_800_guppi")
    assert tuple(np.asarray(cache.obs_dim_by_epoch).tolist()) == (2, 2)
    assert np.allclose(np.asarray(cache.y_padded)[:, 0], np.array([0.1, 0.2]))
    assert np.allclose(np.asarray(cache.y_padded)[:, 1], np.array([0.01, 0.02]))
    assert np.allclose(H[0, 0, :], np.array([1.0, 0.0, 0.0, 0.0, H[0, 0, 4]]))
    assert np.allclose(H[0, 1, :], np.array([0.0, 0.0, 0.0, 0.0, 1.0]))
    assert np.allclose(H[1, 0, :], np.array([1.0, 0.0, 0.0, 0.0, H[1, 0, 4]]))
    assert np.allclose(H[1, 1, :], np.array([0.0, 0.0, 0.0, 0.0, 1.0]))
    assert np.array_equal(
        np.asarray(cache.system_index_padded)[:, 0],
        np.asarray(cache.system_index_padded)[:, 1],
    )


def test_materialize_R_padded_respects_wideband_phase_vs_dm_rows():
    cache = prepare_phase_dm_observation_padded_cache_wb(
        phase_residual=np.array([0.1, 0.2], dtype=np.float64),
        var_phase=np.array([1e-3, 3e-3], dtype=np.float64),
        dm_residual=np.array([0.01, 0.02], dtype=np.float64),
        var_dm=np.array([2e-3, 4e-3], dtype=np.float64),
        nu_ep_MHz=np.array([1400.0, 700.0], dtype=np.float64),
        system_tag=np.array(["rcvr1_2_guppi", "rcvr_800_guppi"], dtype=object),
        omega_ref=100.0,
        n_states=5,
        backend="numpy",
    )

    efac = np.array([[2.0, 3.0], [4.0, 5.0]], dtype=np.float64)
    equad = np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float64)
    R = materialize_R_padded(cache, efac=efac, equad=equad)
    diag = np.diagonal(np.asarray(R), axis1=1, axis2=2)
    expected = (np.asarray(cache.var_padded) + equad**2) * efac**2
    assert np.allclose(diag, expected)


def test_materialize_R_padded_accepts_epochwise_jitter_from_padded_shape():
    y, r, nu, system = _example_inputs()
    cache = prepare_phase_dm_observation_padded_cache_nb(
        y,
        r,
        nu,
        system_tag=system,
        omega_ref=100.0,
        n_states=5,
        backend="numpy",
    )

    efac = np.ones_like(np.asarray(cache.var_padded), dtype=np.float64)
    equad = np.zeros_like(np.asarray(cache.var_padded), dtype=np.float64)
    jitter = np.full_like(np.asarray(cache.var_padded), 1e-2, dtype=np.float64)

    R = np.asarray(materialize_R_padded(cache, efac=efac, equad=equad, jitter=jitter))
    diag = np.diagonal(R, axis1=1, axis2=2)

    assert R.shape == (3, 2, 2)
    assert np.isclose(R[1, 0, 1], 1e-4)
    assert np.isclose(R[1, 1, 0], 1e-4)
    assert np.allclose(diag[:, :], np.asarray(cache.var_padded) + 1e-4 * np.asarray(cache.mask_padded))


def test_prepare_template_requires_explicit_system_tags():
    y, r, nu, _system = _example_inputs()

    try:
        prepare_phase_dm_observation_padded_cache_nb(
            y,
            r,
            nu,
            omega_ref=100.0,
            n_states=5,
            backend="numpy",
        )
    except ValueError as exc:
        assert "system_tag_by_epoch is required" in str(exc)
    else:
        raise AssertionError("Expected explicit system tags to be required")
