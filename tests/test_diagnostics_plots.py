from __future__ import annotations

import numpy as np
import pytest

from timkf.diagnostics import (
    make_cornerplot,
    plot_phase_omgc_dm_diagnostics,
    samples_to_2d,
)


def test_samples_to_2d_passes_through_2d():
    x = np.zeros((8, 3), dtype=np.float64)
    y = samples_to_2d(x)
    assert y.shape == (8, 3)


def test_samples_to_2d_flattens_3d():
    x = np.zeros((2, 7, 4), dtype=np.float64)
    y = samples_to_2d(x)
    assert y.shape == (14, 4)


def test_samples_to_2d_rejects_other_shapes():
    with pytest.raises(ValueError):
        _ = samples_to_2d(np.zeros((2, 3, 4, 5), dtype=np.float64))


def test_make_cornerplot_smoke(tmp_path):
    samples = np.random.default_rng(0).normal(size=(128, 3))
    out_path = tmp_path / "corner.png"
    make_cornerplot(
        samples=samples,
        sampled_names=["a", "b", "c"],
        out_path=str(out_path),
    )
    assert out_path.exists()
    assert out_path.stat().st_size > 0


def test_plot_phase_omgc_dm_diagnostics_smoke(tmp_path):
    n_epoch = 4
    times_epoch_sec = np.array([0.0, 100.0, 210.0, 400.0], dtype=np.float64)
    obs_by_epoch = [
        np.array([0.1], dtype=np.float64),
        np.array([0.2, 0.3], dtype=np.float64),
        np.array([0.4, 0.5, 0.6], dtype=np.float64),
        np.array([0.7, 0.8], dtype=np.float64),
    ]
    residual_updates = [
        np.array([0.01, -0.02], dtype=np.float64),
        np.array([0.01, -0.01, 0.02], dtype=np.float64),
        np.array([0.03, -0.01], dtype=np.float64),
    ]
    innovation_cov_updates = [
        np.eye(2, dtype=np.float64) * 0.01,
        np.eye(3, dtype=np.float64) * 0.02,
        np.eye(2, dtype=np.float64) * 0.03,
    ]
    x_filt = np.array(
        [
            [0.0, 0.0, 1.0, 0.0, 10.0],
            [0.0, 0.0, 1.2, 0.0, 10.2],
            [0.0, 0.0, 1.1, 0.0, 10.1],
        ],
        dtype=np.float64,
    )
    P_filt = np.tile(np.eye(5, dtype=np.float64)[None, :, :], (n_epoch - 1, 1, 1))
    out_path = tmp_path / "diag.png"

    plot_phase_omgc_dm_diagnostics(
        times_epoch_sec=times_epoch_sec,
        obs_by_epoch=obs_by_epoch,
        residual_updates=residual_updates,
        innovation_cov_updates=innovation_cov_updates,
        x_filt=x_filt,
        P_filt=P_filt,
        out_path=str(out_path),
    )

    assert out_path.exists()
    assert out_path.stat().st_size > 0
