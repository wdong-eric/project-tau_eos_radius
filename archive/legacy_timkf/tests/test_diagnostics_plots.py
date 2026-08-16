from __future__ import annotations

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pytest

from timkf.diagnostics import (
    idata_theta_to_2d,
    make_cornerplot,
    plot_phase_omgc_dm_diagnostics,
)
from timkf.pipeline.toa_proproc.toa_preprocessing import DMXBin


def _idata_with_scalar_sites():
    a = np.array([[0.0, 1.0], [2.0, 3.0]], dtype=np.float64)
    b = np.array([[10.0, 11.0], [12.0, 13.0]], dtype=np.float64)
    return az.from_dict(
        posterior={"a": a, "b": b},
    )


def _sample_dmx_metadata():
    return (
        DMXBin(
            label="0001",
            dmx_value=10.1,
            dmx_sigma=0.05,
            dmxr1_mjd=58000.0,
            dmxr2_mjd=58001.0,
            center_time_sec=150.0,
            start_time_sec=120.0,
            end_time_sec=180.0,
        ),
        DMXBin(
            label="0002",
            dmx_value=10.3,
            dmx_sigma=0.08,
            dmxr1_mjd=58002.0,
            dmxr2_mjd=58003.0,
            center_time_sec=320.0,
            start_time_sec=300.0,
            end_time_sec=340.0,
        ),
    )


def test_idata_theta_to_2d_flattens_scalar_sites_and_respects_order():
    idata = _idata_with_scalar_sites()

    y = idata_theta_to_2d(idata, expected_names=["b", "a"])

    expected = np.column_stack(
        [
            np.array([10.0, 11.0, 12.0, 13.0], dtype=np.float64),
            np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float64),
        ]
    )
    assert y.shape == (4, 2)
    assert np.allclose(y, expected)


def test_idata_theta_to_2d_rejects_vector_theta_site():
    theta = np.zeros((2, 7, 4), dtype=np.float64)
    idata = az.from_dict(
        posterior={"theta": theta},
        coords={"param": [f"p{i}" for i in range(4)]},
        dims={"theta": ["chain", "draw", "param"]},
    )

    with pytest.raises(ValueError, match="expected \\(chain, draw\\)"):
        _ = idata_theta_to_2d(idata)


def test_make_cornerplot_smoke(tmp_path):
    rng = np.random.default_rng(0)
    idata = az.from_dict(
        posterior={
            "a": rng.normal(size=(2, 64)),
            "b": rng.normal(size=(2, 64)),
            "c": rng.normal(size=(2, 64)),
        },
    )
    out_path = tmp_path / "corner.png"
    make_cornerplot(
        idata=idata,
        out_path=str(out_path),
        latex_labels={"a": r"$a$", "b": r"$b$", "c": r"$c$"},
    )
    assert out_path.exists()
    assert out_path.stat().st_size > 0


def test_make_cornerplot_uses_log_axis_for_loguniform_prior():
    rng = np.random.default_rng(0)
    idata = az.from_dict(
        posterior={
            "a": rng.normal(size=(2, 64)),
            "q": np.exp(rng.normal(size=(2, 64))),
        },
    )
    fig = make_cornerplot(
        idata=idata,
        out_path=None,
        prior_support={"a": (-5.0, 5.0), "q": (1e-3, 1e3)},
        prior_axis_scales={"q": "log"},
    )
    try:
        assert any(ax.get_xscale() == "log" for ax in fig.axes)
        assert any(ax.get_yscale() == "log" for ax in fig.axes)
    finally:
        plt.close(fig)


def test_plot_phase_omgc_dm_diagnostics_returns_figure_when_not_saving():
    n_epoch = 3
    times_epoch_sec = np.array([0.0, 100.0, 210.0], dtype=np.float64)
    obs_by_epoch = [
        np.array([0.1], dtype=np.float64),
        np.array([0.2, 0.3], dtype=np.float64),
        np.array([0.4, 0.5], dtype=np.float64),
    ]
    residual_updates = [
        np.array([0.005], dtype=np.float64),
        np.array([0.01, -0.02], dtype=np.float64),
        np.array([0.01, -0.01], dtype=np.float64),
    ]
    innovation_cov_updates = [
        np.eye(1, dtype=np.float64) * 0.005,
        np.eye(2, dtype=np.float64) * 0.01,
        np.eye(2, dtype=np.float64) * 0.02,
    ]
    x_filt = np.array(
        [
            [0.0, 0.0, 0.8, 0.0, 9.8],
            [0.0, 0.0, 1.0, 0.0, 10.0],
            [0.0, 0.0, 1.2, 0.0, 10.2],
        ],
        dtype=np.float64,
    )
    P_filt = np.tile(np.eye(5, dtype=np.float64)[None, :, :], (n_epoch, 1, 1))

    fig = plot_phase_omgc_dm_diagnostics(
        times_epoch_sec=times_epoch_sec,
        obs_by_epoch=obs_by_epoch,
        residual_updates=residual_updates,
        innovation_cov_updates=innovation_cov_updates,
        x_filt=x_filt,
        P_filt=P_filt,
        out_path=None,
    )

    assert fig is not None
    assert len(fig.axes) == 4
    assert fig.axes[0].get_title() == "KF fit with 1-sigma band"
    np.testing.assert_allclose(
        fig.axes[2].lines[0].get_xdata(), times_epoch_sec / 86400.0
    )
    assert 0.0 in fig.axes[0].collections[0].get_offsets()[:, 0]
    plt.close(fig)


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
        np.array([0.005], dtype=np.float64),
        np.array([0.01, -0.02], dtype=np.float64),
        np.array([0.01, -0.01, 0.02], dtype=np.float64),
        np.array([0.03, -0.01], dtype=np.float64),
    ]
    innovation_cov_updates = [
        np.eye(1, dtype=np.float64) * 0.005,
        np.eye(2, dtype=np.float64) * 0.01,
        np.eye(3, dtype=np.float64) * 0.02,
        np.eye(2, dtype=np.float64) * 0.03,
    ]
    x_filt = np.array(
        [
            [0.0, 0.0, 0.8, 0.0, 9.8],
            [0.0, 0.0, 1.0, 0.0, 10.0],
            [0.0, 0.0, 1.2, 0.0, 10.2],
            [0.0, 0.0, 1.1, 0.0, 10.1],
        ],
        dtype=np.float64,
    )
    P_filt = np.tile(np.eye(5, dtype=np.float64)[None, :, :], (n_epoch, 1, 1))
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


def test_plot_phase_omgc_dm_diagnostics_overlays_dmx_when_available():
    n_epoch = 4
    times_epoch_sec = np.array([0.0, 100.0, 210.0, 400.0], dtype=np.float64)
    obs_by_epoch = [
        np.array([0.1], dtype=np.float64),
        np.array([0.2, 0.3], dtype=np.float64),
        np.array([0.4, 0.5, 0.6], dtype=np.float64),
        np.array([0.7, 0.8], dtype=np.float64),
    ]
    residual_updates = [
        np.array([0.005], dtype=np.float64),
        np.array([0.01, -0.02], dtype=np.float64),
        np.array([0.01, -0.01, 0.02], dtype=np.float64),
        np.array([0.03, -0.01], dtype=np.float64),
    ]
    innovation_cov_updates = [
        np.eye(1, dtype=np.float64) * 0.005,
        np.eye(2, dtype=np.float64) * 0.01,
        np.eye(3, dtype=np.float64) * 0.02,
        np.eye(2, dtype=np.float64) * 0.03,
    ]
    x_filt = np.array(
        [
            [0.0, 0.0, 0.8, 0.0, 9.8],
            [0.0, 0.0, 1.0, 0.0, 10.0],
            [0.0, 0.0, 1.2, 0.0, 10.2],
            [0.0, 0.0, 1.1, 0.0, 10.1],
        ],
        dtype=np.float64,
    )
    P_filt = np.tile(np.eye(5, dtype=np.float64)[None, :, :], (n_epoch, 1, 1))

    fig = plot_phase_omgc_dm_diagnostics(
        times_epoch_sec=times_epoch_sec,
        obs_by_epoch=obs_by_epoch,
        residual_updates=residual_updates,
        innovation_cov_updates=innovation_cov_updates,
        x_filt=x_filt,
        P_filt=P_filt,
        dmx_metadata=_sample_dmx_metadata(),
        out_path=None,
    )

    ax_dm = fig.axes[3]
    assert ax_dm.get_title() == "Filtered DM vs parfile DMX"
    assert len(ax_dm.collections) >= 2
    assert len(ax_dm.lines) >= 1
    plt.close(fig)


def test_plot_phase_omgc_dm_diagnostics_rejects_missing_epoch_zero_update():
    times_epoch_sec = np.array([0.0, 100.0], dtype=np.float64)
    obs_by_epoch = [np.array([0.1]), np.array([0.2])]

    with pytest.raises(
        ValueError,
        match="residual_updates must contain one entry per observation epoch",
    ):
        plot_phase_omgc_dm_diagnostics(
            times_epoch_sec=times_epoch_sec,
            obs_by_epoch=obs_by_epoch,
            residual_updates=[np.array([0.01])],
            innovation_cov_updates=[np.eye(1), np.eye(1)],
            x_filt=np.zeros((2, 5)),
            P_filt=np.tile(np.eye(5)[None, :, :], (2, 1, 1)),
            out_path=None,
        )
