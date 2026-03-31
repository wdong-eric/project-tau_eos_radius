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


def _idata_with_scalar_sites():
    a = np.array([[0.0, 1.0], [2.0, 3.0]], dtype=np.float64)
    b = np.array([[10.0, 11.0], [12.0, 13.0]], dtype=np.float64)
    return az.from_dict(
        posterior={"a": a, "b": b},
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


def test_plot_phase_omgc_dm_diagnostics_returns_figure_when_not_saving():
    n_epoch = 3
    times_epoch_sec = np.array([0.0, 100.0, 210.0], dtype=np.float64)
    obs_by_epoch = [
        np.array([0.1], dtype=np.float64),
        np.array([0.2, 0.3], dtype=np.float64),
        np.array([0.4, 0.5], dtype=np.float64),
    ]
    residual_updates = [
        np.array([0.01, -0.02], dtype=np.float64),
        np.array([0.01, -0.01], dtype=np.float64),
    ]
    innovation_cov_updates = [
        np.eye(2, dtype=np.float64) * 0.01,
        np.eye(2, dtype=np.float64) * 0.02,
    ]
    x_filt = np.array(
        [
            [0.0, 0.0, 1.0, 0.0, 10.0],
            [0.0, 0.0, 1.2, 0.0, 10.2],
        ],
        dtype=np.float64,
    )
    P_filt = np.tile(np.eye(5, dtype=np.float64)[None, :, :], (n_epoch - 1, 1, 1))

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
