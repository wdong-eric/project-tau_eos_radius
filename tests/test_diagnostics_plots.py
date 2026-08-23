from __future__ import annotations

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pytest

from psrspin.diagnostics import idata_theta_to_2d, make_cornerplot


def test_idata_theta_to_2d_respects_named_site_order():
    idata = az.from_dict(
        posterior={
            "a": np.array([[0.0, 1.0], [2.0, 3.0]]),
            "b": np.array([[10.0, 11.0], [12.0, 13.0]]),
        }
    )

    values = idata_theta_to_2d(idata, expected_names=["b", "a"])

    np.testing.assert_allclose(
        values,
        np.column_stack(
            [
                np.array([10.0, 11.0, 12.0, 13.0]),
                np.array([0.0, 1.0, 2.0, 3.0]),
            ]
        ),
    )


def test_idata_theta_to_2d_rejects_vector_site():
    idata = az.from_dict(posterior={"theta": np.zeros((2, 7, 4))})

    with pytest.raises(ValueError, match="expected \\(chain, draw\\)"):
        idata_theta_to_2d(idata)


def test_make_cornerplot_smoke(tmp_path):
    rng = np.random.default_rng(0)
    idata = az.from_dict(
        posterior={
            "a": rng.normal(size=(2, 64)),
            "q": np.exp(rng.normal(size=(2, 64))),
        }
    )
    output = tmp_path / "corner.png"

    make_cornerplot(
        idata=idata,
        out_path=str(output),
        prior_axis_scales={"q": "log"},
    )

    assert output.stat().st_size > 0


def test_make_cornerplot_applies_log_axis():
    rng = np.random.default_rng(1)
    idata = az.from_dict(
        posterior={
            "a": rng.normal(size=(2, 64)),
            "q": np.exp(rng.normal(size=(2, 64))),
        }
    )

    figure = make_cornerplot(
        idata=idata,
        out_path=None,
        prior_axis_scales={"q": "log"},
    )
    try:
        assert any(axis.get_xscale() == "log" for axis in figure.axes)
        assert any(axis.get_yscale() == "log" for axis in figure.axes)
    finally:
        plt.close(figure)
