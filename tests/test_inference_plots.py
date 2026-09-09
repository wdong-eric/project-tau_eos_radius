from __future__ import annotations

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pytest

from psrspin.inference.plots import make_cornerplot


def test_make_cornerplot_rejects_nonstring_parameter_names():
    idata = az.from_dict(posterior={"a": np.ones((1, 4))})
    idata.posterior = idata.posterior.rename({"a": 1})

    with pytest.raises(TypeError, match="posterior parameter names must be strings"):
        make_cornerplot(idata=idata, out_path=None)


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
