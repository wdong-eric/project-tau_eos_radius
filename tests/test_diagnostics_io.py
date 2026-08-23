from __future__ import annotations

import arviz as az
import numpy as np
import pytest

from psrspin.diagnostics import load_saved_idata


def _write_idata(path, *, names: list[str]):
    theta = np.zeros((1, 5, len(names)), dtype=np.float64)
    idata = az.from_dict(
        posterior={"theta": theta},
        coords={"param": names},
        dims={"theta": ["chain", "draw", "param"]},
    )
    idata.to_netcdf(path)


def test_load_saved_idata_uses_default_samples_nc(tmp_path):
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    target = out_dir / "samples.nc"
    _write_idata(target, names=["a", "b"])

    idata = load_saved_idata(
        out_directory=str(out_dir),
        samples_path=None,
        expected_names=["a", "b"],
    )
    assert "posterior" in idata.groups()
    assert "theta" in idata.posterior


def test_load_saved_idata_rejects_non_nc_path(tmp_path):
    with pytest.raises(ValueError, match="\\.nc"):
        load_saved_idata(
            out_directory=str(tmp_path),
            samples_path=str(tmp_path / "samples.npz"),
            expected_names=None,
        )


def test_load_saved_idata_rejects_name_mismatch(tmp_path):
    path = tmp_path / "samples.nc"
    _write_idata(path, names=["x", "y"])

    with pytest.raises(ValueError, match="do not match"):
        load_saved_idata(
            out_directory=str(tmp_path),
            samples_path=str(path),
            expected_names=["x", "z"],
        )
