from __future__ import annotations

from pathlib import Path

import arviz as az


def load_saved_idata(
    *,
    out_directory: str,
    samples_path: str | None,
    expected_names: list[str] | None = None,
) -> az.InferenceData:
    """Load saved InferenceData from disk and validate vector parameter names."""
    resolved = (
        Path(samples_path) if samples_path else Path(out_directory) / "samples.nc"
    )
    if resolved.suffix.lower() != ".nc":
        raise ValueError(
            f"Unsupported samples file extension for {resolved}. "
            "Expected a NetCDF file with '.nc' extension."
        )
    if not resolved.exists():
        raise FileNotFoundError(
            f"Saved samples file not found: {resolved}. "
            "Run sampling first or pass --samples_path."
        )

    idata = az.from_netcdf(resolved)
    if expected_names is not None:
        if not hasattr(idata, "posterior") or "theta" not in idata.posterior:
            raise ValueError(
                "Saved InferenceData missing required posterior variable 'theta' "
                f"for parameter-name validation: {resolved}"
            )
        theta = idata.posterior["theta"]
        if "param" not in theta.coords:
            raise ValueError(
                "Saved InferenceData missing 'param' coordinate on posterior.theta "
                f"for parameter-name validation: {resolved}"
            )
        loaded_names = [str(v) for v in theta.coords["param"].values.tolist()]
        if loaded_names != list(expected_names):
            raise ValueError(
                "Saved sample parameter names do not match current run setup.\n"
                f"Saved:   {loaded_names}\n"
                f"Current: {list(expected_names)}"
            )
    return idata
