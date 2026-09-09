from pathlib import Path

import arviz as az
import corner
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import rcParams

PHYSICAL_LATEX_LABELS = {
    "tau": r"$\tau$",
    "lag": r"$\langle \Omega_{\rm c} - \Omega_{\rm s} \rangle$",
    "delta_omgc_dot": r"$\delta\dot{\Omega}_{\rm c}$",
    "ratio": r"$I_{\rm s}/I_{\rm c}$",
    "Q_xitot": r"$\sigma_{\rm c}^2 + \sigma_{\rm s}^2$",
    "p_xic": r"$\sigma_{\rm c}^2 / (\sigma_{\rm c}^2 + \sigma_{\rm s}^2)$",
    "delta_phic_0": r"$\delta\phi_{{\rm c},0}$",
    "delta_omgc_0": r"$\delta\Omega_{{\rm c},0}$",
    "delta_lag_0": r"$\delta {\rm lag}_0$",
}


def make_cornerplot(
    *,
    idata: az.InferenceData,
    out_path: str | Path | None,
    prior_support: dict[str, tuple[float, float]] | None = None,
    prior_axis_scales: dict[str, str] | None = None,
    latex_labels: dict[str, str] | None = None,
    **corner_kwargs,
):
    """Create a corner plot from named scalar posterior variables."""
    posterior = idata["posterior"]
    sampled_names: list[str] = []
    for name in posterior.data_vars:
        if not isinstance(name, str):
            raise TypeError("posterior parameter names must be strings")
        sampled_names.append(name)
    if prior_support is None:
        prior_support = {
            name: (float(posterior[name].min()), float(posterior[name].max()))
            for name in sampled_names
        }
    if prior_axis_scales is None:
        prior_axis_scales = {}
    if latex_labels is None:
        latex_labels = {}

    axis_scales = [prior_axis_scales.get(name, "linear") for name in sampled_names]
    bins = []
    for name, scale in zip(sampled_names, axis_scales, strict=True):
        samples = np.asarray(posterior[name].values)
        if scale == "log":
            samples = np.log10(samples)
        bins.append(len(np.histogram_bin_edges(samples, bins="auto")) - 1)

    options = {
        "bins": bins,
        "range": [prior_support[name] for name in sampled_names],
        "axes_scale": axis_scales,
        "plot_datapoints": True,
        "hist_kwargs": {"color": "C0"},
        "contour_kwargs": {"colors": ["C0"]},
        "smooth": None,
        "smooth1d": None,
        "levels": [1 - np.exp(-0.5), 1 - np.exp(-2), 1 - np.exp(-4.5)],
        "show_titles": True,
        "title_fmt": ".2f",
        "title_kwargs": {"fontsize": rcParams["axes.titlesize"]},
        "quantiles": [0.16, 0.5, 0.84],
        "labels": [latex_labels.get(name, name) for name in sampled_names],
    }
    options.update(corner_kwargs)
    figure = corner.corner(posterior, **options)
    if out_path is not None:
        figure.savefig(out_path, dpi=300)
        plt.close(figure)
    return figure
