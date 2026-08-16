from __future__ import annotations

import arviz as az
import corner
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import rcParams
from matplotlib.gridspec import GridSpec

from timkf.constants import SECONDS_PER_DAY
from timkf.kalman import KalmanFilterStandard
from timkf.observations import unpack_padded_epochs
from timkf.pipeline.toa_proproc.toa_preprocessing import DMXMetadata


def idata_theta_to_2d(
    idata: az.InferenceData, expected_names: list[str] | None = None
) -> np.ndarray:
    """Extract scalar posterior sites into shape ``(n_draw_total, n_param)``.

    This helper reads one scalar posterior variable per sampled parameter and
    stacks them column-wise using ``expected_names`` order. Each requested site
    must therefore have shape ``(chain, draw)``. Vector-valued posterior sites
    such as ``theta`` are not unpacked here and will raise ``ValueError``.
    """
    if not hasattr(idata, "posterior"):
        raise ValueError("InferenceData is missing posterior group.")

    posterior = idata.posterior
    if expected_names is None:
        expected_names = list(posterior.data_vars)
    cols: list[np.ndarray] = []
    for name in expected_names:
        arr = np.asarray(posterior[name].values, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(
                f"Posterior site '{name}' has shape {arr.shape}; expected (chain, draw)."
            )
        cols.append(arr.reshape(-1))
    return np.column_stack(cols)


def plot_phase_omgc_dm_diagnostics(
    *,
    times_epoch_sec,
    obs_by_epoch,
    residual_updates,
    innovation_cov_updates,
    x_filt,
    P_filt,
    dmx_metadata: DMXMetadata | None = None,
    out_path: str | None,
):
    """Create a four-panel phase/omgc/DM diagnostic figure.

    Panels:
    1) KF fit with 1-sigma band (plus observed phase)
    2) Residuals (obs - KF fit)
    3) Omega_c tracking from filtered state (index 2)
    4) DM tracking from filtered state (index 4), optionally overlaid with DMX

    The function plots one update per observation epoch, so ``residual_updates``,
    ``innovation_cov_updates``, ``x_filt``, and ``P_filt`` must align with every
    entry in ``times_epoch_sec``. If ``out_path`` is provided, the figure is saved
    and closed before returning; otherwise the live ``Figure`` is returned.
    """
    times_epoch_sec = np.asarray(times_epoch_sec, dtype=np.float64).reshape(-1)
    obs = [np.asarray(v, dtype=np.float64).reshape(-1) for v in obs_by_epoch]
    residual_updates = [
        np.asarray(v, dtype=np.float64).reshape(-1) for v in residual_updates
    ]
    innovation_cov_updates = [
        np.asarray(v, dtype=np.float64) for v in innovation_cov_updates
    ]
    x_filt = np.asarray(x_filt, dtype=np.float64)
    P_filt = np.asarray(P_filt, dtype=np.float64)

    n_epoch = len(obs)
    if n_epoch < 2:
        raise ValueError("Need at least 2 observation epochs to plot diagnostics.")
    if times_epoch_sec.size != n_epoch:
        raise ValueError(
            "times_epoch_sec and obs_by_epoch must contain the same number "
            f"of epochs; got {times_epoch_sec.size} and {n_epoch}."
        )
    if len(residual_updates) != n_epoch:
        raise ValueError(
            "residual_updates must contain one entry per observation epoch; "
            f"got {len(residual_updates)} for {n_epoch} epochs."
        )
    if len(innovation_cov_updates) != n_epoch:
        raise ValueError(
            "innovation_cov_updates must contain one entry per observation "
            f"epoch; got {len(innovation_cov_updates)} for {n_epoch} epochs."
        )
    if x_filt.ndim != 2 or x_filt.shape[0] != n_epoch or x_filt.shape[1] < 5:
        raise ValueError(
            "x_filt must have shape (n_epoch, n_state) with n_state >= 5; "
            f"got {x_filt.shape}."
        )
    if (
        P_filt.ndim != 3
        or P_filt.shape[0] != n_epoch
        or P_filt.shape[1] != P_filt.shape[2]
        or P_filt.shape[1] < 5
    ):
        raise ValueError(
            "P_filt must have shape (n_epoch, n_state, n_state) with "
            f"n_state >= 5; got {P_filt.shape}."
        )

    for epoch, (y_e, r_e, S_e) in enumerate(
        zip(obs, residual_updates, innovation_cov_updates, strict=True)
    ):
        if r_e.size < y_e.size:
            raise ValueError(
                f"residual_updates[{epoch}] has {r_e.size} rows, but "
                f"obs_by_epoch[{epoch}] has {y_e.size}."
            )
        if S_e.ndim != 2 or min(S_e.shape) < y_e.size:
            raise ValueError(
                f"innovation_cov_updates[{epoch}] must cover all "
                f"{y_e.size} observed rows; got shape {S_e.shape}."
            )

    t_obs_days: list[np.ndarray] = []
    obs_all: list[np.ndarray] = []
    fit_all: list[np.ndarray] = []
    resid_all: list[np.ndarray] = []
    fit_sig_all: list[np.ndarray] = []
    epoch_fit_mean = np.full(n_epoch, np.nan, dtype=np.float64)
    epoch_obs_mean = np.full(n_epoch, np.nan, dtype=np.float64)
    epoch_fit_sig = np.full(n_epoch, np.nan, dtype=np.float64)
    epoch_res_mean = np.full(n_epoch, np.nan, dtype=np.float64)

    for e in range(n_epoch):
        y_e = obs[e]
        r_e = residual_updates[e][: y_e.size]
        fit_e = y_e - r_e
        S_e = innovation_cov_updates[e]
        sig_e = np.sqrt(np.clip(np.diag(S_e), 0.0, None))[: y_e.size]

        t_e = np.full(y_e.size, times_epoch_sec[e] / 86400.0, dtype=np.float64)
        t_obs_days.append(t_e)
        obs_all.append(y_e)
        fit_all.append(fit_e)
        resid_all.append(r_e)
        fit_sig_all.append(sig_e)

        w = np.where(np.isfinite(sig_e) & (sig_e > 0), 1.0 / (sig_e**2), 0.0)
        if np.sum(w) > 0:
            epoch_fit_mean[e] = np.sum(w * fit_e) / np.sum(w)
            epoch_obs_mean[e] = np.sum(w * y_e) / np.sum(w)
            epoch_res_mean[e] = np.sum(w * r_e) / np.sum(w)
            epoch_fit_sig[e] = np.sqrt(1.0 / np.sum(w))
        else:
            epoch_fit_mean[e] = np.mean(fit_e)
            epoch_obs_mean[e] = np.mean(y_e)
            epoch_res_mean[e] = np.mean(r_e)

    t_update_days = times_epoch_sec / 86400.0
    omgc_track = x_filt[:, 2]
    dm_track = x_filt[:, 4]
    omgc_sig = np.sqrt(np.clip(P_filt[:, 2, 2], 0.0, None))
    dm_sig = np.sqrt(np.clip(P_filt[:, 4, 4], 0.0, None))

    fig = plt.figure(figsize=(12, 12), constrained_layout=True)
    gs = GridSpec(4, 1, figure=fig, height_ratios=[2.1, 1.3, 1.0, 1.0], hspace=0.22)

    ax_fit = fig.add_subplot(gs[0])
    ax_res = fig.add_subplot(gs[1], sharex=ax_fit)
    ax_omgc = fig.add_subplot(gs[2], sharex=ax_fit)
    ax_dm = fig.add_subplot(gs[3], sharex=ax_fit)

    if t_obs_days:
        t_flat = np.concatenate(t_obs_days)
        obs_flat = np.concatenate(obs_all)
        fit_flat = np.concatenate(fit_all)
        resid_flat = np.concatenate(resid_all)
        fit_sig_flat = np.concatenate(fit_sig_all)
        ax_fit.scatter(
            t_flat,
            obs_flat,
            s=8,
            alpha=0.35,
            color="tab:blue",
            label="Observed phase (all channels)",
        )
        ax_fit.scatter(
            t_flat,
            fit_flat,
            s=8,
            alpha=0.35,
            color="tab:green",
            label="KF fit (all channels)",
        )
        ax_fit.scatter(
            t_flat, fit_flat + fit_sig_flat, s=2, alpha=0.08, color="tab:green"
        )
        ax_fit.scatter(
            t_flat, fit_flat - fit_sig_flat, s=2, alpha=0.08, color="tab:green"
        )
        ax_res.scatter(
            t_flat,
            resid_flat,
            s=8,
            alpha=0.5,
            color="tab:red",
            label="Residuals (all channels)",
        )

    ax_fit.plot(
        t_update_days,
        epoch_fit_mean,
        color="tab:green",
        lw=1.8,
        label="KF fit (epoch weighted mean)",
    )
    ax_fit.fill_between(
        t_update_days,
        epoch_fit_mean - epoch_fit_sig,
        epoch_fit_mean + epoch_fit_sig,
        color="tab:green",
        alpha=0.2,
        linewidth=0.0,
        label="KF fit 1-sigma",
    )
    ax_fit.plot(
        t_update_days,
        epoch_obs_mean,
        color="tab:blue",
        lw=1.2,
        alpha=0.95,
        label="Observed (epoch weighted mean)",
    )
    ax_fit.set_ylabel("Phase [rad]")
    ax_fit.set_title("KF fit with 1-sigma band")
    ax_fit.legend(loc="best", ncol=2, fontsize=9)

    ax_res.plot(
        t_update_days,
        epoch_res_mean,
        color="tab:red",
        lw=1.4,
        label="Residual (epoch weighted mean)",
    )
    ax_res.axhline(0.0, color="tab:red", lw=1.0, ls="--", alpha=0.7)
    ax_res.set_ylabel("Residual [rad]")
    ax_res.set_title("Observed - KF fit residuals")
    ax_res.legend(loc="best")

    ax_omgc.plot(
        t_update_days, omgc_track, color="tab:purple", lw=1.4, label="Filtered omgc"
    )
    ax_omgc.fill_between(
        t_update_days,
        omgc_track - omgc_sig,
        omgc_track + omgc_sig,
        color="tab:purple",
        alpha=0.2,
        linewidth=0.0,
        label="1-sigma",
    )
    ax_omgc.axhline(0.0, color="tab:red", lw=1.0, ls="--", alpha=0.7)
    ax_omgc.set_ylabel("omgc [rad s^-1]")
    ax_omgc.legend(loc="best")

    ax_dm.plot(t_update_days, dm_track, color="tab:brown", lw=1.4, label="Filtered DM")
    ax_dm.fill_between(
        t_update_days,
        dm_track - dm_sig,
        dm_track + dm_sig,
        color="tab:brown",
        alpha=0.2,
        linewidth=0.0,
        label="1-sigma",
    )
    if dmx_metadata:
        dmx_times_days = (
            np.asarray(
                [entry.center_time_sec for entry in dmx_metadata], dtype=np.float64
            )
            / SECONDS_PER_DAY
        )
        dmx_start_days = (
            np.asarray(
                [entry.start_time_sec for entry in dmx_metadata], dtype=np.float64
            )
            / SECONDS_PER_DAY
        )
        dmx_end_days = (
            np.asarray([entry.end_time_sec for entry in dmx_metadata], dtype=np.float64)
            / SECONDS_PER_DAY
        )
        dmx_values = np.asarray(
            [entry.dmx_value for entry in dmx_metadata], dtype=np.float64
        )
        dmx_sigmas = np.asarray(
            [entry.dmx_sigma for entry in dmx_metadata], dtype=np.float64
        )
        ax_dm.hlines(
            dmx_values,
            dmx_start_days,
            dmx_end_days,
            color="tab:orange",
            lw=2.0,
            alpha=0.65,
            label="DMX bin span",
        )
        ax_dm.errorbar(
            dmx_times_days,
            dmx_values,
            yerr=dmx_sigmas,
            fmt="o",
            ms=4,
            color="tab:orange",
            ecolor="tab:orange",
            elinewidth=1.1,
            capsize=2,
            label="Parfile DMX",
        )
        ax_dm.set_title("Filtered DM vs parfile DMX")
    else:
        ax_dm.set_title("Filtered DM state")
    ax_dm.set_ylabel("DM residual")
    ax_dm.set_xlabel("Time since first TOA [days]")
    ax_dm.legend(loc="best")
    print("Diagnostic plot created.")
    if out_path is not None:
        fig.savefig(out_path, dpi=300)
        plt.close(fig)
    return fig


def make_cornerplot(
    *,
    idata: az.InferenceData,
    out_path: str | None,
    prior_support: dict[str, tuple[float, float]] | None = None,
    prior_axis_scales: dict[str, str] | None = None,
    latex_labels: dict[str, str] | None = None,
    **corner_kwargs,
):
    """Create an ArviZ/corner posterior plot from scalar posterior variables.

    The plotted variables are taken directly from ``idata.posterior.data_vars``.
    ``prior_support``, ``prior_axis_scales``, and ``latex_labels`` are keyed by
    those same variable names. Additional ``corner_kwargs`` are forwarded to
    ``corner.corner``.
    """
    posteriors = idata.posterior
    sampled_names = posteriors.data_vars
    if prior_support is None:
        prior_support = {
            name: (np.min(posteriors[name].values), np.max(posteriors[name].values))
            for name in sampled_names
        }
    corner_range = [
        (prior_support.get(name)[0], prior_support.get(name)[1])
        for name in sampled_names
    ]
    if prior_axis_scales is None:
        prior_axis_scales = {}
    axes_scale = [prior_axis_scales.get(name, "linear") for name in sampled_names]
    # autobinning in log space
    nbins = []
    for i, name in enumerate(sampled_names):
        _samples = posteriors[name].values
        if axes_scale[i] == "log":
            _samples = np.log10(_samples)
        _nbins = len(np.histogram_bin_edges(_samples, bins="auto")) - 1
        nbins.append(_nbins)
    if latex_labels is None:
        latex_labels = {}
    labels = [latex_labels.get(name, name) for name in sampled_names]
    default_corner_kwargs = dict(
        bins=nbins,
        range=corner_range,
        axes_scale=axes_scale,
        plot_datapoints=True,
        hist_kwargs={"color": "C0"},
        contour_kwargs={"colors": ["C0"]},
        smooth=None,
        smooth1d=None,
        levels=[1 - np.exp(-0.5), 1 - np.exp(-2), 1 - np.exp(-9 / 2)],
        show_titles=True,
        title_fmt=".2f",
        title_kwargs={"fontsize": rcParams["axes.titlesize"]},
        quantiles=[0.16, 0.5, 0.84],
        labels=labels,
    )
    default_corner_kwargs.update(corner_kwargs)
    fig = corner.corner(idata.posterior, **default_corner_kwargs)
    if out_path is not None:
        fig.savefig(out_path, dpi=300)
        plt.close(fig)
    return fig


def make_state_diagnostic_plot(
    *,
    model,
    times_epoch_sec,
    idata: az.InferenceData,
    sampled_names: list[str],
    fixed_params: dict[str, float],
    transform_fn: callable | None,
    dmx_metadata: DMXMetadata | None = None,
    out_path: str | None,
    point: str = "median",
):
    """Plot state diagnostics at a posterior mean or median point estimate.

    ``sampled_names`` specifies which scalar posterior sites to read from
    ``idata`` and in what order. Those values are reduced to a single point,
    combined with ``fixed_params`` via ``transform_fn`` when provided, then fed
    through ``model.prepare()`` and the Kalman filter before delegating to
    :func:`plot_phase_omgc_dm_diagnostics`.
    """
    samples_2d = idata_theta_to_2d(idata, expected_names=sampled_names)
    if point == "median":
        point_values = np.median(samples_2d, axis=0)
    elif point == "mean":
        point_values = np.mean(samples_2d, axis=0)
    else:
        raise ValueError(
            f"Unsupported point estimator '{point}'. Use 'median' or 'mean'."
        )

    params_point = {name: point_values[i] for i, name in enumerate(sampled_names)}
    if transform_fn is not None:
        params_point = transform_fn({**params_point, **fixed_params})

    prepared = model.prepare(params_point)
    states_point = KalmanFilterStandard(prepared).get_states()
    obs_dims = np.asarray(prepared.obs_dim_by_epoch, dtype=np.int32)
    y_padded = np.asarray(prepared.y, dtype=np.float64)
    obs_by_epoch = unpack_padded_epochs(y_padded, obs_dims)

    return plot_phase_omgc_dm_diagnostics(
        times_epoch_sec=times_epoch_sec,
        obs_by_epoch=obs_by_epoch,
        residual_updates=states_point.residual,
        innovation_cov_updates=states_point.S_hphr,
        x_filt=states_point.x_filt,
        P_filt=states_point.P_filt,
        dmx_metadata=dmx_metadata,
        out_path=out_path,
    )
