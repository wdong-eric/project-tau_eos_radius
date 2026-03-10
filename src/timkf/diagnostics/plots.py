from __future__ import annotations

import arviz as az
from matplotlib import rcParams
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import corner


def idata_theta_to_2d(
    idata: az.InferenceData, *, expected_names: list[str] | None = None
) -> np.ndarray:
    """Extract posterior.theta to (n_draw_total, n_param)."""
    if not hasattr(idata, "posterior") or "theta" not in idata.posterior:
        raise ValueError("Expected posterior.theta in InferenceData.")

    theta = np.asarray(idata.posterior["theta"].values, dtype=np.float64)
    if theta.ndim != 3:
        raise ValueError(
            f"Unsupported posterior.theta shape {theta.shape}; expected 3D (chain, draw, param)."
        )

    if expected_names is not None:
        coords = idata.posterior["theta"].coords
        if "param" not in coords:
            raise ValueError(
                "posterior.theta missing 'param' coordinate for name validation."
            )
        loaded = [str(v) for v in coords["param"].values.tolist()]
        if loaded != list(expected_names):
            raise ValueError(
                "InferenceData parameter names do not match requested sampled_names.\n"
                f"Saved:   {loaded}\n"
                f"Current: {list(expected_names)}"
            )

    n_chain, n_draw, n_dim = theta.shape
    return theta.reshape(n_chain * n_draw, n_dim)


def plot_phase_omgc_dm_diagnostics(
    *,
    times_epoch_sec,
    obs_by_epoch,
    residual_updates,
    innovation_cov_updates,
    x_filt,
    P_filt,
    out_path: str,
):
    """Create a 4-panel diagnostic figure using GridSpec.

    Panels:
    1) KF fit with 1-sigma band (plus observed phase)
    2) Residuals (obs - KF fit)
    3) Omega_c tracking from filtered state (index 2)
    4) DM tracking from filtered state (index 4)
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
        raise ValueError("Need at least 2 epochs to plot post-fit residuals.")

    t_obs_days: list[np.ndarray] = []
    obs_all: list[np.ndarray] = []
    fit_all: list[np.ndarray] = []
    resid_all: list[np.ndarray] = []
    fit_sig_all: list[np.ndarray] = []
    epoch_fit_mean = np.full(n_epoch - 1, np.nan, dtype=np.float64)
    epoch_obs_mean = np.full(n_epoch - 1, np.nan, dtype=np.float64)
    epoch_fit_sig = np.full(n_epoch - 1, np.nan, dtype=np.float64)
    epoch_res_mean = np.full(n_epoch - 1, np.nan, dtype=np.float64)

    for e in range(1, n_epoch):
        y_e = obs[e]
        r_e = residual_updates[e - 1][: y_e.size]
        fit_e = y_e - r_e
        S_e = innovation_cov_updates[e - 1]
        sig_e = np.sqrt(np.clip(np.diag(S_e), 0.0, None))[: y_e.size]

        t_e = np.full(y_e.size, times_epoch_sec[e] / 86400.0, dtype=np.float64)
        t_obs_days.append(t_e)
        obs_all.append(y_e)
        fit_all.append(fit_e)
        resid_all.append(r_e)
        fit_sig_all.append(sig_e)

        w = np.where(np.isfinite(sig_e) & (sig_e > 0), 1.0 / (sig_e**2), 0.0)
        if np.sum(w) > 0:
            epoch_fit_mean[e - 1] = np.sum(w * fit_e) / np.sum(w)
            epoch_obs_mean[e - 1] = np.sum(w * y_e) / np.sum(w)
            epoch_res_mean[e - 1] = np.sum(w * r_e) / np.sum(w)
            epoch_fit_sig[e - 1] = np.sqrt(1.0 / np.sum(w))
        else:
            epoch_fit_mean[e - 1] = np.mean(fit_e)
            epoch_obs_mean[e - 1] = np.mean(y_e)
            epoch_res_mean[e - 1] = np.mean(r_e)

    t_update_days = times_epoch_sec[1:] / 86400.0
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
    ax_dm.set_ylabel("DM state")
    ax_dm.set_xlabel("Time since first TOA [days]")
    ax_dm.legend(loc="best")

    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def make_cornerplot(
    *,
    idata: az.InferenceData,
    sampled_names: list[str],
    out_path: str,
    prior_support: dict[str, tuple[float, float]] | None = None,
):
    """Create and save a posterior corner plot."""
    samples_2d = idata_theta_to_2d(idata, expected_names=sampled_names)
    n_dim = len(sampled_names)
    sel = np.arange(n_dim)
    nbins = [
        len(np.histogram_bin_edges(samples_2d[:, i], bins="auto")) - 1 for i in sel
    ]
    print(f"Corner plot bin counts: {nbins}")
    if prior_support is None:
        prior_support = {
            name: (np.min(samples_2d[:, i]), np.max(samples_2d[:, i]))
            for i, name in enumerate(sampled_names)
        }
    corner_range = [
        (prior_support.get(sampled_names[i])[0], prior_support.get(sampled_names[i])[1])
        for i in sel
    ]
    default_corner_kwargs = dict(
        bins=nbins,
        range=corner_range,
        color="tab:purple",
        smooth=None,
        smooth1d=None,
        levels=[1 - np.exp(-0.5), 1 - np.exp(-2), 1 - np.exp(-9 / 2)],
        titles=[""] * n_dim,
        show_titles=True,
        title_fmt=".2e",
        title_kwargs={"fontsize": rcParams["axes.titlesize"]},
        quantiles=[0.16, 0.5, 0.84],
        labels=[sampled_names[i] for i in sel],
    )
    fig = corner.corner(samples_2d, **default_corner_kwargs)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def make_state_diagnostic_plot(
    *,
    kf,
    model,
    times_epoch_sec,
    idata: az.InferenceData,
    sampled_names: list[str],
    transform_fn,
    fixed_params: dict[str, float],
    out_path: str,
    point: str = "median",
):
    """Build state diagnostics from a posterior point estimate and save figure."""
    samples_2d = idata_theta_to_2d(idata, expected_names=sampled_names)
    if point == "median":
        point_values = np.median(samples_2d, axis=0)
    elif point == "mean":
        point_values = np.mean(samples_2d, axis=0)
    else:
        raise ValueError(
            f"Unsupported point estimator '{point}'. Use 'median' or 'mean'."
        )

    sample_point = {name: point_values[i] for i, name in enumerate(sampled_names)}
    sample_point.update(fixed_params)
    params_point = transform_fn(sample_point)
    params_point = {k: v if np.ndim(v) == 0 else v for k, v in params_point.items()}
    params_point["obs_mode"] = "ragged"

    states_point = kf.get_states(params_point)
    if model.observation_series is None:
        raise RuntimeError(
            "Expected ragged observation series for plotting. "
            "Set params['obs_mode'] = 'ragged' before get_states."
        )

    obs_by_epoch = [ep.y for ep in model.observation_series.epochs]
    plot_phase_omgc_dm_diagnostics(
        times_epoch_sec=times_epoch_sec,
        obs_by_epoch=obs_by_epoch,
        residual_updates=states_point.residual,
        innovation_cov_updates=states_point.S_hphr,
        x_filt=states_point.x_filt,
        P_filt=states_point.P_filt,
        out_path=out_path,
    )
