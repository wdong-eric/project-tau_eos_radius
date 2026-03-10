# mwe_parkesdr3_analysis.py
from __future__ import annotations

import configparser
import numpy as np
import jax.numpy as jnp

from timkf.pipeline.cli import PipelineCLI
from timkf.pipeline import PulsarDataLoader, AnalysisRunner
from timkf.models import ModelConfig, TwoComponentPhaseModelWithDM
from timkf.kalman import KalmanFilterStandard

import corner
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


def _samples_to_2d(samples: np.ndarray) -> np.ndarray:
    """Normalize sampler outputs to (n_draw, n_dim) for summaries/plots."""
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3:
        n_chain, n_draw, n_dim = arr.shape
        return arr.reshape(n_chain * n_draw, n_dim)
    raise ValueError(f"Unsupported sample shape {arr.shape}; expected 2D or 3D")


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

    fig = plt.figure(figsize=(12, 12))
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

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    pcli = PipelineCLI()
    cfg = pcli.src_config
    # ------------------------------------------------------------------
    # 1) Input data (Parkes DR3 example)
    # ------------------------------------------------------------------
    parfile = cfg.get("data_spec", "parfile")
    timfile = cfg.get("data_spec", "timfile")
    USE_TEMPO_RESIDUAL = cfg.getboolean("data_spec", "tempo_residual", fallback=False)
    numeric_impl = cfg.get("data_spec", "numeric_impl")
    phase_source = "tempo_residual" if USE_TEMPO_RESIDUAL else "pulse_number"

    loader = PulsarDataLoader(dtype=numeric_impl)
    payload = loader.load(parfile=parfile, timfile=timfile)
    times, y_by_epoch, var_by_epoch, nu_ep_mhz = payload.to_model_inputs(phase_source)

    print(f"Loaded TOAs: {payload.times_toa.size}")
    print(f"Epochs: {payload.times_epoch.size}")
    print(f"Channels/epoch (first 5): {[len(x) for x in y_by_epoch[:5]]}")
    print(f"Frequencies/epoch (first 5): {[x for x in nu_ep_mhz[:5]]}")
    print(f"Associated pulse number: {payload.psr.pulse_number[:5]}")

    # ------------------------------------------------------------------
    # 2) Build model + KF
    # ------------------------------------------------------------------
    omgc0_ref = float(payload.omgc0_par)
    omgc_dot_ref = float(payload.omgc_dot_par)
    model_cfg = ModelConfig(
        numeric_impl=numeric_impl,
        IS_RESIDUAL=USE_TEMPO_RESIDUAL,  # pulse-number phase is absolute
        subtract_linear_trend=True,
        subtract_quadratic_trend=True,
        Omega_ref=omgc0_ref,
        Omega_dot_ref=omgc_dot_ref,
    )

    model = TwoComponentPhaseModelWithDM(
        model_config=model_cfg,
        times=np.asarray(times, dtype=np.float64),
        data=y_by_epoch,
        measurement_cov_diag=var_by_epoch,
        nu_ep_MHz=nu_ep_mhz,
    )
    kf = KalmanFilterStandard(model)

    # ------------------------------------------------------------------
    # 3) Prior setup + logdensity
    # ------------------------------------------------------------------
    # Keep first MWE stable: sample core dynamics/noise, fix EFAC/EQUAD/jitter.
    prior_dict = {
        "log10tau": ("u", 3, 7),
        "lag": ("u", -1e-2, 1e-2),
        "log10ratio": ("u", -3, 3),
        "log10Qc": ("u", -30, -18),
        "log10Qs": ("u", -30, -18),
        "log10Qdm": ("u", -14, -10),
    }
    fixed_params = {
        "EFAC": 1.0,
        "EQUAD": 0.0,
        "jitter": 0.0,
    }

    OMGC0_SCALE = 1e-9
    OMGC_DOT_SCALE = 1e-18
    runner = AnalysisRunner(configparser.ConfigParser())
    runner.setup_priors(
        prior_dict_input=prior_dict,
        tempo_psr=payload.psr,
        omgc_0_ref=omgc0_ref,
        omgc_dot_ref=omgc_dot_ref,
        fixed_params=fixed_params,
        omgc0_scale=OMGC0_SCALE,
        omgc_dot_scale=OMGC_DOT_SCALE,
    )

    def transform_fn(sampled: dict[str, jnp.ndarray]) -> dict[str, jnp.ndarray]:
        p = dict(sampled)
        z0 = p.pop("z_delta_omgc0", jnp.array(0.0, dtype=jnp.float64))
        z1 = p.pop("z_delta_omgc_dot", jnp.array(0.0, dtype=jnp.float64))
        p["omgc_0"] = omgc0_ref + jnp.asarray(OMGC0_SCALE, dtype=jnp.float64) * z0
        p["omgc_dot"] = (
            omgc_dot_ref + jnp.asarray(OMGC_DOT_SCALE, dtype=jnp.float64) * z1
        )
        log10tau = p.pop("log10tau")
        p["tau"] = 10**log10tau
        log10ratio = p.pop("log10ratio")
        p["ratio"] = 10**log10ratio
        log10Qc = p.pop("log10Qc")
        p["Qc"] = 10**log10Qc
        log10Qs = p.pop("log10Qs")
        p["Qs"] = 10**log10Qs
        log10Qdm = p.pop("log10Qdm")
        p["Qdm"] = 10**log10Qdm
        return p

    def loglike_fn(params: dict):
        return jnp.asarray(kf.get_likelihood(params))

    logdensity_fn = runner.build_logdensity(
        loglike_fn=loglike_fn, transform_fn=transform_fn
    )
    sampled_names = runner.get_sampled_param_names()
    x0 = runner.draw_initial_position(np.random.default_rng(0))

    print("Sampled parameters:", sampled_names)
    print("Prior bounds:")
    for name, spec in runner.prior_specs.items():
        print(f"  {name:10s} : {spec}")
    print("Initial theta:", x0)

    # ------------------------------------------------------------------
    # 4) Run NUTS
    # ------------------------------------------------------------------
    num_warmup = cfg.getint("sampler_config", "num_warmup")
    num_samples = cfg.getint("sampler_config", "num_samples")
    num_chains = cfg.getint("sampler_config", "num_chains")
    seed = cfg.getint("sampler_config", "seed")
    nuts_backend = cfg.get("sampler_config", "nuts_backend")
    chain_method = cfg.get("sampler_config", "chain_method", fallback="parallel")
    group_by_chain = cfg.getboolean(
        "sampler_config",
        "group_by_chain",
        fallback=(nuts_backend == "numpyro"),
    )

    result = runner.run_nuts(
        logdensity_fn=logdensity_fn,
        initial_position=x0,
        backend=nuts_backend,
        num_warmup=num_warmup,
        num_samples=num_samples,
        num_chains=num_chains,
        seed=seed,
        group_by_chain=group_by_chain,
        chain_method=chain_method,
    )

    samples = np.asarray(result.samples, dtype=np.float64)
    samples_2d = _samples_to_2d(samples)
    print("NUTS backend:", result.backend)
    print("Raw samples shape:", samples.shape)
    print("Flattened samples shape:", samples_2d.shape)
    np.savez(
        f"{pcli.args.out_directory}/samples.npz",
        samples=samples,
        samples_flat=samples_2d,
        logdensity=np.asarray(result.logdensity),
        acceptance_rate=np.asarray(result.acceptance_rate),
        names=np.array(sampled_names, dtype=object),
    )

    # quick posterior summary
    print("\nPosterior means:")
    for i, name in enumerate(sampled_names):
        print(f"  {name:10s} = {samples_2d[:, i].mean():.6g}")

    # corner plot
    sel = np.arange(len(sampled_names))
    nbins = [
        len(np.histogram_bin_edges(samples_2d[:, i], bins="auto")) - 1 for i in sel
    ]
    corner.corner(
        samples_2d,
        labels=[sampled_names[i] for i in sel],
        bins=nbins,
        show_titles=True,
        title_fmt=".2e",
    )
    plt.savefig(f"{pcli.args.out_directory}/corner_plot.png")

    # Convert posterior median sampled params -> physical params and run state filtering
    sample_med = {
        name: np.median(samples_2d[:, i]) for i, name in enumerate(sampled_names)
    }
    sample_med.update(fixed_params)
    p_med = transform_fn(sample_med)
    p_med = {k: v if np.ndim(v) == 0 else v for k, v in p_med.items()}
    p_med["obs_mode"] = "ragged"

    states_med = kf.get_states(p_med)

    if model.observation_series is None:
        raise RuntimeError(
            "Expected ragged observation series for plotting. "
            "Set params['obs_mode'] = 'ragged' before get_states."
        )

    obs_by_epoch = [ep.y for ep in model.observation_series.epochs]
    phase_resid_plot_path = f"{pcli.args.out_directory}/phase_omgc_dm_diagnostics.png"
    plot_phase_omgc_dm_diagnostics(
        times_epoch_sec=times,
        obs_by_epoch=obs_by_epoch,
        residual_updates=states_med.residual,
        innovation_cov_updates=states_med.S_hphr,
        x_filt=states_med.x_filt,
        P_filt=states_med.P_filt,
        out_path=phase_resid_plot_path,
    )
    print(f"Saved phase/omgc/dm diagnostic: {phase_resid_plot_path}")


if __name__ == "__main__":
    # argv = [
    #     "--out_directory",
    #     "./outdir",
    #     "--tag",
    #     "J0437",
    #     "--parfile",
    #     "data/parkesDR3/J0437-4715/J0437-4715.par",
    #     "--timfile",
    #     "data/parkesDR3/J0437-4715/J0437-4715.tim",
    #     "--tempo_residual",
    # ]
    main()
