# mwe_parkesdr3_analysis.py
from __future__ import annotations

import configparser
import numpy as np
import jax.numpy as jnp

from timkf.pipeline.cli import PipelineCLI
from timkf.pipeline import (
    PulsarDataLoader,
    AnalysisRunner,
    build_two_component_dm_transform_fn,
    get_fixed_param_values,
    load_prior_dict_from_config,
    persist_priors_to_config,
)
from timkf.models import ModelConfig, TwoComponentPhaseModelWithDM
from timkf.kalman import KalmanFilterStandard
from timkf.diagnostics import (
    load_saved_samples,
    make_cornerplot,
    make_state_diagnostic_plot,
    samples_to_2d,
)
from timkf.pipeline.prior_handling import PriorSpec


DEFAULT_PRIOR_DICT = {
    "log10tau": ("u", 3.0, 7.0),
    "lag": ("u", -1e-2, 1e-2),
    "log10ratio": ("u", -3.0, 3.0),
    "log10Qc": ("u", -30.0, -18.0),
    "log10Qs": ("u", -30.0, -18.0),
    "log10Qdm": ("u", -20.0, -10.0),
    "EFAC": ("u", 0.0, 4.0),
    "log10EQUAD": ("u", -10.0, -1.0),
    "log10jitter": ("u", -10.0, -1.0),
    # "EFAC": ("fixed", 1.0),
    # "EQUAD": ("fixed", 0.0),
    # "jitter": ("fixed", 0.0),
}

# ConfigParser lower-cases option keys; map common entries back to canonical names.
PRIOR_NAME_MAP = {
    "efac": "EFAC",
    "equad": "EQUAD",
    "log10equad": "log10EQUAD",
    "log10qdm": "log10Qdm",
    "log10qc": "log10Qc",
    "log10qs": "log10Qs",
}


def diagnostic_summary(
    *,
    out_directory: str,
    kf,
    model,
    times_epoch_sec,
    samples,
    sampled_names: list[str],
    transform_fn,
    prior_specs: dict[str, PriorSpec],
    point: str = "median",
) -> tuple[str, str]:
    """Create posterior corner plot + KF state diagnostics for a run."""
    fixed_params = get_fixed_param_values(prior_specs)
    prior_support = {
        name: (prior_specs.get(name).low, prior_specs.get(name).high)
        for name in sampled_names
    }
    corner_path = f"{out_directory}/corner_plot.png"
    make_cornerplot(
        samples=samples,
        sampled_names=sampled_names,
        out_path=corner_path,
        prior_support=None,
    )

    phase_path = f"{out_directory}/phase_omgc_dm_diagnostics.png"
    make_state_diagnostic_plot(
        kf=kf,
        model=model,
        times_epoch_sec=times_epoch_sec,
        samples=samples,
        sampled_names=sampled_names,
        transform_fn=transform_fn,
        fixed_params=fixed_params,
        out_path=phase_path,
        point=point,
    )
    return corner_path, phase_path


def main():
    pcli = PipelineCLI()
    cfg = pcli.src_config
    # ------------------------------------------------------------------
    # 1) Input data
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
    # Priors should be stable across reruns for the same run config.
    # Only bootstrap-write priors when none exist yet.
    has_priors_section = cfg.has_section("priors") and bool(list(cfg.items("priors")))
    prior_dict = load_prior_dict_from_config(
        cfg,
        default_prior_dict=DEFAULT_PRIOR_DICT,
        name_map=PRIOR_NAME_MAP,
    )
    if not has_priors_section:
        persist_priors_to_config(cfg, prior_dict)
        pcli.write_config(pcli.local_cfg_path)

    OMGC0_SCALE = 1e-9
    OMGC_DOT_SCALE = 1e-18
    runner = AnalysisRunner(configparser.ConfigParser())
    runner.setup_priors(
        prior_dict_input=prior_dict,
        tempo_psr=payload.psr,
        omgc_0_ref=omgc0_ref,
        omgc_dot_ref=omgc_dot_ref,
        omgc0_scale=OMGC0_SCALE,
        omgc_dot_scale=OMGC_DOT_SCALE,
    )
    transform_fn = build_two_component_dm_transform_fn(
        omgc0_ref=omgc0_ref,
        omgc_dot_ref=omgc_dot_ref,
        omgc0_scale=OMGC0_SCALE,
        omgc_dot_scale=OMGC_DOT_SCALE,
    )

    def loglike_fn(params: dict):
        return jnp.asarray(kf.get_likelihood(params))

    logdensity_fn = runner.build_logdensity(
        loglike_fn=loglike_fn, transform_fn=transform_fn
    )
    sampled_names = runner.get_sampled_param_names()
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

    rng = np.random.default_rng(seed)
    if nuts_backend == "numpyro" and num_chains > 1:
        x0 = np.stack(
            [runner.draw_initial_position(rng) for _ in range(num_chains)],
            axis=0,
        )
    else:
        x0 = runner.draw_initial_position(rng)

    print("Sampled parameters:", sampled_names)
    print("Prior bounds:")
    for name, spec in runner.prior_specs.items():
        print(f"  {name:10s} : {spec}")
    print("Initial theta:", x0)

    # Diagnostics-only mode: load samples from disk, skip NUTS, and go straight to diagnostics.
    if pcli.args.diagnostics_only:
        samples = load_saved_samples(
            out_directory=pcli.args.out_directory,
            samples_path=pcli.args.samples_path,
            expected_names=sampled_names,
        )
        print("Diagnostics-only mode: skipping NUTS.")
        print("Loaded saved samples shape:", samples.shape)
        corner_path, phase_resid_plot_path = diagnostic_summary(
            out_directory=pcli.args.out_directory,
            kf=kf,
            model=model,
            times_epoch_sec=times,
            samples=samples,
            sampled_names=sampled_names,
            transform_fn=transform_fn,
            prior_specs=runner.prior_specs,
            point=pcli.args.diagnostic_point,
        )
        print(f"Saved corner plot: {corner_path}")
        print(f"Saved phase/omgc/dm diagnostic: {phase_resid_plot_path}")
        return

    # ------------------------------------------------------------------
    # 4) Run NUTS
    # ------------------------------------------------------------------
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
    samples_2d = samples_to_2d(samples)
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

    corner_path, phase_resid_plot_path = diagnostic_summary(
        out_directory=pcli.args.out_directory,
        kf=kf,
        model=model,
        times_epoch_sec=times,
        samples=samples,
        sampled_names=sampled_names,
        transform_fn=transform_fn,
        prior_specs=runner.prior_specs,
        point=pcli.args.diagnostic_point,
    )
    print(f"Saved corner plot: {corner_path}")
    print(f"Saved phase/omgc/dm diagnostic: {phase_resid_plot_path}")


if __name__ == "__main__":
    main()
