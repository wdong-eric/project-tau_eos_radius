from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from timkf.diagnostics import (
    idata_theta_to_2d,
    load_saved_idata,
    make_cornerplot,
    make_state_diagnostic_plot,
)
from timkf.kalman import KalmanFilterStandard
from timkf.models import TwoComponentPhaseModelWithDM
from timkf.pipeline import (
    AnalysisRunner,
    PipelineCLI,
    PulsarDataLoader,
    build_two_component_dm_transform_fn,
    get_fixed_param_items,
    load_prior_dict_from_config,
)
from timkf.pipeline.prior_handling import PriorSpec
from timkf.sampling import format_nuts_diagnostics_summary


# ConfigParser lower-cases option keys; map common entries back to canonical names.
PRIOR_NAME_MAP = {
    "efac": "EFAC",
    "equad": "EQUAD",
    "log10equad": "log10EQUAD",
    "log10qdm": "log10Qdm",
    "log10qc": "log10Qc",
    "log10qs": "log10Qs",
    "log10qtot": "log10Qtot",
}

LATEX_NAME_MAP = {
    "EFAC": r"$\rm{EFAC}$",
    "log10EQUAD": r"$\log_{10}\rm{EQUAD}$",
    "log10jitter": r"$\log_{10}{\rm{jitter}}$",
    "log10Qdm": r"$\log_{10}Q_{\rm{DM}}$",
    "log10Qtot": r"$\log_{10}Q_{\rm{tot}}$",
    "fqs": r"$f_{Q_{\rm{s}}}$",
    "log10tau_dm": r"$\log_{10}\tau_{\rm{DM}}$",
    "log10tau": r"$\log_{10}\tau$",
    "x_s": r"$x_{\rm{s}}$",
    "z_delta_omgc0": r"$Z_{\delta\Omega_{\rm{c,0}}}$",
    "z_delta_omgc_dot": r"$Z_{\delta\dot{\Omega}_{\rm{c}}}$",
}


def diagnostic_summary(
    *,
    out_directory: str,
    model,
    times_epoch_sec,
    idata,
    sampled_names: list[str],
    transform_fn,
    prior_specs: dict[str, PriorSpec],
    point: str = "median",
) -> tuple[str, str]:
    """Create posterior corner plot + KF state diagnostics for a run."""
    fixed_params = get_fixed_param_items(prior_specs)
    prior_support = {
        name: (prior_specs.get(name).low, prior_specs.get(name).high)
        for name in sampled_names
    }
    corner_path = f"{out_directory}/corner_plot.png"
    make_cornerplot(
        idata=idata,
        sampled_names=sampled_names,
        out_path=corner_path,
        prior_support=None,
        latex_labels=LATEX_NAME_MAP,
    )

    phase_path = f"{out_directory}/phase_omgc_dm_diagnostics.png"
    make_state_diagnostic_plot(
        model=model,
        times_epoch_sec=times_epoch_sec,
        idata=idata,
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

    parfile = cfg.get("data_spec", "parfile")
    timfile = cfg.get("data_spec", "timfile")
    use_tempo_residual = cfg.getboolean("data_spec", "tempo_residual", fallback=False)
    numeric_impl = cfg.get("data_spec", "numeric_impl")
    phase_source = "tempo_residual" if use_tempo_residual else "pulse_number"

    loader = PulsarDataLoader()
    payload = loader.load(parfile=parfile, timfile=timfile)
    times, y_by_epoch, var_by_epoch, nu_ep_mhz = payload.to_model_inputs(phase_source)

    print(f"Loaded TOAs: {payload.times_toa.size}")
    print(f"Epochs: {payload.times_epoch.size}")
    print(f"Channels/epoch (first 5): {[len(x) for x in y_by_epoch[:5]]}")
    print(f"Frequencies/epoch (first 5): {[x for x in nu_ep_mhz[:5]]}")
    print(f"Associated pulse number: {payload.psr.pulse_number[:5]}")

    omgc0_ref = float(payload.omgc0_par)
    model = TwoComponentPhaseModelWithDM(
        times=np.asarray(times, dtype=np.float64),
        data=y_by_epoch,
        measurement_cov_diag=var_by_epoch,
        nu_ep_MHz=nu_ep_mhz,
        omega_ref=omgc0_ref,
        numeric_impl=numeric_impl,
    )

    prior_dict = load_prior_dict_from_config(cfg, name_map=PRIOR_NAME_MAP)
    if not prior_dict:
        raise ValueError(
            "No priors found in effective config. Declare all model parameters explicitly in [priors] or via --prior."
        )

    omgc0_scale = cfg.getfloat("sampler_config", "omgc0_scale", fallback=1e-9)
    omgc_dot_scale = cfg.getfloat("sampler_config", "omgc_dot_scale", fallback=1e-18)
    runner = AnalysisRunner()
    runner.setup_priors(
        prior_dict_input=prior_dict,
        tempo_psr=payload.psr,
        omgc0_scale=omgc0_scale,
        omgc_dot_scale=omgc_dot_scale,
    )
    transform_fn = build_two_component_dm_transform_fn(
        omgc0_scale=omgc0_scale, omgc_dot_scale=omgc_dot_scale
    )

    def evaluate_loglike(params: dict) -> jnp.ndarray:
        prepared = model.prepare(params)
        return jnp.asarray(KalmanFilterStandard(prepared).get_likelihood())

    model_fn = runner.build_numpyro_model(
        loglike_fn=evaluate_loglike,
        transform_fn=transform_fn,
    )
    sampled_names = list(runner.get_sampled_param_names())
    num_warmup = cfg.getint("sampler_config", "num_warmup")
    num_samples = cfg.getint("sampler_config", "num_samples")
    num_chains = cfg.getint("sampler_config", "num_chains")
    seed = cfg.getint("sampler_config", "seed")
    acceptance_prob = cfg.getfloat("sampler_config", "acceptance_prob", fallback=None)
    chain_method = cfg.get("sampler_config", "chain_method", fallback="parallel")

    rng = np.random.default_rng(seed)
    init_values = None
    init_params = None
    if num_chains > 1:
        chain_inits = [runner.draw_initial_values(rng) for _ in range(num_chains)]
        init_params = {
            name: np.asarray([draw[name] for draw in chain_inits], dtype=np.float64)
            for name in sampled_names
        }
    else:
        init_values = runner.draw_initial_values(rng)

    print("Sampled parameters:", sampled_names)
    print("Prior bounds:")
    for name, spec in runner.prior_specs.items():
        print(f"  {name:16s} : {spec}")
    if init_values is not None:
        print("Initial values:", init_values)
    else:
        print("Initial values (chain 0):", {k: v[0] for k, v in init_params.items()})

    if pcli.args.diagnostics_only:
        idata = load_saved_idata(
            out_directory=pcli.args.out_directory,
            samples_path=pcli.args.samples_path,
            expected_names=None,
        )
        print("Diagnostics-only mode: skipping NUTS.")
        print("Loaded saved posterior groups:", list(idata.groups()))
        corner_path, phase_plot_path = diagnostic_summary(
            out_directory=pcli.args.out_directory,
            model=model,
            times_epoch_sec=times,
            idata=idata,
            sampled_names=sampled_names,
            transform_fn=transform_fn,
            prior_specs=runner.prior_specs,
            point=pcli.args.diagnostic_point,
        )
        print(f"Saved corner plot: {corner_path}")
        print(f"Saved phase/omgc/dm diagnostic: {phase_plot_path}")
        return

    idata = runner.run_nuts(
        num_warmup=num_warmup,
        num_samples=num_samples,
        num_chains=num_chains,
        seed=seed,
        acceptance_prob=acceptance_prob,
        chain_method=chain_method,
        model_fn=model_fn,
        init_values=init_values,
        init_params=init_params,
        progress_bar=True,
    )

    samples_2d = idata_theta_to_2d(idata, expected_names=sampled_names)
    print("NUTS backend:", idata.attrs.get("backend", "numpyro"))
    if "theta" in idata.posterior:
        print("Posterior theta shape:", tuple(idata.posterior["theta"].shape))
    elif sampled_names:
        print(
            "Posterior per-parameter shape:",
            tuple(idata.posterior[sampled_names[0]].shape),
        )
    print("Flattened samples shape:", samples_2d.shape)
    print(format_nuts_diagnostics_summary(idata))
    idata.to_netcdf(f"{pcli.args.out_directory}/samples.nc")

    print("\nPosterior means:")
    for idx, name in enumerate(sampled_names):
        print(f"  {name:16s} = {samples_2d[:, idx].mean():.6g}")

    corner_path, phase_plot_path = diagnostic_summary(
        out_directory=pcli.args.out_directory,
        model=model,
        times_epoch_sec=times,
        idata=idata,
        sampled_names=sampled_names,
        transform_fn=transform_fn,
        prior_specs=runner.prior_specs,
        point=pcli.args.diagnostic_point,
    )
    print(f"Saved corner plot: {corner_path}")
    print(f"Saved phase/omgc/dm diagnostic: {phase_plot_path}")


if __name__ == "__main__":
    main()
