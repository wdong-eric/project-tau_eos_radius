from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from timkf.diagnostics import (
    idata_theta_to_2d,
    load_saved_idata,
    make_cornerplot,
    make_state_diagnostic_plot,
)
from timkf.models import TwoComponentPhaseModelWithDM
from timkf.pipeline import (
    AnalysisRunner,
    PipelineCLI,
    PulsarDataLoader,
    build_two_component_dm_transform_fn,
    get_fixed_param_items,
    load_prior_dict_from_config,
)
from timkf.pipeline.prior_handling import (
    PriorSpec,
    canonicalize_prior_name,
    expand_noise_priors_by_system,
)
from timkf.sampling import format_nuts_diagnostics_summary

LATEX_NAME_MAP = {
    "EFAC": r"$\rm{EFAC}$",
    "DMEFAC": r"$\rm{DMEFAC}$",
    "log10EQUAD": r"$\log_{10}\rm{EQUAD}$",
    "log10DMEQUAD": r"$\log_{10}\rm{DMEQUAD}$",
    "log10jitter": r"$\log_{10}{\rm{jitter}}$",
    "log10Qdm": r"$\log_{10}Q_{\rm{DM}}$",
    "log10Qtot": r"$\log_{10}Q_{\rm{tot}}$",
    "fqs": r"$f_{Q_{\rm{s}}}$",
    "log10tau_dm": r"$\log_{10}\tau_{\rm{DM}}$",
    "log10tau": r"$\log_{10}\tau$",
    "x_s": r"$x_{\rm{s}}$",
    "z_delta_omgc_0": r"$Z_{\delta\Omega_{\rm{c,0}}}$",
    "z_delta_omgc_dot": r"$Z_{\delta\dot{\Omega}_{\rm{c}}}$",
}


def diagnostic_summary(
    *,
    out_directory: str,
    model,
    times_epoch_sec,
    dmx_metadata,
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
        if name in prior_specs and prior_specs[name].kind != "delta"
    }
    prior_axis_scales = {}
    for name in prior_support.keys():
        spec = prior_specs[name]
        if "log" in spec.kind:
            prior_axis_scales[name] = "log"
        else:
            prior_axis_scales[name] = "linear"
    corner_path = f"{out_directory}/corner_plot.png"
    make_cornerplot(
        idata=idata,
        out_path=corner_path,
        prior_support=prior_support or None,
        prior_axis_scales=prior_axis_scales or None,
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
        dmx_metadata=dmx_metadata,
        out_path=phase_path,
        point=point,
    )
    return corner_path, phase_path


def main():
    pcli = PipelineCLI()
    cfg = pcli.src_config

    parfile = cfg.get("data_spec", "parfile")
    dmx_parfile = cfg.get("data_spec", "dmx_parfile", fallback=None)
    timfile = cfg.get("data_spec", "timfile")
    data_mode = cfg.get("data_spec", "data_mode", fallback="nb")
    dm_process = cfg.get("data_spec", "dm_process")
    use_tempo_residual = cfg.getboolean("data_spec", "tempo_residual", fallback=False)
    tie_initial_spin_offsets = cfg.getboolean(
        "data_spec", "tie_initial_spin_offsets", fallback=True
    )
    force_global_system_tag = cfg.getboolean("data_spec", "force_global_system_tag")
    numeric_impl = cfg.get("data_spec", "numeric_impl")
    phase_source = (
        "tempo_residual"
        if (data_mode == "wb" or use_tempo_residual)
        else "pulse_number"
    )

    loader = PulsarDataLoader(force_global_system_tag=force_global_system_tag)
    payload = loader.load(
        parfile=parfile,
        timfile=timfile,
        data_mode=data_mode,
        dmx_parfile=dmx_parfile,
    )
    model_kwargs = payload.to_model_inputs(phase_source=phase_source)

    omgc0_ref = float(payload.omgc0_par)
    model = TwoComponentPhaseModelWithDM(
        **model_kwargs,
        omega_ref=omgc0_ref,
        data_mode=data_mode,
        dm_process=dm_process,
        numeric_impl=numeric_impl,
        tie_initial_spin_offsets=tie_initial_spin_offsets,
    )

    print(f"JAX local device count: {jax.local_device_count()}")
    print(f"Data mode: {data_mode}")
    print(f"Loaded TOAs: {model_kwargs['times'].size}")
    print(
        f"Maximum channel count in an epoch: {max(len(x) for x in model_kwargs['data'])}"
    )
    if data_mode == "wb":
        print("Wideband mode: one KF step per TOA with phase+DM rows")
        print(f"Systems: {payload.system_tags_unique}")
        print(f"Frequencies (first 5): {payload.freq_mhz[:5]}")
    else:
        print(f"Epochs: {model_kwargs['times'].size}")
        print(f"Channels/epoch (first 5): {[len(x) for x in model_kwargs['data'][:5]]}")
        print(
            f"Frequencies/epoch (first 5): {[x for x in model_kwargs['nu_ep_MHz'][:5]]}"
        )
        print(f"System tags (first 5): {model_kwargs['system_tag_by_epoch'][:5]}")
    print(f"Associated pulse number: {payload.psr.pulse_number[:5]}")

    prior_dict = load_prior_dict_from_config(cfg, name_map=canonicalize_prior_name)
    prior_dict = expand_noise_priors_by_system(
        prior_dict,
        data_mode=data_mode,
        system_tags_unique=payload.system_tags_unique,
    )
    if not prior_dict:
        raise ValueError(
            "No priors found in effective config. Declare all model parameters explicitly in [priors] or via --prior."
        )

    runner = AnalysisRunner()
    runner.setup_priors(
        prior_dict_input=prior_dict,
        tempo_psr=payload.psr,
        derive_missing_spin_priors=True,
    )
    transform_fn = build_two_component_dm_transform_fn(
        data_mode=data_mode,
        system_tags_unique=payload.system_tags_unique,
        dm_process=dm_process,
        tie_initial_spin_offsets=tie_initial_spin_offsets,
    )

    def evaluate_loglike(params: dict) -> jnp.ndarray:
        return jnp.asarray(model.loglike(params))

    model_fn = runner.build_numpyro_model(
        loglike_fn=evaluate_loglike,
        transform_fn=transform_fn,
    )
    sampled_names = list(runner.get_sampled_param_names())
    sampler_backend = cfg.get("sampler_config", "sampler_backend", fallback="nuts")
    num_warmup = cfg.getint("sampler_config", "num_warmup", fallback=0)
    num_samples = cfg.getint("sampler_config", "num_samples", fallback=None)
    posterior_resample_count = cfg.get(
        "sampler_config", "posterior_resample_count", fallback=None
    )
    num_chains = cfg.getint("sampler_config", "num_chains", fallback=1)
    seed = cfg.getint("sampler_config", "seed")
    num_live_points = cfg.getint("sampler_config", "num_live_points", fallback=None)
    nested_dlogz = cfg.getfloat("sampler_config", "nested_dlogz", fallback=None)
    acceptance_prob = cfg.getfloat("sampler_config", "acceptance_prob", fallback=None)
    chain_method = cfg.get("sampler_config", "chain_method", fallback="parallel")

    rng = np.random.default_rng(seed)
    init_values = None
    init_params = None
    if sampler_backend == "nuts":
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
    if sampler_backend == "nuts":
        if init_values is not None:
            print("Initial values:", init_values)
        else:
            print(
                "Initial values (chain 0):", {k: v[0] for k, v in init_params.items()}
            )

    if pcli.args.diagnostics_only:
        idata = load_saved_idata(
            out_directory=pcli.args.out_directory,
            samples_path=pcli.args.samples_path,
            expected_names=None,
        )
        print(f"Diagnostics-only mode: skipping {sampler_backend}.")
        print("Loaded saved posterior groups:", list(idata.groups()))
        corner_path, phase_plot_path = diagnostic_summary(
            out_directory=pcli.args.out_directory,
            model=model,
            times_epoch_sec=model_kwargs["times"],
            dmx_metadata=payload.dmx_metadata,
            idata=idata,
            sampled_names=sampled_names,
            transform_fn=transform_fn,
            prior_specs=runner.prior_specs,
            point=pcli.args.diagnostic_point,
        )
        print(f"Saved corner plot: {corner_path}")
        print(f"Saved phase/omgc/dm diagnostic: {phase_plot_path}")
        return

    if sampler_backend == "nuts":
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
    elif sampler_backend == "nested":
        constructor_kwargs = {}
        termination_kwargs = {}
        if num_live_points is not None:
            constructor_kwargs["num_live_points"] = num_live_points
        if nested_dlogz is not None:
            termination_kwargs["dlogZ"] = nested_dlogz
        idata = runner.run_nested(
            model_fn=model_fn,
            num_samples=num_samples,
            posterior_resample_count=posterior_resample_count,
            seed=seed,
            constructor_kwargs=constructor_kwargs or None,
            termination_kwargs=termination_kwargs or None,
            results_path=f"{pcli.args.out_directory}/ns_results.json",
        )
    else:
        raise ValueError(
            f"Unknown sampler backend '{sampler_backend}'. Expected 'nuts' or 'nested'."
        )

    samples_2d = idata_theta_to_2d(idata, expected_names=sampled_names)
    print("Sampler backend:", idata.attrs.get("backend", sampler_backend))
    if "theta" in idata.posterior:
        print("Posterior theta shape:", tuple(idata.posterior["theta"].shape))
    elif sampled_names:
        print(
            "Posterior per-parameter shape:",
            tuple(idata.posterior[sampled_names[0]].shape),
        )
    print("Flattened samples shape:", samples_2d.shape)
    if sampler_backend == "nuts":
        print(format_nuts_diagnostics_summary(idata))
    idata.to_netcdf(f"{pcli.args.out_directory}/samples.nc")
    if sampler_backend == "nested":
        print(
            "Saved raw nested results:",
            idata.attrs.get(
                "nested_results_path", f"{pcli.args.out_directory}/ns_results.json"
            ),
        )

    print("\nPosterior means:")
    for idx, name in enumerate(sampled_names):
        print(f"  {name:16s} = {samples_2d[:, idx].mean():.6g}")

    corner_path, phase_plot_path = diagnostic_summary(
        out_directory=pcli.args.out_directory,
        model=model,
        times_epoch_sec=model_kwargs["times"],
        dmx_metadata=payload.dmx_metadata,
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
