from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Callable

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _path in (_REPO_ROOT, _REPO_ROOT / "src"):
    _path_str = str(_path)
    if _path_str not in sys.path:
        sys.path.insert(0, _path_str)

import arviz as az
import jax
import jax.numpy as jnp
import numpy as np

from timkf.diagnostics import (
    idata_theta_to_2d,
    load_saved_idata,
    make_cornerplot,
    make_state_diagnostic_plot,
)
from timkf.models import STRN1CPhaseModel, TwoComponentPhaseModel, WTN1CPhaseModel
from timkf.pipeline import (
    AnalysisRunner,
    PipelineCLI,
    PulsarDataLoader,
    build_one_component_strn_transform_fn,
    build_one_component_wtn_transform_fn,
    build_two_component_phase_transform_fn,
    canonicalize_prior_name,
    expand_noise_priors_by_system,
    get_fixed_param_items,
    load_prior_dict_from_config,
)
from timkf.pipeline.prior_handling import PriorSpec
from timkf.sampling import format_nuts_diagnostics_summary


LATEX_NAME_MAP = {
    "EFAC": r"$\rm{EFAC}$",
    "DMEFAC": r"$\rm{DMEFAC}$",
    "log10EQUAD": r"$\log_{10}\rm{EQUAD}$",
    "log10DMEQUAD": r"$\log_{10}\rm{DMEQUAD}$",
    "log10jitter": r"$\log_{10}{\rm{jitter}}$",
    "log10Qc": r"$\log_{10}Q_{\rm{c}}$",
    "log10Qtot": r"$\log_{10}Q_{\rm{tot}}$",
    "fqs": r"$f_{Q_{\rm{s}}}$",
    "log10tau_dm": r"$\log_{10}\tau_{\rm{DM}}$",
    "log10tau": r"$\log_{10}\tau$",
    "x_s": r"$x_{\rm{s}}$",
    "z_delta_omgc_0": r"$Z_{\delta\Omega_{\rm{c,0}}}$",
    "z_delta_omgc_dot": r"$Z_{\delta\dot{\Omega}_{\rm{c}}}$",
    "delta_phic_0": r"$\delta\phi_{\rm{c,0}}$",
}


@dataclass(frozen=True)
class ModelContext:
    model: object
    transform_fn: Callable[[dict], dict]
    times_epoch_sec: object
    dmx_metadata: object | None
    supports_state_diagnostic: bool


def _load_payload_and_inputs(cfg):
    parfile = cfg.get("data_spec", "parfile")
    dmx_parfile = cfg.get("data_spec", "dmx_parfile", fallback=None)
    timfile = cfg.get("data_spec", "timfile")
    data_mode = cfg.get("data_spec", "data_mode", fallback="nb")
    use_tempo_residual = cfg.getboolean("data_spec", "tempo_residual", fallback=False)
    force_global_system_tag = cfg.getboolean(
        "data_spec", "force_global_system_tag", fallback=False
    )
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
    return payload, payload.to_model_inputs(phase_source=phase_source)


def _build_model_context(cfg, payload, model_kwargs) -> ModelContext:
    model_name = cfg.get("model_spec", "name", fallback="strn1c")
    data_mode = cfg.get("data_spec", "data_mode", fallback="nb")
    numeric_impl = cfg.get("data_spec", "numeric_impl")
    tie_initial_spin_offsets = cfg.getboolean(
        "data_spec", "tie_initial_spin_offsets", fallback=True
    )

    if model_name == "strn2c":
        if data_mode != "nb":
            raise ValueError("model='strn2c' currently supports data_mode='nb' only.")
        if numeric_impl != "jax":
            raise ValueError("model='strn2c' requires numeric_impl='jax'.")
        model = TwoComponentPhaseModel(
            times=model_kwargs["times"],
            data=model_kwargs["data"],
            meas_cov_diag=model_kwargs["meas_cov_diag"],
            omega_ref=float(payload.omgc0_par),
            system_tag_by_epoch=model_kwargs["system_tag_by_epoch"],
            numeric_impl=numeric_impl,
            tie_initial_spin_offsets=tie_initial_spin_offsets,
        )
        transform_fn = build_two_component_phase_transform_fn(
            system_tags_unique=payload.system_tags_unique,
            tie_initial_spin_offsets=tie_initial_spin_offsets,
        )
        return ModelContext(
            model=model,
            transform_fn=transform_fn,
            times_epoch_sec=model_kwargs["times"],
            dmx_metadata=None,
            supports_state_diagnostic=False,
        )

    if model_name in {"strn1c", "wtn1c"}:
        if data_mode != "nb":
            raise ValueError(
                f"model='{model_name}' currently supports data_mode='nb' only."
            )
        if numeric_impl != "jax":
            raise ValueError(f"model='{model_name}' requires numeric_impl='jax'.")
        model_cls = STRN1CPhaseModel if model_name == "strn1c" else WTN1CPhaseModel
        transform_builder = (
            build_one_component_strn_transform_fn
            if model_name == "strn1c"
            else build_one_component_wtn_transform_fn
        )
        model = model_cls(
            times=model_kwargs["times"],
            data=model_kwargs["data"],
            meas_cov_diag=model_kwargs["meas_cov_diag"],
            system_tag_by_epoch=model_kwargs["system_tag_by_epoch"],
            numeric_impl=numeric_impl,
        )
        transform_fn = transform_builder(
            system_tags_unique=payload.system_tags_unique,
        )
        return ModelContext(
            model=model,
            transform_fn=transform_fn,
            times_epoch_sec=model_kwargs["times"],
            dmx_metadata=None,
            supports_state_diagnostic=False,
        )

    raise ValueError(
        f"Unknown model '{model_name}'. Expected 'wtn1c', 'strn1c', or 'strn2c'."
    )


def _setup_runner(cfg, payload) -> AnalysisRunner:
    data_mode = cfg.get("data_spec", "data_mode", fallback="nb")
    prior_dict = load_prior_dict_from_config(cfg, name_map=canonicalize_prior_name)
    prior_dict = expand_noise_priors_by_system(
        prior_dict,
        data_mode=data_mode,
        system_tags_unique=payload.system_tags_unique,
    )
    if not prior_dict:
        raise ValueError(
            "No priors found in effective config. Declare all model parameters "
            "explicitly in [priors] or via --prior."
        )

    runner = AnalysisRunner()
    runner.setup_priors(
        prior_dict_input=prior_dict,
        tempo_psr=payload.psr,
        derive_missing_spin_priors=True,
    )
    return runner


def _make_corner_plot(
    *,
    out_directory: str,
    idata: az.InferenceData,
    prior_specs: dict[str, PriorSpec],
) -> str:
    sampled_names = list(idata.posterior.data_vars)
    prior_support = {
        name: (prior_specs[name].low, prior_specs[name].high)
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
        prior_axis_scales=prior_axis_scales,
        latex_labels=LATEX_NAME_MAP,
    )
    return corner_path


def _make_state_plot_if_supported(
    *,
    out_directory: str,
    context: ModelContext,
    idata: az.InferenceData,
    sampled_names: list[str],
    prior_specs: dict[str, PriorSpec],
    point: str,
) -> str | None:
    if not context.supports_state_diagnostic:
        return None

    path = f"{out_directory}/phase_omgc_dm_diagnostics.png"
    make_state_diagnostic_plot(
        model=context.model,
        times_epoch_sec=context.times_epoch_sec,
        idata=idata,
        sampled_names=sampled_names,
        transform_fn=context.transform_fn,
        fixed_params=get_fixed_param_items(prior_specs),
        dmx_metadata=context.dmx_metadata,
        out_path=path,
        point=point,
    )
    return path


def _run_sampler(
    cfg,
    runner: AnalysisRunner,
    model_fn,
    sampled_names: list[str],
    *,
    out_directory: str,
):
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

        return runner.run_nuts(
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

    if sampler_backend == "nested":
        constructor_kwargs = {}
        termination_kwargs = {}
        if num_live_points is not None:
            constructor_kwargs["num_live_points"] = num_live_points
        if nested_dlogz is not None:
            termination_kwargs["dlogZ"] = nested_dlogz
        return runner.run_nested(
            model_fn=model_fn,
            num_samples=num_samples,
            posterior_resample_count=posterior_resample_count,
            seed=seed,
            constructor_kwargs=constructor_kwargs or None,
            termination_kwargs=termination_kwargs or None,
            results_path=f"{out_directory}/ns_results.json",
        )

    raise ValueError(
        f"Unknown sampler backend '{sampler_backend}'. Expected 'nuts' or 'nested'."
    )


def main(argv: list[str] | None = None) -> int:
    pcli = PipelineCLI(argv=argv)
    cfg = pcli.src_config
    out_directory = pcli.args.out_directory

    payload, model_kwargs = _load_payload_and_inputs(cfg)
    context = _build_model_context(cfg, payload, model_kwargs)
    runner = _setup_runner(cfg, payload)

    def evaluate_loglike(params: dict) -> jnp.ndarray:
        return jnp.asarray(context.model.loglike(params))

    model_fn = runner.build_numpyro_model(
        loglike_fn=evaluate_loglike,
        transform_fn=context.transform_fn,
    )
    sampled_names = list(runner.get_sampled_param_names())

    print(f"JAX local device count: {jax.local_device_count()}")
    print(f"Model: {pcli.args.model}")
    print(f"Data mode: {cfg.get('data_spec', 'data_mode', fallback='nb')}")
    print(f"Loaded epochs/TOAs: {np.asarray(model_kwargs['times']).size}")
    print("Sampled parameters:", sampled_names)
    print("Prior bounds:")
    for name, spec in runner.prior_specs.items():
        print(f"  {name:16s} : {spec}")

    if pcli.args.diagnostics_only:
        idata = load_saved_idata(
            out_directory=out_directory,
            samples_path=pcli.args.samples_path,
            expected_names=None,
        )
        print("Diagnostics-only mode: skipping sampler.")
    else:
        idata = _run_sampler(
            cfg,
            runner,
            model_fn,
            sampled_names,
            out_directory=out_directory,
        )
        idata.to_netcdf(f"{out_directory}/samples.nc")

    samples_2d = idata_theta_to_2d(idata, expected_names=sampled_names)
    sampler_backend = cfg.get("sampler_config", "sampler_backend", fallback="nuts")
    print("Sampler backend:", idata.attrs.get("backend", sampler_backend))
    print("Flattened samples shape:", samples_2d.shape)
    if sampler_backend == "nuts" and not pcli.args.diagnostics_only:
        print(format_nuts_diagnostics_summary(idata))
    if sampler_backend == "nested":
        print(
            "Saved raw nested results:",
            idata.attrs.get("nested_results_path", f"{out_directory}/ns_results.json"),
        )

    print("\nPosterior means:")
    for idx, name in enumerate(sampled_names):
        print(f"  {name:16s} = {samples_2d[:, idx].mean():.6g}")

    corner_path = _make_corner_plot(
        out_directory=out_directory,
        idata=idata,
        prior_specs=runner.prior_specs,
    )
    print(f"Saved corner plot: {corner_path}")
    state_path = _make_state_plot_if_supported(
        out_directory=out_directory,
        context=context,
        idata=idata,
        sampled_names=sampled_names,
        prior_specs=runner.prior_specs,
        point=pcli.args.diagnostic_point,
    )
    if state_path is not None:
        print(f"Saved phase/omgc/dm diagnostic: {state_path}")
    else:
        print("State diagnostic plot skipped for this model.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
