# mwe_parkesdr3_analysis.py
from __future__ import annotations

import configparser
from pathlib import Path
import numpy as np
import jax.numpy as jnp

from timkf.pipeline.cli import PipelineCLI
from timkf.pipeline import PulsarDataLoader, AnalysisRunner
from timkf.models import ModelConfig, TwoComponentPhaseModelWithDM
from timkf.kalman import KalmanFilterStandard
from timkf.diagnostics import (
    make_cornerplot,
    make_state_diagnostic_plot,
    samples_to_2d,
)


def diagnostic_summary(
    *,
    out_directory: str,
    kf,
    model,
    times_epoch_sec,
    samples,
    sampled_names: list[str],
    transform_fn,
    fixed_params: dict[str, float],
    point: str = "median",
) -> tuple[str, str]:
    """Create posterior corner plot + KF state diagnostics for a run."""
    corner_path = f"{out_directory}/corner_plot.png"
    make_cornerplot(
        samples=samples,
        sampled_names=sampled_names,
        out_path=corner_path,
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


def load_saved_samples(
    *,
    out_directory: str,
    samples_path: str | None,
    expected_names: list[str] | None = None,
) -> np.ndarray:
    """Load saved posterior samples from disk and validate parameter names."""
    resolved = (
        Path(samples_path) if samples_path else Path(out_directory) / "samples.npz"
    )
    if not resolved.exists():
        raise FileNotFoundError(
            f"Saved samples file not found: {resolved}. "
            "Run sampling first or pass --samples_path."
        )

    with np.load(resolved, allow_pickle=True) as payload:
        if "samples" not in payload:
            raise ValueError(
                f"Invalid samples file: missing 'samples' array in {resolved}"
            )
        samples = np.asarray(payload["samples"], dtype=np.float64)
        if expected_names is not None and "names" in payload:
            loaded_names = [str(v) for v in payload["names"].tolist()]
            if loaded_names != list(expected_names):
                raise ValueError(
                    "Saved sample parameter names do not match current run setup.\n"
                    f"Saved:   {loaded_names}\n"
                    f"Current: {list(expected_names)}"
                )
    return samples


def fixed_params_from_prior_specs(prior_specs) -> dict[str, float]:
    """Collect delta-prior values for diagnostics/state reconstruction."""
    fixed: dict[str, float] = {}
    for name, spec in prior_specs.items():
        if spec.kind == "delta" and spec.value is not None:
            fixed[name] = float(spec.value)
    return fixed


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
    # Single source of truth: prior_dict controls sampled vs fixed parameters.
    # Use ("delta", value) to fix a parameter without touching any other code.
    prior_dict = {
        "log10tau": ("u", 3, 7),
        "lag": ("u", -1e-2, 1e-2),
        "log10ratio": ("u", -3, 3),
        "log10Qc": ("u", -30, -18),
        "log10Qs": ("u", -30, -18),
        "log10Qdm": ("u", -14, -10),
        "EFAC": ("u", 0, 4),
        "log10EQUAD": ("u", -10, -1),
        "log10jitter": ("u", -10, -1),
        # "EFAC": ("fixed", 1.0),
        # "EQUAD": ("fixed", 0.0),
        # "jitter": ("fixed", 0.0),
    }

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
    fixed_params = fixed_params_from_prior_specs(runner.prior_specs)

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
        if "log10EQUAD" in p:
            log10equad = p.pop("log10EQUAD")
            p["EQUAD"] = 10**log10equad
        elif "EQUAD" in p:
            p["EQUAD"] = jnp.asarray(p["EQUAD"], dtype=jnp.float64)

        if "log10jitter" in p:
            log10jitter = p.pop("log10jitter")
            p["jitter"] = 10**log10jitter
        elif "jitter" in p:
            p["jitter"] = jnp.asarray(p["jitter"], dtype=jnp.float64)
        else:
            p["jitter"] = jnp.array(0.0, dtype=jnp.float64)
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
            fixed_params=fixed_params,
            point=pcli.args.diagnostic_point,
        )
        print(f"Saved corner plot: {corner_path}")
        print(f"Saved phase/omgc/dm diagnostic: {phase_resid_plot_path}")
        return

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
        fixed_params=fixed_params,
        point=pcli.args.diagnostic_point,
    )
    print(f"Saved corner plot: {corner_path}")
    print(f"Saved phase/omgc/dm diagnostic: {phase_resid_plot_path}")


if __name__ == "__main__":
    main()
