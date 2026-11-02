"""Run one fresh NUTS initialization arm with a selected mass-matrix adaptation."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import tarfile
from copy import copy
from dataclasses import replace
from importlib.metadata import distribution, version
from pathlib import Path
from time import perf_counter

import arviz as az
import jax
import numpyro

from psrspin.config import (
    NUTSSamplerConfig,
    OutputConfig,
    RunConfig,
    load_run_config,
    resolved_config_toml,
)
from psrspin.inference import run_numpyro_model_nuts, summarize_nuts_diagnostics
from psrspin.io import atomic_destination
from psrspin.runtime import RuntimeComponents, assemble_runtime, build_runtime

from .pathfinder import pathfinder_initial_params


def build_synthetic_runtime(
    config: RunConfig, study: dict, *, simulation_seed: int, output: Path
) -> RuntimeComponents:
    """Adapt one existing schema-v2 synthetic injection to the same NUTS target."""
    from scripts import run_physical_recovery_study as recovery

    if (
        study["schema_version"] != 2
        or study["dataset"].get("kind", "synthetic") != "synthetic"
    ):
        raise ValueError("the adapter requires a schema-v2 synthetic study")
    injection_config = load_run_config(study["injection"]["config"])
    if config.input is not None or injection_config.input is not None:
        raise ValueError("synthetic fit and injection configs must not declare [input]")
    spin_pulsar = recovery._synthetic_pulsar(study["dataset"])
    truth = study["injection"]["truth"]
    flat_coefficients = study["injection"]["flat_coefficients"]
    injection_runtime = assemble_runtime(injection_config, spin_pulsar)
    recovery._validate_truth(injection_runtime, truth, owner="injection")
    truth_runtime = recovery._fixed_truth_runtime(injection_runtime, truth)
    simulation = truth_runtime.hybrid_model.simulate_hybrid_residuals(
        truth, seed=simulation_seed, flat_coefficients=flat_coefficients
    )
    injected_pulsar = copy(spin_pulsar.pulsar)
    injected_pulsar.residuals = simulation.residual_s
    runtime = assemble_runtime(config, replace(spin_pulsar, pulsar=injected_pulsar))
    recovery._validate_truth(runtime, truth, owner="fit")
    # Reuse the study's component, dense-likelihood, and dynamics preflight.
    recovery._save_injection_artifacts(
        output,
        assemble_runtime(injection_config, runtime.spin_pulsar),
        truth,
        simulation,
        simulation_seed=simulation_seed,
        flat_coefficients=flat_coefficients,
        dense_validation_blocks=study.get("dense_validation_blocks"),
    )
    return runtime


def _save_manifest(path: Path, manifest: dict) -> None:
    with atomic_destination(path) as temporary:
        temporary.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--method", required=True, choices=("default", "pathfinder"))
    parser.add_argument(
        "--output", required=True, type=Path, help="new experiment directory"
    )
    parser.add_argument("--seed", type=int, help="override the configured seed")
    parser.add_argument(
        "--synthetic-study", type=Path, help="schema-v2 injection study"
    )
    parser.add_argument(
        "--simulation-seed", type=int, help="required with --synthetic-study"
    )
    parser.add_argument("--pf-maxiter", type=int, default=30)
    parser.add_argument("--pf-elbo-draws", type=int, default=16)
    parser.add_argument(
        "--dense-mass", action="store_true", help="adapt a full NUTS mass matrix"
    )
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args(argv)
    config = load_run_config(args.config)
    if not isinstance(config.sampler, NUTSSamplerConfig):
        parser.error("the experiment requires a NUTS configuration")
    if args.pf_maxiter < 1 or args.pf_elbo_draws < 1:
        parser.error("Pathfinder iteration and draw counts must be positive")
    if (args.synthetic_study is None) != (args.simulation_seed is None):
        parser.error(
            "--synthetic-study and --simulation-seed must be supplied together"
        )
    if args.simulation_seed is not None and not 0 <= args.simulation_seed <= 2**32 - 1:
        parser.error("--simulation-seed must be between 0 and 2**32 - 1")
    sampler = config.sampler
    if args.seed is not None:
        sampler = NUTSSamplerConfig.model_validate(
            {**sampler.model_dump(), "seed": args.seed}
        )
    output = args.output.resolve()
    config = config.model_copy(
        update={"sampler": sampler, "output": OutputConfig(directory=output)}
    )
    # Fresh processes and directories prevent resume/JIT-cache contamination of timings.
    output.mkdir(parents=True, exist_ok=False)
    (output / "resolved_config.toml").write_text(resolved_config_toml(config))
    root = Path(__file__).resolve().parents[2]
    source_paths = [
        *sorted((root / "src/psrspin").rglob("*.py")),
        *sorted(Path(__file__).resolve().parent.glob("*.py")),
        root / "pyproject.toml",
        root / "uv.lock",
    ]
    study = None
    if args.synthetic_study is not None:
        from scripts import run_physical_recovery_study as recovery

        study = recovery.load_study(args.synthetic_study)
        source_paths.append(Path(recovery.__file__).resolve())
        (output / "injection_study.toml").write_bytes(args.synthetic_study.read_bytes())
        (output / "injection_config.toml").write_bytes(
            study["injection"]["config"].read_bytes()
        )
    with tarfile.open(output / "source_snapshot.tar.gz", "w:gz") as archive:
        for path in source_paths:
            archive.add(path, arcname=str(path.relative_to(root)))
    discovery_source = json.loads(
        distribution("discovery").read_text("direct_url.json") or "{}"
    )
    manifest = {
        "status": "running",
        "stage": "runtime_assembly",
        "experimental": True,
        "method": args.method,
        "seed": sampler.seed,
        "dense_mass": args.dense_mass,
        "pf_maxiter": args.pf_maxiter,
        "pf_elbo_draws": args.pf_elbo_draws,
        "path_policy": "one independent path and one draw per chain",
        "versions": {
            name: version(name)
            for name in (
                "jax",
                "jaxlib",
                "numpyro",
                "blackjax",
                "optax",
                "arviz",
                "discovery",
            )
        },
        "platform": platform.platform(),
        "discovery_revision": discovery_source.get("vcs_info", {}).get("commit_id"),
        "git_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip(),
        "source_sha256": {
            str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in source_paths
        },
        "timing_scope": (
            "runtime assembly + initialization + NUTS warmup and sampling, "
            "including JIT compilation and checkpoint writes; "
            "excludes imports and final export"
        ),
    }
    if config.input is not None:
        manifest["input_sha256"] = {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (config.input.parfile, config.input.timfile)
        }
    if study is not None:
        manifest["simulation_seed"] = args.simulation_seed
        manifest["input_sha256"] = {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (args.synthetic_study.resolve(), study["injection"]["config"])
        }
        manifest["timing_scope"] += (
            "; synthetic assembly includes simulation and injection preflight"
        )
    manifest_path = output / "experiment.json"
    _save_manifest(manifest_path, manifest)
    numpyro.enable_x64()
    started = perf_counter()
    try:
        runtime = (
            build_runtime(config)
            if study is None
            else build_synthetic_runtime(
                config, study, simulation_seed=args.simulation_seed, output=output
            )
        )
        model = runtime.registry.make_numpyro_model(runtime.hybrid_model)
        assembled = perf_counter()
        manifest["runtime_assembly_s"] = assembled - started
        manifest["devices"] = [str(device) for device in jax.devices()]
        manifest["sampled_names"] = runtime.registry.sampled_names
        manifest["n_toas"] = runtime.spin_pulsar.n_rows
        if study is not None:
            manifest["injection_components_sha256"] = hashlib.sha256(
                (output / "injection_components.npz").read_bytes()
            ).hexdigest()
        manifest["stage"] = (
            "pathfinder_initialization" if args.method == "pathfinder" else "nuts"
        )
        _save_manifest(manifest_path, manifest)
        init_params = None
        if args.method == "pathfinder":
            initialization = pathfinder_initial_params(
                model,
                # Separate this experiment's Pathfinder stream from the NUTS stream.
                rng_key=jax.random.fold_in(jax.random.PRNGKey(sampler.seed), 0x5046),
                num_chains=sampler.num_chains,
                maxiter=args.pf_maxiter,
                num_elbo_draws=args.pf_elbo_draws,
            )
            init_params = initialization.init_params
            manifest["elbo_by_chain"] = initialization.elbo_by_chain
            manifest["initial_potential_energy_by_chain"] = (
                initialization.potential_energy_by_chain
            )
        initialized = perf_counter()
        manifest["pathfinder_initialization_s"] = initialized - assembled
        manifest["stage"] = "nuts"
        _save_manifest(manifest_path, manifest)
        idata = run_numpyro_model_nuts(
            model,
            init_params=init_params,
            num_warmup=sampler.num_warmup,
            num_samples_per_chain=sampler.num_samples_per_chain,
            num_chains=sampler.num_chains,
            chain_method=sampler.chain_method,
            seed=sampler.seed,
            acceptance_prob=sampler.target_accept,
            dense_mass=args.dense_mass,
            checkpoint_path=output / "nuts_checkpoint.pkl",
            checkpoint_every=sampler.checkpoint_every,
            progress_bar=not args.no_progress,
        )
        finished = perf_counter()  # ArviZ conversion in the runner synchronizes JAX.
        manifest["nuts_warmup_and_sampling_s"] = finished - initialized
        manifest["total_compute_s"] = finished - started
        manifest["diagnostics"] = summarize_nuts_diagnostics(idata)
        summary = az.summary(idata, round_to="none")
        summary["ess_bulk_per_total_s"] = summary.ess_bulk / (finished - started)
        summary["ess_tail_per_total_s"] = summary.ess_tail / (finished - started)
        summary.to_csv(output / "parameter_summary.csv")
        idata.to_netcdf(output / "samples.nc")
        manifest["status"] = "completed"
        manifest["stage"] = "completed"
    except KeyboardInterrupt:
        manifest["status"] = "interrupted"
        manifest["elapsed_before_interruption_s"] = perf_counter() - started
        raise
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        manifest["elapsed_before_failure_s"] = perf_counter() - started
        raise
    finally:
        _save_manifest(manifest_path, manifest)
    print(f"Completed {args.method} experiment: {manifest_path}")


if __name__ == "__main__":
    main()
