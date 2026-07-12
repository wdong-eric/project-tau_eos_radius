from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import arviz as az
import jax
import jax.numpy as jnp
import numpy as np

from timkf.constants import SECONDS_PER_DAY
from timkf.kalman.gp_likelihood import (
    LowRankGPInputs,
    build_achromatic_fourier_basis,
    dense_low_rank_gp_loglike,
    innovation_low_rank_gp_loglike,
    power_law_coefficient_factor,
)
from timkf.models import TwoComponentPhaseModel
from timkf.pipeline import (
    AnalysisRunner,
    build_two_component_phase_transform_fn,
)
from timkf.sampling import summarize_nuts_diagnostics
from timkf.simulation import sample_gaussian_psd


BackendName = Literal["dense", "innovation"]
SamplerName = Literal["nuts", "nested"]
PriorName = Literal["truth_centered", "production_wide"]
SYSTEMS = ("SYS_A", "SYS_B")


@dataclass(frozen=True)
class PhaseGPProblem:
    model: TwoComponentPhaseModel
    basis: jax.Array
    frequencies: jax.Array
    truth_sampled: dict[str, float]
    truth_physical: dict[str, float]
    metadata: dict
    arrays: dict[str, np.ndarray]


def _json_ready(values: dict) -> dict:
    out = {}
    for key, value in values.items():
        if isinstance(value, dict):
            out[key] = _json_ready(value)
        elif isinstance(value, (np.bool_, bool)):
            out[key] = bool(value)
        elif isinstance(value, (np.integer, int)):
            out[key] = int(value)
        elif isinstance(value, (np.floating, float)):
            out[key] = float(value)
        elif isinstance(value, (list, tuple)):
            out[key] = [str(item) if isinstance(item, np.str_) else item for item in value]
        else:
            out[key] = value
    return out


def _truth_sampled_parameters() -> dict[str, float]:
    return {
        "log10tau": 6.0,
        "lag": 1.0e-5,
        "ratio": 0.25,
        "log10Q_xitot": -28.0,
        "p_xic": 0.6,
        "z_delta_omgc_0": 0.5,
        "z_delta_omgc_dot": -0.5,
        "delta_phic_0": 2.0e-4,
        "delta_phis_0": -1.0e-4,
        "EFAC_SYS_A": 1.0,
        "log10EQUAD_SYS_A": -5.2,
        "log10jitter_SYS_A": -5.5,
        "EFAC_SYS_B": 1.1,
        "log10EQUAD_SYS_B": -5.0,
        "log10jitter_SYS_B": -5.3,
        "log10A_gp": -4.2,
        "gamma_gp": 4.0,
    }


def _make_epoch_layout(n_epochs: int, seed: int):
    rng = np.random.default_rng(seed)
    dts = rng.uniform(7.0, 21.0, size=n_epochs - 1) * SECONDS_PER_DAY
    times = np.concatenate(([0.0], np.cumsum(dts))).astype(np.float64)
    channel_counts = 1 + (np.arange(n_epochs, dtype=np.int32) % 4)
    variances = []
    system_tags = []
    for epoch, count in enumerate(channel_counts):
        sigma = 8.0e-5 * (1.0 + 0.08 * np.arange(count))
        variances.append(np.asarray(sigma**2, dtype=np.float64))
        system_tags.append(
            np.asarray(
                [SYSTEMS[(epoch + row) % len(SYSTEMS)] for row in range(count)],
                dtype=object,
            )
        )
    return times, channel_counts, variances, system_tags


def build_phase_gp_problem(
    *,
    n_epochs: int = 96,
    n_modes: int = 20,
    seed: int = 20260712,
) -> PhaseGPProblem:
    if n_epochs < 3:
        raise ValueError("Phase-GP experiment requires at least three epochs.")
    if n_modes <= 0:
        raise ValueError("Phase-GP experiment requires at least one Fourier mode.")

    rng = np.random.default_rng(seed)
    times, channel_counts, variances, system_tags = _make_epoch_layout(
        n_epochs, seed
    )
    placeholder = [np.zeros(count, dtype=np.float64) for count in channel_counts]
    transform = build_two_component_phase_transform_fn(
        system_tags_unique=SYSTEMS,
        tie_initial_spin_offsets=True,
    )
    truth_sampled = _truth_sampled_parameters()
    truth_physical_jax = transform(truth_sampled)
    truth_physical = {
        key: float(np.asarray(value)) for key, value in truth_physical_jax.items()
    }

    generator_model = TwoComponentPhaseModel(
        times=times,
        data=placeholder,
        meas_cov_diag=variances,
        omega_ref=100.0,
        system_tag_by_epoch=system_tags,
        numeric_impl="numpy",
        multi_channel=True,
        tie_initial_spin_offsets=True,
    )
    prepared = generator_model.prepare(truth_physical)
    F = np.asarray(prepared.F, dtype=np.float64)
    B = np.asarray(prepared.B, dtype=np.float64)
    Q = np.asarray(prepared.Q, dtype=np.float64)
    H = np.asarray(prepared.H, dtype=np.float64)
    R = np.asarray(prepared.R, dtype=np.float64)
    x_true = np.zeros((n_epochs, prepared.n_states), dtype=np.float64)
    x_true[0] = np.asarray(prepared.x0, dtype=np.float64)
    for epoch in range(1, n_epochs):
        x_true[epoch] = (
            F[epoch - 1] @ x_true[epoch - 1]
            + B[epoch - 1]
            + sample_gaussian_psd(rng, Q[epoch - 1])
        )

    span = float(times[-1] - times[0])
    frequencies = np.arange(1, n_modes + 1, dtype=np.float64) / span
    full_epoch_basis = np.asarray(
        build_achromatic_fourier_basis(
            times,
            frequencies,
            np.ones((n_epochs, 1), dtype=np.float64),
        )[:, 0, :]
    )
    truth_factor = np.asarray(
        power_law_coefficient_factor(
            frequencies,
            truth_physical["A_gp"],
            truth_physical["gamma_gp"],
        )
    )
    gp_coefficients = truth_factor @ rng.normal(size=truth_factor.shape[0])
    gp_by_epoch = full_epoch_basis @ gp_coefficients

    data = []
    physical_by_epoch = []
    measurement_by_epoch = []
    for epoch, count in enumerate(channel_counts):
        physical = H[epoch, :count] @ x_true[epoch]
        measurement = sample_gaussian_psd(rng, R[epoch, :count, :count])
        data.append(physical + gp_by_epoch[epoch] + measurement)
        physical_by_epoch.append(physical)
        measurement_by_epoch.append(measurement)

    model = TwoComponentPhaseModel(
        times=times,
        data=data,
        meas_cov_diag=variances,
        omega_ref=100.0,
        system_tag_by_epoch=system_tags,
        numeric_impl="jax",
        multi_channel=True,
        tie_initial_spin_offsets=True,
    )
    prepared_jax = model.prepare(truth_physical_jax)
    basis = build_achromatic_fourier_basis(
        times[1:],
        frequencies,
        prepared_jax.mask[1:],
    )

    physical_flat = np.concatenate(physical_by_epoch[1:])
    measurement_flat = np.concatenate(measurement_by_epoch[1:])
    repeated_gp = np.concatenate(
        [np.full(channel_counts[i], gp_by_epoch[i]) for i in range(1, n_epochs)]
    )
    rms = {
        "physical": float(np.sqrt(np.mean(physical_flat**2))),
        "gp": float(np.sqrt(np.mean(repeated_gp**2))),
        "measurement": float(np.sqrt(np.mean(measurement_flat**2))),
    }
    metadata = {
        "seed": seed,
        "n_epochs": n_epochs,
        "n_modes": n_modes,
        "span_days": span / SECONDS_PER_DAY,
        "channel_counts": channel_counts.tolist(),
        "system_tags": [[str(tag) for tag in tags] for tags in system_tags],
        "truth_sampled": truth_sampled,
        "truth_physical": truth_physical,
        "rms": rms,
    }
    arrays = {
        "times": times,
        "channel_counts": channel_counts,
        "x_true": x_true,
        "gp_coefficients": gp_coefficients,
        "gp_by_epoch": gp_by_epoch,
        "frequencies": frequencies,
        "y_padded": np.asarray(model.prepare(truth_physical_jax).y),
        "mask": np.asarray(prepared_jax.mask),
    }
    return PhaseGPProblem(
        model=model,
        basis=basis,
        frequencies=jnp.asarray(frequencies),
        truth_sampled=truth_sampled,
        truth_physical=truth_physical,
        metadata=metadata,
        arrays=arrays,
    )


def build_prior_dict(
    prior_name: PriorName,
    truth: dict[str, float],
) -> dict[str, tuple]:
    if prior_name == "truth_centered":
        dex = 0.75
        priors = {
            "log10tau": ("u", truth["log10tau"] - dex, truth["log10tau"] + dex),
            "lag": ("u", truth["lag"] - 5.0e-5, truth["lag"] + 5.0e-5),
            "ratio": (
                "logu",
                truth["ratio"] / 10.0**dex,
                truth["ratio"] * 10.0**dex,
            ),
            "log10Q_xitot": (
                "u",
                truth["log10Q_xitot"] - dex,
                truth["log10Q_xitot"] + dex,
            ),
            "p_xic": (
                "u",
                max(0.02, truth["p_xic"] - 0.25),
                min(0.98, truth["p_xic"] + 0.25),
            ),
            "z_delta_omgc_0": (
                "u",
                truth["z_delta_omgc_0"] - 3.0,
                truth["z_delta_omgc_0"] + 3.0,
            ),
            "z_delta_omgc_dot": (
                "u",
                truth["z_delta_omgc_dot"] - 3.0,
                truth["z_delta_omgc_dot"] + 3.0,
            ),
            "delta_phic_0": (
                "u",
                truth["delta_phic_0"] - 5.0e-4,
                truth["delta_phic_0"] + 5.0e-4,
            ),
            "delta_phis_0": (
                "u",
                truth["delta_phis_0"] - 5.0e-4,
                truth["delta_phis_0"] + 5.0e-4,
            ),
            "log10A_gp": (
                "u",
                truth["log10A_gp"] - dex,
                truth["log10A_gp"] + dex,
            ),
            "gamma_gp": (
                "u",
                max(0.0, truth["gamma_gp"] - 1.5),
                min(7.0, truth["gamma_gp"] + 1.5),
            ),
        }
        for system in SYSTEMS:
            priors[f"EFAC_{system}"] = (
                "u",
                max(0.1, truth[f"EFAC_{system}"] - 0.5),
                truth[f"EFAC_{system}"] + 0.5,
            )
            for prefix in ("log10EQUAD", "log10jitter"):
                value = truth[f"{prefix}_{system}"]
                priors[f"{prefix}_{system}"] = ("u", value - dex, value + dex)
        return priors

    if prior_name != "production_wide":
        raise ValueError(f"Unknown prior set: {prior_name}")
    priors = {
        "log10tau": ("u", 3.0, 7.0),
        "lag": ("u", -1.0e-2, 1.0e-2),
        "ratio": ("logu", 1.0e-3, 1.0e3),
        "log10Q_xitot": ("u", -30.0, -18.0),
        "p_xic": ("u", 1.0e-6, 0.999999),
        "z_delta_omgc_0": ("u", -10.0, 10.0),
        "z_delta_omgc_dot": ("u", -10.0, 10.0),
        "delta_phic_0": ("u", -1.0e-2, 1.0e-2),
        "delta_phis_0": ("u", -1.0e-2, 1.0e-2),
        "log10A_gp": ("u", -10.0, -1.0),
        "gamma_gp": ("u", 0.0, 7.0),
    }
    for system in SYSTEMS:
        priors[f"EFAC_{system}"] = ("u", 0.1, 4.0)
        priors[f"log10EQUAD_{system}"] = ("u", -10.0, -1.0)
        priors[f"log10jitter_{system}"] = ("u", -10.0, -1.0)
    return priors


def build_experiment_model(
    problem: PhaseGPProblem,
    *,
    backend: BackendName,
    prior_name: PriorName,
):
    if backend not in {"dense", "innovation"}:
        raise ValueError(f"Unknown likelihood backend: {backend}")
    prior_dict = build_prior_dict(prior_name, problem.truth_sampled)
    runner = AnalysisRunner()
    runner.setup_priors(prior_dict, derive_missing_spin_priors=False)
    transform = build_two_component_phase_transform_fn(
        system_tags_unique=SYSTEMS,
        tie_initial_spin_offsets=True,
    )
    likelihood = (
        dense_low_rank_gp_loglike
        if backend == "dense"
        else innovation_low_rank_gp_loglike
    )

    def loglike_fn(theta):
        gp = LowRankGPInputs(
            basis=problem.basis,
            coefficient_factor=power_law_coefficient_factor(
                problem.frequencies,
                theta["A_gp"],
                theta["gamma_gp"],
            ),
        )
        return likelihood(problem.model.prepare(theta), gp)

    model_fn = runner.build_numpyro_model(
        loglike_fn=loglike_fn,
        transform_fn=transform,
    )
    return runner, model_fn, transform, loglike_fn, prior_dict


def posterior_summary(idata: az.InferenceData, truth: dict[str, float]) -> dict:
    diagnostics = az.summary(
        idata,
        var_names=list(idata.posterior.data_vars),
        kind="diagnostics",
        round_to=None,
    )
    out = {}
    for name, values in idata.posterior.data_vars.items():
        samples = np.asarray(values).reshape(-1)
        entry = {
            "mean": float(np.mean(samples)),
            "sd": float(np.std(samples)),
            "q025": float(np.quantile(samples, 0.025)),
            "q975": float(np.quantile(samples, 0.975)),
        }
        if name in truth:
            entry["truth"] = float(truth[name])
            entry["truth_in_95pct"] = bool(
                entry["q025"] <= truth[name] <= entry["q975"]
            )
        if name in diagnostics.index:
            for diagnostic in ("ess_bulk", "ess_tail", "r_hat"):
                if diagnostic not in diagnostics.columns:
                    continue
                value = float(diagnostics.loc[name, diagnostic])
                entry[diagnostic] = value if np.isfinite(value) else None
        out[name] = entry
    return out


def cross_evaluate_posterior(
    problem: PhaseGPProblem,
    idata: az.InferenceData,
    *,
    prior_name: PriorName,
    max_draws: int = 200,
) -> dict[str, float | int]:
    prior_names = tuple(build_prior_dict(prior_name, problem.truth_sampled))
    transform = build_two_component_phase_transform_fn(
        system_tags_unique=SYSTEMS,
        tie_initial_spin_offsets=True,
    )
    flattened = {
        name: np.asarray(idata.posterior[name]).reshape(-1) for name in prior_names
    }
    n_available = min(values.size for values in flattened.values())
    n_draws = min(max_draws, n_available)
    indices = np.linspace(0, n_available - 1, n_draws, dtype=np.int32)

    def evaluate_one(*values):
        theta = transform(dict(zip(prior_names, values)))
        gp = LowRankGPInputs(
            basis=problem.basis,
            coefficient_factor=power_law_coefficient_factor(
                problem.frequencies,
                theta["A_gp"],
                theta["gamma_gp"],
            ),
        )
        prepared = problem.model.prepare(theta)
        return jnp.stack(
            [
                dense_low_rank_gp_loglike(prepared, gp),
                innovation_low_rank_gp_loglike(prepared, gp),
            ]
        )

    evaluate_jit = jax.jit(evaluate_one)
    differences = []
    scales = []
    for index in indices:
        values = [jnp.asarray(flattened[name][index]) for name in prior_names]
        pair = np.asarray(evaluate_jit(*values), dtype=np.float64)
        differences.append(abs(pair[0] - pair[1]))
        scales.append(max(1.0, abs(pair[0]), abs(pair[1])))
    max_difference = float(np.max(differences))
    max_relative = float(np.max(np.asarray(differences) / np.asarray(scales)))
    if max_relative > 1.0e-7:
        raise RuntimeError(
            "Dense and innovation posterior cross-evaluation disagreed: "
            f"max_relative={max_relative:.3e}."
        )
    return {
        "n_draws": n_draws,
        "max_abs_loglike_difference": max_difference,
        "max_relative_loglike_difference": max_relative,
    }


def compare_posteriors(dense: az.InferenceData, innovation: az.InferenceData) -> dict:
    names = sorted(set(dense.posterior.data_vars) & set(innovation.posterior.data_vars))
    standardized = {}
    for name in names:
        dense_values = np.asarray(dense.posterior[name]).reshape(-1)
        innovation_values = np.asarray(innovation.posterior[name]).reshape(-1)
        pooled_sd = np.sqrt(
            0.5 * (np.var(dense_values) + np.var(innovation_values))
        )
        mean_difference = abs(np.mean(dense_values) - np.mean(innovation_values))
        standardized[name] = float(mean_difference / pooled_sd) if pooled_sd > 0 else 0.0
    return {
        "standardized_mean_differences": standardized,
        "max_standardized_mean_difference": max(standardized.values(), default=0.0),
    }


def save_problem(problem: PhaseGPProblem, output_directory: Path) -> None:
    output_directory.mkdir(parents=True, exist_ok=True)
    (output_directory / "injection.json").write_text(
        json.dumps(_json_ready(problem.metadata), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    np.savez(output_directory / "injection_arrays.npz", **problem.arrays)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Compare dense and innovation state-space GP likelihoods."
    )
    parser.add_argument("--output-directory", default="./benchmark/phase_gp_study")
    parser.add_argument("--seed", type=int, default=20260712)
    parser.add_argument("--n-epochs", type=int, default=96)
    parser.add_argument("--n-modes", type=int, default=20)
    parser.add_argument(
        "--backends", nargs="+", choices=("dense", "innovation"), default=("dense", "innovation")
    )
    parser.add_argument(
        "--samplers", nargs="+", choices=("nuts", "nested"), default=("nuts", "nested")
    )
    parser.add_argument(
        "--prior-sets",
        nargs="+",
        choices=("truth_centered", "production_wide"),
        default=("truth_centered", "production_wide"),
    )
    parser.add_argument("--num-warmup", type=int, default=1000)
    parser.add_argument("--num-samples", type=int, default=2000)
    parser.add_argument("--num-chains", type=int, default=2)
    parser.add_argument("--num-live-points", type=int, default=500)
    parser.add_argument("--nested-dlogz", type=float, default=0.01)
    parser.add_argument("--nested-max-samples", type=int, default=1_000_000)
    parser.add_argument("--cross-eval-draws", type=int, default=200)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    output_directory = Path(args.output_directory)
    problem = build_phase_gp_problem(
        n_epochs=args.n_epochs,
        n_modes=args.n_modes,
        seed=args.seed,
    )
    save_problem(problem, output_directory)

    runs = {}
    idatas = {}
    for prior_name in args.prior_sets:
        for sampler in args.samplers:
            for backend in args.backends:
                run_id = f"{prior_name}-{sampler}-{backend}"
                run_directory = output_directory / run_id
                run_directory.mkdir(parents=True, exist_ok=True)
                runner, model_fn, _, _, prior_dict = build_experiment_model(
                    problem,
                    backend=backend,
                    prior_name=prior_name,
                )
                init_values = {
                    name: problem.truth_sampled[name] for name in prior_dict
                }
                start = time.perf_counter()
                if sampler == "nuts":
                    idata = runner.run_nuts(
                        model_fn=model_fn,
                        init_values=init_values,
                        num_warmup=args.num_warmup,
                        num_samples=args.num_samples,
                        num_chains=args.num_chains,
                        chain_method="parallel",
                        seed=args.seed,
                        acceptance_prob=0.9,
                        progress_bar=True,
                    )
                    sampler_summary = summarize_nuts_diagnostics(idata)
                else:
                    idata = runner.run_nested(
                        model_fn=model_fn,
                        num_samples=None,
                        posterior_resample_count="ess",
                        seed=args.seed,
                        constructor_kwargs={
                            "num_live_points": max(
                                args.num_live_points, 25 * len(prior_dict)
                            ),
                            "max_samples": args.nested_max_samples,
                        },
                        termination_kwargs={"dlogZ": args.nested_dlogz},
                        results_path=str(run_directory / "ns_results.json"),
                    )
                    sampler_summary = {
                        key: idata.attrs.get(key)
                        for key in (
                            "log_z_mean",
                            "log_z_uncert",
                            "ess",
                            "total_num_samples",
                            "total_num_likelihood_evaluations",
                        )
                    }
                wall_seconds = time.perf_counter() - start
                idata.to_netcdf(run_directory / "samples.nc")
                posterior = posterior_summary(idata, problem.truth_sampled)
                ess_bulk = [
                    values["ess_bulk"]
                    for values in posterior.values()
                    if values.get("ess_bulk") is not None
                ]
                if ess_bulk:
                    sampler_summary["ess_bulk_median"] = float(np.median(ess_bulk))
                    sampler_summary["ess_bulk_per_second"] = float(
                        np.median(ess_bulk) / wall_seconds
                    )
                summary = {
                    "run_id": run_id,
                    "backend": backend,
                    "sampler": sampler,
                    "prior_set": prior_name,
                    "wall_seconds": wall_seconds,
                    "sampler_summary": sampler_summary,
                    "posterior": posterior,
                    "cross_evaluation": cross_evaluate_posterior(
                        problem,
                        idata,
                        prior_name=prior_name,
                        max_draws=args.cross_eval_draws,
                    ),
                }
                (run_directory / "summary.json").write_text(
                    json.dumps(_json_ready(summary), indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
                runs[run_id] = summary
                idatas[(prior_name, sampler, backend)] = idata

    comparisons = {}
    for prior_name in args.prior_sets:
        for sampler in args.samplers:
            key_dense = (prior_name, sampler, "dense")
            key_innovation = (prior_name, sampler, "innovation")
            if key_dense not in idatas or key_innovation not in idatas:
                continue
            comparison = compare_posteriors(
                idatas[key_dense], idatas[key_innovation]
            )
            if sampler == "nested":
                dense_attrs = idatas[key_dense].attrs
                innovation_attrs = idatas[key_innovation].attrs
                difference = abs(
                    float(dense_attrs["log_z_mean"])
                    - float(innovation_attrs["log_z_mean"])
                )
                combined_uncertainty = np.hypot(
                    float(dense_attrs["log_z_uncert"]),
                    float(innovation_attrs["log_z_uncert"]),
                )
                comparison["log_z_difference"] = difference
                comparison["log_z_combined_uncertainty"] = combined_uncertainty
                comparison["log_z_within_2sigma"] = bool(
                    difference <= 2.0 * combined_uncertainty
                )
            comparisons[f"{prior_name}-{sampler}"] = comparison

    study_summary = {
        "problem": problem.metadata,
        "runs": runs,
        "backend_comparisons": comparisons,
    }
    (output_directory / "study_summary.json").write_text(
        json.dumps(_json_ready(study_summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(_json_ready(study_summary), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
