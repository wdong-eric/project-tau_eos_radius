"""Run a predeclared residual-space physical-recovery study."""

from __future__ import annotations

import argparse
import hashlib
import json
import tomllib
from copy import copy
from dataclasses import replace
from pathlib import Path
from typing import assert_never

import matplotlib

matplotlib.use("Agg")

import arviz as az
import jax
import numpy as np
from pydantic import TypeAdapter
from scipy.stats import spearmanr

from psrspin.config import (
    FeatherConfig,
    InputConfig,
    PartimInputConfig,
    load_run_config,
)
from psrspin.inference import summarize_nuts_diagnostics
from psrspin.inference.plots import PHYSICAL_LATEX_LABELS, make_cornerplot
from psrspin.io import atomic_destination
from psrspin.observations import SpinPulsar
from psrspin.parameters import FixedParameterSpec
from psrspin.reference import (
    dense_hybrid_loglike,
    make_two_component_fqb_van_loan,
)
from psrspin.runtime import (
    RuntimeComponents,
    assemble_runtime,
    load_spin_pulsar,
    run_configured_runtime,
)
from psrspin.statespace import TwoComponentTimingModel

_MAX_STUDY_SEED = 2**63 - 2
_INJECTION_ARTIFACT_SCHEMA_VERSION = 2


def _resolved(path: str | Path, base: Path) -> Path:
    candidate = Path(path).expanduser()
    return (candidate if candidate.is_absolute() else base / candidate).resolve()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _normalize_truth(raw_truth: dict, *, owner: str) -> dict[str, float]:
    truth = {}
    for name, value in raw_truth.items():
        if type(value) not in (int, float) or not np.isfinite(value):
            raise ValueError(f"{owner} truth {name!r} must be a finite numeric value")
        truth[name] = float(value)
    return truth


def _run_directory(
    output: Path,
    case_name: str,
    simulation_seed: int,
    sampler_seed: int,
) -> Path:
    return output / case_name / f"simulation-{simulation_seed}_sampler-{sampler_seed}"


def _synthetic_pulsar(specification: dict) -> SpinPulsar:
    from discovery.pulsar import Pulsar

    has_row_times = "normalized_times" in specification
    has_epoch_times = "normalized_epoch_times" in specification
    if has_row_times == has_epoch_times:
        raise ValueError(
            "synthetic dataset must declare exactly one of normalized_times "
            "or normalized_epoch_times"
        )

    if has_epoch_times:
        normalized_epoch_times = np.asarray(
            specification["normalized_epoch_times"], dtype=np.float64
        )
        epoch_uncertainty_scales = np.asarray(
            specification["epoch_uncertainty_scales"], dtype=np.float64
        )
        channel_frequencies_mhz = np.asarray(
            specification["channel_frequencies_mhz"], dtype=np.float64
        )
        channel_nominal_uncertainties_s = np.asarray(
            specification["channel_nominal_uncertainties_s"], dtype=np.float64
        )
        for name, values in (
            ("normalized_epoch_times", normalized_epoch_times),
            ("epoch_uncertainty_scales", epoch_uncertainty_scales),
            ("channel_frequencies_mhz", channel_frequencies_mhz),
            (
                "channel_nominal_uncertainties_s",
                channel_nominal_uncertainties_s,
            ),
        ):
            if values.ndim != 1 or values.size == 0:
                raise ValueError(f"{name} must be a nonempty 1-dimensional array")
        if epoch_uncertainty_scales.size != normalized_epoch_times.size:
            raise ValueError(
                "epoch_uncertainty_scales must have one value per "
                "normalized_epoch_times entry"
            )
        if channel_nominal_uncertainties_s.size != channel_frequencies_mhz.size:
            raise ValueError(
                "channel_nominal_uncertainties_s must have one value per "
                "channel_frequencies_mhz entry"
            )
        if not np.all(np.isfinite(normalized_epoch_times)) or np.any(
            np.diff(normalized_epoch_times) <= 0.0
        ):
            raise ValueError(
                "normalized_epoch_times must be finite and strictly increasing"
            )
        if not np.all(np.isfinite(epoch_uncertainty_scales)) or np.any(
            epoch_uncertainty_scales <= 0.0
        ):
            raise ValueError("epoch_uncertainty_scales must be finite and positive")

        n_epochs = normalized_epoch_times.size
        n_channels = channel_frequencies_mhz.size
        normalized_times = np.repeat(normalized_epoch_times, n_channels)
        nominal_uncertainty_s = np.repeat(
            epoch_uncertainty_scales, n_channels
        ) * np.tile(channel_nominal_uncertainties_s, n_epochs)
        frequency_mhz = np.tile(channel_frequencies_mhz, n_epochs)
    else:
        normalized_times = np.asarray(
            specification["normalized_times"], dtype=np.float64
        )
        nominal_uncertainty_s = np.full(
            normalized_times.size, float(specification["nominal_uncertainty_s"])
        )
        frequency_mhz = np.full(
            normalized_times.size, float(specification["frequency_mhz"])
        )

    times_s = float(specification["time_scale_s"]) * normalized_times
    n_rows = times_s.size
    pulsar = Pulsar()
    pulsar.name = specification["pulsar_name"]
    pulsar.residuals = np.zeros(n_rows)
    pulsar.toas = times_s
    pulsar.toaerrs = nominal_uncertainty_s
    pulsar.freqs = frequency_mhz
    pulsar.pos = np.asarray(specification["sky_position_icrs"], dtype=np.float64)
    pulsar.Mmat = np.empty((n_rows, 0))
    pulsar.fitpars = ()
    pulsar.flags = {"be": np.full(n_rows, specification["backend"])}
    spin_pulsar = SpinPulsar(
        pulsar=pulsar,
        state_time_s=times_s,
        omega_ref_rad_s=float(specification["reference_omega_rad_s"]),
        timing_design_units=(),
    )
    return spin_pulsar


def load_study(path: str | Path, *, output_directory=None) -> dict:
    source = Path(path).expanduser().resolve()
    with source.open("rb") as stream:
        study = tomllib.load(stream)
    schema_version = study.get("schema_version")
    if type(schema_version) is not int or schema_version not in (1, 2):
        raise ValueError("study schema_version must be the integer 1 or 2")
    if not study.get("cases"):
        raise ValueError("study must contain at least one case")
    hdi_probability = study.get("hdi_probability")
    if (
        type(hdi_probability) not in (int, float)
        or not np.isfinite(hdi_probability)
        or not 0.0 < hdi_probability < 1.0
    ):
        raise ValueError("study hdi_probability must be numeric and between 0 and 1")

    base = source.parent
    output = _resolved(
        output_directory if output_directory is not None else study["output_directory"],
        base,
    )
    cases = []
    names = set()
    run_identities = set()
    for raw_case in study["cases"]:
        case = dict(raw_case)
        name = case["name"]
        if (
            type(name) is not str
            or not name
            or name != name.strip()
            or name in {".", ".."}
            or "/" in name
            or "\\" in name
        ):
            raise ValueError("study case name must be a nonblank, path-safe component")
        if name in names:
            raise ValueError(f"duplicate study case {name!r}")
        names.add(name)
        realizations = case.get("realizations")
        if type(realizations) is not list or not realizations:
            raise ValueError(f"study case {name!r} must contain realizations")
        for realization in realizations:
            if type(realization) is not dict:
                raise ValueError(f"study case {name!r} realizations must be tables")
            for seed_name in ("simulation_seed", "sampler_seed"):
                seed = realization.get(seed_name)
                if type(seed) is not int or seed < 0 or seed > _MAX_STUDY_SEED:
                    raise ValueError(
                        f"study case {name!r} {seed_name} must be an integer "
                        f"between 0 and {_MAX_STUDY_SEED}"
                    )
            identity = (
                name,
                realization["simulation_seed"],
                realization["sampler_seed"],
            )
            if identity in run_identities:
                raise ValueError(f"duplicate study realization {identity!r}")
            run_identities.add(identity)
        case["fit_config"] = _resolved(case["fit_config"], base)
        if schema_version == 2 and "truth" in case:
            raise ValueError(
                "study schema_version 2 requires one study-level injection truth"
            )
        cases.append(case)
    resolved = {
        "schema_version": schema_version,
        "source": source,
        "output_directory": output,
        "hdi_probability": float(hdi_probability),
        "dataset": dict(study["dataset"]),
        "cases": cases,
    }
    dataset = resolved["dataset"]
    if dataset.get("kind", "synthetic") != "synthetic":
        source_config = TypeAdapter(InputConfig).validate_python(dataset)
        if source_config.ignore_first_days != 0.0:
            raise ValueError(
                "recovery studies use the full observing geometry; "
                "dataset.ignore_first_days must be 0"
            )
        match source_config:
            case PartimInputConfig():
                source_config = source_config.model_copy(
                    update={
                        "parfile": _resolved(source_config.parfile, base),
                        "timfile": _resolved(source_config.timfile, base),
                        "feather_path": _resolved(source_config.feather_path, base),
                    }
                )
            case FeatherConfig():
                source_config = source_config.model_copy(
                    update={"path": _resolved(source_config.path, base)}
                )
            case _:
                assert_never(source_config)
        resolved["dataset"] = source_config
    dense_validation_blocks = study.get("dense_validation_blocks")
    if dense_validation_blocks is not None:
        if type(dense_validation_blocks) is not int or dense_validation_blocks < 2:
            raise ValueError("dense_validation_blocks must be an integer >= 2")
        resolved["dense_validation_blocks"] = dense_validation_blocks
    if schema_version == 2:
        if "injection" not in study:
            raise ValueError(
                "study schema_version 2 requires a study-level injection table"
            )
        injection = dict(study["injection"])
        if "config" not in injection or "truth" not in injection:
            raise ValueError("injection must declare both config and truth")
        injection["config"] = _resolved(injection["config"], base)
        injection["truth"] = _normalize_truth(injection["truth"], owner="injection")
        injection["flat_coefficients"] = _normalize_truth(
            injection.get("flat_coefficients", {}), owner="injection flat coefficients"
        )
        resolved["injection"] = injection
    return resolved


def _load_study_pulsar(dataset: dict | InputConfig) -> SpinPulsar:
    match dataset:
        case dict():
            return _synthetic_pulsar(dataset)
        case PartimInputConfig() | FeatherConfig():
            spin_pulsar = load_spin_pulsar(dataset)
        case _:
            assert_never(dataset)
    # The source supplies geometry and derivatives only. Real residuals are not
    # part of the injection, and the declared injection gauge needs no centering.
    pulsar = copy(spin_pulsar.pulsar)
    pulsar.residuals = np.zeros(spin_pulsar.n_rows)
    return replace(spin_pulsar, pulsar=pulsar)


def _validate_truth(runtime, truth: dict, *, owner: str) -> None:
    expected = set(runtime.hybrid_model.parameter_names)
    provided = set(truth)
    if provided != expected:
        raise ValueError(
            f"{owner} truth must match the hybrid model exactly: "
            f"missing={sorted(expected - provided)}, "
            f"unknown={sorted(provided - expected)}"
        )
    for entry in runtime.registry.entries:
        specification = entry.specification
        value = truth[entry.name]
        if specification.kind == "fixed":
            if value == specification.value:
                continue
            raise ValueError(
                f"{owner} truth for fixed parameter "
                f"{entry.name!r} must equal {specification.value}"
            )
        low = specification.low
        if low < value < specification.high:
            continue
        raise ValueError(
            f"{owner} injected truth for sampled parameter "
            f"{entry.name!r} must lie strictly inside "
            f"({low}, {specification.high})"
        )

    if runtime.config.physical.kind == "two_component":
        physical_model = runtime.hybrid_model.physical_model
        if not physical_model.torque_covariance_is_valid(truth):
            raise ValueError(
                f"{owner} injected truth must give a finite, "
                "positive-semidefinite torque covariance"
            )


def _prepare_fit_case(case: dict, spin_pulsar: SpinPulsar, truth: dict):
    fit_config = load_run_config(case["fit_config"])
    if fit_config.input is not None:
        raise ValueError(
            "in-memory physical-recovery fit configs must not declare [input]"
        )
    if fit_config.sampler.backend != "nuts":
        raise ValueError("physical-recovery studies currently require NUTS")
    if fit_config.physical.kind != "two_component":
        raise ValueError(
            "physical-recovery studies require the two_component physical model"
        )
    fit_runtime = assemble_runtime(fit_config, spin_pulsar)
    _validate_truth(fit_runtime, truth, owner=f"case {case['name']!r}")
    available_correlations = set(fit_runtime.registry.sampled_names).union(
        _derived_parameters(
            fit_runtime.hybrid_model.physical_model,
            truth,
            float(spin_pulsar.state_time_s[-1]),
        )
    )
    for pair in case["correlation_pairs"]:
        if (
            type(pair) is not list
            or len(pair) != 2
            or any(type(name) is not str for name in pair)
        ):
            raise ValueError(
                f"case {case['name']!r} correlation pairs must contain two names"
            )
        unknown = set(pair) - available_correlations
        if unknown:
            raise ValueError(
                f"case {case['name']!r} correlation pair {pair!r} contains "
                f"unknown names {sorted(unknown)}"
            )
    return fit_config, fit_runtime


def _fixed_truth_runtime(runtime: RuntimeComponents, truth: dict):
    specifications = {
        name: FixedParameterSpec(value=value) for name, value in truth.items()
    }
    measurement_names = set(runtime.hybrid_model.measurement_parameter_names)
    truth_config = runtime.config.model_copy(
        update={
            "parameters": {
                name: spec
                for name, spec in specifications.items()
                if name not in measurement_names
            },
            "measurement": runtime.config.measurement.model_copy(
                update={
                    "parameters": {
                        name: spec
                        for name, spec in specifications.items()
                        if name in measurement_names
                    }
                }
            ),
        }
    )
    truth_runtime = assemble_runtime(truth_config, runtime.spin_pulsar)
    return truth_runtime


def _prepare_case(case: dict, spin_pulsar: SpinPulsar):
    truth = _normalize_truth(case["truth"], owner=f"case {case['name']!r}")
    fit_config, fit_runtime = _prepare_fit_case(case, spin_pulsar, truth)
    truth_runtime = _fixed_truth_runtime(fit_runtime, truth)
    return fit_config, fit_runtime, truth_runtime, truth


def _dense_validation_runtime(runtime: RuntimeComponents, n_blocks: int | None):
    """Keep complete, evenly spaced blocks for an explicitly reduced oracle.

    The first and last blocks are retained, preserving the propagation origin
    and Fourier baseline. All row products, including native timing columns,
    use the same selection. Full-data simulation and inference are unaffected.
    """
    blocks = runtime.hybrid_model.measurement_model.row_indices_by_block
    if n_blocks is None or n_blocks >= len(blocks):
        return runtime, np.arange(runtime.spin_pulsar.n_rows)
    selected = np.linspace(0, len(blocks) - 1, n_blocks, dtype=int)
    rows = np.sort(np.concatenate([blocks[index] for index in selected]))
    source = runtime.spin_pulsar
    pulsar = copy(source.pulsar)
    for name in ("residuals", "toas", "toaerrs", "freqs", "Mmat"):
        setattr(pulsar, name, getattr(source.pulsar, name)[rows])
    pulsar.flags = {name: values[rows] for name, values in source.pulsar.flags.items()}
    subset = replace(source, pulsar=pulsar, state_time_s=source.state_time_s[rows])
    return assemble_runtime(runtime.config, subset), rows


def _injection_preflight(
    runtime, truth: dict, simulation, *, dense_validation_blocks=None
) -> dict:
    component_arrays = {
        "physical": np.asarray(simulation.physical_residual_s, dtype=np.float64),
        "linear": np.asarray(simulation.linear_component_residual_s, dtype=np.float64),
        "measurement": np.asarray(simulation.measurement_noise_s, dtype=np.float64),
        "total": np.asarray(simulation.residual_s, dtype=np.float64),
    }
    simulation_arrays = (
        *component_arrays.values(),
        np.asarray(simulation.simulated_physical_states, dtype=np.float64),
        np.asarray(simulation.latent_coefficients, dtype=np.float64),
    )
    if not all(np.isfinite(values).all() for values in simulation_arrays):
        raise ValueError(
            "all simulated states, coefficients, and residuals must be finite"
        )
    reconstructed = (
        component_arrays["physical"]
        + component_arrays["linear"]
        + component_arrays["measurement"]
    )
    np.testing.assert_array_equal(component_arrays["total"], reconstructed)

    full_loglike = float(runtime.hybrid_model.log_likelihood(truth))
    if not np.isfinite(full_loglike):
        raise ValueError("full-data injection likelihood must be finite")
    validation_runtime, validation_rows = _dense_validation_runtime(
        runtime, dense_validation_blocks
    )
    validation_model = validation_runtime.hybrid_model
    kf_inputs, design_matrix = validation_model.prepare(truth)
    linear_design_parameters = {
        name: truth[name] for name in validation_model.linear_design_parameter_names
    }
    coefficient_covariance = (
        validation_model.linear_design_model.evaluate_coefficient_covariance(
            linear_design_parameters
        )
    )
    production_loglike = (
        full_loglike
        if validation_runtime is runtime
        else float(validation_model.log_likelihood(truth))
    )
    flat_design = np.concatenate(
        [
            validation_model.measurement_model.map_state_responses_to_design(
                validation_model.physical_model.flat_state_responses
            ),
            validation_model.measurement_model.pad_row_responses(
                validation_model.linear_design_model.improper_flat_design_matrix
            ),
        ],
        axis=-1,
    )
    dense_loglike = float(
        dense_hybrid_loglike(
            kf_inputs,
            design_matrix,
            coefficient_covariance,
            flat_design_matrix=flat_design,
        )
    )
    np.testing.assert_allclose(
        production_loglike,
        dense_loglike,
        rtol=1.0e-8,
        atol=1.0e-8,
    )

    dynamics_agreement = None
    if runtime.config.physical.kind == "two_component":
        coordinates = runtime.config.physical.state_coordinates
        if coordinates == "phic_omgc_omgs":
            reference_lag = truth["lag"]
        elif coordinates == "phic_omgc_xsdlag":
            # The departure dynamics are independent of equilibrium lag. Set
            # L=0 in the oracle so a=x_s*(omgs-omgc) is a linear state transform.
            reference_lag = 0.0
        else:
            assert_never(coordinates)
        physical_model = validation_model.physical_model
        C_xi = physical_model.eval_torque_cov(
            *(truth[name] for name in physical_model.torque_noise_param_names)
        )
        reference_F, reference_Q, reference_B = make_two_component_fqb_van_loan(
            np.diff(
                np.asarray(
                    validation_model.measurement_model.state_time_s,
                    dtype=np.float64,
                )
            ),
            tau=truth["tau"],
            lag=reference_lag,
            omgc_dot=(
                0.0
                if runtime.config.physical.marginalize_phase_spin_spindown
                else truth["delta_omgc_dot"]
            ),
            ratio=truth["ratio"],
            C_xi=C_xi,
        )
        if coordinates == "phic_omgc_xsdlag":
            x_s = truth["ratio"] / (1.0 + truth["ratio"])
            T = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -x_s, x_s]])
            reference_F = T @ reference_F @ np.linalg.inv(T)
            reference_Q = T @ reference_Q @ T.T
            reference_B = reference_B @ T.T
        production_dynamics = (
            np.asarray(kf_inputs.F, dtype=np.float64),
            np.asarray(kf_inputs.Q, dtype=np.float64),
            np.asarray(kf_inputs.B, dtype=np.float64),
        )
        reference_dynamics = (reference_F, reference_Q, reference_B)
        tolerances = (
            (2.0e-11, 2.0e-13),
            (1.0e-8, 1.0e-39),
            (1.0e-10, 2.0e-15),
        )
        dynamics_agreement = {}
        for name, production, reference, (rtol, atol) in zip(
            ("F", "Q", "B"),
            production_dynamics,
            reference_dynamics,
            tolerances,
            strict=True,
        ):
            np.testing.assert_allclose(production, reference, rtol=rtol, atol=atol)
            dynamics_agreement[name] = {
                "max_abs_difference": float(
                    np.max(np.abs(production - reference), initial=0.0)
                ),
                "rtol": rtol,
                "atol": atol,
            }

    component_scales = {
        name: {
            "rms_s": float(np.sqrt(np.mean(values**2))),
            "standard_deviation_s": float(np.std(values)),
            "peak_to_peak_s": float(np.ptp(values)),
        }
        for name, values in component_arrays.items()
    }
    physical_design = None
    if runtime.config.physical.kind == "two_component":
        x_s = truth["ratio"] / (1.0 + truth["ratio"])
        physical_design = {
            "baseline_over_tau": float(
                runtime.spin_pulsar.state_time_s[-1] / truth["tau"]
            ),
            "initial_delta_lag": runtime.config.physical.initial_delta_lag,
            "state_coordinates": runtime.config.physical.state_coordinates,
        }
        if "delta_lag_0" in truth:
            physical_design["A_lag_rad_s"] = float(x_s * truth["delta_lag_0"])
            physical_design["lag_exponential_phase_scale_s"] = float(
                truth["tau"]
                * x_s
                * abs(truth["delta_lag_0"])
                / runtime.spin_pulsar.omega_ref_rad_s
            )
        else:
            physical_design["initial_state_covariance"] = np.asarray(
                kf_inputs.P0
            ).tolist()
    return {
        "component_scales": component_scales,
        "physical_design": physical_design,
        "decomposition_max_abs_error_s": float(
            np.max(np.abs(component_arrays["total"] - reconstructed), initial=0.0)
        ),
        "truth_log_likelihood": {
            "production": production_loglike,
            "dense_reference": dense_loglike,
            "difference": production_loglike - dense_loglike,
            "n_rows": validation_runtime.spin_pulsar.n_rows,
            "row_indices": validation_rows.tolist(),
        },
        "full_data_log_likelihood": full_loglike,
        "two_component_van_loan_agreement": dynamics_agreement,
    }


def _save_injection_artifacts(
    run_directory: Path,
    runtime,
    truth: dict,
    simulation,
    *,
    simulation_seed: int,
    reuse_identical: bool = False,
    flat_coefficients=None,
    dense_validation_blocks=None,
) -> dict:
    run_directory.mkdir(parents=True, exist_ok=True)
    flat_coefficients = {} if flat_coefficients is None else flat_coefficients
    preflight = _injection_preflight(
        runtime, truth, simulation, dense_validation_blocks=dense_validation_blocks
    )
    components_name = "injection_components.npz"
    component_arrays = {
        "residual_s": np.asarray(simulation.residual_s),
        "simulated_physical_states": np.asarray(simulation.simulated_physical_states),
        "physical_residual_s": np.asarray(simulation.physical_residual_s),
        "linear_component_residual_s": np.asarray(
            simulation.linear_component_residual_s
        ),
        "measurement_noise_s": np.asarray(simulation.measurement_noise_s),
        "latent_coefficients": np.asarray(simulation.latent_coefficients),
        "pulsar_name": np.asarray(runtime.spin_pulsar.pulsar.name, dtype=np.str_),
        "ssb_toa_s": np.asarray(runtime.spin_pulsar.pulsar.toas),
        "state_time_s": np.asarray(runtime.spin_pulsar.state_time_s),
        "nominal_uncertainty_s": np.asarray(runtime.spin_pulsar.pulsar.toaerrs),
        "frequency_mhz": np.asarray(runtime.spin_pulsar.pulsar.freqs),
        "backend_flags": np.asarray(
            runtime.spin_pulsar.pulsar.flags[runtime.config.measurement.selection_flag],
            dtype=np.str_,
        ),
        "omega_ref_rad_s": np.asarray(runtime.spin_pulsar.omega_ref_rad_s),
        "sky_position_icrs": np.asarray(runtime.spin_pulsar.pulsar.pos),
        "timing_design_matrix": np.asarray(runtime.spin_pulsar.pulsar.Mmat),
        "timing_design_labels": np.asarray(
            runtime.spin_pulsar.pulsar.fitpars, dtype=np.str_
        ),
        "timing_design_units": np.asarray(
            runtime.spin_pulsar.timing_design_units, dtype=np.str_
        ),
    }
    summary = {
        "schema_version": _INJECTION_ARTIFACT_SCHEMA_VERSION,
        "simulation_seed": simulation_seed,
        "truth": truth,
        "components": components_name,
        "preflight": preflight,
        "flat_coefficients": flat_coefficients,
    }
    if flat_coefficients:
        flat_names = runtime.hybrid_model.improper_flat_component_names
        component_arrays["flat_coefficient_names"] = np.asarray(
            flat_names, dtype=np.str_
        )
        component_arrays["flat_coefficients"] = np.asarray(
            [flat_coefficients[name] for name in flat_names], dtype=np.float64
        )
    summary_name = "injection_summary.json"
    components_path = run_directory / components_name
    summary_path = run_directory / summary_name
    published_preflight = preflight
    if reuse_identical and (components_path.exists() or summary_path.exists()):
        matching_components = False
        matching_summary = False
        if components_path.exists() and summary_path.exists():
            with np.load(components_path, allow_pickle=False) as existing:
                matching_components = set(existing.files) == set(component_arrays)
                matching_components = matching_components and all(
                    np.array_equal(existing[name], values)
                    for name, values in component_arrays.items()
                )
            existing_summary = json.loads(summary_path.read_text(encoding="utf-8"))
            matching_summary = (
                existing_summary.get("schema_version") == summary["schema_version"]
                and existing_summary.get("simulation_seed") == simulation_seed
                and existing_summary.get("truth") == truth
                and existing_summary.get("flat_coefficients", {}) == flat_coefficients
                and existing_summary.get("components") == components_name
                and isinstance(existing_summary.get("preflight"), dict)
            )
            if matching_summary:
                published_preflight = existing_summary["preflight"]
        if not matching_components or not matching_summary:
            raise FileExistsError(
                "existing injection artifacts do not match the declared "
                f"injection at {run_directory}; choose a fresh output directory"
            )
    else:
        with atomic_destination(components_path) as temporary:
            np.savez_compressed(temporary, **component_arrays)
        with atomic_destination(summary_path) as temporary:
            temporary.write_text(
                json.dumps(summary, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
    return {
        "injection_summary": summary_name,
        "injection_components": components_name,
        "injection_preflight": published_preflight,
    }


def _simulate_shared_injections(
    output: Path,
    prepared_cases,
    injection_config,
    injection_truth_runtime,
    truth: dict,
    spin_pulsar: SpinPulsar,
    *,
    flat_coefficients=None,
    dense_validation_blocks=None,
):
    simulation_seeds = dict.fromkeys(
        realization["simulation_seed"]
        for prepared in prepared_cases
        for realization in prepared["case"]["realizations"]
    )
    cache = {}
    records = []
    for simulation_seed in simulation_seeds:
        simulation = injection_truth_runtime.hybrid_model.simulate_hybrid_residuals(
            truth,
            seed=simulation_seed,
            flat_coefficients=flat_coefficients,
        )
        injected_pulsar = copy(spin_pulsar.pulsar)
        injected_pulsar.residuals = simulation.residual_s
        injected_spin_pulsar = replace(spin_pulsar, pulsar=injected_pulsar)
        injection_runtime = assemble_runtime(injection_config, injected_spin_pulsar)
        injection_directory = output / "injections" / f"simulation-{simulation_seed}"
        saved = _save_injection_artifacts(
            injection_directory,
            injection_runtime,
            truth,
            simulation,
            simulation_seed=simulation_seed,
            reuse_identical=True,
            flat_coefficients=flat_coefficients,
            dense_validation_blocks=dense_validation_blocks,
        )
        record = {
            "simulation_seed": simulation_seed,
            "injection_directory": str(injection_directory),
            "injection_summary": str(injection_directory / saved["injection_summary"]),
            "injection_components": str(
                injection_directory / saved["injection_components"]
            ),
            "injection_preflight": saved["injection_preflight"],
        }
        records.append(record)
        cache[simulation_seed] = (
            injected_spin_pulsar,
            {
                name: value
                for name, value in record.items()
                if name != "injection_preflight"
            },
        )
    return cache, records


def _merge_study_summary(previous: dict, current: dict) -> dict:
    merged = dict(current)
    injections = {
        int(record["simulation_seed"]): record
        for record in previous.get("injections", [])
    }
    injections.update(
        {
            int(record["simulation_seed"]): record
            for record in current.get("injections", [])
        }
    )
    merged["injections"] = [injections[seed] for seed in sorted(injections)]

    def run_key(record):
        return (
            record["case"],
            int(record["simulation_seed"]),
            int(record["sampler_seed"]),
        )

    runs = {run_key(record): record for record in previous.get("runs", [])}
    for record in current["runs"]:
        key = run_key(record)
        previous_record = runs.get(key)
        if (
            record.get("status") == "simulated"
            and previous_record is not None
            and previous_record.get("status") != "simulated"
        ):
            continue
        runs[key] = record
    case_order = {case["name"]: index for index, case in enumerate(current["cases"])}
    merged["runs"] = sorted(
        runs.values(),
        key=lambda record: (
            case_order[record["case"]],
            int(record["simulation_seed"]),
            int(record["sampler_seed"]),
        ),
    )
    merged["simulation_only"] = all(
        record.get("status") == "simulated" for record in merged["runs"]
    )
    return merged


def _draws_with_derived(
    idata, physical_model: TwoComponentTimingModel, truth: dict, baseline_s: float
) -> dict[str, np.ndarray]:
    draws = {
        name: np.asarray(values, dtype=np.float64).reshape(-1)
        for name, values in idata.posterior.data_vars.items()
    }
    n_draws = next(iter(draws.values())).size

    values = {
        name: draws[name] if name in draws else np.full(n_draws, value)
        for name, value in truth.items()
    }
    draws.update(_derived_parameters(physical_model, values, baseline_s))
    return draws


def _derived_parameters(
    physical_model: TwoComponentTimingModel, truth: dict, baseline_s: float
) -> dict:
    """Evaluate phase-response diagnostics from the configured torque covariance.

    With s = xi_c + xi_s and b = ratio * xi_c - xi_s, the phase impulse is
    s*t + b*tau*(1-exp(-t/tau)). Thus kappa1 = Cov(s,b)/Var(s) and
    kappa2 = Var(b)/Var(s), including correlated torques. Omit these normalized
    quantities when total-torque variance is zero, including pure exchange
    noise. ``truth`` holds either scalar values or aligned posterior vectors.
    """

    def covariance(parameters):
        return physical_model.eval_torque_cov(
            *(parameters[name] for name in physical_model.torque_noise_param_names)
        )

    ratio = truth["ratio"]
    if np.ndim(ratio):
        axes = {name: 0 if np.ndim(value) else None for name, value in truth.items()}
        C_xi = np.asarray(jax.vmap(covariance, in_axes=(axes,))(truth))
    else:
        C_xi = np.asarray(covariance(truth))
    crust, cross, superfluid = C_xi[..., 0, 0], C_xi[..., 0, 1], C_xi[..., 1, 1]
    total = crust + 2.0 * cross + superfluid
    derived = {}

    if np.all(total > 0.0):
        derived.update(
            kappa1=(ratio * crust + (ratio - 1.0) * cross - superfluid) / total,
            kappa2=(ratio**2 * crust - 2.0 * ratio * cross + superfluid) / total,
        )
    if "delta_lag_0" in truth:
        derived["A_lag"] = ratio / (1.0 + ratio) * truth["delta_lag_0"]
    if "delta_omgc_dot" in truth:
        derived["A_dot"] = 0.5 * truth["delta_omgc_dot"] * baseline_s**2
    return derived


def summarize_recovery(
    idata,
    runtime,
    truth: dict,
    *,
    hdi_probability: float,
    correlation_pairs,
) -> dict:
    """Summarize recovery; width contraction uses the declared base-prior interval.

    Covariance conditioning can change the marginal prior within that interval.
    """
    baseline_s = float(runtime.spin_pulsar.state_time_s[-1])
    physical_model = runtime.hybrid_model.physical_model
    draws = _draws_with_derived(idata, physical_model, truth, baseline_s)
    derived_truth = _derived_parameters(physical_model, truth, baseline_s)
    truth_values = {**truth, **derived_truth}
    specifications = {
        entry.name: entry.specification for entry in runtime.registry.entries
    }
    summary_names = (
        *runtime.registry.sampled_names,
        *derived_truth,
    )
    summaries = {}
    for name in summary_names:
        values = draws[name]
        low, high = np.asarray(
            az.hdi(values, hdi_prob=hdi_probability), dtype=np.float64
        )
        contraction = None
        specification = specifications.get(name)
        if specification is not None and specification.kind == "uniform":
            contraction = float((high - low) / (specification.high - specification.low))
        elif specification is not None and specification.kind == "log_uniform":
            contraction = float(
                np.log(high / low) / np.log(specification.high / specification.low)
            )
        summaries[name] = {
            "truth": float(truth_values[name]),
            "median": float(np.median(values)),
            "hdi_low": float(low),
            "hdi_high": float(high),
            "truth_in_hdi": bool(low <= truth_values[name] <= high),
            "prior_width_contraction": contraction,
        }

    correlations = {}
    for first, second in correlation_pairs:
        if first not in draws or second not in draws:
            raise ValueError(f"unknown requested correlation pair {(first, second)!r}")
        first_values = draws[first]
        second_values = draws[second]
        if np.std(first_values) == 0.0 or np.std(second_values) == 0.0:
            pearson = spearman = None
        else:
            pearson = float(np.corrcoef(first_values, second_values)[0, 1])
            spearman = float(spearmanr(first_values, second_values).statistic)
        correlations[f"{first}__{second}"] = {
            "pearson": pearson,
            "spearman": spearman,
        }

    finite_log_probability = bool(
        np.isfinite(np.asarray(idata.sample_stats["lp"], dtype=np.float64)).all()
    )
    return {
        "truth_and_recovery": summaries,
        "correlations": correlations,
        "finite_log_probability": finite_log_probability,
        "nuts_diagnostics": summarize_nuts_diagnostics(idata),
        "baseline_s": baseline_s,
    }


def save_recovery_cornerplot(idata, runtime, truth: dict, path: str | Path) -> None:
    sampled_names = list(runtime.registry.sampled_names)
    plot_idata = az.InferenceData(
        posterior=idata.posterior[sampled_names],
        sample_stats=idata.sample_stats,
    )
    log_scales = {
        entry.name: "log"
        for entry in runtime.registry.entries
        if entry.specification.kind == "log_uniform"
    }
    make_cornerplot(
        idata=plot_idata,
        out_path=str(path),
        prior_axis_scales=log_scales,
        latex_labels=PHYSICAL_LATEX_LABELS,
        truths={name: truth[name] for name in sampled_names},
        truth_color="C3",
        divergences=True,
        title_fmt=".3g",
        plot_datapoints=False,
        fill_contours=True,
        smooth=1.0,
        smooth1d=1.0,
        max_n_ticks=4,
        use_math_text=True,
    )


def run_study(
    manifest: str | Path,
    *,
    output_directory=None,
    selected_cases=(),
    progress_bar=True,
    dry_run=False,
    simulate_only=False,
    allow_reduced_precision=False,
) -> dict:
    if dry_run and simulate_only:
        raise ValueError("dry_run and simulate_only are mutually exclusive")
    study = load_study(manifest, output_directory=output_directory)
    dataset: dict | InputConfig = study["dataset"]
    if allow_reduced_precision:
        if isinstance(dataset, PartimInputConfig) and dataset.timing_engine == "pint":
            dataset = dataset.model_copy(update={"allow_reduced_precision": True})
        else:
            raise ValueError(
                "allow_reduced_precision applies only to partim datasets "
                "with timing_engine='pint'"
            )
    spin_pulsar = _load_study_pulsar(dataset)
    selected = set(selected_cases)
    case_names = {case["name"] for case in study["cases"]}
    unknown = selected - case_names
    if unknown:
        raise ValueError(f"unknown selected study cases: {sorted(unknown)}")
    cases = [
        case for case in study["cases"] if not selected or case["name"] in selected
    ]

    resolved = {
        "schema_version": study["schema_version"],
        "source": str(study["source"]),
        "output_directory": str(study["output_directory"]),
        "hdi_probability": study["hdi_probability"],
        "dataset": (
            dataset if isinstance(dataset, dict) else dataset.model_dump(mode="json")
        ),
        "n_rows": spin_pulsar.n_rows,
        "baseline_s": float(spin_pulsar.state_time_s[-1]),
        "cases": [],
    }
    match dataset:
        case dict():
            input_paths = {}
        case PartimInputConfig():
            input_paths = {"parfile": dataset.parfile, "timfile": dataset.timfile}
        case FeatherConfig():
            input_paths = {"path": dataset.path}
        case _:
            assert_never(dataset)
    if input_paths:
        resolved["input_sha256"] = {
            name: _sha256_file(path) for name, path in input_paths.items()
        }
        resolved["timing_design_labels"] = list(spin_pulsar.pulsar.fitpars)
        resolved["timing_design_units"] = list(spin_pulsar.timing_design_units)
    if "dense_validation_blocks" in study:
        resolved["dense_validation_blocks"] = study["dense_validation_blocks"]
    injection_config = None
    injection_truth_runtime = None
    shared_truth = None
    if study["schema_version"] == 2:
        injection_config = load_run_config(study["injection"]["config"])
        if injection_config.input is not None:
            raise ValueError(
                "in-memory physical-recovery injection configs must not declare [input]"
            )
        injection_runtime = assemble_runtime(injection_config, spin_pulsar)
        flat_names = set(injection_runtime.hybrid_model.improper_flat_component_names)
        supplied_flat = set(study["injection"]["flat_coefficients"])
        if supplied_flat != flat_names:
            raise ValueError(
                "injection flat_coefficients must match marginalized names exactly: "
                f"missing={sorted(flat_names - supplied_flat)}, "
                f"unknown={sorted(supplied_flat - flat_names)}"
            )
        shared_truth = study["injection"]["truth"]
        _validate_truth(injection_runtime, shared_truth, owner="injection")
        injection_truth_runtime = _fixed_truth_runtime(injection_runtime, shared_truth)
        resolved["injection"] = {
            "config": str(study["injection"]["config"]),
            "config_sha256": _sha256_file(study["injection"]["config"]),
            "truth": shared_truth,
            "flat_coefficients": study["injection"]["flat_coefficients"],
        }

    prepared_cases = []
    selected_case_names = {case["name"] for case in cases}
    cases_to_resolve = study["cases"] if study["schema_version"] == 2 else cases
    for case in cases_to_resolve:
        if study["schema_version"] == 1:
            fit_config, fit_runtime, truth_runtime, truth = _prepare_case(
                case, spin_pulsar
            )
        else:
            truth = shared_truth
            fit_config, fit_runtime = _prepare_fit_case(case, spin_pulsar, truth)
            if (
                fit_config.measurement.model_dump(exclude={"parameters"})
                != injection_config.measurement.model_dump(exclude={"parameters"})
                or fit_config.physical != injection_config.physical
                or fit_config.linear_components != injection_config.linear_components
            ):
                raise ValueError(
                    "study schema_version 2 fit configs must match the shared "
                    "injection model structure"
                )
            truth_runtime = None
        resolved_case = {
            "name": case["name"],
            "fit_config": str(case["fit_config"]),
            "fit_config_sha256": _sha256_file(case["fit_config"]),
            "sampled_names": list(fit_runtime.registry.sampled_names),
            "realizations": case["realizations"],
            "correlation_pairs": case["correlation_pairs"],
        }
        if study["schema_version"] == 1:
            resolved_case["truth"] = truth
        resolved["cases"].append(resolved_case)
        if case["name"] in selected_case_names:
            prepared_cases.append(
                {
                    "case": case,
                    "fit_config": fit_config,
                    "truth_runtime": truth_runtime,
                    "truth": truth,
                }
            )
    if dry_run:
        return resolved

    output = study["output_directory"]
    existing_samples = []
    for prepared in prepared_cases:
        case = prepared["case"]
        for realization in case["realizations"]:
            run_directory = _run_directory(
                output,
                case["name"],
                realization["simulation_seed"],
                realization["sampler_seed"],
            )
            if (run_directory / "samples.nc").exists():
                existing_samples.append(str(run_directory / "samples.nc"))
    if existing_samples:
        raise FileExistsError(
            "selected recovery runs already contain NUTS samples; choose a fresh "
            f"output directory: {existing_samples}"
        )

    resolved_path = output / "resolved_study.json"
    reuse_resolved = False
    if study["schema_version"] == 2 and resolved_path.exists():
        existing_resolved = json.loads(resolved_path.read_text(encoding="utf-8"))
        if existing_resolved != resolved:
            raise FileExistsError(
                "existing resolved_study.json does not match the declared study; "
                "choose a fresh output directory"
            )
        reuse_resolved = True

    simulation_cache = {}
    injection_records = []
    if study["schema_version"] == 2:
        simulation_cache, injection_records = _simulate_shared_injections(
            output,
            prepared_cases,
            injection_config,
            injection_truth_runtime,
            shared_truth,
            spin_pulsar,
            flat_coefficients=study["injection"]["flat_coefficients"],
            dense_validation_blocks=study.get("dense_validation_blocks"),
        )

    output.mkdir(parents=True, exist_ok=True)
    if not reuse_resolved:
        with atomic_destination(resolved_path) as temporary:
            temporary.write_text(
                json.dumps(resolved, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
    aggregate = {**resolved, "simulation_only": bool(simulate_only), "runs": []}
    if study["schema_version"] == 2:
        aggregate["injections"] = injection_records
    for prepared in prepared_cases:
        case = prepared["case"]
        fit_config = prepared["fit_config"]
        truth_runtime = prepared["truth_runtime"]
        truth = prepared["truth"]
        for realization in case["realizations"]:
            simulation_seed = realization["simulation_seed"]
            sampler_seed = realization["sampler_seed"]
            run_directory = _run_directory(
                output, case["name"], simulation_seed, sampler_seed
            )
            if study["schema_version"] == 2:
                injected_spin_pulsar, injection_artifacts = simulation_cache[
                    simulation_seed
                ]
            else:
                simulation = truth_runtime.hybrid_model.simulate_hybrid_residuals(
                    truth, seed=simulation_seed
                )
                injected_pulsar = copy(spin_pulsar.pulsar)
                injected_pulsar.residuals = simulation.residual_s
                injected_spin_pulsar = replace(spin_pulsar, pulsar=injected_pulsar)
            run_config = fit_config.model_copy(
                update={
                    "sampler": fit_config.sampler.model_copy(
                        update={"seed": sampler_seed}
                    ),
                    "output": fit_config.output.model_copy(
                        update={"directory": run_directory}
                    ),
                }
            )
            runtime = assemble_runtime(run_config, injected_spin_pulsar)
            if study["schema_version"] == 1:
                injection_artifacts = _save_injection_artifacts(
                    run_directory,
                    runtime,
                    truth,
                    simulation,
                    simulation_seed=simulation_seed,
                    dense_validation_blocks=study.get("dense_validation_blocks"),
                )
            run_identity = {
                "case": case["name"],
                "run_directory": str(run_directory),
                "simulation_seed": simulation_seed,
                "sampler_seed": sampler_seed,
                **injection_artifacts,
            }
            if simulate_only:
                aggregate["runs"].append({**run_identity, "status": "simulated"})
                continue

            idata = run_configured_runtime(runtime, progress_bar=progress_bar)
            cornerplot = "corner.png"
            save_recovery_cornerplot(idata, runtime, truth, run_directory / cornerplot)
            summary = {
                **run_identity,
                "cornerplot": cornerplot,
                **summarize_recovery(
                    idata,
                    runtime,
                    truth,
                    hdi_probability=study["hdi_probability"],
                    correlation_pairs=case["correlation_pairs"],
                ),
            }
            (run_directory / "recovery_summary.json").write_text(
                json.dumps(summary, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            aggregate["runs"].append(summary)
    summary_path = output / "study_summary.json"
    previous_summary = None
    if study["schema_version"] == 2 and summary_path.exists():
        previous_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        aggregate = _merge_study_summary(previous_summary, aggregate)
    if aggregate != previous_summary:
        with atomic_destination(summary_path) as temporary:
            temporary.write_text(
                json.dumps(aggregate, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
    return aggregate


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a predeclared residual-space physical-recovery study."
    )
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output-directory", type=Path)
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--no-progress", action="store_true")
    execution = parser.add_mutually_exclusive_group()
    execution.add_argument(
        "--dry-run",
        action="store_true",
        help="Prepare and validate without sampling; partim inputs still export Feather.",
    )
    execution.add_argument("--simulate-only", action="store_true")
    parser.add_argument(
        "--allow-reduced-precision",
        action="store_true",
        help="Explicitly allow diagnostic PINT preprocessing without extended precision.",
    )
    args = parser.parse_args()
    result = run_study(
        args.manifest,
        output_directory=args.output_directory,
        selected_cases=args.case,
        progress_bar=not args.no_progress,
        dry_run=args.dry_run,
        simulate_only=args.simulate_only,
        allow_reduced_precision=args.allow_reduced_precision,
    )
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
