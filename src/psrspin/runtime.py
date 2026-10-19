"""Assemble and execute the canonical single-pulsar inference runtime.

Assembly accepts one repository-owned
:class:`~psrspin.observations.SpinPulsar`, connects pinned Discovery
measurement and linear-model components to one physical state-space model, and
creates the parameter registry. Execution builds the selected backend's model
from that registry, using the same priors and likelihood for NUTS and JAXNS.
Execution is kept separate:
:func:`run_configured_runtime` checks the pinned Discovery revision, dispatches
the sampler, and writes the small set of run artifacts.
"""

from __future__ import annotations

import json
import logging
import shutil
from collections.abc import Callable
from dataclasses import dataclass, replace
from importlib.metadata import distribution
from pathlib import Path
from typing import assert_never

import arviz as az
import numpy as np
from jaxns.model import Model as JaxnsModel

from psrspin.config import (
    FeatherConfig,
    JaxnsSamplerConfig,
    NUTSSamplerConfig,
    PartimInputConfig,
    RunConfig,
    load_run_config,
    resolved_config_toml,
)
from psrspin.hybrid import HybridModel
from psrspin.inference import (
    run_jaxns_model,
    run_numpyro_model_nuts,
    summarize_nuts_diagnostics,
)
from psrspin.io import atomic_destination
from psrspin.observations import (
    SECONDS_PER_DAY,
    SpinPulsar,
    build_timing_observation_model,
)
from psrspin.observations.design import build_discovery_linear_model
from psrspin.parameters import ParameterRegistry
from psrspin.statespace import OneComponentTimingModel, TwoComponentTimingModel

_DISCOVERY_REVISION = "e981c0c607f6d8563e8801f3ccf83cb14e557d12"
logger = logging.getLogger(__name__)


@dataclass(frozen=True, eq=False)
class RuntimeComponents:
    """Hold one fully assembled, parameter-ready inference problem.

    The pulsar and hybrid-model collaborators are established before sampling.
    Only sampled public values described by ``registry`` vary. Its NumPyro and
    native JAXNS builders supply fixed values and the same hybrid likelihood.
    Execution builds only the selected backend's model from ``registry`` and
    ``hybrid_model``.

    Schematic example
    -----------------
    Assembly returns the collaborators together, making their shared parameter
    contract directly inspectable:

    .. code-block:: python

        runtime = build_runtime(config)
        runtime.registry.parameter_names == runtime.hybrid_model.parameter_names
        # True
        runtime.spin_pulsar.n_rows
        # 128

    The row count is illustrative; construction itself does not sample or
    write run artifacts.
    """

    config: RunConfig
    spin_pulsar: SpinPulsar
    hybrid_model: HybridModel
    registry: ParameterRegistry


def load_spin_pulsar(config: RunConfig) -> SpinPulsar:
    """Load owned timing products from par/tim or prepared Feather input.

    Par/tim input exports through Enterprise using the selected PINT or Tempo2
    engine, then loads the resulting Feather file. Prepared input reads that
    file directly. Neither path returns live timing-engine objects to the
    sampler. Configurations without an input are reserved for callers that
    supply an in-memory pulsar directly to :func:`assemble_runtime`.

    Schematic example
    -----------------
    Given a validated configuration whose input files exist:

    .. code-block:: python

        spin_pulsar = load_spin_pulsar(config)
        (type(spin_pulsar).__name__, spin_pulsar.n_rows > 0)
        # ('SpinPulsar', True)

    The immediate result is the canonical pulsar. Measurement blocks and the
    physical likelihood are assembled later.
    """
    source = config.input
    if source is None:
        raise ValueError(
            "config.input is required to load a prepared pulsar; "
            "use assemble_runtime(config, spin_pulsar) for an in-memory pulsar"
        )
    match source:
        case PartimInputConfig():
            return SpinPulsar.from_partim(
                source.parfile,
                source.timfile,
                timing_engine=source.timing_engine,
                feather_path=source.feather_path,
                allow_reduced_precision=source.allow_reduced_precision,
            )
        case FeatherConfig():
            return SpinPulsar.from_feather(source.path)
        case _:
            assert_never(source)


def assemble_runtime(config: RunConfig, spin_pulsar: SpinPulsar) -> RuntimeComponents:
    """Assemble every likelihood collaborator on an existing prepared pulsar.

    Discovery supplies the measurement-noise parameterization and marginalized
    linear components.  The observation layer combines Discovery's grouping
    information into physical measurement blocks, and the configured one- or
    two-component model supplies the state dynamics on those block times.
    :class:`HybridModel` then owns their disjoint parameter partition.
    Measurement patterns expand only against its measurement-owned names and
    merge with the exact physical/linear declarations, rejecting overlap.
    :class:`ParameterRegistry` checks the resulting exact specifications.
    The selected backend's model is constructed later, during execution.

    Schematic example
    -----------------
    Reusing an already loaded or simulated pulsar avoids repeating preprocessing:

    .. code-block:: python

        runtime = assemble_runtime(config, spin_pulsar)
        runtime.spin_pulsar is spin_pulsar
        # True
        runtime.registry.parameter_names == runtime.hybrid_model.parameter_names
        # True

    The immediate output is an in-memory :class:`RuntimeComponents`; no sampler
    runs and no output directory is touched.
    """
    measurement_model = build_timing_observation_model(
        spin_pulsar.to_timing_observation_view(),
        spin_pulsar.to_discovery_measurement_view(
            selection_flag=config.measurement.selection_flag
        ),
        config=config.measurement,
    )
    linear_design_model = build_discovery_linear_model(
        spin_pulsar.to_discovery_det_timing_design_view(),
        spin_pulsar.to_discovery_fourier_view(),
        n_dm_fourier_modes=config.linear_components.n_dm_fourier_modes,
        n_chromatic_fourier_modes=config.linear_components.n_chromatic_fourier_modes,
        n_achromatic_robustness_fourier_modes=(
            config.linear_components.n_achromatic_robustness_fourier_modes
        ),
        timing=config.linear_components.timing,
    )

    physical_model: OneComponentTimingModel | TwoComponentTimingModel
    if config.physical.kind == "two_component":
        physical_model = TwoComponentTimingModel(
            measurement_model.state_time_s,
            marginalize_phase_spin_spindown=config.physical.marginalize_phase_spin_spindown,
            initial_delta_lag=config.physical.initial_delta_lag,
            state_coordinates=config.physical.state_coordinates,
        )
    elif config.physical.kind == "one_component":
        physical_model = OneComponentTimingModel(
            measurement_model.state_time_s,
            marginalize_phase_spin_spindown=config.physical.marginalize_phase_spin_spindown,
        )
    else:
        assert_never(config.physical)

    hybrid_model = HybridModel(physical_model, measurement_model, linear_design_model)
    specifications = config.parameters.copy()
    measurement_specs = config.measurement.parameter_specifications(
        hybrid_model.measurement_parameter_names
    )
    overlap = specifications.keys() & measurement_specs.keys()
    if overlap:
        raise ValueError(
            f"parameter specifications overlap between top-level and measurement configurations: {sorted(overlap)}"
        )
    specifications.update(measurement_specs)
    registry = ParameterRegistry.from_hybrid_model(hybrid_model, specifications)
    return RuntimeComponents(
        config=config,
        spin_pulsar=spin_pulsar,
        hybrid_model=hybrid_model,
        registry=registry,
    )


def _select_unskipped_rows(
    runtime: RuntimeComponents, *, ignore_first_days: float
) -> np.ndarray:
    times = runtime.spin_pulsar.state_time_s
    blocks = runtime.hybrid_model.measurement_model.row_indices_by_block
    cutoff_s = ignore_first_days * SECONDS_PER_DAY

    kept_blocks = [rows for rows in blocks if np.all(times[rows] >= cutoff_s)]
    return np.sort(np.concatenate(kept_blocks))


def _subset_spin_pulsar(source: SpinPulsar, rows: np.ndarray) -> SpinPulsar:
    from copy import copy

    pulsar = copy(source.pulsar)
    pulsar.residuals = source.pulsar.residuals[rows]
    pulsar.toaerrs = source.pulsar.toaerrs[rows]
    pulsar.freqs = source.pulsar.freqs[rows]
    pulsar.Mmat = source.pulsar.Mmat[rows, :]
    pulsar.flags = {k: v[rows] for k, v in source.pulsar.flags.items()}
    origin_s = source.state_time_s[rows[0]]
    pulsar.toas = source.pulsar.toas[rows] - origin_s
    return replace(
        source, pulsar=pulsar, state_time_s=source.state_time_s[rows] - origin_s
    )


def build_runtime(config: RunConfig) -> RuntimeComponents:
    """Load a prepared pulsar and apply its configured early-data cut once.

    ``config.input`` must declare par/tim or Feather input. The full dataset is
    loaded and assembled first. A positive ``ignore_first_days`` retains only complete
    measurement blocks whose physical row times all reach the cutoff, measured
    in elapsed days from the first observation. Both relative clocks are
    rebased by the first retained physical row time, and the configured
    initial-state prior starts afresh on the retained measurement epochs.

    The GP is rebuilt on the retained TOAs, so its Fourier frequencies and
    coefficient covariance use the retained observation span. Prepared timing
    products are sliced without a refit. A zero cutoff returns the full runtime.
    Call :func:`assemble_runtime` directly for an existing in-memory pulsar;
    that function assembles the supplied data without applying this cutoff.

    Schematic example
    -----------------
    .. code-block:: python

        runtime = build_runtime(config)
        type(runtime).__name__
        # 'RuntimeComponents'

    Par/tim input writes its configured Feather file during loading. Sampling
    and run-directory snapshots remain downstream operations.
    """
    full_runtime = assemble_runtime(config, load_spin_pulsar(config))
    if config.input is None or config.input.ignore_first_days == 0.0:
        return full_runtime

    _ignore_first_days = config.input.ignore_first_days
    _rows = _select_unskipped_rows(full_runtime, ignore_first_days=_ignore_first_days)
    _subset_pulsar = _subset_spin_pulsar(full_runtime.spin_pulsar, rows=_rows)
    return assemble_runtime(config, _subset_pulsar)


def _run_nuts(
    model: Callable[[], None],
    sampler: NUTSSamplerConfig,
    output: Path,
    *,
    progress_bar: bool,
) -> az.InferenceData:
    """Run NUTS with its specific validated sampler configuration.

    The registry-built NumPyro model is passed without explicit initial values,
    allowing NumPyro to initialize each chain independently.
    The NUTS checkpoint is written atomically inside the configured output directory.
    The immediate return value is :class:`arviz.InferenceData`;
    final artifacts are written by :func:`run_configured_runtime`.

    Schematic example
    -----------------
    .. code-block:: python

        idata = _run_nuts(model, sampler, output, progress_bar=False)
        tuple(idata.posterior.sizes[name] for name in ("chain", "draw"))
        # (sampler.num_chains, sampler.num_samples_per_chain)
    """
    return run_numpyro_model_nuts(
        model,
        num_warmup=sampler.num_warmup,
        num_samples_per_chain=sampler.num_samples_per_chain,
        num_chains=sampler.num_chains,
        chain_method=sampler.chain_method,
        seed=sampler.seed,
        acceptance_prob=sampler.target_accept,
        checkpoint_path=output / "nuts_checkpoint.pkl",
        checkpoint_every=sampler.checkpoint_every,
        progress_bar=progress_bar,
    )


def _run_jaxns(
    model: JaxnsModel,
    sampler: JaxnsSamplerConfig,
    output: Path,
    *,
    progress_bar: bool,
) -> az.InferenceData:
    """Run resumable local jaxns with paths owned by the run directory.

    Reuse existing weighted results from ``ns_results.pkl`` without rewriting
    them. Otherwise, native JAXNS starts or resumes from the ``nested_checkpoint``
    directory, then the weighted results are saved atomically. The output
    directory is assumed to belong to this model and sampling configuration.

    ``dlogz`` bounds the remaining-evidence fraction for a depth pass;
    ``logz_uncertainty`` sets the outer classic log-evidence uncertainty goal.
    Sampling has no finite sample ceiling. ``checkpoint_every_s`` is the
    minimum elapsed interval between periodic checkpoints at depth boundaries.
    ``posterior_samples`` sets the equal-weight resample count. The returned
    ``InferenceData`` carries those draws and native evidence diagnostics;
    ``progress_bar`` controls JAXNS verbosity.

    Schematic example
    -----------------
    .. code-block:: python

        idata = _run_jaxns(model, sampler, output, progress_bar=False)
        (idata.attrs["log_z_mean"], idata.attrs["termination_reason"])
        # (-123.4, 0)

    The numerical values are illustrative. A zero termination reason alone
    does not establish that the uncertainty goal was met. NetCDF, evidence,
    and diagnostics artifacts are written by :func:`run_configured_runtime`.
    """
    return run_jaxns_model(
        model,
        sampler.posterior_samples,
        root_alloc_degree_per_dim=sampler.root_alloc_degree_per_dim,
        allocation_target=sampler.allocation_target,
        dlogz=sampler.dlogz,
        logz_uncertainty=sampler.logz_uncertainty,
        seed=sampler.seed,
        output_dir=output,
        checkpoint_every_s=sampler.checkpoint_every_s,
        progress_bar=progress_bar,
    )


def run_configured_runtime(
    runtime: RuntimeComponents, *, progress_bar: bool = True
) -> az.InferenceData:
    """Run the selected backend in one trusted output directory.

    On the first observational run, the full prepared Feather file and an
    output-local Feather configuration are saved. Direct par/tim input also
    retains the top-level source files for provenance. The directory is thereafter
    treated as belonging to that run: NUTS refuses to overwrite ``samples.nc``, while
    JAXNS reuses existing weighted results or resumes its native checkpoint.
    JAXNS verifies checkpoint schema and integrity; the caller owns model and
    sampler compatibility when reusing a directory.
    Reuse also requires the saved and requested early-data cutoffs to agree.
    Final sampler artifacts are atomically published.

    A JAXNS run satisfies the configured goal when there is no hard-stop reason
    and the classic estimated log-evidence uncertainty is at or below
    ``logz_uncertainty``. This estimated precision does not certify scientific
    accuracy. Nonconverged output, diagnostics, and evidence are persisted
    before :class:`RuntimeError` is raised.

    Schematic example
    -----------------
    Given an assembled runtime with writable output:

    .. code-block:: python

        idata = run_configured_runtime(runtime, progress_bar=False)
        type(idata).__name__
        # 'InferenceData'
        sorted(path.name for path in runtime.config.output.directory.iterdir())
        # ['inputs', 'nuts_checkpoint.pkl', 'resolved_config.toml',
        #  'sampler_diagnostics.json', 'samples.nc']

    A fresh successful JAXNS run also has ``evidence.json``, ``ns_results.pkl``,
    and a ``nested_checkpoint`` directory. With active improper-flat components,
    execution logs a warning and still saves the computed evidence. Its absolute
    normalization is arbitrary; comparisons require cancellation of the same
    improper-prior measure and normalization conventions across models.
    """
    if not runtime.registry.sampled_names:
        raise ValueError("sampling requires at least one non-fixed parameter")
    if (
        runtime.config.sampler.backend == "jaxns"
        and runtime.hybrid_model.n_improper_flat_coeffs > 0
    ):
        logger.warning(
            "jaxns is running with improper-flat components %s. Absolute evidence is not uniquely defined: reported values depend on arbitrary improper-prior normalization. Evidence comparisons require the same improper-prior measure and normalization conventions to cancel; matching component names alone is insufficient.",
            runtime.hybrid_model.improper_flat_component_names,
        )
    output = runtime.config.output.directory
    output.mkdir(parents=True, exist_ok=True)

    direct_url_text = distribution("discovery").read_text("direct_url.json")
    direct_url = json.loads(direct_url_text) if direct_url_text is not None else {}
    discovery_revision = direct_url.get("vcs_info", {}).get("commit_id")
    if discovery_revision != _DISCOVERY_REVISION:
        raise RuntimeError(
            f"Discovery must be installed at {_DISCOVERY_REVISION}; "
            f"found {discovery_revision!r}"
        )

    measurement_model = runtime.hybrid_model.measurement_model
    logger.info(
        "Discovery revision=%s; pulsar=%s; TOAs=%d; measurement blocks=%d; "
        "linear components=%s; maximum block spans: state_time=%g s, "
        "unaveraged_ssb_time=%g s",
        discovery_revision,
        runtime.spin_pulsar.pulsar.name,
        runtime.spin_pulsar.n_rows,
        len(measurement_model.row_indices_by_block),
        runtime.hybrid_model.linear_design_model.component_counts,
        float(np.max(measurement_model.max_state_time_span_s)),
        float(np.max(measurement_model.max_unaveraged_ssb_span_s)),
    )

    samples_path = output / "samples.nc"
    if runtime.config.sampler.backend == "nuts" and samples_path.exists():
        raise FileExistsError("NUTS samples already exist for this run")

    resolved_config_path = output / "resolved_config.toml"
    source = runtime.config.input
    if resolved_config_path.exists():
        logger.info(
            "resolved config already exists at %s; reusing it for this run",
            resolved_config_path,
        )
        previous = load_run_config(resolved_config_path)
        previous_skipdays = (
            previous.input.ignore_first_days if previous.input is not None else 0.0
        )
        requested_skipdays = source.ignore_first_days if source is not None else 0.0
        if previous_skipdays != requested_skipdays:
            raise RuntimeError(
                f"resolved config has ignore_first_days={previous_skipdays}, different from requested ignore_first_days={requested_skipdays}"
            )
    else:
        artifact_output = runtime.config.output.model_copy(
            update={"directory": Path(".")}
        )
        artifact_config = runtime.config.model_copy(update={"output": artifact_output})

        if source is not None:
            input_directory = output / "inputs"
            input_directory.mkdir(parents=True, exist_ok=True)
            match source.kind:
                case "partim":
                    parfile = Path("inputs") / source.parfile.name
                    timfile = Path("inputs") / source.timfile.name
                    with atomic_destination(output / parfile) as tmp:
                        shutil.copyfile(source.parfile, tmp)
                    with atomic_destination(output / timfile) as tmp:
                        shutil.copyfile(source.timfile, tmp)
                    source_feather = source.feather_path
                case "feather":
                    source_feather = source.path
                case _:
                    assert_never(source.kind)

            featherfile = Path("inputs") / source_feather.name
            with atomic_destination(output / featherfile) as tmp:
                shutil.copyfile(source_feather, tmp)
            artifact_input = FeatherConfig(
                kind="feather",
                path=featherfile,
                ignore_first_days=source.ignore_first_days,
            )
            artifact_config = artifact_config.model_copy(
                update={"input": artifact_input}
            )

        logger.info("writing resolved config to %s", resolved_config_path)
        with atomic_destination(resolved_config_path) as temporary:
            temporary.write_text(
                resolved_config_toml(artifact_config), encoding="utf-8"
            )

    converged = True
    sampler = runtime.config.sampler
    if sampler.backend == "nuts":
        idata = _run_nuts(
            runtime.registry.make_numpyro_model(runtime.hybrid_model),
            sampler,
            output,
            progress_bar=progress_bar,
        )
        diagnostics = {
            "backend": "nuts",
            "chain_method": idata.attrs["chain_method"],
            "num_chains": idata.attrs["num_chains"],
            "local_device_count": idata.attrs["local_device_count"],
            **summarize_nuts_diagnostics(idata),
        }
        evidence = None
    elif sampler.backend == "jaxns":
        idata = _run_jaxns(
            runtime.registry.make_jaxns_model(runtime.hybrid_model),
            sampler,
            output,
            progress_bar=progress_bar,
        )
        converged = bool(idata.attrs["converged"])
        diagnostics = {
            "backend": "jaxns",
            "converged": converged,
            "termination_reason": idata.attrs["termination_reason"],
            "ess": idata.attrs["ess"],
            "total_num_samples": idata.attrs["total_num_samples"],
            "total_num_likelihood_evaluations": idata.attrs[
                "total_num_likelihood_evaluations"
            ],
        }
        evidence = {
            "converged": converged,
            "termination_reason": idata.attrs["termination_reason"],
            "log_z_mean": idata.attrs["log_z_mean"],
            "log_z_uncert": idata.attrs["log_z_uncert"],
            "information": idata.attrs["information"],
        }
    else:
        assert_never(sampler)

    with atomic_destination(samples_path) as temporary:
        idata.to_netcdf(str(temporary))
        logger.info("saved posterior samples to %s", samples_path)
    with atomic_destination(output / "sampler_diagnostics.json") as temporary:
        temporary.write_text(
            json.dumps(diagnostics, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    if evidence is not None:
        with atomic_destination(output / "evidence.json") as temporary:
            temporary.write_text(
                json.dumps(evidence, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
    if not converged:
        raise RuntimeError(
            "jaxns terminated without satisfying the requested log-evidence uncertainty target; see evidence.json and sampler_diagnostics.json for details"
        )
    return idata


__all__ = [
    "RuntimeComponents",
    "assemble_runtime",
    "build_runtime",
    "load_spin_pulsar",
    "run_configured_runtime",
]
