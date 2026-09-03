"""Assemble and execute the canonical single-pulsar inference runtime.

Assembly accepts one repository-owned
:class:`~psrspin.observations.PreparedTimingData`, connects pinned Discovery
measurement and linear-model components to one physical state-space model, and
creates the shared NumPyro model.  Execution is kept separate:
:func:`run_configured_runtime` checks the pinned Discovery revision, dispatches
the sampler, and writes the small set of run artifacts.
"""

from __future__ import annotations

import json
import logging
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from importlib.metadata import distribution
from pathlib import Path

import arviz as az
import numpy as np

from psrspin.config import RunConfig, resolved_config_toml
from psrspin.hybrid import HybridModel
from psrspin.inference import (
    run_numpyro_model_nested,
    run_numpyro_model_nuts,
    summarize_nuts_diagnostics,
)
from psrspin.io import atomic_destination
from psrspin.observations import (
    PreparedTimingData,
    build_timing_observation_model,
    load_pint_timing_dataset,
)
from psrspin.observations.design import (
    TimingPrior,
    build_discovery_linear_model,
)
from psrspin.parameters import ParameterRegistry
from psrspin.statespace import OneComponentTimingModel, TwoComponentTimingModel

_DISCOVERY_REVISION = "e981c0c607f6d8563e8801f3ccf83cb14e557d12"
_JAXNS_DLOGZ_TERMINATION_BIT = 4
logger = logging.getLogger(__name__)


@dataclass(frozen=True, eq=False)
class RuntimeComponents:
    """Hold one fully assembled, parameter-ready inference problem.

    The dataset and hybrid-model collaborators are established before sampling.
    Only sampled public values described by ``registry`` vary; fixed values are
    injected when ``numpyro_model`` evaluates ``hybrid_model.log_likelihood``.
    The same callable is passed unchanged to NUTS or local jaxns.

    Schematic example
    -----------------
    Assembly returns the collaborators together, making their shared parameter
    contract directly inspectable:

    .. code-block:: python

        runtime = build_runtime(config)
        runtime.registry.parameter_names == runtime.hybrid_model.parameter_names
        # True
        runtime.dataset.n_rows
        # 128

    The row count is illustrative; construction itself does not sample or
    write run artifacts.
    """

    config: RunConfig
    dataset: PreparedTimingData
    hybrid_model: HybridModel
    registry: ParameterRegistry
    numpyro_model: Callable[[], None]


def load_timing_dataset(config: RunConfig) -> PreparedTimingData:
    """Load owned timing products from the configured PINT input.

    The PINT input performs one timing evaluation and converts its products at
    the adapter boundary; no live PINT objects are returned to the sampler
    runtime.  Configurations without an input are reserved for callers that
    supply an in-memory dataset directly to :func:`assemble_runtime`.

    Schematic example
    -----------------
    Given a validated configuration whose input files exist:

    .. code-block:: python

        dataset = load_timing_dataset(config)
        (type(dataset).__name__, dataset.n_rows > 0)
        # ('PreparedTimingData', True)

    The immediate result is the canonical dataset. Measurement blocks and the
    physical likelihood are assembled later.
    """
    source = config.input
    if source is None:
        raise ValueError(
            "config.input is required to load a timing dataset; "
            "use assemble_runtime(config, dataset) for an in-memory dataset"
        )
    return load_pint_timing_dataset(
        source.parfile,
        source.timfile,
        ephem=source.ephem,
        include_bipm=source.include_bipm,
        bipm_version=source.bipm_version,
        planets=source.planets,
        backend_flag=source.backend_flag,
        allow_reduced_precision=source.allow_reduced_precision,
    )


def assemble_runtime(
    config: RunConfig, dataset: PreparedTimingData
) -> RuntimeComponents:
    """Assemble every likelihood collaborator on an existing timing dataset.

    Discovery supplies the measurement-noise parameterization and marginalized
    linear components.  The observation layer combines Discovery's grouping
    information into physical measurement blocks, and the configured one- or
    two-component model supplies the state dynamics on those block times.
    :class:`HybridModel` then owns their disjoint parameter partition,
    which :class:`ParameterRegistry` checks against the configured prior
    declarations before constructing the shared NumPyro model.

    Schematic example
    -----------------
    Reusing an already loaded or simulated dataset avoids repeating PINT:

    .. code-block:: python

        runtime = assemble_runtime(config, dataset)
        runtime.dataset is dataset
        # True
        runtime.registry.parameter_names == runtime.hybrid_model.parameter_names
        # True

    The immediate output is an in-memory :class:`RuntimeComponents`; no sampler
    runs and no output directory is touched.
    """
    measurement_model = build_timing_observation_model(
        dataset.to_timing_observation_view(), dataset.to_discovery_measurement_view()
    )
    timing_config = config.linear_components.timing_prior
    timing_prior = None
    if timing_config is not None:
        timing_prior = TimingPrior(
            labels=timing_config.labels,
            units=timing_config.units,
            covariance=np.asarray(timing_config.covariance, dtype=np.float64),
        )
    linear_design_model = build_discovery_linear_model(
        dataset.to_discovery_det_timing_design_view(),
        dataset.to_discovery_fourier_view(),
        n_dm_fourier_modes=config.linear_components.n_dm_fourier_modes,
        n_chromatic_fourier_modes=config.linear_components.n_chromatic_fourier_modes,
        n_achromatic_robustness_fourier_modes=(
            config.linear_components.n_achromatic_robustness_fourier_modes
        ),
        timing_prior=timing_prior,
    )

    if config.physical.kind == "two_component":
        physical_model = TwoComponentTimingModel(
            measurement_model.state_time_s,
            marginalize_phase_spin_spindown=config.physical.marginalize_phase_spin_spindown,
            marginalize_initial_delta_lag=config.physical.marginalize_initial_delta_lag,
        )
    else:
        physical_model = OneComponentTimingModel(
            measurement_model.state_time_s,
            marginalize_phase_spin_spindown=config.physical.marginalize_phase_spin_spindown,
        )

    hybrid_model = HybridModel(physical_model, measurement_model, linear_design_model)
    registry = ParameterRegistry.from_hybrid_model(
        hybrid_model, config.parameter_specifications()
    )
    numpyro_model = registry.make_numpyro_model(hybrid_model)
    return RuntimeComponents(
        config=config,
        dataset=dataset,
        hybrid_model=hybrid_model,
        registry=registry,
        numpyro_model=numpyro_model,
    )


def build_runtime(config: RunConfig) -> RuntimeComponents:
    """Load the configured dataset and assemble one inference runtime.

    This convenience function is exactly the composition of
    :func:`load_timing_dataset` and :func:`assemble_runtime`, so ``config.input``
    must declare a PINT input.  Call :func:`assemble_runtime` directly when the
    dataset already exists in memory.

    Schematic example
    -----------------
    .. code-block:: python

        runtime = build_runtime(config)
        type(runtime).__name__
        # 'RuntimeComponents'

    Sampling and artifact persistence remain downstream operations.
    """
    return assemble_runtime(config, load_timing_dataset(config))


def _run_nuts(runtime: RuntimeComponents, *, progress_bar: bool) -> az.InferenceData:
    """Run NUTS using only the validated sampler fields in ``runtime``.

    The registry-built NumPyro model is passed without explicit initial values,
    allowing NumPyro to initialize each chain independently.
    The NUTS checkpoint is written atomically inside the configured output directory.
    The immediate return value is :class:`arviz.InferenceData`;
    final artifacts are written by :func:`run_configured_runtime`.

    Schematic example
    -----------------
    .. code-block:: python

        idata = _run_nuts(runtime, progress_bar=False)
        tuple(idata.posterior.sizes[name] for name in ("chain", "draw"))
        # (runtime.config.sampler.num_chains,
        #  runtime.config.sampler.num_samples_per_chain)
    """
    sampler = runtime.config.sampler
    return run_numpyro_model_nuts(
        runtime.numpyro_model,
        num_warmup=sampler.num_warmup,
        num_samples_per_chain=sampler.num_samples_per_chain,
        num_chains=sampler.num_chains,
        chain_method=sampler.chain_method,
        seed=sampler.seed,
        acceptance_prob=sampler.target_accept,
        checkpoint_path=runtime.config.output.directory / "nuts_checkpoint.pkl",
        checkpoint_every=sampler.checkpoint_every,
        progress_bar=progress_bar,
    )


def _run_jaxns(
    runtime: RuntimeComponents,
    output: Path,
    *,
    progress_bar: bool,
) -> az.InferenceData:
    """Run resumable local jaxns with paths owned by the run directory.

    The configured nested-sampling budget and ``dlogz`` criterion are forwarded
    to the shared NumPyro model.  ``posterior_samples`` controls only the final
    equal-weight resample; jaxns may round its live-point count and static sample
    capacity upward.  ``checkpoint_every`` is a cadence in nested samples.  Raw
    weighted results and resumable checkpoint state use ``ns_results.json`` and
    ``nested_checkpoint.json`` respectively. jaxns checks its native sampler
    contract before resuming. ``progress_bar`` controls jaxns verbosity.

    Schematic example
    -----------------
    .. code-block:: python

        idata = _run_jaxns(runtime, output, progress_bar=False)
        (idata.attrs["log_z_mean"], idata.attrs["termination_reason"])
        # (-123.4, 4)

    The numerical values are illustrative.  Evidence and diagnostics artifacts
    are written downstream by :func:`run_configured_runtime`.
    """
    sampler = runtime.config.sampler
    return run_numpyro_model_nested(
        runtime.numpyro_model,
        num_samples=sampler.posterior_samples,
        seed=sampler.seed,
        constructor_kwargs={
            "num_live_points": sampler.num_live_points,
            "max_samples": sampler.max_samples,
            "verbose": progress_bar,
        },
        termination_kwargs={"dlogZ": sampler.dlogz},
        results_path=str(output / "ns_results.json"),
        checkpoint_path=str(output / "nested_checkpoint.json"),
        checkpoint_every=sampler.checkpoint_every,
    )


def run_configured_runtime(
    runtime: RuntimeComponents, *, progress_bar: bool = True
) -> az.InferenceData:
    """Run the selected backend in one trusted output directory.

    On the first run, the configured top-level PINT files and an output-local
    resolved configuration are saved. The directory is thereafter treated as
    belonging to that run: NUTS refuses to overwrite ``samples.nc``, while
    jaxns owns compatibility checks for its checkpoint and weighted results.
    Final sampler artifacts are atomically published.

    A jaxns termination reason satisfies the configured evidence criterion only
    when its ``dlogZ`` bit is set.  Nonconverged nested output, diagnostics, and
    evidence are deliberately persisted before :class:`RuntimeError` is raised,
    so the immediate exception still leaves diagnostics for the failed run.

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

    A successful jaxns run also has ``evidence.json``, ``ns_results.json``, and
    ``nested_checkpoint.json``.
    """
    if not runtime.registry.sampled_names:
        raise ValueError("sampling requires at least one non-fixed parameter")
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
        runtime.dataset.pulsar_name,
        runtime.dataset.n_rows,
        len(measurement_model.row_indices_by_block),
        runtime.hybrid_model.linear_design_model.component_counts,
        float(np.max(measurement_model.max_state_time_span_s)),
        float(np.max(measurement_model.max_unaveraged_ssb_span_s)),
    )

    samples_path = output / "samples.nc"
    if runtime.config.sampler.backend == "nuts" and samples_path.exists():
        raise FileExistsError("NUTS samples already exist for this run")

    resolved_config_path = output / "resolved_config.toml"
    if not resolved_config_path.exists():
        artifact_output = runtime.config.output.model_copy(
            update={"directory": Path(".")}
        )
        artifact_config = runtime.config.model_copy(update={"output": artifact_output})
        source = runtime.config.input
        if source is not None:
            input_directory = output / "inputs"
            input_directory.mkdir(parents=True, exist_ok=True)
            parfile = Path("inputs") / source.parfile.name
            timfile = Path("inputs") / source.timfile.name
            with atomic_destination(output / parfile) as temporary:
                shutil.copyfile(source.parfile, temporary)
            with atomic_destination(output / timfile) as temporary:
                shutil.copyfile(source.timfile, temporary)
            artifact_input = source.model_copy(
                update={"parfile": parfile, "timfile": timfile}
            )
            artifact_config = artifact_config.model_copy(
                update={"input": artifact_input}
            )
        with atomic_destination(resolved_config_path) as temporary:
            temporary.write_text(
                resolved_config_toml(artifact_config), encoding="utf-8"
            )

    converged = True
    if runtime.config.sampler.backend == "nuts":
        idata = _run_nuts(runtime, progress_bar=progress_bar)
        diagnostics = {
            "backend": "nuts",
            "chain_method": idata.attrs["chain_method"],
            "num_chains": idata.attrs["num_chains"],
            "local_device_count": idata.attrs["local_device_count"],
            **summarize_nuts_diagnostics(idata),
        }
        evidence = None
    else:
        idata = _run_jaxns(runtime, output, progress_bar=progress_bar)
        termination_reason = int(idata.attrs["termination_reason"])
        converged = bool(termination_reason & _JAXNS_DLOGZ_TERMINATION_BIT)
        diagnostics = {
            "backend": "jaxns",
            "converged": int(converged),
            "termination_reason": termination_reason,
            "ess": idata.attrs["ess"],
            "total_num_samples": idata.attrs["total_num_samples"],
            "total_num_likelihood_evaluations": idata.attrs[
                "total_num_likelihood_evaluations"
            ],
        }
        # TODO: Decide how to qualify jaxns evidence when physical coefficients
        # use improper-flat marginalization, whose normalization contains an
        # arbitrary prior-measure constant.
        evidence = {
            "converged": int(converged),
            "termination_reason": termination_reason,
            "log_z_mean": idata.attrs["log_z_mean"],
            "log_z_uncert": idata.attrs["log_z_uncert"],
            "information": idata.attrs["information"],
        }

    with atomic_destination(samples_path) as temporary:
        idata.to_netcdf(temporary)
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
            "jaxns terminated without satisfying the requested dlogZ "
            f"criterion (termination_reason={termination_reason})"
        )
    return idata


__all__ = [
    "RuntimeComponents",
    "assemble_runtime",
    "build_runtime",
    "load_timing_dataset",
    "run_configured_runtime",
]
