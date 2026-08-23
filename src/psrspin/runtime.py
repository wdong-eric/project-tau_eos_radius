"""Assemble and execute the canonical single-pulsar inference runtime.

Assembly accepts one validated, repository-owned
:class:`~psrspin.timing_dataset.TimingDataset`, connects pinned Discovery
measurement and linear-model components to one physical state-space model, and
creates the shared NumPyro model.  Execution is kept separate:
:func:`run_configured_runtime` owns run identity, output locking, sampler
dispatch, and reproducible artifacts.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from importlib.metadata import distribution, version
from pathlib import Path

import arviz as az
import numpy as np

from psrspin.adapters.discovery_linear_model import (
    DiscoveryLinearModel,
    TimingPrior,
    build_discovery_linear_model,
)
from psrspin.adapters.discovery_measurement import (
    DiscoveryMeasurementAdapter,
    build_discovery_measurement_adapter,
)
from psrspin.adapters.pint import load_pint_timing_dataset
from psrspin.config import RunConfig, resolved_config_toml
from psrspin.likelihood import HybridLikelihood
from psrspin.observations import (
    TimingMeasurementBlockLayout,
    build_timing_measurement_block_layout,
)
from psrspin.parameters import ParameterRegistry
from psrspin.sampling import (
    run_numpyro_model_nested,
    run_numpyro_model_nuts,
    summarize_nuts_diagnostics,
)
from psrspin.statespace import OneComponentTimingModel, TwoComponentTimingModel
from psrspin.timing_dataset import TimingDataset

_DISCOVERY_REVISION = "e981c0c607f6d8563e8801f3ccf83cb14e557d12"
_RUN_LOCK_NAME = ".psrspin-run.lock"
_JAXNS_DLOGZ_TERMINATION_BIT = 4


@dataclass(frozen=True, eq=False)
class RuntimeComponents:
    """Hold one fully assembled, parameter-ready inference problem.

    The dataset and component layouts are established before sampling.  Only
    sampled public values described by ``registry`` vary; fixed values are
    injected when ``numpyro_model`` calls ``likelihood``.  The same callable is
    passed unchanged to NUTS or local jaxns.

    Schematic example
    -----------------
    Assembly returns the collaborators together, making their shared parameter
    contract directly inspectable:

    .. code-block:: python

        runtime = build_runtime(config)
        runtime.registry.parameter_names == runtime.likelihood.parameter_names
        # True
        runtime.dataset.n_rows
        # 128

    The row count is illustrative; construction itself does not sample or
    write run artifacts.
    """

    config: RunConfig
    dataset: TimingDataset
    measurement_adapter: DiscoveryMeasurementAdapter
    measurement_block_layout: TimingMeasurementBlockLayout
    linear_model: DiscoveryLinearModel
    physical_model: OneComponentTimingModel | TwoComponentTimingModel
    likelihood: HybridLikelihood
    registry: ParameterRegistry
    numpyro_model: Callable[[], None]


def load_timing_dataset(config: RunConfig) -> TimingDataset:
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
        # ('TimingDataset', True)

    The immediate result is the validated dataset.  Measurement blocks and the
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


def assemble_runtime(config: RunConfig, dataset: TimingDataset) -> RuntimeComponents:
    """Assemble every likelihood collaborator on an existing timing dataset.

    Discovery supplies the measurement-noise parameterization and marginalized
    linear components.  The observation layer combines Discovery's grouping
    information into physical measurement blocks, and the configured one- or
    two-component model supplies the state dynamics on those block times.
    :class:`HybridLikelihood` then owns their disjoint parameter partition,
    which :class:`ParameterRegistry` checks against the configured prior
    declarations before constructing the shared NumPyro model.

    Schematic example
    -----------------
    Reusing an already loaded or simulated dataset avoids repeating PINT:

    .. code-block:: python

        runtime = assemble_runtime(config, dataset)
        runtime.dataset is dataset
        # True
        runtime.registry.parameter_names == runtime.likelihood.parameter_names
        # True

    The immediate output is an in-memory :class:`RuntimeComponents`; no sampler
    runs and no output directory is touched.
    """
    measurement_noise_model = build_discovery_measurement_adapter(dataset)
    measurement_block_layout = build_timing_measurement_block_layout(
        dataset, measurement_noise_model
    )
    timing_config = config.linear_components.timing_prior
    timing_prior = None
    if timing_config is not None:
        timing_prior = TimingPrior(
            labels=timing_config.labels,
            units=timing_config.units,
            covariance=np.asarray(timing_config.covariance, dtype=np.float64),
        )
    linear_model = build_discovery_linear_model(
        dataset,
        n_dm_fourier_modes=config.linear_components.n_dm_fourier_modes,
        n_chromatic_fourier_modes=config.linear_components.n_chromatic_fourier_modes,
        n_achromatic_robustness_fourier_modes=(
            config.linear_components.n_achromatic_robustness_fourier_modes
        ),
        timing_prior=timing_prior,
    )
    model_class = (
        TwoComponentTimingModel
        if config.physical.kind == "two_component"
        else OneComponentTimingModel
    )
    physical_model = model_class.for_hybrid(measurement_block_layout.state_time_s)
    likelihood = HybridLikelihood(
        physical_model,
        measurement_noise_model,
        measurement_block_layout,
        linear_model,
    )
    registry = ParameterRegistry.from_likelihood(
        likelihood, config.parameter_specifications()
    )
    numpyro_model = registry.make_numpyro_model(likelihood)
    return RuntimeComponents(
        config=config,
        dataset=dataset,
        measurement_adapter=measurement_noise_model,
        measurement_block_layout=measurement_block_layout,
        linear_model=linear_model,
        physical_model=physical_model,
        likelihood=likelihood,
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


def _source_hash() -> str:
    """Hash relative paths and bytes for all Python files in ``psrspin``.

    Sorting by package-relative path makes the digest independent of filesystem
    traversal order.  Non-Python files and files outside the installed package
    directory are deliberately excluded.

    Examples
    --------
    >>> digest = _source_hash()
    >>> len(digest), all(character in "0123456789abcdef" for character in digest)
    (64, True)
    """
    digest = hashlib.sha256()
    package = Path(__file__).parent
    for path in sorted(package.rglob("*.py")):
        relative = path.relative_to(package).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "little"))
        digest.update(relative)
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _software_manifest() -> dict[str, str]:
    """Return installed runtime versions and enforce the Discovery revision.

    The manifest records the inference stack, Python version, installed
    ``psrspin`` version, the source-tree digest, and the VCS commit stored in
    Discovery's ``direct_url.json`` metadata.  A missing package version or a
    Discovery commit other than :data:`_DISCOVERY_REVISION` fails before any
    sampler work begins.

    Schematic example
    -----------------
    In the pinned project environment, the immediate result includes:

    .. code-block:: python

        manifest = _software_manifest()
        manifest["discovery_revision"]
        # 'e981c0c607f6d8563e8801f3ccf83cb14e557d12'
        len(manifest["psrspin_source_sha256"])
        # 64
    """
    packages = (
        "arviz",
        "discovery",
        "jax",
        "jaxlib",
        "jaxns",
        "numpy",
        "numpyro",
        "pint-pulsar",
        "pydantic",
        "tomlkit",
        "psrspin",
    )
    manifest = {name: version(name) for name in packages}
    direct_url = json.loads(distribution("discovery").read_text("direct_url.json"))
    revision = direct_url.get("vcs_info", {}).get("commit_id")
    if revision != _DISCOVERY_REVISION:
        raise RuntimeError(
            f"Discovery must be installed at {_DISCOVERY_REVISION}; found {revision!r}"
        )
    manifest.update(
        {
            "discovery_revision": revision,
            "python": platform.python_version(),
            "psrspin_source_sha256": _source_hash(),
        }
    )
    return manifest


def _identity_payload(
    runtime: RuntimeComponents, software: dict[str, str]
) -> dict[str, object]:
    """Return the canonical inference inputs bound into a run identity.

    The output directory is excluded so an otherwise identical inference may
    be placed elsewhere.  Scientific and sampler configuration, dataset and
    registry fingerprints, and the supplied software manifest remain bound.

    Examples
    --------
    >>> from types import SimpleNamespace
    >>> config = SimpleNamespace(
    ...     model_dump=lambda **_: {
    ...         "physical": {"kind": "two_component"},
    ...         "output": {"directory": "run"},
    ...     }
    ... )
    >>> runtime = SimpleNamespace(
    ...     config=config,
    ...     dataset=SimpleNamespace(dataset_fingerprint="dataset"),
    ...     registry=SimpleNamespace(fingerprint="registry"),
    ... )
    >>> payload = _identity_payload(runtime, {"psrspin": "0.0.0-dev"})
    >>> payload["config"], payload["dataset_fingerprint"]
    ({'physical': {'kind': 'two_component'}}, 'dataset')
    >>> payload["registry_fingerprint"], payload["software"]
    ('registry', {'psrspin': '0.0.0-dev'})
    """
    inference_config = runtime.config.model_dump(mode="json", exclude_none=True)
    inference_config.pop("output")
    return {
        "config": inference_config,
        "dataset_fingerprint": runtime.dataset.dataset_fingerprint,
        "registry_fingerprint": runtime.registry.fingerprint,
        "software": software,
    }


def _run_identity(runtime: RuntimeComponents, software: dict[str, str]) -> str:
    """Hash the canonical identity payload as sorted compact JSON.

    Equal inference inputs produce the same 64-character SHA-256 digest even
    when the run output directory differs.

    Examples
    --------
    >>> from types import SimpleNamespace
    >>> config = SimpleNamespace(
    ...     model_dump=lambda **_: {"seed": 3, "output": {"directory": "a"}}
    ... )
    >>> runtime = SimpleNamespace(
    ...     config=config,
    ...     dataset=SimpleNamespace(dataset_fingerprint="data"),
    ...     registry=SimpleNamespace(fingerprint="parameters"),
    ... )
    >>> identity = _run_identity(runtime, {"python": "example"})
    >>> len(identity)
    64
    """
    canonical = json.dumps(
        _identity_payload(runtime, software),
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _run_metadata(
    runtime: RuntimeComponents,
    software: dict[str, str],
    run_identity: str,
) -> dict[str, object]:
    """Describe one assembled run for the persisted v2 metadata artifact.

    The returned mapping records identity and provenance, the ordered parameter
    registry, explicit measurement conventions, linear-component counts, and
    the largest within-block spans on both timing clocks.  Configured PINT runs
    also retain the original resolved parfile and timfile locations.  Its
    configuration fingerprint describes this launch-time config, not the
    output-local replay copy written later.  This function only builds the
    mapping; :func:`_prepare_output` serializes it.

    Schematic example
    -----------------
    For an assembled runtime, the immediate metadata connects the scientific
    dimensions to their conventions:

    .. code-block:: python

        metadata = _run_metadata(runtime, software, run_identity)
        metadata["n_toas"] == runtime.dataset.n_rows
        # True
        metadata["measurement_conventions"]["block_state_time"]
        # 'inverse_nominal_variance_weighted_mean_of_row_pulse_emission_times'
    """
    measurement_block_layout = runtime.measurement_block_layout
    metadata = {
        "schema_version": 2,
        "run_identity": run_identity,
        "config_fingerprint": runtime.config.fingerprint,
        "registry_fingerprint": runtime.registry.fingerprint,
        "parameters": runtime.registry.metadata(),
        "pulsar_name": runtime.dataset.pulsar_name,
        "reference_omega_rad_s": runtime.dataset.reference_omega_rad_s,
        "n_toas": runtime.dataset.n_rows,
        "n_measurement_blocks": len(measurement_block_layout.row_indices_by_block),
        "dataset_fingerprint": runtime.dataset.dataset_fingerprint,
        "input_hashes": dict(runtime.dataset.input_hashes),
        "dataset_software_versions": dict(runtime.dataset.software_versions),
        "dataset_provenance": dict(runtime.dataset.provenance),
        "runtime_software": software,
        "measurement_conventions": {
            "equad": runtime.config.measurement.equad_convention,
            "ecorr": runtime.config.measurement.ecorr_convention,
            "ecorr_dense_preprocessing": "discovery_transient_then_compact",
            "block_state_time": (
                "inverse_nominal_variance_weighted_mean_of_row_pulse_emission_times"
            ),
        },
        "linear_component_counts": runtime.linear_model.component_counts,
        "maximum_block_spans_s": {
            "state_time": float(np.max(measurement_block_layout.max_state_time_span_s)),
            "unaveraged_ssb_time": float(
                np.max(measurement_block_layout.max_unaveraged_ssb_span_s)
            ),
        },
    }
    if runtime.config.input is not None:
        metadata["source_input_paths"] = {
            "parfile": str(runtime.config.input.parfile.expanduser().resolve()),
            "timfile": str(runtime.config.input.timfile.expanduser().resolve()),
        }
    return metadata


@contextmanager
def _exclusive_run_directory(output: Path) -> Iterator[None]:
    """Hold an exclusive sentinel lock while one process owns a run directory.

    The directory is created if needed, and an exclusive-create lock file
    stores the current process ID.  Any existing lock, including a stale one,
    raises :class:`FileExistsError`.  A lock acquired by this context is removed
    on normal exit and when the protected operation raises.

    Examples
    --------
    >>> from tempfile import TemporaryDirectory
    >>> with TemporaryDirectory() as directory:
    ...     output = Path(directory) / "run"
    ...     with _exclusive_run_directory(output):
    ...         print((output / _RUN_LOCK_NAME).is_file())
    ...     print((output / _RUN_LOCK_NAME).exists())
    True
    False
    """
    output.mkdir(parents=True, exist_ok=True)
    lock_path = output / _RUN_LOCK_NAME
    try:
        lock_file = lock_path.open("x", encoding="utf-8")
    except FileExistsError as exc:
        raise FileExistsError(
            f"output directory is locked by another run: {output}"
        ) from exc
    try:
        lock_file.write(f"pid={os.getpid()}\n")
        lock_file.close()
        yield
    finally:
        lock_file.close()
        lock_path.unlink(missing_ok=True)


@contextmanager
def _atomic_destination(destination: Path) -> Iterator[Path]:
    """Yield a sibling temporary path and replace the destination on success.

    Keeping the temporary file in the destination directory permits
    :func:`os.replace` to publish it as one filesystem operation.  If the
    context body or replacement raises, the unpublished temporary path is
    removed.

    Examples
    --------
    >>> from tempfile import TemporaryDirectory
    >>> with TemporaryDirectory() as directory:
    ...     destination = Path(directory) / "artifact.txt"
    ...     with _atomic_destination(destination) as temporary:
    ...         _ = temporary.write_text("complete", encoding="utf-8")
    ...     print(destination.read_text(encoding="utf-8"))
    complete
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=destination.parent,
        delete=False,
    ) as temp_file:
        temporary = Path(temp_file.name)
    try:
        yield temporary
        os.replace(temporary, destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _atomic_write_text(destination: Path, text: str) -> None:
    """Publish UTF-8 text through :func:`_atomic_destination`.

    Examples
    --------
    >>> from tempfile import TemporaryDirectory
    >>> with TemporaryDirectory() as directory:
    ...     destination = Path(directory) / "metadata.json"
    ...     _atomic_write_text(destination, '{"complete": true}\\n')
    ...     print(destination.read_text(encoding="utf-8"), end="")
    {"complete": true}
    """
    with _atomic_destination(destination) as temporary:
        temporary.write_text(text, encoding="utf-8")


def _sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of a file without loading it into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _output_artifact_plan(
    runtime: RuntimeComponents,
) -> tuple[RunConfig, tuple[tuple[Path, Path, str], ...]]:
    """Build the output-local replay config and exact input-copy plan.

    The persisted config resolves its output against its own directory.  For a
    PINT run, its configured parfile and top-level timfile point into
    ``inputs/``.  Every timing file recorded by PINT is placed relative to the
    common timing-input parent, which preserves ordinary relative ``INCLUDE``
    paths without rewriting any source bytes.
    """
    artifact_output = runtime.config.output.model_copy(update={"directory": Path(".")})
    source = runtime.config.input
    if source is None:
        return runtime.config.model_copy(update={"output": artifact_output}), ()

    input_hashes = {
        Path(name).expanduser().resolve(): digest
        for name, digest in runtime.dataset.input_hashes
    }
    parfile = source.parfile.expanduser().resolve()
    timfile = source.timfile.expanduser().resolve()
    missing = [path for path in (parfile, timfile) if path not in input_hashes]
    if missing:
        raise ValueError(
            "configured PINT inputs are absent from the assembled dataset hashes: "
            f"{missing}"
        )

    timing_files = tuple(path for path in input_hashes if path != parfile)
    timing_root = Path(
        os.path.commonpath(tuple(str(path.parent) for path in timing_files))
    )
    destinations = {
        parfile: Path("inputs") / parfile.name,
        **{
            path: Path("inputs") / path.relative_to(timing_root)
            for path in timing_files
        },
    }
    if len(set(destinations.values())) != len(destinations):
        raise ValueError("PINT input files collide in the output-local snapshot")

    artifact_input = source.model_copy(
        update={
            "parfile": destinations[parfile],
            "timfile": destinations[timfile],
        }
    )
    artifact_config = runtime.config.model_copy(
        update={"input": artifact_input, "output": artifact_output}
    )
    snapshot_files = tuple(
        (path, destinations[path], input_hashes[path])
        for path in sorted(destinations, key=str)
    )
    return artifact_config, snapshot_files


@contextmanager
def _staged_input_snapshot(
    output: Path,
    snapshot_files: tuple[tuple[Path, Path, str], ...],
) -> Iterator[None]:
    """Validate or atomically publish one complete ``inputs/`` snapshot."""
    if not snapshot_files:
        yield
        return

    destination_root = output / "inputs"
    expected = {
        relative.relative_to("inputs"): digest for _, relative, digest in snapshot_files
    }
    if destination_root.exists():
        if not destination_root.is_dir():
            raise ValueError("existing PINT input snapshot is not a directory")
        for relative, digest in expected.items():
            snapshot = destination_root / relative
            if not snapshot.is_file() or _sha256_file(snapshot) != digest:
                raise ValueError(
                    f"existing PINT input snapshot has changed: {relative}"
                )
        yield
        return

    with tempfile.TemporaryDirectory(prefix=".inputs.", dir=output) as directory:
        staging_directory = Path(directory)
        for source, relative, digest in snapshot_files:
            staged = staging_directory / relative
            staged.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, staged)
            if _sha256_file(staged) != digest:
                raise ValueError(
                    "snapshotted PINT input no longer matches the timing dataset: "
                    f"{source}"
                )
        yield
        os.replace(staging_directory / "inputs", destination_root)


def _prepare_output(
    runtime: RuntimeComponents,
) -> tuple[Path, str]:
    """Validate run-directory identity and persist pre-sampling artifacts.

    The runtime software manifest and canonical run identity are computed
    first.  A nonempty directory must contain matching ``run_metadata.json``.
    NUTS refuses to overwrite existing ``samples.nc``, while a matching jaxns
    directory may continue through its results and checkpoint paths.

    On success this function atomically writes ``resolved_config.toml`` and
    ``run_metadata.json``.  Observational runs also atomically publish exact
    PINT-source copies under ``inputs/``.  It returns the output path and run
    identity; it does not invoke a sampler.  Its caller holds
    :func:`_exclusive_run_directory` so the output directory already exists.

    Schematic example
    -----------------
    .. code-block:: python

        with _exclusive_run_directory(runtime.config.output.directory):
            output, run_identity = _prepare_output(runtime)
            sorted(path.name for path in output.iterdir())
            # ['.psrspin-run.lock', 'inputs', 'resolved_config.toml',
            #  'run_metadata.json']  # for a configured PINT input
        len(run_identity)
        # 64
    """
    output = runtime.config.output.directory
    software = _software_manifest()
    run_identity = _run_identity(runtime, software)
    metadata = _run_metadata(runtime, software, run_identity)
    metadata_path = output / "run_metadata.json"
    existing_paths = [path for path in output.iterdir() if path.name != _RUN_LOCK_NAME]
    if existing_paths:
        if not metadata_path.is_file():
            raise FileExistsError(
                f"nonempty output directory has no run identity: {output}"
            )
        existing = json.loads(metadata_path.read_text())
        if existing.get("run_identity") != run_identity:
            raise ValueError("output directory belongs to a different run identity")
    if runtime.config.sampler.backend == "nuts" and (output / "samples.nc").exists():
        raise FileExistsError("NUTS samples already exist for this run")

    artifact_config, snapshot_files = _output_artifact_plan(runtime)
    with _staged_input_snapshot(output, snapshot_files):
        _atomic_write_text(
            output / "resolved_config.toml", resolved_config_toml(artifact_config)
        )
        _atomic_write_text(
            output / "run_metadata.json",
            json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        )
    return output, run_identity


def _attach_run_metadata(
    idata: az.InferenceData,
    runtime: RuntimeComponents,
    run_identity: str,
) -> None:
    """Attach compact psrspin identity fields to sampler output in place.

    Parameter metadata and input hashes are JSON strings so the attributes can
    survive NetCDF serialization.  This function does not write the
    :class:`arviz.InferenceData` to disk.

    Examples
    --------
    >>> from types import SimpleNamespace
    >>> idata = az.InferenceData()
    >>> runtime = SimpleNamespace(
    ...     config=SimpleNamespace(fingerprint="config"),
    ...     registry=SimpleNamespace(
    ...         fingerprint="registry", metadata=lambda: []
    ...     ),
    ...     dataset=SimpleNamespace(
    ...         dataset_fingerprint="dataset", input_hashes=()
    ...     ),
    ... )
    >>> _attach_run_metadata(idata, runtime, "run")
    >>> idata.attrs["psrspin_run_identity"]
    'run'
    """
    idata.attrs.update(
        {
            "psrspin_run_identity": run_identity,
            "psrspin_config_fingerprint": runtime.config.fingerprint,
            "psrspin_registry_fingerprint": runtime.registry.fingerprint,
            "psrspin_dataset_fingerprint": runtime.dataset.dataset_fingerprint,
            "psrspin_parameter_metadata": json.dumps(runtime.registry.metadata()),
            "psrspin_input_hashes": json.dumps(dict(runtime.dataset.input_hashes)),
        }
    )


def _run_nuts(runtime: RuntimeComponents, *, progress_bar: bool) -> az.InferenceData:
    """Run NUTS using only the validated sampler fields in ``runtime``.

    The registry-built NumPyro model is passed without explicit initial values,
    allowing NumPyro to initialize each chain independently.  The immediate
    return value is :class:`arviz.InferenceData`; run-level metadata and files
    are added by :func:`run_configured_runtime`.

    Schematic example
    -----------------
    .. code-block:: python

        idata = _run_nuts(runtime, progress_bar=False)
        tuple(idata.posterior.sizes[name] for name in ("chain", "draw"))
        # (runtime.config.sampler.num_chains,
        #  runtime.config.sampler.num_samples)
    """
    sampler = runtime.config.sampler
    return run_numpyro_model_nuts(
        runtime.numpyro_model,
        num_warmup=sampler.num_warmup,
        num_samples=sampler.num_samples,
        num_chains=sampler.num_chains,
        chain_method=sampler.chain_method,
        seed=sampler.seed,
        acceptance_prob=sampler.target_accept,
        progress_bar=progress_bar,
    )


def _run_jaxns(
    runtime: RuntimeComponents,
    output: Path,
    run_identity: str,
    *,
    progress_bar: bool,
) -> az.InferenceData:
    """Run resumable local jaxns with paths owned by the run directory.

    The configured nested-sampling budget and ``dlogz`` criterion are forwarded
    to the shared NumPyro model.  ``posterior_samples`` controls only the final
    equal-weight resample; jaxns may round its live-point count and static sample
    capacity upward.  ``checkpoint_every`` is a cadence in nested samples.  Raw
    weighted results and resumable checkpoint state use ``ns_results.json`` and
    ``nested_checkpoint.json`` respectively; the canonical run identity is
    passed to the checkpoint compatibility checks.  ``progress_bar`` controls
    jaxns verbosity.

    Schematic example
    -----------------
    .. code-block:: python

        idata = _run_jaxns(
            runtime, output, run_identity, progress_bar=False
        )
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
        run_identity=run_identity,
    )


def run_configured_runtime(
    runtime: RuntimeComponents, *, progress_bar: bool = True
) -> az.InferenceData:
    """Run the selected backend and persist its reproducible v2 artifacts.

    At least one registry parameter must be sampled.  The function exclusively
    locks the output directory, validates or creates its run identity, dispatches
    the configured NUTS or jaxns backend, attaches identity metadata, and
    atomically publishes ``samples.nc`` and sampler diagnostics.  Nested runs
    additionally publish evidence.

    A jaxns termination reason satisfies the configured evidence criterion only
    when its ``dlogZ`` bit is set.  Nonconverged nested output, diagnostics, and
    evidence are deliberately persisted before :class:`RuntimeError` is raised,
    so the immediate exception still leaves an auditable failed run.  The lock
    is removed on every exit path owned by this process.

    Schematic example
    -----------------
    Given an assembled runtime with writable output:

    .. code-block:: python

        idata = run_configured_runtime(runtime, progress_bar=False)
        type(idata).__name__
        # 'InferenceData'
        sorted(path.name for path in runtime.config.output.directory.iterdir())
        # ['inputs', 'resolved_config.toml', 'run_metadata.json',
        #  'sampler_diagnostics.json', 'samples.nc']

    A successful jaxns run also has ``evidence.json``, ``ns_results.json``, and
    ``nested_checkpoint.json``.
    """
    if not runtime.registry.sampled_names:
        raise ValueError("sampling requires at least one non-fixed parameter")
    output = runtime.config.output.directory
    with _exclusive_run_directory(output):
        output, run_identity = _prepare_output(runtime)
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
            idata = _run_jaxns(
                runtime,
                output,
                run_identity,
                progress_bar=progress_bar,
            )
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
            evidence = {
                "converged": int(converged),
                "termination_reason": termination_reason,
                "log_z_mean": idata.attrs["log_z_mean"],
                "log_z_uncert": idata.attrs["log_z_uncert"],
                "information": idata.attrs["information"],
            }

        _attach_run_metadata(idata, runtime, run_identity)
        with _atomic_destination(output / "samples.nc") as temporary:
            idata.to_netcdf(temporary)
        _atomic_write_text(
            output / "sampler_diagnostics.json",
            json.dumps(diagnostics, indent=2, sort_keys=True) + "\n",
        )
        if evidence is not None:
            _atomic_write_text(
                output / "evidence.json",
                json.dumps(evidence, indent=2, sort_keys=True) + "\n",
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
