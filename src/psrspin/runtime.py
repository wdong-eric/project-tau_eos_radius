"""Canonical assembly of one configured single-pulsar likelihood."""

from __future__ import annotations

import hashlib
import json
import os
import platform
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


@dataclass(frozen=True)
class RuntimeComponents:
    """The fixed data, likelihood, registry, and shared sampler model."""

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
    source = config.input
    if source.kind == "feather":
        return TimingDataset.from_feather(source.path)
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
    """Assemble the canonical path after the one-shot timing evaluation."""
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
    return assemble_runtime(config, load_timing_dataset(config))


def _source_hash() -> str:
    digest = hashlib.sha256()
    package = Path(__file__).parent
    for path in sorted(package.rglob("*.py")):
        relative = path.relative_to(package).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "little"))
        digest.update(relative)
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _software_manifest() -> dict[str, str]:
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
        "pyarrow",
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
    inference_config = runtime.config.model_dump(mode="json", exclude_none=True)
    inference_config.pop("output")
    return {
        "config": inference_config,
        "dataset_fingerprint": runtime.dataset.dataset_fingerprint,
        "registry_fingerprint": runtime.registry.fingerprint,
        "software": software,
    }


def _run_identity(runtime: RuntimeComponents, software: dict[str, str]) -> str:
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
    measurement_block_layout = runtime.measurement_block_layout
    return {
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


@contextmanager
def _exclusive_run_directory(output: Path) -> Iterator[None]:
    """Prevent two processes from preparing or sampling the same run."""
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
    """Yield a sibling temporary path and replace the destination on success."""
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
    with _atomic_destination(destination) as temporary:
        temporary.write_text(text, encoding="utf-8")


def _prepare_output(
    runtime: RuntimeComponents,
) -> tuple[Path, str]:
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
    timing_path = output / "timing_dataset.feather"
    if timing_path.exists():
        saved_dataset = TimingDataset.from_feather(timing_path)
        if saved_dataset.dataset_fingerprint != runtime.dataset.dataset_fingerprint:
            raise ValueError(
                "existing timing_dataset.feather has a different dataset_fingerprint"
            )
    if runtime.config.sampler.backend == "nuts" and (output / "samples.nc").exists():
        raise FileExistsError("NUTS samples already exist for this run")

    _atomic_write_text(
        output / "resolved_config.toml", resolved_config_toml(runtime.config)
    )
    _atomic_write_text(
        output / "run_metadata.json",
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
    )
    if not timing_path.exists():
        with _atomic_destination(timing_path) as temporary:
            runtime.dataset.to_feather(temporary)
    return output, run_identity


def _attach_run_metadata(
    idata: az.InferenceData,
    runtime: RuntimeComponents,
    run_identity: str,
) -> None:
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
    """Run the selected backend and persist the complete v2 artifact set."""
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
