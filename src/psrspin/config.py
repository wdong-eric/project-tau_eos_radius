"""Versioned TOML configuration for the canonical single-pulsar runtime."""

from __future__ import annotations

import hashlib
import json
import tomllib
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import tomlkit
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    field_validator,
    model_validator,
)

from psrspin.parameters import ParameterSpec

_MAX_SEED = 2**32 - 2


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class PintInputConfig(_StrictModel):
    kind: Literal["pint"]
    parfile: Path
    timfile: Path
    ephem: StrictStr
    include_bipm: StrictBool
    bipm_version: StrictStr | None = None
    planets: StrictBool
    backend_flag: StrictStr
    allow_reduced_precision: StrictBool

    @model_validator(mode="after")
    def validate_clock_settings(self):
        if self.include_bipm != (self.bipm_version is not None):
            raise ValueError(
                "bipm_version is required exactly when include_bipm is true"
            )
        if not self.ephem.strip() or not self.backend_flag.strip():
            raise ValueError("ephem and backend_flag must be nonblank")
        return self


class FeatherInputConfig(_StrictModel):
    kind: Literal["feather"]
    path: Path


InputConfig = Annotated[
    PintInputConfig | FeatherInputConfig, Field(discriminator="kind")
]


class MeasurementConfig(_StrictModel):
    equad_convention: Literal["t2equad"]
    ecorr_convention: Literal["enterprise_false_singletons"]


class PhysicalConfig(_StrictModel):
    kind: Literal["two_component", "one_component"]


class TimingPriorConfig(_StrictModel):
    labels: tuple[StrictStr, ...]
    units: tuple[StrictStr, ...]
    covariance: tuple[tuple[StrictFloat, ...], ...]

    @model_validator(mode="after")
    def validate_coordinates(self):
        if not self.labels or len(self.labels) != len(self.units):
            raise ValueError(
                "timing-prior labels and units must be nonempty and aligned"
            )
        if len(set(self.labels)) != len(self.labels):
            raise ValueError("timing-prior labels must be unique")
        if any(not value.strip() for value in (*self.labels, *self.units)):
            raise ValueError("timing-prior labels and units must be nonblank")
        covariance = np.asarray(self.covariance, dtype=np.float64)
        if covariance.shape != (len(self.labels), len(self.labels)):
            raise ValueError("timing-prior covariance must match its labels")
        if not np.array_equal(covariance, covariance.T):
            raise ValueError("timing-prior covariance must be symmetric")
        try:
            np.linalg.cholesky(covariance)
        except np.linalg.LinAlgError as exc:
            raise ValueError("timing-prior covariance must be SPD") from exc
        return self


class LinearComponentsConfig(_StrictModel):
    n_dm_fourier_modes: StrictInt = Field(ge=0)
    n_chromatic_fourier_modes: StrictInt = Field(ge=0)
    n_achromatic_robustness_fourier_modes: StrictInt = Field(ge=0)
    timing_prior: TimingPriorConfig | None = None


class FixedParameterConfig(_StrictModel):
    kind: Literal["fixed"]
    value: StrictFloat

    def to_specification(self) -> ParameterSpec:
        return ParameterSpec("fixed", value=self.value)


class UniformParameterConfig(_StrictModel):
    kind: Literal["uniform"]
    low: StrictFloat
    high: StrictFloat

    @model_validator(mode="after")
    def validate_bounds(self):
        ParameterSpec("uniform", low=self.low, high=self.high)
        return self

    def to_specification(self) -> ParameterSpec:
        return ParameterSpec("uniform", low=self.low, high=self.high)


class LogUniformParameterConfig(_StrictModel):
    kind: Literal["log_uniform"]
    low: StrictFloat
    high: StrictFloat

    @model_validator(mode="after")
    def validate_bounds(self):
        ParameterSpec("log_uniform", low=self.low, high=self.high)
        return self

    def to_specification(self) -> ParameterSpec:
        return ParameterSpec("log_uniform", low=self.low, high=self.high)


ParameterConfig = Annotated[
    FixedParameterConfig | UniformParameterConfig | LogUniformParameterConfig,
    Field(discriminator="kind"),
]


class NUTSSamplerConfig(_StrictModel):
    backend: Literal["nuts"]
    seed: StrictInt = Field(ge=0, le=_MAX_SEED)
    num_warmup: StrictInt = Field(ge=0)
    num_samples: StrictInt = Field(gt=0)
    num_chains: StrictInt = Field(gt=0)
    chain_method: Literal["parallel", "sequential", "vectorized"]
    target_accept: StrictFloat = Field(gt=0.0, lt=1.0)


class JaxnsSamplerConfig(_StrictModel):
    backend: Literal["jaxns"]
    seed: StrictInt = Field(ge=0, le=_MAX_SEED)
    posterior_samples: StrictInt = Field(gt=0)
    num_live_points: StrictInt = Field(gt=0)
    max_samples: StrictInt = Field(gt=0)
    dlogz: StrictFloat = Field(gt=0.0)
    checkpoint_every: StrictInt = Field(gt=0)

    @model_validator(mode="after")
    def validate_nested_budget(self):
        if self.max_samples < self.num_live_points:
            raise ValueError("max_samples must be at least num_live_points")
        return self


SamplerConfig = Annotated[
    NUTSSamplerConfig | JaxnsSamplerConfig, Field(discriminator="backend")
]


class OutputConfig(_StrictModel):
    directory: Path


class RunConfig(_StrictModel):
    schema_version: Literal[1]
    input: InputConfig
    measurement: MeasurementConfig
    physical: PhysicalConfig
    linear_components: LinearComponentsConfig
    parameters: dict[str, ParameterConfig]
    sampler: SamplerConfig
    output: OutputConfig

    @field_validator("schema_version", mode="before")
    @classmethod
    def validate_schema_version_type(cls, value):
        if type(value) is not int:
            raise ValueError("schema_version must be the integer 1")
        return value

    @field_validator("parameters")
    @classmethod
    def validate_parameter_names(cls, value):
        if not value:
            raise ValueError("parameters cannot be empty")
        invalid = [
            name
            for name in value
            if not isinstance(name, str)
            or not name.strip()
            or name.startswith("__psrspin_")
        ]
        if invalid:
            raise ValueError(f"invalid public parameter names: {invalid}")
        return value

    def parameter_specifications(self) -> dict[str, ParameterSpec]:
        return {
            name: declaration.to_specification()
            for name, declaration in self.parameters.items()
        }

    @property
    def fingerprint(self) -> str:
        payload = json.dumps(
            self.model_dump(mode="json", exclude_none=True),
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


def _resolved(path: Path, base_directory: Path) -> Path:
    expanded = path.expanduser()
    if not expanded.is_absolute():
        expanded = base_directory / expanded
    return expanded.resolve()


def load_run_config(path: str | Path) -> RunConfig:
    """Read strict TOML and resolve every filesystem path against that file."""
    source = Path(path).expanduser().resolve()
    with source.open("rb") as stream:
        config = RunConfig.model_validate(tomllib.load(stream))
    base = source.parent
    if config.input.kind == "pint":
        input_config = config.input.model_copy(
            update={
                "parfile": _resolved(config.input.parfile, base),
                "timfile": _resolved(config.input.timfile, base),
            }
        )
    else:
        input_config = config.input.model_copy(
            update={"path": _resolved(config.input.path, base)}
        )
    output = config.output.model_copy(
        update={"directory": _resolved(config.output.directory, base)}
    )
    return config.model_copy(update={"input": input_config, "output": output})


def resolved_config_toml(config: RunConfig) -> str:
    """Serialize the validated, path-resolved configuration as TOML."""
    return tomlkit.dumps(config.model_dump(mode="json", exclude_none=True))


__all__ = [
    "FeatherInputConfig",
    "FixedParameterConfig",
    "JaxnsSamplerConfig",
    "LinearComponentsConfig",
    "LogUniformParameterConfig",
    "MeasurementConfig",
    "NUTSSamplerConfig",
    "OutputConfig",
    "PhysicalConfig",
    "PintInputConfig",
    "RunConfig",
    "TimingPriorConfig",
    "UniformParameterConfig",
    "load_run_config",
    "resolved_config_toml",
]
