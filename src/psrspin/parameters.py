"""Strict parameter ownership and priors for the canonical runtime."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import jax.numpy as jnp
import numpy as np

if TYPE_CHECKING:
    from psrspin.likelihood import HybridLikelihood

PriorKind = Literal["uniform", "log_uniform", "fixed"]


@dataclass(frozen=True)
class ParameterSpec:
    """One scalar proper prior or fixed value in likelihood coordinates."""

    kind: PriorKind
    low: float | None = None
    high: float | None = None
    value: float | None = None

    def __post_init__(self) -> None:
        supplied = {
            name: field
            for name, field in (
                ("low", self.low),
                ("high", self.high),
                ("value", self.value),
            )
            if field is not None
        }
        expected = {
            "uniform": {"low", "high"},
            "log_uniform": {"low", "high"},
            "fixed": {"value"},
        }
        if self.kind not in expected:
            raise ValueError(f"unsupported parameter specification kind {self.kind!r}")
        if set(supplied) != expected[self.kind]:
            raise ValueError(
                f"{self.kind} requires exactly {sorted(expected[self.kind])}; "
                f"received {sorted(supplied)}"
            )
        if not all(np.isfinite(float(value)) for value in supplied.values()):
            raise ValueError("parameter specification values must be finite")
        if self.kind in {"uniform", "log_uniform"}:
            if not float(self.low) < float(self.high):
                raise ValueError("prior bounds must satisfy low < high")
            if self.kind == "log_uniform" and float(self.low) <= 0.0:
                raise ValueError("log_uniform requires low > 0")


@dataclass(frozen=True)
class ParameterDomain:
    """Closed or open scalar bounds required by a model implementation."""

    low: float | None = None
    high: float | None = None
    low_inclusive: bool = True
    high_inclusive: bool = True

    def validate(self, name: str, specification: ParameterSpec) -> None:
        if specification.kind == "fixed":
            values = (float(specification.value),)
        else:
            values = (float(specification.low), float(specification.high))
        low, high = values[0], values[-1]
        if self.low is not None and (
            low < self.low or (low == self.low and not self.low_inclusive)
        ):
            relation = ">=" if self.low_inclusive else ">"
            raise ValueError(
                f"{name} requires its prior support to be {relation} {self.low}"
            )
        if self.high is not None and (
            high > self.high or (high == self.high and not self.high_inclusive)
        ):
            relation = "<=" if self.high_inclusive else "<"
            raise ValueError(
                f"{name} requires its prior support to be {relation} {self.high}"
            )


@dataclass(frozen=True)
class ParameterEntry:
    name: str
    owner: Literal["physical", "measurement", "linear_model"]
    specification: ParameterSpec


@dataclass(frozen=True)
class ParameterRegistry:
    """Exact public parameter partition shared by every inference backend."""

    entries: tuple[ParameterEntry, ...]

    @classmethod
    def from_likelihood(
        cls,
        likelihood: HybridLikelihood,
        specifications: Mapping[str, ParameterSpec],
    ) -> ParameterRegistry:
        groups = (
            ("physical", tuple(likelihood.physical_parameter_names)),
            ("measurement", tuple(likelihood.measurement_parameter_names)),
            ("linear_model", tuple(likelihood.linear_model_parameter_names)),
        )
        owners = {name: owner for owner, names in groups for name in names}
        likelihood_names = tuple(likelihood.parameter_names)
        expected = set(likelihood_names)
        actual = set(specifications)
        if actual != expected:
            raise ValueError(
                "parameter specifications must match the likelihood exactly: "
                f"missing={sorted(expected - actual)}, "
                f"unknown={sorted(actual - expected)}"
            )
        required_fixed = tuple(
            getattr(likelihood, "required_fixed_parameter_names", ())
        )
        sampled_required_fixed = [
            name for name in required_fixed if specifications[name].kind != "fixed"
        ]
        if sampled_required_fixed:
            raise ValueError(
                "structurally unidentifiable likelihood parameters "
                f"{sampled_required_fixed} must be fixed"
            )
        domains = dict(getattr(likelihood, "parameter_domains", {}))
        unknown_domains = set(domains) - expected
        if unknown_domains:
            raise ValueError(
                f"likelihood declares domains for unknown parameters: {sorted(unknown_domains)}"
            )
        for name, domain in domains.items():
            domain.validate(name, specifications[name])
        return cls(
            tuple(
                ParameterEntry(name, owners[name], specifications[name])
                for name in likelihood_names
            )
        )

    @property
    def parameter_names(self) -> tuple[str, ...]:
        return tuple(entry.name for entry in self.entries)

    @property
    def sampled_names(self) -> tuple[str, ...]:
        return tuple(
            entry.name for entry in self.entries if entry.specification.kind != "fixed"
        )

    @property
    def fixed_values(self) -> dict[str, float]:
        return {
            entry.name: float(entry.specification.value)
            for entry in self.entries
            if entry.specification.kind == "fixed"
        }

    @property
    def owner_by_name(self) -> dict[str, str]:
        return {entry.name: entry.owner for entry in self.entries}

    def draw_initial_values(self, rng: np.random.Generator) -> dict[str, np.float64]:
        values: dict[str, np.float64] = {}
        for entry in self.entries:
            spec = entry.specification
            if spec.kind == "uniform":
                value = rng.uniform(spec.low, spec.high)
            elif spec.kind == "log_uniform":
                value = np.exp(rng.uniform(np.log(spec.low), np.log(spec.high)))
            else:
                continue
            values[entry.name] = np.float64(value)
        return values

    def make_numpyro_model(self, likelihood: HybridLikelihood):
        """Return the one NumPyro model consumed by NUTS and local jaxns."""
        if tuple(likelihood.parameter_names) != self.parameter_names:
            raise ValueError("registry and likelihood parameter orders differ")

        import numpyro
        import numpyro.distributions as dist

        entries = self.entries
        sampled_names = self.sampled_names

        def model():
            parameters = {}
            for entry in entries:
                spec = entry.specification
                if spec.kind == "uniform":
                    distribution = dist.Uniform(spec.low, spec.high)
                elif spec.kind == "log_uniform":
                    distribution = dist.LogUniform(spec.low, spec.high)
                else:
                    parameters[entry.name] = jnp.asarray(spec.value, dtype=jnp.float64)
                    continue
                parameters[entry.name] = numpyro.sample(entry.name, distribution)

            numpyro.factor(
                "log_likelihood",
                jnp.asarray(likelihood(parameters), dtype=jnp.float64),
            )

        model._psrspin_sampled_param_names = sampled_names
        return model

    def metadata(self) -> list[dict[str, str | float]]:
        records = []
        for entry in self.entries:
            record: dict[str, str | float] = {
                "name": entry.name,
                "owner": entry.owner,
                "kind": entry.specification.kind,
            }
            for field in ("low", "high", "value"):
                value = getattr(entry.specification, field)
                if value is not None:
                    record[field] = float(value)
            records.append(record)
        return records

    @property
    def fingerprint(self) -> str:
        payload = json.dumps(
            self.metadata(), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


__all__ = [
    "ParameterDomain",
    "ParameterEntry",
    "ParameterRegistry",
    "ParameterSpec",
    "PriorKind",
]
