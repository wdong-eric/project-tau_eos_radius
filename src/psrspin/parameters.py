"""Define exact likelihood-coordinate priors and parameter ownership.

The canonical runtime does not rename parameters or hide transformations in a
sampler-specific vector.  :class:`ParameterRegistry` instead preserves the
hybrid model's ordered public names, assigns each name to one model component,
and records either one proper scalar prior or one fixed value. Both sampler
builders combine the declared joint base-prior density with the hybrid model's
covariance-support rejection. Optional NumPyro sampling bounds restrict one
draw and compensate with its retained base-prior mass. JAXNS and prior-mass
estimation draw directly from the base priors.

``ParameterSpec`` is a discriminated union used in type annotations and
Pydantic validation. Construct declarations with :class:`FixedParameterSpec`,
:class:`UniformParameterSpec`, or :class:`LogUniformParameterSpec`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from fnmatch import fnmatchcase
from functools import partial
from typing import TYPE_CHECKING, Annotated, Literal, Self, assert_never

import jax
import jax.numpy as jnp
import sympy
from jaxns.model import Model as jaxnsModel
from pydantic import BaseModel, ConfigDict, Field, StrictFloat, model_validator

if TYPE_CHECKING:
    from jaxtyping import Bool
    from numpyro.distributions import Distribution as NumPyroDistribution
    from tensorflow_probability.substrates.jax.distributions import (
        Distribution as TFPDistribution,
    )

    from psrspin.config import SamplingBoundsConfig
    from psrspin.hybrid import HybridModel
    from psrspin.statespace import TwoComponentTimingModel
    from psrspin.statespace._shapes import Array, Scalar


class _StrictSpec(BaseModel):
    """Keep prior declarations frozen, finite, and free of extra fields."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class _BoundedParameterSpec(_StrictSpec):
    """Own finite native-coordinate bounds and their strict ordering."""

    low: StrictFloat
    high: StrictFloat

    @model_validator(mode="after")
    def validate_bounds(self) -> Self:
        if self.low >= self.high:
            raise ValueError(
                f"low must be less than high, got low={self.low}, high={self.high}"
            )
        return self


class FixedParameterSpec(_StrictSpec):
    """Declare one finite value in the parameter's native likelihood coordinate.

    The registry inserts this value into the likelihood's parameter mapping
    without creating a sampler site.
    """

    kind: Literal["fixed"] = "fixed"
    value: StrictFloat


class UniformParameterSpec(_BoundedParameterSpec):
    """Declare a uniform density in the native likelihood coordinate.

    The finite bounds must satisfy ``low < high``. The sampled native value
    is passed directly to the likelihood.
    """

    kind: Literal["uniform"] = "uniform"


class LogUniformParameterSpec(_BoundedParameterSpec):
    """Declare a density uniform in the logarithm of a positive native value.

    The finite bounds must satisfy ``0 < low < high``. The registry passes
    the sampled positive value to the likelihood in its native coordinate;
    it does not replace the parameter with a logarithmic coordinate.
    """

    kind: Literal["log_uniform"] = "log_uniform"

    @model_validator(mode="after")
    def validate_positive_support(self) -> Self:
        if self.low <= 0.0:
            raise ValueError("log_uniform requires low > 0")
        return self


ParameterSpec = Annotated[
    FixedParameterSpec | UniformParameterSpec | LogUniformParameterSpec,
    Field(discriminator="kind"),
]


def match_parameter_pattern(name: str, patterns: Iterable[str]) -> str:
    """Return the sole case-sensitive, whole-name glob matching ``name``.

    Missing or multiple matches raise ``ValueError``; exact names have no
    precedence over wildcards. The returned key identifies the declaration.
    Callers own measurement-name selection and coverage of the full pattern set.

    Examples
    --------
    >>> match_parameter_pattern("J1234+5678_A_efac", ("*_efac", "*_log10_ecorr"))
    '*_efac'
    """
    matches = [pattern for pattern in patterns if fnmatchcase(name, pattern)]
    if len(matches) == 1:
        return matches[0]
    if len(matches) == 0:
        raise ValueError(f"no parameter pattern matches {name!r}")
    raise ValueError(f"multiple parameter patterns match {name!r}: {matches}")


@dataclass(frozen=True)
class ParameterDomain:
    """Describe scalar bounds imposed by a model implementation.

    A domain is a model constraint, not a probability distribution.  Registry
    construction checks the complete declared prior interval, or the single
    fixed value, against these bounds before sampling begins. ``None`` leaves
    an endpoint unbounded; the inclusion flags determine whether equality is
    allowed. See :meth:`validate` for an open-boundary example.
    """

    low: float | None = None
    high: float | None = None
    low_inclusive: bool = True
    high_inclusive: bool = True

    def validate(self, name: str, specification: ParameterSpec) -> None:
        """Validate that a specification's declared support is in this domain.

        Parameters
        ----------
        name
            Public likelihood-coordinate name used in an error message.
        specification
            Proper prior bounds or fixed value to check.

        Examples
        --------
        An open lower bound rejects a fixed value exactly on the boundary:

        >>> domain = ParameterDomain(low=0.0, low_inclusive=False)
        >>> domain.validate("efac", FixedParameterSpec(value=0.0))
        Traceback (most recent call last):
        ...
        ValueError: efac requires its prior support to be > 0.0
        """
        if specification.kind == "fixed":
            low = high = specification.value
        elif specification.kind == "uniform" or specification.kind == "log_uniform":
            low, high = specification.low, specification.high
        else:
            assert_never(specification)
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


ParameterOwner = Literal["physical", "measurement", "linear_design"]


@dataclass(frozen=True)
class ParameterEntry:
    """Bind one parameter declaration to its unique hybrid-model collaborator.

    ``owner`` identifies the physical state model, measurement-noise adapter,
    or marginalized linear model that consumes the value.  Canonical entries
    are produced by :meth:`ParameterRegistry.from_hybrid_model`.
    """

    name: str
    owner: ParameterOwner
    specification: ParameterSpec


@dataclass(frozen=True)
class ParameterRegistry:
    """Store the ordered public parameter partition shared by all backends.

    Entry order follows :attr:`HybridModel.parameter_names`; it is not
    alphabetized by the registry.  Use :meth:`from_hybrid_model` for canonical
    construction so that exact-name, fixed-parameter, and model-domain checks
    are applied.
    """

    entries: tuple[ParameterEntry, ...]

    @classmethod
    def from_hybrid_model(
        cls, hybrid_model: HybridModel, specifications: Mapping[str, ParameterSpec]
    ) -> ParameterRegistry:
        """Build the exact registry declared by a hybrid model.

        The specification keys must equal the hybrid-model keys exactly.  Every
        parameter named by ``required_fixed_parameter_names`` must be fixed,
        and each prior support must satisfy any declared
        :class:`ParameterDomain`.  Returned entries preserve the hybrid model's
        public order and component ownership.
        """
        groups: tuple[tuple[ParameterOwner, tuple[str, ...]], ...] = (
            ("physical", hybrid_model.physical_parameter_names),
            ("measurement", hybrid_model.measurement_parameter_names),
            ("linear_design", hybrid_model.linear_design_parameter_names),
        )
        owners = {name: owner for owner, names in groups for name in names}
        hybrid_model_names = hybrid_model.parameter_names
        if (actual := set(specifications)) != (expected := set(hybrid_model_names)):
            raise ValueError(
                "parameter specifications must match the hybrid model exactly: "
                f"missing={sorted(expected - actual)}, "
                f"unknown={sorted(actual - expected)}"
            )

        required_fixed = hybrid_model.required_fixed_parameter_names
        sampled_required_fixed = [
            name for name in required_fixed if specifications[name].kind != "fixed"
        ]
        if sampled_required_fixed:
            raise ValueError(
                "structurally unidentifiable likelihood parameters "
                f"{sampled_required_fixed} must be fixed"
            )

        domains: dict[str, ParameterDomain] = hybrid_model.parameter_domains
        unknown_domains = set(domains) - expected
        if unknown_domains:
            raise ValueError(
                f"hybrid model declares domains for unknown parameters: {sorted(unknown_domains)}"
            )
        for name, domain in domains.items():
            domain.validate(name, specifications[name])

        return cls(
            tuple(
                ParameterEntry(name, owners[name], specifications[name])
                for name in hybrid_model_names
            )
        )

    @property
    def parameter_names(self) -> tuple[str, ...]:
        """Return all public hybrid-model names in canonical evaluation order."""
        return tuple(entry.name for entry in self.entries)

    @property
    def sampled_names(self) -> tuple[str, ...]:
        """Return non-fixed names in their canonical likelihood order."""
        return tuple(
            entry.name for entry in self.entries if entry.specification.kind != "fixed"
        )

    @property
    def fixed_values(self) -> dict[str, float]:
        """Return fixed likelihood values keyed by their public names."""
        return {
            entry.name: float(entry.specification.value)
            for entry in self.entries
            if entry.specification.kind == "fixed"
        }

    @property
    def owner_by_name(self) -> dict[str, str]:
        """Map each public parameter name to its consuming model component."""
        return {entry.name: entry.owner for entry in self.entries}

    def sample_base_prior(self, key: jax.Array) -> dict[str, jax.Array]:
        """Draw one joint base-prior sample, including fixed values.

        Covariance support is not imposed here.
        """
        parameters = {
            name: jnp.asarray(value, dtype=jnp.float64)
            for name, value in self.fixed_values.items()
        }
        for entry, distribution in _iter_prior_distributions(
            self.entries, backend="numpyro"
        ):
            key, sample_key = jax.random.split(key)
            parameters[entry.name] = distribution.sample(sample_key)

        return parameters

    def count_valid_covariance_draws(
        self, physical_model: TwoComponentTimingModel, *, num_draws: int, seed: int
    ) -> int:
        """Count base-prior draws satisfying numerical torque-covariance support.

        The registry and physical model must describe the same configuration.
        Evaluates covariance only and returns a Python integer.
        """

        def valid_draw(key: jax.Array) -> Bool[Array, ""]:
            parameters = self.sample_base_prior(key)
            return physical_model.torque_covariance_is_valid(parameters)

        keys = jax.random.split(jax.random.key(seed), num_draws)
        valid = jax.jit(jax.vmap(valid_draw))(keys)

        return int(jnp.sum(valid))

    def make_numpyro_model(
        self,
        hybrid_model: HybridModel,
        *,
        reparameterization: SamplingBoundsConfig | None = None,
    ) -> Callable[[], None]:
        """Return the NumPyro model consumed by NUTS.

        Each sampled entry becomes a NumPyro sample site named by its exact
        likelihood coordinate.  Fixed values are inserted into the parameter
        mapping as JAX float64 scalars without creating sample sites. The
        likelihood is registered once as the ``log_likelihood`` factor.
        The model's ``_psrspin_sampled_param_names`` records registry order
        for NUTS checkpoint compatibility checks.

        With ``reparameterization``, one uniform or log-uniform parameter is
        drawn last, within the intersection of its expression bounds and base
        interval. An auxiliary factor adds ``log(w)``, where ``w`` is the
        retained base-prior mass, preserving the joint base-prior density on
        that interval. The caller must ensure the bounds cover every
        covariance-valid value in the base support; coverage is not verified.

        Empty or nonfinite intersected intervals receive negative infinity.
        Their sample site uses the base interval solely to keep the rejected
        calculation defined. The hybrid likelihood independently rejects
        covariances outside numerical PSD support, including when the supplied
        bounds are looser than that support.
        """
        if hybrid_model.parameter_names != self.parameter_names:
            raise ValueError("registry and hybrid-model parameter orders differ")

        import numpyro

        entries = self.entries
        sampled_names = self.sampled_names
        if reparameterization is not None:
            entries_by_name = {entry.name: entry for entry in entries}
            sampling_entry = entries_by_name[reparameterization.parameter]
            prior = sampling_entry.specification

            match prior:
                case UniformParameterSpec() | LogUniformParameterSpec():
                    symbols = {
                        name: sympy.Symbol(name, real=True)
                        for name in self.parameter_names
                    }
                    bound_param_names, eval_bounds = reparameterization.compile_bounds(
                        symbols, prior
                    )
                    prior_low, prior_upp = prior.low, prior.high
                    entries = tuple(
                        entry for entry in entries if entry.name != sampling_entry.name
                    ) + (sampling_entry,)

                case FixedParameterSpec():
                    raise ValueError(
                        f"cannot reparameterize fixed parameter {sampling_entry.name}"
                    )
                case _:
                    assert_never(prior)

        def model() -> None:
            """Sample public coordinates and add prior and likelihood factors."""
            parameters = {
                name: jnp.asarray(value, dtype=jnp.float64)
                for name, value in self.fixed_values.items()
            }
            for entry, base_distribution in _iter_prior_distributions(
                entries, backend="numpyro"
            ):
                bounded = (reparameterization is not None) and (
                    entry.name == reparameterization.parameter
                )
                distribution = base_distribution
                if bounded:
                    lower, upper = eval_bounds(
                        *(parameters[name] for name in bound_param_names)
                    )
                    lower = jnp.maximum(lower, prior_low)
                    upper = jnp.minimum(upper, prior_upp)
                    interval_valid = (
                        jnp.isfinite(lower) & jnp.isfinite(upper) & (lower < upper)
                    )
                    sample_lower = jnp.where(interval_valid, lower, prior_low)
                    sample_upper = jnp.where(interval_valid, upper, prior_upp)

                    distribution = type(base_distribution)(
                        low=sample_lower, high=sample_upper
                    )

                value = numpyro.sample(entry.name, distribution)
                parameters[entry.name] = value
                if bounded:
                    log_mass = base_distribution.log_prob(
                        value
                    ) - distribution.log_prob(value)
                    numpyro.factor(
                        "__psrspin_sampling_bounds",
                        jnp.where(interval_valid, log_mass, -jnp.inf),
                    )

            numpyro.factor(
                "log_likelihood",
                jnp.asarray(hybrid_model.log_likelihood(parameters), dtype=jnp.float64),
            )

        # NUTS checkpoint compatibility reads metadata attached to the callable.
        model._psrspin_sampled_param_names = sampled_names  # type: ignore[attr-defined]
        return model

    def make_jaxns_model(self, hybrid_model: HybridModel) -> jaxnsModel:
        if hybrid_model.parameter_names != self.parameter_names:
            raise ValueError("registry and hybrid-model parameter orders differ")

        return jaxnsModel(partial(_jaxns_prior_model, self, _JaxnsModel(hybrid_model)))


class _JaxnsModel:
    """Carry the hybrid likelihood through JAXNS checkpoints using cloudpickle."""

    def __init__(self, hybrid_model: HybridModel):
        self.hybrid_model = hybrid_model

    def log_likelihood(self, parameters: Mapping[str, Scalar]) -> Scalar:
        return jnp.asarray(
            self.hybrid_model.log_likelihood(parameters), dtype=jnp.float64
        )

    def __getstate__(self) -> bytes:
        """Serialize the hybrid model with cloudpickle."""
        import cloudpickle

        return cloudpickle.dumps(self.hybrid_model)

    def __setstate__(self, state: bytes) -> None:
        """Restore the hybrid model from its serialized state."""
        import cloudpickle

        self.hybrid_model = cloudpickle.loads(state)


def _jaxns_prior_model(registry: ParameterRegistry, model: _JaxnsModel) -> Scalar:
    from jaxns.priors import Prior

    parameters = {}
    for name, value in registry.fixed_values.items():
        parameters[name] = jnp.asarray(value, dtype=jnp.float64)
    for entry, distribution in _iter_prior_distributions(
        registry.entries, backend="jaxns"
    ):
        parameters[entry.name] = Prior(distribution, name=entry.name).realise()

    return model.log_likelihood(parameters)


def _iter_prior_distributions(
    entries: Iterable[ParameterEntry], backend: Literal["numpyro", "jaxns"]
) -> Iterable[tuple[ParameterEntry, NumPyroDistribution | TFPDistribution]]:
    match backend:
        case "numpyro":
            import numpyro.distributions as dist

            for entry in entries:
                spec = entry.specification
                if spec.kind == "fixed":
                    continue
                match spec:
                    case UniformParameterSpec(low=low, high=high):
                        distribution = dist.Uniform(low, high)
                    case LogUniformParameterSpec(low=low, high=high):
                        distribution = dist.LogUniform(low, high)
                    case _:
                        assert_never(spec)
                yield entry, distribution

        case "jaxns":
            import tensorflow_probability.substrates.jax as tfp

            tfpd = tfp.distributions
            for entry in entries:
                spec = entry.specification
                if spec.kind == "fixed":
                    continue
                match spec:
                    case UniformParameterSpec(low=low, high=high):
                        distribution = tfpd.Uniform(
                            jnp.asarray(low, dtype=jnp.float64),
                            jnp.asarray(high, dtype=jnp.float64),
                        )
                    case LogUniformParameterSpec(low=low, high=high):
                        distribution = tfpd.TransformedDistribution(
                            distribution=tfpd.Uniform(jnp.log(low), jnp.log(high)),
                            bijector=tfp.bijectors.Exp(),
                        )
                    case _:
                        assert_never(spec)
                yield entry, distribution

        case _:
            assert_never(backend)


__all__ = [
    "FixedParameterSpec",
    "LogUniformParameterSpec",
    "ParameterDomain",
    "ParameterEntry",
    "ParameterRegistry",
    "ParameterSpec",
    "UniformParameterSpec",
    "match_parameter_pattern",
]
