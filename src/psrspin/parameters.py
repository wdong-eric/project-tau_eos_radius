"""Define exact likelihood-coordinate priors and parameter ownership.

The canonical runtime does not rename parameters or hide transformations in a
sampler-specific vector.  :class:`ParameterRegistry` instead preserves the
hybrid model's ordered public names, assigns each name to one model component,
and records either one proper scalar prior or one fixed value. The physical
``Q_xitot`` prior is conditional on ``Q_c`` and ``ratio``. The registry
constructs NumPyro and native JAXNS models with the same priors and likelihood.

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

import jax.numpy as jnp
from jaxns.model import Model as jaxnsModel
from pydantic import BaseModel, ConfigDict, Field, StrictFloat, model_validator

if TYPE_CHECKING:
    from psrspin.hybrid import HybridModel
    from psrspin.statespace._shapes import Scalar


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

    Examples
    --------
    >>> specification = FixedParameterSpec(value=0.0)
    >>> specification.kind, specification.value
    ('fixed', 0.0)
    """

    kind: Literal["fixed"] = "fixed"
    value: StrictFloat


class UniformParameterSpec(_BoundedParameterSpec):
    """Declare a uniform density in the native likelihood coordinate.

    The finite bounds must satisfy ``low < high``. The sampled native value
    is passed directly to the likelihood.

    Examples
    --------
    >>> specification = UniformParameterSpec(low=-0.1, high=0.1)
    >>> specification.kind, specification.low, specification.high
    ('uniform', -0.1, 0.1)
    """

    kind: Literal["uniform"] = "uniform"


class LogUniformParameterSpec(_BoundedParameterSpec):
    """Declare a density uniform in the logarithm of a positive native value.

    The finite bounds must satisfy ``0 < low < high``. The registry passes
    the sampled positive value to the likelihood in its native coordinate;
    it does not replace the parameter with a logarithmic coordinate.

    Examples
    --------
    >>> specification = LogUniformParameterSpec(low=1.0, high=100.0)
    >>> specification.kind, specification.low, specification.high
    ('log_uniform', 1.0, 100.0)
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
    fixed value, against these bounds before sampling begins.

    Examples
    --------
    ``tau`` can be declared strictly positive while leaving its upper extent
    unconstrained:

    >>> positive = ParameterDomain(low=0.0, low_inclusive=False)
    >>> positive.validate(
    ...     "tau", LogUniformParameterSpec(low=1.0, high=100.0)
    ... ) is None
    True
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

    Examples
    --------
    >>> entry = ParameterEntry(
    ...     "tau", "physical", FixedParameterSpec(value=1.0)
    ... )
    >>> entry.name, entry.owner, entry.specification.kind
    ('tau', 'physical', 'fixed')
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

    Examples
    --------
    >>> entry = ParameterEntry(
    ...     "tau", "physical", FixedParameterSpec(value=10.0)
    ... )
    >>> registry = ParameterRegistry((entry,))
    >>> registry.parameter_names, registry.fixed_values
    (('tau',), {'tau': 10.0})
    """

    entries: tuple[ParameterEntry, ...]

    @classmethod
    def from_hybrid_model(
        cls,
        hybrid_model: HybridModel,
        specifications: Mapping[str, ParameterSpec],
    ) -> ParameterRegistry:
        """Build the exact registry declared by a hybrid model.

        The specification keys must equal the hybrid-model keys exactly.  Every
        parameter named by ``required_fixed_parameter_names`` must be fixed,
        and each prior support must satisfy any declared
        :class:`ParameterDomain`.  Returned entries preserve the hybrid model's
        public order and component ownership.

        Physical ``Q_xitot`` is fixed or log-uniform. When sampled, its lower
        bound is ``max(low, Q_c / (1 + ratio)**2)``, ensuring ``Q_xis >= 0``.
        The declared parent supports must leave a nonempty conditional interval,
        or satisfy the fixed total, throughout their full extent.

        Examples
        --------
        A lightweight stand-in declares the complete parameter contract supplied
        by :class:`HybridModel`:

        >>> from types import SimpleNamespace
        >>> hybrid_model = SimpleNamespace(
        ...     physical_parameter_names=("tau",),
        ...     measurement_parameter_names=("efac",),
        ...     linear_design_parameter_names=(),
        ...     parameter_names=("tau", "efac"),
        ...     required_fixed_parameter_names=(),
        ...     parameter_domains={
        ...         "tau": ParameterDomain(low=0.0, low_inclusive=False)
        ...     },
        ... )
        >>> specifications = {
        ...     "tau": LogUniformParameterSpec(
        ...         low=1.0, high=100.0
        ...     ),
        ...     "efac": FixedParameterSpec(value=1.0),
        ... }
        >>> registry = ParameterRegistry.from_hybrid_model(
        ...     hybrid_model, specifications
        ... )
        >>> registry.owner_by_name
        {'tau': 'physical', 'efac': 'measurement'}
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

        if owners.get("Q_xitot") == "physical":
            if specifications["Q_xitot"].kind not in ("fixed", "log_uniform"):
                raise ValueError(
                    "physical Q_xitot must be fixed or log_uniform, got "
                    f"{specifications['Q_xitot'].kind}"
                )
            ratio_spec = specifications["ratio"]
            qc_spec = specifications["Q_c"]
            ratio_min = (
                ratio_spec.low if ratio_spec.kind != "fixed" else ratio_spec.value
            )
            qc_max = qc_spec.high if qc_spec.kind != "fixed" else qc_spec.value
            required_qxitot = qc_max / (1.0 + ratio_min) ** 2

            qxitot_spec = specifications["Q_xitot"]
            if (
                qxitot_spec.kind == "log_uniform"
                and required_qxitot >= qxitot_spec.high
            ) or (qxitot_spec.kind == "fixed" and required_qxitot > qxitot_spec.value):
                raise ValueError(
                    "Q_xitot support is incompatible with Q_xis >= 0; "
                    f"maximum required crust torque strength is {required_qxitot}"
                )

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

    def make_numpyro_model(self, hybrid_model: HybridModel) -> Callable[[], None]:
        """Return the NumPyro model consumed by NUTS.

        Each sampled entry becomes a NumPyro sample site named by its exact
        likelihood coordinate.  Fixed values are inserted into the parameter
        mapping as JAX float64 scalars.  The supplied likelihood value is then
        registered once as the ``log_likelihood`` factor.  The returned model
        also exposes ``_psrspin_sampled_param_names`` in registry order for NUTS
        checkpoint compatibility checks.

        A sampled physical ``Q_xitot`` uses a normalized log-uniform prior
        conditional on ``Q_c`` and ``ratio``, preserving their marginal priors.

        Schematic example
        -----------------
        With ``tau`` sampled and ``lag`` fixed, tracing the returned model has
        the following immediate sample-site names:

        .. code-block:: python

            model = registry.make_numpyro_model(hybrid_model)
            trace = handlers.trace(handlers.seed(model, 0)).get_trace()
            sorted(
                name for name, site in trace.items() if site["type"] == "sample"
            )
            # ['log_likelihood', 'tau']

        ``lag`` is nevertheless present in the mapping passed to
        ``hybrid_model``; it is not itself a NumPyro sample site.
        """
        if hybrid_model.parameter_names != self.parameter_names:
            raise ValueError("registry and hybrid-model parameter orders differ")

        import numpyro
        import numpyro.distributions as dist

        # Evaluate both parents before their conditional total-noise draw.
        entries = sorted(
            self.entries,
            key=lambda entry: entry.owner == "physical" and entry.name == "Q_xitot",
        )
        sampled_names = self.sampled_names

        def model() -> None:
            """Sample registry priors and add the likelihood factor to a trace."""
            parameters = {}
            for entry in entries:
                spec = entry.specification
                match spec:
                    case FixedParameterSpec(value=value):
                        parameters[entry.name] = jnp.asarray(value, dtype=jnp.float64)
                        continue
                    case UniformParameterSpec(low=low, high=high):
                        distribution = dist.Uniform(low, high)
                    case LogUniformParameterSpec(low=low, high=high):
                        if entry.owner == "physical" and entry.name == "Q_xitot":
                            conditional_low = _conditional_lower_bound_qxitot(
                                low, parameters["Q_c"], parameters["ratio"]
                            )
                            distribution = dist.LogUniform(conditional_low, high)
                        else:
                            distribution = dist.LogUniform(low, high)
                    case _:
                        assert_never(spec)
                parameters[entry.name] = numpyro.sample(entry.name, distribution)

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
        # Evaluate both parents before their conditional total-noise draw.
        entries = sorted(
            self.entries,
            key=lambda entry: entry.owner == "physical" and entry.name == "Q_xitot",
        )
        likelihood = _JaxnsLikelihood(hybrid_model)
        return jaxnsModel(partial(_jaxns_prior_model, entries, likelihood))


class _JaxnsLikelihood:
    """Wrap a hybrid model's log-likelihood, providing pickling using cloudpickle for serialization closure functions (e.g., `discovery.signals::makenoise_measurement.<locals>.getnoise`)."""

    def __init__(self, hybrid_model: HybridModel):
        self.hybrid_model = hybrid_model

    def __call__(self, parameters: Mapping[str, Scalar]) -> Scalar:
        return jnp.asarray(
            self.hybrid_model.log_likelihood(parameters), dtype=jnp.float64
        )

    def __getstate__(self) -> bytes:
        """Pickle the hybrid model for jaxns checkpoint serialization/restoration."""
        import cloudpickle

        return cloudpickle.dumps(self.hybrid_model)

    def __setstate__(self, state: bytes) -> None:
        """Unpickle the hybrid model for jaxns checkpoint serialization/restoration."""
        import cloudpickle

        self.hybrid_model = cloudpickle.loads(state)


def _jaxns_prior_model(
    entries: list[ParameterEntry], likelihood: _JaxnsLikelihood
) -> Scalar:
    import tensorflow_probability.substrates.jax as tfp
    from jaxns.priors import Prior

    tfpd = tfp.distributions
    parameters = {}
    for entry in entries:
        spec = entry.specification
        match spec:
            case FixedParameterSpec(value=value):
                parameters[entry.name] = jnp.asarray(value, dtype=jnp.float64)
                continue
            case UniformParameterSpec(low=low, high=high):
                distribution = tfpd.Uniform(
                    jnp.asarray(low, dtype=jnp.float64),
                    jnp.asarray(high, dtype=jnp.float64),
                )
            case LogUniformParameterSpec(low=low, high=high):
                effective_low: Scalar = low
                if entry.owner == "physical" and entry.name == "Q_xitot":
                    effective_low = _conditional_lower_bound_qxitot(
                        low, parameters["Q_c"], parameters["ratio"]
                    )
                distribution = tfpd.TransformedDistribution(
                    distribution=tfpd.Uniform(jnp.log(effective_low), jnp.log(high)),
                    bijector=tfp.bijectors.Exp(),
                )
            case _:
                assert_never(spec)
        parameters[entry.name] = Prior(distribution, name=entry.name).realise()

    return jnp.asarray(likelihood(parameters), dtype=jnp.float64)


def _conditional_lower_bound_qxitot(
    unconditional_low: float, q_c: Scalar, ratio: Scalar
) -> Scalar:
    """Return the minimum Q_xitot consistent with Q_xis >= 0."""
    x_c = 1.0 / (1.0 + ratio)
    return jnp.maximum(unconditional_low, q_c * x_c**2)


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
