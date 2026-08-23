"""Define exact likelihood-coordinate priors and parameter ownership.

The canonical runtime does not rename parameters or hide transformations in a
sampler-specific vector.  :class:`ParameterRegistry` instead preserves the
likelihood's ordered public names, assigns each name to one model component,
and records either one proper scalar prior or one fixed value.  The resulting
registry constructs the same NumPyro model for NUTS and local jaxns.
"""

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
    """Declare one proper scalar prior or fixed likelihood-coordinate value.

    ``uniform`` uses bounds in the parameter's native likelihood coordinate.
    ``log_uniform`` also returns that native positive value to the likelihood,
    but assigns a density uniform in its logarithm.  ``fixed`` injects its
    value without creating a sampler site.

    Examples
    --------
    >>> ParameterSpec("uniform", low=-0.1, high=0.1)
    ParameterSpec(kind='uniform', low=-0.1, high=0.1, value=None)
    >>> ParameterSpec("log_uniform", low=1.0, high=100.0)
    ParameterSpec(kind='log_uniform', low=1.0, high=100.0, value=None)
    >>> ParameterSpec("fixed", value=0.0)
    ParameterSpec(kind='fixed', low=None, high=None, value=0.0)
    """

    kind: PriorKind
    low: float | None = None
    high: float | None = None
    value: float | None = None

    def __post_init__(self) -> None:
        """Reject incomplete or invalid prior declarations."""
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
        if self.kind in {"uniform", "log_uniform"}:
            if not self.low < self.high:
                raise ValueError("prior bounds must satisfy low < high")
            if self.kind == "log_uniform" and self.low <= 0.0:
                raise ValueError("log_uniform requires low > 0")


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
    ...     "tau", ParameterSpec("log_uniform", low=1.0, high=100.0)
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
        >>> domain.validate("efac", ParameterSpec("fixed", value=0.0))
        Traceback (most recent call last):
        ...
        ValueError: efac requires its prior support to be > 0.0
        """
        if specification.kind == "fixed":
            values = (specification.value,)
        else:
            values = (specification.low, specification.high)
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
    """Bind one parameter declaration to its unique likelihood collaborator.

    ``owner`` identifies the physical state model, measurement-noise adapter,
    or marginalized linear model that consumes the value.  Canonical entries
    are produced by :meth:`ParameterRegistry.from_likelihood`.

    Examples
    --------
    >>> entry = ParameterEntry(
    ...     "tau", "physical", ParameterSpec("fixed", value=1.0)
    ... )
    >>> entry.name, entry.owner, entry.specification.kind
    ('tau', 'physical', 'fixed')
    """

    name: str
    owner: Literal["physical", "measurement", "linear_model"]
    specification: ParameterSpec


@dataclass(frozen=True)
class ParameterRegistry:
    """Store the ordered public parameter partition shared by all backends.

    Entry order follows :attr:`HybridLikelihood.parameter_names`; it is not
    alphabetized by the registry.  Use :meth:`from_likelihood` for canonical
    construction so that exact-name, fixed-parameter, and model-domain checks
    are applied.

    Examples
    --------
    >>> entry = ParameterEntry(
    ...     "tau", "physical", ParameterSpec("fixed", value=10.0)
    ... )
    >>> registry = ParameterRegistry((entry,))
    >>> registry.parameter_names, registry.fixed_values
    (('tau',), {'tau': 10.0})
    """

    entries: tuple[ParameterEntry, ...]

    @classmethod
    def from_likelihood(
        cls,
        likelihood: HybridLikelihood,
        specifications: Mapping[str, ParameterSpec],
    ) -> ParameterRegistry:
        """Build the exact registry declared by a hybrid likelihood.

        The specification keys must equal the likelihood keys exactly.  Every
        parameter named by ``required_fixed_parameter_names`` must be fixed,
        and each prior support must satisfy any declared
        :class:`ParameterDomain`.  Returned entries preserve the likelihood's
        public order and component ownership.

        Examples
        --------
        A lightweight stand-in declares the complete parameter contract supplied
        by :class:`HybridLikelihood`:

        >>> from types import SimpleNamespace
        >>> likelihood = SimpleNamespace(
        ...     physical_parameter_names=("tau",),
        ...     measurement_parameter_names=("efac",),
        ...     linear_model_parameter_names=(),
        ...     parameter_names=("tau", "efac"),
        ...     required_fixed_parameter_names=(),
        ...     parameter_domains={
        ...         "tau": ParameterDomain(low=0.0, low_inclusive=False)
        ...     },
        ... )
        >>> specifications = {
        ...     "tau": ParameterSpec("log_uniform", low=1.0, high=100.0),
        ...     "efac": ParameterSpec("fixed", value=1.0),
        ... }
        >>> registry = ParameterRegistry.from_likelihood(
        ...     likelihood, specifications
        ... )
        >>> registry.owner_by_name
        {'tau': 'physical', 'efac': 'measurement'}
        """
        groups = (
            ("physical", likelihood.physical_parameter_names),
            ("measurement", likelihood.measurement_parameter_names),
            ("linear_model", likelihood.linear_model_parameter_names),
        )
        owners = {name: owner for owner, names in groups for name in names}
        likelihood_names = likelihood.parameter_names
        expected = set(likelihood_names)
        actual = set(specifications)
        if actual != expected:
            raise ValueError(
                "parameter specifications must match the likelihood exactly: "
                f"missing={sorted(expected - actual)}, "
                f"unknown={sorted(actual - expected)}"
            )

        required_fixed = likelihood.required_fixed_parameter_names
        sampled_required_fixed = [
            name for name in required_fixed if specifications[name].kind != "fixed"
        ]
        if sampled_required_fixed:
            raise ValueError(
                "structurally unidentifiable likelihood parameters "
                f"{sampled_required_fixed} must be fixed"
            )

        domains: dict[str, ParameterDomain] = likelihood.parameter_domains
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
        """Return all public likelihood names in canonical evaluation order."""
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

    def draw_initial_values(self, rng: np.random.Generator) -> dict[str, np.float64]:
        """Draw native-coordinate initial values for sampled parameters.

        Uniform declarations are drawn linearly.  Log-uniform declarations are
        drawn uniformly in log space and exponentiated before being returned.
        Fixed entries are omitted because the NumPyro model injects them
        directly.

        Examples
        --------
        >>> registry = ParameterRegistry(
        ...     (
        ...         ParameterEntry(
        ...             "scale",
        ...             "physical",
        ...             ParameterSpec("log_uniform", low=1.0, high=10.0),
        ...         ),
        ...         ParameterEntry(
        ...             "offset",
        ...             "physical",
        ...             ParameterSpec("fixed", value=0.0),
        ...         ),
        ...     )
        ... )
        >>> values = registry.draw_initial_values(np.random.default_rng(7))
        >>> tuple(values)
        ('scale',)
        >>> bool(1.0 <= values["scale"] <= 10.0)
        True
        """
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
        """Return the one NumPyro model consumed by NUTS and local jaxns.

        Each sampled entry becomes a NumPyro sample site named by its exact
        likelihood coordinate.  Fixed values are inserted into the parameter
        mapping as JAX float64 scalars.  The supplied likelihood value is then
        registered once as the ``log_likelihood`` factor.  The returned model
        also exposes ``_psrspin_sampled_param_names`` so sampler results retain
        registry order.

        Schematic example
        -----------------
        With ``tau`` sampled and ``lag`` fixed, tracing the returned model has
        the following immediate sample-site names:

        .. code-block:: python

            model = registry.make_numpyro_model(likelihood)
            trace = handlers.trace(handlers.seed(model, 0)).get_trace()
            sorted(
                name for name, site in trace.items() if site["type"] == "sample"
            )
            # ['log_likelihood', 'tau']

        ``lag`` is nevertheless present in the mapping passed to
        ``likelihood``; it is not itself a NumPyro sample site.
        """
        if likelihood.parameter_names != self.parameter_names:
            raise ValueError("registry and likelihood parameter orders differ")

        import numpyro
        import numpyro.distributions as dist

        entries = self.entries
        sampled_names = self.sampled_names

        def model():
            """Sample registry priors and add the likelihood factor to a trace."""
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
        """Return JSON-ready ordered prior and ownership records.

        Examples
        --------
        >>> registry = ParameterRegistry(
        ...     (
        ...         ParameterEntry(
        ...             "tau",
        ...             "physical",
        ...             ParameterSpec("uniform", low=1.0, high=2.0),
        ...         ),
        ...     )
        ... )
        >>> registry.metadata()
        [{'name': 'tau', 'owner': 'physical', 'kind': 'uniform', 'low': 1.0, 'high': 2.0}]
        """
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
        """Return the SHA-256 identity of ordered registry metadata.

        The fingerprint binds names, owners, prior kinds, and supplied scalar
        values.  It does not independently hash the likelihood implementation.

        Examples
        --------
        >>> entry = ParameterEntry(
        ...     "tau", "physical", ParameterSpec("fixed", value=1.0)
        ... )
        >>> registry = ParameterRegistry((entry,))
        >>> len(registry.fingerprint)
        64
        >>> registry.fingerprint == ParameterRegistry((entry,)).fingerprint
        True
        """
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
