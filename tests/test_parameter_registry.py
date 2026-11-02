import jax
import jax.numpy as jnp
import numpy as np
import pytest
from pydantic import TypeAdapter, ValidationError

from psrspin.parameters import (
    FixedParameterSpec,
    LogUniformParameterSpec,
    ParameterDomain,
    ParameterRegistry,
    ParameterSpec,
    UniformParameterSpec,
    match_parameter_pattern,
)


@pytest.mark.parametrize("pattern", ["*_efac", "J1234+5678_A_efac"])
def test_parameter_pattern_returns_the_matching_declaration_key(pattern):
    assert (
        match_parameter_pattern("J1234+5678_A_efac", iter(("*_log10_ecorr", pattern)))
        == pattern
    )


@pytest.mark.parametrize("patterns", [(), ("*_EFAC",), ("J1234",)])
def test_parameter_pattern_requires_a_case_sensitive_whole_name_match(patterns):
    name = "J1234+5678_A_efac"
    with pytest.raises(ValueError, match="no parameter pattern matches") as error:
        match_parameter_pattern(name, patterns)
    assert repr(name) in str(error.value)


@pytest.mark.parametrize("reverse", [False, True])
def test_exact_parameter_pattern_has_no_precedence_over_a_wildcard(reverse):
    name = "J1234+5678_A_efac"
    patterns = [name, "*_efac"]
    if reverse:
        patterns.reverse()
    with pytest.raises(ValueError, match="multiple parameter patterns match") as error:
        match_parameter_pattern(name, patterns)
    for pattern in patterns:
        assert repr(pattern) in str(error.value)


class _HybridModel:
    physical_parameter_names = ("tau", "lag")
    measurement_parameter_names = ("efac",)
    linear_design_parameter_names = ("log10_A",)
    parameter_names = (
        *physical_parameter_names,
        *measurement_parameter_names,
        *linear_design_parameter_names,
    )
    required_fixed_parameter_names = ()
    parameter_domains = {
        "tau": ParameterDomain(low=0.0, low_inclusive=False),
        "efac": ParameterDomain(low=0.0, low_inclusive=False),
    }

    def log_likelihood(self, parameters):
        return -0.5 * sum(jnp.asarray(value) ** 2 for value in parameters.values())


def _specifications():
    return {
        "tau": LogUniformParameterSpec(low=1.0, high=100.0),
        "lag": UniformParameterSpec(low=-0.1, high=0.1),
        "efac": FixedParameterSpec(value=1.0),
        "log10_A": UniformParameterSpec(low=-20.0, high=-10.0),
    }


def test_registry_preserves_exact_hybrid_model_ownership_and_prior_order():
    registry = ParameterRegistry.from_hybrid_model(_HybridModel(), _specifications())

    assert registry.parameter_names == ("tau", "lag", "efac", "log10_A")
    assert registry.sampled_names == ("tau", "lag", "log10_A")
    assert dict(registry.fixed_values) == {"efac": 1.0}
    assert registry.owner_by_name == {
        "tau": "physical",
        "lag": "physical",
        "efac": "measurement",
        "log10_A": "linear_design",
    }


def test_registry_rejects_missing_and_unknown_specifications():
    missing = _specifications()
    missing.pop("tau")
    with pytest.raises(ValueError, match="missing=.*tau"):
        ParameterRegistry.from_hybrid_model(_HybridModel(), missing)

    with pytest.raises(ValueError, match="unknown=.*extra"):
        ParameterRegistry.from_hybrid_model(
            _HybridModel(),
            {**_specifications(), "extra": FixedParameterSpec(value=0.0)},
        )


@pytest.mark.parametrize(
    ("constructor", "kind", "fields"),
    [
        (FixedParameterSpec, "fixed", {"value": 1}),
        (UniformParameterSpec, "uniform", {"low": -1, "high": 2}),
        (LogUniformParameterSpec, "log_uniform", {"low": 1, "high": 100}),
    ],
)
def test_prior_constructor_defaults_preserve_explicit_raw_discriminators(
    constructor, kind, fields
):
    adapter = TypeAdapter(ParameterSpec)
    specification = constructor(**fields)
    declaration = {"kind": kind, **fields}

    assert specification.model_dump() == declaration
    assert adapter.validate_python(declaration) == specification
    with pytest.raises(ValidationError, match="union_tag_not_found"):
        adapter.validate_python(fields)
    with pytest.raises(ValidationError, match="literal_error"):
        constructor(kind="unsupported", **fields)
    with pytest.raises(ValidationError, match="union_tag_invalid"):
        adapter.validate_python({**declaration, "kind": "unsupported"})
    with pytest.raises(ValidationError, match="frozen_instance"):
        specification.kind = "unsupported"

    for field in fields:
        missing = {name: value for name, value in declaration.items() if name != field}
        with pytest.raises(ValidationError, match="missing"):
            constructor(**missing)
        with pytest.raises(ValidationError, match="missing"):
            adapter.validate_python(missing)
        for invalid in (True, "1.0", None, np.nan, np.inf, -np.inf):
            payload = {**declaration, field: invalid}
            with pytest.raises(ValidationError):
                constructor(**payload)
            with pytest.raises(ValidationError):
                adapter.validate_python(payload)

    extra_field = "low" if kind == "fixed" else "value"
    for extra in (extra_field, "unknown"):
        payload = {**declaration, extra: None}
        with pytest.raises(ValidationError, match="extra_forbidden"):
            constructor(**payload)
        with pytest.raises(ValidationError, match="extra_forbidden"):
            adapter.validate_python(payload)


@pytest.mark.parametrize(
    ("constructor", "kind", "low", "high", "message"),
    [
        (UniformParameterSpec, "uniform", 1.0, 1.0, "low must be less than high"),
        (UniformParameterSpec, "uniform", 2.0, 1.0, "low must be less than high"),
        (
            LogUniformParameterSpec,
            "log_uniform",
            1.0,
            1.0,
            "low must be less than high",
        ),
        (
            LogUniformParameterSpec,
            "log_uniform",
            2.0,
            1.0,
            "low must be less than high",
        ),
        (LogUniformParameterSpec, "log_uniform", 0.0, 1.0, "low > 0"),
        (LogUniformParameterSpec, "log_uniform", -1.0, 1.0, "low > 0"),
    ],
)
def test_prior_support_validation_is_shared_by_constructors_and_parsing(
    constructor, kind, low, high, message
):
    with pytest.raises(ValidationError, match=message):
        constructor(low=low, high=high)
    with pytest.raises(ValidationError, match=message):
        TypeAdapter(ParameterSpec).validate_python(
            {"kind": kind, "low": low, "high": high}
        )


def test_registry_rejects_priors_outside_model_domains():
    specifications = _specifications()
    specifications["tau"] = UniformParameterSpec(low=0.0, high=10.0)
    with pytest.raises(ValueError, match=r"tau.*> 0.0"):
        ParameterRegistry.from_hybrid_model(_HybridModel(), specifications)

    specifications = _specifications()
    specifications["efac"] = FixedParameterSpec(value=0.0)
    with pytest.raises(ValueError, match=r"efac.*> 0.0"):
        ParameterRegistry.from_hybrid_model(_HybridModel(), specifications)


def test_registry_requires_declared_unidentifiable_parameters_to_be_fixed():
    hybrid_model = _HybridModel()
    hybrid_model.required_fixed_parameter_names = ("lag",)

    with pytest.raises(ValueError, match=r"unidentifiable.*lag.*fixed"):
        ParameterRegistry.from_hybrid_model(hybrid_model, _specifications())

    specifications = _specifications()
    specifications["lag"] = FixedParameterSpec(value=0.03)
    registry = ParameterRegistry.from_hybrid_model(hybrid_model, specifications)
    assert registry.fixed_values["lag"] == pytest.approx(0.03)


def test_registry_numpyro_model_injects_fixed_values_without_duplicate_theta():
    handlers = pytest.importorskip("numpyro.handlers")
    dist = pytest.importorskip("numpyro.distributions")
    registry = ParameterRegistry.from_hybrid_model(_HybridModel(), _specifications())
    model = registry.make_numpyro_model(_HybridModel())
    trace = handlers.trace(
        handlers.seed(
            handlers.substitute(
                model,
                data={"tau": 2.0, "lag": 0.03, "log10_A": -14.0},
            ),
            rng_seed=0,
        )
    ).get_trace()

    assert "efac" not in trace
    assert model._psrspin_sampled_param_names == ("tau", "lag", "log10_A")
    assert "theta" not in trace
    assert tuple(trace) == ("tau", "lag", "log10_A", "log_likelihood")
    for name, prior_type, low, high in (
        ("tau", dist.LogUniform, 1.0, 100.0),
        ("lag", dist.Uniform, -0.1, 0.1),
        ("log10_A", dist.Uniform, -20.0, -10.0),
    ):
        prior = trace[name]["fn"]
        assert isinstance(prior, prior_type)
        assert float(prior.low) == low
        assert float(prior.high) == high
    expected = -0.5 * (2.0**2 + 0.03**2 + 1.0**2 + (-14.0) ** 2)
    np.testing.assert_allclose(
        trace["log_likelihood"]["fn"].log_factor, expected, rtol=1.0e-14
    )


def test_base_prior_draws_preserve_fixed_values_and_independent_declared_measures():
    registry = ParameterRegistry.from_hybrid_model(_HybridModel(), _specifications())
    keys = jax.random.split(jax.random.key(41), 4096)
    draws = jax.jit(jax.vmap(registry.sample_base_prior))(keys)

    assert set(draws) == set(registry.parameter_names)
    np.testing.assert_array_equal(draws["efac"], np.ones(keys.shape[0]))
    unit_draws = np.column_stack(
        [
            np.log(draws["tau"]) / np.log(100.0),
            (draws["lag"] + 0.1) / 0.2,
            (draws["log10_A"] + 20.0) / 10.0,
        ]
    )
    assert np.all((0.0 <= unit_draws) & (unit_draws <= 1.0))
    np.testing.assert_allclose(unit_draws.mean(axis=0), 0.5, atol=0.02, rtol=0.0)
    np.testing.assert_allclose(
        np.corrcoef(unit_draws, rowvar=False), np.eye(3), atol=0.06, rtol=0.0
    )
