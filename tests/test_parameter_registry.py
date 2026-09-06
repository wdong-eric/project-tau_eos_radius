import jax.numpy as jnp
import numpy as np
import pytest

from psrspin.parameters import (
    ParameterDomain,
    ParameterRegistry,
    ParameterSpec,
    match_parameter_pattern,
)


@pytest.mark.parametrize("pattern", ["*_efac", "J1234+5678_A_efac"])
def test_parameter_pattern_returns_the_matching_declaration_key(pattern):
    assert match_parameter_pattern(
        "J1234+5678_A_efac", iter(("*_log10_ecorr", pattern))
    ) == pattern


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
        "tau": ParameterSpec("log_uniform", low=1.0, high=100.0),
        "lag": ParameterSpec("uniform", low=-0.1, high=0.1),
        "efac": ParameterSpec("fixed", value=1.0),
        "log10_A": ParameterSpec("uniform", low=-20.0, high=-10.0),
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
            {**_specifications(), "extra": ParameterSpec("fixed", value=0.0)},
        )


def test_parameter_spec_rejects_incomplete_or_invalid_distributions():
    with pytest.raises(ValueError, match="requires exactly"):
        ParameterSpec("uniform", low=0.0)
    with pytest.raises(ValueError, match="low < high"):
        ParameterSpec("uniform", low=1.0, high=1.0)
    with pytest.raises(ValueError, match="low > 0"):
        ParameterSpec("log_uniform", low=0.0, high=1.0)


def test_registry_rejects_priors_outside_model_domains():
    specifications = _specifications()
    specifications["tau"] = ParameterSpec("uniform", low=0.0, high=10.0)
    with pytest.raises(ValueError, match=r"tau.*> 0.0"):
        ParameterRegistry.from_hybrid_model(_HybridModel(), specifications)

    specifications = _specifications()
    specifications["efac"] = ParameterSpec("fixed", value=0.0)
    with pytest.raises(ValueError, match=r"efac.*> 0.0"):
        ParameterRegistry.from_hybrid_model(_HybridModel(), specifications)


def test_registry_requires_declared_unidentifiable_parameters_to_be_fixed():
    hybrid_model = _HybridModel()
    hybrid_model.required_fixed_parameter_names = ("lag",)

    with pytest.raises(ValueError, match=r"unidentifiable.*lag.*fixed"):
        ParameterRegistry.from_hybrid_model(hybrid_model, _specifications())

    specifications = _specifications()
    specifications["lag"] = ParameterSpec("fixed", value=0.03)
    registry = ParameterRegistry.from_hybrid_model(hybrid_model, specifications)
    assert registry.fixed_values["lag"] == pytest.approx(0.03)


def test_registry_numpyro_model_injects_fixed_values_without_duplicate_theta():
    handlers = pytest.importorskip("numpyro.handlers")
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
    assert np.isfinite(np.asarray(trace["log_likelihood"]["fn"].log_factor))
