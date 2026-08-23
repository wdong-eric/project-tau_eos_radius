import jax.numpy as jnp
import numpy as np
import pytest

from psrspin.parameters import ParameterDomain, ParameterRegistry, ParameterSpec


class _Likelihood:
    physical_parameter_names = ("tau", "lag")
    measurement_parameter_names = ("efac",)
    linear_model_parameter_names = ("log10_A",)
    parameter_names = (
        *physical_parameter_names,
        *measurement_parameter_names,
        *linear_model_parameter_names,
    )
    required_fixed_parameter_names = ()
    parameter_domains = {
        "tau": ParameterDomain(low=0.0, low_inclusive=False),
        "efac": ParameterDomain(low=0.0, low_inclusive=False),
    }

    def __call__(self, parameters):
        return -0.5 * sum(jnp.asarray(value) ** 2 for value in parameters.values())


def _specifications():
    return {
        "tau": ParameterSpec("log_uniform", low=1.0, high=100.0),
        "lag": ParameterSpec("uniform", low=-0.1, high=0.1),
        "efac": ParameterSpec("fixed", value=1.0),
        "log10_A": ParameterSpec("uniform", low=-20.0, high=-10.0),
    }


def test_registry_preserves_exact_likelihood_ownership_and_prior_metadata():
    registry = ParameterRegistry.from_likelihood(_Likelihood(), _specifications())

    assert registry.parameter_names == ("tau", "lag", "efac", "log10_A")
    assert registry.sampled_names == ("tau", "lag", "log10_A")
    assert dict(registry.fixed_values) == {"efac": 1.0}
    assert registry.owner_by_name["log10_A"] == "linear_model"
    assert [record["owner"] for record in registry.metadata()] == [
        "physical",
        "physical",
        "measurement",
        "linear_model",
    ]


def test_registry_rejects_missing_and_unknown_specifications():
    missing = _specifications()
    missing.pop("tau")
    with pytest.raises(ValueError, match="missing=.*tau"):
        ParameterRegistry.from_likelihood(_Likelihood(), missing)

    with pytest.raises(ValueError, match="unknown=.*extra"):
        ParameterRegistry.from_likelihood(
            _Likelihood(),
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
        ParameterRegistry.from_likelihood(_Likelihood(), specifications)

    specifications = _specifications()
    specifications["efac"] = ParameterSpec("fixed", value=0.0)
    with pytest.raises(ValueError, match=r"efac.*> 0.0"):
        ParameterRegistry.from_likelihood(_Likelihood(), specifications)


def test_registry_requires_declared_unidentifiable_parameters_to_be_fixed():
    likelihood = _Likelihood()
    likelihood.required_fixed_parameter_names = ("lag",)

    with pytest.raises(ValueError, match=r"unidentifiable.*lag.*fixed"):
        ParameterRegistry.from_likelihood(likelihood, _specifications())

    specifications = _specifications()
    specifications["lag"] = ParameterSpec("fixed", value=0.03)
    registry = ParameterRegistry.from_likelihood(likelihood, specifications)
    assert registry.fixed_values["lag"] == pytest.approx(0.03)


def test_registry_numpyro_model_injects_fixed_values_without_duplicate_theta():
    handlers = pytest.importorskip("numpyro.handlers")
    registry = ParameterRegistry.from_likelihood(_Likelihood(), _specifications())
    model = registry.make_numpyro_model(_Likelihood())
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


def test_registry_draws_initial_values_only_for_sampled_parameters():
    registry = ParameterRegistry.from_likelihood(_Likelihood(), _specifications())
    values = registry.draw_initial_values(np.random.default_rng(12))

    assert set(values) == {"tau", "lag", "log10_A"}
    assert 1.0 <= values["tau"] <= 100.0
    assert -20.0 <= values["log10_A"] <= -10.0
    assert len(registry.fingerprint) == 64
