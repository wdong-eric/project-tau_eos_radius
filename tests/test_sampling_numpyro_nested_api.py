import arviz as az
import numpy as np
import numpyro
import numpyro.distributions as dist
import numpyro.contrib.nested_sampling as nested_sampling

from timkf.sampling import run_numpyro_model_nested


def test_run_numpyro_model_nested_smoke():
    def model():
        theta = numpyro.sample("theta", dist.Normal(0.0, 1.0))
        numpyro.factor("ll", -0.5 * theta**2)

    out = run_numpyro_model_nested(
        model,
        num_samples=8,
        seed=0,
        constructor_kwargs={"max_samples": 500},
        termination_kwargs={"dlogZ": 0.1},
    )

    assert isinstance(out, az.InferenceData)
    assert out.attrs.get("backend") == "numpyro_nested"
    theta = np.asarray(out.posterior["theta"])
    assert theta.shape == (1, 8)
    assert np.isfinite(theta).all()


def test_run_numpyro_model_nested_defaults_verbose_true(monkeypatch):
    captured = {}

    class _FakeNestedSampler:
        def __init__(self, model_fn, *, constructor_kwargs=None, termination_kwargs=None):
            captured["constructor_kwargs"] = constructor_kwargs
            captured["termination_kwargs"] = termination_kwargs

        def run(self, *args, **kwargs):
            return None

        def print_summary(self):
            return None

        def get_samples(self, *args, **kwargs):
            return {"theta": np.zeros((1, 4), dtype=np.float64)}

    monkeypatch.setattr(nested_sampling, "NestedSampler", _FakeNestedSampler)

    out = run_numpyro_model_nested(
        lambda: None,
        num_samples=4,
        seed=0,
        constructor_kwargs={"max_samples": 10},
    )

    assert isinstance(out, az.InferenceData)
    assert captured["constructor_kwargs"]["verbose"] is True
    assert captured["constructor_kwargs"]["max_samples"] == 10
