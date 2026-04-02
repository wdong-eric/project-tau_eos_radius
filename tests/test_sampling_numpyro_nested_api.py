import arviz as az
import numpy as np
import numpyro
import numpyro.distributions as dist
import numpyro.contrib.nested_sampling as nested_sampling
import pytest

from timkf.sampling import run_numpyro_model_nested
from timkf.sampling.nested import draw_from_nested_results, load_nested_results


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


def test_run_numpyro_model_nested_saves_raw_results(monkeypatch, tmp_path):
    captured = {}

    class _FakeResults:
        log_Z_mean = 1.5
        log_Z_uncert = 0.2
        ESS = 42.0
        H_mean = 3.0
        total_num_samples = 123
        total_num_likelihood_evaluations = 456

    class _FakeNestedSampler:
        def __init__(self, model_fn, *, constructor_kwargs=None, termination_kwargs=None):
            self._results = _FakeResults()

        def run(self, *args, **kwargs):
            return None

        def print_summary(self):
            return None

        def get_samples(self, *args, **kwargs):
            return {"theta": np.zeros((1, 4), dtype=np.float64)}

    def _fake_save_results(results, save_file):
        captured["results"] = results
        captured["save_file"] = save_file

    monkeypatch.setattr(nested_sampling, "NestedSampler", _FakeNestedSampler)
    import jaxns.utils as jaxns_utils

    monkeypatch.setattr(jaxns_utils, "save_results", _fake_save_results)

    target = tmp_path / "nested_results.json"
    out = run_numpyro_model_nested(
        lambda: None,
        num_samples=4,
        seed=0,
        results_path=str(target),
    )

    assert isinstance(out, az.InferenceData)
    assert captured["results"] is not None
    assert captured["save_file"] == str(target)
    assert out.attrs["nested_results_path"] == str(target)
    assert out.attrs["log_z_mean"] == pytest.approx(1.5)
    assert out.attrs["log_z_uncert"] == pytest.approx(0.2)
    assert out.attrs["ess"] == pytest.approx(42.0)
    assert out.attrs["information"] == pytest.approx(3.0)
    assert out.attrs["total_num_samples"] == 123
    assert out.attrs["total_num_likelihood_evaluations"] == 456


def test_load_nested_results_delegates_to_jaxns(monkeypatch, tmp_path):
    captured = {}

    def _fake_load_results(save_file):
        captured["save_file"] = save_file
        return {"ok": True}

    import jaxns.utils as jaxns_utils

    monkeypatch.setattr(jaxns_utils, "load_results", _fake_load_results)

    target = tmp_path / "ns_results.json"
    out = load_nested_results(str(target))

    assert out == {"ok": True}
    assert captured["save_file"] == str(target)


def test_draw_from_nested_results_resamples_saved_weighted_samples(monkeypatch, tmp_path):
    class _FakeResults:
        samples = {"theta": np.arange(6, dtype=np.float64)}
        log_dp_mean = np.zeros(6, dtype=np.float64)

    captured = {}

    def _fake_load_results(save_file):
        captured["save_file"] = save_file
        return _FakeResults()

    def _fake_resample(key, samples, log_weights, S=None, replace=True):
        captured["samples"] = samples
        captured["log_weights"] = log_weights
        captured["S"] = S
        captured["replace"] = replace
        return {"theta": np.asarray([1.0, 2.0, 3.0], dtype=np.float64)}

    import jaxns.utils as jaxns_utils

    monkeypatch.setattr(jaxns_utils, "load_results", _fake_load_results)
    monkeypatch.setattr(jaxns_utils, "resample", _fake_resample)

    target = tmp_path / "ns_results.json"
    out = draw_from_nested_results(str(target), num_samples=3, seed=0)

    assert captured["save_file"] == str(target)
    assert captured["S"] == 3
    assert captured["replace"] is True
    assert tuple(out["theta"].shape) == (1, 3)
