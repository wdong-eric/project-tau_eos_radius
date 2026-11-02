import pickle
from dataclasses import replace
from pathlib import Path

import arviz as az
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import tensorflow_probability.substrates.jax as tfp
from jaxns.checkpoint import CheckpointManager
from jaxns.model import Model
from jaxns.priors import Prior
from jaxns.results import NestedSamplerResults

from psrspin.inference import nested as nested_mod
from psrspin.inference import run_jaxns_model
from psrspin.inference.nested import draw_from_nested_results, load_nested_results


def _toy_model():
    theta = Prior(
        tfp.distributions.Normal(jnp.float64(0), jnp.float64(1)), name="theta"
    ).realise()
    return -0.5 * theta**2


@pytest.fixture(scope="module")
def native_run(tmp_path_factory):
    output = tmp_path_factory.mktemp("native-jaxns")
    model = Model(_toy_model)
    settings = dict(
        root_alloc_degree_per_dim=64,
        allocation_target="uniform",
        dlogz=0.001,
        logz_uncertainty=0.07,
        seed=0,
        checkpoint_every_s=0.001,
        progress_bar=False,
    )
    idata = run_jaxns_model(model, 1024, output_dir=output, **settings)
    results = load_nested_results(output / "ns_results.pkl")
    return model, settings, output, idata, results


def test_native_run_preserves_evidence_and_physical_posterior(native_run, tmp_path):
    """Normal prior times exp(-theta²/2) has Z=1/sqrt(2), variance=1/2."""
    _, settings, output, idata, results = native_run
    assert (output / "nested_checkpoint" / "CHECKPOINT").is_file()
    assert idata.attrs["backend"] == "jaxns"
    assert idata.attrs["converged"] == 1
    assert idata.attrs["termination_reason"] == 0
    assert idata.attrs["log_z_uncert"] <= settings["logz_uncertainty"]
    assert abs(idata.attrs["log_z_mean"] + 0.5 * np.log(2)) < max(
        0.08, 4 * idata.attrs["log_z_uncert"]
    )
    theta = np.asarray(results.X_samples.to_dict()["theta"])
    weights = np.exp(np.asarray(results.log_dp))
    weights /= weights.sum()
    assert abs(np.sum(weights * theta)) < 0.2
    assert abs(np.sum(weights * theta**2) - 0.5) < 0.2
    # The conventional information has a positive sign in v3.
    expected_information = np.sum(weights * np.asarray(results.log_L)) - float(
        results.log_Z_mean
    )
    assert idata.attrs["information"] == pytest.approx(expected_information)
    assert idata.attrs["ess"] == pytest.approx(float(results.ess))
    assert idata.posterior["theta"].shape == (1, 1024)
    idata.to_netcdf(tmp_path / "samples.nc")
    restored = az.from_netcdf(tmp_path / "samples.nc")
    try:
        assert restored.attrs == idata.attrs
        np.testing.assert_array_equal(
            restored.posterior["theta"], idata.posterior["theta"]
        )
    finally:
        restored.close()


def test_completed_results_are_reused_without_sampling_or_rewriting(
    native_run, monkeypatch
):
    model, settings, output, idata, _ = native_run
    result_path = output / "ns_results.pkl"
    original = result_path.read_bytes(), result_path.stat().st_mtime_ns

    def unexpected_call(*args, **kwargs):
        pytest.fail("Completed results must bypass sampling and result publication")

    monkeypatch.setattr(nested_mod, "_run_jaxns_model", unexpected_call)
    monkeypatch.setattr(NestedSamplerResults, "save", unexpected_call)
    replay = run_jaxns_model(model, 1024, output_dir=output, **settings)
    assert (result_path.read_bytes(), result_path.stat().st_mtime_ns) == original
    assert replay.attrs == idata.attrs
    np.testing.assert_array_equal(replay.posterior["theta"], idata.posterior["theta"])


def test_native_checkpoint_continues_after_interruption(monkeypatch, tmp_path):
    model = Model(_toy_model)
    settings = dict(
        root_alloc_degree_per_dim=16,
        allocation_target="uniform",
        dlogz=0.001,
        logz_uncertainty=0.03,
        seed=7,
        checkpoint_every_s=0.001,
        progress_bar=False,
    )
    output = tmp_path / "resumed"
    counts = []

    def interrupt_after_checkpoint(manager, state):
        manager.save(state)
        counts.append(int(state.num_samples))
        assert float(state.expected_log_Z_uncert) > settings["logz_uncertainty"]
        raise KeyboardInterrupt("interrupt after a committed depth")

    with monkeypatch.context() as patch:
        patch.setattr(CheckpointManager, "maybe_save", interrupt_after_checkpoint)
        with pytest.raises(KeyboardInterrupt, match="committed depth"):
            run_jaxns_model(model, 32, output_dir=output, **settings)
    assert counts
    assert (output / "nested_checkpoint" / "CHECKPOINT").is_file()
    assert not (output / "ns_results.pkl").exists()

    resumed = run_jaxns_model(model, 32, output_dir=output, **settings)
    fresh = run_jaxns_model(model, 32, output_dir=tmp_path / "fresh", **settings)
    assert resumed.attrs["total_num_samples"] > counts[0]
    assert resumed.attrs == fresh.attrs
    resumed_raw = load_nested_results(output / "ns_results.pkl")
    fresh_raw = load_nested_results(tmp_path / "fresh" / "ns_results.pkl")
    np.testing.assert_array_equal(resumed_raw.log_L, fresh_raw.log_L)
    np.testing.assert_array_equal(resumed_raw.log_dp, fresh_raw.log_dp)
    np.testing.assert_array_equal(resumed.posterior["theta"], fresh.posterior["theta"])


@pytest.mark.parametrize(
    "uncertainty,reason,expected", [(0.07, 0, 1), (0.08, 0, 0), (0.06, 1, 0)]
)
def test_convergence_requires_precision_target_and_no_hard_stop(
    native_run, tmp_path, uncertainty, reason, expected
):
    model, settings, _, _, results = native_run
    replace(
        results,
        log_Z_uncert=jnp.asarray(uncertainty),
        termination_reason=jnp.asarray(reason),
    ).save(str(tmp_path / "ns_results.pkl"))
    idata = run_jaxns_model(model, 4, output_dir=tmp_path, **settings)
    assert idata.attrs["converged"] == expected


def test_failed_result_write_does_not_publish_partial_pickle(
    native_run, monkeypatch, tmp_path
):
    model, settings, output, _, _ = native_run
    # Load actual native state through its checkpoint API; keep the sampler out
    # of this filesystem-failure check.
    with CheckpointManager(
        output / "nested_checkpoint", cadence_seconds=1.0
    ) as manager:
        state = manager.load()
    assert state is not None
    monkeypatch.setattr(nested_mod, "_run_jaxns_model", lambda *args, **kwargs: state)

    def partial_save(self, filename):
        Path(filename).write_bytes(b"partial pickle")
        raise OSError("simulated write failure")

    monkeypatch.setattr(NestedSamplerResults, "save", partial_save)
    with pytest.raises(OSError, match="simulated write failure"):
        run_jaxns_model(model, 4, output_dir=tmp_path, **settings)
    assert not (tmp_path / "ns_results.pkl").exists()
    assert not list(tmp_path.glob(".ns_results.*.tmp.pkl"))


def test_result_loader_rejects_wrong_object_and_corrupt_pickle(tmp_path):
    path = tmp_path / "ns_results.pkl"
    path.write_bytes(pickle.dumps({"not": "native results"}))
    with pytest.raises(TypeError, match="Expected a NestedSamplerResults"):
        load_nested_results(path)
    path.write_bytes(b"not a pickle")
    with pytest.raises(pickle.UnpicklingError):
        load_nested_results(path)


def test_resampling_preserves_names_values_and_chain_axis(native_run):
    _, _, _, _, results = native_run
    expected = results.resample(37, key=jax.random.PRNGKey(4)).X_samples.to_dict()
    plain = draw_from_nested_results(
        results, num_samples=37, seed=4, group_by_chain=False
    )
    grouped = draw_from_nested_results(results, num_samples=37, seed=4)
    assert isinstance(grouped, dict)
    assert set(grouped) == set(expected)
    for name in expected:
        np.testing.assert_array_equal(plain[name], expected[name])
        np.testing.assert_array_equal(grouped[name], expected[name][None, ...])
