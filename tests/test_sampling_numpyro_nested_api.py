from pathlib import Path
from types import SimpleNamespace

import arviz as az
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest

from psrspin.sampling import nested as nested_mod
from psrspin.sampling import run_numpyro_model_nested
from psrspin.sampling.nested import (
    draw_from_nested_results,
    load_nested_checkpoint,
    load_nested_results,
)


def _toy_model():
    theta = numpyro.sample("theta", dist.Normal(0.0, 1.0))
    numpyro.factor("ll", -0.5 * theta**2)


def test_default_nested_devices_uses_single_cpu_device():
    cpu0 = SimpleNamespace(platform="cpu")
    cpu1 = SimpleNamespace(platform="cpu")

    out = nested_mod._default_nested_devices((cpu0, cpu1))

    assert out == (cpu0,)


def test_default_nested_devices_prefers_all_visible_gpus():
    cpu0 = SimpleNamespace(platform="cpu")
    gpu0 = SimpleNamespace(platform="gpu")
    gpu1 = SimpleNamespace(platform="gpu")

    out = nested_mod._default_nested_devices((cpu0, gpu0, gpu1))

    assert out == (gpu0, gpu1)


def test_save_nested_checkpoint_preserves_existing_file_on_failed_temp_save(
    monkeypatch, tmp_path
):
    checkpoint_path = tmp_path / "nested_checkpoint.json"
    checkpoint_path.write_text("previous checkpoint")

    def _partial_failed_save(_checkpoint, save_file):
        save_path = tmp_path / save_file
        save_path.write_text("partial checkpoint")
        raise RuntimeError("simulated failed checkpoint write")

    monkeypatch.setattr(nested_mod, "save_pytree", _partial_failed_save)

    with pytest.raises(RuntimeError, match="simulated failed checkpoint write"):
        nested_mod._save_nested_checkpoint("new checkpoint", checkpoint_path)

    assert checkpoint_path.read_text() == "previous checkpoint"
    assert list(tmp_path.glob(f".{checkpoint_path.name}.*.tmp")) == []


def test_save_nested_results_preserves_existing_file_on_failed_temp_save(
    monkeypatch, tmp_path
):
    results_path = tmp_path / "nested_results.json"
    results_path.write_text("previous results")

    def _partial_failed_save(_results, save_file):
        Path(save_file).write_text("partial results")
        raise RuntimeError("simulated failed results write")

    monkeypatch.setattr(nested_mod, "save_results", _partial_failed_save)

    with pytest.raises(RuntimeError, match="simulated failed results write"):
        nested_mod._save_nested_results("new results", results_path)

    assert results_path.read_text() == "previous results"
    assert list(tmp_path.glob(f".{results_path.stem}.*.tmp.json")) == []


def test_run_numpyro_model_nested_smoke_creates_results_and_checkpoint(tmp_path):
    results_path = tmp_path / "nested_results.json"

    out = run_numpyro_model_nested(
        _toy_model,
        num_samples=8,
        seed=0,
        constructor_kwargs={"max_samples": 500},
        termination_kwargs={"dlogZ": 0.1},
        results_path=str(results_path),
        checkpoint_every=20,
    )

    checkpoint_path = results_path.with_name("nested_checkpoint.json")
    assert isinstance(out, az.InferenceData)
    assert out.attrs["backend"] == "numpyro_nested"
    assert out.attrs["nested_results_path"] == str(results_path)
    assert out.attrs["nested_checkpoint_path"] == str(checkpoint_path)
    assert out.attrs["nested_resumed_from_checkpoint"] == 0
    assert checkpoint_path.exists()
    assert results_path.exists()
    assert out.attrs["posterior_resample_count"] == 8
    assert out.attrs["posterior_resample_count_source"] == "num_samples"
    assert out.attrs["information"] >= 0.0
    assert out.attrs["termination_reason"] & 4
    assert not out.attrs["termination_reason"] & 1
    assert out.attrs["converged"] == 1
    theta = np.asarray(out.posterior["theta"])
    assert theta.shape == (1, 8)
    assert np.isfinite(theta).all()

    netcdf_path = tmp_path / "samples.nc"
    out.to_netcdf(netcdf_path)
    assert netcdf_path.exists()


def test_run_numpyro_model_nested_resumes_from_checkpoint(monkeypatch, tmp_path):
    checkpoint_path = tmp_path / "nested_checkpoint.json"
    resumed_results_path = tmp_path / "resumed_results.json"
    fresh_results_path = tmp_path / "fresh_results.json"

    real_save_checkpoint = nested_mod._save_nested_checkpoint
    interrupted = {"raised": False}

    def _interrupt_after_first_running_checkpoint(checkpoint, path):
        real_save_checkpoint(checkpoint, path)
        if not interrupted["raised"] and checkpoint.metadata.phase != "complete":
            interrupted["raised"] = True
            raise RuntimeError("interrupt after checkpoint")

    monkeypatch.setattr(
        nested_mod,
        "_save_nested_checkpoint",
        _interrupt_after_first_running_checkpoint,
    )

    with pytest.raises(RuntimeError, match="interrupt after checkpoint"):
        run_numpyro_model_nested(
            _toy_model,
            num_samples=8,
            seed=0,
            constructor_kwargs={"max_samples": 500},
            termination_kwargs={"dlogZ": 0.1},
            results_path=str(resumed_results_path),
            checkpoint_path=str(checkpoint_path),
            checkpoint_every=20,
        )

    assert checkpoint_path.exists()
    monkeypatch.setattr(nested_mod, "_save_nested_checkpoint", real_save_checkpoint)

    resumed = run_numpyro_model_nested(
        _toy_model,
        num_samples=8,
        seed=0,
        constructor_kwargs={"max_samples": 500},
        termination_kwargs={"dlogZ": 0.1},
        results_path=str(resumed_results_path),
        checkpoint_path=str(checkpoint_path),
        checkpoint_every=20,
    )
    fresh = run_numpyro_model_nested(
        _toy_model,
        num_samples=8,
        seed=0,
        constructor_kwargs={"max_samples": 500},
        termination_kwargs={"dlogZ": 0.1},
        results_path=str(fresh_results_path),
        checkpoint_path=str(tmp_path / "fresh_checkpoint.json"),
        checkpoint_every=20,
    )

    assert resumed.attrs["nested_resumed_from_checkpoint"] == 1
    assert resumed.attrs["total_num_samples"] == fresh.attrs["total_num_samples"]
    assert resumed.attrs["log_z_mean"] == pytest.approx(fresh.attrs["log_z_mean"])
    assert resumed.attrs["log_z_uncert"] == pytest.approx(fresh.attrs["log_z_uncert"])
    np.testing.assert_allclose(
        np.asarray(resumed.posterior["theta"]),
        np.asarray(fresh.posterior["theta"]),
    )


def test_completed_checkpoint_reuses_saved_results_json(monkeypatch, tmp_path):
    checkpoint_path = tmp_path / "nested_checkpoint.json"
    results_path = tmp_path / "nested_results.json"

    run_numpyro_model_nested(
        _toy_model,
        num_samples=8,
        seed=0,
        constructor_kwargs={"max_samples": 500},
        termination_kwargs={"dlogZ": 0.1},
        results_path=str(results_path),
        checkpoint_path=str(checkpoint_path),
        checkpoint_every=20,
    )
    saved_results = load_nested_results(str(results_path))
    nested_mod._save_nested_results(
        saved_results._replace(termination_reason=np.asarray(5, dtype=np.int32)),
        results_path,
    )

    real_load_results = nested_mod.load_results
    captured = {}

    def _capturing_load_results(save_file):
        captured["save_file"] = save_file
        return real_load_results(save_file)

    def _unexpected_save_results(*args, **kwargs):
        raise AssertionError("save_results should not run when reusing saved results")

    monkeypatch.setattr(nested_mod, "load_results", _capturing_load_results)
    monkeypatch.setattr(nested_mod, "save_results", _unexpected_save_results)

    rerun = run_numpyro_model_nested(
        _toy_model,
        num_samples=8,
        seed=0,
        constructor_kwargs={"max_samples": 500},
        termination_kwargs={"dlogZ": 0.1},
        results_path=str(results_path),
        checkpoint_path=str(checkpoint_path),
        checkpoint_every=20,
    )

    assert captured["save_file"] == str(results_path)
    assert rerun.attrs["nested_resumed_from_checkpoint"] == 1
    assert rerun.attrs["termination_reason"] == 5
    assert rerun.attrs["converged"] == 1


def test_checkpoint_compatibility_ignores_verbose(tmp_path):
    checkpoint_path = tmp_path / "nested_checkpoint.json"
    results_path = tmp_path / "nested_results.json"

    first = run_numpyro_model_nested(
        _toy_model,
        num_samples=4,
        seed=0,
        constructor_kwargs={"max_samples": 500, "verbose": False},
        termination_kwargs={"dlogZ": 0.1},
        results_path=str(results_path),
        checkpoint_path=str(checkpoint_path),
        checkpoint_every=20,
    )
    second = run_numpyro_model_nested(
        _toy_model,
        num_samples=4,
        seed=0,
        constructor_kwargs={"max_samples": 500, "verbose": True},
        termination_kwargs={"dlogZ": 0.1},
        results_path=str(results_path),
        checkpoint_path=str(checkpoint_path),
        checkpoint_every=20,
    )

    assert first.attrs["nested_resumed_from_checkpoint"] == 0
    assert second.attrs["nested_resumed_from_checkpoint"] == 1


def test_checkpoint_rejects_mismatched_supplied_run_identity(tmp_path):
    checkpoint_path = tmp_path / "nested_checkpoint.json"
    results_path = tmp_path / "nested_results.json"

    run_numpyro_model_nested(
        _toy_model,
        num_samples=4,
        seed=0,
        constructor_kwargs={"max_samples": 500, "verbose": False},
        termination_kwargs={"dlogZ": 0.1},
        results_path=str(results_path),
        checkpoint_path=str(checkpoint_path),
        checkpoint_every=20,
        run_identity="run-a",
    )

    with pytest.raises(ValueError, match="Incompatible checkpoint run identity"):
        run_numpyro_model_nested(
            _toy_model,
            num_samples=4,
            seed=0,
            constructor_kwargs={"max_samples": 500, "verbose": False},
            termination_kwargs={"dlogZ": 0.1},
            results_path=str(results_path),
            checkpoint_path=str(checkpoint_path),
            checkpoint_every=20,
            run_identity="run-b",
        )


def test_checkpoint_records_matching_run_identity(tmp_path):
    checkpoint_path = tmp_path / "nested_checkpoint.json"
    results_path = tmp_path / "nested_results.json"

    out = run_numpyro_model_nested(
        _toy_model,
        num_samples=4,
        seed=0,
        constructor_kwargs={"max_samples": 500, "verbose": False},
        termination_kwargs={"dlogZ": 0.1},
        results_path=str(results_path),
        checkpoint_path=str(checkpoint_path),
        checkpoint_every=20,
        run_identity="run-a",
    )

    checkpoint = load_nested_checkpoint(str(checkpoint_path))
    assert checkpoint.metadata.run_identity == "run-a"
    assert out.attrs["run_identity"] == "run-a"


def test_run_numpyro_model_nested_rejects_incompatible_checkpoint(tmp_path):
    checkpoint_path = tmp_path / "nested_checkpoint.json"

    run_numpyro_model_nested(
        _toy_model,
        num_samples=4,
        seed=0,
        constructor_kwargs={"max_samples": 500},
        termination_kwargs={"dlogZ": 0.1},
        results_path=str(tmp_path / "nested_results.json"),
        checkpoint_path=str(checkpoint_path),
        checkpoint_every=20,
    )

    with pytest.raises(ValueError, match="Incompatible checkpoint seed"):
        run_numpyro_model_nested(
            _toy_model,
            num_samples=4,
            seed=1,
            constructor_kwargs={"max_samples": 500},
            termination_kwargs={"dlogZ": 0.1},
            results_path=str(tmp_path / "nested_results.json"),
            checkpoint_path=str(checkpoint_path),
            checkpoint_every=20,
        )


def test_load_nested_checkpoint_round_trips(tmp_path):
    checkpoint_path = tmp_path / "nested_checkpoint.json"

    run_numpyro_model_nested(
        _toy_model,
        num_samples=4,
        seed=0,
        constructor_kwargs={"max_samples": 500},
        termination_kwargs={"dlogZ": 0.1},
        results_path=str(tmp_path / "nested_results.json"),
        checkpoint_path=str(checkpoint_path),
        checkpoint_every=20,
    )

    checkpoint = load_nested_checkpoint(str(checkpoint_path))

    assert checkpoint.metadata.schema_version >= 1
    assert checkpoint.metadata.phase == "complete"
    assert checkpoint.metadata.seed == 0


def test_load_nested_results_delegates_to_jaxns(monkeypatch, tmp_path):
    captured = {}

    def _fake_load_results(save_file):
        captured["save_file"] = save_file
        return {"ok": True}

    monkeypatch.setattr(nested_mod, "load_results", _fake_load_results)

    target = tmp_path / "ns_results.json"
    out = load_nested_results(str(target))

    assert out == {"ok": True}
    assert captured["save_file"] == str(target)


def test_load_nested_results_rejects_unreadable_partial_file(tmp_path):
    target = tmp_path / "partial_results.json"
    target.write_text('{"partial":')

    with pytest.raises(ValueError, match="incomplete or corrupted"):
        load_nested_results(str(target))


def test_resolve_posterior_resample_count_from_ess():
    count, source = nested_mod._resolve_posterior_resample_count(
        posterior_resample_count="ess",
        num_samples=None,
        ess=7.6,
    )

    assert count == 8
    assert source == "ess"


def test_resolve_posterior_resample_count_rejects_bad_ess():
    with pytest.raises(ValueError, match="ESS"):
        nested_mod._resolve_posterior_resample_count(
            posterior_resample_count="ess",
            num_samples=None,
            ess=np.nan,
        )


def test_resolve_posterior_resample_count_uses_legacy_num_samples():
    count, source = nested_mod._resolve_posterior_resample_count(
        posterior_resample_count=None,
        num_samples=12,
        ess=4.0,
    )

    assert count == 12
    assert source == "num_samples"


def test_draw_from_nested_results_resamples_saved_weighted_samples(
    monkeypatch
):
    class _FakeResults:
        samples = {"theta": np.arange(6, dtype=np.float64)}
        log_dp_mean = np.zeros(6, dtype=np.float64)

    captured = {}

    def _fake_resample(key, samples, log_weights, S=None, replace=True):
        captured["samples"] = samples
        captured["log_weights"] = log_weights
        captured["S"] = S
        captured["replace"] = replace
        return {"theta": np.asarray([1.0, 2.0, 3.0], dtype=np.float64)}

    monkeypatch.setattr(nested_mod, "resample", _fake_resample)

    results = _FakeResults()
    out = draw_from_nested_results(results, num_samples=3, seed=0)

    assert captured["S"] == 3
    assert captured["replace"] is True
    assert tuple(out["theta"].shape) == (1, 3)
