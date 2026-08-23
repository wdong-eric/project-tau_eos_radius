import json
import tomllib
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import arviz as az
import jax
import numpy as np
import pytest

from psrspin.config import RunConfig, UniformParameterConfig, load_run_config
from psrspin.runtime import (
    assemble_runtime,
    build_runtime,
    load_timing_dataset,
    run_configured_runtime,
)

PINT_DATA = Path(__file__).parent / "data" / "pint"


def _parameter(kind="fixed", **values):
    return {"kind": kind, **values}


def _config(**overrides):
    parameters = {
        "tau": _parameter("log_uniform", low=1.0e3, high=1.0e7),
        "lag": _parameter(value=0.0),
        "delta_omgc_dot": _parameter(value=0.0),
        "ratio": _parameter(value=0.25),
        "Q_xitot": _parameter(value=1.0e-26),
        "p_xic": _parameter(value=0.4),
        "delta_phic_0": _parameter(value=0.0),
        "delta_omgc_0": _parameter(value=0.0),
        "delta_lag_0": _parameter(value=0.0),
        "J1234+5678_A_efac": _parameter(value=1.0),
        "J1234+5678_B_efac": _parameter(value=1.0),
        "J1234+5678_A_log10_t2equad": _parameter(value=-7.0),
        "J1234+5678_B_log10_t2equad": _parameter(value=-7.0),
        "J1234+5678_A_log10_ecorr": _parameter(value=-7.0),
        "J1234+5678_B_log10_ecorr": _parameter(value=-7.0),
        "J1234+5678_dmGP_gamma": _parameter(value=4.0),
        "J1234+5678_dmGP_log10_A": _parameter(value=-14.0),
    }
    payload = {
        "schema_version": 1,
        "input": {
            "kind": "pint",
            "parfile": PINT_DATA / "binary_bt.par",
            "timfile": PINT_DATA / "binary_bt.tim",
            "ephem": "builtin",
            "include_bipm": False,
            "bipm_version": None,
            "planets": False,
            "backend_flag": "be",
            "allow_reduced_precision": True,
        },
        "measurement": {
            "equad_convention": "t2equad",
            "ecorr_convention": "enterprise_false_singletons",
        },
        "physical": {"kind": "two_component"},
        "linear_components": {
            "n_dm_fourier_modes": 1,
            "n_chromatic_fourier_modes": 0,
            "n_achromatic_robustness_fourier_modes": 0,
            "timing_prior": {
                "labels": ["A1"],
                "units": ["1 / (Hz lsec)"],
                "covariance": [[1.0e-12]],
            },
        },
        "parameters": parameters,
        "sampler": {
            "backend": "nuts",
            "seed": 1,
            "num_warmup": 5,
            "num_samples": 5,
            "num_chains": 1,
            "chain_method": "sequential",
            "target_accept": 0.9,
        },
        "output": {"directory": "unused"},
    }
    payload.update(overrides)
    return RunConfig.model_validate(payload)


@pytest.fixture(scope="module")
def runtime():
    return build_runtime(_config())


def test_runtime_assembles_the_exact_pint_discovery_hybrid_path(runtime):
    assert runtime.dataset.pulsar_name == "J1234+5678"
    assert runtime.physical_model.N_STATES == 3
    assert runtime.linear_model.timing_design_labels == ("A1",)
    assert runtime.registry.parameter_names == runtime.likelihood.parameter_names
    assert runtime.registry.sampled_names == ("tau",)
    assert runtime.likelihood.required_fixed_parameter_names == ("lag",)
    assert set(runtime.registry.owner_by_name.values()) == {
        "physical",
        "measurement",
        "linear_model",
    }


def test_runtime_components_are_shallow_frozen_identity_objects(runtime):
    assert runtime != replace(runtime)
    with pytest.raises(FrozenInstanceError):
        runtime.dataset = runtime.dataset


def test_inputless_config_assembles_an_explicit_in_memory_dataset(runtime):
    config = runtime.config.model_copy(update={"input": None})

    assembled = assemble_runtime(config, runtime.dataset)

    assert assembled.config.input is None
    assert assembled.dataset is runtime.dataset


@pytest.mark.parametrize("loader", (load_timing_dataset, build_runtime))
def test_loading_or_building_runtime_requires_a_pint_input(loader):
    with pytest.raises(ValueError, match=r"config\.input.*assemble_runtime"):
        loader(_config(input=None))


def test_runtime_likelihood_and_shared_sampler_model_are_finite(runtime):
    parameters = dict(runtime.registry.fixed_values)
    parameters["tau"] = 1.0e5

    eager = runtime.likelihood(parameters)
    compiled = jax.jit(runtime.likelihood)(parameters)
    np.testing.assert_allclose(compiled, eager)
    assert np.isfinite(np.asarray(eager))

    import numpyro.handlers as handlers

    trace = handlers.trace(
        handlers.seed(
            handlers.substitute(runtime.numpyro_model, data={"tau": 1.0e5}),
            rng_seed=0,
        )
    ).get_trace()
    assert set(name for name, site in trace.items() if site["type"] == "sample") == {
        "tau",
        "log_likelihood",
    }
    np.testing.assert_allclose(trace["log_likelihood"]["fn"].log_factor, eager)


def test_runtime_reports_exact_missing_configuration_parameter():
    config = _config()
    parameters = dict(config.parameters)
    parameters.pop("delta_lag_0")
    with pytest.raises(ValueError, match="missing=.*delta_lag_0"):
        build_runtime(config.model_copy(update={"parameters": parameters}))


def test_runtime_rejects_sampling_the_unidentifiable_equilibrium_lag():
    config = _config()
    parameters = dict(config.parameters)
    parameters["lag"] = UniformParameterConfig(
        kind="uniform", low=-1.0e-3, high=1.0e-3
    )

    with pytest.raises(ValueError, match=r"unidentifiable.*lag.*fixed"):
        build_runtime(config.model_copy(update={"parameters": parameters}))


def _fake_nuts(model_fn, **kwargs):
    assert model_fn._psrspin_sampled_param_names == ("tau",)
    assert "init_values" not in kwargs
    assert "init_params" not in kwargs
    idata = az.from_dict(
        posterior={"tau": np.array([[8.0e4, 1.2e5]])},
        sample_stats={
            "lp": np.array([[-2.0, -1.0]]),
            "acceptance_rate": np.array([[0.8, 0.9]]),
            "diverging": np.array([[0, 0]]),
            "n_steps": np.array([[3, 4]]),
        },
    )
    idata.attrs.update(
        {"chain_method": "sequential", "num_chains": 1, "local_device_count": 1}
    )
    return idata


def test_multichain_runtime_uses_chain_specific_default_initialization(
    monkeypatch, tmp_path
):
    calls = {}

    def fake_nuts(_model, **kwargs):
        calls.update(kwargs)
        idata = az.from_dict(
            posterior={"tau": np.array([[1.0e5, 1.1e5], [2.0e5, 2.1e5]])},
            sample_stats={
                "lp": np.array([[-1.0, -1.0], [-1.0, -1.0]]),
                "acceptance_rate": np.array([[0.9, 0.9], [0.9, 0.9]]),
                "diverging": np.array([[0, 0], [0, 0]]),
                "n_steps": np.array([[3, 3], [3, 3]]),
            },
        )
        idata.attrs.update(
            {
                "chain_method": "sequential",
                "num_chains": 2,
                "local_device_count": 1,
            }
        )
        return idata

    monkeypatch.setattr("psrspin.runtime.run_numpyro_model_nuts", fake_nuts)
    config = _config(
        output={"directory": tmp_path / "multichain"},
        sampler={
            "backend": "nuts",
            "seed": 5,
            "num_warmup": 2,
            "num_samples": 2,
            "num_chains": 2,
            "chain_method": "sequential",
            "target_accept": 0.9,
        },
    )
    run_configured_runtime(build_runtime(config), progress_bar=False)

    assert "init_values" not in calls
    assert "init_params" not in calls


def test_nuts_runtime_persists_resolved_reproducible_artifacts(monkeypatch, tmp_path):
    monkeypatch.setattr("psrspin.runtime.run_numpyro_model_nuts", _fake_nuts)
    runtime = build_runtime(_config(output={"directory": tmp_path / "run"}))

    idata = run_configured_runtime(runtime, progress_bar=False)
    output = runtime.config.output.directory

    assert set(path.name for path in output.iterdir()) == {
        "inputs",
        "resolved_config.toml",
        "run_metadata.json",
        "sampler_diagnostics.json",
        "samples.nc",
    }
    persisted_config = tomllib.loads((output / "resolved_config.toml").read_text())
    assert persisted_config["input"]["parfile"] == "inputs/binary_bt.par"
    assert persisted_config["input"]["timfile"] == "inputs/binary_bt.tim"
    assert persisted_config["output"]["directory"] == "."

    replay_config = load_run_config(output / "resolved_config.toml")
    assert replay_config.input.parfile == (output / "inputs/binary_bt.par").resolve()
    assert replay_config.input.timfile == (output / "inputs/binary_bt.tim").resolve()
    assert replay_config.output.directory == output.resolve()
    assert replay_config.model_dump(exclude={"input", "output"}) == (
        runtime.config.model_dump(exclude={"input", "output"})
    )
    assert (output / "inputs/binary_bt.par").read_bytes() == (
        runtime.config.input.parfile.read_bytes()
    )
    assert (output / "inputs/binary_bt.tim").read_bytes() == (
        runtime.config.input.timfile.read_bytes()
    )
    metadata = json.loads((output / "run_metadata.json").read_text())
    assert metadata["schema_version"] == 2
    assert metadata["config_fingerprint"] == runtime.config.fingerprint
    assert metadata["config_fingerprint"] != replay_config.fingerprint
    assert metadata["source_input_paths"] == {
        "parfile": str(runtime.config.input.parfile.resolve()),
        "timfile": str(runtime.config.input.timfile.resolve()),
    }
    assert metadata["measurement_conventions"] == {
        "block_state_time": (
            "inverse_nominal_variance_weighted_mean_of_"
            "row_pulse_emission_times"
        ),
        "ecorr": "enterprise_false_singletons",
        "ecorr_dense_preprocessing": "discovery_transient_then_compact",
        "equad": "t2equad",
    }
    assert metadata["runtime_software"]["discovery_revision"] == (
        "e981c0c607f6d8563e8801f3ccf83cb14e557d12"
    )
    assert len(metadata["runtime_software"]["psrspin_source_sha256"]) == 64
    assert metadata["parameters"][0]["owner"] == "physical"
    expected_psrspin_attrs = {
        "psrspin_run_identity": metadata["run_identity"],
        "psrspin_config_fingerprint": runtime.config.fingerprint,
        "psrspin_registry_fingerprint": runtime.registry.fingerprint,
        "psrspin_dataset_fingerprint": runtime.dataset.dataset_fingerprint,
    }
    for name, expected in expected_psrspin_attrs.items():
        assert idata.attrs[name] == expected
    reloaded = az.from_netcdf(output / "samples.nc")
    for name, expected in expected_psrspin_attrs.items():
        assert reloaded.attrs[name] == expected

    diagnostics = json.loads((output / "sampler_diagnostics.json").read_text())
    assert diagnostics["backend"] == "nuts"
    assert diagnostics["chain_method"] == "sequential"
    assert diagnostics["num_chains"] == 1
    assert diagnostics["divergence_count"] == 0


def test_inputless_runtime_has_no_pint_input_snapshot(monkeypatch, tmp_path, runtime):
    monkeypatch.setattr("psrspin.runtime.run_numpyro_model_nuts", _fake_nuts)
    config = _config(input=None, output={"directory": tmp_path / "synthetic"})

    run_configured_runtime(
        assemble_runtime(config, runtime.dataset), progress_bar=False
    )

    output = config.output.directory
    persisted_config = tomllib.loads((output / "resolved_config.toml").read_text())
    metadata = json.loads((output / "run_metadata.json").read_text())
    assert "input" not in persisted_config
    assert persisted_config["output"]["directory"] == "."
    assert not (output / "inputs").exists()
    assert "source_input_paths" not in metadata


def test_changed_pint_source_is_not_snapshotted_after_loading(
    monkeypatch, tmp_path
):
    parfile = tmp_path / "source.par"
    timfile = tmp_path / "source.tim"
    parfile.write_bytes((PINT_DATA / "binary_bt.par").read_bytes())
    timfile.write_bytes((PINT_DATA / "binary_bt.tim").read_bytes())
    source = _config().input.model_copy(
        update={"parfile": parfile, "timfile": timfile}
    )
    output = tmp_path / "changed-source"
    runtime = build_runtime(_config(input=source, output={"directory": output}))
    timfile.write_bytes(timfile.read_bytes() + b"\n")
    sampler_called = False

    def fake_nuts(*args, **kwargs):
        nonlocal sampler_called
        sampler_called = True

    monkeypatch.setattr("psrspin.runtime.run_numpyro_model_nuts", fake_nuts)

    with pytest.raises(ValueError, match="no longer matches the timing dataset"):
        run_configured_runtime(runtime, progress_bar=False)

    assert not sampler_called
    assert list(output.iterdir()) == []


def test_pint_input_snapshot_preserves_relative_include_tree(monkeypatch, tmp_path):
    monkeypatch.setattr("psrspin.runtime.run_numpyro_model_nuts", _fake_nuts)
    parfile = tmp_path / "source.par"
    timing_directory = tmp_path / "timing"
    included = timing_directory / "subdirectory/rows.tim"
    timfile = timing_directory / "source.tim"
    parfile.write_bytes((PINT_DATA / "binary_bt.par").read_bytes())
    rows = (PINT_DATA / "binary_bt.tim").read_text().splitlines()[1:]
    included.parent.mkdir(parents=True)
    included.write_text("FORMAT 1\n" + "\n".join(rows) + "\n")
    timfile.write_text("FORMAT 1\nINCLUDE subdirectory/rows.tim\n")
    source = _config().input.model_copy(
        update={"parfile": parfile, "timfile": timfile}
    )
    output = tmp_path / "included-run"
    runtime = build_runtime(_config(input=source, output={"directory": output}))

    run_configured_runtime(runtime, progress_bar=False)

    assert (output / "inputs/source.tim").read_bytes() == timfile.read_bytes()
    assert (output / "inputs/subdirectory/rows.tim").read_bytes() == (
        included.read_bytes()
    )
    replay = load_run_config(output / "resolved_config.toml")
    assert replay.input.timfile == (output / "inputs/source.tim").resolve()
    replayed_dataset = load_timing_dataset(replay)
    np.testing.assert_array_equal(replayed_dataset.row_id, runtime.dataset.row_id)
    np.testing.assert_array_equal(
        replayed_dataset.residual_s, runtime.dataset.residual_s
    )


def _jaxns_config(output):
    return _config(
        output={"directory": output},
        sampler={
            "backend": "jaxns",
            "seed": 2,
            "posterior_samples": 4,
            "num_live_points": 16,
            "max_samples": 200,
            "dlogz": 0.5,
            "checkpoint_every": 10,
        },
    )


def _fake_jaxns(model_fn, **kwargs):
    assert model_fn._psrspin_sampled_param_names == ("tau",)
    assert len(kwargs["run_identity"]) == 64
    Path(kwargs["results_path"]).write_text("raw")
    Path(kwargs["checkpoint_path"]).write_text("checkpoint")
    idata = az.from_dict(posterior={"tau": np.array([[9.0e4, 1.1e5]])})
    idata.attrs.update(
        {
            "backend": "numpyro_nested",
            "ess": 12.0,
            "information": 1.5,
            "log_z_mean": -8.0,
            "log_z_uncert": 0.2,
            "termination_reason": 4,
            "converged": 1,
            "total_num_samples": 40,
            "total_num_likelihood_evaluations": 80,
        }
    )
    return idata


def test_jaxns_runtime_preserves_evidence_and_rejects_stale_results(
    monkeypatch, tmp_path
):
    monkeypatch.setattr("psrspin.runtime.run_numpyro_model_nested", _fake_jaxns)
    output = tmp_path / "nested"
    runtime = build_runtime(_jaxns_config(output))
    run_configured_runtime(runtime, progress_bar=False)

    evidence = json.loads((output / "evidence.json").read_text())
    assert evidence == {
        "converged": 1,
        "information": 1.5,
        "log_z_mean": -8.0,
        "log_z_uncert": 0.2,
        "termination_reason": 4,
    }
    assert (output / "ns_results.json").exists()
    assert (output / "nested_checkpoint.json").exists()

    parameters = dict(runtime.config.parameters)
    parameters["tau"] = runtime.config.parameters["tau"].model_copy(
        update={"high": 2.0e7}
    )
    changed = build_runtime(runtime.config.model_copy(update={"parameters": parameters}))
    with pytest.raises(ValueError, match="different run identity"):
        run_configured_runtime(changed, progress_bar=False)


def test_existing_pint_snapshot_is_verified_not_overwritten(monkeypatch, tmp_path):
    monkeypatch.setattr("psrspin.runtime.run_numpyro_model_nested", _fake_jaxns)
    output = tmp_path / "snapshot-reuse"
    runtime = build_runtime(_jaxns_config(output))
    run_configured_runtime(runtime, progress_bar=False)
    snapshot = output / "inputs/binary_bt.tim"
    snapshot.write_bytes(b"locally changed\n")

    with pytest.raises(ValueError, match="input snapshot has changed"):
        run_configured_runtime(runtime, progress_bar=False)

    assert snapshot.read_bytes() == b"locally changed\n"


def test_runtime_rejects_an_active_output_lock(monkeypatch, tmp_path):
    output = tmp_path / "locked"
    output.mkdir()
    lock_path = output / ".psrspin-run.lock"
    lock_path.write_text("pid=123\n")
    sampler_called = False

    def fake_nuts(*args, **kwargs):
        nonlocal sampler_called
        sampler_called = True

    monkeypatch.setattr("psrspin.runtime.run_numpyro_model_nuts", fake_nuts)
    runtime = build_runtime(_config(output={"directory": output}))

    with pytest.raises(FileExistsError, match="locked by another run"):
        run_configured_runtime(runtime, progress_bar=False)

    assert not sampler_called
    assert lock_path.read_text() == "pid=123\n"


def test_runtime_removes_its_lock_when_sampling_raises(monkeypatch, tmp_path):
    output = tmp_path / "failed-sampling"

    def fail_nuts(*args, **kwargs):
        raise RuntimeError("sampler failed")

    monkeypatch.setattr("psrspin.runtime.run_numpyro_model_nuts", fail_nuts)
    runtime = build_runtime(_config(output={"directory": output}))

    with pytest.raises(RuntimeError, match="sampler failed"):
        run_configured_runtime(runtime, progress_bar=False)

    assert not (output / ".psrspin-run.lock").exists()
    assert not any(path.name.endswith(".tmp") for path in output.iterdir())


def test_runtime_rejects_changed_in_memory_dataset_for_the_same_output(
    monkeypatch, tmp_path, runtime
):
    monkeypatch.setattr("psrspin.runtime.run_numpyro_model_nuts", _fake_nuts)
    output = tmp_path / "dataset-mismatch"
    config = _config(input=None, output={"directory": output})
    baseline = assemble_runtime(config, runtime.dataset)
    run_configured_runtime(baseline, progress_bar=False)

    different_dataset = replace(
        runtime.dataset,
        residual_s=runtime.dataset.residual_s + 1.0e-9,
    )
    changed = assemble_runtime(config, different_dataset)
    assert (
        changed.dataset.dataset_fingerprint
        != baseline.dataset.dataset_fingerprint
    )

    with pytest.raises(ValueError, match="different run identity"):
        run_configured_runtime(changed, progress_bar=False)

    assert not (output / ".psrspin-run.lock").exists()


def test_jaxns_nonconvergence_is_persisted_and_fails_clearly(
    monkeypatch, tmp_path
):
    def nonconverged_jaxns(model_fn, **kwargs):
        idata = _fake_jaxns(model_fn, **kwargs)
        idata.attrs["termination_reason"] = 2
        idata.attrs["converged"] = 0
        return idata

    monkeypatch.setattr(
        "psrspin.runtime.run_numpyro_model_nested", nonconverged_jaxns
    )
    output = tmp_path / "nonconverged"
    runtime = build_runtime(_jaxns_config(output))

    with pytest.raises(RuntimeError, match="without satisfying.*dlogZ"):
        run_configured_runtime(runtime, progress_bar=False)

    diagnostics = json.loads((output / "sampler_diagnostics.json").read_text())
    evidence = json.loads((output / "evidence.json").read_text())
    assert diagnostics["termination_reason"] == 2
    assert diagnostics["converged"] == 0
    assert evidence["termination_reason"] == 2
    assert evidence["converged"] == 0
    assert (output / "samples.nc").exists()
    assert not (output / ".psrspin-run.lock").exists()
