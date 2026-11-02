"""Portable-input and provenance checks without simulation or sampling."""

import json
import tarfile
from pathlib import Path

import pytest

from experiments.nuts_initialization import run
from psrspin.config import load_run_config
from scripts.run_physical_recovery_study import load_study

EXPERIMENT = Path(__file__).resolve().parents[1]
CONFIGS = EXPERIMENT / "configs/synthetic-314"


def test_pilot_configs_preserve_target_and_resolve_local_inputs():
    study = load_study(CONFIGS / "study.toml")
    injection = load_run_config(study["injection"]["config"])
    shorter = load_run_config(study["cases"][0]["fit_config"])
    longer = load_run_config(CONFIGS / "warmup500.toml")
    assert len(study["cases"]) == 1
    assert len(study["dataset"]["normalized_epoch_times"]) * len(
        study["dataset"]["channel_frequencies_mhz"]
    ) == 314
    assert study["injection"]["config"].parent == CONFIGS
    assert study["cases"][0]["fit_config"].parent == CONFIGS
    operational_fields = {"sampler", "output"}
    assert injection.model_dump(exclude=operational_fields) == shorter.model_dump(
        exclude=operational_fields
    ) == longer.model_dump(exclude=operational_fields)
    assert shorter.sampler.num_warmup == 200
    assert longer.sampler.num_warmup == 500
    assert shorter.sampler.model_dump(exclude={"num_warmup"}) == (
        longer.sampler.model_dump(exclude={"num_warmup"})
    )
    assert shorter.sampler.num_samples_per_chain == 200
    assert shorter.sampler.num_chains == 2
    real = load_run_config(EXPERIMENT / "configs/J0740-pathfinder-pilot.toml")
    repository = EXPERIMENT.parents[1]
    assert real.input.parfile.is_relative_to(repository / "data")
    assert real.input.timfile.is_relative_to(repository / "data")
    assert real.output.directory.is_relative_to(repository / "results-pathfinder")


@pytest.mark.parametrize("method", ["default", "pathfinder"])
def test_runner_archives_relocated_sources_before_runtime_assembly(
    tmp_path, monkeypatch, method
):
    def interrupt_before_simulation(*args, **kwargs):
        raise KeyboardInterrupt

    def forbid_sampling(*args, **kwargs):
        pytest.fail("relocation checks must not invoke either sampler")

    monkeypatch.setattr(run, "build_synthetic_runtime", interrupt_before_simulation)
    monkeypatch.setattr(run, "run_numpyro_model_nuts", forbid_sampling)
    monkeypatch.setattr(run, "pathfinder_initial_params", forbid_sampling)
    output = tmp_path / method
    with pytest.raises(KeyboardInterrupt):
        run.main([
            str(CONFIGS / "warmup200.toml"),
            "--synthetic-study", str(CONFIGS / "study.toml"),
            "--simulation-seed", "20260824", "--method", method,
            "--output", str(output),
        ])
    manifest = json.loads((output / "experiment.json").read_text())
    assert manifest["status"] == "interrupted"
    assert manifest["stage"] == "runtime_assembly"
    assert manifest["dense_mass"] is False
    expected = {
        "experiments/nuts_initialization/pathfinder.py",
        "experiments/nuts_initialization/run.py",
        "scripts/run_physical_recovery_study.py",
        "src/psrspin/inference/nuts.py",
    }
    assert expected <= manifest["source_sha256"].keys()
    with tarfile.open(output / "source_snapshot.tar.gz") as archive:
        assert expected <= set(archive.getnames())
        assert "src/psrspin/inference/pathfinder.py" not in archive.getnames()
