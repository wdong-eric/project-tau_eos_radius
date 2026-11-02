import json
from pathlib import Path

import numpy as np
import numpyro
import pytest

from experiments.nuts_initialization import run as experiment
from psrspin.config import load_run_config

STUDY = Path(__file__).resolve().parents[1] / "configs/synthetic-314/study.toml"


def test_synthetic_adapter_keeps_injection_independent_of_sampler_seed(tmp_path):
    from scripts.run_physical_recovery_study import load_study

    numpyro.enable_x64()
    study = load_study(STUDY)
    config = load_run_config(study["cases"][0]["fit_config"])
    alternate = config.model_copy(
        update={"sampler": config.sampler.model_copy(update={"seed": 732})}
    )
    first = experiment.build_synthetic_runtime(
        config, study, simulation_seed=20260824, output=tmp_path / "first"
    )
    second = experiment.build_synthetic_runtime(
        alternate, study, simulation_seed=20260824, output=tmp_path / "second"
    )
    changed = experiment.build_synthetic_runtime(
        config, study, simulation_seed=20260825, output=tmp_path / "changed"
    )
    assert first.spin_pulsar.n_rows == 314
    assert set(first.registry.sampled_names) == {
        "tau", "ratio", "Q_xitot", "Q_c", "delta_phic_0", "delta_omgc_0",
        "delta_lag_0", "delta_omgc_dot",
    }
    assert first.registry.entries == second.registry.entries
    with (
        np.load(tmp_path / "first/injection_components.npz") as left,
        np.load(tmp_path / "second/injection_components.npz") as right,
    ):
        assert left.files == right.files
        for name in left.files:
            np.testing.assert_array_equal(left[name], right[name])
        np.testing.assert_array_equal(left["residual_s"], first.spin_pulsar.pulsar.residuals)
    assert not np.array_equal(first.spin_pulsar.pulsar.residuals, changed.spin_pulsar.pulsar.residuals)
    preflight = json.loads((tmp_path / "first/injection_summary.json").read_text())
    assert float(first.hybrid_model.log_likelihood(study["injection"]["truth"])) == pytest.approx(
        preflight["preflight"]["truth_log_likelihood"]["dense_reference"], rel=1e-8
    )


@pytest.mark.parametrize("dense_mass", [False, True])
def test_mass_setting_is_forwarded_and_recorded_on_interrupt(
    tmp_path, monkeypatch, dense_mass
):
    def interrupt(model, **kwargs):
        assert kwargs["dense_mass"] is dense_mass
        raise KeyboardInterrupt

    monkeypatch.setattr(experiment, "run_numpyro_model_nuts", interrupt)
    output = tmp_path / "interrupted"
    with pytest.raises(KeyboardInterrupt):
        experiment.main([
            str(STUDY.parent / "warmup200.toml"),
            "--method", "default", "--output", str(output),
            "--synthetic-study", str(STUDY), "--simulation-seed", "20260824",
            *(["--dense-mass"] if dense_mass else []),
        ])
    manifest = json.loads((output / "experiment.json").read_text())
    assert manifest["status"] == "interrupted"
    assert manifest["stage"] == "nuts"
    assert manifest["dense_mass"] is dense_mass
    assert manifest["elapsed_before_interruption_s"] >= 0
