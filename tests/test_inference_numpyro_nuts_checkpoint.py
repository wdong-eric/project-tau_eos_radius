import numpy as np
import pytest

from psrspin.inference import nuts as nuts_mod
from psrspin.inference import run_numpyro_model_nuts


def test_save_nuts_checkpoint_preserves_existing_file_on_failed_pickle(
    monkeypatch, tmp_path
):
    checkpoint_path = tmp_path / "nuts_checkpoint.pkl"
    checkpoint_path.write_bytes(b"previous checkpoint")
    paths_before_save = set(tmp_path.iterdir())

    def _partial_failed_dump(_checkpoint, stream):
        stream.write(b"partial checkpoint")
        raise RuntimeError("simulated failed checkpoint write")

    monkeypatch.setattr(nuts_mod.pickle, "dump", _partial_failed_dump)

    with pytest.raises(RuntimeError, match="simulated failed checkpoint write"):
        nuts_mod._save_nuts_checkpoint("new checkpoint", checkpoint_path)

    assert checkpoint_path.read_bytes() == b"previous checkpoint"
    assert set(tmp_path.iterdir()) == paths_before_save


@pytest.mark.parametrize("dense_mass", [False, True])
def test_run_numpyro_model_nuts_resumes_exactly_from_checkpoint(
    monkeypatch, tmp_path, dense_mass
):
    numpyro = pytest.importorskip("numpyro")
    numpyro_infer = pytest.importorskip("numpyro.infer")

    def model():
        numpyro.sample(
            "theta",
            numpyro.distributions.MultivariateNormal(
                np.zeros(2), covariance_matrix=np.array([[1.0, 0.8], [0.8, 1.0]])
            ),
        )

    checkpoint_path = tmp_path / "nuts_checkpoint.pkl"
    sampler_kwargs = {
        "num_warmup": 5,
        "num_samples_per_chain": 6,
        "num_chains": 2,
        "chain_method": "sequential",
        "seed": 17,
        "progress_bar": False,
        "dense_mass": dense_mass,
    }

    real_save_checkpoint = nuts_mod._save_nuts_checkpoint
    save_count = 0

    def _interrupt_after_first_checkpoint(checkpoint, path):
        nonlocal save_count
        real_save_checkpoint(checkpoint, path)
        save_count += 1
        if save_count == 1:
            raise RuntimeError("interrupt after checkpoint")

    monkeypatch.setattr(
        nuts_mod,
        "_save_nuts_checkpoint",
        _interrupt_after_first_checkpoint,
    )

    with pytest.raises(RuntimeError, match="interrupt after checkpoint"):
        run_numpyro_model_nuts(
            model,
            checkpoint_path=checkpoint_path,
            checkpoint_every=2,
            **sampler_kwargs,
        )

    partial_checkpoint = nuts_mod._load_nuts_checkpoint(checkpoint_path)
    assert partial_checkpoint.metadata.num_samples_per_chain == 6
    assert partial_checkpoint.metadata.num_chains == 2
    assert partial_checkpoint.idata.posterior.sizes["chain"] == 2
    assert partial_checkpoint.idata.posterior.sizes["draw"] == 2
    assert partial_checkpoint.metadata.dense_mass is dense_mass
    mass = partial_checkpoint.last_state.adapt_state.inverse_mass_matrix[("theta",)]
    assert mass.shape == ((2, 2, 2) if dense_mass else (2, 2))
    with pytest.raises(ValueError, match="incompatible metadata"):
        run_numpyro_model_nuts(
            model,
            checkpoint_path=checkpoint_path,
            **{**sampler_kwargs, "dense_mass": not dense_mass},
        )

    def incompatible_model():
        model()

    incompatible_model._psrspin_sampled_param_names = ("theta",)
    with pytest.raises(ValueError, match="incompatible metadata"):
        run_numpyro_model_nuts(
            incompatible_model,
            checkpoint_path=checkpoint_path,
            checkpoint_every=2,
            **sampler_kwargs,
        )

    monkeypatch.setattr(nuts_mod, "_save_nuts_checkpoint", real_save_checkpoint)
    resumed = run_numpyro_model_nuts(
        model,
        checkpoint_path=checkpoint_path,
        checkpoint_every=2,
        **sampler_kwargs,
    )
    fresh = run_numpyro_model_nuts(model, **sampler_kwargs)

    assert resumed.posterior.sizes["chain"] == 2
    assert resumed.posterior.sizes["draw"] == 6
    np.testing.assert_array_equal(resumed.posterior.coords["draw"], np.arange(6))
    for group_name in ("posterior", "sample_stats"):
        resumed_group = getattr(resumed, group_name)
        fresh_group = getattr(fresh, group_name)
        assert set(resumed_group.data_vars) == set(fresh_group.data_vars)
        for variable_name in resumed_group.data_vars:
            np.testing.assert_array_equal(
                resumed_group[variable_name],
                fresh_group[variable_name],
            )

    saved_checkpoint = checkpoint_path.read_bytes()

    def _unexpected_sampling(*_args, **_kwargs):
        raise AssertionError("sampling should not run for a completed checkpoint")

    def _unexpected_checkpoint_save(*_args, **_kwargs):
        raise AssertionError("a completed checkpoint should not be rewritten")

    monkeypatch.setattr(numpyro_infer, "MCMC", _unexpected_sampling)
    monkeypatch.setattr(
        nuts_mod,
        "_save_nuts_checkpoint",
        _unexpected_checkpoint_save,
    )
    completed = run_numpyro_model_nuts(
        model,
        checkpoint_path=checkpoint_path,
        checkpoint_every=2,
        **sampler_kwargs,
    )

    assert checkpoint_path.read_bytes() == saved_checkpoint
    for name in ("backend", "chain_method", "num_chains", "local_device_count"):
        assert completed.attrs[name] == resumed.attrs[name]
    assert completed.posterior.identical(resumed.posterior)
    assert completed.sample_stats.identical(resumed.sample_stats)
