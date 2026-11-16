import jax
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

    def _partial_failed_dump(_checkpoint, stream, *, protocol):
        stream.write(b"partial checkpoint")
        raise RuntimeError("simulated failed checkpoint write")

    monkeypatch.setattr(nuts_mod.pickle, "dump", _partial_failed_dump)

    with pytest.raises(RuntimeError, match="simulated failed checkpoint write"):
        nuts_mod._save_nuts_checkpoint("new checkpoint", checkpoint_path)

    assert checkpoint_path.read_bytes() == b"previous checkpoint"
    assert set(tmp_path.iterdir()) == paths_before_save


@pytest.mark.parametrize("chain_method", ["sequential", "vectorized", "parallel"])
@pytest.mark.parametrize("dense_mass", [False, True])
def test_run_numpyro_model_nuts_resumes_exactly_from_checkpoint(
    monkeypatch, tmp_path, dense_mass, chain_method
):
    numpyro = pytest.importorskip("numpyro")
    numpyro_infer = pytest.importorskip("numpyro.infer")
    if chain_method == "parallel" and jax.local_device_count() < 2:
        pytest.skip(
            "Requires two JAX devices; set "
            "XLA_FLAGS=--xla_force_host_platform_device_count=2."
        )

    def model():
        theta = numpyro.sample(
            "theta",
            numpyro.distributions.MultivariateNormal(
                np.zeros(2), covariance_matrix=np.array([[1.0, 0.8], [0.8, 1.0]])
            ),
        )
        numpyro.deterministic("theta_squared", theta**2)
        numpyro.sample(
            "y", numpyro.distributions.Normal(theta, 1.0), obs=np.array([-0.1, 0.2])
        )

    checkpoint_path = tmp_path / "nuts_checkpoint.pkl"
    fresh_path = tmp_path / "fresh.pkl"
    sampler_kwargs = {
        "num_warmup": 5,
        "num_samples_per_chain": 6,
        "num_chains": 2,
        "chain_method": chain_method,
        "seed": 17,
        "progress_bar": False,
        "dense_mass": dense_mass,
    }

    real_save_checkpoint = nuts_mod._save_nuts_checkpoint
    save_count = 0

    def _interrupt_after_first_checkpoint(checkpoint, path):
        nonlocal save_count
        real_save_checkpoint(checkpoint, path)
        if isinstance(checkpoint, nuts_mod.NUTSCheckpoint):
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
    # Existing protocol-4 checkpoints remain readable after new writes adopt
    # protocol 5. A changed cadence also exercises a shorter final sample chunk.
    with checkpoint_path.open("wb") as stream:
        nuts_mod.pickle.dump(partial_checkpoint, stream, protocol=4)
    resumed = run_numpyro_model_nuts(
        model,
        checkpoint_path=checkpoint_path,
        checkpoint_every=3,
        **sampler_kwargs,
    )
    fresh = run_numpyro_model_nuts(
        model, checkpoint_path=fresh_path, **sampler_kwargs
    )

    assert resumed.posterior.sizes["chain"] == 2
    assert resumed.posterior.sizes["draw"] == 6
    np.testing.assert_array_equal(resumed.posterior.coords["draw"], np.arange(6))
    assert resumed.groups() == fresh.groups()
    for group_name in fresh.groups():
        resumed_group = getattr(resumed, group_name)
        fresh_group = getattr(fresh, group_name)
        assert set(resumed_group.data_vars) == set(fresh_group.data_vars)
        for variable_name in resumed_group.data_vars:
            np.testing.assert_array_equal(
                resumed_group[variable_name],
                fresh_group[variable_name],
            )
        for coord in fresh_group.coords:
            np.testing.assert_array_equal(resumed_group[coord], fresh_group[coord])

    # Equal draws alone would miss a changed RNG/adaptation state that affects
    # the next continuation, so compare every leaf of the persisted HMC state.
    resumed_checkpoint = nuts_mod._load_nuts_checkpoint(checkpoint_path)
    fresh_checkpoint = nuts_mod._load_nuts_checkpoint(fresh_path)
    assert jax.tree.structure(resumed_checkpoint.last_state) == jax.tree.structure(
        fresh_checkpoint.last_state
    )
    for actual, expected in zip(
        jax.tree.leaves(resumed_checkpoint.last_state),
        jax.tree.leaves(fresh_checkpoint.last_state),
    ):
        np.testing.assert_array_equal(actual, expected)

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


@pytest.mark.parametrize(
    "chain_method, num_chains",
    [("sequential", 1), ("sequential", 2), ("vectorized", 2), ("parallel", 2)],
)
@pytest.mark.parametrize("dense_mass", [False, True])
@pytest.mark.parametrize("interrupt_at", [99, 100, 200])
def test_run_numpyro_model_nuts_resumes_warmup_exactly(
    monkeypatch, tmp_path, chain_method, num_chains, dense_mass, interrupt_at
):
    numpyro = pytest.importorskip("numpyro")
    if chain_method == "parallel" and jax.local_device_count() < 2:
        pytest.skip(
            "Requires two JAX devices; set "
            "XLA_FLAGS=--xla_force_host_platform_device_count=2."
        )

    def model():
        numpyro.sample(
            "theta",
            numpyro.distributions.MultivariateNormal(
                np.zeros(2), covariance_matrix=np.array([[1.0, 0.8], [0.8, 1.0]])
            ),
        )

    checkpoint_path = tmp_path / "resumed.pkl"
    fresh_path = tmp_path / "fresh.pkl"
    sampler_kwargs = {
        "num_warmup": 200,
        "num_samples_per_chain": 6,
        "num_chains": num_chains,
        "chain_method": chain_method,
        "seed": 17,
        "progress_bar": False,
        "dense_mass": dense_mass,
    }
    real_save_checkpoint = nuts_mod._save_nuts_checkpoint

    def interrupt_warmup(checkpoint, path):
        real_save_checkpoint(checkpoint, path)
        if isinstance(checkpoint, nuts_mod.NUTSWarmupCheckpoint):
            expected_iterations = (
                interrupt_at if num_chains == 1 else [interrupt_at] * num_chains
            )
            np.testing.assert_array_equal(checkpoint.last_state.i, expected_iterations)
            raise RuntimeError("interrupt during warmup")

    monkeypatch.setattr(nuts_mod, "_save_nuts_checkpoint", interrupt_warmup)
    with pytest.raises(RuntimeError, match="interrupt during warmup"):
        run_numpyro_model_nuts(
            model,
            checkpoint_path=checkpoint_path,
            checkpoint_every=interrupt_at,
            **sampler_kwargs,
        )

    partial = nuts_mod._load_nuts_checkpoint(checkpoint_path)
    assert isinstance(partial, nuts_mod.NUTSWarmupCheckpoint)
    assert not hasattr(partial, "idata")

    # With 200 warmup transitions, the first mass-adaptation window ends at 100.
    warmup_iterations = []
    real_make_warmup_runner = nuts_mod._make_warmup_runner

    def record_warmup(*args, **kwargs):
        advance = real_make_warmup_runner(*args, **kwargs)

        def record_advance(state, num_transitions):
            warmup_iterations.append(num_transitions)
            return advance(state, num_transitions)

        return record_advance

    monkeypatch.setattr(nuts_mod, "_save_nuts_checkpoint", real_save_checkpoint)
    monkeypatch.setattr(nuts_mod, "_make_warmup_runner", record_warmup)
    resumed = run_numpyro_model_nuts(
        model,
        checkpoint_path=checkpoint_path,
        checkpoint_every=interrupt_at,
        **sampler_kwargs,
    )
    assert sum(warmup_iterations) == 200 - interrupt_at

    monkeypatch.setattr(nuts_mod, "_make_warmup_runner", real_make_warmup_runner)
    fresh = run_numpyro_model_nuts(
        model,
        checkpoint_path=fresh_path,
        checkpoint_every=200,
        **sampler_kwargs,
    )

    np.testing.assert_array_equal(resumed.posterior.coords["draw"], np.arange(6))
    for group_name in ("posterior", "sample_stats"):
        actual = getattr(resumed, group_name)
        expected = getattr(fresh, group_name)
        assert set(actual.data_vars) == set(expected.data_vars)
        for name in expected.data_vars:
            np.testing.assert_array_equal(actual[name], expected[name])

    resumed_checkpoint = nuts_mod._load_nuts_checkpoint(checkpoint_path)
    fresh_checkpoint = nuts_mod._load_nuts_checkpoint(fresh_path)
    assert isinstance(resumed_checkpoint, nuts_mod.NUTSCheckpoint)
    assert isinstance(fresh_checkpoint, nuts_mod.NUTSCheckpoint)
    assert jax.tree.structure(resumed_checkpoint.last_state) == jax.tree.structure(
        fresh_checkpoint.last_state
    )
    for actual, expected in zip(
        jax.tree.leaves(resumed_checkpoint.last_state),
        jax.tree.leaves(fresh_checkpoint.last_state),
    ):
        np.testing.assert_array_equal(actual, expected)
