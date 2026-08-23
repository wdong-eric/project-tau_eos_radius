from __future__ import annotations

import arviz as az
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import xarray as xr

from psrspin.sampling import (
    format_nuts_diagnostics_summary,
    run_numpyro_model_nuts,
    summarize_nuts_diagnostics,
)


def _vector_gaussian_model():
    import numpyro
    import numpyro.distributions as dist
    theta = numpyro.sample(
        "theta",
        dist.Normal(jnp.zeros((2,), dtype=jnp.float64), 1.0).to_event(1),
    )
    numpyro.factor("ll", -0.5 * jnp.sum(theta**2))


def test_run_numpyro_model_nuts_shape_parallel():
    pytest.importorskip("numpyro")

    out = run_numpyro_model_nuts(
        _vector_gaussian_model,
        init_values={"theta": jnp.array([0.0, 0.0], dtype=jnp.float64)},
        num_warmup=5,
        num_samples=8,
        num_chains=1,
        chain_method="parallel",
        seed=0,
    )
    assert isinstance(out, az.InferenceData)
    assert out.attrs.get("backend") == "numpyro"
    assert tuple(out.posterior["theta"].shape[:2]) == (1, 8)
    assert out.posterior["theta"].shape[-1] == 2
    assert tuple(out.sample_stats["lp"].shape) == (1, 8)
    assert tuple(out.sample_stats["acceptance_rate"].shape) == (1, 8)
    assert "n_steps" in out.sample_stats or "num_steps" in out.sample_stats
    assert np.isfinite(np.asarray(out.sample_stats["lp"])).all()
    assert out.attrs["chain_method"] == "parallel"
    assert out.attrs["num_chains"] == 1
    assert out.attrs["local_device_count"] == jax.local_device_count()


def test_run_numpyro_model_nuts_chain_method_sequential():
    pytest.importorskip("numpyro")

    def _scalar_model():
        import numpyro
        theta = numpyro.sample("theta", numpyro.distributions.Normal(0.0, 1.0))
        numpyro.factor("ll", -0.5 * theta**2)

    out = run_numpyro_model_nuts(
        _scalar_model,
        init_values={"theta": jnp.array(0.0, dtype=jnp.float64)},
        num_warmup=5,
        num_samples=6,
        num_chains=2,
        chain_method="sequential",
        seed=1,
    )
    assert tuple(out.posterior["theta"].shape) == (2, 6)
    assert out.attrs["chain_method"] == "sequential"
    assert out.attrs["num_chains"] == 2
    assert out.attrs["local_device_count"] == jax.local_device_count()


def test_run_numpyro_model_nuts_parallel_requires_one_device_per_chain(
    monkeypatch,
):
    pytest.importorskip("numpyro")
    monkeypatch.setattr(jax, "local_device_count", lambda: 1)

    with pytest.raises(ValueError, match="requires at least one local JAX device"):
        run_numpyro_model_nuts(
            _vector_gaussian_model,
            num_warmup=5,
            num_samples=5,
            num_chains=2,
            chain_method="parallel",
            seed=0,
        )


def test_run_numpyro_model_nuts_invalid_num_chains_raises():
    pytest.importorskip("numpyro")
    with pytest.raises(ValueError, match="num_chains must be positive"):
        run_numpyro_model_nuts(
            _vector_gaussian_model,
            num_warmup=5,
            num_samples=5,
            num_chains=0,
            seed=0,
        )


def test_summarize_nuts_diagnostics_handles_missing_stats():
    out = summarize_nuts_diagnostics(az.InferenceData())
    assert out["acceptance_rate_mean"] is None
    assert out["divergence_count"] is None
    assert out["divergence_rate"] is None
    assert out["n_steps_median"] is None
    assert out["n_steps_p90"] is None
    assert out["n_steps_max"] is None
    assert out["r_hat_max"] is None
    assert out["ess_bulk_min"] is None
    assert out["ess_tail_min"] is None
    line = format_nuts_diagnostics_summary(az.InferenceData())
    assert "accept_mean=NA" in line
    assert "divergences=NA" in line
    assert "n_steps(med/p90/max)=NA/NA/NA" in line
    assert "r_hat_max=NA" in line
    assert "ess_bulk_min=NA" in line
    assert "ess_tail_min=NA" in line


def test_summarize_nuts_diagnostics_reads_n_steps():
    stats = xr.Dataset(
        {
            "acceptance_rate": xr.DataArray(
                np.asarray([[0.8, 0.9], [0.7, 0.6]], dtype=np.float64),
                dims=("chain", "draw"),
            ),
            "diverging": xr.DataArray(
                np.asarray([[0, 1], [0, 0]], dtype=np.int32),
                dims=("chain", "draw"),
            ),
            "n_steps": xr.DataArray(
                np.asarray([[5, 6], [10, 12]], dtype=np.int32),
                dims=("chain", "draw"),
            ),
        }
    )
    idata = az.InferenceData(sample_stats=stats)
    out = summarize_nuts_diagnostics(idata)
    assert out["acceptance_rate_mean"] == pytest.approx(0.75)
    assert out["divergence_count"] == 1
    assert out["divergence_rate"] == pytest.approx(0.25)
    assert out["n_steps_median"] == pytest.approx(8.0)
    assert out["n_steps_p90"] == pytest.approx(11.4)
    assert out["n_steps_max"] == 12


def test_summarize_nuts_diagnostics_reads_posterior_convergence():
    rng = np.random.default_rng(12345)
    posterior = xr.Dataset(
        {
            "theta": xr.DataArray(
                rng.normal(size=(4, 200, 2)),
                dims=("chain", "draw", "parameter"),
            ),
            "scale": xr.DataArray(
                rng.lognormal(size=(4, 200)),
                dims=("chain", "draw"),
            ),
        }
    )
    idata = az.InferenceData(posterior=posterior)
    expected = az.summary(idata, kind="diagnostics", round_to="none")

    out = summarize_nuts_diagnostics(idata)

    assert out["r_hat_max"] == pytest.approx(
        np.max(expected["r_hat"].to_numpy())
    )
    assert out["ess_bulk_min"] == pytest.approx(
        np.min(expected["ess_bulk"].to_numpy())
    )
    assert out["ess_tail_min"] == pytest.approx(
        np.min(expected["ess_tail"].to_numpy())
    )
    assert out["acceptance_rate_mean"] is None
    line = format_nuts_diagnostics_summary(idata)
    assert "r_hat_max=NA" not in line
    assert "ess_bulk_min=NA" not in line
    assert "ess_tail_min=NA" not in line


def test_summarize_nuts_diagnostics_one_chain_has_no_r_hat():
    rng = np.random.default_rng(54321)
    posterior = xr.Dataset(
        {
            "theta": xr.DataArray(
                rng.normal(size=(1, 100)),
                dims=("chain", "draw"),
            )
        }
    )

    out = summarize_nuts_diagnostics(az.InferenceData(posterior=posterior))

    assert out["r_hat_max"] is None
    assert np.isfinite(out["ess_bulk_min"])
    assert np.isfinite(out["ess_tail_min"])


def test_summarize_nuts_diagnostics_ignores_nonfinite_convergence(monkeypatch):
    posterior = xr.Dataset(
        {
            "theta": xr.DataArray(
                np.zeros((2, 4)),
                dims=("chain", "draw"),
            )
        }
    )
    idata = az.InferenceData(posterior=posterior)
    summary = xr.Dataset(
        {
            "r_hat": xr.DataArray([1.01, np.nan, np.inf]),
            "ess_bulk": xr.DataArray([100.0, np.nan, 75.0]),
            "ess_tail": xr.DataArray([80.0, -np.inf, 60.0]),
        }
    )
    monkeypatch.setattr(az, "summary", lambda *_args, **_kwargs: summary)

    out = summarize_nuts_diagnostics(idata)

    assert out["r_hat_max"] == pytest.approx(1.01)
    assert out["ess_bulk_min"] == pytest.approx(75.0)
    assert out["ess_tail_min"] == pytest.approx(60.0)
