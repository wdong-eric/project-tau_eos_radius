from __future__ import annotations

from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from psrspin.adapters.discovery_linear_model import (
    build_discovery_linear_model,
)
from psrspin.adapters.discovery_measurement import build_discovery_measurement_adapter
from psrspin.likelihood import HybridLikelihood
from psrspin.observations.timing_blocks import build_timing_measurement_block_layout
from psrspin.parameters import ParameterDomain, ParameterRegistry, ParameterSpec
from psrspin.runtime import _run_nuts
from psrspin.sampling import (
    load_nested_results,
    run_numpyro_model_nested,
    run_numpyro_model_nuts,
    summarize_nuts_diagnostics,
)
from psrspin.sampling.nested import load_nested_checkpoint
from psrspin.simulation import simulate_hybrid_residuals
from psrspin.statespace import TwoComponentTimingModel
from psrspin.timing_dataset import TimingDataset

pytestmark = pytest.mark.sampler_slow

PHASE_TRUTH_RAD = 0.02
PHASE_RECOVERY_TOLERANCE_RAD = 0.003


class _LogUniformLikelihood:
    physical_parameter_names = ("scale",)
    measurement_parameter_names = ()
    linear_model_parameter_names = ()
    parameter_names = ("scale",)
    required_fixed_parameter_names = ()
    parameter_domains = {
        "scale": ParameterDomain(low=0.0, low_inclusive=False)
    }

    def __call__(self, parameters):
        offset = (jnp.log(parameters["scale"]) - jnp.log(1.0e5)) / 0.25
        return -0.5 * offset**2


def _dataset(residual_s=None) -> TimingDataset:
    n_rows = 10
    times = 1.0e3 * np.arange(n_rows, dtype=np.float64)
    uncertainty_s = 2.0e-5
    if residual_s is None:
        residual_s = np.zeros(n_rows, dtype=np.float64)
    return TimingDataset(
        pulsar_name="J1234+5678",
        residual_s=np.asarray(residual_s, dtype=np.float64),
        site_toa_mjd=(
            np.longdouble("60000")
            + times.astype(np.longdouble) / np.longdouble("86400")
        ),
        site_time_scale=np.repeat("tdb", n_rows),
        ssb_toa_s=times,
        state_time_s=times,
        time_origin_mjd_tdb=np.longdouble("60000"),
        nominal_uncertainty_s=np.full(n_rows, uncertainty_s),
        frequency_mhz=np.linspace(800.0, 1400.0, n_rows),
        backend_flags=np.full(n_rows, "A"),
        omega_ref_rad_s=np.full(n_rows, 100.0),
        sky_position_icrs=np.array([1.0, 0.0, 0.0]),
        timing_design_matrix=np.empty((n_rows, 0), dtype=np.float64),
        timing_design_labels=(),
        timing_design_units=(),
        removed_owned_labels=("Offset", "F0", "F1"),
        row_id=np.arange(n_rows),
        input_hashes=(("input.par", "a" * 64), ("input.tim", "b" * 64)),
        software_versions=(("discovery", "pinned-test"),),
        provenance=(("adapter", "sampler-test"),),
    )


def _hybrid_likelihood(dataset):
    measurement_noise_model = build_discovery_measurement_adapter(dataset)
    measurement_block_layout = build_timing_measurement_block_layout(
        dataset, measurement_noise_model
    )
    linear_model = build_discovery_linear_model(
        dataset,
        n_dm_fourier_modes=0,
        n_chromatic_fourier_modes=0,
        n_achromatic_robustness_fourier_modes=0,
        timing_prior=None,
    )
    likelihood = HybridLikelihood(
        TwoComponentTimingModel.for_hybrid(measurement_block_layout.state_time_s),
        measurement_noise_model,
        measurement_block_layout,
        linear_model,
    )
    return likelihood, measurement_noise_model


@pytest.fixture(scope="module")
def sampler_case():
    truth_likelihood, truth_measurement = _hybrid_likelihood(_dataset())
    truth = {
        "tau": 2.0e4,
        "lag": 4.0e-6,
        "delta_omgc_dot": 0.0,
        "ratio": 0.25,
        "Q_xitot": 0.0,
        "p_xic": 0.4,
        "delta_phic_0": PHASE_TRUTH_RAD,
        "delta_omgc_0": 0.0,
        "delta_lag_0": 2.0e-6,
    }
    for name in truth_measurement.parameter_names:
        if name.endswith("_efac"):
            truth[name] = 1.0
        elif name.endswith(("_log10_t2equad", "_log10_ecorr")):
            truth[name] = -8.0
        else:  # pragma: no cover - pinned Discovery factory contract
            raise AssertionError(
                f"unexpected Discovery measurement parameter {name!r}"
            )
    simulated = simulate_hybrid_residuals(truth_likelihood, truth, seed=20260815)
    likelihood, measurement_noise_model = _hybrid_likelihood(
        _dataset(simulated.residual_s)
    )

    specifications = {
        name: (
            ParameterSpec("uniform", low=0.0, high=0.04)
            if name == "delta_phic_0"
            else ParameterSpec("fixed", value=value)
        )
        for name, value in truth.items()
    }
    for name in measurement_noise_model.parameter_names:
        if name.endswith("_efac"):
            specifications[name] = ParameterSpec("uniform", low=0.5, high=1.5)
    registry = ParameterRegistry.from_likelihood(likelihood, specifications)
    model = registry.make_numpyro_model(likelihood)
    return likelihood, registry, model


def _assert_phase_recovery(samples):
    values = np.asarray(samples, dtype=np.float64)
    assert np.isfinite(values).all()
    assert abs(float(np.mean(values)) - PHASE_TRUTH_RAD) < (
        PHASE_RECOVERY_TOLERANCE_RAD
    )


def _likelihood_at_posterior_mean(likelihood, registry, posterior):
    parameters = dict(registry.fixed_values)
    parameters.update(
        {
            name: float(np.mean(posterior[name]))
            for name in registry.sampled_names
        }
    )
    return float(likelihood(parameters))


def test_registry_model_recovers_phase_with_nuts(sampler_case):
    likelihood, registry, model = sampler_case
    efac_name = next(
        name for name in registry.sampled_names if name.endswith("_efac")
    )
    assert registry.sampled_names == ("delta_phic_0", efac_name)
    assert model._psrspin_sampled_param_names == registry.sampled_names

    idata = run_numpyro_model_nuts(
        model,
        init_values={"delta_phic_0": PHASE_TRUTH_RAD, efac_name: 1.0},
        num_warmup=100,
        num_samples=120,
        num_chains=1,
        chain_method="sequential",
        seed=731,
        acceptance_prob=0.85,
        progress_bar=False,
    )

    assert set(idata.posterior.data_vars) == set(registry.sampled_names)
    phase = np.asarray(idata.posterior["delta_phic_0"])
    _assert_phase_recovery(phase)
    efac = np.asarray(idata.posterior[efac_name])
    assert np.isfinite(efac).all()
    assert np.all((0.5 < efac) & (efac < 1.5))
    assert np.isfinite(np.asarray(idata.sample_stats["lp"])).all()
    assert np.isfinite(
        _likelihood_at_posterior_mean(likelihood, registry, idata.posterior)
    )

    diagnostics = summarize_nuts_diagnostics(idata)
    assert diagnostics["divergence_count"] == 0
    assert 0.5 < diagnostics["acceptance_rate_mean"] <= 1.0
    assert 1 <= diagnostics["n_steps_median"] <= diagnostics["n_steps_max"]


def test_runtime_two_chain_log_uniform_initialization_is_in_model_space():
    likelihood = _LogUniformLikelihood()
    registry = ParameterRegistry.from_likelihood(
        likelihood,
        {"scale": ParameterSpec("log_uniform", low=1.0e3, high=1.0e7)},
    )
    sampler = SimpleNamespace(
        seed=419,
        num_warmup=80,
        num_samples=80,
        num_chains=2,
        chain_method="sequential",
        target_accept=0.85,
    )
    runtime = SimpleNamespace(
        config=SimpleNamespace(sampler=sampler),
        registry=registry,
        numpyro_model=registry.make_numpyro_model(likelihood),
    )

    idata = _run_nuts(runtime, progress_bar=False)

    scale = np.asarray(idata.posterior["scale"], dtype=np.float64)
    assert scale.shape == (2, sampler.num_samples)
    assert np.isfinite(scale).all()
    assert np.all((1.0e3 < scale) & (scale < 1.0e7))
    assert np.all(np.std(scale, axis=1) > 0.0)
    assert abs(float(np.mean(np.log(scale))) - np.log(1.0e5)) < 0.2
    assert not np.asarray(idata.sample_stats["diverging"]).any()


def test_same_registry_model_recovers_phase_with_local_jaxns(
    sampler_case, tmp_path
):
    likelihood, registry, model = sampler_case
    results_path = tmp_path / "hybrid_nested_results.json"
    checkpoint_path = tmp_path / "hybrid_nested_checkpoint.json"
    sampler_options = {
        "num_samples": 120,
        "seed": 947,
        "constructor_kwargs": {
            "num_live_points": 32,
            "max_samples": 1000,
            "verbose": False,
        },
        "termination_kwargs": {"dlogZ": 0.3},
        "results_path": str(results_path),
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_every": 20,
    }
    idata = run_numpyro_model_nested(model, **sampler_options)

    assert set(idata.posterior.data_vars) == set(registry.sampled_names)
    phase = np.asarray(idata.posterior["delta_phic_0"])
    _assert_phase_recovery(phase)
    assert np.isfinite(
        _likelihood_at_posterior_mean(likelihood, registry, idata.posterior)
    )
    for name in ("log_z_mean", "log_z_uncert", "ess", "information"):
        assert np.isfinite(idata.attrs[name])
    assert idata.attrs["ess"] > 1.0
    assert idata.attrs["information"] > 0.0
    assert idata.attrs["total_num_likelihood_evaluations"] > 0
    assert results_path.exists()
    assert checkpoint_path.exists()

    raw = load_nested_results(str(results_path))
    n_raw = int(raw.total_num_samples)
    assert np.isfinite(np.asarray(raw.log_L_samples)[:n_raw]).all()
    assert np.isfinite(np.asarray(raw.log_dp_mean)[:n_raw]).all()
    assert set(raw.samples) == set(registry.sampled_names)
    checkpoint = load_nested_checkpoint(str(checkpoint_path))
    assert checkpoint.metadata.phase == "complete"
    assert checkpoint.metadata.param_names == list(registry.sampled_names)

    replay = run_numpyro_model_nested(model, **sampler_options)
    assert replay.attrs["nested_resumed_from_checkpoint"] == 1
    assert replay.attrs["log_z_mean"] == idata.attrs["log_z_mean"]
    for name in registry.sampled_names:
        np.testing.assert_array_equal(replay.posterior[name], idata.posterior[name])
