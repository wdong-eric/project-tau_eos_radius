import arviz as az
import numpy as np
import pytest

from psrspin.adapters.discovery_linear_model import build_discovery_linear_model
from psrspin.adapters.discovery_measurement import build_discovery_measurement_adapter
from psrspin.likelihood import HybridLikelihood
from psrspin.observations.timing_blocks import build_timing_measurement_block_layout
from psrspin.parameters import ParameterRegistry, ParameterSpec
from psrspin.reference import materialize_state_space_observation_moments
from psrspin.sampling import run_numpyro_model_nuts, summarize_nuts_diagnostics
from psrspin.simulation import simulate_hybrid_residuals
from psrspin.statespace import TwoComponentTimingModel
from psrspin.timing_dataset import TimingDataset

TAU_TRUTH_S = 2.0e4
NORMALIZED_TIMES = np.array(
    [
        0.0,
        0.002,
        0.006,
        0.015,
        0.035,
        0.07,
        0.12,
        0.2,
        0.32,
        0.5,
        0.75,
        1.0,
        1.35,
        1.75,
        2.2,
        2.8,
        3.5,
        4.3,
        5.2,
        6.2,
    ],
    dtype=np.float64,
)


def _dataset(residual_s: np.ndarray | None = None) -> TimingDataset:
    times = TAU_TRUTH_S * NORMALIZED_TIMES
    if residual_s is None:
        residual_s = np.zeros(times.size, dtype=np.float64)
    time_origin_mjd_tdb = np.longdouble("60000")
    return TimingDataset(
        pulsar_name="J1234+5678",
        residual_s=np.asarray(residual_s, dtype=np.float64),
        site_toa_mjd=(
            time_origin_mjd_tdb
            + times.astype(np.longdouble) / np.longdouble("86400")
        ),
        site_time_scale=np.full(times.size, "tdb"),
        ssb_toa_s=times,
        state_time_s=times,
        time_origin_mjd_tdb=time_origin_mjd_tdb,
        nominal_uncertainty_s=np.full(times.size, 2.0e-6),
        frequency_mhz=np.linspace(800.0, 1400.0, times.size),
        backend_flags=np.full(times.size, "A"),
        omega_ref_rad_s=np.full(times.size, 100.0),
        sky_position_icrs=np.array([1.0, 0.0, 0.0]),
        timing_design_matrix=np.empty((times.size, 0), dtype=np.float64),
        timing_design_labels=(),
        timing_design_units=(),
        removed_owned_labels=("Offset", "F0", "F1"),
        row_id=np.arange(times.size, dtype=np.int64),
        input_hashes=(("synthetic_physical_recovery", "a" * 64),),
        software_versions=(("generator", "test_fixture_v1"),),
        provenance=(("synthetic_clock", "identity_tdb"),),
    )


def _likelihood(dataset):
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
    return (
        HybridLikelihood(
            TwoComponentTimingModel.for_hybrid(
                measurement_block_layout.state_time_s
            ),
            measurement_noise_model,
            measurement_block_layout,
            linear_model,
        ),
        measurement_noise_model,
    )


def _truth(measurement_noise_model):
    parameters = {
        "tau": TAU_TRUTH_S,
        "lag": 4.0e-6,
        "delta_omgc_dot": 0.0,
        "ratio": 0.25,
        "Q_xitot": 0.0,
        "p_xic": 0.4,
        "delta_phic_0": 0.02,
        "delta_omgc_0": 3.0e-7,
        "delta_lag_0": 2.0e-6,
    }
    for name in measurement_noise_model.parameter_names:
        parameters[name] = 1.0 if name.endswith("_efac") else -8.0
    return parameters


def _injected_case():
    truth_likelihood, truth_measurement = _likelihood(_dataset())
    truth = _truth(truth_measurement)
    simulation = simulate_hybrid_residuals(truth_likelihood, truth, seed=20260816)
    fit_likelihood, _ = _likelihood(_dataset(simulation.residual_s))
    return truth_likelihood, fit_likelihood, truth, simulation


def test_equilibrium_lag_is_not_identifiable_from_crust_phase():
    truth_likelihood, fit_likelihood, truth, simulation = _injected_case()
    alternate = {**truth, "lag": -9.0e-4}
    alternate_simulation = simulate_hybrid_residuals(
        truth_likelihood, alternate, seed=20260816
    )

    np.testing.assert_allclose(
        alternate_simulation.physical_residual_s,
        simulation.physical_residual_s,
        rtol=0.0,
        atol=2.0e-16,
    )
    assert not np.allclose(
        alternate_simulation.physical_state_by_block[:, 2],
        simulation.physical_state_by_block[:, 2],
        rtol=0.0,
        atol=1.0e-8,
    )
    assert float(fit_likelihood(alternate)) == pytest.approx(
        float(fit_likelihood(truth)), rel=0.0, abs=2.0e-10
    )


def test_ratio_and_delta_lag_are_degenerate_in_deterministic_crust_phase():
    truth_likelihood, fit_likelihood, truth, simulation = _injected_case()
    alternate = {**truth, "ratio": 4.0, "delta_lag_0": 5.0e-7}
    alternate_simulation = simulate_hybrid_residuals(
        truth_likelihood, alternate, seed=20260816
    )

    original_amplitude = truth["ratio"] / (1.0 + truth["ratio"]) * truth[
        "delta_lag_0"
    ]
    alternate_amplitude = (
        alternate["ratio"]
        / (1.0 + alternate["ratio"])
        * alternate["delta_lag_0"]
    )
    assert alternate_amplitude == pytest.approx(original_amplitude)
    np.testing.assert_allclose(
        alternate_simulation.physical_residual_s,
        simulation.physical_residual_s,
        rtol=0.0,
        atol=2.0e-16,
    )
    assert not np.allclose(
        alternate_simulation.physical_state_by_block[:, 2],
        simulation.physical_state_by_block[:, 2],
        rtol=0.0,
        atol=1.0e-8,
    )
    assert float(fit_likelihood(alternate)) == pytest.approx(
        float(fit_likelihood(truth)), rel=0.0, abs=2.0e-10
    )


def test_stochastic_covariance_breaks_ratio_degeneracy_with_crust_torque_noise():
    likelihood, measurement_noise_model = _likelihood(_dataset())
    truth = {
        **_truth(measurement_noise_model),
        "Q_xitot": 1.0e-18,
        "p_xic": 0.4,
    }
    alternate = {**truth, "ratio": 1.0, "delta_lag_0": 8.0e-7}

    truth_moments = materialize_state_space_observation_moments(
        likelihood.prepare(truth)[0]
    )
    alternate_moments = materialize_state_space_observation_moments(
        likelihood.prepare(alternate)[0]
    )
    dot_moments = materialize_state_space_observation_moments(
        likelihood.prepare({**truth, "delta_omgc_dot": 1.0e-12})[0]
    )

    np.testing.assert_allclose(
        alternate_moments.mean, truth_moments.mean, rtol=0.0, atol=2.0e-16
    )
    assert np.max(
        np.abs(np.asarray(alternate_moments.covariance - truth_moments.covariance))
    ) > 1.0e-10
    np.testing.assert_array_equal(dot_moments.covariance, truth_moments.covariance)


def test_ratio_degeneracy_survives_pure_superfluid_torque_noise():
    likelihood, measurement_noise_model = _likelihood(_dataset())
    truth = {
        **_truth(measurement_noise_model),
        "Q_xitot": 1.0e-18,
        "p_xic": 0.0,
    }
    alternate = {**truth, "ratio": 1.0, "delta_lag_0": 8.0e-7}
    truth_moments = materialize_state_space_observation_moments(
        likelihood.prepare(truth)[0]
    )
    alternate_moments = materialize_state_space_observation_moments(
        likelihood.prepare(alternate)[0]
    )

    np.testing.assert_allclose(
        alternate_moments.mean, truth_moments.mean, rtol=0.0, atol=2.0e-16
    )
    np.testing.assert_allclose(
        alternate_moments.covariance,
        truth_moments.covariance,
        rtol=2.0e-14,
        atol=2.0e-22,
    )


@pytest.mark.sampler_slow
def test_deterministic_two_component_relaxation_recovers_physical_parameters():
    _, likelihood, truth, _ = _injected_case()
    prior_bounds = {
        "delta_lag_0": (-6.0e-6, 8.0e-6),
        "delta_omgc_0": (-1.0e-6, 1.0e-6),
        "delta_phic_0": (0.0, 0.04),
        "tau": (4.0e3, 1.0e5),
    }
    specifications = {
        name: ParameterSpec("fixed", value=value) for name, value in truth.items()
    }
    for name, (low, high) in prior_bounds.items():
        kind = "log_uniform" if name == "tau" else "uniform"
        specifications[name] = ParameterSpec(kind, low=low, high=high)

    registry = ParameterRegistry.from_likelihood(likelihood, specifications)
    assert registry.sampled_names == (
        "delta_lag_0",
        "delta_omgc_0",
        "delta_phic_0",
        "tau",
    )
    idata = run_numpyro_model_nuts(
        registry.make_numpyro_model(likelihood),
        num_warmup=500,
        num_samples=500,
        num_chains=4,
        chain_method="sequential",
        seed=731,
        acceptance_prob=0.9,
        progress_bar=False,
    )

    assert np.isfinite(np.asarray(idata.sample_stats["lp"])).all()
    diagnostics = summarize_nuts_diagnostics(idata)
    assert diagnostics["divergence_count"] == 0
    assert 0.8 < diagnostics["acceptance_rate_mean"] <= 1.0
    assert diagnostics["r_hat_max"] < 1.01
    assert diagnostics["ess_bulk_min"] > 300.0
    assert diagnostics["ess_tail_min"] > 300.0
    summary = az.summary(
        idata,
        var_names=list(registry.sampled_names),
        hdi_prob=0.94,
        round_to="none",
    )
    assert np.isfinite(summary.to_numpy()).all()

    for name, (low, high) in prior_bounds.items():
        posterior_low = float(summary.loc[name, "hdi_3%"])
        posterior_high = float(summary.loc[name, "hdi_97%"])
        assert posterior_low < truth[name] < posterior_high
        if name == "tau":
            contraction = np.log(posterior_high / posterior_low) / np.log(high / low)
        else:
            contraction = (posterior_high - posterior_low) / (high - low)
        assert contraction < 0.15
