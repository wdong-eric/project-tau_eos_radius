import arviz as az
import jax.numpy as jnp
import numpy as np
import pytest

from psrspin.config import (
    EcorrAllValuesSelectionConfig,
    FlatTimingConfig,
    MeasurementConfig,
)
from psrspin.hybrid import HybridModel
from psrspin.inference import run_numpyro_model_nuts, summarize_nuts_diagnostics
from psrspin.observations import SpinPulsar, build_timing_observation_model
from psrspin.observations.design import build_discovery_linear_model
from psrspin.parameters import (
    FixedParameterSpec,
    LogUniformParameterSpec,
    ParameterRegistry,
    UniformParameterSpec,
)
from psrspin.reference import materialize_state_space_observation_moments
from psrspin.statespace import TwoComponentTimingModel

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


def _spin_pulsar(residual_s: np.ndarray | None = None) -> SpinPulsar:
    from discovery.pulsar import Pulsar

    times = TAU_TRUTH_S * NORMALIZED_TIMES
    if residual_s is None:
        residual_s = np.zeros(times.size, dtype=np.float64)
    pulsar = Pulsar()
    pulsar.name = "J1234+5678"
    pulsar.residuals = np.asarray(residual_s, dtype=np.float64)
    pulsar.toas = times
    pulsar.toaerrs = np.full(times.size, 2.0e-6)
    pulsar.freqs = np.linspace(800.0, 1400.0, times.size)
    pulsar.pos = np.array([1.0, 0.0, 0.0])
    pulsar.Mmat = np.empty((times.size, 0), dtype=np.float64)
    pulsar.fitpars = ()
    pulsar.flags = {"be": np.full(times.size, "A")}
    return SpinPulsar(
        pulsar=pulsar,
        state_time_s=times,
        omega_ref_rad_s=100.0,
        timing_design_units=(),
    )


def _hybrid_model(spin_pulsar):
    measurement_model = build_timing_observation_model(
        spin_pulsar,
        config=MeasurementConfig(
            selection_flag="be",
            equad_convention="t2equad",
            ecorr_selection=(
                EcorrAllValuesSelectionConfig(kind="all_values", flag="be"),
            ),
        ),
    )
    linear_design_model = build_discovery_linear_model(
        spin_pulsar.to_discovery_det_timing_design_view(),
        spin_pulsar.to_discovery_fourier_view(),
        n_dm_fourier_modes=0,
        n_chromatic_fourier_modes=0,
        n_achromatic_robustness_fourier_modes=0,
        timing=FlatTimingConfig(),
    )
    return (
        HybridModel(
            TwoComponentTimingModel(
                measurement_model.state_time_s,
                torque_noise_covariance=(
                    ("Q_c", "Q_xitot", "ratio"),
                    lambda Q_c, Q_xitot, ratio: jnp.diag(
                        jnp.array(
                            [
                                Q_c / (1.0 + ratio) ** 2,
                                Q_xitot - Q_c / (1.0 + ratio) ** 2,
                            ]
                        )
                    ),
                ),
            ),
            measurement_model,
            linear_design_model,
        ),
        measurement_model,
    )


def _truth(observation_model):
    parameters = {
        "tau": TAU_TRUTH_S,
        "lag": 4.0e-6,
        "delta_omgc_dot": 0.0,
        "ratio": 0.25,
        "Q_xitot": 0.0,
        "Q_c": 0.0,
        "delta_phic_0": 0.02,
        "delta_omgc_0": 3.0e-7,
        "delta_lag_0": 2.0e-6,
    }
    for name in observation_model.parameter_names:
        parameters[name] = 1.0 if name.endswith("_efac") else -8.0
    return parameters


def _injected_case():
    truth_hybrid_model, truth_measurement_model = _hybrid_model(_spin_pulsar())
    truth = _truth(truth_measurement_model)
    simulation = truth_hybrid_model.simulate_hybrid_residuals(truth, seed=20260816)
    fit_hybrid_model, _ = _hybrid_model(_spin_pulsar(simulation.residual_s))
    return truth_hybrid_model, fit_hybrid_model, truth, simulation


def test_equilibrium_lag_is_not_identifiable_from_crust_phase():
    truth_hybrid_model, fit_hybrid_model, truth, simulation = _injected_case()
    alternate = {**truth, "lag": -9.0e-4}
    alternate_simulation = truth_hybrid_model.simulate_hybrid_residuals(
        alternate, seed=20260816
    )

    np.testing.assert_allclose(
        alternate_simulation.physical_residual_s,
        simulation.physical_residual_s,
        rtol=0.0,
        atol=2.0e-16,
    )
    assert not np.allclose(
        alternate_simulation.simulated_physical_states[:, 2],
        simulation.simulated_physical_states[:, 2],
        rtol=0.0,
        atol=1.0e-8,
    )
    assert float(fit_hybrid_model.log_likelihood(alternate)) == pytest.approx(
        float(fit_hybrid_model.log_likelihood(truth)), rel=0.0, abs=2.0e-10
    )


def test_ratio_and_delta_lag_are_degenerate_in_deterministic_crust_phase():
    truth_hybrid_model, fit_hybrid_model, truth, simulation = _injected_case()
    alternate = {**truth, "ratio": 4.0, "delta_lag_0": 5.0e-7}
    alternate_simulation = truth_hybrid_model.simulate_hybrid_residuals(
        alternate, seed=20260816
    )

    original_amplitude = truth["ratio"] / (1.0 + truth["ratio"]) * truth["delta_lag_0"]
    alternate_amplitude = (
        alternate["ratio"] / (1.0 + alternate["ratio"]) * alternate["delta_lag_0"]
    )
    assert alternate_amplitude == pytest.approx(original_amplitude)
    np.testing.assert_allclose(
        alternate_simulation.physical_residual_s,
        simulation.physical_residual_s,
        rtol=0.0,
        atol=2.0e-16,
    )
    assert not np.allclose(
        alternate_simulation.simulated_physical_states[:, 2],
        simulation.simulated_physical_states[:, 2],
        rtol=0.0,
        atol=1.0e-8,
    )
    assert float(fit_hybrid_model.log_likelihood(alternate)) == pytest.approx(
        float(fit_hybrid_model.log_likelihood(truth)), rel=0.0, abs=2.0e-10
    )


def test_stochastic_covariance_breaks_ratio_degeneracy_with_crust_torque_noise():
    hybrid_model, measurement_model = _hybrid_model(_spin_pulsar())
    truth = {
        **_truth(measurement_model),
        "Q_xitot": 1.0e-18,
        "Q_c": 1.0e-18 * 0.4 * 1.25**2,
    }
    alternate = {
        **truth,
        "ratio": 1.0,
        "delta_lag_0": 8.0e-7,
        "Q_c": truth["Q_c"] * (2.0 / 1.25) ** 2,
    }

    truth_moments = materialize_state_space_observation_moments(
        hybrid_model.prepare(truth)[0]
    )
    alternate_moments = materialize_state_space_observation_moments(
        hybrid_model.prepare(alternate)[0]
    )
    dot_moments = materialize_state_space_observation_moments(
        hybrid_model.prepare({**truth, "delta_omgc_dot": 1.0e-12})[0]
    )

    np.testing.assert_allclose(
        alternate_moments.mean, truth_moments.mean, rtol=0.0, atol=2.0e-16
    )
    assert (
        np.max(
            np.abs(np.asarray(alternate_moments.covariance - truth_moments.covariance))
        )
        > 1.0e-10
    )
    np.testing.assert_array_equal(dot_moments.covariance, truth_moments.covariance)


def test_ratio_degeneracy_survives_pure_superfluid_torque_noise():
    hybrid_model, measurement_model = _hybrid_model(_spin_pulsar())
    truth = {
        **_truth(measurement_model),
        "Q_xitot": 1.0e-18,
        "Q_c": 0.0,
    }
    alternate = {**truth, "ratio": 1.0, "delta_lag_0": 8.0e-7}
    truth_moments = materialize_state_space_observation_moments(
        hybrid_model.prepare(truth)[0]
    )
    alternate_moments = materialize_state_space_observation_moments(
        hybrid_model.prepare(alternate)[0]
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
    _, hybrid_model, truth, _ = _injected_case()
    prior_bounds = {
        "delta_lag_0": (-6.0e-6, 8.0e-6),
        "delta_omgc_0": (-1.0e-6, 1.0e-6),
        "delta_phic_0": (0.0, 0.04),
        "tau": (4.0e3, 1.0e5),
    }
    specifications = {
        name: FixedParameterSpec(value=value) for name, value in truth.items()
    }
    for name, (low, high) in prior_bounds.items():
        specifications[name] = (
            LogUniformParameterSpec(low=low, high=high)
            if name == "tau"
            else UniformParameterSpec(low=low, high=high)
        )

    registry = ParameterRegistry.from_hybrid_model(hybrid_model, specifications)
    assert registry.sampled_names == (
        "delta_lag_0",
        "delta_omgc_0",
        "delta_phic_0",
        "tau",
    )
    idata = run_numpyro_model_nuts(
        registry.make_numpyro_model(hybrid_model),
        num_warmup=500,
        num_samples_per_chain=1000,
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
