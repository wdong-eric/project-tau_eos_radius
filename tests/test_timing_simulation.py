import jax.numpy as jnp
import numpy as np
import pytest

from psrspin.config import (
    EcorrAllValuesSelectionConfig,
    FlatTimingConfig,
    GaussianTimingConfig,
    MeasurementConfig,
)
from psrspin.hybrid import HybridModel
from psrspin.observations import SpinPulsar, build_timing_observation_model
from psrspin.observations.design import (
    build_discovery_linear_model,
)
from psrspin.statespace import TwoComponentTimingModel


def _torque_covariance(Q_c, Q_xitot, ratio, C12):
    Q_xic = Q_c / (1.0 + ratio) ** 2
    return jnp.array([[Q_xic, C12], [C12, Q_xitot - Q_xic]])


TORQUE_NOISE_COVARIANCE = (("Q_c", "Q_xitot", "ratio", "C12"), _torque_covariance)


def _spin_pulsar(*, retain_timing: bool = True) -> SpinPulsar:
    from discovery.pulsar import Pulsar

    row_order = np.array([1, 2, 3, 0], dtype=np.int64)
    times = np.array([20.0, 0.0, 0.2, 10.0], dtype=np.float64)[row_order]
    uncertainty_s = np.array([1.0, 1.5, 2.0, 1.2]) * 1.0e-5
    frequency_mhz = np.array([1400.0, 700.0, 900.0, 1200.0])
    timing_design_matrix = np.array([[0.4], [-1.0], [0.5], [0.2]])
    pulsar = Pulsar()
    pulsar.name = "J1234+5678"
    pulsar.residuals = np.zeros(times.size)
    pulsar.toas = times
    pulsar.toaerrs = uncertainty_s[row_order]
    pulsar.freqs = frequency_mhz[row_order]
    pulsar.pos = np.array([1.0, 0.0, 0.0])
    pulsar.Mmat = (
        timing_design_matrix[row_order] if retain_timing else np.empty((times.size, 0))
    )
    pulsar.fitpars = ("PX",) if retain_timing else ()
    pulsar.flags = {"be": np.full(times.size, "A")}
    return SpinPulsar(
        pulsar=pulsar,
        state_time_s=times,
        omega_ref_rad_s=100.0,
        timing_design_units=("mas",) if retain_timing else (),
    )


def _hybrid_model_and_parameters(*, flat_timing=False, retain_timing=True):
    spin_pulsar = _spin_pulsar(retain_timing=retain_timing)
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
        timing=(
            FlatTimingConfig()
            if flat_timing
            else GaussianTimingConfig(
                labels=spin_pulsar.pulsar.fitpars,
                units=spin_pulsar.timing_design_units,
                covariance=np.array([[4.0e-10]]),
            )
        ),
    )
    hybrid_model = HybridModel(
        TwoComponentTimingModel(
            measurement_model.state_time_s,
            torque_noise_covariance=TORQUE_NOISE_COVARIANCE,
        ),
        measurement_model,
        linear_design_model,
    )
    parameters = {
        "tau": 30.0,
        "lag": 3.0e-3,
        "delta_omgc_dot": 0.0,
        "ratio": 0.25,
        "Q_xitot": 0.0,
        "Q_c": 0.0,
        "C12": 0.0,
        "delta_phic_0": 0.02,
        "delta_omgc_0": 0.0,
        "delta_lag_0": 1.0e-3,
    }
    for name in measurement_model.parameter_names:
        if name.endswith("_efac"):
            parameters[name] = 1.0
        elif name.endswith(("_log10_t2equad", "_log10_ecorr")):
            parameters[name] = -8.0
        else:  # pragma: no cover - declared measurement parameter contract
            raise AssertionError(name)
    return hybrid_model, parameters


def test_canonical_simulator_uses_hybrid_components_and_positional_row_order():
    hybrid_model, parameters = _hybrid_model_and_parameters()
    simulation = hybrid_model.simulate_hybrid_residuals(parameters, seed=314)
    kf_inputs, design_matrix = hybrid_model.prepare(parameters)

    assert simulation.residual_s.shape == (4,)
    assert simulation.simulated_physical_states.shape == (3, 3)
    assert simulation.latent_coefficients.shape == (1,)
    np.testing.assert_array_equal(simulation.simulated_physical_states[0], kf_inputs.x0)
    for block in range(1, simulation.simulated_physical_states.shape[0]):
        expected = np.asarray(
            kf_inputs.F[block - 1]
        ) @ simulation.simulated_physical_states[block - 1] + np.asarray(
            kf_inputs.B[block - 1]
        )
        np.testing.assert_allclose(
            simulation.simulated_physical_states[block], expected
        )

    for block, rows in enumerate(hybrid_model.measurement_model.row_indices_by_block):
        size = rows.size
        np.testing.assert_allclose(
            simulation.physical_residual_s[rows],
            np.asarray(kf_inputs.H[block, :size])
            @ simulation.simulated_physical_states[block],
        )
        np.testing.assert_allclose(
            simulation.linear_component_residual_s[rows],
            np.asarray(design_matrix[block, :size]) @ simulation.latent_coefficients,
        )
    np.testing.assert_allclose(
        simulation.residual_s,
        simulation.physical_residual_s
        + simulation.linear_component_residual_s
        + simulation.measurement_noise_s,
    )

    first_rows = hybrid_model.measurement_model.row_indices_by_block[0]
    first_phase = simulation.simulated_physical_states[0, 0]
    np.testing.assert_allclose(
        simulation.physical_residual_s[first_rows], -first_phase / 100.0
    )


def test_canonical_simulator_is_seed_reproducible():
    hybrid_model, parameters = _hybrid_model_and_parameters()
    first = hybrid_model.simulate_hybrid_residuals(parameters, seed=2718)
    replay = hybrid_model.simulate_hybrid_residuals(parameters, seed=2718)
    other = hybrid_model.simulate_hybrid_residuals(parameters, seed=2719)

    for name in (
        "residual_s",
        "simulated_physical_states",
        "physical_residual_s",
        "linear_component_residual_s",
        "measurement_noise_s",
        "latent_coefficients",
    ):
        np.testing.assert_array_equal(getattr(first, name), getattr(replay, name))
    assert not np.array_equal(first.residual_s, other.residual_s)


def test_canonical_simulator_rejects_improper_flat_physical_parameters():
    explicit_model, parameters = _hybrid_model_and_parameters()
    flat_model = HybridModel(
        TwoComponentTimingModel(
            explicit_model.measurement_model.state_time_s,
            marginalize_phase_spin_spindown=True,
            torque_noise_covariance=TORQUE_NOISE_COVARIANCE,
        ),
        explicit_model.measurement_model,
        explicit_model.linear_design_model,
    )
    flat_parameters = {name: parameters[name] for name in flat_model.parameter_names}

    with pytest.raises(
        ValueError,
        match=r"improper-flat.*delta_omgc_0.*delta_omgc_dot.*delta_phic_0",
    ):
        flat_model.simulate_hybrid_residuals(flat_parameters, seed=314)


@pytest.mark.parametrize("flat_physical", (False, True))
def test_canonical_simulator_rejects_improper_flat_timing_components(flat_physical):
    model, parameters = _hybrid_model_and_parameters(flat_timing=True)
    if flat_physical:
        model = HybridModel(
            TwoComponentTimingModel(
                model.measurement_model.state_time_s,
                marginalize_phase_spin_spindown=True,
                torque_noise_covariance=TORQUE_NOISE_COVARIANCE,
            ),
            model.measurement_model,
            model.linear_design_model,
        )
    parameters = {name: parameters[name] for name in model.parameter_names}

    assert model.n_improper_flat_coeffs == (4 if flat_physical else 1)
    with pytest.raises(ValueError, match=r"improper-flat components:.*PX") as error:
        model.simulate_hybrid_residuals(parameters, seed=314)
    for name in model.improper_flat_component_names:
        assert name in str(error.value)


def test_canonical_simulator_allows_flat_mode_without_retained_columns():
    model, parameters = _hybrid_model_and_parameters(
        flat_timing=True, retain_timing=False
    )

    simulation = model.simulate_hybrid_residuals(parameters, seed=314)

    assert model.n_improper_flat_coeffs == 0
    assert model.improper_flat_component_names == ()
    assert simulation.latent_coefficients.shape == (0,)
    np.testing.assert_array_equal(simulation.linear_component_residual_s, np.zeros(4))
    np.testing.assert_allclose(
        simulation.residual_s,
        simulation.physical_residual_s + simulation.measurement_noise_s,
    )
    assert np.all(np.isfinite(simulation.residual_s))


@pytest.mark.parametrize(
    "initial_delta_lag",
    ("explicit_parameter", "stationary_marginalized", "scaled_stationary_marginalized"),
)
@pytest.mark.parametrize("coordinates", ["phic_omgc_omgs", "phic_omgc_xsdlag"])
def test_conditional_flat_simulation_matches_explicit_physical_injection(
    initial_delta_lag, coordinates
):
    template, parameters = _hybrid_model_and_parameters(flat_timing=True)
    parameters.update(
        Q_xitot=1.0e-14,
        Q_c=1.0e-14 * 0.4 * 1.25**2,
        C12=-0.2e-14,
        delta_omgc_0=1.0e-5,
        delta_omgc_dot=-3.0e-7,
    )
    if coordinates == "phic_omgc_xsdlag":
        parameters.pop("lag")
    if initial_delta_lag != "explicit_parameter":
        parameters.pop("delta_lag_0")
    if initial_delta_lag == "scaled_stationary_marginalized":
        parameters["initial_lag_variance_multiplier"] = 100.0
    explicit = HybridModel(
        TwoComponentTimingModel(
            template.measurement_model.state_time_s,
            initial_delta_lag=initial_delta_lag,
            state_coordinates=coordinates,
            torque_noise_covariance=TORQUE_NOISE_COVARIANCE,
        ),
        template.measurement_model,
        template.linear_design_model,
    )
    marginalized = HybridModel(
        TwoComponentTimingModel(
            template.measurement_model.state_time_s,
            initial_delta_lag=initial_delta_lag,
            state_coordinates=coordinates,
            marginalize_phase_spin_spindown=True,
            torque_noise_covariance=TORQUE_NOISE_COVARIANCE,
        ),
        template.measurement_model,
        template.linear_design_model,
    )
    flat = {
        name: parameters[name]
        for name in marginalized.physical_model.flat_parameter_names
    }
    conditional_parameters = {
        name: parameters[name] for name in marginalized.parameter_names
    }
    timing_value = 2.0e-5
    reference = explicit.simulate_hybrid_residuals(
        parameters, seed=314, flat_coefficients={"PX": timing_value}
    )
    simulation = marginalized.simulate_hybrid_residuals(
        conditional_parameters, seed=314, flat_coefficients={**flat, "PX": timing_value}
    )
    np.testing.assert_allclose(
        simulation.simulated_physical_states,
        reference.simulated_physical_states,
        rtol=1.0e-13,
        atol=1.0e-17,
    )
    np.testing.assert_allclose(
        simulation.residual_s, reference.residual_s, rtol=1.0e-13
    )
    np.testing.assert_array_equal(
        simulation.measurement_noise_s, reference.measurement_noise_s
    )
    np.testing.assert_allclose(
        simulation.linear_component_residual_s,
        np.asarray(template.linear_design_model.improper_flat_design_matrix)[:, 0]
        * timing_value,
    )
    if marginalized.physical_model.marginalize_initial_delta_lag:
        dynamics = marginalized.physical_model.prepare_dynamics(conditional_parameters)
        initial_mean = np.asarray(dynamics.x0)
        spin_offset = flat["delta_omgc_0"] if coordinates == "phic_omgc_omgs" else 0.0
        assert (
            simulation.simulated_physical_states[0, 2] != initial_mean[2] + spin_offset
        )


@pytest.mark.parametrize(
    "coefficients", [{}, {"PX": 0.0, "unknown": 0.0}, {"PX": float("nan")}]
)
def test_conditional_flat_simulation_rejects_missing_unknown_or_nonfinite(coefficients):
    model, parameters = _hybrid_model_and_parameters(flat_timing=True)
    with pytest.raises(ValueError):
        model.simulate_hybrid_residuals(
            parameters, seed=314, flat_coefficients=coefficients
        )
