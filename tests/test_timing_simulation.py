import numpy as np
import pytest

from psrspin.hybrid import HybridModel
from psrspin.observations import PreparedTimingData, build_timing_observation_model
from psrspin.observations.design import (
    TimingPrior,
    build_discovery_linear_model,
)
from psrspin.statespace import TwoComponentTimingModel


def _dataset() -> PreparedTimingData:
    row_order = np.array([1, 2, 3, 0], dtype=np.int64)
    times = np.array([20.0, 0.0, 0.2, 10.0], dtype=np.float64)[row_order]
    uncertainty_s = np.array([1.0, 1.5, 2.0, 1.2]) * 1.0e-5
    frequency_mhz = np.array([1400.0, 700.0, 900.0, 1200.0])
    timing_design_matrix = np.array([[0.4], [-1.0], [0.5], [0.2]])
    return PreparedTimingData(
        pulsar_name="J1234+5678",
        residual_s=np.zeros(times.size),
        ssb_toa_s=times,
        state_time_s=times,
        nominal_uncertainty_s=uncertainty_s[row_order],
        frequency_mhz=frequency_mhz[row_order],
        backend_flags=np.full(times.size, "A"),
        omega_ref_rad_s=100.0,
        sky_position_icrs=np.array([1.0, 0.0, 0.0]),
        timing_design_matrix=timing_design_matrix[row_order],
        timing_design_labels=("PX",),
        timing_design_units=("mas",),
    )


def _hybrid_model_and_parameters():
    dataset = _dataset()
    measurement_model = build_timing_observation_model(
        dataset.to_timing_observation_view(),
        dataset.to_discovery_measurement_view(),
    )
    linear_design_model = build_discovery_linear_model(
        dataset.to_discovery_det_timing_design_view(),
        dataset.to_discovery_fourier_view(),
        n_dm_fourier_modes=0,
        n_chromatic_fourier_modes=0,
        n_achromatic_robustness_fourier_modes=0,
        timing_prior=TimingPrior(
            labels=dataset.timing_design_labels,
            units=dataset.timing_design_units,
            covariance=np.array([[4.0e-10]]),
        ),
    )
    hybrid_model = HybridModel(
        TwoComponentTimingModel(measurement_model.state_time_s),
        measurement_model,
        linear_design_model,
    )
    parameters = {
        "tau": 30.0,
        "lag": 3.0e-3,
        "delta_omgc_dot": 0.0,
        "ratio": 0.25,
        "Q_xitot": 0.0,
        "p_xic": 0.4,
        "delta_phic_0": 0.02,
        "delta_omgc_0": 0.0,
        "delta_lag_0": 1.0e-3,
    }
    for name in measurement_model.parameter_names:
        if name.endswith("_efac"):
            parameters[name] = 1.0
        elif name.endswith(("_log10_t2equad", "_log10_ecorr")):
            parameters[name] = -8.0
        else:  # pragma: no cover - pinned Discovery factory contract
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
        ),
        explicit_model.measurement_model,
        explicit_model.linear_design_model,
    )
    flat_parameters = {name: parameters[name] for name in flat_model.parameter_names}

    with pytest.raises(
        ValueError,
        match=r"improper-flat.*delta_phic_0.*delta_omgc_0.*delta_omgc_dot",
    ):
        flat_model.simulate_hybrid_residuals(flat_parameters, seed=314)
