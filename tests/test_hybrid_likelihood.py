from copy import copy
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from psrspin.config import FlatTimingConfig, GaussianTimingConfig, MeasurementConfig
from psrspin.hybrid import HybridModel
from psrspin.observations import SpinPulsar, build_timing_observation_model
from psrspin.observations.design import (
    build_discovery_linear_model,
)
from psrspin.observations.measurement_noise import (
    build_discovery_measurement_adapter,
)
from psrspin.observations.timing_blocks import build_timing_measurement_block_layout
from psrspin.reference import dense_hybrid_loglike
from psrspin.statespace import TwoComponentTimingModel, innovation_whiten


def _spin_pulsar() -> SpinPulsar:
    from discovery.pulsar import Pulsar

    ssb_time = np.array([0.0, 0.2, 0.35, 1.0e6, 1.0e6 + 0.2, 2.0e6])
    state_time = ssb_time + np.array([0.01, 0.02, 0.03, 0.01, 0.02, 0.01])
    state_time -= state_time[0]
    pulsar = Pulsar()
    pulsar.name = "J1234+5678"
    pulsar.residuals = np.array([1.0, -2.0, 1.5, -0.7, 0.5, -1.0]) * 1.0e-6
    pulsar.toas = ssb_time
    pulsar.toaerrs = np.array([1.0, 1.5, 2.0, 1.2, 1.8, 1.4]) * 1.0e-6
    pulsar.freqs = np.array([700.0, 900.0, 1200.0, 800.0, 1400.0, 1000.0])
    pulsar.pos = np.array([1.0, 0.0, 0.0])
    pulsar.Mmat = np.column_stack(
            (
                np.linspace(-1.0, 1.0, 6),
                np.array([0.3, -0.2, 0.1, 0.4, -0.1, 0.2]),
            )
        )
    pulsar.fitpars = ("PX", "DMX_0001")
    pulsar.flags = {"be": np.array(["A", "A", "B", "A", "B", "B"])}
    return SpinPulsar(
        pulsar=pulsar,
        state_time_s=state_time,
        omega_ref_rad_s=100.0,
        timing_design_units=("mas", "pc / cm3"),
    )


def _measurement_parameters(observation_model):
    parameters = {}
    for name in observation_model.parameter_names:
        if name.endswith("_efac"):
            parameters[name] = 1.1
        elif name.endswith("_log10_t2equad"):
            parameters[name] = -6.2
        elif name.endswith("_log10_ecorr"):
            parameters[name] = -6.4
        else:  # pragma: no cover - fixed by the pinned Discovery factories
            raise AssertionError(name)
    return parameters


def _linear_model_parameters(linear_model):
    parameters = {}
    for name in linear_model.parameter_names:
        if name.endswith("_log10_A"):
            parameters[name] = -14.0
        elif name.endswith("_gamma"):
            parameters[name] = 4.0
        elif name.endswith("_alpha"):
            parameters[name] = 3.0
        else:  # pragma: no cover - fixed by the pinned Discovery factories
            raise AssertionError(name)
    return parameters


def _physical_parameters():
    return {
        "tau": 8.0e5,
        "lag": 0.0,
        "delta_omgc_dot": 0.0,
        "ratio": 0.25,
        "Q_xitot": 1.0e-26,
        "p_xic": 0.4,
        "delta_phic_0": 0.0,
        "delta_omgc_0": 0.0,
        "delta_lag_0": 0.0,
    }


@pytest.fixture
def hybrid_case():
    spin_pulsar = _spin_pulsar()
    observation_model = build_timing_observation_model(
        spin_pulsar.to_timing_observation_view(),
        spin_pulsar.to_discovery_measurement_view(selection_flag="be"),
        config=MeasurementConfig(selection_flag="be", equad_convention="t2equad"),
    )
    linear_model = build_discovery_linear_model(
        spin_pulsar.to_discovery_det_timing_design_view(),
        spin_pulsar.to_discovery_fourier_view(),
        n_dm_fourier_modes=1,
        n_chromatic_fourier_modes=1,
        n_achromatic_robustness_fourier_modes=1,
        timing=GaussianTimingConfig(
            labels=spin_pulsar.pulsar.fitpars,
            units=spin_pulsar.timing_design_units,
            covariance=np.array([[4.0e-12, 1.0e-12], [1.0e-12, 9.0e-12]]),
        ),
    )
    hybrid_model = HybridModel(
        TwoComponentTimingModel(observation_model.state_time_s),
        observation_model,
        linear_model,
    )
    parameters = {
        **_physical_parameters(),
        **_measurement_parameters(observation_model),
        **_linear_model_parameters(linear_model),
    }
    return hybrid_model, linear_model, observation_model, parameters


def _dense_value(hybrid_model, linear_model, parameters):
    kf_inputs, design_matrix = hybrid_model.prepare(parameters)
    linear_model_parameters = {
        name: parameters[name] for name in linear_model.parameter_names
    }
    covariance = linear_model.evaluate_coefficient_covariance(linear_model_parameters)
    flat_design_matrix = hybrid_model.measurement_model.map_state_responses_to_design(
        hybrid_model.physical_model.flat_state_responses
    )
    return dense_hybrid_loglike(
        kf_inputs,
        design_matrix,
        covariance,
        flat_design_matrix=flat_design_matrix,
    )


def test_observation_facade_matches_low_level_composition():
    spin_pulsar = _spin_pulsar()
    observation_model = build_timing_observation_model(
        spin_pulsar.to_timing_observation_view(),
        spin_pulsar.to_discovery_measurement_view(selection_flag="be"),
        config=MeasurementConfig(selection_flag="be", equad_convention="t2equad"),
    )
    measurement_adapter = build_discovery_measurement_adapter(
        spin_pulsar.to_discovery_measurement_view(selection_flag="be"),
        config=MeasurementConfig(selection_flag="be", equad_convention="t2equad"),
    )
    block_layout = build_timing_measurement_block_layout(
        spin_pulsar.to_timing_observation_view(), measurement_adapter
    )
    parameters = _measurement_parameters(observation_model)

    facade_blocks = observation_model.evaluate(parameters, n_states=3)
    direct_blocks = block_layout.evaluate(
        measurement_adapter.evaluate(parameters), n_states=3
    )
    np.testing.assert_array_equal(facade_blocks.y_padded, direct_blocks.y_padded)
    np.testing.assert_array_equal(facade_blocks.H_padded, direct_blocks.H_padded)
    np.testing.assert_array_equal(facade_blocks.R_padded, direct_blocks.R_padded)
    np.testing.assert_array_equal(
        facade_blocks.obs_dim_by_epoch, direct_blocks.obs_dim_by_epoch
    )
    assert observation_model.n_rows == block_layout.n_rows
    np.testing.assert_array_equal(
        observation_model.state_time_s, block_layout.state_time_s
    )

    responses = np.arange(spin_pulsar.n_rows * 2, dtype=np.float64).reshape(-1, 2)
    np.testing.assert_array_equal(
        observation_model.pad_row_responses(responses),
        block_layout.pad_row_responses(responses),
    )


@pytest.mark.parametrize("marginalize_phase_spin_spindown", (False, True))
def test_flat_timing_likelihood_matches_dense_oracle(marginalize_phase_spin_spindown):
    spin_pulsar = _spin_pulsar()
    measurement = build_timing_observation_model(
        spin_pulsar.to_timing_observation_view(),
        spin_pulsar.to_discovery_measurement_view(selection_flag="be"),
        config=MeasurementConfig(selection_flag="be", equad_convention="t2equad"),
    )
    linear = build_discovery_linear_model(
        spin_pulsar.to_discovery_det_timing_design_view(),
        spin_pulsar.to_discovery_fourier_view(),
        n_dm_fourier_modes=1,
        n_chromatic_fourier_modes=0,
        n_achromatic_robustness_fourier_modes=0,
        timing=FlatTimingConfig(),
    )
    physical = TwoComponentTimingModel(
        measurement.state_time_s,
        marginalize_phase_spin_spindown=marginalize_phase_spin_spindown,
    )
    hybrid = HybridModel(physical, measurement, linear)
    parameters = {
        **{
            name: value
            for name, value in _physical_parameters().items()
            if name not in physical.flat_parameter_names
        },
        **_measurement_parameters(measurement),
        **_linear_model_parameters(linear),
    }

    # Independently fill the ragged blocks: physical columns are the timing
    # responses to (phase, spin, spin-down); timing columns retain their rows.
    rows_by_block = measurement.row_indices_by_block
    n_physical_flat = 3 if marginalize_phase_spin_spindown else 0
    n_flat = n_physical_flat + spin_pulsar.pulsar.Mmat.shape[1]
    expected_flat = np.zeros(
        (len(rows_by_block), max(rows.size for rows in rows_by_block), n_flat)
    )
    elapsed = np.asarray(measurement.state_time_s - measurement.state_time_s[0])
    for block, rows in enumerate(rows_by_block):
        if n_physical_flat:
            expected_flat[block, :rows.size, :n_physical_flat] = -np.array(
                [1.0, elapsed[block], 0.5 * elapsed[block] ** 2]
            ) / spin_pulsar.omega_ref_rad_s
        expected_flat[block, :rows.size, n_physical_flat:] = spin_pulsar.pulsar.Mmat[
            rows
        ]
    np.testing.assert_allclose(hybrid._flat_design_mat, expected_flat, rtol=1.0e-15)

    kf_inputs, proper_design = hybrid.prepare(parameters)
    covariance = linear.evaluate_coefficient_covariance(_linear_model_parameters(linear))
    expected = dense_hybrid_loglike(
        kf_inputs, proper_design, covariance, flat_design_matrix=expected_flat
    )
    np.testing.assert_allclose(
        hybrid.log_likelihood(parameters), expected, rtol=1.0e-8, atol=1.0e-8
    )
    np.testing.assert_allclose(
        jax.jit(hybrid.log_likelihood)(parameters), expected, rtol=1.0e-8, atol=1.0e-8
    )


@pytest.mark.parametrize("marginalize_phase_spin_spindown", (False, True))
def test_hybrid_matches_dense_oracle_and_gradients(
    hybrid_case, marginalize_phase_spin_spindown
):
    hybrid_model, linear_model, observation_model, parameters = hybrid_case
    if marginalize_phase_spin_spindown:
        hybrid_model = HybridModel(
            TwoComponentTimingModel(
                observation_model.state_time_s,
                marginalize_phase_spin_spindown=True,
            ),
            observation_model,
            linear_model,
        )
        parameters = {
            name: value
            for name, value in parameters.items()
            if name not in hybrid_model.physical_model.flat_parameter_names
        }

    kf_inputs, design_matrix = hybrid_model.prepare(parameters)
    linear_model_parameters = {
        name: parameters[name] for name in linear_model.parameter_names
    }
    flat_design_matrix = linear_model.evaluate_design_matrix(linear_model_parameters)
    coefficient_covariance = linear_model.evaluate_coefficient_covariance(
        linear_model_parameters
    )

    assert kf_inputs.y.shape == (3, 3)
    assert design_matrix.shape == (3, 3, linear_model.n_design_coeffs)
    np.testing.assert_allclose(coefficient_covariance[-2, -1], 1.0e-12)
    np.testing.assert_allclose(design_matrix[0, :3], flat_design_matrix[:3])
    np.testing.assert_allclose(design_matrix[1, :2], flat_design_matrix[3:5])
    np.testing.assert_allclose(design_matrix[2, 0], flat_design_matrix[5])
    np.testing.assert_array_equal(design_matrix[1, 2], 0.0)
    assert observation_model.row_indices_by_block[0].size == 3

    production = hybrid_model.log_likelihood(parameters)
    dense = _dense_value(hybrid_model, linear_model, parameters)
    np.testing.assert_allclose(production, dense, rtol=1.0e-8, atol=1.0e-8)

    gp_amplitude = next(
        name for name in linear_model.parameter_names if name.endswith("dmGP_log10_A")
    )

    def both(theta):
        point = {
            **parameters,
            "tau": jnp.exp(theta[0]),
            gp_amplitude: theta[1],
        }
        return jnp.stack(
            (
                hybrid_model.log_likelihood(point),
                _dense_value(hybrid_model, linear_model, point),
            )
        )

    theta = jnp.array([np.log(parameters["tau"]), parameters[gp_amplitude]])
    values = jax.jit(both)(theta)
    gradients = jax.jacrev(both)(theta)
    np.testing.assert_allclose(values[0], values[1], rtol=1.0e-8, atol=1.0e-8)
    np.testing.assert_allclose(gradients[0], gradients[1], rtol=1.0e-5, atol=1.0e-5)
    assert np.all(np.isfinite(gradients))
    assert np.all(gradients[0] != 0.0)


def test_hybrid_is_jittable_and_has_one_primal_scan(hybrid_case):
    hybrid_model, _, _, parameters = hybrid_case
    eager = hybrid_model.log_likelihood(parameters)
    compiled = jax.jit(hybrid_model.log_likelihood)(parameters)
    np.testing.assert_allclose(compiled, eager, rtol=1.0e-10, atol=1.0e-10)

    jaxpr = jax.make_jaxpr(hybrid_model.log_likelihood)(parameters).jaxpr
    assert sum(equation.primitive.name == "scan" for equation in jaxpr.eqns) == 1
    assert hybrid_model._Z_KEY not in hybrid_model.parameter_names
    assert hybrid_model._WHITENED_DESIGN_MATRIX_KEY not in hybrid_model.parameter_names


def test_flat_responses_are_padded_with_one_gather(hybrid_case):
    _, linear_model, observation_model, parameters = hybrid_case
    linear_model_parameters = {
        name: parameters[name] for name in linear_model.parameter_names
    }
    jaxpr = jax.make_jaxpr(observation_model.pad_row_responses)(
        linear_model.evaluate_design_matrix(linear_model_parameters)
    ).jaxpr
    primitives = [equation.primitive.name for equation in jaxpr.eqns]
    assert primitives.count("gather") == 1
    assert "scatter" not in primitives


def test_hybrid_owns_one_exact_public_parameter_partition(hybrid_case):
    hybrid_model, _, _, parameters = hybrid_case
    assert len(hybrid_model.parameter_names) == len(set(hybrid_model.parameter_names))
    missing = dict(parameters)
    missing.pop("tau")
    with pytest.raises(ValueError, match="missing=.*tau"):
        hybrid_model.log_likelihood(missing)
    with pytest.raises(ValueError, match="unknown=.*private"):
        hybrid_model.log_likelihood({**parameters, "private": 1.0})


def test_hybrid_supports_pure_kf_without_discovery_coefficients():
    spin_pulsar = _spin_pulsar()
    pulsar = copy(spin_pulsar.pulsar)
    pulsar.Mmat = np.empty((spin_pulsar.n_rows, 0))
    pulsar.fitpars = ()
    spin_pulsar = replace(
        spin_pulsar,
        pulsar=pulsar,
        timing_design_units=(),
    )
    observation_model = build_timing_observation_model(
        spin_pulsar.to_timing_observation_view(),
        spin_pulsar.to_discovery_measurement_view(selection_flag="be"),
        config=MeasurementConfig(selection_flag="be", equad_convention="t2equad"),
    )
    linear_model = build_discovery_linear_model(
        spin_pulsar.to_discovery_det_timing_design_view(),
        spin_pulsar.to_discovery_fourier_view(),
        n_dm_fourier_modes=0,
        n_chromatic_fourier_modes=0,
        n_achromatic_robustness_fourier_modes=0,
        timing=FlatTimingConfig(),
    )
    hybrid_model = HybridModel(
        TwoComponentTimingModel(observation_model.state_time_s),
        observation_model,
        linear_model,
    )
    parameters = {
        **_physical_parameters(),
        **_measurement_parameters(observation_model),
    }
    kf_inputs, design_matrix = hybrid_model.prepare(parameters)
    z, _, logdet = innovation_whiten(kf_inputs, design_matrix)
    n_realized = np.sum(kf_inputs.obs_dim_by_epoch)
    expected = -0.5 * (jnp.sum(z**2) + logdet + n_realized * jnp.log(2.0 * jnp.pi))
    np.testing.assert_allclose(hybrid_model.log_likelihood(parameters), expected)
    np.testing.assert_allclose(
        hybrid_model.log_likelihood(parameters),
        dense_hybrid_loglike(kf_inputs, design_matrix, jnp.empty((0, 0))),
    )
