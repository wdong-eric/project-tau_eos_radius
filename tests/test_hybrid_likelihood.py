from copy import copy
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import psrspin.hybrid as hybrid_module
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
from psrspin.observations.measurement_noise import (
    build_discovery_measurement_adapter,
)
from psrspin.observations.timing_blocks import build_timing_measurement_block_layout
from psrspin.parameters import (
    FixedParameterSpec,
    LogUniformParameterSpec,
    ParameterRegistry,
    UniformParameterSpec,
)
from psrspin.reference import dense_hybrid_loglike
from psrspin.statespace import (
    OneComponentTimingModel,
    TwoComponentTimingModel,
    innovation_whiten,
)


def _independent_torque_covariance(Q_c, Q_xitot, ratio):
    crust_power = Q_c / (1.0 + ratio) ** 2
    return jnp.diag(jnp.array([crust_power, Q_xitot - crust_power]))


TORQUE_NOISE_COVARIANCE = (
    ("Q_c", "Q_xitot", "ratio"),
    _independent_torque_covariance,
)


@pytest.fixture(params=("jax", "rust_callback", "rust_ffi"))
def whitening_backend(request):
    if request.param != "jax":
        native = pytest.importorskip("psrspin_core")
        if request.param == "rust_ffi" and not hasattr(native, "ffi_registrations"):
            pytest.skip("requires the native ffi feature")
    with jax.default_device(jax.devices("cpu")[0]):
        yield request.param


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
        else:  # pragma: no cover - fixed by the measurement configuration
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
        "Q_c": 1.0e-26 * 0.4 * 1.25**2,
        "delta_phic_0": 0.0,
        "delta_omgc_0": 0.0,
        "delta_lag_0": 0.0,
    }


@pytest.fixture
def hybrid_case():
    spin_pulsar = _spin_pulsar()
    observation_model = build_timing_observation_model(
        spin_pulsar,
        config=MeasurementConfig(
            selection_flag="be",
            equad_convention="t2equad",
            ecorr_selection=(
                EcorrAllValuesSelectionConfig(kind="all_values", flag="be"),
            ),
        ),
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
        TwoComponentTimingModel(
            observation_model.state_time_s,
            torque_noise_covariance=TORQUE_NOISE_COVARIANCE,
        ),
        observation_model,
        linear_model,
    )
    parameters = {
        **_physical_parameters(),
        **_measurement_parameters(observation_model),
        **_linear_model_parameters(linear_model),
    }
    return hybrid_model, linear_model, observation_model, parameters


@pytest.mark.parametrize(
    "total_spec",
    [
        FixedParameterSpec(value=3.0e-24),
        UniformParameterSpec(low=1.0e-24, high=8.0e-24),
        LogUniformParameterSpec(low=1.0e-24, high=8.0e-24),
    ],
)
def test_registry_preserves_base_priors_overlapping_invalid_covariance(
    hybrid_case, total_spec
):
    hybrid, _, _, parameters = hybrid_case
    specifications = {
        name: FixedParameterSpec(value=value) for name, value in parameters.items()
    }
    specifications.update(
        ratio=FixedParameterSpec(value=1.0),
        Q_c=FixedParameterSpec(value=16.0e-24),
        Q_xitot=total_spec,
    )
    registry = ParameterRegistry.from_hybrid_model(hybrid, specifications)
    assert {
        entry.name: entry.specification for entry in registry.entries
    } == specifications
    # Registry construction retains the declaration; likelihood owns joint support.
    assert np.isneginf(
        hybrid.log_likelihood(
            {**parameters, "ratio": 1.0, "Q_c": 16.0e-24, "Q_xitot": 3.0e-24}
        )
    )


def test_registry_two_component_allows_fixed_zero_noise(hybrid_case):
    hybrid, _, _, parameters = hybrid_case
    parameters.update(Q_c=0.0, Q_xitot=0.0)
    registry = ParameterRegistry.from_hybrid_model(
        hybrid,
        {name: FixedParameterSpec(value=value) for name, value in parameters.items()},
    )
    assert registry.fixed_values["Q_c"] == registry.fixed_values["Q_xitot"] == 0.0
    assert np.isfinite(hybrid.log_likelihood(parameters))


@pytest.mark.parametrize("crust_ratio_kind", ["fixed", "uniform", "log_uniform"])
@pytest.mark.parametrize("total_kind", ["uniform", "log_uniform"])
def test_registry_jaxns_model_matches_numpyro_base_priors_and_likelihood(
    hybrid_case, crust_ratio_kind, total_kind
):
    """Both backends transform the same base priors before rejecting invalid points."""
    from numpyro import handlers

    hybrid, _, _, parameters = hybrid_case
    specifications = {
        name: FixedParameterSpec(value=value) for name, value in parameters.items()
    }
    if crust_ratio_kind == "fixed":
        specifications.update(
            ratio=FixedParameterSpec(value=1.0),
            Q_c=FixedParameterSpec(value=16.0e-24),
        )
    else:
        base_spec = (
            UniformParameterSpec
            if crust_ratio_kind == "uniform"
            else LogUniformParameterSpec
        )
        specifications.update(
            ratio=base_spec(low=1.0, high=4.0),
            Q_c=base_spec(low=1.0e-24, high=16.0e-24),
        )
    total_spec = (
        UniformParameterSpec if total_kind == "uniform" else LogUniformParameterSpec
    )
    specifications["Q_xitot"] = total_spec(low=1.0e-24, high=8.0e-24)
    registry = ParameterRegistry.from_hybrid_model(hybrid, specifications)
    native = registry.make_jaxns_model(hybrid)
    numpyro_model = registry.make_numpyro_model(hybrid)
    unit_template = native.sample_U(jax.random.PRNGKey(0))

    for fraction in (0.2, 0.5, 0.8):
        unit_values = jax.tree.map(
            lambda value: jnp.full_like(value, fraction), unit_template
        )
        values = native.transform_to_X(unit_values).to_dict()
        assert set(values) == set(registry.sampled_names)
        assert all(value.dtype == jnp.float64 for value in values.values())
        trace = handlers.trace(
            handlers.seed(handlers.substitute(numpyro_model, data=values), rng_seed=0)
        ).get_trace()
        expected_log_prior = 0.0
        for name, value in values.items():
            specification = specifications[name]
            low, high = specification.low, specification.high
            # JAXNS unit coordinates are float32; use their represented values.
            unit = float(unit_values.to_dict()[name])
            if specification.kind == "uniform":
                expected_value = low + unit * (high - low)
                expected_log_density = -np.log(high - low)
            else:
                expected_value = np.exp(np.log(low) + unit * np.log(high / low))
                expected_log_density = -np.log(value) - np.log(np.log(high / low))
            np.testing.assert_allclose(value, expected_value, rtol=1.0e-12, atol=0.0)
            np.testing.assert_allclose(
                trace[name]["fn"].log_prob(value),
                expected_log_density,
                rtol=1.0e-12,
                atol=1.0e-12,
            )
            expected_log_prior += expected_log_density
        np.testing.assert_allclose(
            native.log_prior(unit_values),
            expected_log_prior,
            rtol=1.0e-12,
            atol=1.0e-12,
        )
        realized = {**registry.fixed_values, **values}
        expected_log_likelihood = hybrid.log_likelihood(realized)
        np.testing.assert_allclose(
            native.log_likelihood(unit_values),
            expected_log_likelihood,
            rtol=1.0e-12,
            atol=1.0e-12,
        )
        np.testing.assert_allclose(
            trace["log_likelihood"]["fn"].log_factor,
            expected_log_likelihood,
            rtol=1.0e-12,
            atol=1.0e-12,
        )
        assert numpyro_model._psrspin_sampled_param_names == registry.sampled_names


@pytest.mark.parametrize(
    "coordinates, initial_lag",
    [
        ("phic_omgc_omgs", "explicit_parameter"),
        ("phic_omgc_xsdlag", "stationary_marginalized"),
    ],
)
def test_covariance_support_preserves_finite_values_and_batched_gradients(
    hybrid_case, whitening_backend, coordinates, initial_lag
):
    _, linear, measurement, parameters = hybrid_case
    physical = TwoComponentTimingModel(
        measurement.state_time_s,
        state_coordinates=coordinates,
        initial_delta_lag=initial_lag,
        torque_noise_covariance=(
            ("crust_power", "cross_power", "superfluid_power"),
            lambda crust, cross, superfluid: jnp.array(
                [[crust, cross], [cross, superfluid]]
            ),
        ),
    )
    hybrid = HybridModel(
        physical, measurement, linear, whitening_backend=whitening_backend
    )
    parameters = {
        name: value
        for name, value in parameters.items()
        if name in hybrid.parameter_names
    }

    def point(theta):
        return {
            **parameters,
            "crust_power": 1.0e-26 * theta[0],
            "cross_power": 1.0e-26 * theta[1],
            "superfluid_power": 1.0e-26 * theta[2],
            "tau": jnp.exp(theta[3]),
        }

    def log_likelihood(theta):
        return hybrid.log_likelihood(point(theta))

    covariances = jnp.array(
        [
            [0.4, 0.1, 0.6],
            [0.4, -0.1, 0.6],
            [1.0, 1.0, 1.0],
            [1.0, -1.0, 1.0],
            [0.0, 0.0, 0.0],
            [1.0, 2.0, 1.0],
            [-100.0, 0.0, 1.0],
            [0.0, 0.1, 1.0],
            [1.0, jnp.nan, 1.0],
            [1.0, jnp.inf, 1.0],
        ]
    )
    points = jnp.column_stack((covariances, jnp.full(10, np.log(parameters["tau"]))))
    values = np.array([log_likelihood(theta) for theta in points])
    assert np.isfinite(values[:5]).all()
    assert np.isneginf(values[5:]).all()
    np.testing.assert_allclose(jax.jit(jax.vmap(log_likelihood))(points), values)
    np.testing.assert_allclose(
        jax.jit(jax.vmap(jax.vmap(log_likelihood)))(points.reshape(2, 5, 4)),
        values.reshape(2, 5),
    )
    for theta, value in zip(points[:5], values[:5]):
        np.testing.assert_allclose(
            value,
            _dense_value(hybrid, linear, point(theta)),
            rtol=1.0e-10,
            atol=1.0e-10,
        )

    # Nonfinite inputs are rejected above; gradients concern finite proposals.
    finite_points = points[:8]
    efac_name = next(name for name in parameters if name.endswith("_efac"))
    shared_efac = jnp.asarray(parameters[efac_name])

    def single(theta, efac):
        return hybrid._log_likelihood_at_point({**point(theta), efac_name: efac})

    # Use unwrapped scalar calls as the oracle for both batch axes and shared inputs.
    scalar_target = jax.jit(jax.value_and_grad(single, argnums=(0, 1)))
    scalar_results = [scalar_target(theta, shared_efac) for theta in finite_points]
    expected_gradients = jnp.stack([result[1][0] for result in scalar_results])
    expected_efac_gradients = jnp.stack([result[1][1] for result in scalar_results])
    batch_values, individual_gradients = jax.jit(
        jax.vmap(jax.value_and_grad(log_likelihood))
    )(finite_points)
    np.testing.assert_allclose(batch_values, values[:8])
    np.testing.assert_allclose(
        individual_gradients, expected_gradients, rtol=1e-8, atol=1e-9
    )
    summed_gradients = jax.jit(
        jax.grad(lambda theta: jnp.sum(jax.vmap(log_likelihood)(theta)))
    )(finite_points)
    assert np.isfinite(individual_gradients).all()
    np.testing.assert_allclose(
        summed_gradients, expected_gradients, rtol=1e-8, atol=1e-9
    )
    np.testing.assert_array_equal(individual_gradients[5:], 0.0)

    def batched_with_shared_efac(theta_batch, efac):
        return jax.vmap(
            lambda theta: hybrid.log_likelihood({**point(theta), efac_name: efac})
        )(theta_batch)

    _, pullback = jax.vjp(
        jax.jit(batched_with_shared_efac), finite_points, shared_efac
    )
    seeds = jnp.linspace(-0.8, 0.9, finite_points.shape[0])
    point_bars, efac_bar = jax.jit(pullback)(seeds)
    np.testing.assert_allclose(
        point_bars, seeds[:, None] * expected_gradients, rtol=1e-8, atol=1e-9
    )
    np.testing.assert_allclose(
        efac_bar, jnp.vdot(seeds, expected_efac_gradients), rtol=1e-8, atol=1e-9
    )
    np.testing.assert_array_equal(point_bars[5:], 0.0)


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
        spin_pulsar,
        config=MeasurementConfig(
            selection_flag="be",
            equad_convention="t2equad",
            ecorr_selection=(
                EcorrAllValuesSelectionConfig(kind="all_values", flag="be"),
            ),
        ),
    )
    measurement_adapter = build_discovery_measurement_adapter(
        spin_pulsar,
        config=MeasurementConfig(
            selection_flag="be",
            equad_convention="t2equad",
            ecorr_selection=(
                EcorrAllValuesSelectionConfig(kind="all_values", flag="be"),
            ),
        ),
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
@pytest.mark.parametrize("n_dm_modes", (0, 1), ids=("flat-only", "flat-and-dm"))
def test_flat_timing_likelihood_matches_dense_oracle(
    whitening_backend, marginalize_phase_spin_spindown, n_dm_modes, monkeypatch
):
    spin_pulsar = _spin_pulsar()
    measurement = build_timing_observation_model(
        spin_pulsar,
        config=MeasurementConfig(
            selection_flag="be",
            equad_convention="t2equad",
            ecorr_selection=(
                EcorrAllValuesSelectionConfig(kind="all_values", flag="be"),
            ),
        ),
    )
    linear = build_discovery_linear_model(
        spin_pulsar.to_discovery_det_timing_design_view(),
        spin_pulsar.to_discovery_fourier_view(),
        n_dm_fourier_modes=n_dm_modes,
        n_chromatic_fourier_modes=0,
        n_achromatic_robustness_fourier_modes=0,
        timing=FlatTimingConfig(),
    )
    physical = TwoComponentTimingModel(
        measurement.state_time_s,
        marginalize_phase_spin_spindown=marginalize_phase_spin_spindown,
        torque_noise_covariance=TORQUE_NOISE_COVARIANCE,
    )
    hybrid = HybridModel(
        physical, measurement, linear, whitening_backend=whitening_backend
    )
    np.testing.assert_array_equal(hybrid._realized_flat_indices, [0, 1, 2, 3, 4, 6])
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
            expected_flat[block, : rows.size, :n_physical_flat] = (
                -np.array([1.0, elapsed[block], 0.5 * elapsed[block] ** 2])
                / spin_pulsar.omega_ref_rad_s
            )
        expected_flat[block, : rows.size, n_physical_flat:] = spin_pulsar.pulsar.Mmat[
            rows
        ]
    np.testing.assert_allclose(hybrid._flat_design_mat, expected_flat, rtol=1.0e-15)

    kf_inputs, proper_design = hybrid.prepare(parameters)
    covariance = linear.evaluate_coefficient_covariance(
        _linear_model_parameters(linear)
    )
    expected = dense_hybrid_loglike(
        kf_inputs, proper_design, covariance, flat_design_matrix=expected_flat
    )
    original_project = hybrid_module._project_improper_flat

    def project_realized_rows(residuals, proper_design, flat_design):
        assert residuals.shape == (measurement.n_rows,)
        assert proper_design.shape == (measurement.n_rows, linear.n_design_coeffs)
        assert flat_design.shape == (measurement.n_rows, n_flat)
        return original_project(residuals, proper_design, flat_design)

    monkeypatch.setattr(hybrid_module, "_project_improper_flat", project_realized_rows)
    np.testing.assert_allclose(
        hybrid.log_likelihood(parameters), expected, rtol=1.0e-8, atol=1.0e-8
    )
    np.testing.assert_allclose(
        jax.jit(hybrid.log_likelihood)(parameters), expected, rtol=1.0e-8, atol=1.0e-8
    )


@pytest.mark.parametrize("marginalize_phase_spin_spindown", (False, True))
def test_hybrid_matches_dense_oracle_and_gradients(
    hybrid_case, whitening_backend, marginalize_phase_spin_spindown
):
    hybrid_model, linear_model, observation_model, parameters = hybrid_case
    hybrid_model = HybridModel(
        hybrid_model.physical_model,
        observation_model,
        linear_model,
        whitening_backend=whitening_backend,
    )
    if marginalize_phase_spin_spindown:
        hybrid_model = HybridModel(
            TwoComponentTimingModel(
                observation_model.state_time_s,
                marginalize_phase_spin_spindown=True,
                torque_noise_covariance=TORQUE_NOISE_COVARIANCE,
            ),
            observation_model,
            linear_model,
            whitening_backend=whitening_backend,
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
    support_branch = next(
        equation for equation in jaxpr.eqns if equation.primitive.name == "cond"
    )
    assert sum(
        equation.primitive.name == "scan"
        for branch in support_branch.params["branches"]
        for equation in branch.jaxpr.eqns
    ) == 1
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


def test_hybrid_supports_pure_kf_without_discovery_coefficients(whitening_backend):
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
        spin_pulsar,
        config=MeasurementConfig(
            selection_flag="be",
            equad_convention="t2equad",
            ecorr_selection=(
                EcorrAllValuesSelectionConfig(kind="all_values", flag="be"),
            ),
        ),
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
        TwoComponentTimingModel(
            observation_model.state_time_s,
            torque_noise_covariance=TORQUE_NOISE_COVARIANCE,
        ),
        observation_model,
        linear_model,
        whitening_backend=whitening_backend,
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


@pytest.mark.parametrize("n_states", [2, 3])
@pytest.mark.parametrize("marginalize_phase_spin_spindown", [False, True])
def test_hybrid_backend_values_and_all_parameter_gradients_match_jax(
    hybrid_case, whitening_backend, n_states, marginalize_phase_spin_spindown
):
    _, linear, measurement, parameters = hybrid_case
    if n_states == 2:
        physical = OneComponentTimingModel(
            measurement.state_time_s,
            marginalize_phase_spin_spindown=marginalize_phase_spin_spindown,
        )
        parameters = {**parameters, "Qc": 1.0e-26}
    else:
        physical = TwoComponentTimingModel(
            measurement.state_time_s,
            marginalize_phase_spin_spindown=marginalize_phase_spin_spindown,
            initial_delta_lag="stationary_marginalized",
            torque_noise_covariance=TORQUE_NOISE_COVARIANCE,
        )
    hybrid = HybridModel(
        physical, measurement, linear, whitening_backend=whitening_backend
    )
    reference = HybridModel(physical, measurement, linear)
    names = hybrid.parameter_names

    # Scale physical coordinates before comparing gradients; phase/spin steps
    # give microsecond timing responses over this fixture's epoch span. EFAC,
    # logarithmic amplitudes, and spectral/chromatic indices are dimensionless.
    physical_scales = {
        "tau": 8.0e5,
        "ratio": 0.25,
        "Qc": 1.0e-26,
        "Q_c": 1.0e-26,
        "Q_xitot": 1.0e-26,
        "lag": 1.0e-10,
        "delta_lag_0": 1.0e-10,
        "delta_phic_0": 1.0e-4,
        "delta_omgc_0": 1.0e-10,
        "delta_omgc_dot": 1.0e-16,
    }

    def loglike(theta, model):
        point = {
            name: parameters[name] + theta[i] * physical_scales.get(name, 1.0)
            for i, name in enumerate(names)
        }
        return model.log_likelihood(point)

    actual = jax.jit(jax.value_and_grad(lambda theta: loglike(theta, hybrid)))
    expected = jax.jit(jax.value_and_grad(lambda theta: loglike(theta, reference)))
    for theta in (
        jnp.zeros(len(names)),
        0.03 * jnp.sin(jnp.arange(len(names), dtype=jnp.float64) + 1.0),
    ):
        value, gradient = actual(theta)
        reference_value, reference_gradient = expected(theta)
        assert np.isfinite(value)
        assert np.all(np.isfinite(gradient))
        np.testing.assert_allclose(value, reference_value, rtol=0.0, atol=2e-8)
        np.testing.assert_allclose(
            gradient, reference_gradient, rtol=2e-7, atol=2e-8
        )
        chromatic_index = next(
            i for i, name in enumerate(names) if name.endswith("_alpha")
        )
        assert reference_gradient[chromatic_index] != 0.0
        np.testing.assert_allclose(
            gradient[chromatic_index],
            reference_gradient[chromatic_index],
            rtol=2e-7,
            atol=0.0,
        )
