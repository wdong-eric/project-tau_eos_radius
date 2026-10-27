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


@pytest.mark.parametrize(
    "ratio_spec",
    [
        FixedParameterSpec(value=1.0),
        UniformParameterSpec(low=1.0, high=3.0),
        LogUniformParameterSpec(low=1.0, high=3.0),
    ],
    ids=("fixed-ratio", "uniform-ratio", "log-ratio"),
)
@pytest.mark.parametrize(
    "crust_spec",
    [
        FixedParameterSpec(value=16.0e-24),
        UniformParameterSpec(low=0.0, high=16.0e-24),
        LogUniformParameterSpec(low=1.0e-24, high=16.0e-24),
    ],
    ids=("fixed-crust", "uniform-crust", "log-crust"),
)
@pytest.mark.parametrize(
    "total_spec, accepted",
    [
        (LogUniformParameterSpec(low=1.0e-24, high=8.0e-24), True),
        (LogUniformParameterSpec(low=1.0e-24, high=4.0e-24), False),
        (LogUniformParameterSpec(low=1.0e-24, high=3.0e-24), False),
        (FixedParameterSpec(value=4.0e-24), True),
        (FixedParameterSpec(value=3.0e-24), False),
        (UniformParameterSpec(low=1.0e-24, high=8.0e-24), False),
    ],
    ids=(
        "conditional",
        "empty-boundary",
        "empty-support",
        "fixed-boundary",
        "fixed-invalid",
        "uniform-total",
    ),
)
def test_registry_two_component_joint_support(
    hybrid_case, ratio_spec, crust_spec, total_spec, accepted
):
    """Preserve parent supports while allowing non-negative superfluid noise."""
    hybrid, _, _, parameters = hybrid_case
    specifications = {
        name: FixedParameterSpec(value=value) for name, value in parameters.items()
    }
    specifications.update(ratio=ratio_spec, Q_c=crust_spec, Q_xitot=total_spec)

    # The worst parent combination requires Q_xitot >= 16e-24 / (1+1)^2.
    if accepted:
        registry = ParameterRegistry.from_hybrid_model(hybrid, specifications)
        assert {
            entry.name: entry.specification for entry in registry.entries
        } == specifications
    else:
        with pytest.raises(ValueError, match="Q_xitot"):
            ParameterRegistry.from_hybrid_model(hybrid, specifications)


def test_registry_two_component_allows_fixed_zero_noise(hybrid_case):
    hybrid, _, _, parameters = hybrid_case
    specifications = {
        name: FixedParameterSpec(value=value) for name, value in parameters.items()
    }
    specifications.update(
        Q_c=FixedParameterSpec(value=0.0), Q_xitot=FixedParameterSpec(value=0.0)
    )
    registry = ParameterRegistry.from_hybrid_model(hybrid, specifications)
    assert registry.fixed_values["Q_c"] == registry.fixed_values["Q_xitot"] == 0.0


@pytest.mark.parametrize("parent_kind", ["fixed", "uniform", "log_uniform"])
@pytest.mark.parametrize(
    "ratio, crust, expected_low",
    [(1.5, 12.5e-24, 2.0e-24), (3.0, 4.0e-24, 1.0e-24)],
    ids=("physical-lower-bound", "configured-lower-bound"),
)
def test_registry_conditional_total_is_normalized_and_preserves_parent_priors(
    hybrid_case, parent_kind, ratio, crust, expected_low
):
    from numpyro import handlers

    hybrid, _, _, parameters = hybrid_case
    specifications = {
        name: FixedParameterSpec(value=value) for name, value in parameters.items()
    }
    parent_values = {"ratio": ratio, "Q_c": crust}
    parent_bounds = {"ratio": (1.0, 4.0), "Q_c": (1.0e-24, 16.0e-24)}
    for name, value in parent_values.items():
        low, high = parent_bounds[name]
        if parent_kind == "fixed":
            specifications[name] = FixedParameterSpec(value=value)
        elif parent_kind == "uniform":
            specifications[name] = UniformParameterSpec(low=low, high=high)
        else:
            specifications[name] = LogUniformParameterSpec(low=low, high=high)
    total_high = 8.0e-24
    specifications["Q_xitot"] = LogUniformParameterSpec(low=1.0e-24, high=total_high)
    registry = ParameterRegistry.from_hybrid_model(hybrid, specifications)
    model = registry.make_numpyro_model(hybrid)
    total_value = np.sqrt(expected_low * total_high)
    trace = handlers.trace(
        handlers.seed(
            handlers.substitute(model, data={**parent_values, "Q_xitot": total_value}),
            rng_seed=0,
        )
    ).get_trace()

    total_prior = trace["Q_xitot"]["fn"]
    np.testing.assert_allclose(
        total_prior.icdf(jnp.array([0.0, 0.5, 1.0])),
        [expected_low, total_value, total_high],
        rtol=1.0e-13,
        atol=0.0,
    )
    # Integrate p(Q) dQ in log coordinates, including the dQ/dlogQ Jacobian.
    nodes, weights = np.polynomial.legendre.leggauss(8)
    log_low, log_high = np.log(expected_low), np.log(total_high)
    half_width = (log_high - log_low) / 2.0
    log_q = (log_high + log_low) / 2.0 + half_width * nodes
    mass = half_width * np.dot(
        weights, np.exp(np.asarray(total_prior.log_prob(jnp.exp(log_q))) + log_q)
    )
    assert mass == pytest.approx(1.0, rel=1.0e-12)

    for name, value in parent_values.items():
        if parent_kind == "fixed":
            assert name not in trace
            continue
        low, high = parent_bounds[name]
        expected_log_prob = (
            -np.log(high - low)
            if parent_kind == "uniform"
            else -np.log(value) - np.log(np.log(high / low))
        )
        assert float(trace[name]["fn"].log_prob(value)) == pytest.approx(
            expected_log_prob
        )
        assert list(trace).index(name) < list(trace).index("Q_xitot")
    assert model._psrspin_sampled_param_names == registry.sampled_names


@pytest.mark.parametrize("parent_kind", ["fixed", "uniform", "log_uniform"])
def test_registry_jaxns_model_matches_numpyro_prior_and_likelihood(
    hybrid_case, parent_kind
):
    """Both native builders represent the same conditional prior and likelihood."""
    from numpyro import handlers

    hybrid, _, _, parameters = hybrid_case
    specifications = {
        name: FixedParameterSpec(value=value) for name, value in parameters.items()
    }
    if parent_kind == "fixed":
        specifications.update(
            ratio=FixedParameterSpec(value=1.0),
            Q_c=FixedParameterSpec(value=16.0e-24),
        )
    else:
        prior_spec = (
            UniformParameterSpec
            if parent_kind == "uniform"
            else LogUniformParameterSpec
        )
        specifications.update(
            ratio=prior_spec(low=1.0, high=4.0),
            Q_c=prior_spec(low=1.0e-24, high=16.0e-24),
        )
    specifications["Q_xitot"] = LogUniformParameterSpec(low=1.0e-24, high=8.0e-24)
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
        log_prior = sum(
            site["fn"].log_prob(site["value"]).sum()
            for site in trace.values()
            if site["type"] == "sample" and not site["is_observed"]
        )
        np.testing.assert_allclose(
            native.log_prior(unit_values), log_prior, rtol=1.0e-12, atol=1.0e-12
        )
        np.testing.assert_allclose(
            native.log_likelihood(unit_values),
            trace["log_likelihood"]["fn"].log_factor,
            rtol=1.0e-12,
            atol=1.0e-12,
        )

        # Check the physical transform too: density agreement alone does not
        # establish that uniform unit coordinates induce the intended prior.
        realized = {**registry.fixed_values, **values}
        lower = max(
            1.0e-24, float(realized["Q_c"]) / (1.0 + float(realized["ratio"])) ** 2
        )
        # JAXNS stores unit coordinates in float32; use the represented value.
        unit_total = float(unit_values.to_dict()["Q_xitot"])
        expected_total = np.exp(
            np.log(lower) + unit_total * (np.log(8.0e-24) - np.log(lower))
        )
        np.testing.assert_allclose(
            values["Q_xitot"], expected_total, rtol=1.0e-12, atol=0.0
        )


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
    marginalize_phase_spin_spindown, n_dm_modes, monkeypatch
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
    )
    hybrid = HybridModel(physical, measurement, linear)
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
