from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from psrspin.hybrid import _project_improper_flat
from psrspin.reference import (
    dense_hybrid_loglike,
    materialize_state_space_observation_moments,
)
from psrspin.statespace import (
    OneComponentTimingModel,
    PreparedKFInputs,
    TwoComponentTimingModel,
    innovation_whiten,
)


def _torque_covariance(Q_c, Q_xitot, ratio, C12):
    Q_xic = Q_c / (1.0 + ratio) ** 2
    return jnp.array([[Q_xic, C12], [C12, Q_xitot - Q_xic]])


TORQUE_NOISE_COVARIANCE = (("Q_c", "Q_xitot", "ratio", "C12"), _torque_covariance)


def _two_component_params(**overrides):
    params = {
        "tau": 20.0,
        "lag": 0.03,
        "delta_omgc_dot": -2.0e-6,
        "ratio": 4.0,
        "Q_xitot": 1.0e-9,
        "Q_c": 1.0e-9 * 0.35 * 5.0**2,
        "C12": 0.2e-9,
        "delta_phic_0": 0.2,
        "delta_omgc_0": 4.0e-4,
        "delta_lag_0": -5.0e-3,
    }
    params.update(overrides)
    return params


def _one_component_params(**overrides):
    params = {
        "delta_phic_0": 0.2,
        "delta_omgc_0": 4.0e-4,
        "delta_omgc_dot": -2.0e-6,
        "Qc": 1.0e-9,
    }
    params.update(overrides)
    return params


@pytest.mark.parametrize("coordinates", ["phic_omgc_omgs", "phic_omgc_xsdlag"])
@pytest.mark.parametrize("flat_timing", [False, True])
@pytest.mark.parametrize(
    "initial_lag",
    ["explicit_parameter", "stationary_marginalized", "scaled_stationary_marginalized"],
)
def test_two_component_coordinate_parameter_contract(
    coordinates, flat_timing, initial_lag
):
    model = TwoComponentTimingModel(
        np.array([10.0, 12.0]),
        state_coordinates=coordinates,
        marginalize_phase_spin_spindown=flat_timing,
        initial_delta_lag=initial_lag,
        torque_noise_covariance=TORQUE_NOISE_COVARIANCE,
    )
    expected = set(_two_component_params())
    if coordinates == "phic_omgc_xsdlag":
        expected.remove("lag")
    if flat_timing:
        expected -= {"delta_phic_0", "delta_omgc_0", "delta_omgc_dot"}
    if initial_lag != "explicit_parameter":
        expected.remove("delta_lag_0")
    if initial_lag == "scaled_stationary_marginalized":
        expected.add("initial_lag_variance_multiplier")
    assert model.parameter_keys == expected
    expected_fixed = {"lag"} if coordinates == "phic_omgc_omgs" else set()
    assert model.required_fixed_parameter_keys == expected_fixed


@pytest.mark.parametrize("coordinates", ["phic_omgc_omgs", "phic_omgc_xsdlag"])
@pytest.mark.parametrize("flat_timing", [False, True])
def test_two_component_coordinate_flat_response_contract(coordinates, flat_timing):
    model = TwoComponentTimingModel(
        np.array([10.0, 12.0]),
        state_coordinates=coordinates,
        marginalize_phase_spin_spindown=flat_timing,
        torque_noise_covariance=TORQUE_NOISE_COVARIANCE,
    )
    responses = np.asarray(model.flat_state_responses)
    if not flat_timing:
        assert responses.shape == (2, 3, 0)
        return
    np.testing.assert_array_equal(responses[:, 0], [[1.0, 0.0, 0.0], [1.0, 2.0, 2.0]])
    np.testing.assert_array_equal(responses[:, 1], [[0.0, 1.0, 0.0], [0.0, 1.0, 2.0]])
    if coordinates == "phic_omgc_omgs":
        np.testing.assert_array_equal(responses[:, 2], responses[:, 1])
    else:
        np.testing.assert_array_equal(responses[:, 2], np.zeros((2, 3)))


def test_two_component_coordinate_default_preserves_original_state():
    model = TwoComponentTimingModel(
        np.array([10.0, 12.0]), torque_noise_covariance=TORQUE_NOISE_COVARIANCE
    )
    assert model.state_coordinates == "phic_omgc_omgs"


def test_two_component_model_returns_reduced_jax_dynamics():
    model = TwoComponentTimingModel(
        np.asarray([0.0, 1.5, 5.0, 12.0]),
        torque_noise_covariance=TORQUE_NOISE_COVARIANCE,
    )
    params = _two_component_params()
    F, Q, B, x0, P0 = model.prepare_dynamics(params)

    assert "delta_lag_0" in model.parameter_keys
    assert model.required_fixed_parameter_keys == frozenset({"lag"})
    assert F.shape == (3, 3, 3)
    assert Q.shape == (3, 3, 3)
    assert B.shape == (3, 3)
    assert F.dtype == jnp.float64
    np.testing.assert_allclose(
        x0,
        [
            params["delta_phic_0"],
            params["delta_omgc_0"],
            params["delta_omgc_0"] - params["lag"] + params["delta_lag_0"],
        ],
    )
    np.testing.assert_array_equal(P0, np.zeros((3, 3)))


def test_two_component_stationary_lag_uses_correlated_torque_covariance():
    model = TwoComponentTimingModel(
        np.asarray([0.0, 1.5, 5.0, 12.0]),
        initial_delta_lag="stationary_marginalized",
        torque_noise_covariance=TORQUE_NOISE_COVARIANCE,
    )
    params = _two_component_params()
    params.pop("delta_lag_0")

    _, _, _, x0, P0 = model.prepare_dynamics(params)

    assert "delta_lag_0" not in model.parameter_keys
    assert model.required_fixed_parameter_keys == frozenset({"lag"})
    x_c = 1.0 / (1.0 + params["ratio"])
    x_s = params["ratio"] / (1.0 + params["ratio"])
    Q_xic = params["Q_c"] * x_c**2
    Q_xis = params["Q_xitot"] - Q_xic
    expected_lag_variance = (
        Q_xic / x_c**2 - 2.0 * params["C12"] / (x_c * x_s) + Q_xis / x_s**2
    ) * params["tau"] / 2.0
    expected_P0 = np.zeros((3, 3))
    expected_P0[2, 2] = expected_lag_variance

    np.testing.assert_allclose(
        x0,
        [
            params["delta_phic_0"],
            params["delta_omgc_0"],
            params["delta_omgc_0"] - params["lag"],
        ],
    )
    np.testing.assert_allclose(P0, expected_P0)


@pytest.mark.parametrize("multiplier", (0.0, 1.0, 100.0))
@pytest.mark.parametrize("flat_timing", (False, True))
@pytest.mark.parametrize("coordinates", ("phic_omgc_omgs", "phic_omgc_xsdlag"))
def test_scaled_initial_lag_matches_external_gaussian_marginalization(
    multiplier, flat_timing, coordinates
):
    times = np.array([0.0, 1.5, 5.0, 12.0, 28.0, 60.0])
    parameters = _two_component_params(delta_lag_0=0.0)
    conditional_model = TwoComponentTimingModel(
        times,
        marginalize_phase_spin_spindown=flat_timing,
        state_coordinates=coordinates,
        torque_noise_covariance=TORQUE_NOISE_COVARIANCE,
    )
    parameters = {
        name: value
        for name, value in parameters.items()
        if name in conditional_model.parameter_keys
    }
    conditional = conditional_model.prepare_dynamics(parameters)
    parameters.pop("delta_lag_0")
    stationary_model = TwoComponentTimingModel(
        times,
        initial_delta_lag="stationary_marginalized",
        marginalize_phase_spin_spindown=flat_timing,
        state_coordinates=coordinates,
        torque_noise_covariance=TORQUE_NOISE_COVARIANCE,
    )
    stationary = stationary_model.prepare_dynamics(parameters)
    scaled_model = TwoComponentTimingModel(
        times,
        initial_delta_lag="scaled_stationary_marginalized",
        marginalize_phase_spin_spindown=flat_timing,
        state_coordinates=coordinates,
        torque_noise_covariance=TORQUE_NOISE_COVARIANCE,
    )
    scaled = scaled_model.prepare_dynamics(
        {**parameters, "initial_lag_variance_multiplier": multiplier}
    )
    for actual, expected in zip(scaled[:4], conditional[:4], strict=True):
        np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(scaled.P0, multiplier * stationary.P0)

    omega_ref = 100.0
    conditional_inputs = PreparedKFInputs(
        y=jnp.array([0.3, -0.7, 0.2, 0.6, -0.5, 0.4])[:, None] * 1.0e-4,
        H=jnp.tile(jnp.array([[[-1.0 / omega_ref, 0.0, 0.0]]]), (times.size, 1, 1)),
        R=jnp.full((times.size, 1, 1), 1.0e-8),
        obs_dim_by_epoch=np.ones(times.size, dtype=np.int32),
        **conditional._asdict(),
    )
    scaled_inputs = replace(conditional_inputs, **scaled._asdict())
    x_c = 1.0 / (1.0 + parameters["ratio"])
    x_s = parameters["ratio"] * x_c
    tau = parameters["tau"]
    prior_variance = (
        multiplier
        * tau
        / 2.0
        * (
            parameters["Q_c"]
            - 2.0 * parameters["C12"] / (x_c * x_s)
            + (parameters["Q_xitot"] - parameters["Q_c"] * x_c**2) / x_s**2
        )
    )
    # Independently propagate uncertainty in the analytic initial-lag mean.
    lag_response = -x_s / omega_ref * (times + tau * np.expm1(-times / tau))
    conditional_moments = materialize_state_space_observation_moments(
        conditional_inputs
    )
    scaled_moments = materialize_state_space_observation_moments(scaled_inputs)
    np.testing.assert_allclose(
        scaled_moments.covariance,
        conditional_moments.covariance
        + prior_variance * np.outer(lag_response, lag_response),
        rtol=2.0e-12,
        atol=1.0e-20,
    )
    flat_design = jnp.einsum(
        "nms,nsd->nmd", scaled_inputs.H, scaled_model.flat_state_responses
    )
    expected_loglike = dense_hybrid_loglike(
        conditional_inputs,
        lag_response[:, None, None],
        jnp.array([[prior_variance]]),
        flat_design_matrix=flat_design,
    )
    residuals, whitened_flat, logdet = innovation_whiten(scaled_inputs, flat_design)
    n_flat = flat_design.shape[-1]
    projected, _, flat_logdet = _project_improper_flat(
        residuals.reshape(-1),
        jnp.empty((times.size, 0)),
        whitened_flat.reshape(times.size, n_flat),
    )
    actual_loglike = -0.5 * (
        projected @ projected
        + logdet
        + 2.0 * flat_logdet
        + (times.size - n_flat) * jnp.log(2.0 * jnp.pi)
    )
    np.testing.assert_allclose(actual_loglike, expected_loglike, rtol=0.0, atol=2.0e-10)


@pytest.mark.parametrize("flat_timing", (False, True))
@pytest.mark.parametrize(
    ("initial_lag", "multiplier"),
    (
        ("explicit_parameter", None),
        ("stationary_marginalized", None),
        ("scaled_stationary_marginalized", 0.0),
        ("scaled_stationary_marginalized", 1.0),
        ("scaled_stationary_marginalized", 100.0),
    ),
)
def test_two_component_coordinates_preserve_observation_moments(
    flat_timing, initial_lag, multiplier
):
    times = np.array([10.0, 11.5, 15.0, 22.0, 38.0, 70.0])
    parameters = _two_component_params(initial_lag_variance_multiplier=multiplier)
    moments = []
    designs = []
    for coordinates in ("phic_omgc_omgs", "phic_omgc_xsdlag"):
        model = TwoComponentTimingModel(
            times,
            state_coordinates=coordinates,
            initial_delta_lag=initial_lag,
            marginalize_phase_spin_spindown=flat_timing,
            torque_noise_covariance=TORQUE_NOISE_COVARIANCE,
        )
        # In particular, the departure model must work without a lag parameter.
        active_parameters = {name: parameters[name] for name in model.parameter_keys}
        dynamics = model.prepare_dynamics(active_parameters)
        inputs = PreparedKFInputs(
            y=jnp.zeros((times.size, 1)),
            H=jnp.tile(jnp.array([[[-0.01, 0.0, 0.0]]]), (times.size, 1, 1)),
            R=jnp.full((times.size, 1, 1), 1.0e-8),
            obs_dim_by_epoch=np.ones(times.size, dtype=np.int32),
            **dynamics._asdict(),
        )
        moments.append(materialize_state_space_observation_moments(inputs))
        designs.append(jnp.einsum("nms,nsd->nmd", inputs.H, model.flat_state_responses))

    np.testing.assert_allclose(
        moments[1].mean, moments[0].mean, rtol=2.0e-12, atol=1.0e-16
    )
    np.testing.assert_allclose(
        moments[1].covariance, moments[0].covariance, rtol=2.0e-12, atol=1.0e-20
    )
    np.testing.assert_array_equal(designs[1], designs[0])


@pytest.mark.parametrize(
    "initial_lag",
    ("explicit_parameter", "stationary_marginalized", "scaled_stationary_marginalized"),
)
def test_scaled_departure_initialization_survives_unscaled_variance_overflow(
    initial_lag,
):
    model = TwoComponentTimingModel(
        np.array([0.0, 1.5, 5.0]),
        state_coordinates="phic_omgc_xsdlag",
        initial_delta_lag=initial_lag,
        torque_noise_covariance=TORQUE_NOISE_COVARIANCE,
    )
    parameters = _two_component_params(
        ratio=1.0e-170, Q_c=0.35e-9, initial_lag_variance_multiplier=100.0
    )
    parameters = {name: parameters[name] for name in model.parameter_keys}
    dynamics = model.prepare_dynamics(parameters)
    for array in dynamics:
        assert np.all(np.isfinite(array))
    # At this ratio, x_s**2 underflows. The scaled stationary variance remains
    # tau * Q_xis / 2; constructing the unscaled variance first would overflow.
    expected_variance = 0.0
    if initial_lag != "explicit_parameter":
        expected_variance = (
            parameters["tau"] * (parameters["Q_xitot"] - parameters["Q_c"]) / 2.0
        )
        if initial_lag == "scaled_stationary_marginalized":
            expected_variance *= parameters["initial_lag_variance_multiplier"]
    np.testing.assert_allclose(
        dynamics.P0[2, 2], expected_variance, rtol=2.0e-15, atol=0.0
    )


@pytest.mark.parametrize(
    ("model_class", "parameters"),
    (
        (TwoComponentTimingModel, _two_component_params()),
        (OneComponentTimingModel, _one_component_params()),
    ),
)
def test_flat_state_responses_reconstruct_explicit_deterministic_mean(
    model_class, parameters
):
    state_times_s = np.asarray([0.0, 1.5, 5.0, 12.0])
    model_kwargs = (
        {"torque_noise_covariance": TORQUE_NOISE_COVARIANCE}
        if model_class is TwoComponentTimingModel
        else {}
    )
    explicit_model = model_class(state_times_s, **model_kwargs)
    flat_model = model_class(
        state_times_s,
        marginalize_phase_spin_spindown=True,
        **model_kwargs,
    )
    flat_parameters = {
        name: value
        for name, value in parameters.items()
        if name not in flat_model.flat_parameter_names
    }

    explicit_F, _, explicit_B, explicit_x0, _ = explicit_model.prepare_dynamics(
        parameters
    )
    flat_F, _, flat_B, flat_x0, _ = flat_model.prepare_dynamics(flat_parameters)
    explicit_states = [np.asarray(explicit_x0)]
    flat_states = [np.asarray(flat_x0)]
    for explicit_transition, explicit_drive, flat_transition, flat_drive in zip(
        np.asarray(explicit_F),
        np.asarray(explicit_B),
        np.asarray(flat_F),
        np.asarray(flat_B),
        strict=True,
    ):
        explicit_states.append(
            explicit_transition @ explicit_states[-1] + explicit_drive
        )
        flat_states.append(flat_transition @ flat_states[-1] + flat_drive)

    flat_coefficients = np.asarray(
        [parameters[name] for name in flat_model.flat_parameter_names]
    )
    reconstructed = np.stack(flat_states) + np.einsum(
        "ksd,d->ks",
        np.asarray(flat_model.flat_state_responses),
        flat_coefficients,
    )

    assert set(flat_model.flat_parameter_names).isdisjoint(flat_model.parameter_keys)
    np.testing.assert_allclose(reconstructed, np.stack(explicit_states))


def test_two_component_dynamics_are_jitted_and_differentiable():
    model = TwoComponentTimingModel(
        np.asarray([0.0, 1.5, 5.0]),
        torque_noise_covariance=TORQUE_NOISE_COVARIANCE,
    )
    fixed = _two_component_params()

    def final_phase(lag):
        params = {**fixed, "lag": lag}
        F, _, B, x0, _ = model.prepare_dynamics(params)
        x1 = F[0] @ x0 + B[0]
        return (F[1] @ x1 + B[1])[0]

    value = jax.jit(final_phase)(fixed["lag"])
    gradient = jax.grad(final_phase)(fixed["lag"])

    assert np.isfinite(float(value))
    assert np.isfinite(float(gradient))


def test_one_component_qc_zero_is_deterministic():
    model = OneComponentTimingModel(np.asarray([0.0, 2.0, 5.0]))
    F, Q, B, x0, P0 = model.prepare_dynamics(
        _one_component_params(
            delta_phic_0=0.0,
            delta_omgc_0=0.0,
            delta_omgc_dot=0.0,
            Qc=0.0,
        )
    )

    assert F.shape == (2, 2, 2)
    assert B.shape == (2, 2)
    np.testing.assert_array_equal(Q, np.zeros((2, 2, 2)))
    np.testing.assert_array_equal(x0, np.zeros(2))
    np.testing.assert_array_equal(P0, np.zeros((2, 2)))


def test_timing_model_simulation_draws_nonzero_initial_covariance(monkeypatch):
    model = OneComponentTimingModel(np.asarray([0.0, 1.0]))
    F = np.eye(2, dtype=np.float64)[None, :, :]
    Q = np.array([[[0.3, 0.05], [0.05, 0.2]]], dtype=np.float64)
    B = np.array([[0.1, -0.2]], dtype=np.float64)
    x0 = np.array([1.0, -1.0], dtype=np.float64)
    P0 = np.array([[0.5, 0.1], [0.1, 0.4]], dtype=np.float64)
    monkeypatch.setattr(
        model,
        "prepare_dynamics",
        lambda _params: (F, Q, B, x0, P0),
    )

    seed = 19
    expected_rng = np.random.default_rng(seed)
    expected_initial = expected_rng.multivariate_normal(
        mean=x0, cov=P0, check_valid="raise"
    )
    expected_process_noise = expected_rng.multivariate_normal(
        mean=np.zeros(2, dtype=np.float64), cov=Q[0], check_valid="raise"
    )
    expected = np.stack(
        (
            expected_initial,
            F[0] @ expected_initial + B[0] + expected_process_noise,
        )
    )

    simulated = model.simulate({}, rng=np.random.default_rng(seed))

    np.testing.assert_array_equal(simulated, expected)


def test_timing_models_require_strictly_increasing_state_times():
    with pytest.raises(ValueError, match="strictly increasing"):
        OneComponentTimingModel(np.asarray([0.0, 0.0]))
