import inspect

import numpy as np
import pytest

from timkf.constants import DEFAULT_SYSTEM_TAG, OBS_KIND_TIMING_ID
from timkf.kalman import KalmanFilterStandard
from timkf.models import OneComponentTimingModel, TwoComponentTimingModel
from timkf.observations import prepare_timing_observation_padded_cache


def _two_component_params(**overrides):
    params = {
        "tau": 20.0,
        "lag": 0.03,
        "delta_omgc_dot": -2.0e-6,
        "ratio": 4.0,
        "Q_xitot": 1.0e-9,
        "p_xic": 0.35,
        "delta_phic_0": 0.2,
        "delta_omgc_0": 4.0e-4,
        "delta_lag_0": -5.0e-3,
    }
    params.update(overrides)
    return params


def test_timing_observation_builder_preserves_ragged_seconds_contract():
    residual_s = [np.array([1.0e-6, -2.0e-6]), np.array([3.0e-6])]
    variance_s2 = [np.array([1.0e-12, 4.0e-12]), np.array([9.0e-12])]
    omega_ref = [np.array([100.0, 200.0]), np.array([400.0])]

    cache = prepare_timing_observation_padded_cache(
        residual_s,
        variance_s2,
        omega_ref,
        backend="numpy",
        n_states=3,
    )

    np.testing.assert_array_equal(cache.obs_dim_by_epoch, np.array([2, 1]))
    np.testing.assert_allclose(cache.y_padded[0], residual_s[0])
    np.testing.assert_allclose(cache.var_padded[0], variance_s2[0])
    np.testing.assert_allclose(cache.H_padded[0, :, 0], [-0.01, -0.005])
    np.testing.assert_allclose(cache.H_padded[1, 0, 0], -1.0 / 400.0)
    np.testing.assert_allclose(cache.H_padded[1, 1], np.zeros(3))
    np.testing.assert_array_equal(cache.mask_padded, [[1.0, 1.0], [1.0, 0.0]])
    assert cache.system_tags_unique == (DEFAULT_SYSTEM_TAG,)
    assert cache.obs_kind_padded[0, 0] == OBS_KIND_TIMING_ID


def test_timing_observation_builder_broadcasts_explicit_global_scalars():
    cache = prepare_timing_observation_padded_cache(
        [np.array([1.0e-6, -2.0e-6]), np.array([3.0e-6])],
        measurement_variance_s2=4.0e-12,
        omega_ref_rad_s=200.0,
        backend="numpy",
        n_states=3,
    )

    np.testing.assert_allclose(cache.var_padded[cache.mask_padded.astype(bool)], 4.0e-12)
    np.testing.assert_allclose(
        cache.H_padded[:, :, 0][cache.mask_padded.astype(bool)], -1.0 / 200.0
    )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("residual_s", [0.0, np.nan], "residual_s must be finite"),
        (
            "measurement_variance_s2",
            [1.0e-12, 0.0],
            "measurement_variance_s2 must be finite and positive",
        ),
        (
            "omega_ref_rad_s",
            [100.0, -1.0],
            "omega_ref_rad_s must be finite and positive",
        ),
    ],
)
def test_timing_observation_builder_rejects_invalid_units_inputs(
    field, value, message
):
    inputs = {
        "residual_s": [0.0, 0.0],
        "measurement_variance_s2": [1.0e-12, 1.0e-12],
        "omega_ref_rad_s": [100.0, 100.0],
    }
    inputs[field] = value
    with pytest.raises(ValueError, match=message):
        prepare_timing_observation_padded_cache(
            **inputs, backend="numpy", n_states=3
        )


def test_two_component_timing_model_uses_reduced_sampled_initial_state():
    model = TwoComponentTimingModel(
        state_times_s=[0.0, 1.5, 5.0, 12.0],
        residual_s=np.zeros(4),
        measurement_variance_s2=np.full(4, 1.0e-8),
        omega_ref_rad_s=[100.0, 101.0, 102.0, 103.0],
    )
    params = _two_component_params()
    prepared = model.prepare(params)

    assert prepared.F.shape == (3, 3, 3)
    assert prepared.Q.shape == (3, 3, 3)
    assert prepared.B.shape == (3, 3)
    np.testing.assert_allclose(
        prepared.x0,
        [
            params["delta_phic_0"],
            params["delta_omgc_0"],
            params["delta_omgc_0"] - params["lag"] + params["delta_lag_0"],
        ],
    )
    np.testing.assert_array_equal(prepared.P0, np.zeros((3, 3)))
    np.testing.assert_allclose(
        np.asarray(prepared.H)[:, 0, 0], -1.0 / np.array([100, 101, 102, 103])
    )
    np.testing.assert_allclose(
        np.asarray(prepared.R)[:, 0, 0], np.full(4, 1.0e-8)
    )

    result = KalmanFilterStandard(prepared).get_states()
    assert result.loglike.shape == (4,)
    assert np.isfinite(np.asarray(model.loglike(params)))
    assert "loglike_burn" not in inspect.signature(model.loglike).parameters


def test_dynamics_only_model_is_explicitly_reserved_for_hybrid_likelihood():
    model = TwoComponentTimingModel.for_hybrid([0.0, 1.0])

    F, Q, B, x0, P0 = model.prepare_dynamics(_two_component_params())
    assert F.shape == (1, 3, 3)
    assert Q.shape == (1, 3, 3)
    assert B.shape == (1, 3)
    assert x0.shape == (3,)
    assert P0.shape == (3, 3)
    with pytest.raises(RuntimeError, match="dynamics-only"):
        model.prepare(_two_component_params())


def test_two_component_timing_model_rejects_missing_and_legacy_parameters():
    model = TwoComponentTimingModel(
        [0.0, 1.0],
        [0.0, 0.0],
        [1.0e-8, 1.0e-8],
        [100.0, 100.0],
    )
    params = _two_component_params()
    params.pop("delta_lag_0")
    params["delta_omgs_0"] = 0.0
    params["delta_phis_0"] = 0.0

    with pytest.raises(ValueError, match=r"missing=.*delta_lag_0.*unknown=.*delta_omgs_0"):
        model.prepare(params)


def test_two_component_forward_phase_maps_to_negative_seconds():
    omega_ref = np.array([80.0, 90.0, 100.0, 110.0])
    model = TwoComponentTimingModel(
        [0.0, 0.7, 2.0, 4.5],
        np.zeros(4),
        np.full(4, 1.0e-10),
        omega_ref,
        backend="numpy",
    )
    prepared = model.prepare(_two_component_params(Q_xitot=0.0))

    state = np.asarray(prepared.x0)
    phase = [state[0]]
    for F_t, B_t in zip(np.asarray(prepared.F), np.asarray(prepared.B)):
        state = F_t @ state + B_t
        phase.append(state[0])
    phase = np.asarray(phase)
    seconds_prediction = np.einsum(
        "tij,tj->ti", np.asarray(prepared.H), np.column_stack(
            [phase, np.zeros((phase.size, 2))]
        )
    )[:, 0]

    np.testing.assert_allclose(seconds_prediction, -phase / omega_ref)
    assert np.sign(seconds_prediction[0]) == -np.sign(phase[0])

    correct_sign_model = TwoComponentTimingModel(
        [0.0, 0.7, 2.0, 4.5],
        seconds_prediction,
        np.full(4, 1.0e-10),
        omega_ref,
        backend="numpy",
    )
    opposite_sign_model = TwoComponentTimingModel(
        [0.0, 0.7, 2.0, 4.5],
        -seconds_prediction,
        np.full(4, 1.0e-10),
        omega_ref,
        backend="numpy",
    )
    params = _two_component_params(Q_xitot=0.0)
    assert correct_sign_model.loglike(params) > opposite_sign_model.loglike(params)


@pytest.mark.parametrize("backend", ["jax", "numpy"])
def test_one_component_qc_zero_is_deterministic_same_interface(backend):
    model = OneComponentTimingModel(
        [0.0, 2.0, 5.0],
        [0.0, 0.0, 0.0],
        [1.0e-8, 1.0e-8, 1.0e-8],
        [100.0, 100.0, 100.0],
        backend=backend,
    )
    params = {
        "delta_phic_0": 0.0,
        "delta_omgc_0": 0.0,
        "delta_omgc_dot": 0.0,
        "Qc": 0.0,
    }
    prepared = model.prepare(params)

    assert prepared.F.shape == (2, 2, 2)
    np.testing.assert_array_equal(prepared.Q, np.zeros((2, 2, 2)))
    np.testing.assert_array_equal(prepared.P0, np.zeros((2, 2)))
    assert KalmanFilterStandard(prepared).get_states().loglike.shape == (3,)
    assert np.isfinite(np.asarray(model.loglike(params)))


def test_timing_models_require_strictly_increasing_finite_state_times():
    with pytest.raises(ValueError, match="strictly increasing"):
        OneComponentTimingModel(
            [0.0, 0.0], [0.0, 0.0], [1.0, 1.0], [100.0, 100.0]
        )
    with pytest.raises(ValueError, match="finite"):
        TwoComponentTimingModel(
            [0.0, np.inf], [0.0, 0.0], [1.0, 1.0], [100.0, 100.0]
        )
