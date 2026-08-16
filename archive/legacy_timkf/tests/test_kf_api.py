import jax
import jax.numpy as jnp
import numpy as np
import pytest

from timkf.kalman import KalmanFilterStandard, PreparedKFInputs
from timkf.models import TwoComponentPhaseModelWithDM
from timkf.constants import DEFAULT_SYSTEM_TAG


def _prepared_inputs(*, numeric_impl: str = "numpy") -> PreparedKFInputs:
    n_obs = 5
    n_states = 2
    m = 2
    y = np.ones((n_obs, m), dtype=np.float64) * 0.3
    H = np.zeros((n_obs, m, n_states), dtype=np.float64)
    H[:, :, 0] = 1.0
    R = np.repeat(np.eye(m, dtype=np.float64)[None, :, :] * 0.1, n_obs, axis=0)
    F = np.repeat(np.eye(n_states, dtype=np.float64)[None, :, :], n_obs - 1, axis=0)
    Q = (
        np.repeat(np.eye(n_states, dtype=np.float64)[None, :, :], n_obs - 1, axis=0)
        * 1e-6
    )
    B = np.zeros((n_obs - 1, n_states), dtype=np.float64)
    x0 = np.zeros(n_states, dtype=np.float64)
    P0 = np.eye(n_states, dtype=np.float64)
    mask = np.ones((n_obs, m), dtype=np.float64)
    obs_dim_by_epoch = np.full(n_obs, m, dtype=np.int32)
    return PreparedKFInputs(
        numeric_impl=numeric_impl,
        y=y,
        H=H,
        R=R,
        F=F,
        B=B,
        Q=Q,
        x0=x0,
        P0=P0,
        mask=mask,
        obs_dim_by_epoch=obs_dim_by_epoch,
    )


def _zero_residual_prepared(*, numeric_impl: str = "numpy") -> PreparedKFInputs:
    n_obs = 2
    n_states = 1
    m = 2
    return PreparedKFInputs(
        numeric_impl=numeric_impl,
        y=np.zeros((n_obs, m), dtype=np.float64),
        H=np.zeros((n_obs, m, n_states), dtype=np.float64),
        R=np.repeat(np.eye(m, dtype=np.float64)[None, :, :], n_obs, axis=0),
        F=np.ones((n_obs - 1, n_states, n_states), dtype=np.float64),
        B=np.zeros((n_obs - 1, n_states), dtype=np.float64),
        Q=np.zeros((n_obs - 1, n_states, n_states), dtype=np.float64),
        x0=np.zeros(n_states, dtype=np.float64),
        P0=np.zeros((n_states, n_states), dtype=np.float64),
        mask=np.ones((n_obs, m), dtype=np.float64),
        obs_dim_by_epoch=np.full(n_obs, m, dtype=np.int32),
    )


def _model(*, numeric_impl: str = "numpy") -> TwoComponentPhaseModelWithDM:
    times = np.array([0.0, 7.0 * 86400.0, 14.0 * 86400.0], dtype=np.float64)
    y_by_epoch = [
        np.array([0.0], dtype=np.float64),
        np.array([1e-4, -2e-4], dtype=np.float64),
        np.array([3e-4], dtype=np.float64),
    ]
    var_by_epoch = [
        np.array([1e-6], dtype=np.float64),
        np.array([1e-6, 2e-6], dtype=np.float64),
        np.array([1e-6], dtype=np.float64),
    ]
    nu_by_epoch = [
        np.array([1400.0], dtype=np.float64),
        np.array([1400.0, 800.0], dtype=np.float64),
        np.array([1400.0], dtype=np.float64),
    ]
    return TwoComponentPhaseModelWithDM(
        times=times,
        data=y_by_epoch,
        meas_cov_diag=var_by_epoch,
        nu_ep_MHz=nu_by_epoch,
        omega_ref=100.0,
        data_mode="nb",
        dm_process="rw",
        system_tag_by_epoch=[
            np.full(v.shape, DEFAULT_SYSTEM_TAG, dtype=object) for v in y_by_epoch
        ],
        numeric_impl=numeric_impl,
    )


def _base_params() -> dict[str, float]:
    return {
        "tau": 1e6,
        "lag": 1e-5,
        "delta_omgc_dot": 0.0,
        "ratio": 0.25,
        "Q_xitot": 2e-30,
        "p_xic": 0.5,
        "Qdm": 1e-26,
        "EFAC_GLOBAL": 1.0,
        "EQUAD_GLOBAL": 1e-5,
        "jitter_GLOBAL": 1e-6,
        "delta_phic_0": 0.0,
        "delta_phis_0": 0.0,
        "delta_omgc_0": 0.0,
        "delta_dm_0": 0.0,
    }


def test_kf_prepared_inputs_numpy_smoke():
    ll = KalmanFilterStandard(_prepared_inputs()).get_likelihood()
    assert np.isfinite(float(ll))


def test_kf_loglike_includes_every_observation_and_burn_applies_to_epochs():
    kf_np = KalmanFilterStandard(_prepared_inputs(numeric_impl="numpy"))
    states_np = kf_np.get_states()
    assert states_np.loglike.shape == (5,)
    np.testing.assert_allclose(states_np.x_pred[0], kf_np.x0)
    np.testing.assert_allclose(states_np.P_pred[0], kf_np.P0)
    assert np.isclose(
        float(kf_np.get_likelihood(loglike_burn=0)),
        float(np.sum(states_np.loglike)),
    )
    assert np.isclose(
        float(kf_np.get_likelihood(loglike_burn=2)),
        float(np.sum(states_np.loglike[2:])),
    )

    kf_jax = KalmanFilterStandard(_prepared_inputs(numeric_impl="jax"))
    lls_scan = np.asarray(kf_jax.run_skf().loglike, dtype=np.float64)
    assert tuple(np.asarray(lls_scan).shape) == (5,)
    np.testing.assert_allclose(lls_scan, states_np.loglike, rtol=1e-12, atol=1e-12)
    assert np.isclose(
        float(kf_jax.get_likelihood(loglike_burn=0)),
        float(np.sum(lls_scan)),
    )
    assert np.isclose(
        float(kf_jax.get_likelihood(loglike_burn=2)),
        float(np.sum(lls_scan[2:])),
    )


def test_kf_likelihood_uses_observation_dimension_not_residual_value():
    expected = -2.0 * np.log(2.0 * np.pi)

    ll_np = KalmanFilterStandard(
        _zero_residual_prepared(numeric_impl="numpy")
    ).get_likelihood()
    ll_jax = KalmanFilterStandard(
        _zero_residual_prepared(numeric_impl="jax")
    ).get_likelihood()
    ll_pkf = KalmanFilterStandard(
        _zero_residual_prepared(numeric_impl="jax")
    ).get_likelihood(use_pkf=True)

    assert np.isclose(float(ll_np), expected)
    assert np.isclose(float(ll_jax), expected)
    assert np.isclose(float(ll_pkf), expected)


@pytest.mark.parametrize("numeric_impl", ["numpy", "jax"])
def test_kf_likelihood_responds_to_first_observation(numeric_impl):
    prepared = _zero_residual_prepared(numeric_impl=numeric_impl)
    shifted_y = np.asarray(prepared.y).copy()
    shifted_y[0, 0] = 2.0
    shifted = PreparedKFInputs(**{**prepared.__dict__, "y": shifted_y})

    baseline = KalmanFilterStandard(prepared).get_likelihood()
    shifted_ll = KalmanFilterStandard(shifted).get_likelihood()

    assert np.isclose(float(shifted_ll - baseline), -2.0)


def test_kf_get_likelihood_jax_parallel_matches_sequential_filter_burn_semantics():
    rng = np.random.default_rng(7)
    prepared = _prepared_inputs(numeric_impl="jax")
    prepared = PreparedKFInputs(
        **{
            **prepared.__dict__,
            "y": rng.normal(0.0, 0.1, size=(prepared.n_obs, prepared.max_obs_dim)).astype(np.float64),
            "H": rng.normal(0.0, 0.2, size=(prepared.n_obs, prepared.max_obs_dim, prepared.n_states)).astype(np.float64),
        }
    )
    H = np.asarray(prepared.H)
    H[:, :, 0] += 1.0
    prepared = PreparedKFInputs(**{**prepared.__dict__, "H": H})
    kf = KalmanFilterStandard(prepared)
    lls_np = np.asarray(kf.run_skf().loglike, dtype=np.float64)

    for burn in (0, 1, 3, -1, 10):
        expected = float(np.sum(lls_np[burn:]))
        got_sequential_likelihood = float(kf.get_likelihood(loglike_burn=burn))
        got_parallel = float(kf.get_likelihood(loglike_burn=burn, use_pkf=True))
        assert np.isclose(got_sequential_likelihood, expected)
        assert np.isclose(got_parallel, expected)


def test_kf_get_likelihood_jax_traceable_padded():
    kf = KalmanFilterStandard(_prepared_inputs(numeric_impl="jax"))

    def scaled_ll(alpha):
        return alpha * kf.get_likelihood()

    g = jax.grad(scaled_ll)(1.0)
    assert np.isfinite(float(g))


def test_kf_run_pkf_matches_sequential_filtered_posteriors():
    kf = KalmanFilterStandard(_prepared_inputs(numeric_impl="jax"))
    results = kf.run_skf()
    x_filt, P_filt = kf.run_pkf()
    assert tuple(np.asarray(x_filt).shape) == (5, 2)
    assert tuple(np.asarray(P_filt).shape) == (5, 2, 2)
    assert np.allclose(np.asarray(x_filt), np.asarray(results.x_filt))
    assert np.allclose(np.asarray(P_filt), np.asarray(results.P_filt))


def test_model_prepare_outputs_padded_inputs_for_kf():
    model = _model()
    prepared = model.prepare(_base_params())
    ll = KalmanFilterStandard(prepared).get_likelihood()
    model_ll = model.loglike(_base_params())

    assert np.isfinite(float(ll))
    assert np.isclose(float(model_ll), float(ll))
    assert prepared.y.shape == (3, 2)
    assert prepared.H.shape == (3, 2, 5)
    assert prepared.R.shape == (3, 2, 2)
    assert tuple(np.asarray(prepared.obs_dim_by_epoch)) == (1, 2, 1)


def test_model_loglike_is_jittable_with_traced_parameters():
    model = _model(numeric_impl="jax")
    base_params = _base_params()

    def scaled_loglike(scale):
        params = dict(base_params)
        params["lag"] = scale * base_params["lag"]
        return model.loglike(params)

    value = jax.jit(scaled_loglike)(jnp.asarray(1.0, dtype=jnp.float64))
    grad = jax.grad(scaled_loglike)(jnp.asarray(1.0, dtype=jnp.float64))

    assert np.isfinite(float(value))
    assert np.isfinite(float(grad))


def test_model_prepare_tied_initial_spin_offsets_rejects_explicit_delta_omgs():
    model = _model()
    params = _base_params()
    params["delta_omgs_0"] = 0.0

    with pytest.raises(ValueError, match="tie_initial_spin_offsets=True"):
        model.prepare(params)


def test_model_prepare_requires_delta_omgs_when_untied():
    model = TwoComponentPhaseModelWithDM(
        times=np.array([0.0, 7.0 * 86400.0, 14.0 * 86400.0], dtype=np.float64),
        data=[
            np.array([0.0], dtype=np.float64),
            np.array([1e-4, -2e-4], dtype=np.float64),
            np.array([3e-4], dtype=np.float64),
        ],
        meas_cov_diag=[
            np.array([1e-6], dtype=np.float64),
            np.array([1e-6, 2e-6], dtype=np.float64),
            np.array([1e-6], dtype=np.float64),
        ],
        nu_ep_MHz=[
            np.array([1400.0], dtype=np.float64),
            np.array([1400.0, 800.0], dtype=np.float64),
            np.array([1400.0], dtype=np.float64),
        ],
        omega_ref=100.0,
        data_mode="nb",
        dm_process="rw",
        system_tag_by_epoch=[
            np.full((1,), DEFAULT_SYSTEM_TAG, dtype=object),
            np.full((2,), DEFAULT_SYSTEM_TAG, dtype=object),
            np.full((1,), DEFAULT_SYSTEM_TAG, dtype=object),
        ],
        numeric_impl="numpy",
        tie_initial_spin_offsets=False,
    )

    with pytest.raises(ValueError, match="requires parameter 'delta_omgs_0'"):
        model.prepare(_base_params())


def test_model_prepare_ou_requires_tau_dm():
    model = TwoComponentPhaseModelWithDM(
        times=np.array([0.0, 7.0 * 86400.0, 14.0 * 86400.0], dtype=np.float64),
        data=[
            np.array([0.0], dtype=np.float64),
            np.array([1e-4, -2e-4], dtype=np.float64),
            np.array([3e-4], dtype=np.float64),
        ],
        meas_cov_diag=[
            np.array([1e-6], dtype=np.float64),
            np.array([1e-6, 2e-6], dtype=np.float64),
            np.array([1e-6], dtype=np.float64),
        ],
        nu_ep_MHz=[
            np.array([1400.0], dtype=np.float64),
            np.array([1400.0, 800.0], dtype=np.float64),
            np.array([1400.0], dtype=np.float64),
        ],
        omega_ref=100.0,
        data_mode="nb",
        dm_process="ou",
        system_tag_by_epoch=[
            np.full((1,), DEFAULT_SYSTEM_TAG, dtype=object),
            np.full((2,), DEFAULT_SYSTEM_TAG, dtype=object),
            np.full((1,), DEFAULT_SYSTEM_TAG, dtype=object),
        ],
        numeric_impl="numpy",
    )

    with pytest.raises(ValueError, match="requires parameter 'tau_dm'"):
        model.prepare(_base_params())


def test_model_prepare_rw_rejects_tau_dm():
    model = _model()
    params = _base_params()
    params["tau_dm"] = 10.0

    with pytest.raises(ValueError, match="forbids parameter 'tau_dm'"):
        model.prepare(params)
