import jax
import numpy as np

from timkf.kalman import KalmanFilterStandard, PreparedKFInputs
from timkf.models import ModelConfig, TwoComponentPhaseModelWithDM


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


def _model() -> TwoComponentPhaseModelWithDM:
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
    cfg = ModelConfig(
        numeric_impl="numpy",
        IS_RESIDUAL=True,
        Omega_ref=100.0,
        Omega_dot_ref=-1e-10,
    )
    return TwoComponentPhaseModelWithDM(
        model_config=cfg,
        times=times,
        data=y_by_epoch,
        measurement_cov_diag=var_by_epoch,
        nu_ep_MHz=nu_by_epoch,
    )


def _base_params() -> dict[str, float]:
    return {
        "tau": 1e6,
        "lag": 1e-5,
        "delta_omgc_dot": 0.0,
        "ratio": 0.2,
        "Qc": 1e-30,
        "Qs": 1e-30,
        "Qdm": 1e-26,
        "EFAC": 1.0,
        "EQUAD": 1e-5,
        "jitter": 1e-6,
        "delta_phic_0": 0.0,
        "delta_phis_0": 0.0,
        "delta_omgc_0": 0.0,
        "delta_omgs_0": 0.0,
        "delta_dm_0": 0.0,
    }


def test_kf_prepared_inputs_numpy_smoke():
    ll = KalmanFilterStandard(_prepared_inputs()).get_likelihood()
    assert np.isfinite(float(ll))


def test_kf_loglike_is_n_steps_and_burn_applies_to_updates():
    kf_np = KalmanFilterStandard(_prepared_inputs(numeric_impl="numpy"))
    states_np = kf_np.get_states()
    assert states_np.loglike.shape == (4,)
    assert np.isclose(
        float(kf_np.get_likelihood(loglikelihood_burn=0)),
        float(np.sum(states_np.loglike)),
    )
    assert np.isclose(
        float(kf_np.get_likelihood(loglikelihood_burn=2)),
        float(np.sum(states_np.loglike[2:])),
    )

    kf_jax = KalmanFilterStandard(_prepared_inputs(numeric_impl="jax"))
    lls_scan, *_ = kf_jax.run_jaxscan()
    assert tuple(np.asarray(lls_scan).shape) == (4,)
    assert np.isclose(
        float(kf_jax.get_likelihood(loglikelihood_burn=0)),
        float(np.sum(np.asarray(lls_scan))),
    )
    assert np.isclose(
        float(kf_jax.get_likelihood(loglikelihood_burn=2)),
        float(np.sum(np.asarray(lls_scan)[2:])),
    )


def test_kf_get_likelihood_jaxscan_matches_full_scan_burn_semantics():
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
    lls, *_ = kf.run_jaxscan()
    lls_np = np.asarray(lls, dtype=np.float64)

    for burn in (0, 1, 3, -1, 10):
        expected = float(np.sum(lls_np[burn:]))
        got_scan = float(kf.get_likelihood_jaxscan(loglikelihood_burn=burn))
        got_generic = float(kf.get_likelihood(loglikelihood_burn=burn))
        assert np.isclose(got_scan, expected)
        assert np.isclose(got_generic, expected)


def test_kf_get_likelihood_jax_traceable_dense():
    kf = KalmanFilterStandard(_prepared_inputs(numeric_impl="jax"))

    def scaled_ll(alpha):
        return alpha * kf.get_likelihood()

    g = jax.grad(scaled_ll)(1.0)
    assert np.isfinite(float(g))


def test_kf_run_parallelscan_fixed_dim_dense_smoke():
    kf = KalmanFilterStandard(_prepared_inputs(numeric_impl="jax"))
    bs, Cs = kf.run_parallelscan()
    assert tuple(np.asarray(bs).shape) == (4, 2)
    assert tuple(np.asarray(Cs).shape) == (4, 2, 2)


def test_model_prepare_outputs_dense_inputs_for_kf():
    model = _model()
    prepared = model.prepare(_base_params())
    ll = KalmanFilterStandard(prepared).get_likelihood()

    assert np.isfinite(float(ll))
    assert prepared.y.shape == (3, 2)
    assert prepared.H.shape == (3, 2, 5)
    assert prepared.R.shape == (3, 2, 2)
    assert tuple(np.asarray(prepared.obs_dim_by_epoch)) == (1, 2, 1)
