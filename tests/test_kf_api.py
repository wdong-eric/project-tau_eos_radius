import jax
import numpy as np

from timkf.kalman import KalmanFilterStandard
from timkf.observations import (
    ObservationSeries,
    build_phase_dm_observation_series,
    prepare_phase_dm_observation_template,
    materialize_phase_dm_observation_dense,
)


class _StubModel:
    n_states = 5

    def __init__(self, obs, *, numeric_impl: str = "numpy"):
        self.obs = obs
        self.numeric_impl = numeric_impl
        self.times = np.arange(obs.n_obs, dtype=float)

    def _prepare_KF_essentials(self, params):
        n = self.obs.n_obs - 1
        self.F = np.repeat(np.eye(5)[None, :, :], n, axis=0)
        self.Q = np.repeat(np.eye(5)[None, :, :], n, axis=0) * 1e-6
        self.B = np.zeros((n, 5))
        self.x0 = np.zeros(5)
        self.P0 = np.eye(5)
        self.observation_series = self.obs


def test_kf_model_driven_with_ragged_observations():
    y = [np.array([0.1]), np.array([0.2, 0.3]), np.array([0.4])]
    r = [np.array([1e-3]), np.array([1e-3, 2e-3]), np.array([3e-3])]
    nu = [np.array([1400.0]), np.array([1400.0, 700.0]), np.array([800.0])]

    obs = build_phase_dm_observation_series(
        y,
        r,
        omega_ref=100.0,
        efac=1.0,
        equad=0.0,
        nu_ep_MHz=nu,
    )
    kf = KalmanFilterStandard(_StubModel(obs))
    ll = kf.get_likelihood({})
    assert np.isfinite(float(ll))


def test_kf_model_driven_single_channel_phase_dm_no_crash_numpy():
    y = [np.array([0.1]), np.array([0.2]), np.array([0.4])]
    r = [np.array([1e-3]), np.array([1e-3]), np.array([3e-3])]
    nu = [np.array([1400.0]), np.array([1400.0]), np.array([800.0])]

    obs = build_phase_dm_observation_series(
        y,
        r,
        omega_ref=100.0,
        efac=1.0,
        equad=0.0,
        nu_ep_MHz=nu,
    )
    kf = KalmanFilterStandard(_StubModel(obs))
    ll = kf.get_likelihood({})
    assert np.isfinite(float(ll))


def test_kf_matrix_constructor_dense():
    n_obs = 4
    n_states = 2
    m = 1

    y = np.zeros((n_obs, m))
    H = np.zeros((n_obs, m, n_states))
    H[:, :, 0] = 1.0
    R = np.repeat(np.eye(m)[None, :, :], n_obs, axis=0)

    F = np.repeat(np.eye(n_states)[None, :, :], n_obs - 1, axis=0)
    Q = np.repeat(np.eye(n_states)[None, :, :], n_obs - 1, axis=0) * 1e-6
    B = np.zeros((n_obs - 1, n_states))
    x0 = np.zeros(n_states)
    P0 = np.eye(n_states)

    kf = KalmanFilterStandard(y, n_states, F, B, Q, R, H, x0, P0, numeric_impl="numpy")
    ll = kf.get_likelihood()
    assert np.isfinite(float(ll))


def test_kf_loglike_is_n_steps_and_burn_applies_to_updates():
    n_obs = 5
    n_states = 2
    m = 1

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

    kf_np = KalmanFilterStandard(
        y, n_states, F, B, Q, R, H, x0, P0, numeric_impl="numpy"
    )
    states_np = kf_np.get_states()
    assert states_np.loglike.shape == (n_obs - 1,)
    assert np.isclose(
        float(kf_np.get_likelihood(loglikelihood_burn=0)),
        float(np.sum(states_np.loglike)),
    )
    assert np.isclose(
        float(kf_np.get_likelihood(loglikelihood_burn=2)),
        float(np.sum(states_np.loglike[2:])),
    )

    kf_jax = KalmanFilterStandard(
        y, n_states, F, B, Q, R, H, x0, P0, numeric_impl="jax"
    )
    lls_scan, *_ = kf_jax.run_jaxscan()
    assert tuple(np.asarray(lls_scan).shape) == (n_obs - 1,)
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
    n_obs = 6
    n_states = 3
    m = 2

    y = rng.normal(0.0, 0.1, size=(n_obs, m)).astype(np.float64)
    H = rng.normal(0.0, 0.2, size=(n_obs, m, n_states)).astype(np.float64)
    H[:, :, 0] += 1.0
    R = np.repeat(np.eye(m, dtype=np.float64)[None, :, :] * 0.05, n_obs, axis=0)
    F = np.repeat(np.eye(n_states, dtype=np.float64)[None, :, :], n_obs - 1, axis=0)
    Q = (
        np.repeat(np.eye(n_states, dtype=np.float64)[None, :, :], n_obs - 1, axis=0)
        * 1e-6
    )
    B = np.zeros((n_obs - 1, n_states), dtype=np.float64)
    x0 = np.zeros(n_states, dtype=np.float64)
    P0 = np.eye(n_states, dtype=np.float64)

    kf = KalmanFilterStandard(y, n_states, F, B, Q, R, H, x0, P0, numeric_impl="jax")
    lls, *_ = kf.run_jaxscan()
    lls_np = np.asarray(lls, dtype=np.float64)

    for burn in (0, 1, 3, -1, 10):
        expected = float(np.sum(lls_np[burn:]))
        got_scan = float(kf.get_likelihood_jaxscan(loglikelihood_burn=burn))
        got_generic = float(kf.get_likelihood(loglikelihood_burn=burn))
        assert np.isclose(got_scan, expected)
        assert np.isclose(got_generic, expected)


def test_observation_series_from_dense_is_not_ragged():
    n_obs = 3
    n_states = 2
    m = 2

    y = np.zeros((n_obs, m))
    H = np.zeros((n_obs, m, n_states))
    R = np.repeat(np.eye(m)[None, :, :], n_obs, axis=0)

    obs = ObservationSeries.from_dense(y, H, R)
    assert not obs.is_ragged


def test_kf_get_likelihood_jax_traceable_dense():
    n_obs = 4
    n_states = 2
    m = 1

    y = np.zeros((n_obs, m))
    H = np.zeros((n_obs, m, n_states))
    H[:, :, 0] = 1.0
    R = np.repeat(np.eye(m)[None, :, :], n_obs, axis=0)

    F = np.repeat(np.eye(n_states)[None, :, :], n_obs - 1, axis=0)
    Q = np.repeat(np.eye(n_states)[None, :, :], n_obs - 1, axis=0) * 1e-6
    B = np.zeros((n_obs - 1, n_states))
    x0 = np.zeros(n_states)
    P0 = np.eye(n_states)

    kf = KalmanFilterStandard(y, n_states, F, B, Q, R, H, x0, P0, numeric_impl="jax")

    def scaled_ll(alpha):
        return alpha * kf.get_likelihood()

    g = jax.grad(scaled_ll)(1.0)
    assert np.isfinite(float(g))


class _StubModelDenseFromRagged:
    numeric_impl = "jax"
    n_states = 5

    def __init__(self, obs):
        self.obs = obs
        self.times = np.arange(obs.n_obs, dtype=float)

    def _prepare_KF_essentials(self, params):
        n = self.obs.n_obs - 1
        self.F = np.repeat(np.eye(5)[None, :, :], n, axis=0)
        self.Q = np.repeat(np.eye(5)[None, :, :], n, axis=0) * 1e-6
        self.B = np.zeros((n, 5))
        self.x0 = np.zeros(5)
        self.P0 = np.eye(5)

        y = [np.asarray(ep.y) for ep in self.obs.epochs]
        r = [np.diag(np.asarray(ep.R)) for ep in self.obs.epochs]
        # Recover nu from H: beta = omega_ref * K_DM / nu^2. Here we only need
        # consistent shape padding, so a constant nu grid is enough for the test.
        nu = [np.linspace(800.0, 1400.0, len(ep.y)) for ep in self.obs.epochs]
        template = prepare_phase_dm_observation_template(
            y,
            r,
            nu,
            omega_ref=100.0,
            n_states=5,
        )
        y_d, H_d, R_d = materialize_phase_dm_observation_dense(
            template,
            efac=params["EFAC"],
            equad=params["EQUAD"],
            jitter=params.get("jitter", None),
            backend="jax",
        )
        self.observation_dense = {"y": y_d, "H": H_d, "R": R_d}
        self.observation_series = None


def test_kf_model_driven_dense_sampler_path_from_ragged_source():
    y = [np.array([0.1]), np.array([0.2, 0.3]), np.array([0.4])]
    r = [np.array([1e-3]), np.array([1e-3, 2e-3]), np.array([3e-3])]
    nu = [np.array([1400.0]), np.array([1400.0, 700.0]), np.array([800.0])]
    obs = build_phase_dm_observation_series(
        y,
        r,
        omega_ref=100.0,
        efac=1.0,
        equad=0.0,
        nu_ep_MHz=nu,
    )
    kf = KalmanFilterStandard(_StubModelDenseFromRagged(obs))
    ll = kf.get_likelihood({"EFAC": 1.1, "EQUAD": 1e-4, "jitter": 1e-5})
    assert np.isfinite(float(ll))


def test_kf_run_parallelscan_fixed_dim_dense_smoke():
    n_obs = 4
    n_states = 2
    m = 1
    y = np.zeros((n_obs, m), dtype=np.float64)
    H = np.zeros((n_obs, m, n_states), dtype=np.float64)
    H[:, :, 0] = 1.0
    R = np.repeat(np.eye(m, dtype=np.float64)[None, :, :], n_obs, axis=0)
    F = np.repeat(np.eye(n_states, dtype=np.float64)[None, :, :], n_obs - 1, axis=0)
    Q = (
        np.repeat(np.eye(n_states, dtype=np.float64)[None, :, :], n_obs - 1, axis=0)
        * 1e-6
    )
    B = np.zeros((n_obs - 1, n_states), dtype=np.float64)
    x0 = np.zeros(n_states, dtype=np.float64)
    P0 = np.eye(n_states, dtype=np.float64)
    kf = KalmanFilterStandard(y, n_states, F, B, Q, R, H, x0, P0, numeric_impl="jax")

    bs, Cs = kf.run_parallelscan()
    assert tuple(np.asarray(bs).shape) == (n_obs - 1, n_states)
    assert tuple(np.asarray(Cs).shape) == (n_obs - 1, n_states, n_states)


def test_kf_run_parallelscan_ragged_raises():
    y = [np.array([0.1]), np.array([0.2, 0.3]), np.array([0.4])]
    r = [np.array([1e-3]), np.array([1e-3, 2e-3]), np.array([3e-3])]
    nu = [np.array([1400.0]), np.array([1400.0, 700.0]), np.array([800.0])]
    obs = build_phase_dm_observation_series(
        y,
        r,
        omega_ref=100.0,
        efac=1.0,
        equad=0.0,
        nu_ep_MHz=nu,
    )
    kf = KalmanFilterStandard(_StubModel(obs, numeric_impl="jax"))
    kf.configure({})
    try:
        kf.run_parallelscan()
    except NotImplementedError:
        pass
    else:
        raise AssertionError("Expected NotImplementedError for ragged parallel scan")
