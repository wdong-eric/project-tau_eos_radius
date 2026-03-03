import numpy as np
import jax

from timkf.core.kalman import KalmanFilterStandard
from timkf.core.observations import ObservationSeries, build_phase_dm_observation_series


class _StubModel:
    numeric_impl = "numpy"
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
