from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from typing import Any

from timkf import NP_LONGDOUBLE_TYPE

from .numerics._kalman_jax import JaxKalmanFilterBasics
from .numerics._kalman_numpy import NumpyKalmanFilterBasics


@dataclass
class KFResult:
    loglike: np.ndarray
    x_filt: np.ndarray
    P_filt: np.ndarray
    x_pred: np.ndarray
    P_pred: np.ndarray
    residual: list[np.ndarray]
    S_hphr: list[np.ndarray]
    K_gain: list[np.ndarray]


@dataclass(frozen=True)
class PreparedKFInputs:
    """Immutable dense Kalman inputs for one parameter point."""

    numeric_impl: str
    y: Any
    H: Any
    R: Any
    F: Any
    B: Any
    Q: Any
    x0: Any
    P0: Any
    mask: Any
    obs_dim_by_epoch: Any

    @property
    def n_obs(self) -> int:
        return int(np.asarray(self.y).shape[0])

    @property
    def n_states(self) -> int:
        return int(np.asarray(self.H).shape[-1])

    @property
    def max_obs_dim(self) -> int:
        return int(np.asarray(self.y).shape[1])


class KalmanFilterStandard:
    """Standard dense Kalman filter fed by PreparedKFInputs."""

    AVAILABLE_NUMERIC_IMPLS = ["numpy", "jax"]

    def __init__(self, prepared: PreparedKFInputs):
        self.numeric_impl = prepared.numeric_impl
        if self.numeric_impl not in self.AVAILABLE_NUMERIC_IMPLS:
            raise ValueError(
                f"Invalid numeric implementation: {self.numeric_impl}. "
                f"Available options are: {self.AVAILABLE_NUMERIC_IMPLS}"
            )

        self.op_dtype = (
            jnp.float64 if self.numeric_impl == "jax" else NP_LONGDOUBLE_TYPE
        )
        self._load_prepared(prepared)
        self._set_backend()

    def _load_prepared(self, prepared: PreparedKFInputs) -> None:
        if prepared.n_obs < 2:
            raise ValueError("Need at least 2 epochs (initial + one update)")

        self.n_obs = prepared.n_obs
        self.n_states = prepared.n_states
        self.max_meas_states = prepared.max_obs_dim
        self.obs_dim_by_epoch = np.asarray(prepared.obs_dim_by_epoch, dtype=np.int32)

        n_steps = self.n_obs - 1

        self.y = self._cast_array(prepared.y).reshape(
            (self.n_obs, self.max_meas_states)
        )
        self.H = self._cast_array(prepared.H).reshape(
            (self.n_obs, self.max_meas_states, self.n_states)
        )
        self.R = self._cast_array(prepared.R).reshape(
            (self.n_obs, self.max_meas_states, self.max_meas_states)
        )
        self.F = self._cast_array(prepared.F).reshape(
            (n_steps, self.n_states, self.n_states)
        )
        self.B = self._cast_array(prepared.B).reshape((n_steps, self.n_states))
        self.Q = self._cast_array(prepared.Q).reshape(
            (n_steps, self.n_states, self.n_states)
        )
        self.x0 = self._cast_array(prepared.x0).reshape((self.n_states,))
        self.P0 = self._cast_array(prepared.P0).reshape((self.n_states, self.n_states))
        self.mask = self._cast_array(prepared.mask).reshape(
            (self.n_obs, self.max_meas_states)
        )

    def _set_backend(self) -> None:
        if self.numeric_impl == "numpy":
            self._kf = NumpyKalmanFilterBasics(self.n_states)
            self.op_dtype = NP_LONGDOUBLE_TYPE
        else:
            self._kf = JaxKalmanFilterBasics(self.n_states)
            self.op_dtype = jnp.float64

        self.store_dtype = self._kf.store_dtype
        self.predict = self._kf.predict
        self.update = self._kf.update

    def _cast_array(self, values):
        if self.numeric_impl == "numpy":
            return np.asarray(values, dtype=self.op_dtype)
        return jnp.asarray(values, dtype=self.op_dtype)

    def get_likelihood(self, loglikelihood_burn: int = 0):
        if self.numeric_impl == "jax":
            return self._run_jaxscan_likelihood_only(
                loglikelihood_burn=loglikelihood_burn
            )
        results = self.run()
        ll_sum = np.sum(np.asarray(results.loglike)[loglikelihood_burn:])
        return self.op_dtype(ll_sum)

    def get_likelihood_jaxscan(self, loglikelihood_burn: int = 0):
        if self.numeric_impl != "jax":
            raise RuntimeError("get_likelihood_jaxscan requires numeric_impl='jax'")
        return self._run_jaxscan_likelihood_only(loglikelihood_burn=loglikelihood_burn)

    def get_states(self) -> KFResult:
        return self.run()

    def run(self) -> KFResult:
        x = self.x0.copy()
        P = self.P0.copy()
        n_steps = self.n_obs - 1

        lls = np.zeros(n_steps, dtype=self.store_dtype)
        x_f = np.zeros((n_steps, self.n_states), dtype=self.store_dtype)
        x_p = np.zeros((n_steps, self.n_states), dtype=self.store_dtype)
        P_f = np.zeros((n_steps, self.n_states, self.n_states), dtype=self.store_dtype)
        P_p = np.zeros((n_steps, self.n_states, self.n_states), dtype=self.store_dtype)
        residuals: list[np.ndarray] = []
        Ss: list[np.ndarray] = []
        Ks: list[np.ndarray] = []

        for t in range(n_steps):
            xp, Pp = self.predict(x, P, self.F[t], self.B[t], self.Q[t])
            x, P, ll, (res, S, K) = self.update(
                xp,
                Pp,
                self.y[t + 1],
                self.H[t + 1],
                self.R[t + 1],
            )

            lls[t] = np.asarray(ll, dtype=self.store_dtype)
            x_f[t] = np.asarray(x).reshape(self.n_states)
            P_f[t] = np.asarray(P).reshape((self.n_states, self.n_states))
            x_p[t] = np.asarray(xp).reshape(self.n_states)
            P_p[t] = np.asarray(Pp).reshape((self.n_states, self.n_states))
            residuals.append(np.asarray(res))
            Ss.append(np.asarray(S))
            Ks.append(np.asarray(K))

        return KFResult(
            loglike=lls,
            x_filt=x_f,
            P_filt=P_f,
            x_pred=x_p,
            P_pred=P_p,
            residual=residuals,
            S_hphr=Ss,
            K_gain=Ks,
        )

    def run_jaxscan(self):
        if self.numeric_impl != "jax":
            raise RuntimeError("run_jaxscan requires numeric_impl='jax'")

        def step(carry, inputs):
            x, P = carry
            F, B, Q, y, H, R = inputs
            xpred, Ppred = self.predict(x, P, F, B, Q)
            x, P, ll, _ = self.update(xpred, Ppred, y, H, R)
            return (x, P), (x, P, xpred, Ppred, ll)

        inputs = (self.F, self.B, self.Q, self.y[1:], self.H[1:], self.R[1:])
        carry = (self.x0, self.P0)
        _, (xreturns, Preturns, xpreds, Ppreds, lls) = jax.lax.scan(step, carry, inputs)
        return lls, xreturns, Preturns, xpreds, Ppreds

    def _run_jaxscan_likelihood_only(self, *, loglikelihood_burn: int = 0):
        burn = int(loglikelihood_burn)
        n_steps = int(self.F.shape[0])
        if burn < 0:
            burn = max(n_steps + burn, 0)

        def step(carry, inputs):
            x, P, ll_sum, t = carry
            F, B, Q, y, H, R = inputs
            xpred, Ppred = self.predict(x, P, F, B, Q)
            x, P, ll, _ = self.update(xpred, Ppred, y, H, R)
            ll_sum = ll_sum + jnp.where(t >= burn, ll, jnp.asarray(0.0, dtype=ll.dtype))
            return (x, P, ll_sum, t + 1), None

        carry = (
            self.x0,
            self.P0,
            jnp.asarray(0.0, dtype=self.store_dtype),
            jnp.asarray(0, dtype=jnp.int32),
        )
        inputs = (self.F, self.B, self.Q, self.y[1:], self.H[1:], self.R[1:])
        carry, _ = jax.lax.scan(step, carry, inputs)
        return carry[2]

    def make_associative_filtering_elements(self):
        first_elems = self._kf.first_filtering_element(
            self.F[0],
            self.B[0],
            self.H[1],
            self.Q[0],
            self.R[1],
            self.y[1],
            self.x0,
            self.P0,
        )
        idx = jnp.arange(1, len(self.F)).astype(int)
        generic_elems = jax.vmap(
            lambda t: self._kf.generic_filtering_element(
                self.F[t],
                self.B[t],
                self.H[t + 1],
                self.Q[t],
                self.R[t + 1],
                self.y[t + 1],
            )
        )(idx)
        return tuple(
            jnp.concatenate([jnp.expand_dims(first_e, 0), gen_es])
            for first_e, gen_es in zip(first_elems, generic_elems)
        )

    def run_parallelscan(self, device=None):
        if self.numeric_impl != "jax":
            raise RuntimeError("run_parallelscan requires numeric_impl='jax'")

        set_device(self, device)
        initial_elements = self.make_associative_filtering_elements()
        _, bs, Cs, _, _ = jax.lax.associative_scan(
            self._kf.filtering_assoc_operator,
            initial_elements,
        )
        return bs, Cs


def set_device(model, device):
    model.F = jax.device_put(model.F, device=device)
    model.B = jax.device_put(model.B, device=device)
    model.Q = jax.device_put(model.Q, device=device)
    model.x0 = jax.device_put(model.x0, device=device)
    model.P0 = jax.device_put(model.P0, device=device)
    model.y = jax.device_put(model.y, device=device)
    model.H = jax.device_put(model.H, device=device)
    model.R = jax.device_put(model.R, device=device)
