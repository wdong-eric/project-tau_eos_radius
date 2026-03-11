from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np

from timkf import NP_LONGDOUBLE_TYPE
from timkf.observations import EpochObservation, ObservationSeries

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


class KalmanFilterStandard:
    """Standard linear Kalman filter with model-driven and matrix-driven entrypoints.

    Supports both fixed measurement dimension and ragged per-epoch observation
    dimensions via ObservationSeries.
    """

    AVAILABLE_NUMERIC_IMPLS = ["numpy", "jax"]

    def __init__(self, *args, numeric_impl: Literal["numpy", "jax"] = "numpy"):
        """Create a filter from either:
        - a model object exposing ``_prepare_KF_essentials(params)``, or
        - explicit dense matrices ``(y, n_states, F, B, Q, R, H, x0, P0)``.
        """
        self.model = None
        self._configured = False
        self._is_ragged = False

        if len(args) == 1 and self._looks_like_model(args[0]):
            self.model = args[0]
            impl = getattr(self.model, "numeric_impl", numeric_impl)
            if impl not in self.AVAILABLE_NUMERIC_IMPLS:
                impl = numeric_impl
            self.numeric_impl = impl
            self.op_dtype = NP_LONGDOUBLE_TYPE
            self.store_dtype = np.float64
            return

        if len(args) != 9:
            raise TypeError(
                "KalmanFilterStandard expects either a model object or 9 matrix arguments"
            )

        (
            y_meas,
            n_states,
            F_transit,
            B_control,
            Q_proccov,
            R_meascov,
            H_measure,
            x0,
            P0,
        ) = args

        self._setup_from_dense(
            y_meas=y_meas,
            n_states=n_states,
            F_transit=F_transit,
            B_control=B_control,
            Q_proccov=Q_proccov,
            R_meascov=R_meascov,
            H_measure=H_measure,
            x0=x0,
            P0=P0,
            numeric_impl=numeric_impl,
        )

    @classmethod
    def from_model(
        cls,
        model: Any,
        params: dict[str, Any] | None = None,
        *,
        numeric_impl: Literal["numpy", "jax"] | None = None,
    ) -> "KalmanFilterStandard":
        impl = numeric_impl or getattr(model, "numeric_impl", "numpy")
        kf = cls(model, numeric_impl=impl)
        if params is not None:
            kf.configure(params)
        return kf

    def configure(self, params: dict[str, Any]):
        """Materialize model-dependent matrices/observations for a parameter set."""
        if self.model is None:
            raise RuntimeError(
                "configure(params) is only valid for model-driven instances"
            )

        if not hasattr(self.model, "_prepare_KF_essentials"):
            raise AttributeError("Model must implement _prepare_KF_essentials(params)")

        self.model._prepare_KF_essentials(params)

        obs_series = getattr(self.model, "observation_series", None)
        obs_dense = getattr(self.model, "observation_dense", None)
        if obs_dense is not None:
            self._setup(
                n_states=getattr(self.model, "n_states", self.model.F.shape[-1]),
                F_transit=self.model.F,
                B_control=self.model.B,
                Q_proccov=self.model.Q,
                x0=self.model.x0,
                P0=self.model.P0,
                observations=None,
                dense_observations=obs_dense,
                numeric_impl=getattr(self.model, "numeric_impl", self.numeric_impl),
            )
            return

        if obs_series is None:
            obs_series = ObservationSeries.from_dense(
                self.model.data,
                self.model.H,
                self.model.R,
            )

        self._setup(
            n_states=getattr(self.model, "n_states", self.model.F.shape[-1]),
            F_transit=self.model.F,
            B_control=self.model.B,
            Q_proccov=self.model.Q,
            x0=self.model.x0,
            P0=self.model.P0,
            observations=obs_series,
            dense_observations=None,
            numeric_impl=getattr(self.model, "numeric_impl", self.numeric_impl),
        )

    def _setup_from_dense(
        self,
        *,
        y_meas,
        n_states,
        F_transit,
        B_control,
        Q_proccov,
        R_meascov,
        H_measure,
        x0,
        P0,
        numeric_impl,
    ):
        observations = ObservationSeries.from_dense(y_meas, H_measure, R_meascov)
        self._setup(
            n_states=n_states,
            F_transit=F_transit,
            B_control=B_control,
            Q_proccov=Q_proccov,
            x0=x0,
            P0=P0,
            observations=observations,
            dense_observations=None,
            numeric_impl=numeric_impl,
        )

    def _setup(
        self,
        *,
        n_states: int,
        F_transit,
        B_control,
        Q_proccov,
        x0,
        P0,
        observations: ObservationSeries | None,
        dense_observations: dict[str, Any] | None,
        numeric_impl: str,
    ):
        """Finalize numeric backend and freeze tensors for one KF run context."""
        if numeric_impl not in self.AVAILABLE_NUMERIC_IMPLS:
            raise ValueError(
                f"Invalid numeric implementation: {numeric_impl}. "
                f"Available options are: {self.AVAILABLE_NUMERIC_IMPLS}"
            )

        if observations is None and dense_observations is None:
            raise ValueError("Either observations or dense_observations must be provided")

        self.numeric_impl = numeric_impl
        self.n_states = int(n_states)

        self.op_dtype = NP_LONGDOUBLE_TYPE
        self._is_dense_observations = dense_observations is not None
        if self._is_dense_observations:
            y_dense = dense_observations["y"]
            H_dense = dense_observations["H"]
            R_dense = dense_observations["R"]
            if y_dense.ndim != 2:
                raise ValueError(f"dense y must be (n_obs, m), got {y_dense.shape}")
            if H_dense.ndim != 3:
                raise ValueError(f"dense H must be (n_obs, m, n_states), got {H_dense.shape}")
            if R_dense.ndim != 3:
                raise ValueError(f"dense R must be (n_obs, m, m), got {R_dense.shape}")
            self.n_obs = int(y_dense.shape[0])
            if self.n_obs < 2:
                raise ValueError("Need at least 2 epochs (initial + one update)")
            self.observations = None
            self._is_ragged = False
            self.max_meas_states = int(y_dense.shape[1])
        else:
            if len(observations.epochs) < 2:
                raise ValueError("Need at least 2 epochs (initial + one update)")
            self.n_obs = len(observations.epochs)
            self.observations = observations
            self._is_ragged = observations.is_ragged
            self.max_meas_states = observations.max_obs_dim

        self._set_backend()

        self.F = self._cast_array(F_transit).reshape(
            (self.n_obs - 1, self.n_states, self.n_states)
        )
        self.B = self._cast_array(B_control).reshape((self.n_obs - 1, self.n_states))
        self.Q = self._cast_array(Q_proccov).reshape(
            (self.n_obs - 1, self.n_states, self.n_states)
        )
        self.x0 = self._cast_array(x0).reshape((self.n_states,))
        self.P0 = self._cast_array(P0).reshape((self.n_states, self.n_states))

        if self._is_dense_observations:
            self._y_dense = self._cast_array(dense_observations["y"]).reshape(
                (self.n_obs, self.max_meas_states)
            )
            self._H_dense = self._cast_array(dense_observations["H"]).reshape(
                (self.n_obs, self.max_meas_states, self.n_states)
            )
            self._R_dense = self._cast_array(dense_observations["R"]).reshape(
                (self.n_obs, self.max_meas_states, self.max_meas_states)
            )
            self._obs_updates = None
        else:
            self._y_dense = None
            self._H_dense = None
            self._R_dense = None
            # The first epoch is treated as initial condition; filtering updates start at epoch 1.
            self._obs_updates: list[EpochObservation] = []
            for epoch in observations.epochs[1:]:
                self._obs_updates.append(
                    EpochObservation(
                        y=self._cast_array(epoch.y),
                        H=self._cast_array(epoch.H),
                        R=self._cast_array(epoch.R),
                    )
                )

        self._configured = True

    def _set_backend(self):
        if self.numeric_impl == "numpy":
            self._kf = NumpyKalmanFilterBasics(self.n_states)
            self.op_dtype = NP_LONGDOUBLE_TYPE
        else:
            self._kf = JaxKalmanFilterBasics(self.n_states)
            self.op_dtype = jnp.float64

        self.store_dtype = self._kf.store_dtype
        self.predict = self._kf.predict
        self.update = self._kf.update

    @staticmethod
    def _looks_like_model(obj: Any) -> bool:
        return hasattr(obj, "_prepare_KF_essentials") or hasattr(obj, "times")

    def _cast_array(self, x):
        if self.numeric_impl == "numpy":
            return np.asarray(x, dtype=self.op_dtype)
        return jnp.asarray(x, dtype=self.op_dtype)

    def _ensure_ready(self, params: dict[str, Any] | None):
        if params is not None:
            self.configure(params)
        if not self._configured:
            raise RuntimeError(
                "KalmanFilterStandard is not configured. "
                "Use from_model(..., params=...), configure(params), or matrix constructor."
            )

    def get_likelihood(
        self,
        params: dict[str, Any] | None = None,
        loglikelihood_burn: int = 0,
    ):
        self._ensure_ready(params)
        # For JAX-backed fixed-shape observations, use the scan path to avoid Python scalar
        # conversions during autodiff/JIT (e.g. NUTS log-density evaluation).
        if self.numeric_impl == "jax" and (
            (not self._is_ragged) or self._is_dense_observations
        ):
            return self._run_jaxscan_likelihood_only(loglikelihood_burn=loglikelihood_burn)

        results = self.run()
        ll_sum = np.sum(np.asarray(results.loglike)[loglikelihood_burn:])
        return self.op_dtype(ll_sum)

    def get_likelihood_jaxscan(
        self,
        params: dict[str, Any] | None = None,
        loglikelihood_burn: int = 0,
    ):
        """JAX-native likelihood path for fixed observation dimension.

        This path is intended for gradient-based workflows (e.g., NUTS).
        It currently requires:
        - ``numeric_impl == 'jax'``
        - non-ragged observations (constant measurement dimension per epoch)
        """
        self._ensure_ready(params)
        if self.numeric_impl != "jax":
            raise RuntimeError("get_likelihood_jaxscan requires numeric_impl='jax'")
        if self._is_ragged and not self._is_dense_observations:
            raise NotImplementedError(
                "get_likelihood_jaxscan does not support ragged observations yet"
            )
        return self._run_jaxscan_likelihood_only(loglikelihood_burn=loglikelihood_burn)

    def get_states(self, params: dict[str, Any] | None = None) -> KFResult:
        self._ensure_ready(params)
        return self.run()

    def run(self) -> KFResult:
        self._ensure_ready(params=None)

        x = self.x0.copy()
        P = self.P0.copy()
        n_states = self.n_states
        n_steps = self.n_obs - 1

        # Per-update log-likelihoods. Entry t corresponds to epoch t+1.
        lls = np.zeros(n_steps, dtype=self.store_dtype)
        x_f = np.zeros((n_steps, n_states), dtype=self.store_dtype)
        x_p = np.zeros((n_steps, n_states), dtype=self.store_dtype)
        P_f = np.zeros((n_steps, n_states, n_states), dtype=self.store_dtype)
        P_p = np.zeros((n_steps, n_states, n_states), dtype=self.store_dtype)

        residuals: list[np.ndarray] = []
        Ss: list[np.ndarray] = []
        Ks: list[np.ndarray] = []

        if self._is_dense_observations:
            for t in range(n_steps):
                xp, Pp = self.predict(x, P, self.F[t], self.B[t], self.Q[t])
                y_t = self._y_dense[t + 1]
                H_t = self._H_dense[t + 1]
                R_t = self._R_dense[t + 1]
                x, P, ll, (res, S, K) = self.update(xp, Pp, y_t, H_t, R_t)

                lls[t] = np.asarray(ll, dtype=self.store_dtype)
                x_f[t] = np.asarray(x).reshape(n_states)
                P_f[t] = np.asarray(P).reshape((n_states, n_states))
                x_p[t] = np.asarray(xp).reshape(n_states)
                P_p[t] = np.asarray(Pp).reshape((n_states, n_states))

                residuals.append(np.asarray(res))
                Ss.append(np.asarray(S))
                Ks.append(np.asarray(K))
        else:
            for t, obs_t in enumerate(self._obs_updates):
                xp, Pp = self.predict(x, P, self.F[t], self.B[t], self.Q[t])
                x, P, ll, (res, S, K) = self.update(xp, Pp, obs_t.y, obs_t.H, obs_t.R)

                lls[t] = np.asarray(ll, dtype=self.store_dtype)
                x_f[t] = np.asarray(x).reshape(n_states)
                P_f[t] = np.asarray(P).reshape((n_states, n_states))
                x_p[t] = np.asarray(xp).reshape(n_states)
                P_p[t] = np.asarray(Pp).reshape((n_states, n_states))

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
        y_dense, H_dense, R_dense = self._get_fixed_dim_observation_tensors()

        def step(carry, inputs):
            x, P = carry
            F, B, Q, y, H, R = inputs
            xpred, Ppred = self.predict(x, P, F, B, Q)
            x, P, ll, _ = self.update(xpred, Ppred, y, H, R)
            return (x, P), (x, P, xpred, Ppred, ll)

        inputs = (self.F, self.B, self.Q, y_dense[1:], H_dense[1:], R_dense[1:])
        carry = (self.x0.copy(), self.P0.copy())
        _, (xreturns, Preturns, xpreds, Ppreds, lls) = jax.lax.scan(step, carry, inputs)

        return lls, xreturns, Preturns, xpreds, Ppreds

    def _run_jaxscan_likelihood_only(self, *, loglikelihood_burn: int = 0):
        """JAX scan path that accumulates only scalar likelihood (no state histories)."""
        if self.numeric_impl != "jax":
            raise RuntimeError("_run_jaxscan_likelihood_only requires numeric_impl='jax'")

        y_dense, H_dense, R_dense = self._get_fixed_dim_observation_tensors()
        n_steps = int(self.F.shape[0])
        burn = int(loglikelihood_burn)
        if burn < 0:
            burn = max(n_steps + burn, 0)

        def step(carry, inputs):
            x, P, ll_sum, t = carry
            F, B, Q, y, H, R = inputs
            xpred, Ppred = self.predict(x, P, F, B, Q)
            x, P, ll, _ = self.update(xpred, Ppred, y, H, R)
            ll_sum = ll_sum + jnp.where(t >= burn, ll, jnp.asarray(0.0, dtype=ll.dtype))
            return (x, P, ll_sum, t + 1), None

        inputs = (self.F, self.B, self.Q, y_dense[1:], H_dense[1:], R_dense[1:])
        carry = (
            self.x0.copy(),
            self.P0.copy(),
            jnp.asarray(0.0, dtype=self.store_dtype),
            jnp.asarray(0, dtype=jnp.int32),
        )
        carry, _ = jax.lax.scan(step, carry, inputs)
        _, _, ll_sum, _ = carry
        return ll_sum

    def _get_fixed_dim_observation_tensors(self):
        if self._is_dense_observations:
            y_dense = self._cast_array(self._y_dense)
            H_dense = self._cast_array(self._H_dense)
            R_dense = self._cast_array(self._R_dense)
            return y_dense, H_dense, R_dense

        if self._is_ragged:
            raise NotImplementedError(
                "This method requires fixed observation dimension across epochs"
            )

        # Reconstruct dense tensors from per-epoch observations.
        y_dense = jnp.stack([obs.y for obs in self.observations.epochs], axis=0)
        H_dense = jnp.stack([obs.H for obs in self.observations.epochs], axis=0)
        R_dense = jnp.stack([obs.R for obs in self.observations.epochs], axis=0)
        return y_dense, H_dense, R_dense

    def make_associative_filtering_elements(
        self, *, y_dense: jnp.ndarray, H_dense: jnp.ndarray, R_dense: jnp.ndarray
    ):
        # the first data point is set to be the initial guess
        # the first filtering element then should take the 2nd data point (hence the 2nd R matrix)
        first_elems = self._kf.first_filtering_element(
            self.F[0],
            self.B[0],
            H_dense[1],
            self.Q[0],
            R_dense[1],
            y_dense[1],
            self.x0,
            self.P0,
        )
        # map the rest of len(model.F) - 1 elements
        idx = jnp.arange(1, len(self.F)).astype(int)
        generic_elems = jax.vmap(
            lambda t: self._kf.generic_filtering_element(
                self.F[t],
                self.B[t],
                H_dense[t + 1],
                self.Q[t],
                R_dense[t + 1],
                y_dense[t + 1],
            )
        )(idx)
        return tuple(
            jnp.concatenate([jnp.expand_dims(first_e, 0), gen_es])
            for first_e, gen_es in zip(first_elems, generic_elems)
        )

    def run_parallelscan(self, device=None):
        self._ensure_ready(params=None)
        if self.numeric_impl != "jax":
            raise RuntimeError("run_parallelscan requires numeric_impl='jax'")

        y_dense, H_dense, R_dense = self._get_fixed_dim_observation_tensors()
        set_device(self, device)
        y_dense = jax.device_put(y_dense, device=device)
        H_dense = jax.device_put(H_dense, device=device)
        R_dense = jax.device_put(R_dense, device=device)

        initial_elements = self.make_associative_filtering_elements(
            y_dense=y_dense,
            H_dense=H_dense,
            R_dense=R_dense,
        )
        As, bs, Cs, Js, etas = jax.lax.associative_scan(
            self._kf.filtering_assoc_operator, initial_elements
        )
        return bs, Cs


def set_device(model, device):
    model.F = jax.device_put(model.F, device=device)
    model.B = jax.device_put(model.B, device=device)
    model.Q = jax.device_put(model.Q, device=device)
    model.x0 = jax.device_put(model.x0, device=device)
    model.P0 = jax.device_put(model.P0, device=device)
