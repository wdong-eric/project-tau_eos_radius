import numpy as np
import jax
import jax.numpy as jnp
from typing import Literal
from dataclasses import dataclass
from timkf import NP_LONGDOUBLE_TYPE
from .numerics._kalman_numpy import NumpyKalmanFilterBasics
from .numerics._kalman_jax import JaxKalmanFilterBasics


@dataclass
class KFResult:
    loglike: np.array
    x_filt: np.ndarray
    P_filt: np.ndarray
    x_pred: np.ndarray
    P_pred: np.ndarray
    residual: np.ndarray
    S_hphr: np.ndarray
    K_gain: np.ndarray


class KalmanFilterStandard:
    AVAILABLE_NUMERIC_IMPLS = ["numpy", "jax"]

    def __init__(
        self,
        y_meas: np.ndarray[Literal["N"], Literal["nyi"]],
        n_states: int,
        F_transit: np.ndarray[Literal["N-1"], Literal["nx"], Literal["nx"]],
        B_control: np.ndarray[Literal["N-1"], Literal["nx"]],
        Q_proccov: np.ndarray[Literal["N-1"], Literal["nx"], Literal["nx"]],
        R_meascov: np.ndarray[Literal["N"], Literal["nyi"], Literal["nyi"]],
        H_measure: np.ndarray[Literal["N"], Literal["nyi"], Literal["nx"]],
        x0: np.ndarray[Literal["nx"]],
        P0: np.ndarray[Literal["nx"], Literal["nx"]],
        *,
        numeric_impl: Literal["numpy", "jax"] = "numpy",
    ):
        """
        Args:
            y_meas: measurement data. Should be of shape (N, ny), where N=n_obs is the number of observing epochs, ny=dim(Y_i) is the dimension per measurement (e.g. number of frequency bands for EM data of crust phase and/or continuous wave data).
            n_states: dimension of the state space (e.g. phi_c, phi_s, omega_c, omega_s, DM, etc.)
            F_transit: state transition matrix. Should be of shape (n_obs-1, nx, nx), where nx=n_states. F_transit[i] is the state transition matrix from time t_i to t_{i+1}.
            B_control: additional matrix that not coupled to the state. Should be of shape (n_obs-1, nx). B_control[i] is the control matrix from time t_i to t_{i+1}.
            Q_proccov: process covariance matrix. Should be of shape (n_obs-1, nx, nx). Q_proccov[i] is the process covariance matrix for the transition from time t_i to t_{i+1}.
            R_meascov: measurement covariance matrix. Should be of shape (n_obs, ny, ny). R_meascov[i] is the measurement covariance matrix for the measurement at time t_i.
            H_measure: measurement matrix. Should be of shape (n_obs, ny, nx). H_measure[i] is the measurement matrix for the measurement at time t_i.
            numeric_impl: Numeric implementation ('numpy', or 'jax').
        """
        if self.numeric_impl not in self.AVAILABLE_NUMERIC_IMPLS:
            raise ValueError(
                f"Invalid numeric implementation: {numeric_impl}. Available options are: {self.AVAILABLE_NUMERIC_IMPLS}"
            )
        self.numeric_impl = numeric_impl

        # assume the dimension of the data follows (n_obs, meas_dim)
        self.data = y_meas[1:, :]  # the first data point was used as initial state
        self.n_states = n_states
        self.n_obs = y_meas.shape[0]
        self.max_meas_states = y_meas.shape[1]

        # save Identity matrix
        self.op_dtype = NP_LONGDOUBLE_TYPE  # operation dtype for numpy
        if self.numeric_impl == "numpy":
            self._kf = NumpyKalmanFilterBasics(self.max_meas_states, self.n_states)
        elif self.numeric_impl == "jax":
            self.op_dtype = jnp.float64  # operation dtype for numpy
            self._kf = JaxKalmanFilterBasics(self.max_meas_states, self.n_states)

        self.store_dtype = self._kf.store_dtype
        self.predict = self._kf.predict
        self.update = self._kf.update
        self.F = F_transit
        self.B = B_control
        self.Q = Q_proccov
        self.R = R_meascov
        self.H = H_measure
        self.x0 = x0
        self.P0 = P0

        self._ensure_valid_dtype()

    def _ensure_valid_dtype(self):
        if self.numeric_impl == "numpy":
            cast_array = np.array
        elif self.numeric_impl == "jax":
            cast_array = jnp.array

        self.F = cast_array(self.F, self.op_dtype).reshape(
            (self.n_obs - 1, self.n_states, self.n_states)
        )
        self.B = cast_array(self.B, self.op_dtype).reshape(
            (self.n_obs - 1, self.n_states)
        )
        self.Q = cast_array(self.Q, self.op_dtype).reshape(
            (self.n_obs - 1, self.n_states, self.n_states)
        )
        self.R = cast_array(self.R, self.op_dtype)
        self.H = cast_array(self.H, self.op_dtype)
        self.x0 = cast_array(self.x0, self.op_dtype)
        self.P0 = cast_array(self.P0, self.op_dtype).reshape(
            (self.n_states, self.n_states)
        )
        self.data = cast_array(self.data, self.op_dtype)

    def get_likelihood(self, loglikelihood_burn=0) -> np.float64:
        """
        Run the Kalman filter and return the log likelihood. Basically a wrapper
        around the run method with return_states=False.
        """
        self._ensure_valid_dtype()
        results = self.run()
        self.ll_sum = np.sum(results.loglike[loglikelihood_burn:])
        return self.op_dtype(self.ll_sum)

    def get_states(self) -> KFResult:
        """
        Run the Kalman filter and return the states. Basically a wrapper
        around the run method with return_states=True.
        """
        self._ensure_valid_dtype()
        return self.run()

    def run(self):
        """
        Run the Kalman filter.
        ==========================
        Parameters
        ----------
        - loglikelihood_burn: number of timesteps to burn for the log likelihood
        - return_states: whether to return the states or not
        Returns
        -------
        - log likelihood or log likelihood and states
        """
        # Initialize the state and covariance
        x = self.x0.copy()
        P = self.P0.copy()
        _n = self.n_states
        _N = (
            self.n_obs - 1
        )  # the first data is used as initial state, only have n_obs-1 transitions

        # Initialize arrays to store results
        lls = np.zeros(self.n_obs, dtype=self.store_dtype)
        x_f = np.zeros((_N, _n), dtype=self.store_dtype)
        x_p = np.zeros((_N, _n), dtype=self.store_dtype)
        P_f = np.zeros((_N, _n, _n), self.store_dtype)
        P_p = np.zeros((_N, _n, _n), self.store_dtype)
        residuals = np.zeros((self.n_obs, self.max_meas_states), self.store_dtype)
        Ss = np.zeros(
            (_N, self.max_meas_states, self.max_meas_states),
            self.store_dtype,
        )
        Ks = np.zeros((_N, _n, self.max_meas_states), self.store_dtype)

        for timestep in range(0, _N):
            xp, Pp = self.predict(
                x, P, self.F[timestep], self.B[timestep], self.Q[timestep]
            )
            x, P, ll, (res, S, K) = self.update(
                xp, Pp, self.data[timestep], self.H[timestep + 1], self.R[timestep + 1]
            )

            lls[timestep] = ll
            x_f[timestep] = np.asarray(x).reshape(_n)
            P_f[timestep] = np.asarray(P).reshape((_n, _n))
            x_p[timestep] = np.asarray(xp).reshape(_n)
            P_p[timestep] = np.asarray(Pp).reshape((_n, _n))
            residuals[timestep] = np.asarray(res)
            Ss[timestep] = np.asarray(S)
            Ks[timestep] = np.asarray(K)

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
        def step(carry, inputs):
            x, P = carry
            F, B, Q, y, H, R = inputs
            # Prediction
            xpred, Ppred = self.predict(x, P, F, B, Q)
            # Update
            x, P, ll, (res, S, K) = self.update(xpred, Ppred, y, H, R)
            return (x, P), (x, P, xpred, Ppred, ll)

        # Stack inputs for lax.scan
        inputs = (
            self.F,
            self.B,
            self.Q,
            self.data,
            self.H[1:],
            self.R[1:],
        )
        carry = (self.x0.copy(), self.P0.copy())
        _, (xreturns, Preturns, xpreds, Ppreds, lls) = jax.lax.scan(step, carry, inputs)

        return lls, xreturns, Preturns, xpreds, Ppreds

    def make_associative_filtering_elements(self):
        # the first data point is set to be the initial guess
        # the first filtering element then should take the 2nd data point (hence the 2nd R matrix)
        first_elems = self._kf.first_filtering_element(
            self.F[0],
            self.B[0],
            self.H[1],
            self.Q[0],
            self.R[1],
            self.data[1],
            self.x0,
            self.P0,
        )
        # map the rest of len(model.F) - 1 elements
        generic_elems = jax.vmap(
            lambda t: self._kf.generic_filtering_element(
                self.F[t],
                self.B[t],
                self.H[t + 1],
                self.Q[t],
                self.R[t + 1],
                self.data[t + 1],
            )
        )(jnp.arange(1, len(self.F)).astype(int))
        return tuple(
            jnp.concatenate([jnp.expand_dims(first_e, 0), gen_es])
            for first_e, gen_es in zip(first_elems, generic_elems)
        )

    def run_parallelscan(self, device=None):
        self.H = jnp.array(self.H, self.op_dtype).reshape(
            (self.max_meas_states, self.n_states)
        )
        self.R = jnp.array(self.R, self.op_dtype)
        self.data = jnp.array(self.data, self.op_dtype).reshape(
            (len(self.data), self.max_meas_states)
        )
        set_device(self, device)

        initial_elements = self.make_associative_filtering_elements()
        As, bs, Cs, Js, etas = jax.lax.associative_scan(
            self._kf.filtering_assoc_operator, initial_elements
        )
        return bs, Cs


def set_device(model, device):
    model.F = jax.device_put(model.F, device=device)
    model.B = jax.device_put(model.B, device=device)
    model.H = jax.device_put(model.H, device=device)
    model.Q = jax.device_put(model.Q, device=device)
    model.R = jax.device_put(model.R, device=device)
    model.data = jax.device_put(model.data, device=device)
    model.x0 = jax.device_put(model.x0, device=device)
    model.P0 = jax.device_put(model.P0, device=device)
