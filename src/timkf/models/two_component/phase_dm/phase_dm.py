from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from timkf.constants import K_DM
from ....kalman.kalman import PreparedKFInputs
from ....observations import (
    materialize_R_dense,
    prepare_phase_dm_observation_dense_cache,
    as_epoch_vectors,
)
from .numerics.jax_impl import JaxTwoComponentPhaseWithDM
from .numerics.numpy_impl import NumpyTwoComponentPhaseWithDM


class TwoComponentPhaseModelWithDM:
    """Two-component timing model with dense multiband DM observations.
    States: [δphi_c, δphi_s, δOmega_c, δOmega_s, δDM]^T, i.e. residualised phase and DM components.
    omega_ref must be provided for DM measurement mapping
    """

    N_STATES = 5

    def __init__(
        self,
        times,
        data,
        measurement_cov_diag,
        *,
        nu_ep_MHz,
        omega_ref,
        numeric_impl="jax",
    ):
        self.numeric_impl = numeric_impl
        if self.numeric_impl == "numpy":
            self.impl = NumpyTwoComponentPhaseWithDM()
            self.op_dtype = np.float64
            self.asarray = np.asarray
        elif self.numeric_impl == "jax":
            self.impl = JaxTwoComponentPhaseWithDM()
            self.op_dtype = jnp.float64
            self.asarray = jnp.asarray
        else:
            raise ValueError(
                "TwoComponentPhaseModelWithDM supports numeric_impl in {'numpy', 'jax'}"
            )

        self.times = self.asarray(times, dtype=self.op_dtype).reshape(-1)
        if self.times.ndim != 1 or self.times.size < 2:
            raise ValueError("times must be a 1D array with at least two epochs")
        self.dts = self.asarray(np.diff(self.times))
        self.T_obs = self.op_dtype(self.times[-1] - self.times[0])
        self.n_obs = int(self.times.size)
        self.n_states = self.N_STATES
        self.omega_ref = self.op_dtype(omega_ref)

        data_ready = as_epoch_vectors(data)
        noise_ready = as_epoch_vectors(measurement_cov_diag)
        nu_ready = as_epoch_vectors(nu_ep_MHz)
        if len(data_ready) != self.n_obs:
            raise ValueError("data must contain one epoch vector per entry in times")

        self._beta0 = np.float64(omega_ref) * np.float64(K_DM) / (nu_ready[0] ** 2)
        self._obs_dense_cache = prepare_phase_dm_observation_dense_cache(
            data_ready,
            noise_ready,
            nu_ready,
            omega_ref=self.omega_ref,
            n_states=self.n_states,
            backend=self.numeric_impl,
        )
        if self._obs_dense_cache.y_dense.shape[0] != self.n_obs:
            raise ValueError("Observation template must match the number of epochs")

        self._last_dyn_key = None
        self._last_noise_key = None
        self._last_init_key = None
        self._cached_F = None
        self._cached_Q = None
        self._cached_B = None
        self._cached_R_dense = None
        self._cached_x0 = None
        self._cached_P0 = None
        self._cache_counters = {
            "dynamics_rebuild": 0,
            "noise_rebuild": 0,
            "init_rebuild": 0,
        }

    def get_cache_counters(self) -> dict[str, int]:
        return dict(self._cache_counters)

    def prepare(self, params: dict) -> PreparedKFInputs:
        tau = params["tau"]
        lag = params["lag"]
        d_omgc_dot = params["delta_omgc_dot"]
        ratio = params["ratio"]
        Qc = params["Qc"]
        Qs = params["Qs"]
        Qdm = params["Qdm"]
        tau_dm = params.get("tau_dm", None)

        F_2c, Q_2c, B_2c = self.impl.initialise_KFmatricesFQB(
            tau, lag, d_omgc_dot, ratio, self.dts, Qc, Qs
        )
        f_dm = self.impl._construct_dm_transit_F(self.dts, tau_dm=tau_dm)
        q_dm = self.impl._construct_dm_proccov_Q(self.dts, Qdm, tau_dm=tau_dm)
        b_dm = self.impl._construct_dm_torques_B(self.dts, tau_dm=tau_dm)
        F, Q, B = self._augment_2c_dynamics_with_dm(F_2c, Q_2c, B_2c, f_dm, q_dm, b_dm)

        # Epoch-local multiband observation model (ragged-safe)
        R_dense = materialize_R_dense(
            self._obs_dense_cache,
            efac=params["EFAC"],
            equad=params["EQUAD"],
            jitter=params["jitter"],
        )

        m0 = int(self._obs_dense_cache.obs_dim_by_epoch[0])
        r00 = self.asarray(R_dense[0, :m0, :m0], dtype=self.op_dtype)

        x0, P0 = self.impl.initial_state_guess(
            params["delta_phic_0"],
            params["delta_phis_0"],
            params["delta_omgc_0"],
            params.get("delta_omgs_0", params["delta_omgc_0"] - lag),
            params["delta_dm_0"],
            r00,
            self.T_obs / self.n_obs,
            self._beta0,
        )

        return PreparedKFInputs(
            numeric_impl=self.numeric_impl,
            y=self._obs_dense_cache.y_dense,
            H=self._obs_dense_cache.H_dense,
            R=R_dense,
            F=F,
            B=B,
            Q=Q,
            x0=x0,
            P0=P0,
            mask=self._obs_dense_cache.mask_dense,
            obs_dim_by_epoch=self._obs_dense_cache.obs_dim_by_epoch,
        )

    def _augment_2c_dynamics_with_dm(self, F_2c, Q_2c, B_2c, f_dm, q_dm, b_dm):
        n_steps = len(self.dts)
        if self.numeric_impl == "jax":
            dtype = jnp.float64
            F = jnp.zeros((n_steps, self.n_states, self.n_states), dtype=dtype)
            F = F.at[:, :4, :4].set(jnp.asarray(F_2c, dtype=dtype))
            F = F.at[:, 4, 4].set(jnp.asarray(f_dm, dtype=dtype))

            Q = jnp.zeros((n_steps, self.n_states, self.n_states), dtype=dtype)
            Q = Q.at[:, :4, :4].set(jnp.asarray(Q_2c, dtype=dtype))
            Q = Q.at[:, 4, 4].set(jnp.asarray(q_dm, dtype=dtype))

            B = jnp.zeros((n_steps, self.n_states), dtype=dtype)
            B = B.at[:, :4].set(jnp.asarray(B_2c, dtype=dtype))
            B = B.at[:, 4].set(jnp.asarray(b_dm, dtype=dtype))
            return F, Q, B

        dtype = np.float64
        F = np.zeros((n_steps, self.n_states, self.n_states), dtype=dtype)
        F[:, :4, :4] = self.asarray(F_2c, dtype=dtype)
        F[:, 4, 4] = self.asarray(f_dm, dtype=dtype)

        Q = np.zeros((n_steps, self.n_states, self.n_states), dtype=dtype)
        Q[:, :4, :4] = self.asarray(Q_2c, dtype=dtype)
        Q[:, 4, 4] = self.asarray(q_dm, dtype=dtype)

        B = np.zeros((n_steps, self.n_states), dtype=dtype)
        B[:, :4] = self.asarray(B_2c, dtype=dtype)
        B[:, 4] = self.asarray(b_dm, dtype=dtype)
        return F, Q, B
