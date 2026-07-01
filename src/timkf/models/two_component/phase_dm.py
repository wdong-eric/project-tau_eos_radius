from __future__ import annotations
from typing import Literal

import jax.numpy as jnp
import numpy as np

from timkf.constants import OBS_KIND_DM_ID, OBS_KIND_PHASE_ID
from ...kalman.kalman import KalmanFilterStandard, PreparedKFInputs
from ...observations import (
    materialize_R_padded,
    as_epoch_vectors,
    beta_dm_from_nu,
    prepare_phase_dm_observation_padded_cache_nb,
    prepare_phase_dm_observation_padded_cache_wb,
)

from .numerics import numpy_impl
from .numerics import jax_impl


N_STATES = 5
_NUMERIC_BACKENDS = {
    "numpy": (numpy_impl, np.float64, np.asarray),
    "jax": (jax_impl, jnp.float64, jnp.asarray),
}


class TwoComponentPhaseModelWithDM:
    """Two-component timing model with padded multiband DM observations.
    States: [δphi_c, δphi_s, δOmega_c, δOmega_s, δDM]^T, i.e. residualised phase and DM components.
    omega_ref must be provided for DM measurement mapping
    """

    def __init__(
        self,
        times,
        data,
        meas_cov_diag,
        *,
        nu_ep_MHz,
        omega_ref: float,
        data_mode: Literal["nb", "wb"],
        dm_process: Literal["rw", "ou"],
        system_tag_by_epoch=None,
        numeric_impl="jax",
        tie_initial_spin_offsets: bool = True,
    ):
        self._configure_numeric_backend(numeric_impl)
        if dm_process not in {"rw", "ou"}:
            raise ValueError("dm_process must be one of {'rw', 'ou'}")
        self.dm_process = dm_process
        self.tie_initial_spin_offsets = bool(tie_initial_spin_offsets)

        self.times = self.asarray(times, dtype=self.op_dtype).reshape(-1)
        if self.times.ndim != 1 or self.times.size < 2:
            raise ValueError("times must be a 1D array with at least two epochs")
        self.dts = self.asarray(np.diff(self.times))
        self.T_obs = self.op_dtype(self.times[-1] - self.times[0])
        self.n_obs = int(self.times.size)
        self.n_states = N_STATES
        self.omega_ref = self.op_dtype(omega_ref)
        self.data_mode = data_mode

        nu_ready = as_epoch_vectors(nu_ep_MHz)
        cache_kwargs = {
            "omega_ref": self.omega_ref,
            "n_states": self.n_states,
            "backend": self.numeric_impl,
        }
        if data_mode == "nb":
            # Normalize ragged epoch inputs once so the padded builder can assume
            # list-of-vectors semantics regardless of how the caller packaged them.
            data_ready = as_epoch_vectors(data)
            noise_ready = as_epoch_vectors(meas_cov_diag)
            if len(data_ready) != self.n_obs:
                raise ValueError(
                    "data must contain one epoch vector per entry in times"
                )
            obs_padded_cache = prepare_phase_dm_observation_padded_cache_nb(
                data_ready,
                noise_ready,
                nu_ready,
                system_tag_by_epoch,
                **cache_kwargs,
            )
        else:
            obs_padded_cache = prepare_phase_dm_observation_padded_cache_wb(
                data[:, 0],  # phase residuals only
                meas_cov_diag[:, 0],  # phase variances only
                data[:, 1],  # DM residuals only
                meas_cov_diag[:, 1],  # DM variances only
                nu_ready,
                system_tag_by_epoch,
                **cache_kwargs,
            )
        if obs_padded_cache.y_padded.shape[0] != self.n_obs:
            raise ValueError("Observation template must match the number of time steps")
        # The initial-state heuristic only needs a representative DM response from
        # the first observed block, so use the first realized beta coefficient.
        self._beta0 = beta_dm_from_nu(nu_ready[0], omega_ref=self.omega_ref)
        self._obs_padded_cache = obs_padded_cache

    def _configure_numeric_backend(self, numeric_impl: str) -> None:
        self.numeric_impl = numeric_impl
        try:
            impl_module, op_dtype, asarray = _NUMERIC_BACKENDS[self.numeric_impl]
        except KeyError as exc:
            raise ValueError(
                "TwoComponentPhaseModelWithDM supports numeric_impl in {'numpy', 'jax'}"
            ) from exc
        self.impl = impl_module
        self.op_dtype = op_dtype
        self.asarray = asarray

    def _resolve_tau_dm(self, params: dict):
        tau_dm = params.get("tau_dm")
        if self.dm_process == "ou":
            if tau_dm is None:
                raise ValueError("dm_process='ou' requires parameter 'tau_dm'.")
            return tau_dm
        if tau_dm is not None:
            raise ValueError("dm_process='rw' forbids parameter 'tau_dm'.")
        return None

    def _resolve_initial_spin_offsets(self, params: dict, lag):
        if self.tie_initial_spin_offsets:
            if "delta_omgs_0" in params:
                raise ValueError(
                    "tie_initial_spin_offsets=True forbids explicit 'delta_omgs_0'."
                )
            return params["delta_omgc_0"] - lag
        if "delta_omgs_0" not in params:
            raise ValueError(
                "tie_initial_spin_offsets=False requires parameter 'delta_omgs_0'."
            )
        return params["delta_omgs_0"]

    def build_efac_equad_jitter_vectors(self, params: dict):
        xp = jnp if self.numeric_impl == "jax" else np
        is_wideband = self.data_mode == "wb"
        efac_vec = xp.ones_like(self._obs_padded_cache.var_padded, dtype=xp.float64)
        equad_vec = xp.zeros_like(self._obs_padded_cache.var_padded, dtype=xp.float64)
        if is_wideband:
            jitter_vec = None
        else:
            jitter_vec = xp.zeros_like(
                self._obs_padded_cache.var_padded, dtype=xp.float64
            )
        # The padded cache duplicates each TOA into [phase, DM] rows for wideband mode
        phase_mask = self._obs_padded_cache.obs_kind_padded == OBS_KIND_PHASE_ID
        dm_mask = self._obs_padded_cache.obs_kind_padded == OBS_KIND_DM_ID
        # indicator of if any position is repeated
        # _repeat_indicator = xp.zeros_like(
        #     self._obs_padded_cache.var_padded, dtype=bool
        # )
        for sys_idx, system_tag in enumerate(self._obs_padded_cache.system_tags_unique):
            epoch_sys_mask = self._obs_padded_cache.system_index_padded == sys_idx
            epoch_sys_and_phase_mask = epoch_sys_mask & phase_mask
            epoch_sys_and_dm_mask = epoch_sys_mask & dm_mask
            # _repeat_indicator += epoch_sys_and_phase_mask
            # _repeat_indicator += epoch_sys_and_dm_mask
            # efac=1 means no correction, None is a safer default for non-realized epochs
            efac_vec = xp.where(
                epoch_sys_and_phase_mask,
                xp.asarray(
                    params[f"EFAC_{system_tag}"],
                    dtype=xp.float64,
                ),
                efac_vec,
            )
            # equad=0 means no correction, None is a safer default for non-realized epochs
            equad_vec = xp.where(
                epoch_sys_and_phase_mask,
                xp.asarray(
                    params[f"EQUAD_{system_tag}"],
                    dtype=xp.float64,
                ),
                equad_vec,
            )
            if is_wideband:
                efac_vec = xp.where(
                    epoch_sys_and_dm_mask,
                    xp.asarray(
                        params[f"DMEFAC_{system_tag}"],
                        dtype=xp.float64,
                    ),
                    efac_vec,
                )
                equad_vec = xp.where(
                    epoch_sys_and_dm_mask,
                    xp.asarray(
                        params[f"DMEQUAD_{system_tag}"],
                        dtype=xp.float64,
                    ),
                    equad_vec,
                )
            if not is_wideband:
                jitter_vec = xp.where(
                    epoch_sys_and_phase_mask,
                    xp.asarray(params[f"jitter_{system_tag}"], dtype=xp.float64),
                    jitter_vec,
                )
            # assert not xp.any(_repeat_indicator > 1), (
            #     "Each row should only be assigned once"
            # )
        return efac_vec, equad_vec, jitter_vec

    def _augment_2c_dynamics_with_dm(self, F_2c, Q_2c, B_2c, f_dm, q_dm, b_dm):
        n_steps = len(self.dts)
        if self.numeric_impl == "jax":
            dtype = jnp.float64
            F = jnp.block(
                [
                    [F_2c, jnp.zeros((n_steps, 4, 1), dtype=dtype)],
                    [jnp.zeros((n_steps, 1, 4), dtype=dtype), f_dm[:, None, None]],
                ]
            )

            Q = jnp.block(
                [
                    [Q_2c, jnp.zeros((n_steps, 4, 1), dtype=dtype)],
                    [jnp.zeros((n_steps, 1, 4), dtype=dtype), q_dm[:, None, None]],
                ]
            )

            B = jnp.zeros((n_steps, self.n_states), dtype=dtype)
            B = B.at[:, :4].set(jnp.asarray(B_2c, dtype=dtype))
            B = B.at[:, 4].set(jnp.asarray(b_dm, dtype=dtype))
            return F, Q, B

        dtype = np.float64
        F = np.zeros((n_steps, self.n_states, self.n_states), dtype=dtype)
        F[:, :4, :4] = np.asarray(F_2c, dtype=dtype)
        F[:, 4, 4] = np.asarray(f_dm, dtype=dtype)

        Q = np.zeros((n_steps, self.n_states, self.n_states), dtype=dtype)
        Q[:, :4, :4] = np.asarray(Q_2c, dtype=dtype)
        Q[:, 4, 4] = np.asarray(q_dm, dtype=dtype)

        B = np.zeros((n_steps, self.n_states), dtype=dtype)
        B[:, :4] = np.asarray(B_2c, dtype=dtype)
        B[:, 4] = np.asarray(b_dm, dtype=dtype)
        return F, Q, B

    def _make_KFmats_FQB_2c(self, params: dict):
        F_2c, Q_2c, B_2c = self.impl.make_KFmats_FQB_2C_xi(
            dts=self.dts,
            tau=params["tau"],
            lag=params["lag"],
            d_omgc_dot=params["delta_omgc_dot"],
            ratio=params["ratio"],
            Q_xitot=params["Q_xitot"],
            p_xic=params["p_xic"],
        )
        return F_2c, Q_2c, B_2c

    def _make_KFmats_FQB_dm(self, params: dict):
        tau_dm = self._resolve_tau_dm(params)
        f_dm = self.impl._construct_dm_transit_F(self.dts, tau_dm=tau_dm)
        q_dm = self.impl._construct_dm_proccov_Q(self.dts, params["Qdm"], tau_dm=tau_dm)
        b_dm = self.impl._construct_dm_torques_B(self.dts, tau_dm=tau_dm)
        return f_dm, q_dm, b_dm

    def _initial_state_guess(self, params: dict, r00):
        delta_omgs_0 = self._resolve_initial_spin_offsets(params, params["lag"])
        return self.impl.make_initial_state_2C_with_dm(
            params["delta_phic_0"],
            params["delta_phis_0"],
            params["delta_omgc_0"],
            delta_omgs_0,
            params["delta_dm_0"],
            r00,
            self.T_obs / self.n_obs,
            beta_MHz=self._beta0,
        )

    def _make_dynamic_kf_terms(self, params: dict):
        F_2c, Q_2c, B_2c = self._make_KFmats_FQB_2c(params)
        f_dm, q_dm, b_dm = self._make_KFmats_FQB_dm(params)
        F, Q, B = self._augment_2c_dynamics_with_dm(F_2c, Q_2c, B_2c, f_dm, q_dm, b_dm)

        # Wideband blocks share the same latent state but use different noise
        # families on the phase row and DM row.
        _efac, _equad, _jitter = self.build_efac_equad_jitter_vectors(params)
        R_padded = materialize_R_padded(
            self._obs_padded_cache, efac=_efac, equad=_equad, jitter=_jitter
        )

        # Seed the initial covariance from the first realized observation block so
        # the filter starts on the same scale as the measurement model.
        m0 = int(self._obs_padded_cache.obs_dim_by_epoch[0])
        r00 = self.asarray(R_padded[0, :m0, :m0], dtype=self.op_dtype)

        x0, P0 = self._initial_state_guess(params, r00)
        return F, Q, B, R_padded, x0, P0

    def prepare(self, params: dict) -> PreparedKFInputs:
        F, Q, B, R_padded, x0, P0 = self._make_dynamic_kf_terms(params)

        return PreparedKFInputs(
            numeric_impl=self.numeric_impl,
            y=self._obs_padded_cache.y_padded,
            H=self._obs_padded_cache.H_padded,
            R=R_padded,
            F=F,
            B=B,
            Q=Q,
            x0=x0,
            P0=P0,
            mask=self._obs_padded_cache.mask_padded,
            obs_dim_by_epoch=self._obs_padded_cache.obs_dim_by_epoch,
        )

    def loglike(self, params: dict, *, use_pkf: bool = False, loglike_burn: int = 0):
        """Evaluate the Kalman log likelihood through the canonical sampling path."""
        prepared = self.prepare(params)
        return KalmanFilterStandard(prepared).get_likelihood(
            loglike_burn=loglike_burn,
            use_pkf=use_pkf,
        )
