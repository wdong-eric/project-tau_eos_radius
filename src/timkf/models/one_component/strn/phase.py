from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from timkf.constants import DEFAULT_SYSTEM_TAG
from timkf.kalman.kalman import KalmanFilterStandard, PreparedKFInputs
from timkf.observations import (
    materialize_R_padded,
    prepare_phase_observation_padded_cache,
)

from .numerics import strn1c_jax


N_STATES = 2
_NUMERIC_BACKENDS = {
    "jax": (strn1c_jax, jnp.float64, jnp.asarray),
}


class STRN1CPhaseModel:
    """One-component white stochastic-torque phase model.

    States are residuals relative to the reference timing trend:

    * ``delta_phi_c = phi_c - phi_ref`` is the observed/crust phase residual in
      radians after subtracting the chosen reference timing trend.
    * ``delta_omega_c = Omega_c - Omega_ref`` is the residual spin angular
      frequency of the same component.

    The continuous-time model is

        d(delta_phi_c) = delta_omega_c dt
        d(delta_omega_c) = delta_omgc_dot dt + sqrt(Qc) dW

    where ``delta_omgc_dot`` is the residual deterministic spin-down relative to
    the reference trend. If ``system_tag_by_epoch`` is omitted, all phase rows use
    the explicit ``GLOBAL`` noise family.
    """

    def __init__(
        self,
        times,
        data,
        *,
        meas_cov_diag,
        system_tag_by_epoch=None,
        numeric_impl: str = "jax",
    ):
        self._configure_numeric_backend(numeric_impl)

        self.times = self.asarray(times, dtype=self.op_dtype).reshape(-1)
        if self.times.ndim != 1 or self.times.size < 2:
            raise ValueError("times must be a 1D array with at least two epochs")
        self.dts = self.asarray(np.diff(np.asarray(self.times, dtype=np.float64)))
        self.T_obs = self.op_dtype(self.times[-1] - self.times[0])
        self.n_obs = int(self.times.size)
        self.n_states = N_STATES

        if system_tag_by_epoch is None:
            system_tag_by_epoch = self._default_system_tags(data)

        self._obs_padded_cache = prepare_phase_observation_padded_cache(
            data,
            meas_cov_diag,
            system_tag=system_tag_by_epoch,
            backend=self.numeric_impl,
            n_states=self.n_states,
            phase_state_index=0,
        )
        if self._obs_padded_cache.y_padded.shape[0] != self.n_obs:
            raise ValueError("Observation template must match the number of time steps")

    def _configure_numeric_backend(self, numeric_impl: str) -> None:
        self.numeric_impl = numeric_impl
        try:
            impl_module, op_dtype, asarray = _NUMERIC_BACKENDS[self.numeric_impl]
        except KeyError as exc:
            raise ValueError(
                "OneComponentStochasticTorquePhaseModel supports numeric_impl='jax'"
            ) from exc
        self.impl = impl_module
        self.op_dtype = op_dtype
        self.asarray = asarray

    def _default_system_tags(self, data):
        if isinstance(data, (list, tuple)):
            return [
                np.full(
                    np.asarray(epoch).reshape(-1).shape,
                    DEFAULT_SYSTEM_TAG,
                    dtype=object,
                )
                for epoch in data
            ]
        arr = np.asarray(data)
        if arr.ndim == 1:
            return np.full(arr.shape, DEFAULT_SYSTEM_TAG, dtype=object)
        if arr.ndim == 2:
            return np.full(arr.shape, DEFAULT_SYSTEM_TAG, dtype=object)
        raise ValueError(
            f"Expected 1D/2D array or list-of-arrays, got shape {arr.shape}"
        )

    def build_efac_equad_jitter_vectors(self, params: dict):
        efac_vec = jnp.ones_like(self._obs_padded_cache.var_padded, dtype=jnp.float64)
        equad_vec = jnp.zeros_like(self._obs_padded_cache.var_padded, dtype=jnp.float64)
        jitter_vec = jnp.zeros_like(
            self._obs_padded_cache.var_padded, dtype=jnp.float64
        )

        phase_mask = self._obs_padded_cache.mask_padded.astype(bool)
        for sys_idx, system_tag in enumerate(self._obs_padded_cache.system_tags_unique):
            epoch_sys_mask = self._obs_padded_cache.system_index_padded == sys_idx
            mask = epoch_sys_mask & phase_mask
            efac_vec = jnp.where(
                mask,
                jnp.asarray(params[f"EFAC_{system_tag}"], dtype=jnp.float64),
                efac_vec,
            )
            equad_vec = jnp.where(
                mask,
                jnp.asarray(params[f"EQUAD_{system_tag}"], dtype=jnp.float64),
                equad_vec,
            )
            jitter_vec = jnp.where(
                mask,
                jnp.asarray(params[f"jitter_{system_tag}"], dtype=jnp.float64),
                jitter_vec,
            )
        return efac_vec, equad_vec, jitter_vec

    def _make_KFmats_FQB(self, params: dict):
        return self.impl.make_KFmats_FQB_1C_STRN(
            dts=self.dts,
            delta_omgc_dot=params["delta_omgc_dot"],
            Qc=params["Qc"],
        )

    def _initial_state_guess(self, params: dict, r00):
        return self.impl.make_initial_state_1C_STRN(
            params["delta_phic_0"],
            params["delta_omgc_0"],
            r00,
            self.T_obs / self.n_obs,
        )

    def _make_dynamic_kf_terms(self, params: dict):
        F, Q, B = self._make_KFmats_FQB(params)

        efac, equad, jitter = self.build_efac_equad_jitter_vectors(params)
        R_padded = materialize_R_padded(
            self._obs_padded_cache, efac=efac, equad=equad, jitter=jitter
        )

        m0 = int(self._obs_padded_cache.obs_dim_by_epoch[0])
        r00 = self.asarray(R_padded[0, :m0, :m0], dtype=self.op_dtype)
        x0, P0 = self._initial_state_guess(params, r00)
        return F, Q, B, R_padded, x0, P0

    def prepare(self, params: dict) -> PreparedKFInputs:
        """Prepare immutable padded Kalman inputs for one parameter point."""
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
