import numpy as np
import jax.numpy as jnp

from .numerics import numpy_impl
from .numerics import jax_impl
from ...observations import materialize_R_padded


_N_STATES = 4
_NUMERIC_BACKENDS = {
    "numpy": (numpy_impl, np.float64, np.asarray),
    "jax": (jax_impl, jnp.float64, jnp.asarray),
}


class TwoComponentPhaseModel:
    """
    Two-component timing model for pulsars with phase data.

    Parameters:
        model_config: ModelConfig object. See models/base.py for details.
        times: Pulsar emission times
        data: phase relevant data
        measurement_cov:
            measurement covariance (assumed just take the diagonal elements)
        measurement_matrix:
            measurement matrix. Default is [[1.0, 0.0, 0.0, 0.0]] for phase data.
    """

    def __init__(
        self,
        times,
        data,
        meas_cov_diag,
        *,
        omega_ref: float,
        numeric_impl="jax",
        multi_channel: bool = False,
        tie_initial_spin_offsets: bool = True,
    ):
        self._configure_numeric_backend(numeric_impl)
        self.tie_initial_spin_offsets = bool(tie_initial_spin_offsets)
        self.multi_channel = multi_channel

        # store the model parameters
        self.times = self.asarray(times, dtype=self.op_dtype).reshape(-1)
        if self.times.ndim != 1 or self.times.size < 2:
            raise ValueError("times must be a 1D array with at least two epochs")
        self.dts = self.asarray(np.diff(self.times))
        self.T_obs = self.op_dtype(self.times[-1] - self.times[0])
        # store useful dimensions
        self.n_states = _N_STATES
        self.n_obs = int(self.times.size)

        self.omega_ref = self.op_dtype(omega_ref)
        self.data = data  # phase/phase residual measurements
        self.R_orig = self.asarray(meas_cov_diag, dtype=self.op_dtype)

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

    def _make_KFmats_FQB_2c(self, params: dict):
        return self.impl.make_KFmats_FQB_2C(
            dts=self.dts,
            tau=params["tau"],
            lag=params["lag"],
            d_omgc_dot=params["delta_omgc_dot"],
            x_s=params["x_s"],
            Qtot=params["Qtot"],
            fqs=params["fqs"],
        )

    def _initial_state_guess(self, params: dict, r00):
        delta_omgs_0 = self._resolve_initial_spin_offsets(params, params["lag"])
        return self.impl.make_initial_state_2C(
            params["delta_phic_0"],
            params["delta_phis_0"],
            params["delta_omgc_0"],
            delta_omgs_0,
            params["delta_dm_0"],
            r00,
            self.T_obs / self.n_obs,
        )

    def prepare(self, params: dict):
        """
        Prepare the Kalman filter essentials: F, Q, B, R, x0, P0.
        """
        F, Q, B = self._make_KFmats_FQB_2c(params)

        _efac, _equad, _jitter = self.build_efac_equad_jitter_vectors(params)
        R_padded = materialize_R_padded(
            self._obs_padded_cache, efac=_efac, equad=_equad, jitter=_jitter
        )

        # Seed the initial covariance from the first realized observation block so
        # the filter starts on the same scale as the measurement model.
        m0 = int(self._obs_padded_cache.obs_dim_by_epoch[0])
        r00 = self.asarray(R_padded[0, :m0, :m0], dtype=self.op_dtype)
        x0, P0 = self._initial_state_guess(params, r00)
