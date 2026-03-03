import numpy as np
import jax.numpy as jnp

from ...base import ModelConfig
from ....observations import (
    prepare_phase_dm_observation_template,
    materialize_phase_dm_observation_series,
    materialize_phase_dm_observation_dense,
)
from .numerics.numpy_impl import NumpyTwoComponentPhaseWithDM
from .numerics.jax_impl import JaxTwoComponentPhaseWithDM


class TwoComponentPhaseModelWithDM:
    """Two-component timing model with a DM state and epoch-local multiband observations.

    States: [phi_c, phi_s, Omega_c, Omega_s, DM]^T.
    """

    N_STATES = 5

    def __init__(
        self,
        model_config: ModelConfig,
        times,
        data,
        measurement_cov_diag,
        *,
        nu_ep_MHz=None,
    ):
        # Model numerics (numpy/jax) controls dynamics evaluation only.
        # Observation construction is backend-agnostic and kept in NumPy.
        self.config = model_config
        self.numeric_impl = model_config.numeric_impl

        if self.numeric_impl == "numpy":
            self.impl = NumpyTwoComponentPhaseWithDM(model_config)
        elif self.numeric_impl == "jax":
            self.impl = JaxTwoComponentPhaseWithDM(model_config)
        else:
            raise ValueError(
                "TwoComponentPhaseModelWithDM supports numeric_impl in {'numpy','jax'}"
            )

        self.times = np.asarray(times, dtype=np.float64)
        self.data = data
        self.R_orig = measurement_cov_diag
        self.nu_ep_MHz = nu_ep_MHz

        self.dts = np.diff(self.times)
        self.T_obs = self.times[-1] - self.times[0]
        self.n_obs = len(self.times)
        self.n_states = self.N_STATES

        if not self.config.IS_RESIDUAL and (
            self.config.subtract_linear_trend or self.config.subtract_quadratic_trend
        ):
            self._residualise_data()

        self._ensure_valid_dtype()
        self._obs_template = self._build_observation_template(self.nu_ep_MHz)

    def _build_observation_template(self, nu_ep_MHz):
        if nu_ep_MHz is None:
            raise ValueError("nu_ep_MHz must be provided for DM observation mapping")
        if self.config.Omega_ref is None:
            raise ValueError("Omega_ref must be provided for DM measurement mapping")
        return prepare_phase_dm_observation_template(
            self.data,
            self.R_orig,
            nu_ep_MHz,
            omega_ref=self.config.Omega_ref,
            n_states=self.n_states,
        )

    def _prepare_KF_essentials(self, params: dict):
        """Build the full Kalman inputs for one parameter proposal.

        This method is the model/KF contract consumed by ``KalmanFilterStandard``.
        It performs three explicit steps:
        1) dynamics (F/Q/B) from backend numerics,
        2) epoch-local multiband observations (y/H/R) from the observation builder,
        3) initial-state guess (x0/P0).
        """
        # 2C dynamics from implementation
        F_2c, Q_2c, B_2c = self.impl.initialise_KFmatricesFQB(params, self.dts)
        self.F, self.Q, self.B = self._augment_2c_dynamics_with_dm(
            F_2c, Q_2c, B_2c, params
        )

        # Epoch-local multiband observation model (ragged-safe)
        efac = params.get("EFAC", 1.0)
        equad = params.get("EQUAD", 0.0)
        jitter = params.get("jitter", None)
        nu_ep_MHz = params.get("nu_ep_MHz", self.nu_ep_MHz)
        if nu_ep_MHz is not self.nu_ep_MHz:
            obs_template = self._build_observation_template(nu_ep_MHz)
        else:
            obs_template = self._obs_template

        obs_mode = params.get("obs_mode", "auto")
        if obs_mode == "auto":
            # Hybrid default:
            # - sampler-friendly fixed-shape observations for jax,
            # - ragged observations for numpy/debug path.
            obs_mode = "dense_sampler" if self.numeric_impl == "jax" else "ragged"

        self.observation_dense = None
        if obs_mode == "dense_sampler":
            y_dense, H_dense, R_dense = materialize_phase_dm_observation_dense(
                obs_template,
                efac=efac,
                equad=equad,
                jitter=jitter,
                backend="jax" if self.numeric_impl == "jax" else "numpy",
            )
            self.observation_series = None
            self.observation_dense = {"y": y_dense, "H": H_dense, "R": R_dense}
            self.data = y_dense
            self.H = H_dense
            self.R = R_dense
            first_obs = y_dense[0]
        elif obs_mode == "ragged":
            self.observation_series = materialize_phase_dm_observation_series(
                obs_template,
                efac=efac,
                equad=equad,
                jitter=jitter,
            )
            # Keep dense compatibility fields for callers that still inspect model.H/R/data.
            self.data = [ep.y for ep in self.observation_series.epochs]
            self.H = [ep.H for ep in self.observation_series.epochs]
            self.R = [ep.R for ep in self.observation_series.epochs]
            first_obs = self.observation_series.epochs[0].y
        else:
            raise ValueError(
                "obs_mode must be one of {'auto', 'dense_sampler', 'ragged'}"
            )

        if params.get("phic_0", None) is None:
            params["phic_0"] = first_obs[0]
        if params.get("phis_0", None) is None:
            params["phis_0"] = first_obs[0]

        dt_av = self.T_obs / self.n_obs
        self.x0, self.P0 = self.impl.initial_state_guess(params, self.R[0], dt_av)

    def _augment_2c_dynamics_with_dm(self, F_2c, Q_2c, B_2c, params):
        """Promote 4-state two-component dynamics to 5 states by adding DM.

        DM is currently modeled as a random walk:
        - F_dm = 1
        - B_dm = 0
        - Q_dm = Qdm * dt
        """
        n_steps = len(self.dts)

        if self.numeric_impl == "jax":
            dtype = jnp.float64
            F = jnp.zeros((n_steps, self.n_states, self.n_states), dtype=dtype)
            F = F.at[:, :4, :4].set(jnp.asarray(F_2c, dtype=dtype))
            F = F.at[:, 4, 4].set(1.0)

            Q = jnp.zeros((n_steps, self.n_states, self.n_states), dtype=dtype)
            Q = Q.at[:, :4, :4].set(jnp.asarray(Q_2c, dtype=dtype))
            qdm = jnp.asarray(params.get("Qdm", 0.0), dtype=dtype)
            Q = Q.at[:, 4, 4].set(
                qdm * jnp.maximum(jnp.asarray(self.dts, dtype=dtype), 0.0)
            )

            B = jnp.zeros((n_steps, self.n_states), dtype=dtype)
            B = B.at[:, :4].set(jnp.asarray(B_2c, dtype=dtype))
            return F, Q, B

        dtype = np.float64
        F = np.zeros((n_steps, self.n_states, self.n_states), dtype=dtype)
        F[:, :4, :4] = np.asarray(F_2c, dtype=dtype)
        F[:, 4, 4] = 1.0

        Q = np.zeros((n_steps, self.n_states, self.n_states), dtype=dtype)
        Q[:, :4, :4] = np.asarray(Q_2c, dtype=dtype)
        qdm = np.asarray(params.get("Qdm", 0.0), dtype=dtype)
        Q[:, 4, 4] = qdm * np.maximum(self.dts, 0.0)

        B = np.zeros((n_steps, self.n_states), dtype=dtype)
        B[:, :4] = np.asarray(B_2c, dtype=dtype)
        return F, Q, B

    def _residualise_data(self):
        """Apply optional linear/quadratic residualisation to phase observations."""
        if isinstance(self.data, (list, tuple)):
            t = self.times
            y_new = []
            for i, y_i in enumerate(self.data):
                yi = np.asarray(y_i, dtype=np.float64)
                yi = yi - self.config.Omega_ref * t[i]
                if self.config.subtract_quadratic_trend:
                    yi = yi - self.config.Omega_dot_ref * (t[i] ** 2) / 2
                y_new.append(yi)
            self.data = y_new
            return

        self.data = np.asarray(self.data, dtype=np.float64)
        self.data = self.data - self.config.Omega_ref * self.times[:, None]
        if self.config.subtract_quadratic_trend:
            self.data = (
                self.data - self.config.Omega_dot_ref * (self.times[:, None] ** 2) / 2
            )

    def _ensure_valid_dtype(self):
        # Keep observation inputs as NumPy values regardless of numeric backend.
        # They are consumed by the observation builder before entering KF numerics.
        if isinstance(self.R_orig, (list, tuple)):
            self.R_orig = [np.asarray(v, dtype=np.float64) for v in self.R_orig]
        else:
            self.R_orig = np.asarray(self.R_orig, dtype=np.float64)

        if self.nu_ep_MHz is None:
            return
        if isinstance(self.nu_ep_MHz, (list, tuple)):
            self.nu_ep_MHz = [np.asarray(v, dtype=np.float64) for v in self.nu_ep_MHz]
        else:
            self.nu_ep_MHz = np.asarray(self.nu_ep_MHz, dtype=np.float64)
