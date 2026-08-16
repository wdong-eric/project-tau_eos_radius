"""Seconds-facing state-space timing models.

These models expose one explicit boundary between latent phase (radians) and
public timing residuals (seconds).  Timing-package and Discovery adapters own
upstream residual construction; this module owns only physical dynamics and the
Kalman-ready observation contract.
"""

from abc import ABC, abstractmethod

import jax.numpy as jnp
import numpy as np

from timkf.kalman import KalmanFilterStandard, PreparedKFInputs
from timkf.models.one_component.strn.numerics import strn1c_jax
from timkf.models.two_component.numerics import jax_impl, numpy_impl
from timkf.observations import (
    materialize_R_padded,
    prepare_timing_observation_padded_cache,
)
from timkf.parameters import ParameterDomain


class _TimingModelBase(ABC):
    """Shared fixed-data preparation for seconds-facing timing models."""

    PARAMETER_KEYS: frozenset[str]
    N_STATES: int
    SUPPORTED_BACKENDS: frozenset[str]

    def __init__(
        self,
        state_times_s,
        residual_s=None,
        measurement_variance_s2=None,
        omega_ref_rad_s=None,
        system_tag=None,
        *,
        backend: str = "jax",
    ):
        if backend not in self.SUPPORTED_BACKENDS:
            supported = ", ".join(sorted(self.SUPPORTED_BACKENDS))
            raise ValueError(
                f"{type(self).__name__} backend must be one of {{{supported}}}"
            )
        self.backend = backend
        self.numeric_impl = backend
        self._xp = jnp if backend == "jax" else np

        times = np.asarray(state_times_s, dtype=np.float64)
        if times.ndim != 1 or times.size < 2:
            raise ValueError(
                "state_times_s must be a 1D array with at least two epochs"
            )
        if not np.all(np.isfinite(times)):
            raise ValueError("state_times_s must be finite")
        dts = np.diff(times)
        if np.any(dts <= 0):
            raise ValueError("state_times_s must be strictly increasing")

        self.state_times_s = self._xp.asarray(times, dtype=self._xp.float64)
        self.dts = self._xp.asarray(dts, dtype=self._xp.float64)
        self.n_obs = int(times.size)
        self.n_states = self.N_STATES
        observation_inputs = (
            residual_s,
            measurement_variance_s2,
            omega_ref_rad_s,
        )
        if all(value is None for value in observation_inputs):
            self._obs_padded_cache = None
            self._R_padded = None
            return
        if any(value is None for value in observation_inputs):
            raise ValueError(
                "residual_s, measurement_variance_s2, and omega_ref_rad_s "
                "must be supplied together"
            )
        self._obs_padded_cache = prepare_timing_observation_padded_cache(
            residual_s,
            measurement_variance_s2,
            omega_ref_rad_s,
            system_tag=system_tag,
            backend=backend,
            n_states=self.N_STATES,
            phase_state_index=0,
        )
        if self._obs_padded_cache.y_padded.shape[0] != self.n_obs:
            raise ValueError(
                "Timing observation epochs must match the number of state_times_s"
            )

        ones = self._xp.ones_like(
            self._obs_padded_cache.var_padded, dtype=self._xp.float64
        )
        zeros = self._xp.zeros_like(
            self._obs_padded_cache.var_padded, dtype=self._xp.float64
        )
        self._R_padded = materialize_R_padded(
            self._obs_padded_cache, efac=ones, equad=zeros
        )

    @classmethod
    def for_hybrid(cls, state_times_s):
        """Build only the physical dynamics used by ``HybridLikelihood``."""
        return cls(state_times_s, backend="jax")

    def _validate_parameter_keys(self, params: dict) -> None:
        actual = frozenset(params)
        missing = sorted(self.PARAMETER_KEYS - actual)
        unknown = sorted(actual - self.PARAMETER_KEYS)
        if missing or unknown:
            details = []
            if missing:
                details.append(f"missing={missing}")
            if unknown:
                details.append(f"unknown={unknown}")
            raise ValueError(
                f"{type(self).__name__} requires its exact physical parameter set: "
                + ", ".join(details)
            )

    @abstractmethod
    def _make_dynamics_and_initial_state(self, params: dict):
        """Return ``F, Q, B, x0, P0`` for one physical parameter point."""

    def prepare_dynamics(self, params: dict):
        """Return physical transition, driving, and initial-state terms."""
        self._validate_parameter_keys(params)
        return self._make_dynamics_and_initial_state(params)

    def prepare(self, params: dict) -> PreparedKFInputs:
        """Prepare standalone Kalman inputs for one physical parameter point."""
        if self._obs_padded_cache is None:
            raise RuntimeError(
                "a dynamics-only timing model must be used through HybridLikelihood"
            )
        F, Q, B, x0, P0 = self.prepare_dynamics(params)
        return PreparedKFInputs(
            numeric_impl=self.numeric_impl,
            y=self._obs_padded_cache.y_padded,
            H=self._obs_padded_cache.H_padded,
            R=self._R_padded,
            F=F,
            B=B,
            Q=Q,
            x0=x0,
            P0=P0,
            mask=self._obs_padded_cache.mask_padded,
            obs_dim_by_epoch=self._obs_padded_cache.obs_dim_by_epoch,
        )

    def loglike(self, params: dict, *, use_pkf: bool = False):
        """Evaluate the likelihood of every retained timing observation."""
        return KalmanFilterStandard(self.prepare(params)).get_likelihood(
            use_pkf=use_pkf
        )


class TwoComponentTimingModel(_TimingModelBase):
    """Reduced physical two-component model with seconds residuals.

    The latent state is ``(delta_phic, delta_omgc, delta_omgs)``.  The initial
    superfluid-frequency offset is derived as
    ``delta_omgc_0 - lag + delta_lag_0`` rather than sampled independently.
    """

    N_STATES = 3
    SUPPORTED_BACKENDS = frozenset({"jax", "numpy"})
    PARAMETER_KEYS = frozenset(
        {
            "tau",
            "lag",
            "delta_omgc_dot",
            "ratio",
            "Q_xitot",
            "p_xic",
            "delta_phic_0",
            "delta_omgc_0",
            "delta_lag_0",
        }
    )
    PARAMETER_DOMAINS = {
        "tau": ParameterDomain(low=0.0, low_inclusive=False),
        "ratio": ParameterDomain(low=0.0, low_inclusive=False),
        "Q_xitot": ParameterDomain(low=0.0),
        "p_xic": ParameterDomain(low=0.0, high=1.0),
    }

    def _make_dynamics_and_initial_state(self, params: dict):
        impl = jax_impl if self.backend == "jax" else numpy_impl
        F, Q, B = impl.make_KFmats_FQB_2C_xi3(
            dts=self.dts,
            tau=params["tau"],
            lag=params["lag"],
            d_omgc_dot=params["delta_omgc_dot"],
            ratio=params["ratio"],
            Q_xitot=params["Q_xitot"],
            p_xic=params["p_xic"],
        )
        x0, P0 = impl.make_initial_state_2C_xi3(
            params["delta_phic_0"],
            params["delta_omgc_0"],
            params["lag"],
            params["delta_lag_0"],
        )
        return F, Q, B, x0, P0


class OneComponentTimingModel(_TimingModelBase):
    """One-component timing model; ``Qc=0`` is the deterministic null model."""

    N_STATES = 2
    SUPPORTED_BACKENDS = frozenset({"jax", "numpy"})
    PARAMETER_KEYS = frozenset(
        {"delta_phic_0", "delta_omgc_0", "delta_omgc_dot", "Qc"}
    )
    PARAMETER_DOMAINS = {"Qc": ParameterDomain(low=0.0)}

    def _make_dynamics_and_initial_state(self, params: dict):
        F, Q, B = strn1c_jax.make_KFmats_FQB_1C_STRN(
            dts=self.dts,
            delta_omgc_dot=params["delta_omgc_dot"],
            Qc=params["Qc"],
        )
        x0, P0 = strn1c_jax.make_initial_state_1C_timing(
            params["delta_phic_0"], params["delta_omgc_0"]
        )
        if self.backend == "numpy":
            F, Q, B, x0, P0 = (
                np.asarray(value, dtype=np.float64)
                for value in (F, Q, B, x0, P0)
            )
        return F, Q, B, x0, P0
