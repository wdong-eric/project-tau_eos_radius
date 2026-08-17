"""Physical timing dynamics used by the hybrid likelihood."""

from abc import ABC, abstractmethod
from typing import ClassVar

import jax.numpy as jnp
import numpy as np

from timkf.models.one_component.strn.numerics import strn1c_jax
from timkf.models.two_component.numerics import jax_impl
from timkf.parameters import ParameterDomain


class _TimingModelBase(ABC):
    PARAMETER_KEYS: frozenset[str]
    REQUIRED_FIXED_PARAMETER_KEYS: frozenset[str] = frozenset()
    N_STATES: int

    def __init__(self, state_times_s):
        times = np.asarray(state_times_s, dtype=np.float64)
        if times.ndim != 1 or times.size < 2:
            raise ValueError(
                "state_times_s must be a 1D array with at least two epochs"
            )
        if not np.all(np.isfinite(times)):
            raise ValueError("state_times_s must be finite")
        dts = np.diff(times)
        if np.any(dts <= 0.0):
            raise ValueError("state_times_s must be strictly increasing")

        self.state_times_s = jnp.asarray(times, dtype=jnp.float64)
        self.dts = jnp.asarray(dts, dtype=jnp.float64)
        self.n_obs = int(times.size)
        self.n_states = self.N_STATES

    @classmethod
    def for_hybrid(cls, state_times_s):
        """Construct the physical model on a measurement-block time grid."""
        return cls(state_times_s)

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

    def prepare_dynamics(self, params: dict):
        """Return ``F, Q, B, x0, P0`` for one physical parameter point."""
        self._validate_parameter_keys(params)
        return self._make_dynamics_and_initial_state(params)

    @abstractmethod
    def _make_dynamics_and_initial_state(self, params: dict):
        """Construct transitions, process covariance, drive, and initial state."""


class TwoComponentTimingModel(_TimingModelBase):
    """Reduced physical model with state ``(delta_phi_c, delta_omega_c, delta_omega_s)``."""

    N_STATES = 3
    PARAMETER_KEYS = frozenset(
        {
            "tau",
            "ratio",
            "Q_xitot",
            "p_xic",
            "delta_phic_0",
            "delta_omgc_0",
            "delta_omgc_dot",
            "delta_lag_0",
            "lag",
        }
    )
    PARAMETER_DOMAINS: ClassVar[dict[str, ParameterDomain]] = {
        "tau": ParameterDomain(low=0.0, low_inclusive=False),
        "ratio": ParameterDomain(low=0.0, low_inclusive=False),
        "Q_xitot": ParameterDomain(low=0.0),
        "p_xic": ParameterDomain(low=0.0, high=1.0),
    }
    # Scalar crust-phase data are invariant to the equilibrium lag.
    # Retain it only to locate the hidden superfluid-frequency coordinate.
    # In practice, it can be fixed to any value, e.g., 0.0, and not sampled.
    REQUIRED_FIXED_PARAMETER_KEYS = frozenset({"lag"})

    def _make_dynamics_and_initial_state(self, params: dict):
        F, Q, B = jax_impl.make_KFmats_FQB_2C_xi3(
            dts=self.dts,
            tau=params["tau"],
            lag=params["lag"],
            d_omgc_dot=params["delta_omgc_dot"],
            ratio=params["ratio"],
            Q_xitot=params["Q_xitot"],
            p_xic=params["p_xic"],
        )
        x0, P0 = jax_impl.make_initial_state_2C_xi3(
            params["delta_phic_0"],
            params["delta_omgc_0"],
            params["lag"],
            params["delta_lag_0"],
        )
        return F, Q, B, x0, P0


class OneComponentTimingModel(_TimingModelBase):
    """One-component physical model; ``Qc=0`` is deterministic."""

    N_STATES = 2
    PARAMETER_KEYS = frozenset({"Qc", "delta_phic_0", "delta_omgc_0", "delta_omgc_dot"})
    PARAMETER_DOMAINS: ClassVar[dict[str, ParameterDomain]] = {
        "Qc": ParameterDomain(low=0.0)
    }

    def _make_dynamics_and_initial_state(self, params: dict):
        F, Q, B = strn1c_jax.make_KFmats_FQB_1C_STRN(
            dts=self.dts,
            delta_omgc_dot=params["delta_omgc_dot"],
            Qc=params["Qc"],
        )
        x0, P0 = strn1c_jax.make_initial_state_1C_timing(
            params["delta_phic_0"], params["delta_omgc_0"]
        )
        return F, Q, B, x0, P0
