"""Physical timing dynamics used by the hybrid likelihood."""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import ClassVar, NamedTuple

import jax.numpy as jnp
import numpy as np

from psrspin.parameters import ParameterDomain

from .._shapes import (
    MatrixSxS,
    MatrixSxSByTransition,
    Scalar,
    ScalarByEpoch,
    ScalarByTransition,
    VectorS,
    VectorSByEpoch,
    VectorSByTransition,
)
from . import one_component, two_component


class DynamicsElements(NamedTuple):
    F: MatrixSxSByTransition
    Q: MatrixSxSByTransition
    B: VectorSByTransition
    x0: VectorS
    P0: MatrixSxS


class _TimingModelBase(ABC):
    PARAMETER_KEYS: frozenset[str]
    REQUIRED_FIXED_PARAMETER_KEYS: frozenset[str] = frozenset()
    N_STATES: int

    def __init__(self, state_times_s: ScalarByEpoch):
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

        self.state_times_s: ScalarByEpoch = jnp.asarray(times, dtype=jnp.float64)
        self.dts: ScalarByTransition = jnp.asarray(dts, dtype=jnp.float64)

    def prepare_dynamics(self, params: Mapping[str, Scalar]) -> DynamicsElements:
        """Return ``F, Q, B, x0, P0`` for one physical parameter point."""
        F, Q, B, x0, P0 = self._make_dynamics_and_initial_state(params)
        return DynamicsElements(F, Q, B, x0, P0)

    @abstractmethod
    def _make_dynamics_and_initial_state(
        self, params: Mapping[str, Scalar]
    ) -> tuple[
        MatrixSxSByTransition,
        MatrixSxSByTransition,
        VectorSByTransition,
        VectorS,
        MatrixSxS,
    ]:
        """Construct transitions, process covariance, drive, and initial state."""

    def simulate(
        self, params: Mapping[str, Scalar], *, rng: np.random.Generator
    ) -> VectorSByEpoch:
        """Simulate the physical model for one parameter point."""
        F, Q, B, x0, P0 = self.prepare_dynamics(params)

        n_epochs: int = self.state_times_s.size
        physical_states = np.empty((n_epochs, self.N_STATES), dtype=np.float64)
        if np.array_equal(P0, np.zeros_like(P0)):
            physical_states[0] = x0
        else:
            physical_states[0] = rng.multivariate_normal(
                mean=x0, cov=P0, check_valid="raise"
            )
        for block in range(1, n_epochs):
            process_noise = rng.multivariate_normal(
                mean=np.zeros(self.N_STATES, dtype=np.float64),
                cov=Q[block - 1],
                check_valid="raise",
            )
            physical_states[block] = (
                F[block - 1] @ physical_states[block - 1] + B[block - 1] + process_noise
            )
        return physical_states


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
    PARAMETER_DOMAINS: ClassVar[Mapping[str, ParameterDomain]] = {
        "tau": ParameterDomain(low=0.0, low_inclusive=False),
        "ratio": ParameterDomain(low=0.0, low_inclusive=False),
        "Q_xitot": ParameterDomain(low=0.0),
        "p_xic": ParameterDomain(low=0.0, high=1.0),
    }
    # Scalar crust-phase data are invariant to the equilibrium lag.
    # Retain it only to locate the hidden superfluid-frequency coordinate.
    # In practice, it can be fixed to any value, e.g., 0.0, and not sampled.
    REQUIRED_FIXED_PARAMETER_KEYS = frozenset({"lag"})

    def _make_dynamics_and_initial_state(
        self, params: Mapping[str, Scalar]
    ) -> tuple[
        MatrixSxSByTransition,
        MatrixSxSByTransition,
        VectorSByTransition,
        VectorS,
        MatrixSxS,
    ]:
        F, Q, B = two_component.make_KFmats_FQB_2C_xi3(
            dts=self.dts,
            tau=params["tau"],
            lag=params["lag"],
            omgc_dot=params["delta_omgc_dot"],
            ratio=params["ratio"],
            Q_xitot=params["Q_xitot"],
            p_xic=params["p_xic"],
        )
        x0, P0 = two_component.make_initial_state_2C_xi3(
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
    PARAMETER_DOMAINS: ClassVar[Mapping[str, ParameterDomain]] = {
        "Qc": ParameterDomain(low=0.0)
    }

    def _make_dynamics_and_initial_state(
        self, params: Mapping[str, Scalar]
    ) -> tuple[
        MatrixSxSByTransition,
        MatrixSxSByTransition,
        VectorSByTransition,
        VectorS,
        MatrixSxS,
    ]:
        F, Q, B = one_component.make_KFmats_FQB_1C_STRN(
            dts=self.dts, delta_omgc_dot=params["delta_omgc_dot"], Qc=params["Qc"]
        )
        x0, P0 = one_component.make_initial_state_1C_timing(
            params["delta_phic_0"], params["delta_omgc_0"]
        )
        return F, Q, B, x0, P0
