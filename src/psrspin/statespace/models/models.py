"""Physical timing dynamics used by the hybrid likelihood."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from typing import ClassVar, Literal, NamedTuple, assert_never

import jax.numpy as jnp
import numpy as np
from jaxtyping import Bool
from typing_extensions import override

from psrspin.parameters import ParameterDomain

from .._shapes import (
    Array,
    MatrixSxDByEpoch,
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
    PHASE_SPIN_SPINDOWN_KEYS: ClassVar[frozenset[str]] = frozenset(
        {"delta_phic_0", "delta_omgc_0", "delta_omgc_dot"}
    )
    N_STATES: ClassVar[int]

    def __init__(
        self,
        state_times_s: ScalarByEpoch,
        *,
        marginalize_phase_spin_spindown: bool = False,
    ):
        times = np.asarray(state_times_s, dtype=np.float64)
        if times.ndim != 1:
            raise ValueError("state_times_s must be a 1D array")
        dts = np.diff(times)
        if np.any(dts <= 0.0):
            raise ValueError("state_times_s must be strictly increasing")

        self.state_times_s: ScalarByEpoch = jnp.asarray(times, dtype=jnp.float64)
        self.dts: ScalarByTransition = jnp.asarray(dts, dtype=jnp.float64)

        self.marginalize_phase_spin_spindown: bool = marginalize_phase_spin_spindown
        if self.marginalize_phase_spin_spindown:
            elapsed = self.state_times_s - self.state_times_s[0]
            self.phase_rows = jnp.stack(
                [jnp.ones_like(elapsed), elapsed, 0.5 * elapsed**2], axis=-1
            )
            self.frequency_rows = jnp.stack(
                [jnp.zeros_like(elapsed), jnp.ones_like(elapsed), elapsed], axis=-1
            )

    @property
    def n_epochs(self) -> int:
        return self.state_times_s.size

    @property
    @abstractmethod
    def parameter_keys(self) -> frozenset[str]:
        """Return the exact physical parameters consumed in this mode."""

    @property
    def required_fixed_parameter_keys(self) -> frozenset[str]:
        """Return structurally unidentifiable explicit parameters."""
        return frozenset()

    @property
    def flat_parameter_names(self) -> tuple[str, ...]:
        """Return parameters marginalized under improper flat prior."""
        if self.marginalize_phase_spin_spindown:
            return ("delta_phic_0", "delta_omgc_0", "delta_omgc_dot")
        return ()

    def prepare_dynamics(self, params: Mapping[str, Scalar]) -> DynamicsElements:
        """Return ``F, Q, B, x0, P0`` for one physical parameter point."""
        return self._make_dynamics_and_initial_state(params)

    @abstractmethod
    def _make_dynamics_and_initial_state(
        self, params: Mapping[str, Scalar]
    ) -> DynamicsElements:
        """Construct transitions, process covariance, drive, and initial state."""

    def simulate(
        self, params: Mapping[str, Scalar], *, rng: np.random.Generator
    ) -> VectorSByEpoch:
        """Simulate the physical model for one parameter point."""
        F, Q, B, x0, P0 = self.prepare_dynamics(params)

        physical_states = np.empty((self.n_epochs, self.N_STATES), dtype=np.float64)
        if np.array_equal(P0, np.zeros_like(P0)):
            physical_states[0] = x0
        else:
            physical_states[0] = rng.multivariate_normal(
                mean=x0, cov=P0, check_valid="raise"
            )
        for block in range(1, self.n_epochs):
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
    """Two-component timing model with a choice of three-state coordinates.

    ``phic_omgc_omgs`` retains the original phase and two frequency offsets.
    ``phic_omgc_xsdlag`` replaces the superfluid-frequency offset with
    ``a = x_s * (lag - delta_omega_c + delta_omega_s)``. Phase is in radians;
    the other coordinates are in radians per second. The original coordinates
    remain the default for existing callers.

    ``initial_delta_lag`` independently selects explicit conditioning or
    Gaussian marginalization of the physical initial departure. Its
    ``scaled_stationary_marginalized`` mode multiplies the stationary variance;
    that multiplier is distinct from the coordinate scaling by ``x_s``.
    Flat phase, common-spin, and spin-down coefficients are represented by
    ``flat_state_responses`` for external marginalization, not also by ``P0``.

    Examples
    --------
    A common timing perturbation leaves the scaled departure unchanged. At
    two seconds after the first epoch, its three state-response rows are:

    >>> model = TwoComponentTimingModel(
    ...     np.array([10.0, 12.0]), state_coordinates="phic_omgc_xsdlag",
    ...     marginalize_phase_spin_spindown=True,
    ...     torque_noise_covariance=((), lambda: jnp.zeros((2, 2))),
    ... )
    >>> model.flat_state_responses[1].tolist()
    [[1.0, 2.0, 2.0], [0.0, 1.0, 2.0], [0.0, 0.0, 0.0]]
    """

    N_STATES: ClassVar[int] = 3
    _PARAMETER_KEYS: ClassVar[frozenset[str]] = frozenset(
        {
            "tau",
            "ratio",
            "delta_phic_0",
            "delta_omgc_0",
            "delta_omgc_dot",
            "delta_lag_0",
            "initial_lag_variance_multiplier",
            "lag",
        }
    )
    PARAMETER_DOMAINS: ClassVar[Mapping[str, ParameterDomain]] = {
        "tau": ParameterDomain(low=0.0, low_inclusive=False),
        "ratio": ParameterDomain(low=0.0, low_inclusive=False),
        "initial_lag_variance_multiplier": ParameterDomain(low=0.0),
    }

    def __init__(
        self,
        state_times_s: ScalarByEpoch,
        *,
        marginalize_phase_spin_spindown: bool = False,
        initial_delta_lag: Literal[
            "explicit_parameter",
            "stationary_marginalized",
            "scaled_stationary_marginalized",
        ] = "explicit_parameter",
        state_coordinates: Literal[
            "phic_omgc_xsdlag", "phic_omgc_omgs"
        ] = "phic_omgc_omgs",
        torque_noise_covariance: tuple[tuple[str, ...], Callable[..., Array]],
    ):
        super().__init__(
            state_times_s,
            marginalize_phase_spin_spindown=marginalize_phase_spin_spindown,
        )
        self.initial_delta_lag = initial_delta_lag
        self.state_coordinates = state_coordinates
        (self.torque_noise_param_names, self.eval_torque_cov) = torque_noise_covariance

    @property
    def marginalize_initial_delta_lag(self) -> bool:
        return self.initial_delta_lag in (
            "stationary_marginalized",
            "scaled_stationary_marginalized",
        )

    @property
    @override
    def parameter_keys(self) -> frozenset[str]:
        keys = self._PARAMETER_KEYS
        if self.state_coordinates == "phic_omgc_xsdlag":
            keys = keys - {"lag"}
        if self.marginalize_phase_spin_spindown:
            keys = keys - self.PHASE_SPIN_SPINDOWN_KEYS
        if self.marginalize_initial_delta_lag:
            keys = keys - {"delta_lag_0"}
        if self.initial_delta_lag != "scaled_stationary_marginalized":
            keys = keys - {"initial_lag_variance_multiplier"}
        return keys | frozenset(self.torque_noise_param_names)

    @property
    @override
    def required_fixed_parameter_keys(self) -> frozenset[str]:
        """Identify the fixed equilibrium lag needed by the original coordinates.

        Scalar crust-phase observations cannot identify ``lag``. It locates
        the original hidden frequency coordinate but is absent from the scaled
        departure coordinates, which require no fixed equilibrium-lag parameter.
        """
        if self.state_coordinates == "phic_omgc_xsdlag":
            return frozenset()
        elif self.state_coordinates == "phic_omgc_omgs":
            return frozenset({"lag"})
        else:
            assert_never(self.state_coordinates)

    @property
    def flat_state_responses(self) -> MatrixSxDByEpoch:
        """Return state responses to phase, common spin, and spin-down offsets.

        The result has shape ``(n_epochs, 3, 3)`` when these coefficients are
        marginalized, or ``(n_epochs, 3, 0)`` when they are explicit. Elapsed
        time is measured from the first state epoch. Common spin and spin-down
        move both original frequency coordinates equally, so their response
        in ``a = x_s * delta_lag`` is zero. Applying the phase observation
        operator gives the same polynomial design in either coordinate system;
        it does not discard covariance in the other dynamical modes.
        """
        if not self.marginalize_phase_spin_spindown:
            return jnp.empty((self.n_epochs, self.N_STATES, 0), dtype=jnp.float64)

        if self.state_coordinates == "phic_omgc_omgs":
            third_state_rows = self.frequency_rows
        elif self.state_coordinates == "phic_omgc_xsdlag":
            third_state_rows = jnp.zeros_like(self.frequency_rows)
        else:
            assert_never(self.state_coordinates)
        return jnp.stack(
            [self.phase_rows, self.frequency_rows, third_state_rows], axis=1
        )

    def torque_covariance_is_valid(
        self, params: Mapping[str, Scalar]
    ) -> Bool[Array, ""]:
        """Check the configured torque covariance without constructing dynamics."""
        C_xi = self.eval_torque_cov(
            *(params[name] for name in self.torque_noise_param_names)
        )
        return two_component.torque_covariance_is_valid(C_xi)

    @override
    def _make_dynamics_and_initial_state(
        self, params: Mapping[str, Scalar | Array]
    ) -> DynamicsElements:
        """Construct dynamics from the configured torque covariance."""
        if self.marginalize_phase_spin_spindown:
            delta_phic_0: Scalar = 0.0
            delta_omgc_0: Scalar = 0.0
            delta_omgc_dot: Scalar = 0.0
        else:
            delta_phic_0 = params["delta_phic_0"]
            delta_omgc_0 = params["delta_omgc_0"]
            delta_omgc_dot = params["delta_omgc_dot"]

        C_xi = self.eval_torque_cov(
            *(params[name] for name in self.torque_noise_param_names)
        )
        _pset = two_component.TwoComponentParamSet(params["tau"], params["ratio"], C_xi)
        if (
            self.initial_delta_lag == "stationary_marginalized"
            or self.initial_delta_lag == "scaled_stationary_marginalized"
        ):
            delta_lag_0: Scalar = 0.0
        elif self.initial_delta_lag == "explicit_parameter":
            delta_lag_0 = params["delta_lag_0"]
        else:
            assert_never(self.initial_delta_lag)

        if self.state_coordinates == "phic_omgc_omgs":
            F, Q, B = two_component.make_KFmats_FQB_phic_omgc_omgs(
                dts=self.dts, params=_pset, omgc_dot=delta_omgc_dot, lag=params["lag"]
            )
            lag_variance: Scalar = 0.0
            if self.initial_delta_lag in (
                "stationary_marginalized",
                "scaled_stationary_marginalized",
            ):
                lag_variance = two_component.stationary_lag_variance(_pset)
                if self.initial_delta_lag == "scaled_stationary_marginalized":
                    lag_variance *= params["initial_lag_variance_multiplier"]

            x0, P0 = two_component.make_initial_state_phic_omgc_omgs(
                delta_phic_0,
                delta_omgc_0,
                params["lag"],
                delta_lag_0,
                lag_variance=lag_variance,
            )
        elif self.state_coordinates == "phic_omgc_xsdlag":
            F, Q, B = two_component.make_KFmats_FQB_phic_omgc_xsdlag(
                dts=self.dts, params=_pset, omgc_dot=delta_omgc_dot
            )
            xsdlag_variance: Scalar = 0.0
            if self.initial_delta_lag in (
                "stationary_marginalized",
                "scaled_stationary_marginalized",
            ):
                xsdlag_variance = two_component.stationary_xsdlag_variance(_pset)
                if self.initial_delta_lag == "scaled_stationary_marginalized":
                    xsdlag_variance *= params["initial_lag_variance_multiplier"]
            x0, P0 = two_component.make_initial_state_phic_omgc_xsdlag(
                delta_phic_0,
                delta_omgc_0,
                delta_lag_0,
                x_s=_pset.x_s,
                xsdlag_variance=xsdlag_variance,
            )
        else:
            assert_never(self.state_coordinates)

        return DynamicsElements(F, Q, B, x0, P0)


class OneComponentTimingModel(_TimingModelBase):
    """One-component physical model; ``Qc=0`` is deterministic."""

    N_STATES: ClassVar[int] = 2
    _PARAMETER_KEYS: ClassVar[frozenset[str]] = frozenset(
        {"Qc", "delta_phic_0", "delta_omgc_0", "delta_omgc_dot"}
    )
    PARAMETER_DOMAINS: ClassVar[Mapping[str, ParameterDomain]] = {
        "Qc": ParameterDomain(low=0.0)
    }

    @property
    @override
    def parameter_keys(self) -> frozenset[str]:
        if self.marginalize_phase_spin_spindown:
            return self._PARAMETER_KEYS - self.PHASE_SPIN_SPINDOWN_KEYS
        return self._PARAMETER_KEYS

    @property
    def flat_state_responses(self) -> MatrixSxDByEpoch:
        if self.marginalize_phase_spin_spindown:
            return jnp.stack([self.phase_rows, self.frequency_rows], axis=1)
        return jnp.empty((self.n_epochs, self.N_STATES, 0), dtype=jnp.float64)

    @override
    def _make_dynamics_and_initial_state(
        self, params: Mapping[str, Scalar]
    ) -> DynamicsElements:
        if self.marginalize_phase_spin_spindown:
            delta_phic_0: Scalar = 0.0
            delta_omgc_0: Scalar = 0.0
            delta_omgc_dot: Scalar = 0.0
        else:
            delta_phic_0 = params["delta_phic_0"]
            delta_omgc_0 = params["delta_omgc_0"]
            delta_omgc_dot = params["delta_omgc_dot"]

        F, Q, B = one_component.make_KFmats_FQB_1C_STRN(
            dts=self.dts, delta_omgc_dot=delta_omgc_dot, Qc=params["Qc"]
        )
        x0, P0 = one_component.make_initial_state_1C_timing(delta_phic_0, delta_omgc_0)
        return DynamicsElements(F, Q, B, x0, P0)
