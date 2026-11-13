from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, TypeAlias, assert_never

import jax
import jax.numpy as jnp
import numpy as np
from jax.custom_batching import sequential_vmap
from jaxtyping import Float

from psrspin.observations import TimingObservationModel
from psrspin.observations.design import DiscoveryLinearModel
from psrspin.statespace import (
    OneComponentTimingModel,
    PreparedKFInputs,
    TwoComponentTimingModel,
    innovation_whiten,
)
from psrspin.statespace._shapes import Array, Scalar, VectorD, VectorSByEpoch

WhitenedResiduals: TypeAlias = Float[Array, "n_realized"]  # noqa: F821
WhitenedProperDesign: TypeAlias = Float[Array, "n_realized n_proper_design_coeffs"]
WhitenedFlatDesign: TypeAlias = Float[Array, "n_realized n_flat_design_coeffs"]


@dataclass
class SimulationResult:
    """One decomposed draw in the row coordinates of a hybrid likelihood.

    Attributes
    ----------
    residual_s
        Total simulated timing residual in seconds.
    simulated_physical_states
        Simulated physical state at each measurement block. The first state is
        ``x0`` when ``P0`` is exactly zero and otherwise is drawn from
        ``N(x0, P0)``, before adding any declared flat physical responses.
        Columns follow the physical model's coordinates: for a two-component
        model, the third column is ``omgs`` or ``a = x_s * (lag - omgc + omgs)``
        according to ``state_coordinates``.
    physical_residual_s
        Row-aligned response of the physical state, ``H_i x_i``, in seconds.
    linear_component_residual_s
        Row-aligned response of the sampled latent coefficients, in seconds.
    measurement_noise_s
        Row-aligned Gaussian draw from each realized measurement block ``R_i``.
    latent_coefficients
        One draw from the linear model's proper coefficient covariance.

    Notes
    -----
    The three residual components sum elementwise to ``residual_s``. This
    decomposition is an immediate simulator output, not a posterior separation
    inferred from data.
    """

    residual_s: np.ndarray
    physical_residual_s: np.ndarray
    linear_component_residual_s: np.ndarray
    measurement_noise_s: np.ndarray
    simulated_physical_states: VectorSByEpoch
    latent_coefficients: VectorD


class HybridModel:
    """Combine physical dynamics, measurement blocks, and linear nuisance terms.

    ``physical_model`` supplies dynamics on ``measurement_model``'s block
    epochs. ``linear_design_model`` supplies responses for coefficients with
    proper Gaussian or improper-flat priors in the same original observation
    row order as the measurement model. Construction checks row counts,
    matching state epochs, and disjoint parameter names; callers must preserve
    the shared row alignment.

    ``parameter_names`` lists the physical and measurement parameters and
    linear-model hyperparameters evaluated explicitly. Parameter mappings must
    contain exactly these names, including fixed values, in native likelihood
    coordinates; marginalized coefficients are excluded. Evaluation rejects
    missing or additional keys with ``ValueError``. Values must satisfy the
    component models' physical and numerical support. The
    :class:`~psrspin.parameters.ParameterRegistry` owns prior declarations and
    fixed-value constraints.
    """

    _Z_KEY = "__psrspin_private_innovation"
    _WHITENED_DESIGN_MATRIX_KEY = "__psrspin_private_whitened_design_matrix"

    def __init__(
        self,
        physical_model: OneComponentTimingModel | TwoComponentTimingModel,
        measurement_model: TimingObservationModel,
        linear_design_model: DiscoveryLinearModel,
        *,
        whitening_backend: Literal["jax", "rust_callback", "rust_ffi"] = "jax",
    ):
        self.physical_model: OneComponentTimingModel | TwoComponentTimingModel = (
            physical_model
        )
        self.measurement_model: TimingObservationModel = measurement_model
        self.linear_design_model: DiscoveryLinearModel = linear_design_model
        self.whitening_backend = whitening_backend

        self.physical_parameter_names = tuple(sorted(physical_model.parameter_keys))
        self.measurement_parameter_names = tuple(measurement_model.parameter_names)
        self.linear_design_parameter_names = tuple(linear_design_model.parameter_names)
        self.parameter_names = (
            self.physical_parameter_names
            + self.measurement_parameter_names
            + self.linear_design_parameter_names
        )

        self.parameter_domains = {
            name: domain
            for name, domain in physical_model.PARAMETER_DOMAINS.items()
            if name in self.physical_parameter_names
        }
        self.parameter_domains.update(**measurement_model.parameter_domains)

        self.required_fixed_parameter_names = tuple(
            sorted(physical_model.required_fixed_parameter_keys)
        )

        if len(self.parameter_names) != len(set(self.parameter_names)):
            raise ValueError(
                "physical, measurement, and linear-model parameters overlap"
            )
        if not set(self.required_fixed_parameter_names).issubset(
            self.physical_parameter_names
        ):
            raise ValueError(
                "required fixed parameters must be a subset of physical model parameters"
            )
        if measurement_model.n_rows != linear_design_model.n_rows:
            raise ValueError(
                "measurement model and linear design model must have the same number of rows"
            )
        if not np.array_equal(
            np.asarray(physical_model.state_times_s),
            np.asarray(measurement_model.state_time_s),
        ):
            raise ValueError("physical-model epochs do not match measurement blocks")

        row_indices_by_block = measurement_model.row_indices_by_block
        max_obs_dim = max(rows.size for rows in row_indices_by_block)
        # flattened position for each block
        self._realized_flat_indices = jnp.asarray(
            np.concatenate(
                [
                    block * max_obs_dim + np.arange(rows.size, dtype=np.int32)
                    for block, rows in enumerate(row_indices_by_block)
                ]
            )
        )
        # _flat_design_mat is parameter-independent
        physical_flat_design = measurement_model.map_state_responses_to_design(
            physical_model.flat_state_responses
        )
        timing_flat_design = measurement_model.pad_row_responses(
            linear_design_model.improper_flat_design_matrix
        )
        self._flat_design_mat = jnp.concatenate(
            [physical_flat_design, timing_flat_design], axis=-1
        )
        self.improper_flat_component_names = (
            physical_model.flat_parameter_names
            + linear_design_model.improper_flat_component_names
        )
        self._kernel_product = linear_design_model.make_whitened_kernel_product(
            residual_key=self._Z_KEY,
            design_matrix_key=self._WHITENED_DESIGN_MATRIX_KEY,
        )

    @property
    def n_improper_flat_coeffs(self) -> int:
        """Return the combined physical and timing flat-prior dimension."""
        return self._flat_design_mat.shape[-1]

    def _whiten(self, kf_inputs: PreparedKFInputs, design_matrix: Array):
        match self.whitening_backend:
            case "jax":
                return innovation_whiten(kf_inputs, design_matrix)
            case "rust_callback":
                from psrspin.statespace.filtering.rust_whitening import (
                    make_whitener_callback,
                )

                whitener = make_whitener_callback(kf_inputs, design_matrix.shape[-1])
            case "rust_ffi":
                from psrspin.statespace.filtering.rust_whitening import (
                    make_whitener_ffi,
                )

                whitener = make_whitener_ffi(kf_inputs, design_matrix.shape[-1])
            case _:
                assert_never(self.whitening_backend)

        return whitener(
            kf_inputs.x0,
            kf_inputs.P0,
            kf_inputs.F,
            kf_inputs.Q,
            kf_inputs.B,
            kf_inputs.y,
            kf_inputs.H,
            kf_inputs.R,
            design_matrix,
        )

    def _log_likelihood_on_support(self, parameters: Mapping[str, Scalar]):
        """Evaluate the timing likelihood assuming valid physical covariance."""
        kf_inputs, proper_design = self.prepare(parameters)
        combined_design = jnp.concatenate(
            [proper_design, self._flat_design_mat], axis=-1
        )
        z, whitened_design_mat, ss_logdet = self._whiten(kf_inputs, combined_design)
        z = z.reshape(-1)  # flatten to 1D for kernel product
        whitened_design_mat = whitened_design_mat.reshape(
            (z.shape[0], whitened_design_mat.shape[-1])
        )  # flatten to 2D for kernel product
        z = z[self._realized_flat_indices]
        whitened_design_mat = whitened_design_mat[self._realized_flat_indices]

        # separate whitened design matrix into proper prior and flat prior components
        n_proper = self.linear_design_model.n_design_coeffs
        whitened_proper_design = whitened_design_mat[:, :n_proper]
        whitened_flat_design = whitened_design_mat[:, n_proper:]
        z_perp, proper_design_perp, logdet_flat = _project_improper_flat(
            z, whitened_proper_design, whitened_flat_design
        )

        n_flat = whitened_flat_design.shape[1]
        n_realized = jnp.sum(jnp.asarray(kf_inputs.obs_dim_by_epoch, dtype=jnp.float64))
        normalization = (
            ss_logdet
            + 2.0 * logdet_flat
            + (n_realized - n_flat) * jnp.log(2.0 * jnp.pi)
        )

        if self._kernel_product is None:
            return -0.5 * (jnp.sum(z_perp**2) + normalization)
        woodbury_inputs = {
            **{name: parameters[name] for name in self.linear_design_parameter_names},
            self._Z_KEY: z_perp,
            self._WHITENED_DESIGN_MATRIX_KEY: proper_design_perp,
        }
        return self._kernel_product(woodbury_inputs) - 0.5 * normalization

    def _log_likelihood_at_point(self, parameters: Mapping[str, Scalar]):
        """Evaluate one parameter point, returning -inf if outside model support."""
        physical_params, _, _ = self._partition_parameters(parameters)
        physical_model = self.physical_model
        match physical_model:
            case OneComponentTimingModel():
                return self._log_likelihood_on_support(parameters)
            case TwoComponentTimingModel():
                return jax.lax.cond(
                    physical_model.torque_covariance_is_valid(physical_params),
                    self._log_likelihood_on_support,
                    lambda _: jnp.asarray(-jnp.inf, dtype=jnp.float64),
                    parameters,
                )
            case _:
                assert_never(physical_model)

    def log_likelihood(self, parameters: Mapping[str, Scalar]):
        """Evaluate the marginal log likelihood at one explicit parameter point.

        ``parameters`` follows the mapping contract in :class:`HybridModel`.

        The calculation integrates Gaussian physical-state uncertainty and
        linear coefficients with proper Gaussian priors, together with any
        declared improper-flat physical or retained-timing coefficients.
        The combined flat response columns must be linearly independent on
        the realized observations.

        Returns
        -------
        scalar JAX array
            Float64 log likelihood including every realized observation,
            starting at the first epoch. Priors on the explicit parameters are
            applied separately by the inference model. Returns negative infinity
            when the two-component torque covariance is outside numerical PSD
            support.

        Notes
        -----
        With no improper-flat coefficients, the result includes the full
        Gaussian normalization. With flat coefficients, it uses unit density
        relative to their declared coefficient coordinates. Its absolute
        normalization then contains an arbitrary improper-prior constant;
        evidence comparisons require the same measure and normalization
        conventions to cancel. See :func:`~psrspin.reference.dense_hybrid_loglike`
        for the equivalent dense expression.
        """
        match self.whitening_backend:
            case "jax":
                return self._log_likelihood_at_point(parameters)
            case "rust_callback" | "rust_ffi":
                return _make_sequential_log_likelihood(self._log_likelihood_at_point)(
                    parameters
                )
            case _:
                assert_never(self.whitening_backend)

    def prepare(self, parameters: Mapping[str, Scalar]):
        """Evaluate state-space arrays and pack proper linear response columns.

        ``parameters`` follows the mapping contract in :class:`HybridModel`.

        Returns
        -------
        kf_inputs : PreparedKFInputs
            Dynamics, initial-state moments, and measurement arrays at this
            parameter point. Each epoch is one physical measurement block;
            within-block rows follow ``measurement_model.row_indices_by_block``.
            Timing residuals are in seconds and measurement covariance in
            seconds squared.
        design_matrix : jax.Array
            Unwhitened responses for proper linear coefficients, with shape
            ``(n_epochs, max_obs_dim, linear_design_model.n_design_coeffs)``
            in the same block order, with zero padding. Improper-flat columns
            and the proper coefficient covariance are handled separately by
            :meth:`log_likelihood`.
        """
        physical_params, measurement_params, linear_design_params = (
            self._partition_parameters(parameters)
        )
        dynamics = self.physical_model.prepare_dynamics(physical_params)
        measurement_blocks = self.measurement_model.evaluate(
            measurement_params, n_states=self.physical_model.N_STATES
        )
        kf_inputs = PreparedKFInputs(
            y=measurement_blocks.y_padded,
            H=measurement_blocks.H_padded,
            R=measurement_blocks.R_padded,
            F=dynamics.F,
            B=dynamics.B,
            Q=dynamics.Q,
            x0=dynamics.x0,
            P0=dynamics.P0,
            obs_dim_by_epoch=measurement_blocks.obs_dim_by_epoch,
        )
        design_matrix = self.measurement_model.pad_row_responses(
            self.linear_design_model.evaluate_design_matrix(linear_design_params)
        )
        return kf_inputs, design_matrix

    def _partition_parameters(
        self, parameters: Mapping[str, Scalar]
    ) -> tuple[Mapping[str, Scalar], Mapping[str, Scalar], Mapping[str, Scalar]]:
        """
        Partition the parameters into physical model parameters, measurement model parameters,
        and linear design model parameters.
        """
        if (actual := set(parameters)) != (expected := set(self.parameter_names)):
            raise ValueError(
                f"hybrid parameters must match exactly: missing={sorted(expected - actual)}, unknown={sorted(actual - expected)}"
            )
        return (
            {name: parameters[name] for name in self.physical_parameter_names},
            {name: parameters[name] for name in self.measurement_parameter_names},
            {name: parameters[name] for name in self.linear_design_parameter_names},
        )

    def simulate_hybrid_residuals(
        self,
        parameters: Mapping[str, Scalar],
        *,
        seed: int,
        flat_coefficients: Mapping[str, float] | None = None,
    ) -> SimulationResult:
        """Draw residuals conditional on declared timing nuisance coefficients.

        ``flat_coefficients`` must give a finite value for every name in
        ``improper_flat_component_names``. These are fixed injection values in
        the native design coordinates, not draws from an improper prior.
        Physical offsets are included in the returned states and physical
        residuals; retained timing offsets enter the linear residuals. Proper
        GP coefficients and any proper initial-state covariance are sampled.
        """
        flat_coefficients = {} if flat_coefficients is None else flat_coefficients
        expected = set(self.improper_flat_component_names)
        if set(flat_coefficients) != expected:
            raise ValueError(
                "simulation requires explicit coefficients for improper-flat components: "
                f"missing={sorted(expected - set(flat_coefficients))}, "
                f"unknown={sorted(set(flat_coefficients) - expected)}"
            )
        if not all(np.isfinite(value) for value in flat_coefficients.values()):
            raise ValueError("injected flat coefficients must be finite")

        rng = np.random.default_rng(int(seed))
        physical_params, measurement_params, linear_design_params = (
            self._partition_parameters(parameters)
        )
        # Step 1: Simulate the physical model
        simulated_physical_states = self.physical_model.simulate(
            physical_params, rng=rng
        )
        # Add the contributions from the injected improper-flat physical coefficients.
        physical_coefficients = np.asarray(
            [
                flat_coefficients[name]
                for name in self.physical_model.flat_parameter_names
            ]
        )
        simulated_physical_states += (
            np.asarray(self.physical_model.flat_state_responses) @ physical_coefficients
        )

        # Step 2: Simulate the design coefficients from the linear design model
        simulated_design_coeffs = self.linear_design_model.simulate_design_coeffs(
            linear_design_params, rng=rng
        )
        design_matrix = np.asarray(
            self.linear_design_model.evaluate_design_matrix(linear_design_params)
        )
        simulated_design_contributions = design_matrix @ np.asarray(
            simulated_design_coeffs
        )

        # Add the contributions from the injected improper-flat coefficients
        timing_coefficients = np.asarray(
            [
                flat_coefficients[name]
                for name in self.linear_design_model.improper_flat_component_names
            ]
        )
        simulated_design_contributions += (
            self.linear_design_model.improper_flat_design_matrix @ timing_coefficients
        )

        # Step 3: Simulate the measurement model based on the physical simulation
        simulated_physical_residuals, simulated_measurement_noises = (
            self.measurement_model.simulate_physical_residuals_and_measurement_noises(
                measurement_params, physical_states=simulated_physical_states, rng=rng
            )
        )

        simulated_residuals = (
            simulated_physical_residuals
            + simulated_design_contributions
            + simulated_measurement_noises
        )

        return SimulationResult(
            residual_s=simulated_residuals,
            physical_residual_s=simulated_physical_residuals,
            linear_component_residual_s=simulated_design_contributions,
            measurement_noise_s=simulated_measurement_noises,
            simulated_physical_states=simulated_physical_states,
            latent_coefficients=simulated_design_coeffs,
        )


def _project_improper_flat(
    residuals: WhitenedResiduals,
    proper_design: WhitenedProperDesign,
    flat_design: WhitenedFlatDesign,
) -> tuple[WhitenedResiduals, WhitenedProperDesign, Scalar]:
    """Project flat-prior columns out of whitened residuals and proper columns.

    ``flat_design`` must have full column rank. The third return value is
    half of ``log(det(flat_design.T @ flat_design))``; column rescaling for
    the QR decomposition is included so the original coefficient measure is
    preserved. With no flat columns, return the inputs and a zero correction.
    """
    n_flat = flat_design.shape[1]
    if n_flat == 0:
        return residuals, proper_design, 0.0

    scales = jnp.linalg.norm(flat_design, axis=0)
    scaled_flat_design = flat_design / scales
    Q_flat, scaled_R_flat = jnp.linalg.qr(scaled_flat_design, mode="reduced")

    z_perp = residuals - Q_flat @ (Q_flat.T @ residuals)
    T_perp = proper_design - Q_flat @ (Q_flat.T @ proper_design)
    # R is upper triangular
    logdet_flat = jnp.sum(jnp.log(scales)) + jnp.sum(
        jnp.log(jnp.abs(jnp.diag(scaled_R_flat)))
    )
    return z_perp, T_perp, logdet_flat


def _make_sequential_log_likelihood(loglike_at_point):
    """Wrap a scalar log likelihood for sequential batching and reverse AD."""
    sequential_loglike = sequential_vmap(loglike_at_point)
    sequential_value_and_grad = sequential_vmap(jax.value_and_grad(loglike_at_point))

    @jax.custom_vjp
    def loglike(parameters):
        return sequential_loglike(parameters)

    def loglike_fwd(parameters):
        loglike_value, param_grad = sequential_value_and_grad(parameters)
        return loglike_value, param_grad

    def loglike_bwd(parameter_grads, loglike_bar):
        parameter_bars = jax.tree.map(lambda g: loglike_bar * g, parameter_grads)
        return (parameter_bars,)

    loglike.defvjp(loglike_fwd, loglike_bwd)
    return loglike
