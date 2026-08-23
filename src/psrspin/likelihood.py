"""Normalized physical state-space plus marginalized linear-component likelihood.

The physical model supplies state dynamics.  The PINT boundary supplies retained
timing-design columns through ``TimingDataset``, psrspin configuration supplies
their proper coefficient covariance, and pinned Discovery supplies standard
measurement noise, Fourier terms, and Woodbury algebra.  One innovation scan
connects these pieces without forming a dense observation covariance.
"""

from collections.abc import Mapping
from typing import Any

import jax.numpy as jnp
import numpy as np

from psrspin.adapters.discovery_linear_model import DiscoveryLinearModel
from psrspin.adapters.discovery_measurement import DiscoveryMeasurementAdapter
from psrspin.observations import TimingMeasurementBlockLayout
from psrspin.statespace import (
    OneComponentTimingModel,
    PreparedKFInputs,
    TwoComponentTimingModel,
    innovation_whiten,
)


class HybridLikelihood:
    r"""Normalized likelihood with disjoint parameter-owning collaborators.

    Let ``C_SS`` be the observation covariance implied by the physical state
    process and Discovery measurement blocks. Let ``T`` and ``Phi`` be the
    combined linear responses and coefficient covariance assembled by the
    Discovery linear-model adapter. This class evaluates the Gaussian marginal

    .. math::

        y \sim \mathcal N(\mu_{\mathrm{SS}},
                           C_{\mathrm{SS}} + T\Phi T^{\mathsf T}).

    A single Kalman scan implicitly whitens the residual and all columns of
    ``T``. Discovery then applies the coefficient-space Woodbury calculation.
    Fixed-width padding remains in the traced arrays but contributes neither a
    data term nor a normalization term; every realized timing row, including
    epoch 0, does contribute.

    The public ``parameter_names`` tuple concatenates the exact physical,
    measurement, and linear-model names. Construction fails if owners overlap
    or if their row and epoch identities disagree.

    Examples
    --------
    Schematic example -- realistic construction first requires a validated
    timing dataset and the three collaborating model objects:

    .. code-block:: python

        likelihood = HybridLikelihood(
            physical_model,
            measurement_adapter,
            measurement_block_layout,
            linear_model,
        )
        theta = {name: parameter_value[name] for name in likelihood.parameter_names}
        log_probability = likelihood(theta)  # scalar normalized log density

    ``log_probability`` is the immediate output. Posterior sampling is a
    downstream use and is not performed by this class.
    """

    _Z_KEY = "__psrspin_private_innovation"
    _WHITENED_DESIGN_MATRIX_KEY = "__psrspin_private_whitened_design_matrix"

    def __init__(
        self,
        physical_model: OneComponentTimingModel | TwoComponentTimingModel,
        measurement_adapter: DiscoveryMeasurementAdapter,
        measurement_block_layout: TimingMeasurementBlockLayout,
        linear_model: DiscoveryLinearModel,
    ):
        """Bind compatible physical, measurement, layout, and linear models.

        Parameters
        ----------
        physical_model
            One- or two-component physical dynamics evaluated on the block
            layout's state-time grid.
        measurement_adapter
            Adapter exposing Discovery's diagonal white-noise and ECORR
            parameterization.
        measurement_block_layout
            Parameter-independent row grouping and padded observation layout.
        linear_model
            Adapter combining Discovery Fourier terms with retained PINT
            timing-model responses and their configured Gaussian coefficient
            covariance.

        Raises
        ------
        ValueError
            If public parameter ownership overlaps, a required fixed physical
            parameter is not physical, row orders differ, or physical epochs do
            not exactly match the block state times.
        """
        self.physical_model = physical_model
        self.measurement_adapter = measurement_adapter
        self.measurement_block_layout = measurement_block_layout
        self.linear_model = linear_model

        self.physical_parameter_names = tuple(sorted(physical_model.PARAMETER_KEYS))
        self.measurement_parameter_names = tuple(measurement_adapter.parameter_names)
        self.linear_model_parameter_names = tuple(linear_model.parameter_names)
        self.parameter_names = (
            self.physical_parameter_names
            + self.measurement_parameter_names
            + self.linear_model_parameter_names
        )
        self.parameter_domains = {
            **getattr(physical_model, "PARAMETER_DOMAINS", {}),
            **getattr(measurement_adapter, "parameter_domains", {}),
        }
        self.required_fixed_parameter_names = tuple(
            sorted(getattr(physical_model, "REQUIRED_FIXED_PARAMETER_KEYS", ()))
        )
        if len(self.parameter_names) != len(set(self.parameter_names)):
            raise ValueError(
                "physical, measurement, and linear-model parameters overlap"
            )
        if not set(self.required_fixed_parameter_names).issubset(
            self.physical_parameter_names
        ):
            raise ValueError(
                "required fixed parameters must belong to the physical model"
            )
        if not np.array_equal(
            measurement_block_layout.row_id, measurement_adapter.row_id
        ) or not np.array_equal(measurement_block_layout.row_id, linear_model.row_id):
            raise ValueError("likelihood components use different timing-row orders")
        if not np.array_equal(
            np.asarray(physical_model.state_times_s),
            np.asarray(measurement_block_layout.state_time_s),
        ):
            raise ValueError("physical-model epochs do not match measurement blocks")

        n_padded = len(measurement_block_layout.row_indices_by_block) * max(
            rows.size for rows in measurement_block_layout.row_indices_by_block
        )
        self._kernel_product = linear_model.make_whitened_kernel_product(
            residual_key=self._Z_KEY,
            design_matrix_key=self._WHITENED_DESIGN_MATRIX_KEY,
            n_padded=n_padded,
        )

    def _partition(self, parameters: Mapping[str, Any]):
        """Split one exact public parameter mapping by owning collaborator.

        Parameters are neither renamed nor defaulted. Missing and unknown keys
        both raise ``ValueError`` before any collaborator is evaluated.

        Examples
        --------
        The internal partition preserves each owner's declared order:

        >>> hybrid = object.__new__(HybridLikelihood)
        >>> hybrid.physical_parameter_names = ("tau",)
        >>> hybrid.measurement_parameter_names = ("efac",)
        >>> hybrid.linear_model_parameter_names = ("gamma",)
        >>> hybrid.parameter_names = ("tau", "efac", "gamma")
        >>> hybrid._partition({"gamma": 4.0, "tau": 2.0, "efac": 1.1})
        ({'tau': 2.0}, {'efac': 1.1}, {'gamma': 4.0})
        """
        expected = set(self.parameter_names)
        actual = set(parameters)
        if actual != expected:
            raise ValueError(
                "hybrid parameters must match exactly: "
                f"missing={sorted(expected - actual)}, "
                f"unknown={sorted(actual - expected)}"
            )
        return (
            {name: parameters[name] for name in self.physical_parameter_names},
            {name: parameters[name] for name in self.measurement_parameter_names},
            {name: parameters[name] for name in self.linear_model_parameter_names},
        )

    def prepare(self, parameters: Mapping[str, Any]):
        """Build block Kalman inputs and the padded linear-response tensor.

        The exact parameter mapping is first partitioned by owner. The physical
        model supplies ``F, Q, B, x0, P0``; the measurement adapter and block
        layout supply ``y, H, R`` and realized dimensions; and the linear model
        supplies row-aligned responses that the layout packs into the same
        blocks.

        Parameters
        ----------
        parameters
            Mapping whose keys must equal ``parameter_names`` exactly.

        Returns
        -------
        tuple
            ``(kf_inputs, design_matrix)``. For ``B`` blocks, maximum block
            width ``M``, ``S`` physical states, and ``K`` latent coefficients,
            ``kf_inputs.y`` has shape ``(B, M)``, ``kf_inputs.H`` has shape
            ``(B, M, S)``, and ``design_matrix`` has shape ``(B, M, K)``.

        Examples
        --------
        Schematic example -- ``likelihood`` and ``theta`` use the complete
        construction shown in the class example:

        .. code-block:: python

            kf_inputs, design_matrix = likelihood.prepare(theta)
            assert design_matrix.shape[:2] == kf_inputs.y.shape
            assert design_matrix.shape[-1] == (
                likelihood.linear_model.n_latent_coefficients
            )

        These arrays are the immediate outputs; whitening and likelihood
        evaluation occur only when the instance is called.
        """
        (
            physical_parameters,
            measurement_parameters,
            linear_model_parameters,
        ) = self._partition(parameters)
        F, Q, B, x0, P0 = self.physical_model.prepare_dynamics(physical_parameters)
        measurement_blocks = self.measurement_block_layout.evaluate(
            self.measurement_adapter.evaluate(measurement_parameters),
            n_states=self.physical_model.N_STATES,
        )
        kf_inputs = PreparedKFInputs(
            y=measurement_blocks.y_padded,
            H=measurement_blocks.H_padded,
            R=measurement_blocks.R_padded,
            F=F,
            B=B,
            Q=Q,
            x0=x0,
            P0=P0,
            obs_dim_by_epoch=measurement_blocks.obs_dim_by_epoch,
        )
        design_matrix = self.measurement_block_layout.pad_row_responses(
            self.linear_model.evaluate_design_matrix(linear_model_parameters)
        )
        return kf_inputs, design_matrix

    def __call__(self, parameters: Mapping[str, Any]):
        r"""Return the normalized marginal log likelihood at one parameter point.

        The Kalman scan returns the innovation-whitened residual ``z``, the
        whitened linear responses, and ``log|C_SS|``. If there are no latent
        linear coefficients, the result is the pure state-space density. With
        latent coefficients, Discovery evaluates the Woodbury quadratic and
        determinant for ``I + (WU) Phi (WU).T``. The final normalization uses
        the number of realized rows, not the padded tensor size.

        Parameters
        ----------
        parameters
            Mapping whose keys must equal ``parameter_names`` exactly. Values
            may be JAX tracers, so this call can be differentiated and JIT
            compiled.

        Returns
        -------
        Any
            Scalar JAX array containing the normalized log likelihood.

        Examples
        --------
        Schematic continuation of the class example:

        .. code-block:: python

            log_probability = likelihood(theta)
            assert log_probability.shape == ()
        """
        kf_inputs, design_matrix = self.prepare(parameters)
        z, whitened_design_matrix, ss_logdet = innovation_whiten(
            kf_inputs, design_matrix
        )
        n_realized = jnp.sum(jnp.asarray(kf_inputs.obs_dim_by_epoch, dtype=jnp.float64))
        normalization = ss_logdet + n_realized * jnp.log(2.0 * jnp.pi)
        if self._kernel_product is None:
            return -0.5 * (jnp.sum(z**2) + normalization)
        woodbury_inputs = {
            **{name: parameters[name] for name in self.linear_model_parameter_names},
            self._Z_KEY: z.reshape(-1),
            self._WHITENED_DESIGN_MATRIX_KEY: whitened_design_matrix.reshape(
                (-1, self.linear_model.n_latent_coefficients)
            ),
        }
        return self._kernel_product(woodbury_inputs) - 0.5 * normalization
