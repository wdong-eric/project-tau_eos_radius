"""Combined physical state-space and marginalized linear-component likelihood."""

from collections.abc import Mapping
from typing import Any

import jax.numpy as jnp
import numpy as np

from timkf.adapters.discovery import DiscoveryMeasurementAdapter
from timkf.adapters.discovery_linear_model import DiscoveryLinearModel
from timkf.kalman import PreparedKFInputs
from timkf.kalman.whitening import innovation_whiten
from timkf.models import OneComponentTimingModel, TwoComponentTimingModel
from timkf.observations import TimingMeasurementBlockLayout


class HybridLikelihood:
    """Normalized likelihood with disjoint parameter-owning collaborators."""

    _Z_KEY = "__timkf_private_innovation"
    _WHITENED_DESIGN_MATRIX_KEY = "__timkf_private_whitened_design_matrix"

    def __init__(
        self,
        physical_model: OneComponentTimingModel | TwoComponentTimingModel,
        measurement_adapter: DiscoveryMeasurementAdapter,
        measurement_block_layout: TimingMeasurementBlockLayout,
        linear_model: DiscoveryLinearModel,
    ):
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
        """Build the block KF inputs and padded linear-model design matrix."""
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
