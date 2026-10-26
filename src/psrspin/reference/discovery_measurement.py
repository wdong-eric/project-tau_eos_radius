"""Dense reference constructions for Discovery measurement covariance."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np

from psrspin.observations.measurement_noise import (
    DiscoveryMeasurementAdapter,
    DiscoveryMeasurementEvaluation,
)


def materialize_ecorr_support_matrix_oracle(
    adapter: DiscoveryMeasurementAdapter,
) -> np.ndarray:
    """Materialize the dense binary ECORR support matrix for comparison."""
    support_matrix = np.zeros(
        (adapter.n_rows, len(adapter.ecorr_support_rows)), dtype=np.float64
    )
    for column, rows in enumerate(adapter.ecorr_support_rows):
        support_matrix[rows, column] = 1.0
    return support_matrix


def materialize_flat_covariance_oracle(
    adapter: DiscoveryMeasurementAdapter,
    evaluation: DiscoveryMeasurementEvaluation,
) -> Any:
    r"""Materialize ``diag(d) + U diag(j) U.T`` in dataset row order.

    This explicit dense matrix is a correctness oracle. Production Kalman
    evaluation assembles the same diagonal and ECORR terms directly in compact
    measurement blocks.

    Examples
    --------
    >>> adapter = DiscoveryMeasurementAdapter(
    ...     parameter_names=("J1234+5678_be_A_log10_ecorr",),
    ...     discovery_quantization_toa_s=np.array([2.0, 2.2]),
    ...     ecorr_support_rows=(np.array([0, 1]),),
    ...     _measurement_noise=None,
    ...     ecorr_parameter_names=("J1234+5678_be_A_log10_ecorr",),
    ...     ecorr_selection_index_by_support=np.array([0], dtype=np.int64),
    ... )
    >>> evaluation = DiscoveryMeasurementEvaluation(
    ...     np.array([1.0, 4.0]), np.array([0.25])
    ... )
    >>> np.asarray(materialize_flat_covariance_oracle(adapter, evaluation)).tolist()
    [[1.25, 0.25], [0.25, 4.25]]
    """
    covariance = jnp.diag(evaluation.diagonal_variance_s2)
    for coefficient, rows in enumerate(adapter.ecorr_support_rows):
        indices = jnp.asarray(rows)
        covariance = covariance.at[indices[:, None], indices[None, :]].add(
            evaluation.ecorr_coefficient_variance_s2[coefficient]
        )
    return covariance


def validate_discovery_measurement_covariance(
    adapter: DiscoveryMeasurementAdapter,
    evaluation: DiscoveryMeasurementEvaluation,
) -> None:
    """Eagerly validate Discovery terms and their dense covariance oracle."""
    diagonal = np.asarray(evaluation.diagonal_variance_s2, dtype=np.float64)
    coefficient_variance = np.asarray(
        evaluation.ecorr_coefficient_variance_s2, dtype=np.float64
    )
    flat_covariance = np.asarray(
        materialize_flat_covariance_oracle(adapter, evaluation), dtype=np.float64
    )
    if (
        not np.all(np.isfinite(diagonal))
        or np.any(diagonal <= 0)
        or not np.all(np.isfinite(coefficient_variance))
        or np.any(coefficient_variance < 0)
        or not np.all(np.isfinite(flat_covariance))
    ):
        raise ValueError("Discovery measurement covariance terms are invalid")
    if not np.array_equal(flat_covariance, flat_covariance.T):
        raise ValueError("Discovery measurement covariance is not exactly symmetric")
    try:
        np.linalg.cholesky(flat_covariance)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Discovery measurement covariance is not SPD") from exc


__all__ = [
    "materialize_ecorr_support_matrix_oracle",
    "materialize_flat_covariance_oracle",
    "validate_discovery_measurement_covariance",
]
