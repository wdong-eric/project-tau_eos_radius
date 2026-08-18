"""Canonical residual simulation through the configured hybrid likelihood."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from psrspin.likelihood import HybridLikelihood


@dataclass
class HybridResidualSimulation:
    """One draw in the row coordinates of a ``HybridLikelihood``."""

    row_id: np.ndarray
    residual_s: np.ndarray
    physical_state_by_block: np.ndarray
    physical_residual_s: np.ndarray
    linear_component_residual_s: np.ndarray
    measurement_noise_s: np.ndarray
    latent_coefficients: np.ndarray


def _draw_gaussian(rng: np.random.Generator, covariance, *, name: str) -> np.ndarray:
    covariance = np.asarray(covariance, dtype=np.float64)
    if covariance.ndim != 2 or covariance.shape[0] != covariance.shape[1]:
        raise ValueError(f"{name} must be a square matrix")
    if not np.all(np.isfinite(covariance)):
        raise ValueError(f"{name} must be finite")
    if covariance.size == 0:
        return np.empty(0, dtype=np.float64)

    scale = max(float(np.max(np.abs(covariance))), np.finfo(np.float64).tiny)
    tolerance = 64.0 * np.finfo(np.float64).eps * max(1, covariance.shape[0]) * scale
    asymmetry = float(np.max(np.abs(covariance - covariance.T)))
    if asymmetry > tolerance:
        raise ValueError(f"{name} must be symmetric")

    covariance = 0.5 * (covariance + covariance.T)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    if float(eigenvalues[0]) < -tolerance:
        raise ValueError(f"{name} must be positive semidefinite")
    # Only eigenvalues within the explicit roundoff bound reach this projection.
    eigenvalues = np.where(eigenvalues < 0.0, 0.0, eigenvalues)
    return eigenvectors @ (np.sqrt(eigenvalues) * rng.standard_normal(eigenvalues.size))


def simulate_hybrid_residuals(
    likelihood: HybridLikelihood,
    parameters: Mapping[str, Any],
    *,
    seed: int,
) -> HybridResidualSimulation:
    """Draw physical, linear-component, and measurement residuals by row ID."""

    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise TypeError("seed must be an integer")
    rng = np.random.default_rng(int(seed))
    kf_inputs, design_matrix = likelihood.prepare(parameters)

    F = np.asarray(kf_inputs.F, dtype=np.float64)
    Q = np.asarray(kf_inputs.Q, dtype=np.float64)
    B = np.asarray(kf_inputs.B, dtype=np.float64)
    x0 = np.asarray(kf_inputs.x0, dtype=np.float64)
    P0 = np.asarray(kf_inputs.P0, dtype=np.float64)
    H = np.asarray(kf_inputs.H, dtype=np.float64)
    R = np.asarray(kf_inputs.R, dtype=np.float64)
    design_matrix = np.asarray(design_matrix, dtype=np.float64)
    rows_by_block = likelihood.measurement_block_layout.row_indices_by_block
    n_blocks = len(rows_by_block)
    n_states = x0.size
    if P0.shape != (n_states, n_states) or not np.array_equal(P0, np.zeros_like(P0)):
        raise ValueError("canonical residual simulation requires exact P0=0")
    if not np.all(np.isfinite(x0)):
        raise ValueError("KF input x0 must be finite")

    n_rows = likelihood.measurement_block_layout.n_rows

    physical_states_by_block = np.empty((n_blocks, n_states), dtype=np.float64)
    physical_states_by_block[0] = x0
    for block in range(1, n_blocks):
        process_noise = _draw_gaussian(
            rng,
            Q[block - 1],
            name=f"process covariance for block {block}",
        )
        physical_states_by_block[block] = (
            F[block - 1] @ physical_states_by_block[block - 1]
            + B[block - 1]
            + process_noise
        )

    linear_model_parameters = {
        name: parameters[name] for name in likelihood.linear_model_parameter_names
    }
    coefficient_covariance = likelihood.linear_model.evaluate_coefficient_covariance(
        linear_model_parameters
    )
    coefficients = _draw_gaussian(
        rng,
        coefficient_covariance,
        name="linear-model coefficient covariance",
    )

    physical_residual = np.empty(n_rows, dtype=np.float64)
    linear_component = np.empty(n_rows, dtype=np.float64)
    measurement_noise = np.empty(n_rows, dtype=np.float64)
    for block, rows in enumerate(rows_by_block):
        size = rows.size
        physical_residual[rows] = H[block, :size] @ physical_states_by_block[block]
        linear_component[rows] = design_matrix[block, :size] @ coefficients
        measurement_noise[rows] = _draw_gaussian(
            rng,
            R[block, :size, :size],
            name=f"measurement covariance for block {block}",
        )

    residual = physical_residual + linear_component + measurement_noise
    return HybridResidualSimulation(
        row_id=likelihood.measurement_block_layout.row_id,
        residual_s=residual,
        physical_state_by_block=physical_states_by_block,
        physical_residual_s=physical_residual,
        linear_component_residual_s=linear_component,
        measurement_noise_s=measurement_noise,
        latent_coefficients=coefficients,
    )
