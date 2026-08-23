"""Fixed-linearization residual simulation from an assembled hybrid model.

The simulator draws the physical process, marginalized linear coefficients, and
Discovery measurement noise in the exact row coordinates used by the
likelihood. It returns residual arrays; it does not write or perturb native TOAs.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from psrspin.likelihood import HybridLikelihood


@dataclass
class HybridResidualSimulation:
    """One decomposed draw in the row coordinates of a hybrid likelihood.

    Attributes
    ----------
    residual_s
        Total simulated timing residual in seconds.
    physical_state_by_block
        Physical state at each measurement block, beginning with the exactly
        conditioned initial state ``x0``.
    physical_residual_s
        Row-aligned response of the physical state, ``H_i x_i``, in seconds.
    linear_component_residual_s
        Row-aligned response of the sampled latent coefficients, in seconds.
    measurement_noise_s
        Row-aligned Gaussian draw from each realized measurement block ``R_i``.
    latent_coefficients
        One draw from the linear model's full coefficient covariance.

    Notes
    -----
    The three residual components sum elementwise to ``residual_s``. This
    decomposition is an immediate simulator output, not a posterior separation
    inferred from data.
    """

    residual_s: np.ndarray
    physical_state_by_block: np.ndarray
    physical_residual_s: np.ndarray
    linear_component_residual_s: np.ndarray
    measurement_noise_s: np.ndarray
    latent_coefficients: np.ndarray


def _draw_zero_mean_gaussian(
    rng: np.random.Generator, covariance, *, name: str
) -> np.ndarray:
    """Draw a zero-mean Gaussian, delegating covariance checks to np.random.multivariate_normal."""
    covariance = np.asarray(covariance, dtype=np.float64)
    if covariance.shape == (0, 0):
        return np.empty(0, dtype=np.float64)
    try:
        return rng.multivariate_normal(
            mean=np.zeros(covariance.shape[0], dtype=np.float64),
            cov=covariance,
            check_valid="raise",
        )
    except ValueError as exc:
        raise ValueError(f"Invalid covariance matrix for {name}: {exc}") from exc


def simulate_hybrid_residuals(
    likelihood: HybridLikelihood,
    parameters: Mapping[str, Any],
    *,
    seed: int,
) -> HybridResidualSimulation:
    """Draw physical, linear-component, and measurement residuals by row position.

    ``likelihood.prepare(parameters)`` fixes the block geometry and all model
    matrices. The simulator then performs three independent draws from one
    NumPy generator:

    1. propagate the exactly conditioned ``x0`` through ``F_i`` and ``B_i``,
       drawing process noise from each ``Q_i``;
    2. draw the full latent coefficient vector and apply the padded linear
       responses; and
    3. draw measurement noise from every realized full ``R_i`` block, retaining
       within-block ECORR covariance.

    The residual values already stored in the timing dataset do not enter the
    draw: ``kf_inputs.y`` is deliberately unused. Times, observing frequencies,
    uncertainties, backend groupings, and other fixed design information still
    enter through the prepared model.

    Parameters
    ----------
    likelihood
        Fully assembled hybrid likelihood whose collaborators define the
        physical, linear, and measurement distributions.
    parameters
        Exact likelihood-coordinate parameter mapping used to prepare all
        matrices and coefficient covariances.
    seed
        Non-negative integer seed accepted by ``numpy.random.default_rng``.
        Booleans are rejected even though ``bool`` subclasses ``int``.

    Returns
    -------
    HybridResidualSimulation
        Total and component residuals in the observation model's canonical
        positional order, together with physical states and latent coefficients.

    Raises
    ------
    TypeError
        If ``seed`` is not an integer.
    ValueError
        If the integer seed is invalid for ``numpy.random.default_rng``, ``P0``
        is not exactly zero, ``x0`` is non-finite, or NumPy rejects a sampled
        covariance.

    Examples
    --------
    Schematic example -- constructing ``likelihood`` requires a canonical
    timing dataset and its physical and Discovery collaborators:

    .. code-block:: python

        simulation = simulate_hybrid_residuals(likelihood, theta, seed=314)
        np.testing.assert_allclose(
            simulation.residual_s,
            simulation.physical_residual_s
            + simulation.linear_component_residual_s
            + simulation.measurement_noise_s,
        )

        replay = simulate_hybrid_residuals(likelihood, theta, seed=314)
        assert np.array_equal(replay.residual_s, simulation.residual_s)

    The returned residuals are the immediate output. Converting them into TOAs
    or fitting a posterior is a separate downstream operation.
    """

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
    rows_by_block = likelihood.observation_model.row_indices_by_block
    n_blocks = len(rows_by_block)
    n_states = x0.size
    if P0.shape != (n_states, n_states) or not np.array_equal(P0, np.zeros_like(P0)):
        raise ValueError("canonical residual simulation requires exact P0=0")
    if not np.all(np.isfinite(x0)):
        raise ValueError("KF input x0 must be finite")

    n_rows = likelihood.observation_model.n_rows

    physical_states_by_block = np.empty((n_blocks, n_states), dtype=np.float64)
    physical_states_by_block[0] = x0
    for block in range(1, n_blocks):
        process_noise = _draw_zero_mean_gaussian(
            rng, Q[block - 1], name=f"process covariance for block {block}"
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
    coefficients = _draw_zero_mean_gaussian(
        rng, coefficient_covariance, name="linear-model coefficient covariance"
    )

    physical_residual = np.empty(n_rows, dtype=np.float64)
    linear_component = np.empty(n_rows, dtype=np.float64)
    measurement_noise = np.empty(n_rows, dtype=np.float64)
    for block, rows in enumerate(rows_by_block):
        size = rows.size
        physical_residual[rows] = H[block, :size] @ physical_states_by_block[block]
        linear_component[rows] = design_matrix[block, :size] @ coefficients
        measurement_noise[rows] = _draw_zero_mean_gaussian(
            rng,
            R[block, :size, :size],
            name=f"measurement covariance for block {block}",
        )

    residual = physical_residual + linear_component + measurement_noise
    return HybridResidualSimulation(
        residual_s=residual,
        physical_state_by_block=physical_states_by_block,
        physical_residual_s=physical_residual,
        linear_component_residual_s=linear_component,
        measurement_noise_s=measurement_noise,
        latent_coefficients=coefficients,
    )
