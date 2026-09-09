"""Explicit dense covariance reference for the hybrid likelihood.

This route deliberately materializes the state-space observation covariance.
It is a numerical oracle, not the production algorithm.  Only realized timing
rows enter the dense matrix; padded Kalman rows are excluded explicitly.
"""

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import jax.scipy as jsp
import numpy as np

from psrspin.statespace import PreparedKFInputs


@dataclass(frozen=True)
class StateSpaceObservationMoments:
    """Unconditional Gaussian moments in flattened realized-row order.

    Attributes
    ----------
    mean
        One mean per realized observation row, ordered first by epoch and then
        by the row's position within that epoch.
    covariance
        Dense covariance in the same order, including both propagated physical
        state uncertainty and measurement covariance.

    Examples
    --------
    >>> moments = StateSpaceObservationMoments(
    ...     mean=np.array([1.0, -1.0]), covariance=np.eye(2)
    ... )
    >>> moments.mean.shape, moments.covariance.shape
    ((2,), (2, 2))
    """

    mean: Any
    covariance: Any


def _realized_flat_indices(kf_inputs: PreparedKFInputs) -> np.ndarray:
    """Locate realized rows in the epoch-major padded observation array.

    Each epoch contributes its leading ``obs_dim_by_epoch[epoch]`` entries.
    The returned indices address ``kf_inputs.y.reshape(-1)`` and arrays with
    the same first two dimensions.

    Examples
    --------
    >>> from types import SimpleNamespace
    >>> toy = SimpleNamespace(
    ...     y=np.zeros((3, 2)), obs_dim_by_epoch=np.array([1, 2, 1])
    ... )
    >>> _realized_flat_indices(toy).tolist()
    [0, 2, 3, 4]
    """
    max_obs_dim = int(kf_inputs.y.shape[1])
    return np.concatenate(
        [
            epoch * max_obs_dim + np.arange(int(size), dtype=np.int32)
            for epoch, size in enumerate(np.asarray(kf_inputs.obs_dim_by_epoch))
        ]
    )


def materialize_state_space_observation_moments(
    kf_inputs: PreparedKFInputs,
) -> StateSpaceObservationMoments:
    r"""Materialize dense unconditional moments for all realized observations.

    ``x0`` and ``P0`` are the state moments at epoch 0. For later epochs this
    function propagates

    .. math::

        m_i = F_{i-1}m_{i-1} + B_{i-1}, \qquad
        P_i = F_{i-1}P_{i-1}F_{i-1}^{\mathsf T} + Q_{i-1}.

    Cross-epoch covariances are propagated from these *unconditional* state
    covariances. They are not Kalman-filtered covariances. The observation
    blocks are then

    .. math::

        C_{ij} = H_i P_{ij} H_j^{\mathsf T} + \delta_{ij} R_i.

    Fixed-width padded channels are removed from both the returned mean and
    covariance. The observed values in ``kf_inputs.y`` do not enter these
    moments.

    Parameters
    ----------
    kf_inputs
        Canonical padded state-space arrays. ``F``, ``B``, and ``Q`` describe
        the transitions between successive observation epochs.

    Returns
    -------
    StateSpaceObservationMoments
        Mean of shape ``(n_realized,)`` and covariance of shape
        ``(n_realized, n_realized)``.

    Examples
    --------
    A one-state process starts at mean 2 and variance 0.5, then acquires unit
    process variance before its second observation:

    >>> toy = PreparedKFInputs(
    ...     y=jnp.zeros((2, 1)),
    ...     H=jnp.ones((2, 1, 1)),
    ...     R=0.25 * jnp.ones((2, 1, 1)),
    ...     F=jnp.ones((1, 1, 1)),
    ...     B=jnp.zeros((1, 1)),
    ...     Q=jnp.ones((1, 1, 1)),
    ...     x0=jnp.array([2.0]),
    ...     P0=jnp.array([[0.5]]),
    ...     obs_dim_by_epoch=np.array([1, 1], dtype=np.int32),
    ... )
    >>> moments = materialize_state_space_observation_moments(toy)
    >>> np.asarray(moments.mean).tolist()
    [2.0, 2.0]
    >>> np.asarray(moments.covariance).tolist()
    [[0.75, 0.5], [0.5, 1.75]]
    """
    Fs = jnp.asarray(kf_inputs.F, dtype=jnp.float64)
    Bs = jnp.asarray(kf_inputs.B, dtype=jnp.float64)
    Qs = jnp.asarray(kf_inputs.Q, dtype=jnp.float64)
    Hs = jnp.asarray(kf_inputs.H, dtype=jnp.float64)
    Rs = jnp.asarray(kf_inputs.R, dtype=jnp.float64)
    x0 = jnp.asarray(kf_inputs.x0, dtype=jnp.float64)
    P0 = jnp.asarray(kf_inputs.P0, dtype=jnp.float64)

    def predict_moments(carry, inputs):
        """Propagate unconditional state moments through one interval."""
        mean, covariance = carry
        F, B, Q = inputs
        mean = F @ mean + B
        covariance = F @ covariance @ F.T + Q
        return (mean, covariance), (mean, covariance)

    _, (propagated_means, propagated_covariances) = jax.lax.scan(
        predict_moments,
        (x0, P0),
        (Fs, Bs, Qs),
    )
    state_means = jnp.concatenate((x0[None, :], propagated_means), axis=0)
    state_covariances = jnp.concatenate(
        (P0[None, :, :], propagated_covariances), axis=0
    )
    observation_mean = jax.vmap(lambda H, mean: H @ mean)(Hs, state_means)

    n_epochs, max_obs_dim = Hs.shape[:2]
    observation_covariance = jnp.zeros(
        (n_epochs, max_obs_dim, n_epochs, max_obs_dim), dtype=jnp.float64
    )

    def fill_column(j, covariance):
        """Fill covariance blocks involving observation epoch ``j``."""
        H_j = Hs[j]
        state_cross = state_covariances[j]
        covariance = covariance.at[j, :, j, :].set(H_j @ state_cross @ H_j.T + Rs[j])

        def fill_later_row(i, carry):
            """Propagate the epoch-``j`` cross-covariance toward epoch ``i``."""

            def update(value):
                """Write one cross-epoch block when ``i`` is later than ``j``."""
                covariance_inner, state_cross_inner = value
                state_cross_inner = Fs[i - 1] @ state_cross_inner
                block = Hs[i] @ state_cross_inner @ H_j.T
                covariance_inner = covariance_inner.at[i, :, j, :].set(block)
                covariance_inner = covariance_inner.at[j, :, i, :].set(block.T)
                return covariance_inner, state_cross_inner

            return jax.lax.cond(i > j, update, lambda value: value, carry)

        covariance, _ = jax.lax.fori_loop(
            0, n_epochs, fill_later_row, (covariance, state_cross)
        )
        return covariance

    observation_covariance = jax.lax.fori_loop(
        0, n_epochs, fill_column, observation_covariance
    )
    indices = jnp.asarray(_realized_flat_indices(kf_inputs))
    flat_size = int(n_epochs * max_obs_dim)
    flat_covariance = observation_covariance.reshape((flat_size, flat_size))
    return StateSpaceObservationMoments(
        mean=observation_mean.reshape(-1)[indices],
        covariance=flat_covariance[indices[:, None], indices[None, :]],
    )


def dense_hybrid_loglike(
    kf_inputs: PreparedKFInputs,
    design_matrix: Any,
    coefficient_covariance: Any,
    *,
    flat_design_matrix: Any | None = None,
):
    r"""Evaluate the dense hybrid log likelihood by dense Cholesky.

    This reference route forms the realized-row covariance

    .. math::

        C = C_{\mathrm{SS}} + T\Phi T^{\mathsf T},

    where ``C_SS`` is produced by
    :func:`materialize_state_space_observation_moments`, ``T`` is the realized
    part of ``design_matrix``, and ``Phi`` is ``coefficient_covariance``.

    If ``flat_design_matrix`` supplies a full-column-rank matrix ``M`` with
    ``q`` columns, this function analytically integrates its coefficients under
    an improper flat prior. For ``e = y - mean``, define

    .. math::

        A = M^{\mathsf T} C^{-1} M, \qquad
        b = M^{\mathsf T} C^{-1} e.

    The resulting log likelihood is

    .. math::

        -\frac{1}{2}\left[
        e^{\mathsf T} C^{-1} e - b^{\mathsf T} A^{-1} b
        + \log|C| + \log|A| + (n-q)\log(2\pi)
        \right].

    This value is defined relative to the Lebesgue measure of the declared flat
    coefficient coordinates; its absolute normalization therefore contains an
    arbitrary improper-prior constant. Padded rows never enter the dense
    Cholesky, flat marginalization, or normalization.

    This deliberately expensive calculation is a numerical oracle for the
    innovation-whitened production likelihood, not a selectable production
    backend.

    Parameters
    ----------
    kf_inputs
        Padded state-space inputs whose leading rows are marked realized by
        ``obs_dim_by_epoch``.
    design_matrix
        Padded linear responses with shape
        ``(n_epochs, max_obs_dim, n_design_coeffs)``.
    coefficient_covariance
        Gaussian coefficient covariance with shape
        ``(n_design_coeffs, n_design_coeffs)``. An empty ``(0, 0)``
        array selects the pure state-space case.
    flat_design_matrix
        Padded responses with shape
        ``(n_epochs, max_obs_dim, n_flat_coeffs)``. The realized rows must have
        full column rank. ``None`` selects no improper-flat coefficients.

    Returns
    -------
    Any
        Scalar JAX array containing the normalized Gaussian log likelihood when
        no flat columns are supplied, or the flat-marginalized log likelihood
        relative to the declared coefficient measure otherwise.

    Examples
    --------
    Two independent unit-variance observations at zero have log density
    ``-log(2*pi)``:

    >>> toy = PreparedKFInputs(
    ...     y=jnp.zeros((2, 1)),
    ...     H=jnp.ones((2, 1, 1)),
    ...     R=jnp.ones((2, 1, 1)),
    ...     F=jnp.ones((1, 1, 1)),
    ...     B=jnp.zeros((1, 1)),
    ...     Q=jnp.zeros((1, 1, 1)),
    ...     x0=jnp.zeros(1),
    ...     P0=jnp.zeros((1, 1)),
    ...     obs_dim_by_epoch=np.array([1, 1], dtype=np.int32),
    ... )
    >>> value = dense_hybrid_loglike(
    ...     toy, jnp.empty((2, 1, 0)), jnp.empty((0, 0))
    ... )
    >>> round(float(value), 6)
    -1.837877

    Marginalizing a common offset under a unit-density flat prior gives a value
    defined relative to that offset coordinate:

    >>> flat_value = dense_hybrid_loglike(
    ...     toy,
    ...     jnp.empty((2, 1, 0)),
    ...     jnp.empty((0, 0)),
    ...     flat_design_matrix=jnp.ones((2, 1, 1)),
    ... )
    >>> round(float(flat_value), 6)
    -1.265512
    """
    design_matrix = jnp.asarray(design_matrix, dtype=jnp.float64)
    coefficient_covariance = jnp.asarray(coefficient_covariance, dtype=jnp.float64)
    if design_matrix.ndim != 3 or design_matrix.shape[:2] != kf_inputs.y.shape:
        raise ValueError(
            "design_matrix must have shape (n_epochs, max_obs_dim, n_design_coeffs)"
        )
    n_design_coeffs = design_matrix.shape[-1]
    if coefficient_covariance.shape != (
        n_design_coeffs,
        n_design_coeffs,
    ):
        raise ValueError(
            "coefficient_covariance must have shape "
            f"({n_design_coeffs}, {n_design_coeffs})"
        )
    if flat_design_matrix is None:
        flat_design_matrix = jnp.empty((*kf_inputs.y.shape, 0), dtype=jnp.float64)
    else:
        flat_design_matrix = jnp.asarray(flat_design_matrix, dtype=jnp.float64)
    if (
        flat_design_matrix.ndim != 3
        or flat_design_matrix.shape[:2] != kf_inputs.y.shape
    ):
        raise ValueError(
            "flat_design_matrix must have shape (n_epochs, max_obs_dim, n_flat_coeffs)"
        )

    indices = jnp.asarray(_realized_flat_indices(kf_inputs))
    moments = materialize_state_space_observation_moments(kf_inputs)
    residual = jnp.asarray(kf_inputs.y, dtype=jnp.float64).reshape(-1)[indices]
    residual = residual - moments.mean
    n_padded = design_matrix.shape[0] * design_matrix.shape[1]
    realized_design_matrix = design_matrix.reshape((n_padded, n_design_coeffs))[indices]
    covariance = (
        moments.covariance
        + realized_design_matrix @ coefficient_covariance @ realized_design_matrix.T
    )

    n_flat = flat_design_matrix.shape[-1]
    realized_flat_design = flat_design_matrix.reshape((n_padded, n_flat))[indices]

    chol = jnp.linalg.cholesky(covariance)
    logdet = 2.0 * jnp.sum(jnp.log(jnp.diag(chol)))

    whitened_r = jsp.linalg.solve_triangular(chol, residual, lower=True)
    if n_flat == 0:
        quadratic = whitened_r @ whitened_r
        logdet_flat: float | jax.Array = 0.0
    else:
        whitened_flat_design = jsp.linalg.solve_triangular(
            chol, realized_flat_design, lower=True
        )
        # equilibrate the polynomial columns
        scales = jnp.linalg.norm(whitened_flat_design, axis=0)
        whitened_flat_design_scaled = whitened_flat_design / scales
        scaled_flat_chol = jnp.linalg.cholesky(
            whitened_flat_design_scaled.T @ whitened_flat_design_scaled
        )
        normal_projection = jsp.linalg.solve_triangular(
            scaled_flat_chol, whitened_flat_design_scaled.T @ whitened_r, lower=True
        )
        quadratic = whitened_r @ whitened_r - normal_projection @ normal_projection
        # Recover log|D^T D| after the column scaling.
        logdet_flat = 2.0 * jnp.sum(jnp.log(scales)) + 2.0 * jnp.sum(
            jnp.log(jnp.diag(scaled_flat_chol))
        )
    normalizer = (residual.size - n_flat) * jnp.log(2.0 * jnp.pi)

    return -0.5 * (quadratic + logdet + logdet_flat + normalizer)
