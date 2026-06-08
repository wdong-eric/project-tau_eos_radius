"""Caputo fractional-derivative numerical utilities."""

import jax
import jax.numpy as jnp
from jax.scipy.special import gammaln

jax.config.update("jax_enable_x64", True)

__all__ = ["caputo_l1_coefficients", "caputo_l1_matrix"]


def caputo_l1_coefficients(times, order: float):
    """Build nonuniform-grid L1 Caputo interval coefficients.

    The returned matrix ``A`` contains the coefficients
    ``a[n, k]`` multiplying ``x[k + 1] - x[k]`` in the L1 approximation to
    ``D_C^order x(t[n])``. Entries with ``k >= n`` are zero.
    """
    times = _validate_caputo_times(times)
    order = _validate_caputo_order(order)

    dt = times[1:] - times[:-1]
    n_times = int(times.size)
    low_tri_causal = jnp.tril(jnp.ones((n_times, n_times - 1), dtype=bool), k=-1)

    left_distances = jnp.where(
        low_tri_causal, times[:, None] - times[:-1][None, :], 1.0
    )
    right_distances = jnp.where(
        low_tri_causal, times[:, None] - times[1:][None, :], 1.0
    )
    interval_weights = left_distances ** (1.0 - order) - right_distances ** (
        1.0 - order
    )
    scale = jnp.exp(-gammaln(2.0 - order)) / dt[None, :]
    return jnp.where(low_tri_causal, scale * interval_weights, 0.0)


def caputo_l1_matrix(times, order: float):
    """Build the nonuniform-grid L1 Caputo derivative matrix.

    The returned matrix ``W`` satisfies ``W @ values ~= D_C^order values`` at
    the supplied time grid for ``0 < order < 1``. The first row is zero because
    the derivative is not estimated before the first interval.
    """
    interval_coef = caputo_l1_coefficients(times, order)
    n_times = int(times.size)

    W = jnp.zeros((n_times, n_times), dtype=jnp.float64)
    W = W.at[:, :-1].add(-interval_coef)
    W = W.at[:, 1:].add(interval_coef)

    return W


def _validate_caputo_times(times):
    times = jnp.asarray(times, dtype=jnp.float64)
    if times.ndim != 1:
        raise ValueError("times must be a 1D array")
    if times.size < 2:
        raise ValueError("times must contain at least two entries")
    if not jnp.all(jnp.diff(times) > 0.0):
        raise ValueError("times must be strictly increasing")
    return times


def _validate_caputo_order(order: float):
    if not 0.0 < order < 1.0:
        raise ValueError("alpha/order must satisfy 0 < order < 1")
    return order
