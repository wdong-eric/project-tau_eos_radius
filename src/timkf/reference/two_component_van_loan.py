"""Independent matrix-exponential reference for the two-component model.

The full state is ``(delta_phi_c, delta_phi_s, delta_omega_c,
delta_omega_s)``.  In continuous time its frequency drift is

``d omega_c / dt = -x_s (omega_c - omega_s) / tau + N_c``
``d omega_s / dt = +x_c (omega_c - omega_s) / tau + N_s``,

where ``N_c = d_omgc_dot + x_s * lag / tau`` and
``N_s = d_omgc_dot - x_c * lag / tau``.  Independent crust and superfluid
torque noises have intensities ``Q_xic / x_c**2`` and ``Q_xis / x_s**2``.

This module deliberately derives the discrete matrices from SciPy matrix
exponentials instead of repeating the production closed forms.
"""

from math import ceil, log2

import numpy as np
from scipy.linalg import expm

_MAX_BASE_INTERVAL = 0.5


def make_two_component_fqb_van_loan_four_state(
    dts,
    *,
    tau,
    lag,
    d_omgc_dot,
    ratio,
    Q_xitot,
    p_xic,
):
    """Return full four-state reference ``F``, ``Q``, and ``B`` arrays.

    Large intervals are reduced to a base interval no longer than
    ``0.5 * tau``. The base discretization uses matrix exponentials and the
    Van Loan covariance construction; repeated semigroup doubling then reaches
    the requested interval without exponentiating the unstable ``-A.T`` block
    over a large ``dt / tau``.
    """
    dts = np.asarray(dts, dtype=np.float64)
    if dts.ndim != 1 or not np.all(np.isfinite(dts)) or np.any(dts < 0.0):
        raise ValueError("dts must be a finite one-dimensional non-negative array.")
    if not np.isfinite(tau) or tau <= 0.0:
        raise ValueError("tau must be finite and positive.")
    if not np.isfinite(ratio) or ratio <= 0.0:
        raise ValueError("ratio must be finite and positive.")
    if not np.all(np.isfinite([lag, d_omgc_dot])):
        raise ValueError("lag and d_omgc_dot must be finite.")
    if not np.isfinite(Q_xitot) or Q_xitot < 0.0:
        raise ValueError("Q_xitot must be finite and non-negative.")
    if not np.isfinite(p_xic) or not 0.0 <= p_xic <= 1.0:
        raise ValueError("p_xic must lie in [0, 1].")

    x_c = 1.0 / (1.0 + ratio)
    x_s = ratio / (1.0 + ratio)

    # Use u = t / tau and z = (phi_c/tau, phi_s/tau, omega_c, omega_s),
    # so the matrix exponentials contain only dimensionless order-unity terms.
    drift = np.array(
        [
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, -x_s, x_s],
            [0.0, 0.0, x_c, -x_c],
        ]
    )
    drive = np.array(
        [
            0.0,
            0.0,
            tau * d_omgc_dot + x_s * lag,
            tau * d_omgc_dot - x_c * lag,
        ]
    )
    Q_xic = Q_xitot * p_xic
    Q_xis = Q_xitot * (1.0 - p_xic)
    diffusion = np.diag([0.0, 0.0, tau * Q_xic / x_c**2, tau * Q_xis / x_s**2])

    state_scale = np.diag([tau, tau, 1.0, 1.0])
    state_scale_inv = np.diag([1.0 / tau, 1.0 / tau, 1.0, 1.0])
    transitions = []
    covariances = []
    offsets = []
    for dt in dts:
        F_scaled, Q_scaled, B_scaled = _discretize_scaled_interval(
            dt / tau, drift, diffusion, drive
        )
        transitions.append(state_scale @ F_scaled @ state_scale_inv)
        covariance = state_scale @ Q_scaled @ state_scale
        covariances.append(0.5 * (covariance + covariance.T))
        offsets.append(state_scale @ B_scaled)

    return (
        np.asarray(transitions, dtype=np.float64).reshape((-1, 4, 4)),
        np.asarray(covariances, dtype=np.float64).reshape((-1, 4, 4)),
        np.asarray(offsets, dtype=np.float64).reshape((-1, 4)),
    )


def project_four_state_to_observed_three_state(F, Q, B):
    """Project the full state onto ``(phi_c, omega_c, omega_s)``."""
    retained = np.array([0, 2, 3])
    return (
        np.take(np.take(F, retained, axis=-2), retained, axis=-1),
        np.take(np.take(Q, retained, axis=-2), retained, axis=-1),
        np.take(B, retained, axis=-1),
    )


def make_two_component_fqb_van_loan(dts, **parameters):
    """Return the reduced three-state marginal used by production."""
    return project_four_state_to_observed_three_state(
        *make_two_component_fqb_van_loan_four_state(dts, **parameters)
    )


def _discretize_scaled_interval(interval, drift, diffusion, drive):
    dimension = drift.shape[0]
    if interval == 0.0:
        return (
            np.eye(dimension),
            np.zeros((dimension, dimension)),
            np.zeros(dimension),
        )

    doublings = max(0, ceil(log2(interval / _MAX_BASE_INTERVAL)))
    base_interval = interval / (2**doublings)

    van_loan = np.zeros((2 * dimension, 2 * dimension))
    van_loan[:dimension, :dimension] = drift
    van_loan[:dimension, dimension:] = diffusion
    van_loan[dimension:, dimension:] = -drift.T
    van_loan_exp = expm(van_loan * base_interval)
    F = van_loan_exp[:dimension, :dimension]
    Q = van_loan_exp[:dimension, dimension:] @ F.T

    affine = np.zeros((dimension + 1, dimension + 1))
    affine[:dimension, :dimension] = drift
    affine[:dimension, dimension] = drive
    affine_exp = expm(affine * base_interval)
    B = affine_exp[:dimension, dimension]

    Q = 0.5 * (Q + Q.T)
    for _ in range(doublings):
        B = F @ B + B
        Q = Q + F @ Q @ F.T
        F = F @ F
        Q = 0.5 * (Q + Q.T)
    return F, Q, B
