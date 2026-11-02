"""Independent matrix-exponential reference for the two-component model.

The full state is ``(delta_phi_c, delta_phi_s, delta_omega_c,
delta_omega_s)``.  In continuous time its frequency drift is

``d omega_c / dt = -x_s (omega_c - omega_s) / tau + N_c``
``d omega_s / dt = +x_c (omega_c - omega_s) / tau + N_s``,

where ``N_c = omgc_dot + x_s * lag / tau`` and
``N_s = omgc_dot - x_c * lag / tau``. The stochastic angular accelerations
are ``(xi_c / x_c, xi_s / x_s)``, where ``xi_c`` and ``xi_s`` are torques
divided by the total moment of inertia. Their torque-noise intensity
``C_xi`` may contain cross-correlation; the angular-acceleration intensity
is ``diag(1/x_c, 1/x_s) @ C_xi @ diag(1/x_c, 1/x_s)``.

This module deliberately derives the discrete matrices from SciPy matrix
exponentials instead of repeating the production closed forms.
"""

from math import ceil, log2

import numpy as np
from scipy.linalg import expm

_MAX_BASE_INTERVAL = 0.5


def make_two_component_fqb_van_loan_four_state(dts, *, tau, lag, omgc_dot, ratio, C_xi):
    r"""Return full four-state reference ``F``, ``Q``, and ``B`` arrays.

    The state order is
    ``(delta_phi_c, delta_phi_s, delta_omega_c, delta_omega_s)``. For every
    interval, the returned arrays define

    .. math::

        x_{i+1} = F_i x_i + B_i + w_i, \qquad
        w_i \sim \mathcal N(0, Q_i).

    Large intervals are reduced to a base interval no longer than
    ``0.5 * tau``. The base discretization uses matrix exponentials and the
    Van Loan covariance construction; repeated semigroup doubling then reaches
    the requested interval without exponentiating the unstable ``-A.T`` block
    over a large ``dt / tau``.

    Covariance validation shares the production support rule, including its
    roundoff convention at the semidefinite boundary. The reference diffusion
    is formed directly from ``C_xi`` and integrated independently with SciPy.

    Parameters
    ----------
    dts
        One-dimensional non-negative time intervals in seconds.
    tau
        Positive crust--superfluid coupling time in seconds.
    lag
        Signed equilibrium crust-minus-superfluid angular-frequency lag in rad/s.
    omgc_dot
        Common reference angular acceleration in rad/s^2.
    ratio
        Positive inertia ratio ``I_s / I_c``.
    C_xi
        Finite symmetric positive-semidefinite 2-by-2 torque-noise intensity
        in ``(xi_c, xi_s)`` order. Each ``xi`` is its component torque divided
        by the total moment of inertia. Entries have units ``rad^2 s^-3``
        and multiply the Dirac delta in the two-time noise covariance.
        Singular and zero covariances are allowed.

    Returns
    -------
    tuple of numpy.ndarray
        ``F`` and ``Q`` with shape ``(len(dts), 4, 4)``, followed by ``B``
        with shape ``(len(dts), 4)``.

    Examples
    --------
    A zero interval has an exact identity transition and no accumulated drive
    or process covariance:

    >>> F, Q, B = make_two_component_fqb_van_loan_four_state(
    ...     np.array([0.0]),
    ...     tau=2.0,
    ...     lag=0.0,
    ...     omgc_dot=0.0,
    ...     ratio=0.25,
    ...     C_xi=np.zeros((2, 2)),
    ... )
    >>> zero_counts = (int(np.count_nonzero(Q)), int(np.count_nonzero(B)))
    >>> np.array_equal(F[0], np.eye(4)), zero_counts
    (True, (0, 0))
    """
    from psrspin.statespace.models.two_component import torque_covariance_is_valid

    dts = np.asarray(dts, dtype=np.float64)
    if dts.ndim != 1 or not np.all(np.isfinite(dts)) or np.any(dts < 0.0):
        raise ValueError("dts must be a finite one-dimensional non-negative array.")
    if not np.isfinite(tau) or tau <= 0.0:
        raise ValueError("tau must be finite and positive.")
    if not np.isfinite(ratio) or ratio <= 0.0:
        raise ValueError("ratio must be finite and positive.")
    if not np.all(np.isfinite([lag, omgc_dot])):
        raise ValueError("lag and omgc_dot must be finite.")
    C_xi = np.asarray(C_xi, dtype=np.float64)
    if C_xi.shape != (2, 2) or not np.array_equal(C_xi, C_xi.T):
        raise ValueError("C_xi must be a symmetric 2x2 array.")
    if not torque_covariance_is_valid(C_xi):
        raise ValueError("C_xi must be finite and positive semidefinite.")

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
    drive = np.array([0.0, 0.0, tau * omgc_dot + x_s * lag, tau * omgc_dot - x_c * lag])
    inertia_fractions = np.array([x_c, x_s])
    diffusion = np.zeros((4, 4))
    diffusion[2:, 2:] = tau * C_xi / np.outer(inertia_fractions, inertia_fractions)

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
    """Retain the ``(delta_phi_c, delta_omega_c, delta_omega_s)`` marginal.

    The omitted superfluid phase does not drive any retained coordinate in the
    four-state model, so selecting rows and columns ``(0, 2, 3)`` gives the
    closed three-state transition that production constructs independently.
    Leading batch dimensions are preserved.

    Parameters
    ----------
    F, Q
        Full-state transition and process-covariance arrays, with their final
        two axes ordered as the four-state coordinates.
    B
        Full-state drive array with its final axis ordered the same way.

    Returns
    -------
    tuple of numpy.ndarray
        The sliced transition, covariance, and drive arrays.

    Examples
    --------
    >>> F = np.arange(16).reshape(4, 4)
    >>> Q = F + 100
    >>> B = np.arange(4)
    >>> F3, Q3, B3 = project_four_state_to_observed_three_state(F, Q, B)
    >>> F3.tolist()
    [[0, 2, 3], [8, 10, 11], [12, 14, 15]]
    >>> Q3.shape, B3.tolist()
    ((3, 3), [0, 2, 3])
    """
    retained = np.array([0, 2, 3])
    return (
        np.take(np.take(F, retained, axis=-2), retained, axis=-1),
        np.take(np.take(Q, retained, axis=-2), retained, axis=-1),
        np.take(B, retained, axis=-1),
    )


def make_two_component_fqb_van_loan(dts, **parameters):
    """Return the independent three-state reference used to test production.

    This convenience wrapper constructs the four-state Van Loan arrays and
    applies :func:`project_four_state_to_observed_three_state`. ``parameters``
    therefore has the same names and validation rules as
    :func:`make_two_component_fqb_van_loan_four_state`.

    Returns
    -------
    tuple of numpy.ndarray
        ``F`` and ``Q`` with shape ``(len(dts), 3, 3)``, followed by ``B``
        with shape ``(len(dts), 3)``.
    """
    return project_four_state_to_observed_three_state(
        *make_two_component_fqb_van_loan_four_state(dts, **parameters)
    )


def _discretize_scaled_interval(interval, drift, diffusion, drive):
    r"""Discretize one dimensionless affine diffusion interval.

    For the scaled continuous-time model

    .. math::

        dz = (A z + b)\,du + L\,dW, \qquad LL^{\mathsf T}=D,

    ``drift``, ``diffusion``, and ``drive`` are ``A``, ``D``, and ``b``.
    The result is the transition ``F``, accumulated covariance ``Q``, and
    affine offset ``B`` over ``interval``. Intervals above
    ``_MAX_BASE_INTERVAL`` are assembled by repeated exact semigroup doubling.

    This private helper assumes its scalar interval and compatible matrix
    shapes have already been validated by the public caller.

    Examples
    --------
    With zero drift, diffusion 4, and drive 3, an interval of 0.25 accumulates
    covariance 1 and offset 0.75:

    >>> F, Q, B = _discretize_scaled_interval(
    ...     0.25, np.zeros((1, 1)), np.array([[4.0]]), np.array([3.0])
    ... )
    >>> F.tolist(), Q.tolist(), B.tolist()
    ([[1.0]], [[1.0]], [0.75])
    """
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
