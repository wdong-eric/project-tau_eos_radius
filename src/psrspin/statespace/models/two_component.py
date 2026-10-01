"""JAX dynamics for the reduced three-state two-component timing model.

The explicit builders support ``(delta_phi_c, delta_omega_c, delta_omega_s)``
and ``(delta_phi_c, delta_omega_c, a)``, where
``a = x_s * (lag_eq - delta_omega_c + delta_omega_s)``. Initial departure priors
refer to the same physical ``delta_lag_0`` in either coordinate system.
Standard timing noise and observation terms live outside this physical model.
"""

from typing import NamedTuple

import jax.numpy as jnp

from .._shapes import (
    MatrixSxS,
    MatrixSxSByTransition,
    Scalar,
    ScalarByTransition,
    VectorS,
    VectorSByTransition,
)


class TwoComponentParamSet(NamedTuple):
    """Canonical two-component inertia and torque-noise parameterization."""

    tau: Scalar
    ratio: Scalar
    Q_c: Scalar
    Q_xitot: Scalar

    @property
    def x_c(self) -> Scalar:
        return 1.0 / (1.0 + self.ratio)

    @property
    def x_s(self) -> Scalar:
        return self.ratio / (1.0 + self.ratio)

    @property
    def Q_xic(self) -> Scalar:
        return self.Q_c * self.x_c**2

    @property
    def Q_xis(self) -> Scalar:
        return self.Q_xitot - self.Q_xic


dtype = jnp.float64
TAYLOR_THRESHOLD = 1.0e-3


def make_KFmats_FQB_phic_omgc_xsdlag(
    dts: ScalarByTransition,
    tau: Scalar,
    ratio: Scalar,
    Q_xitot: Scalar,
    Q_c: Scalar,
    omgc_dot: Scalar,
) -> tuple[MatrixSxSByTransition, MatrixSxSByTransition, VectorSByTransition]:
    """Build ``F``, ``Q``, and ``B`` for state `(phic, omgc, xsdlag)` from total-inertia-normalized torque noise."""
    params = TwoComponentParamSet(tau=tau, ratio=ratio, Q_xitot=Q_xitot, Q_c=Q_c)
    dts = jnp.asarray(dts, dtype=dtype)
    tau = jnp.asarray(tau, dtype=dtype)
    u = dts / tau
    decay, relaxation, integrated_relaxation = _transition_kernels_2C(u)
    F = _construct_transit_F_phic_omgc_xsdlag(
        tau,
        dts_tau=u,
        decay=decay,
        relaxation=relaxation,
        integrated_relaxation=integrated_relaxation,
    )
    Q = _construct_proccov_Q_phic_omgc_xsdlag(
        params.Q_xic,
        params.Q_xis,
        tau,
        ratio,
        dts_tau=u,
        decay=decay,
        relaxation=relaxation,
    )
    B = _construct_torques_B_phic_omgc_xsdlag(dts, omgc_dot)
    return F, Q, B


def make_KFmats_FQB_phic_omgc_omgs(
    dts: ScalarByTransition,
    tau: Scalar,
    ratio: Scalar,
    Q_xitot: Scalar,
    Q_c: Scalar,
    omgc_dot: Scalar,
    *,
    lag: Scalar,
):
    """Build ``F``, ``Q``, and ``B`` for state `(phic, omgc, omgs)` from total-inertia-normalized torque noise."""
    params = TwoComponentParamSet(tau=tau, ratio=ratio, Q_xitot=Q_xitot, Q_c=Q_c)
    dts = jnp.asarray(dts, dtype=dtype)
    tau = jnp.asarray(tau, dtype=dtype)
    u = dts / tau
    decay, relaxation, integrated_relaxation = _transition_kernels_2C(u)
    F = _construct_transit_F_phic_omgc_omgs(
        tau,
        params.x_s,
        dts_tau=u,
        decay=decay,
        relaxation=relaxation,
        integrated_relaxation=integrated_relaxation,
    )
    Q = _construct_proccov_Q_phic_omgc_omgs(
        params.Q_xic,
        params.Q_xis,
        tau,
        params.x_c,
        params.x_s,
        dts_tau=u,
        decay=decay,
        relaxation=relaxation,
    )
    B = _construct_torques_B_phic_omgc_omgs(
        dts,
        tau,
        omgc_dot,
        params.x_s,
        lag,
        relaxation=relaxation,
        integrated_relaxation=integrated_relaxation,
    )
    return F, Q, B


def make_initial_state_phic_omgc_xsdlag(
    phic_0: Scalar,
    omgc_0: Scalar,
    delta_lag_0: Scalar,
    *,
    x_s: Scalar,
    xsdlag_variance: Scalar = 0.0,
) -> tuple[VectorS, MatrixSxS]:
    """Build the initial mean and covariance in scaled-departure coordinates.

    Phase and crust-frequency offsets are conditioned on at the first state
    epoch. The third mean is ``x_s * delta_lag_0``. ``xsdlag_variance`` is
    already the variance of that scaled coordinate, in radian-squared per
    second-squared; it is not multiplied by ``x_s**2`` again. Its zero default
    conditions on an explicit departure. Uncertainty marginalized externally
    in phase or common spin must not also be included in this covariance.

    >>> x0, P0 = make_initial_state_phic_omgc_xsdlag(
    ...     1.0, 2.0, 4.0, x_s=0.25, xsdlag_variance=0.5,
    ... )
    >>> x0.tolist(), P0.diagonal().tolist()
    ([1.0, 2.0, 1.0], [0.0, 0.0, 0.5])
    """
    phic_0 = jnp.asarray(phic_0, dtype=dtype)
    omgc_0 = jnp.asarray(omgc_0, dtype=dtype)
    delta_lag_0 = jnp.asarray(delta_lag_0, dtype=dtype)
    x_s = jnp.asarray(x_s, dtype=dtype)
    xsdlag_variance = jnp.asarray(xsdlag_variance, dtype=dtype)

    x0 = jnp.stack([phic_0, omgc_0, x_s * delta_lag_0])
    P0 = jnp.zeros((3, 3), dtype=dtype).at[2, 2].set(xsdlag_variance)
    return x0, P0


def stationary_xsdlag_variance(
    Q_xic: Scalar, Q_xis: Scalar, tau: Scalar, ratio: Scalar
) -> Scalar:
    """Return the stationary variance of ``a = x_s * delta_lag``.

    Evaluate the scaled diffusion directly, avoiding division by ``x_s**2``.
    This is a stationary variance for the relaxing mode, not for the complete
    phase/frequency process. The caller applies any initial variance multiplier.

    >>> stationary_xsdlag_variance(2.0, 3.0, 4.0, 0.5)
    7.0
    """
    return (Q_xic * ratio**2 + Q_xis) * tau / 2.0  # (xi_c / x_c - xi_s / x_s) * x_s


def make_initial_state_phic_omgc_omgs(
    phic_0: Scalar,
    omgc_0: Scalar,
    lag: Scalar,
    delta_lag_0: Scalar,
    *,
    lag_variance: Scalar = 0.0,
) -> tuple[VectorS, MatrixSxS]:
    """Build the original-coordinate initial state at the first emission epoch.

    Phase and crust frequency are conditioned on. Only the initial departure
    contributes random uncertainty here, giving a third diagonal entry of
    ``lag_variance``. Common-spin uncertainty handled by sampling or external
    marginalization is not also included in this conditional covariance.

    >>> x0, P0 = make_initial_state_phic_omgc_omgs(
    ...     1.0, 2.0, 3.0, 4.0, lag_variance=0.5,
    ... )
    >>> x0.tolist(), P0.diagonal().tolist()
    ([1.0, 2.0, 3.0], [0.0, 0.0, 0.5])
    """
    phic_0 = jnp.asarray(phic_0, dtype=dtype)
    omgc_0 = jnp.asarray(omgc_0, dtype=dtype)
    lag = jnp.asarray(lag, dtype=dtype)
    delta_lag_0 = jnp.asarray(delta_lag_0, dtype=dtype)
    lag_variance = jnp.asarray(lag_variance, dtype=dtype)

    x0 = jnp.stack([phic_0, omgc_0, omgc_0 - lag + delta_lag_0])
    P0 = jnp.zeros((3, 3), dtype=dtype).at[2, 2].set(lag_variance)
    return x0, P0


def stationary_lag_variance(
    Q_xic: Scalar, Q_xis: Scalar, tau: Scalar, x_c: Scalar, x_s: Scalar
) -> Scalar:
    """Compute the stationary covariance of the lag state."""
    Qc = Q_xic / x_c**2
    Qs = Q_xis / x_s**2
    return (Qc + Qs) * tau / 2.0  # xi_c / x_c - xi_s / x_s


# =========================
# Internal helper functions
# =========================


def _transition_kernels_2C(
    dts_tau: ScalarByTransition,
) -> tuple[ScalarByTransition, ScalarByTransition, ScalarByTransition]:
    decay = jnp.exp(-dts_tau)
    # jnp.expm1 does not support dtype specification, make sure the input is already in dtype
    decay_m1 = jnp.expm1(-dts_tau)
    relaxation = -decay_m1  # relaxation = h = 1 - exp(-u)
    integrated_relaxation = dts_tau + decay_m1  # K_h1 = u - h
    _K_h1_coeffs = [-1.0 / 120.0, 1.0 / 24.0, -1.0 / 6.0, 1.0 / 2.0]
    integrated_relaxation = jnp.where(
        jnp.abs(dts_tau) < TAYLOR_THRESHOLD,
        dts_tau**2 * jnp.polyval(jnp.array(_K_h1_coeffs), dts_tau),
        integrated_relaxation,
    )
    return decay, relaxation, integrated_relaxation


def _construct_transit_F_phic_omgc_xsdlag(
    tau: Scalar,
    *,
    dts_tau: ScalarByTransition,
    decay: ScalarByTransition,
    relaxation: ScalarByTransition,
    integrated_relaxation: ScalarByTransition,
) -> MatrixSxSByTransition:
    one = jnp.ones_like(dts_tau, dtype=dtype)
    zero = jnp.zeros_like(dts_tau, dtype=dtype)

    F_phic_omgc = dts_tau * tau
    F_phic_xsdlag = tau * integrated_relaxation
    F_omgc_xsdlag = relaxation
    # (len(dts_tau), 3, 3)
    return jnp.stack(
        [
            jnp.stack([one, F_phic_omgc, F_phic_xsdlag], axis=-1),
            jnp.stack([zero, one, F_omgc_xsdlag], axis=-1),
            jnp.stack([zero, zero, decay], axis=-1),
        ],
        axis=-2,
    )


def _construct_torques_B_phic_omgc_xsdlag(
    dts: ScalarByTransition, omgc_dot: Scalar
) -> VectorSByTransition:
    spin_phase = omgc_dot * dts**2 / 2.0
    spin_freq = omgc_dot * dts
    # (len(dts_tau), 3)
    return jnp.stack(
        [spin_phase, spin_freq, jnp.zeros_like(dts, dtype=dtype)],
        axis=-1,
    )


def _construct_proccov_Q_phic_omgc_xsdlag(
    Q_xic: Scalar,
    Q_xis: Scalar,
    tau: Scalar,
    ratio: Scalar,
    *,
    dts_tau: ScalarByTransition,
    decay: ScalarByTransition,
    relaxation: ScalarByTransition,
) -> MatrixSxSByTransition:
    # reusable kernels
    u = dts_tau
    k = decay
    h = relaxation
    g = u - h
    # kernels for frequency-frequency
    K_hh = u - h - h**2 / 2.0
    K_hk = h**2 / 2.0
    K_h1 = u - h
    K_kk = h - h**2 / 2.0  # -0.5 expm1(-2u) = h - h^2/2
    # kernels for phase-frequency
    K_hu = u**2 / 2.0 - h + u * k
    K_gk = h**2 / 2.0 - g * k
    # kernels for phase-phase
    K_uu = u**3 / 3.0
    K_gg = K_uu - 2.0 * K_hu + K_hh

    _small_mask = jnp.abs(u) < TAYLOR_THRESHOLD
    ## Taylor expansion for small u up to first three leading order (u^5) - K_hh
    _K_hh_coeffs = [7.0 / 60.0, -1.0 / 4.0, 1.0 / 3.0]
    K_hh = jnp.where(_small_mask, u**3 * jnp.polyval(jnp.array(_K_hh_coeffs), u), K_hh)
    ## Taylor expansion for small u up to first three leading order (u^5) - K_hu
    _K_hu_coeffs = [1.0 / 30.0, -1.0 / 8.0, 1.0 / 3.0]
    K_hu = jnp.where(_small_mask, u**3 * jnp.polyval(jnp.array(_K_hu_coeffs), u), K_hu)
    ## Taylor expansion for small u up to first four leading order (u^5) - K_h1
    _K_h1_coeffs = [-1.0 / 120.0, 1.0 / 24.0, -1.0 / 6.0, 1.0 / 2.0]
    K_h1 = jnp.where(_small_mask, u**2 * jnp.polyval(jnp.array(_K_h1_coeffs), u), K_h1)
    ## Taylor expansion for small u up to first five leading order (u^7) - K_gk
    _K_gk_coeffs = [19.0 / 1680.0, -13.0 / 360.0, 11.0 / 120.0, -1.0 / 6.0, 1.0 / 6.0]
    K_gk = jnp.where(_small_mask, u**3 * jnp.polyval(jnp.array(_K_gk_coeffs), u), K_gk)
    ## Taylor expansion for small u up to first six leading order (u^10) - K_gg
    _K_gg_coeffs = [
        -41.0 / 302400.0,
        17.0 / 25920.0,
        -1.0 / 360.0,
        5.0 / 504.0,
        -1.0 / 36.0,
        1.0 / 20.0,
    ]
    # K_gg needs a wider Taylor interval because it only starts at u^5
    K_gg = jnp.where(
        jnp.abs(u) < 0.1, u**5 * jnp.polyval(jnp.array(_K_gg_coeffs), u), K_gg
    )

    # tau**3 terms - phase-phase
    Q00 = (
        Q_xic * (K_uu + 2.0 * ratio * K_hu + ratio**2 * K_hh) + Q_xis * K_gg
    ) * tau**3
    # tau**2 terms - phase-frequency
    Q01 = (Q_xic * (u + ratio * h) ** 2 + Q_xis * K_h1**2) * tau**2 * 0.5
    # phase-xslag
    Q02 = (Q_xis * K_gk - Q_xic * ratio * (K_gk + (1.0 + ratio) * K_hk)) * tau**2
    # tau terms - frequency-frequency
    Q11 = (Q_xic * (u + 2.0 * ratio * h + ratio**2 * K_kk) + Q_xis * K_hh) * tau
    # frequency-xslag
    Q12 = (Q_xis * K_hk - Q_xic * ratio * (h + ratio * K_kk)) * tau
    # xslag-xslag
    Q22 = (Q_xic * ratio**2 + Q_xis) * K_kk * tau
    # (len(dts_tau), 3, 3)
    return jnp.stack(
        [
            jnp.stack([Q00, Q01, Q02], axis=-1),
            jnp.stack([Q01, Q11, Q12], axis=-1),
            jnp.stack([Q02, Q12, Q22], axis=-1),
        ],
        axis=-2,
    )


def _construct_transit_F_phic_omgc_omgs(
    tau: Scalar,
    x_s: Scalar,
    *,
    dts_tau: ScalarByTransition,
    decay: ScalarByTransition,
    relaxation: ScalarByTransition,
    integrated_relaxation: ScalarByTransition,
) -> MatrixSxSByTransition:
    one = jnp.ones_like(dts_tau, dtype=dtype)
    zero = jnp.zeros_like(dts_tau, dtype=dtype)
    x_c = 1.0 - x_s

    F_phic_omgc = tau * (relaxation * x_s + dts_tau * x_c)
    F_phic_omgs = tau * integrated_relaxation * x_s
    F_omgc_omgc = x_c + x_s * decay
    F_omgc_omgs = relaxation * x_s
    F_omgs_omgc = relaxation * x_c
    F_omgs_omgs = x_s + x_c * decay
    # (len(dts_tau), 3, 3)
    return jnp.stack(
        [
            jnp.stack([one, F_phic_omgc, F_phic_omgs], axis=-1),
            jnp.stack([zero, F_omgc_omgc, F_omgc_omgs], axis=-1),
            jnp.stack([zero, F_omgs_omgc, F_omgs_omgs], axis=-1),
        ],
        axis=-2,
    )


def _construct_torques_B_phic_omgc_omgs(
    dts: ScalarByTransition,
    tau: Scalar,
    omgc_dot: Scalar,
    x_s: Scalar,
    lag: Scalar,
    *,
    relaxation: ScalarByTransition,
    integrated_relaxation: ScalarByTransition,
) -> VectorSByTransition:
    x_c = 1.0 - x_s
    spin_phase = omgc_dot * dts**2 / 2.0
    spin_freq = omgc_dot * dts
    lag_phase = lag * tau * integrated_relaxation
    lag_freq = lag * relaxation
    # (len(dts_tau), 3)
    return jnp.stack(
        [
            spin_phase + x_s * lag_phase,
            spin_freq + x_s * lag_freq,
            spin_freq - x_c * lag_freq,
        ],
        axis=-1,
    )


def _construct_proccov_Q_phic_omgc_omgs(
    Q_xic: Scalar,
    Q_xis: Scalar,
    tau: Scalar,
    x_c: Scalar,
    x_s: Scalar,
    *,
    dts_tau: ScalarByTransition,
    decay: ScalarByTransition,
    relaxation: ScalarByTransition,
) -> MatrixSxSByTransition:
    ratio = x_s / x_c
    ratio_inv = x_c / x_s
    # reusable kernels
    u = dts_tau
    k = decay
    h = relaxation
    g = u - h
    # kernels for frequency-frequency
    K_hh = u - h - h**2 / 2.0
    K_hk = h**2 / 2.0
    K_h1 = u - h
    K_kk = h - h**2 / 2.0  # -0.5 expm1(-2u) = h - h^2/2
    # kernels for phase-frequency
    K_hu = u**2 / 2.0 - h + u * k
    K_gk = h**2 / 2.0 - g * k
    # kernels for phase-phase
    K_uu = u**3 / 3.0
    K_gg = K_uu - 2.0 * K_hu + K_hh

    _small_mask = jnp.abs(u) < TAYLOR_THRESHOLD
    ## Taylor expansion for small u up to first three leading order (u^5) - K_hh
    _K_hh_coeffs = [7.0 / 60.0, -1.0 / 4.0, 1.0 / 3.0]
    K_hh = jnp.where(_small_mask, u**3 * jnp.polyval(jnp.array(_K_hh_coeffs), u), K_hh)
    ## Taylor expansion for small u up to first three leading order (u^5) - K_hu
    _K_hu_coeffs = [1.0 / 30.0, -1.0 / 8.0, 1.0 / 3.0]
    K_hu = jnp.where(_small_mask, u**3 * jnp.polyval(jnp.array(_K_hu_coeffs), u), K_hu)
    ## Taylor expansion for small u up to first four leading order (u^5) - K_h1
    _K_h1_coeffs = [-1.0 / 120.0, 1.0 / 24.0, -1.0 / 6.0, 1.0 / 2.0]
    K_h1 = jnp.where(_small_mask, u**2 * jnp.polyval(jnp.array(_K_h1_coeffs), u), K_h1)
    ## Taylor expansion for small u up to first five leading order (u^7) - K_gk
    _K_gk_coeffs = [19.0 / 1680.0, -13.0 / 360.0, 11.0 / 120.0, -1.0 / 6.0, 1.0 / 6.0]
    K_gk = jnp.where(_small_mask, u**3 * jnp.polyval(jnp.array(_K_gk_coeffs), u), K_gk)
    ## Taylor expansion for small u up to first six leading order (u^10) - K_gg
    _K_gg_coeffs = [
        -41.0 / 302400.0,
        17.0 / 25920.0,
        -1.0 / 360.0,
        5.0 / 504.0,
        -1.0 / 36.0,
        1.0 / 20.0,
    ]
    # K_gg needs a wider Taylor interval because it only starts at u^5
    K_gg = jnp.where(
        jnp.abs(u) < 0.1, u**5 * jnp.polyval(jnp.array(_K_gg_coeffs), u), K_gg
    )

    # tau**3 terms - phase-phase
    Q00 = (
        Q_xic * (K_uu + 2.0 * ratio * K_hu + ratio**2 * K_hh) + Q_xis * K_gg
    ) * tau**3
    # tau**2 terms - phase-frequency
    Q01 = (Q_xic * (u + ratio * h) ** 2 + Q_xis * K_h1**2) * tau**2 * 0.5
    Q02 = (
        Q_xic * (K_hu + ratio * K_hh)
        + Q_xis * (0.5 * K_h1**2 + (1.0 + ratio_inv) * K_gk)
    ) * tau**2
    # tau terms - frequency-frequency
    Q11 = (Q_xic * (u + 2.0 * ratio * h + ratio**2 * K_kk) + Q_xis * K_hh) * tau
    Q12 = (Q_xic * (K_h1 + ratio * K_hk) + Q_xis * (K_h1 + ratio_inv * K_hk)) * tau
    Q22 = (Q_xic * K_hh + Q_xis * (u + 2.0 * ratio_inv * h + ratio_inv**2 * K_kk)) * tau
    # (len(dts_tau), 3, 3)
    return jnp.stack(
        [
            jnp.stack([Q00, Q01, Q02], axis=-1),
            jnp.stack([Q01, Q11, Q12], axis=-1),
            jnp.stack([Q02, Q12, Q22], axis=-1),
        ],
        axis=-2,
    )
