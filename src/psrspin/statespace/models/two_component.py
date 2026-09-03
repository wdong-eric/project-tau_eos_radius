"""JAX dynamics for the reduced three-state two-component timing model.

The state is ``(delta_phi_c, delta_omega_c, delta_omega_s)``.  Standard
timing noise and all observation terms live outside this physical model.
"""

from typing import NamedTuple

import jax.numpy as jnp

from .._shapes import (
    BoolByTransition,
    MatrixSxS,
    MatrixSxSByTransition,
    Scalar,
    ScalarByTransition,
    VectorS,
    VectorSByTransition,
)


class TwoComponentParamSet(NamedTuple):
    """Canonical two-component inertia and torque-noise parameterization."""

    ratio: Scalar
    Q_xitot: Scalar
    p_xic: Scalar

    @property
    def x_c(self) -> Scalar:
        return 1.0 / (1.0 + self.ratio)

    @property
    def x_s(self) -> Scalar:
        return self.ratio / (1.0 + self.ratio)

    @property
    def Q_xic(self) -> Scalar:
        return self.Q_xitot * self.p_xic

    @property
    def Q_xis(self) -> Scalar:
        return self.Q_xitot * (1.0 - self.p_xic)


dtype = jnp.float64
TAYLOR_THRESHOLD = 1.0e-5


def make_KFmats_FQB_2C_xi3(
    dts: ScalarByTransition,
    tau: Scalar,
    lag: Scalar,
    omgc_dot: Scalar,
    ratio: Scalar,
    Q_xitot: Scalar,
    p_xic: Scalar,
) -> tuple[MatrixSxSByTransition, MatrixSxSByTransition, VectorSByTransition]:
    """Build ``F``, ``Q``, and ``B`` for the reduced physical state from total-inertia-normalized torque noise."""
    params = TwoComponentParamSet(ratio=ratio, Q_xitot=Q_xitot, p_xic=p_xic)
    dts = jnp.asarray(dts, dtype=dtype)
    tau = jnp.asarray(tau, dtype=dtype)
    u = dts / tau
    # jnp.expm1 does not support dtype specification, make sure the input is already in dtype
    decay_m1 = jnp.expm1(-u)
    decay = decay_m1 + 1.0
    relaxation = -decay_m1  # relaxation = h = 1 - exp(-u)
    integrated_relaxation = u + decay_m1  # K_h1 = u - h
    integrated_relaxation = jnp.where(
        jnp.abs(u) < TAYLOR_THRESHOLD,
        jnp.polyval(jnp.array([-1.0 / 6.0, 1.0 / 2.0, 0.0, 0.0]), u),
        integrated_relaxation,
    )

    F = _construct_2C_transit_F3(
        tau,
        params.x_s,
        dts_tau=u,
        decay=decay,
        relaxation=relaxation,
        integrated_relaxation=integrated_relaxation,
    )
    Q = _construct_2C_proccov_Q3(
        params.Q_xitot,
        params.Q_xic,
        params.Q_xis,
        tau,
        params.x_c,
        params.x_s,
        dts_tau=u,
        decay=decay,
        decay_m1=decay_m1,
        small_mask=jnp.abs(u) < TAYLOR_THRESHOLD,
    )
    B = _construct_2C_torques_B3(
        dts,
        tau,
        omgc_dot,
        params.x_s,
        lag,
        relaxation=relaxation,
        integrated_relaxation=integrated_relaxation,
    )
    return F, Q, B


def make_initial_state_2C_xi3(
    phic_0: Scalar,
    omgc_0: Scalar,
    lag: Scalar,
    delta_lag_0: Scalar,
    *,
    lag_variance: Scalar = 0.0,
) -> tuple[VectorS, MatrixSxS]:
    """Condition the reduced state at the first pulse-emission epoch."""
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


def _construct_2C_transit_F3(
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


def _construct_2C_torques_B3(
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


def _construct_2C_proccov_Q3(
    Q_xitot: Scalar,
    Q_xic: Scalar,
    Q_xis: Scalar,
    tau: Scalar,
    x_c: Scalar,
    x_s: Scalar,
    *,
    dts_tau: ScalarByTransition,
    decay_m1: ScalarByTransition,
    decay: ScalarByTransition,
    small_mask: BoolByTransition,
) -> MatrixSxSByTransition:
    ratio = x_s / x_c
    ratio_inv = x_c / x_s
    # q_dd = Q_xic / x_c**2 + Q_xis / x_s**2
    # e.g. qdd_cc = q_dd * x_c**2
    qdd_cc = Q_xic + Q_xis * ratio_inv**2
    qdd_cs = Q_xic * ratio + Q_xis * ratio_inv
    qdd_ss = Q_xic * ratio**2 + Q_xis
    # q_dm = Q_xic / x_c - Q_xis / x_s
    qdm_c = Q_xic - Q_xis * ratio_inv
    qdm_s = Q_xic * ratio - Q_xis
    # reusable kernels
    u = dts_tau
    k = decay
    h = -decay_m1
    # kernels for phase-phase
    K_hh = u - h - h**2 / 2.0
    K_hu = u**2 / 2.0 - h + u * k
    K_uu = u**3 / 3.0
    # kernels for phase-frequency
    K_hk = h**2 / 2.0
    K_uk = h - u * k
    K_h1 = u - h
    K_u1 = u**2 / 2.0
    # kernels for frequency-frequency
    K_kk = h - h**2 / 2.0  # -0.5 expm1(-2u) = h - h^2/2

    ## manual Taylor expansion for small dts/tau - K_hh
    K_hh = jnp.where(
        small_mask,
        jnp.polyval(jnp.array([-1.0 / 4.0, 1.0 / 3.0, 0.0, 0.0, 0.0]), u),
        K_hh,
    )
    ## manual Taylor expansion for small dts/tau - K_hu
    K_hu = jnp.where(
        small_mask,
        jnp.polyval(jnp.array([-1.0 / 8.0, 1.0 / 3.0, 0.0, 0.0, 0.0]), u),
        K_hu,
    )
    ## manual Taylor expansion for small dts/tau - K_uk
    K_uk = jnp.where(
        small_mask,
        jnp.polyval(jnp.array([-1.0 / 3.0, 1.0 / 2.0, 0.0, 0.0]), u),
        K_uk,
    )
    ## manual Taylor expansion for small dts/tau - K_h1
    K_h1 = jnp.where(
        small_mask,
        jnp.polyval(jnp.array([-1.0 / 6.0, 1.0 / 2.0, 0.0, 0.0]), u),
        K_h1,
    )

    # tau**3 terms
    Q00 = (qdd_ss * K_hh + 2.0 * qdm_s * K_hu + Q_xitot * K_uu) * tau**3
    # tau**2 terms
    Q01 = (qdd_ss * K_hk + qdm_s * (K_h1 + K_uk) + Q_xitot * K_u1) * tau**2
    Q02 = (-qdd_cs * K_hk + qdm_s * K_h1 - qdm_c * K_uk + Q_xitot * K_u1) * tau**2
    # tau terms
    Q11 = (qdd_ss * K_kk + 2.0 * qdm_s * h + Q_xitot * u) * tau
    Q12 = (-qdd_cs * K_kk + (qdm_s - qdm_c) * h + Q_xitot * u) * tau
    Q22 = (qdd_cc * K_kk - 2.0 * qdm_c * h + Q_xitot * u) * tau
    # (len(dts_tau), 3, 3)
    return jnp.stack(
        [
            jnp.stack([Q00, Q01, Q02], axis=-1),
            jnp.stack([Q01, Q11, Q12], axis=-1),
            jnp.stack([Q02, Q12, Q22], axis=-1),
        ],
        axis=-2,
    )
