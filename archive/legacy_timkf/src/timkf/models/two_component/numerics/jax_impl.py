"""JAX dynamics for the two-component + DM model.

This class intentionally owns only process dynamics terms (F/Q/B) and initial-state
guessing. Observation terms (y/H/R, including multiband/ragged handling) are now
built in ``timkf.observations.builders``.
"""

import jax
import jax.numpy as jnp
from jax.numpy import finfo

from timkf.models.two_component.param_maps import ParamSet2C

jax.config.update("jax_enable_x64", True)

dtype = jnp.float64
# for Taylor expansions in transit matrix and process covariance calculations
HIGHEST_LEADING_ORDER: int = 3
# this is set by knowing np.finfo(np.float64).eps ~ 1e-16 and our leading order is x^3
# because eps is the machine epsilon such that 1 + eps != 1; similar to computing exp - 1
TAYLOR_THRESHOLD = 10 ** jnp.ceil(
    jnp.log10((finfo(dtype).eps) ** (1 / HIGHEST_LEADING_ORDER))
)  # float64 -> 1e-5


def make_KFmats_FQB_2C_xi(dts, tau, lag, d_omgc_dot, ratio, Q_xitot, p_xic):
    """
    Initialise Kalman matrices: F, Q, B from total-inertia-normalized torque noise.
    """
    params = ParamSet2C.from_xi_fraction(ratio=ratio, Q_xitot=Q_xitot, p_xic=p_xic)
    x_c = params.x_c
    x_s = params.x_s
    Q_xitot = params.Q_xitot
    Q_xic = params.Q_xic
    Q_xis = params.Q_xis
    dts = jnp.asarray(dts, dtype=dtype)
    dts_tau = dts / dtype(tau)
    # jnp.expm1 does not support dtype specification, make sure the input is already in dtype
    decay_m1 = jnp.expm1(-dts_tau)
    decay = decay_m1 + 1
    # Avoid Python-side asserts in JAX-traced paths (e.g., NUTS/JIT); this
    # check is kept in numpy implementation for strict runtime validation.
    # assert (-decay_m1 >= 0).all(), (
    #     "1 - exp_neg_dts_over_tau cannot be negative"
    # )
    small_mask = jnp.abs(dts_tau) < TAYLOR_THRESHOLD

    F = _construct_2C_transit_F(
        tau,
        x_s,
        dts_tau=dts_tau,
        decay=decay,
        decay_m1=decay_m1,
        small_mask=small_mask,
    )
    Q = _construct_2C_proccov_Q(
        Q_xitot,
        Q_xic,
        Q_xis,
        tau,
        x_c,
        x_s,
        dts_tau=dts_tau,
        decay=decay,
        decay_m1=decay_m1,
        small_mask=small_mask,
    )
    B = _construct_2C_torques_B(
        dts,
        tau,
        d_omgc_dot,
        x_s,
        lag,
        dts_tau=dts_tau,
        decay_m1=decay_m1,
        small_mask=small_mask,
    )

    return F, Q, B


def make_KFmats_FQB_2C_xi3(dts, tau, lag, d_omgc_dot, ratio, Q_xitot, p_xic):
    """Build ``F``, ``Q``, and ``B`` for ``(d_phic, d_omgc, d_omgs)``."""
    params = ParamSet2C.from_xi_fraction(ratio=ratio, Q_xitot=Q_xitot, p_xic=p_xic)
    x_c = params.x_c
    x_s = params.x_s
    Q_xitot = params.Q_xitot
    Q_xic = params.Q_xic
    Q_xis = params.Q_xis
    dts = jnp.asarray(dts, dtype=dtype)

    u = dts / dtype(tau)
    # jnp.expm1 does not support dtype specification, make sure the input is already in dtype
    decay_m1 = jnp.expm1(-u)
    decay = decay_m1 + 1.0
    # relaxation = -decay_m1  # relaxation = h = 1 - exp(-u)
    integrated_relaxation = u + decay_m1  # K_h1 = u - h
    # Avoid Python-side asserts in JAX-traced paths (e.g., NUTS/JIT); this
    # check is kept in numpy implementation for strict runtime validation.
    # assert (-decay_m1 >= 0).all(), (
    #     "1 - exp_neg_dts_over_tau cannot be negative"
    # )
    small_mask = jnp.abs(u) < TAYLOR_THRESHOLD
    # integrated_relaxation
    TE_COEF = [0, 0, 1 / 2, -1 / 6]
    TE_COEF.reverse()
    integrated_relaxation = jnp.where(
        small_mask,
        jnp.polyval(jnp.array(TE_COEF, dtype=dtype), u),
        integrated_relaxation,
    )

    F = _construct_2C_transit_F3(
        tau,
        x_s,
        dts_tau=u,
        decay=decay,
        relaxation=-decay_m1,
        integrated_relaxation=integrated_relaxation,
    )
    Q = _construct_2C_proccov_Q3(
        Q_xitot,
        Q_xic,
        Q_xis,
        tau,
        x_c,
        x_s,
        dts_tau=u,
        decay=decay,
        decay_m1=decay_m1,
        small_mask=small_mask,
    )
    B = _construct_2C_torques_B3(
        dts,
        tau,
        d_omgc_dot,
        x_s,
        lag,
        relaxation=-decay_m1,
        integrated_relaxation=integrated_relaxation,
    )

    return F, Q, B


def make_initial_state_2C_xi3(
    delta_phic_0, delta_omgc_0, lag, delta_lag_0
):
    """Build the sampled state at the first retained observation-block time.

    ``delta_lag_0`` measures departure from the equilibrium lag, so the
    superfluid-frequency offset is not an independent production parameter.
    The sampled state is conditioned at that state time; consequently its prior
    covariance is exactly zero.
    """
    delta_phic_0 = jnp.asarray(delta_phic_0, dtype=dtype)
    delta_omgc_0 = jnp.asarray(delta_omgc_0, dtype=dtype)
    lag = jnp.asarray(lag, dtype=dtype)
    delta_lag_0 = jnp.asarray(delta_lag_0, dtype=dtype)

    x0 = jnp.stack(
        [
            delta_phic_0,
            delta_omgc_0,
            delta_omgc_0 - lag + delta_lag_0,
        ]
    )
    P0 = jnp.zeros((3, 3), dtype=dtype)
    return x0, P0


def make_KFmats_FQB_2C_legacy_qc_qs(dts, tau, lag, d_omgc_dot, ratio, Qc, Qs):
    """Compatibility path for old production parameters."""
    params = ParamSet2C.from_legacy_qc_qs_ratio(Qc=Qc, Qs=Qs, ratio=ratio)
    return make_KFmats_FQB_2C_xi(
        dts=dts,
        tau=tau,
        lag=lag,
        d_omgc_dot=d_omgc_dot,
        ratio=params.ratio,
        Q_xitot=params.Q_xitot,
        p_xic=params.p_xic,
    )


def make_initial_state_2C(d_phic0, d_phis0, d_omgc0, d_omgs0, measurement_R, dt_av):
    """
    Initial states and covariances guess for Kalman filter input: x0, P0.
    Note that by default we keep track of the residual states.
    """
    d_phic0 = dtype(d_phic0)
    d_phis0 = dtype(d_phis0)
    d_omgc0 = dtype(d_omgc0)
    d_omgs0 = dtype(d_omgs0)

    phase_cov_arr = jnp.asarray(measurement_R, dtype=dtype)
    if phase_cov_arr.ndim == 0:
        phase_cov = phase_cov_arr
    elif phase_cov_arr.ndim == 1:
        phase_cov = phase_cov_arr[0]
    else:
        phase_cov = phase_cov_arr[0, 0]
    freq_cov = phase_cov / (dt_av) ** 2

    X0 = jnp.array([d_phic0, d_phis0, d_omgc0, d_omgs0], dtype=dtype)
    P0 = jnp.diagflat(
        jnp.array([phase_cov, phase_cov, freq_cov, freq_cov], dtype=dtype)
    )

    return X0, P0


def make_initial_state_2C_with_dm(
    d_phic0, d_phis0, d_omgc0, d_omgs0, d_dm0, measurement_R, dt_av, *, beta_MHz
):
    """
    Initial states and covariances guess for Kalman filter input: x0, P0.
    Note that by default we keep track of the residual states.
    """
    d_phic0 = dtype(d_phic0)
    d_phis0 = dtype(d_phis0)
    d_omgc0 = dtype(d_omgc0)
    d_omgs0 = dtype(d_omgs0)
    d_dm0 = dtype(d_dm0)
    beta_MHz = dtype(beta_MHz)

    phase_cov_arr = jnp.asarray(measurement_R, dtype=dtype)
    if phase_cov_arr.ndim == 0:
        phase_cov = phase_cov_arr
    elif phase_cov_arr.ndim == 1:
        phase_cov = phase_cov_arr[0]
    else:
        phase_cov = phase_cov_arr[0, 0]
    freq_cov = phase_cov / (dt_av) ** 2
    dm_cov = 1 / jnp.sum(beta_MHz**2 / phase_cov)

    X0 = jnp.array([d_phic0, d_phis0, d_omgc0, d_omgs0, d_dm0], dtype=dtype)
    P0 = jnp.diagflat(
        jnp.array([phase_cov, phase_cov, freq_cov, freq_cov, dm_cov], dtype=dtype)
    )

    return X0, P0


def _construct_dm_transit_F(dts, tau_dm=None):
    dts = jnp.asarray(dts, dtype=dtype)
    if tau_dm is None:
        return jnp.ones_like(dts, dtype=dtype)
    tau_dm = jnp.asarray(tau_dm, dtype=dtype)
    dt_pos = jnp.maximum(dts, 0.0)
    return jnp.expm1(-dt_pos / tau_dm) + 1.0


def _construct_dm_proccov_Q(dts, Qdm, tau_dm=None):
    dts = jnp.asarray(dts, dtype=dtype)
    Qdm = jnp.asarray(Qdm, dtype=dtype)
    dt_pos = jnp.maximum(dts, 0.0)
    if tau_dm is None:
        return Qdm * dt_pos
    tau_dm = jnp.asarray(tau_dm, dtype=dtype)
    return 0.5 * Qdm * tau_dm * (-jnp.expm1(-2.0 * dt_pos / tau_dm))


def _construct_dm_torques_B(dts, tau_dm=None):
    # del tau_dm since currently we don't have a model driving DM, but we keep the argument for potential future use
    dts = jnp.asarray(dts, dtype=dtype)
    return jnp.zeros(dts.shape, dtype=dtype)


def _construct_2C_proccov_Q3(
    Q_xitot, Q_xic, Q_xis, tau, x_c, x_s, *, dts_tau, decay_m1, decay, small_mask
):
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
    # q_mm = Q_xic + Q_xis = Q_xitot
    qmm = Q_xitot
    # reuable kernels
    u = dts_tau
    k = decay
    h = -decay_m1
    # kernels for phase-phase
    K_hh = u - h - (h**2) / 2
    K_hu = (u**2) / 2 - h + u * k
    K_uu = (u**3) / 3
    # kernels for phase-frequency
    K_hk = (h**2) / 2
    K_h1 = u - h
    K_uk = h - u * k
    K_u1 = (u**2) / 2
    # kernels for frequency-frequency
    K_kk = h - (h**2) / 2  # -0.5 expm1(-2u) = h - h^2/2
    K_k1 = h
    K_11 = u

    # # manual Taylor expansion for small dts/tau - K_hh
    TE_COEF = [0, 0, 0, 1 / 3, -1 / 4]
    TE_COEF.reverse()
    K_hh = jnp.where(
        small_mask, jnp.polyval(jnp.array(TE_COEF, dtype=dtype), dts_tau), K_hh
    )
    # # manual Taylor expansion for small dts/tau - K_hu
    TE_COEF = [0, 0, 0, 1 / 3, -1 / 8]
    TE_COEF.reverse()
    K_hu = jnp.where(
        small_mask, jnp.polyval(jnp.array(TE_COEF, dtype=dtype), dts_tau), K_hu
    )
    # # manual Taylor expansion for small dts/tau - K_uk
    TE_COEF = [0, 0, 1 / 2, -1 / 3]
    TE_COEF.reverse()
    K_uk = jnp.where(
        small_mask, jnp.polyval(jnp.array(TE_COEF, dtype=dtype), dts_tau), K_uk
    )
    # # manual Taylor expansion for small dts/tau - K_h1
    TE_COEF = [0, 0, 1 / 2, -1 / 6]
    TE_COEF.reverse()
    K_h1 = jnp.where(
        small_mask, jnp.polyval(jnp.array(TE_COEF, dtype=dtype), dts_tau), K_h1
    )

    # tau**3 terms
    Q00 = (qdd_ss * K_hh + 2 * qdm_s * K_hu + qmm * K_uu) * tau**3
    # tau**2 terms
    Q01 = (qdd_ss * K_hk + qdm_s * (K_h1 + K_uk) + qmm * K_u1) * tau**2
    Q02 = (-qdd_cs * K_hk + qdm_s * K_h1 - qdm_c * K_uk + qmm * K_u1) * tau**2
    Q10 = Q01
    Q20 = Q02
    # tau terms
    Q11 = (qdd_ss * K_kk + 2 * qdm_s * K_k1 + qmm * K_11) * tau
    Q12 = (-qdd_cs * K_kk + (qdm_s - qdm_c) * K_k1 + qmm * K_11) * tau
    Q22 = (qdd_cc * K_kk - 2 * qdm_c * K_k1 + qmm * K_11) * tau
    Q21 = Q12

    # (len(dts_tau), 3, 3)
    Q = jnp.stack(
        [
            jnp.stack([Q00, Q01, Q02], axis=-1),
            jnp.stack([Q10, Q11, Q12], axis=-1),
            jnp.stack([Q20, Q21, Q22], axis=-1),
        ],
        axis=-2,
    )
    return Q


def _construct_2C_transit_F3(
    tau, x_s, *, dts_tau, decay, relaxation, integrated_relaxation
):
    # reusable
    _one = jnp.ones_like(dts_tau, dtype=dtype)
    _zero = jnp.zeros_like(dts_tau, dtype=dtype)
    x_c = 1 - x_s

    # Reparameterized F for better readability
    F_phic_omgc = tau * (relaxation * x_s + dts_tau * x_c)
    F_phic_omgs = tau * integrated_relaxation * x_s
    F_omgc_omgc = x_c + x_s * decay
    F_omgc_omgs = relaxation * x_s
    F_omgs_omgc = relaxation * x_c
    F_omgs_omgs = x_s + x_c * decay
    # (len(dts_tau), 3, 3)
    F = jnp.stack(
        [
            jnp.stack([_one, F_phic_omgc, F_phic_omgs], axis=-1),
            jnp.stack([_zero, F_omgc_omgc, F_omgc_omgs], axis=-1),
            jnp.stack([_zero, F_omgs_omgc, F_omgs_omgs], axis=-1),
        ],
        axis=-2,
    )
    return F


def _construct_2C_torques_B3(
    dts, tau, d_omgc_dot, x_s, lag, *, relaxation, integrated_relaxation
):
    # Reparameterized B for better readability (unclear if this is more efficient to compute)
    x_c = 1 - x_s
    spin_phase = d_omgc_dot * dts**2 / 2
    spin_freq = d_omgc_dot * dts

    lag_phase = lag * tau * integrated_relaxation
    lag_freq = lag * relaxation

    # (len(dts_tau), 3)
    B3 = jnp.stack(
        [
            spin_phase + lag_phase * x_s,
            # spin_phase - lag_phase * x_c,
            spin_freq + lag_freq * x_s,
            spin_freq - lag_freq * x_c,
        ],
        axis=-1,
    )
    return B3


def _construct_2C_proccov_Q(
    Q_xitot, Q_xic, Q_xis, tau, x_c, x_s, *, dts_tau, decay_m1, decay, small_mask
):
    ratio = x_s / x_c
    ratio_inv = x_c / x_s
    A = Q_xic * ratio**2 + Q_xis
    B = Q_xic * ratio + Q_xis * ratio_inv
    C = Q_xic + Q_xis * ratio_inv**2
    D = Q_xic * ratio - Q_xis
    E = Q_xic - Q_xis * ratio_inv
    # assign variable names for convenience (remove self. prefix)
    decay_sq_m1 = jnp.expm1(-2 * dts_tau)
    decay_m1_sq = decay_m1**2
    leading_2nd_order_decay = decay_m1 + dts_tau
    another_leading_2nd_order_decay = decay_m1 + dts_tau * decay

    ## Sig matrices scaled, e.g. by tau^3
    Sig_AA = leading_2nd_order_decay - (1 / 2) * decay_m1_sq
    # # manual Taylor expansion for small dts/tau - Sig_AA
    TE_COEF = [0, 0, 0, 1 / 3, -1 / 4]
    TE_COEF.reverse()
    Sig_AA = jnp.where(
        small_mask, jnp.polyval(jnp.array(TE_COEF, dtype=dtype), dts_tau), Sig_AA
    )
    Sig_BB = dts_tau**3 / 3
    Sig_AB = another_leading_2nd_order_decay + dts_tau**2 / 2
    # # manual Taylor expansion for small dts/tau - Sig_AB
    TE_COEF = [0, 0, 0, 1 / 3, -1 / 8]
    TE_COEF.reverse()
    Sig_AB = jnp.where(
        small_mask, jnp.polyval(jnp.array(TE_COEF, dtype=dtype), dts_tau), Sig_AB
    )

    ## Sig matrices scaled, e.g. by tau^2
    Sig_Aa = decay_m1_sq / 2
    Sig_Ba = -another_leading_2nd_order_decay
    # # manual Taylor expansion for small dts/tau - Sig_Ba
    TE_COEF = [0, 0, 1 / 2, -1 / 3]
    TE_COEF.reverse()
    Sig_Ba = jnp.where(
        small_mask, jnp.polyval(jnp.array(TE_COEF, dtype=dtype), dts_tau), Sig_Ba
    )
    Sig_Ab = leading_2nd_order_decay
    # # manual Taylor expansion for small dts/tau - Sig_Ab
    TE_COEF = [0, 0, 1 / 2, -1 / 6]
    TE_COEF.reverse()
    Sig_Ab = jnp.where(
        small_mask, jnp.polyval(jnp.array(TE_COEF, dtype=dtype), dts_tau), Sig_Ab
    )
    Sig_Bb = dts_tau**2 / 2

    ## Sig matrices scaled, e.g. by tau
    Sig_aa = -decay_sq_m1 / 2
    Sig_ab = -decay_m1
    Sig_bb = dts_tau

    # tau**3 terms
    Q00 = (Sig_AA * A + 2 * Sig_AB * D + Sig_BB * Q_xitot) * tau**3
    Q01 = (-Sig_AA * B + Sig_AB * (D - E) + Sig_BB * Q_xitot) * tau**3
    Q11 = (Sig_AA * C - 2 * Sig_AB * E + Sig_BB * Q_xitot) * tau**3
    Q10 = Q01
    # tau**2 terms
    Q02 = (Sig_Aa * A + (Sig_Ba + Sig_Ab) * D + Sig_Bb * Q_xitot) * tau**2
    Q03 = (-Sig_Aa * B - Sig_Ba * E + Sig_Ab * D + Sig_Bb * Q_xitot) * tau**2
    Q12 = (-Sig_Aa * B + Sig_Ba * D - Sig_Ab * E + Sig_Bb * Q_xitot) * tau**2
    Q13 = (Sig_Aa * C - (Sig_Ba + Sig_Ab) * E + Sig_Bb * Q_xitot) * tau**2
    Q20 = Q02
    Q21 = Q12
    Q30 = Q03
    Q31 = Q13
    # tau terms
    Q22 = (Sig_aa * A + 2 * Sig_ab * D + Sig_bb * Q_xitot) * tau
    Q23 = (-Sig_aa * B + Sig_ab * (D - E) + Sig_bb * Q_xitot) * tau
    Q33 = (Sig_aa * C - 2 * Sig_ab * E + Sig_bb * Q_xitot) * tau
    Q32 = Q23

    Q = jnp.array(
        [
            [Q00, Q01, Q02, Q03],
            [Q10, Q11, Q12, Q13],
            [Q20, Q21, Q22, Q23],
            [Q30, Q31, Q32, Q33],
        ],
        dtype=dtype,
    )
    # shape (4, 4, len(dts_tau)) -> (len(dts_tau), 4, 4) for easier indexing in Kalman filter
    Q = jnp.moveaxis(Q, -1, 0)
    return Q


def _construct_2C_transit_F(tau, x_s, *, dts_tau, decay, decay_m1, small_mask):
    # the 2nd order onward decay term for exp(-dts/tau)
    leading_2nd_order_decay = decay_m1 + dts_tau
    # # manual Taylor expansion for small dts/tau -- exp(-dts/tau)-1+dts/tau
    TE_COEF = [0, 0, 1 / 2, -1 / 6]
    TE_COEF.reverse()
    TE_COEF = jnp.array(TE_COEF, dtype=dtype)
    leading_2nd_order_decay = jnp.where(
        small_mask, jnp.polyval(TE_COEF, dts_tau), leading_2nd_order_decay
    )
    # Keep tracer-safe: no Python boolean/assert on JAX arrays.
    # assert (leading_2nd_order_decay >= 0).all(), (
    #     f"exp(-dts/tau) - 1 + dts/tau cannot be negative: {leading_2nd_order_decay}"
    # )

    # Initialize F with direct assignments
    F00 = jnp.ones_like(dts_tau, dtype=dtype)
    F01 = jnp.zeros_like(dts_tau, dtype=dtype)
    F10 = jnp.zeros_like(dts_tau, dtype=dtype)
    F11 = jnp.ones_like(dts_tau, dtype=dtype)
    F20 = jnp.zeros_like(dts_tau, dtype=dtype)
    F21 = jnp.zeros_like(dts_tau, dtype=dtype)
    F30 = jnp.zeros_like(dts_tau, dtype=dtype)
    F31 = jnp.zeros_like(dts_tau, dtype=dtype)
    x_c = 1 - x_s

    F02 = tau * (-decay_m1 * x_s + dts_tau * x_c)
    F03 = tau * leading_2nd_order_decay * x_s
    F12 = tau * leading_2nd_order_decay * x_c
    F13 = tau * (-decay_m1 * x_c + dts_tau * x_s)
    F22 = x_c + x_s * decay
    F23 = -decay_m1 * x_s
    F32 = -decay_m1 * x_c
    F33 = x_s + x_c * decay
    # Reparameterized F for better readability (unclear if this is more efficient to compute)
    F = jnp.array(
        [
            [F00, F01, F02, F03],
            [F10, F11, F12, F13],
            [F20, F21, F22, F23],
            [F30, F31, F32, F33],
        ],
        dtype=dtype,
    )
    # shape (4, 4, len(dts_tau)) -> (len(dts_tau), 4, 4) for easier indexing in Kalman filter
    F = jnp.moveaxis(F, -1, 0)
    return F


def _construct_2C_torques_B(
    dts, tau, d_omgc_dot, x_s, lag, *, dts_tau, decay_m1, small_mask
):
    # the 2nd order onward decay term for exp(-dts/tau)
    leading_2nd_order_decay = decay_m1 + dts_tau
    # # manual Taylor expansion for small dts/tau -- exp(-dts/tau)-1+dts/tau
    TE_COEF = [0, 0, 1 / 2, -1 / 6]
    TE_COEF.reverse()
    leading_2nd_order_decay = jnp.where(
        small_mask,
        jnp.polyval(jnp.array(TE_COEF, dtype=dtype), dts_tau),
        leading_2nd_order_decay,
    )
    # Keep tracer-safe: no Python boolean/assert on JAX arrays.
    # assert (leading_2nd_order_decay >= 0).all(), (
    #     f"exp(-dts/tau) - 1 + dts/tau cannot be negative: {leading_2nd_order_decay}"
    # )

    # Reparameterized B for better readability (unclear if this is more efficient to compute)
    x_c = 1 - x_s
    B = lag * jnp.array(
        [
            tau * x_s * leading_2nd_order_decay,
            -tau * x_c * leading_2nd_order_decay,
            -x_s * decay_m1,
            x_c * decay_m1,
        ],
        dtype=dtype,
    ) + d_omgc_dot * jnp.array([dts**2 / 2, dts**2 / 2, dts, dts], dtype=dtype)
    # shape (len(dts_tau), 4) for easier indexing in Kalman filter
    B = jnp.moveaxis(B, -1, 0)
    return B
