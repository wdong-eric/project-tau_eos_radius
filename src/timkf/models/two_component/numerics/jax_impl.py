"""JAX dynamics for the two-component + DM model.

This class intentionally owns only process dynamics terms (F/Q/B) and initial-state
guessing. Observation terms (y/H/R, including multiband/ragged handling) are now
built in ``timkf.observations.builders``.
"""

import jax
import jax.numpy as jnp
from jax.numpy import finfo, array, asarray
from jax.numpy import (
    ceil,
    log10,
    expm1,
    abs,
    diagflat,
    polyval,
    zeros,
    where,
    sum,
    maximum,
    ones_like,
    zeros_like,
    moveaxis,
)

from timkf.models.two_component.param_maps import ParamSet2C

jax.config.update("jax_enable_x64", True)

dtype = jnp.float64
# for Taylor expansions in transit matrix and process covariance calculations
HIGHEST_LEADING_ORDER: int = 3
# this is set by knowing np.finfo(np.float64).eps ~ 1e-16 and our leading order is x^3
# because eps is the machine epsilon such that 1 + eps != 1; similar to computing exp - 1
TAYLOR_THRESHOLD = 10 ** ceil(
    log10((finfo(dtype).eps) ** (1 / HIGHEST_LEADING_ORDER))
)  # float64 -> 1e-5


def make_KFmats_FQB_2C_xi(dts, tau, lag, d_omgc_dot, ratio, Q_xitot, p_xic):
    """
    Initialise Kalman matrices: F, Q, B from total-inertia-normalized torque noise.
    """
    params = ParamSet2C.from_xi_fraction(
        ratio=ratio, Q_xitot=Q_xitot, p_xic=p_xic
    )
    x_c = params.x_c
    x_s = params.x_s
    Q_xitot = params.Q_xitot
    Q_xic = params.Q_xic
    Q_xis = params.Q_xis
    dts = asarray(dts, dtype=dtype)
    dts_tau = dts / dtype(tau)
    # jnp.expm1 does not support dtype specification, make sure the input is already in dtype
    decay_m1 = expm1(-dts_tau)
    decay = decay_m1 + 1
    # Avoid Python-side asserts in JAX-traced paths (e.g., NUTS/JIT); this
    # check is kept in numpy implementation for strict runtime validation.
    # assert (-decay_m1 >= 0).all(), (
    #     "1 - exp_neg_dts_over_tau cannot be negative"
    # )
    small_mask = abs(dts_tau) < TAYLOR_THRESHOLD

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

    phase_cov_arr = asarray(measurement_R, dtype=dtype)
    if phase_cov_arr.ndim == 0:
        phase_cov = phase_cov_arr
    elif phase_cov_arr.ndim == 1:
        phase_cov = phase_cov_arr[0]
    else:
        phase_cov = phase_cov_arr[0, 0]
    freq_cov = phase_cov / (dt_av) ** 2

    X0 = array([d_phic0, d_phis0, d_omgc0, d_omgs0], dtype=dtype)
    P0 = diagflat(array([phase_cov, phase_cov, freq_cov, freq_cov], dtype=dtype))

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

    phase_cov_arr = asarray(measurement_R, dtype=dtype)
    if phase_cov_arr.ndim == 0:
        phase_cov = phase_cov_arr
    elif phase_cov_arr.ndim == 1:
        phase_cov = phase_cov_arr[0]
    else:
        phase_cov = phase_cov_arr[0, 0]
    freq_cov = phase_cov / (dt_av) ** 2
    dm_cov = 1 / sum(beta_MHz**2 / phase_cov)

    X0 = array([d_phic0, d_phis0, d_omgc0, d_omgs0, d_dm0], dtype=dtype)
    P0 = diagflat(
        array([phase_cov, phase_cov, freq_cov, freq_cov, dm_cov], dtype=dtype)
    )

    return X0, P0


def _construct_dm_transit_F(dts, tau_dm=None):
    dts = asarray(dts, dtype=dtype)
    if tau_dm is None:
        return ones_like(dts, dtype=dtype)
    tau_dm = asarray(tau_dm, dtype=dtype)
    dt_pos = maximum(dts, 0.0)
    return expm1(-dt_pos / tau_dm) + 1.0


def _construct_dm_proccov_Q(dts, Qdm, tau_dm=None):
    dts = asarray(dts, dtype=dtype)
    Qdm = asarray(Qdm, dtype=dtype)
    dt_pos = maximum(dts, 0.0)
    if tau_dm is None:
        return Qdm * dt_pos
    tau_dm = asarray(tau_dm, dtype=dtype)
    return 0.5 * Qdm * tau_dm * (-expm1(-2.0 * dt_pos / tau_dm))


def _construct_dm_torques_B(dts, tau_dm=None):
    # del tau_dm since currently we don't have a model driving DM, but we keep the argument for potential future use
    dts = asarray(dts, dtype=dtype)
    return zeros(dts.shape, dtype=dtype)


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
    decay_sq_m1 = expm1(-2 * dts_tau)
    decay_m1_sq = decay_m1**2
    leading_2nd_order_decay = decay_m1 + dts_tau
    another_leading_2nd_order_decay = decay_m1 + dts_tau * decay

    ## Sig matrices scaled, e.g. by tau^3
    Sig_AA = leading_2nd_order_decay - (1 / 2) * decay_m1_sq
    # # manual Taylor expansion for small dts/tau - Sig_AA
    TE_COEF = [0, 0, 0, 1 / 3, -1 / 4]
    TE_COEF.reverse()
    Sig_AA = where(small_mask, polyval(array(TE_COEF, dtype=dtype), dts_tau), Sig_AA)
    Sig_BB = dts_tau**3 / 3
    Sig_AB = another_leading_2nd_order_decay + dts_tau**2 / 2
    # # manual Taylor expansion for small dts/tau - Sig_AB
    TE_COEF = [0, 0, 0, 1 / 3, -1 / 8]
    TE_COEF.reverse()
    Sig_AB = where(small_mask, polyval(array(TE_COEF, dtype=dtype), dts_tau), Sig_AB)

    ## Sig matrices scaled, e.g. by tau^2
    Sig_Aa = decay_m1_sq / 2
    Sig_Ba = -another_leading_2nd_order_decay
    # # manual Taylor expansion for small dts/tau - Sig_Ba
    TE_COEF = [0, 0, -1 / 2, 1 / 3]
    TE_COEF.reverse()
    Sig_Ba = where(small_mask, -polyval(array(TE_COEF, dtype=dtype), dts_tau), Sig_Ba)
    Sig_Ab = leading_2nd_order_decay
    # # manual Taylor expansion for small dts/tau - Sig_Ab
    TE_COEF = [0, 0, 1 / 2, -1 / 6]
    TE_COEF.reverse()
    Sig_Ab = where(small_mask, polyval(array(TE_COEF, dtype=dtype), dts_tau), Sig_Ab)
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

    Q = array(
        [
            [Q00, Q01, Q02, Q03],
            [Q10, Q11, Q12, Q13],
            [Q20, Q21, Q22, Q23],
            [Q30, Q31, Q32, Q33],
        ],
        dtype=dtype,
    )
    # shape (4, 4, len(dts_tau)) -> (len(dts_tau), 4, 4) for easier indexing in Kalman filter
    Q = moveaxis(Q, -1, 0)
    return Q


def _construct_2C_transit_F(tau, x_s, *, dts_tau, decay, decay_m1, small_mask):
    # the 2nd order onward decay term for exp(-dts/tau)
    leading_2nd_order_decay = decay_m1 + dts_tau
    # # manual Taylor expansion for small dts/tau -- exp(-dts/tau)-1+dts/tau
    TE_COEF = [0, 0, 1 / 2, -1 / 6]
    TE_COEF.reverse()
    TE_COEF = array(TE_COEF, dtype=dtype)
    leading_2nd_order_decay = where(
        small_mask, polyval(TE_COEF, dts_tau), leading_2nd_order_decay
    )
    # Keep tracer-safe: no Python boolean/assert on JAX arrays.
    # assert (leading_2nd_order_decay >= 0).all(), (
    #     f"exp(-dts/tau) - 1 + dts/tau cannot be negative: {leading_2nd_order_decay}"
    # )

    # Initialize F with direct assignments
    F00 = ones_like(dts_tau, dtype=dtype)
    F01 = zeros_like(dts_tau, dtype=dtype)
    F10 = zeros_like(dts_tau, dtype=dtype)
    F11 = ones_like(dts_tau, dtype=dtype)
    F20 = zeros_like(dts_tau, dtype=dtype)
    F21 = zeros_like(dts_tau, dtype=dtype)
    F30 = zeros_like(dts_tau, dtype=dtype)
    F31 = zeros_like(dts_tau, dtype=dtype)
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
    F = array(
        [
            [F00, F01, F02, F03],
            [F10, F11, F12, F13],
            [F20, F21, F22, F23],
            [F30, F31, F32, F33],
        ],
        dtype=dtype,
    )
    # shape (4, 4, len(dts_tau)) -> (len(dts_tau), 4, 4) for easier indexing in Kalman filter
    F = moveaxis(F, -1, 0)
    return F


def _construct_2C_torques_B(
    dts, tau, d_omgc_dot, x_s, lag, *, dts_tau, decay_m1, small_mask
):
    # the 2nd order onward decay term for exp(-dts/tau)
    leading_2nd_order_decay = decay_m1 + dts_tau
    # # manual Taylor expansion for small dts/tau -- exp(-dts/tau)-1+dts/tau
    TE_COEF = [0, 0, 1 / 2, -1 / 6]
    TE_COEF.reverse()
    leading_2nd_order_decay = where(
        small_mask,
        polyval(array(TE_COEF, dtype=dtype), dts_tau),
        leading_2nd_order_decay,
    )
    # Keep tracer-safe: no Python boolean/assert on JAX arrays.
    # assert (leading_2nd_order_decay >= 0).all(), (
    #     f"exp(-dts/tau) - 1 + dts/tau cannot be negative: {leading_2nd_order_decay}"
    # )

    # Reparameterized B for better readability (unclear if this is more efficient to compute)
    x_c = 1 - x_s
    B = lag * array(
        [
            tau * x_s * leading_2nd_order_decay,
            -tau * x_c * leading_2nd_order_decay,
            -x_s * decay_m1,
            x_c * decay_m1,
        ],
        dtype=dtype,
    ) + d_omgc_dot * array([dts**2 / 2, dts**2 / 2, dts, dts], dtype=dtype)
    # shape (len(dts_tau), 4) for easier indexing in Kalman filter
    B = moveaxis(B, -1, 0)
    return B
