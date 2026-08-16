"""NumPy dynamics for the two-component + DM model.

This class intentionally owns only process dynamics terms (F/Q/B) and initial-state
guessing. Observation terms (y/H/R, including multiband/ragged handling) are now
built in ``timkf.observations.builders``.
"""

import numpy as np
from numpy.polynomial.polynomial import polyval

from timkf.models.two_component.param_maps import ParamSet2C

dtype = np.longdouble
# for Taylor expansions in transit matrix and process covariance calculations
HIGHEST_LEADING_ORDER: int = 3
# this is set by knowing np.finfo(np.float64).eps ~ 1e-16 and our leading order is x^3
# because eps is the machine epsilon such that 1 + eps != 1; similar to computing exp - 1
TAYLOR_THRESHOLD = 10 ** np.ceil(
    np.log10((np.finfo(dtype).eps) ** (1 / HIGHEST_LEADING_ORDER))
)  # float64 -> 1e-5


def make_KFmats_FQB_2C_xi(dts, tau, lag, d_omgc_dot, ratio, Q_xitot, p_xic):
    """
    Initialise Kalman matrices: F, Q, B from total-inertia-normalized torque noise.
    """
    params = ParamSet2C.from_xi_fraction(
        ratio=dtype(ratio), Q_xitot=dtype(Q_xitot), p_xic=dtype(p_xic)
    )
    x_c = params.x_c
    x_s = params.x_s
    Q_xitot = params.Q_xitot
    Q_xic = params.Q_xic
    Q_xis = params.Q_xis

    dts = np.asarray(dts, dtype=dtype)
    dts_tau = dts / dtype(tau)
    decay_m1 = np.expm1(-dts_tau, dtype=dtype)
    decay = decay_m1 + 1
    # assert (-decay_m1 >= 0).all(), "1 - exp_neg_dts_over_tau cannot be negative"
    small_mask = np.abs(dts_tau) < TAYLOR_THRESHOLD
    small_dts_tau = dts_tau[small_mask]

    F = _construct_2C_transit_F(
        tau,
        x_s,
        dts_tau=dts_tau,
        decay=decay,
        decay_m1=decay_m1,
        small_mask=small_mask,
        small_dts_tau=small_dts_tau,
    )
    Q = _construct_2C_proccov_Q(
        Q_xitot,
        Q_xic,
        Q_xis,
        tau,
        x_c,
        x_s,
        dts_tau=dts_tau,
        decay_m1=decay_m1,
        decay=decay,
        small_mask=small_mask,
        small_dts_tau=small_dts_tau,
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
        small_dts_tau=small_dts_tau,
    )

    return F, Q, B


def make_KFmats_FQB_2C_xi3(dts, tau, lag, d_omgc_dot, ratio, Q_xitot, p_xic):
    """Project the independent four-state NumPy reference onto the closed 3D state."""
    F4, Q4, B4 = make_KFmats_FQB_2C_xi(
        dts=dts,
        tau=tau,
        lag=lag,
        d_omgc_dot=d_omgc_dot,
        ratio=ratio,
        Q_xitot=Q_xitot,
        p_xic=p_xic,
    )
    state_indices = np.array([0, 2, 3])
    F3 = np.take(np.take(F4, state_indices, axis=1), state_indices, axis=2)
    Q3 = np.take(np.take(Q4, state_indices, axis=1), state_indices, axis=2)
    B3 = np.take(B4, state_indices, axis=1)
    return F3, Q3, B3


def make_initial_state_2C_xi3(
    delta_phic_0, delta_omgc_0, lag, delta_lag_0
):
    """Build the sampled state at the first retained observation-block time.

    ``delta_lag_0`` measures departure from the equilibrium lag, so the
    superfluid-frequency offset is not an independent production parameter.
    The sampled state is conditioned at that state time; consequently its prior
    covariance is exactly zero.
    """
    delta_phic_0 = dtype(delta_phic_0)
    delta_omgc_0 = dtype(delta_omgc_0)
    lag = dtype(lag)
    delta_lag_0 = dtype(delta_lag_0)

    x0 = np.array(
        [
            delta_phic_0,
            delta_omgc_0,
            delta_omgc_0 - lag + delta_lag_0,
        ],
        dtype=dtype,
    )
    P0 = np.zeros((3, 3), dtype=dtype)
    return x0, P0


def make_KFmats_FQB_2C_legacy_qc_qs(dts, tau, lag, d_omgc_dot, ratio, Qc, Qs):
    """Compatibility path for old production parameters."""
    params = ParamSet2C.from_legacy_qc_qs_ratio(
        Qc=dtype(Qc), Qs=dtype(Qs), ratio=dtype(ratio)
    )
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
    """Initial state and covariance for the phase-only two-component model."""
    d_phic0 = dtype(d_phic0)
    d_phis0 = dtype(d_phis0)
    d_omgc0 = dtype(d_omgc0)
    d_omgs0 = dtype(d_omgs0)

    phase_cov_arr = np.asarray(measurement_R, dtype=dtype)
    if phase_cov_arr.ndim == 0:
        phase_cov = phase_cov_arr
    elif phase_cov_arr.ndim == 1:
        phase_cov = phase_cov_arr[0]
    else:
        phase_cov = phase_cov_arr[0, 0]
    freq_cov = phase_cov / (dt_av) ** 2

    X0 = np.array([d_phic0, d_phis0, d_omgc0, d_omgs0], dtype=dtype)
    P0 = np.diagflat([phase_cov, phase_cov, freq_cov, freq_cov]).astype(dtype)

    return X0, P0


def make_initial_state_2C_with_dm(
    d_phic0, d_phis0, d_omgc0, d_omgs0, d_dm0, measurement_R, dt_av, *, beta_MHz
):
    """Mirror the JAX backend public name for the two-component + DM model."""
    d_phic0 = dtype(d_phic0)
    d_phis0 = dtype(d_phis0)
    d_omgc0 = dtype(d_omgc0)
    d_omgs0 = dtype(d_omgs0)
    d_dm0 = dtype(d_dm0)

    phase_cov_arr = np.asarray(measurement_R, dtype=dtype)
    if phase_cov_arr.ndim == 0:
        phase_cov = phase_cov_arr
    elif phase_cov_arr.ndim == 1:
        phase_cov = phase_cov_arr[0]
    else:
        phase_cov = phase_cov_arr[0, 0]
    freq_cov = phase_cov / (dt_av) ** 2
    dm_cov = 1 / np.sum(beta_MHz**2 / phase_cov)

    X0 = np.array([d_phic0, d_phis0, d_omgc0, d_omgs0, d_dm0], dtype=dtype)
    P0 = np.diagflat([phase_cov, phase_cov, freq_cov, freq_cov, dm_cov]).astype(dtype)

    return X0, P0


def _construct_dm_transit_F(dts, tau_dm=None):
    dts = np.asarray(dts, dtype=dtype)
    if tau_dm is None:
        return np.ones_like(dts, dtype=dtype)
    tau_dm = np.asarray(tau_dm, dtype=dtype)
    dt_pos = np.maximum(dts, 0.0)
    return np.expm1(-dt_pos / tau_dm, dtype=dtype) + 1.0


def _construct_dm_proccov_Q(dts, Qdm, tau_dm=None):
    dts = np.asarray(dts, dtype=dtype)
    Qdm = np.asarray(Qdm, dtype=dtype)
    dt_pos = np.maximum(dts, 0.0)
    if tau_dm is None:
        return Qdm * dt_pos
    tau_dm = np.asarray(tau_dm, dtype=dtype)
    return 0.5 * Qdm * tau_dm * (-np.expm1(-2.0 * dt_pos / tau_dm, dtype=dtype))


def _construct_dm_torques_B(dts, tau_dm=None):
    del tau_dm
    dts = np.asarray(dts, dtype=dtype)
    return np.zeros(dts.shape, dtype=dtype)


def _construct_2C_proccov_Q(
    Q_xitot,
    Q_xic,
    Q_xis,
    tau,
    x_c,
    x_s,
    *,
    dts_tau,
    decay_m1,
    decay,
    small_mask,
    small_dts_tau,
):
    ratio = x_s / x_c
    ratio_inv = x_c / x_s
    A = Q_xic * ratio**2 + Q_xis
    B = Q_xic * ratio + Q_xis * ratio_inv
    C = Q_xic + Q_xis * ratio_inv**2
    D = Q_xic * ratio - Q_xis
    E = Q_xic - Q_xis * ratio_inv

    # assign variable names for convenience (remove self. prefix)
    decay_sq_m1 = np.expm1(-2 * dts_tau, dtype=dtype)
    decay_m1_sq = decay_m1**2
    leading_2nd_order_decay = decay_m1 + dts_tau
    another_leading_2nd_order_decay = decay_m1 + dts_tau * decay

    ## Sig matrices scaled, e.g. by tau^3
    Sig_AA = leading_2nd_order_decay - (1 / 2) * decay_m1_sq
    # # manual Taylor expansion for small dts/tau - Sig_AA
    TE_COEF = [0, 0, 0, 1 / 3, -1 / 4]
    Sig_AA[small_mask] = polyval(small_dts_tau, TE_COEF)
    Sig_BB = dts_tau**3 / 3
    Sig_AB = another_leading_2nd_order_decay + dts_tau**2 / 2
    # # manual Taylor expansion for small dts/tau - Sig_AB
    TE_COEF = [0, 0, 0, 1 / 3, -1 / 8]
    Sig_AB[small_mask] = polyval(small_dts_tau, TE_COEF)

    ## Sig matrices scaled, e.g. by tau^2
    Sig_Aa = decay_m1_sq / 2
    Sig_Ba = -another_leading_2nd_order_decay
    # # manual Taylor expansion for small dts/tau - Sig_Ba
    TE_COEF = [0, 0, -1 / 2, 1 / 3]
    Sig_Ba[small_mask] = -polyval(small_dts_tau, TE_COEF)
    Sig_Ab = leading_2nd_order_decay
    # # manual Taylor expansion for small dts/tau - Sig_Ab
    TE_COEF = [0, 0, 1 / 2, -1 / 6]
    Sig_Ab[small_mask] = polyval(small_dts_tau, TE_COEF)
    Sig_Bb = dts_tau**2 / 2

    ## Sig matrices scaled, e.g. by tau
    Sig_aa = -decay_sq_m1 / 2
    Sig_ab = -decay_m1
    Sig_bb = dts_tau

    Q = np.empty((len(dts_tau), 4, 4), dtype=dtype)
    # tau**3 terms
    Q[:, 0, 0] = (Sig_AA * A + 2 * Sig_AB * D + Sig_BB * Q_xitot) * tau**3
    Q[:, 0, 1] = (-Sig_AA * B + Sig_AB * (D - E) + Sig_BB * Q_xitot) * tau**3
    Q[:, 1, 1] = (Sig_AA * C - 2 * Sig_AB * E + Sig_BB * Q_xitot) * tau**3
    Q[:, 1, 0] = Q[:, 0, 1].copy()
    # tau**2 terms
    Q[:, 0, 2] = (Sig_Aa * A + (Sig_Ba + Sig_Ab) * D + Sig_Bb * Q_xitot) * tau**2
    Q[:, 0, 3] = (-Sig_Aa * B - Sig_Ba * E + Sig_Ab * D + Sig_Bb * Q_xitot) * tau**2
    Q[:, 1, 2] = (-Sig_Aa * B + Sig_Ba * D - Sig_Ab * E + Sig_Bb * Q_xitot) * tau**2
    Q[:, 1, 3] = (Sig_Aa * C - (Sig_Ba + Sig_Ab) * E + Sig_Bb * Q_xitot) * tau**2
    Q[:, 2, 0] = Q[:, 0, 2].copy()
    Q[:, 2, 1] = Q[:, 1, 2].copy()
    Q[:, 3, 0] = Q[:, 0, 3].copy()
    Q[:, 3, 1] = Q[:, 1, 3].copy()
    # tau terms
    Q[:, 2, 2] = (Sig_aa * A + 2 * Sig_ab * D + Sig_bb * Q_xitot) * tau
    Q[:, 2, 3] = (-Sig_aa * B + Sig_ab * (D - E) + Sig_bb * Q_xitot) * tau
    Q[:, 3, 3] = (Sig_aa * C - 2 * Sig_ab * E + Sig_bb * Q_xitot) * tau
    Q[:, 3, 2] = Q[:, 2, 3].copy()

    return Q


def _construct_2C_transit_F(
    tau, x_s, *, dts_tau, decay, decay_m1, small_mask, small_dts_tau
):
    leading_2nd_order_decay = decay_m1 + dts_tau
    TE_COEF = [0, 0, 1 / 2, -1 / 6]
    leading_2nd_order_decay[small_mask] = polyval(small_dts_tau, TE_COEF)
    assert (leading_2nd_order_decay >= 0).all(), (
        f"exp(-dts/tau) - 1 + dts/tau cannot be negative: {leading_2nd_order_decay}"
    )

    F = np.empty((len(dts_tau), 4, 4), dtype=dtype)
    x_c = 1 - x_s
    F[:, 0, 0] = 1
    F[:, 0, 1] = 0
    F[:, 0, 2] = tau * (-decay_m1 * x_s + dts_tau * x_c)
    F[:, 0, 3] = tau * leading_2nd_order_decay * x_s

    F[:, 1, 0] = 0
    F[:, 1, 1] = 1
    F[:, 1, 2] = tau * leading_2nd_order_decay * x_c
    F[:, 1, 3] = tau * (-decay_m1 * x_c + dts_tau * x_s)

    F[:, 2, 0] = 0
    F[:, 2, 1] = 0
    F[:, 2, 2] = x_c + x_s * decay
    F[:, 2, 3] = -decay_m1 * x_s

    F[:, 3, 0] = 0
    F[:, 3, 1] = 0
    F[:, 3, 2] = -decay_m1 * x_c
    F[:, 3, 3] = x_s + x_c * decay

    return F


def _construct_2C_torques_B(
    dts,
    tau,
    d_omgc_dot,
    x_s,
    lag,
    *,
    dts_tau,
    decay_m1,
    small_mask,
    small_dts_tau,
):
    leading_2nd_order_decay = decay_m1 + dts_tau
    TE_COEF = [0, 0, 1 / 2, -1 / 6]
    leading_2nd_order_decay[small_mask] = polyval(small_dts_tau, TE_COEF)
    assert (leading_2nd_order_decay >= 0).all(), (
        f"exp(-dts/tau) - 1 + dts/tau cannot be negative: {leading_2nd_order_decay}"
    )

    x_c = 1 - x_s
    B = lag * np.array(
        [
            tau * x_s * leading_2nd_order_decay,
            -tau * x_c * leading_2nd_order_decay,
            -x_s * decay_m1,
            x_c * decay_m1,
        ],
        dtype=dtype,
    ) + d_omgc_dot * np.array([dts**2 / 2, dts**2 / 2, dts, dts], dtype=dtype)
    return np.moveaxis(B, -1, 0)
