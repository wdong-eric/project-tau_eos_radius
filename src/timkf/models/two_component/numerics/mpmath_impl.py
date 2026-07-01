"""mpmath implementation of two-component phase"""

import numpy as np
from mpmath import mp

from timkf.models.two_component.param_maps import ParamSet2C

mp_array_exp = np.frompyfunc(mp.exp, 1, 1)
DEFAULT_MPMATH_PRECISION = 50
mp.dps = DEFAULT_MPMATH_PRECISION


def param_map_xi(tau, lag, omgc_dot, ratio, Q_xitot, p_xic):
    params = ParamSet2C.from_xi_fraction(
        ratio=ratio,
        Q_xitot=Q_xitot,
        p_xic=p_xic,
        tau=tau,
        lag=lag,
        omgc_dot=omgc_dot,
    )
    tauc = params.tauc
    taus = params.taus
    Qc = params.Qc
    Qs = params.Qs
    Nc = params.Nc
    Ns = params.Ns

    tauc = tauc * mp.mpf(1)
    taus = taus * mp.mpf(1)
    Qc = Qc * mp.mpf(1)
    Qs = Qs * mp.mpf(1)
    Nc = Nc * mp.mpf(1)
    Ns = Ns * mp.mpf(1)
    return tauc, taus, Qc, Qs, Nc, Ns


def make_KFmats_FQB_2C_xi(dts, tau, lag, omgc_dot, ratio, Q_xitot, p_xic):
    """
    Initialise Kalman matrices: F, Q, B.
    """
    tauc, taus, Qc, Qs, Nc, Ns = param_map_xi(
        tau, lag, omgc_dot, ratio, Q_xitot, p_xic
    )

    F = _construct_transit_F(tauc, taus, dts)
    Q = _construct_proccov_Q(tauc, taus, Qc, Qs, dts)
    B = _construct_control_B(tauc, taus, Nc, Ns, dts)

    return F, Q, B


def make_KFmats_FQB_2C_legacy_qc_qs(dts, tau, lag, omgc_dot, ratio, Qc, Qs):
    """Compatibility path for old production parameters."""
    params = ParamSet2C.from_legacy_qc_qs_ratio(Qc=Qc, Qs=Qs, ratio=ratio)
    return make_KFmats_FQB_2C_xi(
        dts=dts,
        tau=tau,
        lag=lag,
        omgc_dot=omgc_dot,
        ratio=params.ratio,
        Q_xitot=params.Q_xitot,
        p_xic=params.p_xic,
    )


def initial_state_guess(
    phic_0, phis_0, omgc_0, omgs_0, measurement_R, dt_av, *, beta_MHz=None
):
    """
    Initial states and covariances guess for Kalman filter input: x0, P0.
    """
    phic_0 = phic_0 * mp.mpf(1)
    phis_0 = phis_0 * mp.mpf(1)
    omgc_0 = omgc_0 * mp.mpf(1)
    omgs_0 = omgs_0 * mp.mpf(1)

    phase_cov = measurement_R[0]
    freq_cov = phase_cov / (dt_av) ** 2

    X0 = mp.matrix([phic_0, phis_0, omgc_0, omgs_0])
    P0 = mp.diag([phase_cov, phase_cov, freq_cov, freq_cov])

    return X0, P0


def _construct_proccov_Q(tauc, taus, Qc, Qs, dts):
    tau = 1 / (1 / tauc + 1 / taus)
    Qaa = (Qc + Qs) / (tauc + taus) ** 2
    Qab = (Qc * tauc - Qs * taus) / (tauc + taus) ** 2
    Qbb = (Qc * tauc**2 + Qs * taus**2) / (tauc + taus) ** 2
    dts = dts * mp.mpf(1)

    # High precision exponential version (mpmath)
    Sig_AA = (
        Qaa
        * (
            dts / tau
            - (1 - mp_array_exp(-dts / tau))
            - (1 / 2) * (1 - mp_array_exp(-dts / tau)) ** 2
        )
        * tau**3
    )
    Sig_BB = Qbb * dts**3 / 3
    # it seems like even mpmath would be affected by the operation order
    Sig_AB = (
        Qab
        * ((1 + dts / tau) * mp_array_exp(-dts / tau) - (1 - dts**2 / (2 * tau**2)))
        # * (
        #     mp_array_exp(-dts / tau)
        #     - 1
        #     + dts / tau * mp_array_exp(-dts / tau)
        #     + dts**2 / (2 * tau**2)
        # )
        * tau**3
    )
    Sig_Aa = Qaa * (tau**2 / 2) * (1 - mp_array_exp(-dts / tau)) ** 2
    Sig_Ba = Qab * tau**2 * (1 - (1 + dts / tau) * mp_array_exp(-dts / tau))
    Sig_aa = Qaa * (tau / 2) * (1 - mp_array_exp(-2 * dts / tau))
    Sig_Ab = Qab * tau**2 * (mp_array_exp(-dts / tau) - (1 - dts / tau))
    Sig_Bb = Qbb * dts**2 / 2
    Sig_ab = Qab * tau * (1 - mp_array_exp(-dts / tau))
    Sig_bb = Qbb * dts

    Q = np.zeros((len(dts), 4, 4), dtype=mp.mpf)
    Q[:, 0, 0] = taus**2 * Sig_AA + 2 * taus * Sig_AB + Sig_BB
    Q[:, 0, 1] = -taus * tauc * Sig_AA + (taus - tauc) * Sig_AB + Sig_BB
    Q[:, 0, 2] = taus**2 * Sig_Aa + taus * Sig_Ba + taus * Sig_Ab + Sig_Bb
    Q[:, 0, 3] = -taus * tauc * Sig_Aa - tauc * Sig_Ba + taus * Sig_Ab + Sig_Bb

    Q[:, 1, 0] = Q[:, 0, 1].copy()
    Q[:, 1, 1] = tauc**2 * Sig_AA - 2 * tauc * Sig_AB + Sig_BB
    Q[:, 1, 2] = -taus * tauc * Sig_Aa + taus * Sig_Ba - tauc * Sig_Ab + Sig_Bb
    Q[:, 1, 3] = tauc**2 * Sig_Aa - tauc * Sig_Ba - tauc * Sig_Ab + Sig_Bb

    Q[:, 2, 0] = Q[:, 0, 2].copy()
    Q[:, 2, 1] = Q[:, 1, 2].copy()
    Q[:, 2, 2] = taus**2 * Sig_aa + 2 * taus * Sig_ab + Sig_bb
    Q[:, 2, 3] = -tauc * taus * Sig_aa - tauc * Sig_ab + taus * Sig_ab + Sig_bb

    Q[:, 3, 0] = Q[:, 0, 3].copy()
    Q[:, 3, 1] = Q[:, 1, 3].copy()
    Q[:, 3, 2] = Q[:, 2, 3].copy()
    Q[:, 3, 3] = tauc**2 * Sig_aa - 2 * tauc * Sig_ab + Sig_bb

    return Q


def _construct_transit_F(tauc, taus, dts):
    tau = 1 / (1 / tauc + 1 / taus)
    F = np.zeros((len(dts), 4, 4), dtype=mp.mpf)
    F[:, 0, 0] = np.ones(len(dts))
    F[:, 0, 1] = np.zeros(len(dts))
    F[:, 0, 2] = (tau * taus * (1 - mp_array_exp(-dts / tau)) + tauc * dts) / (
        tauc + taus
    )
    F[:, 0, 3] = (tau * taus * (mp_array_exp(-dts / tau) - 1 + dts / tau)) / (
        tauc + taus
    )

    F[:, 1, 0] = np.zeros(len(dts))
    F[:, 1, 1] = np.ones(len(dts))
    F[:, 1, 2] = (tau * tauc * (mp_array_exp(-dts / tau) - 1 + dts / tau)) / (
        tauc + taus
    )
    F[:, 1, 3] = (tau * tauc * (1 - mp_array_exp(-dts / tau)) + taus * dts) / (
        tauc + taus
    )

    F[:, 2, 0] = np.zeros(len(dts))
    F[:, 2, 1] = np.zeros(len(dts))
    F[:, 2, 2] = (tauc + taus * mp_array_exp(-dts / tau)) / (tauc + taus)
    F[:, 2, 3] = (taus * (1 - mp_array_exp(-dts / tau))) / (tauc + taus)

    F[:, 3, 0] = np.zeros(len(dts))
    F[:, 3, 1] = np.zeros(len(dts))
    F[:, 3, 2] = (tauc * (1 - mp_array_exp(-dts / tau))) / (tauc + taus)
    F[:, 3, 3] = (taus + tauc * mp_array_exp(-dts / tau)) / (tauc + taus)

    return F


def _construct_control_B(tauc, taus, Nc, Ns, dts):
    tau = (tauc * taus) / (tauc + taus)
    Na = (Nc - Ns) / (tauc + taus)
    Nb = (tauc * Nc + taus * Ns) / (tauc + taus)

    B = np.zeros((len(dts), 4), dtype=mp.mpf)
    B[:, 0] = taus * (Na * tau**2 * (mp_array_exp(-dts / tau) - (1 - dts / tau))) + (
        Nb * dts**2 / 2
    )
    B[:, 1] = -tauc * (Na * tau**2 * (mp_array_exp(-dts / tau) - (1 - dts / tau))) + (
        Nb * dts**2 / 2
    )
    B[:, 2] = taus * (Na * tau * (1 - mp_array_exp(-dts / tau))) + (Nb * dts)
    B[:, 3] = -tauc * (Na * tau * (1 - mp_array_exp(-dts / tau))) + (Nb * dts)
    return B
