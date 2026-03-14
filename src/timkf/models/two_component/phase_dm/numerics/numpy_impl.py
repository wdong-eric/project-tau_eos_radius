"""NumPy dynamics for the two-component + DM model.

This class intentionally owns only process dynamics terms (F/Q/B) and initial-state
guessing. Observation terms (y/H/R, including multiband/ragged handling) are now
built in ``timkf.observations.builders``.
"""

import numpy as np
from numpy.polynomial.polynomial import polyval
from timkf import NP_LONGDOUBLE_TYPE


class NumpyTwoComponentPhaseWithDM:
    def __init__(self):
        self.dtype = NP_LONGDOUBLE_TYPE
        self.highest_leading_order: int = 3
        # this is set by knowing np.finfo(np.float64).eps ~ 1e-16 and our leading order is x^3
        # because eps is the machine epsilon such that 1 + eps != 1; similar to computing exp - 1
        self.TAYLOR_THRESHOLD = 10 ** np.ceil(
            np.log10((np.finfo(self.dtype).eps) ** (1 / self.highest_leading_order))
        )  # float64 -> 1e-5

    @staticmethod
    def param_map(tau, lag, d_omgc_dot, x_s, Qtot, fqs):
        """Map physical parameters to Kalman parameters. d_omgc_dot is the residual of <Omega_dot> - Omega_dot_ref."""
        taus = tau / x_s
        tauc = tau / (1 - x_s)
        Nc = d_omgc_dot + (1 - x_s) * lag / tau
        Ns = d_omgc_dot - lag / tau * x_s
        Qs = Qtot * fqs
        Qc = Qtot * (1 - fqs)

        return (
            NP_LONGDOUBLE_TYPE(tauc),
            NP_LONGDOUBLE_TYPE(taus),
            NP_LONGDOUBLE_TYPE(Nc),
            NP_LONGDOUBLE_TYPE(Ns),
            NP_LONGDOUBLE_TYPE(Qc),
            NP_LONGDOUBLE_TYPE(Qs),
        )

    def initialise_KFmatricesFQB(self, dts, tau, lag, d_omgc_dot, x_s, Qtot, fqs):
        """
        Initialise Kalman matrices: F, Q, B.
        """
        tauc, taus, Nc, Ns, Qc, Qs = self.param_map(
            tau, lag, d_omgc_dot, x_s, Qtot, fqs
        )

        dts = np.asarray(dts, dtype=self.dtype)
        self.dts_tau = dts / NP_LONGDOUBLE_TYPE(tau)
        self.decay_m1 = np.expm1(-self.dts_tau, dtype=self.dtype)
        self.decay = self.decay_m1 + 1
        assert (-self.decay_m1 >= 0).all(), (
            "1 - exp_neg_dts_over_tau cannot be negative"
        )
        self.small_mask = np.abs(self.dts_tau) < self.TAYLOR_THRESHOLD
        self.small_dts_tau = self.dts_tau[self.small_mask]

        F = self._construct_transit_F(tauc, taus)
        Q = self._construct_proccov_Q(tauc, taus, Qc, Qs)
        B = self._construct_control_B(tauc, taus, Nc, Ns, dts)

        return F, Q, B

    def initial_state_guess(
        self, d_phic0, d_phis0, d_omgc0, d_omgs0, d_dm0, measurement_R, dt_av, beta_MHz
    ):
        """
        Initial states and covariances guess for Kalman filter input: x0, P0.
        """
        d_phic0 = NP_LONGDOUBLE_TYPE(d_phic0)
        d_phis0 = NP_LONGDOUBLE_TYPE(d_phis0)
        d_omgc0 = NP_LONGDOUBLE_TYPE(d_omgc0)
        d_omgs0 = NP_LONGDOUBLE_TYPE(d_omgs0)
        d_dm0 = NP_LONGDOUBLE_TYPE(d_dm0)
        d_omgc0 = NP_LONGDOUBLE_TYPE(d_omgc0)
        d_omgs0 = NP_LONGDOUBLE_TYPE(d_omgs0)

        phase_cov_arr = np.asarray(measurement_R, dtype=self.dtype)
        if phase_cov_arr.ndim == 0:
            phase_cov = phase_cov_arr
        elif phase_cov_arr.ndim == 1:
            phase_cov = phase_cov_arr[0]
        else:
            phase_cov = phase_cov_arr[0, 0]
        freq_cov = phase_cov / (dt_av) ** 2
        dm_cov = 1 / np.sum(beta_MHz**2 / phase_cov)

        X0 = np.array([d_phic0, d_phis0, d_omgc0, d_omgs0, d_dm0], dtype=self.dtype)
        P0 = np.diagflat([phase_cov, phase_cov, freq_cov, freq_cov, dm_cov]).astype(
            self.dtype
        )

        return X0, P0

    def _construct_dm_transit_F(self, dts, tau_dm=None):
        dts = np.asarray(dts, dtype=self.dtype)
        if tau_dm is None:
            return np.ones_like(dts, dtype=self.dtype)
        tau_dm = np.asarray(tau_dm, dtype=self.dtype)
        dt_pos = np.maximum(dts, 0.0)
        return np.expm1(-dt_pos / tau_dm, dtype=self.dtype) + 1.0

    def _construct_dm_proccov_Q(self, dts, Qdm, tau_dm=None):
        dts = np.asarray(dts, dtype=self.dtype)
        Qdm = np.asarray(Qdm, dtype=self.dtype)
        dt_pos = np.maximum(dts, 0.0)
        if tau_dm is None:
            return Qdm * dt_pos
        tau_dm = np.asarray(tau_dm, dtype=self.dtype)
        return (
            0.5 * Qdm * tau_dm * (-np.expm1(-2.0 * dt_pos / tau_dm, dtype=self.dtype))
        )

    def _construct_dm_torques_B(self, dts, tau_dm=None):
        del tau_dm
        dts = np.asarray(dts, dtype=self.dtype)
        return np.zeros(dts.shape, dtype=self.dtype)

    def _construct_proccov_Q(self, tauc, taus, Qc, Qs):
        tau = 1 / (1 / tauc + 1 / taus)
        Qaa = (Qc + Qs) / (tauc + taus) ** 2
        Qab = (Qc * tauc - Qs * taus) / (tauc + taus) ** 2
        Qbb = (Qc * tauc**2 + Qs * taus**2) / (tauc + taus) ** 2

        # assign variable names for convenience (remove self. prefix)
        dts_tau = self.dts_tau
        decay_m1 = self.decay_m1
        decay = self.decay
        decay_sq_m1 = np.expm1(-2 * dts_tau, dtype=self.dtype)
        decay_m1_sq = decay_m1**2
        leading_2nd_order_decay = decay_m1 + dts_tau
        another_leading_2nd_order_decay = decay_m1 + dts_tau * decay

        small_mask = self.small_mask
        small_dts_tau = self.small_dts_tau
        ## Sig matrices scaled, e.g. by tau^3
        Sig_AA = Qaa * (leading_2nd_order_decay - (1 / 2) * decay_m1_sq)
        # # manual Taylor expansion for small dts/tau - Sig_AA
        TE_COEF = [0, 0, 0, 1 / 3, -1 / 4]
        Sig_AA[small_mask] = Qaa * polyval(small_dts_tau, TE_COEF)
        Sig_BB = Qbb * dts_tau**3 / 3
        Sig_AB = Qab * (another_leading_2nd_order_decay + dts_tau**2 / 2)
        # # manual Taylor expansion for small dts/tau - Sig_AB
        TE_COEF = [0, 0, 0, 1 / 3, -1 / 8]
        Sig_AB[small_mask] = Qab * polyval(small_dts_tau, TE_COEF)

        ## Sig matrices scaled, e.g. by tau^2
        Sig_Aa = Qaa * decay_m1_sq / 2
        Sig_Ba = -Qab * another_leading_2nd_order_decay
        # # manual Taylor expansion for small dts/tau - Sig_Ba
        TE_COEF = [0, 0, -1 / 2, 1 / 3]
        Sig_Ba[small_mask] = -Qab * polyval(small_dts_tau, TE_COEF)
        Sig_Ab = Qab * leading_2nd_order_decay
        # # manual Taylor expansion for small dts/tau - Sig_Ab
        TE_COEF = [0, 0, 1 / 2, -1 / 6]
        Sig_Ab[small_mask] = Qab * polyval(small_dts_tau, TE_COEF)
        Sig_Bb = Qbb * dts_tau**2 / 2

        ## Sig matrices scaled, e.g. by tau
        Sig_aa = -Qaa * decay_sq_m1 / 2
        Sig_ab = -Qab * decay_m1
        Sig_bb = Qbb * dts_tau

        Q = np.empty((len(self.dts_tau), 4, 4))
        # tau**3 terms
        Q[:, 0, 0] = (taus**2 * Sig_AA + 2 * taus * Sig_AB + Sig_BB) * tau**3
        Q[:, 0, 1] = (-taus * tauc * Sig_AA + (taus - tauc) * Sig_AB + Sig_BB) * tau**3
        Q[:, 1, 1] = (tauc**2 * Sig_AA - 2 * tauc * Sig_AB + Sig_BB) * tau**3
        Q[:, 1, 0] = Q[:, 0, 1].copy()
        # tau**2 terms
        Q[:, 0, 2] = (
            taus**2 * Sig_Aa + taus * Sig_Ba + taus * Sig_Ab + Sig_Bb
        ) * tau**2
        Q[:, 0, 3] = (
            -taus * tauc * Sig_Aa - tauc * Sig_Ba + taus * Sig_Ab + Sig_Bb
        ) * tau**2
        Q[:, 1, 2] = (
            -taus * tauc * Sig_Aa + taus * Sig_Ba - tauc * Sig_Ab + Sig_Bb
        ) * tau**2
        Q[:, 1, 3] = (
            tauc**2 * Sig_Aa - tauc * Sig_Ba - tauc * Sig_Ab + Sig_Bb
        ) * tau**2
        Q[:, 2, 0] = Q[:, 0, 2].copy()
        Q[:, 2, 1] = Q[:, 1, 2].copy()
        Q[:, 3, 0] = Q[:, 0, 3].copy()
        Q[:, 3, 1] = Q[:, 1, 3].copy()
        # tau terms
        Q[:, 2, 2] = (taus**2 * Sig_aa + 2 * taus * Sig_ab + Sig_bb) * tau
        Q[:, 2, 3] = (
            -tauc * taus * Sig_aa - tauc * Sig_ab + taus * Sig_ab + Sig_bb
        ) * tau
        Q[:, 3, 3] = (tauc**2 * Sig_aa - 2 * tauc * Sig_ab + Sig_bb) * tau
        Q[:, 3, 2] = Q[:, 2, 3].copy()

        return Q

    def _construct_transit_F(self, tauc, taus):
        # dts = np.asarray(dts, dtype=self.dtype)
        tau = 1 / (1 / tauc + 1 / taus)

        # assign variable names for convenience (remove self. prefix)
        dts_tau = self.dts_tau
        decay = self.decay
        decay_m1 = self.decay_m1
        # the 2nd order onward decay term for exp(-dts/tau)
        leading_2nd_order_decay = decay_m1 + dts_tau
        small_mask = self.small_mask
        small_dts_tau = self.small_dts_tau
        # # manual Taylor expansion for small dts/tau -- exp(-dts/tau)-1+dts/tau
        TE_COEF = [0, 0, 1 / 2, -1 / 6]
        leading_2nd_order_decay[small_mask] = polyval(small_dts_tau, TE_COEF)
        assert (leading_2nd_order_decay >= 0).all(), (
            f"exp(-dts/tau) - 1 + dts/tau cannot be negative: {leading_2nd_order_decay}"
        )

        # Initialize F with direct assignments
        F = np.empty((len(dts_tau), 4, 4), dtype=self.dtype)
        F[:, 0, 0] = 1
        F[:, 0, 1] = 0
        F[:, 0, 2] = tau**2 * (-decay_m1 / tauc + dts_tau / taus)
        F[:, 0, 3] = tau**2 * leading_2nd_order_decay / tauc

        F[:, 1, 0] = 0
        F[:, 1, 1] = 1
        F[:, 1, 2] = tau**2 * leading_2nd_order_decay / taus
        F[:, 1, 3] = tau**2 * (-decay_m1 / taus + dts_tau / tauc)

        F[:, 2, 0] = 0
        F[:, 2, 1] = 0
        F[:, 2, 2] = (tauc + taus * decay) / (tauc + taus)
        F[:, 2, 3] = -tau * decay_m1 / tauc

        F[:, 3, 0] = 0
        F[:, 3, 1] = 0
        F[:, 3, 2] = -tau * decay_m1 / taus
        F[:, 3, 3] = (taus + tauc * decay) / (tauc + taus)

        return F

    def _construct_control_B(self, tauc, taus, Nc, Ns, dts):
        tau = (tauc * taus) / (tauc + taus)
        Na = (Nc - Ns) / (tauc + taus)
        Nb = (tauc * Nc + taus * Ns) / (tauc + taus)

        # assign variable names for convenience (remove self. prefix)
        dts_tau = self.dts_tau
        decay_m1 = self.decay_m1
        Nb_dts = Nb * dts
        Nb_dtsSq_half = Nb * dts**2 / 2
        Na_tau_1m_dts_over_tau_decay = Na * tau * (-decay_m1)
        # the 2nd order onward decay term for exp(-dts/tau)
        leading_2nd_order_decay = decay_m1 + dts_tau
        # # manual Taylor expansion for small dts/tau -- exp(-dts/tau)-1+dts/tau
        small_mask = self.small_mask
        small_dts_tau = self.small_dts_tau
        TE_COEF = [0, 0, 1 / 2, -1 / 6]
        leading_2nd_order_decay[small_mask] = polyval(small_dts_tau, TE_COEF)
        assert (leading_2nd_order_decay >= 0).all(), (
            f"exp(-dts/tau) - 1 + dts/tau cannot be negative: {leading_2nd_order_decay}"
        )
        Na_tauSq_ = Na * tau**2 * leading_2nd_order_decay

        B = np.zeros((len(dts_tau), 4))
        B[:, 0] = taus * Na_tauSq_ + Nb_dtsSq_half
        B[:, 1] = -tauc * Na_tauSq_ + Nb_dtsSq_half
        B[:, 2] = taus * Na_tau_1m_dts_over_tau_decay + Nb_dts
        B[:, 3] = -tauc * Na_tau_1m_dts_over_tau_decay + Nb_dts
        return B
