"""JAX dynamics for the two-component + DM model.

This class intentionally owns only process dynamics terms (F/Q/B) and initial-state
guessing. Observation terms (y/H/R, including multiband/ragged handling) are now
built in ``timkf.observations.builders``.
"""

import jax
import jax.numpy as jnp
from jax.numpy import finfo, float64, array, asarray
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

jax.config.update("jax_enable_x64", True)


# def get_backend(backend_str: str):
#     if backend_str == "jax":
#         import jax.numpy as xp
#     elif backend_str == "numpy":
#         import numpy as xp
#     else:
#         raise ValueError("backend must be 'numpy' or 'jax'")
#     return xp


class JaxTwoComponentPhaseWithDM:
    def __init__(self):
        self.basic_setup()

    def basic_setup(self):
        self.dtype = float64
        self.highest_leading_order: int = 3
        # this is set by knowing np.finfo(np.float64).eps ~ 1e-16 and our leading order is x^3
        # because eps is the machine epsilon such that 1 + eps != 1; similar to computing exp - 1
        self.TAYLOR_THRESHOLD = 10 ** ceil(
            log10((finfo(self.dtype).eps) ** (1 / self.highest_leading_order))
        )  # float64 -> 1e-5

    def initialise_KFmatricesFQB(self, dts, tau, lag, d_omgc_dot, x_s, Qtot, fqs):
        """
        Initialise Kalman matrices: F, Q, B.
        """
        dts = asarray(dts, dtype=self.dtype)
        self.dts_tau = dts / float64(tau)
        # jnp.expm1 does not support dtype specification, make sure the input is already in dtype
        self.decay_m1 = expm1(-self.dts_tau)
        self.decay = self.decay_m1 + 1
        # Avoid Python-side asserts in JAX-traced paths (e.g., NUTS/JIT); this
        # check is kept in numpy implementation for strict runtime validation.
        # assert (-self.decay_m1 >= 0).all(), (
        #     "1 - exp_neg_dts_over_tau cannot be negative"
        # )
        self.small_mask = abs(self.dts_tau) < self.TAYLOR_THRESHOLD
        self.ones_like_dts = ones_like(dts, dtype=self.dtype)
        self.zeros_like_dts = zeros_like(dts, dtype=self.dtype)

        F = self._construct_2C_transit_F(tau, x_s)
        Q = self._construct_2C_proccov_Q(Qtot, fqs, tau, x_s)
        B = self._construct_2C_torques_B(dts, tau, d_omgc_dot, x_s, lag / tau)

        return F, Q, B

    def initial_state_guess(
        self, d_phic0, d_phis0, d_omgc0, d_omgs0, d_dm0, measurement_R, dt_av, beta_MHz
    ):
        """
        Initial states and covariances guess for Kalman filter input: x0, P0.
        Note that by default we keep track of the residual states.
        """
        d_phic0 = self.dtype(d_phic0)
        d_phis0 = self.dtype(d_phis0)
        d_omgc0 = self.dtype(d_omgc0)
        d_omgs0 = self.dtype(d_omgs0)
        d_dm0 = self.dtype(d_dm0)
        beta_MHz = self.dtype(beta_MHz)

        phase_cov_arr = asarray(measurement_R, dtype=self.dtype)
        if phase_cov_arr.ndim == 0:
            phase_cov = phase_cov_arr
        elif phase_cov_arr.ndim == 1:
            phase_cov = phase_cov_arr[0]
        else:
            phase_cov = phase_cov_arr[0, 0]
        freq_cov = phase_cov / (dt_av) ** 2
        dm_cov = 1 / sum(beta_MHz**2 / phase_cov)

        X0 = array([d_phic0, d_phis0, d_omgc0, d_omgs0, d_dm0], dtype=self.dtype)
        P0 = diagflat(
            array([phase_cov, phase_cov, freq_cov, freq_cov, dm_cov], dtype=self.dtype)
        )

        return X0, P0

    def _construct_dm_transit_F(self, dts, tau_dm=None):
        dts = asarray(dts, dtype=self.dtype)
        if tau_dm is None:
            return ones_like(dts, dtype=self.dtype)
        tau_dm = asarray(tau_dm, dtype=self.dtype)
        dt_pos = maximum(dts, 0.0)
        return expm1(-dt_pos / tau_dm) + 1.0

    def _construct_dm_proccov_Q(self, dts, Qdm, tau_dm=None):
        dts = asarray(dts, dtype=self.dtype)
        Qdm = asarray(Qdm, dtype=self.dtype)
        dt_pos = maximum(dts, 0.0)
        if tau_dm is None:
            return Qdm * dt_pos
        tau_dm = asarray(tau_dm, dtype=self.dtype)
        return 0.5 * Qdm * tau_dm * (-expm1(-2.0 * dt_pos / tau_dm))

    def _construct_dm_torques_B(self, dts, tau_dm=None):
        # del tau_dm since currently we don't have a model driving DM, but we keep the argument for potential future use
        dts = asarray(dts, dtype=self.dtype)
        return zeros(dts.shape, dtype=self.dtype)

    def _construct_2C_proccov_Q(self, Qtot, fqs, tau, x_s):
        # Qaa = (Qc + Qs) * x_s**2 * (1 - x_s) ** 2 / tau**2
        # Qab = x_s * (1 - x_s) * (Qc * x_s - Qs * (1 - x_s)) / tau
        # Qbb = Qc * x_s**2 + Qs * (1 - x_s) ** 2
        x_c = 1 - x_s
        Qaa = Qtot * x_s**2 * x_c**2
        Qab = Qtot * x_s * x_c * (x_s - fqs)
        Qbb = Qtot * (x_s**2 * (1 - fqs) + x_c**2 * fqs)

        # assign variable names for convenience (remove self. prefix)
        dts_tau = self.dts_tau
        decay_m1 = self.decay_m1
        decay = self.decay
        decay_sq_m1 = expm1(-2 * dts_tau)
        decay_m1_sq = decay_m1**2
        leading_2nd_order_decay = decay_m1 + dts_tau
        another_leading_2nd_order_decay = decay_m1 + dts_tau * decay

        small_mask = self.small_mask
        ## Sig matrices scaled, e.g. by tau^3
        Sig_AA = leading_2nd_order_decay - (1 / 2) * decay_m1_sq
        # # manual Taylor expansion for small dts/tau - Sig_AA
        TE_COEF = [0, 0, 0, 1 / 3, -1 / 4]
        TE_COEF.reverse()
        Sig_AA = where(
            small_mask,
            polyval(array(TE_COEF, dtype=self.dtype), dts_tau),
            Sig_AA,
        )
        Sig_BB = dts_tau**3 / 3
        Sig_AB = another_leading_2nd_order_decay + dts_tau**2 / 2
        # # manual Taylor expansion for small dts/tau - Sig_AB
        TE_COEF = [0, 0, 0, 1 / 3, -1 / 8]
        TE_COEF.reverse()
        Sig_AB = where(
            small_mask,
            polyval(array(TE_COEF, dtype=self.dtype), dts_tau),
            Sig_AB,
        )

        ## Sig matrices scaled, e.g. by tau^2
        Sig_Aa = decay_m1_sq / 2
        Sig_Ba = -another_leading_2nd_order_decay
        # # manual Taylor expansion for small dts/tau - Sig_Ba
        TE_COEF = [0, 0, -1 / 2, 1 / 3]
        TE_COEF.reverse()
        Sig_Ba = where(
            small_mask,
            -polyval(array(TE_COEF, dtype=self.dtype), dts_tau),
            Sig_Ba,
        )
        Sig_Ab = leading_2nd_order_decay
        # # manual Taylor expansion for small dts/tau - Sig_Ab
        TE_COEF = [0, 0, 1 / 2, -1 / 6]
        TE_COEF.reverse()
        Sig_Ab = where(
            small_mask,
            polyval(array(TE_COEF, dtype=self.dtype), dts_tau),
            Sig_Ab,
        )
        Sig_Bb = dts_tau**2 / 2

        ## Sig matrices scaled, e.g. by tau
        Sig_aa = -decay_sq_m1 / 2
        Sig_ab = -decay_m1
        Sig_bb = dts_tau

        # tau**3 terms
        Q00 = (Sig_AA * Qaa / x_s**2 + 2 * Sig_AB * Qab / x_s + Sig_BB * Qbb) * tau**3
        Q01 = (
            -Sig_AA * Qaa / (x_s * x_c)
            + (1 / x_s - 1 / x_c) * Sig_AB * Qab
            + Sig_BB * Qbb
        ) * tau**3
        Q11 = (Sig_AA * Qaa / x_c**2 - 2 * Sig_AB * Qab / x_c + Sig_BB * Qbb) * tau**3
        Q10 = Q01
        # tau**2 terms
        Q02 = (
            Sig_Aa * Qaa / x_s**2
            + Sig_Ba * Qab / x_s
            + Sig_Ab * Qab / x_s
            + Sig_Bb * Qbb
        ) * tau**2
        Q03 = (
            -Sig_Aa * Qaa / (x_s * x_c)
            - Sig_Ba * Qab / x_c
            + Sig_Ab * Qab / x_s
            + Sig_Bb * Qbb
        ) * tau**2
        Q12 = (
            -Sig_Aa * Qaa / (x_s * x_c)
            + Sig_Ba * Qab / x_s
            - Sig_Ab * Qab / x_c
            + Sig_Bb * Qbb
        ) * tau**2
        Q13 = (
            Sig_Aa * Qaa / x_c**2
            - Sig_Ba * Qab / x_c
            - Sig_Ab * Qab / x_c
            + Sig_Bb * Qbb
        ) * tau**2
        Q20 = Q02
        Q21 = Q12
        Q30 = Q03
        Q31 = Q13
        # tau terms
        Q22 = (Sig_aa * Qaa / x_s**2 + 2 * Sig_ab * Qab / x_s + Sig_bb * Qbb) * tau
        Q23 = (
            -Sig_aa * Qaa / (x_s * x_c)
            - Sig_ab * Qab / x_c
            + Sig_ab * Qab / x_s
            + Sig_bb * Qbb
        ) * tau
        Q33 = (Sig_aa * Qaa / x_c**2 - 2 * Sig_ab * Qab / x_c + Sig_bb * Qbb) * tau
        Q32 = Q23

        Q = array(
            [
                [Q00, Q01, Q02, Q03],
                [Q10, Q11, Q12, Q13],
                [Q20, Q21, Q22, Q23],
                [Q30, Q31, Q32, Q33],
            ],
            dtype=self.dtype,
        )
        # shape (4, 4, len(dts_tau)) -> (len(dts_tau), 4, 4) for easier indexing in Kalman filter
        Q = moveaxis(Q, -1, 0)
        return Q

    def _construct_2C_transit_F(self, tau, x_s):
        # assign variable names for convenience (remove self. prefix)
        dts_tau = self.dts_tau
        decay = self.decay
        decay_m1 = self.decay_m1
        # the 2nd order onward decay term for exp(-dts/tau)
        leading_2nd_order_decay = decay_m1 + dts_tau
        small_mask = self.small_mask
        # # manual Taylor expansion for small dts/tau -- exp(-dts/tau)-1+dts/tau
        TE_COEF = [0, 0, 1 / 2, -1 / 6]
        TE_COEF.reverse()
        TE_COEF = array(TE_COEF, dtype=self.dtype)
        leading_2nd_order_decay = where(
            small_mask, polyval(TE_COEF, dts_tau), leading_2nd_order_decay
        )
        # Keep tracer-safe: no Python boolean/assert on JAX arrays.
        # assert (leading_2nd_order_decay >= 0).all(), (
        #     f"exp(-dts/tau) - 1 + dts/tau cannot be negative: {leading_2nd_order_decay}"
        # )

        # Initialize F with direct assignments
        F00 = self.ones_like_dts
        F01 = self.zeros_like_dts
        F10 = self.zeros_like_dts
        F11 = self.ones_like_dts
        F20 = self.zeros_like_dts
        F21 = self.zeros_like_dts
        F30 = self.zeros_like_dts
        F31 = self.zeros_like_dts

        F02 = tau * (-decay_m1 * (1 - x_s) + dts_tau * x_s)
        F03 = tau * leading_2nd_order_decay * (1 - x_s)
        F12 = tau * leading_2nd_order_decay * x_s
        F13 = tau * (-decay_m1 * x_s + dts_tau * (1 - x_s))
        F22 = x_s + (1 - x_s) * decay
        F23 = -decay_m1 * (1 - x_s)
        F32 = -decay_m1 * x_s
        F33 = (1 - x_s) + x_s * decay
        # Reparameterized F for better readability (unclear if this is more efficient to compute)
        F = array(
            [
                [F00, F01, F02, F03],
                [F10, F11, F12, F13],
                [F20, F21, F22, F23],
                [F30, F31, F32, F33],
            ],
            dtype=self.dtype,
        )
        # shape (4, 4, len(dts_tau)) -> (len(dts_tau), 4, 4) for easier indexing in Kalman filter
        F = moveaxis(F, -1, 0)
        return F

    def _construct_2C_torques_B(self, dts, tau, d_omgc_dot, x_s, lag_over_tau):
        # assign variable names for convenience (remove self. prefix)
        dts_tau = self.dts_tau
        decay_m1 = self.decay_m1
        # the 2nd order onward decay term for exp(-dts/tau)
        leading_2nd_order_decay = decay_m1 + dts_tau
        # # manual Taylor expansion for small dts/tau -- exp(-dts/tau)-1+dts/tau
        small_mask = self.small_mask
        TE_COEF = [0, 0, 1 / 2, -1 / 6]
        TE_COEF.reverse()
        leading_2nd_order_decay = where(
            small_mask,
            polyval(array(TE_COEF, dtype=self.dtype), dts_tau),
            leading_2nd_order_decay,
        )
        # Keep tracer-safe: no Python boolean/assert on JAX arrays.
        # assert (leading_2nd_order_decay >= 0).all(), (
        #     f"exp(-dts/tau) - 1 + dts/tau cannot be negative: {leading_2nd_order_decay}"
        # )

        # Reparameterized B for better readability (unclear if this is more efficient to compute)
        B = lag_over_tau * array(
            [
                tau**2 * (1 - x_s) * leading_2nd_order_decay,
                -(tau**2) * x_s * leading_2nd_order_decay,
                -tau * (1 - x_s) * decay_m1,
                tau * x_s * decay_m1,
            ],
            dtype=self.dtype,
        ) + d_omgc_dot * array([dts**2 / 2, dts**2 / 2, dts, dts], dtype=self.dtype)
        # shape (len(dts_tau), 4) for easier indexing in Kalman filter
        B = moveaxis(B, -1, 0)
        return B

    def _construct_2C_proccov_Q_legacy(self, tauc, taus, Qc, Qs):
        tau = 1 / (1 / tauc + 1 / taus)
        Qaa = (Qc + Qs) / (tauc + taus) ** 2
        Qab = (Qc * tauc - Qs * taus) / (tauc + taus) ** 2
        Qbb = (Qc * tauc**2 + Qs * taus**2) / (tauc + taus) ** 2

        # assign variable names for convenience (remove self. prefix)
        dts_tau = self.dts_tau
        decay_m1 = self.decay_m1
        decay = self.decay
        decay_sq_m1 = expm1(-2 * dts_tau)
        decay_m1_sq = decay_m1**2
        leading_2nd_order_decay = decay_m1 + dts_tau
        another_leading_2nd_order_decay = decay_m1 + dts_tau * decay

        small_mask = self.small_mask
        ## Sig matrices scaled, e.g. by tau^3
        Sig_AA = Qaa * (leading_2nd_order_decay - (1 / 2) * decay_m1_sq)
        # # manual Taylor expansion for small dts/tau - Sig_AA
        TE_COEF = [0, 0, 0, 1 / 3, -1 / 4]
        TE_COEF.reverse()
        Sig_AA = where(
            small_mask,
            Qaa * polyval(array(TE_COEF, dtype=self.dtype), dts_tau),
            Sig_AA,
        )
        Sig_BB = Qbb * dts_tau**3 / 3
        Sig_AB = Qab * (another_leading_2nd_order_decay + dts_tau**2 / 2)
        # # manual Taylor expansion for small dts/tau - Sig_AB
        TE_COEF = [0, 0, 0, 1 / 3, -1 / 8]
        TE_COEF.reverse()
        Sig_AB = where(
            small_mask,
            Qab * polyval(array(TE_COEF, dtype=self.dtype), dts_tau),
            Sig_AB,
        )

        ## Sig matrices scaled, e.g. by tau^2
        Sig_Aa = Qaa * decay_m1_sq / 2
        Sig_Ba = -Qab * another_leading_2nd_order_decay
        # # manual Taylor expansion for small dts/tau - Sig_Ba
        TE_COEF = [0, 0, -1 / 2, 1 / 3]
        TE_COEF.reverse()
        Sig_Ba = where(
            small_mask,
            -Qab * polyval(array(TE_COEF, dtype=self.dtype), dts_tau),
            Sig_Ba,
        )
        Sig_Ab = Qab * leading_2nd_order_decay
        # # manual Taylor expansion for small dts/tau - Sig_Ab
        TE_COEF = [0, 0, 1 / 2, -1 / 6]
        TE_COEF.reverse()
        Sig_Ab = where(
            small_mask,
            Qab * polyval(array(TE_COEF, dtype=self.dtype), dts_tau),
            Sig_Ab,
        )
        Sig_Bb = Qbb * dts_tau**2 / 2

        ## Sig matrices scaled, e.g. by tau
        Sig_aa = -Qaa * decay_sq_m1 / 2
        Sig_ab = -Qab * decay_m1
        Sig_bb = Qbb * dts_tau

        # Q = empty((len(self.dts_tau), 4, 4))
        # tau**3 terms
        Q00 = (taus**2 * Sig_AA + 2 * taus * Sig_AB + Sig_BB) * tau**3
        Q01 = (-taus * tauc * Sig_AA + (taus - tauc) * Sig_AB + Sig_BB) * tau**3
        Q11 = (tauc**2 * Sig_AA - 2 * tauc * Sig_AB + Sig_BB) * tau**3
        Q10 = Q01
        # tau**2 terms
        Q02 = (taus**2 * Sig_Aa + taus * Sig_Ba + taus * Sig_Ab + Sig_Bb) * tau**2
        Q03 = (-taus * tauc * Sig_Aa - tauc * Sig_Ba + taus * Sig_Ab + Sig_Bb) * tau**2
        Q12 = (-taus * tauc * Sig_Aa + taus * Sig_Ba - tauc * Sig_Ab + Sig_Bb) * tau**2
        Q13 = (tauc**2 * Sig_Aa - tauc * Sig_Ba - tauc * Sig_Ab + Sig_Bb) * tau**2
        Q20 = Q02
        Q21 = Q12
        Q30 = Q03
        Q31 = Q13
        # tau terms
        Q22 = (taus**2 * Sig_aa + 2 * taus * Sig_ab + Sig_bb) * tau
        Q23 = (-tauc * taus * Sig_aa - tauc * Sig_ab + taus * Sig_ab + Sig_bb) * tau
        Q33 = (tauc**2 * Sig_aa - 2 * tauc * Sig_ab + Sig_bb) * tau
        Q32 = Q23

        Q = array(
            [
                [Q00, Q01, Q02, Q03],
                [Q10, Q11, Q12, Q13],
                [Q20, Q21, Q22, Q23],
                [Q30, Q31, Q32, Q33],
            ],
            dtype=self.dtype,
        )
        # shape (4, 4, len(dts_tau)) -> (len(dts_tau), 4, 4) for easier indexing in Kalman filter
        Q = moveaxis(Q, -1, 0)
        return Q

    def _construct_2C_transit_F_legacy(self, tauc, taus):
        # dts = np.asarray(dts, dtype=self.dtype)
        tau = 1 / (1 / tauc + 1 / taus)

        # assign variable names for convenience (remove self. prefix)
        dts_tau = self.dts_tau
        decay = self.decay
        decay_m1 = self.decay_m1
        # the 2nd order onward decay term for exp(-dts/tau)
        leading_2nd_order_decay = decay_m1 + dts_tau
        small_mask = self.small_mask
        # # manual Taylor expansion for small dts/tau -- exp(-dts/tau)-1+dts/tau
        TE_COEF = [0, 0, 1 / 2, -1 / 6]
        TE_COEF.reverse()
        TE_COEF = array(TE_COEF, dtype=self.dtype)
        leading_2nd_order_decay = where(
            small_mask, polyval(TE_COEF, dts_tau), leading_2nd_order_decay
        )
        # Keep tracer-safe: no Python boolean/assert on JAX arrays.
        # assert (leading_2nd_order_decay >= 0).all(), (
        #     f"exp(-dts/tau) - 1 + dts/tau cannot be negative: {leading_2nd_order_decay}"
        # )

        # Initialize F with direct assignments
        F00 = self.ones_like_dts
        F01 = self.zeros_like_dts
        F02 = tau**2 * (-decay_m1 / tauc + dts_tau / taus)
        F03 = tau**2 * leading_2nd_order_decay / tauc

        F10 = self.zeros_like_dts
        F11 = self.ones_like_dts
        F12 = tau**2 * leading_2nd_order_decay / taus
        F13 = tau**2 * (-decay_m1 / taus + dts_tau / tauc)

        F20 = self.zeros_like_dts
        F21 = self.zeros_like_dts
        F22 = (tauc + taus * decay) / (tauc + taus)
        F23 = -tau * decay_m1 / tauc

        F30 = self.zeros_like_dts
        F31 = self.zeros_like_dts
        F32 = -tau * decay_m1 / taus
        F33 = (taus + tauc * decay) / (tauc + taus)
        F = array(
            [
                [F00, F01, F02, F03],
                [F10, F11, F12, F13],
                [F20, F21, F22, F23],
                [F30, F31, F32, F33],
            ],
            dtype=self.dtype,
        )
        # shape (4, 4, len(dts_tau)) -> (len(dts_tau), 4, 4) for easier indexing in Kalman filter
        F = moveaxis(F, -1, 0)
        return F

    def _construct_2C_torques_B_legacy(self, tauc, taus, Nc, Ns, dts):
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
        TE_COEF = [0, 0, 1 / 2, -1 / 6]
        TE_COEF.reverse()
        leading_2nd_order_decay = where(
            small_mask,
            polyval(array(TE_COEF, dtype=self.dtype), dts_tau),
            leading_2nd_order_decay,
        )
        # Keep tracer-safe: no Python boolean/assert on JAX arrays.
        # assert (leading_2nd_order_decay >= 0).all(), (
        #     f"exp(-dts/tau) - 1 + dts/tau cannot be negative: {leading_2nd_order_decay}"
        # )
        Na_tauSq_ = Na * tau**2 * leading_2nd_order_decay

        B0 = taus * Na_tauSq_ + Nb_dtsSq_half
        B1 = -tauc * Na_tauSq_ + Nb_dtsSq_half
        B2 = taus * Na_tau_1m_dts_over_tau_decay + Nb_dts
        B3 = -tauc * Na_tau_1m_dts_over_tau_decay + Nb_dts
        B = array(
            [B0, B1, B2, B3],
            dtype=self.dtype,
        )
        # shape (len(dts_tau), 4) for easier indexing in Kalman filter
        B = moveaxis(B, -1, 0)
        return B
