"""jax implementation of two-component phase model (numpy -> jax.numpy)"""
# TODO: add DM related modifications

from typing import Literal

import jax
from jax.numpy import finfo, float64, array, asarray, where, arange
from jax.numpy import ceil, log10, expm1, abs, diagflat, empty, polyval, zeros, ones
from ....base import ModelConfig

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
    def __init__(self, model_config: ModelConfig):
        self.model_config = model_config
        # self.xp = get_backend(model_config.numeric_impl)

    def basic_setup(self):
        self.dtype = float64
        self.highest_leading_order: int = 3
        # this is set by knowing np.finfo(np.float64).eps ~ 1e-16 and our leading order is x^3
        # because eps is the machine epsilon such that 1 + eps != 1; similar to computing exp - 1
        self.TAYLOR_THRESHOLD = 10 ** ceil(
            log10((finfo(self.dtype).eps) ** (1 / self.highest_leading_order))
        )  # float64 -> 1e-5

        if self.model_config.Omega_ref is None:
            raise NotImplementedError(
                "Omega_ref cannot be None for JaxTwoComponentPhaseWithDM"
            )
        self.Omega_ref = self.model_config.Omega_ref
        self.Omega_dot_ref = self.model_config.Omega_dot_ref

    @staticmethod
    def param_map(params: dict):
        TAU, LAG, OMGC_DOT = (
            params["tau"],
            params["lag"],
            params["omgc_dot"],
        )
        RATIO = params["ratio"] if "ratio" in params else (1 / params["xs"] - 1)

        taus = (1 + RATIO) * TAU
        tauc = (1 + RATIO) / RATIO * TAU
        Nc = OMGC_DOT + RATIO / (1 + RATIO) * LAG / TAU
        Ns = OMGC_DOT - LAG / TAU * (1 + RATIO) ** -1
        Qc = params["Qc"]
        Qs = (
            params["Qs"]
            if "Qs" in params
            else Qc * ((1 / params["tauprime"] ** 2) - (1 / taus**2)) * tauc**2
        )

        return (
            float64(tauc),
            float64(taus),
            float64(Qc),
            float64(Qs),
            float64(Nc),
            float64(Ns),
        )

    def build_2CDM_FQBHR(
        self,
        params,
        dts,
        R_orig,
        K_DM: float = 4.148808e3,  # MHz -> seconds for DM in pc cm^-3)
    ) -> tuple[Literal["F", "Q", "B", "H", "R"]]:
        """
        Build Kalman matrices: F, Q, B, H, R for the two-component phase model with DM.
        """
        tauc, taus, Qc, Qs, Nc, Ns = self.param_map(params)

        dts = asarray(dts, dtype=self.dtype)
        self.dts_tau = dts / float64(params["tau"])
        # jnp.expm1 does not support dtype specification, make sure the input is already in dtype
        self.decay_m1 = expm1(-self.dts_tau)
        self.decay = self.decay_m1 + 1
        assert (-self.decay_m1 >= 0).all(), (
            "1 - exp_neg_dts_over_tau cannot be negative"
        )
        self.small_mask = abs(self.dts_tau) < self.TAYLOR_THRESHOLD
        self.small_dts_tau = self.dts_tau[self.small_mask]

        F = self._construct_transit_F(tauc, taus)
        Q = self._construct_proccov_Q(tauc, taus, Qc, Qs)
        B = self._construct_control_B(tauc, taus, Nc, Ns, dts)
        R = self._construct_2CDM_meascov_R(
            len(dts),
            1,  # only one band for now, can be easily modified to multiple bands by changing the mask_band input
            ones(
                len(dts)
            ),  # all ones for now, can be modified to mask certain epochs/bands
            R_orig=R_orig,
            EFAC=params["EFAC"],
            EQUAD=params["EQUAD"],
            jitter=params.get("jitter", None),
        )
        H = self._construct_2CDM_measmat_H(
            len(dts),
            1,  # only one band for now, can be easily modified to multiple bands by changing the mask_band input
            ones(
                len(dts)
            ),  # all ones for now, can be modified to mask certain epochs/bands
            nu_ep=params.get(
                "nu_ep", 1e60
            ),  # only needed for DM contribution to H, set to 0 if not provided
            omega_ref=self.Omega_ref,
            K_DM=K_DM,
        )

        return F, Q, B, H, R

    def build_2C_FQB(self, params, dts):
        """
        Initialise Kalman matrices: F, Q, B.
        """
        tauc, taus, Qc, Qs, Nc, Ns = self.param_map(params)

        dts = asarray(dts, dtype=self.dtype)
        self.dts_tau = dts / float64(params["tau"])
        # jnp.expm1 does not support dtype specification, make sure the input is already in dtype
        self.decay_m1 = expm1(-self.dts_tau)
        self.decay = self.decay_m1 + 1
        assert (-self.decay_m1 >= 0).all(), (
            "1 - exp_neg_dts_over_tau cannot be negative"
        )
        self.small_mask = abs(self.dts_tau) < self.TAYLOR_THRESHOLD
        self.small_dts_tau = self.dts_tau[self.small_mask]

        F = self._construct_2C_transit_F(tauc, taus)
        Q = self._construct_2C_proccov_Q(tauc, taus, Qc, Qs)
        B = self._construct_2C_torques_B(tauc, taus, Nc, Ns, dts)

        return F, Q, B

    def initial_state_guess(self, params: dict, measurement_R, dt_av):
        """
        Initial states and covariances guess for Kalman filter input: x0, P0.
        """
        tauc, taus, _, _, Nc, Ns = self.param_map(params)
        lag = (tauc * taus / (tauc + taus)) * (Nc - Ns)
        phic_0 = self.dtype(params.get("phic_0"))
        phis_0 = self.dtype(params.get("phis_0"))
        omgc_0 = self.dtype(params["omgc_0"])
        omgs_0 = (
            omgc_0 - lag if params.get("omgs_0", None) is None else params["omgs_0"]
        )
        # when not residualised, Omega_ref = 0
        omgc_0 = omgc_0 - self.Omega_ref
        omgs_0 = omgs_0 - self.Omega_ref

        phase_cov = measurement_R[0]
        freq_cov = phase_cov / (dt_av) ** 2

        X0 = array([phic_0, phis_0, omgc_0, omgs_0], dtype=self.dtype)
        P0 = diagflat(
            array([phase_cov, phase_cov, freq_cov, freq_cov], dtype=self.dtype)
        )

        return X0, P0

    def _construct_transit_F(self, tauc, taus):
        F_2C = self._construct_2C_transit_F(tauc, taus)
        F_DM = array([1], dtype=self.dtype)
        F = zeros((len(self.dts_tau), 5, 5))
        F = F.at[:, :4, :4].set(F_2C)
        F = F.at[:, 4, 4].set(F_DM)
        return F

    def _construct_proccov_Q(self, tauc, taus, Qc, Qs, dts, Qdm):
        Q_2C = self._construct_2C_proccov_Q(tauc, taus, Qc, Qs)
        Q_DM = array([Qdm * dts**2 / 2], dtype=self.dtype)  # simple random walk for DM
        Q = zeros((len(self.dts_tau), 5, 5))
        Q = Q.at[:, :4, :4].set(Q_2C)
        Q = Q.at[:, 4, 4].set(Q_DM)
        return Q

    def _construct_control_B(self, tauc, taus, Nc, Ns, dts):
        B_2C = self._construct_2C_torques_B(tauc, taus, Nc, Ns, dts)
        B_DM = array([0], dtype=self.dtype)  # no external drives for DM
        B = zeros((len(self.dts_tau), 5))
        B = B.at[:, :4].set(B_2C)
        B = B.at[:, 4].set(B_DM)
        return B

    def _construct_2C_proccov_Q(self, tauc, taus, Qc, Qs):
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
        small_dts_tau = self.small_dts_tau
        ## Sig matrices scaled, e.g. by tau^3
        Sig_AA = Qaa * (leading_2nd_order_decay - (1 / 2) * decay_m1_sq)
        # # manual Taylor expansion for small dts/tau - Sig_AA
        TE_COEF = [0, 0, 0, 1 / 3, -1 / 4]
        TE_COEF.reverse()
        Sig_AA = Sig_AA.at[small_mask].set(
            Qaa * polyval(array(TE_COEF, dtype=self.dtype), small_dts_tau)
        )
        Sig_BB = Qbb * dts_tau**3 / 3
        Sig_AB = Qab * (another_leading_2nd_order_decay + dts_tau**2 / 2)
        # # manual Taylor expansion for small dts/tau - Sig_AB
        TE_COEF = [0, 0, 0, 1 / 3, -1 / 8]
        TE_COEF.reverse()
        Sig_AB = Sig_AB.at[small_mask].set(
            Qab * polyval(array(TE_COEF, dtype=self.dtype), small_dts_tau)
        )

        ## Sig matrices scaled, e.g. by tau^2
        Sig_Aa = Qaa * decay_m1_sq / 2
        Sig_Ba = -Qab * another_leading_2nd_order_decay
        # # manual Taylor expansion for small dts/tau - Sig_Ba
        TE_COEF = [0, 0, -1 / 2, 1 / 3]
        TE_COEF.reverse()
        Sig_Ba = Sig_Ba.at[small_mask].set(
            -Qab * polyval(array(TE_COEF, dtype=self.dtype), small_dts_tau)
        )
        Sig_Ab = Qab * leading_2nd_order_decay
        # # manual Taylor expansion for small dts/tau - Sig_Ab
        TE_COEF = [0, 0, 1 / 2, -1 / 6]
        TE_COEF.reverse()
        Sig_Ab = Sig_Ab.at[small_mask].set(
            Qab * polyval(array(TE_COEF, dtype=self.dtype), small_dts_tau)
        )
        Sig_Bb = Qbb * dts_tau**2 / 2

        ## Sig matrices scaled, e.g. by tau
        Sig_aa = -Qaa * decay_sq_m1 / 2
        Sig_ab = -Qab * decay_m1
        Sig_bb = Qbb * dts_tau

        Q = empty((len(self.dts_tau), 4, 4))
        # tau**3 terms
        Q = Q.at[:, 0, 0].set((taus**2 * Sig_AA + 2 * taus * Sig_AB + Sig_BB) * tau**3)
        Q = Q.at[:, 0, 1].set(
            (-taus * tauc * Sig_AA + (taus - tauc) * Sig_AB + Sig_BB) * tau**3
        )
        Q = Q.at[:, 1, 1].set((tauc**2 * Sig_AA - 2 * tauc * Sig_AB + Sig_BB) * tau**3)
        Q = Q.at[:, 1, 0].set(Q[:, 0, 1].copy())
        # tau**2 terms
        Q = Q.at[:, 0, 2].set(
            (taus**2 * Sig_Aa + taus * Sig_Ba + taus * Sig_Ab + Sig_Bb) * tau**2
        )
        Q = Q.at[:, 0, 3].set(
            (-taus * tauc * Sig_Aa - tauc * Sig_Ba + taus * Sig_Ab + Sig_Bb) * tau**2
        )
        Q = Q.at[:, 1, 2].set(
            (-taus * tauc * Sig_Aa + taus * Sig_Ba - tauc * Sig_Ab + Sig_Bb) * tau**2
        )
        Q = Q.at[:, 1, 3].set(
            (tauc**2 * Sig_Aa - tauc * Sig_Ba - tauc * Sig_Ab + Sig_Bb) * tau**2
        )
        Q = Q.at[:, 2, 0].set(Q[:, 0, 2].copy())
        Q = Q.at[:, 2, 1].set(Q[:, 1, 2].copy())
        Q = Q.at[:, 3, 0].set(Q[:, 0, 3].copy())
        Q = Q.at[:, 3, 1].set(Q[:, 1, 3].copy())
        # tau terms
        Q = Q.at[:, 2, 2].set((taus**2 * Sig_aa + 2 * taus * Sig_ab + Sig_bb) * tau)
        Q = Q.at[:, 2, 3].set(
            (-tauc * taus * Sig_aa - tauc * Sig_ab + taus * Sig_ab + Sig_bb) * tau
        )
        Q = Q.at[:, 3, 3].set((tauc**2 * Sig_aa - 2 * tauc * Sig_ab + Sig_bb) * tau)
        Q = Q.at[:, 3, 2].set(Q[:, 2, 3].copy())

        return Q

    def _construct_2C_transit_F(self, tauc, taus):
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
        TE_COEF.reverse()
        TE_COEF = array(TE_COEF, dtype=self.dtype)
        # different syntax for jnp array as they are immutable
        leading_2nd_order_decay = leading_2nd_order_decay.at[small_mask].set(
            polyval(TE_COEF, small_dts_tau)
        )
        # leading_2nd_order_decay[small_mask] = polyval(small_dts_tau, TE_COEF)
        assert (leading_2nd_order_decay >= 0).all(), (
            f"exp(-dts/tau) - 1 + dts/tau cannot be negative: {leading_2nd_order_decay}"
        )

        # Initialize F with direct assignments
        F = empty((len(dts_tau), 4, 4), dtype=self.dtype)
        F = F.at[:, 0, 0].set(1)
        F = F.at[:, 0, 1].set(0)
        F = F.at[:, 0, 2].set(tau**2 * (-decay_m1 / tauc + dts_tau / taus))
        F = F.at[:, 0, 3].set(tau**2 * leading_2nd_order_decay / tauc)

        F = F.at[:, 1, 0].set(0)
        F = F.at[:, 1, 1].set(1)
        F = F.at[:, 1, 2].set(tau**2 * leading_2nd_order_decay / taus)
        F = F.at[:, 1, 3].set(tau**2 * (-decay_m1 / taus + dts_tau / tauc))

        F = F.at[:, 2, 0].set(0)
        F = F.at[:, 2, 1].set(0)
        F = F.at[:, 2, 2].set((tauc + taus * decay) / (tauc + taus))
        F = F.at[:, 2, 3].set(-tau * decay_m1 / tauc)

        F = F.at[:, 3, 0].set(0)
        F = F.at[:, 3, 1].set(0)
        F = F.at[:, 3, 2].set(-tau * decay_m1 / taus)
        F = F.at[:, 3, 3].set((taus + tauc * decay) / (tauc + taus))

        return F

    def _construct_2C_torques_B(self, tauc, taus, Nc, Ns, dts):
        tau = (tauc * taus) / (tauc + taus)
        Na = (Nc - Ns) / (tauc + taus)
        Nb = (tauc * Nc + taus * Ns) / (tauc + taus)
        if self.Omega_dot_ref is not None:
            Nb = Nb - self.Omega_dot_ref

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
        TE_COEF.reverse()
        leading_2nd_order_decay = leading_2nd_order_decay.at[small_mask].set(
            polyval(array(TE_COEF, dtype=self.dtype), small_dts_tau)
        )
        assert (leading_2nd_order_decay >= 0).all(), (
            f"exp(-dts/tau) - 1 + dts/tau cannot be negative: {leading_2nd_order_decay}"
        )
        Na_tauSq_ = Na * tau**2 * leading_2nd_order_decay

        B = zeros((len(dts_tau), 4))
        # Assign values to B matrix
        B = B.at[:, 0].set(taus * Na_tauSq_ + Nb_dtsSq_half)
        B = B.at[:, 1].set(-tauc * Na_tauSq_ + Nb_dtsSq_half)
        B = B.at[:, 2].set(taus * Na_tau_1m_dts_over_tau_decay + Nb_dts)
        B = B.at[:, 3].set(-tauc * Na_tau_1m_dts_over_tau_decay + Nb_dts)
        return B

    def _construct_2C_meascov_R(self, R_orig, EFAC, EQUAD):
        return R_orig * EFAC**2 + EQUAD**2

    def _construct_2CDM_meascov_R(
        self, nepochs, nbands, mask_band, R_orig, EFAC, EQUAD, jitter=None
    ):
        NE, NB = nepochs, nbands
        # ========== R ==========
        # base diagonal R_orig, (nepochs, nbands)
        diag = R_orig * EFAC**2 + EQUAD**2
        # mask missing by huge variance
        HUGE = 1e20
        diag = where(mask_band > 0, diag, HUGE)

        R = zeros((NE, NB, NB))
        R = R.at[:, arange(NB), arange(NB)].set(diag)

        # within-epoch correlated jitter: J * 1 1^T
        if jitter:
            # only correlate present entries: outer(mask, mask)
            mm = mask_band[:, :, None] * mask_band[:, None, :]
            R = R + jitter * mm
        return R

    def _construct_2CDM_measmat_H(
        self,
        nepochs,
        nbands,
        mask_band,
        *,
        omega_ref,
        nu_ep,
        K_DM,
    ):
        NE, NB = nepochs, nbands
        N_STATES = 5  # [phi_c, phi_s, Omega_c, Omega_s, DM]
        # ========== H ==========
        beta = omega_ref * K_DM / (nu_ep**2)  # (nepochs, nbands)
        H = zeros((NE, NB, N_STATES))
        H = H.at[:, :, 0].set(1.0 * mask_band)  # we only observe phi_c
        H = H.at[:, :, 4].set(
            beta * mask_band
        )  # DM contribution only for the masked (observed) band

        return H
