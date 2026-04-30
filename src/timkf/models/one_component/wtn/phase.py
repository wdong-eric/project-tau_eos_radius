import numpy as np
from mpmath import mp
from .numerics.mpmath import make_KFmats_FQB, initial_state_guess


class WTNPhaseModel:
    """
    White timing noise model for Kalman filter that takes phase data as input.
    This model only fits for deterministic pulsar parameters (freq_dot), EFAC and EQUAD.

    Parameters:
        model_config: ModelConfig object. See models/base.py for details.
        times: Pulsar emission times
        data: phase measurements
        measurement_cov:
            measurement covariance (assumed just take the diagonal elements)
        measurement_matrix:
            measurement matrix. Default is [[1.0, 0.0]] for phase data.
    """

    N_STATES = 2

    def __init__(
        self,
        times,
        data,
        meas_cov_diag,
        numeric_impl="mpmath",
    ):
        self.times = times
        self.data = data  # phase measurements
        self.R_orig = meas_cov_diag.copy()
        self.numeric_impl = numeric_impl

        if self.numeric_impl != "mpmath":
            raise ValueError("Only mpmath is supported")
        self.n_states = self.N_STATES
        self.n_obs = len(self.times)
        self.T_obs = self.times[-1] - self.times[0]

        self.dts = np.diff(self.times)

    def prepare(self, params):
        """
        Prepare the Kalman filter essentials: F, Q, B, R, x0, P0.
        """
        self.params = params
        self.F, self.Q, self.B = make_KFmats_FQB(self.dts, self.params["omgc_dot"])
        self.x0, self.P0 = initial_state_guess(
            self.params["phic_0"],
            self.params["omgc_0"],
            self.params["omgc_dot"],
            self.T_obs / self.n_obs,
        )
