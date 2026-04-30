import numpy as np
import mpmath as mp


def make_KFmats_FQB(dts, omgc_dot):
    """
    Initialise Kalman matrices: F, Q, B, R.
    """
    F = _construct_transit_F(dts)
    B = _construct_control_B(dts, omgc_dot)
    Q = _construct_proccov_Q(dts)

    return F, Q, B


def initial_state_guess(phic_0, omgc_0, measurement_R, dt_av):
    """
    Initial states and covariances guess for Kalman filter input: x0, P0.
    """
    phic_0 = phic_0 * mp.mpf(1)
    omgc_0 = omgc_0 * mp.mpf(1)

    freq_cov = measurement_R[0] / (dt_av) ** 2

    x0 = mp.matrix([phic_0, omgc_0])
    P0 = mp.diag([measurement_R[0], freq_cov]) * mp.mpf(1)
    return x0, P0


def _construct_transit_F(dts):
    F = np.zeros((len(dts), 2, 2), dtype=mp.mpf)
    F[:, 0, 0] = np.ones(len(dts))
    F[:, 0, 1] = dts
    F[:, 1, 0] = np.zeros(len(dts))
    F[:, 1, 1] = np.ones(len(dts))
    return F


def _construct_control_B(dts, omgc_dot):
    B = np.zeros((len(dts), 2), dtype=mp.mpf)
    B[:, 0] = omgc_dot * dts**2 / 2
    B[:, 1] = omgc_dot * dts
    return B


def _construct_proccov_Q(dts):
    Q = np.zeros((len(dts), 2, 2), dtype=mp.mpf)
    return Q
