import numpy as np

from timkf import NP_LONGDOUBLE_TYPE


class NumpyKalmanFilterBasics:
    def __init__(
        self,
        n_states: int,
    ):
        """
        Model and data should both use the same dtype.
        """
        # save Identity matrix
        self._I_np = np.eye(n_states, dtype=NP_LONGDOUBLE_TYPE)

        self.op_dtype = NP_LONGDOUBLE_TYPE  # operation dtype for numpy
        self.store_dtype = np.float64

    def predict(self, x: np.array, P: np.array, F: np.array, B: np.array, Q: np.array):
        """
        Kalman filter prediction step.

        PARAMETERS
        -------------------------------
        - x: [np.array]
            previous state estimate
        - P: [np.array]
            state covariance matrix
        - F: [np.array]
            state transition matrix
        - B: [np.array]

        - Q: [np.array]
            process noise covariance matrix

        RETURNS
        -------------------------------
        - x_predict: [np.array]
            predicted state estimate: F @ x + B
        - P_predict: [np.array]
            predicted state covariance matrix: F @ P @ F.T + Q
        """
        x_predict = F @ x + B
        P_predict = F @ P @ F.T + Q
        return x_predict, P_predict

    def update(
        self,
        xp: np.array,
        Pp: np.ndarray,
        y: np.array,
        H: np.array,
        R: np.array,
        dim_y,
    ):
        """
        Kalman filter update step.
        -------------------------------
        - xp: [np.array]
            predicted state estimate
        - Pp: [np.array]
            predicted state covariance matrix
        - y: [np.array]
            measurement
        - H: [np.array]
            measurement matrix
        - R: [np.array]
            measurement noise covariance matrix

        RETURNS
        -------------------------------
        - x_est: [np.array]
            estimated state
        - P_est: [np.array]
            estimated state covariance matrix
        - ll: float
            log likelihood of current measurement
        """
        P_HT = Pp @ H.T  # save intermediate step

        res = y - H @ xp
        S = H @ P_HT + R
        # direct inverse for computing K = P@H.T @ S^-1 is less precise than solving for K
        K = np.linalg.solve(S, P_HT.T).T  # assume S symmetric

        x_est = xp + K @ res
        I_minus_KH = self._I_np - K @ H
        # Joseph formulation of covariance update: ensure symmetry & numerical stable
        P_est = I_minus_KH @ Pp @ I_minus_KH.T + K @ R @ K.T

        ll = self.log_likelihood_numpyType(res, S, dim_y)
        return x_est, P_est, ll, (res, S, K)

    def log_likelihood_numpyType(self, res, S, dim_y):
        dim_y = NP_LONGDOUBLE_TYPE(dim_y)
        log_like = -0.5 * (
            # log determinant is more stable than log of determinant
            np.linalg.slogdet(S)[1]
            + res.T @ np.linalg.solve(S, res)
            + dim_y * np.log(2 * np.pi)
        )
        return log_like

    def run_skf(self, Fs, Bs, Hs, Qs, Rs, ys, x0, P0, obs_dim_by_epoch):
        x = x0.copy()
        P = P0.copy()
        n_obs = int(np.asarray(ys).shape[0])
        n_states = int(np.asarray(Hs[0]).shape[-1])
        obs_dims = np.asarray(obs_dim_by_epoch, dtype=np.int32)

        lls = np.zeros(n_obs, dtype=self.store_dtype)
        x_f = np.zeros((n_obs, n_states), dtype=self.store_dtype)
        x_p = np.zeros((n_obs, n_states), dtype=self.store_dtype)
        P_f = np.zeros((n_obs, n_states, n_states), dtype=self.store_dtype)
        P_p = np.zeros((n_obs, n_states, n_states), dtype=self.store_dtype)
        residuals: list[np.ndarray] = []
        Ss: list[np.ndarray] = []
        Ks: list[np.ndarray] = []

        for epoch in range(n_obs):
            if epoch == 0:
                xp, Pp = x, P
            else:
                step = epoch - 1
                xp, Pp = self.predict(x, P, Fs[step], Bs[step], Qs[step])
            x, P, ll, (res, S, K) = self.update(
                xp, Pp, ys[epoch], Hs[epoch], Rs[epoch], obs_dims[epoch]
            )

            lls[epoch] = np.asarray(ll, dtype=self.store_dtype)
            x_f[epoch] = np.asarray(x).reshape(n_states)
            P_f[epoch] = np.asarray(P).reshape((n_states, n_states))
            x_p[epoch] = np.asarray(xp).reshape(n_states)
            P_p[epoch] = np.asarray(Pp).reshape((n_states, n_states))
            residuals.append(np.asarray(res))
            Ss.append(np.asarray(S))
            Ks.append(np.asarray(K))

        return lls, x_f, P_f, x_p, P_p, residuals, Ss, Ks
