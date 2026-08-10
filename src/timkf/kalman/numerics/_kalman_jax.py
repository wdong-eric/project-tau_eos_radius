import jax
import jax.numpy as jnp
import jax.scipy as jsp
from jax import vmap


class JaxKalmanFilterBasics:
    """Basic JAX Kalman predict/update utilities used by higher-level wrappers."""

    def __init__(
        self,
        n_states: int,
    ):
        """
        Model and data should both use the same dtype.
        """
        self.n_states = n_states
        # save Identity matrix
        self._Id = jnp.eye(n_states, dtype=jnp.float64)

        self.op_dtype = jnp.float64  # operation dtype for numpy
        self.store_dtype = jnp.float64

    def predict(
        self, x: jnp.array, P: jnp.array, F: jnp.array, B: jnp.array, Q: jnp.array
    ):
        x_predict = F @ x + B
        P_predict = F @ P @ F.T + Q
        return x_predict, P_predict

    def update(
        self,
        xp: jnp.array,
        Pp: jnp.ndarray,
        y: jnp.array,
        H: jnp.array,
        R: jnp.array,
        dim_y,
    ):
        """
        Kalman filter update step.

        RETURNS:
            x_est: [jnp.array]
                estimated state
            P_est: [jnp.array]
                estimated state covariance matrix
            ll: float
                log likelihood of current measurement
        """
        P_HT = Pp @ H.T  # save intermediate step

        res = y - H @ xp
        S = H @ P_HT + R
        # direct inverse for computing K = P@H.T @ S^-1 is less precise than solving for K
        K = jsp.linalg.solve(S, P_HT.T, assume_a="pos").T  # assume S symmetric

        x_est = xp + K @ res
        I_minus_KH = self._Id - K @ H
        # Joseph formulation of covariance update: ensure symmetry & numerical stable
        P_est = I_minus_KH @ Pp @ I_minus_KH.T + K @ R @ K.T

        ll = self.log_likelihood_numpyType(res, S, dim_y)
        return x_est, P_est, ll, (res, S, K)

    def log_likelihood_numpyType(self, res, S, dim_y):
        dim_y = jnp.asarray(dim_y, dtype=jnp.float64)
        log_like = -0.5 * (
            # log determinant is more stable than log of determinant
            jnp.linalg.slogdet(S)[1]
            + res.T @ jnp.linalg.solve(S, res)
            + dim_y * jnp.log(2 * jnp.pi)
        )
        return log_like

    def run_skf(self, *, Fs, Bs, Hs, Qs, Rs, ys, x0, P0, obs_dim_by_epoch):
        def step(carry, inputs):
            x, P = carry
            F, B, Q, y, H, R, dim_y = inputs
            xpred, Ppred = self.predict(x, P, F, B, Q)
            x, P, ll, _ = self.update(xpred, Ppred, y, H, R, dim_y)
            return (x, P), (x, P, xpred, Ppred, ll)

        inputs = (Fs, Bs, Qs, ys[1:], Hs[1:], Rs[1:], obs_dim_by_epoch[1:])
        carry = (x0, P0)
        _, (xreturns, Preturns, xpreds, Ppreds, lls) = jax.lax.scan(step, carry, inputs)
        return lls, xreturns, Preturns, xpreds, Ppreds

    def run_skf_likelihood(self, *, Fs, Bs, Hs, Qs, Rs, ys, x0, P0, obs_dim_by_epoch):
        def step(carry, inputs):
            x, P = carry
            F, B, Q, y, H, R, dim_y = inputs
            xpred, Ppred = self.predict(x, P, F, B, Q)
            x, P, ll, _ = self.update(xpred, Ppred, y, H, R, dim_y)
            return (x, P), ll

        inputs = (Fs, Bs, Qs, ys[1:], Hs[1:], Rs[1:], obs_dim_by_epoch[1:])
        _, lls = jax.lax.scan(step, (x0, P0), inputs)
        return lls

    def run_skf_innovation_whitening(self, *, Fs, Bs, Hs, Qs, Rs, ys, x0, P0, basis):
        """Whiten observations and low-rank basis columns with one KF scan.

        ``basis[t]`` is aligned with observation epoch ``t + 1``.  Its columns
        are deterministic observation-space responses, so they share the KF
        covariance recursion but start from zero state response and receive no
        deterministic state forcing.
        """

        n_basis = int(basis.shape[-1])
        # the auxiliary response state X for \mathbf{\Upsilon}
        basis_state0 = jnp.zeros((self.n_states, n_basis), dtype=self.op_dtype)

        def step(carry, inputs):
            x, P, basis_state = carry
            F, B, Q, y, H, R, basis_epoch = inputs

            xpred, Ppred = self.predict(x, P, F, B, Q)
            P_HT = Ppred @ H.T
            innov = y - H @ xpred
            S = H @ P_HT + R
            chol_S = jnp.linalg.cholesky(S)
            K = jsp.linalg.cho_solve((chol_S, True), P_HT.T).T

            x = xpred + K @ innov
            I_minus_KH = self._Id - K @ H
            P = I_minus_KH @ Ppred @ I_minus_KH.T + K @ R @ K.T

            basis_pred = F @ basis_state
            basis_residual = basis_epoch - H @ basis_pred
            basis_state = basis_pred + K @ basis_residual

            # whiten the innovation and basis residuals 
            # by solving S^{1/2} z = innov and S^{1/2} b = basis_residual
            zp = jsp.linalg.solve_triangular(chol_S, innov, lower=True)
            whitened_basis = jsp.linalg.solve_triangular(
                chol_S, basis_residual, lower=True
            )
            # because we have gotten the Cholesky factor of S
            # det(S) = det(chol_S)^2, so log(det(S)) = 2 * sum(log(diag(chol_S)))
            logdet_S = 2.0 * jnp.sum(jnp.log(jnp.diag(chol_S)))
            return (x, P, basis_state), (zp, whitened_basis, logdet_S)

        inputs = (Fs, Bs, Qs, ys[1:], Hs[1:], Rs[1:], basis)
        _, (zp, whitened_basis, logdet_S) = jax.lax.scan(
            step,
            (x0, P0, basis_state0),
            inputs,
        )
        return zp, whitened_basis, jnp.sum(logdet_S)

    def run_pkf(self, *, Fs, Bs, Hs, Qs, Rs, ys, x0, P0):
        """Run the parallel filtering scan and return filtered posterior moments.

        Returns:
            bs: Filtered state means at each update epoch. These are the same
                quantities as `x_filt` from `run_skf()`.
            Cs: Filtered state covariances at each update epoch. These are the
                same quantities as `P_filt` from `run_skf()`.
        """
        initial_elements = make_associative_filtering_elements(
            Fs, Bs, Hs, Qs, Rs, ys, x0, P0
        )
        _, bs, Cs, _, _ = jax.lax.associative_scan(
            filtering_assoc_operator, initial_elements
        )
        # The scan stores the filtered posterior moments in the `b` and `C`
        # slots of each prefix element.
        x_filt = bs
        P_filt = Cs
        return x_filt, P_filt

    def run_pkf_likelihood(self, *, Fs, Bs, Hs, Qs, Rs, ys, x0, P0, obs_dim_by_epoch):
        """Compute per-epoch likelihoods from parallel-filtered posteriors.

        The parallel scan first produces all filtered posteriors `(x_filt, P_filt)`.
        With those in hand, every predicted pair `(x_pred[t], P_pred[t])` can be formed independently from either `(x0, P0)` or the previous filtered posterior, so the innovation likelihoods can also be evaluated in parallel across epochs.
        """
        x_filt, P_filt = self.run_pkf(
            Fs=Fs,
            Bs=Bs,
            Hs=Hs,
            Qs=Qs,
            Rs=Rs,
            ys=ys,
            x0=x0,
            P0=P0,
        )

        x_pred0, P_pred0 = self.predict(x0, P0, Fs[0], Bs[0], Qs[0])
        x_pred_rest, P_pred_rest = vmap(self.predict)(
            x_filt[:-1],
            P_filt[:-1],
            Fs[1:],
            Bs[1:],
            Qs[1:],
        )
        x_pred = jnp.concatenate([jnp.expand_dims(x_pred0, axis=0), x_pred_rest])
        P_pred = jnp.concatenate([jnp.expand_dims(P_pred0, axis=0), P_pred_rest])

        lls = vmap(
            lambda xp, Pp, y, H, R, dim_y: self.log_likelihood_numpyType(
                y - H @ xp,
                H @ Pp @ H.T + R,
                dim_y,
            )
        )(x_pred, P_pred, ys[1:], Hs[1:], Rs[1:], obs_dim_by_epoch[1:])
        return lls, x_filt, P_filt, x_pred, P_pred


def first_filtering_element(F01, B0, H1, Q0, R1, y1, x0, P0):
    """Construct the first associative element using prior `(x0, P0)` and `y1`."""
    F, B, H, Q, R = F01, B0, H1, Q0, R1
    xp1 = F @ x0 + B
    Pp1 = F @ P0 @ F.T + Q
    S1 = H @ Pp1 @ H.T + R
    # direct inverse for computing (K@S).T = P@H.T is less precise than solving for K
    CF, LOW = jsp.linalg.cho_factor(S1)
    # assume S1,Pp1 symmetric
    # K1 = jsp.linalg.solve(S1, H @ Pp1, assume_a="pos").T
    K1 = jsp.linalg.cho_solve((CF, LOW), H @ Pp1).T

    A1 = jnp.zeros_like(F)
    b1 = xp1 + K1 @ (y1 - H @ xp1)
    C1 = Pp1 - K1 @ S1 @ K1.T

    # assume S1 symmetric
    eta1 = F.T @ H.T @ jsp.linalg.cho_solve((CF, LOW), y1 - H @ B)
    J1 = F.T @ H.T @ jsp.linalg.cho_solve((CF, LOW), H @ F)
    return A1, b1, C1, J1, eta1


def generic_filtering_element(F, B, H, Q, R, y):
    """Construct an associative element for a non-initial time step."""
    S = H @ Q @ H.T + R
    CF, LOW = jsp.linalg.cho_factor(S)
    K = jsp.linalg.cho_solve((CF, LOW), H @ Q).T  # assume S,Q symmetric
    I_minus_KH = jnp.eye(F.shape[0]) - K @ H
    res = y - H @ B

    A = I_minus_KH @ F
    b = B + K @ res
    C = I_minus_KH @ Q
    eta = F.T @ H.T @ jsp.linalg.cho_solve((CF, LOW), res)
    J = F.T @ H.T @ jsp.linalg.cho_solve((CF, LOW), H @ F)
    return A, b, C, J, eta


@vmap
def filtering_assoc_operator(elem_i, elem_j):
    """Associative merge operator for filtering elements `(A, b, C, J, eta)`."""
    A1, b1, C1, J1, eta1 = elem_i
    A2, b2, C2, J2, eta2 = elem_j
    dim = A1.shape[0]
    I_eye = jnp.eye(dim)

    I_C1J2 = I_eye + C1 @ J2
    temp = jsp.linalg.solve(I_C1J2.T, A2.T).T
    A = temp @ A1
    b = temp @ (b1 + C1 @ eta2) + b2
    C = temp @ C1 @ A2.T + C2

    I_J2C1 = I_eye + J2 @ C1
    temp = jsp.linalg.solve(I_J2C1.T, A1).T

    eta = temp @ (eta2 - J2 @ b1) + eta1
    J = temp @ J2 @ A1 + J1

    return A, b, C, J, eta


def make_associative_filtering_elements(Fs, Bs, Hs, Qs, Rs, ys, x0, P0):
    """Build parallel filtering scan elements from explicit Kalman inputs.

    The returned tuple has slots `(A, b, C, J, eta)`.
    After running `jax.lax.associative_scan(...)` with `filtering_assoc_operator`, the prefix values stored in `b` and `C` are the filtered posterior moments `(x_filt, P_filt)` at each update epoch.
    """
    first_elems = first_filtering_element(
        Fs[0],
        Bs[0],
        Hs[1],
        Qs[0],
        Rs[1],
        ys[1],
        x0,
        P0,
    )
    scan_idx = jnp.arange(1, len(Fs)).astype(int)
    generic_elems = vmap(
        lambda t: generic_filtering_element(
            Fs[t],
            Bs[t],
            Hs[t + 1],
            Qs[t],
            Rs[t + 1],
            ys[t + 1],
        )
    )(scan_idx)
    return tuple(
        jnp.concatenate([jnp.expand_dims(first_elem, axis=0), generic_elem])
        for first_elem, generic_elem in zip(first_elems, generic_elems)
    )
