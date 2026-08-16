import jax
import jax.numpy as jnp
import jax.scipy as jsp
from jax import vmap


def log_likelihood(vec, chol_cov, dim_y):
    dim_y = jnp.asarray(dim_y, dtype=jnp.float64)
    # because we pass the Cholesky factor of S
    # det(S) = det(chol_S)^2, so log(det(S)) = 2 * sum(log(diag(chol_S)))
    logdet_cov = 2.0 * jnp.sum(jnp.log(jnp.diag(chol_cov)))
    log_like = -0.5 * (
        # log determinant is more stable than log of determinant
        logdet_cov
        + vec.T @ jsp.linalg.cho_solve((chol_cov, True), vec)
        + dim_y * jnp.log(2 * jnp.pi)
    )
    return log_like


def predict_state(x: jnp.array, F: jnp.array, B: jnp.array):
    x_predict = F @ x + B
    return x_predict


def predict_covariance(P: jnp.array, F: jnp.array, Q: jnp.array):
    P_predict = F @ P @ F.T + Q
    return P_predict


def update_state(x_predict: jnp.array, K: jnp.array, innovation: jnp.array):
    x_update = x_predict + K @ innovation
    return x_update


def update_covariance(P_predict: jnp.array, K: jnp.array, H: jnp.array, R: jnp.array):
    I_minus_KH = jnp.eye(P_predict.shape[0], dtype=jnp.float64) - K @ H
    # Joseph formulation of covariance update: ensure symmetry & numerical stable
    P_update = I_minus_KH @ P_predict @ I_minus_KH.T + K @ R @ K.T
    return P_update


def _prepend_initial_transition(Fs, Bs, Qs):
    """Prepend the identity propagation used to observe the prior at epoch 0."""

    identity = jnp.eye(Fs.shape[-1], dtype=Fs.dtype)[None, :, :]
    return (
        jnp.concatenate((identity, Fs), axis=0),
        jnp.concatenate((jnp.zeros_like(Bs[:1]), Bs), axis=0),
        jnp.concatenate((jnp.zeros_like(Qs[:1]), Qs), axis=0),
    )


def step_epoch(x_P, FBQyHR):
    x, P = x_P
    F, B, Q, y, H, R = FBQyHR
    xpred = predict_state(x, F, B)
    Ppred = predict_covariance(P, F, Q)

    P_HT = Ppred @ H.T  # save intermediate step

    innov = y - H @ xpred
    S = H @ P_HT + R
    # direct inverse for computing K = P@H.T @ S^-1 is less precise than solving for K
    chol_S = jnp.linalg.cholesky(S)
    K = jsp.linalg.cho_solve((chol_S, True), P_HT.T).T  # assume S symmetric

    x = update_state(xpred, K, innov)
    P = update_covariance(Ppred, K, H, R)
    return (x, P), (innov, chol_S, K, xpred, Ppred)


def step_epoch_whitening(carry, inputs):
    x, P, Xi_state = carry
    F, B, Q, y, H, R, Upsilon_epoch = inputs

    (x, P), (innov, chol_S, K, _, _) = step_epoch((x, P), (F, B, Q, y, H, R))

    Xi_pred = F @ Xi_state
    Upsilon_innov = Upsilon_epoch - H @ Xi_pred
    Xi_state = Xi_pred + K @ Upsilon_innov

    # whiten the innovation and basis residuals
    # by solving L z = innov and L b = Upsilon_innov; S = L L^T
    zp = jsp.linalg.solve_triangular(chol_S, innov, lower=True)
    whitened_upsilon_epoch = jsp.linalg.solve_triangular(chol_S, Upsilon_innov, lower=True)
    # because we have gotten the Cholesky factor of S
    # det(S) = det(chol_S)^2, so log(det(S)) = 2 * sum(log(diag(chol_S)))
    logdet_S = 2.0 * jnp.sum(jnp.log(jnp.diag(chol_S)))
    return (x, P, Xi_state), (zp, whitened_upsilon_epoch, logdet_S)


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
        self.op_dtype = jnp.float64

    def run_skf(self, *, Fs, Bs, Hs, Qs, Rs, ys, x0, P0, obs_dim_by_epoch):
        def step(carry, inputs):
            F, B, Q, y, H, R, dim_y = inputs
            (x, P), (innov, chol_S, _, xpred, Ppred) = step_epoch(
                carry, (F, B, Q, y, H, R)
            )
            ll = log_likelihood(innov, chol_S, dim_y)
            return (x, P), (x, P, xpred, Ppred, ll)

        scan_Fs, scan_Bs, scan_Qs = _prepend_initial_transition(Fs, Bs, Qs)
        inputs = (scan_Fs, scan_Bs, scan_Qs, ys, Hs, Rs, obs_dim_by_epoch)
        carry = (x0, P0)
        _, (xreturns, Preturns, xpreds, Ppreds, lls) = jax.lax.scan(step, carry, inputs)
        return lls, xreturns, Preturns, xpreds, Ppreds

    def run_skf_likelihood(self, *, Fs, Bs, Hs, Qs, Rs, ys, x0, P0, obs_dim_by_epoch):
        def step(carry, inputs):
            F, B, Q, y, H, R, dim_y = inputs
            (x, P), (innov, chol_S, _, _, _) = step_epoch(carry, (F, B, Q, y, H, R))
            ll = log_likelihood(innov, chol_S, dim_y)
            return (x, P), ll

        scan_Fs, scan_Bs, scan_Qs = _prepend_initial_transition(Fs, Bs, Qs)
        inputs = (scan_Fs, scan_Bs, scan_Qs, ys, Hs, Rs, obs_dim_by_epoch)
        _, lls = jax.lax.scan(step, (x0, P0), inputs)
        return lls

    def run_skf_innovation_whitening(self, *, Fs, Bs, Hs, Qs, Rs, ys, x0, P0, basis):
        """Whiten observations and low-rank basis columns with one KF scan.

        ``basis[t]`` is aligned with observation epoch ``t``.  Its columns are
        deterministic observation-space responses, so they share the KF
        covariance recursion but start from zero state response and receive no
        deterministic state forcing.
        """

        n_basis = int(basis.shape[-1])
        # the auxiliary response state X for \mathbf{\Upsilon}
        Xi_state0 = jnp.zeros((self.n_states, n_basis), dtype=self.op_dtype)

        scan_Fs, scan_Bs, scan_Qs = _prepend_initial_transition(Fs, Bs, Qs)
        inputs = (scan_Fs, scan_Bs, scan_Qs, ys, Hs, Rs, basis)
        _, (zp, whitened_upsilon, logdet_S) = jax.lax.scan(
            step_epoch_whitening,
            (x0, P0, Xi_state0),
            inputs,
        )
        return zp, whitened_upsilon, jnp.sum(logdet_S)

    def run_pkf(self, *, Fs, Bs, Hs, Qs, Rs, ys, x0, P0):
        """Run the parallel filtering scan and return filtered posterior moments.

        Returns:
            bs: Filtered state means at each observation epoch. These are the same
                quantities as `x_filt` from `run_skf()`.
            Cs: Filtered state covariances at each observation epoch. These are the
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

        x_pred0 = x0
        P_pred0 = P0
        x_pred_rest = vmap(predict_state)(x_filt[:-1], Fs, Bs)
        P_pred_rest = vmap(predict_covariance)(P_filt[:-1], Fs, Qs)

        x_pred = jnp.concatenate([jnp.expand_dims(x_pred0, axis=0), x_pred_rest])
        P_pred = jnp.concatenate([jnp.expand_dims(P_pred0, axis=0), P_pred_rest])

        lls = vmap(
            lambda xp, Pp, y, H, R, dim_y: log_likelihood(
                y - H @ xp,
                jnp.linalg.cholesky(H @ Pp @ H.T + R),
                dim_y,
            )
        )(x_pred, P_pred, ys, Hs, Rs, obs_dim_by_epoch)
        return lls, x_filt, P_filt, x_pred, P_pred


def first_filtering_element(F0, B0, H0, Q0, R0, y0, x0, P0):
    """Construct the first associative element from the epoch-0 prior."""
    F, B, H, Q, R = F0, B0, H0, Q0, R0
    xp0 = F @ x0 + B
    Pp0 = F @ P0 @ F.T + Q
    S0 = H @ Pp0 @ H.T + R
    # direct inverse for computing (K@S).T = P@H.T is less precise than solving for K
    CF, LOW = jsp.linalg.cho_factor(S0)
    # assume S0,Pp0 symmetric
    K0 = jsp.linalg.cho_solve((CF, LOW), H @ Pp0).T

    A1 = jnp.zeros_like(F)
    b1 = xp0 + K0 @ (y0 - H @ xp0)
    C1 = Pp0 - K0 @ S0 @ K0.T

    # assume S0 symmetric
    eta1 = F.T @ H.T @ jsp.linalg.cho_solve((CF, LOW), y0 - H @ B)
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
    After running `jax.lax.associative_scan(...)` with
    `filtering_assoc_operator`, the prefix values stored in `b` and `C` are the
    filtered posterior moments `(x_filt, P_filt)` at each observation epoch.
    """
    first_elems = first_filtering_element(
        jnp.eye(Fs.shape[-1], dtype=Fs.dtype),
        jnp.zeros_like(Bs[0]),
        Hs[0],
        jnp.zeros_like(Qs[0]),
        Rs[0],
        ys[0],
        x0,
        P0,
    )
    scan_idx = jnp.arange(len(Fs)).astype(int)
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
