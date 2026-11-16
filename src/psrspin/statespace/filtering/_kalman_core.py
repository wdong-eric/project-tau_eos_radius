"""JAX/x64 numerical primitives for Kalman filtering."""

from typing import Literal, TypeAlias, assert_never

import jax
import jax.numpy as jnp
import jax.scipy as jsp
from jax import vmap
from jaxtyping import Float

from .._shapes import (
    Array,
    # integer types
    IntegerByEpoch,
    IntScalar,
    # matrix types
    MatrixMxD,
    MatrixMxDByEpoch,
    MatrixMxM,
    MatrixMxMByEpoch,
    MatrixMxS,
    MatrixMxSByEpoch,
    MatrixSxD,
    MatrixSxM,
    MatrixSxMByEpoch,
    MatrixSxS,
    MatrixSxSByEpoch,
    MatrixSxSByTransition,
    # float types
    Scalar,
    ScalarByEpoch,
    VectorD,
    # vector types
    VectorM,
    VectorMByEpoch,
    VectorS,
    VectorSByEpoch,
    VectorSByTransition,
)


def log_likelihood(
    vec: VectorM, chol_cov: MatrixMxM, obs_dim: IntScalar
) -> Float[jax.Array, ""]:
    # because we pass the Cholesky factor of S
    # det(S) = det(chol_S)^2, so log(det(S)) = 2 * sum(log(diag(chol_S)))
    logdet_cov = 2.0 * jnp.sum(jnp.log(jnp.diag(chol_cov)))
    return -0.5 * (
        logdet_cov
        + vec.T @ jsp.linalg.cho_solve((chol_cov, True), vec)
        + obs_dim * jnp.log(2.0 * jnp.pi)
    )


def predict_state(x: VectorS, F: MatrixSxS, B: VectorS) -> VectorS:
    return F @ x + B


def predict_covariance(P: MatrixSxS, F: MatrixSxS, Q: MatrixSxS) -> MatrixSxS:
    return F @ P @ F.T + Q


def update_state(x_predict: VectorS, K: MatrixSxM, innovation: VectorM) -> VectorS:
    return x_predict + K @ innovation


def update_covariance(
    P_predict: MatrixSxS, K: MatrixSxM, H: MatrixMxS, R: MatrixMxM
) -> MatrixSxS:
    id_minus_KH = jnp.eye(P_predict.shape[0], dtype=jnp.float64) - K @ H
    # Joseph formulation of covariance update: ensure symmetry & numerical stability
    return id_minus_KH @ P_predict @ id_minus_KH.T + K @ R @ K.T


def _prepend_initial_transition(
    Fs: MatrixSxSByTransition,
    Bs: VectorSByTransition,
    Qs: MatrixSxSByTransition,
) -> tuple[
    Float[jax.Array, "n_transitions+1 n_states n_states"],
    Float[jax.Array, "n_transitions+1 n_states"],
    Float[jax.Array, "n_transitions+1 n_states n_states"],
]:
    """Prepend the initial transition matrices to the arrays of per-transition matrices.
    The identity transition is used for the prior at epoch 0.
    """
    id = jnp.eye(Fs.shape[-1], dtype=Fs.dtype)[None, :, :]
    return (
        jnp.concatenate((id, Fs), axis=0),
        jnp.concatenate((jnp.zeros_like(Bs[:1]), Bs), axis=0),
        jnp.concatenate((jnp.zeros_like(Qs[:1]), Qs), axis=0),
    )


def step_unit_noise_measurement(
    carry: tuple[VectorS, MatrixSxS], inputs: tuple[Scalar, VectorS]
) -> tuple[tuple[VectorS, MatrixSxS], tuple[Scalar, Scalar, VectorS]]:
    """Condition on one scalar observation with unit measurement-noise variance."""
    x, P = carry
    y, h = inputs

    P_h = P @ h  # P @ h.T
    innov_var = 1.0 + h @ P_h
    k_gain = P_h / innov_var
    innov = y - h @ x

    x_update = x + k_gain * innov
    i_minus_kh = jnp.eye(P.shape[0], dtype=P.dtype) - k_gain[:, None] @ h[None, :]
    P_update = i_minus_kh @ P @ i_minus_kh.T + k_gain[:, None] @ k_gain[None, :]
    return (x_update, P_update), (innov, innov_var, k_gain)


def step_epoch(
    x_P: tuple[VectorS, MatrixSxS],
    FBQyHR: tuple[MatrixSxS, VectorS, MatrixSxS, VectorM, MatrixMxS, MatrixMxM],
) -> tuple[
    tuple[VectorS, MatrixSxS], tuple[VectorM, MatrixMxM, MatrixSxM, VectorS, MatrixSxS]
]:
    x, P = x_P
    F, B, Q, y, H, R = FBQyHR
    x_pred = predict_state(x, F, B)
    P_pred = predict_covariance(P, F, Q)

    P_HT = P_pred @ H.T  # save intermediate step

    innov: VectorM = y - H @ x_pred
    S = H @ P_HT + R
    # direct inverse for computing K = P@H.T @ S^-1 is less precise than solving for K
    chol_S: MatrixMxM = jnp.linalg.cholesky(S)
    K: MatrixSxM = jsp.linalg.cho_solve((chol_S, True), P_HT.T).T

    x = update_state(x_pred, K, innov)
    P_update = update_covariance(P_pred, K, H, R)
    return (x, P_update), (innov, chol_S, K, x_pred, P_pred)


def step_epoch_whitening_rowwise(
    carry: tuple[VectorS, MatrixSxS, MatrixSxD],
    inputs: tuple[
        MatrixSxS, VectorS, MatrixSxS, VectorM, MatrixMxS, MatrixMxM, MatrixMxD
    ],
) -> tuple[tuple[VectorS, MatrixSxS, MatrixSxD], tuple[VectorM, MatrixMxD, Scalar]]:
    x, P, Xi_state = carry
    F, B, Q, y, H, R, design_matrix_epoch = inputs
    x_pred, P_pred = predict_state(x, F, B), predict_covariance(P, F, Q)
    Xi_pred = F @ Xi_state

    chol_R: MatrixMxM = jnp.linalg.cholesky(R)
    combined_meas_rhs = jnp.concatenate((y[:, None], H, design_matrix_epoch), axis=1)
    r_whitened_combined = jsp.linalg.solve_triangular(
        chol_R, combined_meas_rhs, lower=True
    )
    r_whitened_y, r_whitened_H, r_whitened_design_mat_epoch = jnp.split(
        r_whitened_combined, [1, 1 + H.shape[1]], axis=1
    )
    r_whitened_y = r_whitened_y[:, 0]

    def step_row(
        row_carry: tuple[VectorS, MatrixSxS, MatrixSxD],
        row_inputs: tuple[Scalar, VectorS, VectorD],
    ) -> tuple[
        tuple[VectorS, MatrixSxS, MatrixSxD],
        tuple[Float[Array, ""], VectorD, Float[Array, ""]],
    ]:
        x_row, P_row, Xi_row = row_carry
        y_row, h_row, design_row = row_inputs

        (x_update, P_update), (innov, innov_cov, k_gain) = step_unit_noise_measurement(
            (x_row, P_row), (y_row, h_row)
        )
        design_innov = design_row - h_row @ Xi_row
        Xi_update = Xi_row + k_gain[:, None] @ design_innov[None, :]
        return (x_update, P_update, Xi_update), (
            innov / jnp.sqrt(innov_cov),
            design_innov / jnp.sqrt(innov_cov),
            jnp.log(innov_cov),
        )

    final_carry, (z, whitened_design_matrix, log_innov_vars) = jax.lax.scan(
        step_row,
        (x_pred, P_pred, Xi_pred),
        (r_whitened_y, r_whitened_H, r_whitened_design_mat_epoch),
    )
    logdet_S = 2.0 * jnp.sum(jnp.log(jnp.diag(chol_R))) + jnp.sum(log_innov_vars)
    return final_carry, (z, whitened_design_matrix, logdet_S)


def step_epoch_whitening_blockwise(
    carry: tuple[VectorS, MatrixSxS, MatrixSxD],
    inputs: tuple[
        MatrixSxS, VectorS, MatrixSxS, VectorM, MatrixMxS, MatrixMxM, MatrixMxD
    ],
) -> tuple[tuple[VectorS, MatrixSxS, MatrixSxD], tuple[VectorM, MatrixMxD, Scalar]]:
    x, P, Xi_state = carry
    F, B, Q, y, H, R, design_matrix_epoch = inputs

    (x, P_update), (innov, chol_S, K, _, _) = step_epoch((x, P), (F, B, Q, y, H, R))
    Xi_pred = F @ Xi_state
    design_innov = design_matrix_epoch - H @ Xi_pred
    Xi_state = Xi_pred + K @ design_innov

    # Whiten by solving L z = innov and L T_tilde = design_innov; S = L L^T.
    z: VectorM = jsp.linalg.solve_triangular(chol_S, innov, lower=True)
    whitened_design_matrix: MatrixMxD = jsp.linalg.solve_triangular(
        chol_S, design_innov, lower=True
    )
    # because we have gotten the Cholesky factor of S
    # det(S) = det(chol_S)^2, so log(det(S)) = 2 * sum(log(diag(chol_S)))
    logdet_S = 2.0 * jnp.sum(jnp.log(jnp.diag(chol_S)))
    return (x, P_update, Xi_state), (z, whitened_design_matrix, logdet_S)


class JaxKalmanFilterBasics:
    """Basic JAX Kalman predict/update utilities used by higher-level wrappers."""

    def __init__(self, n_states: int):
        self.n_states: int = n_states
        self.op_dtype = jnp.float64

    def run_skf(
        self,
        *,
        Fs: MatrixSxSByTransition,
        Bs: VectorSByTransition,
        Hs: MatrixMxSByEpoch,
        Qs: MatrixSxSByTransition,
        Rs: MatrixMxMByEpoch,
        ys: VectorMByEpoch,
        x0: VectorS,
        P0: MatrixSxS,
        obs_dim_by_epoch: IntegerByEpoch,
    ) -> tuple[
        ScalarByEpoch,
        VectorSByEpoch,
        MatrixSxSByEpoch,
        VectorSByEpoch,
        MatrixSxSByEpoch,
        VectorMByEpoch,
        MatrixMxMByEpoch,
        MatrixSxMByEpoch,
    ]:
        def step(carry, inputs):
            F, B, Q, y, H, R, obs_dim = inputs
            (x, P), (innov, chol_S, K, x_pred, P_pred) = step_epoch(
                carry, (F, B, Q, y, H, R)
            )
            ll = log_likelihood(innov, chol_S, obs_dim)
            S = chol_S @ chol_S.T
            return (x, P), (x, P, x_pred, P_pred, ll, innov, S, K)

        scan_Fs, scan_Bs, scan_Qs = _prepend_initial_transition(Fs, Bs, Qs)
        inputs = (scan_Fs, scan_Bs, scan_Qs, ys, Hs, Rs, obs_dim_by_epoch)
        _, outputs = jax.lax.scan(step, (x0, P0), inputs)
        x_filt, P_filt, x_pred, P_pred, ll, innovation, S, K = outputs
        return ll, x_filt, P_filt, x_pred, P_pred, innovation, S, K

    def run_skf_likelihood(
        self,
        *,
        Fs: MatrixSxSByTransition,
        Bs: VectorSByTransition,
        Hs: MatrixMxSByEpoch,
        Qs: MatrixSxSByTransition,
        Rs: MatrixMxMByEpoch,
        ys: VectorMByEpoch,
        x0: VectorS,
        P0: MatrixSxS,
        obs_dim_by_epoch: IntegerByEpoch,
    ) -> ScalarByEpoch:
        def step(carry, inputs):
            F, B, Q, y, H, R, obs_dim = inputs
            (x, P), (innov, chol_S, _, _, _) = step_epoch(carry, (F, B, Q, y, H, R))
            return (x, P), log_likelihood(innov, chol_S, obs_dim)

        scan_Fs, scan_Bs, scan_Qs = _prepend_initial_transition(Fs, Bs, Qs)
        inputs = (scan_Fs, scan_Bs, scan_Qs, ys, Hs, Rs, obs_dim_by_epoch)
        _, loglikes = jax.lax.scan(step, (x0, P0), inputs)
        return loglikes

    def run_skf_innovation_whitening(
        self,
        *,
        Fs: MatrixSxSByTransition,
        Bs: VectorSByTransition,
        Hs: MatrixMxSByEpoch,
        Qs: MatrixSxSByTransition,
        Rs: MatrixMxMByEpoch,
        ys: VectorMByEpoch,
        x0: VectorS,
        P0: MatrixSxS,
        design_matrix: MatrixMxDByEpoch,
        rowwise_or_blockwise: Literal["rowwise", "blockwise"] = "rowwise",
    ) -> tuple[VectorMByEpoch, MatrixMxDByEpoch, Scalar]:
        """Whiten observations and design-matrix columns with one KF scan."""
        # Auxiliary-state response to the shared latent coefficients, used to
        # whiten the design matrix in parallel with the innovations.
        Xi_state0 = jnp.zeros(
            (self.n_states, int(design_matrix.shape[-1])), dtype=self.op_dtype
        )
        scan_Fs, scan_Bs, scan_Qs = _prepend_initial_transition(Fs, Bs, Qs)
        inputs = (scan_Fs, scan_Bs, scan_Qs, ys, Hs, Rs, design_matrix)
        initial_carry: tuple[VectorS, MatrixSxS, MatrixSxD] = (x0, P0, Xi_state0)

        match rowwise_or_blockwise:
            case "rowwise":
                step_epoch_whitening = step_epoch_whitening_rowwise
            case "blockwise":
                step_epoch_whitening = step_epoch_whitening_blockwise
            case _:
                assert_never(rowwise_or_blockwise)

        _, (z, whitened_design_matrix, logdet_S) = jax.lax.scan(
            step_epoch_whitening, initial_carry, inputs
        )
        return z, whitened_design_matrix, jnp.sum(logdet_S)

    def run_pkf(
        self,
        *,
        Fs: MatrixSxSByTransition,
        Bs: VectorSByTransition,
        Hs: MatrixMxSByEpoch,
        Qs: MatrixSxSByTransition,
        Rs: MatrixMxMByEpoch,
        ys: VectorMByEpoch,
        x0: VectorS,
        P0: MatrixSxS,
    ) -> tuple[VectorSByEpoch, MatrixSxSByEpoch]:
        """Return filtered posterior moments from the parallel scan.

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
        return bs, Cs  # (x_filt, P_filt)

    def run_pkf_likelihood(
        self,
        *,
        Fs: MatrixSxSByTransition,
        Bs: VectorSByTransition,
        Hs: MatrixMxSByEpoch,
        Qs: MatrixSxSByTransition,
        Rs: MatrixMxMByEpoch,
        ys: VectorMByEpoch,
        x0: VectorS,
        P0: MatrixSxS,
        obs_dim_by_epoch: IntegerByEpoch,
    ) -> tuple[
        ScalarByEpoch,
        VectorSByEpoch,
        MatrixSxSByEpoch,
        VectorSByEpoch,
        MatrixSxSByEpoch,
    ]:
        """Compute per-epoch likelihoods from parallel-filtered posteriors.

        The parallel scan first produces all filtered posteriors `(x_filt, P_filt)`.
        With those in hand, every predicted pair `(x_pred[t], P_pred[t])` can be formed independently from either `(x0, P0)` or the previous filtered posterior, so the innovation likelihoods can also be evaluated in parallel across epochs.
        """
        x_filt, P_filt = self.run_pkf(
            Fs=Fs, Bs=Bs, Hs=Hs, Qs=Qs, Rs=Rs, ys=ys, x0=x0, P0=P0
        )

        x_pred_rest = vmap(predict_state)(x_filt[:-1], Fs, Bs)
        P_pred_rest = vmap(predict_covariance)(P_filt[:-1], Fs, Qs)
        x_pred = jnp.concatenate((x0[None, :], x_pred_rest), axis=0)
        P_pred = jnp.concatenate((P0[None, :, :], P_pred_rest), axis=0)

        loglike = vmap(
            lambda xp, Pp, y, H, R, obs_dim: log_likelihood(
                y - H @ xp, jnp.linalg.cholesky(H @ Pp @ H.T + R), obs_dim
            )
        )(x_pred, P_pred, ys, Hs, Rs, obs_dim_by_epoch)
        return loglike, x_filt, P_filt, x_pred, P_pred


# order: (A, b, C, J, eta)
AssocOpType: TypeAlias = tuple[MatrixSxS, VectorS, MatrixSxS, MatrixSxS, VectorS]
AssocOpByEpochType: TypeAlias = tuple[
    MatrixSxSByEpoch, VectorSByEpoch, MatrixSxSByEpoch, MatrixSxSByEpoch, VectorSByEpoch
]


def first_filtering_element(
    F0: MatrixSxS,
    B0: VectorS,
    H0: MatrixMxS,
    Q0: MatrixSxS,
    R0: MatrixMxM,
    y0: VectorM,
    x0: VectorS,
    P0: MatrixSxS,
) -> AssocOpType:
    """Construct the first associative element using prior `(x0, P0)`."""
    x_pred0 = F0 @ x0 + B0
    P_pred0 = F0 @ P0 @ F0.T + Q0
    S0 = H0 @ P_pred0 @ H0.T + R0
    # direct inverse for computing (K@S).T = P@H.T is less precise than solving for K
    chol, lower = jsp.linalg.cho_factor(S0)
    K0 = jsp.linalg.cho_solve((chol, lower), H0 @ P_pred0).T

    A1 = jnp.zeros_like(F0)
    b1 = x_pred0 + K0 @ (y0 - H0 @ x_pred0)
    C1 = update_covariance(P_pred0, K0, H0, R0)
    eta1 = F0.T @ H0.T @ jsp.linalg.cho_solve((chol, lower), y0 - H0 @ B0)
    J1 = F0.T @ H0.T @ jsp.linalg.cho_solve((chol, lower), H0 @ F0)
    return A1, b1, C1, J1, eta1


def generic_filtering_element(
    F: MatrixSxS, B: VectorS, H: MatrixMxS, Q: MatrixSxS, R: MatrixMxM, y: VectorM
) -> AssocOpType:
    """Construct an associative element for a non-initial time step."""
    S = H @ Q @ H.T + R
    chol, lower = jsp.linalg.cho_factor(S)
    K = jsp.linalg.cho_solve((chol, lower), H @ Q).T
    id_minus_KH = jnp.eye(F.shape[0], dtype=F.dtype) - K @ H
    innov = y - H @ B

    A = id_minus_KH @ F
    b = B + K @ innov
    C = update_covariance(Q, K, H, R)
    eta = F.T @ H.T @ jsp.linalg.cho_solve((chol, lower), innov)
    J = F.T @ H.T @ jsp.linalg.cho_solve((chol, lower), H @ F)
    return A, b, C, J, eta


@vmap
def filtering_assoc_operator(elem_i: AssocOpType, elem_j: AssocOpType) -> AssocOpType:
    """Associative merge operator for filtering elements `(A, b, C, J, eta)`."""
    A1, b1, C1, J1, eta1 = elem_i
    A2, b2, C2, J2, eta2 = elem_j
    id = jnp.eye(A1.shape[0], dtype=A1.dtype)

    temp = jsp.linalg.solve((id + C1 @ J2).T, A2.T).T
    A = temp @ A1
    b = temp @ (b1 + C1 @ eta2) + b2
    C = temp @ C1 @ A2.T + C2

    temp = jsp.linalg.solve((id + J2 @ C1).T, A1).T
    eta = temp @ (eta2 - J2 @ b1) + eta1
    J = temp @ J2 @ A1 + J1
    return A, b, C, J, eta


def make_associative_filtering_elements(
    Fs: MatrixSxSByTransition,
    Bs: VectorSByTransition,
    Hs: MatrixMxSByEpoch,
    Qs: MatrixSxSByTransition,
    Rs: MatrixMxMByEpoch,
    ys: VectorMByEpoch,
    x0: VectorS,
    P0: MatrixSxS,
) -> AssocOpByEpochType:
    """Build parallel filtering scan elements consumed by ``jax.lax.associative_scan``."""
    first = first_filtering_element(
        jnp.eye(Fs.shape[-1], dtype=Fs.dtype),
        jnp.zeros_like(Bs[0]),
        Hs[0],
        jnp.zeros_like(Qs[0]),
        Rs[0],
        ys[0],
        x0,
        P0,
    )
    scan_idx = jnp.arange(len(Fs), dtype=jnp.int32)
    remaining = vmap(
        lambda t: generic_filtering_element(
            Fs[t], Bs[t], Hs[t + 1], Qs[t], Rs[t + 1], ys[t + 1]
        )
    )(scan_idx)
    A, b, C, J, eta = (
        jnp.concatenate((first_elem[None, ...], remaining_elem), axis=0)
        for first_elem, remaining_elem in zip(first, remaining)
    )
    return A, b, C, J, eta
