"""JAX dynamics for the reduced three-state two-component timing model.

The explicit builders support ``(delta_phi_c, delta_omega_c, delta_omega_s)``
and ``(delta_phi_c, delta_omega_c, a)``, where
``a = x_s * (lag_eq - delta_omega_c + delta_omega_s)``. Initial departure priors
refer to the same physical ``delta_lag_0`` in either coordinate system.
Standard timing noise and observation terms live outside this physical model.
"""

from typing import Literal, NamedTuple, assert_never

import jax.numpy as jnp
from jaxtyping import Bool, Float

from .._shapes import (
    Array,
    MatrixSxS,
    MatrixSxSByTransition,
    Scalar,
    ScalarByTransition,
    VectorS,
    VectorSByTransition,
)


class TwoComponentParamSet(NamedTuple):
    """Canonical numerical inputs for the two-component dynamics.

    ``tau`` is the relaxation time in seconds and ``ratio = x_s / x_c`` is
    the dimensionless superfluid-to-crust inertia ratio. ``C_xi`` is the
    continuous-time torque-noise covariance intensity, with rows and columns
    ordered as ``(xi_c, xi_s)``. These stochastic torques are divided by the
    total moment of inertia. Entries have units ``rad^2 s^-3`` and multiply
    the Dirac delta in the two-time noise covariance.

    ``C_xi`` must be symmetric and positive semidefinite; singular covariance
    is allowed. This container does not validate those conditions.
    """

    tau: Scalar
    ratio: Scalar
    C_xi: Float[Array, "2 2"]

    @property
    def x_c(self) -> Scalar:
        return 1.0 / (1.0 + self.ratio)

    @property
    def x_s(self) -> Scalar:
        return self.ratio / (1.0 + self.ratio)

    @property
    def Q_xic(self) -> Scalar:
        return self.C_xi[0, 0]

    @property
    def Q_xis(self) -> Scalar:
        return self.C_xi[1, 1]


dtype = jnp.float64
TAYLOR_THRESHOLD = 1.0e-3


def make_KFmats_FQB_phic_omgc_xsdlag(
    dts: ScalarByTransition,
    params: TwoComponentParamSet,
    omgc_dot: Scalar,
) -> tuple[MatrixSxSByTransition, MatrixSxSByTransition, VectorSByTransition]:
    """Build ``F``, ``Q``, and ``B`` for state `(phic, omgc, xsdlag)` from total-inertia-normalized torque noise."""
    dts = jnp.asarray(dts, dtype=dtype)
    tau = jnp.asarray(params.tau, dtype=dtype)
    u = dts / tau
    decay, relaxation, integrated_relaxation = _transition_kernels_2C(u)
    F = _construct_transit_F_phic_omgc_xsdlag(
        tau,
        dts_tau=u,
        decay=decay,
        relaxation=relaxation,
        integrated_relaxation=integrated_relaxation,
    )
    Q = _construct_proccov_Q(
        params,
        dts_tau=u,
        decay=decay,
        relaxation=relaxation,
        integrated_relaxation=integrated_relaxation,
        state_coordinates="phic_omgc_xsdlag",
    )
    B = _construct_torques_B_phic_omgc_xsdlag(dts, omgc_dot)
    return F, Q, B


def make_KFmats_FQB_phic_omgc_omgs(
    dts: ScalarByTransition,
    params: TwoComponentParamSet,
    omgc_dot: Scalar,
    *,
    lag: Scalar,
):
    """Build ``F``, ``Q``, and ``B`` for state `(phic, omgc, omgs)` from total-inertia-normalized torque noise."""
    dts = jnp.asarray(dts, dtype=dtype)
    tau = jnp.asarray(params.tau, dtype=dtype)
    u = dts / tau
    decay, relaxation, integrated_relaxation = _transition_kernels_2C(u)
    F = _construct_transit_F_phic_omgc_omgs(
        tau,
        params.x_s,
        dts_tau=u,
        decay=decay,
        relaxation=relaxation,
        integrated_relaxation=integrated_relaxation,
    )
    Q = _construct_proccov_Q(
        params,
        dts_tau=u,
        decay=decay,
        relaxation=relaxation,
        integrated_relaxation=integrated_relaxation,
        state_coordinates="phic_omgc_omgs",
    )
    B = _construct_torques_B_phic_omgc_omgs(
        dts,
        tau,
        omgc_dot,
        params.x_s,
        lag,
        relaxation=relaxation,
        integrated_relaxation=integrated_relaxation,
    )
    return F, Q, B


def make_initial_state_phic_omgc_xsdlag(
    phic_0: Scalar,
    omgc_0: Scalar,
    delta_lag_0: Scalar,
    *,
    x_s: Scalar,
    xsdlag_variance: Scalar = 0.0,
) -> tuple[VectorS, MatrixSxS]:
    """Build the initial mean and covariance in scaled-departure coordinates.

    Phase and crust-frequency offsets are conditioned on at the first state
    epoch. The third mean is ``x_s * delta_lag_0``. ``xsdlag_variance`` is
    already the variance of that scaled coordinate, in radian-squared per
    second-squared; it is not multiplied by ``x_s**2`` again. Its zero default
    conditions on an explicit departure. Uncertainty marginalized externally
    in phase or common spin must not also be included in this covariance.

    >>> x0, P0 = make_initial_state_phic_omgc_xsdlag(
    ...     1.0, 2.0, 4.0, x_s=0.25, xsdlag_variance=0.5,
    ... )
    >>> x0.tolist(), P0.diagonal().tolist()
    ([1.0, 2.0, 1.0], [0.0, 0.0, 0.5])
    """
    phic_0 = jnp.asarray(phic_0, dtype=dtype)
    omgc_0 = jnp.asarray(omgc_0, dtype=dtype)
    delta_lag_0 = jnp.asarray(delta_lag_0, dtype=dtype)
    x_s = jnp.asarray(x_s, dtype=dtype)
    xsdlag_variance = jnp.asarray(xsdlag_variance, dtype=dtype)

    x0 = jnp.stack([phic_0, omgc_0, x_s * delta_lag_0])
    P0 = jnp.zeros((3, 3), dtype=dtype).at[2, 2].set(xsdlag_variance)
    return x0, P0


def stationary_xsdlag_variance(params: TwoComponentParamSet) -> Scalar:
    """Return the stationary variance of ``x_s * delta_lag``.

    Evaluate the scaled diffusion directly, avoiding division by ``x_s**2``.
    This is a stationary variance for the relaxing mode, not for the complete
    phase/frequency process. The caller applies any initial variance multiplier.

    >>> params = TwoComponentParamSet(
    ...     tau=2.0, ratio=0.5,
    ...     C_xi=jnp.array([[1.0, 0.5], [0.5, 2.0]]),
    ... )
    >>> float(stationary_xsdlag_variance(params))
    1.75
    """
    noise_intensities, noise_directions = _factor_torque_covariance(params.C_xi)
    xsdlag_noise_coeff = noise_directions[:, 1] - params.ratio * noise_directions[:, 0]
    xsdlag_noise_intensity = jnp.sum(noise_intensities * xsdlag_noise_coeff**2)
    return xsdlag_noise_intensity * params.tau / 2.0


def make_initial_state_phic_omgc_omgs(
    phic_0: Scalar,
    omgc_0: Scalar,
    lag: Scalar,
    delta_lag_0: Scalar,
    *,
    lag_variance: Scalar = 0.0,
) -> tuple[VectorS, MatrixSxS]:
    """Build the original-coordinate initial state at the first emission epoch.

    Phase and crust frequency are conditioned on. Only the initial departure
    contributes random uncertainty here, giving a third diagonal entry of
    ``lag_variance``. Common-spin uncertainty handled by sampling or external
    marginalization is not also included in this conditional covariance.

    >>> x0, P0 = make_initial_state_phic_omgc_omgs(
    ...     1.0, 2.0, 3.0, 4.0, lag_variance=0.5,
    ... )
    >>> x0.tolist(), P0.diagonal().tolist()
    ([1.0, 2.0, 3.0], [0.0, 0.0, 0.5])
    """
    phic_0 = jnp.asarray(phic_0, dtype=dtype)
    omgc_0 = jnp.asarray(omgc_0, dtype=dtype)
    lag = jnp.asarray(lag, dtype=dtype)
    delta_lag_0 = jnp.asarray(delta_lag_0, dtype=dtype)
    lag_variance = jnp.asarray(lag_variance, dtype=dtype)

    x0 = jnp.stack([phic_0, omgc_0, omgc_0 - lag + delta_lag_0])
    P0 = jnp.zeros((3, 3), dtype=dtype).at[2, 2].set(lag_variance)
    return x0, P0


def stationary_lag_variance(params: TwoComponentParamSet) -> Scalar:
    """Compute the stationary covariance of the lag state."""
    return stationary_xsdlag_variance(params) / (params.x_s**2)


# =========================
# Internal helper functions
# =========================


def torque_covariance_is_valid(
    C_xi: Float[Array, "2 2"],
) -> Bool[Array, ""]:
    """Test numerical PSD support of a real symmetric torque covariance.

    Nonfinite entries fail; zero and singular covariances are allowed.
    Uses the roundoff convention in ``_factor_torque_covariance``.
    """
    diagonal = jnp.diag(C_xi)
    noise_intensities, _ = _factor_torque_covariance(C_xi)
    return (
        jnp.all(jnp.isfinite(C_xi))
        & jnp.all(diagonal >= 0.0)
        & jnp.all((C_xi[0, 1] == 0.0) | jnp.all(diagonal > 0.0))
        & jnp.all(noise_intensities >= 0.0)
    )


def _factor_torque_covariance(
    C_xi: Float[Array, "2 2"],
) -> tuple[Float[Array, "2"], Float[Array, "2 2"]]:
    """Factor torque-noise intensity into two weighted directions.

    ``C_xi`` follows the conventions of ``TwoComponentParamSet`` and must be
    finite, symmetric, and positive semidefinite; those conditions are not
    validated here. The larger diagonal entry is used as the LDL pivot.

    To floating-point accuracy, the factors satisfy
    ``C_xi = V.T @ diag(noise_intensities) @ V``, where ``V`` is
    ``noise_directions``. Intensities have shape ``(2,)`` and units
    ``rad^2 s^-3``. Each row of ``noise_directions`` is a dimensionless vector
    in the original ``(xi_c, xi_s)`` order and need not have unit length.
    Zero intensities represent singular or zero covariance.

    A negative Schur residual with magnitude below
    ``4 * eps * diag_other`` is set to zero to correct roundoff at the
    semidefinite boundary. Here ``eps`` is the machine epsilon of the residual
    dtype and ``diag_other`` is the non-pivot diagonal entry. Larger negative
    residuals are retained. The caller remains responsible for covariance
    validity and prior support.
    """
    C11, C22 = C_xi[0, 0], C_xi[1, 1]
    swap = C11 < C22
    diag_pivot = jnp.where(swap, C22, C11)
    diag_other = jnp.where(swap, C11, C22)
    cross = C_xi[0, 1]

    denom = jnp.where(diag_pivot == 0.0, 1.0, diag_pivot)
    p = cross / denom
    d = diag_other - p * cross
    roundoff_bound = 4.0 * jnp.finfo(d.dtype).eps * diag_other
    d = jnp.where((d < 0.0) & (d > -roundoff_bound), 0.0, d)

    noise_intensities = jnp.array([diag_pivot, d])
    noise_directions = jnp.where(
        swap,
        jnp.array([[p, 1.0], [1.0, 0.0]]),
        jnp.array([[1.0, p], [0.0, 1.0]]),
    )
    return noise_intensities, noise_directions


def _transition_kernels_2C(
    dts_tau: ScalarByTransition,
) -> tuple[ScalarByTransition, ScalarByTransition, ScalarByTransition]:
    decay = jnp.exp(-dts_tau)
    # jnp.expm1 does not support dtype specification, make sure the input is already in dtype
    decay_m1 = jnp.expm1(-dts_tau)
    relaxation = -decay_m1  # relaxation = h = 1 - exp(-u)
    _K_h1_coeffs = [
        -1.0 / 120.0,
        1.0 / 24.0,
        -1.0 / 6.0,
        1.0 / 2.0,
    ]  # K_h1 = u - h, up to u^5
    integrated_relaxation = jnp.where(
        jnp.abs(dts_tau) < TAYLOR_THRESHOLD,
        dts_tau**2 * jnp.polyval(jnp.array(_K_h1_coeffs), dts_tau),
        dts_tau + decay_m1,
    )
    return decay, relaxation, integrated_relaxation


def _construct_transit_F_phic_omgc_xsdlag(
    tau: Scalar,
    *,
    dts_tau: ScalarByTransition,
    decay: ScalarByTransition,
    relaxation: ScalarByTransition,
    integrated_relaxation: ScalarByTransition,
) -> MatrixSxSByTransition:
    one = jnp.ones_like(dts_tau, dtype=dtype)
    zero = jnp.zeros_like(dts_tau, dtype=dtype)

    F_phic_omgc = dts_tau * tau
    F_phic_xsdlag = tau * integrated_relaxation
    F_omgc_xsdlag = relaxation
    return jnp.stack(
        [
            jnp.stack([one, F_phic_omgc, F_phic_xsdlag], axis=-1),
            jnp.stack([zero, one, F_omgc_xsdlag], axis=-1),
            jnp.stack([zero, zero, decay], axis=-1),
        ],
        axis=-2,
    )


def _construct_torques_B_phic_omgc_xsdlag(
    dts: ScalarByTransition, omgc_dot: Scalar
) -> VectorSByTransition:
    spin_phase = omgc_dot * dts**2 / 2.0
    spin_freq = omgc_dot * dts
    return jnp.stack(
        [spin_phase, spin_freq, jnp.zeros_like(dts, dtype=dtype)],
        axis=-1,
    )


def _construct_proccov_Q(
    params: TwoComponentParamSet,
    *,
    dts_tau: ScalarByTransition,
    decay: ScalarByTransition,
    relaxation: ScalarByTransition,
    integrated_relaxation: ScalarByTransition,
    state_coordinates: Literal["phic_omgc_xsdlag", "phic_omgc_omgs"],
) -> MatrixSxSByTransition:
    tau, ratio, x_c = params.tau, params.ratio, params.x_c
    noise_intensities, noise_directions = _factor_torque_covariance(params.C_xi)
    noise_intensities = noise_intensities[:, None]
    crust_accel_coeff = noise_directions[:, 0, None] / x_c
    total_torque_coeff = (noise_directions[:, 0] + noise_directions[:, 1])[:, None]

    C11, C12, C22 = params.Q_xic, params.C_xi[0, 1], params.Q_xis
    # cov of eta_c = xi_c/x_c
    Q_c = C11 / x_c**2
    # cov of xi_Sigma = xi_c + xi_s
    Q_Sigma = C11 + 2.0 * C12 + C22
    C_cSigma = (C11 + C12) / x_c
    # C_cxsdlag and C_Sigmaxsdlag: cov of (xi_Sigma - eta_c) with eta_c and xi_Sigma
    C_cxsdlag = (C12 - ratio * C11) / x_c
    C_Sigmaxsdlag = (C12 - ratio * C11) + (C22 - ratio * C12)

    # === reusable kernels ===
    u = dts_tau
    k = decay
    h = relaxation
    g = integrated_relaxation
    _small_mask = jnp.abs(u) < TAYLOR_THRESHOLD

    # === kernels for frequency-frequency ===
    K_kk = h - h**2 / 2.0  # -0.5 expm1(-2u) = h - h^2/2
    K_hk = h**2 / 2.0
    K_hg = g**2 / 2.0
    _K_hh_coeffs = [7.0 / 60.0, -1.0 / 4.0, 1.0 / 3.0]  # up to u^5
    K_hh = jnp.where(
        _small_mask, u**3 * jnp.polyval(jnp.array(_K_hh_coeffs), u), u - h - h**2 / 2.0
    )

    # === kernels for phase-frequency ===
    _K_hu_coeffs = [1.0 / 30.0, -1.0 / 8.0, 1.0 / 3.0]  # up to u^5
    K_hu = jnp.where(
        _small_mask,
        u**3 * jnp.polyval(jnp.array(_K_hu_coeffs), u),
        u**2 / 2.0 - h + u * k,
    )
    _K_gk_coeffs = [
        19.0 / 1680.0,
        -13.0 / 360.0,
        11.0 / 120.0,
        -1.0 / 6.0,
        1.0 / 6.0,
    ]  # up to u^7
    K_gk = jnp.where(
        _small_mask, u**3 * jnp.polyval(jnp.array(_K_gk_coeffs), u), h**2 / 2.0 - g * k
    )

    # === kernels for phase-phase ===
    _small_phase_mask = jnp.abs(u) < 0.1
    K_uu = u**3 / 3.0
    K_gg = K_uu - 2.0 * K_hu + K_hh
    _K_gg_coeffs = [
        -41.0 / 302400.0,
        17.0 / 25920.0,
        -1.0 / 360.0,
        5.0 / 504.0,
        -1.0 / 36.0,
        1.0 / 20.0,
    ]  # up to u^10
    # K_gg needs a wider Taylor interval because it only starts at u^5
    K_gg = jnp.where(
        _small_phase_mask,
        u**5 * jnp.polyval(jnp.array(_K_gg_coeffs), u),
        K_uu - 2.0 * K_hu + K_hh,
    )

    # === kernels after projection ===
    ## residual term for K_hh, after projecting h onto k
    h_projon_k_coeff = h / (2.0 - h)
    # K_hh - h_on_k_coeff * K_hk = int_0^u dt (h - h_on_k_coeff * k)^2 > 0
    _K_hh_residual_coeffs = [
        -31.0 / 362880.0,
        17.0 / 20160.0,
        -1.0 / 120.0,
        1.0 / 12.0,
    ]  # up to u^9
    K_hh_residual = jnp.where(
        _small_phase_mask,
        u**3 * jnp.polyval(jnp.array(_K_hh_residual_coeffs), u**2),
        u - 2.0 * h_projon_k_coeff,
    )
    # projecting g onto h
    _g_projon_h_coeffs = [
        -89.0 / 12902400.0,
        107.0 / 1075200.0,
        -1.0 / 7680.0,
        -7.0 / 1920.0,
        1.0 / 32.0,
        3.0 / 8.0,
    ]
    _K_hh_to_avoid_div0 = jnp.where(K_hh == 0.0, 1.0, K_hh)
    g_projon_h_coeff = jnp.where(
        _small_phase_mask,
        u * jnp.polyval(jnp.array(_g_projon_h_coeffs), u),
        K_hg / _K_hh_to_avoid_div0,
    )
    # K_gg - g_on_h_coeff * K_hg = int_0^u dt (g - g_on_h_coeff * h)^2 > 0
    _K_gg_residual_coeffs = [
        -19.0 / 44236800.0,
        -89.0 / 232243200.0,
        1.0 / 61440.0,
        -13.0 / 322560.0,
        -1.0 / 2304.0,
        1.0 / 320.0,
    ]
    K_gg_residual = jnp.where(
        _small_phase_mask,
        u**5 * jnp.polyval(jnp.array(_K_gg_residual_coeffs), u),
        K_gg - g_projon_h_coeff * K_hg,
    )

    # ======================== Q construction ========================
    # tau**3 terms - phase-phase
    Q00 = tau**3 * jnp.sum(
        noise_intensities
        * (
            K_hh * (crust_accel_coeff + g_projon_h_coeff * total_torque_coeff) ** 2
            + K_gg_residual * total_torque_coeff**2
        ),
        axis=0,
    )
    # tau**2 terms - phase-frequency
    Q01 = (Q_c * h**2 + 2.0 * C_cSigma * h * g + Q_Sigma * g**2) * tau**2 * 0.5

    # tau terms - frequency-frequency
    Q11 = tau * jnp.sum(
        noise_intensities
        * (
            K_kk * (crust_accel_coeff + h_projon_k_coeff * total_torque_coeff) ** 2
            + K_hh_residual * total_torque_coeff**2
        ),
        axis=0,
    )
    match state_coordinates:
        case "phic_omgc_xsdlag":
            Q02 = (C_cxsdlag * K_hk + C_Sigmaxsdlag * K_gk) * tau**2
            Q12 = (C_cxsdlag * K_kk + C_Sigmaxsdlag * K_hk) * tau
            Q22 = 2.0 * stationary_xsdlag_variance(params) * K_kk

        case "phic_omgc_omgs":
            # cov of eta_s with eta_c and xi_Sigma
            C_cs = C12 / (x_c * params.x_s)
            C_sSigma = (C12 + C22) / params.x_s

            Q02 = (
                C_cs * K_hk + C_cSigma * K_hh + C_sSigma * K_gk + Q_Sigma * K_hg
            ) * tau**2
            Q12 = (C_cs * K_kk + (C_cSigma + C_sSigma) * K_hk + Q_Sigma * K_hh) * tau

            superfluid_accel_coeff = noise_directions[:, 1, None] / params.x_s
            Q22 = tau * jnp.sum(
                noise_intensities
                * (
                    K_kk
                    * (superfluid_accel_coeff + h_projon_k_coeff * total_torque_coeff)
                    ** 2
                    + K_hh_residual * total_torque_coeff**2
                ),
                axis=0,
            )

        case _:
            assert_never(state_coordinates)

    return jnp.stack(
        [
            jnp.stack([Q00, Q01, Q02], axis=-1),
            jnp.stack([Q01, Q11, Q12], axis=-1),
            jnp.stack([Q02, Q12, Q22], axis=-1),
        ],
        axis=-2,
    )


def _construct_transit_F_phic_omgc_omgs(
    tau: Scalar,
    x_s: Scalar,
    *,
    dts_tau: ScalarByTransition,
    decay: ScalarByTransition,
    relaxation: ScalarByTransition,
    integrated_relaxation: ScalarByTransition,
) -> MatrixSxSByTransition:
    one = jnp.ones_like(dts_tau, dtype=dtype)
    zero = jnp.zeros_like(dts_tau, dtype=dtype)
    x_c = 1.0 - x_s

    F_phic_omgc = tau * (relaxation * x_s + dts_tau * x_c)
    F_phic_omgs = tau * integrated_relaxation * x_s
    F_omgc_omgc = x_c + x_s * decay
    F_omgc_omgs = relaxation * x_s
    F_omgs_omgc = relaxation * x_c
    F_omgs_omgs = x_s + x_c * decay
    return jnp.stack(
        [
            jnp.stack([one, F_phic_omgc, F_phic_omgs], axis=-1),
            jnp.stack([zero, F_omgc_omgc, F_omgc_omgs], axis=-1),
            jnp.stack([zero, F_omgs_omgc, F_omgs_omgs], axis=-1),
        ],
        axis=-2,
    )


def _construct_torques_B_phic_omgc_omgs(
    dts: ScalarByTransition,
    tau: Scalar,
    omgc_dot: Scalar,
    x_s: Scalar,
    lag: Scalar,
    *,
    relaxation: ScalarByTransition,
    integrated_relaxation: ScalarByTransition,
) -> VectorSByTransition:
    x_c = 1.0 - x_s
    spin_phase = omgc_dot * dts**2 / 2.0
    spin_freq = omgc_dot * dts
    lag_phase = lag * tau * integrated_relaxation
    lag_freq = lag * relaxation
    return jnp.stack(
        [
            spin_phase + x_s * lag_phase,
            spin_freq + x_s * lag_freq,
            spin_freq - x_c * lag_freq,
        ],
        axis=-1,
    )
