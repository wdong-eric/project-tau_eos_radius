use crate::{
    MatrixSxS, VecS,
    kalman::{StateMoments, StateTransition},
};
use nalgebra::RealField;

const COMPONENT_DIM: usize = 2;
const STATE_DIM: usize = 3;

/// Numerical torque-noise inputs; the caller validates finite positive `tau` and
/// `xratio_sc`, and finite symmetric positive-semidefinite `c_xi` (including zero
/// and singular covariance). Construction stores these inputs without validation.
#[derive(Debug, Clone)]
pub struct TwoComponentParameters<T> {
    /// relaxation time in seconds
    pub tau: T,
    /// x_s / x_c, dimensionless
    pub xratio_sc: T,
    /// Continuous-time covariance intensity in `(xi_c, xi_s)` order, in rad^2/s^3.
    /// Both stochastic torques are divided by total moment of inertia.
    pub c_xi: MatrixSxS<T, COMPONENT_DIM>,
}

impl<T: RealField> TwoComponentParameters<T> {
    pub fn new(tau: T, xratio_sc: T, c_xi: MatrixSxS<T, COMPONENT_DIM>) -> Self {
        Self {
            tau,
            xratio_sc,
            c_xi,
        }
    }

    pub fn x_c(&self) -> T {
        T::one() / (T::one() + self.xratio_sc.clone())
    }
    pub fn x_s(&self) -> T {
        self.xratio_sc.clone() / (T::one() + self.xratio_sc.clone())
    }
}

/// Return weights `w` and dimensionless direction rows `V` in `(xi_c, xi_s)` order,
/// with `c_xi = V.transpose() * diag(w) * V` to floating-point accuracy.
/// Assumes the covariance contract of `TwoComponentParameters`; does not validate it.
/// Pivots on the larger diagonal and permits zero weights. Only negative Schur
/// residuals strictly smaller in magnitude than `4 * epsilon * diag_other` are
/// set to zero; larger negative residuals remain for the caller to reject.
fn factor_torque_covariance<T: RealField>(
    c_xi: &MatrixSxS<T, COMPONENT_DIM>,
) -> (VecS<T, COMPONENT_DIM>, MatrixSxS<T, COMPONENT_DIM>) {
    let c11 = &c_xi[(0, 0)];
    let c22 = &c_xi[(1, 1)];

    let swap = c11 < c22;
    let (diag_pivot, diag_other) = if swap { (c22, c11) } else { (c11, c22) };

    let cross = &c_xi[(0, 1)];
    let denom = if diag_pivot == &T::zero() {
        T::one()
    } else {
        diag_pivot.clone()
    };
    let p = cross.clone() / denom;
    let d = diag_other.clone() - p.clone() * cross.clone();
    let roundoff_bound = T::from_f64(4.0).unwrap() * T::default_epsilon() * diag_other.clone();
    let d = if d < T::zero() && d > -roundoff_bound {
        T::zero()
    } else {
        d
    };

    let weights = VecS::<T, COMPONENT_DIM>::new(diag_pivot.clone(), d);
    let directions = if swap {
        MatrixSxS::<T, COMPONENT_DIM>::new(p, T::one(), T::one(), T::zero())
    } else {
        MatrixSxS::<T, COMPONENT_DIM>::new(T::one(), p, T::zero(), T::one())
    };
    (weights, directions)
}

/// Stationary variance of `x_s * delta_lag`, in rad^2/s^2, from weighted torque directions.
/// Only the relaxing mode is stationary; the caller applies any variance multiplier.
pub fn stationary_xsdlag_variance<T: RealField>(params: &TwoComponentParameters<T>) -> T {
    let (weights, directions) = factor_torque_covariance(&params.c_xi);

    let xsdlag_noise_coeffs = VecS::<T, COMPONENT_DIM>::new(-params.xratio_sc.clone(), T::one());
    let xsdlag_noise_coeffs = directions * xsdlag_noise_coeffs;
    let xsdlag_noise_intensity =
        weights.dot(&xsdlag_noise_coeffs.component_mul(&xsdlag_noise_coeffs));
    T::from_f64(0.5).unwrap() * params.tau.clone() * xsdlag_noise_intensity
}

/// Stationary variance of `delta_lag`, in rad^2/s^2, obtained by dividing the
/// scaled-departure variance by `x_s^2` once.
pub fn stationary_lag_variance<T: RealField>(params: &TwoComponentParameters<T>) -> T {
    stationary_xsdlag_variance(params) / params.x_s().powi(2)
}

/// State ordering for the two-component dynamics and initial moments.
#[derive(Debug, Clone, Copy)]
pub enum StateCoordinates {
    PhicOmgcXsdlag,
    PhicOmgcOmgs,
}

/// Build conditional initial moments in the selected coordinates.
/// `third_state_variance` is Var(x_s * delta_lag) for `PhicOmgcXsdlag`, or
/// Var(delta_lag) for `PhicOmgcOmgs`, in rad^2/s^2. Phase and crust frequency
/// are conditioned on. `lag` is used only by `PhicOmgcOmgs`.
pub fn make_initial_state<T: RealField>(
    phic_0: &T,
    omgc_0: &T,
    lag: &T,
    delta_lag_0: &T,
    params: &TwoComponentParameters<T>,
    third_state_variance: &T,
    state_coords: StateCoordinates,
) -> StateMoments<T, STATE_DIM> {
    let third_state = match state_coords {
        StateCoordinates::PhicOmgcXsdlag => params.x_s() * delta_lag_0.clone(),
        StateCoordinates::PhicOmgcOmgs => omgc_0.clone() - lag.clone() + delta_lag_0.clone(),
    };
    let x0 = VecS::<T, STATE_DIM>::new(phic_0.clone(), omgc_0.clone(), third_state);
    let mut p0 = MatrixSxS::<T, STATE_DIM>::zeros();
    p0[(2, 2)] = third_state_variance.clone();
    StateMoments { x: x0, p: p0 }
}

/// Discretize one interval in seconds; `lag` is used only by `PhicOmgcOmgs`.
pub fn discretize_transition<T: RealField>(
    dt: &T,
    params: &TwoComponentParameters<T>,
    omgc_dot: &T,
    lag: &T,
    state_coords: StateCoordinates,
) -> StateTransition<T, STATE_DIM> {
    let u = dt.clone() / params.tau.clone();
    let (k, h, g) = (decay(&u), relaxation(&u), integrated_relaxation(&u));
    let f = construct_transit_f(&u, params, &k, &h, &g, state_coords);
    let b = construct_torques_b(dt, params, omgc_dot, lag, &h, &g, state_coords);
    let q = construct_proccov_q(&u, params, state_coords);
    StateTransition::new(f, q, b)
}

/// Construct F in the selected coordinates using the dimensionless kernels at `dt/tau`.
fn construct_transit_f<T: RealField>(
    dt_tau: &T,
    params: &TwoComponentParameters<T>,
    decay: &T,
    relaxation: &T,
    integrated_relaxation: &T,
    state_coords: StateCoordinates,
) -> MatrixSxS<T, STATE_DIM> {
    let tau = &params.tau;
    let mut f = MatrixSxS::<T, STATE_DIM>::identity();
    match state_coords {
        StateCoordinates::PhicOmgcXsdlag => {
            f[(0, 1)] = tau.clone() * dt_tau.clone();
            f[(0, 2)] = tau.clone() * integrated_relaxation.clone();
            f[(1, 2)] = relaxation.clone();
            f[(2, 2)] = decay.clone();
        }
        StateCoordinates::PhicOmgcOmgs => {
            let (x_c, x_s) = (params.x_c(), params.x_s());
            f[(0, 1)] =
                tau.clone() * (relaxation.clone() * x_s.clone() + dt_tau.clone() * x_c.clone());
            f[(0, 2)] = tau.clone() * integrated_relaxation.clone() * x_s.clone();
            f[(1, 1)] = x_c.clone() + x_s.clone() * decay.clone();
            f[(1, 2)] = x_s.clone() * relaxation.clone();
            f[(2, 1)] = x_c.clone() * relaxation.clone();
            f[(2, 2)] = x_s + x_c * decay.clone();
        }
    }
    f
}

/// Construct the integrated deterministic drive; `lag` is used only by `PhicOmgcOmgs`.
fn construct_torques_b<T: RealField>(
    dt: &T,
    params: &TwoComponentParameters<T>,
    omgc_dot: &T,
    lag: &T,
    relaxation: &T,
    integrated_relaxation: &T,
    state_coords: StateCoordinates,
) -> VecS<T, STATE_DIM> {
    let mut b = VecS::<T, STATE_DIM>::zeros();
    b[0] = omgc_dot.clone() * dt.clone().powi(2) * T::from_f64(0.5).unwrap();
    b[1] = omgc_dot.clone() * dt.clone();
    match state_coords {
        StateCoordinates::PhicOmgcXsdlag => {}
        StateCoordinates::PhicOmgcOmgs => {
            let (x_c, x_s) = (params.x_c(), params.x_s());
            let lag_phase = lag.clone() * params.tau.clone() * integrated_relaxation.clone();
            let lag_freq = lag.clone() * relaxation.clone();
            b[2] = b[1].clone() - x_c * lag_freq.clone();
            b[0] += x_s.clone() * lag_phase;
            b[1] += x_s * lag_freq;
        }
    }
    b
}

fn construct_proccov_q<T: RealField>(
    dt_tau: &T,
    params: &TwoComponentParameters<T>,
    state_coords: StateCoordinates,
) -> MatrixSxS<T, STATE_DIM> {
    let (tau, r) = (&params.tau, &params.xratio_sc);
    let x_c = params.x_c();

    let (u, h, g) = (dt_tau, relaxation(dt_tau), integrated_relaxation(dt_tau));
    let (noise_intensities, noise_directions) = factor_torque_covariance(&params.c_xi);
    let crust_accel_coeff = noise_directions.column(0) / x_c.clone();
    let total_torque_coeff = noise_directions.column(0) + noise_directions.column(1);

    let (c11, c12, c22) = (
        &params.c_xi[(0, 0)],
        &params.c_xi[(0, 1)],
        &params.c_xi[(1, 1)],
    );
    let d_c = c11.clone() / x_c.clone().powi(2);
    let (d_sigma, c_csigma) = (
        c11.clone() + T::from_f64(2.0).unwrap() * c12.clone() + c22.clone(),
        (c11.clone() + c12.clone()) / x_c.clone(),
    );

    let k_hk = h.clone().powi(2) * T::from_f64(0.5).unwrap();
    let (k_kk, k_hh, k_gk) = (
        integral_decay_squared(dt_tau),
        integral_relaxation_squared(dt_tau),
        integral_integrated_relaxation_decay(dt_tau),
    );
    let (beta, res_h) = project_relaxation_onto_decay(u);
    let (gamma, res_g) = project_integrated_relaxation_onto_relaxation(u);

    // Orthogonal kernel residuals avoid cancellation within each noise direction.
    let (phase_var, freq_var) = noise_intensities
        .iter()
        .zip(crust_accel_coeff.iter().zip(total_torque_coeff.iter()))
        .fold((T::zero(), T::zero()), |(phas, freq), (w, (cr, tot))| {
            let tot_squared = tot.clone().powi(2);
            (
                phas + w.clone()
                    * (k_hh.clone() * (cr.clone() + gamma.clone() * tot.clone()).powi(2)
                        + res_g.clone() * tot_squared.clone()),
                freq + w.clone()
                    * (k_kk.clone() * (cr.clone() + beta.clone() * tot.clone()).powi(2)
                        + res_h.clone() * tot_squared),
            )
        });

    let mut q = MatrixSxS::<T, STATE_DIM>::zeros();
    q[(0, 0)] = tau.clone().powi(3) * phase_var;
    q[(0, 1)] = tau.clone().powi(2)
        * T::from_f64(0.5).unwrap()
        * (d_c * h.clone().powi(2)
            + T::from_f64(2.0).unwrap() * c_csigma.clone() * h * g.clone()
            + d_sigma.clone() * g.clone().powi(2));
    q[(1, 1)] = tau.clone() * freq_var;
    let (q02, q12, q22) = match state_coords {
        StateCoordinates::PhicOmgcXsdlag => {
            let (c_cxsdlag, c_sigmaxsdlag) = (
                (c12.clone() - r.clone() * c11.clone()) / x_c.clone(),
                (c12.clone() - r.clone() * c11.clone()) + (c22.clone() - r.clone() * c12.clone()),
            );
            (
                tau.clone().powi(2)
                    * (c_cxsdlag.clone() * k_hk.clone() + c_sigmaxsdlag.clone() * k_gk),
                tau.clone() * (c_cxsdlag * k_kk.clone() + c_sigmaxsdlag * k_hk),
                T::from_f64(2.0).unwrap() * stationary_xsdlag_variance(params) * k_kk,
            )
        }
        StateCoordinates::PhicOmgcOmgs => {
            let x_s = params.x_s();
            let c_cs = c12.clone() / (x_c.clone() * x_s.clone());
            let c_ssigma = (c12.clone() + c22.clone()) / x_s.clone();
            let k_hg = g.powi(2) * T::from_f64(0.5).unwrap();
            let q02 = tau.clone().powi(2)
                * (c_cs.clone() * k_hk.clone()
                    + c_csigma.clone() * k_hh.clone()
                    + c_ssigma.clone() * k_gk
                    + d_sigma.clone() * k_hg);
            let q12 =
                tau.clone() * (c_cs * k_kk.clone() + (c_csigma + c_ssigma) * k_hk + d_sigma * k_hh);

            let superfluid_accel_coeff = noise_directions.column(1) / x_s;
            let superfluid_freq_var = noise_intensities
                .iter()
                .zip(superfluid_accel_coeff.iter().zip(total_torque_coeff.iter()))
                .fold(T::zero(), |variance, (w, (sf, tot))| {
                    variance
                        + w.clone()
                            * (k_kk.clone() * (sf.clone() + beta.clone() * tot.clone()).powi(2)
                                + res_h.clone() * tot.clone().powi(2))
                });
            let q22 = tau.clone() * superfluid_freq_var;
            (q02, q12, q22)
        }
    };
    q[(0, 2)] = q02;
    q[(1, 2)] = q12;
    q[(2, 2)] = q22;
    q[(1, 0)] = q[(0, 1)].clone();
    q[(2, 0)] = q[(0, 2)].clone();
    q[(2, 1)] = q[(1, 2)].clone();
    q
}

fn polyval<T: RealField>(u: &T, coeffs: &[f64]) -> T {
    coeffs
        .iter()
        .skip(1)
        .fold(T::from_f64(coeffs[0]).unwrap(), |acc, &coeff| {
            acc * u.clone() + T::from_f64(coeff).unwrap()
        })
}

fn decay<T: RealField>(u: &T) -> T {
    (-u.clone()).exp()
}

fn relaxation<T: RealField>(u: &T) -> T {
    -((-u.clone()).exp_m1())
}

/// $ g = K_h1 = \int_0^u du' (1 - \exp(-u')) = u - h $ where $ h = 1 - \exp(-u) $.
fn integrated_relaxation<T: RealField>(u: &T) -> T {
    if u.clone().abs() < T::from_f64(1e-3).unwrap() {
        u.clone().powi(2) * polyval(u, &[-1.0 / 120.0, 1.0 / 24.0, -1.0 / 6.0, 1.0 / 2.0])
    } else {
        u.clone() - relaxation(u)
    }
}

/// Project `h(t) = 1 - exp(-t)` onto `k(t) = exp(-t)` over `[0, u]`, `u = dt/tau >= 0`.
/// With $K_{ab}=\int_0^u a(t)b(t)\,dt$, return $(\beta,R_h)$, where
/// $\beta=K_{hk}/K_{kk}=h(u)/(2-h(u))$ and
/// $R_h=\int_0^u(h-\beta k)^2dt=K_{hh}-\beta K_{hk}=u-2\beta$.
/// All quantities are dimensionless; the Taylor residual avoids cancellation for `abs(u) < 0.1`.
fn project_relaxation_onto_decay<T: RealField>(u: &T) -> (T, T) {
    let h = relaxation(u);
    let proj_coeff = h.clone() / (T::from_f64(2.0).unwrap() - h);
    let residual_integral = if u.clone().abs() < T::from_f64(0.1).unwrap() {
        u.clone().powi(3)
            * polyval(
                &u.clone().powi(2),
                &[-31.0 / 362880.0, 17.0 / 20160.0, -1.0 / 120.0, 1.0 / 12.0],
            )
    } else {
        u.clone() - T::from_f64(2.0).unwrap() * proj_coeff.clone()
    };
    (proj_coeff, residual_integral)
}

/// Project `g(t) = t - h(t)` onto `h(t) = 1 - exp(-t)` over `[0, u]`, `u = dt/tau >= 0`.
/// With $K_{ab}=\int_0^u a(t)b(t)\,dt$ and $g'=h$,
/// $K_{hg}=\int_0^u hg\,dt=[g(t)^2/2]_0^u=g(u)^2/2$.
/// Return $(\gamma,R_g)$, where $\gamma=K_{hg}/K_{hh}$ and
/// $R_g=\int_0^u(g-\gamma h)^2dt=K_{gg}-2\gamma K_{hg}+\gamma^2K_{hh}=K_{gg}-\gamma K_{hg}$.
/// All quantities are dimensionless; Taylor expressions avoid zero division and cancellation for `abs(u) < 0.1`.
fn project_integrated_relaxation_onto_relaxation<T: RealField>(u: &T) -> (T, T) {
    if u.clone().abs() < T::from_f64(1e-1).unwrap() {
        let proj_coeff = u.clone()
            * polyval(
                u,
                &[
                    -89.0 / 12902400.0,
                    107.0 / 1075200.0,
                    -1.0 / 7680.0,
                    -7.0 / 1920.0,
                    1.0 / 32.0,
                    3.0 / 8.0,
                ],
            );
        let residual_integral = u.clone().powi(5)
            * polyval(
                u,
                &[
                    -19.0 / 44236800.0,
                    -89.0 / 232243200.0,
                    1.0 / 61440.0,
                    -13.0 / 322560.0,
                    -1.0 / 2304.0,
                    1.0 / 320.0,
                ],
            );
        (proj_coeff, residual_integral)
    } else {
        let k_hg = integrated_relaxation(u).powi(2) * T::from_f64(0.5).unwrap();
        let k_hh = integral_relaxation_squared(u);
        let k_gg = integral_integrated_relaxation_squared(u);
        let proj_coeff = k_hg.clone() / k_hh.clone();
        let residual_integral = k_gg.clone() - proj_coeff.clone() * k_hg.clone();
        (proj_coeff, residual_integral)
    }
}

/// $K_kk = \int_0^u du' \exp(-2u')$
fn integral_decay_squared<T: RealField>(u: &T) -> T {
    let h = relaxation(u);
    h.clone() - h.powi(2) * T::from_f64(0.5).unwrap()
}

/// $ K_hh = \int_0^u du' (1 - \exp(-u'))^2 = u - h - h^2/2 $ where $ h = 1 - \exp(-u) $.
fn integral_relaxation_squared<T: RealField>(u: &T) -> T {
    if u.clone().abs() < T::from_f64(1e-3).unwrap() {
        u.clone().powi(3) * polyval(u, &[7.0 / 60.0, -1.0 / 4.0, 1.0 / 3.0])
    } else {
        let h = relaxation(u);
        u.clone() - h.clone() - h.powi(2) * T::from_f64(0.5).unwrap()
    }
}

/// $ K_hu = \int_0^u du' (1 - \exp(-u')) u' = u^2/2 - h + u \exp(-u) $ where $ h = 1 - \exp(-u) $.
fn integral_time_relaxation<T: RealField>(u: &T) -> T {
    if u.clone().abs() < T::from_f64(1e-3).unwrap() {
        u.clone().powi(3) * polyval(u, &[1.0 / 30.0, -1.0 / 8.0, 1.0 / 3.0])
    } else {
        let (k, h) = (decay(u), relaxation(u));
        u.clone().powi(2) * T::from_f64(0.5).unwrap() - h + u.clone() * k
    }
}

/// $ K_gk = \int_0^u du' g(u') k(u') $, where $ g(u) = u - h $ and $ k(u) = \exp(-u) $, and $ h = 1 - \exp(-u) $.
fn integral_integrated_relaxation_decay<T: RealField>(u: &T) -> T {
    if u.clone().abs() < T::from_f64(1e-3).unwrap() {
        u.clone().powi(3)
            * polyval(
                u,
                &[
                    19.0 / 1680.0,
                    -13.0 / 360.0,
                    11.0 / 120.0,
                    -1.0 / 6.0,
                    1.0 / 6.0,
                ],
            )
    } else {
        let (k, h, g) = (decay(u), relaxation(u), integrated_relaxation(u));
        h.powi(2) * T::from_f64(0.5).unwrap() - g * k
    }
}

/// $ K_gg = \int_0^u du' g(u')^2 $, where $ g(u) = u - h $ and $ h = 1 - \exp(-u) $.
fn integral_integrated_relaxation_squared<T: RealField>(u: &T) -> T {
    if u.clone().abs() < T::from_f64(0.1).unwrap() {
        u.clone().powi(5)
            * polyval(
                u,
                &[
                    -41.0 / 302400.0,
                    17.0 / 25920.0,
                    -1.0 / 360.0,
                    5.0 / 504.0,
                    -1.0 / 36.0,
                    1.0 / 20.0,
                ],
            )
    } else {
        let k_hu = integral_time_relaxation(u);
        let k_hh = integral_relaxation_squared(u);
        u.clone().powi(3) * T::from_f64(1.0 / 3.0).unwrap() - k_hu * T::from_f64(2.0).unwrap()
            + k_hh
    }
}

#[cfg(test)]
mod tests;
