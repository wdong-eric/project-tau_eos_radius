use crate::{
    MatrixSxS, VecS,
    kalman::{StateMoments, StateTransition},
};
use nalgebra::RealField;

const STATE_DIM: usize = 3;

#[derive(Debug, Clone)]
pub struct TwoComponentParameters<T> {
    pub tau: T,      // s
    pub xratio: T,   // dimensionless
    pub sigma2_c: T, // rad^2/s^3
    pub sigma2_s: T, // rad^2/s^3
}

impl<T: RealField> TwoComponentParameters<T> {
    pub fn new(tau: T, xratio: T, sigma2_c: T, sigma2_s: T) -> Self {
        Self {
            tau,
            xratio,
            sigma2_c,
            sigma2_s,
        }
    }

    pub fn from_sigma2tot_sigma2cfrac(
        tau: T,
        xratio_sc: T,
        sigma2_tot: T,
        sigma2_cfrac: T,
    ) -> Self {
        let (sigma2_c, sigma2_s) =
            Self::sigma2c_sigma2s_from_sigma2tot_sigma2cfrac(sigma2_tot, sigma2_cfrac);
        Self {
            tau,
            xratio: xratio_sc,
            sigma2_c,
            sigma2_s,
        }
    }

    pub fn from_xc_sigma2tot_sigma2cfrac(tau: T, xc: T, sigma2_tot: T, sigma2_cfrac: T) -> Self {
        let xratio_sc = (T::one() - xc.clone()) / xc.clone();
        let (sigma2_c, sigma2_s) =
            Self::sigma2c_sigma2s_from_sigma2tot_sigma2cfrac(sigma2_tot, sigma2_cfrac);
        Self {
            tau,
            xratio: xratio_sc,
            sigma2_c,
            sigma2_s,
        }
    }

    pub fn x_c(&self) -> T {
        T::one() / (T::one() + self.xratio.clone())
    }
    pub fn x_s(&self) -> T {
        self.xratio.clone() / (T::one() + self.xratio.clone())
    }
    fn sigma2c_sigma2s_from_sigma2tot_sigma2cfrac(sigma2_tot: T, sigma2_cfrac: T) -> (T, T) {
        let sigma2_c = sigma2_tot.clone() * sigma2_cfrac.clone();
        let sigma2_s = sigma2_tot * (T::one() - sigma2_cfrac);
        (sigma2_c, sigma2_s)
    }

    pub fn stationary_lag_variance(&self) -> T {
        T::from_f64(0.5).unwrap()
            * self.tau.clone()
            * (self.sigma2_c.clone() / self.x_c().powi(2)
                + self.sigma2_s.clone() / self.x_s().powi(2))
    }

    pub fn stationary_xsdlag_variance(&self) -> T {
        T::from_f64(0.5).unwrap()
            * self.tau.clone()
            * (self.sigma2_s.clone() + self.sigma2_c.clone() * self.xratio.clone().powi(2))
    }
}

pub fn make_initial_state_phic_omgc_xsdlag<T: RealField>(
    phic_0: &T,
    omgc_0: &T,
    delta_lag_0: &T,
    x_s: &T,
    xsdlag_var: &T,
) -> StateMoments<T, STATE_DIM> {
    let x0 = VecS::<T, STATE_DIM>::new(
        phic_0.clone(),
        omgc_0.clone(),
        x_s.clone() * delta_lag_0.clone(),
    );
    let mut p0 = MatrixSxS::<T, STATE_DIM>::zeros();
    p0[(2, 2)] = xsdlag_var.clone();
    StateMoments { x: x0, p: p0 }
}

pub fn make_initial_state_phic_omgc_omgs<T: RealField>(
    phic_0: &T,
    omgc_0: &T,
    lag: &T,
    delta_lag_0: &T,
    lag_var: &T,
) -> StateMoments<T, STATE_DIM> {
    let x0 = VecS::<T, STATE_DIM>::new(
        phic_0.clone(),
        omgc_0.clone(),
        omgc_0.clone() - lag.clone() + delta_lag_0.clone(),
    );
    let mut p0 = MatrixSxS::<T, STATE_DIM>::zeros();
    p0[(2, 2)] = lag_var.clone();
    StateMoments { x: x0, p: p0 }
}

pub fn discretize_transition_phic_omgc_xsdlag<T: RealField>(
    dt: &T,
    params: &TwoComponentParameters<T>,
    omgc_dot: &T,
) -> StateTransition<T, STATE_DIM> {
    let u = dt.clone() / params.tau.clone();
    let (k, h, g) = (decay(&u), relaxation(&u), integrated_relaxation(&u));
    let f = construct_transit_f_phic_omgc_xsdlag(&u, &params.tau, &k, &h, &g);
    let b = construct_torques_b_phic_omgc_xsdlag(dt, omgc_dot);
    let q = construct_proccov_q_phic_omgc_xsdlag(
        &u,
        &params.tau,
        &params.xratio,
        &params.sigma2_c,
        &params.sigma2_s,
    );
    StateTransition::new(f, q, b)
}

pub fn discretize_transition_phic_omgc_omgs<T: RealField>(
    dt: &T,
    params: &TwoComponentParameters<T>,
    omgc_dot: &T,
    lag: &T,
) -> StateTransition<T, STATE_DIM> {
    let u = dt.clone() / params.tau.clone();
    let (x_c, x_s) = (params.x_c(), params.x_s());
    let (k, h, g) = (decay(&u), relaxation(&u), integrated_relaxation(&u));
    let f = construct_transit_f_phic_omgc_omgs(&u, &params.tau, &x_c, &x_s, &k, &h, &g);
    let b = construct_torques_b_phic_omgc_omgs(dt, &params.tau, omgc_dot, &x_c, &x_s, lag, &h, &g);
    let q = construct_proccov_q_phic_omgc_omgs(
        &u,
        &params.tau,
        &params.xratio,
        &params.sigma2_c,
        &params.sigma2_s,
    );
    StateTransition::new(f, q, b)
}

fn construct_transit_f_phic_omgc_xsdlag<T: RealField>(
    dt_tau: &T,
    tau: &T,
    decay: &T,
    relaxation: &T,
    integrated_relaxation: &T,
) -> MatrixSxS<T, STATE_DIM> {
    let mut f = MatrixSxS::<T, STATE_DIM>::identity();
    f[(0, 1)] = tau.clone() * dt_tau.clone();
    f[(0, 2)] = tau.clone() * integrated_relaxation.clone();
    f[(1, 2)] = relaxation.clone();
    f[(2, 2)] = decay.clone();
    f
}

fn construct_transit_f_phic_omgc_omgs<T: RealField>(
    dt_tau: &T,
    tau: &T,
    x_c: &T,
    x_s: &T,
    decay: &T,
    relaxation: &T,
    integrated_relaxation: &T,
) -> MatrixSxS<T, STATE_DIM> {
    let mut f = MatrixSxS::<T, STATE_DIM>::identity();
    f[(0, 1)] = tau.clone() * (relaxation.clone() * x_s.clone() + dt_tau.clone() * x_c.clone());
    f[(0, 2)] = tau.clone() * integrated_relaxation.clone() * x_s.clone();
    f[(1, 1)] = x_c.clone() + x_s.clone() * decay.clone();
    f[(1, 2)] = x_s.clone() * relaxation.clone();
    f[(2, 1)] = x_c.clone() * relaxation.clone();
    f[(2, 2)] = x_s.clone() + x_c.clone() * decay.clone();
    f
}

fn construct_torques_b_phic_omgc_xsdlag<T: RealField>(dt: &T, omgc_dot: &T) -> VecS<T, STATE_DIM> {
    let mut b = VecS::<T, STATE_DIM>::zeros();
    b[0] = omgc_dot.clone() * dt.clone().powi(2) * T::from_f64(0.5).unwrap();
    b[1] = omgc_dot.clone() * dt.clone();
    b
}

fn construct_torques_b_phic_omgc_omgs<T: RealField>(
    dt: &T,
    tau: &T,
    omgc_dot: &T,
    x_c: &T,
    x_s: &T,
    lag: &T,
    relaxation: &T,
    integrated_relaxation: &T,
) -> VecS<T, STATE_DIM> {
    let mut b = construct_torques_b_phic_omgc_xsdlag(dt, omgc_dot);
    let lag_phase = lag.clone() * tau.clone() * integrated_relaxation.clone();
    let lag_freq = lag.clone() * relaxation.clone();
    b[2] = b[1].clone() - x_c.clone() * lag_freq.clone();
    b[0] += x_s.clone() * lag_phase;
    b[1] += x_s.clone() * lag_freq;
    b
}

fn construct_proccov_q_phic_omgc_xsdlag<T: RealField>(
    dt_tau: &T,
    tau: &T,
    xratio: &T,
    sigma2_c: &T,
    sigma2_s: &T,
) -> MatrixSxS<T, STATE_DIM> {
    let (u, h, g) = (dt_tau, relaxation(dt_tau), integrated_relaxation(dt_tau));
    let k_hk = h.clone().powi(2) * T::from_f64(0.5).unwrap();
    let k_uu = dt_tau.clone().powi(3) * T::from_f64(1.0 / 3.0).unwrap();
    let (k_kk, k_hh, k_hu, k_gk, k_gg) = (
        integral_decay_squared(dt_tau),
        integral_relaxation_squared(dt_tau),
        integral_time_relaxation(dt_tau),
        integral_integrated_relaxation_decay(dt_tau),
        integral_integrated_relaxation_squared(dt_tau),
    );

    let mut q = MatrixSxS::<T, STATE_DIM>::zeros();
    q[(0, 0)] = tau.clone().powi(3)
        * (sigma2_c.clone()
            * (k_uu
                + xratio.clone() * k_hu * T::from_f64(2.0).unwrap()
                + xratio.clone().powi(2) * k_hh.clone())
            + sigma2_s.clone() * k_gg);
    q[(0, 1)] = tau.clone().powi(2)
        * T::from_f64(0.5).unwrap()
        * (sigma2_c.clone() * (u.clone() + xratio.clone() * h.clone()).powi(2)
            + sigma2_s.clone() * g.powi(2));
    q[(0, 2)] = tau.clone().powi(2)
        * (sigma2_s.clone() * k_gk.clone()
            - sigma2_c.clone()
                * xratio.clone()
                * (k_gk.clone() + (T::from_f64(1.0).unwrap() + xratio.clone()) * k_hk.clone()));
    q[(1, 1)] = tau.clone()
        * (sigma2_s.clone() * k_hh.clone()
            + sigma2_c.clone()
                * (u.clone()
                    + xratio.clone() * h.clone() * T::from_f64(2.0).unwrap()
                    + xratio.clone().powi(2) * k_kk.clone()));
    q[(1, 2)] = tau.clone()
        * (sigma2_s.clone() * k_hk.clone()
            - sigma2_c.clone() * xratio.clone() * (h.clone() + xratio.clone() * k_kk.clone()));
    q[(2, 2)] = tau.clone() * (sigma2_c.clone() * xratio.clone().powi(2) + sigma2_s.clone()) * k_kk;

    q[(1, 0)] = q[(0, 1)].clone();
    q[(2, 0)] = q[(0, 2)].clone();
    q[(2, 1)] = q[(1, 2)].clone();
    q
}

fn construct_proccov_q_phic_omgc_omgs<T: RealField>(
    dt_tau: &T,
    tau: &T,
    xratio: &T,
    sigma2_c: &T,
    sigma2_s: &T,
) -> MatrixSxS<T, STATE_DIM> {
    let (u, h, g) = (dt_tau, relaxation(dt_tau), integrated_relaxation(dt_tau));
    let ratio_inv = T::one() / xratio.clone();
    let k_hk = h.clone().powi(2) * T::from_f64(0.5).unwrap();
    let k_uu = u.clone().powi(3) * T::from_f64(1.0 / 3.0).unwrap();
    let (k_kk, k_hh, k_hu, k_gk, k_gg) = (
        integral_decay_squared(u),
        integral_relaxation_squared(u),
        integral_time_relaxation(u),
        integral_integrated_relaxation_decay(u),
        integral_integrated_relaxation_squared(u),
    );

    let mut q = MatrixSxS::<T, STATE_DIM>::zeros();
    q[(0, 0)] = tau.clone().powi(3)
        * (sigma2_c.clone()
            * (k_uu
                + xratio.clone() * k_hu.clone() * T::from_f64(2.0).unwrap()
                + xratio.clone().powi(2) * k_hh.clone())
            + sigma2_s.clone() * k_gg);
    q[(0, 1)] = tau.clone().powi(2)
        * T::from_f64(0.5).unwrap()
        * (sigma2_c.clone() * (u.clone() + xratio.clone() * h.clone()).powi(2)
            + sigma2_s.clone() * g.clone().powi(2));
    q[(0, 2)] = tau.clone().powi(2)
        * (sigma2_c.clone() * (k_hu + xratio.clone() * k_hh.clone())
            + sigma2_s.clone()
                * (g.clone().powi(2) * T::from_f64(0.5).unwrap()
                    + (T::one() + ratio_inv.clone()) * k_gk));
    q[(1, 1)] = tau.clone()
        * (sigma2_s.clone() * k_hh.clone()
            + sigma2_c.clone()
                * (u.clone()
                    + xratio.clone() * h.clone() * T::from_f64(2.0).unwrap()
                    + xratio.clone().powi(2) * k_kk.clone()));
    q[(1, 2)] = tau.clone()
        * (sigma2_c.clone() * (g.clone() + xratio.clone() * k_hk.clone())
            + sigma2_s.clone() * (g + ratio_inv.clone() * k_hk));
    q[(2, 2)] = tau.clone()
        * (sigma2_c.clone() * k_hh
            + sigma2_s.clone()
                * (u.clone()
                    + ratio_inv.clone() * h * T::from_f64(2.0).unwrap()
                    + ratio_inv.powi(2) * k_kk));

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
