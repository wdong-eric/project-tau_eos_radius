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
mod tests {
    use crate::MatrixMxD;

    use super::*;

    #[test]
    fn test_initial_states() {
        // Nonzero equilibrium lag and departure distinguish the two means.
        for lag_var in [0.0_f64, 8.0] {
            let original = make_initial_state_phic_omgc_omgs(&1.0, &2.0, &3.0, &4.0, &lag_var);
            let xsdlag_var = 0.25_f64.powi(2) * lag_var;
            let scaled = make_initial_state_phic_omgc_xsdlag(&1.0, &2.0, &4.0, &0.25, &xsdlag_var);
            assert_eq!(original.x, VecS::<f64, STATE_DIM>::new(1.0, 2.0, 3.0));
            assert_eq!(scaled.x, VecS::<f64, STATE_DIM>::new(1.0, 2.0, 1.0));
            assert_eq!(
                original.p,
                MatrixSxS::from_diagonal(&VecS::<f64, STATE_DIM>::new(0.0, 0.0, lag_var))
            );
            assert_eq!(
                scaled.p,
                MatrixSxS::from_diagonal(&VecS::<f64, STATE_DIM>::new(0.0, 0.0, xsdlag_var))
            );
        }
    }

    #[test]
    fn test_transition_kernels() {
        assert_eq!(polyval(&7.0_f64, &[2.0, 3.0]), 17.0);
        assert_eq!(decay(&0.0_f64), 1.0);
        assert_eq!(relaxation(&0.0_f64), 0.0);
        assert_eq!(integrated_relaxation(&0.0_f64), 0.0);

        // Test cases for integrated_relaxation function
        let cases: [(f64, f64); 6] = [
            (1e-12, 4.99999999999833372e-25),
            (0.00099, 4.89888323516910174e-7),
            (0.001, 4.99833374991668065e-7),
            (0.00101, 5.09878326516410179e-7),
            (0.8, 2.49328964117221580e-1),
            (40.0, 39.0),
        ];
        for (u, expected) in cases {
            let actual = integrated_relaxation(&u);
            assert!(
                (actual - expected).abs() < 2e-12 * expected.abs(),
                "integrated_relaxation({u}) = {actual}, expected {expected}"
            );
        }
    }

    #[test]
    fn test_transition_f() {
        // zero elapsed time
        let tau = 2.0_f64;
        assert_eq!(
            construct_transit_f_phic_omgc_xsdlag(
                &0.0,
                &tau,
                &decay(&0.0),
                &relaxation(&0.0),
                &integrated_relaxation(&0.0)
            ),
            MatrixSxS::<f64, STATE_DIM>::identity()
        );
        // one relaxation half-life
        let dt_tau = 2.0_f64.ln();
        let x0 = crate::VecS::<f64, STATE_DIM>::new(1.0, 2.0, 3.0);
        let expected = crate::VecS::<f64, STATE_DIM>::new(10.0 * dt_tau - 2.0, 3.5, 1.5);
        let f = construct_transit_f_phic_omgc_xsdlag(
            &dt_tau,
            &tau,
            &decay(&dt_tau),
            &relaxation(&dt_tau),
            &integrated_relaxation(&dt_tau),
        );
        let actual = f * x0;
        assert!(
            (actual - expected).norm() < 1e-12,
            "actual: {actual:?}, expected: {expected:?}"
        );
    }

    #[test]
    fn test_transition_coordinate_consistency() {
        for ratio in [1e-12, 0.37, 100.0] {
            let params = TwoComponentParameters::new(2.0_f64, ratio, 0.03, 0.02);
            let x_s = params.x_s();
            let (omgc_dot, lag) = (-0.03, 0.07);
            // Linear part of a = x_s * (lag - omega_c + omega_s).
            let mut transform = MatrixSxS::<f64, STATE_DIM>::identity();
            transform[(2, 1)] = -x_s;
            transform[(2, 2)] = x_s;
            let offset = VecS::<f64, STATE_DIM>::new(0.0, 0.0, x_s * lag);
            for u in [0.0, 1e-12, 0.00099, 0.00101, 0.099, 0.101, 0.8, 40.0] {
                let dt = u * params.tau;
                let original = discretize_transition_phic_omgc_omgs(&dt, &params, &omgc_dot, &lag);
                let scaled = discretize_transition_phic_omgc_xsdlag(&dt, &params, &omgc_dot);
                let actual = transform * original.f;
                let expected = scaled.f * transform;
                assert!(
                    (actual - expected).norm() <= 2e-12 * expected.norm(),
                    "F coordinate consistency: u={u}, ratio={ratio}"
                );
                // Affine offset is essential when comparing deterministic drives.
                let actual = transform * original.b + offset;
                let expected = scaled.f * offset + scaled.b;
                assert!(
                    (actual - expected).norm() <= 2e-12 * expected.norm(),
                    "b coordinate consistency: u={u}, ratio={ratio}"
                );
                assert_eq!(original.q, original.q.transpose());
                let actual = transform * original.q * transform.transpose();
                // Scale by contributions before cancellation in the coordinate transform.
                let absolute_transform = transform.map(f64::abs);
                let scale =
                    absolute_transform * original.q.map(f64::abs) * absolute_transform.transpose();
                for i in 0..9 {
                    assert!(
                        (actual[i] - scaled.q[i]).abs() <= 1e-8 * (scale[i] + scaled.q[i].abs()),
                        "Q entry {i} coordinate consistency: u={u}, ratio={ratio}"
                    );
                }
                if u == 0.0 {
                    assert_eq!(original.q, MatrixSxS::<f64, STATE_DIM>::zeros());
                    assert_eq!(original.b, VecS::<f64, STATE_DIM>::zeros());
                }
            }
        }
    }

    #[test]
    fn test_covariance_q_kernels() {
        assert_eq!(integral_decay_squared(&0.0_f64), 0.0);
        assert_eq!(integral_relaxation_squared(&0.0_f64), 0.0);
        assert_eq!(integral_time_relaxation(&0.0_f64), 0.0);
        assert_eq!(integral_integrated_relaxation_decay(&0.0_f64), 0.0);
        assert_eq!(integral_integrated_relaxation_squared(&0.0_f64), 0.0);

        let cases: [(f64, [f64; 5]); 6] = [
            (
                1e-12,
                [
                    9.9999999999899993e-13,
                    3.3333333333308333e-37,
                    3.3333333333320832e-37,
                    1.6666666666650001e-37,
                    4.9999999999972219e-62,
                ],
            ),
            (
                0.00099,
                [
                    9.8902054654592805e-4,
                    3.2319296190712229e-10,
                    3.2331295719188136e-10,
                    1.6155648780510055e-10,
                    4.7523359512745208e-17,
                ],
            ),
            (
                0.00101,
                [
                    1.0089805865206053e-3,
                    3.4317363823778900e-10,
                    3.4330362619171462e-10,
                    1.7154349563593404e-10,
                    5.2521026467406165e-17,
                ],
            ),
            (
                0.099,
                [
                    8.9815073431084483e-2,
                    3.0048947818148164e-4,
                    3.1173611787979730e-4,
                    1.4654533675318820e-4,
                    4.5024242188708186e-7,
                ],
            ),
            (
                0.101,
                [
                    9.1452536028881676e-2,
                    3.1860180060985397e-4,
                    3.3076920733636229e-4,
                    1.5529970740940245e-4,
                    4.9705260379610836e-7,
                ],
            ),
            (
                40.0,
                [
                    0.5,
                    38.5,
                    799.0,
                    4.9999999999999983e-1,
                    1.9773833333333332e4,
                ],
            ),
        ];
        for (u, expected) in cases {
            let actual = [
                integral_decay_squared(&u),
                integral_relaxation_squared(&u),
                integral_time_relaxation(&u),
                integral_integrated_relaxation_decay(&u),
                integral_integrated_relaxation_squared(&u),
            ];
            for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
                assert!(
                    (a - e).abs() < 2e-9 * e.abs(),
                    "integral kernel {i}({u}) = {a}, expected {e}"
                );
            }
        }
    }

    #[test]
    fn test_native_model_whitening() {
        let params = TwoComponentParameters::new(2.0_f64, 0.37, 0.03, 0.02);
        let (phic_0, omgc_0, delta_lag_0) = (0.1, 0.2, -0.3);
        let (lag, omgc_dot, dt) = (0.07, -0.03, 1.6);

        let lag_var = params.stationary_lag_variance();
        // (initial states, transitions) -- xsdlag
        let original_initials =
            make_initial_state_phic_omgc_omgs(&phic_0, &omgc_0, &lag, &delta_lag_0, &lag_var);
        let scaled_initials = make_initial_state_phic_omgc_xsdlag(
            &phic_0,
            &omgc_0,
            &delta_lag_0,
            &params.x_s(),
            &params.stationary_xsdlag_variance(),
        );
        let original_transition =
            discretize_transition_phic_omgc_omgs(&dt, &params, &omgc_dot, &lag);
        let scaled_transition = discretize_transition_phic_omgc_xsdlag(&dt, &params, &omgc_dot);

        // EpochObservations
        let y1 = crate::VecM::<f64>::from_vec(vec![0.15]);
        let shared_ep1 = crate::observation::EpochObservation::new(
            y1.clone(),
            crate::MatrixMxS::<f64, STATE_DIM>::from_vec(vec![1.0, 0.0, 0.0]),
            crate::MatrixMxM::<f64>::from_vec(y1.len(), y1.len(), vec![0.1]),
            crate::MatrixMxD::<f64>::from_vec(y1.len(), 1, vec![1.0]),
        )
        .unwrap();
        let y2 = crate::VecM::<f64>::from_vec(vec![0.4, 0.5]);
        let shared_ep2 = crate::observation::EpochObservation::new(
            y2.clone(),
            crate::MatrixMxS::<f64, STATE_DIM>::from_vec(vec![1.0, 1.0, 0.0, 0.0, 0.0, 0.0]),
            crate::MatrixMxM::<f64>::from_vec(y2.len(), y2.len(), vec![0.2, 0.04, 0.04, 0.3]),
            crate::MatrixMxD::<f64>::from_vec(y2.len(), 1, vec![1.0, 1.0]),
        )
        .unwrap();
        let shared_epochs = [shared_ep1, shared_ep2];
        let y = nalgebra::dvector![0.15, 0.4, 0.5];
        let design = MatrixMxD::<f64>::from_element(3, 1, 1.0);
        let outputs = [
            (original_initials, original_transition),
            (scaled_initials, scaled_transition),
        ]
        .map(|(initial, transition)| {
            let transitions = [transition];
            let (mean_ref, cov_ref) =
                crate::reference::materialize_state_space_observation_moments(
                    &initial.x,
                    &initial.p,
                    &transitions,
                    &shared_epochs,
                )
                .unwrap();
            let (z, d, logdet) = crate::kalman::KalmanFilter::new(initial.x, initial.p)
                .run_whitening(&shared_epochs, &transitions)
                .unwrap();

            let chol_c = cov_ref.cholesky().unwrap();
            let z_dense = chol_c.l().solve_lower_triangular(&(&y - mean_ref)).unwrap();
            let d_dense = chol_c.l().solve_lower_triangular(&design).unwrap();
            // make sure two whitening methods produce the same results
            assert!(
                (&z - &z_dense).abs().max() < 1e-12,
                "whitened innovation vector {z:?} does not match expected {z_dense:?}",
            );
            assert!(
                (&d - &d_dense).abs().max() < 1e-12,
                "whitened design matrix {d:?} does not match expected {d_dense:?}",
            );
            assert!(
                (logdet - chol_c.ln_determinant()).abs() < 1e-12,
                "logdet {logdet:?} does not match expected {:?}",
                chol_c.ln_determinant()
            );
            (z, d, logdet)
        });
        // compare the two coordinate systems
        assert!(
            (&outputs[0].0 - &outputs[1].0).abs().max() < 1e-12,
            "whitened innovation vectors do not match between coordinate systems"
        );
        assert!(
            (&outputs[0].1 - &outputs[1].1).abs().max() < 1e-12,
            "whitened design matrices do not match between coordinate systems"
        );
        assert!(
            (outputs[0].2 - outputs[1].2).abs() < 1e-12,
            "whitened log determinants do not match between coordinate systems"
        );
    }
}
