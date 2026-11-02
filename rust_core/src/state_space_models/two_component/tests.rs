use crate::MatrixMxD;

use super::*;

#[test]
fn test_transition_parameter_vjp_matches_physical_builders() {
    use crate::kalman::state_transition_parameter_vjp;
    use num_dual::{Dual64, DualSVec64};
    type Dual5 = DualSVec64<5>;

    fn transition_at<T: RealField>(
        point: [T; 5],
        dt: f64,
        original_coordinates: bool,
    ) -> StateTransition<T, STATE_DIM> {
        let [tau, ratio, sigma2_tot, p_xic, _measurement_scale] = point;
        let params =
            TwoComponentParameters::from_sigma2tot_sigma2cfrac(tau, ratio, sigma2_tot, p_xic);
        let c = |v| T::from_f64(v).unwrap();
        if original_coordinates {
            discretize_transition_phic_omgc_omgs(&c(dt), &params, &c(-0.03), &c(0.07))
        } else {
            discretize_transition_phic_omgc_xsdlag(&c(dt), &params, &c(-0.03))
        }
    }

    let point = [2.5, 0.37, 0.03, 0.4, 1.2];
    let scales = [2.5, 0.37, 0.03, 1.0, 1.2];
    let seeded: [Dual5; 5] =
        std::array::from_fn(|i| Dual5::from_re(point[i] / scales[i]).derivative(i) * scales[i]);
    for original_coordinates in [false, true] {
        for u in [0.0, 1e-4, 0.02, 0.8, 40.0] {
            // The observing interval stays fixed when tau is differentiated.
            let dt = u * point[0];
            let transition = transition_at(seeded, dt, original_coordinates);
            // Freeze seed normalization so every field is exercised without one dominating.
            let f_seed =
                MatrixSxS::<f64, STATE_DIM>::from_fn(|i, j| ((i + 2 * j + 1) as f64).sin())
                    / (1.0 + transition.f.map(|v| v.re).norm());
            let b_seed = VecS::<f64, STATE_DIM>::from_fn(|i, _| ((i + 1) as f64).cos())
                / (1.0 + transition.b.map(|v| v.re).norm());
            let q_seed = MatrixSxS::<f64, STATE_DIM>::from_fn(|i, j| ((i + j + 1) as f64).cos())
                / (1.0 + transition.q.map(|v| v.re).norm());
            for (f_weight, b_weight, q_weight) in [
                (1.0, 0.0, 0.0),
                (0.0, 1.0, 0.0),
                (0.0, 0.0, 1.0),
                (1.0, 1.0, 1.0),
            ] {
                let f_bar = f_seed * f_weight;
                let b_bar = b_seed * b_weight;
                let q_bar = q_seed * q_weight;
                let actual = state_transition_parameter_vjp(&transition, &f_bar, &b_bar, &q_bar);
                assert_eq!(actual[4], 0.0, "measurement scale must not affect dynamics");
                for parameter in 0..5 {
                    let scalar_seeded = std::array::from_fn(|i| {
                        Dual64::new(point[i], if i == parameter { scales[i] } else { 0.0 })
                    });
                    let scalar_transition = transition_at(scalar_seeded, dt, original_coordinates);
                    let forward = (scalar_transition.f.dot(&f_bar.map(Dual64::from_re))
                        + scalar_transition.b.dot(&b_bar.map(Dual64::from_re))
                        + scalar_transition.q.dot(&q_bar.map(Dual64::from_re)))
                    .eps;
                    assert!(
                        (actual[parameter] - forward).abs() <= 2e-11 * (1.0 + forward.abs()),
                        "original={original_coordinates} u={u} weights=({f_weight},{b_weight},{q_weight}) parameter={parameter} actual={} forward={forward}",
                        actual[parameter]
                    );

                    let value_at = |step: f64| {
                        let perturbed = std::array::from_fn(|i| {
                            point[i]
                                + if i == parameter {
                                    step * scales[i]
                                } else {
                                    0.0
                                }
                        });
                        let value = transition_at(perturbed, dt, original_coordinates);
                        value.f.dot(&f_bar) + value.b.dot(&b_bar) + value.q.dot(&q_bar)
                    };
                    for step in [1e-4, 1e-5] {
                        let finite = (value_at(step) - value_at(-step)) / (2.0 * step);
                        assert!(
                            (actual[parameter] - finite).abs()
                                <= 2e-7 * (1.0 + actual[parameter].abs()),
                            "original={original_coordinates} u={u} weights=({f_weight},{b_weight},{q_weight}) parameter={parameter} step={step} actual={} finite={finite}",
                            actual[parameter]
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn test_initial_parameter_vjp_matches_physical_builders() {
    use crate::kalman::initial_state_parameter_vjp;
    use num_dual::{Dual64, DualSVec64};
    type Dual5 = DualSVec64<5>;

    fn initial_at<T: RealField>(
        point: [T; 5],
        original_coordinates: bool,
        delta_lag_0: f64,
    ) -> StateMoments<T, STATE_DIM> {
        let [tau, ratio, sigma2_tot, p_xic, _measurement_scale] = point;
        let params =
            TwoComponentParameters::from_sigma2tot_sigma2cfrac(tau, ratio, sigma2_tot, p_xic);
        let c = |v| T::from_f64(v).unwrap();
        if original_coordinates {
            make_initial_state_phic_omgc_omgs(
                &c(0.1),
                &c(-0.2),
                &c(0.07),
                &c(delta_lag_0),
                &params.stationary_lag_variance(),
            )
        } else {
            make_initial_state_phic_omgc_xsdlag(
                &c(0.1),
                &c(-0.2),
                &c(delta_lag_0),
                &params.x_s(),
                &params.stationary_xsdlag_variance(),
            )
        }
    }

    for sigma2_tot in [0.03, 1e-12] {
        let point = [2.5, 0.37, sigma2_tot, 0.4, 1.2];
        let scales = [2.5, 0.37, sigma2_tot, 1.0, 1.2];
        let seeded: [Dual5; 5] =
            std::array::from_fn(|i| Dual5::from_re(point[i] / scales[i]).derivative(i) * scales[i]);
        for original_coordinates in [false, true] {
            for delta_lag_0 in [0.0, 0.3] {
                let initial = initial_at(seeded, original_coordinates, delta_lag_0);
                let x_seed = VecS::<f64, STATE_DIM>::new(0.4, -0.7, 1.1);
                // Hold this seed fixed and keep the covariance contribution O(1) at both scales.
                let p_seed =
                    MatrixSxS::<f64, STATE_DIM>::from_fn(|i, j| ((i + j + 1) as f64).cos())
                        / initial.p.map(|v| v.re).norm();
                for (x_weight, p_weight) in [(1.0, 0.0), (0.0, 1.0), (1.0, 1.0)] {
                    let x_bar = x_seed * x_weight;
                    let p_bar = p_seed * p_weight;
                    let actual = initial_state_parameter_vjp(&initial, &x_bar, &p_bar);
                    assert_eq!(
                        actual[4], 0.0,
                        "measurement scale must not affect the prior"
                    );
                    if p_weight == 0.0 {
                        if original_coordinates || delta_lag_0 == 0.0 {
                            assert_eq!(actual, VecS::<f64, 5>::zeros());
                        } else {
                            // x_0[2] = ratio/(1+ratio) * delta_lag_0 in the scaled coordinates.
                            let expected =
                                x_bar[2] * delta_lag_0 * scales[1] / (1.0 + point[1]).powi(2);
                            assert!((actual[1] - expected).abs() < 1e-12);
                        }
                    }
                    for parameter in 0..5 {
                        let scalar_seeded = std::array::from_fn(|i| {
                            Dual64::new(point[i], if i == parameter { scales[i] } else { 0.0 })
                        });
                        let scalar_initial =
                            initial_at(scalar_seeded, original_coordinates, delta_lag_0);
                        let forward = (scalar_initial.x.dot(&x_bar.map(Dual64::from_re))
                            + scalar_initial.p.dot(&p_bar.map(Dual64::from_re)))
                        .eps;
                        assert!(
                            (actual[parameter] - forward).abs() <= 2e-11 * (1.0 + forward.abs()),
                            "original={original_coordinates} sigma2_tot={sigma2_tot} delta_lag_0={delta_lag_0} weights=({x_weight},{p_weight}) parameter={parameter} actual={} forward={forward}",
                            actual[parameter]
                        );

                        let value_at = |step: f64| {
                            let perturbed = std::array::from_fn(|i| {
                                point[i]
                                    + if i == parameter {
                                        step * scales[i]
                                    } else {
                                        0.0
                                    }
                            });
                            let value = initial_at(perturbed, original_coordinates, delta_lag_0);
                            value.x.dot(&x_bar) + value.p.dot(&p_bar)
                        };
                        for step in [1e-4, 1e-5] {
                            let finite = (value_at(step) - value_at(-step)) / (2.0 * step);
                            assert!(
                                (actual[parameter] - finite).abs()
                                    <= 2e-7 * (1.0 + actual[parameter].abs()),
                                "original={original_coordinates} sigma2_tot={sigma2_tot} delta_lag_0={delta_lag_0} weights=({x_weight},{p_weight}) parameter={parameter} step={step} actual={} finite={finite}",
                                actual[parameter]
                            );
                        }
                    }
                }
            }
        }
    }
}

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
    let original_transition = discretize_transition_phic_omgc_omgs(&dt, &params, &omgc_dot, &lag);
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
        let (mean_ref, cov_ref) = crate::reference::materialize_state_space_observation_moments(
            &initial.x,
            &initial.p,
            &transitions,
            &shared_epochs,
        )
        .unwrap();
        let (z, d, logdet, _) = crate::kalman::KalmanFilter::new(initial.x, initial.p)
            .run_whitening::<crate::linalg::NalgebraSolver, false>(&shared_epochs, &transitions)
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
