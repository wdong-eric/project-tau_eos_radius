use super::*;
use crate::linalg::{BlasSolver, NalgebraSolver};
use nalgebra::Const;

#[test]
fn test_whitening_outputs_vjp_scalar_combined_seeds() {
    let l = MatrixMxM::<f64>::from_vec(1, 1, vec![4.0]);
    let z = VecM::<f64>::from_vec(vec![1.0]);
    let w = MatrixMxD::<f64>::from_vec(1, 2, vec![1.0, 2.0]);

    let (s_bar, innovation_bar, aux_innov_bar) = whitening_outputs_f64_vjp(
        &l,
        z.as_view(),
        w.as_view(),
        VecM::from_vec(vec![3.0]),
        MatrixMxD::from_vec(1, 2, vec![5.0, 7.0]),
        2.0,
    );

    // At S=16, v=4, E=[4,8], differentiate 3*z + 5*W[0] + 7*W[1] + 2*ln(S).
    assert!((s_bar[(0, 0)] + 9.0 / 16.0).abs() < 1e-12);
    assert!((innovation_bar[0] - 3.0 / 4.0).abs() < 1e-12);
    assert!((aux_innov_bar - MatrixMxD::from_vec(1, 2, vec![5.0 / 4.0, 7.0 / 4.0])).norm() < 1e-12);
}

#[test]
fn test_whitening_outputs_vjp_logdet_only() {
    let s = MatrixMxM::<f64>::from_row_slice(2, 2, &[4.0, 2.0, 2.0, 10.0]);
    let l = s.cholesky().unwrap().l();
    let logdet_seed = -0.7;
    let expected = MatrixMxM::from_row_slice(2, 2, &[10.0, -2.0, -2.0, 4.0]) * (logdet_seed / 36.0);
    for columns in [0, 3] {
        let (s_bar, innovation_bar, aux_innov_bar) = whitening_outputs_f64_vjp(
            &l,
            VecM::from_vec(vec![0.3, -1.2]).as_view(),
            MatrixMxD::from_fn(2, columns, |i, j| (i + j + 1) as f64).as_view(),
            VecM::zeros(2),
            MatrixMxD::zeros(2, columns),
            logdet_seed,
        );

        // d(log det S)/dS = S^{-1}; the whitening inputs have no contribution.
        assert!((&s_bar - &expected).norm() < 1e-12);
        assert_eq!(innovation_bar, VecM::zeros(2));
        assert_eq!(aux_innov_bar, MatrixMxD::zeros(2, columns));
    }
}

#[test]
fn test_whitening_outputs_vjp_matches_forward_and_finite_differences() {
    use num_dual::Dual64;

    for (m, columns) in [(1, 0), (1, 2), (3, 0), (3, 2), (4, 105), (16, 3), (59, 3)] {
        let factor = MatrixMxM::<f64>::from_fn(m, m, |i, j| 0.05 * ((i + 2 * j + 1) as f64).sin());
        for scale in [1.0_f64, 1e-8] {
            let s = (&factor * factor.transpose() + MatrixMxM::identity(m, m)) * scale;
            // Keep whitened values O(1) while exercising very different covariance scales.
            let innovation = VecM::from_fn(m, |i, _| scale.sqrt() * ((i + 1) as f64).sin());
            let aux_innov = MatrixMxD::from_fn(m, columns, |i, j| {
                scale.sqrt() * ((2 * i + j + 1) as f64).cos()
            });
            let l = s.clone().cholesky().unwrap().l();
            let z = l.solve_lower_triangular(&innovation).unwrap();
            let w = l.solve_lower_triangular(&aux_innov).unwrap();

            for (seed_index, (z_weight, w_weight, logdet_seed)) in [
                (1.0, 0.0, 0.0),
                (0.0, 1.0, 0.0),
                (0.0, 0.0, -0.7),
                (1.0, 1.0, 0.4),
            ]
            .into_iter()
            .enumerate()
            {
                let z_seed = VecM::from_fn(m, |i, _| z_weight * ((2 * i + 1) as f64).cos());
                let w_seed = MatrixMxD::from_fn(m, columns, |i, j| {
                    w_weight * ((i + 2 * j + 1) as f64).sin()
                });
                let (s_bar, innovation_bar, aux_innov_bar) = whitening_outputs_f64_vjp(
                    &l,
                    z.as_view(),
                    w.as_view(),
                    z_seed.clone(),
                    w_seed.clone(),
                    logdet_seed,
                );
                assert_eq!(s_bar.shape(), (m, m));
                assert_eq!(innovation_bar.shape(), (m, 1));
                assert_eq!(aux_innov_bar.shape(), (m, columns));
                assert!((&s_bar - s_bar.transpose()).norm() <= 1e-12 * (1.0 + s_bar.norm()));

                let objective = |s: MatrixMxM<f64>, v: VecM<f64>, e: MatrixMxD<f64>| {
                    let chol = s.cholesky().unwrap();
                    let l = chol.l();
                    l.solve_lower_triangular(&v).unwrap().dot(&z_seed)
                        + l.solve_lower_triangular(&e).unwrap().dot(&w_seed)
                        + chol.ln_determinant() * logdet_seed
                };
                for (direction, (vary_s, vary_v, vary_e)) in [
                    (true, false, false),
                    (false, true, false),
                    (false, false, true),
                    (true, true, true),
                ]
                .into_iter()
                .enumerate()
                {
                    // Covariance directions must be symmetric for this cotangent convention.
                    let ds = MatrixMxM::from_fn(m, m, |i, j| {
                        if vary_s {
                            scale * 0.04 * ((i + j + direction + 1) as f64).cos()
                        } else {
                            0.0
                        }
                    });
                    let dv = VecM::from_fn(m, |i, _| {
                        if vary_v {
                            scale.sqrt() * 0.1 * ((i + direction + 1) as f64).sin()
                        } else {
                            0.0
                        }
                    });
                    let de = MatrixMxD::from_fn(m, columns, |i, j| {
                        if vary_e {
                            scale.sqrt() * 0.1 * ((i + 2 * j + direction + 1) as f64).cos()
                        } else {
                            0.0
                        }
                    });
                    let dual_chol = s.zip_map(&ds, Dual64::new).cholesky().unwrap();
                    let dual_l = dual_chol.l();
                    let dual_z = dual_l
                        .solve_lower_triangular(&innovation.zip_map(&dv, Dual64::new))
                        .unwrap();
                    let dual_w = dual_l
                        .solve_lower_triangular(&aux_innov.zip_map(&de, Dual64::new))
                        .unwrap();
                    let forward = dual_z.map(|v| v.eps).dot(&z_seed)
                        + dual_w.map(|v| v.eps).dot(&w_seed)
                        + dual_chol.ln_determinant().eps * logdet_seed;
                    let reverse = s_bar.dot(&ds) + innovation_bar.dot(&dv) + aux_innov_bar.dot(&de);
                    assert!(
                        (forward - reverse).abs() <= 2e-10 * (1.0 + forward.abs()),
                        "m={m} columns={columns} scale={scale} seed={seed_index} direction={direction} forward={forward} reverse={reverse}"
                    );

                    for step in [1e-4, 1e-5] {
                        let plus = objective(
                            &s + step * &ds,
                            &innovation + step * &dv,
                            &aux_innov + step * &de,
                        );
                        let minus = objective(
                            &s - step * &ds,
                            &innovation - step * &dv,
                            &aux_innov - step * &de,
                        );
                        let finite = (plus - minus) / (2.0 * step);
                        assert!(
                            (finite - reverse).abs() <= 2e-7 * (1.0 + reverse.abs()),
                            "m={m} columns={columns} scale={scale} seed={seed_index} direction={direction} step={step} finite={finite} reverse={reverse}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn test_kalman_gain_vjp_scalar_fixed_s() {
    let p_pred = MatrixSxS::<f64, 1>::from_vec(vec![9.0]);
    let h = MatrixMxS::<f64, 1>::from_vec(vec![1.0]);
    let l = MatrixMxM::<f64>::from_vec(1, 1, vec![4.0]);
    let gain = MatrixSxM::<f64, 1>::from_vec_generic(Const::<1>, Dyn(1), vec![9.0 / 16.0]);
    let seed = MatrixSxM::<f64, 1>::from_vec_generic(Const::<1>, Dyn(1), vec![3.0]);

    let (p_bar, s_bar, h_bar) = kalman_gain_f64_vjp(&l, &gain, &h, &p_pred, seed);

    // J = 3 * P * H / S, with S independent of P and H at this helper boundary.
    assert!((p_bar[(0, 0)] - 3.0 / 16.0).abs() < 1e-12);
    assert!((s_bar[(0, 0)] + 27.0 / 256.0).abs() < 1e-12);
    assert!((h_bar[(0, 0)] - 27.0 / 16.0).abs() < 1e-12);
}

#[test]
fn test_update_covariance_vjp_scalar_independent_gain() {
    let p_pred = MatrixSxS::<f64, 1>::from_vec(vec![9.0]);
    let gain = MatrixSxM::<f64, 1>::from_vec_generic(Const::<1>, Dyn(1), vec![0.25]);
    let h = MatrixMxS::<f64, 1>::from_vec(vec![1.0]);
    let r = MatrixMxM::<f64>::from_vec(1, 1, vec![7.0]);
    let seed = MatrixSxS::<f64, 1>::identity();

    let (p_bar, gain_bar, r_bar, h_bar) = update_covariance_f64_vjp(&p_pred, &gain, &h, &r, &seed);

    // This gain is deliberately not optimal, so the two gain contributions do not cancel.
    assert!((p_bar[(0, 0)] - 9.0 / 16.0).abs() < 1e-12);
    assert!((gain_bar[(0, 0)] + 10.0).abs() < 1e-12);
    assert!((r_bar[(0, 0)] - 1.0 / 16.0).abs() < 1e-12);
    assert!((h_bar[(0, 0)] + 27.0 / 8.0).abs() < 1e-12);
}

#[test]
fn test_update_covariance_vjp_matches_forward_and_finite_differences() {
    use num_dual::Dual64;

    let state_factor = MatrixSxS::<f64, 3>::from_fn(|i, j| 0.05 * ((i + 2 * j + 1) as f64).sin());
    // A nonsymmetric seed checks the symmetric covariance-cotangent convention.
    let seed = MatrixSxS::<f64, 3>::from_fn(|i, j| ((i + 2 * j + 1) as f64).cos());
    for m in [1, 4, 16, 59] {
        let noise_factor =
            MatrixMxM::<f64>::from_fn(m, m, |i, j| 0.05 * ((i + 2 * j + 1) as f64).sin());
        let h = MatrixMxS::<f64, 3>::from_fn_generic(Dyn(m), Const::<3>, |i, j| {
            0.2 * ((i + j + 1) as f64).cos()
        });
        let gain = MatrixSxM::<f64, 3>::from_fn_generic(Const::<3>, Dyn(m), |i, j| {
            0.03 * ((2 * i + j + 1) as f64).sin()
        });
        let dual_h = h.map(Dual64::from_re);
        for scale in [1.0, 1e-8] {
            let p_pred =
                (state_factor * state_factor.transpose() + MatrixSxS::<f64, 3>::identity()) * scale;
            let r = (&noise_factor * noise_factor.transpose() + MatrixMxM::<f64>::identity(m, m))
                * scale;
            let (p_bar, gain_bar, r_bar, _h_bar) =
                update_covariance_f64_vjp(&p_pred, &gain, &h, &r, &seed);
            assert!((p_bar - p_bar.transpose()).norm() <= 1e-12 * (1.0 + p_bar.norm()));
            assert!((&r_bar - r_bar.transpose()).norm() <= 1e-12 * (1.0 + r_bar.norm()));

            for (direction, (vary_p, vary_gain, vary_r)) in [
                (true, false, false),
                (false, true, false),
                (false, false, true),
                (true, true, true),
            ]
            .into_iter()
            .enumerate()
            {
                let dp = MatrixSxS::<f64, 3>::from_fn(|i, j| {
                    if vary_p {
                        scale * 0.04 * ((i + j + direction + 1) as f64).cos()
                    } else {
                        0.0
                    }
                });
                let dg = MatrixSxM::<f64, 3>::from_fn_generic(Const::<3>, Dyn(m), |i, j| {
                    if vary_gain {
                        0.03 * ((i + 2 * j + direction + 1) as f64).sin()
                    } else {
                        0.0
                    }
                });
                let dr = MatrixMxM::<f64>::from_fn(m, m, |i, j| {
                    if vary_r {
                        scale * 0.04 * ((i + j + direction + 1) as f64).cos()
                    } else {
                        0.0
                    }
                });
                let dual_updated = update_covariance(
                    &p_pred.zip_map(&dp, Dual64::new),
                    &gain.zip_map(&dg, Dual64::new),
                    &dual_h,
                    &r.zip_map(&dr, Dual64::new),
                );
                let forward = dual_updated.map(|v| v.eps).dot(&seed);
                let reverse = p_bar.dot(&dp) + gain_bar.dot(&dg) + r_bar.dot(&dr);
                assert!(
                    (forward - reverse).abs() <= 2e-10 * (scale + forward.abs()),
                    "m={m} scale={scale} direction={direction} forward={forward} reverse={reverse}"
                );

                for step in [1e-4, 1e-5] {
                    let plus = update_covariance(
                        &(p_pred + step * dp),
                        &(&gain + step * &dg),
                        &h,
                        &(&r + step * &dr),
                    );
                    let minus = update_covariance(
                        &(p_pred - step * dp),
                        &(&gain - step * &dg),
                        &h,
                        &(&r - step * &dr),
                    );
                    let finite = (plus - minus).dot(&seed) / (2.0 * step);
                    assert!(
                        (finite - reverse).abs() <= 2e-7 * (scale + reverse.abs()),
                        "m={m} scale={scale} direction={direction} step={step} finite={finite} reverse={reverse}"
                    );
                }
            }
        }
    }
}

#[test]
fn test_step_epoch_returns_predicted_covariance_and_updates_filter() {
    let mut kf = KalmanFilter::<f64, 1>::new(
        VecS::<f64, 1>::from_vec(vec![1.0]),
        MatrixSxS::<f64, 1>::from_vec(vec![2.0]),
    );
    let transition = MatrixSxS::<f64, 1>::from_vec(vec![2.0]);
    let control = VecS::<f64, 1>::from_vec(vec![0.5]);
    let process_noise = MatrixSxS::<f64, 1>::from_vec(vec![1.0]);
    let epoch = EpochObservation::<f64, 1>::new(
        VecM::from_vec(vec![6.5]),
        MatrixMxS::from_vec(vec![1.0]),
        MatrixMxM::from_vec(1, 1, vec![7.0]),
        MatrixMxD::zeros(1, 0),
    )
    .unwrap();

    let (innovation, chol_s, gain, p_pred) = kf
        .step_epoch(&transition, &control, &process_noise, &epoch)
        .unwrap();

    // Prediction: 2^2 * 2 + 1 = 9. Conditioning on noise variance 7 gives 9 * 7 / 16.
    assert!((p_pred[(0, 0)] - 9.0).abs() < 1e-12);
    assert!((kf.moments.p[(0, 0)] - 63.0 / 16.0).abs() < 1e-12);
    assert!((innovation[0] - 4.0).abs() < 1e-12);
    assert!((chol_s.l()[(0, 0)] - 4.0).abs() < 1e-12);
    assert!((gain[(0, 0)] - 9.0 / 16.0).abs() < 1e-12);
    assert!((kf.moments.x[0] - 4.75).abs() < 1e-12);
}

#[test]
fn test_whitening_recording_preserves_outputs() {
    let initial_x = VecS::<f64, 2>::from_vec(vec![1.0, -2.0]);
    let initial_p = MatrixSxS::<f64, 2>::from_vec(vec![2.0, 0.3, 0.3, 1.0]);
    let transition = MatrixSxS::<f64, 2>::from_vec(vec![1.0, 0.0, 0.5, 1.0]);
    let control = VecS::<f64, 2>::from_vec(vec![0.25, -0.1]);
    let process_noise = MatrixSxS::<f64, 2>::from_vec(vec![0.2, 0.05, 0.05, 0.1]);

    for n_design in [0, 3] {
        let aux = MatrixSxD::<f64, 2>::from_vec_generic(
            Const::<2>,
            Dyn(n_design),
            (0..2 * n_design).map(|i| 0.1 * (i + 1) as f64).collect(),
        );
        let epoch = EpochObservation::<f64, 2>::new(
            VecM::from_vec(vec![1.2, -0.3]),
            MatrixMxS::from_vec(vec![1.0, 0.5, 0.0, 1.0]),
            MatrixMxM::from_vec(2, 2, vec![0.4, 0.1, 0.1, 0.3]),
            MatrixMxD::from_fn(2, n_design, |i, j| 0.2 * (i + j + 1) as f64),
        )
        .unwrap();
        let mut plain = KalmanFilter::new(initial_x, initial_p);
        let mut recorded = KalmanFilter::new(initial_x, initial_p);

        let (plain_aux, plain_z, plain_design, plain_logdet, plain_tape) = plain
            .step_epoch_whitening::<BlasSolver, false>(
                &aux,
                &epoch,
                &transition,
                &control,
                &process_noise,
            )
            .unwrap();
        let (recorded_aux, recorded_z, recorded_design, recorded_logdet, recorded_tape) = recorded
            .step_epoch_whitening::<BlasSolver, true>(
                &aux,
                &epoch,
                &transition,
                &control,
                &process_noise,
            )
            .unwrap();

        assert!(plain_tape.is_none());
        assert!(recorded_tape.is_some());
        assert!((plain_aux - recorded_aux).norm() < 1e-12);
        assert!((plain_z - recorded_z).norm() < 1e-12);
        assert!((plain_design - recorded_design).norm() < 1e-12);
        assert!((plain_logdet - recorded_logdet).abs() < 1e-12);
        assert!((plain.moments.x - recorded.moments.x).norm() < 1e-12);
        assert!((plain.moments.p - recorded.moments.p).norm() < 1e-12);
    }
}

#[test]
fn test_whitening_tape_saves_forward_intermediates() {
    let mut kf = KalmanFilter::<f64, 1>::new(
        VecS::<f64, 1>::from_vec(vec![1.0]),
        MatrixSxS::<f64, 1>::from_vec(vec![2.0]),
    );
    let aux = MatrixSxD::<f64, 1>::from_vec_generic(Const::<1>, Dyn(2), vec![1.0, -2.0]);
    let transition = MatrixSxS::<f64, 1>::from_vec(vec![2.0]);
    let control = VecS::<f64, 1>::from_vec(vec![0.5]);
    let process_noise = MatrixSxS::<f64, 1>::from_vec(vec![1.0]);
    let epoch = EpochObservation::<f64, 1>::new(
        VecM::from_vec(vec![6.5]),
        MatrixMxS::from_vec(vec![1.0]),
        MatrixMxM::from_vec(1, 1, vec![7.0]),
        MatrixMxD::from_vec(1, 2, vec![6.0, 4.0]),
    )
    .unwrap();

    let (_, _, _, _, tape) = kf
        .step_epoch_whitening::<BlasSolver, true>(
            &aux,
            &epoch,
            &transition,
            &control,
            &process_noise,
        )
        .unwrap();
    let tape = tape.expect("recording must return a tape");

    assert!((tape.moments_before.x[0] - 1.0).abs() < 1e-12);
    assert!((tape.moments_before.p[(0, 0)] - 2.0).abs() < 1e-12);
    assert!((tape.x_pred[0] - 2.5).abs() < 1e-12);
    assert!((tape.p_pred[(0, 0)] - 9.0).abs() < 1e-12);
    assert!((tape.innovation[0] - 4.0).abs() < 1e-12);
    let expected_aux_innov = MatrixMxD::from_vec(1, 2, vec![4.0, 8.0]);
    assert!((tape.aux_innov - expected_aux_innov).norm() < 1e-12);
    assert!((tape.l_chol[(0, 0)] - 4.0).abs() < 1e-12);
    assert!((tape.k_gain[(0, 0)] - 9.0 / 16.0).abs() < 1e-12);
    // Nonzero input and a nonidentity transition distinguish before from predicted states.
    assert!(
        (&tape.aux_before - &aux).norm() < 1e-12,
        "saved auxiliary input {:?} differs from original {:?}",
        tape.aux_before,
        aux
    );
}

#[test]
fn test_predict() {
    let mut kf = KalmanFilter::<f64, 2>::new(
        VecS::<f64, 2>::from_vec(vec![1.0, -2.0]),
        MatrixSxS::<f64, 2>::from_vec(vec![2.0, 0.3, 0.3, 1.0]),
    );
    let f_transit = MatrixSxS::<f64, 2>::from_vec(vec![1.0, 0.0, 0.5, 1.0]);
    let b_drive = VecS::<f64, 2>::from_vec(vec![0.25, -0.1]);
    let q_process = MatrixSxS::<f64, 2>::from_vec(vec![0.2, 0.05, 0.05, 0.1]);
    kf.moments.x = predict_state(&kf.moments.x, &f_transit, &b_drive);
    kf.moments.p = predict_covariance(&kf.moments.p, &f_transit, &q_process);

    let _expected_x = VecS::<f64, 2>::from_vec(vec![0.25, -2.1]);
    let _expected_p = MatrixSxS::<f64, 2>::from_vec(vec![2.75, 0.85, 0.85, 1.10]);
    assert!(
        (kf.moments.x - _expected_x).abs().max() < 1e-12,
        "predicted state {:?} does not match expected state {:?}",
        kf.moments.x,
        _expected_x
    );
    assert!(
        (kf.moments.p - _expected_p).abs().max() < 1e-12,
        "predicted covariance {:?} does not match expected covariance {:?}",
        kf.moments.p,
        _expected_p
    );
}

#[test]
fn test_whitening() {
    const N_STATE: usize = 1;
    let mut kf = KalmanFilter::<f64, N_STATE>::new(
        VecS::<f64, N_STATE>::from_vec(vec![1.0]),
        MatrixSxS::<f64, N_STATE>::from_vec(vec![2.0]),
    );
    let f_transit = MatrixSxS::<f64, N_STATE>::from_vec(vec![2.0]);
    let b_drive = VecS::<f64, N_STATE>::from_vec(vec![0.5]);
    let q_process = MatrixSxS::<f64, N_STATE>::from_vec(vec![1.0]);
    let y_obs = VecM::<f64>::from_vec(vec![6.5]);
    let h_measure = MatrixMxS::<f64, N_STATE>::from_vec(vec![1.0]);
    let r_measure = MatrixMxM::<f64>::from_vec(1, 1, vec![7.0]);
    let design = MatrixMxD::<f64>::from_vec(1, 2, vec![6.0, 4.0]);
    let aux_states =
        MatrixSxD::<f64, N_STATE>::from_vec_generic(Const::<N_STATE>, Dyn(2), vec![1.0, -2.0]);
    let epoch_obs = EpochObservation::<f64, N_STATE>::new(
        y_obs.clone(),
        h_measure.clone(),
        r_measure.clone(),
        design.clone(),
    )
    .unwrap();
    let (aux_states, whitened_innovation, whitened_design, logdet_s, _) = kf
        .step_epoch_whitening::<NalgebraSolver, false>(
            &aux_states,
            &epoch_obs,
            &f_transit,
            &b_drive,
            &q_process,
        )
        .unwrap();

    let _expected_aux_states =
        MatrixSxD::<f64, N_STATE>::from_vec_generic(Const::<N_STATE>, Dyn(2), vec![4.25, 0.5]);
    assert!(
        (&aux_states - &_expected_aux_states).abs().max() < 1e-12,
        "whitened auxiliary states {:?} do not match expected {:?}",
        aux_states,
        _expected_aux_states
    );
    let _expected_whitened_innovation = VecM::<f64>::from_vec(vec![1.0]);
    assert!(
        (&whitened_innovation - &_expected_whitened_innovation)
            .abs()
            .max()
            < 1e-12,
        "whitened innovation {:?} does not match expected {:?}",
        whitened_innovation,
        _expected_whitened_innovation
    );
    let _expected_whitened_design = MatrixMxD::<f64>::from_vec(1, 2, vec![1.0, 2.0]);
    assert!(
        (&whitened_design - &_expected_whitened_design).abs().max() < 1e-12,
        "whitened design {:?} does not match expected {:?}",
        whitened_design,
        _expected_whitened_design
    );
    let _expected_logdet_s = 16.0_f64.ln();
    assert!(
        (logdet_s - _expected_logdet_s).abs() < 1e-12,
        "log determinant of S {:?} does not match expected {:?}",
        logdet_s,
        _expected_logdet_s
    );
    let _expected_updated_state = VecS::<f64, N_STATE>::from_vec(vec![4.75]);
    let _expected_updated_covariance = MatrixSxS::<f64, N_STATE>::from_vec(vec![3.9375]);
    assert!(
        (kf.moments.x - _expected_updated_state).abs().max() < 1e-12,
        "updated state {:?} does not match expected {:?}",
        kf.moments.x,
        _expected_updated_state
    );
    assert!(
        (kf.moments.p - _expected_updated_covariance).abs().max() < 1e-12,
        "updated covariance {:?} does not match expected {:?}",
        kf.moments.p,
        _expected_updated_covariance
    );
}

#[test]
fn test_run_whitening() {
    const N_STATE: usize = 1;
    let kf = KalmanFilter::<f64, N_STATE>::new(
        VecS::<f64, N_STATE>::from_vec(vec![2.5]),
        MatrixSxS::<f64, N_STATE>::from_vec(vec![9.0]),
    );
    let y = VecM::<f64>::from_vec(vec![6.5]);
    let h = MatrixMxS::<f64, N_STATE>::from_vec(vec![1.0]);
    let r = MatrixMxM::<f64>::from_vec(1, 1, vec![7.0]);
    let design = MatrixMxD::<f64>::from_vec(1, 2, vec![6.0, 4.0]);

    let epoch_obs = EpochObservation::<f64, N_STATE>::new(y, h, r, design).unwrap();
    let (z, design, logdet_sum, _) = kf
        .run_whitening::<NalgebraSolver, false>(&[epoch_obs], &[])
        .unwrap();
    let _expected_z = VecM::<f64>::from_vec(vec![1.0]);
    let _expected_design = MatrixMxD::<f64>::from_vec(1, 2, vec![1.5, 1.0]);
    let _expected_logdet_sum = 16.0_f64.ln();
    assert!(
        (&z - &_expected_z).abs().max() < 1e-12,
        "whitened innovation vector {z:?} does not match expected {_expected_z:?}",
    );
    assert!(
        (&design - &_expected_design).abs().max() < 1e-12,
        "whitened design matrix {design:?} does not match expected {_expected_design:?}",
    );
    assert!(
        (logdet_sum - _expected_logdet_sum).abs() < 1e-12,
        "log determinant sum {logdet_sum:?} does not match expected {_expected_logdet_sum:?}"
    );
}

#[test]
fn test_run_whitening_matches_dense() {
    use crate::reference::materialize_state_space_observation_moments;
    use nalgebra::{dmatrix, dvector};

    const STATE_DIM: usize = 2;
    let kf = KalmanFilter::<f64, STATE_DIM>::new(
        VecS::<f64, STATE_DIM>::from_vec(vec![1.0, -2.0]),
        MatrixSxS::<f64, STATE_DIM>::from_vec(vec![2.0, 0.3, 0.3, 1.0]),
    );
    let transitions = StateTransition::<f64, STATE_DIM>::new(
        MatrixSxS::<f64, STATE_DIM>::from_vec(vec![1.0, 0.0, 0.5, 1.0]),
        MatrixSxS::<f64, STATE_DIM>::from_vec(vec![0.2, 0.05, 0.05, 0.1]),
        VecS::<f64, STATE_DIM>::from_vec(vec![0.25, -0.1]),
    );

    let epoch_obs1 = EpochObservation::<f64, STATE_DIM>::new(
        VecM::<f64>::from_vec(vec![1.2]),
        MatrixMxS::<f64, STATE_DIM>::from_vec(vec![1.0, 0.0]),
        MatrixMxM::<f64>::from_vec(1, 1, vec![0.5]),
        MatrixMxD::<f64>::from_vec(1, STATE_DIM, vec![1.0, 0.2]),
    )
    .unwrap();
    let epoch_obs2 = EpochObservation::<f64, STATE_DIM>::new(
        VecM::<f64>::from_vec(vec![-0.3, 0.8]),
        MatrixMxS::<f64, STATE_DIM>::from_vec(vec![1.0, 0.5, 0.0, 1.0]),
        MatrixMxM::<f64>::from_vec(2, 2, vec![0.4, 0.1, 0.1, 0.3]),
        MatrixMxD::<f64>::from_vec(2, STATE_DIM, vec![1.0, 1.0, -0.4, 0.7]),
    )
    .unwrap();

    // Check that the whitened innovation and design match the expected values from a dense Kalman filter implementation.
    let epochs = [epoch_obs1, epoch_obs2];
    let state_transitions = [transitions];
    let (mean_ref, cov_ref) = materialize_state_space_observation_moments(
        &kf.moments.x,
        &kf.moments.p,
        &state_transitions,
        &epochs,
    )
    .unwrap();

    let expected_mean = dvector![1.0, 0.25, -1.975];
    let expected_cov = dmatrix![
        2.5,   2.15,  1.375;
        2.15,  3.15,  2.325;
        1.375, 2.325, 2.9375
    ];
    assert!((&mean_ref - &expected_mean).abs().max() < 1e-12);
    assert!((&cov_ref - &expected_cov).abs().max() < 1e-12);

    // Run the whitening and compare to the dense solution.
    let (z_whitened, design_whitened, logdet_sum, _) = kf
        .run_whitening::<BlasSolver, false>(&epochs, &state_transitions)
        .unwrap();

    let chol_c = cov_ref.cholesky().unwrap();
    let y = nalgebra::DVector::<f64>::from_vec(vec![1.2, -0.3, 0.8]);
    let z_dense = chol_c.l().solve_lower_triangular(&(y - mean_ref)).unwrap();
    let design_dense = chol_c
        .l()
        .solve_lower_triangular(&nalgebra::DMatrix::<f64>::from_vec(
            3,
            2,
            vec![1.0, 1.0, 1.0, 0.2, -0.4, 0.7],
        ))
        .unwrap();

    assert!(
        (&z_whitened - &z_dense).abs().max() < 1e-12,
        "whitened innovation vector {z_whitened:?} does not match expected {z_dense:?}",
    );
    assert!(
        (&design_whitened - &design_dense).abs().max() < 1e-12,
        "whitened design matrix {design_whitened:?} does not match expected {design_dense:?}",
    );
    assert!((logdet_sum - chol_c.ln_determinant()).abs() < 1e-12);
}

#[test]
fn test_run_whitening_recording_preserves_outputs_and_row_alignment() {
    let initial_x = VecS::<f64, 2>::from_vec(vec![0.7, -0.2]);
    let initial_p = MatrixSxS::<f64, 2>::from_row_slice(&[1.0, 0.2, 0.2, 0.6]);
    let transitions = [
        StateTransition::new(
            MatrixSxS::from_row_slice(&[1.0, 0.4, 0.0, 0.9]),
            MatrixSxS::from_row_slice(&[0.2, 0.03, 0.03, 0.1]),
            VecS::from_vec(vec![0.25, -0.1]),
        ),
        StateTransition::new(
            MatrixSxS::from_row_slice(&[0.8, -0.2, 0.1, 1.1]),
            MatrixSxS::from_row_slice(&[0.1, -0.02, -0.02, 0.15]),
            VecS::from_vec(vec![-0.15, 0.2]),
        ),
    ];
    for columns in [0, 3] {
        let epochs: Vec<_> = [1, 3, 2]
            .into_iter()
            .enumerate()
            .map(|(epoch_index, m)| {
                EpochObservation::<f64, 2>::new(
                    VecM::from_fn(m, |i, _| ((i + epoch_index + 1) as f64).sin()),
                    MatrixMxS::from_fn_generic(Dyn(m), Const::<2>, |i, j| {
                        0.3 * ((i + 2 * j + epoch_index + 1) as f64).cos()
                    }),
                    MatrixMxM::from_fn(
                        m,
                        m,
                        |i, j| {
                            if i == j { 0.5 + 0.1 * i as f64 } else { 0.03 }
                        },
                    ),
                    MatrixMxD::from_fn(m, columns, |i, j| {
                        ((2 * i + j + epoch_index + 1) as f64).sin()
                    }),
                )
                .unwrap()
            })
            .collect();
        for epoch_count in [1, 3] {
            let epochs = &epochs[..epoch_count];
            let transitions = &transitions[..epoch_count - 1];
            let (plain_z, plain_design, plain_logdet, plain_tapes) =
                KalmanFilter::new(initial_x, initial_p)
                    .run_whitening::<BlasSolver, false>(epochs, transitions)
                    .unwrap();
            let (recorded_z, recorded_design, recorded_logdet, tapes) =
                KalmanFilter::new(initial_x, initial_p)
                    .run_whitening::<BlasSolver, true>(epochs, transitions)
                    .unwrap();

            assert!(plain_tapes.is_none());
            let tapes = tapes.expect("recording must return a tape collection");
            assert_eq!(tapes.len(), epoch_count);
            assert!((&plain_z - &recorded_z).norm() < 1e-12);
            assert!((&plain_design - &recorded_design).norm() < 1e-12);
            assert!((plain_logdet - recorded_logdet).abs() < 1e-12);
            assert_eq!(tapes[0].moments_before.x, initial_x);
            assert_eq!(tapes[0].moments_before.p, initial_p);
            assert_eq!(tapes[0].aux_before, MatrixSxD::<f64, 2>::zeros(columns));

            let mut row_start = 0;
            for (saved, epoch) in tapes.iter().zip(epochs) {
                let m = epoch.y.len();
                assert_eq!(saved.innovation.len(), m);
                assert_eq!(saved.l_chol.shape(), (m, m));
                assert_eq!(saved.k_gain.shape(), (2, m));
                assert_eq!(saved.aux_innov.shape(), (m, columns));
                // Each saved factor must undo whitening on its own concatenated row block.
                let innovation = &saved.l_chol * recorded_z.rows(row_start, m);
                let aux_innov = &saved.l_chol * recorded_design.rows(row_start, m);
                assert!((innovation - &saved.innovation).norm() < 1e-12);
                assert!((aux_innov - &saved.aux_innov).norm() < 1e-12);
                row_start += m;
            }
            assert_eq!(row_start, recorded_z.len());
        }
    }
}

#[test]
fn test_run_whitening_tapes_include_initial_epoch_and_follow_transitions() {
    let filter = KalmanFilter::new(
        VecS::<f64, 1>::from_vec(vec![1.0]),
        MatrixSxS::<f64, 1>::from_vec(vec![2.0]),
    );
    let epochs = [
        EpochObservation::new(
            VecM::from_vec(vec![3.0]),
            MatrixMxS::<f64, 1>::from_vec(vec![1.0]),
            MatrixMxM::from_vec(1, 1, vec![2.0]),
            MatrixMxD::from_row_slice(1, 2, &[2.0, -1.0]),
        )
        .unwrap(),
        EpochObservation::new(
            VecM::from_vec(vec![5.5, -3.5]),
            MatrixMxS::<f64, 1>::from_vec(vec![1.0, -1.0]),
            MatrixMxM::from_row_slice(2, 2, &[3.0, 0.2, 0.2, 2.0]),
            MatrixMxD::from_row_slice(2, 2, &[3.0, 5.0, -2.0, 4.0]),
        )
        .unwrap(),
    ];
    let transitions = [StateTransition::new(
        MatrixSxS::<f64, 1>::from_vec(vec![2.0]),
        MatrixSxS::<f64, 1>::from_vec(vec![1.0]),
        VecS::<f64, 1>::from_vec(vec![0.5]),
    )];
    let (_, _, _, tapes) = filter
        .run_whitening::<BlasSolver, true>(&epochs, &transitions)
        .unwrap();
    let tapes = tapes.unwrap();
    assert_eq!(tapes.len(), 2);
    let first = &tapes[0];
    let second = &tapes[1];

    // Epoch zero applies identity: P-=2, v=2, S=4, K=1/2.
    assert!((first.p_pred[(0, 0)] - 2.0).abs() < 1e-12);
    assert!((first.innovation[0] - 2.0).abs() < 1e-12);
    assert!((first.l_chol[(0, 0)] - 2.0).abs() < 1e-12);
    assert!((first.k_gain[(0, 0)] - 0.5).abs() < 1e-12);
    // Its posterior is x+=2, P+=1, U+=[1,-1/2], before applying the supplied transition.
    assert!((second.moments_before.x[0] - 2.0).abs() < 1e-12);
    assert!((second.moments_before.p[(0, 0)] - 1.0).abs() < 1e-12);
    assert!(
        (&second.aux_before - MatrixSxD::<f64, 1>::from_row_slice(&[1.0, -0.5])).norm() < 1e-12
    );
    // The real transition gives x-=4.5, P-=5 and U-=[2,-1].
    assert!((second.p_pred[(0, 0)] - 5.0).abs() < 1e-12);
    assert!((&second.innovation - VecM::from_vec(vec![1.0, 1.0])).norm() < 1e-12);
    assert!(
        (&second.aux_innov - MatrixMxD::from_row_slice(2, 2, &[1.0, 6.0, 0.0, 3.0])).norm() < 1e-12
    );
}
