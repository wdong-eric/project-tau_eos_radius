use super::*;
use crate::linalg::{BlasSolver, NalgebraSolver};
use nalgebra::Const;
use num_dual::Dual64;

fn unit_noise_measurement_objective<T: RealField, const STATE_DIM: usize>(
    mut filter: KalmanFilter<T, STATE_DIM>,
    observation: &T,
    response: &VecS<T, STATE_DIM>,
    mean_seed: &VecS<f64, STATE_DIM>,
    covariance_seed: &MatrixSxS<f64, STATE_DIM>,
    innovation_seed: f64,
    variance_seed: f64,
    gain_seed: &VecS<f64, STATE_DIM>,
) -> T {
    let (innovation, variance, gain) =
        filter.step_unit_noise_measurement(observation, &response.transpose());
    let constant = |value| T::from_f64(value).unwrap();
    filter.moments.x.dot(&mean_seed.map(constant))
        + filter.moments.p.dot(&covariance_seed.map(constant))
        + innovation * constant(innovation_seed)
        + variance * constant(variance_seed)
        + gain.dot(&gain_seed.map(constant))
}

#[test]
fn unit_noise_measurement_vjp_matches_dual_number_directions() {
    fn check<const STATE_DIM: usize>() {
        let covariance_factor =
            MatrixSxS::<f64, STATE_DIM>::from_fn(|i, j| 0.2 * ((i + 2 * j + 1) as f64).sin());
        for scale in [1.0_f64, 1e-8] {
            let root_scale = scale.sqrt();
            let mean =
                VecS::<f64, STATE_DIM>::from_fn(|i, _| root_scale * 0.3 * ((i + 1) as f64).sin());
            let covariance =
                (covariance_factor * covariance_factor.transpose() + MatrixSxS::identity()) * scale;
            // Rescale the state coordinates while retaining unit measurement noise.
            let response =
                VecS::<f64, STATE_DIM>::from_fn(|i, _| 0.4 * ((i + 1) as f64).cos() / root_scale);
            let observation = 0.7;
            let before = StateMoments {
                x: mean,
                p: covariance,
            };
            let mut filter = KalmanFilter::new(mean, covariance);
            let (innovation, variance, gain) =
                filter.step_unit_noise_measurement(&observation, &response.transpose());

            for (seed_index, weights) in [
                [1.0, 0.0, 0.0, 0.0, 0.0], // updated mean
                [0.0, 1.0, 0.0, 0.0, 0.0], // updated covariance
                [0.0, 0.0, 1.0, 0.0, 0.0], // innovation
                [0.0, 0.0, 0.0, 1.0, 0.0], // innovation variance
                [0.0, 0.0, 0.0, 0.0, 1.0], // gain
                [0.7, -0.3, 0.6, -0.4, 0.2],
            ]
            .into_iter()
            .enumerate()
            {
                let mean_seed = VecS::<f64, STATE_DIM>::from_fn(|i, _| {
                    weights[0] * ((i + 1) as f64).cos() / root_scale
                });
                // The skew part must not contribute on the covariance domain.
                let covariance_seed = MatrixSxS::<f64, STATE_DIM>::from_fn(|i, j| {
                    weights[1] * ((i + 2 * j + 1) as f64).sin() / scale
                });
                let gain_seed = VecS::<f64, STATE_DIM>::from_fn(|i, _| {
                    weights[4] * ((2 * i + 1) as f64).sin() / root_scale
                });
                let (mean_bar, covariance_bar, observation_bar, response_bar) =
                    step_unit_noise_measurement_f64_vjp(
                        &before,
                        &response,
                        innovation,
                        variance,
                        &gain,
                        &mean_seed,
                        &covariance_seed,
                        weights[2],
                        weights[3],
                        &gain_seed,
                    );

                for direction in 0..5 {
                    let active = |field| field == direction || direction == 4;
                    let mean_direction = VecS::<f64, STATE_DIM>::from_fn(|i, _| {
                        if active(0) {
                            root_scale * 0.1 * ((i + 1) as f64).sin()
                        } else {
                            0.0
                        }
                    });
                    let covariance_direction = MatrixSxS::<f64, STATE_DIM>::from_fn(|i, j| {
                        if active(1) {
                            scale * 0.1 * ((i + j + 1) as f64).cos()
                        } else {
                            0.0
                        }
                    });
                    let observation_direction = if active(2) { 0.2 } else { 0.0 };
                    let response_direction = VecS::<f64, STATE_DIM>::from_fn(|i, _| {
                        if active(3) {
                            0.1 * ((2 * i + 1) as f64).cos() / root_scale
                        } else {
                            0.0
                        }
                    });
                    let dual_derivative = unit_noise_measurement_objective(
                        KalmanFilter::new(
                            mean.zip_map(&mean_direction, Dual64::new),
                            covariance.zip_map(&covariance_direction, Dual64::new),
                        ),
                        &Dual64::new(observation, observation_direction),
                        &response.zip_map(&response_direction, Dual64::new),
                        &mean_seed,
                        &covariance_seed,
                        weights[2],
                        weights[3],
                        &gain_seed,
                    )
                    .eps;
                    let reverse_derivative = mean_bar.dot(&mean_direction)
                        + covariance_bar.dot(&covariance_direction)
                        + observation_bar * observation_direction
                        + response_bar.dot(&response_direction);
                    assert!(
                        (dual_derivative - reverse_derivative).abs()
                            <= 2e-10 * (1.0 + dual_derivative.abs()),
                        "states={STATE_DIM} scale={scale} seed={seed_index} direction={direction} dual={dual_derivative} reverse={reverse_derivative}"
                    );
                }
            }
        }
    }
    check::<2>();
    check::<3>();
}

#[test]
fn unit_noise_measurement_vjp_matches_symmetric_covariance_gradient() {
    let before = StateMoments {
        x: VecS::<f64, 2>::new(1.0, -1.0),
        p: MatrixSxS::<f64, 2>::new(2.0, 1.0, 1.0, 2.0),
    };
    let response = VecS::<f64, 2>::new(0.4, -0.7);
    let gain_seed = VecS::<f64, 2>::new(0.2, -0.7);
    let mean_seed = VecS::<f64, 2>::zeros();
    let covariance_seed = MatrixSxS::<f64, 2>::zeros();
    let mut filter = KalmanFilter::new(before.x, before.p);
    let (innovation, variance, gain) =
        filter.step_unit_noise_measurement(&4.0, &response.transpose());
    let (_, covariance_bar, _, _) = step_unit_noise_measurement_f64_vjp(
        &before,
        &response,
        innovation,
        variance,
        &gain,
        &mean_seed,
        &covariance_seed,
        0.0,
        0.0,
        &gain_seed,
    );
    let expected = MatrixSxS::<f64, 2>::from_fn(|i, j| {
        // Symmetric basis: half of each paired entry, or one whole diagonal entry.
        let mut direction = MatrixSxS::<f64, 2>::zeros();
        direction[(i, j)] += 0.5;
        direction[(j, i)] += 0.5;
        unit_noise_measurement_objective(
            KalmanFilter::new(
                before.x.map(Dual64::from_re),
                before.p.zip_map(&direction, Dual64::new),
            ),
            &Dual64::from_re(4.0),
            &response.map(Dual64::from_re),
            &mean_seed,
            &covariance_seed,
            0.0,
            0.0,
            &gain_seed,
        )
        .eps
    });
    assert!(
        (covariance_bar - expected).norm() < 1e-12,
        "covariance cotangent must use the symmetric-domain gradient: actual={covariance_bar:?} dual={expected:?}"
    );
}

fn row_whitening_objective<T: RealField, const STATE_DIM: usize>(
    mut filter: KalmanFilter<T, STATE_DIM>,
    mut aux: MatrixSxD<T, STATE_DIM>,
    y: &T,
    h: &RowVecS<T, STATE_DIM>,
    design: &RowVecD<T>,
    updated_seed: &StateCotangent<STATE_DIM>,
    z_seed: f64,
    design_seed: &RowVecD<f64>,
    logdet_seed: f64,
) -> T {
    let (z, whitened_design, logdet, _) =
        filter.step_row_whitening::<false>(&mut aux, y, h, design);
    let constant = |value| T::from_f64(value).unwrap();
    filter.moments.x.dot(&updated_seed.x_bar.map(constant))
        + filter.moments.p.dot(&updated_seed.p_bar.map(constant))
        + aux.dot(&updated_seed.aux_bar.map(constant))
        + z * constant(z_seed)
        + whitened_design.dot(&design_seed.map(constant))
        + logdet * constant(logdet_seed)
}

fn check_row_whitening_vjp<const STATE_DIM: usize>(weights: [f64; 6]) {
    let factor = MatrixSxS::<f64, STATE_DIM>::from_fn(|i, j| 0.2 * ((i + 2 * j + 1) as f64).sin());
    for columns in [0, 3] {
        for scale in [1.0_f64, 1e-8] {
            // Rescale state coordinates without changing the unit measurement noise.
            let root_scale = scale.sqrt();
            let x =
                VecS::<f64, STATE_DIM>::from_fn(|i, _| root_scale * 0.3 * ((i + 1) as f64).sin());
            let p = (factor * factor.transpose() + MatrixSxS::identity()) * scale;
            let aux = MatrixSxD::<f64, STATE_DIM>::from_fn_generic(
                Const::<STATE_DIM>,
                Dyn(columns),
                |i, j| root_scale * 0.2 * ((i + 2 * j + 1) as f64).cos(),
            );
            let y = 0.7;
            let h = RowVecS::<f64, STATE_DIM>::from_fn(|_, j| {
                0.4 * ((j + 1) as f64).cos() / root_scale
            });
            let design = RowVecD::from_fn(columns, |_, j| 0.3 * (j + 1) as f64);
            let updated_seed = StateCotangent {
                x_bar: VecS::<f64, STATE_DIM>::from_fn(|i, _| {
                    weights[0] * ((i + 1) as f64).cos() / root_scale
                }),
                // Include a skew component to exercise the symmetric covariance contract.
                p_bar: MatrixSxS::<f64, STATE_DIM>::from_fn(|i, j| {
                    weights[1] * ((i + 2 * j + 1) as f64).sin() / scale
                }),
                aux_bar: MatrixSxD::<f64, STATE_DIM>::from_fn_generic(
                    Const::<STATE_DIM>,
                    Dyn(columns),
                    |i, j| weights[2] * ((2 * i + j + 1) as f64).sin() / root_scale,
                ),
            };
            let design_seed = RowVecD::from_fn(columns, |_, j| weights[4] * ((j + 1) as f64).cos());
            let mut filter = KalmanFilter::new(x, p);
            let mut forward_aux = aux.clone();
            let (_, _, _, tape) =
                filter.step_row_whitening::<true>(&mut forward_aux, &y, &h, &design);
            let (state_bar, y_bar, h_bar, design_bar) = step_row_whitening_f64_vjp(
                tape.unwrap(),
                &h,
                StateCotangent {
                    x_bar: updated_seed.x_bar,
                    p_bar: updated_seed.p_bar,
                    aux_bar: updated_seed.aux_bar.clone(),
                },
                weights[3],
                &design_seed,
                weights[5],
            );
            assert_eq!(state_bar.aux_bar.shape(), (STATE_DIM, columns));
            assert_eq!(design_bar.shape(), (1, columns));
            assert!(
                (state_bar.p_bar - state_bar.p_bar.transpose()).norm()
                    <= 1e-12 * (1.0 + state_bar.p_bar.norm())
            );

            for direction in 0..7 {
                let active = |field| field == direction || direction == 6;
                let dx = VecS::<f64, STATE_DIM>::from_fn(|i, _| {
                    if active(0) {
                        root_scale * 0.1 * ((i + 1) as f64).sin()
                    } else {
                        0.0
                    }
                });
                let dp = MatrixSxS::<f64, STATE_DIM>::from_fn(|i, j| {
                    if active(1) {
                        scale * 0.1 * ((i + j + 1) as f64).cos()
                    } else {
                        0.0
                    }
                });
                let daux = MatrixSxD::<f64, STATE_DIM>::from_fn_generic(
                    Const::<STATE_DIM>,
                    Dyn(columns),
                    |i, j| {
                        if active(2) {
                            root_scale * 0.1 * ((i + j + 1) as f64).sin()
                        } else {
                            0.0
                        }
                    },
                );
                let dy = if active(3) { -0.2 } else { 0.0 };
                let dh = RowVecS::<f64, STATE_DIM>::from_fn(|_, j| {
                    if active(4) {
                        0.1 * ((2 * j + 1) as f64).cos() / root_scale
                    } else {
                        0.0
                    }
                });
                let ddesign =
                    RowVecD::from_fn(
                        columns,
                        |_, j| {
                            if active(5) { 0.1 * (j + 1) as f64 } else { 0.0 }
                        },
                    );
                let dual = row_whitening_objective(
                    KalmanFilter::new(x.zip_map(&dx, Dual64::new), p.zip_map(&dp, Dual64::new)),
                    aux.zip_map(&daux, Dual64::new),
                    &Dual64::new(y, dy),
                    &h.zip_map(&dh, Dual64::new),
                    &design.zip_map(&ddesign, Dual64::new),
                    &updated_seed,
                    weights[3],
                    &design_seed,
                    weights[5],
                )
                .eps;
                let reverse = state_bar.x_bar.dot(&dx)
                    + state_bar.p_bar.dot(&dp)
                    + state_bar.aux_bar.dot(&daux)
                    + y_bar * dy
                    + h_bar.dot(&dh)
                    + design_bar.dot(&ddesign);
                assert!(
                    (dual - reverse).abs() <= 2e-10 * (1.0 + dual.abs()),
                    "states={STATE_DIM} columns={columns} scale={scale} weights={weights:?} direction={direction} dual={dual} reverse={reverse}"
                );
            }
        }
    }
}

#[test]
fn row_whitening_vjp_matches_dual_number_directions() {
    for weights in [
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0], // updated mean
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0], // updated covariance
        [0.0, 0.0, 1.0, 0.0, 0.0, 0.0], // updated auxiliary state
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0], // whitened innovation
        [0.0, 0.0, 0.0, 0.0, 1.0, 0.0], // whitened design
        [0.7, -0.3, 0.6, -0.4, 0.2, 0.0],
    ] {
        check_row_whitening_vjp::<2>(weights);
        check_row_whitening_vjp::<3>(weights);
    }
}

#[test]
fn row_whitening_vjp_logdet_matches_dual_number_directions() {
    for weights in [
        [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        [0.7, -0.3, 0.6, -0.4, 0.2, -0.5],
    ] {
        check_row_whitening_vjp::<2>(weights);
        check_row_whitening_vjp::<3>(weights);
    }
}

// Share numerical fixtures while keeping the two production tapes distinct.
fn epoch_pullback<const STATE_DIM: usize, const BLOCKWISE: bool>(
    mut filter: KalmanFilter<f64, STATE_DIM>,
    aux: &MatrixSxD<f64, STATE_DIM>,
    epoch: &EpochObservation<f64, STATE_DIM>,
    transition: &StateTransition<f64, STATE_DIM>,
    updated_seed: StateCotangent<STATE_DIM>,
    z_seed: VecM<f64>,
    w_seed: MatrixMxD<f64>,
    logdet_seed: f64,
) -> EpochCotangent<STATE_DIM> {
    if BLOCKWISE {
        let (_, z, w, _, tape) = filter
            .step_epoch_whitening_blockwise::<BlasSolver, true>(
                aux,
                epoch,
                &transition.f,
                &transition.b,
                &transition.q,
            )
            .unwrap();
        // Blockwise VJP consumes strided views of saved sequence outputs.
        let m = z.len();
        let mut combined_z = VecM::repeat(m + 5, -321.0);
        let mut combined_w = MatrixMxD::repeat(m + 5, w.ncols(), 987.0);
        combined_z.rows_mut(2, m).copy_from(&z);
        combined_w.rows_mut(2, m).copy_from(&w);
        step_epoch_whitening_blockwise_f64_vjp(
            tape.unwrap(),
            epoch,
            &transition.f,
            updated_seed,
            combined_z.rows(2, m),
            combined_w.rows(2, m),
            z_seed,
            w_seed,
            logdet_seed,
        )
    } else {
        let (_, _, _, _, tape) = filter
            .step_epoch_whitening_rowwise::<BlasSolver, true>(
                aux,
                epoch,
                &transition.f,
                &transition.b,
                &transition.q,
            )
            .unwrap();
        step_epoch_whitening_rowwise_f64_vjp(
            tape.unwrap(),
            &transition.f,
            updated_seed,
            z_seed,
            w_seed,
            logdet_seed,
        )
    }
}

fn sequence_pullback<const STATE_DIM: usize, const BLOCKWISE: bool>(
    filter: KalmanFilter<f64, STATE_DIM>,
    epochs: &[EpochObservation<f64, STATE_DIM>],
    transitions: &[StateTransition<f64, STATE_DIM>],
    z_seed: VecM<f64>,
    w_seed: MatrixMxD<f64>,
    logdet_seed: f64,
    accumulate: impl FnMut(usize, &EpochCotangent<STATE_DIM>),
) -> StateCotangent<STATE_DIM> {
    if BLOCKWISE {
        let (z, w, _, tapes) = filter
            .run_whitening_blockwise::<BlasSolver, true>(epochs, transitions)
            .unwrap();
        run_whitening_blockwise_f64_vjp(
            tapes.unwrap(),
            epochs,
            transitions,
            z.as_view(),
            w.as_view(),
            z_seed,
            w_seed,
            logdet_seed,
            accumulate,
        )
    } else {
        let (_, _, _, tapes) = filter
            .run_whitening_rowwise::<BlasSolver, true>(epochs, transitions)
            .unwrap();
        run_whitening_rowwise_f64_vjp(
            tapes.unwrap(),
            transitions,
            z_seed,
            w_seed,
            logdet_seed,
            accumulate,
        )
    }
}

// Freeze the output cotangents and differentiate the existing generic forward epoch.
fn epoch_objective<T: RealField, const STATE_DIM: usize, const BLOCKWISE: bool>(
    mut filter: KalmanFilter<T, STATE_DIM>,
    aux: &MatrixSxD<T, STATE_DIM>,
    epoch: &EpochObservation<T, STATE_DIM>,
    transition: &StateTransition<T, STATE_DIM>,
    updated_seed: &StateCotangent<STATE_DIM>,
    z_seed: &VecM<f64>,
    w_seed: &MatrixMxD<f64>,
    logdet_seed: f64,
) -> T {
    let (aux_updated, z, w, logdet) = if BLOCKWISE {
        let (aux, z, w, logdet, _) = filter
            .step_epoch_whitening_blockwise::<NalgebraSolver, false>(
                aux,
                epoch,
                &transition.f,
                &transition.b,
                &transition.q,
            )
            .unwrap();
        (aux, z, w, logdet)
    } else {
        let (aux, z, w, logdet, _) = filter
            .step_epoch_whitening_rowwise::<NalgebraSolver, false>(
                aux,
                epoch,
                &transition.f,
                &transition.b,
                &transition.q,
            )
            .unwrap();
        (aux, z, w, logdet)
    };
    let c = |v| T::from_f64(v).unwrap();
    filter.moments.x.dot(&updated_seed.x_bar.map(c))
        + filter.moments.p.dot(&updated_seed.p_bar.map(c))
        + aux_updated.dot(&updated_seed.aux_bar.map(c))
        + z.dot(&z_seed.map(c))
        + w.dot(&w_seed.map(c))
        + logdet * c(logdet_seed)
}

fn sequence_objective<T: RealField, const STATE_DIM: usize, const BLOCKWISE: bool>(
    filter: KalmanFilter<T, STATE_DIM>,
    epochs: &[EpochObservation<T, STATE_DIM>],
    transitions: &[StateTransition<T, STATE_DIM>],
    z_seed: &VecM<f64>,
    w_seed: &MatrixMxD<f64>,
    logdet_seed: f64,
) -> T {
    let (z, w, logdet) = if BLOCKWISE {
        let (z, w, logdet, _) = filter
            .run_whitening_blockwise::<NalgebraSolver, false>(epochs, transitions)
            .unwrap();
        (z, w, logdet)
    } else {
        let (z, w, logdet, _) = filter
            .run_whitening_rowwise::<NalgebraSolver, false>(epochs, transitions)
            .unwrap();
        (z, w, logdet)
    };
    let c = |v| T::from_f64(v).unwrap();
    z.dot(&z_seed.map(c)) + w.dot(&w_seed.map(c)) + logdet * c(logdet_seed)
}

#[test]
fn transition_parameter_vjp_matches_known_polynomial_gradient() {
    use num_dual::DualSVec64;
    type Dual4 = DualSVec64<4>;

    let point = [2.0, -3.0, 0.5, 1.0];
    let f_seed = MatrixSxS::<f64, 2>::from_row_slice(&[1.0, -2.0, 3.0, 4.0]);
    let b_seed = VecS::<f64, 2>::new(7.0, -3.0);
    let q_seed = MatrixSxS::<f64, 2>::from_row_slice(&[5.0, -1.0, -1.0, 2.0]);
    for scales in [[1.0; 4], [2.0, 0.5, -3.0, 4.0]] {
        // Preserve physical values while changing the coordinates used to seed derivatives.
        let seeded: [Dual4; 4] =
            std::array::from_fn(|i| Dual4::from_re(point[i] / scales[i]).derivative(i) * scales[i]);
        let [a, b, c, _] = seeded;
        let transition = StateTransition::new(
            MatrixSxS::<Dual4, 2>::from_row_slice(&[a * b, c, a * a, Dual4::from_re(1.0)]),
            MatrixSxS::from_row_slice(&[c * c, a * c, a * c, Dual4::from_re(10.0)]),
            VecS::<Dual4, 2>::new(b * c, a * 3.0 - b),
        );
        // With these seeds: J_F=ab-2c+3a^2+4, J_b=7bc-9a+3b, J_Q=5c^2-2ac+20.
        for (f_weight, b_weight, q_weight, expected) in [
            (1.0, 0.0, 0.0, [9.0, 2.0, -2.0, 0.0]),
            (0.0, 1.0, 0.0, [-9.0, 6.5, -21.0, 0.0]),
            (0.0, 0.0, 1.0, [-1.0, 0.0, 1.0, 0.0]),
            (1.0, 1.0, 1.0, [-1.0, 8.5, -22.0, 0.0]),
        ] {
            let actual = state_transition_parameter_vjp(
                &transition,
                &(f_seed * f_weight),
                &(b_seed * b_weight),
                &(q_seed * q_weight),
            );
            let expected = VecS::<f64, 4>::from_fn(|i, _| expected[i] * scales[i]);
            assert!((actual - expected).norm() < 1e-12);
        }

        let constant = StateTransition::new(
            transition.f.map(|v| Dual4::from_re(v.re)),
            transition.q.map(|v| Dual4::from_re(v.re)),
            transition.b.map(|v| Dual4::from_re(v.re)),
        );
        assert_eq!(
            state_transition_parameter_vjp(&constant, &f_seed, &b_seed, &q_seed),
            VecS::<f64, 4>::zeros()
        );
    }
}

#[test]
fn initial_parameter_vjp_matches_known_polynomial_gradient() {
    use num_dual::DualSVec64;
    type Dual4 = DualSVec64<4>;

    let point = [2.0, -3.0, 0.5, 1.0];
    let x_seed = VecS::<f64, 2>::new(3.0, -2.0);
    let p_seed = MatrixSxS::<f64, 2>::from_row_slice(&[5.0, -1.0, -1.0, 2.0]);
    for scales in [[1.0; 4], [2.0, 0.5, -3.0, 4.0]] {
        let seeded: [Dual4; 4] =
            std::array::from_fn(|i| Dual4::from_re(point[i] / scales[i]).derivative(i) * scales[i]);
        let [a, b, c, _] = seeded;
        let initial = StateMoments {
            x: VecS::<Dual4, 2>::new(a * b, c * c),
            p: MatrixSxS::<Dual4, 2>::from_row_slice(&[a * a + 1.0, a * c, a * c, c * c + 2.0]),
        };
        // J_x=3ab-2c^2; J_P=5(a^2+1)-2ac+2(c^2+2), including both off-diagonal entries.
        for (x_weight, p_weight, expected) in [
            (1.0, 0.0, [-9.0, 6.0, -2.0, 0.0]),
            (0.0, 1.0, [19.0, 0.0, -2.0, 0.0]),
            (1.0, 1.0, [10.0, 6.0, -4.0, 0.0]),
        ] {
            let actual =
                initial_state_parameter_vjp(&initial, &(x_seed * x_weight), &(p_seed * p_weight));
            let expected = VecS::<f64, 4>::from_fn(|i, _| expected[i] * scales[i]);
            assert!((actual - expected).norm() < 1e-12);
        }
        let constant = StateMoments {
            x: initial.x.map(|v| Dual4::from_re(v.re)),
            p: initial.p.map(|v| Dual4::from_re(v.re)),
        };
        assert_eq!(
            initial_state_parameter_vjp(&constant, &x_seed, &p_seed),
            VecS::<f64, 4>::zeros()
        );
    }
}

fn check_scalar_epoch_vjp_combines_state_and_whitening_seeds<const BLOCKWISE: bool>() {
    let filter = KalmanFilter::new(
        VecS::<f64, 1>::from_vec(vec![1.0]),
        MatrixSxS::<f64, 1>::from_vec(vec![2.0]),
    );
    let aux = MatrixSxD::<f64, 1>::from_row_slice(&[1.0, -2.0]);
    let f = MatrixSxS::<f64, 1>::from_vec(vec![2.0]);
    let b = VecS::<f64, 1>::from_vec(vec![0.5]);
    let q = MatrixSxS::<f64, 1>::from_vec(vec![1.0]);
    let epoch = EpochObservation::new(
        VecM::from_vec(vec![6.5]),
        MatrixMxS::<f64, 1>::from_vec(vec![1.0]),
        MatrixMxM::from_vec(1, 1, vec![7.0]),
        MatrixMxD::from_vec(1, 2, vec![6.0, 4.0]),
    )
    .unwrap();
    // J = x+ + P+/2 + 2*U+[0] - U+[1] + 3*z + 5*W[0] + 7*W[1] + 2*ln(S).
    let result = epoch_pullback::<1, BLOCKWISE>(
        filter,
        &aux,
        &epoch,
        &StateTransition::new(f, q, b),
        StateCotangent {
            x_bar: VecS::<f64, 1>::from_vec(vec![1.0]),
            p_bar: MatrixSxS::<f64, 1>::from_vec(vec![0.5]),
            aux_bar: MatrixSxD::<f64, 1>::from_row_slice(&[2.0, -1.0]),
        },
        VecM::from_vec(vec![3.0]),
        MatrixMxD::from_vec(1, 2, vec![5.0, 7.0]),
        2.0,
    );

    assert!((result.state_before_bar.x_bar[0] + 5.0 / 8.0).abs() < 1e-12);
    assert!((result.state_before_bar.p_bar[(0, 0)] + 183.0 / 128.0).abs() < 1e-12);
    let expected_aux = MatrixSxD::<f64, 1>::from_row_slice(&[-3.0 / 4.0, -35.0 / 8.0]);
    assert!((result.state_before_bar.aux_bar - expected_aux).norm() < 1e-12);
    assert!((result.f_bar[(0, 0)] - 53.0 / 64.0).abs() < 1e-12);
    assert!((result.b_bar[0] + 5.0 / 16.0).abs() < 1e-12);
    assert!((result.q_bar[(0, 0)] + 183.0 / 512.0).abs() < 1e-12);
    assert!((result.r_bar[(0, 0)] + 279.0 / 512.0).abs() < 1e-12);
    assert!((result.y_bar[0] - 21.0 / 16.0).abs() < 1e-12);
    assert!((result.h_bar[(0, 0)] + 4071.0 / 256.0).abs() < 1e-12);
}

fn check_epoch_vjp_matches_forward_and_finite_differences<const BLOCKWISE: bool>() {
    let state_factor = MatrixSxS::<f64, 3>::from_fn(|i, j| 0.1 * ((i + 2 * j + 1) as f64).sin());
    let f = MatrixSxS::<f64, 3>::identity()
        + MatrixSxS::<f64, 3>::from_fn(|i, j| 0.1 * ((2 * i + j + 1) as f64).cos());
    for (m, columns) in [(1, 0), (1, 3), (4, 0), (4, 105), (16, 3), (59, 3)] {
        let h = MatrixMxS::<f64, 3>::from_fn_generic(Dyn(m), Const::<3>, |i, j| {
            0.3 * ((i + 2 * j + 1) as f64).cos()
        });
        let noise_factor =
            MatrixMxM::<f64>::from_fn(m, m, |i, j| 0.05 * ((i + 2 * j + 1) as f64).sin());
        for scale in [1.0_f64, 1e-8] {
            let root_scale = scale.sqrt();
            let x = VecS::<f64, 3>::from_fn(|i, _| root_scale * 0.2 * ((i + 1) as f64).sin());
            let p = (state_factor * state_factor.transpose() + MatrixSxS::identity()) * scale;
            let aux = MatrixSxD::<f64, 3>::from_fn_generic(Const::<3>, Dyn(columns), |i, j| {
                root_scale * 0.2 * ((i + 2 * j + 1) as f64).cos()
            });
            let b = VecS::<f64, 3>::from_fn(|i, _| root_scale * 0.1 * ((2 * i + 1) as f64).cos());
            let q = (state_factor * state_factor.transpose() + 0.3 * MatrixSxS::identity()) * scale;
            let r = (&noise_factor * noise_factor.transpose()
                + 0.7 * MatrixMxM::<f64>::identity(m, m))
                * scale;
            let epoch = EpochObservation::new(
                VecM::from_fn(m, |i, _| root_scale * ((i + 1) as f64).cos()),
                h.clone(),
                r.clone(),
                MatrixMxD::from_fn(m, columns, |i, j| {
                    root_scale * ((2 * i + j + 1) as f64).sin()
                }),
            )
            .unwrap();

            for (seed_index, weights) in [
                [1.0, 0.0, 0.0, 0.0, 0.0, 0.0], // updated mean
                [0.0, 1.0, 0.0, 0.0, 0.0, 0.0], // updated covariance
                [0.0, 0.0, 1.0, 0.0, 0.0, 0.0], // updated auxiliary state
                [0.0, 0.0, 0.0, 1.0, 0.0, 0.0], // whitened residual
                [0.0, 0.0, 0.0, 0.0, 1.0, 0.0], // whitened design
                [0.0, 0.0, 0.0, 0.0, 0.0, 1.0], // log determinant
                [1.0; 6],
            ]
            .into_iter()
            .enumerate()
            {
                // Scale the state seeds so every objective term remains O(1).
                let updated_seed = StateCotangent {
                    x_bar: VecS::<f64, 3>::from_fn(|i, _| {
                        weights[0] / root_scale * ((i + 1) as f64).cos()
                    }),
                    // Deliberately nonsymmetric: covariance cotangents must discard its skew part.
                    p_bar: MatrixSxS::<f64, 3>::from_fn(|i, j| {
                        weights[1] / scale * ((i + 2 * j + 1) as f64).sin()
                    }),
                    aux_bar: MatrixSxD::<f64, 3>::from_fn_generic(
                        Const::<3>,
                        Dyn(columns),
                        |i, j| weights[2] / root_scale * ((i + 2 * j + 1) as f64).cos(),
                    ),
                };
                let z_seed = VecM::from_fn(m, |i, _| weights[3] * ((2 * i + 1) as f64).cos());
                let w_seed = MatrixMxD::from_fn(m, columns, |i, j| {
                    weights[4] * ((i + 2 * j + 1) as f64).sin()
                });
                let logdet_seed = -0.7 * weights[5];
                let result = epoch_pullback::<3, BLOCKWISE>(
                    KalmanFilter::new(x, p),
                    &aux,
                    &epoch,
                    &StateTransition::new(f, q, b),
                    StateCotangent {
                        x_bar: updated_seed.x_bar,
                        p_bar: updated_seed.p_bar,
                        aux_bar: updated_seed.aux_bar.clone(),
                    },
                    z_seed.clone(),
                    w_seed.clone(),
                    logdet_seed,
                );
                for covariance_bar in [&result.state_before_bar.p_bar, &result.q_bar] {
                    assert!(
                        (covariance_bar - covariance_bar.transpose()).norm()
                            <= 1e-12 * (1.0 + covariance_bar.norm())
                    );
                }
                assert!(
                    (&result.r_bar - result.r_bar.transpose()).norm()
                        <= 1e-12 * (1.0 + result.r_bar.norm())
                );
                assert_eq!(result.state_before_bar.aux_bar.shape(), (3, columns));
                assert_eq!(result.r_bar.shape(), (m, m));
                assert_eq!(result.design_bar.shape(), (m, columns));
                assert_eq!(result.y_bar.shape(), (m, 1));
                assert_eq!(result.h_bar.shape(), (m, 3));

                for direction in 0..11 {
                    // Ten independent inputs, followed by one simultaneous perturbation.
                    let active = |input| direction == input || direction == 10;
                    let dx = VecS::<f64, 3>::from_fn(|i, _| {
                        if active(0) {
                            root_scale * 0.08 * ((i + 1) as f64).cos()
                        } else {
                            0.0
                        }
                    });
                    let dp = MatrixSxS::<f64, 3>::from_fn(|i, j| {
                        if active(1) {
                            scale * 0.04 * ((i + j + 1) as f64).cos()
                        } else {
                            0.0
                        }
                    });
                    let da =
                        MatrixSxD::<f64, 3>::from_fn_generic(Const::<3>, Dyn(columns), |i, j| {
                            if active(2) {
                                root_scale * 0.08 * ((i + 2 * j + 1) as f64).sin()
                            } else {
                                0.0
                            }
                        });
                    let df = MatrixSxS::<f64, 3>::from_fn(|i, j| {
                        if active(3) {
                            0.04 * ((i + 2 * j + 1) as f64).cos()
                        } else {
                            0.0
                        }
                    });
                    let db = VecS::<f64, 3>::from_fn(|i, _| {
                        if active(4) {
                            root_scale * 0.08 * ((2 * i + 1) as f64).sin()
                        } else {
                            0.0
                        }
                    });
                    let dq = MatrixSxS::<f64, 3>::from_fn(|i, j| {
                        if active(5) {
                            scale * 0.04 * ((i + j + 1) as f64).sin()
                        } else {
                            0.0
                        }
                    });
                    let dr = MatrixMxM::from_fn(m, m, |i, j| {
                        if active(6) {
                            scale * 0.04 * ((i + j + 1) as f64).cos()
                        } else {
                            0.0
                        }
                    });
                    let ddesign = MatrixMxD::from_fn(m, columns, |i, j| {
                        if active(7) {
                            root_scale * 0.08 * ((2 * i + j + 1) as f64).sin()
                        } else {
                            0.0
                        }
                    });
                    let dy = VecM::from_fn(m, |i, _| {
                        if active(8) {
                            root_scale * 0.08 * ((i + 1) as f64).cos()
                        } else {
                            0.0
                        }
                    });
                    let dh = MatrixMxS::<f64, 3>::from_fn_generic(Dyn(m), Const::<3>, |i, j| {
                        if active(9) {
                            0.04 * ((i + 2 * j + 1) as f64).sin()
                        } else {
                            0.0
                        }
                    });
                    let dual_epoch = EpochObservation::new(
                        epoch.y.zip_map(&dy, Dual64::new),
                        h.zip_map(&dh, Dual64::new),
                        r.zip_map(&dr, Dual64::new),
                        epoch.design.zip_map(&ddesign, Dual64::new),
                    )
                    .unwrap();
                    let dual_transition = StateTransition::new(
                        f.zip_map(&df, Dual64::new),
                        q.zip_map(&dq, Dual64::new),
                        b.zip_map(&db, Dual64::new),
                    );
                    let forward = epoch_objective::<_, 3, BLOCKWISE>(
                        KalmanFilter::new(x.zip_map(&dx, Dual64::new), p.zip_map(&dp, Dual64::new)),
                        &aux.zip_map(&da, Dual64::new),
                        &dual_epoch,
                        &dual_transition,
                        &updated_seed,
                        &z_seed,
                        &w_seed,
                        logdet_seed,
                    )
                    .eps;
                    let reverse = result.state_before_bar.x_bar.dot(&dx)
                        + result.state_before_bar.p_bar.dot(&dp)
                        + result.state_before_bar.aux_bar.dot(&da)
                        + result.f_bar.dot(&df)
                        + result.b_bar.dot(&db)
                        + result.q_bar.dot(&dq)
                        + result.r_bar.dot(&dr)
                        + result.design_bar.dot(&ddesign)
                        + result.y_bar.dot(&dy)
                        + result.h_bar.dot(&dh);
                    assert!(
                        (forward - reverse).abs() <= 2e-10 * (1.0 + forward.abs()),
                        "m={m} columns={columns} scale={scale} seed={seed_index} direction={direction} forward={forward} reverse={reverse}"
                    );

                    let value_at = |step: f64| {
                        let perturbed_epoch = EpochObservation::new(
                            &epoch.y + step * &dy,
                            &h + step * &dh,
                            &r + step * &dr,
                            &epoch.design + step * &ddesign,
                        )
                        .unwrap();
                        epoch_objective::<_, 3, BLOCKWISE>(
                            KalmanFilter::new(x + step * dx, p + step * dp),
                            &(&aux + step * &da),
                            &perturbed_epoch,
                            &StateTransition::new(f + step * df, q + step * dq, b + step * db),
                            &updated_seed,
                            &z_seed,
                            &w_seed,
                            logdet_seed,
                        )
                    };
                    for step in [1e-4, 1e-5] {
                        let finite = (value_at(step) - value_at(-step)) / (2.0 * step);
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

fn check_sequence_vjp_propagates_last_epoch_seeds_to_initial_state<const BLOCKWISE: bool>() {
    let filter = KalmanFilter::new(
        VecS::<f64, 1>::from_vec(vec![1.0]),
        MatrixSxS::<f64, 1>::from_vec(vec![2.0]),
    );
    let epochs: Vec<_> = [(3.0, 2.0, [2.0, -1.0]), (8.5, 9.0, [6.0, 7.0])]
        .into_iter()
        .map(|(y, r, design)| {
            EpochObservation::new(
                VecM::from_vec(vec![y]),
                MatrixMxS::<f64, 1>::from_vec(vec![1.0]),
                MatrixMxM::from_vec(1, 1, vec![r]),
                MatrixMxD::from_row_slice(1, 2, &design),
            )
            .unwrap()
        })
        .collect();
    let transitions = [StateTransition::new(
        MatrixSxS::<f64, 1>::from_vec(vec![2.0]),
        MatrixSxS::<f64, 1>::from_vec(vec![3.0]),
        VecS::<f64, 1>::from_vec(vec![0.5]),
    )];
    // Only epoch 1 is seeded: J = 3*z[1] + 5*W[1,0] + 7*W[1,1].
    // Epoch 0 gives x+=2, P+=1, U+=[1,-1/2]; epoch 1 gives S=16, v=4, E=[4,8].
    let mut visited = Vec::new();
    let initial_bar = sequence_pullback::<1, BLOCKWISE>(
        filter,
        &epochs,
        &transitions,
        VecM::from_vec(vec![0.0, 3.0]),
        MatrixMxD::from_row_slice(2, 2, &[0.0, 0.0, 5.0, 7.0]),
        0.0,
        |i, bar| {
            visited.push(i);
            if i == 1 {
                assert!((bar.f_bar[(0, 0)] + 37.0 / 8.0).abs() < 1e-12);
                assert!((bar.b_bar[0] + 3.0 / 4.0).abs() < 1e-12);
                assert!((bar.q_bar[(0, 0)] + 11.0 / 16.0).abs() < 1e-12);
                assert!((bar.r_bar[(0, 0)] + 11.0 / 16.0).abs() < 1e-12);
            } else {
                assert!((bar.r_bar[(0, 0)] + 1.0 / 8.0).abs() < 1e-12);
            }
        },
    );
    assert_eq!(visited, vec![1, 0]);
    assert!((initial_bar.x_bar[0] + 3.0 / 4.0).abs() < 1e-12);
    assert!((initial_bar.p_bar[(0, 0)] + 5.0 / 4.0).abs() < 1e-12);
    let expected_aux_bar = MatrixSxD::<f64, 1>::from_row_slice(&[-5.0 / 4.0, -7.0 / 4.0]);
    assert!((initial_bar.aux_bar - expected_aux_bar).norm() < 1e-12);
}

fn check_sequence_vjp_matches_forward_and_finite_differences<const BLOCKWISE: bool>() {
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Input {
        InitialMean,
        InitialCovariance,
        Transition(usize),
        ProcessNoise(usize),
        Drive(usize),
        MeasurementNoise(usize),
        All,
    }

    for columns in [0, 3, 105] {
        for scale in [1.0_f64, 1e-8] {
            let root_scale = scale.sqrt();
            let x = VecS::<f64, 2>::new(0.3, -0.4) * root_scale;
            let p = MatrixSxS::<f64, 2>::from_row_slice(&[1.0, 0.2, 0.2, 0.8]) * scale;
            let epochs: Vec<_> = [2, 1, 3]
                .into_iter()
                .enumerate()
                .map(|(epoch_index, m)| {
                    EpochObservation::<f64, 2>::new(
                        VecM::from_fn(m, |i, _| {
                            root_scale * ((i + 2 * epoch_index + 1) as f64).sin()
                        }),
                        MatrixMxS::from_fn_generic(Dyn(m), Const::<2>, |i, j| {
                            0.3 * ((i + 2 * j + epoch_index + 1) as f64).cos()
                        }),
                        MatrixMxM::from_fn(m, m, |i, j| {
                            scale
                                * if i == j {
                                    0.6 + 0.1 * (i + epoch_index) as f64
                                } else {
                                    0.02
                                }
                        }),
                        MatrixMxD::from_fn(m, columns, |i, j| {
                            root_scale * ((2 * i + j + epoch_index + 1) as f64).sin()
                        }),
                    )
                    .unwrap()
                })
                .collect();
            let transitions: Vec<_> = (0..2)
                .map(|i| {
                    let t = i as f64;
                    StateTransition::new(
                        MatrixSxS::<f64, 2>::from_row_slice(&[
                            1.0 + 0.04 * t,
                            0.12 + 0.05 * t,
                            -0.08 + 0.02 * t,
                            0.85 + 0.03 * t,
                        ]),
                        MatrixSxS::from_row_slice(&[
                            0.12 + 0.02 * t,
                            0.015,
                            0.015,
                            0.09 + 0.02 * t,
                        ]) * scale,
                        VecS::<f64, 2>::new(0.05 + 0.02 * t, -0.03 + 0.01 * t) * root_scale,
                    )
                })
                .collect();

            for epoch_count in [1, 3] {
                let epochs = &epochs[..epoch_count];
                let transitions = &transitions[..epoch_count - 1];
                let n_obs = epochs.iter().map(|epoch| epoch.y.len()).sum();
                let mut directions = vec![Input::InitialMean, Input::InitialCovariance];
                for i in 0..transitions.len() {
                    directions.extend([
                        Input::Transition(i),
                        Input::ProcessNoise(i),
                        Input::Drive(i),
                    ]);
                }
                directions.extend((0..epoch_count).map(Input::MeasurementNoise));
                directions.push(Input::All);

                for (seed_case, z_weight, w_weight, logdet_seed, first_only) in [
                    ("innovation", 1.0, 0.0, 0.0, false),
                    ("design", 0.0, 1.0, 0.0, false),
                    ("logdet", 0.0, 0.0, -0.7, false),
                    ("combined", 1.0, 1.0, 0.4, false),
                    ("first_epoch", 1.0, 1.0, 0.0, true),
                ] {
                    let mut z_seed =
                        VecM::from_fn(n_obs, |i, _| z_weight * ((2 * i + 1) as f64).cos());
                    let mut w_seed = MatrixMxD::from_fn(n_obs, columns, |i, j| {
                        w_weight * ((i + 2 * j + 1) as f64).sin()
                    });
                    if first_only {
                        let first_rows = epochs[0].y.len();
                        z_seed.rows_mut(first_rows, n_obs - first_rows).fill(0.0);
                        w_seed.rows_mut(first_rows, n_obs - first_rows).fill(0.0);
                    }
                    let mut epoch_bars = Vec::new();
                    let initial_bar = sequence_pullback::<2, BLOCKWISE>(
                        KalmanFilter::new(x, p),
                        epochs,
                        transitions,
                        z_seed.clone(),
                        w_seed.clone(),
                        logdet_seed,
                        |i, bar| {
                            epoch_bars.push((
                                i,
                                bar.f_bar,
                                bar.q_bar,
                                bar.b_bar,
                                bar.r_bar.clone(),
                            ));
                        },
                    );
                    assert_eq!(
                        epoch_bars.iter().map(|bar| bar.0).collect::<Vec<_>>(),
                        (0..epoch_count).rev().collect::<Vec<_>>()
                    );

                    for &direction in &directions {
                        let active = |input| direction == input || direction == Input::All;
                        let dx = if active(Input::InitialMean) {
                            VecS::<f64, 2>::new(0.07, -0.04) * root_scale
                        } else {
                            VecS::zeros()
                        };
                        let dp = if active(Input::InitialCovariance) {
                            MatrixSxS::<f64, 2>::from_row_slice(&[0.03, 0.01, 0.01, -0.02]) * scale
                        } else {
                            MatrixSxS::zeros()
                        };
                        let transition_directions: Vec<_> = (0..transitions.len())
                            .map(|i| {
                                let factor = (i + 1) as f64;
                                StateTransition::new(
                                    if active(Input::Transition(i)) {
                                        MatrixSxS::<f64, 2>::from_row_slice(&[
                                            0.03, -0.02, 0.01, 0.04,
                                        ]) * factor
                                    } else {
                                        MatrixSxS::zeros()
                                    },
                                    if active(Input::ProcessNoise(i)) {
                                        MatrixSxS::from_row_slice(&[0.02, 0.007, 0.007, -0.015])
                                            * (scale * factor)
                                    } else {
                                        MatrixSxS::zeros()
                                    },
                                    if active(Input::Drive(i)) {
                                        VecS::<f64, 2>::new(0.04, -0.03) * (root_scale * factor)
                                    } else {
                                        VecS::zeros()
                                    },
                                )
                            })
                            .collect();
                        let noise_directions: Vec<_> = epochs
                            .iter()
                            .enumerate()
                            .map(|(index, epoch)| {
                                MatrixMxM::from_fn(epoch.y.len(), epoch.y.len(), |i, j| {
                                    if active(Input::MeasurementNoise(index)) {
                                        scale * 0.02 * ((i + j + index + 1) as f64).cos()
                                    } else {
                                        0.0
                                    }
                                })
                            })
                            .collect();
                        let dual_epochs: Vec<_> = epochs
                            .iter()
                            .zip(&noise_directions)
                            .map(|(epoch, dr)| {
                                EpochObservation::new(
                                    epoch.y.map(Dual64::from_re),
                                    epoch.h.map(Dual64::from_re),
                                    epoch.r.zip_map(dr, Dual64::new),
                                    epoch.design.map(Dual64::from_re),
                                )
                                .unwrap()
                            })
                            .collect();
                        let dual_transitions: Vec<_> = transitions
                            .iter()
                            .zip(&transition_directions)
                            .map(|(transition, d)| {
                                StateTransition::new(
                                    transition.f.zip_map(&d.f, Dual64::new),
                                    transition.q.zip_map(&d.q, Dual64::new),
                                    transition.b.zip_map(&d.b, Dual64::new),
                                )
                            })
                            .collect();
                        let forward = sequence_objective::<_, 2, BLOCKWISE>(
                            KalmanFilter::new(
                                x.zip_map(&dx, Dual64::new),
                                p.zip_map(&dp, Dual64::new),
                            ),
                            &dual_epochs,
                            &dual_transitions,
                            &z_seed,
                            &w_seed,
                            logdet_seed,
                        )
                        .eps;
                        let mut reverse = initial_bar.x_bar.dot(&dx) + initial_bar.p_bar.dot(&dp);
                        for (i, f_bar, q_bar, b_bar, r_bar) in &epoch_bars {
                            reverse += r_bar.dot(&noise_directions[*i]);
                            // Epoch zero's identity transition is fixed, but its R is not.
                            if *i > 0 {
                                let d = &transition_directions[i - 1];
                                reverse += f_bar.dot(&d.f) + q_bar.dot(&d.q) + b_bar.dot(&d.b);
                            }
                        }
                        assert!(
                            (forward - reverse).abs() <= 2e-10 * (1.0 + forward.abs()),
                            "epochs={epoch_count} columns={columns} scale={scale} seed={seed_case} direction={direction:?} forward={forward} reverse={reverse}"
                        );

                        let value_at = |step: f64| {
                            let perturbed_epochs: Vec<_> = epochs
                                .iter()
                                .zip(&noise_directions)
                                .map(|(epoch, dr)| {
                                    EpochObservation::new(
                                        epoch.y.clone(),
                                        epoch.h.clone(),
                                        &epoch.r + step * dr,
                                        epoch.design.clone(),
                                    )
                                    .unwrap()
                                })
                                .collect();
                            let perturbed_transitions: Vec<_> = transitions
                                .iter()
                                .zip(&transition_directions)
                                .map(|(transition, d)| {
                                    StateTransition::new(
                                        transition.f + step * d.f,
                                        transition.q + step * d.q,
                                        transition.b + step * d.b,
                                    )
                                })
                                .collect();
                            sequence_objective::<_, 2, BLOCKWISE>(
                                KalmanFilter::new(x + step * dx, p + step * dp),
                                &perturbed_epochs,
                                &perturbed_transitions,
                                &z_seed,
                                &w_seed,
                                logdet_seed,
                            )
                        };
                        for step in [1e-4, 1e-5] {
                            let finite = (value_at(step) - value_at(-step)) / (2.0 * step);
                            assert!(
                                (finite - reverse).abs() <= 2e-7 * (1.0 + reverse.abs()),
                                "epochs={epoch_count} columns={columns} scale={scale} seed={seed_case} direction={direction:?} step={step} finite={finite} reverse={reverse}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn scalar_epoch_rowwise_vjp_combines_state_and_whitening_seeds() {
    check_scalar_epoch_vjp_combines_state_and_whitening_seeds::<false>();
}

#[test]
fn scalar_epoch_blockwise_vjp_combines_state_and_whitening_seeds() {
    check_scalar_epoch_vjp_combines_state_and_whitening_seeds::<true>();
}

#[test]
fn epoch_rowwise_vjp_matches_forward_and_finite_differences() {
    check_epoch_vjp_matches_forward_and_finite_differences::<false>();
}

#[test]
fn epoch_blockwise_vjp_matches_forward_and_finite_differences() {
    check_epoch_vjp_matches_forward_and_finite_differences::<true>();
}

#[test]
fn sequence_rowwise_vjp_propagates_last_epoch_seeds_to_initial_state() {
    check_sequence_vjp_propagates_last_epoch_seeds_to_initial_state::<false>();
}

#[test]
fn sequence_blockwise_vjp_propagates_last_epoch_seeds_to_initial_state() {
    check_sequence_vjp_propagates_last_epoch_seeds_to_initial_state::<true>();
}

#[test]
fn sequence_rowwise_vjp_matches_forward_and_finite_differences() {
    check_sequence_vjp_matches_forward_and_finite_differences::<false>();
}

#[test]
fn sequence_blockwise_vjp_matches_forward_and_finite_differences() {
    check_sequence_vjp_matches_forward_and_finite_differences::<true>();
}

#[test]
fn epoch_rowwise_design_vjp_matches_measurement_noise_direction() {
    // D=S=1 makes both saved solutions shape-compatible; their values still differ.
    let epoch = EpochObservation::<f64, 1>::new(
        VecM::from_vec(vec![0.7, -0.2]),
        MatrixMxS::from_vec(vec![0.6, -0.4]),
        MatrixMxM::from_row_slice(2, 2, &[1.2, 0.2, 0.2, 0.9]),
        MatrixMxD::from_vec(2, 1, vec![1.4, 0.8]),
    )
    .unwrap();
    let x = VecS::<f64, 1>::new(0.3);
    let p = MatrixSxS::<f64, 1>::new(0.8);
    let aux = MatrixSxD::<f64, 1>::from_row_slice(&[0.25]);
    let seed = StateCotangent {
        x_bar: VecS::zeros(),
        p_bar: MatrixSxS::zeros(),
        aux_bar: MatrixSxD::zeros(1),
    };
    let z_seed = VecM::zeros(2);
    let design_seed = MatrixMxD::from_vec(2, 1, vec![0.4, -0.7]);
    let bar = epoch_pullback::<1, false>(
        KalmanFilter::new(x, p),
        &aux,
        &epoch,
        &StateTransition::identity(),
        StateCotangent {
            x_bar: seed.x_bar,
            p_bar: seed.p_bar,
            aux_bar: seed.aux_bar.clone(),
        },
        z_seed.clone(),
        design_seed.clone(),
        0.0,
    );
    let dr = MatrixMxM::from_row_slice(2, 2, &[0.1, -0.03, -0.03, 0.06]);
    let dual_epoch = EpochObservation::new(
        epoch.y.map(Dual64::from_re),
        epoch.h.map(Dual64::from_re),
        epoch.r.zip_map(&dr, Dual64::new),
        epoch.design.map(Dual64::from_re),
    )
    .unwrap();
    let dual = epoch_objective::<_, 1, false>(
        KalmanFilter::new(x.map(Dual64::from_re), p.map(Dual64::from_re)),
        &aux.map(Dual64::from_re),
        &dual_epoch,
        &StateTransition::identity(),
        &seed,
        &z_seed,
        &design_seed,
        0.0,
    )
    .eps;
    let reverse = bar.r_bar.dot(&dr);
    assert!(
        (dual - reverse).abs() < 2e-10,
        "design-only seed must use the saved whitened design: dual={dual} reverse={reverse}"
    );
}
