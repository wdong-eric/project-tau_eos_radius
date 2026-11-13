use super::*;

pub(super) fn valid_input() -> WhiteningInput<'static> {
    WhiteningInput {
        max_obs_dim: 2,
        n_design_cols: 1,
        obs_dim_by_epoch: &[2, 1],
        x0: &[0.0; 2],
        p0: &[1.0, 0.0, 0.0, 1.0],
        f: &[1.0, 0.0, 0.0, 1.0],
        q: &[0.0; 4],
        b: &[0.0; 2],
        y: &[0.0; 4],
        h: &[0.0; 8],
        r: &[1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0],
        design: &[0.0; 4],
    }
}

#[test]
fn accepts_supported_states_and_single_epoch_without_design() {
    valid_input().validate().unwrap();
    WhiteningInput {
        x0: &[0.0; 3],
        p0: &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        f: &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        q: &[0.0; 9],
        b: &[0.0; 3],
        h: &[0.0; 12],
        ..valid_input()
    }
    .validate()
    .unwrap();
    WhiteningInput {
        n_design_cols: 0,
        obs_dim_by_epoch: &[2],
        f: &[],
        q: &[],
        b: &[],
        y: &[0.0; 2],
        h: &[0.0; 4],
        r: &[1.0, 0.0, 0.0, 1.0],
        design: &[],
        ..valid_input()
    }
    .validate()
    .unwrap();
}

#[test]
fn rejects_invalid_dimensions_before_length_arithmetic() {
    let empty = WhiteningInput {
        obs_dim_by_epoch: &[],
        ..valid_input()
    };
    assert_eq!(
        empty.validate().unwrap_err(),
        "At least one epoch is required"
    );
    let states = [0.0; 4];
    for n_states in [0, 1, 4] {
        let input = WhiteningInput {
            x0: &states[..n_states],
            ..valid_input()
        };
        assert_eq!(
            input.validate().unwrap_err(),
            format!("x0 must have 2 or 3 state dimensions, got {n_states}")
        );
    }
    let zero_width = WhiteningInput {
        max_obs_dim: 0,
        ..valid_input()
    };
    assert_eq!(
        zero_width.validate().unwrap_err(),
        "max_obs_dim must be positive"
    );
}

#[test]
fn reports_buffer_name_and_expected_and_actual_lengths() {
    let input = WhiteningInput {
        r: &[1.0; 7],
        ..valid_input()
    };
    assert_eq!(
        input.validate().unwrap_err(),
        "r buffer length mismatch: expected 8, got 7"
    );
}

#[test]
fn rejects_invalid_observation_counts_with_epoch_index() {
    for count in [-1, 0, 3] {
        let counts = [2, count];
        let input = WhiteningInput {
            obs_dim_by_epoch: &counts,
            ..valid_input()
        };
        let error = input.validate().unwrap_err();
        assert!(error.contains("epoch 1:"), "count={count}: {error}");
    }
}

#[test]
fn epoch_extracts_realized_rows_in_c_order() {
    let input = WhiteningInput {
        max_obs_dim: 3,
        n_design_cols: 2,
        obs_dim_by_epoch: &[1, 2],
        y: &[11.0, 0.0, 0.0, 5.0, 6.0, 0.0],
        h: &[7.0, 8.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 0.0, 0.0],
        r: &[
            2.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 4.0, 0.5, 0.0, 0.5, 9.0, 0.0, 0.0, 0.0,
            1.0,
        ],
        design: &[
            50.0, 60.0, 0.0, 0.0, 0.0, 0.0, 10.0, 20.0, 30.0, 40.0, 0.0, 0.0,
        ],
        ..valid_input()
    };
    input.validate().unwrap();

    // A later epoch with fewer realized rows than padded rows exercises both strides.
    let epoch = input.epoch::<2>(1).unwrap();
    assert_eq!(epoch.y, VecM::from_vec(vec![5.0, 6.0]));
    assert_eq!(
        epoch.h,
        MatrixMxS::<f64, 2>::from_fn(2, |i, j| [[1.0, 2.0], [3.0, 4.0]][i][j])
    );
    assert_eq!(
        epoch.r,
        MatrixMxM::from_row_slice(2, 2, &[4.0, 0.5, 0.5, 9.0])
    );
    assert_eq!(
        epoch.design,
        MatrixMxD::from_row_slice(2, 2, &[10.0, 20.0, 30.0, 40.0])
    );

    let input_without_design = WhiteningInput {
        n_design_cols: 0,
        design: &[],
        ..input
    };
    input_without_design.validate().unwrap();
    let epoch_without_design = input_without_design.epoch::<2>(1).unwrap();
    assert_eq!(epoch_without_design.design.shape(), (2, 0));
}

#[test]
fn state_conversions_preserve_two_state_inputs() {
    let input = WhiteningInput {
        max_obs_dim: 1,
        n_design_cols: 0,
        obs_dim_by_epoch: &[1, 1, 1],
        x0: &[0.3, -0.4],
        p0: &[1.0, 0.2, 0.2, 0.8],
        f: &[1.0, 0.4, 0.0, 0.9, 0.8, -0.2, 0.1, 1.1],
        q: &[0.2, 0.03, 0.03, 0.1, 0.1, -0.02, -0.02, 0.15],
        b: &[0.05, -0.03, 0.07, -0.02],
        y: &[0.0; 3],
        h: &[0.0; 6],
        r: &[1.0; 3],
        design: &[],
    };
    input.validate().unwrap();

    let filter = input.make_initial_filter::<2>();
    assert_eq!(filter.moments.x, VecS::<f64, 2>::new(0.3, -0.4));
    assert_eq!(
        filter.moments.p,
        MatrixSxS::<f64, 2>::new(1.0, 0.2, 0.2, 0.8)
    );

    // Distinct, nonsymmetric F blocks expose transposition and block-offset errors.
    let first = input.transition::<2>(0);
    assert_eq!(first.f, MatrixSxS::<f64, 2>::new(1.0, 0.4, 0.0, 0.9));
    assert_eq!(first.q, MatrixSxS::<f64, 2>::new(0.2, 0.03, 0.03, 0.1));
    assert_eq!(first.b, VecS::<f64, 2>::new(0.05, -0.03));
    let second = input.transition::<2>(1);
    assert_eq!(second.f, MatrixSxS::<f64, 2>::new(0.8, -0.2, 0.1, 1.1));
    assert_eq!(second.q, MatrixSxS::<f64, 2>::new(0.1, -0.02, -0.02, 0.15));
    assert_eq!(second.b, VecS::<f64, 2>::new(0.07, -0.02));
}

#[test]
fn state_conversions_preserve_three_state_inputs() {
    let input = WhiteningInput {
        max_obs_dim: 1,
        n_design_cols: 0,
        obs_dim_by_epoch: &[1, 1, 1],
        x0: &[0.3, -0.4, 0.2],
        p0: &[1.0, 0.2, 0.0, 0.2, 0.8, 0.1, 0.0, 0.1, 0.6],
        f: &[
            1.0, 0.4, 0.0, 0.0, 0.9, 0.2, 0.1, 0.0, 0.8, 0.8, -0.2, 0.1, 0.1, 1.1, 0.0, 0.0, 0.3,
            0.9,
        ],
        q: &[
            0.2, 0.03, 0.0, 0.03, 0.1, 0.01, 0.0, 0.01, 0.15, 0.1, -0.02, 0.01, -0.02, 0.15, 0.0,
            0.01, 0.0, 0.12,
        ],
        b: &[0.05, -0.03, 0.02, 0.07, -0.02, 0.04],
        y: &[0.0; 3],
        h: &[0.0; 9],
        r: &[1.0; 3],
        design: &[],
    };
    input.validate().unwrap();

    let filter = input.make_initial_filter::<3>();
    assert_eq!(filter.moments.x, VecS::<f64, 3>::new(0.3, -0.4, 0.2));
    assert_eq!(
        filter.moments.p,
        MatrixSxS::<f64, 3>::new(1.0, 0.2, 0.0, 0.2, 0.8, 0.1, 0.0, 0.1, 0.6)
    );

    let first = input.transition::<3>(0);
    assert_eq!(
        first.f,
        MatrixSxS::<f64, 3>::new(1.0, 0.4, 0.0, 0.0, 0.9, 0.2, 0.1, 0.0, 0.8)
    );
    assert_eq!(
        first.q,
        MatrixSxS::<f64, 3>::new(0.2, 0.03, 0.0, 0.03, 0.1, 0.01, 0.0, 0.01, 0.15)
    );
    assert_eq!(first.b, VecS::<f64, 3>::new(0.05, -0.03, 0.02));
    let second = input.transition::<3>(1);
    assert_eq!(
        second.f,
        MatrixSxS::<f64, 3>::new(0.8, -0.2, 0.1, 0.1, 1.1, 0.0, 0.0, 0.3, 0.9)
    );
    assert_eq!(
        second.q,
        MatrixSxS::<f64, 3>::new(0.1, -0.02, 0.01, -0.02, 0.15, 0.0, 0.01, 0.0, 0.12)
    );
    assert_eq!(second.b, VecS::<f64, 3>::new(0.07, -0.02, 0.04));
}

fn check_whitening_against_dense<const STATE_DIM: usize>() {
    use crate::reference::materialize_state_space_observation_moments;

    let x0 = VecS::<f64, STATE_DIM>::from_fn(|i, _| 0.2 * (i + 1) as f64);
    let p0 = MatrixSxS::<f64, STATE_DIM>::from_fn(
        |i, j| {
            if i == j { 1.0 + 0.2 * i as f64 } else { 0.05 }
        },
    );
    let p0_buffer = p0.transpose().as_slice().to_vec();
    let max_obs_dim = 3;
    for n_epochs in [1, 3] {
        let counts = &([1_i64, 2, 1])[..n_epochs];
        let transitions: Vec<_> = (0..n_epochs - 1)
            .map(|t| {
                StateTransition::new(
                    MatrixSxS::<f64, STATE_DIM>::from_fn(|i, j| {
                        if i == j {
                            0.8 + 0.05 * t as f64
                        } else {
                            0.02 * (i + 2 * j + t + 1) as f64
                        }
                    }),
                    MatrixSxS::from_fn(|i, j| if i == j { 0.1 + 0.05 * t as f64 } else { 0.01 }),
                    VecS::from_fn(|i, _| 0.04 * (i + t + 1) as f64),
                )
            })
            .collect();
        let (mut f, mut q, mut b) = (Vec::new(), Vec::new(), Vec::new());
        for transition in &transitions {
            f.extend_from_slice(transition.f.transpose().as_slice());
            q.extend_from_slice(transition.q.transpose().as_slice());
            b.extend_from_slice(transition.b.as_slice());
        }

        for n_design_cols in [0, 3] {
            let epochs: Vec<_> = counts
                .iter()
                .enumerate()
                .map(|(e, &count)| {
                    let m = count as usize;
                    EpochObservation::new(
                        VecM::from_fn(m, |i, _| 0.4 * (e + i + 1) as f64),
                        MatrixMxS::<f64, STATE_DIM>::from_fn(m, |i, j| {
                            0.3 * (e + i + 2 * j + 1) as f64
                        }),
                        MatrixMxM::from_fn(m, m, |i, j| {
                            if i == j {
                                0.7 + 0.1 * (e + i) as f64
                            } else {
                                0.02
                            }
                        }),
                        MatrixMxD::from_fn(m, n_design_cols, |i, j| {
                            0.2 + ((e + 2 * i + j + 1) as f64).sin()
                        }),
                    )
                    .unwrap()
                })
                .collect();
            let mut y = vec![0.0; n_epochs * max_obs_dim];
            let mut h = vec![0.0; y.len() * STATE_DIM];
            let mut r = vec![0.0; y.len() * max_obs_dim];
            let mut design = vec![0.0; y.len() * n_design_cols];
            for (e, epoch) in epochs.iter().enumerate() {
                for i in 0..max_obs_dim {
                    r[(e * max_obs_dim + i) * max_obs_dim + i] = 1.0;
                }
                for i in 0..epoch.y.len() {
                    let row = e * max_obs_dim + i;
                    y[row] = epoch.y[i];
                    for j in 0..STATE_DIM {
                        h[row * STATE_DIM + j] = epoch.h[(i, j)];
                    }
                    for j in 0..epoch.y.len() {
                        r[row * max_obs_dim + j] = epoch.r[(i, j)];
                    }
                    for j in 0..n_design_cols {
                        design[row * n_design_cols + j] = epoch.design[(i, j)];
                    }
                }
            }

            // Build the oracle from the original domain objects, independently of prepare().
            let (mean, covariance) =
                materialize_state_space_observation_moments(&x0, &p0, &transitions, &epochs)
                    .unwrap();
            let observations = VecM::from_iterator(
                mean.len(),
                epochs.iter().flat_map(|epoch| epoch.y.iter().copied()),
            );
            let mut dense_design = MatrixMxD::zeros(mean.len(), n_design_cols);
            let mut row_start = 0;
            for epoch in &epochs {
                dense_design
                    .rows_mut(row_start, epoch.y.len())
                    .copy_from(&epoch.design);
                row_start += epoch.y.len();
            }
            let chol = covariance.cholesky().unwrap();
            let expected_z = chol
                .l()
                .solve_lower_triangular(&(observations - mean))
                .unwrap();
            let expected_g = chol.l().solve_lower_triangular(&dense_design).unwrap();

            let input = WhiteningInput {
                max_obs_dim,
                n_design_cols,
                obs_dim_by_epoch: counts,
                x0: x0.as_slice(),
                p0: &p0_buffer,
                f: &f,
                q: &q,
                b: &b,
                y: &y,
                h: &h,
                r: &r,
                design: &design,
            };
            let mut z_out = vec![f64::NAN; y.len()];
            let mut g_out = vec![f64::NAN; design.len()];
            let logdet = input.whiten(&mut z_out, &mut g_out).unwrap();
            assert!((logdet - chol.ln_determinant()).abs() < 1e-11);

            // Explicit positions keep the expected scatter independent of the production loop.
            let realized_rows: &[usize] = if n_epochs == 1 { &[0] } else { &[0, 3, 4, 6] };
            for row in 0..z_out.len() {
                if let Some(compact_row) = realized_rows.iter().position(|&r| r == row) {
                    assert!((z_out[row] - expected_z[compact_row]).abs() < 1e-11);
                    for j in 0..n_design_cols {
                        assert!(
                            (g_out[row * n_design_cols + j] - expected_g[(compact_row, j)]).abs()
                                < 1e-11
                        );
                    }
                } else {
                    assert_eq!(z_out[row], 0.0);
                    for j in 0..n_design_cols {
                        assert_eq!(g_out[row * n_design_cols + j], 0.0);
                    }
                }
            }
        }
    }
}

#[test]
fn whitening_matches_dense_with_padding_for_both_state_sizes() {
    check_whitening_against_dense::<2>();
    check_whitening_against_dense::<3>();
}

#[test]
fn whitening_rejects_wrong_output_lengths() {
    let input = valid_input();
    for length in [3, 5] {
        let error = input
            .whiten(&mut vec![0.0; length], &mut [0.0; 4])
            .unwrap_err();
        assert!(error.contains("z_out buffer length mismatch"), "{error}");
        let error = input
            .whiten(&mut [0.0; 4], &mut vec![0.0; length])
            .unwrap_err();
        assert!(error.contains("g_out buffer length mismatch"), "{error}");
    }
}

#[test]
fn whitening_propagates_innovation_covariance_error() {
    let input = WhiteningInput {
        r: &[0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
        ..valid_input()
    };
    let error = input.whiten(&mut [0.0; 4], &mut [0.0; 4]).unwrap_err();
    assert!(
        error.contains("epoch 0") && error.contains("positive definite"),
        "{error}"
    );
}

#[test]
fn compact_output_cotangents_ignore_padded_seeds() {
    let input = WhiteningInput {
        max_obs_dim: 3,
        n_design_cols: 2,
        obs_dim_by_epoch: &[1, 2],
        y: &[0.0; 6],
        h: &[0.0; 12],
        r: &[
            1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
            1.0,
        ],
        design: &[0.0; 12],
        ..valid_input()
    };
    input.validate().unwrap();
    let z_bar = [2.0, 99.0, 98.0, 3.0, 4.0, 97.0];
    let g_bar = [
        10.0, 11.0, 90.0, 91.0, 92.0, 93.0, 20.0, 21.0, 30.0, 31.0, 94.0, 95.0,
    ];
    let (z_compact_bar, g_compact_bar) = input.compact_output_cotangents(&z_bar, &g_bar).unwrap();
    assert_eq!(z_compact_bar, VecM::from_vec(vec![2.0, 3.0, 4.0]));
    assert_eq!(
        g_compact_bar,
        MatrixMxD::from_row_slice(3, 2, &[10.0, 11.0, 20.0, 21.0, 30.0, 31.0])
    );

    let input_without_design = WhiteningInput {
        n_design_cols: 0,
        design: &[],
        ..input
    };
    input_without_design.validate().unwrap();
    let (z_without_design, g_without_design) = input_without_design
        .compact_output_cotangents(&z_bar, &[])
        .unwrap();
    assert_eq!(z_without_design, z_compact_bar);
    assert_eq!(g_without_design.shape(), (3, 0));
}

#[test]
fn compact_output_cotangents_reject_wrong_seed_lengths() {
    let input = valid_input();
    input.validate().unwrap();
    for length in [3, 5] {
        let error = input
            .compact_output_cotangents(&vec![0.0; length], &[0.0; 4])
            .unwrap_err();
        assert_eq!(
            error,
            format!("z_bar buffer length mismatch: expected 4, got {length}")
        );
        let error = input
            .compact_output_cotangents(&[0.0; 4], &vec![0.0; length])
            .unwrap_err();
        assert_eq!(
            error,
            format!("g_bar buffer length mismatch: expected 4, got {length}")
        );
    }
}

#[test]
fn cotangent_lengths_accept_matching_buffers_including_empty_outputs() {
    let inputs = [
        valid_input(),
        WhiteningInput {
            n_design_cols: 0,
            obs_dim_by_epoch: &[2],
            x0: &[0.0; 3],
            p0: &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            f: &[],
            q: &[],
            b: &[],
            y: &[0.0; 2],
            h: &[0.0; 6],
            r: &[1.0, 0.0, 0.0, 1.0],
            design: &[],
            ..valid_input()
        },
    ];
    for input in inputs {
        input.validate().unwrap();
        let mut buffers = [
            input.x0,
            input.p0,
            input.f,
            input.q,
            input.b,
            input.y,
            input.h,
            input.r,
            input.design,
        ]
        .map(|values| vec![0.0; values.len()]);
        let [
            x0_bar,
            p0_bar,
            f_bar,
            q_bar,
            b_bar,
            y_bar,
            h_bar,
            r_bar,
            design_bar,
        ] = &mut buffers;
        let out = WhiteningCotangents {
            x0_bar,
            p0_bar,
            f_bar,
            q_bar,
            b_bar,
            y_bar,
            h_bar,
            r_bar,
            design_bar,
        };
        out.validate_lengths(&input).unwrap();
    }
}

#[test]
fn cotangent_lengths_report_each_wrong_buffer() {
    let input = valid_input();
    input.validate().unwrap();
    let expected_lengths = [
        ("x0_bar", 2),
        ("p0_bar", 4),
        ("f_bar", 4),
        ("q_bar", 4),
        ("b_bar", 2),
        ("y_bar", 4),
        ("h_bar", 8),
        ("r_bar", 8),
        ("design_bar", 4),
    ];
    for (field, (name, expected)) in expected_lengths.iter().copied().enumerate() {
        for actual in [expected - 1, expected + 1] {
            let mut buffers = expected_lengths.map(|(_, length)| vec![0.0; length]);
            buffers[field].resize(actual, 0.0);
            let [
                x0_bar,
                p0_bar,
                f_bar,
                q_bar,
                b_bar,
                y_bar,
                h_bar,
                r_bar,
                design_bar,
            ] = &mut buffers;
            let out = WhiteningCotangents {
                x0_bar,
                p0_bar,
                f_bar,
                q_bar,
                b_bar,
                y_bar,
                h_bar,
                r_bar,
                design_bar,
            };
            assert_eq!(
                out.validate_lengths(&input).unwrap_err(),
                format!("{name} buffer length mismatch: expected {expected}, got {actual}")
            );
        }
    }
}
