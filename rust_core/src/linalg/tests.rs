use super::*;

#[test]
fn test_spd_solve_vjp_multiple_rhs() {
    let l = MatrixMxM::<f64>::from_row_slice(2, 2, &[2.0, 0.0, 1.0, 3.0]);
    let x = MatrixMxD::<f64>::from_row_slice(2, 3, &[1.0, 2.0, -1.0, 3.0, 4.0, 2.0]);
    let x_bar = MatrixMxD::<f64>::from_row_slice(2, 3, &[12.0, 18.0, 24.0, 42.0, 54.0, 66.0]);
    let expected_s_bar = MatrixMxM::<f64>::from_row_slice(2, 2, &[-2.0, -12.5, -12.5, -44.0]);
    let expected_b_bar = MatrixMxD::<f64>::from_row_slice(2, 3, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

    let (s_bar, b_bar) = solve_spd_f64_vjp(&l, &x, x_bar);

    assert!((s_bar - expected_s_bar).abs().max() < 1e-12);
    assert!((b_bar - expected_b_bar).abs().max() < 1e-12);
}

#[test]
fn test_spd_solve_vjp_zero_columns() {
    let l = MatrixMxM::<f64>::from_row_slice(2, 2, &[2.0, 0.0, 1.0, 3.0]);
    let x = MatrixMxD::<f64>::zeros(2, 0);

    let (s_bar, b_bar) = solve_spd_f64_vjp(&l, &x, MatrixMxD::<f64>::zeros(2, 0));

    assert_eq!(s_bar, MatrixMxM::<f64>::zeros(2, 2));
    assert_eq!(b_bar.shape(), (2, 0));
}

#[test]
fn test_spd_solve_vjp_matches_forward_and_finite_differences() {
    use num_dual::Dual64;

    for (m, k) in [(1, 1), (3, 0), (3, 2), (4, 105), (16, 3), (59, 3)] {
        let a = MatrixMxM::<f64>::from_fn(m, m, |i, j| 0.05 * ((i + 2 * j + 1) as f64).sin());
        let b = MatrixMxD::<f64>::from_fn(m, k, |i, j| ((i + 2 * j + 1) as f64).cos());
        let seed = b.map(|v| 0.2 + v);
        for scale in [1.0, 1e-8] {
            let s = (&a * a.transpose() + MatrixMxM::<f64>::identity(m, m)) * scale;
            let chol = s.clone().cholesky().unwrap();
            let x = chol.solve(&b);
            let (s_bar, b_bar) = solve_spd_f64_vjp(&chol.l(), &x, seed.clone());
            assert!(
                (&s_bar - s_bar.transpose()).norm() <= 1e-12 * (1.0 + s_bar.norm()),
                "covariance cotangent is not symmetric: shape=({m},{k}) scale={scale}"
            );

            for (direction, (vary_s, vary_b)) in [(true, false), (false, true), (true, true)]
                .into_iter()
                .enumerate()
            {
                let ds = MatrixMxM::<f64>::from_fn(m, m, |i, j| {
                    if vary_s {
                        scale * 0.04 * ((i + j + direction + 1) as f64).cos()
                    } else {
                        0.0
                    }
                });
                let db = MatrixMxD::<f64>::from_fn(m, k, |i, j| {
                    if vary_b {
                        0.08 * ((i + 3 * j + direction + 1) as f64).sin()
                    } else {
                        0.0
                    }
                });
                let dual_x = s
                    .zip_map(&ds, Dual64::new)
                    .cholesky()
                    .unwrap()
                    .solve(&b.zip_map(&db, Dual64::new));
                let forward = dual_x.map(|v| v.eps).dot(&seed);
                let reverse = s_bar.dot(&ds) + b_bar.dot(&db);
                assert!(
                    (forward - reverse).abs() <= 2e-10 * (1.0 + forward.abs()),
                    "shape=({m},{k}) scale={scale} direction={direction} forward={forward} reverse={reverse}"
                );

                for h in [1e-4, 1e-5] {
                    let plus = (&s + h * &ds).cholesky().unwrap().solve(&(&b + h * &db));
                    let minus = (&s - h * &ds).cholesky().unwrap().solve(&(&b - h * &db));
                    let finite = (plus - minus).dot(&seed) / (2.0 * h);
                    assert!(
                        (finite - reverse).abs() <= 2e-7 * (1.0 + reverse.abs()),
                        "shape=({m},{k}) scale={scale} direction={direction} h={h} finite={finite} reverse={reverse}"
                    );
                }
            }
        }
    }
}

#[test]
fn test_cholesky_vjp_known_cotangent() {
    let l = MatrixMxM::<f64>::from_row_slice(2, 2, &[2.0, 0.0, 1.0, 3.0]);
    // The upper-triangle seed must not contribute: the forward factor is lower triangular.
    let l_bar = MatrixMxM::<f64>::from_row_slice(2, 2, &[4.0, 99.0, 5.0, 6.0]);
    let expected = MatrixMxM::<f64>::from_row_slice(2, 2, &[5.0 / 8.0, 3.0 / 4.0, 3.0 / 4.0, 1.0]);

    let s_bar = cholesky_f64_vjp(&l, &l_bar);

    assert!(
        (&s_bar - expected).abs().max() < 1e-12,
        "incorrect covariance cotangent: {s_bar:?}"
    );
    // One independent off-diagonal perturbation changes both symmetric entries.
    let ds = MatrixMxM::<f64>::from_row_slice(2, 2, &[0.0, 1.0, 1.0, 0.0]);
    assert!((s_bar.dot(&ds) - 1.5).abs() < 1e-12);
}

#[test]
fn test_cholesky_vjp_matches_forward_and_finite_differences() {
    use num_dual::Dual64;

    for m in [1, 3, 16, 59] {
        let a = MatrixMxM::<f64>::from_fn(m, m, |i, j| 0.05 * ((i + 2 * j + 1) as f64).sin());
        for scale in [1.0_f64, 1e-8] {
            let s = (&a * a.transpose() + MatrixMxM::<f64>::identity(m, m)) * scale;
            let l = s.clone().cholesky().unwrap().l();
            let seed = MatrixMxM::<f64>::from_fn(m, m, |i, j| ((2 * i + j + 1) as f64).cos());
            let s_bar = cholesky_f64_vjp(&l, &seed);
            assert!(
                (&s_bar - s_bar.transpose()).norm() <= 1e-12 * (1.0 + s_bar.norm()),
                "covariance cotangent is not symmetric: m={m} scale={scale}"
            );

            // Check diagonal-only, off-diagonal-only, and joint symmetric perturbations.
            for direction in 0..3 {
                let ds = MatrixMxM::<f64>::from_fn(m, m, |i, j| {
                    let varies = match direction {
                        0 => i == j,
                        1 => i != j,
                        _ => true,
                    };
                    if varies {
                        scale * 0.04 * ((i + j + direction + 1) as f64).cos()
                    } else {
                        0.0
                    }
                });
                let dual_l = s.zip_map(&ds, Dual64::new).cholesky().unwrap().l();
                let forward = dual_l.map(|v| v.eps).dot(&seed);
                let reverse = s_bar.dot(&ds);
                assert!(
                    (forward - reverse).abs() <= 2e-10 * (scale.sqrt() + forward.abs()),
                    "m={m} scale={scale} direction={direction} forward={forward} reverse={reverse}"
                );

                for h in [1e-4, 1e-5] {
                    let plus = (&s + h * &ds).cholesky().unwrap().l();
                    let minus = (&s - h * &ds).cholesky().unwrap().l();
                    let finite = (plus - minus).dot(&seed) / (2.0 * h);
                    assert!(
                        (finite - reverse).abs() <= 2e-7 * (scale.sqrt() + reverse.abs()),
                        "m={m} scale={scale} direction={direction} h={h} finite={finite} reverse={reverse}"
                    );
                }
            }
        }
    }
}

#[test]
fn test_blas_lower_triangular_multiple_rhs() {
    use nalgebra::DMatrix;

    let lmat = DMatrix::<f64>::from_row_slice(2, 2, &[2.0, 0.0, 3.0, 4.0]);
    let mut bmat = DMatrix::<f64>::from_row_slice(2, 3, &[2.0, 4.0, -2.0, 15.0, 22.0, 5.0]);
    let expected_x = DMatrix::<f64>::from_row_slice(2, 3, &[1.0, 2.0, -1.0, 3.0, 4.0, 2.0]);
    solve_lower_triangular_f64_in_place(&lmat, &mut bmat, cblas::Transpose::None);
    assert!(
        (expected_x - bmat).abs().max() < 1e-12,
        "BLAS lower triangular solve did not produce expected result."
    )
}

#[test]
fn test_blas_lower_triangular_three_rows() {
    let lmat =
        MatrixMxM::<f64>::from_row_slice(3, 3, &[2.0, 0.0, 0.0, 3.0, 4.0, 0.0, 1.0, -2.0, 5.0]);
    let mut bmat = MatrixMxD::<f64>::from_row_slice(3, 2, &[2.0, 4.0, 15.0, 22.0, -10.0, 4.0]);
    let expected_x = MatrixMxD::<f64>::from_row_slice(3, 2, &[1.0, 2.0, 3.0, 4.0, -1.0, 2.0]);

    solve_lower_triangular_f64_in_place(&lmat, &mut bmat, cblas::Transpose::None);

    assert!(
        (expected_x - bmat).abs().max() < 1e-12,
        "BLAS lower triangular solve must use the matrix row count as its leading dimensions."
    );
}

#[test]
fn test_blas_lower_triangular_zero_columns() {
    let lmat = MatrixMxM::<f64>::from_row_slice(2, 2, &[2.0, 0.0, 3.0, 4.0]);
    let mut bmat = MatrixMxD::<f64>::zeros(2, 0);

    solve_lower_triangular_f64_in_place(&lmat, &mut bmat, cblas::Transpose::None);

    assert_eq!(bmat.shape(), (2, 0));
}

#[test]
fn test_blas_lower_triangular_dual64_derivative() {
    use num_dual::Dual64;

    let lmat = MatrixMxM::<Dual64>::from_row_slice(
        2,
        2,
        &[
            Dual64::new(2.0, 0.0),
            Dual64::new(0.0, 0.0),
            Dual64::new(3.0, 1.0),
            Dual64::new(4.0, 0.0),
        ],
    );
    let mut bmat =
        MatrixMxD::<Dual64>::from_row_slice(2, 1, &[Dual64::new(2.0, 1.0), Dual64::new(15.0, 0.0)]);
    let reference = lmat.solve_lower_triangular(&bmat).unwrap();

    solve_lower_triangular_dual64_in_place(&lmat, &mut bmat);

    // The factor and RHS both vary: L0 X1 = B1 - L1 X0.
    let expected_re = MatrixMxD::<f64>::from_row_slice(2, 1, &[1.0, 3.0]);
    let expected_eps = MatrixMxD::<f64>::from_row_slice(2, 1, &[0.5, -0.625]);
    let actual_re = bmat.map(|x| x.re);
    let actual_eps = bmat.map(|x| x.eps);
    assert!((&actual_re - expected_re).abs().max() < 1e-12);
    assert!((&actual_eps - expected_eps).abs().max() < 1e-12);
    assert!((actual_re - reference.map(|x| x.re)).abs().max() < 1e-12);
    assert!((actual_eps - reference.map(|x| x.eps)).abs().max() < 1e-12);
}

#[test]
fn test_blas_lower_triangular_vjp_multiple_rhs() {
    let l = MatrixMxM::<f64>::from_row_slice(2, 2, &[2.0, 99.0, 3.0, 4.0]);
    let mut x = MatrixMxD::<f64>::from_row_slice(2, 3, &[2.0, 4.0, -2.0, 15.0, 22.0, 5.0]);
    solve_lower_triangular_f64_in_place(&l, &mut x, cblas::Transpose::None);
    let x_bar = MatrixMxD::<f64>::from_row_slice(2, 3, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

    let (l_bar, b_bar) = solve_lower_triangular_f64_vjp(&l, x.as_view(), x_bar);

    let expected_l_bar = MatrixMxM::<f64>::from_row_slice(2, 2, &[2.0, 0.0, -2.0, -11.0]);
    let expected_b_bar = MatrixMxD::<f64>::from_row_slice(
        2,
        3,
        &[-1.0, -7.0 / 8.0, -3.0 / 4.0, 1.0, 5.0 / 4.0, 3.0 / 2.0],
    );
    assert_eq!(l_bar[(0, 1)], 0.0);
    assert!((l_bar - expected_l_bar).abs().max() < 1e-12);
    assert!((b_bar - expected_b_bar).abs().max() < 1e-12);
}

#[test]
fn test_blas_lower_triangular_vjp_zero_columns() {
    let l = MatrixMxM::<f64>::from_row_slice(2, 2, &[2.0, 99.0, 3.0, 4.0]);
    let x = MatrixMxD::<f64>::zeros(2, 0);
    let x_bar = MatrixMxD::<f64>::zeros(2, 0);

    let (l_bar, b_bar) = solve_lower_triangular_f64_vjp(&l, x.as_view(), x_bar);

    assert_eq!(l_bar, MatrixMxM::<f64>::zeros(2, 2));
    assert_eq!(b_bar.shape(), (2, 0));
}

#[test]
fn test_blas_lower_triangular_vjp_saved_row_view() {
    let l =
        MatrixMxM::<f64>::from_row_slice(3, 3, &[2.0, 99.0, 99.0, 0.3, 1.5, 99.0, -0.2, 0.4, 3.0]);
    for columns in [0, 1, 4, 105] {
        let b = MatrixMxD::from_fn(3, columns, |i, j| ((i + 2 * j + 1) as f64).sin());
        let x = l.solve_lower_triangular(&b).unwrap();
        let seed = MatrixMxD::from_fn(3, columns, |i, j| ((2 * i + j + 1) as f64).cos());
        let (expected_l_bar, expected_b_bar) =
            solve_lower_triangular_f64_vjp(&l, x.as_view(), seed.clone());

        // Epoch rows retain the full sequence's column stride and have a nonzero offset.
        let mut combined_x = MatrixMxD::repeat(8, columns, 999.0);
        combined_x.rows_mut(2, 3).copy_from(&x);
        let x_view = combined_x.rows(2, 3);
        assert_eq!(x_view.shape(), (3, columns));
        assert_eq!(x_view.strides(), (1, 8));

        let (l_bar, b_bar) = solve_lower_triangular_f64_vjp(&l, x_view, seed);
        assert!((&l_bar - &expected_l_bar).norm() <= 1e-12 * (1.0 + expected_l_bar.norm()));
        assert!((&b_bar - &expected_b_bar).norm() <= 1e-12 * (1.0 + expected_b_bar.norm()));
    }
}

#[test]
fn test_blas_lower_triangular_vjp_matches_forward_and_finite_differences() {
    use num_dual::Dual64;

    // Cover empty design, wide RHS matrices, and unused upper-triangle storage.
    for (m, k) in [(1, 1), (3, 0), (3, 2), (4, 105), (16, 7), (59, 82)] {
        for scale in [1.0, 1e-4] {
            let l = MatrixMxM::<f64>::from_fn(m, m, |i, j| {
                if i == j {
                    scale * (1.0 + i as f64 / m as f64)
                } else if i > j {
                    scale * 0.03 * ((i + j + 1) as f64).sin()
                } else {
                    99.0
                }
            });
            let b = MatrixMxD::<f64>::from_fn(m, k, |i, j| ((i * 3 + j + 1) as f64).cos());
            let seed = b.map(|v| 0.2 + v);
            let mut x = b.clone();
            BlasSolver::solve_in_place(&l, &mut x).unwrap();
            let (l_bar, b_bar) = solve_lower_triangular_f64_vjp(&l, x.as_view(), seed.clone());
            for j in 0..m {
                for i in 0..j {
                    assert_eq!(l_bar[(i, j)], 0.0);
                }
            }

            // Test factor-only, RHS-only, and joint perturbations independently.
            for (direction, (vary_l, vary_b)) in [(true, false), (false, true), (true, true)]
                .into_iter()
                .enumerate()
            {
                let dl = MatrixMxM::<f64>::from_fn(m, m, |i, j| {
                    if vary_l {
                        scale * 0.07 * ((i + 2 * j + direction + 1) as f64).cos()
                    } else {
                        0.0
                    }
                });
                let db = MatrixMxD::<f64>::from_fn(m, k, |i, j| {
                    if vary_b {
                        0.08 * ((i + 3 * j + direction + 1) as f64).sin()
                    } else {
                        0.0
                    }
                });
                let dual_l = l.zip_map(&dl, Dual64::new);
                let mut dual_b = b.zip_map(&db, Dual64::new);
                NalgebraSolver::solve_in_place(&dual_l, &mut dual_b).unwrap();
                let forward = dual_b.map(|v| v.eps).dot(&seed);
                let reverse = l_bar.dot(&dl) + b_bar.dot(&db);
                assert!(
                    (forward - reverse).abs() <= 2e-10 * (1.0 + forward.abs()),
                    "shape=({m},{k}) scale={scale} direction={direction} forward={forward} reverse={reverse}"
                );

                for h in [1e-4, 1e-5] {
                    let mut plus = &b + h * &db;
                    let mut minus = &b - h * &db;
                    BlasSolver::solve_in_place(&(&l + h * &dl), &mut plus).unwrap();
                    BlasSolver::solve_in_place(&(&l - h * &dl), &mut minus).unwrap();
                    // Difference before contraction to reduce cancellation for small L.
                    let finite = (plus - minus).dot(&seed) / (2.0 * h);
                    assert!(
                        (finite - reverse).abs() <= 2e-7 * (1.0 + reverse.abs()),
                        "shape=({m},{k}) scale={scale} direction={direction} h={h} finite={finite} reverse={reverse}"
                    );
                }
            }
        }
    }
}
