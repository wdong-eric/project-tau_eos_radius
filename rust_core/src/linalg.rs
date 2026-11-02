use crate::{MatrixMxD, MatrixMxM, MatrixViewMxD};
use nalgebra::RealField;

pub trait LowerTriangularSolver<T: RealField> {
    fn solve_in_place(l: &MatrixMxM<T>, rhs: &mut MatrixMxD<T>) -> Result<(), String>;
}
pub struct NalgebraSolver;
pub struct BlasSolver;

impl<T: RealField> LowerTriangularSolver<T> for NalgebraSolver {
    fn solve_in_place(l: &MatrixMxM<T>, rhs: &mut MatrixMxD<T>) -> Result<(), String> {
        let result = l.solve_lower_triangular_mut(rhs);
        match result {
            true => Ok(()),
            false => Err("Lower triangular solve failed".to_string()),
        }
    }
}

impl LowerTriangularSolver<f64> for BlasSolver {
    fn solve_in_place(l: &MatrixMxM<f64>, rhs: &mut MatrixMxD<f64>) -> Result<(), String> {
        solve_lower_triangular_f64_in_place(l, rhs, cblas::Transpose::None);
        Ok(())
    }
}

impl LowerTriangularSolver<num_dual::Dual64> for BlasSolver {
    fn solve_in_place(
        l: &MatrixMxM<num_dual::Dual64>,
        rhs: &mut MatrixMxD<num_dual::Dual64>,
    ) -> Result<(), String> {
        solve_lower_triangular_dual64_in_place(l, rhs);
        Ok(())
    }
}

fn solve_lower_triangular_f64_in_place(
    l: &MatrixMxM<f64>,
    rhs: &mut MatrixMxD<f64>,
    transpose: cblas::Transpose,
) {
    assert_eq!(
        l.shape(),
        (rhs.nrows(), rhs.nrows()),
        "L must be square and have the same number of rows of RHS"
    );
    if rhs.ncols() == 0 || rhs.nrows() == 0 {
        return; // nothing to do
    }

    use cblas::{Diagonal, Layout, Part, Side};
    let m = i32::try_from(rhs.nrows()).expect("RHS rows fit in i32");
    let n = i32::try_from(rhs.ncols()).expect("RHS cols fit in i32");
    // SAFETY: The shape checks establish L as m x m and RHS as m x n.
    // Their owned, disjoint buffers are contiguous and column-major, so both
    // leading dimensions are m. Empty inputs return above, and the dimensions
    // are checked to fit the BLAS integer type.
    unsafe {
        cblas::dtrsm(
            Layout::ColumnMajor,
            Side::Left,
            Part::Lower,
            transpose,
            Diagonal::Generic,
            m,
            n,
            1.0,
            l.as_slice(),
            m,
            rhs.as_mut_slice(),
            m,
        );
    }
}

fn solve_lower_triangular_dual64_in_place(
    l: &MatrixMxM<num_dual::Dual64>,
    rhs: &mut MatrixMxD<num_dual::Dual64>,
) {
    let mut x_re = rhs.map(|x| x.re);
    let mut x_eps = rhs.map(|x| x.eps);
    let l_re = l.map(|x| x.re);
    let l_eps = l.map_with_location(|i, j, x| if i >= j { x.eps } else { 0.0 });

    solve_lower_triangular_f64_in_place(&l_re, &mut x_re, cblas::Transpose::None);
    x_eps = x_eps - &l_eps * &x_re;
    solve_lower_triangular_f64_in_place(&l_re, &mut x_eps, cblas::Transpose::None);
    for i in 0..rhs.nrows() {
        for j in 0..rhs.ncols() {
            rhs[(i, j)] = num_dual::Dual64::new(x_re[(i, j)], x_eps[(i, j)]);
        }
    }
}

/// Pull back `X = L^{-1} B` to `(L_bar, B_bar)` using the Frobenius inner product.
///
/// `l` has shape `m × m`; its stored lower triangle defines the nonsingular
/// factor `L`, and its strict upper triangle is ignored. `x` is the saved
/// `m × k` forward solution for this same factor and the original RHS `B`.
/// `x_bar` has shape `m × k` and contains the scalar objective's gradient with
/// respect to `X`; its owned buffer is reused for `B_bar`.
///
/// Returns `L_bar = -tril(B_bar X^T)` with shape `m × m` and
/// `B_bar = L^{-T} X_bar` with shape `m × k`. The strict upper triangle of
/// `L_bar` is zero. For `k = 0`, `L_bar` is zero and `B_bar` has shape `m × 0`.
pub(crate) fn solve_lower_triangular_f64_vjp(
    l: &MatrixMxM<f64>,
    x: MatrixViewMxD<'_, f64>,
    mut x_bar: MatrixMxD<f64>,
) -> (MatrixMxM<f64>, MatrixMxD<f64>) {
    solve_lower_triangular_f64_in_place(l, &mut x_bar, cblas::Transpose::Ordinary);
    let b_bar = x_bar;
    let mut l_bar = -&b_bar * x.transpose();
    l_bar.fill_upper_triangle(0.0, 1);
    (l_bar, b_bar)
}

pub(crate) fn cholesky_f64_vjp(l: &MatrixMxM<f64>, l_bar: &MatrixMxM<f64>) -> MatrixMxM<f64> {
    let m = l.transpose() * l_bar;
    let mut sym_low_halfdiag_m =
        MatrixMxM::<f64>::from_fn(m.nrows(), m.ncols(), |i, j| 0.5 * m[(i.max(j), i.min(j))]);
    solve_lower_triangular_f64_in_place(l, &mut sym_low_halfdiag_m, cblas::Transpose::Ordinary);
    sym_low_halfdiag_m.transpose_mut();
    solve_lower_triangular_f64_in_place(l, &mut sym_low_halfdiag_m, cblas::Transpose::Ordinary);
    sym_low_halfdiag_m.transpose_mut();
    sym_low_halfdiag_m
}

/// Pullback for symmetric positive definite solves `X = S^{-1} B` where `L` is the Cholesky factor of `S = L L^T`.
/// TO be used in the backward pass through the Kalman gain.
pub(crate) fn solve_spd_f64_vjp(
    l: &MatrixMxM<f64>,
    x: &MatrixMxD<f64>,
    mut x_bar: MatrixMxD<f64>,
) -> (MatrixMxM<f64>, MatrixMxD<f64>) {
    solve_lower_triangular_f64_in_place(l, &mut x_bar, cblas::Transpose::None);
    solve_lower_triangular_f64_in_place(l, &mut x_bar, cblas::Transpose::Ordinary);
    let b_bar = x_bar;
    let product = &b_bar * x.transpose();
    let s_bar = -0.5 * (&product + product.transpose());
    (s_bar, b_bar)
}

#[cfg(test)]
mod tests;
