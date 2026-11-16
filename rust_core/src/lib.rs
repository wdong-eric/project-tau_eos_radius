pub mod kalman;
pub mod likelihood;
pub mod observation;
pub mod reference;
pub mod state_space_models {
    pub mod two_component;
}
pub mod linalg;
pub(crate) mod native_whitening;

use nalgebra::{Const, DMatrix, DVector, Dyn, OMatrix, RowDVector, RowSVector, SMatrix, SVector};
use nalgebra::{DMatrixView, DVectorView};

pub type VecS<T, const S: usize> = SVector<T, S>;
pub type RowVecS<T, const S: usize> = RowSVector<T, S>;
pub type MatrixSxS<T, const S: usize> = SMatrix<T, S, S>;
pub type MatrixSxM<T, const S: usize> = OMatrix<T, Const<S>, Dyn>;
pub type VecM<T> = DVector<T>;
pub type RowVecD<T> = RowDVector<T>;
/// Type alias for an `nalgebra::OMatrix``, used for matrices with shape `m_i × state_dim`.
pub type MatrixMxS<T, const S: usize> = OMatrix<T, Dyn, Const<S>>;
/// Type alias for a `nalgebra::DMatrix`, used for square matrices with shape `m_i × m_i` (e.g., measurement noise covariance).
pub type MatrixMxM<T> = DMatrix<T>;
/// Type alias for a `nalgebra::DMatrix`, used for design matrices with shape `m_i × design_cols`.
pub type MatrixMxD<T> = DMatrix<T>;
/// Type alias for a `nalgebra::DMatrix`, used for the auxiliary design-response state matrix with shape `state_dim × rhs_dim` in the whitening step.
pub type MatrixSxD<T, const S: usize> = OMatrix<T, Const<S>, Dyn>;
/// Type alias for a `nalgebra::DVectorView`, used for views of vectors with shape `m_i`.
pub type VecViewM<'a, T> = DVectorView<'a, T>;
/// Type alias for a `nalgebra::DMatrixView`, used for views of matrices with shape `m_i × design_cols`.
pub type MatrixViewMxD<'a, T> = DMatrixView<'a, T>;

#[cfg(feature = "python")]
mod python;

#[cfg(target_os = "macos")]
extern crate blas_src as _;

#[cfg(target_os = "linux")]
extern crate openblas_src as _;
