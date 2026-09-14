use crate::VecM;
use nalgebra::{Cholesky, Dyn};
use std::f64::consts::TAU; // 2pi

/// Compute the log-likelihood of a vector given its covariance.
pub fn log_likelihood(vector: &VecM<f64>, chol_cov: &Cholesky<f64, Dyn>) -> f64 {
    // Compute the log-likelihood of the vector (e.g., innovation) given the covariance S.
    // The likelihood is given by:
    // L = (2π)^(-n/2) * |S|^(-1/2) * exp(-0.5 * innov^T S^-1 innov)
    let n_i = vector.len() as f64;
    let log_det_cov = chol_cov.ln_determinant();
    let mahalanobis_distance_squared = vector.dot(&chol_cov.solve(vector));
    -0.5 * (n_i * TAU.ln() + log_det_cov + mahalanobis_distance_squared)
}
