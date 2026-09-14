use crate::{MatrixMxD, MatrixMxM, MatrixMxS, VecM};
use nalgebra::Scalar;

pub struct EpochObservation<T: Scalar, const STATE_DIM: usize> {
    /// Observations: m_i × 1
    pub(crate) y: VecM<T>,
    /// Observation matrix: m_i × state
    pub(crate) h: MatrixMxS<T, STATE_DIM>,
    /// Observation noise covariance: m_i × m_i
    pub(crate) r: MatrixMxM<T>,
    /// Design matrix: m_i × design_cols
    pub(crate) design: MatrixMxD<T>,
}

impl<T: Scalar, const STATE_DIM: usize> EpochObservation<T, STATE_DIM> {
    pub fn new(
        y: VecM<T>,
        h: MatrixMxS<T, STATE_DIM>,
        r: MatrixMxM<T>,
        design: MatrixMxD<T>,
    ) -> Result<Self, String> {
        let m_i = y.len();
        if !(m_i > 0) {
            return Err("y in each epoch must have at least one observation".to_string());
        }
        if h.nrows() != m_i {
            return Err(format!(
                "h must have the same number of rows as y. Expected {m_i}, got {} for h",
                h.nrows()
            ));
        }
        if r.shape() != (m_i, m_i) {
            return Err(format!(
                "r must be a square matrix with the same number of rows as y. Expected ({m_i}x{m_i}), got {:?} for r",
                r.shape()
            ));
        }
        if design.nrows() != m_i {
            return Err(format!(
                "design rows must align with y. Expected {m_i}, got {} for design",
                design.nrows()
            ));
        }

        Ok(Self { y, h, r, design })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_epoch_observation_creation() {
        let y = VecM::<f64>::from_vec(vec![1.0, 2.0, 3.0]);
        let h = MatrixMxS::<f64, 2>::from_vec(vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
        let r = MatrixMxM::<f64>::from_vec(3, 3, vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
        // accept zero design columns
        let design = MatrixMxD::<f64>::from_vec(3, 0, vec![]);
        let _ = EpochObservation::<f64, 2>::new(y.clone(), h.clone(), r, design.clone()).unwrap();
        // reject nonsquare r
        let r_invalid = MatrixMxM::<f64>::from_vec(3, 2, vec![1.0, 0.0, 0.0, 1.0, 0.0, 1.0]);
        let result =
            EpochObservation::<f64, 2>::new(y.clone(), h.clone(), r_invalid, design.clone());
        assert!(result.is_err());
    }
}
