use crate::observation::EpochObservation;
use crate::{MatrixMxD, MatrixMxM, MatrixMxS, MatrixSxD, MatrixSxM, MatrixSxS, VecM, VecS};
use nalgebra::{Cholesky, Dyn, RealField, Scalar};

#[derive(Debug)]
/// Mean and covariance of the latent state at one epoch.
///
/// At initialization, these could be the prior moments at the first observation epoch.
pub struct StateMoments<T: Scalar, const STATE_DIM: usize> {
    /// State mean, shape `STATE_DIM × 1`.
    pub(crate) x: VecS<T, STATE_DIM>,
    /// State covariance, shape `STATE_DIM × STATE_DIM`.
    pub(crate) p: MatrixSxS<T, STATE_DIM>,
}

/// State transition model for one epoch.
pub struct StateTransition<T: Scalar, const STATE_DIM: usize> {
    /// transition matrix: state_dim × state_dim
    pub(crate) f: MatrixSxS<T, STATE_DIM>,
    /// process noise covariance: state_dim × state_dim
    pub(crate) q: MatrixSxS<T, STATE_DIM>,
    /// deterministic drive: state_dim × 1
    pub(crate) b: VecS<T, STATE_DIM>,
}

impl<T: RealField, const STATE_DIM: usize> StateTransition<T, STATE_DIM> {
    pub fn new(
        f: MatrixSxS<T, STATE_DIM>,
        q: MatrixSxS<T, STATE_DIM>,
        b: VecS<T, STATE_DIM>,
    ) -> Self {
        Self { f, q, b }
    }

    /// Create a state transition with identity transition, zero process noise, and zero deterministic drive.
    pub fn identity() -> Self {
        Self {
            f: MatrixSxS::<T, STATE_DIM>::identity(),
            q: MatrixSxS::<T, STATE_DIM>::zeros(),
            b: VecS::<T, STATE_DIM>::zeros(),
        }
    }
}

#[derive(Debug)]
// Storage requires only Scalar.
pub struct KalmanFilter<T: Scalar, const STATE_DIM: usize> {
    // State vector x (state_dim, 1)
    pub moments: StateMoments<T, STATE_DIM>,
}

// Numerical methods require additional capabilities.
impl<T: RealField, const STATE_DIM: usize> KalmanFilter<T, STATE_DIM> {
    pub fn new(x: VecS<T, STATE_DIM>, p: MatrixSxS<T, STATE_DIM>) -> Self {
        Self {
            moments: StateMoments { x, p },
        }
    }

    /// Update the state and covariance with a single epoch of observations.
    /// Returns the innovation, Cholesky factorization of the innovation covariance, and the Kalman gain.
    pub fn step_epoch(
        &mut self,
        t_transition: &MatrixSxS<T, STATE_DIM>,
        b_control: &VecS<T, STATE_DIM>,
        q_process_noise: &MatrixSxS<T, STATE_DIM>,
        epoch_obs: &EpochObservation<T, STATE_DIM>,
    ) -> Result<(VecM<T>, Cholesky<T, Dyn>, MatrixSxM<T, STATE_DIM>), String> {
        // Predict
        self.moments.x = predict_state(&self.moments.x, t_transition, b_control);
        self.moments.p = predict_covariance(&self.moments.p, t_transition, q_process_noise);

        // Update preparation
        let innovation = innovation(&self.moments.x, &epoch_obs.y, &epoch_obs.h);
        let s_innovation_cov = innovation_covariance(&self.moments.p, &epoch_obs.h, &epoch_obs.r);
        // S must be symmetric and positive definite.
        let chol_s = s_innovation_cov
            .cholesky()
            .ok_or_else(|| "Innovation covariance S is not positive definite".to_string())?;
        // Kalman gain K = P H^T S^-1: solve S K^T = H P^T for K^T
        let hp_transpose = &epoch_obs.h * &self.moments.p.transpose();
        let k_gain = chol_s.solve(&hp_transpose).transpose();
        // Update state and covariance
        self.moments.x = update_state(&self.moments.x, &k_gain, &innovation);
        self.moments.p = update_covariance(&self.moments.p, &k_gain, &epoch_obs.h, &epoch_obs.r);

        Ok((innovation, chol_s, k_gain))
    }

    /// Initialize the auxiliary design-response state matrix to zeros
    pub fn init_aux_states(n_design: usize) -> MatrixSxD<T, STATE_DIM> {
        MatrixSxD::<T, STATE_DIM>::zeros(n_design)
    }

    /// Perform a single epoch of whitening on the auxiliary states.
    pub fn step_epoch_whitening(
        &mut self,
        aux_states: &MatrixSxD<T, STATE_DIM>,
        epoch_obs: &EpochObservation<T, STATE_DIM>,
        t_transition: &MatrixSxS<T, STATE_DIM>,
        b_control: &VecS<T, STATE_DIM>,
        q_process_noise: &MatrixSxS<T, STATE_DIM>,
    ) -> Result<(MatrixSxD<T, STATE_DIM>, VecM<T>, MatrixMxD<T>, T), String> {
        let (innovation, chol_s, k_gain) =
            self.step_epoch(t_transition, b_control, q_process_noise, epoch_obs)?;
        let logdet_s = chol_s.ln_determinant();

        // Predict the auxiliary state -> form its innovation -> update with the same gain
        let mut aux_states = t_transition * aux_states;
        let aux_innov = &epoch_obs.design - &epoch_obs.h * &aux_states;
        aux_states += &k_gain * &aux_innov;
        // S = L L^T. Whiten by applying L^-1
        let l_chol = chol_s.l();
        let whitened_innovation = l_chol
            .solve_lower_triangular(&innovation)
            .ok_or_else(|| "L^-1 solve for innovation failed")?;
        let whitened_design = l_chol
            .solve_lower_triangular(&aux_innov)
            .ok_or_else(|| "L^-1 solve for auxiliary innovation failed")?;

        Ok((aux_states, whitened_innovation, whitened_design, logdet_s))
    }

    /// Run whitening on a sequence of epochs and transitions.
    pub fn run_whitening(
        mut self,
        epochs: &[EpochObservation<T, STATE_DIM>],
        transitions: &[StateTransition<T, STATE_DIM>],
    ) -> Result<(VecM<T>, MatrixMxD<T>, T), String> {
        if !(epochs.len() > 0) {
            return Err("At least one epoch is required".to_string());
        }
        if epochs.len() - 1 != transitions.len() {
            return Err(format!(
                "Number of transitions must be one less than number of epochs. Got {} transitions for {} epochs",
                transitions.len(),
                epochs.len()
            ));
        }
        // check that all epochs have the same number of design columns
        let n_design = epochs[0].design.ncols();
        for (i, epoch) in epochs.iter().enumerate() {
            if epoch.design.ncols() != n_design {
                return Err(format!(
                    "All epochs must have the same number of design columns. Epoch 0 has {n_design} columns, but epoch {i} has {} columns",
                    epoch.design.ncols()
                ));
            }
        }
        // n_observations = sum of all m_i
        let n_obs: usize = epochs.iter().map(|e| e.y.len()).sum();
        // initialize
        let mut z = VecM::<T>::zeros(n_obs);
        let mut design = MatrixMxD::<T>::zeros(n_obs, n_design);
        let mut aux_states = Self::init_aux_states(n_design);
        let mut logdet_sum = T::zero();

        // prepend transition for the first epoch with identity and zero control and process noise
        let initial_transition = StateTransition::<T, STATE_DIM>::identity();
        let all_transitions = std::iter::once(&initial_transition).chain(transitions.iter());

        let mut row_start = 0;
        for (i, (epoch, transition)) in epochs.iter().zip(all_transitions).enumerate() {
            let (new_aux_states, whitened_innovation, whitened_design_row, logdet_s) = self
                .step_epoch_whitening(
                    &aux_states,
                    epoch,
                    &transition.f,
                    &transition.b,
                    &transition.q,
                )
                .map_err(|err| format!("epoch {i}: {err}"))?;
            let m_i = epoch.y.len();

            z.rows_mut(row_start, m_i).copy_from(&whitened_innovation);
            design
                .rows_mut(row_start, m_i)
                .copy_from(&whitened_design_row);
            row_start += m_i;

            aux_states = new_aux_states;
            logdet_sum += logdet_s;
        }

        Ok((z, design, logdet_sum))
    }
}

/// Propagate the mean state between consecutive observation epochs.
pub(crate) fn predict_state<T: RealField, const STATE_DIM: usize>(
    x: &VecS<T, STATE_DIM>,
    t_transition: &MatrixSxS<T, STATE_DIM>,
    b_control: &VecS<T, STATE_DIM>,
) -> VecS<T, STATE_DIM> {
    // x <- T x + B
    t_transition * x + b_control
}

/// Propagate the covariance between consecutive observation epochs.
pub(crate) fn predict_covariance<T: RealField, const STATE_DIM: usize>(
    p: &MatrixSxS<T, STATE_DIM>,
    t_transition: &MatrixSxS<T, STATE_DIM>,
    q_process_noise: &MatrixSxS<T, STATE_DIM>,
) -> MatrixSxS<T, STATE_DIM> {
    // P <- T P T^T + Q
    t_transition * p * t_transition.transpose() + q_process_noise
}

fn innovation<T: RealField, const STATE_DIM: usize>(
    x: &VecS<T, STATE_DIM>,
    y_obs: &VecM<T>,
    h_measurement: &MatrixMxS<T, STATE_DIM>,
) -> VecM<T> {
    // innov = obs - H x
    y_obs - h_measurement * x
}

fn innovation_covariance<T: RealField, const STATE_DIM: usize>(
    p: &MatrixSxS<T, STATE_DIM>,
    h_measurement: &MatrixMxS<T, STATE_DIM>,
    r_measurement_noise: &MatrixMxM<T>,
) -> MatrixMxM<T> {
    // S = H P H^T + R
    h_measurement * p * h_measurement.transpose() + r_measurement_noise
}

fn update_state<T: RealField, const STATE_DIM: usize>(
    x: &VecS<T, STATE_DIM>,
    k_gain: &MatrixSxM<T, STATE_DIM>,
    innovation: &VecM<T>,
) -> VecS<T, STATE_DIM> {
    // x <- x + K y
    x + k_gain * innovation
}

fn update_covariance<T: RealField, const STATE_DIM: usize>(
    p: &MatrixSxS<T, STATE_DIM>,
    k_gain: &MatrixSxM<T, STATE_DIM>,
    h_measurement: &MatrixMxS<T, STATE_DIM>,
    r_measurement_noise: &MatrixMxM<T>,
) -> MatrixSxS<T, STATE_DIM> {
    // Joseph covariance update:
    // P <- (I - KH) P (I - KH)^T + K R K^T
    // Robust to loss of positive definiteness and symmetry.
    let i_minus_kh = MatrixSxS::<T, STATE_DIM>::identity() - k_gain * h_measurement;
    &i_minus_kh * p * &i_minus_kh.transpose() + k_gain * r_measurement_noise * k_gain.transpose()
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::Const;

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
        let (aux_states, whitened_innovation, whitened_design, logdet_s) = kf
            .step_epoch_whitening(&aux_states, &epoch_obs, &f_transit, &b_drive, &q_process)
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
        let (z, design, logdet_sum) = kf.run_whitening(&[epoch_obs], &[]).unwrap();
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
        let (z_whitened, design_whitened, logdet_sum) =
            kf.run_whitening(&epochs, &state_transitions).unwrap();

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
}
