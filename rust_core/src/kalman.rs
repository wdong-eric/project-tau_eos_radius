use crate::linalg::{
    LowerTriangularSolver, cholesky_f64_vjp, solve_lower_triangular_f64_vjp, solve_spd_f64_vjp,
};
use crate::observation::EpochObservation;
use crate::{
    MatrixMxD, MatrixMxM, MatrixMxS, MatrixSxD, MatrixSxM, MatrixSxS, MatrixViewMxD, VecM, VecS,
    VecViewM,
};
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

pub struct EpochTape<T: Scalar, const STATE_DIM: usize> {
    pub(crate) moments_before: StateMoments<T, STATE_DIM>,
    pub(crate) aux_before: MatrixSxD<T, STATE_DIM>,
    pub(crate) x_pred: VecS<T, STATE_DIM>,
    pub(crate) p_pred: MatrixSxS<T, STATE_DIM>,
    pub(crate) innovation: VecM<T>,
    pub(crate) aux_innov: MatrixMxD<T>,
    pub(crate) l_chol: MatrixMxM<T>,
    pub(crate) k_gain: MatrixSxM<T, STATE_DIM>,
}

pub(crate) struct StateCotangent<const STATE_DIM: usize> {
    pub(crate) x_bar: VecS<f64, STATE_DIM>,
    pub(crate) p_bar: MatrixSxS<f64, STATE_DIM>,
    pub(crate) aux_bar: MatrixSxD<f64, STATE_DIM>,
}

pub(crate) struct EpochCotangent<const STATE_DIM: usize> {
    pub(crate) state_before_bar: StateCotangent<STATE_DIM>,
    pub(crate) f_bar: MatrixSxS<f64, STATE_DIM>,
    pub(crate) b_bar: VecS<f64, STATE_DIM>,
    pub(crate) q_bar: MatrixSxS<f64, STATE_DIM>,
    pub(crate) r_bar: MatrixMxM<f64>,
    pub(crate) design_bar: MatrixMxD<f64>,
    pub(crate) y_bar: VecM<f64>,
    pub(crate) h_bar: MatrixMxS<f64, STATE_DIM>,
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
    /// Returns the innovation, Cholesky factorization of the innovation covariance, the Kalman gain, and the predicted covariance.
    pub fn step_epoch(
        &mut self,
        f_transition: &MatrixSxS<T, STATE_DIM>,
        b_drive: &VecS<T, STATE_DIM>,
        q_process_noise: &MatrixSxS<T, STATE_DIM>,
        epoch_obs: &EpochObservation<T, STATE_DIM>,
    ) -> Result<
        (
            VecM<T>,
            Cholesky<T, Dyn>,
            MatrixSxM<T, STATE_DIM>,
            MatrixSxS<T, STATE_DIM>,
        ),
        String,
    > {
        // Predict
        self.moments.x = predict_state(&self.moments.x, f_transition, b_drive);
        self.moments.p = predict_covariance(&self.moments.p, f_transition, q_process_noise);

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
        let p_updated = update_covariance(&self.moments.p, &k_gain, &epoch_obs.h, &epoch_obs.r);
        let p_pred = std::mem::replace(&mut self.moments.p, p_updated);

        Ok((innovation, chol_s, k_gain, p_pred))
    }

    /// Initialize the auxiliary design-response state matrix to zeros
    pub fn init_aux_states(n_design: usize) -> MatrixSxD<T, STATE_DIM> {
        MatrixSxD::<T, STATE_DIM>::zeros(n_design)
    }

    /// Perform a single epoch of whitening on the auxiliary states.
    pub fn step_epoch_whitening<Solver: LowerTriangularSolver<T>, const RECORD: bool>(
        &mut self,
        aux_states: &MatrixSxD<T, STATE_DIM>,
        epoch_obs: &EpochObservation<T, STATE_DIM>,
        f_transition: &MatrixSxS<T, STATE_DIM>,
        b_drive: &VecS<T, STATE_DIM>,
        q_process_noise: &MatrixSxS<T, STATE_DIM>,
    ) -> Result<
        (
            MatrixSxD<T, STATE_DIM>,
            VecM<T>,
            MatrixMxD<T>,
            T,
            Option<EpochTape<T, STATE_DIM>>,
        ),
        String,
    > {
        let moments_before = RECORD.then(|| StateMoments {
            x: self.moments.x.clone(),
            p: self.moments.p.clone(),
        });
        let (innovation, chol_s, k_gain, p_pred) =
            self.step_epoch(f_transition, b_drive, q_process_noise, epoch_obs)?;
        let logdet_s = chol_s.ln_determinant();

        // Predict the auxiliary state -> form its innovation -> update with the same gain
        let aux_states_pred = f_transition * aux_states;
        let aux_innov = &epoch_obs.design - &epoch_obs.h * &aux_states_pred;
        let aux_states_update = &aux_states_pred + &k_gain * &aux_innov;

        // S = L L^T. Whiten by applying L^-1
        let l_chol = chol_s.l();
        let whitened_innovation = l_chol
            .solve_lower_triangular(&innovation)
            .ok_or_else(|| "L^-1 solve for innovation failed")?;

        let (mut whitened_design, saved_inputs) = match moments_before {
            Some(moments_before) => (aux_innov.clone(), Some((moments_before, aux_innov))),
            None => (aux_innov, None),
        };
        Solver::solve_in_place(&l_chol, &mut whitened_design)?;
        let tape = saved_inputs.map(|input| {
            let x_pred = predict_state(&input.0.x, f_transition, b_drive);
            EpochTape {
                moments_before: input.0,
                aux_before: aux_states.clone(),
                x_pred: x_pred,
                p_pred,
                innovation,
                aux_innov: input.1,
                l_chol,
                k_gain,
            }
        });

        Ok((
            aux_states_update,
            whitened_innovation,
            whitened_design,
            logdet_s,
            tape,
        ))
    }

    /// Run whitening on a sequence of epochs and transitions.
    pub fn run_whitening<Solver: LowerTriangularSolver<T>, const RECORD: bool>(
        mut self,
        epochs: &[EpochObservation<T, STATE_DIM>],
        transitions: &[StateTransition<T, STATE_DIM>],
    ) -> Result<
        (
            VecM<T>,
            MatrixMxD<T>,
            T,
            Option<Vec<EpochTape<T, STATE_DIM>>>,
        ),
        String,
    > {
        let n_design = validate_whitening_inputs(epochs, transitions)?;
        // n_observations = sum of all m_i
        let n_obs: usize = epochs.iter().map(|e| e.y.len()).sum();
        // initialize
        let mut z = VecM::<T>::zeros(n_obs);
        let mut whitened_design = MatrixMxD::<T>::zeros(n_obs, n_design);
        let mut aux_states = Self::init_aux_states(n_design);
        let mut logdet_sum = T::zero();
        let mut tapes = RECORD.then(|| Vec::with_capacity(epochs.len()));

        // prepend transition for the first epoch with identity and zero control and process noise
        let initial_transition = StateTransition::<T, STATE_DIM>::identity();
        let all_transitions = std::iter::once(&initial_transition).chain(transitions.iter());

        let mut row_start = 0;
        for (i, (epoch, transition)) in epochs.iter().zip(all_transitions).enumerate() {
            let (new_aux_states, whitened_innovation, whitened_design_row, logdet_s, epoch_tape) =
                self.step_epoch_whitening::<Solver, RECORD>(
                    &aux_states,
                    epoch,
                    &transition.f,
                    &transition.b,
                    &transition.q,
                )
                .map_err(|err| format!("epoch {i}: {err}"))?;
            let m_i = epoch.y.len();

            z.rows_mut(row_start, m_i).copy_from(&whitened_innovation);
            whitened_design
                .rows_mut(row_start, m_i)
                .copy_from(&whitened_design_row);
            row_start += m_i;

            aux_states = new_aux_states;
            logdet_sum += logdet_s;
            if let Some(recorded) = &mut tapes {
                recorded.push(epoch_tape.expect("recorded whitening must return an epoch tape"));
            }
        }

        Ok((z, whitened_design, logdet_sum, tapes))
    }
}

/// Validate the sequence layout shared by ordinary and prepared whitening.
pub(crate) fn validate_whitening_inputs<T: Scalar, const STATE_DIM: usize>(
    epochs: &[EpochObservation<T, STATE_DIM>],
    transitions: &[StateTransition<T, STATE_DIM>],
) -> Result<usize, String> {
    if epochs.is_empty() {
        return Err("At least one epoch is required".to_string());
    }
    if epochs.len() - 1 != transitions.len() {
        return Err(format!(
            "Number of transitions must be one less than number of epochs. Got {} transitions for {} epochs",
            transitions.len(),
            epochs.len()
        ));
    }
    let n_design = epochs[0].design.ncols();
    for (i, epoch) in epochs.iter().enumerate() {
        if epoch.design.ncols() != n_design {
            return Err(format!(
                "All epochs must have the same number of design columns. Epoch 0 has {n_design} columns, but epoch {i} has {} columns",
                epoch.design.ncols()
            ));
        }
    }
    Ok(n_design)
}

pub(crate) fn state_transition_parameter_vjp<const STATE_DIM: usize, const PARAM_DIM: usize>(
    transition: &StateTransition<num_dual::DualSVec64<PARAM_DIM>, STATE_DIM>,
    f_bar: &MatrixSxS<f64, STATE_DIM>,
    b_bar: &VecS<f64, STATE_DIM>,
    q_bar: &MatrixSxS<f64, STATE_DIM>,
) -> VecS<f64, PARAM_DIM> {
    let mut transition_gradient = VecS::<f64, PARAM_DIM>::zeros();

    let entries = transition
        .f
        .iter()
        .zip(f_bar.iter())
        .chain(transition.b.iter().zip(b_bar.iter()))
        .chain(transition.q.iter().zip(q_bar.iter()));
    for (value, &bar) in entries {
        let derivatives = value
            .eps
            .unwrap_generic(nalgebra::Const::<PARAM_DIM>, nalgebra::Const::<1>);
        transition_gradient += derivatives * bar;
    }
    transition_gradient
}

pub(crate) fn initial_state_parameter_vjp<const STATE_DIM: usize, const PARAM_DIM: usize>(
    initial: &StateMoments<num_dual::DualSVec64<PARAM_DIM>, STATE_DIM>,
    x_bar: &VecS<f64, STATE_DIM>,
    p_bar: &MatrixSxS<f64, STATE_DIM>,
) -> VecS<f64, PARAM_DIM> {
    let mut initial_gradient = VecS::<f64, PARAM_DIM>::zeros();

    let entries = initial
        .x
        .iter()
        .zip(x_bar.iter())
        .chain(initial.p.iter().zip(p_bar.iter()));
    for (value, &bar) in entries {
        let derivatives = value
            .eps
            .unwrap_generic(nalgebra::Const::<PARAM_DIM>, nalgebra::Const::<1>);
        initial_gradient += derivatives * bar;
    }
    initial_gradient
}

/// Pull back the concatenated whitening outputs and summed log determinant.
///
/// Tapes, saved outputs, observations, and transitions must belong to the same
/// successful recorded forward evaluation, with model inputs unchanged. Output
/// cotangents follow the saved outputs' row and column order; the final updated
/// state has no output seed.
///
/// Consumes the tapes and calls the accumulator in reverse epoch order, including
/// epoch zero. Its identity transition is fixed, but its measurement covariance
/// still contributes. Returns the initial mean, covariance, and auxiliary-state
/// cotangents.
pub(crate) fn run_whitening_f64_vjp<const STATE_DIM: usize>(
    tapes: Vec<EpochTape<f64, STATE_DIM>>,
    epochs: &[EpochObservation<f64, STATE_DIM>],
    transitions: &[StateTransition<f64, STATE_DIM>],
    whitened_innovation: VecViewM<'_, f64>,
    whitened_design: MatrixViewMxD<'_, f64>,
    whitened_innovation_bar: VecM<f64>,
    whitened_design_bar: MatrixMxD<f64>,
    logdet_bar: f64,
    mut acc_epoch_cotangent: impl FnMut(usize, &EpochCotangent<STATE_DIM>),
) -> StateCotangent<STATE_DIM> {
    let n_design = whitened_design.ncols();
    // The final updated state is unused by the likelihood, so its cotangent starts at zero
    let mut state_bar = StateCotangent {
        x_bar: VecS::<f64, STATE_DIM>::zeros(),
        p_bar: MatrixSxS::<f64, STATE_DIM>::zeros(),
        aux_bar: MatrixSxD::<f64, STATE_DIM>::zeros(n_design),
    };
    let mut row_end = whitened_innovation.len();
    let initial_transition = StateTransition::<f64, STATE_DIM>::identity();

    for (i, tape) in tapes.into_iter().enumerate().rev() {
        let row_start = row_end - epochs[i].y.len();
        let f_transition = if i == 0 {
            &initial_transition.f
        } else {
            &transitions[i - 1].f
        };
        let epoch_bar = step_epoch_whitening_f64_vjp(
            tape,
            &epochs[i],
            f_transition,
            state_bar,
            whitened_innovation.rows(row_start, row_end - row_start),
            whitened_design.rows(row_start, row_end - row_start),
            whitened_innovation_bar
                .rows(row_start, row_end - row_start)
                .into_owned(),
            whitened_design_bar
                .rows(row_start, row_end - row_start)
                .into_owned(),
            logdet_bar,
        );
        acc_epoch_cotangent(i, &epoch_bar);
        state_bar = epoch_bar.state_before_bar;
        row_end = row_start;
    }
    state_bar
}

pub(crate) fn step_epoch_whitening_f64_vjp<const STATE_DIM: usize>(
    tape: EpochTape<f64, STATE_DIM>,
    epoch_obs: &EpochObservation<f64, STATE_DIM>,
    f_transition: &MatrixSxS<f64, STATE_DIM>,
    updated_bar: StateCotangent<STATE_DIM>,
    whitened_innovation: VecViewM<'_, f64>,
    whitened_design: MatrixViewMxD<'_, f64>,
    whitened_innovation_bar: VecM<f64>,
    whitened_design_bar: MatrixMxD<f64>,
    logdet_bar: f64,
) -> EpochCotangent<STATE_DIM> {
    let (p_pred_bar_covupdate, k_gain_bar_covupdate, r_bar_covupdate, h_bar_covupdate) =
        update_covariance_f64_vjp(
            &tape.p_pred,
            &tape.k_gain,
            &epoch_obs.h,
            &epoch_obs.r,
            &updated_bar.p_bar,
        );
    let (s_bar_whitening, innov_bar_whitening, aux_innov_bar_whitening) = whitening_outputs_f64_vjp(
        &tape.l_chol,
        whitened_innovation,
        whitened_design,
        whitened_innovation_bar,
        whitened_design_bar,
        logdet_bar,
    );
    let k_gain_bar_meanupdate = &updated_bar.x_bar * tape.innovation.transpose();
    let k_gain_bar_auxupdate = &updated_bar.aux_bar * tape.aux_innov.transpose();
    let innov_bar_meanupdate = tape.k_gain.transpose() * &updated_bar.x_bar;
    let aux_innov_bar_auxupdate = tape.k_gain.transpose() * &updated_bar.aux_bar;

    let k_gain_bar = k_gain_bar_covupdate + (k_gain_bar_meanupdate + k_gain_bar_auxupdate);
    let innov_bar = innov_bar_whitening + innov_bar_meanupdate;
    let aux_innov_bar = aux_innov_bar_whitening + aux_innov_bar_auxupdate;

    let (p_pred_bar_gain, s_bar_gain, h_bar_gain) = kalman_gain_f64_vjp(
        &tape.l_chol,
        &tape.k_gain,
        &epoch_obs.h,
        &tape.p_pred,
        k_gain_bar,
    );
    let s_bar = s_bar_whitening + s_bar_gain;

    // reverse S = H P_pred H^T + R
    let p_pred_bar_innovcov = epoch_obs.h.transpose() * &s_bar * &epoch_obs.h;
    let h_bar_innovcov = &s_bar * &epoch_obs.h * tape.p_pred.transpose()
        + s_bar.transpose() * &epoch_obs.h * &tape.p_pred;
    let r_bar = r_bar_covupdate + s_bar;

    // v = y - H x_pred
    let x_pred_bar_innov = -(epoch_obs.h.transpose() * &innov_bar);
    let h_bar_innov = -(&innov_bar * tape.x_pred.transpose());
    let x_pred_bar = updated_bar.x_bar + x_pred_bar_innov;
    let (x_before_bar, f_bar_state, b_bar) =
        predict_state_f64_vjp(&tape.moments_before.x, f_transition, x_pred_bar);

    // aux_innov = design - H aux_pred
    let aux_pred = f_transition * &tape.aux_before;
    let aux_pred_bar = updated_bar.aux_bar - epoch_obs.h.transpose() * &aux_innov_bar;
    let h_bar_auxinnov = -(&aux_innov_bar * aux_pred.transpose());

    let p_pred_bar = p_pred_bar_covupdate + p_pred_bar_gain + p_pred_bar_innovcov;
    // only the symmetric part contributes to covariance perturbations
    let p_pred_bar = (p_pred_bar + p_pred_bar.transpose()) * 0.5;
    let (p_before_bar, f_bar_cov, q_bar) =
        predict_covariance_f64_vjp(&tape.moments_before.p, f_transition, p_pred_bar);

    // F affects the mean, auxiliary states, and F P_before F^T
    let f_bar = f_bar_state + &aux_pred_bar * tape.aux_before.transpose() + f_bar_cov;
    // accumulate h_bar
    let h_bar = h_bar_covupdate + h_bar_gain + h_bar_innov + h_bar_innovcov + h_bar_auxinnov;

    EpochCotangent {
        state_before_bar: StateCotangent {
            x_bar: x_before_bar,
            p_bar: p_before_bar,
            aux_bar: f_transition.transpose() * aux_pred_bar,
        },
        f_bar,
        b_bar,
        q_bar,
        r_bar,
        design_bar: aux_innov_bar,
        y_bar: innov_bar,
        h_bar,
    }
}

/// Propagate the mean state between consecutive observation epochs.
pub(crate) fn predict_state<T: RealField, const STATE_DIM: usize>(
    x: &VecS<T, STATE_DIM>,
    f_transition: &MatrixSxS<T, STATE_DIM>,
    b_drive: &VecS<T, STATE_DIM>,
) -> VecS<T, STATE_DIM> {
    // x <- T x + B
    f_transition * x + b_drive
}

fn predict_state_f64_vjp<const STATE_DIM: usize>(
    x_before: &VecS<f64, STATE_DIM>,
    f_transition: &MatrixSxS<f64, STATE_DIM>,
    x_pred_bar: VecS<f64, STATE_DIM>,
) -> (
    VecS<f64, STATE_DIM>,
    MatrixSxS<f64, STATE_DIM>,
    VecS<f64, STATE_DIM>,
) {
    let x_before_bar = f_transition.transpose() * &x_pred_bar;
    let f_bar_state = x_pred_bar * x_before.transpose();
    let b_bar = x_pred_bar;
    (x_before_bar, f_bar_state, b_bar)
}

/// Propagate the covariance between consecutive observation epochs.
pub(crate) fn predict_covariance<T: RealField, const STATE_DIM: usize>(
    p: &MatrixSxS<T, STATE_DIM>,
    f_transition: &MatrixSxS<T, STATE_DIM>,
    q_process_noise: &MatrixSxS<T, STATE_DIM>,
) -> MatrixSxS<T, STATE_DIM> {
    // P <- T P T^T + Q
    f_transition * p * f_transition.transpose() + q_process_noise
}

fn predict_covariance_f64_vjp<const STATE_DIM: usize>(
    p_before: &MatrixSxS<f64, STATE_DIM>,
    f_transition: &MatrixSxS<f64, STATE_DIM>,
    p_pred_bar: MatrixSxS<f64, STATE_DIM>,
) -> (
    MatrixSxS<f64, STATE_DIM>,
    MatrixSxS<f64, STATE_DIM>,
    MatrixSxS<f64, STATE_DIM>,
) {
    let p_before_bar = f_transition.transpose() * &p_pred_bar * f_transition;
    let f_bar_cov = &p_pred_bar * f_transition * p_before.transpose()
        + &p_pred_bar.transpose() * f_transition * p_before;
    let q_bar = p_pred_bar;
    (p_before_bar, f_bar_cov, q_bar)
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

fn kalman_gain_f64_vjp<const STATE_DIM: usize>(
    l_chol: &MatrixMxM<f64>,
    k_gain: &MatrixSxM<f64, STATE_DIM>,
    h_measurement: &MatrixMxS<f64, STATE_DIM>,
    p_pred: &MatrixSxS<f64, STATE_DIM>,
    k_gain_bar: MatrixSxM<f64, STATE_DIM>,
) -> (
    MatrixSxS<f64, STATE_DIM>,
    MatrixMxM<f64>,
    MatrixMxS<f64, STATE_DIM>,
) {
    // K^T = S^{-1} (H P_pred^T)
    let m = k_gain.ncols();
    let kt = k_gain.transpose().reshape_generic(Dyn(m), Dyn(STATE_DIM));
    let kt_bar = k_gain_bar
        .transpose()
        .reshape_generic(Dyn(m), Dyn(STATE_DIM));

    let (s_bar_gain, hp_transpose_bar) = solve_spd_f64_vjp(l_chol, &kt, kt_bar);
    let hp_transpose_bar = hp_transpose_bar.reshape_generic(Dyn(m), nalgebra::Const::<STATE_DIM>);

    let p_pred_bar_gain = hp_transpose_bar.transpose() * h_measurement;
    let h_bar_gain = hp_transpose_bar * p_pred;
    (p_pred_bar_gain, s_bar_gain, h_bar_gain)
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

fn update_covariance_f64_vjp<const STATE_DIM: usize>(
    p_pred: &MatrixSxS<f64, STATE_DIM>,
    k_gain: &MatrixSxM<f64, STATE_DIM>,
    h_measurement: &MatrixMxS<f64, STATE_DIM>,
    r_measurement_noise: &MatrixMxM<f64>,
    p_updated_bar: &MatrixSxS<f64, STATE_DIM>,
) -> (
    MatrixSxS<f64, STATE_DIM>,
    MatrixSxM<f64, STATE_DIM>,
    MatrixMxM<f64>,
    MatrixMxS<f64, STATE_DIM>,
) {
    let i_minus_kh = MatrixSxS::<f64, STATE_DIM>::identity() - k_gain * h_measurement;
    let sym_p_updated_bar = (p_updated_bar + p_updated_bar.transpose()) * 0.5;
    let p_pred_bar = &i_minus_kh.transpose() * &sym_p_updated_bar * &i_minus_kh;
    let r_bar = k_gain.transpose() * &sym_p_updated_bar * k_gain;
    let i_minus_kh_bar = sym_p_updated_bar * i_minus_kh * p_pred.transpose()
        + sym_p_updated_bar.transpose() * i_minus_kh * p_pred;

    let h_bar = -k_gain.transpose() * &i_minus_kh_bar;

    let k_gain_direct_bar = sym_p_updated_bar * k_gain * r_measurement_noise.transpose()
        + sym_p_updated_bar.transpose() * k_gain * r_measurement_noise;
    // i_minus_kh_bar also owes a dependency to k_gain
    let k_gain_bar = k_gain_direct_bar - i_minus_kh_bar * h_measurement.transpose();

    (p_pred_bar, k_gain_bar, r_bar, h_bar)
}

fn whitening_outputs_f64_vjp(
    l_chol: &MatrixMxM<f64>,
    whitened_innovation: VecViewM<'_, f64>,
    whitened_design: MatrixViewMxD<'_, f64>,
    whitened_innovation_bar: VecM<f64>,
    whitened_design_bar: MatrixMxD<f64>,
    logdet_bar: f64,
) -> (MatrixMxM<f64>, VecM<f64>, MatrixMxD<f64>) {
    let m = whitened_innovation.len();
    let z_bar_rhs = whitened_innovation_bar.reshape_generic(Dyn(m), Dyn(1));

    let (l_bar_innov, innov_bar) =
        solve_lower_triangular_f64_vjp(l_chol, whitened_innovation.as_view(), z_bar_rhs);
    let (l_bar_design, aux_innov_bar) =
        solve_lower_triangular_f64_vjp(l_chol, whitened_design, whitened_design_bar);
    let mut l_bar = l_bar_innov + l_bar_design;
    for i in 0..m {
        l_bar[(i, i)] += 2.0 * logdet_bar / l_chol[(i, i)];
    }

    let s_bar = cholesky_f64_vjp(l_chol, &l_bar);
    let innov_bar = innov_bar.reshape_generic(Dyn(m), nalgebra::Const::<1>);

    (s_bar, innov_bar, aux_innov_bar)
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod vjp_tests;
