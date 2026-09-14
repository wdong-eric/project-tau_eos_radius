use crate::kalman::{StateMoments, StateTransition, predict_covariance, predict_state};
use crate::observation::EpochObservation;
use crate::{MatrixMxM, MatrixSxS, VecM, VecS};
use nalgebra::RealField;

/// Materialize the (observation-unconditional) state space observation moments for a sequence of epochs.
pub fn materialize_state_space_observation_moments<T: RealField, const STATE_DIM: usize>(
    x0: &VecS<T, STATE_DIM>,
    p0: &MatrixSxS<T, STATE_DIM>,
    state_transitions: &[StateTransition<T, STATE_DIM>],
    epochs: &[EpochObservation<T, STATE_DIM>],
) -> Result<(VecM<T>, MatrixMxM<T>), String> {
    let n_epochs = epochs.len();
    if n_epochs == 0 {
        return Err("epochs must have a non-zero length".to_string());
    }
    if state_transitions.len() != n_epochs - 1 {
        return Err("state_transitions must satisfy n_transitions = n_epochs - 1".to_string());
    }
    // Compute the cumulative row offsets for each epoch's observations
    let mut row_cum_offsets: Vec<usize> = vec![0; epochs.len() + 1];
    for (i, epoch) in epochs.iter().enumerate() {
        row_cum_offsets[i + 1] = row_cum_offsets[i] + epoch.y.len();
    }

    // Evolve the state moments forward in time
    let mut state_moments: Vec<StateMoments<T, STATE_DIM>> = Vec::with_capacity(n_epochs);
    state_moments.push(StateMoments {
        x: x0.clone(),
        p: p0.clone(),
    });
    for (i, transition) in state_transitions.iter().enumerate() {
        let prev_moments = &state_moments[i];
        state_moments.push(StateMoments {
            x: predict_state(&prev_moments.x, &transition.f, &transition.b),
            p: predict_covariance(&prev_moments.p, &transition.f, &transition.q),
        })
    }

    // fill the observation moments
    let n_total_obs = row_cum_offsets[n_epochs];
    let mut y_mean = VecM::<T>::zeros(n_total_obs);
    let mut y_cov = MatrixMxM::<T>::zeros(n_total_obs, n_total_obs);

    for (i, epoch) in epochs.iter().enumerate() {
        let start = row_cum_offsets[i];
        let m_i = epoch.y.len();
        let moments = &state_moments[i];

        let mean_i = &epoch.h * &moments.x;
        let cov_ii = &epoch.h * &moments.p * &epoch.h.transpose() + &epoch.r;

        y_mean.rows_mut(start, m_i).copy_from(&mean_i);
        y_cov
            .view_mut((start, start), (m_i, m_i))
            .copy_from(&cov_ii);

        let mut state_cov_ji = moments.p.clone();
        for j in (i + 1)..n_epochs {
            state_cov_ji = &state_transitions[j - 1].f * &state_cov_ji;

            let epoch_j = &epochs[j];
            let start_j = row_cum_offsets[j];
            let m_j = epoch_j.y.len();
            let cov_ji = &epoch_j.h * &state_cov_ji * &epoch.h.transpose();

            y_cov
                .view_mut((start_j, start), (m_j, m_i))
                .copy_from(&cov_ji);
            y_cov
                .view_mut((start, start_j), (m_i, m_j))
                .copy_from(&cov_ji.transpose());
        }
    }
    Ok((y_mean, y_cov))
}
