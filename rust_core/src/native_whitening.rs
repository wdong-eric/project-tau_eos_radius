pub(crate) mod ffi;
use crate::kalman::{KalmanFilter, StateTransition, run_whitening_f64_vjp};
use crate::linalg::BlasSolver;
use crate::observation::EpochObservation;
use crate::{MatrixMxD, MatrixMxM, MatrixMxS, MatrixSxS, VecM, VecS};

/// Borrowed buffers for native innovation whitening.
///
/// Let `E = obs_dim_by_epoch.len()`, `S = x0.len()`, `M = max_obs_dim`,
/// and `D = n_design_cols`. Floating-point buffers use C-order layout
/// (last axis contiguous), with the following logical shapes:
///
/// | Fields | Shape |
/// | --- | --- |
/// | `x0`, `p0` | `(S,)`, `(S, S)` |
/// | `f`, `q`, `b` | `(E - 1, S, S)`, `(E - 1, S, S)`, `(E - 1, S)` |
/// | `y`, `h`, `r` | `(E, M)`, `(E, M, S)`, `(E, M, M)` |
/// | `design` | `(E, M, D)`; `D = 0` is allowed |
///
/// Each epoch's leading `obs_dim_by_epoch[i]` channels are realized observations,
/// with `1 <= obs_dim_by_epoch[i] <= M`. Remaining channels are fixed inert
/// padding: zero `y`, `h`, and `design` rows, unit diagonal entries in `r`, and
/// zero covariance with every other channel. Padding is not an independent
/// differentiable input.
///
/// `x0` and `p0` are prior state moments at the first observation epoch, which
/// has no initial propagation. Transition `i` advances epoch `i` to `i + 1`
/// with mean `f[i] * x + b[i]` and process covariance `q[i]`.
///
/// These are caller requirements; constructing this view does not validate
/// buffer lengths, counts, covariances, or padding. Conversion to nalgebra must
/// preserve logical indices rather than assume the same storage layout.
pub(crate) struct WhiteningInput<'a> {
    pub(crate) max_obs_dim: usize,
    pub(crate) n_design_cols: usize,
    pub(crate) obs_dim_by_epoch: &'a [i64],
    pub(crate) x0: &'a [f64],
    pub(crate) p0: &'a [f64],
    pub(crate) f: &'a [f64],
    pub(crate) q: &'a [f64],
    pub(crate) b: &'a [f64],
    pub(crate) y: &'a [f64],
    pub(crate) h: &'a [f64],
    pub(crate) r: &'a [f64],
    pub(crate) design: &'a [f64],
}

pub(crate) struct WhiteningCotangents<'a> {
    pub(crate) x0_bar: &'a mut [f64],
    pub(crate) p0_bar: &'a mut [f64],
    pub(crate) f_bar: &'a mut [f64],
    pub(crate) q_bar: &'a mut [f64],
    pub(crate) b_bar: &'a mut [f64],
    pub(crate) y_bar: &'a mut [f64],
    pub(crate) h_bar: &'a mut [f64],
    pub(crate) r_bar: &'a mut [f64],
    pub(crate) design_bar: &'a mut [f64],
}

impl WhiteningCotangents<'_> {
    fn validate_lengths(&self, input: &WhiteningInput<'_>) -> Result<(), String> {
        let lengths = [
            ("x0_bar", self.x0_bar.len(), input.x0.len()),
            ("p0_bar", self.p0_bar.len(), input.p0.len()),
            ("f_bar", self.f_bar.len(), input.f.len()),
            ("q_bar", self.q_bar.len(), input.q.len()),
            ("b_bar", self.b_bar.len(), input.b.len()),
            ("y_bar", self.y_bar.len(), input.y.len()),
            ("h_bar", self.h_bar.len(), input.h.len()),
            ("r_bar", self.r_bar.len(), input.r.len()),
            ("design_bar", self.design_bar.len(), input.design.len()),
        ];
        for (name, actual, expected) in lengths {
            if actual != expected {
                return Err(format!(
                    "{name} buffer length mismatch: expected {expected}, got {actual}"
                ));
            }
        }
        Ok(())
    }
}

impl WhiteningInput<'_> {
    /// Check supported dimensions and flattened buffer lengths.
    pub(crate) fn validate(&self) -> Result<(), String> {
        let n_epochs = self.obs_dim_by_epoch.len();
        let n_states = self.x0.len();
        if n_epochs == 0 {
            return Err("At least one epoch is required".to_string());
        }
        if !matches!(n_states, 2 | 3) {
            return Err(format!(
                "x0 must have 2 or 3 state dimensions, got {n_states}"
            ));
        }
        if self.max_obs_dim == 0 {
            return Err("max_obs_dim must be positive".to_string());
        }

        let n_transitions = n_epochs - 1;
        let lengths = [
            ("p0", self.p0.len(), n_states * n_states),
            ("f", self.f.len(), n_transitions * n_states * n_states),
            ("q", self.q.len(), n_transitions * n_states * n_states),
            ("b", self.b.len(), n_transitions * n_states),
            ("y", self.y.len(), n_epochs * self.max_obs_dim),
            ("h", self.h.len(), n_epochs * self.max_obs_dim * n_states),
            (
                "r",
                self.r.len(),
                n_epochs * self.max_obs_dim * self.max_obs_dim,
            ),
            (
                "design",
                self.design.len(),
                n_epochs * self.max_obs_dim * self.n_design_cols,
            ),
        ];
        for (name, actual, expected) in lengths {
            if actual != expected {
                return Err(format!(
                    "{name} buffer length mismatch: expected {expected}, got {actual}"
                ));
            }
        }
        for (ep_idx, &raw_count) in self.obs_dim_by_epoch.iter().enumerate() {
            let count = usize::try_from(raw_count).map_err(|_| {
                format!(
                    "epoch {ep_idx}: observation count {raw_count} cannot be represented as usize"
                )
            })?;
            if !(1..=self.max_obs_dim).contains(&count) {
                return Err(format!(
                    "epoch {ep_idx}: observation count must be between 1 and {}, got {count}",
                    self.max_obs_dim
                ));
            }
        }
        Ok(())
    }

    fn epoch<const STATE_DIM: usize>(
        &self,
        epoch_idx: usize,
    ) -> Result<EpochObservation<f64, STATE_DIM>, String> {
        let e = epoch_idx;
        let n_obs = self.obs_dim_by_epoch[e] as usize;

        let y = VecM::from_fn(n_obs, |i, _| self.y[e * self.max_obs_dim + i]);
        let h = MatrixMxS::<f64, STATE_DIM>::from_fn(n_obs, |i, j| {
            self.h[(e * self.max_obs_dim + i) * STATE_DIM + j]
        });
        let r = MatrixMxM::from_fn(n_obs, n_obs, |i, j| {
            self.r[(e * self.max_obs_dim + i) * self.max_obs_dim + j]
        });
        let design = MatrixMxD::from_fn(n_obs, self.n_design_cols, |i, j| {
            self.design[(e * self.max_obs_dim + i) * self.n_design_cols + j]
        });

        return EpochObservation::new(y, h, r, design);
    }

    fn make_initial_filter<const STATE_DIM: usize>(&self) -> KalmanFilter<f64, STATE_DIM> {
        let x0 = VecS::<f64, STATE_DIM>::from_column_slice(self.x0);
        let p0 = MatrixSxS::<f64, STATE_DIM>::from_row_slice(self.p0);
        return KalmanFilter::new(x0, p0);
    }

    fn transition<const STATE_DIM: usize>(
        &self,
        transition_idx: usize,
    ) -> StateTransition<f64, STATE_DIM> {
        let matrix_len = STATE_DIM * STATE_DIM;
        let matrix_start = transition_idx * matrix_len;
        let f = MatrixSxS::<f64, STATE_DIM>::from_row_slice(
            &self.f[matrix_start..matrix_start + matrix_len],
        );
        let q = MatrixSxS::<f64, STATE_DIM>::from_row_slice(
            &self.q[matrix_start..matrix_start + matrix_len],
        );
        let b = VecS::<f64, STATE_DIM>::from_column_slice(
            &self.b[transition_idx * STATE_DIM..(transition_idx + 1) * STATE_DIM],
        );
        StateTransition::new(f, q, b)
    }

    fn prepare<const STATE_DIM: usize>(
        &self,
    ) -> Result<
        (
            KalmanFilter<f64, STATE_DIM>,
            Vec<StateTransition<f64, STATE_DIM>>,
            Vec<EpochObservation<f64, STATE_DIM>>,
        ),
        String,
    > {
        let n_epochs = self.obs_dim_by_epoch.len();
        let transitions = (0..n_epochs - 1)
            .map(|t| self.transition(t))
            .collect::<Vec<_>>();
        let epochs = (0..n_epochs)
            .map(|e| self.epoch(e))
            .collect::<Result<Vec<_>, String>>()?;
        Ok((self.make_initial_filter::<STATE_DIM>(), transitions, epochs))
    }

    pub(crate) fn whiten(&self, z_out: &mut [f64], g_out: &mut [f64]) -> Result<f64, String> {
        self.validate()?;
        if z_out.len() != self.y.len() {
            return Err(format!(
                "z_out buffer length mismatch: expected {}, got {}",
                self.y.len(),
                z_out.len()
            ));
        }
        if g_out.len() != self.design.len() {
            return Err(format!(
                "g_out buffer length mismatch: expected {}, got {}",
                self.design.len(),
                g_out.len()
            ));
        }
        match self.x0.len() {
            2 => self.whiten_for_state::<2>(z_out, g_out),
            3 => self.whiten_for_state::<3>(z_out, g_out),
            _ => unreachable!("state dimension was checked by validate"),
        }
    }

    fn whiten_for_state<const STATE_DIM: usize>(
        &self,
        z_out: &mut [f64],
        g_out: &mut [f64],
    ) -> Result<f64, String> {
        let (filter, transitions, epochs) = self.prepare::<STATE_DIM>()?;
        let (z_compact, g_compact, logdet, _) =
            filter.run_whitening::<BlasSolver, false>(&epochs, &transitions)?;
        z_out.fill(0.0);
        g_out.fill(0.0);
        let mut row_start = 0;
        for e in 0..epochs.len() {
            let n_obs = self.obs_dim_by_epoch[e] as usize;
            for i in 0..n_obs {
                let compact_row = row_start + i;
                let padded_row = e * self.max_obs_dim + i;

                z_out[padded_row] = z_compact[compact_row];
                for j in 0..self.n_design_cols {
                    g_out[padded_row * self.n_design_cols + j] = g_compact[(compact_row, j)];
                }
            }
            row_start += n_obs;
        }
        Ok(logdet)
    }

    fn compact_output_cotangents(
        &self,
        z_bar: &[f64],
        g_bar: &[f64],
    ) -> Result<(VecM<f64>, MatrixMxD<f64>), String> {
        if z_bar.len() != self.y.len() {
            return Err(format!(
                "z_bar buffer length mismatch: expected {}, got {}",
                self.y.len(),
                z_bar.len()
            ));
        }
        if g_bar.len() != self.design.len() {
            return Err(format!(
                "g_bar buffer length mismatch: expected {}, got {}",
                self.design.len(),
                g_bar.len()
            ));
        }
        let n_total_obs: usize = self.obs_dim_by_epoch.iter().map(|&c| c as usize).sum();
        let mut z_compact_bar = VecM::<f64>::zeros(n_total_obs);
        let mut g_compact_bar = MatrixMxD::<f64>::zeros(n_total_obs, self.n_design_cols);

        let mut row_start = 0;
        for e in 0..self.obs_dim_by_epoch.len() {
            let n_obs = self.obs_dim_by_epoch[e] as usize;
            for i in 0..n_obs {
                let compact_row = row_start + i;
                let padded_row = e * self.max_obs_dim + i;
                z_compact_bar[compact_row] = z_bar[padded_row];
                for j in 0..self.n_design_cols {
                    g_compact_bar[(compact_row, j)] = g_bar[padded_row * self.n_design_cols + j];
                }
            }
            row_start += n_obs;
        }
        Ok((z_compact_bar, g_compact_bar))
    }

    pub(crate) fn pullback(
        &self,
        z_bar: &[f64],
        g_bar: &[f64],
        logdet_bar: f64,
        out: &mut WhiteningCotangents<'_>,
    ) -> Result<(), String> {
        self.validate()?;
        out.validate_lengths(self)?;
        let (z_compact_bar, g_compact_bar) = self.compact_output_cotangents(z_bar, g_bar)?;

        match self.x0.len() {
            2 => self.pullback_for_state::<2>(z_compact_bar, g_compact_bar, logdet_bar, out),
            3 => self.pullback_for_state::<3>(z_compact_bar, g_compact_bar, logdet_bar, out),
            _ => unreachable!("state dimension was checked by validate"),
        }
    }

    fn pullback_for_state<const STATE_DIM: usize>(
        &self,
        z_compact_bar: VecM<f64>,
        g_compact_bar: MatrixMxD<f64>,
        logdet_bar: f64,
        out: &mut WhiteningCotangents<'_>,
    ) -> Result<(), String> {
        let (filter, transitions, epochs) = self.prepare::<STATE_DIM>()?;
        let (z_compact, g_compact, _, tapes) =
            filter.run_whitening::<BlasSolver, true>(&epochs, &transitions)?;
        out.y_bar.fill(0.0);
        out.h_bar.fill(0.0);
        out.r_bar.fill(0.0);
        out.design_bar.fill(0.0);

        let initial_state_bar = run_whitening_f64_vjp(
            tapes.expect("recorded whitening must have tapes"),
            &epochs,
            &transitions,
            z_compact.as_view(),
            g_compact.as_view(),
            z_compact_bar,
            g_compact_bar,
            logdet_bar,
            |e, bar| {
                let n_obs = self.obs_dim_by_epoch[e] as usize;
                let row_start = e * self.max_obs_dim;
                out.y_bar[row_start..row_start + n_obs].copy_from_slice(bar.y_bar.as_slice());
                for i in 0..n_obs {
                    let padded_row = row_start + i;
                    for j in 0..STATE_DIM {
                        out.h_bar[padded_row * STATE_DIM + j] = bar.h_bar[(i, j)];
                    }
                    for j in 0..n_obs {
                        out.r_bar[padded_row * self.max_obs_dim + j] = bar.r_bar[(i, j)];
                    }
                    for j in 0..self.n_design_cols {
                        out.design_bar[padded_row * self.n_design_cols + j] =
                            bar.design_bar[(i, j)];
                    }
                }
                // epoch zero use a fixed identity transition
                if e > 0 {
                    let t = e - 1;
                    let vec_start = t * STATE_DIM;
                    let mat_start = t * STATE_DIM * STATE_DIM;

                    out.b_bar[vec_start..vec_start + STATE_DIM]
                        .copy_from_slice(bar.b_bar.as_slice());
                    for i in 0..STATE_DIM {
                        for j in 0..STATE_DIM {
                            let idx = mat_start + i * STATE_DIM + j;
                            out.f_bar[idx] = bar.f_bar[(i, j)];
                            out.q_bar[idx] = bar.q_bar[(i, j)];
                        }
                    }
                }
            },
        );
        out.x0_bar
            .copy_from_slice(initial_state_bar.x_bar.as_slice());
        for i in 0..STATE_DIM {
            for j in 0..STATE_DIM {
                out.p0_bar[i * STATE_DIM + j] = initial_state_bar.p_bar[(i, j)];
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod vjp_tests;
