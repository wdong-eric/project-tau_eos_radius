//! Compare complete KF and dense whitening evaluations on a synthetic sequence.
//!
//! From the repository root:
//! cargo run --release --manifest-path rust_core/Cargo.toml --example benchmark_whitening
//! Append `-- 1 16 64 256` to choose epoch counts. Each epoch has two observations
//! and two design columns; all three latent states participate in the dynamics.
//!
//! Fixed input preparation and numerical checks are outside timing. Each dense
//! evaluation rebuilds observation moments, factors the covariance, whitens the
//! residual and design, and computes the log determinant. KF starts from the
//! initial state on every evaluation. Both routes allocate and drop their outputs
//! inside the timer. These are f64 CPU kernel timings, not full likelihood or
//! gradient timings, and the synthetic dynamics are not the production model.

use clap::Parser;
use nalgebra::{dmatrix, matrix, vector};
use psrspin_core::kalman::{KalmanFilter, StateTransition};
use psrspin_core::linalg::BlasSolver;
use psrspin_core::observation::EpochObservation;
use psrspin_core::reference::materialize_state_space_observation_moments;
use psrspin_core::{MatrixMxD, MatrixMxS, MatrixSxS, VecM, VecS};
use std::hint::black_box;
use std::num::NonZeroUsize;
use std::time::{Duration, Instant};

const STATE_DIM: usize = 3;
const OBS_PER_EPOCH: usize = 2;
const DESIGN_COLS: usize = 2;
const WARMUPS: usize = 3;
const SAMPLES: usize = 9;
const MIN_BATCH_TIME: Duration = Duration::from_millis(20);

type WhiteningOutput = (VecM<f64>, MatrixMxD<f64>, f64);

#[derive(Parser)]
#[command(
    about = "Compare complete KF and dense whitening evaluations on a synthetic sequence",
    after_help = "Usage: cargo run --release --manifest-path rust_core/Cargo.toml \
             --example benchmark_whitening -- [EPOCHS ...]\n\n\
             Default epoch counts: 1 4 16 64 256 512\n\
             Fixed geometry: 3 states, 2 observations per epoch, 2 design columns.\n\
             CSV output reports median microseconds per complete evaluation.\n\
             Dense/KF > 1 means KF is faster. Input setup is excluded; dense\n\
             moments and Cholesky are rebuilt on every evaluation."
)]
struct Args {
    /// Positive epoch counts to benchmark
    #[arg(value_name = "EPOCHS", default_values = ["1", "4", "16", "64", "256", "512"])]
    epoch_counts: Vec<NonZeroUsize>,
}

struct BenchmarkInputs {
    x0: VecS<f64, STATE_DIM>,
    p0: MatrixSxS<f64, STATE_DIM>,
    epochs: Vec<EpochObservation<f64, STATE_DIM>>,
    transitions: Vec<StateTransition<f64, STATE_DIM>>,
    y: VecM<f64>,
    design: MatrixMxD<f64>,
}

fn make_inputs(n_epochs: usize) -> Result<BenchmarkInputs, String> {
    let x0 = vector![1.0, -2.0, 0.5];
    let p0 = matrix![
        2.0, 0.3, 0.1;
        0.3, 1.0, 0.2;
        0.1, 0.2, 0.75;
    ];

    // Stable, coupled dynamics keep the covariance bounded as n_epochs grows.
    let f = matrix![
        0.9, 0.1, 0.0;
        0.0, 0.8, 0.1;
        0.0, 0.0, 0.7;
    ];
    let q = matrix![
        0.2,  0.05, 0.01;
        0.05, 0.1,  0.02;
        0.01, 0.02, 0.08;
    ];
    let b = vector![0.25, -0.1, 0.05];

    // H = [[1, 0, 0.25], [0.5, 1, -0.5]]; from_vec takes columns in order.
    let h = MatrixMxS::<f64, STATE_DIM>::from_vec(vec![1.0, 0.5, 0.0, 1.0, 0.25, -0.5]);
    let r = dmatrix![0.4, 0.1; 0.1, 0.3];
    let n_obs = OBS_PER_EPOCH * n_epochs;
    let y = VecM::<f64>::from_fn(n_obs, |row, _| (0.1 * row as f64).sin());
    let design = MatrixMxD::<f64>::from_fn(n_obs, DESIGN_COLS, |row, col| {
        if col == 0 {
            1.0
        } else {
            row as f64 / n_obs as f64
        }
    });

    let mut epochs: Vec<EpochObservation<f64, STATE_DIM>> = Vec::with_capacity(n_epochs);
    for i in 0..n_epochs {
        let start = OBS_PER_EPOCH * i;
        epochs.push(EpochObservation::new(
            y.rows(start, OBS_PER_EPOCH).into_owned(),
            h.clone(),
            r.clone(),
            design.rows(start, OBS_PER_EPOCH).into_owned(),
        )?);
    }
    let transitions = (1..n_epochs)
        .map(|_| StateTransition::new(f, q, b))
        .collect();

    Ok(BenchmarkInputs {
        x0,
        p0,
        epochs,
        transitions,
        y,
        design,
    })
}

fn whiten_kf(inputs: &BenchmarkInputs) -> Result<WhiteningOutput, String> {
    KalmanFilter::new(inputs.x0, inputs.p0)
        .run_whitening_rowwise::<BlasSolver, false>(&inputs.epochs, &inputs.transitions)
        .map(|(z, design, logdet, _)| (z, design, logdet))
}

fn whiten_dense(inputs: &BenchmarkInputs) -> Result<WhiteningOutput, String> {
    let (mean, covariance) = materialize_state_space_observation_moments(
        &inputs.x0,
        &inputs.p0,
        &inputs.transitions,
        &inputs.epochs,
    )?;
    let chol = covariance
        .cholesky()
        .ok_or("Dense observation covariance is not positive definite")?;
    let logdet = chol.ln_determinant();
    let l = chol.l();
    let z = l
        .solve_lower_triangular(&(&inputs.y - mean))
        .ok_or("Dense residual whitening failed")?;
    let design = l
        .solve_lower_triangular(&inputs.design)
        .ok_or("Dense design whitening failed")?;
    Ok((z, design, logdet))
}

/// Verify the numerical contract before timing and report maximum absolute errors.
fn check_agreement(kf: &WhiteningOutput, dense: &WhiteningOutput) -> Result<[f64; 3], String> {
    if kf.0.shape() != dense.0.shape() || kf.1.shape() != dense.1.shape() {
        return Err("KF and dense output shapes differ".to_string());
    }
    let mut errors = [0.0_f64; 3];
    for (i, (name, left, right)) in [
        ("z", kf.0.as_slice(), dense.0.as_slice()),
        ("design", kf.1.as_slice(), dense.1.as_slice()),
        (
            "logdet",
            std::slice::from_ref(&kf.2),
            std::slice::from_ref(&dense.2),
        ),
    ]
    .into_iter()
    .enumerate()
    {
        for (&a, &b) in left.iter().zip(right) {
            let error = (a - b).abs();
            let tolerance = 1e-10 + 1e-10 * a.abs().max(b.abs());
            if !a.is_finite() || !b.is_finite() || error > tolerance {
                return Err(format!(
                    "{name} mismatch: KF={a}, dense={b}, tolerance={tolerance}"
                ));
            }
            errors[i] = errors[i].max(error);
        }
    }
    Ok(errors)
}

fn time_batch(
    evaluate: &mut impl FnMut() -> Result<WhiteningOutput, String>,
    repeats: usize,
) -> Result<Duration, String> {
    let start = Instant::now();
    for _ in 0..repeats {
        drop(black_box(evaluate()?));
    }
    Ok(start.elapsed())
}

/// Calibrate each route separately so small problems exceed timer resolution.
fn batch_repeats(
    evaluate: &mut impl FnMut() -> Result<WhiteningOutput, String>,
) -> Result<usize, String> {
    let mut repeats = 1;
    while time_batch(evaluate, repeats)? < MIN_BATCH_TIME {
        repeats *= 2;
    }
    Ok(repeats)
}

fn main() -> Result<(), String> {
    let args = Args::parse();
    if cfg!(debug_assertions) {
        return Err("Run the benchmark with --release for optimized timings".to_string());
    }

    println!(
        "# Synthetic f64 CPU whitening: states={STATE_DIM}, observations/epoch={OBS_PER_EPOCH}, \
         design_columns={DESIGN_COLS}, target={}-{}",
        std::env::consts::ARCH,
        std::env::consts::OS
    );
    println!(
        "# Median us/evaluation; warmups={WARMUPS}, batches={SAMPLES}, \
         calibration_target_ms={}; fixed setup excluded, dense moments rebuilt",
        MIN_BATCH_TIME.as_millis()
    );
    println!(
        "epochs,n_obs,kf_us,dense_us,dense_over_kf,kf_batch_repeats,dense_batch_repeats,\
         z_max_abs_error,design_max_abs_error,logdet_abs_error"
    );

    for n_epochs in args.epoch_counts {
        let n_epochs = n_epochs.get();
        let inputs = make_inputs(n_epochs)?;
        let errors = check_agreement(&whiten_kf(&inputs)?, &whiten_dense(&inputs)?)
            .map_err(|error| format!("{n_epochs} epochs: {error}"))?;
        let mut run_kf = || whiten_kf(black_box(&inputs));
        let mut run_dense = || whiten_dense(black_box(&inputs));
        for _ in 0..WARMUPS {
            drop(black_box(run_kf()?));
            drop(black_box(run_dense()?));
        }
        let kf_repeats = batch_repeats(&mut run_kf)?;
        let dense_repeats = batch_repeats(&mut run_dense)?;
        let mut kf_samples = [0.0; SAMPLES];
        let mut dense_samples = [0.0; SAMPLES];
        for sample in 0..SAMPLES {
            // Alternate the route order to reduce systematic ordering effects.
            let (kf_time, dense_time) = if sample % 2 == 0 {
                (
                    time_batch(&mut run_kf, kf_repeats)?,
                    time_batch(&mut run_dense, dense_repeats)?,
                )
            } else {
                let dense_time = time_batch(&mut run_dense, dense_repeats)?;
                (time_batch(&mut run_kf, kf_repeats)?, dense_time)
            };
            kf_samples[sample] = kf_time.as_secs_f64() / kf_repeats as f64;
            dense_samples[sample] = dense_time.as_secs_f64() / dense_repeats as f64;
        }
        kf_samples.sort_by(f64::total_cmp);
        dense_samples.sort_by(f64::total_cmp);
        let kf_seconds = kf_samples[SAMPLES / 2];
        let dense_seconds = dense_samples[SAMPLES / 2];
        println!(
            "{n_epochs},{},{:.3},{:.3},{:.3},{kf_repeats},{dense_repeats},{:.3e},{:.3e},{:.3e}",
            inputs.y.len(),
            kf_seconds * 1e6,
            dense_seconds * 1e6,
            dense_seconds / kf_seconds,
            errors[0],
            errors[1],
            errors[2],
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_epoch_counts() {
        let defaults = Args::try_parse_from(["benchmark_whitening"]).unwrap();
        assert_eq!(
            defaults
                .epoch_counts
                .into_iter()
                .map(NonZeroUsize::get)
                .collect::<Vec<_>>(),
            [1, 4, 16, 64, 256, 512]
        );
        let custom = Args::try_parse_from(["benchmark_whitening", "2", "8"]).unwrap();
        assert_eq!(
            custom
                .epoch_counts
                .into_iter()
                .map(NonZeroUsize::get)
                .collect::<Vec<_>>(),
            [2, 8]
        );
        for invalid in ["0", "-1", "abc", "--unknown"] {
            assert!(Args::try_parse_from(["benchmark_whitening", invalid]).is_err());
        }
        for help in ["-h", "--help"] {
            assert_eq!(
                Args::try_parse_from(["benchmark_whitening", help])
                    .err()
                    .unwrap()
                    .kind(),
                clap::error::ErrorKind::DisplayHelp
            );
        }
    }
}
