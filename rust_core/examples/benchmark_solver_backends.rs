//! Matched core controls for design-RHS allocation and triangular-solve backend.
//! Run through scripts/benchmark_solver_backends.py, which supplies the existing
//! benchmark fixtures. Input decoding and validation are outside the timer.

use psrspin_core::kalman::{KalmanFilter, StateTransition};
use psrspin_core::linalg::{BlasSolver, LowerTriangularSolver, NalgebraSolver};
use psrspin_core::observation::EpochObservation;
use psrspin_core::{MatrixMxD, MatrixMxM, MatrixMxS, MatrixSxS, VecM, VecS};
use std::fs::File;
use std::hint::black_box;
use std::io::{BufReader, Read};
use std::time::Instant;

type Output = (VecM<f64>, MatrixMxD<f64>, f64);

struct Inputs {
    x0: VecS<f64, 3>,
    p0: MatrixSxS<f64, 3>,
    transitions: Vec<StateTransition<f64, 3>>,
    epochs: Vec<EpochObservation<f64, 3>>,
}

// Restore the previous allocation pattern while keeping every other filter
// operation identical to the two in-place backends.
struct CopyingNalgebraSolver;
impl LowerTriangularSolver<f64> for CopyingNalgebraSolver {
    fn solve_in_place(l: &MatrixMxM<f64>, rhs: &mut MatrixMxD<f64>) -> Result<(), String> {
        *rhs = l
            .solve_lower_triangular(rhs)
            .ok_or("Lower triangular solve failed")?;
        Ok(())
    }
}

// The Python exporter writes little-endian u64 dimensions and row-major f64
// arrays. These readers are only the benchmark's interchange boundary.
fn read_size(input: &mut impl Read) -> usize {
    let mut bytes = [0; 8];
    input.read_exact(&mut bytes).unwrap();
    usize::try_from(u64::from_le_bytes(bytes)).unwrap()
}

fn read_values(input: &mut impl Read, count: usize) -> Vec<f64> {
    (0..count)
        .map(|_| {
            let mut bytes = [0; 8];
            input.read_exact(&mut bytes).unwrap();
            f64::from_le_bytes(bytes)
        })
        .collect()
}

fn evaluate<Solver: LowerTriangularSolver<f64>>(inputs: &Inputs) -> Output {
    KalmanFilter::new(inputs.x0, inputs.p0)
        .run_whitening_rowwise::<Solver, false>(&inputs.epochs, &inputs.transitions)
        .map(|(z, design, logdet, _)| (z, design, logdet))
        .unwrap()
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let repeat: usize = args[2].parse().unwrap();
    let warmups: usize = args[3].parse().unwrap();
    let mut file = BufReader::new(File::open(&args[1]).unwrap());
    let n_epochs = read_size(&mut file);
    let n_design = read_size(&mut file);
    let x0 = VecS::from_row_slice(&read_values(&mut file, 3));
    let p0 = MatrixSxS::from_row_slice(&read_values(&mut file, 9));
    let transitions = (1..n_epochs)
        .map(|_| {
            let f = MatrixSxS::from_row_slice(&read_values(&mut file, 9));
            let q = MatrixSxS::from_row_slice(&read_values(&mut file, 9));
            let b = VecS::from_row_slice(&read_values(&mut file, 3));
            StateTransition::new(f, q, b)
        })
        .collect();
    let epochs = (0..n_epochs)
        .map(|_| {
            let m = read_size(&mut file);
            let y = VecM::from_row_slice(&read_values(&mut file, m));
            let h = MatrixMxS::from_row_slice(&read_values(&mut file, m * 3));
            let r = MatrixMxM::from_row_slice(m, m, &read_values(&mut file, m * m));
            let d = MatrixMxD::from_row_slice(m, n_design, &read_values(&mut file, m * n_design));
            EpochObservation::new(y, h, r, d).unwrap()
        })
        .collect();
    let inputs = Inputs {
        x0,
        p0,
        transitions,
        epochs,
    };
    let calls: [(&str, fn(&Inputs) -> Output); 3] = [
        ("nalgebra_copying", evaluate::<CopyingNalgebraSolver>),
        ("nalgebra_in_place", evaluate::<NalgebraSolver>),
        ("blas_in_place", evaluate::<BlasSolver>),
    ];
    let reference = evaluate::<NalgebraSolver>(&inputs);
    for (_, call) in &calls {
        let actual = call(&inputs);
        assert_eq!(actual.0.shape(), reference.0.shape());
        assert_eq!(actual.1.shape(), reference.1.shape());
        for (a, b) in actual
            .0
            .iter()
            .chain(actual.1.iter())
            .chain([&actual.2])
            .zip(
                reference
                    .0
                    .iter()
                    .chain(reference.1.iter())
                    .chain([&reference.2]),
            )
        {
            assert!((a - b).abs() <= 1e-10 + 1e-10 * b.abs());
        }
    }
    drop(reference);
    for _ in 0..warmups {
        for (_, call) in &calls {
            drop(black_box(call(black_box(&inputs))));
        }
    }
    // Rotate execution order. Save samples before printing so terminal I/O does
    // not sit between the timed calls. Output allocation and disposal are timed.
    let mut samples = vec![Vec::with_capacity(repeat); calls.len()];
    for i in 0..repeat {
        for offset in 0..calls.len() {
            let index = (i + offset) % calls.len();
            let start = Instant::now();
            drop(black_box((calls[index].1)(black_box(&inputs))));
            samples[index].push(start.elapsed().as_secs_f64() * 1e3);
        }
    }
    println!("backend,sample,elapsed_ms");
    for (index, (name, _)) in calls.iter().enumerate() {
        for (sample, elapsed) in samples[index].iter().enumerate() {
            println!("{name},{sample},{elapsed:.9}");
        }
    }
}
