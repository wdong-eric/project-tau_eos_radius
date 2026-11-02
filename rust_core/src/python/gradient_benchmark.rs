//! Benchmark-only scalar objectives over the existing whitening implementation.

use super::{PreparedTwoComponentWhitening, STATE_DIM};
use crate::kalman::{
    KalmanFilter, StateMoments, StateTransition, initial_state_parameter_vjp,
    run_whitening_f64_vjp, state_transition_parameter_vjp,
};
use crate::linalg::{BlasSolver, LowerTriangularSolver, NalgebraSolver};
use crate::observation::EpochObservation;
use crate::state_space_models::two_component;
use crate::{MatrixMxD, MatrixMxM, MatrixViewMxD, VecViewM};
use nalgebra::{Const, RealField, SVector, U1};
use num_dual::{Derivative, Dual64, DualSVec64};
use pyo3::{Py, PyResult, Python, exceptions::PyValueError};
use std::time::Instant;

type ValueGradient = (f64, Vec<f64>);
type Dual5 = DualSVec64<5>;

fn objective<T: RealField>(
    z: VecViewM<'_, T>,
    design: MatrixViewMxD<'_, T>,
    logdet: T,
    weight: f64,
) -> T {
    let c = |x| T::from_f64(x).unwrap();
    let n = z.len() as f64;
    // Mean Gaussian log likelihood, plus a diagnostic design-energy term.
    // The latter keeps every whitened design column and its derivative live.
    c(-0.5 / n)
        * (z.dot(&z)
            + logdet
            + c(n * std::f64::consts::TAU.ln())
            + c(weight) * design.norm_squared())
}

fn rebuild_dynamics<T: RealField>(
    base: &PreparedTwoComponentWhitening,
    parameters: &two_component::TwoComponentParameters<T>,
    transitions: &mut [StateTransition<T, STATE_DIM>],
) -> StateMoments<T, STATE_DIM> {
    let c = |x| T::from_f64(x).unwrap();
    if base.original_coordinates {
        for (transition, dt) in transitions.iter_mut().zip(&base.dts) {
            *transition = two_component::discretize_transition_phic_omgc_omgs(
                &c(*dt),
                parameters,
                &c(base.delta_omgc_dot),
                &c(base.lag),
            );
        }
        two_component::make_initial_state_phic_omgc_omgs(
            &c(base.delta_phic_0),
            &c(base.delta_omgc_0),
            &c(base.lag),
            &c(0.0),
            &parameters.stationary_lag_variance(),
        )
    } else {
        for (transition, dt) in transitions.iter_mut().zip(&base.dts) {
            *transition = two_component::discretize_transition_phic_omgc_xsdlag(
                &c(*dt),
                parameters,
                &c(base.delta_omgc_dot),
            );
        }
        two_component::make_initial_state_phic_omgc_xsdlag(
            &c(base.delta_phic_0),
            &c(base.delta_omgc_0),
            &c(0.0),
            &parameters.x_s(),
            &parameters.stationary_xsdlag_variance(),
        )
    }
}

// Prepared input and transition buffers shared by the forward and reverse benchmarks.
struct GradientData<T: RealField + Copy> {
    epochs: Vec<EpochObservation<T, STATE_DIM>>,
    transitions: Vec<StateTransition<T, STATE_DIM>>,
}

impl<T: RealField + Copy> GradientData<T> {
    fn new(base: &PreparedTwoComponentWhitening) -> Self {
        let c = |x| T::from_f64(x).unwrap();
        Self {
            epochs: base
                .epochs
                .iter()
                .map(|epoch| EpochObservation {
                    y: epoch.y.map(c),
                    h: epoch.h.map(c),
                    r: epoch.r.map(c),
                    design: epoch.design.map(c),
                })
                .collect(),
            transitions: base
                .dts
                .iter()
                .map(|_| StateTransition::identity())
                .collect(),
        }
    }

    fn evaluate<Solver: LowerTriangularSolver<T>>(
        &mut self,
        base: &PreparedTwoComponentWhitening,
        p: [T; 5],
        weight: f64,
    ) -> PyResult<T> {
        let c = |x| T::from_f64(x).unwrap();
        let parameters = two_component::TwoComponentParameters::from_sigma2tot_sigma2cfrac(
            p[0], p[1], p[2], p[3],
        );
        let initial = rebuild_dynamics(base, &parameters, &mut self.transitions);
        for (epoch, original) in self.epochs.iter_mut().zip(&base.r_base) {
            for (entry, original) in epoch.r.iter_mut().zip(original.iter()) {
                *entry = c(*original) * p[4];
            }
        }
        let (z, design, logdet, _) = KalmanFilter { moments: initial }
            .run_whitening::<Solver, false>(&self.epochs, &self.transitions)
            .map_err(PyValueError::new_err)?;
        Ok(objective(z.as_view(), design.as_view(), logdet, weight))
    }
}

impl GradientData<f64> {
    /// Evaluate the objective and its gradient in the parameter coordinates seeded in `p`.
    fn evaluate_reverse(
        &mut self,
        base: &PreparedTwoComponentWhitening,
        p: [Dual5; 5],
        weight: f64,
        dual_transitions: &mut [StateTransition<Dual5, STATE_DIM>],
    ) -> PyResult<ValueGradient> {
        let parameters = two_component::TwoComponentParameters::from_sigma2tot_sigma2cfrac(
            p[0], p[1], p[2], p[3],
        );
        let dual_initial = rebuild_dynamics(base, &parameters, dual_transitions);
        for (transition, dual) in self.transitions.iter_mut().zip(dual_transitions.iter()) {
            *transition = StateTransition::new(
                dual.f.map(|v| v.re),
                dual.q.map(|v| v.re),
                dual.b.map(|v| v.re),
            );
        }
        for (epoch, original) in self.epochs.iter_mut().zip(&base.r_base) {
            for (entry, original) in epoch.r.iter_mut().zip(original.iter()) {
                *entry = *original * p[4].re;
            }
        }
        let filter = KalmanFilter::new(dual_initial.x.map(|v| v.re), dual_initial.p.map(|v| v.re));
        let (z, design, logdet, tapes) = filter
            .run_whitening::<BlasSolver, true>(&self.epochs, &self.transitions)
            .map_err(PyValueError::new_err)?;
        let value = objective(z.as_view(), design.as_view(), logdet, weight);
        let n = z.len() as f64;
        let z_bar = &z * (-1.0 / n);
        let design_bar = &design * (-weight / n);
        let logdet_bar = -0.5 / n;

        let mut gradient = SVector::<f64, 5>::zeros();
        let measurement_gradient = p[4].eps.unwrap_generic(Const::<5>, U1);
        let initial_bar = run_whitening_f64_vjp(
            tapes.expect("recorded whitening must return tapes"),
            &self.epochs,
            &self.transitions,
            z.as_view(),
            design.as_view(),
            z_bar,
            design_bar,
            logdet_bar,
            |i, bar| {
                // Measurement noise contributes at every epoch, including epoch zero.
                gradient += measurement_gradient * bar.r_bar.dot(&base.r_base[i]);
                if i > 0 {
                    gradient += state_transition_parameter_vjp(
                        &dual_transitions[i - 1],
                        &bar.f_bar,
                        &bar.b_bar,
                        &bar.q_bar,
                    );
                }
            },
        );
        gradient +=
            initial_state_parameter_vjp(&dual_initial, &initial_bar.x_bar, &initial_bar.p_bar);
        Ok((value, gradient.as_slice().to_vec()))
    }
}

#[pyo3::pyclass(name = "_PreparedGradientBenchmark", module = "psrspin_core")]
pub(super) struct PreparedGradientBenchmark {
    base: Py<PreparedTwoComponentWhitening>,
    data: GradientData<Dual64>,
    scales: [f64; 5],
    design_weight: f64,
}

impl PreparedGradientBenchmark {
    fn differentiate<Solver: LowerTriangularSolver<Dual64>>(
        &mut self,
        py: Python<'_>,
        point: [f64; 5],
        directions: usize,
    ) -> PyResult<ValueGradient> {
        if directions != 1 && directions != 5 {
            return Err(PyValueError::new_err(
                "benchmark supports one or five directions",
            ));
        }
        let base = self.base.borrow(py);
        let mut value = 0.0;
        let mut gradient = Vec::with_capacity(directions);
        for direction in 0..directions {
            let p = std::array::from_fn(|i| {
                Dual64::new(
                    point[i] * self.scales[i],
                    if i == direction { self.scales[i] } else { 0.0 },
                )
            });
            let result = self.data.evaluate::<Solver>(&base, p, self.design_weight)?;
            value = result.re;
            gradient.push(result.eps);
        }
        Ok((value, gradient))
    }
}

#[pyo3::pymethods]
impl PreparedGradientBenchmark {
    #[new]
    fn new(
        py: Python<'_>,
        base: Py<PreparedTwoComponentWhitening>,
        scales: [f64; 5],
        design_weight: f64,
    ) -> Self {
        let data = GradientData::new(&base.borrow(py));
        Self {
            base,
            data,
            scales,
            design_weight,
        }
    }

    fn value(&mut self, py: Python<'_>, point: [f64; 5]) -> PyResult<f64> {
        let p: [f64; 5] = std::array::from_fn(|i| point[i] * self.scales[i]);
        let mut base = self.base.borrow_mut(py);
        let filter = base.rebuild_dynamics(p[0], p[1], p[2], p[3], p[4])?;
        let (z, design, logdet, _) = filter
            .run_whitening::<BlasSolver, false>(&base.epochs, &base.transitions)
            .map_err(PyValueError::new_err)?;
        Ok(objective(
            z.as_view(),
            design.as_view(),
            logdet,
            self.design_weight,
        ))
    }

    #[pyo3(signature = (point, *, blas=true, directions=5))]
    fn value_and_grad(
        &mut self,
        py: Python<'_>,
        point: [f64; 5],
        blas: bool,
        directions: usize,
    ) -> PyResult<ValueGradient> {
        if blas {
            self.differentiate::<BlasSolver>(py, point, directions)
        } else {
            self.differentiate::<NalgebraSolver>(py, point, directions)
        }
    }

    /// Native duration excludes Python argument extraction and result conversion.
    fn profile_value_and_grad(
        &mut self,
        py: Python<'_>,
        point: [f64; 5],
    ) -> PyResult<(ValueGradient, f64)> {
        let start = Instant::now();
        let result = self.differentiate::<BlasSolver>(py, point, 5)?;
        Ok((result, start.elapsed().as_secs_f64() * 1e3))
    }
}

// Benchmark the vector extension without changing the production backend.
struct VectorBlasSolver;

impl LowerTriangularSolver<Dual5> for VectorBlasSolver {
    fn solve_in_place(l: &MatrixMxM<Dual5>, rhs: &mut MatrixMxD<Dual5>) -> Result<(), String> {
        let (m, k) = rhs.shape();
        if k == 0 {
            return Ok(());
        }
        let l_re = l.map(|x| x.re);
        let mut x_re = rhs.map(|x| x.re);
        BlasSolver::solve_in_place(&l_re, &mut x_re)?;
        // Share the primal solve and pack all tangent right-hand sides into
        // one BLAS call: L X'_d = B'_d - L'_d X, for d = 0,...,4.
        let mut tangent_rhs = MatrixMxD::zeros(m, 5 * k);
        for d in 0..5 {
            let l_eps = l.map_with_location(|i, j, x| {
                if i >= j {
                    x.eps.unwrap_generic(Const::<5>, U1)[d]
                } else {
                    0.0
                }
            });
            let b_eps = rhs.map(|x| x.eps.unwrap_generic(Const::<5>, U1)[d]);
            tangent_rhs
                .columns_mut(d * k, k)
                .copy_from(&(b_eps - l_eps * &x_re));
        }
        BlasSolver::solve_in_place(&l_re, &mut tangent_rhs)?;
        for j in 0..k {
            for i in 0..m {
                rhs[(i, j)] = Dual5::new(
                    x_re[(i, j)],
                    Derivative::some(SVector::from_fn(|d, _| tangent_rhs[(i, d * k + j)])),
                );
            }
        }
        Ok(())
    }
}

#[pyo3::pyclass(name = "_PreparedVectorGradientBenchmark", module = "psrspin_core")]
pub(super) struct PreparedVectorGradientBenchmark {
    base: Py<PreparedTwoComponentWhitening>,
    data: GradientData<Dual5>,
    scales: [f64; 5],
    design_weight: f64,
}

#[pyo3::pymethods]
impl PreparedVectorGradientBenchmark {
    #[new]
    fn new(
        py: Python<'_>,
        base: Py<PreparedTwoComponentWhitening>,
        scales: [f64; 5],
        design_weight: f64,
    ) -> Self {
        let data = GradientData::new(&base.borrow(py));
        Self {
            base,
            data,
            scales,
            design_weight,
        }
    }

    #[pyo3(signature = (point, *, blas=true))]
    fn value_and_grad(
        &mut self,
        py: Python<'_>,
        point: [f64; 5],
        blas: bool,
    ) -> PyResult<ValueGradient> {
        let p = std::array::from_fn(|i| Dual5::from_re(point[i]).derivative(i) * self.scales[i]);
        let base = self.base.borrow(py);
        let result = if blas {
            self.data
                .evaluate::<VectorBlasSolver>(&base, p, self.design_weight)?
        } else {
            self.data
                .evaluate::<NalgebraSolver>(&base, p, self.design_weight)?
        };
        Ok((
            result.re,
            result
                .eps
                .unwrap_generic(Const::<5>, U1)
                .as_slice()
                .to_vec(),
        ))
    }

    fn profile_value_and_grad(
        &mut self,
        py: Python<'_>,
        point: [f64; 5],
    ) -> PyResult<(ValueGradient, f64)> {
        let start = Instant::now();
        let result = self.value_and_grad(py, point, true)?;
        Ok((result, start.elapsed().as_secs_f64() * 1e3))
    }
}

#[pyo3::pyclass(name = "_PreparedReverseGradientBenchmark", module = "psrspin_core")]
pub(super) struct PreparedReverseGradientBenchmark {
    base: Py<PreparedTwoComponentWhitening>,
    data: GradientData<f64>,
    dual_transitions: Vec<StateTransition<Dual5, STATE_DIM>>,
    scales: [f64; 5],
    design_weight: f64,
}

#[pyo3::pymethods]
impl PreparedReverseGradientBenchmark {
    #[new]
    fn new(
        py: Python<'_>,
        base: Py<PreparedTwoComponentWhitening>,
        scales: [f64; 5],
        design_weight: f64,
    ) -> Self {
        let (data, dual_transitions) = {
            let base = base.borrow(py);
            let data = GradientData::new(&base);
            let dual_transitions = base
                .dts
                .iter()
                .map(|_| StateTransition::identity())
                .collect();
            (data, dual_transitions)
        };
        Self {
            base,
            data,
            dual_transitions,
            scales,
            design_weight,
        }
    }

    fn value_and_grad(&mut self, py: Python<'_>, point: [f64; 5]) -> PyResult<ValueGradient> {
        let p = std::array::from_fn(|i| Dual5::from_re(point[i]).derivative(i) * self.scales[i]);
        let base = self.base.borrow(py);
        self.data
            .evaluate_reverse(&base, p, self.design_weight, &mut self.dual_transitions)
    }

    /// Native duration includes seeding and tape cleanup, but excludes Python conversions.
    fn profile_value_and_grad(
        &mut self,
        py: Python<'_>,
        point: [f64; 5],
    ) -> PyResult<(ValueGradient, f64)> {
        let start = Instant::now();
        let result = self.value_and_grad(py, point)?;
        Ok((result, start.elapsed().as_secs_f64() * 1e3))
    }
}

#[cfg(test)]
mod tests;
