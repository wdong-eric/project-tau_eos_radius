#[cfg(feature = "ffi")]
mod ffi;
mod gradient_benchmark;
/// Rust native state-space numerical routines.
mod native_whitening;

#[pyo3::pymodule]
mod psrspin_core {
    use pyo3::pymodule;

    #[pymodule_export]
    use super::_profile_whitening;
    #[pymodule_export]
    use super::PreparedTwoComponentWhitening;
    #[pymodule_export]
    use super::PreparedWhitening;
    #[cfg(feature = "ffi")]
    #[pymodule_export]
    use super::ffi::ffi_registrations;
    #[pymodule_export]
    use super::gradient_benchmark::PreparedGradientBenchmark;
    #[pymodule_export]
    use super::gradient_benchmark::PreparedReverseGradientBenchmark;
    #[pymodule_export]
    use super::gradient_benchmark::PreparedVectorGradientBenchmark;
    #[pymodule_export]
    use super::native_whitening::_native_whiten;
    #[pymodule_export]
    use super::native_whitening::_native_whiten_pullback;
    #[pymodule_export]
    use super::run_whitening;
}

use crate::kalman::{KalmanFilter, StateTransition, validate_whitening_inputs};
use crate::linalg::BlasSolver;
use crate::observation::EpochObservation;
use crate::state_space_models::two_component;
use crate::{MatrixMxD, MatrixMxM, MatrixMxS, MatrixSxS, VecM, VecS};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, ToPyArray, ndarray::Array2,
};
use pyo3::{Bound, PyAny, PyResult, Python, exceptions::PyValueError, types::PyAnyMethods};
use std::collections::BTreeMap;
use std::time::Instant;

const STATE_DIM: usize = 3;
type NativeInputs = (
    KalmanFilter<f64, STATE_DIM>,
    Vec<StateTransition<f64, STATE_DIM>>,
    Vec<EpochObservation<f64, STATE_DIM>>,
);
type NativeOutput = (VecM<f64>, MatrixMxD<f64>, f64);
type NumpyOutput<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray2<f64>>, f64);

type NumpyTransition<'py> = (
    PyReadonlyArray2<'py, f64>, // F
    PyReadonlyArray2<'py, f64>, // Q
    PyReadonlyArray1<'py, f64>, // b
);

type NumpyEpoch<'py> = (
    PyReadonlyArray1<'py, f64>, // y
    PyReadonlyArray2<'py, f64>, // H
    PyReadonlyArray2<'py, f64>, // R
    PyReadonlyArray2<'py, f64>, // design
);

fn epoch_from_numpy<const STATE_DIM: usize>(
    y: PyReadonlyArray1<'_, f64>,
    h: PyReadonlyArray2<'_, f64>,
    r: PyReadonlyArray2<'_, f64>,
    design: PyReadonlyArray2<'_, f64>,
) -> PyResult<EpochObservation<f64, STATE_DIM>> {
    let y_view = y.as_array();
    let h_view = h.as_array();
    let r_view = r.as_array();
    let design_view = design.as_array();

    if h_view.ncols() != STATE_DIM {
        return Err(PyValueError::new_err(format!(
            "H matrix must have {STATE_DIM} columns, got {}",
            h_view.ncols()
        )));
    }
    let h_owned = MatrixMxS::<f64, STATE_DIM>::from_fn(h_view.nrows(), |i, j| h_view[[i, j]]);
    let y_owned = VecM::<f64>::from_iterator(y_view.len(), y_view.iter().copied());
    let r_owned = MatrixMxM::<f64>::from_fn(r_view.nrows(), r_view.ncols(), |i, j| r_view[[i, j]]);
    let design_owned =
        MatrixMxD::<f64>::from_fn(design_view.nrows(), design_view.ncols(), |i, j| {
            design_view[[i, j]]
        });
    let epoch = EpochObservation::<f64, STATE_DIM>::new(y_owned, h_owned, r_owned, design_owned)
        .map_err(PyValueError::new_err)?;
    Ok(epoch)
}

fn state_vector_from_numpy<const STATE_DIM: usize>(
    array: PyReadonlyArray1<'_, f64>,
    name: &str,
) -> PyResult<VecS<f64, STATE_DIM>> {
    let array_view = array.as_array();
    if array_view.len() != STATE_DIM {
        return Err(PyValueError::new_err(format!(
            "{name} vector must have length {STATE_DIM}, got {}",
            array_view.len()
        )));
    }
    let vec_owned = VecS::<f64, STATE_DIM>::from_fn(|i, _| array_view[i]);
    Ok(vec_owned)
}

fn state_matrix_from_numpy<const STATE_DIM: usize>(
    array: PyReadonlyArray2<'_, f64>,
    name: &str,
) -> PyResult<MatrixSxS<f64, STATE_DIM>> {
    let array_view = array.as_array();
    if array_view.dim() != (STATE_DIM, STATE_DIM) {
        return Err(PyValueError::new_err(format!(
            "{name} matrix must have shape ({STATE_DIM}, {STATE_DIM}), got {:?}",
            array_view.dim()
        )));
    }
    let mat_owned = MatrixSxS::<f64, STATE_DIM>::from_fn(|i, j| array_view[[i, j]]);
    Ok(mat_owned)
}

fn copy_inputs_from_numpy<'py>(
    x0: PyReadonlyArray1<'_, f64>,
    p0: PyReadonlyArray2<'_, f64>,
    transitions: Vec<Bound<'py, PyAny>>,
    epochs: Vec<Bound<'py, PyAny>>,
) -> PyResult<NativeInputs> {
    let mut transitions_owned: Vec<StateTransition<f64, STATE_DIM>> =
        Vec::with_capacity(transitions.len());
    // Keep borrows local to each item: collecting all shared-buffer views first
    // makes rust-numpy's overlap bookkeeping quadratic in the epoch count.
    for transition in transitions {
        let (f, q, b) = transition.extract::<NumpyTransition<'py>>()?;
        let f_owned = state_matrix_from_numpy::<STATE_DIM>(f, "F")?;
        let q_owned = state_matrix_from_numpy::<STATE_DIM>(q, "Q")?;
        let b_owned = state_vector_from_numpy::<STATE_DIM>(b, "b")?;
        transitions_owned.push(StateTransition::new(f_owned, q_owned, b_owned));
    }
    let epochs_owned = copy_epochs_from_numpy(epochs)?;
    let x0_owned = state_vector_from_numpy::<STATE_DIM>(x0, "x0")?;
    let p0_owned = state_matrix_from_numpy::<STATE_DIM>(p0, "p0")?;
    let kf = KalmanFilter::<f64, STATE_DIM>::new(x0_owned, p0_owned);
    Ok((kf, transitions_owned, epochs_owned))
}

fn copy_epochs_from_numpy<'py>(
    epochs: Vec<Bound<'py, PyAny>>,
) -> PyResult<Vec<EpochObservation<f64, STATE_DIM>>> {
    epochs
        .into_iter()
        .map(|epoch| {
            let (y, h, r, design) = epoch.extract::<NumpyEpoch<'py>>()?;
            epoch_from_numpy::<STATE_DIM>(y, h, r, design)
        })
        .collect()
}

fn output_to_numpy<'py>(py: Python<'py>, output: NativeOutput) -> NumpyOutput<'py> {
    let (z_rust, whitened_design_rust, logdet) = output;
    let z_py = z_rust.as_slice().to_pyarray(py);
    let whitened_design_py = Array2::from_shape_fn(whitened_design_rust.shape(), |(i, j)| {
        whitened_design_rust[(i, j)]
    })
    .into_pyarray(py);
    (z_py, whitened_design_py, logdet)
}

#[pyo3::pyfunction]
fn run_whitening<'py>(
    py: Python<'py>,
    x0: PyReadonlyArray1<'_, f64>,
    p0: PyReadonlyArray2<'_, f64>,
    transitions: Vec<Bound<'py, PyAny>>,
    epochs: Vec<Bound<'py, PyAny>>,
) -> PyResult<NumpyOutput<'py>> {
    let (kf, transitions_owned, epochs_owned) =
        copy_inputs_from_numpy(x0, p0, transitions, epochs)?;
    let output = kf
        .run_whitening::<BlasSolver, false>(&epochs_owned, &transitions_owned)
        .map(|(z, design, logdet, _)| (z, design, logdet))
        .map_err(PyValueError::new_err)?;
    Ok(output_to_numpy(py, output))
}

/// Owned inputs for repeated covariance-only evaluations with three states.
///
/// Construction copies fixed inputs and retains the original P0/Q/R templates.
/// Runs supply complete covariances or two template multipliers, with a fresh filter.
/// Rebuild this object whenever any fixed input or epoch layout changes.
#[pyo3::pyclass(module = "psrspin_core")]
struct PreparedWhitening {
    x0: VecS<f64, STATE_DIM>,
    transitions: Vec<StateTransition<f64, STATE_DIM>>,
    epochs: Vec<EpochObservation<f64, STATE_DIM>>,
    p0_base: MatrixSxS<f64, STATE_DIM>,
    q_base: Vec<MatrixSxS<f64, STATE_DIM>>,
    r_base: Vec<MatrixMxM<f64>>,
}

impl PreparedWhitening {
    fn scale_covariances(
        &mut self,
        process_scale: f64,
        measurement_scale: f64,
    ) -> PyResult<KalmanFilter<f64, STATE_DIM>> {
        for (name, scale) in [
            ("process_scale", process_scale),
            ("measurement_scale", measurement_scale),
        ] {
            if !(scale.is_finite() && scale >= 0.0) {
                return Err(PyValueError::new_err(format!(
                    "{name} must be finite and nonnegative"
                )));
            }
        }
        // Always scale the original templates, never the previous evaluation.
        for (transition, base) in self.transitions.iter_mut().zip(&self.q_base) {
            transition.q = base * process_scale;
        }
        for (epoch, base) in self.epochs.iter_mut().zip(&self.r_base) {
            for (value, original) in epoch.r.iter_mut().zip(base.iter()) {
                *value = original * measurement_scale;
            }
        }
        Ok(KalmanFilter::new(self.x0, self.p0_base * process_scale))
    }

    fn copy_covariances<'py>(
        &mut self,
        p0: PyReadonlyArray2<'_, f64>,
        q: Vec<Bound<'py, PyAny>>,
        r: Vec<Bound<'py, PyAny>>,
    ) -> PyResult<KalmanFilter<f64, STATE_DIM>> {
        if q.len() != self.transitions.len() || r.len() != self.epochs.len() {
            return Err(PyValueError::new_err(format!(
                "Expected {} Q matrices and {} R matrices, got {} and {}",
                self.transitions.len(),
                self.epochs.len(),
                q.len(),
                r.len()
            )));
        }
        let p0 = state_matrix_from_numpy::<STATE_DIM>(p0, "p0")?;
        // Each guard is released before borrowing the next shared-buffer view.
        for (transition, array) in self.transitions.iter_mut().zip(q) {
            transition.q = state_matrix_from_numpy::<STATE_DIM>(array.extract()?, "Q")?;
        }
        for (i, (epoch, array)) in self.epochs.iter_mut().zip(r).enumerate() {
            let array = array.extract::<PyReadonlyArray2<'py, f64>>()?;
            let view = array.as_array();
            if view.dim() != epoch.r.shape() {
                return Err(PyValueError::new_err(format!(
                    "R matrix at epoch {i} must have shape {:?}, got {:?}",
                    epoch.r.shape(),
                    view.dim()
                )));
            }
            for j in 0..epoch.r.ncols() {
                for i in 0..epoch.r.nrows() {
                    epoch.r[(i, j)] = view[[i, j]];
                }
            }
        }
        // Failed updates can leave scratch buffers partially written. No filter
        // runs until every buffer is replaced successfully by this call.
        Ok(KalmanFilter::new(self.x0, p0))
    }
}

#[pyo3::pymethods]
impl PreparedWhitening {
    #[new]
    fn new<'py>(
        x0: PyReadonlyArray1<'_, f64>,
        p0: PyReadonlyArray2<'_, f64>,
        transitions: Vec<Bound<'py, PyAny>>,
        epochs: Vec<Bound<'py, PyAny>>,
    ) -> PyResult<Self> {
        let (kf, transitions, epochs) = copy_inputs_from_numpy(x0, p0, transitions, epochs)?;
        validate_whitening_inputs(&epochs, &transitions).map_err(PyValueError::new_err)?;
        Ok(Self {
            x0: kf.moments.x,
            p0_base: kf.moments.p,
            q_base: transitions.iter().map(|transition| transition.q).collect(),
            r_base: epochs.iter().map(|epoch| epoch.r.clone()).collect(),
            transitions,
            epochs,
        })
    }

    /// Copy P0, one Q per transition and one R per epoch, then return z/design/logdet.
    /// All covariance matrices are required on every call, including after errors.
    fn run_whitening<'py>(
        &mut self,
        py: Python<'py>,
        p0: PyReadonlyArray2<'_, f64>,
        q: Vec<Bound<'py, PyAny>>,
        r: Vec<Bound<'py, PyAny>>,
    ) -> PyResult<NumpyOutput<'py>> {
        let kf = self.copy_covariances(p0, q, r)?;
        let output = kf
            .run_whitening::<BlasSolver, false>(&self.epochs, &self.transitions)
            .map(|(z, design, logdet, _)| (z, design, logdet))
            .map_err(PyValueError::new_err)?;
        Ok(output_to_numpy(py, output))
    }

    /// Scale the constructor's P0/Q by process_scale and R by measurement_scale.
    /// These are finite, nonnegative variance multipliers, not standard deviations.
    /// Fixed dynamics and observations are reused; the filter is recomputed in full.
    fn run_whitening_scaled<'py>(
        &mut self,
        py: Python<'py>,
        process_scale: f64,
        measurement_scale: f64,
    ) -> PyResult<NumpyOutput<'py>> {
        let kf = self.scale_covariances(process_scale, measurement_scale)?;
        let output = kf
            .run_whitening::<BlasSolver, false>(&self.epochs, &self.transitions)
            .map(|(z, design, logdet, _)| (z, design, logdet))
            .map_err(PyValueError::new_err)?;
        Ok(output_to_numpy(py, output))
    }

    /// Benchmark-only separation of native covariance construction and filtering.
    fn _profile_whitening_scaled<'py>(
        &mut self,
        py: Python<'py>,
        process_scale: Bound<'py, PyAny>,
        measurement_scale: Bound<'py, PyAny>,
    ) -> PyResult<(NumpyOutput<'py>, BTreeMap<&'static str, f64>)> {
        let start = Instant::now();
        let process_scale = process_scale.extract::<f64>()?;
        let measurement_scale = measurement_scale.extract::<f64>()?;
        let extracted = Instant::now();
        let kf = self.scale_covariances(process_scale, measurement_scale)?;
        let constructed = Instant::now();
        let output = kf
            .run_whitening::<BlasSolver, false>(&self.epochs, &self.transitions)
            .map(|(z, design, logdet, _)| (z, design, logdet))
            .map_err(PyValueError::new_err)?;
        let filtered = Instant::now();
        let output = output_to_numpy(py, output);
        let returned = Instant::now();
        let timings_ms = [
            ("extract", (extracted - start).as_secs_f64() * 1e3),
            (
                "construct_covariances",
                (constructed - extracted).as_secs_f64() * 1e3,
            ),
            ("core", (filtered - constructed).as_secs_f64() * 1e3),
            ("output_to_numpy", (returned - filtered).as_secs_f64() * 1e3),
        ]
        .into_iter()
        .collect();
        Ok((output, timings_ms))
    }

    /// Benchmark-only phases; the normal method has no timers.
    fn _profile_whitening<'py>(
        &mut self,
        py: Python<'py>,
        p0: Bound<'py, PyAny>,
        q: Bound<'py, PyAny>,
        r: Bound<'py, PyAny>,
    ) -> PyResult<(NumpyOutput<'py>, BTreeMap<&'static str, f64>)> {
        let start = Instant::now();
        let p0 = p0.extract::<PyReadonlyArray2<'py, f64>>()?;
        let q = q.extract::<Vec<Bound<'py, PyAny>>>()?;
        let r = r.extract::<Vec<Bound<'py, PyAny>>>()?;
        let extracted = Instant::now();
        let kf = self.copy_covariances(p0, q, r)?;
        let copied = Instant::now();
        let output = kf
            .run_whitening::<BlasSolver, false>(&self.epochs, &self.transitions)
            .map(|(z, design, logdet, _)| (z, design, logdet))
            .map_err(PyValueError::new_err)?;
        let filtered = Instant::now();
        let output = output_to_numpy(py, output);
        let returned = Instant::now();
        let timings_ms = [
            ("extract", (extracted - start).as_secs_f64() * 1e3),
            ("copy_to_rust", (copied - extracted).as_secs_f64() * 1e3),
            ("core", (filtered - copied).as_secs_f64() * 1e3),
            ("output_to_numpy", (returned - filtered).as_secs_f64() * 1e3),
        ]
        .into_iter()
        .collect();
        Ok((output, timings_ms))
    }
}

/// Fixed observations and cadence for a stationary-initialized two-component model.
/// Each evaluation rebuilds F/Q/B and x0/P0 from physical parameters in Rust.
#[pyo3::pyclass(module = "psrspin_core")]
struct PreparedTwoComponentWhitening {
    dts: Vec<f64>,
    epochs: Vec<EpochObservation<f64, STATE_DIM>>,
    transitions: Vec<StateTransition<f64, STATE_DIM>>,
    r_base: Vec<MatrixMxM<f64>>,
    original_coordinates: bool,
    delta_phic_0: f64,
    delta_omgc_0: f64,
    delta_omgc_dot: f64,
    lag: f64,
}

impl PreparedTwoComponentWhitening {
    fn rebuild_dynamics(
        &mut self,
        tau: f64,
        ratio: f64,
        q_xitot: f64,
        p_xic: f64,
        measurement_scale: f64,
    ) -> PyResult<KalmanFilter<f64, STATE_DIM>> {
        for (name, value) in [("tau", tau), ("ratio", ratio)] {
            if !(value.is_finite() && value > 0.0) {
                return Err(PyValueError::new_err(format!(
                    "{name} must be finite and positive"
                )));
            }
        }
        for (name, value) in [
            ("q_xitot", q_xitot),
            ("measurement_scale", measurement_scale),
        ] {
            if !(value.is_finite() && value >= 0.0) {
                return Err(PyValueError::new_err(format!(
                    "{name} must be finite and nonnegative"
                )));
            }
        }
        if !(p_xic.is_finite() && (0.0..=1.0).contains(&p_xic)) {
            return Err(PyValueError::new_err("p_xic must be finite and in [0, 1]"));
        }
        let parameters = two_component::TwoComponentParameters::from_sigma2tot_sigma2cfrac(
            tau, ratio, q_xitot, p_xic,
        );
        let initial = if self.original_coordinates {
            for (transition, dt) in self.transitions.iter_mut().zip(&self.dts) {
                *transition = two_component::discretize_transition_phic_omgc_omgs(
                    dt,
                    &parameters,
                    &self.delta_omgc_dot,
                    &self.lag,
                );
            }
            two_component::make_initial_state_phic_omgc_omgs(
                &self.delta_phic_0,
                &self.delta_omgc_0,
                &self.lag,
                &0.0,
                &parameters.stationary_lag_variance(),
            )
        } else {
            for (transition, dt) in self.transitions.iter_mut().zip(&self.dts) {
                *transition = two_component::discretize_transition_phic_omgc_xsdlag(
                    dt,
                    &parameters,
                    &self.delta_omgc_dot,
                );
            }
            two_component::make_initial_state_phic_omgc_xsdlag(
                &self.delta_phic_0,
                &self.delta_omgc_0,
                &0.0,
                &parameters.x_s(),
                &parameters.stationary_xsdlag_variance(),
            )
        };
        for (epoch, base) in self.epochs.iter_mut().zip(&self.r_base) {
            for (value, original) in epoch.r.iter_mut().zip(base.iter()) {
                *value = original * measurement_scale;
            }
        }
        Ok(KalmanFilter::new(initial.x, initial.p))
    }
}

#[pyo3::pymethods]
impl PreparedTwoComponentWhitening {
    #[new]
    #[pyo3(signature = (dts, epochs, *, state_coordinates, delta_phic_0, delta_omgc_0, delta_omgc_dot, lag))]
    fn new<'py>(
        dts: PyReadonlyArray1<'_, f64>,
        epochs: Vec<Bound<'py, PyAny>>,
        state_coordinates: &str,
        delta_phic_0: f64,
        delta_omgc_0: f64,
        delta_omgc_dot: f64,
        lag: f64,
    ) -> PyResult<Self> {
        let original_coordinates = match state_coordinates {
            "phic_omgc_omgs" => true,
            "phic_omgc_xsdlag" => false,
            _ => return Err(PyValueError::new_err("Unknown state_coordinates")),
        };
        let dts: Vec<f64> = dts.as_array().iter().copied().collect();
        if !dts.iter().all(|dt| dt.is_finite() && *dt > 0.0) {
            return Err(PyValueError::new_err(
                "dts must be finite and positive (seconds)",
            ));
        }
        for (name, value) in [
            ("delta_phic_0", delta_phic_0),
            ("delta_omgc_0", delta_omgc_0),
            ("delta_omgc_dot", delta_omgc_dot),
            ("lag", lag),
        ] {
            if !value.is_finite() {
                return Err(PyValueError::new_err(format!("{name} must be finite")));
            }
        }
        let epochs = copy_epochs_from_numpy(epochs)?;
        // Allocate transition buffers once; every evaluation overwrites them.
        let transitions = dts
            .iter()
            .map(|_| StateTransition::identity())
            .collect::<Vec<_>>();
        validate_whitening_inputs(&epochs, &transitions).map_err(PyValueError::new_err)?;
        let r_base = epochs.iter().map(|epoch| epoch.r.clone()).collect();
        Ok(Self {
            dts,
            epochs,
            transitions,
            r_base,
            original_coordinates,
            delta_phic_0,
            delta_omgc_0,
            delta_omgc_dot,
            lag,
        })
    }

    /// Rebuild dynamics with tau in seconds, ratio=x_s/x_c, and absolute Q_xitot.
    /// p_xic partitions Q_xitot; measurement_scale multiplies the original R.
    fn run_whitening<'py>(
        &mut self,
        py: Python<'py>,
        tau: f64,
        ratio: f64,
        q_xitot: f64,
        p_xic: f64,
        measurement_scale: f64,
    ) -> PyResult<NumpyOutput<'py>> {
        let kf = self.rebuild_dynamics(tau, ratio, q_xitot, p_xic, measurement_scale)?;
        let output = kf
            .run_whitening::<BlasSolver, false>(&self.epochs, &self.transitions)
            .map(|(z, design, logdet, _)| (z, design, logdet))
            .map_err(PyValueError::new_err)?;
        Ok(output_to_numpy(py, output))
    }

    /// Benchmark-only separation of full dynamics construction from filtering.
    fn _profile_whitening<'py>(
        &mut self,
        py: Python<'py>,
        tau: f64,
        ratio: f64,
        q_xitot: f64,
        p_xic: f64,
        measurement_scale: f64,
    ) -> PyResult<(NumpyOutput<'py>, BTreeMap<&'static str, f64>)> {
        let start = Instant::now();
        let kf = self.rebuild_dynamics(tau, ratio, q_xitot, p_xic, measurement_scale)?;
        let constructed = Instant::now();
        let output = kf
            .run_whitening::<BlasSolver, false>(&self.epochs, &self.transitions)
            .map(|(z, design, logdet, _)| (z, design, logdet))
            .map_err(PyValueError::new_err)?;
        let filtered = Instant::now();
        let output = output_to_numpy(py, output);
        let returned = Instant::now();
        Ok((
            output,
            [
                (
                    "construct_dynamics",
                    (constructed - start).as_secs_f64() * 1e3,
                ),
                ("core", (filtered - constructed).as_secs_f64() * 1e3),
                ("output_to_numpy", (returned - filtered).as_secs_f64() * 1e3),
            ]
            .into_iter()
            .collect(),
        ))
    }
}

/// Benchmark-only entry point: separate container extraction from per-item
/// borrowing/copying. The production entry point above has no timers.
#[pyo3::pyfunction]
fn _profile_whitening<'py>(
    py: Python<'py>,
    x0: Bound<'py, PyAny>,
    p0: Bound<'py, PyAny>,
    transitions: Bound<'py, PyAny>,
    epochs: Bound<'py, PyAny>,
) -> PyResult<(NumpyOutput<'py>, BTreeMap<&'static str, f64>)> {
    let start = Instant::now();
    let x0 = x0.extract::<PyReadonlyArray1<'py, f64>>()?;
    let p0 = p0.extract::<PyReadonlyArray2<'py, f64>>()?;
    let transitions = transitions.extract::<Vec<Bound<'py, PyAny>>>()?;
    let epochs = epochs.extract::<Vec<Bound<'py, PyAny>>>()?;
    let extracted = Instant::now();
    let (kf, transitions_owned, epochs_owned) =
        copy_inputs_from_numpy(x0, p0, transitions, epochs)?;
    let copied = Instant::now();
    let (z_rust, whitened_design_rust, logdet, _) = kf
        .run_whitening::<BlasSolver, false>(&epochs_owned, &transitions_owned)
        .map_err(PyValueError::new_err)?;
    let filtered = Instant::now();
    let output = output_to_numpy(py, (z_rust, whitened_design_rust, logdet));
    let returned = Instant::now();
    drop((transitions_owned, epochs_owned));
    let cleaned = Instant::now();
    let timings_ms = [
        ("extract", (extracted - start).as_secs_f64() * 1e3),
        ("copy_to_rust", (copied - extracted).as_secs_f64() * 1e3),
        ("core", (filtered - copied).as_secs_f64() * 1e3),
        ("output_to_numpy", (returned - filtered).as_secs_f64() * 1e3),
        ("drop_inputs", (cleaned - returned).as_secs_f64() * 1e3),
    ]
    .into_iter()
    .collect();
    Ok((output, timings_ms))
}
