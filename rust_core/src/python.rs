/// Rust native state-space numerical routines.
#[pyo3::pymodule]
mod psrspin_core {
    #[pymodule_export]
    use super::run_whitening;
}

use crate::kalman::{KalmanFilter, StateTransition};
use crate::observation::EpochObservation;
use crate::{MatrixMxD, MatrixMxM, MatrixMxS, MatrixSxS, VecM, VecS};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, ToPyArray, ndarray::Array2,
};
use pyo3::{Bound, PyResult, Python, exceptions::PyValueError};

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

#[pyo3::pyfunction]
fn run_whitening<'py>(
    py: Python<'py>,
    x0: PyReadonlyArray1<'_, f64>,
    p0: PyReadonlyArray2<'_, f64>,
    transitions: Vec<NumpyTransition<'py>>,
    epochs: Vec<NumpyEpoch<'py>>,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray2<f64>>, f64)> {
    const STATE_DIM: usize = 3;

    let mut transitions_owned: Vec<StateTransition<f64, STATE_DIM>> =
        Vec::with_capacity(transitions.len());
    let mut epochs_owned: Vec<EpochObservation<f64, STATE_DIM>> = Vec::with_capacity(epochs.len());
    for (f, q, b) in transitions {
        let f_owned = state_matrix_from_numpy::<STATE_DIM>(f, "F")?;
        let q_owned = state_matrix_from_numpy::<STATE_DIM>(q, "Q")?;
        let b_owned = state_vector_from_numpy::<STATE_DIM>(b, "b")?;
        transitions_owned.push(StateTransition::new(f_owned, q_owned, b_owned));
    }
    for (y, h, r, design) in epochs {
        let epoch_owned = epoch_from_numpy::<STATE_DIM>(y, h, r, design)?;
        epochs_owned.push(epoch_owned);
    }
    let x0_owned = state_vector_from_numpy::<STATE_DIM>(x0, "x0")?;
    let p0_owned = state_matrix_from_numpy::<STATE_DIM>(p0, "p0")?;
    let kf = KalmanFilter::<f64, STATE_DIM>::new(x0_owned, p0_owned);
    let (z_rust, design_rust, logdet) = kf
        .run_whitening(&epochs_owned, &transitions_owned)
        .map_err(PyValueError::new_err)?;

    let z_py = z_rust.as_slice().to_pyarray(py);
    let design_py =
        Array2::from_shape_fn(design_rust.shape(), |(i, j)| design_rust[(i, j)]).into_pyarray(py);
    Ok((z_py, design_py, logdet))
}
