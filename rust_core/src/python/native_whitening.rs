use crate::native_whitening::{WhiteningCotangents, WhiteningInput};

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::{Bound, PyResult, Python, exceptions::PyValueError};

type WhiteningOutput<'py> = (
    Bound<'py, PyArray1<f64>>, // z
    Bound<'py, PyArray1<f64>>, // g
    f64,                       // logdet
);

type WhiteningPullbackOutput<'py> = (
    Bound<'py, PyArray1<f64>>, // x0_bar
    Bound<'py, PyArray1<f64>>, // p0_bar
    Bound<'py, PyArray1<f64>>, // f_bar
    Bound<'py, PyArray1<f64>>, // q_bar
    Bound<'py, PyArray1<f64>>, // b_bar
    Bound<'py, PyArray1<f64>>, // y_bar
    Bound<'py, PyArray1<f64>>, // h_bar
    Bound<'py, PyArray1<f64>>, // r_bar
    Bound<'py, PyArray1<f64>>, // design_bar
);

#[pyo3::pyfunction]
pub(super) fn _native_whiten<'py>(
    py: Python<'py>,
    max_obs_dim: usize,
    n_design_cols: usize,
    obs_dim_by_epoch: PyReadonlyArray1<'_, i64>,
    x0: PyReadonlyArray1<'_, f64>,
    p0: PyReadonlyArray1<'_, f64>,
    f: PyReadonlyArray1<'_, f64>,
    q: PyReadonlyArray1<'_, f64>,
    b: PyReadonlyArray1<'_, f64>,
    y: PyReadonlyArray1<'_, f64>,
    h: PyReadonlyArray1<'_, f64>,
    r: PyReadonlyArray1<'_, f64>,
    design: PyReadonlyArray1<'_, f64>,
) -> PyResult<WhiteningOutput<'py>> {
    let input = WhiteningInput {
        max_obs_dim,
        n_design_cols,
        obs_dim_by_epoch: obs_dim_by_epoch.as_slice()?,
        x0: x0.as_slice()?,
        p0: p0.as_slice()?,
        f: f.as_slice()?,
        q: q.as_slice()?,
        b: b.as_slice()?,
        y: y.as_slice()?,
        h: h.as_slice()?,
        r: r.as_slice()?,
        design: design.as_slice()?,
    };
    let mut z_out = vec![0.0; input.y.len()];
    let mut g_out = vec![0.0; input.design.len()];
    let logdet = input
        .whiten(&mut z_out, &mut g_out)
        .map_err(PyValueError::new_err)?;
    Ok((z_out.into_pyarray(py), g_out.into_pyarray(py), logdet))
}

#[pyo3::pyfunction]
pub(super) fn _native_whiten_pullback<'py>(
    py: Python<'py>,
    max_obs_dim: usize,
    n_design_cols: usize,
    obs_dim_by_epoch: PyReadonlyArray1<'_, i64>,
    x0: PyReadonlyArray1<'_, f64>,
    p0: PyReadonlyArray1<'_, f64>,
    f: PyReadonlyArray1<'_, f64>,
    q: PyReadonlyArray1<'_, f64>,
    b: PyReadonlyArray1<'_, f64>,
    y: PyReadonlyArray1<'_, f64>,
    h: PyReadonlyArray1<'_, f64>,
    r: PyReadonlyArray1<'_, f64>,
    design: PyReadonlyArray1<'_, f64>,
    z_bar: PyReadonlyArray1<'_, f64>,
    g_bar: PyReadonlyArray1<'_, f64>,
    logdet_bar: f64,
) -> PyResult<WhiteningPullbackOutput<'py>> {
    let input = WhiteningInput {
        max_obs_dim,
        n_design_cols,
        obs_dim_by_epoch: obs_dim_by_epoch.as_slice()?,
        x0: x0.as_slice()?,
        p0: p0.as_slice()?,
        f: f.as_slice()?,
        q: q.as_slice()?,
        b: b.as_slice()?,
        y: y.as_slice()?,
        h: h.as_slice()?,
        r: r.as_slice()?,
        design: design.as_slice()?,
    };
    let mut x0_bar = vec![0.0; input.x0.len()];
    let mut p0_bar = vec![0.0; input.p0.len()];
    let mut f_bar = vec![0.0; input.f.len()];
    let mut q_bar = vec![0.0; input.q.len()];
    let mut b_bar = vec![0.0; input.b.len()];
    let mut y_bar = vec![0.0; input.y.len()];
    let mut h_bar = vec![0.0; input.h.len()];
    let mut r_bar = vec![0.0; input.r.len()];
    let mut design_bar = vec![0.0; input.design.len()];
    let mut cotangents = WhiteningCotangents {
        x0_bar: &mut x0_bar,
        p0_bar: &mut p0_bar,
        f_bar: &mut f_bar,
        q_bar: &mut q_bar,
        b_bar: &mut b_bar,
        y_bar: &mut y_bar,
        h_bar: &mut h_bar,
        r_bar: &mut r_bar,
        design_bar: &mut design_bar,
    };
    input
        .pullback(
            z_bar.as_slice()?,
            g_bar.as_slice()?,
            logdet_bar,
            &mut cotangents,
        )
        .map_err(PyValueError::new_err)?;
    Ok((
        x0_bar.into_pyarray(py),
        p0_bar.into_pyarray(py),
        f_bar.into_pyarray(py),
        q_bar.into_pyarray(py),
        b_bar.into_pyarray(py),
        y_bar.into_pyarray(py),
        h_bar.into_pyarray(py),
        r_bar.into_pyarray(py),
        design_bar.into_pyarray(py),
    ))
}
