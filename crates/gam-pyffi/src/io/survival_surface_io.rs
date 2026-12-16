//! The curves of a survival prediction, read at any time. The law between the grid times lives in
//! `gam-models`.

use gam::families::survival::{SurvivalSurface, SurvivalSurfaceKind};
use ndarray::ArrayView1;
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;

use crate::{DetachOnPool, py_value_error};

/// Every real time has a survival value, `t < 0` and `t = +inf` included; NaN has none.
fn require_query_times(times: ArrayView1<'_, f64>) -> PyResult<()> {
    if times.is_empty() {
        return Err(py_value_error(
            "survival prediction requires at least one time".to_string(),
        ));
    }
    match times.iter().position(|time| time.is_nan()) {
        Some(index) => Err(py_value_error(format!(
            "survival prediction times must not be NaN (index {index})"
        ))),
        None => Ok(()),
    }
}

/// The `kind` curve of every row at `times`.
#[pyfunction]
pub(crate) fn survival_curve_at<'py>(
    py: Python<'py>,
    kind: &str,
    grid: PyReadonlyArray1<'py, f64>,
    curve: PyReadonlyArray2<'py, f64>,
    times: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let kind = SurvivalSurfaceKind::parse(kind).map_err(py_value_error)?;
    let (grid, curve, times) = (grid.as_array(), curve.as_array(), times.as_array());
    require_query_times(times)?;
    let out = py
        .detach_on_pool(move || SurvivalSurface::new(kind, grid, curve)?.interpolate(times))
        .map_err(py_value_error)?;
    Ok(out.into_pyarray(py))
}
