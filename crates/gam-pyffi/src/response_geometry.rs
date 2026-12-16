//! The transforms of `gamfit.response_geometry`.

use crate::*;
use gam::geometry::{simplex, sphere};

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(closure, module)?)?;
    module.add_function(wrap_pyfunction!(clr, module)?)?;
    module.add_function(wrap_pyfunction!(alr, module)?)?;
    module.add_function(wrap_pyfunction!(simplex_frechet_mean, module)?)?;
    module.add_function(wrap_pyfunction!(sphere_frechet_mean, module)?)
}

/// Transforms the rows of `values`. A vector is one row, and so is its result.
fn each_row(
    py: Python<'_>,
    values: Numbers,
    transform: impl FnOnce(ArrayView2<'_, f64>) -> Result<Array2<f64>, String> + Send + 'static,
) -> PyResult<PyObject> {
    let (rows, single) = values.rows("values")?;
    let out = detach_py_result(py, "response geometry transform", move || {
        transform(rows.view())
    })?;
    Ok(if single {
        out.row(0).to_owned().into_pyarray(py).into_any().unbind()
    } else {
        out.into_pyarray(py).into_any().unbind()
    })
}

type Mean = fn(ArrayView2<'_, f64>, Option<ArrayView1<'_, f64>>) -> Result<Vec<f64>, String>;

fn weighted_mean(
    py: Python<'_>,
    values: Numbers,
    weights: Option<Numbers>,
    mean: Mean,
) -> PyResult<Py<PyArray1<f64>>> {
    let values = values.matrix("values")?;
    let weights = weights.map(|weights| weights.vector("weights")).transpose()?;
    let out = detach_py_result(py, "Fréchet mean", move || {
        mean(values.view(), weights.as_ref().map(|weights| weights.view()))
    })?;
    Ok(Array1::from(out).into_pyarray(py).unbind())
}

#[pyfunction]
fn closure(py: Python<'_>, values: Numbers) -> PyResult<PyObject> {
    each_row(py, values, simplex::closure)
}

#[pyfunction]
fn clr(py: Python<'_>, values: Numbers) -> PyResult<PyObject> {
    each_row(py, values, simplex::clr)
}

#[pyfunction]
fn alr(py: Python<'_>, values: Numbers, reference: isize) -> PyResult<PyObject> {
    each_row(py, values, move |rows| simplex::alr(rows, reference))
}

#[pyfunction(signature = (values, weights = None))]
fn simplex_frechet_mean(
    py: Python<'_>,
    values: Numbers,
    weights: Option<Numbers>,
) -> PyResult<Py<PyArray1<f64>>> {
    weighted_mean(py, values, weights, simplex::simplex_frechet_mean)
}

#[pyfunction(signature = (values, weights = None))]
fn sphere_frechet_mean(
    py: Python<'_>,
    values: Numbers,
    weights: Option<Numbers>,
) -> PyResult<Py<PyArray1<f64>>> {
    weighted_mean(py, values, weights, sphere::sphere_frechet_mean)
}
