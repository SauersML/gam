//! Models of a response on a manifold, and the transforms of `gamfit.response_geometry`.

use crate::convert::{Numbers, json_to_py};
use crate::errors::{
    DataError, detach_py_result, detach_typed_py_result, estimation_error_to_pyerr,
    frame_error_to_pyerr, py_value_error, saved_document_error_to_pyerr, workflow_error_to_pyerr,
};
use crate::PyObject;
use crate::table::PyEncodedTable;
use gam::families::fit_orchestration::schema_factor_columns;
use gam::geometry::{response_curvature, simplex, sphere};
use gam_inference::predict::response_geometry::{
    ResponseGeometryError, ResponseGeometryModel, ResponseGeometryRequest, fit_response_geometry,
};
use ndarray::{Array1, ArrayView1, ArrayView2};
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyType};
use std::collections::BTreeSet;
use std::sync::Arc;

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyResponseGeometryModel>()?;
    module.add_function(wrap_pyfunction!(fit_response_geometry_table, module)?)?;
    module.add_function(wrap_pyfunction!(clr, module)?)?;
    module.add_function(wrap_pyfunction!(estimate_curvature, module)?)?;
    module.add_function(wrap_pyfunction!(simplex_frechet_mean, module)?)?;
    module.add_function(wrap_pyfunction!(sphere_frechet_mean, module)?)
}

/// A fitted model of a response on a manifold. It pickles as its saved bytes.
#[pyclass(module = "gamfit._rust", name = "_ResponseGeometryModel", frozen)]
pub(crate) struct PyResponseGeometryModel {
    model: Arc<ResponseGeometryModel>,
}

#[pymethods]
impl PyResponseGeometryModel {
    #[new]
    pub(crate) fn open(saved: Bound<'_, PyBytes>) -> PyResult<Self> {
        let document = saved.as_bytes();
        let model = detach_typed_py_result(
            saved.py(),
            "opening a saved response-geometry model",
            move || ResponseGeometryModel::from_saved_bytes(document),
            saved_document_error_to_pyerr,
        )?;
        Ok(Self {
            model: Arc::new(model),
        })
    }

    fn saved<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = self
            .model
            .to_saved_bytes()
            .map_err(saved_document_error_to_pyerr)?;
        Ok(PyBytes::new(py, &bytes))
    }

    fn __reduce__<'py>(
        slf: &Bound<'py, Self>,
    ) -> PyResult<(Bound<'py, PyType>, (Bound<'py, PyBytes>,))> {
        Ok((slf.get_type(), (slf.get().saved(slf.py())?,)))
    }

    /// The factors that new rows may hold as numbers.
    #[getter]
    fn factor_columns(&self) -> PyResult<BTreeSet<String>> {
        let schema = self.model.template().require_data_schema().map_err(|error| {
            py_value_error(error.to_string())
        })?;
        Ok(schema_factor_columns(schema))
    }

    #[getter]
    fn training_table_kind(&self) -> &str {
        &self.model.template().payload().training_table_kind
    }

    #[getter]
    fn inference_notes(&self) -> Vec<String> {
        self.model.template().payload().inference_notes.clone()
    }

    /// See [`gam_inference::predict::model_frame::positional_headers`].
    fn positional_headers(&self, width: usize) -> PyResult<Vec<String>> {
        gam_inference::predict::model_frame::model_positional_headers(self.model.template(), width)
            .map_err(frame_error_to_pyerr)
    }

    fn summary(&self, py: Python<'_>) -> PyResult<PyObject> {
        json_to_py(py, &self.model.summary())
    }

    /// The response at the rows of a table.
    fn predict<'py>(
        &self,
        py: Python<'py>,
        rows: PyRef<'py, PyEncodedTable>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let model = Arc::clone(&self.model);
        let dataset = rows.for_model(py, model.template())?;
        let response = detach_typed_py_result(
            py,
            "response-geometry prediction",
            move || model.predict(dataset),
            DataError::new_err,
        )?;
        Ok(response.into_pyarray(py))
    }
}

#[pyfunction(signature = (
    rows,
    formula,
    config_json,
    geometry,
    response_columns,
    fisher_rao_w = None
))]
fn fit_response_geometry_table<'py>(
    py: Python<'py>,
    rows: PyRef<'py, PyEncodedTable>,
    formula: String,
    config_json: String,
    geometry: String,
    response_columns: Vec<String>,
    fisher_rao_w: Option<Numbers>,
) -> PyResult<PyResponseGeometryModel> {
    let dataset = &rows.dataset;
    let request = ResponseGeometryRequest {
        geometry,
        response_columns,
        fisher_rao_w: fisher_rao_w.map(Numbers::array),
    };
    let model = detach_typed_py_result(
        py,
        "fit_response_geometry_table",
        move || fit_response_geometry(dataset, &formula, &request, &config_json),
        |error| match error {
            ResponseGeometryError::Invalid(message) => py_value_error(message),
            ResponseGeometryError::Fit(error) => workflow_error_to_pyerr(error),
            ResponseGeometryError::Engine(error) => estimation_error_to_pyerr(error),
            ResponseGeometryError::Saved(error) => saved_document_error_to_pyerr(error),
        },
    )?;
    Ok(PyResponseGeometryModel {
        model: Arc::new(model),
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

/// The centred log-ratios of each row of `values`. A vector is one row, and so is its result.
#[pyfunction]
fn clr(py: Python<'_>, values: Numbers) -> PyResult<PyObject> {
    let (rows, single) = values.rows("values")?;
    let out = detach_py_result(py, "clr", move || simplex::clr(rows.view()))?;
    Ok(if single {
        out.row(0).to_owned().into_pyarray(py).into_any().unbind()
    } else {
        out.into_pyarray(py).into_any().unbind()
    })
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

/// The fields of `gamfit.response_geometry.CurvatureEstimate`, in its order.
#[pyfunction(signature = (values, weights = None, level = 0.95))]
fn estimate_curvature(
    py: Python<'_>,
    values: Numbers,
    weights: Option<Numbers>,
    level: f64,
) -> PyResult<(f64, (f64, f64), f64, f64, Py<PyArray1<f64>>, f64)> {
    let values = values.matrix("values")?;
    let weights = weights.map(|weights| weights.vector("weights")).transpose()?;
    let estimate = detach_py_result(py, "estimate_curvature", move || {
        let weights = weights.as_ref().map(|weights| weights.view());
        response_curvature::estimate_curvature(values.view(), weights, level)
    })?;
    Ok((
        estimate.curvature,
        estimate.interval,
        estimate.flatness_statistic,
        estimate.flatness_p_value,
        estimate.center.into_pyarray(py).unbind(),
        estimate.spread,
    ))
}
