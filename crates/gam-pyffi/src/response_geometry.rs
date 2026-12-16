//! Models of a response on a manifold, and the transforms of `gamfit.response_geometry`.

use crate::*;
use gam::geometry::{response_curvature, simplex, sphere};
use gam_predict::response_geometry::{
    ResponseGeometryError, ResponseGeometryModel, ResponseGeometryRequest, fit_response_geometry,
};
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
struct PyResponseGeometryModel {
    model: Arc<ResponseGeometryModel>,
}

#[pymethods]
impl PyResponseGeometryModel {
    #[new]
    fn new(py: Python<'_>, saved: Vec<u8>) -> PyResult<Self> {
        let model = detach_typed_py_result(
            py,
            "loading a response-geometry model",
            move || ResponseGeometryModel::from_saved_bytes(&saved),
            |_, error| saved_document_error_to_pyerr(error),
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

    #[getter]
    fn training_table_kind(&self) -> &str {
        &self.model.template().payload().training_table_kind
    }

    fn summary(&self, py: Python<'_>) -> PyResult<PyObject> {
        json_value_to_py(py, &self.model.summary())
    }

    /// `(response, tangent)` at the rows of a table.
    fn predict<'py>(
        &self,
        py: Python<'py>,
        headers: Vec<String>,
        rows: PyRef<'py, PyEncodedTable>,
    ) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>)> {
        rows.require_headers(&headers).map_err(py_value_error)?;
        let model = Arc::clone(&self.model);
        let source = rows.dataset.clone();
        let (response, tangent) =
            detach_predict_result(py, "response-geometry prediction", move || {
                let dataset = dataset_with_model_schema_from_encoded(model.template(), &source)?;
                Ok(model.predict(dataset)?)
            })?;
        Ok((response.into_pyarray(py), tangent.into_pyarray(py)))
    }
}

#[pyfunction(signature = (
    headers,
    rows,
    formula,
    config_json,
    geometry,
    response_columns,
    fisher_rao_w = None
))]
fn fit_response_geometry_table<'py>(
    py: Python<'py>,
    headers: Vec<String>,
    rows: PyRef<'py, PyEncodedTable>,
    formula: String,
    config_json: String,
    geometry: String,
    response_columns: Vec<String>,
    fisher_rao_w: Option<Numbers>,
) -> PyResult<PyResponseGeometryModel> {
    rows.require_headers(&headers).map_err(py_value_error)?;
    let dataset = rows.dataset.clone();
    let request = ResponseGeometryRequest {
        geometry,
        response_columns,
        fisher_rao_w: fisher_rao_w.map(Numbers::array),
    };
    let model = detach_typed_py_result(
        py,
        "fit_response_geometry_table",
        move || fit_response_geometry(&dataset, &formula, &request, &config_json),
        |py, error| match error {
            ResponseGeometryError::Invalid(message) => py_value_error(message),
            ResponseGeometryError::Fit(error) => workflow_error_to_pyerr(py, error),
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
