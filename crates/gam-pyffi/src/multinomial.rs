//! Models of a response with several classes.

use crate::errors::{
    detach_estimation_result, detach_typed_py_result, estimation_error_to_pyerr,
    frame_error_to_pyerr, py_value_error, saved_document_error_to_pyerr,
};
use crate::fit::unsaved;
use crate::table::PyEncodedTable;
use gam::data::EncodedDataset;
use gam::families::fit_orchestration::{
    FitConfig, FitFailure, WorkflowError, drop_zero_weight_rows, expand_automatic_fit_formula,
};
use gam::families::multinomial::{
    MultinomialFitRequest, MultinomialSavedModel, MultinomialSmoothContrast,
    fit_penalized_multinomial_formula, posterior_predict_multinomial_formula,
    predict_multinomial_formula, predict_multinomial_formula_with_intervals,
};
use numpy::{IntoPyArray, PyArray2};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};

/// The saved form of the model fitted to `dataset`.
pub(crate) fn fit(
    dataset: &EncodedDataset,
    formula: &str,
    fit_config: &FitConfig,
) -> Result<Vec<u8>, WorkflowError> {
    let dataset = &*drop_zero_weight_rows(dataset, fit_config)?;
    let automatic = expand_automatic_fit_formula(formula, dataset, fit_config)?;
    let request = MultinomialFitRequest::new(dataset, &automatic.formula, fit_config);
    fit_penalized_multinomial_formula(&request)
        .map_err(FitFailure::from)?
        .to_saved_bytes()
        .map_err(unsaved)
}

/// See `gamfit.MultinomialModel`.
#[pyclass(module = "gamfit._rust", name = "_MultinomialModel", frozen)]
pub(crate) struct PyMultinomialModel {
    model: MultinomialSavedModel,
    saved: Py<PyBytes>,
}

#[pymethods]
impl PyMultinomialModel {
    #[new]
    pub(crate) fn open(saved: Bound<'_, PyBytes>) -> PyResult<Self> {
        let document = saved.as_bytes();
        let model = detach_typed_py_result(
            saved.py(),
            "opening a saved multinomial model",
            move || MultinomialSavedModel::from_saved_bytes(document),
            saved_document_error_to_pyerr,
        )?;
        Ok(Self {
            model,
            saved: saved.unbind(),
        })
    }

    /// The saved document.
    fn saved(&self, py: Python<'_>) -> Py<PyBytes> {
        self.saved.clone_ref(py)
    }

    #[getter]
    fn formula(&self) -> &str {
        &self.model.formula
    }

    #[getter]
    fn class_levels(&self) -> Vec<String> {
        self.model.class_levels.clone()
    }

    #[getter]
    fn training_headers(&self) -> Vec<String> {
        self.model.training_schema.columns.iter().map(|column| column.name.clone()).collect()
    }

    #[getter]
    fn training_table_kind(&self) -> &str {
        &self.model.training_table_kind
    }

    /// See [`gam_predict::model_frame::positional_headers`].
    fn positional_headers(&self, width: usize) -> PyResult<Vec<String>> {
        let required = self.model.prediction_required_columns().map_err(py_value_error)?;
        gam_predict::model_frame::positional_headers(
            &self.model.training_table_kind,
            &self.training_headers(),
            &required,
            width,
        )
        .map_err(frame_error_to_pyerr)
    }

    #[getter]
    fn deviance(&self) -> f64 {
        self.model.deviance
    }

    fn predict<'py>(
        &self,
        py: Python<'py>,
        rows: PyRef<'py, PyEncodedTable>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let (model, dataset) = (&self.model, &rows.dataset);
        let probabilities = detach_estimation_result(py, "predict_multinomial", move || {
            predict_multinomial_formula(model, dataset)
        })?;
        Ok(probabilities.into_pyarray(py))
    }

    /// The fields of `gamfit.results.MultinomialPrediction` after `classes`, in its order.
    fn predict_intervals<'py>(
        &self,
        py: Python<'py>,
        rows: PyRef<'py, PyEncodedTable>,
        level: f64,
    ) -> PyResult<(
        Bound<'py, PyArray2<f64>>,
        Bound<'py, PyArray2<f64>>,
        Bound<'py, PyArray2<f64>>,
        Bound<'py, PyArray2<f64>>,
        f64,
        &'static str,
        Vec<Option<String>>,
    )> {
        let (model, dataset) = (&self.model, &rows.dataset);
        let intervals = detach_estimation_result(py, "predict_multinomial_intervals", move || {
            predict_multinomial_formula_with_intervals(model, dataset, level)
        })?;
        let declined = intervals
            .declined
            .iter()
            .map(|reason| reason.as_ref().map(ToString::to_string))
            .collect();
        Ok((
            intervals.mean.into_pyarray(py),
            intervals.standard_error.into_pyarray(py),
            intervals.mean_lower.into_pyarray(py),
            intervals.mean_upper.into_pyarray(py),
            intervals.level,
            intervals.covariance_source.as_str(),
            declined,
        ))
    }

    /// The position of each class in `class_levels`, as `(n_draws, n_rows)`.
    fn sample_replicates<'py>(
        &self,
        py: Python<'py>,
        rows: PyRef<'py, PyEncodedTable>,
        n_draws: usize,
        seed: u64,
    ) -> PyResult<Bound<'py, PyArray2<u32>>> {
        let (model, dataset) = (&self.model, &rows.dataset);
        let draws = detach_estimation_result(py, "sample_multinomial_replicates", move || {
            posterior_predict_multinomial_formula(model, dataset, n_draws, seed)
        })?;
        Ok(draws.into_pyarray(py))
    }

    fn smooth_significance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let list = PyList::empty(py);
        for result in self.model.smooth_significance().map_err(estimation_error_to_pyerr)? {
            let (contrast, class) = match result.contrast {
                MultinomialSmoothContrast::Class(label) => ("class", Some(label)),
                MultinomialSmoothContrast::Joint => ("joint", None),
            };
            let (test, unavailable) = match result.test {
                Ok(test) => (Some(test), None),
                Err(reason) => (None, Some(reason.label())),
            };
            let row = PyDict::new(py);
            row.set_item("contrast", contrast)?;
            row.set_item("class", class)?;
            row.set_item("term", result.term_label)?;
            row.set_item("edf", result.edf)?;
            row.set_item("ref_df", test.as_ref().map(|test| test.ref_df))?;
            row.set_item("statistic", test.as_ref().map(|test| test.statistic))?;
            row.set_item("p_value", test.as_ref().map(|test| test.p_value))?;
            row.set_item("p_value_unavailable", unavailable)?;
            list.append(row)?;
        }
        Ok(list)
    }

    fn summary_text(&self) -> PyResult<String> {
        self.model.summary_text().map_err(estimation_error_to_pyerr)
    }
}
