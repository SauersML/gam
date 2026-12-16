//! Models of a response with several classes.

use crate::*;
use gam::families::fit_orchestration::{FitFailure, expand_automatic_fit_formula};
use gam::families::multinomial::{
    MultinomialFitRequest, MultinomialModelEnvelope, MultinomialSavedModel,
    MultinomialSmoothContrast, fit_penalized_multinomial_formula,
    posterior_predict_multinomial_formula, predict_multinomial_formula,
    predict_multinomial_formula_with_intervals,
};

/// The saved form of the model fitted to `dataset`.
pub(crate) fn fit(
    dataset: &EncodedDataset,
    formula: &str,
    fit_config: &FitConfig,
) -> Result<Vec<u8>, WorkflowError> {
    let automatic = expand_automatic_fit_formula(formula, dataset, fit_config)?;
    let request = MultinomialFitRequest::new(dataset, &automatic.formula, fit_config);
    let bytes = fit_penalized_multinomial_formula(&request)
        .and_then(MultinomialModelEnvelope::new)
        .and_then(|envelope| envelope.to_json_bytes())
        .map_err(FitFailure::from)?;
    Ok(bytes)
}

/// See `gamfit.MultinomialModel`.
#[pyclass(module = "gamfit._rust", name = "_MultinomialModel", frozen)]
pub(crate) struct PyMultinomialModel(MultinomialSavedModel);

#[pymethods]
impl PyMultinomialModel {
    #[new]
    fn new(py: Python<'_>, model_bytes: Vec<u8>) -> PyResult<Self> {
        let envelope = detach_estimation_result(py, "load_multinomial", move || {
            MultinomialModelEnvelope::from_json_bytes(&model_bytes)
        })?;
        Ok(Self(envelope.saved))
    }

    #[getter]
    fn formula(&self) -> &str {
        &self.0.formula
    }

    #[getter]
    fn class_levels(&self) -> Vec<String> {
        self.0.class_levels.clone()
    }

    #[getter]
    fn training_headers(&self) -> Vec<String> {
        self.0.training_schema.columns.iter().map(|column| column.name.clone()).collect()
    }

    #[getter]
    fn training_table_kind(&self) -> &str {
        &self.0.training_table_kind
    }

    #[getter]
    fn deviance(&self) -> f64 {
        self.0.deviance
    }

    fn predict<'py>(
        &self,
        py: Python<'py>,
        rows: PyRef<'py, PyEncodedTable>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let (model, dataset) = (&self.0, &rows.dataset);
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
        let (model, dataset) = (&self.0, &rows.dataset);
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
        let (model, dataset) = (&self.0, &rows.dataset);
        let draws = detach_estimation_result(py, "sample_multinomial_replicates", move || {
            posterior_predict_multinomial_formula(model, dataset, n_draws, seed)
        })?;
        Ok(draws.into_pyarray(py))
    }

    fn smooth_significance<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let list = PyList::empty(py);
        for result in self.0.smooth_significance().map_err(estimation_error_to_pyerr)? {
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
        self.0.summary_text().map_err(estimation_error_to_pyerr)
    }
}
