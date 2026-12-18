//! From a table and a formula to a model: the columns a fit reads, the check before a fit, the
//! fit, and the choice between topologies.

use crate::convert::json_to_py;
use crate::errors::{
    detach_py_result, detach_typed_py_result, py_value_error, workflow_error_to_pyerr,
};
use crate::saved_model::{PyFittedModel, open_saved_model};
use crate::table::PyEncodedTable;
use crate::PyObject;
use gam::families::fit_orchestration::{
    self, FitConfig, FitFailure, WorkflowError, resolve_warm_start,
};
use gam::terms::inference::formula_dsl::formula_with_response;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::collections::BTreeSet;
use std::sync::Arc;

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(fit_table_columns, module)?)?;
    module.add_function(wrap_pyfunction!(fit_factor_columns, module)?)?;
    module.add_function(wrap_pyfunction!(validate_formula, module)?)?;
    module.add_function(wrap_pyfunction!(fit_table, module)?)?;
    module.add_function(wrap_pyfunction!(select_topology_table, module)?)?;
    Ok(())
}

fn fit_config(config_json: &str) -> PyResult<FitConfig> {
    gam::config_resolve::parse_fit_config_json(Some(config_json))
        .map_err(|reason| workflow_error_to_pyerr(reason.into()))
}

/// Which of the columns named in `headers` the fit reads.
#[pyfunction]
fn fit_table_columns(
    formula: &str,
    config_json: &str,
    headers: Vec<String>,
) -> PyResult<Vec<String>> {
    fit_orchestration::fit_table_columns(formula, &fit_config(config_json)?, headers)
        .map_err(workflow_error_to_pyerr)
}

/// The columns that the fit reads as factors although they may hold numbers. With a response of
/// several columns the left side of the formula is only a label, and may be missing: one of them,
/// `response`, takes its place.
#[pyfunction(signature = (formula, config_json, response = None))]
fn fit_factor_columns(
    formula: &str,
    config_json: &str,
    response: Option<&str>,
) -> PyResult<BTreeSet<String>> {
    let named = response
        .map(|response| formula_with_response(formula, response))
        .transpose()
        .map_err(py_value_error)?;
    let formula = named.as_deref().unwrap_or(formula);
    fit_orchestration::fit_factor_columns(formula, &fit_config(config_json)?)
        .map_err(workflow_error_to_pyerr)
}

/// See `gamfit.validate_formula`.
#[pyfunction]
fn validate_formula(
    py: Python<'_>,
    rows: PyRef<'_, PyEncodedTable>,
    formula: &str,
    config_json: &str,
) -> PyResult<PyObject> {
    let config = fit_config(config_json)?;
    let dataset = &rows.dataset;
    let validation = detach_typed_py_result(
        py,
        "validate_formula",
        move || gam::inference::formula_validation::validate_formula(formula, dataset, &config),
        workflow_error_to_pyerr,
    )?;
    json_to_py(py, &validation)
}

/// Fits a table and opens the model.
#[pyfunction(signature = (rows, formula, config_json, warm_start = None))]
fn fit_table<'py>(
    py: Python<'py>,
    rows: PyRef<'py, PyEncodedTable>,
    formula: String,
    config_json: &str,
    warm_start: Option<PyRef<'py, PyFittedModel>>,
) -> PyResult<Bound<'py, PyAny>> {
    let mut config = fit_config(config_json)?;
    let has_classes = config
        .family
        .as_deref()
        .is_some_and(fit_orchestration::is_multinomial_family_name);
    if has_classes && warm_start.is_some() {
        return Err(py_value_error(
            "warm_start_from is not supported for multinomial fits".to_string(),
        ));
    }
    let warm_start = warm_start.map(|model| Arc::clone(&model.model));
    let dataset = &rows.dataset;
    let saved = detach_typed_py_result(
        py,
        "fit",
        move || {
            if let Some(model) = warm_start {
                let start = resolve_warm_start(model.payload(), &formula, dataset, &config)?;
                config.warm_start = Some(start);
            }
            gam::Model::fit(&formula, dataset, &config)?.to_bytes().map_err(unsaved)
        },
        workflow_error_to_pyerr,
    )?;
    open_saved_model(PyBytes::new(py, &saved))
}

/// The error of a fit that ended with a model the engine cannot save: a fault of the engine, not
/// of the fit.
fn unsaved(error: impl std::fmt::Display) -> WorkflowError {
    FitFailure::raised(
        gam::FailureCategory::Invariant,
        format!("failed to serialize model: {error}"),
    )
    .into()
}

/// Select a topology by fitting every candidate on a table and ranking their evidence
/// (`gam_inference::predict::topology_selection`).
///
/// `candidates_json` is a list of pairs of a name and a `TopologyCandidate`, or `null` for
/// the named topologies that take the term's columns.
///
/// Returns the name, score and model of each ranked candidate, best first, and the name, stage,
/// message and typed exception of each failed one.
#[pyfunction]
fn select_topology_table(
    py: Python<'_>,
    rows: PyRef<'_, PyEncodedTable>,
    formula: String,
    candidates_json: &str,
    config_json: String,
) -> PyResult<(
    Vec<(String, f64, PyFittedModel)>,
    Vec<(String, &'static str, String, Option<PyObject>)>,
)> {
    let dataset = &rows.dataset;
    let candidates = serde_json::from_str(candidates_json)
        .map_err(|err| py_value_error(format!("invalid topology candidate: {err}")))?;
    let (ranked, failures) = detach_py_result(py, "select_topology_table", move || {
        let selection = gam_inference::predict::topology_selection::select_topology(
            dataset,
            &formula,
            candidates,
            Some(&config_json),
        )?;
        let ranked = selection
            .ranked
            .into_iter()
            .map(|row| match row.model.to_saved_bytes() {
                Ok(saved) => Ok((row.name, row.score, saved)),
                Err(error) => Err(error.to_string()),
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok((ranked, selection.failures))
    })?;
    let ranked = ranked
        .into_iter()
        .map(|(name, score, saved)| {
            Ok((name, score, PyFittedModel::open(PyBytes::new(py, &saved))?))
        })
        .collect::<PyResult<_>>()?;
    let failures = failures
        .into_iter()
        .map(|failure| {
            let error = failure
                .error
                .map(|error| workflow_error_to_pyerr(error).into_value(py).into_any());
            (failure.name, failure.stage.as_str(), failure.message, error)
        })
        .collect();
    Ok((ranked, failures))
}
