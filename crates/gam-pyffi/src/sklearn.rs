//! What a scikit-learn estimator asks about a formula before it fits it.

use gam::data::DataError;
use gam::families::fit_orchestration::formula_columns;
use gam::terms::inference::formula_dsl::{
    AUTOMATIC_REST_TERM, formula_response_column, formula_with_response, parse_formula,
};
use pyo3::prelude::*;

use crate::errors::{data_error_to_pyerr, py_value_error};

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(sklearn_fit_metadata, module)?)
}

/// The formula to fit on a table with these `columns`, its features, the name of its response,
/// and a free column name for weights.
///
/// `target` is the column that the caller names as the response, and `external` says that the
/// response comes beside the table. No formula is `.`, every column.
#[pyfunction]
fn sklearn_fit_metadata(
    columns: Vec<String>,
    formula: Option<&str>,
    target: Option<String>,
    external: bool,
) -> PyResult<(String, Vec<String>, String, String)> {
    let formula = formula.unwrap_or(AUTOMATIC_REST_TERM);
    let replaced = external || target.is_some();
    let target = match target.or_else(|| formula_response_column(formula)) {
        Some(name) => name,
        None if external => "y".to_string(),
        None => {
            return Err(py_value_error(
                "formula must include a response when y is not provided; without a formula, \
                 pass y (an array or the name of the target column)"
                    .to_string(),
            ));
        }
    };
    let in_table = columns.contains(&target);
    if external && in_table {
        return Err(py_value_error(format!(
            "target column '{target}' already exists in the feature table"
        )));
    }
    if !external && !in_table {
        let places = columns.iter().cloned().zip(0..).collect();
        let missing = DataError::column_not_found(&places, &target, Some("response"));
        return Err(data_error_to_pyerr(missing));
    }
    let formula = if replaced {
        formula_with_response(formula, &target).map_err(py_value_error)?
    } else {
        formula.to_string()
    };
    let mut weights = "sample_weight".to_string();
    while weights == target || columns.contains(&weights) {
        weights.push('_');
    }
    let features: Vec<String> = columns.into_iter().filter(|column| *column != target).collect();
    // scikit-learn asks that a table of the wrong width be refused with its width. A formula
    // that does not parse is left to the fit.
    if let Some(absent) = parse_formula(&formula)
        .ok()
        .and_then(|parsed| formula_columns(&parsed).ok())
        .and_then(|read| read.into_iter().find(|name| *name != target && !features.contains(name)))
    {
        return Err(py_value_error(format!(
            "the formula '{formula}' reads the column '{absent}', but X has {} feature(s): {}",
            features.len(),
            features.join(", ")
        )));
    }
    Ok((formula, features, target, weights))
}
