//! Scores of predictions against what was observed.

use crate::errors::py_value_error;
use ndarray::Array1;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(diagnostics_from_predictions, module)?)?;
    module.add_function(wrap_pyfunction!(auc_from_predictions, module)?)?;
    module.add_function(wrap_pyfunction!(brier_from_predictions, module)?)?;
    module.add_function(wrap_pyfunction!(log_loss_from_predictions, module)?)?;
    module.add_function(wrap_pyfunction!(nagelkerke_r2_from_predictions, module)?)?;
    module.add_function(wrap_pyfunction!(gaussian_log_loss_from_predictions, module)?)?;
    module.add_function(wrap_pyfunction!(gaussian_prediction_scores_from_predictions, module)?)?;
    module.add_function(wrap_pyfunction!(classification_metrics, module)?)?;
    module.add_function(wrap_pyfunction!(survival_concordance, module)?)?;
    module.add_function(wrap_pyfunction!(survival_score_grid_from_times, module)?)?;
    module.add_function(wrap_pyfunction!(survival_null_curve_from_train, module)?)?;
    module.add_function(wrap_pyfunction!(survival_lifted_metrics_from_predictions, module)?)?;
    Ok(())
}

#[pyfunction]
fn diagnostics_from_predictions(
    py: Python<'_>,
    observed: Vec<f64>,
    predicted_mean: Vec<f64>,
) -> PyResult<Py<PyDict>> {
    let diagnostics =
        gam::inference::diagnostics::diagnostics_from_predictions(&observed, &predicted_mean)
            .map_err(py_value_error)?;

    let metrics = PyDict::new(py);
    metrics.set_item("n_obs", diagnostics.n_obs)?;
    metrics.set_item("mae", diagnostics.mae)?;
    metrics.set_item("rmse", diagnostics.rmse)?;
    metrics.set_item("bias", diagnostics.bias)?;
    if let Some(r_squared) = diagnostics.r_squared {
        metrics.set_item("r_squared", r_squared)?;
    }

    let out = PyDict::new(py);
    out.set_item("residuals", PyList::new(py, diagnostics.residuals)?)?;
    out.set_item("metrics", metrics)?;
    Ok(out.unbind())
}

#[pyfunction]
fn auc_from_predictions(observed: Vec<f64>, predicted_mean: Vec<f64>) -> PyResult<f64> {
    gam::inference::diagnostics::auc_from_predictions(&observed, &predicted_mean)
        .map_err(py_value_error)
}

#[pyfunction]
fn brier_from_predictions(observed: Vec<f64>, predicted_mean: Vec<f64>) -> PyResult<f64> {
    gam::inference::diagnostics::brier_from_predictions(&observed, &predicted_mean)
        .map_err(py_value_error)
}

#[pyfunction]
fn log_loss_from_predictions(observed: Vec<f64>, predicted_mean: Vec<f64>) -> PyResult<f64> {
    gam::inference::diagnostics::binary_log_loss_from_predictions(&observed, &predicted_mean)
        .map_err(py_value_error)
}

#[pyfunction]
fn nagelkerke_r2_from_predictions(
    observed: Vec<f64>,
    predicted_mean: Vec<f64>,
    null_mean: f64,
) -> PyResult<Option<f64>> {
    gam::inference::diagnostics::nagelkerke_r_squared_from_predictions(
        &observed,
        &predicted_mean,
        null_mean,
    )
    .map_err(py_value_error)
}

#[pyfunction]
fn gaussian_log_loss_from_predictions(
    observed: Vec<f64>,
    predicted_mean: Vec<f64>,
    sigma: Vec<f64>,
) -> PyResult<f64> {
    gam::inference::diagnostics::gaussian_log_loss_from_predictions(
        &observed,
        &predicted_mean,
        &sigma,
    )
    .map_err(py_value_error)
}

#[pyfunction]
fn gaussian_prediction_scores_from_predictions(
    py: Python<'_>,
    observed: Vec<f64>,
    predicted_mean: Vec<f64>,
    sigma: Vec<f64>,
) -> PyResult<Py<PyDict>> {
    let diag =
        gam::inference::diagnostics::diagnostics_from_predictions(&observed, &predicted_mean)
            .map_err(py_value_error)?;
    let logloss = gam::inference::diagnostics::gaussian_log_loss_from_predictions(
        &observed,
        &predicted_mean,
        &sigma,
    )
    .map_err(py_value_error)?;

    let out = PyDict::new(py);
    out.set_item("n_obs", diag.n_obs)?;
    out.set_item("rmse", diag.rmse)?;
    out.set_item("mse", diag.rmse * diag.rmse)?;
    out.set_item("mae", diag.mae)?;
    out.set_item("bias", diag.bias)?;
    out.set_item("logloss", logloss)?;
    match diag.r_squared {
        Some(r2) => out.set_item("r2", r2)?,
        None => out.set_item("r2", py.None())?,
    }
    Ok(out.unbind())
}

#[pyfunction(signature = (observed, predicted_mean, null_mean = None))]
fn classification_metrics(
    py: Python<'_>,
    observed: Vec<f64>,
    predicted_mean: Vec<f64>,
    null_mean: Option<f64>,
) -> PyResult<Py<PyDict>> {
    let metrics = gam::inference::diagnostics::classification_metrics_from_predictions(
        &observed,
        &predicted_mean,
        null_mean,
    )
    .map_err(py_value_error)?;
    let out = PyDict::new(py);
    out.set_item("auc", metrics.auc)?;
    out.set_item("pr_auc", metrics.precision_recall_auc)?;
    out.set_item("brier", metrics.brier)?;
    out.set_item("logloss", metrics.log_loss)?;
    match metrics.nagelkerke_r_squared {
        Some(value) => out.set_item("nagelkerke_r2", value)?,
        None => out.set_item("nagelkerke_r2", py.None())?,
    }
    out.set_item("ece", metrics.expected_calibration_error)?;
    Ok(out.unbind())
}

/// Harrell's C-index, NaN when no pair of rows can be compared.
#[pyfunction]
fn survival_concordance(
    event_times: Vec<f64>,
    risk_score: Vec<f64>,
    events: Vec<f64>,
) -> PyResult<f64> {
    if event_times.len() != risk_score.len() || event_times.len() != events.len() {
        return Err(py_value_error(format!(
            "survival_concordance length mismatch: times={} risk={} events={}",
            event_times.len(),
            risk_score.len(),
            events.len()
        )));
    }
    Ok(gam::families::survival::predict::harrell_concordance(&event_times, &events, &risk_score)
        .unwrap_or(f64::NAN))
}

#[pyfunction]
fn survival_score_grid_from_times<'py>(
    py: Python<'py>,
    train_times: Vec<f64>,
) -> PyResult<Py<PyArray1<f64>>> {
    let grid = gam::families::survival::predict::survival_score_grid(&train_times);
    Ok(Array1::from_vec(grid).into_pyarray(py).unbind())
}

/// The marginal (covariate-free) Kaplan-Meier survival curve fit on the
/// training sample, evaluated at `grid`. This is the "null model" baseline
/// [`survival_lifted_metrics_from_predictions`] scores a model's calibrated
/// survival matrix against.
#[pyfunction]
fn survival_null_curve_from_train<'py>(
    py: Python<'py>,
    train_times: Vec<f64>,
    train_events: Vec<f64>,
    grid: Vec<f64>,
) -> PyResult<Py<PyArray1<f64>>> {
    if train_times.len() != train_events.len() {
        return Err(py_value_error(format!(
            "survival_null_curve_from_train length mismatch: times={} events={}",
            train_times.len(),
            train_events.len()
        )));
    }
    let curve = gam::families::survival::predict::KaplanMeier::fit(&train_times, &train_events)
        .on_grid(&grid);
    Ok(Array1::from_vec(curve).into_pyarray(py).unbind())
}

#[pyfunction(signature = (event_times, events, grid, survival_matrix, null_survival_matrix = None))]
fn survival_lifted_metrics_from_predictions<'py>(
    py: Python<'py>,
    event_times: Vec<f64>,
    events: Vec<f64>,
    grid: Vec<f64>,
    survival_matrix: PyReadonlyArray2<'py, f64>,
    null_survival_matrix: Option<PyReadonlyArray2<'py, f64>>,
) -> PyResult<Py<PyDict>> {
    let scores = gam::families::survival::predict::survival_prediction_scores(
        &event_times,
        &events,
        &grid,
        survival_matrix.as_array(),
        null_survival_matrix.as_ref().map(|matrix| matrix.as_array()),
    );
    let out = PyDict::new(py);
    out.set_item("brier", scores.brier)?;
    out.set_item("hazard_quadratic_score", scores.hazard_quadratic_score)?;
    out.set_item("logloss", scores.logloss)?;
    out.set_item("lifted_brier", scores.lifted_brier)?;
    out.set_item("lifted_hazard_quadratic_score", scores.lifted_hazard_quadratic_score)?;
    out.set_item("lifted_logloss", scores.lifted_logloss)?;
    out.set_item("nagelkerke_r2", scores.nagelkerke_r2)?;
    Ok(out.unbind())
}
