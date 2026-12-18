//! Scores of predictions against what was observed.

use crate::errors::{DataError, py_value_error};
use gam::families::survival::predict::{
    KaplanMeier, harrell_concordance, survival_prediction_scores, survival_score_grid,
};
use gam::families::survival::{SurvivalSurface, SurvivalSurfaceKind};
use ndarray::{Array2, aview1};
use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(diagnostics_from_predictions, module)?)?;
    module.add_function(wrap_pyfunction!(classification_metrics, module)?)?;
    module.add_function(wrap_pyfunction!(survival_concordance, module)?)?;
    module.add_function(wrap_pyfunction!(survival_metrics, module)?)?;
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

/// An error unless each of `rows` has a time that a fit would take, and an event or none.
fn require_outcomes(event_times: &[f64], events: &[f64], rows: usize) -> PyResult<()> {
    if (event_times.len(), events.len()) != (rows, rows) {
        return Err(DataError::new_err(format!(
            "{rows} rows are predicted, but event_times has {} values and events {}",
            event_times.len(),
            events.len()
        )));
    }
    if let Some(row) = event_times.iter().position(|time| !(time.is_finite() && *time > 0.0)) {
        return Err(DataError::new_err(format!(
            "event_times must be finite and positive, but row {row} has {}",
            event_times[row]
        )));
    }
    if let Some(row) = events.iter().position(|&event| event != 0.0 && event != 1.0) {
        return Err(DataError::new_err(format!(
            "events must be 1 where the event happened and 0 where follow-up ended without it, \
             but row {row} has {}",
            events[row]
        )));
    }
    Ok(())
}

/// Harrell's C-index, NaN when no pair of rows can be compared. Without `risk_score` the rows are
/// ranked by their `cumulative_hazard` at the largest of `event_times`.
#[pyfunction]
#[pyo3(signature = (times, cumulative_hazard, event_times, events, risk_score=None))]
fn survival_concordance<'py>(
    times: PyReadonlyArray1<'py, f64>,
    cumulative_hazard: PyReadonlyArray2<'py, f64>,
    event_times: Vec<f64>,
    events: Vec<f64>,
    risk_score: Option<Vec<f64>>,
) -> PyResult<f64> {
    let (times, curves) = (times.as_array(), cumulative_hazard.as_array());
    let rows = curves.nrows();
    require_outcomes(&event_times, &events, rows)?;
    let risk_score = match risk_score {
        Some(score) if score.len() == rows => score,
        Some(score) => {
            return Err(DataError::new_err(format!(
                "{rows} rows are predicted, but risk_score has {} values",
                score.len()
            )));
        }
        None => {
            let last = event_times.iter().copied().fold(0.0, f64::max);
            SurvivalSurface::new(SurvivalSurfaceKind::CumulativeHazard, times, curves)
                .and_then(|surface| surface.interpolate(aview1(&[last])))
                .map_err(py_value_error)?
                .column(0)
                .to_vec()
        }
    };
    Ok(harrell_concordance(&event_times, &events, &risk_score).unwrap_or(f64::NAN))
}

/// The scores of the survival curves `curves` at `times` that need no other prediction, with the
/// Kaplan-Meier curve of the same rows as the reference. A score without a value is NaN.
#[pyfunction]
fn survival_metrics<'py>(
    py: Python<'py>,
    times: PyReadonlyArray1<'py, f64>,
    curves: PyReadonlyArray2<'py, f64>,
    event_times: Vec<f64>,
    events: Vec<f64>,
) -> PyResult<Py<PyDict>> {
    let (times, curves) = (times.as_array(), curves.as_array());
    require_outcomes(&event_times, &events, curves.nrows())?;
    let grid = survival_score_grid(&event_times);
    let curves = SurvivalSurface::new(SurvivalSurfaceKind::Survival, times, curves)
        .and_then(|surface| surface.interpolate(aview1(&grid)))
        .map_err(py_value_error)?;
    let reference = KaplanMeier::fit(&event_times, &events).on_grid(&grid);
    let reference = Array2::from_shape_fn(curves.raw_dim(), |(_, time)| reference[time]);
    let scores = survival_prediction_scores(
        &event_times,
        &events,
        &grid,
        curves.view(),
        Some(reference.view()),
    );
    let out = PyDict::new(py);
    for (name, score) in [
        ("brier", scores.brier),
        ("brier_skill", scores.lifted_brier),
        ("logloss", scores.logloss),
    ] {
        out.set_item(name, score.unwrap_or(f64::NAN))?;
    }
    Ok(out.unbind())
}
