//! What a fitted model says about new rows: predictions with their intervals, residuals,
//! designs and synthetic responses.

use crate::errors::{
    DataError, FormulaError, detach_py_result, detach_typed_py_result, frame_error_to_pyerr,
    py_value_error, workflow_error_to_pyerr,
};
use crate::PyObject;
use crate::saved_model::PyFittedModel;
use crate::survival::survival_surfaces_into_py;
use crate::table::PyEncodedTable;
use gam::data::EncodedDataset;
use gam::families::inference::saved_summary::prediction_model_class_label;
use gam::inference::model::{FittedFamily, FittedModel, PredictModelClass};
use gam_inference::predict::model_frame::{
    ModelFrameError, project_columns_to_model_schema, project_to_model_schema,
};
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::sync::Arc;

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(predict_table, module)?)?;
    module.add_function(wrap_pyfunction!(predict_table_conformal, module)?)?;
    module.add_function(wrap_pyfunction!(predict_table_full_conformal, module)?)?;
    module.add_function(wrap_pyfunction!(transformation_score_table, module)?)?;
    module.add_function(wrap_pyfunction!(latent_conditional_residual_table, module)?)?;
    module.add_function(wrap_pyfunction!(residuals_table, module)?)?;
    module.add_function(wrap_pyfunction!(affine_design_table, module)?)?;
    module.add_function(wrap_pyfunction!(generative_replicates, module)?)?;
    Ok(())
}

/// How to predict.
struct PyPredictOptions {
    /// `Some(level)` asks for standard errors and pointwise bounds at that
    /// coverage; `None` asks for point predictions only.
    interval: Option<f64>,
    time_grid: Option<Vec<f64>>,
    /// The covariance the caller requires. `None` takes the one the fit publishes.
    covariance_mode: Option<gam_inference::predict::InferenceCovarianceMode>,
    /// Also return bounds for a new observation, `Var(mean) + Var(Y | mean)`.
    observation_interval: bool,
}

impl PyPredictOptions {
    fn new(
        interval: Option<f64>,
        covariance_mode: Option<&str>,
        observation_interval: bool,
        time_grid: Option<Vec<f64>>,
    ) -> Result<Self, String> {
        if let Some(level) = interval
            && !(0.0 < level && level < 1.0)
        {
            return Err(format!("prediction interval must be in (0, 1); got {level}"));
        }
        if observation_interval && interval.is_none() {
            return Err("observation_interval=True needs interval=, the coverage of both bands"
                .to_string());
        }
        Ok(Self {
            interval,
            time_grid,
            covariance_mode: parse_covariance_mode(covariance_mode)?,
            observation_interval,
        })
    }

    /// The options as the library's one-value-per-row prediction reads them.
    fn for_table(&self) -> gam_inference::predict::PredictOptions<'static> {
        gam_inference::predict::PredictOptions {
            level: self.interval,
            covariance_mode: self.covariance_mode,
            observation_interval: self.observation_interval,
            ..Default::default()
        }
    }
}

/// Parse the public `covariance_mode` string into the engine enum. `None`
/// keeps the engine default (required smoothing-corrected). The vocabulary is
/// owned by `InferenceCovarianceMode::from_str` — the same parser the CLI's
/// `--covariance-mode` uses — so the accepted spellings cannot drift per
/// frontend.
fn parse_covariance_mode(
    raw: Option<&str>,
) -> Result<Option<gam_inference::predict::InferenceCovarianceMode>, String> {
    raw.map(str::parse).transpose()
}

#[pyfunction(signature = (model, rows, interval, covariance_mode=None, observation_interval=false, time_grid=None))]
fn predict_table(
    py: Python<'_>,
    model: PyRef<'_, PyFittedModel>,
    rows: PyRef<'_, PyEncodedTable>,
    interval: Option<f64>,
    covariance_mode: Option<&str>,
    observation_interval: bool,
    time_grid: Option<Vec<f64>>,
) -> PyResult<PyObject> {
    let options =
        PyPredictOptions::new(interval, covariance_mode, observation_interval, time_grid)
            .map_err(py_value_error)?;
    let dataset = &rows.dataset;
    let model = Arc::clone(&model.model);
    let predicting = Arc::clone(&model);
    detach_typed_py_result(
        py,
        "predict_table",
        move || predict_encoded_table_impl(&predicting, dataset, options),
        frame_error_to_pyerr,
    )?
    .into_py(py, &model)
}

fn predict_encoded_table_impl(
    model: &FittedModel,
    source: &EncodedDataset,
    mut options: PyPredictOptions,
) -> Result<TablePrediction, ModelFrameError> {
    let model_class = model.predict_model_class();
    // A survival prediction evaluates every row at the caller's own times when it
    // supplies them (a study reads each row's own follow-up window, not the
    // whole training range) and at the model's default grid otherwise.
    options.time_grid = match options.time_grid {
        None => default_survival_time_grid_from_model(model, source)
            .map_err(ModelFrameError::Other)?,
        Some(times) => {
            if !matches!(model_class, PredictModelClass::Survival) {
                return Err(ModelFrameError::Other(
                    "time_grid applies to survival models only".to_string(),
                ));
            }
            if times.is_empty() || times.iter().any(|t| !t.is_finite()) {
                return Err(ModelFrameError::Other(
                    "time_grid needs at least one finite time".to_string(),
                ));
            }
            Some(times)
        }
    };
    let dataset = project_to_model_schema(model, source)?;
    let table_options = options.for_table();
    match &options.time_grid {
        Some(times) => gam_inference::predict::predict_survival_surfaces(model, &dataset, &table_options, times)
            .map(|surfaces| TablePrediction::Survival { surfaces, level: options.interval }),
        None => {
            gam_inference::predict::predict_table(model, &dataset, &table_options).map(TablePrediction::Point)
        }
    }
    .map_err(ModelFrameError::Other)
}

/// The times a survival model's surfaces are evaluated at when the caller names none; `None` for a
/// model without surfaces.
fn default_survival_time_grid_from_model(
    model: &FittedModel,
    dataset: &EncodedDataset,
) -> Result<Option<Vec<f64>>, String> {
    if model.predict_model_class() != PredictModelClass::Survival || predicts_own_window(model) {
        return Ok(None);
    }
    Ok(gam::families::survival::predict::default_survival_time_grid(model, dataset)?)
}

/// Whether the model predicts the probability of each row's own window, and so has no surfaces over
/// a time grid.
fn predicts_own_window(model: &FittedModel) -> bool {
    matches!(
        model.payload().family_state,
        FittedFamily::LatentSurvival { .. } | FittedFamily::LatentBinary { .. }
    )
}

/// Distribution-free conformal prediction intervals.
///
/// Runs the standard model-based predictor on `rows`, then replaces
/// the response-scale `mean_lower` / `mean_upper` with the split-conformal
/// interval `μ̂(x) ± q̂·s(x)` calibrated at `conformal_level` from the held-out
/// `calibration_rows` fold. `s(x)` holds the noise of a fresh response, which depends on
/// its prior weight, so a weighted model needs its weight column in both tables; the fold
/// also needs the response. The returned interval carries finite-sample marginal
/// coverage `≥ conformal_level` regardless of model misspecification.
#[pyfunction(signature = (model, rows, calibration_rows, conformal_level, covariance_mode=None))]
fn predict_table_conformal(
    py: Python<'_>,
    model: PyRef<'_, PyFittedModel>,
    rows: PyRef<'_, PyEncodedTable>,
    calibration_rows: PyRef<'_, PyEncodedTable>,
    conformal_level: f64,
    covariance_mode: Option<&str>,
) -> PyResult<PyObject> {
    let covariance_mode = parse_covariance_mode(covariance_mode).map_err(py_value_error)?;
    let model = Arc::clone(&model.model);
    let dataset = rows.for_model(py, &model)?;
    let calibration = calibration_rows.training_rows(py, &model)?;
    let predicting = Arc::clone(&model);
    let prediction = detach_py_result(py, "predict_table_conformal", move || {
        gam_inference::predict::conformal_routes::split_conformal_prediction(
            &predicting,
            &dataset,
            &calibration,
            &gam_inference::predict::PredictOptions {
                level: Some(conformal_level),
                covariance_mode,
                ..Default::default()
            },
        )
    })?;
    prediction_into_py(py, &model, prediction)
}

/// Full-conformal prediction intervals — no held-out calibration fold required
/// (#1098 / #942 Layers 1 and 3).
///
/// Routes `predict(interval='conformal', training_data=...)` to a certified
/// full-conformal set: the saved model carries only the frozen `p x p` penalty
/// `Sλ`, and the labeled `training_rows` — which must
/// contain the response column — supply the design and responses the set
/// augments. Gaussian-identity, Bernoulli-logit, Poisson-log,
/// negative-binomial-log and Gamma-log standard models are supported, with or
/// without an offset. A Gaussian row's set is that of the fit that re-selects
/// the smoothing strength by REML on the augmented rows, which carries the
/// distribution-free finite-sample ≥`conformal_level` marginal-coverage
/// theorem under the symmetry assumptions below. Bernoulli and Poisson rows
/// re-select every smoothing strength by augmented LAML for each label, and a
/// failed selection is an error. The other GLM rows use the certified augmented refit
/// at the frozen penalty. The returned `conformal_certificate` column is `0` (exact_frozen:
/// representable-f64 membership for the stored affine coefficients), `1`
/// (honest_refit enclosure), or `2` (conservative_frozen enclosure), with
/// negative refusal codes otherwise. Layer-1 coordinates do not claim exact
/// real-valued roots; endpoint flags define membership at their f64 values.
/// Coverage statements require exchangeability and a symmetric fixed basis
/// and penalty construction. Returns
/// the same column payload as `predict_table` plus `conformal_set_components`
/// and that column.
///
/// Raises `FormulaError` for ineligible models (prior weights — pointing to split
/// conformal with `calibration=` — unsupported family, …) and
/// `DataError` for a numerical failure.
#[pyfunction(signature = (model, rows, training_rows, conformal_level=0.9))]
fn predict_table_full_conformal(
    py: Python<'_>,
    model: PyRef<'_, PyFittedModel>,
    rows: PyRef<'_, PyEncodedTable>,
    training_rows: PyRef<'_, PyEncodedTable>,
    conformal_level: f64,
) -> PyResult<PyObject> {
    use gam_inference::predict::conformal_routes::FullConformalError;
    let model = Arc::clone(&model.model);
    let dataset = rows.for_model(py, &model)?;
    let training = training_rows.training_rows(py, &model)?;
    let predicting = Arc::clone(&model);
    let prediction = detach_typed_py_result(
        py,
        "predict_table_full_conformal",
        move || {
            gam_inference::predict::conformal_routes::full_conformal_prediction(
                &predicting,
                &dataset,
                &training,
                &gam_inference::predict::PredictOptions { level: Some(conformal_level), ..Default::default() },
            )
        },
        |error| match error {
            FullConformalError::Failed(message) => DataError::new_err(message),
            refused @ (FullConformalError::PriorWeights { .. }
            | FullConformalError::Unsupported(_)) => FormulaError::new_err(refused.to_string()),
        },
    )?;
    prediction_into_py(py, &model, prediction)
}

/// A table prediction as the library returned it.
enum TablePrediction {
    Point(gam_inference::predict::Prediction),
    Survival {
        surfaces: gam_inference::predict::SurvivalSurfaces,
        level: Option<f64>,
    },
}

impl TablePrediction {
    fn into_py(self, py: Python<'_>, model: &FittedModel) -> PyResult<PyObject> {
        match self {
            Self::Point(prediction) => prediction_into_py(py, model, prediction),
            Self::Survival { surfaces, level } => {
                survival_surfaces_into_py(py, &prediction_model_class_label(model), surfaces, level)
            }
        }
    }
}

/// Hands a prediction to Python: the facts its shaper reads off the model, the provenance that is
/// set, and `columns` as an insertion-ordered dict of float64 arrays moved without a copy.
fn prediction_into_py(
    py: Python<'_>,
    model: &FittedModel,
    prediction: gam_inference::predict::Prediction,
) -> PyResult<PyObject> {
    let out = PyDict::new(py);
    out.set_item("model_class", prediction_model_class_label(model))?;
    out.set_item("point_column", model.prediction_point_column())?;
    if let Some(curves) = model.expectile_curve_columns() {
        out.set_item("point_columns", curves)?;
    }
    for (key, value) in [
        ("interval_method", prediction.interval_method.as_deref()),
        (
            "covariance_source",
            prediction.uncertainty_covariance.map(|mode| mode.as_str()),
        ),
        (
            "point_covariance_source",
            prediction.point_covariance.map(|mode| mode.as_str()),
        ),
        ("point_covariance_note", prediction.point_note.as_deref()),
        ("missing_mean_note", prediction.missing_mean_note.as_deref()),
    ] {
        if let Some(value) = value {
            out.set_item(key, value)?;
        }
    }
    let columns = PyDict::new(py);
    for (name, values) in prediction.columns {
        columns.set_item(name, values.into_pyarray(py))?;
    }
    out.set_item("columns", columns)?;
    Ok(out.into_any().unbind())
}

/// Evaluate the labelled-data CTM score `Phi^-1(F_hat(y_i | x_i))`.
/// Ordinary `predict_table` remains response-scale `E[Y|x]`; keeping these as
/// distinct typed entries prevents a conditional mean from being consumed as
/// a generated marginal-slope regressor.
#[pyfunction]
fn transformation_score_table<'py>(
    py: Python<'py>,
    model: PyRef<'_, PyFittedModel>,
    rows: PyRef<'_, PyEncodedTable>,
) -> PyResult<Py<PyArray1<f64>>> {
    let model = Arc::clone(&model.model);
    let dataset = &rows.dataset;
    let scores = detach_typed_py_result(
        py,
        "transformation_score_table",
        move || gam_inference::predict::model_frame::transformation_scores(&model, dataset),
        frame_error_to_pyerr,
    )?;
    Ok(scores.into_pyarray(py).unbind())
}

/// The declared conditional latent law's standardized residual
/// `ζ = (z − m(a))/√v(a)` of a saved marginal-slope model on new rows, through
/// the map its fit applied. `None` when the fit consumed no
/// conditional law. The frame needs the score and the conditioning covariates,
/// not a survival model's time columns.
#[pyfunction]
fn latent_conditional_residual_table<'py>(
    py: Python<'py>,
    model: PyRef<'_, PyFittedModel>,
    rows: PyRef<'_, PyEncodedTable>,
) -> PyResult<Option<Py<PyArray1<f64>>>> {
    let model = Arc::clone(&model.model);
    let source = &rows.dataset;
    let residual = detach_typed_py_result(
        py,
        "latent_conditional_residual_table",
        move || {
            let columns = model
                .latent_conditional_residual_columns()
                .map_err(ModelFrameError::Other)?;
            let dataset = project_columns_to_model_schema(
                &model, source, &columns,
            )?;
            model
                .latent_conditional_residual(dataset.values.view(), &dataset.column_map())
                .map_err(|error| ModelFrameError::Other(error.to_string()))
        },
        frame_error_to_pyerr,
    )?;
    Ok(residual.map(|values| values.into_pyarray(py).unbind()))
}

/// Per-row residuals of type `kind` (`response`, `working`, `deviance`,
/// `pearson`) of a saved standard model on labeled rows; the rows must carry
/// the response (and the weight/offset columns the model was fit with).
#[pyfunction]
fn residuals_table<'py>(
    py: Python<'py>,
    model: PyRef<'_, PyFittedModel>,
    rows: PyRef<'_, PyEncodedTable>,
    kind: String,
) -> PyResult<Py<PyArray1<f64>>> {
    let kind = kind
        .parse::<gam::solver::pirls::ResidualKind>()
        .map_err(py_value_error)?;
    let model = Arc::clone(&model.model);
    let dataset = rows.training_rows(py, &model)?;
    let residuals = detach_typed_py_result(
        py,
        "residuals_table",
        move || {
            gam::families::inference::saved_residuals::saved_model_residuals(&model, &dataset, kind)
        },
        workflow_error_to_pyerr,
    )?;
    Ok(residuals.into_pyarray(py).unbind())
}

/// The fitted predictor at the rows as `offset + matrix * coefficients`, with the covariances of the
/// coefficients.
#[pyfunction]
fn affine_design_table(
    py: Python<'_>,
    model: PyRef<'_, PyFittedModel>,
    rows: PyRef<'_, PyEncodedTable>,
) -> PyResult<Py<PyDict>> {
    let model = Arc::clone(&model.model);
    let dataset = rows.for_model(py, &model)?;
    let (affine, matrix, gradient) = detach_py_result(py, "affine_design_table", move || {
        let affine = gam_inference::predict::model_frame::affine_design_for_model_frame(&model, &dataset)?;
        let matrix = affine.matrix.try_to_dense_by_chunks("affine design")?;
        let gradient = affine.learned_link_gradient(&matrix);
        Ok((affine, matrix, gradient))
    })?;
    let matrix = matrix.into_pyarray(py);
    // Without a learned link the predictor is linear in its coefficients: the matrix is its gradient.
    let gradient = gradient.map_or_else(|| matrix.clone(), |gradient| gradient.into_pyarray(py));
    let out = PyDict::new(py);
    out.set_item("matrix", matrix)?;
    out.set_item("eta_gradient", gradient)?;
    out.set_item("offset", affine.offset.into_pyarray(py))?;
    out.set_item("coefficients", affine.coefficients.into_pyarray(py))?;
    out.set_item("coefficient_frame", affine.coefficient_frame.name())?;
    let center = affine.covariances.center.map(|center| center.into_pyarray(py));
    out.set_item("posterior_center", center)?;
    for (name, covariance) in [
        ("covariance_conditional", affine.covariances.conditional),
        ("covariance_smoothing_corrected", affine.covariances.smoothing_corrected),
        ("covariance_frequentist", affine.covariances.frequentist),
    ] {
        out.set_item(name, covariance.map(|matrix| matrix.into_pyarray(py)))?;
    }
    Ok(out.unbind())
}

/// Synthetic response vectors from the fitted predictive distribution, `(n_draws, n_rows)`
/// (#1057). Draw `first_draw + i` has a random stream of its own, so the draws do not
/// depend on how a caller splits them into calls.
#[pyfunction]
fn generative_replicates<'py>(
    py: Python<'py>,
    model: PyRef<'_, PyFittedModel>,
    rows: PyRef<'_, PyEncodedTable>,
    first_draw: usize,
    n_draws: usize,
    seed: u64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let model = Arc::clone(&model.model);
    let dataset = rows.for_model(py, &model)?;
    let draws = detach_py_result(py, "generative_replicates", move || {
        let spec = gam_inference::predict::generative_spec_for_saved_model(&model, &dataset)?;
        gam::inference::generative::sampleobservation_seeded_replicates(
            &spec, first_draw, n_draws, seed,
        )
        .map_err(|error| error.to_string())
    })?;
    Ok(draws.into_pyarray(py))
}

#[cfg(test)]
mod prediction_payload_tests {
    use super::parse_covariance_mode;
    use gam_inference::predict::InferenceCovarianceMode;

    #[test]
    fn public_covariance_modes_are_exact_and_default_to_required_smoothing() {
        assert_eq!(parse_covariance_mode(None).expect("default mode"), None);
        assert_eq!(
            parse_covariance_mode(Some("conditional")).expect("conditional mode"),
            Some(InferenceCovarianceMode::Conditional)
        );
        assert_eq!(
            parse_covariance_mode(Some("smoothing")).expect("smoothing mode"),
            Some(InferenceCovarianceMode::SmoothingCorrected)
        );
        assert!(
            parse_covariance_mode(Some("required")).is_err(),
            "the removed compatibility spelling must not remain as a dead mode"
        );
    }
}
