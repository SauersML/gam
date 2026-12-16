//! What a fitted model says about new rows: predictions with their intervals, residuals,
//! designs and synthetic responses.

use crate::errors::{
    DataError, FormulaError, detach_py_result, detach_typed_py_result, frame_error_to_pyerr,
    py_value_error,
};
use crate::PyObject;
use crate::saved_model::PyFittedModel;
use crate::survival::{CompetingRisksTable, survival_model_class, survival_prediction_into_py};
use crate::table::PyEncodedTable;
use gam::data::EncodedDataset;
use gam::families::fit_orchestration::{resolve_offset_column, resolve_weight_column};
use gam::families::inference::saved_summary::prediction_model_class_label;
use gam::families::survival::predict::fit_result_from_saved_model_for_prediction;
use gam::inference::model::{FittedModel, PredictModelClass};
use gam_predict::FittedModelPredictExt;
use gam_predict::input::build_predict_input_for_model;
use gam_predict::model_frame::{
    ModelFrameError, project_columns_to_model_schema, project_to_model_schema,
};
use ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::collections::BTreeMap;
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
    covariance_mode: Option<gam_predict::InferenceCovarianceMode>,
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
        Ok(Self {
            interval,
            time_grid,
            covariance_mode: parse_covariance_mode(covariance_mode)?,
            observation_interval,
        })
    }
}

/// Parse the public `covariance_mode` string into the engine enum. `None`
/// keeps the engine default (required smoothing-corrected). The vocabulary is
/// owned by `InferenceCovarianceMode::from_str` — the same parser the CLI's
/// `--covariance-mode` uses — so the accepted spellings cannot drift per
/// frontend.
fn parse_covariance_mode(
    raw: Option<&str>,
) -> Result<Option<gam_predict::InferenceCovarianceMode>, String> {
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
    detach_typed_py_result(
        py,
        "predict_table",
        move || predict_encoded_table_impl(&model, dataset, options),
        frame_error_to_pyerr,
    )?
    .into_py(py)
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
    predict_dataset_with_options_impl(model, model_class, dataset, &options)
        .map_err(ModelFrameError::Other)
}

fn default_survival_time_grid_from_model(
    model: &FittedModel,
    dataset: &EncodedDataset,
) -> Result<Option<Vec<f64>>, String> {
    if !matches!(model.predict_model_class(), PredictModelClass::Survival) {
        return Ok(None);
    }
    let training_hi =
        gam::families::survival::predict::survival_training_time_upper_bound(model.payload());
    gam::families::survival::predict::default_survival_time_grid(
        model.payload().formula.as_str(),
        dataset,
        training_hi,
    )
}

fn predict_dataset_with_options_impl(
    model: &FittedModel,
    model_class: PredictModelClass,
    dataset: EncodedDataset,
    options: &PyPredictOptions,
) -> Result<TablePrediction, String> {
    if matches!(model_class, PredictModelClass::Survival) {
        return predict_table_survival(model, &dataset, options);
    }
    let (columns, provenance) = predict_columns(model, dataset, options)?;
    Ok(TablePrediction::Point(PredictionPayload {
        columns,
        model_class: prediction_model_class_label(model),
        point_column: model_class.point_column(),
        point_columns: model.expectile_curve_columns(),
        // The plain dataset predict path returns the model-based credible /
        // predictive band (or no interval at all); a conformal provenance tag
        // is only attached by the dedicated conformal predict entries.
        interval_method: None,
        // Result-owned provenance (#2296): both fields come from what the
        // evaluator reports it consumed, never from the request string. The
        // curved-link posterior-mean point is conditional by definition even
        // when the band is smoothing-corrected, so the two are separate tags.
        covariance_source: provenance
            .uncertainty
            .map(|source| source.as_str().to_string()),
        point_covariance_source: provenance.point.map(|source| source.as_str().to_string()),
        point_covariance_note: provenance.point_note,
    }))
}

/// Result-owned covariance provenance for a `predict_columns` call (#2296):
/// what the evaluator actually consumed for the point estimate and for the
/// attached SE/band. Presenters serialize these values; the request string is
/// never evidence.
struct PredictColumnsCovarianceProvenance {
    point: Option<gam_predict::InferenceCovarianceMode>,
    uncertainty: Option<gam_predict::InferenceCovarianceMode>,
    /// What the posterior-mean point is conditional on when the fit withheld its
    /// covariance (gam#2985).
    point_note: Option<String>,
}

fn predict_columns(
    model: &FittedModel,
    dataset: EncodedDataset,
    options: &PyPredictOptions,
) -> Result<
    (
        BTreeMap<String, Vec<f64>>,
        PredictColumnsCovarianceProvenance,
    ),
    String,
> {
    let col_map = dataset.column_map();
    // Spline-scan saved model (#1030/#1034): replay the exact Gaussian bridge
    // per row (identity link, η == mean). No design reconstruction, no
    // predictor. SE/intervals come from the exact posterior variance.
    if let Some((feature_column, fit)) = model.saved_spline_scan().map_err(String::from)? {
        // #2296: the scan bridge's exact posterior variance is conditional on
        // the profiled smoothing parameter — the COMPLETE uncertainty story
        // for this model class (lambda is profiled; no corrected object
        // exists to misrepresent). An EXPLICIT smoothing-corrected request
        // therefore refuses rather than silently delivering conditional
        // bands under a corrected policy, while the DEFAULT (no mode named)
        // resolves to the class's best-available definition and is labeled
        // `conditional` in the result-owned provenance below — never an ad
        // hoc scan label, never an unlabeled substitution.
        if options.interval.is_some()
            && options.covariance_mode
                == Some(gam_predict::InferenceCovarianceMode::SmoothingCorrected)
        {
            return Err(
                "exact spline-scan uncertainty carries only the conditional-on-\u{3bb}\u{302} \
                 posterior variance; a smoothing-corrected (Vp) band is not persisted for \
                 scan fits (#2296). Pass covariance_mode=\"conditional\" (or omit the mode) to accept \
                 labeled conditional intervals."
                    .to_string(),
            );
        }
        let col = *col_map.get(feature_column).ok_or_else(|| {
            format!("prediction data is missing the model's feature column '{feature_column}'")
        })?;
        let n = dataset.values.nrows();
        let mut eta = Vec::with_capacity(n);
        let mut se = Vec::with_capacity(n);
        for (i, &x) in dataset.values.column(col).iter().enumerate() {
            let (m, v) = fit
                .predict(x)
                .map_err(|e| format!("spline-scan predict failed at row {i}: {e}"))?;
            eta.push(m);
            se.push(v.max(0.0).sqrt());
        }
        let mut columns = BTreeMap::<String, Vec<f64>>::new();
        columns.insert("linear_predictor_plugin".to_string(), eta.clone());
        columns.insert("mean_plugin".to_string(), eta.clone());
        columns.insert("posterior_mean".to_string(), eta.clone());
        if let Some(confidence_level) = options.interval {
            // `σ̂²` is profiled from the training data, so both bands' pivot is
            // Student-t on the scan's restricted degrees of freedom, not normal.
            let z = gam_predict::IntervalReference::StudentT {
                degrees_of_freedom: fit.residual_degrees_of_freedom(),
            }
            .central_multiplier(confidence_level)
            .map_err(|error| error.to_string())?;
            let lower: Vec<f64> = eta.iter().zip(&se).map(|(m, s)| m - z * s).collect();
            let upper: Vec<f64> = eta.iter().zip(&se).map(|(m, s)| m + z * s).collect();
            // Observation (predictive) interval (#1047): the scan IS the exact
            // Gaussian smoothing-spline posterior, so the response-scale
            // predictive variance is `Var(f(x*)) + σ²` where `Var(f(x*)) = se²`
            // is the off-knot posterior variance from the bridge and
            // `fit.sigma2` is the profiled Gaussian observation variance. The
            // confidence band uses `se` alone; the observation band inflates by
            // σ². Both scale with σ², so both read the same Student-t `z`.
            // Identity link means no response-scale transform is needed.
            if options.observation_interval {
                let obs_se: Vec<f64> = se
                    .iter()
                    .map(|s| (s * s + fit.sigma2).max(0.0).sqrt())
                    .collect();
                let obs_lower: Vec<f64> = eta.iter().zip(&obs_se).map(|(m, s)| m - z * s).collect();
                let obs_upper: Vec<f64> = eta.iter().zip(&obs_se).map(|(m, s)| m + z * s).collect();
                columns.insert("observation_lower".to_string(), obs_lower);
                columns.insert("observation_upper".to_string(), obs_upper);
            }
            // Identity link: the response IS the linear predictor, so both
            // scales share one posterior SD.
            columns.insert("linear_predictor_standard_error".to_string(), se.clone());
            columns.insert("posterior_mean_standard_error".to_string(), se);
            columns.insert("posterior_mean_lower".to_string(), lower);
            columns.insert("posterior_mean_upper".to_string(), upper);
        }
        return Ok((
            columns,
            PredictColumnsCovarianceProvenance {
                point: None,
                uncertainty: options
                    .interval
                    .map(|_| gam_predict::InferenceCovarianceMode::Conditional),
                point_note: None,
            },
        ));
    }
    let offset = resolve_offset_column(&dataset, &col_map, model.offset_column.as_deref())?;
    let offset_noise =
        resolve_offset_column(&dataset, &col_map, model.noise_offset_column.as_deref())?;
    // Resolve the analytic prior-weights column from the PREDICTION frame exactly
    // as `generative_replicates_impl`/`sample_replicates` does (#2077). A weighted
    // Gaussian fit has `Var(y_i) = σ²/w_i`, so the analytic observation
    // (prediction) interval's conditional response variance is per-row `σ̂²/w_i`,
    // not the pooled scalar `σ̂²` broadcast to every row. `resolve_weight_column`
    // returns unit weights when the model carried no weight column, and we only
    // forward weights when the model was actually fitted with a weight column that
    // is present in the prediction frame — so unweighted fits stay byte-identical
    // and a missing column degrades to unit weights (the correct default).
    let weight_column = model
        .weight_column
        .as_deref()
        .filter(|name| col_map.contains_key(*name));
    let observation_prior_weights = match weight_column {
        Some(_) => Some(resolve_weight_column(&dataset, &col_map, weight_column)?),
        None => None,
    };
    let predict_input = build_predict_input_for_model(
        &model,
        dataset.values.view(),
        &col_map,
        model.training_headers.as_ref(),
        &offset,
        &offset_noise,
        false,
    )?;
    let predictor = model
        .predictor()
        .map_err(|reason| format!("saved model could not construct a predictor: {reason}"))?;
    let fit = fit_result_from_saved_model_for_prediction(model)?;

    let mut columns = BTreeMap::<String, Vec<f64>>::new();
    // SPEC: the posterior mean `E[g⁻¹(Xβ)]` is *always* the default point
    // estimate (never the plug-in mode `g⁻¹(Xβ̂)`). The integral is only
    // observably distinct from the plug-in when the inverse link is curved
    // over the posterior's support, so `FittedModel::prediction_uses_posterior_mean`
    // — the single predicate shared with the CLI's `gam predict` — selects the
    // posterior-mean path for exactly those models and keeps the cheaper,
    // exact plug-in for effectively-linear ones (identity-link Gaussian, …).
    // Reported point estimates therefore match the CLI default row-for-row.
    let uses_posterior_mean = model.prediction_uses_posterior_mean();
    // Issue #342 — single uncertainty knob: `interval` is the only switch.
    // `Some(level)` means "quantify uncertainty at this coverage and return
    // SE + CI bounds"; `None` means "point predictions only". The earlier
    // overlapping `with_uncertainty` boolean has been removed: it was
    // strictly weaker than `interval` (SE is a strict subset of
    // SE + bounds), and supporting both forced callers to learn two
    // partially-redundant flags. Migration: `with_uncertainty=True` →
    // `interval=0.95`.
    //
    // Issue #398: the point prediction is a property of the model and the
    // inputs, never of whether an interval was requested — `interval` only
    // *adds* std_error/mean_lower/mean_upper columns and never shifts `mean`
    // or `linear_predictor`. That invariant holds on both axes here: the
    // posterior-mean vs plug-in choice is driven solely by the model
    // (`uses_posterior_mean`), and within each axis the interval and
    // no-interval branches report the identical point.
    //
    // User-facing column names follow issue #310: the engine's internal labels
    // ("eta", "effective_se", "effective_variance") are renamed at the FFI
    // boundary to linear_predictor / std_error, and effective_variance is
    // dropped (== std_error ** 2). The internal Rust fields keep their
    // theoretic names because they describe the math object.
    // The `(interval × curved link)` decision table is owned by
    // `gam_predict::interval_policy::resolve_prediction_request` and shared with
    // the CLI's `gam predict`. Both surfaces used to carry their own copy of
    // these four arms and had diverged (issue #2470); the FFI's copy silently
    // substituted the LINK-scale `eta_standard_error` when the response-scale SE
    // was absent, emitting a dimensionally different quantity under the
    // documented response-scale `std_error` column. The shared table refuses
    // instead, which is the CLI's rule and the correct one.
    // No mode named means the definition the fit PUBLISHES (the one
    // `summary()` prices its SEs from), never a silent substitution: the
    // result carries the resolved source (#2296, #2779). An explicit mode is
    // a requirement and refuses when the fit cannot supply it.
    let covariance_mode = options.covariance_mode
        .unwrap_or_else(|| fit.published_covariance_mode());
    // V∞ §5: price the measure-jet terms' off-support ignorance over the RAW rows;
    // the predict input above clips the design input to the training ranges.
    // Only an interval consumes it.
    let extrapolation_variance = if options.interval.is_some() {
        model
            .measure_jet_extrapolation_variance(dataset.values.view(), &col_map)
            .map_err(String::from)?
    } else {
        None
    };
    let request = gam_predict::interval_policy::PredictionRequest {
        interval: options.interval,
        covariance_mode,
        observation_interval: options.observation_interval,
        // Weighted-Gaussian observation band is heteroscedastic in the per-row
        // prior weight `Var(y_i) = σ̂²/w_i` (#2077); unweighted fits pass `None`
        // and stay byte-identical.
        observation_prior_weights: observation_prior_weights.clone(),
        extrapolation_variance,
        // This entry point exposes no plug-in switch, so a curved link always
        // reports the posterior mean (SPEC: it is always the default).
    };
    let resolved = gam_predict::interval_policy::resolve_prediction_request(
        &*predictor,
        &predict_input,
        &fit,
        uses_posterior_mean,
        &request,
    )
    .map_err(|err| format!("prediction failed: {err}"))?;
    let provenance = PredictColumnsCovarianceProvenance {
        point: resolved.point_covariance_source,
        uncertainty: resolved.uncertainty_covariance_source,
        point_note: resolved
            .point_covariance_provenance
            .as_ref()
            .map(gam_predict::PointCovarianceProvenance::explain),
    };
    let posterior_mean = resolved.posterior_mean.ok_or_else(|| {
        "default prediction did not produce the required posterior mean".to_string()
    })?;
    if model
        .predict_model_class()
        .publishes_estimand_explicit_schema()
    {
        // #2785: publish the complete plug-in pair and the posterior estimand
        // under names that make their different meanings explicit. In
        // particular, `mean_plugin` is exactly the inverse link of
        // `linear_predictor_plugin`; `posterior_mean` remains the SPEC-mandated
        // default point and is not generally their inverse-link image. The
        // location-scale classes are on this schema too (their scale is the
        // separate `noise_scale` column below); the class enum owns the set.
        columns.insert(
            "linear_predictor_plugin".to_string(),
            resolved.linear_predictor_plugin.to_vec(),
        );
        columns.insert("mean_plugin".to_string(), resolved.mean_plugin.to_vec());
        columns.insert("posterior_mean".to_string(), posterior_mean.to_vec());
        if let Some(eta_standard_error) = resolved.linear_predictor_standard_error {
            columns.insert(
                "linear_predictor_standard_error".to_string(),
                eta_standard_error.to_vec(),
            );
        }
        if let Some(standard_error) = resolved.posterior_mean_standard_error {
            columns.insert(
                "posterior_mean_standard_error".to_string(),
                standard_error.to_vec(),
            );
        }
        if let (Some(lower), Some(upper)) =
            (resolved.posterior_mean_lower, resolved.posterior_mean_upper)
        {
            columns.insert("posterior_mean_lower".to_string(), lower.to_vec());
            columns.insert("posterior_mean_upper".to_string(), upper.to_vec());
        }
    } else {
        // Specialised predictors retain their class-specific external schema;
        // only the shared Rust contract changed so they can consume it.
        // A transformation-normal model has no linear predictor of its mean.
        if model.predict_model_class() != PredictModelClass::TransformationNormal {
            columns.insert(
                "linear_predictor".to_string(),
                resolved.linear_predictor_plugin.to_vec(),
            );
        }
        columns.insert("mean".to_string(), posterior_mean.to_vec());
        if let Some(standard_error) = resolved.posterior_mean_standard_error {
            columns.insert("std_error".to_string(), standard_error.to_vec());
        }
        if let (Some(lower), Some(upper)) =
            (resolved.posterior_mean_lower, resolved.posterior_mean_upper)
        {
            columns.insert("mean_lower".to_string(), lower.to_vec());
            columns.insert("mean_upper".to_string(), upper.to_vec());
        }
    }
    // The posterior mean's analytic derivative in the score column, from the
    // same posterior nodes as the point; present where the predictor has one.
    if let Some(score_derivative) = resolved.score_derivative {
        columns.insert(
            "mean_score_derivative".to_string(),
            score_derivative.mean.to_vec(),
        );
        columns.insert(
            "probit_score_derivative".to_string(),
            score_derivative.probit.to_vec(),
        );
    }
    // Observation (prediction) interval: present only when the request was made
    // AND the family exposes a conditional response variance. Separate columns
    // keep the standard schema untouched when off and never overwrite the
    // credible bounds.
    if let (Some(lower), Some(upper)) = (resolved.observation_lower, resolved.observation_upper) {
        columns.insert("observation_lower".to_string(), lower.to_vec());
        columns.insert("observation_upper".to_string(), upper.to_vec());
    }

    // Issue #365 (secondary defect): location-scale / GAMLSS families fit a
    // per-observation distribution scale (e.g. Gaussian `sigma = exp(noise η)`)
    // that was previously unreachable from Python — `predict_columns` only ever
    // emitted the location block (`mean` / `linear_predictor`), so a user could
    // fit a smooth `noise_formula` but never retrieve the scale function it
    // learned. The scale is a model property independent of the uncertainty
    // knob, so it is emitted in both branches. Families without a response-side
    // scale (single-block GLMs, binomial location-scale, survival, …) return
    // `None` from `predict_noise_scale` and contribute no column, leaving the
    // standard prediction schema untouched.
    if let Some(noise_scale) = predictor
        .predict_noise_scale(&predict_input)
        .map_err(|err| format!("noise-scale prediction failed: {err}"))?
    {
        columns.insert("noise_scale".to_string(), noise_scale.to_vec());
    }
    // A joint expectile fit publishes its level curves `E[μ] + c_k·E[σ]`.
    if let Some(curves) =
        gam_predict::joint_expectile_curves(model, &*predictor, &predict_input, &posterior_mean)
            .map_err(|err| format!("expectile curve prediction failed: {err}"))?
    {
        for (name, curve) in curves {
            columns.insert(name, curve.to_vec());
        }
    }

    Ok((columns, provenance))
}

fn predict_table_survival(
    model: &FittedModel,
    dataset: &EncodedDataset,
    options: &PyPredictOptions,
) -> Result<TablePrediction, String> {
    if model
        .payload()
        .survival_cause_count
        .is_some_and(|cause_count| cause_count > 1)
    {
        let result = predict_competing_risks_survival_result(model, dataset, options)?;
        return CompetingRisksTable::new(result, options.interval)
            .map(|table| TablePrediction::CompetingRisks(Box::new(table)));
    }
    let result = predict_survival_result(model, dataset, options)?;
    let saved_class = model.predict_model_class();
    let model_class = survival_model_class(result.likelihood_mode, saved_class.name()).to_string();
    Ok(TablePrediction::Survival { model_class, result: Box::new(result) })
}

fn predict_competing_risks_survival_result(
    model: &FittedModel,
    dataset: &EncodedDataset,
    options: &PyPredictOptions,
) -> Result<gam::families::survival::predict::CompetingRisksPredictResult, String> {
    use gam::families::survival::predict::{
        SurvivalPredictEstimand, SurvivalPredictRequest, predict_competing_risks_survival,
        predict_competing_risks_with_band,
    };

    let col_map = dataset.column_map();
    let payload = model.payload();
    let training_headers = payload.training_headers.as_ref();
    let primary_offset =
        resolve_offset_column(dataset, &col_map, payload.offset_column.as_deref())?;
    let noise_offset = ndarray::Array1::<f64>::zeros(dataset.values.nrows());
    let time_grid_slice: Option<&[f64]> = options.time_grid.as_deref();
    let covariance_mode = survival_band_covariance_mode(model, options)?;
    let request = SurvivalPredictRequest {
        model,
        data: dataset.values.view(),
        col_map: &col_map,
        training_headers,
        primary_offset: &primary_offset,
        noise_offset: &noise_offset,
        time_grid: time_grid_slice,
        with_uncertainty: options.interval.is_some(),
        estimand: SurvivalPredictEstimand::PosteriorMean,
    };
    // An interval request also asks the library for the central posterior
    // bands of the surfaces whose law it can invert.
    Ok(match options.interval {
        Some(level) => predict_competing_risks_with_band(request, covariance_mode, level)?,
        None => predict_competing_risks_survival(request, covariance_mode)?,
    })
}

fn predict_survival_result(
    model: &FittedModel,
    dataset: &EncodedDataset,
    options: &PyPredictOptions,
) -> Result<gam::families::survival::predict::SurvivalPredictResult, String> {
    use gam::families::survival::predict::{
        SurvivalPredictEstimand, SurvivalPredictRequest, predict_survival,
        predict_survival_with_band,
    };

    let col_map = dataset.column_map();
    let payload = model.payload();
    let training_headers = payload.training_headers.as_ref();
    let primary_offset =
        resolve_offset_column(dataset, &col_map, payload.offset_column.as_deref())?;
    let supports_noise_offset = matches!(
        gam::families::survival::predict::require_saved_survival_likelihood_mode(model)?,
        gam::families::survival::construction::SurvivalLikelihoodMode::LocationScale
            | gam::families::survival::construction::SurvivalLikelihoodMode::MarginalSlope
    );
    let noise_offset = if supports_noise_offset {
        resolve_offset_column(dataset, &col_map, payload.noise_offset_column.as_deref())?
    } else {
        ndarray::Array1::<f64>::zeros(dataset.values.nrows())
    };
    let time_grid_slice: Option<&[f64]> = options.time_grid.as_deref();
    let request = SurvivalPredictRequest {
        model,
        data: dataset.values.view(),
        col_map: &col_map,
        training_headers,
        primary_offset: &primary_offset,
        noise_offset: &noise_offset,
        time_grid: time_grid_slice,
        with_uncertainty: options.interval.is_some(),
        estimand: SurvivalPredictEstimand::PosteriorMean,
    };
    let covariance_mode = survival_band_covariance_mode(model, options)?;
    // An interval request also asks for the central interval of the posterior
    // law of `S`, which is not `mean ± z·se`.
    Ok(match options.interval {
        Some(level) => predict_survival_with_band(request, covariance_mode, level)?,
        None => predict_survival(request, covariance_mode)?,
    })
}

/// The covariance definition behind a survival prediction's uncertainty: the
/// explicit `covariance_mode` when given (a requirement, refused when the fit
/// cannot supply it), else the definition the saved fit publishes, the same
/// resolution `gam predict` applies. The engine reads it for the band only;
/// the posterior-mean point is always the conditional-posterior mean, so
/// `interval=` never moves it.
fn survival_band_covariance_mode(
    model: &FittedModel,
    options: &PyPredictOptions,
) -> Result<gam::families::survival::predict::SurvivalPredictionCovarianceMode, String> {
    use gam::families::survival::predict::{SurvivalPredictionCovarianceMode, saved_fit_result};
    let mode = match options.covariance_mode {
        Some(mode) => mode,
        None => saved_fit_result(model)?.published_covariance_mode(),
    };
    Ok(match mode {
        gam_predict::InferenceCovarianceMode::Conditional => {
            SurvivalPredictionCovarianceMode::Conditional
        }
        gam_predict::InferenceCovarianceMode::SmoothingCorrected => {
            SurvivalPredictionCovarianceMode::SmoothingCorrected
        }
    })
}

/// Distribution-free conformal prediction intervals.
///
/// Runs the standard model-based predictor on `rows`, then replaces
/// the response-scale `mean_lower` / `mean_upper` with the split-conformal
/// interval `μ̂(x) ± q̂·s(x)` calibrated at `conformal_level` from the held-out
/// `calibration_rows` fold — which must contain the
/// response column. The returned interval carries finite-sample marginal
/// coverage `≥ conformal_level` regardless of model misspecification.
#[pyfunction(signature = (model, rows, calibration_rows, conformal_level, covariance_mode=None, observation_interval=false))]
fn predict_table_conformal(
    py: Python<'_>,
    model: PyRef<'_, PyFittedModel>,
    rows: PyRef<'_, PyEncodedTable>,
    calibration_rows: PyRef<'_, PyEncodedTable>,
    conformal_level: f64,
    covariance_mode: Option<&str>,
    observation_interval: bool,
) -> PyResult<PyObject> {
    let covariance_mode = parse_covariance_mode(covariance_mode).map_err(py_value_error)?;
    let model = Arc::clone(&model.model);
    let dataset = rows.for_model(py, &model)?;
    let calibration = calibration_rows.labelled_rows(py, &model)?;
    let payload = detach_py_result(py, "predict_table_conformal", move || {
        predict_encoded_table_conformal_impl(
            &model,
            dataset,
            calibration,
            conformal_level,
            covariance_mode,
            observation_interval,
        )
    })?;
    prediction_payload_into_py(py, payload)
}

fn predict_encoded_table_conformal_impl(
    model: &FittedModel,
    dataset: EncodedDataset,
    calibration: EncodedDataset,
    conformal_level: f64,
    covariance_mode: Option<gam_predict::InferenceCovarianceMode>,
    observation_interval: bool,
) -> Result<PredictionPayload, String> {
    let test_col_map = dataset.column_map();
    let test_offset =
        resolve_offset_column(&dataset, &test_col_map, model.offset_column.as_deref())?;
    let test_noise_offset = resolve_offset_column(
        &dataset,
        &test_col_map,
        model.noise_offset_column.as_deref(),
    )?;
    let calibration_col_map = calibration.column_map();
    let calibration_offset = resolve_offset_column(
        &calibration,
        &calibration_col_map,
        model.offset_column.as_deref(),
    )?;
    let calibration_noise_offset = resolve_offset_column(
        &calibration,
        &calibration_col_map,
        model.noise_offset_column.as_deref(),
    )?;
    let columns = gam_predict::conformal_routes::split_conformal_prediction_columns(
        &model,
        &gam_predict::conformal_routes::ConformalRows {
            data: dataset.values.view(),
            col_map: &test_col_map,
            offset: &test_offset,
            noise_offset: &test_noise_offset,
        },
        &gam_predict::conformal_routes::ConformalRows {
            data: calibration.values.view(),
            col_map: &calibration_col_map,
            offset: &calibration_offset,
            noise_offset: &calibration_noise_offset,
        },
        conformal_level,
        covariance_mode,
        observation_interval,
    )?;
    Ok(PredictionPayload {
        columns,
        model_class: prediction_model_class_label(&model),
        point_column: model.predict_model_class().point_column(),
        point_columns: None,
        interval_method: Some(
            "split-conformal (distribution-free, finite-sample marginal coverage)".to_string(),
        ),
        covariance_source: None,
        point_covariance_source: None,
        point_covariance_note: None,
    })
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
/// theorem under the symmetry assumptions below. A one-strength Bernoulli row
/// re-selects that strength by augmented LAML for each label, propagating a
/// failed selection. Other GLM rows use the certified augmented refit at the frozen
/// penalty. The returned `conformal_certificate` column is `0` (exact_frozen:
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
/// conformal with `calibration=` — unsupported family, scan-routed, …) and
/// `DataError` for a numerical failure.
#[pyfunction(signature = (model, rows, training_rows, conformal_level=0.9))]
fn predict_table_full_conformal(
    py: Python<'_>,
    model: PyRef<'_, PyFittedModel>,
    rows: PyRef<'_, PyEncodedTable>,
    training_rows: PyRef<'_, PyEncodedTable>,
    conformal_level: f64,
) -> PyResult<PyObject> {
    use gam_predict::conformal_routes::FullConformalError;
    let model = Arc::clone(&model.model);
    let dataset = rows.for_model(py, &model)?;
    let training = training_rows.training_rows(py, &model)?;
    let payload = detach_typed_py_result(
        py,
        "predict_table_full_conformal",
        move || {
            predict_encoded_table_full_conformal_impl(&model, dataset, training, conformal_level)
        },
        |error| match error {
            FullConformalError::Failed(message) => DataError::new_err(message),
            refused @ (FullConformalError::PriorWeights { .. }
            | FullConformalError::Unsupported(_)) => FormulaError::new_err(refused.to_string()),
        },
    )?;
    prediction_payload_into_py(py, payload)
}

/// #1098 full-conformal prediction set at the frozen penalty — no calibration
/// fold.
///
/// Evaluated by `gam_predict::conformal_routes::full_conformal_prediction_columns`
/// on the prediction rows and the labeled rows, with the model's offset column
/// resolved on each.
fn predict_encoded_table_full_conformal_impl(
    model: &FittedModel,
    dataset: EncodedDataset,
    training: EncodedDataset,
    conformal_level: f64,
) -> Result<PredictionPayload, gam_predict::conformal_routes::FullConformalError> {
    use gam_predict::conformal_routes::FullConformalError;
    let test_col_map = dataset.column_map();
    let training_col_map = training.column_map();
    let test_offset =
        resolve_offset_column(&dataset, &test_col_map, model.offset_column.as_deref())
            .map_err(|error| FullConformalError::Failed(error.to_string()))?;
    let training_offset =
        resolve_offset_column(&training, &training_col_map, model.offset_column.as_deref())
            .map_err(|error| FullConformalError::Failed(error.to_string()))?;
    let columns = gam_predict::conformal_routes::full_conformal_prediction_columns(
        model,
        &gam_predict::conformal_routes::DesignRows {
            data: dataset.values.view(),
            col_map: &test_col_map,
            offset: &test_offset,
        },
        &gam_predict::conformal_routes::DesignRows {
            data: training.values.view(),
            col_map: &training_col_map,
            offset: &training_offset,
        },
        conformal_level,
    )?;
    let interval_method = if model.likelihood().is_gaussian_identity() {
        format!(
            "full-conformal with REML re-selection of the smoothing strength on the \
             augmented rows (finite-sample ≥{:.0}% coverage wherever \
             conformal_certificate ≥ 0 under exchangeable supplied rows and a symmetric \
             fitting map; numerical enclosures can over-cover; a negative code refuses \
             that guarantee. Empty sets retain NaN bounds and zero components; finite \
             endpoint membership is conformal_lower_closed/conformal_upper_closed)",
            conformal_level * 100.0
        )
    } else {
        format!(
            "full-conformal by certified augmented refits and per-label LAML re-selection \
             for one-strength Bernoulli models \
             (conservative numerical enclosure at nominal {:.0}% marginal coverage under \
             exchangeable supplied rows and a fixed symmetric fitting map; independent tie \
             randomization; conformal_certificate 1 for Bernoulli re-selection, 2 for a \
             frozen map with no selected strength, and a negative code for a refused \
             guarantee; endpoint membership is reported by \
             conformal_lower_closed/conformal_upper_closed)",
            conformal_level * 100.0
        )
    };
    Ok(PredictionPayload {
        columns,
        model_class: prediction_model_class_label(&model),
        point_column: model.predict_model_class().point_column(),
        point_columns: None,
        interval_method: Some(interval_method),
        covariance_source: None,
        point_covariance_source: None,
        point_covariance_note: None,
    })
}

const PREFERRED_PREDICTION_COLUMNS: &[&str] = &[
    // Estimand-explicit schema: the plug-in pair, the posterior
    // estimand, then its uncertainty columns, in the order the docs list them.
    "linear_predictor_plugin",
    "mean_plugin",
    "posterior_mean",
    "linear_predictor_standard_error",
    "posterior_mean_standard_error",
    "posterior_mean_lower",
    "posterior_mean_upper",
    // Class-specific schema retained by the transformation-normal and
    // Bernoulli marginal-slope classes.
    "linear_predictor",
    "mean",
    "std_error",
    "mean_lower",
    "mean_upper",
    // The marginal-slope posterior mean's derivative in its score column, on
    // the probability and the probit scale.
    "mean_score_derivative",
    "probit_score_derivative",
    // Response-scale observation (prediction) interval, emitted only when
    // `observation_interval=True` and the family supports it; ordered after
    // the credible mean interval so the standard schema stays stable when off.
    "observation_lower",
    "observation_upper",
    // The fitted scale of each row (e.g. Gaussian σ) of a location-scale model.
    "noise_scale",
];

fn ordered_prediction_column_entries(
    mut columns: BTreeMap<String, Vec<f64>>,
) -> Vec<(String, Vec<f64>)> {
    let mut out = Vec::with_capacity(columns.len());
    for key in PREFERRED_PREDICTION_COLUMNS.iter().copied() {
        if let Some(entry) = columns.remove_entry(key) {
            out.push(entry);
        }
    }
    out.extend(columns);
    out
}

/// A table prediction as the engine produced it. Every class crosses to Python
/// as a dict of numpy arrays.
enum TablePrediction {
    Point(PredictionPayload),
    Survival {
        model_class: String,
        result: Box<gam::families::survival::predict::SurvivalPredictResult>,
    },
    CompetingRisks(Box<CompetingRisksTable>),
}

impl TablePrediction {
    fn into_py(self, py: Python<'_>) -> PyResult<PyObject> {
        match self {
            Self::Point(payload) => prediction_payload_into_py(py, payload),
            Self::Survival { model_class, result } => {
                survival_prediction_into_py(py, &model_class, *result)
            }
            Self::CompetingRisks(table) => table.into_py(py),
        }
    }
}

struct PredictionPayload {
    columns: BTreeMap<String, Vec<f64>>,
    model_class: String,
    /// The response-scale point column of this class (`PredictModelClass::point_column`).
    point_column: &'static str,
    /// The point columns of a joint expectile fit, one per level in increasing order.
    point_columns: Option<Vec<String>>,
    /// The conformal construction that made the interval.
    interval_method: Option<String>,
    /// The covariance behind a model-based interval.
    covariance_source: Option<String>,
    /// The covariance a posterior-mean point integrates: conditional on curved
    /// links, whatever the band uses. `None` for a plug-in point.
    point_covariance_source: Option<String>,
    /// What a posterior-mean point is conditional on when the fit withheld its covariance.
    point_covariance_note: Option<String>,
}

/// Hand a point payload to Python without a JSON round trip: scalar metadata
/// as `str` values and `columns` as an insertion-ordered dict of float64
/// arrays, each built from its moved `Vec<f64>` without a copy. Optional
/// provenance keys are present only when set, matching the omitted-when-`None`
/// wire shape the payload has always had.
fn prediction_payload_into_py(py: Python<'_>, payload: PredictionPayload) -> PyResult<PyObject> {
    let PredictionPayload {
        columns,
        model_class,
        point_column,
        point_columns,
        interval_method,
        covariance_source,
        point_covariance_source,
        point_covariance_note,
    } = payload;
    let out = PyDict::new(py);
    out.set_item("model_class", model_class)?;
    out.set_item("point_column", point_column)?;
    if let Some(point_columns) = point_columns {
        out.set_item("point_columns", point_columns)?;
    }
    for (key, value) in [
        ("interval_method", interval_method),
        ("covariance_source", covariance_source),
        ("point_covariance_source", point_covariance_source),
        ("point_covariance_note", point_covariance_note),
    ] {
        if let Some(value) = value {
            out.set_item(key, value)?;
        }
    }
    let ordered = PyDict::new(py);
    for (key, values) in ordered_prediction_column_entries(columns) {
        ordered.set_item(key, values.into_pyarray(py))?;
    }
    out.set_item("columns", ordered)?;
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
        move || gam_predict::model_frame::transformation_scores(&model, dataset),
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
    let residuals = detach_py_result(py, "residuals_table", move || {
        gam::families::inference::saved_residuals::saved_model_residuals(&model, &dataset, kind)
    })?;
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
    let (affine, matrix) = detach_py_result(py, "affine_design_table", move || {
        let affine = gam_predict::model_frame::affine_design_for_model_frame(&model, &dataset)?;
        let matrix = affine.matrix.try_to_dense_by_chunks("affine design")?;
        Ok((affine, matrix))
    })?;
    let out = PyDict::new(py);
    out.set_item("matrix", matrix.into_pyarray(py))?;
    out.set_item("offset", affine.offset.into_pyarray(py))?;
    out.set_item("coefficients", affine.coefficients.into_pyarray(py))?;
    out.set_item("coefficient_frame", affine.coefficient_frame.name())?;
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
        generative_replicates_impl(&model, dataset, first_draw, n_draws, seed)
    })?;
    Ok(draws.into_pyarray(py))
}

fn generative_replicates_impl(
    model: &FittedModel,
    dataset: EncodedDataset,
    first_draw: usize,
    n_draws: usize,
    seed: u64,
) -> Result<Array2<f64>, String> {
    use gam::inference::generative::sampleobservation_seeded_replicates;
    let col_map = dataset.column_map();
    let offset = resolve_offset_column(&dataset, &col_map, model.offset_column.as_deref())?;
    let offset_noise =
        resolve_offset_column(&dataset, &col_map, model.noise_offset_column.as_deref())?;
    // `None` means the SAVED fit is genuinely unweighted. A saved weight-column
    // name must resolve in the requested rows; changing it to unit weights would
    // change the fitted Gaussian observation law `sigma^2 / w_i`.
    let prior_weights = match model.weight_column.as_deref() {
        Some(column) => Some(resolve_weight_column(&dataset, &col_map, Some(column))?),
        None => None,
    };
    let spec = gam_predict::generative_spec_for_saved_model(
        &model,
        gam_predict::SavedGenerativeInput {
            data: dataset.values.view(),
            col_map: &col_map,
            training_headers: model.training_headers.as_ref(),
            offset: &offset,
            offset_noise: &offset_noise,
            noise_offset_supplied: model.noise_offset_column.is_some(),
            prior_weights: prior_weights.as_ref(),
        },
    )
    .map_err(|error| format!("generative_replicates: {error}"))?;
    sampleobservation_seeded_replicates(&spec, first_draw, n_draws, seed)
        .map_err(|error| format!("generative_replicates: sampling failed: {error}"))
}

#[cfg(test)]
mod prediction_payload_tests {
    use super::parse_covariance_mode;
    use gam_predict::{InferenceCovarianceMode, PredictUncertaintyOptions};

    #[test]
    fn public_covariance_modes_are_exact_and_default_to_required_smoothing() {
        assert_eq!(
            PredictUncertaintyOptions::default().covariance_mode,
            InferenceCovarianceMode::SmoothingCorrected
        );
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

#[cfg(test)]
mod prediction_column_tests {
    use super::*;

    #[test]
    fn ordered_prediction_columns_places_noise_scale_after_mean_columns() {
        // `noise_scale` comes right after the mean columns, before columns with no fixed place.
        let columns: BTreeMap<String, Vec<f64>> = [
            ("mean_upper", 2.0),
            ("noise_scale", 0.7),
            ("linear_predictor", 1.0),
            ("row_id", 42.0),
            ("mean", 1.1),
            ("std_error", 0.2),
            ("mean_lower", 0.1),
        ]
        .into_iter()
        .map(|(key, value)| (key.to_string(), vec![value]))
        .collect();
        let ordered: Vec<String> = ordered_prediction_column_entries(columns)
            .into_iter()
            .map(|(key, _)| key)
            .collect();
        assert_eq!(
            ordered,
            [
                "linear_predictor",
                "mean",
                "std_error",
                "mean_lower",
                "mean_upper",
                "noise_scale",
                "row_id",
            ],
            "noise_scale must be ordered immediately after the mean columns and \
             before non-preferred extras"
        );
    }
}
