//! The training problem of a saved model, set up again from its training rows for the statistics
//! that a fit does not keep: likelihood-ratio tests, the profile of a curvature, row scores.

use gam_data::EncodedDataset;
use gam_models::fit_orchestration::{FitConfig, FitRequest, StandardFitRequest, materialize};
use gam_models::inference::model::{FittedModel, PredictModelClass};
use gam_models::inference::saved_summary::prediction_model_class_label;
use gam_models::survival::predict::resolve_termspec_for_prediction;

/// The response, prior weights, offset and options that `rows` give the formula of `model`, with
/// the terms and the family that the fit ended with. The terms find their columns in `rows` by
/// name. `purpose` begins every refusal.
pub fn standard_training_request<'a>(
    model: &FittedModel,
    rows: &'a EncodedDataset,
    purpose: &str,
) -> Result<StandardFitRequest<'a>, String> {
    if model.predict_model_class() != PredictModelClass::Standard {
        return Err(format!(
            "{purpose}: only standard GAMs are supported; this is a {} model",
            prediction_model_class_label(model)
        ));
    }
    if model.spline_scan.is_some() {
        return Err(format!(
            "{purpose}: this model was fitted by the O(n) spline scan, which keeps no \
             coefficients; without double_penalty=false its smooth has them"
        ));
    }
    if model.residual_cascade.is_some() {
        return Err(format!(
            "{purpose}: this model was fitted by the residual cascade, which keeps no coefficients"
        ));
    }
    let config = FitConfig {
        weight_column: model.weight_column.clone(),
        offset_column: model.offset_column.clone(),
        ..FitConfig::default()
    };
    let materialized = materialize(&model.payload().formula, rows, &config)
        .map_err(|error| format!("{purpose}: {error}"))?;
    let FitRequest::Standard(mut request) = materialized.request else {
        return Err(format!("{purpose}: the formula of this model is not that of a standard GAM"));
    };
    request.spec = resolve_termspec_for_prediction(
        &model.resolved_termspec,
        model.training_headers.as_ref(),
        &rows.column_map(),
        "resolved_termspec",
    )
    .map_err(|error| format!("{purpose}: {error}"))?;
    request.family = model.likelihood();
    Ok(request)
}
