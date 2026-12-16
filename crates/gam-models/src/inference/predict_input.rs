use std::collections::HashMap;

use ndarray::{Array1, Array2};

use crate::bms::LatentMeasureKind;
use crate::inference::model::{
    FittedModel, FittedModelError, PredictModelClass, append_deployment_extension_columns,
};
use crate::inference::predict_io::{FittedLatentScoreMap, LatentConditioningSpan, PredictInput};
use crate::survival::predict::SurvivalPredictError;
use crate::survival::predict::{
    fit_result_from_saved_model_for_prediction, resolve_termspec_for_prediction,
};
use gam_linalg::matrix::DesignMatrix;
use gam_model_kernels::scale_design::{
    build_scale_deviation_operator, scale_transform_from_payload,
};
use gam_problem::BlockRole;
use gam_terms::smooth::{TermCollectionPredictionDesign, build_term_collection_prediction_design};

/// Typed errors emitted while assembling a [`PredictInput`] from a saved model.
///
/// Each variant carries a pre-formatted `reason` string so `Display` is
/// byte-equivalent to the original `format!(...)` outputs the module used
/// before the typed-error migration. The category split lets callers
/// pattern-match on the failure kind without dragging the string apart.
#[derive(Debug, Clone)]
pub enum PredictInputError {
    /// Request-level input did not satisfy the predict contract: bad offset
    /// lengths, non-finite covariates, unsupported predict options for the
    /// saved model class, or unparseable model metadata at the boundary.
    InvalidInput { reason: String },
    /// Rebuilt prediction designs disagree with saved coefficient blocks or
    /// transform matrices (model/design column counts, basis shapes,
    /// reshape failures).
    DimensionMismatch { reason: String },
    /// The saved model is missing payload metadata required to drive the
    /// prediction (response knots, transform, degree, calibration block,
    /// unified fit, z column, etc.).
    MissingMetadata { reason: String },
    /// Survival-specific prediction assembly failed below this layer; the
    /// source error keeps its own semantic variant instead of being flattened
    /// into a generic predict-input bucket.
    SurvivalPrediction {
        context: &'static str,
        source: SurvivalPredictError,
    },
    /// Saved-model payload validation failed below this layer; the source
    /// error keeps its model-layer category and payload context.
    ModelPayload {
        context: &'static str,
        source: FittedModelError,
    },
}

impl std::fmt::Display for PredictInputError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PredictInputError::InvalidInput { reason }
            | PredictInputError::DimensionMismatch { reason }
            | PredictInputError::MissingMetadata { reason } => f.write_str(reason),
            PredictInputError::SurvivalPrediction { context, source } => {
                write!(f, "{context}: {source}")
            }
            PredictInputError::ModelPayload { context, source } => {
                write!(f, "{context}: {source}")
            }
        }
    }
}

impl std::error::Error for PredictInputError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            PredictInputError::SurvivalPrediction { source, .. } => Some(source),
            PredictInputError::ModelPayload { source, .. } => Some(source),
            PredictInputError::InvalidInput { .. }
            | PredictInputError::DimensionMismatch { .. }
            | PredictInputError::MissingMetadata { .. } => None,
        }
    }
}

impl From<PredictInputError> for String {
    fn from(err: PredictInputError) -> String {
        err.to_string()
    }
}

impl From<String> for PredictInputError {
    /// Inbound conversion from the many `Result<_, String>` helpers this
    /// module still calls into (basis builders, term-collection assembly,
    /// fit deserializers). The text is preserved verbatim; we only pick a
    /// category so external messages flow through `?` without per-callsite
    /// `.map_err`.
    fn from(reason: String) -> PredictInputError {
        PredictInputError::InvalidInput { reason }
    }
}

impl From<gam_data::DataError> for PredictInputError {
    /// Inbound conversion from the typed data-layer error channel
    /// (`resolve_col` / `resolve_role_col` returning
    /// `DataError::ColumnNotFound` for formula-referenced columns missing
    /// from the prediction input). Preserves the human text byte-identical
    /// to the legacy `Display` output; the typed structural payload is
    /// flattened here because predict input has its own request-vs-model
    /// classification, but the FFI boundary path that needs the structured
    /// payload (issue #305) routes through `WorkflowError::ColumnNotFound`,
    /// not through this conversion.
    fn from(err: gam_data::DataError) -> PredictInputError {
        PredictInputError::InvalidInput {
            reason: err.to_string(),
        }
    }
}

impl From<SurvivalPredictError> for PredictInputError {
    /// Survival-prediction helpers (`resolve_termspec_for_prediction`,
    /// `fit_result_from_saved_model_for_prediction`) emit their own typed
    /// errors; keep that typed source so `?` preserves the layer that failed.
    fn from(err: SurvivalPredictError) -> PredictInputError {
        PredictInputError::SurvivalPrediction {
            context: "predict-input survival assembly",
            source: err,
        }
    }
}

impl From<FittedModelError> for PredictInputError {
    /// `FittedModel` payload helpers (deployment extension assembly,
    /// calibration validation) surface model-layer errors that remain
    /// chained here instead of being recategorized as request input.
    fn from(err: FittedModelError) -> PredictInputError {
        PredictInputError::ModelPayload {
            context: "predict-input model payload",
            source: err,
        }
    }
}

/// The residual repair block's prediction features (gam#2924), read by the
/// column names the fit recorded. The columns are the caller's responsibility
/// to centre on the same reference law as at fit time; a missing or non-finite
/// column is refused rather than defaulted to zero, because a zero residual is
/// a statement ("this person's genome carries nothing beyond the score") the
/// predictor must not make on the caller's behalf.
fn build_residual_repair_feature_matrix(
    geometry: &crate::bms::ResidualRepairGeometry,
    data: ndarray::ArrayView2<'_, f64>,
    col_map: &HashMap<String, usize>,
) -> Result<Array2<f64>, PredictInputError> {
    let n = data.nrows();
    let width = geometry.width();
    let mut out = Array2::<f64>::zeros((n, width));
    for (local_col, name) in geometry.columns.iter().enumerate() {
        let col = *col_map.get(name).ok_or_else(|| PredictInputError::InvalidInput {
            reason: format!(
                "residual repair prediction requires column '{name}', which the prediction table \
                 does not carry"
            ),
        })?;
        if col >= data.ncols() {
            return Err(PredictInputError::DimensionMismatch {
                reason: format!(
                    "residual repair prediction column '{name}' resolves to index {col}, out of \
                     bounds for {} columns",
                    data.ncols()
                ),
            });
        }
        let column = data.column(col);
        if let Some(row) = column.iter().position(|v| !v.is_finite()) {
            return Err(PredictInputError::InvalidInput {
                reason: format!("residual repair prediction column '{name}' is non-finite at row {row}"),
            });
        }
        out.column_mut(local_col).assign(&column);
    }
    Ok(out)
}

/// The scaled context covariates a saved marginal-slope model's local latent
/// law is replayed from, one row per prediction row; `None` for every other law.
/// Shared by both marginal-slope families' predictors (gam#2926).
pub fn build_marginal_slope_local_auxiliary_matrix(
    model: &FittedModel,
    data: ndarray::ArrayView2<'_, f64>,
    col_map: &HashMap<String, usize>,
) -> Result<Option<Array2<f64>>, PredictInputError> {
    let Some(LatentMeasureKind::LocalEmpirical {
        feature_cols,
        input_scales,
        ..
    }) = model.latent_measure.as_ref()
    else {
        return Ok(None);
    };
    let n = data.nrows();
    let d = feature_cols.len();
    let mut out = Array2::<f64>::zeros((n, d));
    // The conditioning columns are fit-time indices; the prediction table is
    // read by name, exactly as the term specs are remapped
    // (`resolve_termspec_for_prediction`). A name the table does not carry is
    // refused: the fit-time index would read whatever column sits there.
    let training_headers =
        model
            .training_headers
            .as_ref()
            .ok_or_else(|| PredictInputError::MissingMetadata {
                reason: "local empirical marginal-slope prediction requires the saved \
                         training_headers to map its conditioning columns by name; refit the \
                         model"
                    .to_string(),
            })?;
    for (local_col, &fit_col) in feature_cols.iter().enumerate() {
        let name =
            training_headers
                .get(fit_col)
                .ok_or_else(|| PredictInputError::DimensionMismatch {
                    reason: format!(
                        "local empirical marginal-slope conditioning column {fit_col} is out of \
                     bounds for {} training headers",
                        training_headers.len()
                    ),
                })?;
        let prediction_col = gam_terms::term_builder::resolve_role_col(
            col_map,
            name,
            "local latent-law conditioning",
        )?;
        if prediction_col >= data.ncols() {
            return Err(PredictInputError::DimensionMismatch {
                reason: format!(
                    "local empirical marginal-slope prediction feature column {fit_col} is out of bounds for {} columns",
                    data.ncols()
                ),
            });
        }
        out.column_mut(local_col)
            .assign(&data.column(prediction_col));
    }
    if let Some(scales) = input_scales.as_ref() {
        if scales.len() != d {
            return Err(PredictInputError::DimensionMismatch {
                reason: format!(
                    "local empirical marginal-slope prediction input scale dimension mismatch: scales={}, features={d}",
                    scales.len()
                ),
            });
        }
        for (col, &scale) in scales.iter().enumerate() {
            if !(scale.is_finite() && scale > 0.0) {
                return Err(PredictInputError::InvalidInput {
                    reason: format!(
                        "local empirical marginal-slope prediction input scale {col} must be finite and positive, got {scale}"
                    ),
                });
            }
            out.column_mut(col).mapv_inplace(|value| value / scale);
        }
    }
    if out.iter().any(|value| !value.is_finite()) {
        return Err(PredictInputError::InvalidInput {
            reason: "local empirical marginal-slope prediction conditioning values must be finite"
                .to_string(),
        });
    }
    Ok(Some(out))
}

mod transformation_normal;
pub use transformation_normal::{
    TRANSFORMATION_NORMAL_BAND_Z_MAX, TRANSFORMATION_NORMAL_BAND_Z_NODES,
    TransformationNormalQuantileGrid, build_transformation_normal_observed_scores,
    build_transformation_normal_quantile_grid,
};

/// The saved mean-term design at new rows, clipped to the training ranges.
fn prediction_design(
    model: &FittedModel,
    data: ndarray::ArrayView2<'_, f64>,
    col_map: &HashMap<String, usize>,
    training_headers: Option<&Vec<String>>,
) -> Result<TermCollectionPredictionDesign, PredictInputError> {
    let spec = resolve_termspec_for_prediction(
        &model.resolved_termspec,
        training_headers,
        col_map,
        "resolved_termspec",
    )?;
    let clipped = model.axis_clip_to_training_ranges(data, col_map);
    let design_input = clipped.as_ref().map_or(data, |rows| rows.view());
    build_term_collection_prediction_design(design_input, &spec).map_err(|error| {
        PredictInputError::InvalidInput {
            reason: format!("failed to build prediction design: {error}"),
        }
    })
}

fn build_predict_input_for_model_inner(
    model: &FittedModel,
    data: ndarray::ArrayView2<'_, f64>,
    col_map: &HashMap<String, usize>,
    training_headers: Option<&Vec<String>>,
    offset: &Array1<f64>,
    offset_noise: &Array1<f64>,
    noise_offset_supplied: bool,
) -> Result<PredictInput, PredictInputError> {
    let spec = resolve_termspec_for_prediction(
        &model.resolved_termspec,
        training_headers,
        col_map,
        "resolved_termspec",
    )?;
    let clipped = model.axis_clip_to_training_ranges(data, col_map);
    let design_input = clipped.as_ref().map_or(data, |arr| arr.view());
    let design = build_term_collection_prediction_design(design_input, &spec).map_err(|e| {
        PredictInputError::InvalidInput {
            reason: format!("failed to build prediction design: {e}"),
        }
    })?;
    let n = data.nrows();
    if offset.len() != n || offset_noise.len() != n {
        return Err(PredictInputError::DimensionMismatch {
            reason: format!(
                "prediction offset length mismatch: rows={n}, offset={}, noise_offset={}",
                offset.len(),
                offset_noise.len()
            ),
        });
    }

    match model.predict_model_class() {
        PredictModelClass::Standard => {
            if noise_offset_supplied {
                return Err(PredictInputError::InvalidInput {
                    reason: "--noise-offset-column is not supported for standard prediction"
                        .to_string(),
                });
            }
            let fit_saved = fit_result_from_saved_model_for_prediction(model)?;
            // Resolve the saved runtime through its typed error path instead of
            // `has_link_wiggle`, whose boolean surface cannot distinguish no
            // wiggle from partial/corrupt metadata.  Prediction and affine
            // export must fail loudly on the latter.
            let link_wiggle = model.saved_link_wiggle()?;
            let beta = if link_wiggle.is_some() {
                fit_saved
                    .block_by_role(BlockRole::Mean)
                    .ok_or_else(|| PredictInputError::MissingMetadata {
                        reason: "standard link-wiggle model is missing Mean coefficient block"
                            .to_string(),
                    })?
                    .beta
                    .clone()
            } else {
                fit_saved.beta.clone()
            };
            let mean_design = if model.deployment_extensions.is_empty() {
                design.design.clone()
            } else {
                DesignMatrix::from(append_deployment_extension_columns(
                    model.payload(),
                    design_input,
                    col_map,
                    training_headers,
                    design.design.to_dense(),
                )?)
            };
            if beta.len() != mean_design.ncols() {
                return Err(PredictInputError::DimensionMismatch {
                    reason: format!(
                        "model/design mismatch: model beta has {} coefficients but new-data design has {} columns",
                        beta.len(),
                        mean_design.ncols()
                    ),
                });
            }
            let mean_offset = design
                .compose_offset(offset.view(), "standard prediction")
                .map_err(|error| PredictInputError::InvalidInput {
                    reason: error.to_string(),
                })?;
            Ok(PredictInput {
                design: mean_design,
                offset: mean_offset,
                design_noise: None,
                offset_noise: None,
                auxiliary_scalar: None,
                auxiliary_matrix: None,
            })
        }
        PredictModelClass::GaussianLocationScale
        | PredictModelClass::BinomialLocationScale
        | PredictModelClass::DispersionLocationScale => {
            // Dispersion location-scale (#913) persists no scale-deviation
            // `noise_transform`, so `scale_transform_from_payload` returns
            // `None` and the prepared noise design falls through to the raw
            // log-precision design — exactly what the predictor's precision
            // channel consumes.
            let spec_noise = resolve_termspec_for_prediction(
                &model.resolved_termspec_noise,
                training_headers,
                col_map,
                "resolved_termspec_noise",
            )?;
            let design_noise_raw =
                build_term_collection_prediction_design(design_input, &spec_noise).map_err(
                    |e| PredictInputError::InvalidInput {
                        reason: format!("failed to build noise prediction design: {e}"),
                    },
                )?;
            let mean_offset = design
                .compose_offset(offset.view(), "location-scale mean prediction")
                .map_err(|error| PredictInputError::InvalidInput {
                    reason: error.to_string(),
                })?;
            let noise_offset = design_noise_raw
                .compose_offset(offset_noise.view(), "location-scale noise prediction")
                .map_err(|error| PredictInputError::InvalidInput {
                    reason: error.to_string(),
                })?;

            let noise_transform = scale_transform_from_payload(
                &model.noise_projection,
                &model.noise_center,
                &model.noise_scale,
                model.noise_non_intercept_start,
                model.noise_projection_ridge_alpha,
            )?;
            let prepared_noise_design = if let Some(transform) = noise_transform.as_ref() {
                build_scale_deviation_operator(
                    design.design.clone(),
                    design_noise_raw.design.clone(),
                    transform,
                )?
            } else {
                design_noise_raw.design.clone()
            };

            Ok(PredictInput {
                design: design.design.clone(),
                offset: mean_offset,
                design_noise: Some(prepared_noise_design),
                offset_noise: Some(noise_offset),
                auxiliary_scalar: None,
                auxiliary_matrix: None,
            })
        }
        PredictModelClass::BernoulliMarginalSlope => {
            let z = crate::inference::ctn::latent_scores(model, data, col_map)
                .map_err(|reason| PredictInputError::InvalidInput { reason })?;
            let spec_slope = resolve_termspec_for_prediction(
                &model.resolved_slopespec.as_ref().cloned(),
                training_headers,
                col_map,
                "resolved_slopespec",
            )?;
            let design_slope = build_term_collection_prediction_design(design_input, &spec_slope)
                .map_err(|e| PredictInputError::InvalidInput {
                    reason: format!("failed to build slope prediction design: {e}"),
                })?;
            let mean_offset = design
                .compose_offset(offset.view(), "marginal-slope mean prediction")
                .map_err(|error| PredictInputError::InvalidInput {
                    reason: error.to_string(),
                })?;
            // The slope offset is a slope on the score as given; the model reads the
            // score `(z − mean)/sd`, on which the same slope is `sd` times it, the
            // factor the fit applied (gam#3231).
            let score_sd = model
                .latent_z_normalization
                .as_ref()
                .ok_or_else(|| PredictInputError::MissingMetadata {
                    reason: "marginal-slope prediction requires the saved latent-z normalization"
                        .to_string(),
                })?
                .sd;
            let slope_offset = design_slope
                .compose_offset(offset_noise.view(), "marginal-slope slope prediction")
                .map_err(|error| PredictInputError::InvalidInput {
                    reason: error.to_string(),
                })?
                * score_sd;
            let local = build_marginal_slope_local_auxiliary_matrix(model, design_input, col_map)?;
            let auxiliary_matrix = match model.residual_repair.as_ref() {
                None => local,
                // Local-empirical conditioning columns first, the residual
                // features after them; the predictor reads each block by width.
                Some(geometry) => {
                    let residual =
                        build_residual_repair_feature_matrix(geometry, design_input, col_map)?;
                    Some(match local {
                        None => residual,
                        Some(local) => ndarray::concatenate![ndarray::Axis(1), local, residual],
                    })
                }
            };
            Ok(PredictInput {
                design: design.design.clone(),
                offset: mean_offset,
                design_noise: Some(design_slope.design.clone()),
                offset_noise: Some(slope_offset),
                auxiliary_scalar: Some(z),
                auxiliary_matrix,
            })
        }
        PredictModelClass::Survival => Err(PredictInputError::InvalidInput {
            reason: "build_predict_input_for_model should not be called for survival models"
                .to_string(),
        }),
        PredictModelClass::TransformationNormal => {
            if noise_offset_supplied {
                return Err(PredictInputError::InvalidInput {
                    reason:
                        "--noise-offset-column is not supported for transformation-normal prediction"
                            .to_string(),
                });
            }
            transformation_normal::predict_input(model, &design, offset)
        }
    }
}

/// Build a `PredictInput` for model types backed directly by `PredictableModel`.
///
/// Survival prediction has its own design assembly because it needs entry/exit
/// time geometry before it can call the same predictor/output machinery.
pub fn build_predict_input_for_model(
    model: &FittedModel,
    data: ndarray::ArrayView2<'_, f64>,
    col_map: &HashMap<String, usize>,
    training_headers: Option<&Vec<String>>,
    offset: &Array1<f64>,
    offset_noise: &Array1<f64>,
    noise_offset_supplied: bool,
) -> Result<PredictInput, String> {
    build_predict_input_for_model_inner(
        model,
        data,
        col_map,
        training_headers,
        offset,
        offset_noise,
        noise_offset_supplied,
    )
    .map_err(Into::into)
}

impl FittedModel {
    /// The declared conditional law's standardized residual `ζ = (z − m(a))/√v(a)`
    /// of each row of `data`, through the map the fit applied to its latent score
    /// and prediction applies again (gam#3016). `None` when the fit consumed no
    /// conditional law.
    ///
    /// The conditional location-scale law is exact when ζ has the same law in every
    /// context. Its held-out adequacy check within a stratum is therefore that
    /// stratum's law of ζ against the training residual law. The raw score's law
    /// against the pooled training law also counts the location and scale shifts
    /// the conditional law absorbs.
    ///
    /// Both marginal-slope hosts read ζ from the same two pieces their predictors
    /// read: the score column (`ctn::latent_scores`) and the
    /// design of `resolved_termspec`. That design is the Bernoulli predictor's
    /// primary design and the trailing covariate block of the survival predictor's
    /// q-design, so no survival time column is needed.
    pub fn latent_conditional_residual(
        &self,
        data: ndarray::ArrayView2<'_, f64>,
        col_map: &HashMap<String, usize>,
    ) -> Result<Option<Array1<f64>>, PredictInputError> {
        let runtime = self.saved_prediction_runtime()?;
        if runtime.latent_z_conditional_calibration.is_none() {
            return Ok(None);
        }
        if self.survival_marginal_slope_joint_latent_law.is_some() {
            return Err(PredictInputError::InvalidInput {
                reason: "latent conditional residual: the model is anchored on the joint latent \
                         law of K ≥ 2 scores, which one score's residual does not describe"
                    .to_string(),
            });
        }
        let z_raw = crate::inference::ctn::latent_scores(self, data, col_map)
            .map_err(|reason| PredictInputError::InvalidInput { reason })?;
        let design = prediction_design(self, data, col_map, self.training_headers.as_ref())?;
        self.fitted_latent_score(&z_raw, &design.design, "latent conditional residual")
            .map(Some)
    }

    /// Each row's fitted latent score (gam#3016): `z_raw` through the map this saved
    /// marginal-slope model applied to its latent score before any kernel read it, the
    /// saved normalisation and then the rank-INT or the conditional location-scale
    /// calibration the fit minted, the conditional one reading `a` as the whole of
    /// `conditioning`. A host that replays the fitted model on rows of its own, as the
    /// saved-model ALO does, reads the score here instead of composing the maps itself.
    pub fn fitted_latent_score(
        &self,
        z_raw: &Array1<f64>,
        conditioning: &DesignMatrix,
        context: &str,
    ) -> Result<Array1<f64>, PredictInputError> {
        let normalization = self.latent_z_normalization.as_ref().ok_or_else(|| {
            PredictInputError::MissingMetadata {
                reason: format!("{context} requires the saved latent-z normalization"),
            }
        })?;
        FittedLatentScoreMap {
            normalization,
            rank_int: self.latent_z_rank_int_calibration.as_ref(),
            conditional: self.latent_z_conditional_calibration.as_ref(),
            span: LatentConditioningSpan::PrimaryDesign,
        }
        .apply(z_raw, conditioning, context)
        .map_err(|error| PredictInputError::InvalidInput {
            reason: error.to_string(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A saved local-law marginal-slope model whose one conditioning column is
    /// the training table's `ctx`, the second of `[z, ctx]`.
    fn local_law_model() -> FittedModel {
        use crate::inference::model::{FittedFamily, FittedModelPayload, ModelKind};
        let mut payload = FittedModelPayload::new(
            "y ~ 1".to_string(),
            ModelKind::MarginalSlope,
            FittedFamily::MarginalSlope {
                likelihood: gam_problem::types::LikelihoodSpec::binomial_probit(),
                base_link: gam_problem::types::InverseLink::Standard(
                    gam_problem::types::StandardLink::Probit,
                ),
                frailty: crate::survival::lognormal_kernel::FrailtySpec::None,
            },
            "bernoulli-marginal-slope".to_string(),
        );
        payload.set_training_feature_metadata(
            vec!["z".to_string(), "ctx".to_string()],
            vec![(0.0, 0.0), (0.0, 0.0)],
        );
        let grid = crate::bms::EmpiricalZGrid {
            nodes: vec![-1.0, 1.0],
            weights: vec![0.5, 0.5],
        };
        payload.latent_measure = Some(LatentMeasureKind::LocalEmpirical {
            feature_cols: vec![1],
            input_scales: Some(vec![2.0]),
            centers: vec![vec![-1.0], vec![1.0]],
            grids: vec![grid.clone(), grid],
            top_k: 1,
            bandwidth: 0.25,
            mixture: crate::bms::LocalLawMixture::default(),
            train_row_mixtures: std::sync::Arc::new(Vec::new()),
        });
        FittedModel::from_payload(payload)
    }

    /// The conditioning column is read by its training name wherever the
    /// prediction table puts it, and a table without it is refused rather than
    /// read at the fit-time index (which here holds `z`).
    #[test]
    fn local_law_conditioning_columns_resolve_by_name_or_refuse() {
        let model = local_law_model();
        let data = ndarray::array![[4.0, 0.5, 9.0], [6.0, -0.5, 7.0]];
        let reordered: HashMap<String, usize> = [
            ("ctx".to_string(), 0),
            ("z".to_string(), 1),
            ("w".to_string(), 2),
        ]
        .into_iter()
        .collect();
        let local = build_marginal_slope_local_auxiliary_matrix(&model, data.view(), &reordered)
            .expect("the conditioning column is present by name")
            .expect("a local law has conditioning values");
        assert_eq!(local, ndarray::array![[2.0], [3.0]]);

        let missing: HashMap<String, usize> = [("w".to_string(), 0), ("z".to_string(), 1)]
            .into_iter()
            .collect();
        let err = build_marginal_slope_local_auxiliary_matrix(&model, data.view(), &missing)
            .expect_err("a table without the conditioning column is refused");
        assert!(err.to_string().contains("ctx"), "got: {err}");
    }
    #[test]
    fn local_law_column_identity_is_invariant_to_table_permutation() {
        let model = local_law_model();
        let original = ndarray::array![[0.5, 4.0], [-0.5, 6.0]];
        let reordered = ndarray::array![[4.0, 0.5], [6.0, -0.5]];
        let original_names = [("z".into(), 0), ("ctx".into(), 1)].into_iter().collect();
        let reordered_names = [("ctx".into(), 0), ("z".into(), 1)].into_iter().collect();
        let first =
            build_marginal_slope_local_auxiliary_matrix(&model, original.view(), &original_names)
                .unwrap();
        let second =
            build_marginal_slope_local_auxiliary_matrix(&model, reordered.view(), &reordered_names)
                .unwrap();
        assert_eq!(first, second);
        assert_eq!(first, Some(ndarray::array![[2.0], [3.0]]));
    }

    #[test]
    fn local_law_refuses_missing_metadata_and_invalid_column_indices() {
        let data = ndarray::array![[0.5, 4.0]];
        let columns = [("z".into(), 0), ("ctx".into(), 1)].into_iter().collect();
        let mut model = local_law_model();
        model.training_headers = None;
        assert!(matches!(
            build_marginal_slope_local_auxiliary_matrix(&model, data.view(), &columns),
            Err(PredictInputError::MissingMetadata { .. })
        ));

        let mut model = local_law_model();
        model.training_headers = Some(vec!["z".into()]);
        assert!(matches!(
            build_marginal_slope_local_auxiliary_matrix(&model, data.view(), &columns),
            Err(PredictInputError::DimensionMismatch { .. })
        ));

        let model = local_law_model();
        let invalid_columns = [("ctx".into(), 2)].into_iter().collect();
        assert!(matches!(
            build_marginal_slope_local_auxiliary_matrix(&model, data.view(), &invalid_columns),
            Err(PredictInputError::DimensionMismatch { .. })
        ));
    }
}
