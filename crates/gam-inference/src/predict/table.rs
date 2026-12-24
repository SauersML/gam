//! A saved model's prediction on a table: the function behind `gam predict` and gamfit's
//! `Model.predict` for every model class. A survival model is predicted at each row's own exit time;
//! its surfaces over a time grid are [`crate::predict::predict_survival_surfaces`].
//!
//! Rows are predicted in chunks whose size depends on the coefficient count alone, so the memory
//! beyond the table and the published columns does not grow with the number of rows.

use crate::predict::covariance::point_covariance_note;
use crate::predict::predictor::{BandRequest, Posterior, Predictor, RowTerms, with_posterior};
use crate::predict::survival_table::SurvivalPass;
use crate::predict::{
    FittedModelPredictExt, InferenceCovarianceMode, IntervalReference, PredictInput,
    joint_expectile_curves,
};
use gam_data::EncodedDataset;
use gam_models::fit_orchestration::{
    FitFailure, WorkflowError, resolve_offset_column, resolve_weight_column,
};
use gam_models::inference::model::{FittedModel, PredictModelClass};
use gam_models::inference::predict_input::{
    TransformationNormalMean, TransformationNormalPrediction, TransformationNormalQuantileGrid,
    build_predict_input_for_model, build_transformation_normal_quantile_grid,
    predict_transformation_normal,
};
use gam_models::survival::construction::SurvivalLikelihoodMode;
use gam_models::survival::predict::{
    require_saved_survival_likelihood_mode, saved_fit_result,
};
use gam_problem::LinkFunction;
use gam_solve::model_types::UnifiedFitResult;
use gam_solve::residual_cascade::ResidualCascadeFit;
use ndarray::{Array1, s};
use rayon::iter::{IntoParallelIterator, ParallelIterator};
use std::collections::HashMap;
use std::ops::Range;

/// What to publish beside the posterior-mean point, and where the offsets come from.
#[derive(Clone, Debug, Default)]
pub struct PredictOptions<'a> {
    /// Coverage of the bands; `None` publishes points only.
    pub level: Option<f64>,
    /// `None` is the definition the fit publishes. A named one is a requirement, refused when the
    /// fit cannot supply it.
    pub covariance_mode: Option<InferenceCovarianceMode>,
    /// Also publish the band of a fresh response, at `level`.
    pub observation_interval: bool,
    /// Columns read in place of the model's saved offset columns.
    pub offset_column: Option<&'a str>,
    pub noise_offset_column: Option<&'a str>,
}

impl PredictOptions<'_> {
    /// The mean and noise offsets of the table's rows, from the columns named here or saved with the
    /// model.
    pub(crate) fn offsets(
        &self,
        model: &FittedModel,
        table: &EncodedDataset,
        col_map: &HashMap<String, usize>,
    ) -> Result<(Array1<f64>, Array1<f64>), WorkflowError> {
        let noise_offset_column =
            self.noise_offset_column.or(model.noise_offset_column.as_deref());
        let class = model.predict_model_class();
        let second_predictor = match class {
            PredictModelClass::Standard | PredictModelClass::TransformationNormal => false,
            PredictModelClass::GaussianLocationScale
            | PredictModelClass::BinomialLocationScale
            | PredictModelClass::DispersionLocationScale
            | PredictModelClass::BernoulliMarginalSlope => true,
            PredictModelClass::Survival => matches!(
                require_saved_survival_likelihood_mode(model)?,
                SurvivalLikelihoodMode::LocationScale | SurvivalLikelihoodMode::MarginalSlope
            ),
        };
        if noise_offset_column.is_some() && !second_predictor {
            return Err(format!(
                "a noise offset needs a model with a second predictor (location-scale or \
                 marginal-slope); this is a {} model without one",
                class.name()
            )
            .into());
        }
        let offset_column = self.offset_column.or(model.offset_column.as_deref());
        Ok((
            resolve_offset_column(table, col_map, offset_column)?,
            resolve_offset_column(table, col_map, noise_offset_column)?,
        ))
    }
}

/// Named columns, one value per row in publication order, and the covariance behind them.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Prediction {
    pub columns: Vec<(String, Vec<f64>)>,
    /// `E[1 − μ]` of the rows of a posterior band, which `1 − μ̂` loses where a probability rounds to
    /// one. Empty without a band.
    pub mean_complement: Vec<f64>,
    /// `None` for a point that consults no covariance.
    pub point_covariance: Option<InferenceCovarianceMode>,
    pub uncertainty_covariance: Option<InferenceCovarianceMode>,
    /// What the posterior-mean point is conditional on when the fit withheld its covariance
    /// (gam#2985).
    pub point_note: Option<String>,
    /// How many rows have no posterior mean, and why. Their point and bands are not a number.
    pub missing_mean_note: Option<String>,
    /// How a band that is not the posterior's was built.
    pub interval_method: Option<String>,
}

impl Prediction {
    pub fn column(&self, name: &str) -> Option<&[f64]> {
        self.columns
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, values)| values.as_slice())
    }

    /// Notes the rows whose `point` is not a number.
    fn with_missing_means_noted(mut self, point: &str) -> Self {
        let values = self.column(point).unwrap_or_default();
        let (missing, rows) = (values.iter().filter(|value| value.is_nan()).count(), values.len());
        if missing > 0 {
            self.missing_mean_note = Some(format!(
                "{missing} of {rows} rows {} no posterior mean: the training data say so little about \
                 them that the variance of the mean is too large to represent",
                if missing == 1 { "has" } else { "have" }
            ));
        }
        self
    }

    /// Appends the rows of `next`, which publishes the same columns.
    pub(crate) fn extend(&mut self, next: Prediction) -> Result<(), WorkflowError> {
        let names = |part: &Prediction| -> Vec<String> {
            part.columns.iter().map(|(name, _)| name.clone()).collect()
        };
        if names(self) != names(&next) {
            return Err(FitFailure::invariant(format!(
                "two row chunks of one prediction publish {:?} and {:?}",
                names(self),
                names(&next)
            ))
            .into());
        }
        for ((_, values), (_, more)) in self.columns.iter_mut().zip(next.columns) {
            values.extend(more);
        }
        self.mean_complement.extend(next.mean_complement);
        Ok(())
    }
}

/// Predicts every row of `table`, encoded against the model's schema.
///
/// The model class names its columns: the plug-in pair and the posterior mean, the fitted
/// response-side scale and expectile curves of the classes that have them, then the posterior
/// standard errors, the posterior band and the observation band that `options` asks for.
pub fn predict_table(
    model: &FittedModel,
    table: &EncodedDataset,
    options: &PredictOptions<'_>,
) -> Result<Prediction, WorkflowError> {
    if let Some(level) = options.level
        && !(level > 0.0 && level < 1.0)
    {
        return Err(format!("a coverage level lies in (0, 1), got {level}").into());
    }
    if options.observation_interval && options.level.is_none() {
        return Err("an observation band is published at the posterior band's level: ask for both".into());
    }
    let col_map = table.column_map();
    // A prior-weighted fit's fresh response has variance `φ/wᵢ`, so its band needs the row's own
    // weight (gam#2077).
    let weights = if options.observation_interval {
        saved_weights(model, table, &col_map)?
    } else {
        None
    };
    let rows = table.values.nrows();
    if model.predict_model_class() == PredictModelClass::Survival {
        let pass = SurvivalPass::new(model, table, &col_map, options)?;
        // Every chunk factorizes the coefficient covariance, so it takes at least one row per
        // coefficient.
        let width = saved_fit_result(model)?.beta.len();
        let chunk = chunk_rows(width).max(width);
        return in_row_chunks(rows, chunk, |rows| pass.predict(rows));
    }
    if let Some((names, fit)) = model.saved_residual_cascade()? {
        if options.offset_column.or(options.noise_offset_column).is_some() {
            return Err("a residual cascade is fitted without an offset and predicts without one".into());
        }
        let columns = names
            .iter()
            .map(|name| {
                col_map.get(name).copied().ok_or_else(|| WorkflowError::SchemaMismatch {
                    reason: format!("prediction data is missing the model's feature column '{name}'"),
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let point = |row: usize| -> Vec<f64> {
            columns.iter().map(|&j| table.values[[row, j]]).collect()
        };
        return residual_cascade_prediction(&fit, rows, point, weights.as_ref(), options);
    }

    let fit = saved_fit_result(model)?;
    let chunk = chunk_rows(fit.beta.len());
    let inputs = RowInputs::new(model, table, &col_map, options)?;
    if model.predict_model_class() == PredictModelClass::TransformationNormal {
        return in_row_chunks(rows, chunk, |rows| {
            transformation_normal_rows(&inputs, rows, options)
        });
    }
    let predictor = model.predictor().map_err(|reason| {
        FitFailure::input(format!(
            "the saved {} model could not construct a predictor: {reason}",
            model.predict_model_class().name()
        ))
    })?;
    let bands = options.level.map(|level| BandRequest {
        level,
        covariance: options
            .covariance_mode
            .unwrap_or_else(|| fit.published_covariance_mode()),
        observation: options.observation_interval,
    });
    with_posterior(&*predictor, fit, options.covariance_mode, bands.as_ref(), |posterior| {
        let pass = RowPass {
            inputs,
            predictor: &*predictor,
            posterior,
            fit,
            weights: weights.as_ref(),
            bands: bands.as_ref(),
        };
        in_row_chunks(rows, chunk, |rows| pass.predict(rows))
    })
    .map_err(|error| FitFailure::from(error).context("prediction failed"))?
    .map(|prediction| prediction.with_missing_means_noted(model.prediction_point_column()))
}

/// The prior weights of the rows of a table, on which the spread of a new response depends. `None`
/// for a fit without weights.
pub(crate) fn saved_weights(
    model: &FittedModel,
    table: &EncodedDataset,
    col_map: &HashMap<String, usize>,
) -> Result<Option<Array1<f64>>, WorkflowError> {
    let Some(column) = model.weight_column.as_deref() else {
        return Ok(None);
    };
    if !col_map.contains_key(column) {
        return Err(WorkflowError::SchemaMismatch {
            reason: format!(
                "missing column '{column}': the spread of a new response depends on its prior weight"
            ),
        });
    }
    resolve_weight_column(table, col_map, Some(column)).map(Some)
}

/// The model has no credible band: the posterior of `E[Y | x]` needs `∂h⁻¹/∂β`.
fn transformation_normal_rows(
    inputs: &RowInputs<'_>,
    rows: Range<usize>,
    options: &PredictOptions<'_>,
) -> Result<Prediction, WorkflowError> {
    if options.level.is_some() && !options.observation_interval {
        return Err(
            "a transformation-normal model has no interval for the mean, only one for a new \
             observation: add observation_interval=True (--observation-interval on the command line)"
                .into(),
        );
    }
    if options.level.is_some()
        && options.covariance_mode == Some(InferenceCovarianceMode::SmoothingCorrected)
    {
        return Err(
            "the band of a transformation-normal model holds the uncertainty of its coefficients at \
             the fitted smoothing parameters, not that of the smoothing parameters: ask for the \
             conditional covariance"
                .into(),
        );
    }
    // `h(Y)` is standard normal, not Student-t.
    let levels = match options.level {
        Some(level) => {
            let z = IntervalReference::Normal.central_multiplier(level)?;
            vec![-z, z]
        }
        None => Vec::new(),
    };
    let prediction = inputs
        .transformation_normal(rows.clone(), &levels)
        .map_err(|error| FitFailure::from(error).context("prediction failed"))?;
    if let Some(row) =
        prediction.quantiles.outer_iter().position(|limits| limits.iter().any(|v| v.is_nan()))
    {
        return Err(FitFailure::input(format!(
            "the observation band is undefined at row {}: the coefficients are so uncertain there \
             that a limit does not move outwards with the level",
            rows.start + row
        ))
        .into());
    }
    let class = PredictModelClass::TransformationNormal;
    let mean = &prediction.mean_plugin + &prediction.correction;
    let mut columns = vec![
        (plugin_predictor_column(class), prediction.mean_plugin.clone()),
        ("mean_plugin", prediction.mean_plugin),
        (class.point_column(), mean),
    ];
    for (name, limit) in
        ["observation_lower", "observation_upper"].into_iter().zip(prediction.quantiles.columns())
    {
        columns.push((name, limit.to_owned()));
    }
    Ok(Prediction {
        columns: columns
            .into_iter()
            .map(|(name, values)| (name.to_string(), values.to_vec()))
            .collect(),
        point_covariance: Some(InferenceCovarianceMode::Conditional),
        uncertainty_covariance: options.level.map(|_| InferenceCovarianceMode::Conditional),
        ..Prediction::default()
    })
}

fn plugin_predictor_column(class: PredictModelClass) -> &'static str {
    if class.publishes_estimand_explicit_schema() {
        "linear_predictor_plugin"
    } else {
        "linear_predictor"
    }
}

/// Predicts `rows` rows in parallel, `chunk` at a time, and joins the parts in row order.
pub(crate) fn in_row_chunks(
    rows: usize,
    chunk: usize,
    predict: impl Fn(Range<usize>) -> Result<Prediction, WorkflowError> + Sync,
) -> Result<Prediction, WorkflowError> {
    let starts: Vec<usize> = (0..rows.max(1)).step_by(chunk).collect();
    let parts = starts
        .into_par_iter()
        .map(|start| {
            let end = (start + chunk).min(rows);
            predict(start..end).map_err(|error| {
                if rows > chunk {
                    let note = format!("rows are counted from row {start} of the table");
                    FitFailure::from(error).annotated(note).into()
                } else {
                    error
                }
            })
        })
        .collect::<Result<Vec<_>, WorkflowError>>()?;
    let mut parts = parts.into_iter();
    let mut whole = parts.next().unwrap_or_default();
    for (_, values) in &mut whole.columns {
        values.reserve_exact(rows - values.len());
    }
    for part in parts {
        whole.extend(part)?;
    }
    Ok(whole)
}

/// Rows per chunk: as many as the library's working-memory target holds.
pub(crate) fn chunk_rows(coefficients: usize) -> usize {
    gam_runtime::resource::rows_for_target_bytes(
        gam_runtime::resource::LIBRARY_ROW_CHUNK_TARGET_BYTES,
        coefficients.max(1),
    )
}

/// What the predictor of a model reads at a table's rows, built for a range of them at a time.
pub(crate) struct RowInputs<'a> {
    model: &'a FittedModel,
    table: &'a EncodedDataset,
    col_map: &'a HashMap<String, usize>,
    offset: Array1<f64>,
    noise_offset: Array1<f64>,
    noise_offset_supplied: bool,
}

impl<'a> RowInputs<'a> {
    pub(crate) fn new(
        model: &'a FittedModel,
        table: &'a EncodedDataset,
        col_map: &'a HashMap<String, usize>,
        options: &PredictOptions<'_>,
    ) -> Result<Self, WorkflowError> {
        let (offset, noise_offset) = options.offsets(model, table, col_map)?;
        Ok(Self {
            model,
            table,
            col_map,
            offset,
            noise_offset,
            noise_offset_supplied: options
                .noise_offset_column
                .or(model.noise_offset_column.as_deref())
                .is_some(),
        })
    }

    pub(crate) fn of(&self, rows: Range<usize>) -> Result<PredictInput, WorkflowError> {
        Ok(build_predict_input_for_model(
            self.model,
            self.table.values.slice(s![rows.clone(), ..]),
            self.col_map,
            self.model.training_headers.as_ref(),
            &self.offset.slice(s![rows.clone()]).to_owned(),
            &self.noise_offset.slice(s![rows]).to_owned(),
            self.noise_offset_supplied,
        )?)
    }

    /// The prediction of a transformation-normal model at `rows`, with the quantiles of a fresh
    /// response at the latent `levels`.
    fn transformation_normal(
        &self,
        rows: Range<usize>,
        levels: &[f64],
    ) -> Result<TransformationNormalPrediction, WorkflowError> {
        Ok(predict_transformation_normal(
            self.model,
            self.table.values.slice(s![rows.clone(), ..]),
            self.col_map,
            self.model.training_headers.as_ref(),
            &self.offset.slice(s![rows]).to_owned(),
            levels,
        )?)
    }

    /// The response law of a transformation-normal model at every row.
    pub(crate) fn transformation_normal_law(
        &self,
    ) -> Result<TransformationNormalQuantileGrid, WorkflowError> {
        Ok(build_transformation_normal_quantile_grid(
            self.model,
            self.table.values.view(),
            self.col_map,
            self.model.training_headers.as_ref(),
            &self.offset,
        )?)
    }

    /// The conditional mean of a transformation-normal model at `rows` for any coefficients.
    pub(crate) fn transformation_normal_mean(
        &self,
        rows: Range<usize>,
    ) -> Result<TransformationNormalMean<'a>, WorkflowError> {
        Ok(TransformationNormalMean::new(
            self.model,
            self.table.values.slice(s![rows.clone(), ..]),
            self.col_map,
            self.model.training_headers.as_ref(),
            &self.offset.slice(s![rows]).to_owned(),
        )?)
    }
}

/// One prediction's posterior, inputs and request, shared by its row chunks.
struct RowPass<'a> {
    inputs: RowInputs<'a>,
    predictor: &'a dyn Predictor,
    posterior: &'a Posterior<'a>,
    fit: &'a UnifiedFitResult,
    weights: Option<&'a Array1<f64>>,
    bands: Option<&'a BandRequest>,
}

impl RowPass<'_> {
    fn predict(&self, rows: Range<usize>) -> Result<Prediction, WorkflowError> {
        let model = self.inputs.model;
        let input = self.inputs.of(rows.clone())?;
        // Over the raw rows: the design input is clipped to the training ranges.
        let extrapolation_variance =
            if self.bands.is_some() || model.likelihood().link_function() != LinkFunction::Identity {
                model
                    .extrapolation_variance(
                        self.inputs.table.values.slice(s![rows.clone(), ..]),
                        self.inputs.col_map,
                    )
                    .map_err(FitFailure::input)?
            } else {
                None
            };
        let terms = RowTerms {
            weights: self.weights.map(|weights| weights.slice(s![rows])),
            extrapolation_variance: extrapolation_variance.as_ref(),
        };
        let prediction = self
            .posterior
            .predict(&input, terms)
            .map_err(|error| FitFailure::from(error).context("prediction failed"))?;
        let class = model.predict_model_class();
        if self.bands.is_some_and(|bands| bands.observation) && prediction.observation.is_none() {
            return Err(format!(
                "a {} model has no conditional response variance to form an observation band from",
                class.name()
            )
            .into());
        }
        let noise_scale = self
            .predictor
            .fitted_scale()
            .map(|scale| scale.standard_deviation(&input))
            .transpose()
            .map_err(|error| FitFailure::from(error).context("noise-scale prediction failed"))?;
        let curves =
            joint_expectile_curves(model, self.predictor, self.fit, &input, &prediction.mean)
                .map_err(|error| {
                    FitFailure::from(error).context("expectile curve prediction failed")
                })?;
        let explicit = class.publishes_estimand_explicit_schema();
        let named = |explicit_name: &str, class_name: &str| {
            if explicit { explicit_name } else { class_name }.to_string()
        };
        let uncertainty_covariance = prediction.credible.as_ref().map(|band| band.covariance);
        let mut columns = vec![
            (plugin_predictor_column(class).to_string(), prediction.eta),
            ("mean_plugin".to_string(), prediction.mean_plugin),
            (class.point_column().to_string(), prediction.mean),
        ];
        columns.extend(noise_scale.map(|scale| ("noise_scale".to_string(), scale)));
        columns.extend(curves.into_iter().flatten());
        if let Some(derivative) = prediction.score_derivative {
            columns.extend([
                ("mean_score_derivative".to_string(), derivative.mean),
                ("probit_score_derivative".to_string(), derivative.probit),
            ]);
        }
        let mut mean_complement = Vec::new();
        if let Some(band) = prediction.credible {
            mean_complement = band.complement.to_vec();
            columns.extend([
                (
                    named("linear_predictor_standard_error", "eta_std_error"),
                    band.eta_standard_error,
                ),
                (
                    named("posterior_mean_standard_error", "std_error"),
                    band.standard_error,
                ),
                (named("posterior_mean_lower", "mean_lower"), band.lower),
                (named("posterior_mean_upper", "mean_upper"), band.upper),
            ]);
        }
        if let Some(band) = prediction.observation {
            columns.extend([
                ("observation_lower".to_string(), band.lower),
                ("observation_upper".to_string(), band.upper),
            ]);
        }
        Ok(Prediction {
            columns: columns
                .into_iter()
                .map(|(name, values)| (name, values.to_vec()))
                .collect(),
            mean_complement,
            point_covariance: prediction.point_covariance,
            uncertainty_covariance,
            point_note: prediction
                .point_covariance
                .and_then(|_| point_covariance_note(self.fit)),
            ..Prediction::default()
        })
    }
}

/// Predicts from a residual cascade, which carries its exact Gaussian posterior under an identity
/// link, at the coordinates `point(row)`. `σ̂²` is profiled, so both bands are Student-t on the
/// restricted degrees of freedom, and a fresh response adds `σ̂²/wᵢ`.
fn residual_cascade_prediction(
    fit: &ResidualCascadeFit,
    rows: usize,
    point: impl Fn(usize) -> Vec<f64> + Sync,
    weights: Option<&Array1<f64>>,
    options: &PredictOptions<'_>,
) -> Result<Prediction, WorkflowError> {
    if options.level.is_some()
        && options.covariance_mode == Some(InferenceCovarianceMode::SmoothingCorrected)
    {
        return Err(
            "a residual cascade's posterior variance is conditional on its profiled smoothing \
             parameter, and no smoothing-corrected one exists for it (gam#2296): ask for the \
             conditional covariance"
                .into(),
        );
    }
    let (mean, variance): (Vec<f64>, Vec<f64>) = (0..rows)
        .into_par_iter()
        .map(|row| {
            let (mean, variance) = fit
                .predict(&point(row))
                .map_err(|error| {
                    FitFailure::input(format!("prediction failed at row {row}: {error}"))
                })?;
            Ok((mean, variance.max(0.0)))
        })
        .collect::<Result<Vec<_>, WorkflowError>>()?
        .into_iter()
        .unzip();
    let mut columns = Vec::new();
    if let Some(level) = options.level {
        let degrees_of_freedom = fit.residual_degrees_of_freedom();
        let multiplier = IntervalReference::StudentT { degrees_of_freedom }
            .central_multiplier(level)?;
        let end = |side: f64, noise: &dyn Fn(usize) -> f64| -> Vec<f64> {
            (0..rows)
                .map(|row| mean[row] + side * multiplier * (variance[row] + noise(row)).sqrt())
                .collect()
        };
        let none = |_: usize| 0.0;
        let standard_error: Vec<f64> = variance.iter().map(|v| v.sqrt()).collect();
        columns.extend([
            ("linear_predictor_standard_error", standard_error.clone()),
            ("posterior_mean_standard_error", standard_error),
            ("posterior_mean_lower", end(-1.0, &none)),
            ("posterior_mean_upper", end(1.0, &none)),
        ]);
        if options.observation_interval {
            let noise = |row: usize| fit.sigma2 / weights.map_or(1.0, |weights| weights[row]);
            columns.extend([
                ("observation_lower", end(-1.0, &noise)),
                ("observation_upper", end(1.0, &noise)),
            ]);
        }
    }
    let points = [
        ("linear_predictor_plugin", mean.clone()),
        ("mean_plugin", mean.clone()),
        ("posterior_mean", mean),
    ];
    Ok(Prediction {
        columns: points
            .into_iter()
            .chain(columns)
            .map(|(name, values)| (name.to_string(), values))
            .collect(),
        point_covariance: None,
        uncertainty_covariance: options.level.map(|_| InferenceCovarianceMode::Conditional),
        ..Prediction::default()
    })
}

#[cfg(test)]
mod tests {
    use super::{PredictOptions, Prediction, chunk_rows, predict_table};
    use crate::predict::test_support::init_parallelism;
    use gam_models::fit_orchestration::FitConfig;
    use gam_models::inference::model::FittedModel;
    use gam_models::inference::model_payload_builders::fit_formula_to_payload;
    use gam_runtime::resource::LIBRARY_ROW_CHUNK_TARGET_BYTES;
    use ndarray::Array2;

    /// Rows are predicted in chunks. A row has the same bands wherever it stands in a table, and
    /// its own weight stays with it.
    #[test]
    fn a_predicted_row_does_not_depend_on_its_chunk() {
        init_parallelism();
        let records = (0..120)
            .map(|row| {
                let (x, w) = (row as f64 / 120.0, [1.0_f64, 100.0][row % 2]);
                let y = 1.0 + (6.0 * x).sin() + 0.3 * (1.7 * row as f64).cos() / w.sqrt();
                [x, y, w].map(|cell| cell.to_string()).to_vec().into()
            })
            .collect();
        let names = ["x", "y", "w"].map(String::from).to_vec();
        let small = gam_data::encode_recordswith_inferred_schema(names, records).expect("a table");
        let config = FitConfig { weight_column: Some("w".to_string()), ..FitConfig::default() };
        let payload =
            fit_formula_to_payload("y ~ s(x)".to_string(), &small, &config).expect("a fit");
        let model = FittedModel::from_payload(payload);
        let coefficients = model.fit_result.as_ref().expect("the saved fit").beta.len();

        let rows = chunk_rows(coefficients) + 77;
        let mut tiled = small.clone();
        tiled.values = Array2::from_shape_fn((rows, 3), |(row, column)| {
            small.values[[row % 120, column]]
        });
        let options = PredictOptions {
            level: Some(0.9),
            observation_interval: true,
            ..PredictOptions::default()
        };
        let expected = predict_table(&model, &small, &options).expect("the small table");
        let found = predict_table(&model, &tiled, &options).expect("the tiled table");
        assert_eq!(found.columns.len(), expected.columns.len());
        for ((name, values), (_, reference)) in found.columns.iter().zip(&expected.columns) {
            assert_eq!(values.len(), rows, "{name}");
            for (row, value) in values.iter().enumerate() {
                let wanted = reference[row % 120];
                assert!(
                    (value - wanted).abs() <= 1e-10 * wanted.abs().max(1.0),
                    "{name}[{row}] is {value}, and {wanted} in the small table"
                );
            }
        }
    }

    #[test]
    fn a_missing_mean_is_noted_and_a_whole_column_is_not() {
        let note = |mean: Vec<f64>| {
            let columns = vec![("posterior_mean".to_string(), mean)];
            Prediction { columns, ..Prediction::default() }
                .with_missing_means_noted("posterior_mean")
                .missing_mean_note
        };
        assert_eq!(note(vec![0.2, 0.3]), None);
        let found = note(vec![0.2, f64::NAN, 0.3]).expect("a note");
        assert!(found.starts_with("1 of 3 rows has no posterior mean"), "{found}");
        assert!(found.ends_with("too large to represent"), "{found}");
    }

    /// A dense chunk of a wide design is no larger than one of a narrow design.
    #[test]
    fn a_chunk_of_rows_stays_within_the_memory_target_at_any_width() {
        let target = LIBRARY_ROW_CHUNK_TARGET_BYTES;
        for width in [1, 100, 4_000, 100_000] {
            let bytes = chunk_rows(width) * width * size_of::<f64>();
            assert!(bytes <= target, "{width} coefficients take {bytes} bytes of {target}");
        }
    }
}
