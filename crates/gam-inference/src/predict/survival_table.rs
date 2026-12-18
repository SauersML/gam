//! A survival model on a table: its surfaces over a time grid, and the columns [`crate::predict::predict_table`]
//! publishes for each row's own follow-up.

use crate::predict::InferenceCovarianceMode;
use crate::predict::covariance::point_covariance_note;
use crate::predict::table::{PredictOptions, Prediction};
use gam_data::EncodedDataset;
use gam_models::fit_orchestration::WorkflowError;
use gam_models::inference::model::FittedModel;
use gam_models::survival::construction::SurvivalLikelihoodMode;
use gam_models::survival::predict::{
    CompetingRisksPredictResult, RestrictedMeanSurvival, SurvivalPredictEstimand,
    SurvivalPredictRequest, SurvivalPredictResult, predict_competing_risks_survival,
    predict_competing_risks_with_band, predict_latent_window_posterior, predict_survival,
    predict_survival_with_band, require_saved_survival_likelihood_mode, saved_fit_result,
};
use ndarray::{Array1, Array2, s};
use std::collections::HashMap;
use std::ops::Range;

/// The posterior-mean surfaces of a survival model, row by time, with their standard errors and
/// central bands where a level was asked for.
pub enum SurvivalSurfaces {
    SingleEvent(SurvivalPredictResult),
    CompetingRisks(CompetingRisksPredictResult),
}

/// Evaluates every row of `table` at every time of `times`.
///
/// Latent survival and latent binary models have no such surfaces: they predict the probability of
/// each row's own window, which [`crate::predict::predict_table`] publishes.
pub fn predict_survival_surfaces(
    model: &FittedModel,
    table: &EncodedDataset,
    options: &PredictOptions<'_>,
    times: &[f64],
) -> Result<SurvivalSurfaces, WorkflowError> {
    let col_map = table.column_map();
    SurvivalPass::new(model, table, &col_map, options)?
        .surfaces(0..table.values.nrows(), Some(times))
}

impl SurvivalSurfaces {
    /// Each row's values at the last time of the surfaces, which is its own exit time where no grid
    /// was asked for.
    pub fn columns(&self) -> Vec<(String, Vec<f64>)> {
        let last = |surface: &Array2<f64>| surface.column(surface.ncols() - 1).to_vec();
        match self {
            Self::SingleEvent(result) => probability_columns(
                &result.linear_predictor,
                result.survival_plugin.as_ref().map(last),
                last(&result.survival),
                [
                    result.eta_se.as_ref().map(|values| values.to_vec()),
                    result.survival_se.as_ref().map(last),
                    result.survival_lower.as_ref().map(last),
                    result.survival_upper.as_ref().map(last),
                ],
            ),
            Self::CompetingRisks(result) => {
                let mut columns = Vec::new();
                let mut publish = |name: String, point: Vec<f64>, band: Option<[Vec<f64>; 3]>| {
                    columns.push((name.clone(), point));
                    let ends = ["std_error", "lower", "upper"].into_iter();
                    for (end, values) in ends.zip(band.into_iter().flatten()) {
                        columns.push((format!("{name}_{end}"), values));
                    }
                };
                let bands = result.bands.as_ref();
                for (cause, name) in result.endpoint_names.iter().enumerate() {
                    let cause_name = name.replace('-', "_");
                    publish(
                        format!("eta_{cause_name}"),
                        result.linear_predictor[cause].to_vec(),
                        result.eta_se.as_ref().zip(bands).map(|(se, bands)| {
                            [&se[cause], &bands.eta_lower[cause], &bands.eta_upper[cause]]
                                .map(|values| values.to_vec())
                        }),
                    );
                    publish(
                        format!("failure_prob_{cause_name}"),
                        last(&result.cif[cause]),
                        result.cif_se.as_ref().zip(bands).map(|(se, bands)| {
                            [&se[cause], &bands.cif_lower[cause], &bands.cif_upper[cause]].map(last)
                        }),
                    );
                }
                publish(
                    "overall_survival".to_string(),
                    last(&result.overall_survival),
                    result.overall_survival_se.as_ref().zip(bands).map(|(se, bands)| {
                        [se, &bands.overall_survival_lower, &bands.overall_survival_upper].map(last)
                    }),
                );
                columns
            }
        }
    }

    /// The mean event-free time up to the last time of the grid, all causes together.
    pub fn restricted_mean(&self) -> Option<RestrictedMeanSurvival> {
        match self {
            Self::SingleEvent(result) => result.rmst_over_prediction_horizon(),
            Self::CompetingRisks(result) => result.overall_rmst_over_prediction_horizon(),
        }
    }

    fn covariance_source(&self) -> Option<InferenceCovarianceMode> {
        match self {
            Self::SingleEvent(result) => result.covariance_source,
            Self::CompetingRisks(result) => result.covariance_source,
        }
    }
}

/// The columns of a survival probability: the index, the plug-in, the posterior mean and its
/// complement, then the standard errors of the index and of the probability and its central band.
fn probability_columns(
    eta: &Array1<f64>,
    plugin: Option<Vec<f64>>,
    survival: Vec<f64>,
    [eta_std_error, std_error, lower, upper]: [Option<Vec<f64>>; 4],
) -> Vec<(String, Vec<f64>)> {
    let failure = complement(&survival);
    [
        ("eta", Some(eta.to_vec())),
        ("survival_prob_plugin", plugin),
        ("survival_prob", Some(survival)),
        ("failure_prob", Some(failure)),
        ("eta_std_error", eta_std_error),
        ("std_error", std_error),
        ("mean_lower", lower),
        ("mean_upper", upper),
    ]
    .into_iter()
    .filter_map(|(name, values)| Some((name.to_string(), values?)))
    .collect()
}

fn complement(probability: &[f64]) -> Vec<f64> {
    probability.iter().map(|value| 1.0 - value).collect()
}

/// One prediction's model, table and request, shared by its row chunks.
pub(crate) struct SurvivalPass<'a> {
    model: &'a FittedModel,
    table: &'a EncodedDataset,
    col_map: &'a HashMap<String, usize>,
    offset: Array1<f64>,
    noise_offset: Array1<f64>,
    covariance_mode: InferenceCovarianceMode,
    level: Option<f64>,
}

impl<'a> SurvivalPass<'a> {
    pub(crate) fn new(
        model: &'a FittedModel,
        table: &'a EncodedDataset,
        col_map: &'a HashMap<String, usize>,
        options: &PredictOptions<'_>,
    ) -> Result<Self, WorkflowError> {
        if options.observation_interval {
            return Err("a survival prediction is a probability and has no response band beside it".into());
        }
        let (offset, noise_offset) = options.offsets(model, table, col_map)?;
        let published = saved_fit_result(model)?.published_covariance_mode();
        Ok(Self {
            model,
            table,
            col_map,
            offset,
            noise_offset,
            covariance_mode: options.covariance_mode.unwrap_or(published),
            level: options.level,
        })
    }

    fn with_request<T>(
        &self,
        rows: Range<usize>,
        time_grid: Option<&[f64]>,
        predict: impl FnOnce(SurvivalPredictRequest<'_>) -> Result<T, WorkflowError>,
    ) -> Result<T, WorkflowError> {
        let of_rows = |values: &Array1<f64>| values.slice(s![rows.clone()]).to_owned();
        predict(SurvivalPredictRequest {
            model: self.model,
            data: self.table.values.slice(s![rows.clone(), ..]),
            col_map: self.col_map,
            training_headers: self.model.training_headers.as_ref(),
            primary_offset: &of_rows(&self.offset),
            noise_offset: &of_rows(&self.noise_offset),
            time_grid,
            with_uncertainty: self.level.is_some(),
            estimand: SurvivalPredictEstimand::PosteriorMean,
        })
    }

    fn surfaces(
        &self,
        rows: Range<usize>,
        time_grid: Option<&[f64]>,
    ) -> Result<SurvivalSurfaces, WorkflowError> {
        let several = self.model.survival_cause_count.is_some_and(|causes| causes > 1);
        let mode = self.covariance_mode;
        self.with_request(rows, time_grid, |request| {
            Ok(match (several, self.level) {
                (false, None) => SurvivalSurfaces::SingleEvent(predict_survival(request, mode)?),
                (false, Some(level)) => SurvivalSurfaces::SingleEvent(
                    predict_survival_with_band(request, mode, level)?,
                ),
                (true, None) => SurvivalSurfaces::CompetingRisks(
                    predict_competing_risks_survival(request, mode)?,
                ),
                (true, Some(level)) => SurvivalSurfaces::CompetingRisks(
                    predict_competing_risks_with_band(request, mode, level)?,
                ),
            })
        })
    }

    /// The prediction of `rows` at their own exit times.
    pub(crate) fn predict(&self, rows: Range<usize>) -> Result<Prediction, WorkflowError> {
        let likelihood = require_saved_survival_likelihood_mode(self.model)?;
        let (columns, uncertainty_covariance) = match likelihood {
            SurvivalLikelihoodMode::Latent | SurvivalLikelihoodMode::LatentBinary => (
                self.window_columns(rows, likelihood)?,
                self.level.map(|_| self.covariance_mode),
            ),
            SurvivalLikelihoodMode::Transformation
            | SurvivalLikelihoodMode::Weibull
            | SurvivalLikelihoodMode::LocationScale
            | SurvivalLikelihoodMode::MarginalSlope => {
                let surfaces = self.surfaces(rows, None)?;
                (surfaces.columns(), surfaces.covariance_source())
            }
        };
        Ok(Prediction {
            columns,
            // The point is the conditional posterior's whatever covariance the band is asked for.
            point_covariance: Some(InferenceCovarianceMode::Conditional),
            uncertainty_covariance,
            point_note: point_covariance_note(saved_fit_result(self.model)?),
            ..Prediction::default()
        })
    }

    /// The probability of each row's own window: its survival under a latent survival model, the
    /// response mean `P(event)` under a latent binary one.
    fn window_columns(
        &self,
        rows: Range<usize>,
        likelihood: SurvivalLikelihoodMode,
    ) -> Result<Vec<(String, Vec<f64>)>, WorkflowError> {
        let window = self.with_request(rows, None, |request| {
            Ok(predict_latent_window_posterior(request, self.covariance_mode, self.level)?)
        })?;
        let (plugin, survival) = (window.survival_plugin.to_vec(), window.survival.to_vec());
        let [std_error, lower, upper] = match window.band {
            Some(band) => [band.standard_error, band.lower, band.upper].map(|end| Some(end.to_vec())),
            None => [None, None, None],
        };
        // The window's law spans the covariate index and the baseline, so no single index has a
        // standard error to publish.
        if likelihood == SurvivalLikelihoodMode::Latent {
            return Ok(probability_columns(
                &window.linear_predictor,
                Some(plugin),
                survival,
                [None, std_error, lower, upper],
            ));
        }
        Ok([
            ("linear_predictor", Some(window.linear_predictor.to_vec())),
            ("mean_plugin", Some(complement(&plugin))),
            ("mean", Some(complement(&survival))),
            ("std_error", std_error),
            ("mean_lower", upper.as_deref().map(complement)),
            ("mean_upper", lower.as_deref().map(complement)),
        ]
        .into_iter()
        .filter_map(|(name, values)| Some((name.to_string(), values?)))
        .collect())
    }
}
