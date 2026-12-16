//! The distribution of a fresh response at a table's rows: what `gam generate` and gamfit's
//! `Model.sample_replicates` draw from. It is the fitted law at the plug-in coefficients.

use crate::FittedModelPredictExt;
use crate::table::{
    PredictOptions, Prediction, RowInputs, chunk_rows, in_row_chunks, predict_table,
};
use gam_data::EncodedDataset;
use gam_models::fit_orchestration::resolve_weight_column;
use gam_models::inference::generative::{
    GenerativeSpec, NoiseModel, family_noise_parameter, generativespec_from_predict,
};
use gam_models::inference::model::{FittedEstimator, FittedModel, PredictModelClass};
use gam_models::inference::predict_input::build_transformation_normal_quantile_grid;
use gam_models::inference::predict_io::PredictResult;
use gam_models::survival::construction::SurvivalLikelihoodMode;
use gam_models::survival::predict::{
    InferenceCovarianceMode, SurvivalPredictEstimand, SurvivalPredictRequest,
    predict_competing_risks_survival, predict_latent_window_survival, predict_survival,
    require_saved_survival_likelihood_mode, resolve_saved_survival_time_columns, saved_fit_result,
};
use ndarray::{Array1, Array2, ArrayView2, Axis, s};
use std::collections::HashMap;

/// The law of a fresh response at every row of `table`, encoded against the model's schema.
///
/// A survival response is the event code of the row's own window: 0 for no event by its exit time,
/// `k` for cause `k`, given that it was event-free at its entry time.
pub fn generative_spec_for_saved_model(
    model: &FittedModel,
    table: &EncodedDataset,
) -> Result<GenerativeSpec, String> {
    let class = model.predict_model_class();
    // An expectile target names asymmetric least-squares surfaces, not a law of the response.
    if !matches!(model.estimator(), FittedEstimator::Likelihood) {
        return Err(format!(
            "{} family {:?} defines no observation-replicate sampler",
            class.name(),
            model.family
        ));
    }
    let col_map = &table.column_map();
    let missing = |channel: &str| format!("the saved {} model has no {channel}", class.name());
    match class {
        PredictModelClass::Survival => window_law(model, table, col_map),
        PredictModelClass::TransformationNormal => {
            let (offset, _) = PredictOptions::default().offsets(model, table, col_map)?;
            let grid = build_transformation_normal_quantile_grid(
                model,
                table.values.view(),
                col_map,
                model.training_headers.as_ref(),
                &offset,
            )?;
            Ok(GenerativeSpec {
                mean: grid.conditional_mean,
                noise: NoiseModel::TransformationNormalQuantile { table: grid.table },
            })
        }
        PredictModelClass::GaussianLocationScale => {
            let (mean, sigma) = plugin_law(model, table, col_map)?;
            let sigma = sigma.ok_or_else(|| missing("noise scale"))?;
            Ok(GenerativeSpec {
                mean,
                noise: NoiseModel::Gaussian { sigma },
            })
        }
        PredictModelClass::DispersionLocationScale => {
            let (mean, dispersion) = plugin_law(model, table, col_map)?;
            let dispersion = dispersion.ok_or_else(|| missing("dispersion"))?;
            let noise =
                NoiseModel::from_likelihood_with_per_row_dispersion(&model.likelihood(), dispersion)
                    .map_err(|error| error.to_string())?;
            Ok(GenerativeSpec { mean, noise })
        }
        PredictModelClass::Standard
        | PredictModelClass::BinomialLocationScale
        | PredictModelClass::BernoulliMarginalSlope => {
            pooled_scale_law(model, table, col_map, class)
        }
    }
}

/// The law of a class whose rows share one scale, which a prior weight divides.
fn pooled_scale_law(
    model: &FittedModel,
    table: &EncodedDataset,
    col_map: &HashMap<String, usize>,
    class: PredictModelClass,
) -> Result<GenerativeSpec, String> {
    let weights = model
        .weight_column
        .as_deref()
        .map(|column| resolve_weight_column(table, col_map, Some(column)))
        .transpose()?;
    let scan = model.saved_spline_scan().map_err(String::from)?;
    let cascade = model.saved_residual_cascade().map_err(String::from)?;
    let smoother_variance =
        scan.map(|(_, fit)| fit.sigma2).or(cascade.map(|(_, fit)| fit.sigma2));
    let likelihood = model.likelihood();
    let (mean, scale, trial_weights) = match smoother_variance {
        Some(variance) => {
            let prediction = predict_table(model, table, &PredictOptions::default())?;
            let mean = prediction.column("mean_plugin");
            let mean = mean.ok_or("an exact smoother publishes no plug-in mean")?.to_vec();
            (Array1::from_vec(mean), Some(variance.sqrt()), false)
        }
        None => {
            let fit = saved_fit_result(model)?;
            let scale = match class {
                PredictModelClass::Standard => family_noise_parameter(
                    fit.likelihood_scale,
                    fit.standard_deviation,
                    &likelihood,
                )
                .map_err(|error| error.to_string())?,
                _ => None,
            };
            let (mean, _) = plugin_law(model, table, col_map)?;
            (mean, scale, fit.artifacts.binomial_trial_counts)
        }
    };
    let prediction = PredictResult {
        eta: mean.clone(),
        mean,
    };
    generativespec_from_predict(prediction, likelihood, scale, weights.as_ref(), trial_weights)
        .map_err(|error| error.to_string())
}

/// Each row's plug-in mean, and its fitted noise scale or dispersion where the class has one.
fn plugin_law(
    model: &FittedModel,
    table: &EncodedDataset,
    col_map: &HashMap<String, usize>,
) -> Result<(Array1<f64>, Option<Array1<f64>>), String> {
    let class = model.predict_model_class();
    let predictor = model.predictor()?;
    let inputs = RowInputs::new(model, table, col_map, &PredictOptions::default())?;
    let chunk = chunk_rows(saved_fit_result(model)?.beta.len());
    let law = in_row_chunks(table.values.nrows(), chunk, |rows| {
        let input = inputs.of(rows)?;
        let mean = predictor
            .predict_plugin_response(&input)
            .map_err(|error| error.to_string())?
            .mean;
        let scale = if class == PredictModelClass::DispersionLocationScale {
            predictor.predict_dispersion_scale(&input)
        } else {
            predictor.predict_noise_scale(&input)
        }
        .map_err(|error| error.to_string())?;
        Ok(columns([Some(mean), scale].into_iter().flatten()))
    })?;
    let mut columns = law.columns.into_iter().map(|(_, values)| Array1::from_vec(values));
    let mean = columns.next().ok_or("the plug-in law of a table has no mean")?;
    Ok((mean, columns.next()))
}

/// Unnamed columns of a row chunk.
fn columns(values: impl Iterator<Item = Array1<f64>>) -> Prediction {
    Prediction {
        columns: values.map(|column| (String::new(), column.to_vec())).collect(),
        ..Prediction::default()
    }
}

fn window_law(
    model: &FittedModel,
    table: &EncodedDataset,
    col_map: &HashMap<String, usize>,
) -> Result<GenerativeSpec, String> {
    let (offset, noise_offset) = PredictOptions::default().offsets(model, table, col_map)?;
    let rows = table.values.nrows();
    let law = in_row_chunks(rows, chunk_rows(saved_fit_result(model)?.beta.len()), |rows| {
        let window = Windows {
            model,
            col_map,
            data: table.values.slice(s![rows.clone(), ..]),
            offset: offset.slice(s![rows.clone()]).to_owned(),
            noise_offset: noise_offset.slice(s![rows]).to_owned(),
        };
        Ok(columns(window.code_probabilities()?.into_iter()))
    })?;
    let codes = law.columns.len();
    let probabilities = Array2::from_shape_fn((rows, codes), |(row, code)| law.columns[code].1[row]);
    if codes == 2 {
        return Ok(GenerativeSpec {
            mean: probabilities.column(1).to_owned(),
            noise: NoiseModel::Bernoulli,
        });
    }
    let labels = Array1::from_iter((0..codes).map(|code| code as f64));
    Ok(GenerativeSpec {
        mean: probabilities.dot(&labels),
        noise: NoiseModel::Categorical {
            probabilities,
            labels,
        },
    })
}

/// Rows of a survival model, each with its own follow-up window.
struct Windows<'a> {
    model: &'a FittedModel,
    col_map: &'a HashMap<String, usize>,
    data: ArrayView2<'a, f64>,
    offset: Array1<f64>,
    noise_offset: Array1<f64>,
}

impl Windows<'_> {
    fn request(&self) -> SurvivalPredictRequest<'_> {
        SurvivalPredictRequest {
            model: self.model,
            data: self.data,
            col_map: self.col_map,
            training_headers: self.model.training_headers.as_ref(),
            primary_offset: &self.offset,
            noise_offset: &self.noise_offset,
            time_grid: None,
            with_uncertainty: false,
            estimand: SurvivalPredictEstimand::Plugin,
        }
    }

    /// The survival of every row to its exit time, then the incidence of each cause by then where
    /// the model has several.
    fn occupancy(&self) -> Result<Vec<Array1<f64>>, String> {
        let conditional = InferenceCovarianceMode::Conditional;
        let of_exit = |surface: &Array2<f64>| surface.column(0).to_owned();
        if self.model.survival_cause_count.is_some_and(|causes| causes > 1) {
            let law = predict_competing_risks_survival(self.request(), conditional)?;
            return Ok(std::iter::once(&law.overall_survival).chain(&law.cif).map(of_exit).collect());
        }
        Ok(vec![of_exit(&predict_survival(self.request(), conditional)?.survival)])
    }

    /// The probability of each event code, one column per code.
    fn code_probabilities(&self) -> Result<Vec<Array1<f64>>, String> {
        let likelihood = require_saved_survival_likelihood_mode(self.model)?;
        if matches!(
            likelihood,
            SurvivalLikelihoodMode::Latent | SurvivalLikelihoodMode::LatentBinary
        ) {
            let survival = predict_latent_window_survival(self.request())?.window_survival;
            let event = survival.mapv(|survival| 1.0 - survival);
            return Ok(vec![survival, event]);
        }
        let at_exit = self.occupancy()?;
        // Every row is event-free at the time origin, so only a later entry conditions its window.
        let times = resolve_saved_survival_time_columns(self.model, self.col_map)?;
        let entry = |row: usize| times.row_entry_time(self.data, row);
        let late: Vec<usize> = (0..self.data.nrows()).filter(|&row| entry(row) > 0.0).collect();
        let mut at_entry: Vec<Array1<f64>> =
            at_exit.iter().map(|column| Array1::zeros(column.len())).collect();
        at_entry[0].fill(1.0);
        if !late.is_empty() {
            let mut data = self.data.select(Axis(0), &late);
            for (mut values, &row) in data.outer_iter_mut().zip(&late) {
                values[times.exit_col] = entry(row);
            }
            if let Some(column) = times.entry_col {
                data.column_mut(column).fill(0.0);
            }
            let earlier = Windows {
                model: self.model,
                col_map: self.col_map,
                data: data.view(),
                offset: self.offset.select(Axis(0), &late),
                noise_offset: self.noise_offset.select(Axis(0), &late),
            };
            for (column, values) in at_entry.iter_mut().zip(earlier.occupancy()?) {
                for (&row, value) in late.iter().zip(values) {
                    column[row] = value;
                }
            }
        }
        let mut codes = vec![Array1::zeros(self.data.nrows()); at_exit.len().max(2)];
        for row in 0..self.data.nrows() {
            let of_row = |columns: &[Array1<f64>]| -> Vec<f64> {
                columns.iter().map(|column| column[row]).collect()
            };
            let window = window_code_probabilities(&of_row(&at_entry), &of_row(&at_exit))
                .map_err(|error| format!("the follow-up window of row {row}: {error}"))?;
            for (column, probability) in codes.iter_mut().zip(window) {
                column[row] = probability;
            }
        }
        Ok(codes)
    }
}

/// The probability of each event code over a window, from the occupancies `[S]` or `[S, F₁, …, F_K]`
/// at its two ends. The event probability `1 − S(exit)/S(entry)` is shared among several causes in
/// proportion to the incidence each gained.
fn window_code_probabilities(entry: &[f64], exit: &[f64]) -> Result<Vec<f64>, String> {
    let survived = exit[0] / entry[0];
    let rounding = 128.0 * f64::EPSILON;
    if !(entry[0] > 0.0 && survived >= 0.0 && survived <= 1.0 + rounding) {
        return Err(format!(
            "survival is {} at its entry and {} at its exit",
            entry[0], exit[0]
        ));
    }
    let survived = survived.min(1.0);
    let event = 1.0 - survived;
    if exit.len() == 1 {
        return Ok(vec![survived, event]);
    }
    let gained: Vec<f64> =
        exit[1..].iter().zip(&entry[1..]).map(|(exit, entry)| (exit - entry).max(0.0)).collect();
    let total: f64 = gained.iter().sum();
    if event > 0.0 && !(total > 0.0 && total.is_finite()) {
        return Err(format!("an event has probability {event} and no cause gained incidence"));
    }
    let share = |gain: &f64| if event > 0.0 { event * (gain / total) } else { 0.0 };
    Ok(std::iter::once(survived).chain(gained.iter().map(share)).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use gam_data::{ColumnKindTag, DataSchema, SchemaColumn};
    use gam_models::inference::model::{FittedFamily, FittedModelPayload, ModelKind};
    use gam_models::inference::model_payload_builders::assemble_spline_scan_payload;
    use ndarray::array;

    fn table(names: &[&str], values: Array2<f64>) -> EncodedDataset {
        let column = |name: &&str| SchemaColumn {
            name: name.to_string(),
            kind: ColumnKindTag::Continuous,
            levels: vec![],
        };
        EncodedDataset {
            headers: names.iter().map(|name| name.to_string()).collect(),
            values,
            schema: DataSchema {
                columns: names.iter().map(column).collect(),
            },
            column_kinds: vec![ColumnKindTag::Continuous; names.len()],
        }
    }

    #[test]
    fn a_window_conditions_on_survival_to_its_entry() {
        assert_eq!(window_code_probabilities(&[0.8], &[0.2]).unwrap(), vec![0.25, 0.75]);
        // Deep in the tail `1 - S` has no digits left, and the window still does.
        let tail = window_code_probabilities(&[1e-20], &[2.5e-21]).unwrap();
        assert!((tail[1] - 0.75).abs() < 1e-15);
        let causes = window_code_probabilities(&[0.8, 0.1, 0.1], &[0.4, 0.4, 0.2]).unwrap();
        for (actual, expected) in causes.iter().zip([0.5, 0.375, 0.125]) {
            assert!((actual - expected).abs() < 1e-15);
        }
        assert!(window_code_probabilities(&[0.4], &[0.5]).is_err());
        assert!(window_code_probabilities(&[0.0], &[0.0]).is_err());
    }

    #[test]
    fn expectile_surface_refuses_to_invent_a_gaussian_observation_law() {
        let mut payload = FittedModelPayload::new(
            "y ~ 1".to_string(),
            ModelKind::Standard,
            FittedFamily::Standard {
                likelihood: gam_problem::types::LikelihoodSpec::gaussian_identity(),
                link: Some(gam_problem::types::StandardLink::Identity),
                latent_cloglog_state: None,
                mixture_state: None,
                sas_state: None,
            },
            "expectile(0.9)".to_string(),
        );
        payload.estimator = FittedEstimator::Expectile { tau: 0.9 };
        let model = FittedModel::from_payload(payload);
        let error = generative_spec_for_saved_model(&model, &table(&[], Array2::zeros((1, 0))))
            .expect_err("an expectile estimator alone does not define an observation sampler");
        assert!(error.contains("expectile(0.9)") && error.contains("no observation-replicate"));
    }

    fn weighted_scan_model() -> (FittedModel, gam_solve::spline_scan::SplineScanFit) {
        let x: Vec<f64> = (0..80).map(|i| -2.0 + 4.0 * i as f64 / 79.0).collect();
        let weights: Vec<f64> = x
            .iter()
            .map(|&value| if value < 0.0 { 1.0 } else { 9.0 })
            .collect();
        let y: Vec<f64> = x
            .iter()
            .enumerate()
            .map(|(i, &value)| {
                0.4 + (1.3 * value).sin() + (i as f64 * 0.71).sin() / weights[i].sqrt()
            })
            .collect();
        // Diagnostic only: these two weighted-scan tests can ONLY go red via a
        // panic (one round-trips a payload against itself, the other compares
        // against exactly the quantities production computes), so the refusal
        // text is the entire signal and `expect` was discarding it.
        let fit = gam_solve::spline_scan::fit_spline_scan(&x, &y, &weights, 2)
            .unwrap_or_else(|error| panic!("weighted scan fit refused: {error:?}"));
        let mut payload = assemble_spline_scan_payload(
            "y ~ s(x)".to_string(),
            "x".to_string(),
            &fit,
            DataSchema {
                columns: vec![
                    SchemaColumn {
                        name: "y".to_string(),
                        kind: ColumnKindTag::Continuous,
                        levels: vec![],
                    },
                    SchemaColumn {
                        name: "x".to_string(),
                        kind: ColumnKindTag::Continuous,
                        levels: vec![],
                    },
                    SchemaColumn {
                        name: "w".to_string(),
                        kind: ColumnKindTag::Continuous,
                        levels: vec![],
                    },
                ],
            },
            vec!["y".to_string(), "x".to_string(), "w".to_string()],
            vec![(0.0, 0.0), (-2.0, 2.0), (1.0, 9.0)],
        );
        payload.weight_column = Some("w".to_string());
        (FittedModel::from_payload(payload), fit)
    }

    #[test]
    fn weighted_scan_spec_is_saved_bridge_mean_and_exact_sigma_over_sqrt_weight() {
        let (model, fit) = weighted_scan_model();
        let rows = table(&["y", "x", "w"], array![[0.0, 0.15, 1.0], [0.0, 0.15, 9.0]]);
        let spec = generative_spec_for_saved_model(&model, &rows).expect("scan spec");
        let expected_mean = fit.predict(0.15).expect("bridge prediction").0;
        assert_eq!(spec.mean[0].to_bits(), expected_mean.to_bits());
        assert_eq!(spec.mean[1].to_bits(), expected_mean.to_bits());
        let NoiseModel::Gaussian { sigma } = spec.noise else {
            panic!("weighted Gaussian scan must expose Gaussian observation noise");
        };
        assert_eq!(sigma[0].to_bits(), fit.sigma2.sqrt().to_bits());
        assert_eq!(sigma[1].to_bits(), (fit.sigma2.sqrt() / 3.0).to_bits());
        let unweighted = table(&["y", "x"], array![[0.0, 0.15]]);
        assert!(generative_spec_for_saved_model(&model, &unweighted).is_err());
    }
}
