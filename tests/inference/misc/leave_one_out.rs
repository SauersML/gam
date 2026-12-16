//! The leave-one-out shortcut of a saved model against fits without the row, for the model
//! classes with several linear predictors. `gam diagnose` once refused them all (#2301).

use crate::common::{config, dataset};
use gam::FitConfig;
use gam::data::EncodedDataset;
use gam::inference::model::{FittedModel, PredictModelClass};
use gam::inference::model_payload_builders::fit_formula_to_payload;
use gam::matrix::DesignMatrix;
use gam::predict::input::build_predict_input_for_model;
use gam::predict::{
    PredictInput, SavedAloObservations, SavedModelAloDiagnostics, SavedModelAloInput,
    compute_saved_model_alo,
};
use gam::smooth::build_term_collection_design;
use gam::test_support::rng::TestRng;
use ndarray::{Array1, s};

fn saved(formula: &str, data: &EncodedDataset, config: &FitConfig) -> FittedModel {
    let payload = fit_formula_to_payload(formula.to_string(), data, config);
    FittedModel::from_payload(payload.unwrap_or_else(|error| panic!("`{formula}`: {error:?}")))
}

fn design(model: &FittedModel, data: &EncodedDataset) -> DesignMatrix {
    let terms = model.resolved_termspec.as_ref().expect("saved terms");
    build_term_collection_design(data.values.view(), terms).expect("the design").design
}

/// The first linear predictor of `model` at every row of `data`.
fn leading(model: &FittedModel, data: &EncodedDataset) -> Array1<f64> {
    let design = design(model, data);
    let beta = &model.fit_result.as_ref().expect("a saved fit").beta;
    let eta = design.dot(&beta.slice(s![..design.ncols()]).to_owned());
    // Only a marginal-slope model has a baseline.
    eta + model.marginal_baseline.unwrap_or(0.0)
}

/// The shortcut for the rows of `data`, whose first column is the response.
fn shortcut(model: &FittedModel, data: &EncodedDataset) -> SavedModelAloDiagnostics {
    let n = data.values.nrows();
    let zeros = Array1::zeros(n);
    let input = match model.predict_model_class() {
        // The prediction input of this class holds the mean of the response.
        PredictModelClass::TransformationNormal => PredictInput {
            design: design(model, data),
            offset: zeros,
            design_noise: None,
            offset_noise: None,
            auxiliary_scalar: None,
            auxiliary_matrix: None,
        },
        _ => {
            let headers = model.training_headers.as_ref();
            let (rows, columns) = (data.values.view(), data.column_map());
            build_predict_input_for_model(model, rows, &columns, headers, &zeros, &zeros, false)
                .expect("the prediction input")
        }
    };
    let (response, prior_weights) = (data.values.column(0).to_owned(), Array1::ones(n));
    let rows = SavedAloObservations { response: &response, prior_weights: &prior_weights };
    compute_saved_model_alo(model, &SavedModelAloInput::affine(input), rows).expect("the shortcut")
}

/// Leaves out each of the `folds` rows with the greatest leverage in turn and fits again.
/// The shortcut must explain how the first linear predictor of that row moves, but for
/// `share` of the mean square.
#[track_caller]
fn assert_shortcut(
    class: PredictModelClass,
    formula: &str,
    columns: &[(&str, Vec<f64>)],
    config: &FitConfig,
    folds: usize,
    share: f64,
) {
    gam::init_parallelism();
    let without = |left_out: Option<usize>| {
        let rest = columns.iter().map(|(name, values)| {
            let kept = values.iter().enumerate().filter(|(row, _)| Some(*row) != left_out);
            (*name, kept.map(|(_, value)| *value).collect::<Vec<f64>>())
        });
        let rest: Vec<_> = rest.collect();
        dataset(&rest.iter().map(|(name, values)| (*name, values.as_slice())).collect::<Vec<_>>())
    };
    let data = without(None);
    let model = saved(formula, &data, config);
    let found = shortcut(&model, &data);
    assert_eq!((model.predict_model_class(), found.model_class), (class, class));

    let (fitted, leverage) = (leading(&model, &data), &found.diagnostics.leverage);
    let mut rows: Vec<usize> = (0..leverage.len()).collect();
    rows.sort_by(|&a, &b| leverage[b].total_cmp(&leverage[a]));
    let (mut moved, mut missed, mut seen) = (0.0, 0.0, Vec::new());
    for &row in &rows[..folds] {
        let refit = leading(&saved(formula, &without(Some(row)), config), &data)[row];
        let guess = found.diagnostics.eta_tilde[row][0];
        moved += (refit - fitted[row]).powi(2);
        missed += (refit - guess).powi(2);
        seen.push((row, fitted[row], guess, refit));
    }
    assert!(
        missed < share * moved,
        "{class:?}: the shortcut misses {:.3} of the change (row, fit, shortcut, refit): {seen:?}",
        missed / moved
    );
}

/// `n` uniform values on (-2, 2) with a straight line plus noise whose size grows with x.
fn line(n: usize, seed: u64) -> [Vec<f64>; 2] {
    let mut rng = TestRng::new(seed);
    let x: Vec<f64> = (0..n).map(|_| 4.0 * rng.unit() - 2.0).collect();
    let y = x.iter().map(|x| 1.0 + 2.0 * x + (0.2 + 0.3 * x).exp() * rng.normal()).collect();
    [x, y]
}

/// Nothing is penalised, so a refit differs from the shortcut only by further Newton steps.
#[test]
fn diagnose_alo_location_scale_matches_brute_force_loo_2301() {
    let [x, y] = line(120, 2301);
    let settings = FitConfig {
        noise_formula: Some("linear(x, double_penalty=false)".to_string()),
        ..config("gaussian")
    };
    let class = PredictModelClass::GaussianLocationScale;
    let formula = "y ~ linear(x, double_penalty=false)";
    assert_shortcut(class, formula, &[("y", y), ("x", x)], &settings, 10, 0.1);
}

#[test]
fn diagnose_alo_marginal_slope_matches_brute_force_loo_2301() {
    let mut rng = TestRng::new(2301);
    let mut columns = [("y", Vec::new()), ("x", Vec::new()), ("z", Vec::new())];
    for _ in 0..120 {
        let (x, z) = (4.0 * rng.unit() - 2.0, rng.normal());
        let chance = 1.0 / (1.0 + (-0.4 - 0.9 * x).exp());
        for (column, value) in
            columns.iter_mut().zip([f64::from(rng.unit() < chance), x, z])
        {
            column.1.push(value);
        }
    }
    let settings = crate::common::marginal_slope::settings("1");
    let class = PredictModelClass::BernoulliMarginalSlope;
    let formula = "y ~ linear(x, double_penalty=false)";
    assert_shortcut(class, formula, &columns, &settings, 10, 0.1);
}

/// The transformation is penalised, and a refit chooses the smoothing parameters again,
/// which the shortcut does not follow.
#[test]
fn diagnose_alo_transformation_normal_matches_brute_force_loo_2301() {
    let [x, y] = line(80, 2302);
    let settings = FitConfig { transformation_normal: true, ..FitConfig::default() };
    let class = PredictModelClass::TransformationNormal;
    assert_shortcut(class, "y ~ x", &[("y", y), ("x", x)], &settings, 4, 0.5);
}
