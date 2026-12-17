//! What `gam diagnose` computes from a saved model: the leave-one-out shortcut and the criteria
//! that compare models.

use crate::common::{config, dataset, saved};
use gam::FitConfig;
use gam::data::EncodedDataset;
use gam::inference::model::{FittedModel, PredictModelClass};
use gam::matrix::DesignMatrix;
use gam::model_comparison::model_comparison_from_unified;
use gam::predict::{
    SavedAloObservations, SavedModelAloDiagnostics, compute_saved_model_alo, saved_alo_input,
};
use gam::smooth::build_term_collection_design;
use gam::test_support::rng::{Distributions, TestRng};
use gam::types::LikelihoodScaleMetadata as Scale;
use gam_math::special::logistic;
use ndarray::{Array1, Array2, s};
use statrs::function::gamma::ln_gamma;
use std::f64::consts::TAU;

fn design(model: &FittedModel, data: &EncodedDataset) -> DesignMatrix {
    let terms = model.resolved_termspec.as_ref().expect("saved terms");
    build_term_collection_design(data.values.view(), terms).expect("the design").design
}

/// What each linear predictor of `model` adds to the index of a row, one column per predictor. The
/// index is the first one, or the value of a transformation at the row's response. The responses
/// place the knots of a transformation, so its linear predictors mean something else in every fit,
/// and only their sum can be compared.
fn shares(model: &FittedModel, data: &EncodedDataset) -> Array2<f64> {
    match &model.transformation_chart {
        Some(chart) => {
            let response = data.values.column(data.column_map()["y"]);
            chart.bases_at(response).expect("the basis at the responses").0
        }
        None => Array2::ones((data.values.nrows(), 1)),
    }
}

/// The index of `model` at every row of `data`.
fn index(model: &FittedModel, data: &EncodedDataset) -> Array1<f64> {
    let design = design(model, data);
    let beta = &model.fit_result.as_ref().expect("a saved fit").beta;
    // Only a marginal-slope model has a baseline.
    let baseline = model.marginal_baseline.unwrap_or(0.0);
    let mut index = Array1::from_elem(data.values.nrows(), baseline);
    for (k, share) in shares(model, data).columns().into_iter().enumerate() {
        let block = s![k * design.ncols()..(k + 1) * design.ncols()];
        index += &(&design.dot(&beta.slice(block).to_owned()) * &share);
    }
    index
}

/// The shortcut for the rows of `data`, read as `gam diagnose` reads them.
fn shortcut(model: &FittedModel, data: &EncodedDataset) -> SavedModelAloDiagnostics {
    let input = saved_alo_input(model, data).expect("the designs");
    let rows = SavedAloObservations::read(model, data).expect("the responses");
    compute_saved_model_alo(model, &input, &rows).expect("the shortcut")
}

/// Leaves out each of the `folds` rows with the greatest leverage in turn and fits again. The
/// program once refused every model with several linear predictors (#2301).
///
/// The shortcut must explain how the index of that row moves, but for `share` of the mean square.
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

    let (fitted, leverage) = (index(&model, &data), &found.diagnostics.leverage);
    let shares = shares(&model, &data);
    let mut rows: Vec<usize> = (0..leverage.len()).collect();
    rows.sort_by(|&a, &b| leverage[b].total_cmp(&leverage[a]));
    let (mut moved, mut missed, mut seen) = (0.0, 0.0, Vec::new());
    for &row in &rows[..folds] {
        let refit = index(&saved(formula, &without(Some(row)), config), &data)[row];
        let predictors = found.diagnostics.eta_tilde[row].slice(s![..shares.ncols()]);
        let guess = shares.row(row).dot(&predictors);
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
    let settings =
        FitConfig { family: Some("transformation-normal".to_string()), ..FitConfig::default() };
    let class = PredictModelClass::TransformationNormal;
    assert_shortcut(class, "y ~ x", &[("y", y), ("x", x)], &settings, 4, 0.5);
}

struct Family {
    name: &'static str,
    mean: fn(f64) -> f64,
    draw: fn(&mut TestRng, f64) -> f64,
    /// The logarithm of the density at a response, for a mean and a scale.
    log_density: fn(f64, f64, f64) -> f64,
    /// The scale of the draws. `None` if the family has none.
    scale: Option<f64>,
}

const FAMILIES: [Family; 5] = [
    Family {
        name: "gaussian",
        mean: |eta| eta,
        draw: |rng, mean| mean + 0.2 * rng.normal(),
        log_density: |y, mean, scale| -0.5 * ((TAU * scale).ln() + (y - mean).powi(2) / scale),
        scale: Some(0.04),
    },
    Family {
        name: "poisson",
        mean: f64::exp,
        draw: |rng, mean| rng.poisson(mean) as f64,
        log_density: |y, mean, _| y * mean.ln() - mean - ln_gamma(y + 1.0),
        scale: None,
    },
    Family {
        name: "negative-binomial",
        mean: f64::exp,
        draw: |rng, mean| {
            let rate = rng.gamma(2.0, mean / 2.0);
            rng.poisson(rate) as f64
        },
        log_density: |y, mean, scale| {
            let ways = ln_gamma(y + scale) - ln_gamma(scale) - ln_gamma(y + 1.0);
            ways + scale * (scale / (scale + mean)).ln() + y * (mean / (scale + mean)).ln()
        },
        scale: Some(2.0),
    },
    Family {
        name: "gamma",
        mean: f64::exp,
        draw: |rng, mean| rng.gamma(5.0, mean / 5.0),
        log_density: |y, mean, scale| {
            let rate = scale / mean;
            scale * rate.ln() + (scale - 1.0) * y.ln() - rate * y - ln_gamma(scale)
        },
        scale: Some(5.0),
    },
    Family {
        name: "beta",
        mean: logistic,
        draw: |rng, mean| rng.beta(22.0 * mean, 22.0 * (1.0 - mean)),
        log_density: |y, mean, scale| {
            let (a, b) = (scale * mean, scale * (1.0 - mean));
            let total = ln_gamma(scale) - ln_gamma(a) - ln_gamma(b);
            total + (a - 1.0) * y.ln() + (b - 1.0) * (1.0 - y).ln()
        },
        scale: Some(22.0),
    },
];

/// The logarithms once had no `-ln y!` for a count and a variance of 1 for a Gaussian response
/// (#1581, #1582, #1583), and those of a share had a precision of 1.
#[test]
fn the_criteria_are_log_densities_at_the_fitted_scale() {
    gam::init_parallelism();
    for Family { name, mean, draw, log_density, scale } in FAMILIES {
        let mut rng = TestRng::new(1581);
        let x: Vec<f64> = (0..400).map(|_| rng.unit()).collect();
        let y: Vec<f64> =
            x.iter().map(|x| draw(&mut rng, mean(0.6 + (TAU * x).sin()))).collect();
        let data = dataset(&[("y", &y), ("x", &x)]);
        let model = saved("y ~ s(x)", &data, &config(name));
        let fit = model.unified().expect("a fit with one predictor");
        let fitted = match fit.likelihood_scale {
            Scale::EstimatedNegBinTheta { theta } => theta,
            Scale::EstimatedGammaShape { shape } => shape,
            Scale::EstimatedBetaPhi { phi } => phi,
            _ => fit.dispersion_phi().expect("a dispersion"),
        };
        if let Some(scale) = scale {
            assert!((fitted / scale).ln().abs() < 0.4, "{name}: the scale {fitted} is not {scale}");
        }

        let fitted_eta = index(&model, &data);
        let left_out: Array1<f64> =
            shortcut(&model, &data).diagnostics.eta_tilde.iter().map(|eta| eta[0]).collect();
        let ones = Array1::ones(y.len());
        let response = Array1::from(y);
        let found = model_comparison_from_unified(
            fit,
            response.view(),
            fitted_eta.view(),
            ones.view(),
            Some(left_out.view()),
        )
        .expect("the criteria");
        let sum = |eta: &Array1<f64>| -> f64 {
            response.iter().zip(eta).map(|(y, eta)| log_density(*y, mean(*eta), fitted)).sum()
        };
        let (here, elsewhere) = (sum(&fitted_eta), sum(&left_out));
        let near = |a: f64, b: f64| (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.0);
        assert!(near(found.log_lik, here), "{name}: {} is not {here}", found.log_lik);
        let free = found.edf.conditional + f64::from(scale.is_some());
        let criterion = -2.0 * here + 2.0 * free;
        assert!(near(found.aic_conditional, criterion), "{name}: {found:?}, not {criterion}");
        let elpd = found.loo.expect("the rows left out").elpd;
        assert!(near(elpd, elsewhere), "{name}: {elpd} is not {elsewhere}");
        assert!(elpd < here, "{name}: a row left out is predicted better: {elpd} and {here}");
    }
}
