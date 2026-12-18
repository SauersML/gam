//! Columns that tell of the outcome what the score does not (#2924). A marginal-slope fit takes
//! them beside the score, in a block with one ridge, and the risk given the covariate stays the
//! one that its first formula describes.
//!
//! An outcome has the probability `Φ(α(x) + b(x) z + βᵀr)`, where `r` is normal with the
//! covariance `Σ`. Without the columns it is `Φ((α(x) + b(x) z)/τ)` with `τ² = 1 + βᵀΣβ`, which the
//! same fit without the block can be. The mean of both over the law of `z` is `Φ(q(x))`.

use crate::common::{dataset, marginal_slope::settings, prediction_input, saved};
use gam::FitConfig;
use gam::data::EncodedDataset;
use gam::inference::model::FittedModel;
use gam::test_support::rng::{Distributions, TestRng};
use gam_inference::predict::{PredictOptions, predict_table};
use gam_math::probability::{normal_cdf, normal_pdf, standard_normal_quantile};
use ndarray::Array1;

const ROWS: usize = 4_000;
const BETA: [f64; 2] = [0.45, -0.35];

/// `τ²` for these coefficients, with the variances 1 and 0.6 and the covariance 0.3.
fn spread([first, second]: [f64; 2]) -> f64 {
    1.0 + first * first + 0.6 * first * second + 0.6 * second * second
}

/// One of 16 values from -1 to 1.
fn covariate(level: usize) -> f64 {
    (level as f64 - 7.5) / 8.0
}

/// A normal score.
fn normal(u: f64) -> f64 {
    u
}

/// A score with the mean 0, the variance 1 and the skewness 2.3.
fn skewed(u: f64) -> f64 {
    let growth = 0.36_f64.exp();
    ((0.6 * u).exp() - growth.sqrt()) / (growth * (growth - 1.0)).sqrt()
}

struct Drawn {
    data: EncodedDataset,
    /// The probability of each outcome given the score alone.
    by_score: Array1<f64>,
    /// The probability of each outcome given the score and the columns.
    by_all: Array1<f64>,
}

/// Rows whose score is `score` of a normal number, and whose columns have the coefficients `beta`.
/// A fit asks for centered columns, so every other row has those of the row before it with the
/// other sign.
fn draw(rows: usize, score: fn(f64) -> f64, beta: [f64; 2], seed: u64) -> Drawn {
    let tau = spread(beta).sqrt();
    let slope = |x: f64| 0.5 + 0.25 * x;
    // Even steps are as good as exact under a normal weight.
    let law: Vec<[f64; 2]> =
        (-160..=160).map(|k| 0.05 * k as f64).map(|u| [score(u), 0.05 * normal_pdf(u)]).collect();
    let intercepts: Vec<f64> = (0..16)
        .map(|level| {
            let x = covariate(level);
            let risk = normal_cdf(-0.6 + 0.5 * x);
            let [mut low, mut high] = [-30.0, 30.0];
            for _ in 0..60 {
                let middle = 0.5 * (low + high);
                let mean: f64 =
                    law.iter().map(|[z, w]| w * normal_cdf((middle + slope(x) * z) / tau)).sum();
                if mean < risk {
                    low = middle;
                } else {
                    high = middle;
                }
            }
            low
        })
        .collect();
    let mut rng = TestRng::new(seed);
    let (mut first, mut second) = (0.0, 0.0);
    let mut columns = [const { Vec::new() }; 5];
    let (mut by_score, mut by_all) = (Vec::new(), Vec::new());
    for row in 0..rows {
        let x = covariate(row % 16);
        let z = score(rng.normal());
        (first, second) = (-first, -second);
        if row % 2 == 0 {
            first = rng.normal();
            second = 0.3 * first + 0.51_f64.sqrt() * rng.normal();
        }
        let index = intercepts[row % 16] + slope(x) * z;
        by_score.push(normal_cdf(index / tau));
        by_all.push(normal_cdf(index + beta[0] * first + beta[1] * second));
        let event = f64::from(rng.unit() < by_all[row]);
        for (column, value) in columns.iter_mut().zip([event, x, z, first, second]) {
            column.push(value);
        }
    }
    let [y, x, z, r1, r2] = &columns;
    let data = dataset(&[("y", y), ("x", x), ("z", z), ("r1", r1), ("r2", r2)]);
    Drawn { data, by_score: by_score.into(), by_all: by_all.into() }
}

fn fit(data: &EncodedDataset, columns: bool, law: Option<&str>) -> FittedModel {
    let names = if columns { &["r1", "r2"][..] } else { &[] };
    let config = FitConfig {
        residual_columns: names.iter().map(|name| name.to_string()).collect(),
        latent_measure: law.map(str::to_string),
        ..settings("x")
    };
    saved("y ~ s(x)", data, &config)
}

fn probabilities(model: &FittedModel, data: &EncodedDataset) -> Array1<f64> {
    let prediction = predict_table(model, data, &PredictOptions::default()).expect("a prediction");
    prediction.column("mean").expect("the probability of the outcome").iter().copied().collect()
}

fn mean_square(one: &Array1<f64>, other: &Array1<f64>) -> f64 {
    (one - other).mapv(|gap| gap * gap).mean().expect("rows")
}

/// The fit finds the coefficients of the columns. The probabilities with and without them are off
/// by less than a twentieth of what the columns tell, in mean squares, where the score is normal
/// and where its own skewed law is asked for.
///
/// Its index is linear in the columns, for people far outside the sample too.
///
/// And the risk stays the first formula's: the mean of the probabilities over the scores and the
/// columns is `Φ` of that formula at each value of the covariate.
#[test]
fn columns_beside_the_score_tell_more_and_leave_the_risk_2924() {
    let laws: [(fn(f64) -> f64, Option<&str>); 2] =
        [(normal, None), (skewed, Some("global-empirical"))];
    for (score, law) in laws {
        let train = draw(ROWS, score, BETA, 2924);
        let rows = draw(20_000, score, BETA, 2925);
        let told = mean_square(&rows.by_score, &rows.by_all);
        let [alone, beside] = [false, true].map(|columns| fit(&train.data, columns, law));
        for (model, truth) in [(&alone, &rows.by_score), (&beside, &rows.by_all)] {
            let lost = mean_square(&probabilities(model, &rows.data), truth);
            assert!(lost < 0.05 * told, "{law:?}: {lost:.2e} is lost, {told:.2e} was to be told");
        }
        let predictor = beside.bernoulli_marginal_slope_predictor().expect("a saved model");
        let beta = predictor.beta_residual.as_ref().expect("the columns' coefficients");
        for (found, wanted) in beta.iter().zip(BETA) {
            // Four standard errors.
            assert!((found - wanted).abs() < 0.12, "{law:?}: the coefficients are {beta}");
        }

        let everybody_at = |name: &str, value: f64| {
            let mut rows = train.data.clone();
            let column = rows.column_map()[name];
            rows.values.column_mut(column).fill(value);
            rows
        };
        // The largest columns of the sample are near 4.
        for (name, beta) in ["r1", "r2"].into_iter().zip(beta) {
            let [none, far] = [0.0, 8.0].map(|value| {
                let input = prediction_input(&beside, &everybody_at(name, value));
                predictor.final_eta_from_theta(&input, &predictor.theta()).expect("an index")
            });
            for moved in far - none {
                assert!((moved - 8.0 * beta).abs() < 1e-9, "{law:?}: {name} moves by {moved}");
            }
        }

        for level in [0, 8] {
            let rows = everybody_at("x", covariate(level));
            let design = prediction_input(&beside, &rows).design;
            let index = design.dot(&predictor.beta_marginal)[0] + predictor.baseline_marginal;
            let mean = probabilities(&beside, &rows).mean().expect("rows");
            // Without the columns' share of the variance it is off by more than 0.01.
            assert!(
                (mean - normal_cdf(index)).abs() < 2e-3,
                "{law:?}, level {level}: a mean of {mean} for the risk {}",
                normal_cdf(index)
            );
        }
    }
}

/// Columns that tell nothing are shrunk. They cost less than two free coefficients would.
#[test]
fn columns_that_tell_nothing_are_shrunk_2924() {
    let train = draw(ROWS, normal, [0.0; 2], 2926);
    let rows = draw(20_000, normal, [0.0; 2], 2927);
    let [alone, beside] = [false, true].map(|columns| fit(&train.data, columns, None));
    let block = &beside.fit_result.as_ref().expect("a saved fit").blocks[2];
    assert_eq!(block.beta.len(), 2);
    assert!(block.beta.iter().all(|value| value.abs() < 0.05), "coefficients of {}", block.beta);
    assert!(block.edf < 1.5, "{} degrees of freedom for nothing", block.edf);

    // A free coefficient costs `E φ(η)² / (n E w)`, where `w = φ(η)² / (p (1 - p))` is what a row
    // tells of it.
    let (mut squares, mut information) = (0.0, 0.0);
    for &p in &rows.by_all {
        let square = normal_pdf(standard_normal_quantile(p).expect("an index")).powi(2);
        squares += square;
        information += square / (p * (1.0 - p));
    }
    let cost = mean_square(&probabilities(&beside, &rows.data), &rows.by_all)
        - mean_square(&probabilities(&alone, &rows.data), &rows.by_all);
    let free = 2.0 * squares / (ROWS as f64 * information);
    assert!(cost < free, "the columns cost {cost:.2e}, two free coefficients {free:.2e}");
}
