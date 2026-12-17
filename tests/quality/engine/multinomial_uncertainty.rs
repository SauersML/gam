//! Multinomial uncertainty (#1101): the covariance is the inverse observed
//! information, and class probabilities miss the truth by as much as they say.

use csv::StringRecord;
use gam::data::EncodedDataset;
use gam::families::multinomial::{
    MultinomialFitRequest, MultinomialSavedModel, fit_penalized_multinomial_formula,
    predict_multinomial_formula_with_intervals,
};
use gam::{FitConfig, encode_recordswith_inferred_schema, init_parallelism};
use ndarray::Array2;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Uniform};
use std::array::from_fn;

/// The last class is the reference.
const CLASSES: [&str; 3] = ["a", "b", "c"];

/// Intercept and slopes of the log odds of "a" and of "b" against "c".
const TRUTH: [[f64; 3]; 2] = [[0.5, 1.1, -0.7], [-0.4, -0.8, 0.9]];

fn probabilities(coefficients: &[[f64; 3]; 2], x: [f64; 2]) -> [f64; 3] {
    let odds = coefficients.map(|[c, first, second]| (c + first * x[0] + second * x[1]).exp());
    let total = odds[0] + odds[1] + 1.0;
    [odds[0] / total, odds[1] / total, 1.0 / total]
}

/// Covariates on [-2, 2] with the number of the class drawn at each.
fn draw(rng: &mut StdRng, n: usize) -> Vec<([f64; 2], usize)> {
    let covariate = Uniform::new(-2.0, 2.0).expect("a valid range");
    let unit = Uniform::new(0.0, 1.0).expect("a valid range");
    (0..n)
        .map(|_| {
            let x = [covariate.sample(rng), covariate.sample(rng)];
            let [a, b, _] = probabilities(&TRUTH, x);
            let u: f64 = unit.sample(rng);
            (x, usize::from(u >= a) + usize::from(u >= a + b))
        })
        .collect()
}

fn table(rows: &[([f64; 2], usize)]) -> EncodedDataset {
    let headers = ["x1", "x2", "y"].map(String::from).to_vec();
    let rows = rows
        .iter()
        .map(|&(x, class)| {
            StringRecord::from(vec![
                x[0].to_string(),
                x[1].to_string(),
                CLASSES[class].to_string(),
            ])
        })
        .collect();
    encode_recordswith_inferred_schema(headers, rows).expect("the table encodes")
}

fn fit(rows: &[([f64; 2], usize)], formula: &str) -> MultinomialSavedModel {
    init_parallelism();
    let model = fit_penalized_multinomial_formula(&MultinomialFitRequest {
        data: &table(rows),
        formula,
        config: &FitConfig::default(),
        init_lambda: 1.0,
        max_iter: usize::MAX,
        tol: 1e-9,
    })
    .expect("the multinomial fit");
    assert_eq!(model.class_levels, CLASSES);
    model
}

/// Without a penalty the covariance times the observed information is the identity.
#[test]
fn multinomial_covariance_inverts_the_observed_information() {
    let rows = draw(&mut StdRng::seed_from_u64(0x0BAD_F00D), 4000);
    let formula = "y ~ linear(x1, double_penalty=false) + linear(x2, double_penalty=false)";
    let model = fit(&rows, formula);
    assert!(model.lambdas.is_empty(), "penalised: {:?}", model.lambdas);
    let beta = model.coefficients_active().expect("the coefficients");
    assert_eq!(beta.dim(), (3, 2));
    let coefficients = from_fn(|class| from_fn(|term| beta[[term, class]]));

    // Entry 3a + i belongs to coefficient i of class a.
    let mut information = Array2::<f64>::zeros((6, 6));
    for &(x, _) in &rows {
        let p = probabilities(&coefficients, x);
        let x = [1.0, x[0], x[1]];
        for ((r, c), entry) in information.indexed_iter_mut() {
            let same = if r / 3 == c / 3 { 1.0 } else { 0.0 };
            *entry += p[r / 3] * (same - p[c / 3]) * x[r % 3] * x[c % 3];
        }
    }
    let covariance = model.coefficient_covariance().expect("the covariance");
    let error = covariance.dot(&information) - Array2::<f64>::eye(6);
    let worst = error.iter().fold(0.0_f64, |worst, e| worst.max(e.abs()));
    assert!(
        worst < 1e-8,
        "covariance times information is off by {worst:.2e}"
    );
}

/// Refits to new samples: the 95% intervals of the class probabilities cover the
/// truth, and the standard errors match the errors made, neither too small nor
/// too large. The penalty pulls every class's slopes, centred over the classes,
/// towards zero, so the probabilities may lean a little on average, but by less
/// than half a standard error: that much takes 3 points from a 95% interval.
#[test]
fn multinomial_probability_errors_are_as_large_as_stated() {
    const REFITS: usize = 150;
    let points = [[0.5, -0.3], [-1.0, 1.2], [1.5, 0.7], [0.0, 0.0]];
    let at_points = table(&points.map(|x| (x, 2)));
    let truth = points.map(|x| probabilities(&TRUTH, x));
    let mut rng = StdRng::seed_from_u64(0x1234_5678);
    let (mut stated, mut made) = (0.0, 0.0);
    let mut lean = [[0.0; 3]; 4];
    let covered: Vec<f64> = (0..REFITS)
        .map(|_| {
            let model = fit(&draw(&mut rng, 1200), "y ~ x1 + x2");
            let found = predict_multinomial_formula_with_intervals(&model, &at_points, 0.95)
                .expect("the predictions");
            assert!(found.declined.iter().all(Option::is_none), "{:?}", found.declined);
            let mut hits = 0;
            for ((point, class), &error) in found.standard_error.indexed_iter() {
                let truth = truth[point][class];
                let band = found.mean_lower[[point, class]]..=found.mean_upper[[point, class]];
                let miss = found.mean[[point, class]] - truth;
                hits += usize::from(band.contains(&truth));
                stated += error.powi(2);
                made += miss.powi(2);
                lean[point][class] += miss / error / REFITS as f64;
            }
            hits as f64 / 12.0
        })
        .collect();
    let n = REFITS as f64;
    let mean = covered.iter().sum::<f64>() / n;
    let variance = covered.iter().map(|c| (c - mean).powi(2)).sum::<f64>() / (n - 1.0);
    let noise = (variance / n).sqrt();
    let ratio = f64::sqrt(stated / made);
    let lean = lean
        .as_flattened()
        .iter()
        .fold(0.0_f64, |worst, lean| worst.max(lean.abs()));
    println!("coverage {mean:.3} (noise {noise:.3}), stated / made error {ratio:.3}");
    println!("largest mean error {lean:.3} standard errors");
    assert!(
        mean > 0.95 - 3.1 * noise,
        "coverage {mean:.3}, noise {noise:.3}"
    );
    assert!((ratio - 1.0).abs() < 0.15, "stated / made error {ratio:.3}");
    assert!(lean < 0.5, "mean error {lean:.3} standard errors");
}
