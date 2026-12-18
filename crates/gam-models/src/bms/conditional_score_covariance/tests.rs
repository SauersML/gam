//! The covariance of two scores is fitted by covariate only where it moves, and averages to the
//! pooled one that it replaces.

use super::super::marginal_slope_covariance_from_scores;
use super::super::test_support::{assert_uniform, count_band};
use super::*;
use gam_test_support::rng::TestRng;
use ndarray::s;

/// A normal covariate `x` and two scores with independent normal errors: `z₀ = spread₀(x)·e₀` and
/// `z₁ = coupling(x)·z₀ + spread₁(x)·e₁`.
fn draw(
    rng: &mut TestRng,
    rows: usize,
    spread: [fn(f64) -> f64; 2],
    coupling: fn(f64) -> f64,
) -> (Array2<f64>, Array2<f64>) {
    let mut scores = Array2::zeros((rows, 2));
    let covariate = Array2::from_shape_fn((rows, 1), |(row, _)| {
        let x = rng.normal();
        let first = spread[0](x) * rng.normal();
        scores[[row, 0]] = first;
        scores[[row, 1]] = coupling(x) * first + spread[1](x) * rng.normal();
        x
    });
    (covariate, scores)
}

fn fit(covariate: &Array2<f64>, scores: ArrayView2<'_, f64>) -> Option<ConditionalScoreCovariance> {
    let weights = Array1::ones(covariate.nrows());
    ConditionalScoreCovariance::fit(scores, weights.view(), covariate.view()).expect("a fit")
}

/// A constant covariance is pooled: fitting it by covariate would put an estimate in the place of
/// what is exact. The gate is a test and fires at its level.
#[test]
fn a_constant_covariance_is_fitted_at_most_at_the_level_of_the_gate_2766() {
    const TRIALS: u32 = 32;
    let mut rng = TestRng::new(0x2766_0000);
    let fitted = |_: &u32| {
        let (covariate, scores) = draw(&mut rng, 4_000, [|_| 1.0, |_| 0.75_f64.sqrt()], |_| 0.4);
        fit(&covariate, scores.view()).is_some()
    };
    let fitted = (0..TRIALS).filter(fitted).count() as u32;
    let most = *count_band(TRIALS, AUTO_Z_CONDITIONAL_RAO_ALPHA).end();
    assert!(fitted <= most, "{fitted} of {TRIALS}, more than {most}");
}

/// The moving variance of a single score is standardized out before (#2768).
#[test]
fn a_single_score_has_no_covariance_to_fit_2766() {
    let mut rng = TestRng::new(0x2766_D4);
    let (covariate, scores) = draw(&mut rng, 4_000, [|x| (0.5 * x).exp(), |_| 1.0], |_| 0.0);
    assert!(fit(&covariate, scores.slice(s![.., ..1])).is_none());
}

/// The scores have mean zero at every covariate, so the pooled covariance is the average of those
/// of the rows.
#[test]
fn the_fitted_covariances_average_to_the_pooled_one_2766() {
    const ROWS: usize = 40_000;
    let mut rng = TestRng::new(0x2766_E5);
    let spread: [fn(f64) -> f64; 2] = [|_| 1.0, |x| 0.75_f64.sqrt() * (-0.2 * x).exp()];
    let (covariate, scores) = draw(&mut rng, ROWS, spread, |x| 0.3 + 0.5 * x);
    let fitted = fit(&covariate, scores.view()).expect("a covariance that moves");
    let mut average = Array2::<f64>::zeros((2, 2));
    for covariance in fitted.row_covariances(covariate.view()).expect("one for each row") {
        average += &(covariance.to_dense() / ROWS as f64);
    }
    let pooled = marginal_slope_covariance_from_scores(scores.view(), &Array1::ones(ROWS))
        .expect("a covariance")
        .to_dense();
    for (average, pooled) in average.iter().zip(&pooled) {
        assert!((average - pooled).abs() < 0.05 * (1.0 + pooled.abs()), "{average} vs {pooled}");
    }
}

/// Whether a coupling moves is tested at its level where only the variance of the first score does
/// (#3448). The coupling is estimated, and with a moving variance its error enters the test at
/// first order: taken as known it shrinks the statistic by 1.64, and the p-values pile up at one.
#[test]
fn a_moving_variance_does_not_look_like_a_constant_coupling_3448() {
    const ROWS: usize = 2_000;
    let weights = Array1::ones(ROWS);
    let mut rng = TestRng::new(0x3448_0000);
    let p_value = |_| {
        let (mut covariate, mut scores) =
            draw(&mut rng, ROWS, [|x| (0.4 * x).exp(), |_| 1.0], |_| 0.4);
        for mut column in covariate.columns_mut().into_iter().chain(scores.columns_mut()) {
            let mean = column.sum() / ROWS as f64;
            column -= mean;
        }
        let (first, second) = (scores.slice(s![.., ..1]), scores.column(1).to_vec());
        let (_, coupled) =
            weighted_ridge_columns(first, &second, weights.view()).expect("a regression");
        let residual: Vec<f64> = second.iter().zip(&coupled).map(|(z, m)| z - m).collect();
        coupling_interaction_pvalues(first, &residual, covariate.view(), weights.view())
            .expect("a test")[0]
            .expect("a coupling that can be tested")
    };
    assert_uniform("a constant coupling", (0..1000).map(p_value).collect(), 1e-3);
}
