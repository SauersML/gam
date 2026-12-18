#![cfg(test)]
//! gam#3015: a binomial location-scale fit takes a noise term that the threshold's smooth spans.
//!
//! `x3` lies in the affine null space of `duchon(x2, x3)`. Residualized against the threshold
//! design it became a zero column of the log-σ design: every start failed on Hessians one column
//! wider than the coefficients, and the scale effect was gone. The likelihood identifies a log-σ
//! column that the threshold spans whenever the threshold varies, so no design is residualized.

use super::{FitConfig, FitResult, fit_from_formula};
use gam_data::EncodedDataset;
use gam_math::probability::normal_cdf;
use gam_solve::model_types::UnifiedFitResult;
use gam_test_support::rng::TestRng;

/// Rows of `y` and four independent standard-normal covariates with `P(y = 1) = probability(x)`,
/// the last covariate written as `x4_unit·x4`.
fn table(
    rows: usize,
    x4_unit: f64,
    probability: impl Fn([f64; 4]) -> f64,
) -> EncodedDataset {
    let mut rng = TestRng::new(3015);
    EncodedDataset::from_rows(
        ["y", "x1", "x2", "x3", "x4"],
        (0..rows).map(|_| {
            let x = [(); 4].map(|()| rng.normal());
            let y = f64::from(rng.unit() < probability(x));
            [y, x[0], x[1], x[2], x4_unit * x[3]]
        }),
    )
}

/// The converged fit with this noise formula; its covariance covers every coefficient.
fn fit(data: &EncodedDataset, noise: &str) -> UnifiedFitResult {
    let config = FitConfig {
        family: Some("binomial".to_string()),
        link: Some("probit".to_string()),
        noise_formula: Some(noise.to_string()),
        ..FitConfig::default()
    };
    let result = fit_from_formula("y ~ x1 + duchon(x2, x3, centers=8)", data, &config)
        .unwrap_or_else(|error| panic!("noise formula {noise}: {error}"));
    let FitResult::BinomialLocationScale(result) = result else {
        panic!("noise formula {noise}: expected a binomial location-scale fit");
    };
    let fit = result.fit.fit;
    assert!(fit.convergence_evidence().inner_status().is_converged(), "noise formula {noise}");
    let width = fit.beta_flat().len();
    let covariance = fit.beta_covariance().expect("a joint posterior covariance");
    assert_eq!(covariance.dim(), (width, width), "noise formula {noise}");
    // σ = 1 at the reference fixes the gauge of `q = −η_t·e^{−η_σ}`, so there is no intercept
    // (gam#3879).
    assert_eq!(fit.beta_log_sigma().len(), 1, "noise formula {noise}: the slope alone");
    fit
}

/// The log-σ slope, the coefficient after the threshold's, and its posterior standard deviation.
fn log_sigma_slope(fit: &UnifiedFitResult) -> (f64, f64) {
    let at = fit.beta_threshold().len();
    let variance = fit.beta_covariance().expect("a covariance")[[at, at]];
    (fit.beta_log_sigma()[0], variance.sqrt())
}

/// The table of the issue, with the noise term inside and outside the threshold's span.
#[test]
fn a_noise_term_fits_inside_and_outside_the_threshold_span_3015() {
    let data = table(800, 1.0, |[x1, x2, x3, _]| {
        let eta = (-0.3 + 0.5 * x1 + x2.sin()) / (0.3 * x3).exp();
        0.5 * (1.0 + (eta / 1.6).tanh())
    });
    for noise in ["x3", "x4"] {
        fit(&data, noise);
    }
}

/// `P(y = 1) = Φ(−η_t·e^{−η_σ})` with a threshold free of the noise covariate.
fn probit(x1: f64, x2: f64, log_sigma: f64) -> f64 {
    normal_cdf(-(0.3 - 0.5 * x1 - x2.sin()) * (-log_sigma).exp())
}

/// The slope lies within three posterior standard deviations of the truth, and more than three
/// from zero.
#[test]
fn a_scale_effect_on_a_threshold_column_is_recovered_3015() {
    let data = table(20_000, 1.0, |[x1, x2, x3, _]| probit(x1, x2, 0.3 * x3));
    let (slope, sd) = log_sigma_slope(&fit(&data, "x3"));
    assert!((slope - 0.3).abs() <= 3.0 * sd && slope > 3.0 * sd, "slope {slope}, sd {sd}");
}

/// gam#3879: `1000·x4` in place of `x4` is an exact reparametrization of the log-σ block, under
/// which likelihood, threshold penalty and criterion do not change. The slope scales by 1/1000 and
/// all else stays, up to the solves' tolerances, far below each posterior standard deviation. An
/// identity ridge on the raw coefficients charged the same σ(x) differently in each unit.
#[test]
fn the_fit_is_invariant_to_the_units_of_a_log_sigma_covariate_3879() {
    let probability = |[x1, x2, _, x4]: [f64; 4]| probit(x1, x2, 0.4 * x4);
    let native = fit(&table(2_000, 1.0, probability), "x4");
    let scaled = fit(&table(2_000, 1000.0, probability), "x4");
    let (ours, theirs) = (native.beta_flat(), scaled.beta_flat());
    assert_eq!(ours.len(), theirs.len());
    let deviation = |fit: &UnifiedFitResult, j: usize| {
        fit.beta_covariance().expect("a covariance")[[j, j]].sqrt()
    };
    for j in 0..ours.len() {
        let unit = if j < native.beta_threshold().len() { 1.0 } else { 1000.0 };
        let (sd, scaled_sd) = (deviation(&native, j), unit * deviation(&scaled, j));
        let gap = (ours[j] - unit * theirs[j]).abs();
        assert!(gap <= 1e-2 * sd, "coefficient {j} moved by {gap:.3e}, sd {sd:.3e}");
        assert!((scaled_sd - sd).abs() <= 1e-2 * sd, "sd of coefficient {j}: {sd}, {scaled_sd}");
    }
    let (slope, sd) = log_sigma_slope(&native);
    assert!((slope - 0.4).abs() <= 3.0 * sd, "slope {slope}, sd {sd}");
}
