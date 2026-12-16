#![cfg(test)]
//! End-to-end OBJECTIVE-quality test for distribution-free conformal
//! calibration of prediction intervals (`gam::conformal`).
//!
//! The primary assertion is *realized marginal coverage* on a fresh held-out
//! set drawn from the same DGP: a conformal interval calibrated for nominal
//! 1 − α must cover at least (1 − α) of held-out responses, within
//! finite-sample slack, REGARDLESS of model misspecification.
//!
//! The misspecification is deliberate: the data are HETEROSCEDASTIC (noise
//! standard deviation grows with the covariate), which a homoscedastic
//! Gaussian-identity GAM gets wrong. The test asserts:
//!
//!   1. the conformal interval (calibrated on a held-out fold whose size is not
//!      the training set's, #682) covers ≥ nominal on a fresh draw, while
//!   2. the plain model-based 90% confidence interval UNDER-covers,
//!
//! demonstrating the safety-net value: conformal restores valid coverage on
//! top of a misspecified likelihood. A second arm checks the homoscedastic
//! case still covers (no spurious over/under behavior). The exact
//! order-statistic multiplier, and its +∞ answer for a too-small calibration
//! set, are pinned by `gam_predict::conformal`'s own unit tests, because the
//! calibrator's constructor and interval are crate-private.

use gam_solve::estimate::{FitOptions, fit_gamwith_heuristic_log_lambdas};
use gam_linalg::matrix::DesignMatrix;
use gam_terms::smooth::BlockwisePenalty;
use gam_problem::{InverseLink, LikelihoodSpec, ResponseFamily, StandardLink};
use crate::conformal::ConformalCalibrator;
use crate::interval_policy::ResponseBounds;
use crate::{
    PredictInput, PredictUncertaintyOptions, PredictableModel, StandardPredictor,
    predictive_standard_error,
};
use ndarray::{Array1, Array2};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal};

/// Cubic polynomial design `[1, x, x², x³]` over `x`.
fn poly_design(x: &Array1<f64>) -> Array2<f64> {
    let n = x.len();
    let mut design = Array2::<f64>::zeros((n, 4));
    for i in 0..n {
        let xi = x[i];
        design[[i, 0]] = 1.0;
        design[[i, 1]] = xi;
        design[[i, 2]] = xi * xi;
        design[[i, 3]] = xi * xi * xi;
    }
    design
}

/// True smooth mean used by the DGP.
fn true_mean(xi: f64) -> f64 {
    2.0 + 1.5 * xi - 0.8 * xi * xi + 0.3 * xi * xi * xi
}

/// Draw `x ~ Uniform(-2, 2)` and `y = true_mean(x) + ε`. When `heteroscedastic`
/// the noise SD is `base_sd · (1 + |x|)` (grows with the covariate, which the
/// homoscedastic Gaussian likelihood cannot represent); otherwise it is the
/// constant `base_sd`.
fn draw(
    n: usize,
    base_sd: f64,
    heteroscedastic: bool,
    rng: &mut StdRng,
) -> (Array1<f64>, Array1<f64>) {
    let unit = Normal::new(0.0, 1.0).unwrap();
    let mut x = Array1::<f64>::zeros(n);
    let mut y = Array1::<f64>::zeros(n);
    for i in 0..n {
        let xi = -2.0 + 4.0 * (i as f64 + 0.5) / (n as f64);
        // Deterministic-grid x plus a small jitter so points are distinct.
        let xi = xi + 0.05 * unit.sample(rng);
        let sd = if heteroscedastic {
            base_sd * (1.0 + xi.abs())
        } else {
            base_sd
        };
        x[i] = xi;
        y[i] = true_mean(xi) + sd * unit.sample(rng);
    }
    (x, y)
}

fn fit_options() -> FitOptions {
    FitOptions {
        resource_policy: gam_runtime::resource::ResourcePolicy::default_library(),
        latent_cloglog: None,
        mixture_link: None,
        optimize_mixture: false,
        sas_link: None,
        optimize_sas: false,
        compute_inference: true,
        skip_rho_posterior_inference: false,
        max_iter: 120,
        tol: 1e-10,
        nullspace_dims: vec![0],
        linear_constraints: None,
        firth_bias_reduction: false,
        rho_prior: Default::default(),
        persistent_warm_start_store: None,
    }
}

fn gaussian_spec() -> LikelihoodSpec {
    LikelihoodSpec::new(
        ResponseFamily::Gaussian,
        InverseLink::Standard(StandardLink::Identity),
    )
}

/// Fit a Gaussian-identity GAM over the cubic design with a light ridge
/// penalty on the non-intercept columns.
fn fit_cubic(x: &Array1<f64>, y: &Array1<f64>) -> (gam_solve::estimate::UnifiedFitResult, Array2<f64>) {
    let design = poly_design(x);
    let weights = Array1::<f64>::ones(design.nrows());
    let offset = Array1::<f64>::zeros(design.nrows());
    // Ridge penalty on the non-intercept polynomial columns only.
    let penalty = BlockwisePenalty::new(1..design.ncols(), Array2::<f64>::eye(design.ncols() - 1));
    let fit = fit_gamwith_heuristic_log_lambdas(
        design.clone(),
        y.view(),
        weights.view(),
        offset.view(),
        &[penalty],
        None,
        gaussian_spec(),
        &fit_options(),
    )
    .expect("Gaussian cubic fit");
    (fit, design)
}

/// Build a [`PredictInput`] over a design with a zero offset.
fn predict_input_for(design: &Array2<f64>) -> PredictInput {
    PredictInput {
        design: DesignMatrix::from(design.clone()),
        offset: Array1::<f64>::zeros(design.nrows()),
        design_noise: None,
        offset_noise: None,
        auxiliary_scalar: None,
        auxiliary_matrix: None,
    }
}

/// The model's own 90% band on `test_design`, and the band at `level` calibrated on the held-out
/// `(cal_design, cal_y)` in the scale of a fresh response.
fn plain_and_conformal_bands(
    fit: &gam_solve::estimate::UnifiedFitResult,
    cal_design: &Array2<f64>,
    cal_y: &Array1<f64>,
    test_design: &Array2<f64>,
    level: f64,
) -> [(Array1<f64>, Array1<f64>); 2] {
    let predictor = StandardPredictor {
        beta: fit.blocks[0].beta.clone(),
        family: gaussian_spec(),
        link_kind: Some(InverseLink::Standard(StandardLink::Identity)),
        covariance: fit.covariance_conditional.clone(),
        link_wiggle: None,
    };
    let options = PredictUncertaintyOptions {
        confidence_level: 0.90,
        includeobservation_interval: false,
        ..Default::default()
    };
    let predict = |design: &Array2<f64>| {
        let result = predictor
            .predict_full_uncertainty(&predict_input_for(design), fit, &options)
            .expect("full-uncertainty prediction");
        let scale = predictive_standard_error(
            &gaussian_spec(),
            &result.mean,
            &result.mean_standard_error,
            fit,
            None,
        )
        .expect("a Gaussian fit has a residual scale");
        (result, scale)
    };
    let (held_out, held_out_scale) = predict(cal_design);
    let calibrator = ConformalCalibrator::from_held_out_fold(
        cal_y.view(),
        held_out.mean.view(),
        held_out_scale.view(),
        1.0 - level,
    )
    .expect("calibration on the held-out fold");
    let (plain, scale) = predict(test_design);
    let conformal = calibrator
        .calibrated_interval(&plain.mean, &scale, ResponseBounds::UNBOUNDED)
        .expect("conformal band");
    [(plain.mean_lower, plain.mean_upper), conformal]
}

/// Fraction of held-out responses inside `[lower, upper]`.
fn coverage(y: &Array1<f64>, lower: &Array1<f64>, upper: &Array1<f64>) -> f64 {
    let n = y.len();
    let inside = (0..n)
        .filter(|&i| y[i] >= lower[i] && y[i] <= upper[i])
        .count();
    inside as f64 / n as f64
}

#[test]
fn conformal_covers_under_heteroscedastic_misspecification_while_plain_undercovers() {
    let nominal = 0.90;
    let mut rng = StdRng::seed_from_u64(20260531);

    // Train on a heteroscedastic draw the homoscedastic Gaussian likelihood
    // cannot represent.
    let (x_train, y_train) = draw(600, 0.6, true, &mut rng);
    let (fit, _train_design) = fit_cubic(&x_train, &y_train);

    // Genuinely held-out calibration fold of a DIFFERENT size than training.
    let (x_cal, y_cal) = draw(300, 0.6, true, &mut rng);
    let cal_design = poly_design(&x_cal);

    // Fresh held-out test set from the SAME (misspecified-for-the-model) DGP.
    let (x_test, y_test) = draw(2000, 0.6, true, &mut rng);
    let test_design = poly_design(&x_test);

    let [plain, conformal] =
        plain_and_conformal_bands(&fit, &cal_design, &y_cal, &test_design, nominal);
    let conformal_cov = coverage(&y_test, &conformal.0, &conformal.1);
    let plain_cov = coverage(&y_test, &plain.0, &plain.1);

    // The conformal interval must achieve at least nominal coverage (small
    // finite-sample slack of 0.03 for n_test = 2000).
    assert!(
        conformal_cov >= nominal - 0.03,
        "conformal coverage {conformal_cov:.3} fell below nominal {nominal} - slack; \
         plain coverage was {plain_cov:.3}"
    );

    // The plain homoscedastic interval must UNDER-cover under heteroscedastic
    // misspecification — that is the failure conformal repairs.
    assert!(
        plain_cov < nominal - 0.02,
        "expected the plain homoscedastic interval to UNDER-cover the \
         heteroscedastic DGP, but it covered {plain_cov:.3} ≥ nominal {nominal}; \
         conformal covered {conformal_cov:.3}"
    );

    // And conformal must strictly improve coverage over the plain interval.
    assert!(
        conformal_cov > plain_cov,
        "conformal coverage {conformal_cov:.3} should exceed plain coverage {plain_cov:.3}"
    );
}

#[test]
fn conformal_covers_in_well_specified_homoscedastic_case() {
    let nominal = 0.90;
    let mut rng = StdRng::seed_from_u64(7);

    let (x_train, y_train) = draw(600, 0.5, false, &mut rng);
    let (fit, _train_design) = fit_cubic(&x_train, &y_train);

    let (x_cal, y_cal) = draw(300, 0.5, false, &mut rng);
    let cal_design = poly_design(&x_cal);

    let (x_test, y_test) = draw(2000, 0.5, false, &mut rng);
    let test_design = poly_design(&x_test);

    let [_, conformal] =
        plain_and_conformal_bands(&fit, &cal_design, &y_cal, &test_design, nominal);
    let conformal_cov = coverage(&y_test, &conformal.0, &conformal.1);

    assert!(
        conformal_cov >= nominal - 0.03,
        "well-specified conformal coverage {conformal_cov:.3} below nominal {nominal}"
    );
    // Conformal should not be wildly conservative on a well-specified model:
    // coverage stays in a sane band rather than ballooning to ~1.
    assert!(
        conformal_cov <= nominal + 0.08,
        "well-specified conformal coverage {conformal_cov:.3} is implausibly \
         conservative (> nominal + 0.08)"
    );
}
