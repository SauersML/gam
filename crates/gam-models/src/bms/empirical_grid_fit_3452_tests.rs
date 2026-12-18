//! A score that depends on the covariates is standardised by an estimate of that dependence, and
//! the errors of the fit must carry what the estimate adds (gam#3452). The parts of the correction
//! are tested for themselves in `empirical_grid_sampling_3452_tests` and
//! `first_stage_variance_stage_tests`; this is the whole fit.

use crate::bms::*;
use gam_math::probability::normal_cdf;
use gam_terms::smooth::{LinearTermSpec, SpatialLengthScaleOptimizationOptions, TermCollectionSpec};
use gam_test_support::rng::TestRng;
use ndarray::{Array1, Array2};

const PEOPLE: usize = 2_000;
const SLOPE: f64 = 1.88;

/// `a` with `E Φ(a + SLOPE·e) = Φ(index)` for a normal mixture `e` of `(weight, variance)`
/// components, by bisection on an increasing function.
fn anchor(law: &[(f64, f64)], index: f64) -> f64 {
    let risk = |a: f64| -> f64 {
        law.iter()
            .map(|&(weight, variance)| weight * normal_cdf(a / (1.0 + SLOPE * SLOPE * variance).sqrt()))
            .sum()
    };
    let (mut low, mut high) = (-40.0_f64, 40.0_f64);
    for _ in 0..80 {
        let mid = 0.5 * (low + high);
        if risk(mid) < normal_cdf(index) {
            low = mid;
        } else {
            high = mid;
        }
    }
    0.5 * (low + high)
}

/// The fitted risk of three people and the slope are within four standard errors of the truth,
/// and those errors are wider than the ones that take the standardised score as known. With `H`
/// the penalized Hessian and `V` the covariance, `tr(HV)` is the number of coefficients when
/// nothing was added; a separate two-stage fit of these data, with the score's law known, puts the
/// addition at 2.7 for the Gaussian score and 4.3 for the heavy-tailed one, which makes the errors
/// of the risk 1.3 to 1.5 times as wide.
#[test]
fn the_errors_of_a_fit_carry_the_standardisation_of_its_score_3452() {
    const GAUSSIAN: &[(f64, f64)] = &[(1.0, 1.0)];
    const HEAVY_TAILED: &[(f64, f64)] = &[(0.95, 0.5 / 0.95), (0.05, 10.0)];
    for (name, law) in [("Gaussian", GAUSSIAN), ("heavy-tailed", HEAVY_TAILED)] {
        let mut rng = TestRng::new(0x3452_0001);
        let mut covariates = Array2::<f64>::zeros((PEOPLE, 2));
        let [mut index, mut z, mut y] = [(); 3].map(|()| Array1::<f64>::zeros(PEOPLE));
        for i in 0..PEOPLE {
            let (x1, x2) = (rng.normal(), rng.normal());
            let pick = rng.unit();
            let variance = if pick < law[0].0 { law[0].1 } else { law[law.len() - 1].1 };
            let e = variance.sqrt() * rng.normal();
            covariates[[i, 0]] = x1;
            covariates[[i, 1]] = x2;
            index[i] = -0.5 + 0.4 * x1 - 0.3 * x2;
            z[i] = 0.5 * x1 + 0.3 * x2 + e;
            y[i] = f64::from(rng.unit() < normal_cdf(anchor(law, index[i]) + SLOPE * e));
        }
        let slopespec = TermCollectionSpec {
            linear_terms: vec![],
            random_effect_terms: vec![],
            smooth_terms: vec![],
            level: Default::default(),
        };
        let mut marginalspec = slopespec.clone();
        marginalspec.linear_terms = [0, 1]
            .map(|column| LinearTermSpec {
                name: format!("x{}", column + 1),
                feature_cols: vec![column],
                double_penalty: false,
                coefficient_geometry: Default::default(),
                coefficient_min: None,
                coefficient_max: None,
                frozen_function_mass: None,
            })
            .to_vec();
        let spec = BernoulliMarginalSlopeTermSpec {
            y,
            weights: Array1::ones(PEOPLE),
            z,
            base_link: gam_problem::InverseLink::Standard(gam_problem::StandardLink::Probit),
            marginalspec,
            slopespec,
            marginal_offset: Array1::zeros(PEOPLE),
            slope_offset: Array1::zeros(PEOPLE),
            frailty: crate::survival::lognormal_kernel::FrailtySpec::None,
            score_warp: None,
            link_dev: None,
            latent_measure: LatentMeasureSpec::default(),
            residual: None,
            outer_start_levels: None,
            declared_latent_law: None,
        };
        let fit = fit_bernoulli_marginal_slope_terms(
            covariates.view(),
            spec,
            &gam_custom_family::BlockwiseFitOptions {
                compute_covariance: true,
                ..Default::default()
            },
            &SpatialLengthScaleOptimizationOptions::default(),
        )
        .expect("the fit converges");
        assert!(fit.latent_z_conditional_calibration.is_some(), "{name}");
        if name == "heavy-tailed" {
            assert!(matches!(fit.latent_measure, LatentMeasureKind::GlobalEmpirical { .. }));
        }

        let beta = &fit.fit.beta;
        let covariance = fit.fit.beta_covariance().expect("a covariance");
        let risk_design = fit.marginal_design.design.to_dense();
        let slope_design = fit.slope_design.design.to_dense();
        let columns = risk_design.ncols();
        let on_risk = |person: usize| {
            let mut row = Array1::<f64>::zeros(beta.len());
            row.slice_mut(ndarray::s![..columns]).assign(&risk_design.row(person));
            row
        };
        let mut on_slope = Array1::<f64>::zeros(beta.len());
        on_slope.slice_mut(ndarray::s![columns..]).assign(&slope_design.row(0));
        for (what, row, baseline, truth) in [
            ("first person", on_risk(0), fit.baseline_marginal, index[0]),
            ("second person", on_risk(1), fit.baseline_marginal, index[1]),
            ("third person", on_risk(2), fit.baseline_marginal, index[2]),
            ("slope", on_slope, fit.baseline_slope, SLOPE),
        ] {
            let estimate = baseline + row.dot(beta);
            let error = row.dot(&covariance.dot(&row)).sqrt();
            assert!(
                (estimate - truth).abs() <= 4.0 * error,
                "{name}, {what}: {estimate} against {truth}, standard error {error}"
            );
        }
        let hessian = fit
            .fit
            .saved_frame_penalized_hessian()
            .expect("one frame for the Hessian and the covariance")
            .expect("a Hessian");
        let added = hessian.dot(covariance).diag().sum() - beta.len() as f64;
        assert!(added > 2.0, "{name}: the standardisation added {added}");
    }
}
