//! A survival marginal-slope fit with a Matérn surface in both of its parts chooses both
//! length scales together. That search did not end (#1040).

use crate::common::dataset;
use gam::data::EncodedDataset;
use gam::terms::basis::{CenterStrategy, MaternLengthScale};
use gam::terms::smooth::{SmoothBasisSpec, TermCollectionSpec};
use gam::test_support::rng::TestRng;
use gam::{FitConfig, FitResult, fit_from_formula};

/// Exponential lifetimes with a hazard that depends on two coordinates and on the score `z`,
/// censored at a uniform time.
fn lifetimes() -> EncodedDataset {
    let n = 1_000;
    let mut rng = TestRng::new(0x5CA1_AB1E_1040_C0DE);
    let [mut a, mut b, mut z, mut age] = [const { Vec::new() }; 4];
    for _ in 0..n {
        a.push(0.5 * rng.normal());
        b.push(0.5 * rng.normal());
        z.push(rng.normal());
        age.push(-rng.unit().ln());
    }
    let mean = z.iter().sum::<f64>() / n as f64;
    let sd = (z.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n as f64).sqrt();
    z.iter_mut().for_each(|v| *v = (*v - mean) / sd);
    let [mut time, mut event] = [const { Vec::new() }; 2];
    for i in 0..n {
        let death = age[i] / (0.4 * a[i] - 0.3 * b[i] + 0.35 * z[i]).exp();
        let end = 1.5 * rng.unit();
        time.push(death.min(end).max(1e-4));
        event.push(f64::from(death <= end));
    }
    dataset(&[("time", &time), ("event", &event), ("z", &z), ("a", &a), ("b", &b)])
}

/// The length scale that the fit chose for the one Matérn term of `spec`.
#[track_caller]
fn chosen_scale(spec: &TermCollectionSpec) -> f64 {
    let [term] = &spec.smooth_terms[..] else { panic!("there is one smooth term") };
    let SmoothBasisSpec::Matern { spec, .. } = &term.basis else { panic!("it is a Matérn term") };
    let CenterStrategy::UserProvided(centers) = &spec.center_strategy else {
        panic!("the saved term does not hold its centers: {:?}", spec.center_strategy);
    };
    assert_eq!(centers.dim(), (12, 2));
    let MaternLengthScale::Auto { resolved: Some(scale) } = spec.length_scale else {
        panic!("the length scale is not a chosen one: {:?}", spec.length_scale);
    };
    scale
}

#[test]
fn survival_marginal_slope_auto_matern_slope_centers12_converges() {
    #[cfg(target_os = "macos")]
    gam::gpu::configure_global_policy(gam::gpu::GpuPolicy::Off);
    let surface = "matern(a, b, centers=12)";
    let settings = FitConfig {
        survival_likelihood: Some("marginal-slope".to_string()),
        z_column: Some("z".to_string()),
        slope_formula: Some(surface.to_string()),
        baseline_target: "linear".to_string(),
        ..FitConfig::default()
    };
    let fit = fit_from_formula(&format!("Surv(time, event) ~ {surface}"), &lifetimes(), &settings);
    let FitResult::SurvivalMarginalSlope(fit) = fit.expect("the fit") else {
        panic!("it is not a survival marginal-slope fit");
    };
    for spec in [&fit.marginalspec_resolved, &fit.slopespec_resolved] {
        let scale = chosen_scale(spec);
        assert!(scale.is_finite() && scale > 0.0, "a length scale of {scale}");
    }
    assert!(fit.fit.beta.iter().all(|b| b.is_finite()), "{:?}", fit.fit.beta);
}
