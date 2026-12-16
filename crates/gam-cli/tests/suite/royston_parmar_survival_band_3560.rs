//! The survival band of `gam predict --uncertainty` is the image of η's credible interval under
//! `S = exp(-exp(η))` (#3560). It used to be the posterior mean ± z·sd(S), clamped to `[0, 1]`, which
//! is not a central interval of a skewed `S`.

use crate::support::Scratch;
use gam::inference::model::FittedModel;
use gam_math::probability::standard_normal_quantile;

/// A Weibull model of six subjects in `model.gam`, and its predictions for them with the conditional
/// covariance in `predicted.csv`.
pub(crate) fn predict_six_subjects(scratch: &Scratch) {
    scratch.write(
        "subjects.csv",
        "entry,exit,event,x\n10,15,1,-0.8\n20,35,0,0.4\n40,60,1,-0.2\n80,100,0,0.7\n\
         120,150,1,0.1\n160,220,1,-0.5\n",
    );
    let formula = "Surv(entry, exit, event) ~ x";
    let likelihood = ["--survival-likelihood", "weibull", "--out", "model.gam"];
    scratch.gam(&[&["fit", "subjects.csv", formula][..], &likelihood].concat());
    let band = ["--uncertainty", "--level", "0.95", "--covariance-mode", "conditional"];
    let files = ["predict", "model.gam", "subjects.csv", "--out", "predicted.csv"];
    scratch.gam(&[&files[..], &band].concat());
}

#[test]
fn cli_royston_parmar_survival_band_is_the_transformed_eta_interval_3560() {
    let scratch = Scratch::new();
    predict_six_subjects(&scratch);
    // An active monotonicity constraint makes the interval that of the constrained law instead of
    // η ± z·se. The band is still that interval's image, which contains the plug-in survival.
    let constrained = FittedModel::load_from_path(&scratch.path("model.gam"))
        .expect("load the model")
        .fit_result
        .as_ref()
        .and_then(|fit| fit.geometry.as_ref())
        .is_some_and(|geometry| geometry.constrained_posterior.is_some());
    let z = standard_normal_quantile(0.975).expect("a normal quantile");
    let survival = |eta: f64| (-eta.exp()).exp();
    let [eta, eta_se, plugin, lower, upper] =
        ["eta", "eta_std_error", "survival_prob_plugin", "mean_lower", "mean_upper"]
            .map(|name| scratch.column("predicted.csv", name));
    assert_eq!(eta.len(), 6);
    for row in 0..6 {
        let (lower, upper, plugin) = (lower[row], upper[row], plugin[row]);
        assert!(0.0 < lower && lower < upper && upper < 1.0, "row {row}: [{lower:e}, {upper:e}]");
        assert!(lower <= plugin && plugin <= upper, "row {row}: {plugin} in [{lower}, {upper}]");
        if !constrained {
            let z_se = z * eta_se[row];
            for (got, bound) in [(lower, eta[row] + z_se), (upper, eta[row] - z_se)] {
                // `exp(-exp(b))` turns a rounding of `b` into `exp(b)` times as much of itself.
                let want = survival(bound);
                let roundings = 2.0 + 4.0 * bound.exp() * (1.0 + bound.abs());
                assert!(
                    (got - want).abs() <= roundings * f64::EPSILON * want,
                    "row {row}: the band end {got:e} is not the transformed eta bound {want:e}"
                );
            }
        }
    }
}
