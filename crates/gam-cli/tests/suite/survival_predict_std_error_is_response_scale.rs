//! The `std_error` of a survival prediction is the posterior SD of `survival_prob`, the quantity beside
//! it, and the SD of the index has the name `eta_std_error` (#4533).

use crate::royston_parmar_survival_band_3560::predict_six_subjects;
use crate::support::Scratch;

#[test]
fn survival_predict_std_error_is_the_survival_posterior_sd() {
    let scratch = Scratch::new();
    predict_six_subjects(&scratch);
    assert_eq!(
        scratch.table("predicted.csv").0,
        [
            "eta",
            "survival_prob_plugin",
            "survival_prob",
            "failure_prob",
            "eta_std_error",
            "std_error",
            "mean_lower",
            "mean_upper"
        ],
    );
    let [eta_se, se] =
        ["eta_std_error", "std_error"].map(|name| scratch.column("predicted.csv", name));
    assert_eq!(se.len(), 6);
    for (row, (&eta_se, &se)) in eta_se.iter().zip(&se).enumerate() {
        assert!(eta_se > 0.0 && se > 0.0, "row {row}: {eta_se} and {se}");
        // `S(η) = exp(-exp(η))` has `|dS/dη| <= 1/e`, and a function with Lipschitz constant L has
        // `Var f(X) <= L² Var X`. The SD of η itself breaks this bound.
        let bound = eta_se / std::f64::consts::E;
        assert!(se <= bound * (1.0 + 1e-9), "row {row}: {se} is above {bound}");
    }
}
