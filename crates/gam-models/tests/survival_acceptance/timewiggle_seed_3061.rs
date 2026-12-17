//! The columns of a `timewiggle` are zero in the design, because the warp is evaluated while the
//! model is fitted. Its penalties were once scaled by these columns, and every such fit was refused
//! before the first step (#3061).

use super::follow_up_varying_slope_2765::cohort;
use gam_models::fit_orchestration::{FitConfig, FitResult, fit_from_formula};

#[test]
fn survival_marginal_slope_with_a_timewiggle_is_seeded_and_fits_3061() {
    super::install();
    let config = FitConfig {
        survival_likelihood: Some("marginal-slope".to_string()),
        z_column: Some("z".to_string()),
        slope_formula: Some("1".to_string()),
        time_num_internal_knots: 3,
        baseline_target: "weibull".to_string(),
        ..FitConfig::default()
    };
    let formula = "Surv(time, event) ~ 1 + timewiggle(internal_knots=2)";
    let fit = fit_from_formula(formula, &cohort(1_200), &config).expect("a fit");
    let FitResult::SurvivalMarginalSlope(fit) = fit else {
        panic!("not a marginal-slope fit");
    };
    let beta = &fit.fit.blocks[0].beta;
    assert!(beta.iter().all(|value| value.is_finite()), "{beta}");
    let lambdas = &fit.fit.lambdas;
    assert!(lambdas.iter().all(|lambda| lambda.is_finite() && *lambda > 0.0), "{lambdas}");
}
