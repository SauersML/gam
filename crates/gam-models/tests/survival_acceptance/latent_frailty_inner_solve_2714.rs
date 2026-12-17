//! A latent survival fit that learns the spread of a frailty on 102 patients of the Veterans' lung
//! cancer trial. Its inner solve stalled: the objective refused the steps that the model and the
//! likelihood took (#2714).

use gam_data::load_csvwith_inferred_schema;
use gam_models::fit_orchestration::{FitConfig, FitResult, fit_from_formula};
use gam_models::survival::lognormal_kernel::{FrailtyScale, FrailtySpec, HazardLoading};
use ndarray::Axis;
use std::path::Path;

const PATIENTS: &str =
    concat!(env!("CARGO_MANIFEST_DIR"), "/../../bench/datasets/veteran_lung.csv");

#[test]
fn latent_hazard_multiplier_frailty_converges_on_veteran_2714() {
    // The log says why a solve is refused.
    gam_runtime::test_support::install_diagnostic_logger();
    super::initialize_cpu_fitting();
    let mut data = load_csvwith_inferred_schema(Path::new(PATIENTS)).expect("the patients");
    // Every fourth row was held out where the fault was found.
    let rows: Vec<usize> = (0..data.values.nrows()).filter(|row| row % 4 != 0).collect();
    data.values = data.values.select(Axis(0), &rows);
    let config = FitConfig {
        survival_likelihood: Some("latent".to_string()),
        baseline_target: "weibull".to_string(),
        time_basis: "ispline".to_string(),
        frailty: FrailtySpec::HazardMultiplier {
            scale: FrailtyScale::Learned { initial_sigma: 0.5 },
            loading: HazardLoading::Full,
        },
        ..FitConfig::default()
    };
    let fit = fit_from_formula("Surv(time, status) ~ karno", &data, &config)
        .unwrap_or_else(|error| panic!("{} patients: {error}", rows.len()));
    let FitResult::LatentSurvival(fit) = fit else {
        panic!("not a latent survival fit");
    };
    let spread = fit.latent_sd;
    assert!(spread.is_finite() && spread > 0.0, "a frailty with the spread {spread}");
}
