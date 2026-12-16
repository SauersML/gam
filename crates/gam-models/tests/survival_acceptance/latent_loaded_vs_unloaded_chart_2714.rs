//! A constant background hazard that the frailty does not scale is part of the baseline that a
//! latent survival fit selects together with its smoothing parameters (#2714).

use csv::StringRecord;
use gam_data::encode_recordswith_inferred_schema;
use gam_models::fit_orchestration::{FitConfig, FitResult, fit_from_formula};
use gam_models::survival::construction::{
    SurvivalBaselineTarget, initial_survival_baseline_config_for_fit,
};
use gam_models::survival::lognormal_kernel::{FrailtyScale, FrailtySpec, HazardLoading};
use gam_test_support::rng::TestRng;

#[test]
fn latent_loaded_vs_unloaded_fit_selects_its_background_with_rho_2714() {
    const BACKGROUND: f64 = 0.02;
    const SIGMA: f64 = 0.5;
    gam_runtime::test_support::install_diagnostic_logger();
    super::initialize_cpu_fitting();
    // The hazard is 0.02 + 0.01 z exp(0.08 t + 0.7 x), so the first of two times is the event.
    let mut rng = TestRng::new(0x2714_0913);
    let rows: Vec<[f64; 3]> = (0..160)
        .map(|_| {
            let x = rng.unit();
            let frailty = (SIGMA * rng.normal()).exp();
            let background = -rng.unit().ln() / BACKGROUND;
            let rate = 0.01 * frailty * (0.7 * x).exp();
            let event = background.min((1.0 + 0.08 * -rng.unit().ln() / rate).ln() / 0.08);
            let censored = 60.0 * (0.5 + rng.unit());
            [event.min(censored), f64::from(event <= censored), x]
        })
        .collect();
    let events = rows.iter().map(|row| row[1]).sum::<f64>();
    assert!(events > 40.0 && events < 160.0, "{events} events in 160 rows");
    let records = rows.iter().map(|row| StringRecord::from(row.map(|v| v.to_string()).to_vec()));
    let headers = ["time", "status", "x"].map(String::from).to_vec();
    let data = encode_recordswith_inferred_schema(headers, records.collect()).expect("a table");
    let start = initial_survival_baseline_config_for_fit(
        "gompertz-makeham",
        None,
        None,
        None,
        None,
        &rows.iter().map(|row| row[0]).collect(),
    );
    let start = start.expect("a start").makeham.expect("a background at the start");
    let config = FitConfig {
        survival_likelihood: Some("latent".to_string()),
        baseline_target: "gompertz-makeham".to_string(),
        time_basis: "ispline".to_string(),
        frailty: FrailtySpec::HazardMultiplier {
            scale: FrailtyScale::Fixed { sigma: SIGMA },
            loading: HazardLoading::LoadedVsUnloaded,
        },
        ..FitConfig::default()
    };
    let fit = fit_from_formula("Surv(time, status) ~ x", &data, &config).expect("a fit");
    let FitResult::LatentSurvival(fit) = fit else {
        panic!("not a latent survival fit");
    };
    let baseline = &fit.baseline_config;
    assert!(matches!(baseline.target, SurvivalBaselineTarget::GompertzMakeham));
    let background = baseline.makeham.expect("a background");
    eprintln!("the background is {background}, from {start}; the truth is {BACKGROUND}");
    assert!(background.is_finite() && background > 0.0, "a background of {background}");
    assert!(background != start, "the background is still where the search started: {start}");
}
