//! A survival fit is certified exactly when the error that it states for its smoothing criterion
//! is at most one half, and a fit that is not certified comes back with a note that names it.

use super::install;
use csv::StringRecord;
use gam_data::{EncodedDataset, encode_recordswith_inferred_schema};
use gam_linalg::utils::splitmix64;
use gam_math::probability::{normal_cdf, standard_normal_quantile};
use gam_models::fit_orchestration::FitConfig;
use gam_models::inference::model::FittedModel;
use gam_models::inference::model_payload_builders::fit_formula_to_payload;
use gam_models::inference::saved_summary::saved_model_summary;

/// 11,490 people who enter between 60 and 74, about one event for every hundred of them, with six
/// coordinates that move the index and the effect of the score (#3209).
fn rare_events() -> EncodedDataset {
    let mut state = 0x3005_0000_0001_u64;
    let mut unit = move || ((splitmix64(&mut state) >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
    let normal = |u: f64| standard_normal_quantile(u).expect("a probability");
    let records = (0..11_490).map(|_| {
        let pc: [f64; 6] = std::array::from_fn(|_| normal(unit()));
        let sex = f64::from(unit() < 0.5);
        let admin = 2.0 + 8.0 * unit();
        let lookback = 1.0 + 9.0 * unit();
        let z = normal(unit());
        let entry = 60.0 + 14.0 * unit();
        let level = -10.65 - 0.22 + 0.15 * sex + 0.12 * pc[0] - 0.08 * (pc[1] * pc[1] - 1.0)
            + 0.01 * lookback;
        let slope = 0.30 + 0.05 * pc[0].tanh();
        let scale = (1.0 + slope * slope).sqrt();
        let at_entry = normal_cdf(-(scale * (level + 2.05 * entry.ln()) + slope * z));
        let index = (-normal(unit() * at_entry) - slope * z) / scale;
        let time = ((index - level) / 2.05).exp();
        let censored = entry + admin;
        let event = f64::from(time <= censored);
        let row = [entry, time.min(censored), event, z, sex, admin, lookback];
        StringRecord::from(row.iter().chain(&pc).map(f64::to_string).collect::<Vec<_>>())
    });
    let records = records.collect();
    let headers = "entry exit event z sex admin lookback PC1 PC2 PC3 PC4 PC5 PC6";
    let headers = headers.split(' ').map(String::from).collect();
    encode_recordswith_inferred_schema(headers, records).expect("a table")
}

/// Fit with the score's law taken from the rows, check what the fit says of itself, and return
/// whether it is certified.
fn certified(data: &EncodedDataset, index: &str, slope: &str) -> bool {
    let config = FitConfig {
        survival_likelihood: Some("marginal-slope".to_string()),
        z_column: Some("z".to_string()),
        slope_formula: Some(slope.to_string()),
        latent_measure: Some("global-empirical".to_string()),
        ..FitConfig::default()
    };
    let formula = format!("Surv(entry, exit, event) ~ {index}");
    let payload = fit_formula_to_payload(formula, data, &config).expect("a fit");
    let notes = payload.inference_notes.clone();
    let summary = saved_model_summary(&FittedModel::from_payload(payload)).expect("a summary");
    let convergence = summary.convergence.expect("a search");
    let error = convergence.outer.expect("a smoothing parameter").criterion_error;
    let error = error.expect("the search states the error of its criterion");
    eprintln!("{index}: stated error {error:e}, certified {}", convergence.certified);
    assert_eq!(convergence.certified, error <= 0.5, "stated error {error:e}");
    let named = format!("known only to ±{error:.3}");
    let told = notes.iter().filter(|note| note.contains(&named)).count();
    assert_eq!(told, usize::from(!convergence.certified), "{notes:?}");
    convergence.certified
}

#[test]
fn a_survival_fit_is_certified_only_with_a_sound_criterion_3209() {
    install();
    let data = rare_events();
    assert!(certified(&data, "sex", "1"), "a fit without surfaces is sound");
    let surface = |centers: usize| format!("duchon(PC1, PC2, PC3, PC4, PC5, PC6, centers={centers})");
    let index = format!("sex + {} + admin + lookback", surface(24));
    certified(&data, &index, &format!("1 + {}", surface(20)));
}
