//! Deaths per day by the day, the temperature and two pollutants, 1,000 rows. The search once
//! stopped twice as far from the optimum as its bound allows (#3425), and an earlier correction of
//! the covariance failed here. The rows are from NumPy (`default_rng(1)`).

use csv::StringRecord;
use gam_data::{EncodedDataset, encode_recordswith_inferred_schema};
use gam_models::fit_orchestration::FitConfig;
use gam_models::inference::model_payload_builders::fit_formula_to_payload;

const CHICAGO_LIKE_SEED_1_N_1000: &str =
    include_str!("fixtures/poisson_chicago_like_3425_seed1_n1000.csv");

fn dataset(csv_text: &str) -> EncodedDataset {
    let mut reader = csv::Reader::from_reader(csv_text.as_bytes());
    let headers: Vec<String> = reader
        .headers()
        .expect("fixture header")
        .iter()
        .map(str::to_string)
        .collect();
    let rows: Vec<StringRecord> = reader
        .records()
        .map(|record| record.expect("fixture row"))
        .collect();
    encode_recordswith_inferred_schema(headers, rows).expect("encode the fixture")
}

#[test]
fn poisson_chicago_like_seed1_n1000_certifies_3425() {
    let data = dataset(CHICAGO_LIKE_SEED_1_N_1000);
    let config = FitConfig {
        family: Some("poisson".to_string()),
        ..FitConfig::default()
    };
    let payload = fit_formula_to_payload(
        "y ~ s(time) + s(tmpd) + te(pm10, o3)".to_string(),
        &data,
        &config,
    )
    .unwrap_or_else(|error| panic!("the outer search must reach a certified optimum: {error}"));
    let fit = payload
        .fit_result
        .as_ref()
        .expect("the payload carries its fit");
    assert!(
        fit.reml_score().is_some_and(f64::is_finite),
        "the certified fit has a finite criterion"
    );
    let covariance = fit.beta_covariance_corrected().expect("a corrected covariance");
    assert!(covariance.iter().all(|value| value.is_finite()));
}
