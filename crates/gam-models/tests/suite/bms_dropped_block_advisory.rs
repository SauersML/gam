//! A marginal-slope fit says when a requested deviation block adds nothing to it.
use csv::StringRecord;
use gam_data::{EncodedDataset, encode_recordswith_inferred_schema};
use gam_linalg::utils::splitmix64;
use gam_models::fit_orchestration::{FitConfig, FitResult, fit_from_formula_with_notes};
use gam_models::inference::model_payload_builders::fit_formula_to_payload;

fn unit(state: &mut u64) -> f64 {
    ((splitmix64(state) >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

fn gauss(state: &mut u64) -> f64 {
    let (radius, angle) = (unit(state), unit(state));
    (-2.0 * radius.ln()).sqrt() * (std::f64::consts::TAU * angle).cos()
}

/// Rows whose score takes five values.
fn table(rows: usize) -> EncodedDataset {
    let mut state = 11u64;
    let records = (0..rows)
        .map(|_| {
            let x = 2.0 * unit(&mut state) - 1.0;
            let z = (splitmix64(&mut state) % 5) as f64 - 2.0;
            let event = gauss(&mut state) < 0.6 * x - 0.3 + 0.7 * z;
            StringRecord::from(vec![u8::from(event).to_string(), x.to_string(), z.to_string()])
        })
        .collect();
    let headers = ["y", "x", "z"].map(String::from).to_vec();
    encode_recordswith_inferred_schema(headers, records).expect("the table encodes")
}

fn config(slope: &str) -> FitConfig {
    FitConfig {
        family: Some("bernoulli-marginal-slope".to_string()),
        z_column: Some("z".to_string()),
        slope_formula: Some(slope.to_string()),
        latent_measure: Some("global-empirical".to_string()),
        ..FitConfig::default()
    }
}

/// The advisories about dropped blocks, the same from the library and from the saved model.
fn dropped(formula: &str, slope: &str) -> Vec<String> {
    let (data, config) = (table(60), config(slope));
    let about = |notes: &[String]| -> Vec<String> {
        notes.iter().filter(|note| note.contains("was dropped from the fit")).cloned().collect()
    };
    let outcome = fit_from_formula_with_notes(formula, &data, &config).expect("the fit");
    let library = about(&outcome.inference_notes.advisories);
    let FitResult::BernoulliMarginalSlope(fit) = outcome.result else {
        panic!("another family was fitted");
    };
    assert_eq!(library.len(), fit.cross_block_warnings.len());
    let saved = fit_formula_to_payload(formula.to_string(), &data, &config).expect("the saved fit");
    assert_eq!(library, about(&saved.inference_notes));
    library
}

/// With constant surfaces the link's argument takes one value for each of the five scores, and
/// the intercept, the slope and the score warp already reach every function of five scores. A
/// surface that moves with `x` tells the two deviations apart.
#[test]
fn a_fit_names_the_link_deviation_that_its_score_warp_already_covers() {
    let notes = dropped("y ~ 1 + linkwiggle()", "1 + linkwiggle()");
    assert_eq!(notes.len(), 1, "{notes:?}");
    assert!(notes[0].contains("link_deviation"), "{}", notes[0]);
    assert_eq!(dropped("y ~ x + linkwiggle()", "1 + linkwiggle()"), Vec::<String>::new());
}
