#![cfg(test)]
//! The information that a Student-t fit records for the score tests of its terms (#4667).

use super::fit_from_formula;
use super::request::{FitConfig, FitResult};
use gam_data::EncodedDataset;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, StudentT, Uniform};

/// The score tests add the recorded penalties to the recorded information, so they have to be those
/// of the fit, at its strengths and in its units, whatever the fit's own curvature is.
#[test]
fn the_expected_information_has_the_penalties_of_the_fit_4667() {
    let mut rng = StdRng::seed_from_u64(4667);
    let covariate = Uniform::new(0.0_f64, 1.0).expect("an interval");
    let noise = StudentT::new(2.0_f64).expect("degrees of freedom");
    let rows = (0..80).map(|row| {
        let x = covariate.sample(&mut rng);
        [x, f64::from(row % 8), 40.0 * x + 12.0 * noise.sample(&mut rng)]
    });
    let data = EncodedDataset::from_rows(["x", "g", "y"], rows);
    for formula in ["y ~ s(x) + group(g)", "y ~ s(x, shape=monotone_increasing) + group(g)"] {
        let config = FitConfig { family: Some("student-t".to_string()), ..FitConfig::default() };
        let fit = match fit_from_formula(formula, &data, &config) {
            Ok(FitResult::Standard(result)) => result.fit,
            Ok(_) => panic!("{formula}: expected a standard fit"),
            Err(error) => panic!("{formula}: {error}"),
        };
        let working = fit.artifacts.working_model.as_ref().expect("a working model");
        let expected = working.expected.as_ref().expect("an expected information");
        let observed = fit.inference.as_ref().and_then(|inference| inference.weighted_gram.as_ref());
        let own = fit.penalized_hessian().expect("a curvature") - observed.expect("a Gram");
        let recorded = &expected.penalized - &expected.gram;
        let largest = own.iter().fold(0.0_f64, |largest, entry| largest.max(entry.abs()));
        assert!(largest > 0.0, "{formula}: no penalty");
        for ((place, own), recorded) in own.indexed_iter().zip(&recorded) {
            assert!(
                (own - recorded).abs() <= 1e-8 * largest,
                "{formula}, {place:?}: the fit has {own:e}, the record {recorded:e}"
            );
        }
    }
}
