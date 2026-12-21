use super::*;
use crate::inference::model_payload_builders::fit_formula_to_payload;
use gam_test_support::rng::TestRng;

const CR_CAP: &str = "cubic regression spline reduced from k=8 to k=5";

fn expectile_config(levels: &[f64]) -> FitConfig {
    FitConfig {
        family: Some("expectile".to_string()),
        expectile_tau: Some(levels.to_vec()),
        ..FitConfig::default()
    }
}

/// The expectile drivers materialize their own inner Gaussian design, and
/// what that materialization reports describes the fitted model. A capped
/// `k` must reach the library caller and the saved payload alike, as it
/// does for every other family (#1543).
#[test]
fn expectile_fits_report_the_inner_materialization_advisories() {
    // Five distinct covariate values cap the smooth.
    let mut rng = TestRng::new(1543);
    let rows = (0..200).map(|i| {
        let x = f64::from(i % 5) / 4.0;
        [x, (3.0 * x).sin() + (0.3 + 0.6 * x) * rng.normal()]
    });
    let data = Dataset::from_rows(["x", "y"], rows);
    let formula = "y ~ s(x, bs='cr', k=8)";
    for levels in [&[0.5][..], &[0.25, 0.75]] {
        let config = expectile_config(levels);
        let library = fit_from_formula_with_notes(formula, &data, &config)
            .expect("expectile fit")
            .inference_notes
            .advisories;
        let payload = fit_formula_to_payload(formula.to_string(), &data, &config)
            .expect("expectile payload")
            .inference_notes;
        for (route, notes) in [("library", library), ("payload", payload)] {
            assert!(
                notes.iter().any(|note| note.contains(CR_CAP)),
                "{route}, levels {levels:?}: {notes:?}"
            );
        }
    }
}

/// A one-level expectile fit is a standard fit, so the library and the
/// saved payload must reach it through the same adaptive-resolution loop
/// and land on the same basis and coefficients (#4062).
#[test]
fn single_level_expectile_payload_matches_the_library_fit() {
    // `s(x1, x2)` is a radial smooth whose adaptive start is smaller than its whole basis.
    let mut rng = TestRng::new(4062);
    let rows = (0..200).map(|_| {
        let (x1, x2) = (rng.unit(), rng.unit());
        [x1, x2, (3.0 * x1).sin() * (2.0 * x2).cos() + 0.3 * rng.normal()]
    });
    let data = Dataset::from_rows(["x1", "x2", "z"], rows);
    let formula = "z ~ s(x1, x2)";
    let config = expectile_config(&[0.5]);
    let library = fit_from_formula_with_notes(formula, &data, &config)
        .expect("library expectile fit");
    let FitResult::Standard(library) = library.result else {
        panic!("a one-level expectile fit is a standard fit");
    };
    let payload = fit_formula_to_payload(formula.to_string(), &data, &config)
        .expect("expectile payload");
    let saved = payload
        .fit_result
        .as_ref()
        .expect("standard expectile payload carries its fit result");
    assert_eq!(
        saved.beta.len(),
        library.fit.beta.len(),
        "Python / CLI --out and the library must fit the same expectile basis"
    );
    for (saved_coef, library_coef) in saved.beta.iter().zip(library.fit.beta.iter()) {
        assert!(
            (saved_coef - library_coef).abs() <= 1e-4 * (1.0 + library_coef.abs()),
            "coefficients differ between front ends: {saved_coef} vs {library_coef}"
        );
    }
}
