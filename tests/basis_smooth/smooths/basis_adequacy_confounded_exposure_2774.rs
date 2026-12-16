//! A certified fit can have too few basis functions for its data, and then it says so (#2774).

use crate::common::{config, dataset, fit_standard};
use gam::test_support::rng::TestRng;
use gam::{FitResult, StandardFitResult, fit_from_formula_with_notes};
use gam_math::special::logistic;
use std::f64::consts::{PI, SQRT_2};

/// The fit of an outcome with a rate of about 10 % that depends on some of 16 covariates, and
/// whether it came with a warning. The exposure goes with the covariates and has no effect of
/// its own. 17 of the 24 columns of the smooth are for a linear function.
fn fit(effect: fn(&[f64]) -> f64) -> (StandardFitResult, bool) {
    let mut rng = TestRng::new(20_260_820);
    let mut names = vec!["y".to_string(), "dosage".to_string()];
    names.extend((1..=16).map(|j| format!("pc{j}")));
    let mut columns: Vec<Vec<f64>> = vec![Vec::new(); 18];
    for _ in 0..50_000 {
        let z: Vec<f64> = (0..16).map(|_| rng.normal()).collect();
        let share = logistic(-0.7 + 0.75 * z[0] - 0.55 * z[1] + 0.25 * z[2]);
        columns[0].push(f64::from(rng.unit() < logistic(effect(&z) - 2.4)));
        columns[1].push(f64::from(rng.unit() < share) + f64::from(rng.unit() < share));
        for (j, z) in z.iter().enumerate() {
            columns[j + 2].push(z * 3.0 * 0.15_f64.powf(j as f64 / 15.0));
        }
    }
    let named: Vec<(&str, &[f64])> =
        names.iter().zip(&columns).map(|(name, values)| (&name[..], &values[..])).collect();
    let formula = format!("y ~ dosage + duchon({}, centers=24)", names[2..].join(", "));
    let fitted = fit_from_formula_with_notes(&formula, &dataset(&named), &config("binomial"))
        .expect("a fit");
    let warned =
        fitted.inference_notes.advisories.iter().any(|note| note.contains("basis adequacy"));
    match fitted.result {
        FitResult::Standard(fit) => (fit, warned),
        _ => panic!("not a standard fit"),
    }
}

/// With 3,000 rows this lack of fit is not visible. With these it is beyond doubt.
#[test]
fn a_certified_fit_with_too_few_functions_warns_2774() {
    let (fit, warned) = fit(|z| {
        let (u, v) = ((z[0] + z[1]) / SQRT_2, (z[0] - z[1]) / SQRT_2);
        0.70 * (1.6 * u).sin() + 0.38 * (v * v - 1.0)
    });
    let evidence = fit.fit.convergence_evidence();
    assert!(evidence.outer_certificate().is_none_or(|certificate| certificate.certifies()));
    let [row] = &fit.basis_adequacy[..] else {
        panic!("{} rows for one smooth", fit.basis_adequacy.len());
    };
    assert_eq!(row.provenance.label(), "radial_enrichment");
    // The centering takes a column. The penalties together leave no direction free, not even
    // the linear ones.
    assert_eq!((row.basis_dim, row.nullspace_dim), (23, 0));
    assert!(row.enrichment_rank.is_some_and(|rank| rank > 23), "{:?}", row.enrichment_rank);
    assert!(row.p_value.is_some_and(|p| p < 1e-8), "the p-value is {:?}", row.p_value);
    assert!(warned);
}

/// More functions could not improve the fit of a linear truth.
#[test]
fn a_basis_that_holds_the_truth_gives_no_warning_2774() {
    let (fit, warned) = fit(|z| 0.6 * z[0] - 0.4 * z[1] + 0.3 * z[2]);
    let row = &fit.basis_adequacy[0];
    assert_eq!(row.provenance.label(), "radial_enrichment");
    assert!(row.p_value.is_some_and(|p| p > 1e-3), "the p-value is {:?}", row.p_value);
    assert!(!warned);
}

/// Fifteen waves are too many for each of these bases. They are tested against four times as many
/// functions, but the degrees of freedom of the test once fell from 8 to 3 on the way from 10 to
/// 16, and the largest basis was called adequate.
#[test]
fn a_larger_basis_is_tested_with_more_degrees_of_freedom() {
    let mut rng = TestRng::new(101);
    let x: Vec<f64> = (0..4000).map(|_| rng.unit()).collect();
    let y: Vec<f64> = x.iter().map(|x| (30.0 * PI * x).sin() + 0.1 * rng.normal()).collect();
    let data = dataset(&[("x", &x), ("y", &y)]);
    let mut before = 0;
    for k in [10, 12, 14, 16] {
        let fit = fit_standard(&format!("y ~ s(x, k={k})"), &data, &config("gaussian"));
        let row = &fit.basis_adequacy[0];
        let (freedom, p) = (row.enrichment_rank.expect("the degrees of freedom"), row.p_value);
        eprintln!("k = {k}: {freedom} of {:?}, p = {p:?}", row.enrichment_dim);
        assert_eq!(row.provenance.label(), "radial_enrichment");
        assert!(freedom >= before.max(row.basis_dim), "k = {k}: {freedom} after {before}");
        assert!(p.is_some_and(|p| p < 1e-3), "k = {k}: the p-value is {p:?}");
        before = freedom;
    }
}
