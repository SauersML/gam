//! #3331: adaptive basis growth compares two fits' REML/LAML evidence only
//! through the error bar each fit certifies for its own criterion value. A
//! fit whose outer certificate carries no such bar can never grow, so every
//! standard family the formula workflow grows must certify one at its
//! converged optimum.

use csv::StringRecord;
use gam_data::{EncodedDataset, encode_recordswith_inferred_schema};
use gam_linalg::matrix::LinearOperator;
use gam_models::fit_orchestration::{FitConfig, FitResult, StandardFitResult, fit_from_formula};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Gamma, Normal, Poisson, Uniform};
use std::f64::consts::PI;

fn dataset(x: &[f64], y: &[f64]) -> EncodedDataset {
    let headers = vec!["y".to_string(), "x".to_string()];
    let records: Vec<StringRecord> = x
        .iter()
        .zip(y)
        .map(|(x, y)| StringRecord::from(vec![y.to_string(), x.to_string()]))
        .collect();
    encode_recordswith_inferred_schema(headers, records).expect("encode")
}

fn standard_fit(formula: &str, family: &str, data: &EncodedDataset) -> StandardFitResult {
    let config = FitConfig {
        family: Some(family.to_string()),
        ..FitConfig::default()
    };
    let FitResult::Standard(fit) = fit_from_formula(formula, data, &config)
        .unwrap_or_else(|e| panic!("{family} {formula} must fit, got: {e}"))
    else {
        panic!("expected a standard fit for {family}");
    };
    fit
}

fn certified_error(family: &str, data: &EncodedDataset) {
    let fit = standard_fit("y ~ s(x)", family, data);
    let certificate = fit
        .fit
        .artifacts
        .criterion_certificate
        .as_ref()
        .unwrap_or_else(|| panic!("{family}: the converged fit carries no outer certificate"));
    let error = certificate.criterion_error.unwrap_or_else(|| {
        panic!("{family}: the outer certificate carries no criterion error bar, so growth is impossible")
    });
    assert!(
        error.decrease_left.is_finite() && error.decrease_left >= 0.0,
        "{family}: decrease bound {error:?}"
    );
    assert!(
        error.value_band.is_finite() && error.value_band >= 0.0,
        "{family}: value band {error:?}"
    );
}

fn covariate(n: usize, rng: &mut StdRng) -> Vec<f64> {
    let unit = Uniform::new(0.0, 1.0).expect("unit");
    (0..n).map(|_| unit.sample(rng)).collect()
}

fn signal(x: f64) -> f64 {
    (2.0 * PI * 2.0 * x).sin()
}

#[test]
fn gaussian_fit_certifies_its_criterion_error() {
    let mut rng = StdRng::seed_from_u64(3331);
    let x = covariate(400, &mut rng);
    let noise = Normal::new(0.0, 0.3).expect("noise");
    let y: Vec<f64> = x.iter().map(|&x| signal(x) + noise.sample(&mut rng)).collect();
    certified_error("gaussian", &dataset(&x, &y));
}

#[test]
fn binomial_fit_certifies_its_criterion_error() {
    let mut rng = StdRng::seed_from_u64(3332);
    let x = covariate(600, &mut rng);
    let unit = Uniform::new(0.0, 1.0).expect("unit");
    let y: Vec<f64> = x
        .iter()
        .map(|&x| {
            let p = 1.0 / (1.0 + (-2.0 * signal(x)).exp());
            f64::from(u8::from(unit.sample(&mut rng) < p))
        })
        .collect();
    certified_error("binomial", &dataset(&x, &y));
}

#[test]
fn poisson_fit_certifies_its_criterion_error() {
    let mut rng = StdRng::seed_from_u64(3333);
    let x = covariate(400, &mut rng);
    let y: Vec<f64> = x
        .iter()
        .map(|&x| {
            Poisson::new((1.0 + signal(x)).exp())
                .expect("rate")
                .sample(&mut rng)
        })
        .collect();
    certified_error("poisson", &dataset(&x, &y));
}

/// #4595: growth ends where the next size is the same curve, long before its
/// evidence stops rising, and returns there what a request for that size
/// returns.
#[test]
fn growth_ends_where_the_next_size_is_the_same_curve() {
    let mut rng = StdRng::seed_from_u64(4595);
    let x = covariate(1500, &mut rng);
    let unit = Uniform::new(0.0, 1.0).expect("unit");
    let y: Vec<f64> = x
        .iter()
        .map(|&x| {
            let p = 1.0 / (1.0 + (-2.0 * (2.0 * PI * 6.0 * x).sin()).exp());
            f64::from(u8::from(unit.sample(&mut rng) < p))
        })
        .collect();
    let data = dataset(&x, &y);
    let width = |fit: &StandardFitResult| fit.design.smooth.terms[0].coeff_range.len();
    let sized = |columns: usize| {
        let fit = standard_fit(&format!("y ~ s(x, k={})", columns + 1), "binomial", &data);
        assert_eq!(width(&fit), columns);
        fit
    };
    let grown = standard_fit("y ~ s(x)", "binomial", &data);
    let columns = width(&grown);
    let curve = |fit: &StandardFitResult| fit.design.design.apply(&fit.fit.beta);
    let moved = |other: &StandardFitResult| {
        let (from, to) = (curve(&grown), curve(other));
        let sum: f64 = from
            .iter()
            .zip(&to)
            .map(|(from, to)| (to - from).powi(2) * 0.25 / (0.5 * to).cosh().powi(2))
            .sum();
        sum / other.fit.edf_total().expect("degrees of freedom")
    };
    let same = moved(&sized(columns));
    assert!(same < 1e-6, "a request for {columns} columns is another curve: {same:e}");
    // The chain takes k internal knots to 2k + 1.
    let next = moved(&sized(2 * columns - 2));
    assert!(next < 0.02, "growth ended at {columns} columns, {next} short of the next size");
    assert!(columns < 100, "growth went on to {columns} columns");
}

/// Neither the starting size nor the next can carry this tone, so a loop that
/// asks only whether the next size gains something returns a flat line. The
/// size is chosen over every size the rows identify.
#[test]
fn a_tone_beyond_the_next_size_is_resolved() {
    let mut rng = StdRng::seed_from_u64(4595);
    let x = covariate(1000, &mut rng);
    let noise = Uniform::new(-1.0, 1.0).expect("noise");
    let truth: Vec<f64> = x.iter().map(|&x| (2.0 * PI * 30.0 * x).sin()).collect();
    let y: Vec<f64> = truth.iter().map(|truth| truth + noise.sample(&mut rng)).collect();
    let grown = standard_fit("y ~ s(x)", "gaussian", &dataset(&x, &y));
    let fitted = grown.design.design.apply(&grown.fit.beta);
    let error = fitted.iter().zip(&truth).map(|(fit, truth)| (fit - truth).powi(2)).sum::<f64>();
    let rmse = (error / truth.len() as f64).sqrt();
    let columns = grown.design.smooth.terms[0].coeff_range.len();
    assert!(rmse < 0.3, "{columns} columns leave an error of {rmse}; the tone's own size is 0.71");
}

/// The first fit misses this tone, and its estimated dispersion then holds the
/// tone's power. Read as a known scale it would make the tone look like noise.
#[test]
fn a_gamma_tone_is_not_taken_for_its_own_dispersion() {
    let mut rng = StdRng::seed_from_u64(4595);
    let x = covariate(400, &mut rng);
    let truth: Vec<f64> = x.iter().map(|&x| (2.0 * PI * 40.0 * x).sin()).collect();
    let noise = Gamma::new(100.0, 0.01).expect("noise of mean one");
    let y: Vec<f64> = truth.iter().map(|truth| truth.exp() * noise.sample(&mut rng)).collect();
    let grown = standard_fit("y ~ s(x)", "gamma", &dataset(&x, &y));
    let fitted = grown.design.design.apply(&grown.fit.beta);
    let error = fitted.iter().zip(&truth).map(|(fit, truth)| (fit - truth).powi(2)).sum::<f64>();
    let rmse = (error / truth.len() as f64).sqrt();
    let columns = grown.design.smooth.terms[0].coeff_range.len();
    assert!(rmse < 0.3, "{columns} columns leave an error of {rmse}; the tone's own size is 0.71");
}
