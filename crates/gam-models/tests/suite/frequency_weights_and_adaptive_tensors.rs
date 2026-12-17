//! Two properties of the standard workflow's resolution loop.
//!
//! A Poisson prior weight is a frequency: `w` on a row is exactly `w`
//! replicated rows, so the weighted fit and the fit of the replicated rows must
//! reach the same basis and the same curve. The loop's pilot used to be sized
//! from the raw row count, so the two started (and ended) at different bases
//! and disagreed by 8e-4 relative.
//!
//! A formula-default tensor `te(x0, x1)` is grown on its own REML evidence like
//! every other default smooth, margin by margin. At its fixed provisioned size
//! it saturated on `x0·sin(x1)` (R² 0.982, recovery error 0.26 against a noise
//! sd of 0.1) while flagging its own lack of fit.

use csv::StringRecord;
use gam_data::{EncodedDataset, encode_recordswith_inferred_schema};
use gam_linalg::matrix::LinearOperator;
use gam_models::fit_orchestration::{
    FitConfig, FitResult, fit_from_formula, fit_from_formula_with_notes,
};
use gam_terms::smooth::build_term_collection_design;
use ndarray::Array2;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal, Poisson, Uniform};

fn dataset(names: &[&str], rows: &[Vec<f64>]) -> EncodedDataset {
    let headers = names.iter().map(|s| s.to_string()).collect();
    let records: Vec<StringRecord> = rows
        .iter()
        .map(|r| StringRecord::from(r.iter().map(|v| v.to_string()).collect::<Vec<_>>()))
        .collect();
    encode_recordswith_inferred_schema(headers, records).expect("encode")
}

/// The fitted linear predictor of a standard fit at `rows` (one column per
/// dataset column, in the dataset's order).
fn eta_at(fit: &FitResult, rows: &Array2<f64>) -> Vec<f64> {
    let FitResult::Standard(fit) = fit else {
        panic!("expected a standard fit");
    };
    build_term_collection_design(rows.view(), &fit.resolvedspec)
        .expect("design at the evaluation rows")
        .design
        .apply(&fit.fit.beta)
        .to_vec()
}

#[test]
fn poisson_integer_weights_fit_the_replicated_rows() {
    let mut rng = StdRng::seed_from_u64(7);
    let ux = Uniform::new(0.0, 1.0).unwrap();
    let n = 300;
    let mut weighted = Vec::with_capacity(n);
    let mut replicated = Vec::new();
    for i in 0..n {
        let x: f64 = ux.sample(&mut rng);
        let rate = (0.5 + (6.0 * x).sin()).exp();
        let y: f64 = Poisson::new(rate).unwrap().sample(&mut rng);
        let w = (i % 3 + 1) as f64;
        weighted.push(vec![x, y, w]);
        for _ in 0..(i % 3 + 1) {
            replicated.push(vec![x, y]);
        }
    }
    let poisson = |weight_column: Option<&str>| FitConfig {
        family: Some("poisson".to_string()),
        weight_column: weight_column.map(str::to_string),
        ..FitConfig::default()
    };
    let by_weight = fit_from_formula(
        "y ~ s(x)",
        &dataset(&["x", "y", "w"], &weighted),
        &poisson(Some("w")),
    )
    .expect("weighted Poisson fit");
    let by_rows = fit_from_formula(
        "y ~ s(x)",
        &dataset(&["x", "y"], &replicated),
        &poisson(None),
    )
    .expect("replicated Poisson fit");
    let grid = 50;
    let at = |cols: usize| {
        Array2::from_shape_fn((grid, cols), |(i, j)| {
            if j == 0 {
                0.02 + 0.96 * i as f64 / (grid - 1) as f64
            } else {
                0.0
            }
        })
    };
    let mu_weight = eta_at(&by_weight, &at(3));
    let mu_rows = eta_at(&by_rows, &at(2));
    for (i, (a, b)) in mu_weight.iter().zip(&mu_rows).enumerate() {
        let relative = (a.exp() - b.exp()).abs() / b.exp();
        assert!(
            relative <= 1e-4,
            "grid point {i}: weighted mean {} vs replicated {} (relative {relative:.2e})",
            a.exp(),
            b.exp()
        );
    }
}

const TENSOR_NOISE_SD: f64 = 0.1;

fn line_times_sine(x0: f64, x1: f64) -> f64 {
    x0 * x1.sin()
}

/// The error and the number of coefficients of the default `te(x0, x1)` fitted to `n` rows of
/// `surface`, with a line that says what the fit ended on.
fn tensor_error(n: usize, seed: u64, surface: fn(f64, f64) -> f64) -> (f64, usize, String) {
    let mut rng = StdRng::seed_from_u64(seed);
    let ux = Uniform::new(-5.0, 5.0).expect("a range");
    let noise = Normal::new(0.0, TENSOR_NOISE_SD).expect("a noise scale");
    let mut rows = Vec::with_capacity(n);
    let mut truth = Vec::with_capacity(n);
    for _ in 0..n {
        let x0: f64 = ux.sample(&mut rng);
        let x1: f64 = ux.sample(&mut rng);
        let f = surface(x0, x1);
        truth.push(f);
        rows.push(vec![x0, x1, f + noise.sample(&mut rng)]);
    }
    let data = dataset(&["x0", "x1", "y"], &rows);
    let outcome = fit_from_formula_with_notes(
        "y ~ te(x0, x1)",
        &data,
        &FitConfig {
            family: Some("gaussian".to_string()),
            ..FitConfig::default()
        },
    )
    .expect("default tensor fit");
    let fit = outcome.result;
    let FitResult::Standard(standard) = &fit else {
        panic!("expected a standard fit");
    };
    let width = standard.design.smooth.terms[0].coeff_range.len();
    let certificate = standard.fit.artifacts.criterion_certificate.as_ref();
    let certificate = certificate.expect("a fit that chose its smoothing parameters");
    let fitted = eta_at(&fit, &data.values.to_owned());
    let rmse = (fitted
        .iter()
        .zip(&truth)
        .map(|(f, t)| (f - t).powi(2))
        .sum::<f64>()
        / n as f64)
        .sqrt();
    let ended_on = format!(
        "{n} rows, seed {seed}: RMSE {rmse:.4}, width {width}, {:?}, {:?}, advisories {:?}",
        certificate.criterion_error, certificate.stationarity, outcome.inference_notes.advisories
    );
    eprintln!("{ended_on}");
    (rmse, width, ended_on)
}

/// A resolved surface estimates the mean far more precisely than one observation's noise; a
/// saturated basis leaves bias of the signal's order. The surface is a line in `x0`, so only
/// `x1` gets a finer basis: both margins at 16 intervals would take 289 coefficients.
#[test]
fn default_tensor_grows_until_it_resolves_the_interaction() {
    let (rmse, width, ended_on) = tensor_error(3000, 0, line_times_sine);
    assert!(rmse < 0.5 * TENSOR_NOISE_SD, "{ended_on}");
    assert!(width < 150, "{ended_on}");
}

/// The surface is a line in `x0`, so the criterion is best with an infinite penalty on the bends
/// along `x0`. In some data sets the first, coarse fit is certified at that limit, and its
/// certificate said nothing about how good its criterion is: there the basis never grew.
///
/// Noise can pay for one finer step along `x0` as well, which takes 9 · 17 − 1 = 152
/// coefficients. Both margins at 16 intervals take 17 · 17 − 1 = 288, and the surface needs no
/// such basis.
#[test]
fn a_default_tensor_grows_past_a_penalty_at_its_limit() {
    let coarse: Vec<String> = (0..16)
        .map(|seed| tensor_error(800, seed, line_times_sine))
        .filter(|(rmse, width, _)| *rmse >= 0.5 * TENSOR_NOISE_SD || *width >= 288)
        .map(|(.., ended_on)| ended_on)
        .collect();
    assert!(coarse.is_empty(), "{}", coarse.join("\n"));
}

/// A wave across both covariates is flat along neither, but a finer basis along one of them alone
/// carries none of it. The refit of both together comes last, and only when the residuals show
/// structure, so this is the surface it is there for.
#[test]
fn a_default_tensor_resolves_a_ridge_across_both_covariates() {
    let (rmse, _, ended_on) = tensor_error(800, 0, |x0, x1| (1.5 * (x0 + x1)).sin());
    assert!(rmse < 0.5 * TENSOR_NOISE_SD, "{ended_on}");
}
