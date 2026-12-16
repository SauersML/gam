//! A response without noise that the smooth can follow is fitted, not refused.

use csv::StringRecord;
use gam_data::encode_recordswith_inferred_schema;
use gam_linalg::matrix::LinearOperator;
use gam_models::fit_orchestration::{FitConfig, FitResult, fit_from_formula};
use gam_terms::smooth::build_term_collection_design;

/// Fits `formula` to `rows`, whose last column is `y`. Returns the root mean squared error over the
/// standard deviation of `y`.
fn relative_error(formula: &str, headers: &[&str], rows: &[Vec<f64>]) -> Result<f64, String> {
    let records = rows
        .iter()
        .map(|row| StringRecord::from(row.iter().map(f64::to_string).collect::<Vec<_>>()))
        .collect();
    let headers = headers.iter().map(|header| header.to_string()).collect();
    let data = encode_recordswith_inferred_schema(headers, records).expect("encode the rows");
    let config = FitConfig { family: Some("gaussian".to_string()), ..FitConfig::default() };
    let result = match fit_from_formula(formula, &data, &config) {
        Ok(FitResult::Standard(result)) => result,
        Ok(_) => return Err("not a standard fit".to_string()),
        Err(error) => return Err(error.to_string()),
    };
    let design = build_term_collection_design(data.values.view(), &result.resolvedspec)
        .expect("rebuild the design")
        .design;
    let fitted = design.apply(&result.fit.beta);
    let y: Vec<f64> = rows.iter().map(|row| *row.last().expect("y")).collect();
    let mean = y.iter().sum::<f64>() / y.len() as f64;
    let spread: f64 = y.iter().map(|value| (value - mean).powi(2)).sum();
    let missed: f64 = fitted.iter().zip(&y).map(|(fit, value)| (fit - value).powi(2)).sum();
    let error = (missed / spread).sqrt();
    eprintln!(
        "{formula}: relative error {error:.3e}, EDF {:?}, {} outer iterations, lambdas {:?}",
        result.fit.edf_total(),
        result.fit.outer_iterations,
        result.fit.lambdas.to_vec()
    );
    Ok(error)
}

#[test]
fn a_response_without_noise_is_fitted() {
    let globe: Vec<Vec<f64>> = (0..160)
        .map(|i| {
            let (lat, lon) = (-75.0 + 4.0 * (i / 4) as f64, -90.0 + 90.0 * (i % 4) as f64);
            vec![lat, lon, 1.0 + 0.3 * lat.to_radians().sin()]
        })
        .collect();
    // Points without a pattern, from two irrational steps.
    let points: Vec<(f64, f64)> = (0..400)
        .map(|i| {
            let step = |size: f64| (0.5 + size * i as f64).fract();
            (step(0.754_877_666_246_693), step(0.569_840_290_998_053))
        })
        .collect();
    let plane: Vec<Vec<f64>> = points.iter().map(|&(x, z)| vec![x, z, 1.0 + 2.0 * x - z]).collect();
    let square: Vec<Vec<f64>> = points.iter().map(|&(x, _)| vec![x, x * x]).collect();
    let line: Vec<Vec<f64>> = points.iter().map(|&(x, _)| vec![x, 1.0 + 2.0 * x]).collect();

    let (on_globe, in_plane, on_axis) = (["lat", "lon", "y"], ["x", "z", "y"], ["x", "y"]);
    let cases: [(&str, &[&str], &[Vec<f64>]); 11] = [
        ("y ~ sphere(lat, lon, method=harmonic, max_degree=4)", &on_globe, &globe),
        ("y ~ sphere(lat, lon, k=10)", &on_globe, &globe),
        ("y ~ s(x) + s(z)", &in_plane, &plane),
        ("y ~ x + s(z)", &in_plane, &plane),
        ("y ~ s(x, z)", &in_plane, &plane),
        ("y ~ te(x, z)", &in_plane, &plane),
        ("y ~ matern(x, z)", &in_plane, &plane),
        ("y ~ duchon(x, z)", &in_plane, &plane),
        ("y ~ s(x)", &on_axis, &square),
        ("y ~ s(x, bs=ps)", &on_axis, &square),
        ("y ~ s(x)", &on_axis, &line),
    ];
    let mut failures = Vec::new();
    for (formula, headers, rows) in cases {
        match relative_error(formula, headers, rows) {
            Ok(error) if error < 0.05 => {}
            Ok(error) => failures.push(format!("{formula}: relative error {error:.3e}")),
            Err(refusal) => failures.push(format!("{formula}: {refusal}")),
        }
    }
    assert!(failures.is_empty(), "{} of 11 failed:\n{}", failures.len(), failures.join("\n"));
}
