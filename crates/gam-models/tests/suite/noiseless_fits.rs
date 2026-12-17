//! A response without noise that the smooth can follow is fitted, not refused.

use csv::StringRecord;
use gam_data::encode_recordswith_inferred_schema;
use gam_linalg::matrix::LinearOperator;
use gam_models::fit_orchestration::{FitConfig, FitResult, StandardFitResult, fit_from_formula};
use gam_terms::smooth::build_term_collection_design;

/// Fits `formula` to `rows`, whose last column is `y`. Returns the fit and its fitted values.
fn fit_of(
    formula: &str,
    headers: &[&str],
    rows: &[Vec<f64>],
) -> Result<(StandardFitResult, Vec<f64>), String> {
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
    eprintln!(
        "{formula}: EDF {:?}, {} outer iterations, lambdas {:?}",
        result.fit.edf_total(),
        result.fit.outer_iterations,
        result.fit.lambdas.to_vec()
    );
    let fitted = design.apply(&result.fit.beta).to_vec();
    Ok((result, fitted))
}

/// The fitted values of [`fit_of`].
fn fitted(formula: &str, headers: &[&str], rows: &[Vec<f64>]) -> Result<Vec<f64>, String> {
    fit_of(formula, headers, rows).map(|(_, fitted)| fitted)
}

/// The error of [`missed_share`] that the fit of `formula` makes.
fn relative_error(formula: &str, headers: &[&str], rows: &[Vec<f64>]) -> Result<f64, String> {
    let error = missed_share(&fitted(formula, headers, rows)?, rows);
    eprintln!("{formula}: relative error {error:.3e}");
    Ok(error)
}

/// The root mean squared error of `fitted` over the standard deviation of `y`, the last column.
fn missed_share(fitted: &[f64], rows: &[Vec<f64>]) -> f64 {
    let y: Vec<f64> = rows.iter().map(|row| *row.last().expect("y")).collect();
    let mean = y.iter().sum::<f64>() / y.len() as f64;
    let spread: f64 = y.iter().map(|value| (value - mean).powi(2)).sum();
    let missed: f64 = fitted.iter().zip(&y).map(|(fit, value)| (fit - value).powi(2)).sum();
    (missed / spread).sqrt()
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
    let flat: Vec<Vec<f64>> = points.iter().map(|&(x, z)| vec![x, z, 1.0 + 2.0 * x]).collect();
    let flat_beside_two: Vec<Vec<f64>> = points
        .iter()
        .enumerate()
        .map(|(i, &(x, z))| vec![x, z, (0.5 + 0.324_717_957_244_746 * i as f64).fract(), 1.0 + 2.0 * x])
        .collect();
    let square: Vec<Vec<f64>> = points.iter().map(|&(x, _)| vec![x, x * x]).collect();
    let line: Vec<Vec<f64>> = points.iter().map(|&(x, _)| vec![x, 1.0 + 2.0 * x]).collect();

    let (on_globe, in_plane, on_axis) = (["lat", "lon", "y"], ["x", "z", "y"], ["x", "y"]);
    let cases: [(&str, &[&str], &[Vec<f64>]); 13] = [
        ("y ~ sphere(lat, lon, method=harmonic, max_degree=4)", &on_globe, &globe),
        ("y ~ sphere(lat, lon, k=10)", &on_globe, &globe),
        ("y ~ s(x) + s(z)", &in_plane, &plane),
        ("y ~ x + s(z)", &in_plane, &plane),
        ("y ~ x + s(z)", &in_plane, &flat),
        ("y ~ x + matern(z, w)", &["x", "z", "w", "y"], &flat_beside_two),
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
        // The criterion takes a residual below 1e-4 of the spread for exact. Only this Matérn smooth
        // cannot follow its response so closely: its basis has no plane.
        let limit = if formula == "y ~ matern(x, z)" { 3.0e-3 } else { 1.0e-4 };
        match relative_error(formula, headers, rows) {
            Ok(error) if error < limit => {}
            Ok(error) => failures.push(format!("{formula}: relative error {error:.3e}, limit {limit:e}")),
            Err(refusal) => failures.push(format!("{formula}: {refusal}")),
        }
    }
    assert!(failures.is_empty(), "{} of 13 failed:\n{}", failures.len(), failures.join("\n"));
}

/// The smooth finds the same wave, whatever the slope of the linear term beside it. The second
/// smooth also has its length scale chosen. It has a coordinate more than the wave, and misses it
/// by 0.067 without a slope too.
#[test]
fn a_steep_linear_term_leaves_the_smooth_beside_it_alone() {
    let cases = [("y ~ x + s(z)", 0.01), ("y ~ x + matern(z, w)", 0.08)]
        .into_iter()
        .flat_map(|(formula, limit)| {
            [0.0, 1.0e3, 1.0e4, 1.0e5, 1.0e6].map(|slope| (formula, limit, slope))
        });
    let mut failures = Vec::new();
    for (formula, limit, slope) in cases {
        let truth = |x: f64, z: f64| slope * x + (std::f64::consts::TAU * z).sin();
        let rows: Vec<Vec<f64>> = (0..200)
            .map(|i| {
                let step = |size: f64| (0.5 + size * i as f64).fract();
                let (x, z) = (step(0.754_877_666_246_693), step(0.569_840_290_998_053));
                let noise = 0.1 * ((i * 7919 % 101) as f64 / 50.0 - 1.0);
                vec![x, z, step(0.324_717_957_244_746), truth(x, z) + noise]
            })
            .collect();
        let fitted = match fitted(formula, &["x", "z", "w", "y"], &rows) {
            Ok(fitted) => fitted,
            Err(refusal) => {
                failures.push(format!("{formula}, slope {slope:e}: {refusal}"));
                continue;
            }
        };
        let missed: f64 = fitted.iter().zip(&rows).map(|(fit, row)| (fit - truth(row[0], row[1])).powi(2)).sum();
        let error = (missed / rows.len() as f64).sqrt();
        println!("{formula}, slope {slope:e}: error {error:.3e} against the true curve");
        if error >= limit {
            failures.push(format!("{formula}, slope {slope:e}: error {error:.3e}, limit {limit}"));
        }
    }
    assert!(failures.is_empty(), "the wave has 0.7 and the noise 0.06:\n{}", failures.join("\n"));
}

/// `bc=anchored` makes the curve flat at both ends, and this one rises at 1 there. What is missed
/// lies in the outermost knot spans and shrinks with the cube of their width, so that every larger
/// basis is better. The fit still ends at the first size that misses less than a thousandth of the
/// curve's spread: half as many columns miss more.
#[test]
fn a_curve_against_its_fixed_ends_does_not_grow_the_basis_for_ever() {
    let rows: Vec<Vec<f64>> = (0..4000)
        .map(|i| {
            let x = f64::from(i) / 3999.0;
            vec![x, x * (1.0 - x) * (1.0 + 0.5 * (std::f64::consts::PI * x).sin())]
        })
        .collect();
    let headers = ["x", "y"];
    let (result, fitted) = fit_of("y ~ s(x, bc=anchored)", &headers, &rows).expect("a fit");
    let (columns, error) = (result.fit.beta.len(), missed_share(&fitted, &rows));
    let half = format!("y ~ s(x, bc=anchored, k={})", columns / 2);
    let half = relative_error(&half, &headers, &rows).expect("a fit of half the size");
    assert!(error <= 1.0e-3 && half > 1.0e-3, "{columns} columns miss {error:e}, half {half:e}");
}

/// A line is best fitted with a kernel far longer than the one the search starts at, and the weakest
/// smoothing that the data still decide moves by several e-folds on the way. The search ended where
/// that limit had been at its start, up to 14 above the criterion of a longer kernel, and was called
/// certified. Such an end is refused by name.
#[test]
fn a_learned_length_scale_is_as_good_as_a_given_one_or_refused() {
    let mut failures = Vec::new();
    for noise in [0.0, 1.0e-3, 1.0e-2, 1.0e-1] {
        let rows: Vec<Vec<f64>> = (0..200)
            .map(|i| {
                let x = 2.0 * f64::from(i) / 199.0;
                vec![x, 0.5 + 1.25 * x + noise * (f64::from(i * 7919 % 101) / 50.0 - 1.0)]
            })
            .collect();
        let criterion = |formula: &str| {
            let (result, _) = fit_of(formula, &["x", "y"], &rows)?;
            Ok::<f64, String>(result.fit.reml_score().expect("a criterion"))
        };
        let given = [1.0, 3.0, 5.0, 7.0, 10.0, 20.0].map(|length: f64| {
            let value = criterion(&format!("y ~ matern(x, length_scale={length})"));
            println!("noise {noise}, length {length}: {value:?}");
            value.unwrap_or(f64::INFINITY)
        });
        let best = given.into_iter().fold(f64::INFINITY, f64::min);
        match criterion("y ~ matern(x)") {
            // Half a unit is a likelihood ratio that no data tell apart.
            Ok(learned) if learned <= best + 0.5 => println!("noise {noise}, learned: {learned}"),
            Ok(learned) => failures.push(format!("noise {noise}: learned {learned}, given {best}")),
            Err(refusal) if refusal.contains("past which the criterion still falls") => {
                println!("noise {noise}, refused: {refusal}");
            }
            Err(refusal) => failures.push(format!("noise {noise}: {refusal}")),
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
