//! Fits of a few rows, and of data that break one assumption each. A refusal that names what is
//! wrong with the data is a good answer to most of them. A panic, a number that is not finite and
//! a search that fails never are.

use crate::common::{config, dataset, eta_at, fit_standard, grid, numbers, table};
use gam::families::fit_orchestration::WorkflowError;
use gam::test_support::reference::rmse;
use gam::test_support::rng::TestRng;
use gam::{ErrorCategory, FitConfig, FitResult, StandardFitResult, fit_from_formula};
use std::f64::consts::TAU;

const MODELS: [(&str, &str); 12] = [
    ("s(x)", "gaussian"),
    ("matern(x)", "gaussian"),
    ("duchon(x)", "gaussian"),
    ("s(x)", "poisson"),
    ("s(x)", "binomial"),
    ("s(x)", "gamma"),
    ("x", "gaussian"),
    ("x + z", "gaussian"),
    ("x + s(z)", "gaussian"),
    ("x + s(z)", "poisson"),
    ("s(x) + s(z)", "gaussian"),
    ("te(x, z)", "gaussian"),
];

const SIZES: [usize; 4] = [8, 12, 20, 40];

#[derive(Clone, Copy, Debug, PartialEq)]
enum Defect {
    None,
    ConstantColumn,
    EqualColumns,
    HalfTied,
}

/// The covariates `x` and `z` and the response `y`.
fn sample(family: &str, defect: Defect, two: bool, n: usize, seed: u64) -> [Vec<f64>; 3] {
    let mut rng = TestRng::new(seed);
    let [mut x, mut z] = [0, 1].map(|_| (0..n).map(|_| rng.unit()).collect::<Vec<f64>>());
    match defect {
        Defect::None => {}
        Defect::ConstantColumn => (if two { &mut z } else { &mut x }).fill(0.5),
        Defect::EqualColumns => z.clone_from(&x),
        Defect::HalfTied => x[..n / 2].fill(0.3),
    }
    let mut draw = |x: &f64| {
        let mean = 0.6 * (TAU * x).sin() + 0.4 * x;
        match family {
            "poisson" => (mean.exp() + rng.unit()).floor(),
            "binomial" => f64::from(rng.unit() < 1.0 / (1.0 + (-mean).exp())),
            "gamma" => (mean + 0.1 * rng.normal()).exp(),
            _ => mean + 0.1 * rng.normal(),
        }
    };
    let y = x.iter().map(&mut draw).collect();
    [x, z, y]
}

fn fit(terms: &str, family: &str, [x, z, y]: &[Vec<f64>; 3]) -> Result<FitResult, WorkflowError> {
    let data = dataset(&[("x", x), ("z", z), ("y", y)]);
    fit_from_formula(&format!("y ~ {terms}"), &data, &config(family))
}

/// What is wrong with the fit, if anything is.
fn fault(fit: &StandardFitResult, [x, z, _]: &[Vec<f64>; 3]) -> Option<String> {
    let result = &fit.fit;
    let finite = |values: &[f64]| values.iter().all(|value| value.is_finite());
    let beta = result.beta.to_vec();
    if !finite(&beta) || !finite(&eta_at(fit, 3, &[(0, x), (1, z)])) {
        return Some(format!("the coefficients or the fitted values: {beta:?}"));
    }
    // A fit through every point has no residual scale and no value of the criterion.
    let exact = result.dispersion().is_some_and(|dispersion| dispersion.is_zero_estimate());
    let criterion = result.reml_score();
    if !criterion.map_or(exact, f64::is_finite) || !result.log_likelihood.is_finite() {
        return Some(format!("the criterion {criterion:?} or {}", result.log_likelihood));
    }
    let edf = result.edf_total().unwrap_or(0.0);
    if !(-1e-6..beta.len() as f64 + 1e-3).contains(&edf) {
        return Some(format!("{edf} degrees of freedom for {} coefficients", beta.len()));
    }
    let errors = result.beta_standard_errors().map_or(vec![], |errors| errors.to_vec());
    let bad = errors.iter().any(|error| !(error.is_finite() && *error >= 0.0));
    bad.then(|| format!("the standard errors {errors:?}"))
}

fn same(one: &StandardFitResult, other: &FitResult) -> bool {
    let FitResult::Standard(other) = other else {
        return false;
    };
    let (one, other) = (&one.fit.beta, &other.fit.beta);
    one.len() == other.len() && one.iter().zip(other).all(|(a, b)| (a - b).abs() < 1e-6)
}

/// Forty rows without a defect must be fitted. Fewer rows or a defect may be refused, but only for
/// a reason in the data or in what the formula asks of them. Each model must be fitted at least
/// once, and a second fit of the same rows must be the first one.
#[test]
fn small_fits_are_finite_and_repeatable() {
    let mut faults = Vec::new();
    for (terms, family) in MODELS {
        let two = terms.contains('z');
        let mut fitted = 0;
        for defect in
            [Defect::None, Defect::ConstantColumn, Defect::EqualColumns, Defect::HalfTied]
        {
            if defect == Defect::EqualColumns && !two {
                continue;
            }
            for (n, seed) in SIZES.into_iter().flat_map(|n| [(n, 1), (n, 7)]) {
                let what = format!("{family} y ~ {terms}, {n} rows, {defect:?}, seed {seed}");
                eprintln!("{what}");
                let columns = sample(family, defect, two, n, seed);
                let one = match fit(terms, family, &columns) {
                    Ok(FitResult::Standard(one)) => one,
                    Ok(_) => {
                        faults.push(format!("{what}: not the standard fit"));
                        continue;
                    }
                    Err(error) => {
                        let category = error.error_category();
                        let reason = [ErrorCategory::Data, ErrorCategory::Formula];
                        if !reason.contains(&category) || (n == 40 && defect == Defect::None) {
                            faults.push(format!("{what}: refused, {category:?}, {error}"));
                        }
                        continue;
                    }
                };
                fitted += 1;
                faults.extend(fault(&one, &columns).map(|why| format!("{what}: {why}")));
                if !fit(terms, family, &columns).is_ok_and(|again| same(&one, &again)) {
                    faults.push(format!("{what}: the second fit is another one"));
                }
            }
        }
        if fitted == 0 {
            faults.push(format!("{family} y ~ {terms}: never fitted"));
        }
    }
    assert!(faults.is_empty(), "{} faults:\n{}", faults.len(), faults.join("\n"));
}

/// One response was a degenerate binomial one if no family was named, and one `x` a constant
/// covariate otherwise. Rows without weight do not count.
#[test]
fn a_single_row_is_refused_as_too_few_rows() {
    let row = dataset(&[("x", &[0.5]), ("y", &[1.0])]);
    let y = [0.0, 1.0, 0.0, 1.0];
    let counted = dataset(&[("x", &grid(4)), ("y", &y), ("w", &[1.0, 0.0, 0.0, 0.0])]);
    let weighted = FitConfig { weight_column: Some("w".to_string()), ..FitConfig::default() };
    let spread = FitConfig { noise_formula: Some("s(x)".to_string()), ..config("gaussian") };
    let mut cases = vec![(&counted, weighted), (&row, spread), (&row, FitConfig::default())];
    cases.extend(["binomial", "gaussian", "poisson"].map(|family| (&row, config(family))));
    for (data, config) in cases {
        let what = format!("{:?}, {} rows", config.family, data.values.nrows());
        let error = fit_from_formula("y ~ s(x)", data, &config).err();
        let error = error.unwrap_or_else(|| panic!("{what}: fitted")).to_string();
        assert!(error.contains("too few rows"), "{what}: {error}");
    }
}

/// Twenty functions of 12 rows, and a product of two default bases on 15.
#[test]
fn a_basis_larger_than_the_data_recovers_the_truth() {
    let mut rng = TestRng::new(2);
    let x = grid(12);
    let wave: Vec<f64> = x.iter().map(|x| (6.0 * x).sin()).collect();
    let [a, b] = [0, 1].map(|_| (0..15).map(|_| rng.unit()).collect::<Vec<f64>>());
    let plane: Vec<f64> = a.iter().zip(&b).map(|(a, b)| a + b).collect();
    for (terms, x, z, truth) in [("s(x, k=20)", &x, &x, &wave), ("te(x, z)", &a, &b, &plane)] {
        let y: Vec<f64> = truth.iter().map(|truth| truth + 0.1 * rng.normal()).collect();
        let data = dataset(&[("x", x), ("z", z), ("y", &y)]);
        let fit = fit_standard(&format!("y ~ {terms}"), &data, &config("gaussian"));
        let error = rmse(&fit.design.design.dot(&fit.fit.beta).to_vec(), truth);
        assert!(error < 0.15, "{terms}: the error is {error}");
        let edf = fit.fit.edf_total().expect("the degrees of freedom");
        assert!(edf < y.len() as f64 - 0.5, "{terms}: {edf} for {} rows", y.len());
    }
}

/// A P-spline of four functions on two values of `x`. The bend it penalizes has no data, and the
/// first table was refused for a singular Hessian, the second for a variance of -7e52.
#[test]
fn a_p_spline_on_two_values_gives_the_two_means() {
    let x: Vec<f64> = (0..8).map(|i| f64::from(i % 2)).collect();
    for seed in [240, 241] {
        let mut rng = TestRng::new(seed);
        let y: Vec<f64> = x.iter().map(|x| 0.4 * x + 0.1 * rng.normal()).collect();
        let data = dataset(&[("x", &x), ("y", &y)]);
        let fit = fit_standard("y ~ s(x, bs='ps', k=5)", &data, &config("gaussian"));
        let fitted = fit.design.design.dot(&fit.fit.beta);
        for (value, truth) in [0.0, 0.4].into_iter().enumerate() {
            let miss = (fitted[value] - truth).abs();
            assert!(miss < 0.15, "seed {seed}: the mean at {value} is off by {miss}");
        }
    }
}

/// A cubic regression spline has one function per value, and was refused if it was asked for
/// more functions than there are values (#1541, #1542). The default basis was once larger. On two
/// values it is a line, which has no roughness and, without the double penalty, no penalty at all.
#[test]
fn smooths_over_few_values_recover_the_mean_at_each() {
    let mut rng = TestRng::new(1541);
    let x: Vec<f64> = (0..900).map(|i| f64::from(i % 3)).collect();
    let two: Vec<f64> = x.iter().map(|x| x.min(1.0)).collect();
    let sign: Vec<f64> = (0..900).map(|i| if i % 2 == 0 { 1.0 } else { -1.0 }).collect();
    let group = sign.iter().map(|&s| if s > 0.0 { "a" } else { "b" }.to_string()).collect();
    let mean = |x: f64| [0.0, 2.0, -1.0][x as usize];
    let mut draw = |mean: f64| mean + 0.3 * rng.normal();
    let y: Vec<f64> = x.iter().map(|&x| draw(mean(x))).collect();
    let mirrored: Vec<f64> = x.iter().zip(&sign).map(|(&x, sign)| draw(sign * mean(x))).collect();
    let step: Vec<f64> = two.iter().map(|two| draw(0.8 * two)).collect();
    let columns = [&x, &two, &y, &mirrored, &step].map(|values| numbers(values));
    let [x_text, two_text, y, mirrored, step] = columns;
    let data = table(&[
        ("x", x_text),
        ("two", two_text),
        ("g", group),
        ("y", y),
        ("mirrored", mirrored),
        ("step", step),
    ]);
    let cases: [(&str, &dyn Fn(usize) -> f64); 9] = [
        ("y ~ s(x)", &|i| mean(x[i])),
        ("y ~ s(x, bs='cr')", &|i| mean(x[i])),
        ("y ~ s(x, bs='cr', k=10)", &|i| mean(x[i])),
        ("mirrored ~ s(x, g, bs='sz')", &|i| sign[i] * mean(x[i])),
        ("mirrored ~ s(x, g, bs='sz', k=10)", &|i| sign[i] * mean(x[i])),
        ("mirrored ~ fs(x, g)", &|i| sign[i] * mean(x[i])),
        ("step ~ s(two, bs='cr', k=10)", &|i| 0.8 * two[i]),
        ("step ~ s(two, bs='cr')", &|i| 0.8 * two[i]),
        ("step ~ s(two, bs='cr', double_penalty=false)", &|i| 0.8 * two[i]),
    ];
    for (formula, truth) in cases {
        let fit = fit_standard(formula, &data, &config("gaussian"));
        let fitted = fit.design.design.dot(&fit.fit.beta);
        let miss = (0..900).fold(0.0, |worst: f64, i| worst.max((fitted[i] - truth(i)).abs()));
        eprintln!("{formula}: {miss:.3}");
        let columns = fit.design.design.ncols();
        assert!(!formula.starts_with("y ~") || columns <= 3, "{formula} has {columns} columns");
        assert!(miss < 0.12, "{formula} misses a mean by {miss}");
    }
}

#[test]
fn hard_binomial_fits_are_finite_or_refused() {
    let logistic = |eta: f64| 1.0 / (1.0 + (-eta).exp());
    let cases: [(&str, &str, &dyn Fn(f64) -> f64); 5] = [
        ("perfect separation", "x", &|x| if x > 0.5 { 1.0 } else { 0.0 }),
        ("two equal covariates", "x + z", &|x| logistic(x - 0.5)),
        ("almost no events for small x", "s(x, bs='tps', k=8)", &|x| {
            if x > 0.85 { 0.6 } else { 0.002 }
        }),
        ("a constant covariate", "x + one", &|x| logistic(0.8 * x - 0.4)),
        ("four waves in six functions", "s(x, bs='tps', k=6)", &|x| {
            logistic(3.0 * (4.0 * TAU * x).sin())
        }),
    ];
    let mut fitted = Vec::new();
    for (name, terms, probability) in cases {
        let mut rng = TestRng::new(5);
        let x: Vec<f64> = (0..400).map(|i| (f64::from(i) + 0.5) / 400.0).collect();
        let y: Vec<f64> = x.iter().map(|&x| f64::from(rng.unit() < probability(x))).collect();
        let data = dataset(&[("x", &x), ("z", &x), ("one", &[1.0; 400]), ("y", &y)]);
        match fit_from_formula(&format!("y ~ {terms}"), &data, &config("binomial")) {
            Ok(FitResult::Standard(fit)) => {
                assert!(fit.fit.beta.iter().all(|v| v.is_finite()), "{name}: {}", fit.fit.beta);
                fitted.push(name);
            }
            Ok(_) => panic!("{name}: another kind of fit"),
            Err(error) => eprintln!("{name}: {error}"),
        }
    }
    eprintln!("fitted: {fitted:?}");
    assert!(!fitted.is_empty(), "nothing was fitted");
}

/// The smooth of a level with one row, or with all its rows at one `x`, has no function that the
/// column of the level does not have. What rounding leaves of it was taken for one, and the
/// model was refused.
#[test]
fn a_level_at_a_single_place_has_no_curve() {
    let mut rng = TestRng::new(3);
    let truth = |level: usize, x: f64| (level as f64 + 1.0) * (TAU * x).sin();
    for rows in [1, 10] {
        let places: Vec<(usize, f64)> = (0..80 + rows)
            .map(|i| if i < 80 { (i / 40, (i % 40) as f64 / 39.0) } else { (2, 0.3) })
            .collect();
        let y: Vec<f64> =
            places.iter().map(|&(level, x)| truth(level, x) + 0.1 * rng.normal()).collect();
        let x: Vec<f64> = places.iter().map(|&(_, x)| x).collect();
        let level = places.iter().map(|(level, _)| format!("level{level}")).collect();
        let data = table(&[("x", numbers(&x)), ("g", level), ("y", numbers(&y))]);
        let fit = fit_standard("y ~ g + s(x, by=g)", &data, &config("gaussian"));
        let errors = fit.fit.beta_standard_errors_corrected().expect("standard errors");
        assert!(errors.iter().all(|error| error.is_finite()), "{rows} rows: {errors}");
        assert!(fit.fit.edf_total().is_some_and(f64::is_finite), "{rows} rows");
        let points = grid(19);
        // The curve of the level that `row` has.
        let curve = |row: usize| {
            let level = vec![data.values[[row, 1]]; points.len()];
            eta_at(&fit, 3, &[(0, &points), (1, &level)])
        };
        let single = curve(80);
        let mean = y[80..].iter().sum::<f64>() / rows as f64;
        for value in &single {
            assert!((value - single[0]).abs() < 1e-9, "{rows} rows: {single:?} is not flat");
            assert!((value - mean).abs() < 0.1, "{rows} rows: {value}, but their mean is {mean}");
        }
        for level in [0, 1] {
            let wanted: Vec<f64> = points.iter().map(|&x| truth(level, x)).collect();
            let error = rmse(&curve(40 * level), &wanted);
            assert!(error < 0.1, "beside {rows} rows level {level} is off by {error}");
        }
    }
}
