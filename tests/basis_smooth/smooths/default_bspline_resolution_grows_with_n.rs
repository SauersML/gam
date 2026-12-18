//! The default `s(x)` starts from a small basis and widens it while the data ask for more.
//! It once stopped at twelve functions for any number of rows, so its error on a wave was
//! 0.134 at a thousand rows and at a hundred thousand.

use crate::common::{config, dataset, noisy_curve};
use gam::matrix::LinearOperator;
use gam::{FitResult, fit_from_formula_with_notes};
use std::f64::consts::TAU;

/// The error of the fit, the columns of its basis and its degrees of freedom.
fn fit(n: usize, seed: u64, truth: fn(f64) -> f64) -> (f64, usize, f64) {
    let [x, y] = noisy_curve(n, seed, 0.3, truth);
    let data = dataset(&[("x", &x), ("y", &y)]);
    let outcome = fit_from_formula_with_notes("y ~ s(x)", &data, &config("gaussian"));
    let outcome = outcome.expect("a fit");
    let FitResult::Standard(fit) = &outcome.result else {
        panic!("not the standard fit");
    };
    for note in outcome.inference_notes.iter() {
        let told = note.contains("basis adequacy") || note.contains("internal knots");
        assert!(!told, "{n} rows: the default basis needs a note: {note}");
    }
    let fitted = fit.design.design.apply(&fit.fit.beta);
    let squares = x.iter().zip(&fitted).map(|(&x, value)| (value - truth(x)).powi(2));
    let error = (squares.sum::<f64>() / n as f64).sqrt();
    assert_eq!(fit.basis_adequacy.len(), 1, "one smooth has one row");
    let row = &fit.basis_adequacy[0];
    (error, row.basis_dim, row.edf.expect("an edf"))
}

#[test]
fn the_error_of_the_default_smooth_falls_with_the_number_of_rows() {
    let fits = [1_000, 4_000, 16_000].map(|n| fit(n, 919, |x| (4.0 * TAU * x).sin()));
    assert!(fits.iter().all(|fit| fit.1 > 11), "a basis did not grow: {fits:?}");
    assert!(fits[0].0 > fits[1].0 && fits[1].0 > fits[2].0, "the errors are {fits:?}");
    assert!(fits[2].0 < 0.03, "the error at 16,000 rows is {}", fits[2].0);
}

/// One sample can keep a little curvature, and about one line in four keeps more than half a
/// degree of freedom, so this looks at the median of 25: of five samples it is too high in one
/// draw of eleven. The basis keeps its first size: two free functions and the cube root of the
/// rows, less one for the intercept (#3331).
#[test]
fn the_default_smooth_of_a_line_or_of_noise_stays_small() {
    let truths: [(f64, f64, fn(f64) -> f64); 2] =
        [(0.0, 1.0, |_| 0.0), (1.0, 0.5, |x| 2.0 * x - 1.0)];
    for (expected, limit, truth) in truths {
        let fits: Vec<_> = (1..=25).map(|seed| fit(4_000, seed, truth)).collect();
        assert!(fits.iter().all(|fit| fit.1 == 17), "a basis grew: {fits:?}");
        let mut edf: Vec<f64> = fits.iter().map(|fit| fit.2).collect();
        edf.sort_by(f64::total_cmp);
        let gap = (edf[12] - expected).abs();
        assert!(gap < limit, "the degrees of freedom are {edf:?}, not {expected}");
    }
}
