//! Bounds whose multipliers hold a mode, not its curvature (gam#4638). Before the cut the Gaussian is
//! then far wider than the law that is left, and the integration rule states its error against that
//! wider spread. So its moments are compared here with integrals that do not come from the rule.
//!
//! Everything is in units of `1/μ`: `F = Σe + ½eᵀXe` on `e ≥ 0`.

use super::*;
use gam_linalg::faer_ndarray::FaerCholesky;
use ndarray::array;

const MULTIPLIERS: [f64; 3] = [2.0, 3.0, 5.0];

/// Means and covariance of the density `e^{−energy}` on `[0, end]^d`, by Simpson's rule.
fn integral(d: usize, end: f64, steps: usize, energy: impl Fn(&[f64]) -> f64) -> (Array1<f64>, Array2<f64>) {
    let weight = |k: usize| if k == 0 || k == steps { 1.0 } else if k % 2 == 1 { 4.0 } else { 2.0 };
    let (mut mass, mut first, mut second) = (0.0, Array1::<f64>::zeros(d), Array2::<f64>::zeros((d, d)));
    let mut at = vec![0_usize; d];
    let mut e = vec![0.0; d];
    for cell in 0..(steps + 1).pow(d as u32) {
        let mut rest = cell;
        for axis in 0..d {
            at[axis] = rest % (steps + 1);
            rest /= steps + 1;
            e[axis] = end * at[axis] as f64 / steps as f64;
        }
        let density = at.iter().map(|&k| weight(k)).product::<f64>() * (-energy(&e)).exp();
        mass += density;
        for i in 0..d {
            first[i] += density * e[i];
            for j in 0..d {
                second[[i, j]] += density * e[i] * e[j];
            }
        }
    }
    first /= mass;
    let covariance = Array2::from_shape_fn((d, d), |(i, j)| second[[i, j]] / mass - first[i] * first[j]);
    (first, covariance)
}

fn energy(x: &Array2<f64>, e: &[f64]) -> f64 {
    let quadratic: f64 = x.indexed_iter().map(|((i, j), &value)| value * e[i] * e[j]).sum();
    e.iter().sum::<f64>() + 0.5 * quadratic
}

/// The curvature the posterior has where the fit's own is `own`, and the moments it reports.
fn reported(own: &Array2<f64>) -> (Array2<f64>, Array1<f64>, Array2<f64>) {
    let d = own.nrows();
    let multipliers = Array1::from_iter(MULTIPLIERS[..d].iter().copied());
    let units = |m: &Array2<f64>, power: i32| {
        Array2::from_shape_fn((d, d), |(i, j)| m[[i, j]] * (multipliers[i] * multipliers[j]).powi(power))
    };
    let (rows, zero) = (Array2::<f64>::eye(d), Array1::<f64>::zeros(d));
    let precision = raised_precision(&rows, &zero, &zero, &multipliers, &units(own, 1))
        .expect("the multipliers hold every row")
        .map_or_else(|| units(own, 1), |raised| raised.precision);
    let ambient = precision
        .cholesky(faer::Side::Lower)
        .expect("the law has a positive definite precision")
        .solve_mat(&Array2::<f64>::eye(d));
    let center = -ambient.dot(&multipliers);
    let constraints = LinearInequalityConstraints::new(rows, zero.clone()).expect("one bound for each coordinate");
    let correction = constrained_posterior_correction_from_covariance(&ambient, &center, &constraints)
        .expect("the moments exist");
    let law = ConstrainedPosteriorGeometry::with_moments(constraints, zero, center, correction);
    let mean = &law.posterior_mean().expect("a mean") * &multipliers;
    let covariance = units(&law.covariance(&ambient).expect("a covariance"), 1);
    (units(&precision, -1), mean, covariance)
}

/// The largest relative error of a mean, of a spread, and of a correlation.
fn errors(got: (&Array1<f64>, &Array2<f64>), exact: (&Array1<f64>, &Array2<f64>)) -> [f64; 3] {
    let d = exact.0.len();
    let mut worst = [0.0_f64; 3];
    for i in 0..d {
        let (spread, own) = (got.1[[i, i]].sqrt(), exact.1[[i, i]].sqrt());
        worst[0] = worst[0].max((got.0[i] / exact.0[i] - 1.0).abs());
        worst[1] = worst[1].max((spread / own - 1.0).abs());
        for j in 0..i {
            let scale = (exact.1[[i, i]] * exact.1[[j, j]]).sqrt();
            worst[2] = worst[2].max(((got.1[[i, j]] - exact.1[[i, j]]) / scale).abs());
        }
    }
    worst
}

fn check(cases: &[(&str, Array2<f64>)]) {
    let mut red = Vec::new();
    for (name, own) in cases {
        let (x, mean, covariance) = reported(own);
        let d = x.nrows();
        let steps = if d == 3 { 160 } else { 800 };
        let exact = integral(d, 40.0, steps, |e| energy(&x, e));
        let worst = errors((&mean, &covariance), (&exact.0, &exact.1));
        println!("{name}: errors of mean, spread and correlation {worst:.5?}; mean {mean:.5}, exact {:.5}", exact.0);
        println!("  covariance {covariance:.5?}, exact {:.5?}", exact.1);
        // The rule's accuracy is one of the spread before the cut; against the narrower one that is
        // left, the same error is several times as large.
        let bar = 5.0 * ORTHANT_MOMENT_RELATIVE_TOLERANCE;
        // Where a correlation is not negative, its error moves the spread of a sum of two such
        // coefficients by at most half of itself; for a strongly negative one it is more.
        if !(worst[0] <= bar && worst[1] <= bar && worst[2] <= 2.0 * bar) {
            red.push((*name, worst));
        }
    }
    assert!(red.is_empty(), "off in the mean, the spread or the correlation: {red:?}");
}

#[test]
fn the_moments_of_a_held_mode_are_those_of_its_law_4638() {
    check(&[
        ("two bounds held, one of normal curvature, independent", array![[-0.1, 0.0, 0.0], [0.0, -0.2, 0.0], [0.0, 0.0, 1.0]]),
        ("two bounds held, one of normal curvature, coupled", array![[-0.1, 0.3, 0.2], [0.3, -0.2, -0.1], [0.2, -0.1, 1.0]]),
        ("three bounds held", array![[-0.1, 0.0, 0.0], [0.0, -0.2, 0.0], [0.0, 0.0, -0.3]]),
        ("two bounds held together", array![[-0.2, 0.5], [0.5, 0.3]]),
    ]);
}

/// A bound with a large multiplier and a curvature that is positive, so nothing is raised.
#[test]
fn the_moments_beside_a_large_multiplier_are_those_of_the_law() {
    check(&[
        ("a curvature of 1e-6 beside one of 1, independent", array![[1e-6, 0.0], [0.0, 1.0]]),
        ("a curvature of 1e-6 beside one of 1, coupled", array![[1e-6, 5e-4], [5e-4, 1.0]]),
        ("a curvature of 1e-6 alone", array![[1e-6]]),
    ]);
}

/// The law of a held mode against the posterior it stands for, whose curvature is negative at the
/// bound and turns positive further out. To first order the law's spread is short by three times that
/// curvature, 0.18 here. It is 0.31, because the density has a long flat tail before it falls again.
#[test]
fn a_held_mode_is_close_to_the_posterior_it_stands_for_4638() {
    for own in [array![[-0.06]], array![[-0.06, 0.03], [0.03, 0.04]]] {
        let d = own.nrows();
        let (_, mean, covariance) = reported(&own);
        let exact = integral(d, 60.0, 1200, |e| energy(&own, e) + 1e-5 * e.iter().map(|t| t.powi(4)).sum::<f64>());
        println!("{d} bound(s): mean {mean:.4}, exact {:.4}; covariance {covariance:.4?}, exact {:.4?}", exact.0, exact.1);
        let spread = |m: &Array2<f64>| m[[0, 0]].sqrt();
        assert!(spread(&covariance) < spread(&exact.1), "the law leaves out what widens the posterior");
        let worst = errors((&mean, &covariance), (&exact.0, &exact.1));
        assert!(worst[0] <= 0.2 && worst[1] <= 0.35, "errors of mean, spread and correlation {worst:.3?}");
    }
}
