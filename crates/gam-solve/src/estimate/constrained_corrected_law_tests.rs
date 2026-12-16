//! The smoothing-corrected law of a constrained fit.

use super::*;
use crate::constrained_posterior::{
    ConePosteriorMomentDecline, ConePropernessEvidence, ConstrainedPosteriorGeometry,
};
use gam_problem::LinearInequalityConstraints;
use ndarray::{Array1, Array2, array};

/// A one-sided bound `β₀ ≥ 0` on a two-coefficient posterior.
fn pinning_constraints() -> LinearInequalityConstraints {
    LinearInequalityConstraints::new(array![[1.0_f64, 0.0]], array![0.0_f64])
        .expect("a 1x2 inequality system with a matching bound is well formed")
}

/// The law of a Gaussian under [`pinning_constraints`].
fn pinned(
    covariance: &Array2<f64>,
    mode: Array1<f64>,
    center: Array1<f64>,
) -> ConstrainedPosteriorGeometry {
    let constraints = pinning_constraints();
    let normals = covariance.dot(&constraints.a.t());
    ConstrainedPosteriorGeometry::new(constraints, mode, center, normals).expect("the moments")
}

fn conditional_covariance() -> Array2<f64> {
    array![[4.0e-2_f64, 6.0e-3], [6.0e-3, 9.0e-2]]
}

fn smoothing_increment() -> Array2<f64> {
    array![[1.0e-3_f64, 1.0e-3], [1.0e-3, 5.0e-3]]
}

/// A posterior whose moments were declined has no Gaussian, so it has no corrected law
/// either: the optimizer publishes that covariance as it does the conditional one.
#[test]
fn a_declined_posterior_has_no_corrected_law_2705() {
    let geometry = ConstrainedPosteriorGeometry::with_decline(
        pinning_constraints(),
        array![0.0_f64, 0.5],
        ConePosteriorMomentDecline {
            ambient_precision_failure: "probe: the ambient route declined".to_string(),
            properness: ConePropernessEvidence::CertificationFailed {
                reason: "probe: properness was not certified".to_string(),
            },
            active_rows: Vec::new(),
            boundary_approximation_refusal: None,
        },
    );
    let refusal = geometry
        .smoothing_corrected(&conditional_covariance(), &smoothing_increment())
        .expect_err("a declined posterior has no Gaussian");
    assert!(refusal.contains("moments were declined"), "{refusal}");
}

/// A constraint too far away to matter leaves the correction as it is, so a fit with a slack
/// constraint publishes the corrected covariance of the fit without it.
#[test]
fn a_slack_constraint_leaves_the_corrected_covariance_alone() {
    let geometry = pinned(&conditional_covariance(), array![40.0, 0.5], array![40.0, 0.5]);
    let (ambient, law) = geometry
        .smoothing_corrected(&conditional_covariance(), &smoothing_increment())
        .expect("available moments");
    assert_eq!(ambient, &conditional_covariance() + &smoothing_increment());
    assert_eq!(law.covariance(&ambient), Ok(ambient));
}

/// Beside an active bound the corrected law agrees with the average over the smoothing parameter.
///
/// `β₀ ≥ 0` has no penalty and is held by its bound. Ten coefficients of precision `4 + e^ρ` are
/// coupled with it equally, so it sees only their common direction `β₁`; the other nine directions
/// enter the weight of `ρ` alone, through their squared score. Given `ρ` the posterior is a
/// Gaussian moved to its nearest feasible point, and the weight of `ρ` is that of the fit without
/// the bound, so the average over `ρ` is a one-dimensional sum.
#[test]
fn the_corrected_law_is_the_average_over_log_lambda_beside_an_active_bound() {
    const GROUPS: f64 = 10.0;
    const OTHER_SQUARED_SCORE: f64 = 80.0;
    let coupling = -0.8 * 40.0_f64.sqrt();
    let score = array![-9.0, 9.0];
    let at = |rho: f64| {
        let shrunk = 4.0 + rho.exp();
        let determinant = 10.0 * shrunk - coupling * coupling;
        let covariance = array![[shrunk, -coupling], [-coupling, 10.0]] / determinant;
        let center = covariance.dot(&score);
        let log_weight = 0.5
            * (GROUPS * rho - determinant.ln() - (GROUPS - 1.0) * shrunk.ln()
                + score.dot(&center)
                + OTHER_SQUARED_SCORE / shrunk);
        (covariance, center, log_weight)
    };
    let law_at = |rho: f64| {
        let (covariance, center, _) = at(rho);
        let held = f64::max(center[0], 0.0);
        let along = covariance[[1, 0]] / covariance[[0, 0]];
        let mode = array![held, center[1] + along * (held - center[0])];
        (pinned(&covariance, mode, center), covariance)
    };
    let first_moments = |ambient: &Array2<f64>, law: &ConstrainedPosteriorGeometry| {
        let mean = law.posterior_mean().expect("available moments")[0];
        let covariance = law.covariance(ambient).expect("a covariance");
        (mean, covariance[[0, 0]])
    };

    let step = 0.05;
    let grid: Vec<f64> = (0..=320).map(|index| -6.0 + step * f64::from(index)).collect();
    let log_weights: Vec<f64> = grid.iter().map(|&rho| at(rho).2).collect();
    let top = (1..grid.len() - 1)
        .max_by(|&a, &b| log_weights[a].total_cmp(&log_weights[b]))
        .expect("a grid");
    let (mut total, mut mean, mut square) = (0.0, 0.0, 0.0);
    for (&rho, log_weight) in grid.iter().zip(&log_weights) {
        let (law, covariance) = law_at(rho);
        let (node_mean, node_variance) = first_moments(&covariance, &law);
        let weight = (log_weight - log_weights[top]).exp();
        total += weight;
        mean += weight * node_mean;
        square += weight * (node_variance + node_mean * node_mean);
    }
    mean /= total;
    let deviation = (square / total - mean * mean).sqrt();

    // `J = −λ·Σ·(0, c₁)` and the variance of `ρ` from the curvature of its weight.
    let (law, covariance) = law_at(grid[top]);
    let center = law.unconstrained_center().expect("available moments");
    assert!(center[0] < 0.0, "the bound holds the mode: {center}");
    let variance_of_rho = -step * step
        / (log_weights[top - 1] - 2.0 * log_weights[top] + log_weights[top + 1]);
    let response = &covariance.column(1) * (-grid[top].exp() * center[1]);
    let correction = Array2::from_shape_fn((2, 2), |(row, col)| {
        response[row] * response[col] * variance_of_rho
    });
    let (ambient, corrected) =
        law.smoothing_corrected(&covariance, &correction).expect("available moments");
    let (corrected_mean, corrected_variance) = first_moments(&ambient, &corrected);
    let shift = (corrected_mean - mean) / deviation;
    let ratio = corrected_variance.sqrt() / deviation;
    assert!(shift.abs() < 0.15, "the mean is off by {shift} standard deviations");
    assert!((ratio - 1.0).abs() < 0.1, "the standard deviation is {ratio} times the exact one");
    let conditional = first_moments(&covariance, &law).1.sqrt() / deviation;
    assert!(conditional < 0.9, "the correction must matter here to be tested: {conditional}");
}

/// The published correction and Hessian give back the published covariance: a parametric
/// covariate far from zero is centred and scaled for the solve, and the corrected law moves back
/// with its columns.
#[test]
fn a_fit_publishes_the_corrected_law_of_its_own_columns() {
    let n = 60;
    let x = Array2::from_shape_fn((n, 4), |(i, j)| {
        let t = (i as f64 + 0.5) / n as f64;
        [1.0, 40.0 + 5.0 * (11.0 * t).sin(), t - 0.5, (6.0 * t).cos()][j]
    });
    let y = Array1::from_shape_fn(n, |i| {
        0.3 * x[[i, 1]] + 0.1 * x[[i, 2]] + 0.7 * x[[i, 3]] + 0.5 * ((i * i) as f64).sin()
    });
    let options = FitOptions {
        compute_inference: true,
        max_iter: 200,
        tol: 1e-10,
        nullspace_dims: vec![0],
        linear_constraints: Some(
            LinearInequalityConstraints::new(array![[0.0, 0.0, 1.0, 0.0]], array![0.0])
                .expect("one bound on one coefficient"),
        ),
        ..FitOptions::default()
    };
    let fit = fit_gamwith_heuristic_log_lambdas(
        x,
        y.view(),
        Array1::ones(n).view(),
        Array1::zeros(n).view(),
        &[BlockwisePenalty::new(2..4, Array2::eye(2))],
        None,
        LikelihoodSpec::gaussian_identity(),
        &options,
    )
    .expect("a bounded Gaussian fit");
    let geometry = fit.geometry.as_ref().expect("a constrained fit keeps its geometry");
    let posterior = geometry.constrained_posterior.as_ref().expect("a constrained posterior");
    let hessian = geometry.penalized_hessian.as_array();
    let scale = fit.coefficient_covariance_scale().expect("a profiled scale");
    let conditional = hessian
        .cholesky(faer::Side::Lower)
        .expect("a positive definite Hessian")
        .solve_mat(&Array2::eye(4))
        * scale;
    let (ambient, law) = posterior
        .smoothing_corrected(
            &conditional,
            fit.smoothing_correction().expect("one smoothing parameter was searched"),
        )
        .expect("the corrected law");
    let rebuilt = law.covariance(&ambient).expect("a covariance");
    let published = fit.covariance_corrected.as_ref().expect("a corrected covariance");
    for ((i, j), &value) in published.indexed_iter() {
        let unit = (published[[i, i]] * published[[j, j]]).sqrt();
        assert!((value - rebuilt[[i, j]]).abs() <= 1e-6 * unit, "({i}, {j}): {rebuilt} for {published}");
    }
}
