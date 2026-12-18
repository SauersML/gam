//! The corrected covariance `Vp = Vb + J·V_ρ·Jᵀ` beside a constraint (#2705). It is truncated at
//! itself: with the truncation of `Vb` a coordinate that the constraint holds was left with its
//! entry of `Vp − Vb` alone, which has either sign.

use super::*;
use crate::constrained_posterior::{
    ConePosteriorMomentDecline, ConePropernessEvidence, ConstrainedPosteriorCorrection,
    ConstrainedPosteriorGeometry, constrained_posterior_correction_from_covariance,
};
use gam_problem::LinearInequalityConstraints;
use ndarray::{Array1, Array2, array};

/// A one-sided bound `β₀ ≥ 0` on a two-coefficient posterior.
fn pinning_constraints() -> LinearInequalityConstraints {
    LinearInequalityConstraints::new(array![[1.0_f64, 0.0]], array![0.0_f64])
        .expect("one row and its bound")
}

fn conditional_covariance() -> Array2<f64> {
    array![[4.0e-2_f64, 6.0e-3], [6.0e-3, 9.0e-2]]
}

/// `Vp − Vb`, negative on the coordinate that the bound holds.
fn smoothing_increment() -> Array2<f64> {
    array![[-3.0e-9_f64, 1.0e-9], [1.0e-9, 5.0e-3]]
}

/// A coordinate far outside its bound loses all of its variance. The moments are known to `1e-3`
/// of it, so more may be taken than is there. By two units in the last place, `Σ − GΔGᵀ` rounds to
/// a negative variance, and the same covariance as a sum of two squares does not. The other
/// coordinate keeps what it does not share with the first. A tenth is no rounding, and is refused.
#[test]
fn a_held_coordinate_has_no_negative_variance_2705() {
    let covariance = conditional_covariance();
    let held = covariance[[0, 0]];
    let taking = |excess: f64| ConstrainedPosteriorCorrection {
        lift: array![[1.0], [covariance[[1, 0]] / held]],
        removed_normal_variance: array![[held * (1.0 + excess)]],
        normal_mean_shift: array![0.0],
        rows: vec![0],
        walls: LinearInequalityConstraints { a: Array2::zeros((0, 1)), b: Array1::zeros(0) },
    };
    let squares = taking(2.0 * f64::EPSILON)
        .truncated_covariance_psd(&covariance, &pinning_constraints())
        .expect("an excess within the error of the moments");
    assert!(squares[[0, 0]] >= 0.0, "{squares}");
    let own = covariance[[1, 1]] - covariance[[1, 0]].powi(2) / held;
    let off = &squares - &array![[0.0, 0.0], [0.0, own]];
    assert!(off.iter().all(|off| off.abs() <= 3e-15), "{squares}, not {own}");
    let refusal = taking(0.1)
        .truncated_covariance_psd(&covariance, &pinning_constraints())
        .expect_err("a tenth is beyond the error of the moments");
    assert!(refusal.contains("materially indefinite"), "{refusal}");
}

/// Twelve standard deviations outside its bound a coordinate keeps `1 + αλ − λ²` of its variance,
/// with `α = 12` and `λ` the density of the normal law there over its upper tail. The other one
/// loses the part it shares with it.
#[test]
fn a_covariance_is_truncated_at_itself_2705() {
    const KEPT: f64 = 0.006_670_726_335_845_864;
    let covariance = &conditional_covariance() + &smoothing_increment();
    let center = array![-12.0 * covariance[[0, 0]].sqrt(), 0.5];
    let constraints = pinning_constraints();
    let published =
        constrained_posterior_correction_from_covariance(&covariance, &center, &constraints)
            .expect("one row has closed-form moments")
            .expect("a bound within reach")
            .truncated_covariance_psd(&covariance, &constraints)
            .expect("a positive definite covariance");
    for ((i, j), &found) in published.indexed_iter() {
        let shared = covariance[[i, 0]] * covariance[[0, j]] / covariance[[0, 0]];
        let expected = covariance[[i, j]] - (1.0 - KEPT) * shared;
        assert!((found - expected).abs() <= 1e-10, "({i}, {j}): {found}, not {expected}");
    }
}

/// A posterior whose moments were declined has no ambient law, so it has no corrected one
/// either: the optimizer publishes that marginal untruncated, as it does the conditional
/// covariance.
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
        },
    );
    let refusal = geometry
        .smoothing_corrected(&conditional_covariance(), &smoothing_increment(), &Array1::zeros(2))
        .expect_err("a declined posterior has no centre to truncate about");
    assert!(refusal.contains("moments were declined"), "{refusal}");
}

/// A constraint too far away to matter leaves the correction as it is, so a fit with a slack
/// constraint publishes the corrected covariance of the fit without it.
#[test]
fn a_slack_constraint_leaves_the_corrected_covariance_alone() {
    let geometry = ConstrainedPosteriorGeometry::with_moments(
        pinning_constraints(),
        array![40.0_f64, 0.5],
        array![40.0_f64, 0.5],
        None,
    );
    let (ambient, law) = geometry
        .smoothing_corrected(&conditional_covariance(), &smoothing_increment(), &Array1::zeros(2))
        .expect("available moments");
    assert_eq!(ambient, &conditional_covariance() + &smoothing_increment());
    assert_eq!(law.covariance(&ambient), Ok(ambient));
}

/// Beside an active bound the corrected law agrees with the average over the smoothing parameter.
///
/// `β₀ ≥ 0` has no penalty and is held by its bound. Ten coefficients of precision `4 + e^ρ` are
/// coupled with it equally, so it sees only their common direction `β₁`; the other nine directions
/// enter the weight of `ρ` alone, through their squared score. Given `ρ` the posterior is a
/// truncated Gaussian, which makes the average over `ρ` a one-dimensional sum.
#[test]
fn the_corrected_law_is_the_average_over_log_lambda_beside_an_active_bound() {
    const GROUPS: f64 = 10.0;
    const OTHER_SQUARED_SCORE: f64 = 80.0;
    let coupling = -0.8 * 40.0_f64.sqrt();
    let score = array![-14.0, 9.0];
    let at = |rho: f64| {
        let shrunk = 4.0 + rho.exp();
        let precision = array![[10.0, coupling], [coupling, shrunk]];
        let determinant = 10.0 * shrunk - coupling * coupling;
        let covariance = array![[shrunk, -coupling], [-coupling, 10.0]] / determinant;
        let center = covariance.dot(&score);
        let log_weight = 0.5
            * (GROUPS * rho - determinant.ln() - (GROUPS - 1.0) * shrunk.ln()
                + score.dot(&center)
                + OTHER_SQUARED_SCORE / shrunk)
            + gam_math::probability::normal_logcdf(center[0] / covariance[[0, 0]].sqrt());
        let truncation = constrained_posterior_correction_from_covariance(
            &covariance,
            &center,
            &pinning_constraints(),
        )
        .expect("one row has closed-form moments");
        let law = ConstrainedPosteriorGeometry::with_moments(
            pinning_constraints(),
            array![0.0, score[1] / shrunk],
            center,
            truncation,
        );
        (precision, covariance, law, log_weight)
    };
    let first_moments = |ambient: &Array2<f64>, law: &ConstrainedPosteriorGeometry| {
        let mean = law.posterior_mean().expect("available moments")[0];
        let covariance = law.covariance(ambient).expect("a covariance");
        (mean, covariance[[0, 0]])
    };

    let step = 0.05;
    let grid: Vec<f64> = (0..=320).map(|index| -6.0 + step * f64::from(index)).collect();
    let log_weights: Vec<f64> = grid.iter().map(|&rho| at(rho).3).collect();
    let top = (1..grid.len() - 1)
        .max_by(|&a, &b| log_weights[a].total_cmp(&log_weights[b]))
        .expect("a grid");
    let (mut total, mut mean, mut square) = (0.0, 0.0, 0.0);
    for (&rho, log_weight) in grid.iter().zip(&log_weights) {
        let (_, covariance, law, _) = at(rho);
        let (node_mean, node_variance) = first_moments(&covariance, &law);
        let weight = (log_weight - log_weights[top]).exp();
        total += weight;
        mean += weight * node_mean;
        square += weight * (node_variance + node_mean * node_mean);
    }
    mean /= total;
    let deviation = (square / total - mean * mean).sqrt();

    // `J = −λ·Σ·(0, β̂₁)` and the variance of `ρ` from the curvature of its weight.
    let (precision, covariance, law, _) = at(grid[top]);
    let variance_of_rho = -step * step
        / (log_weights[top - 1] - 2.0 * log_weights[top] + log_weights[top + 1]);
    let response = &covariance.column(1) * (-grid[top].exp() * law.mode[1]);
    let correction = Array2::from_shape_fn((2, 2), |(row, col)| {
        response[row] * response[col] * variance_of_rho
    });
    let corrected = |slope: &Array1<f64>| {
        let (ambient, law) = law
            .smoothing_corrected(&covariance, &correction, slope)
            .expect("available moments");
        let (law_mean, law_variance) = first_moments(&ambient, &law);
        ((law_mean - mean) / deviation, law_variance.sqrt() / deviation)
    };
    let slope = law.slope_at_mode(&precision, 1.0).expect("available moments");
    assert!(slope[0] < -1.0 && slope[1].abs() < 1e-12, "only the bound holds the mode: {slope}");
    let (shift, ratio) = corrected(&slope);
    assert!(shift.abs() < 0.1, "the mean is off by {shift} standard deviations");
    assert!((ratio - 1.0).abs() < 0.05, "the standard deviation is {ratio} times the exact one");
    // The same width about the centre of the conditional law is a sixth too wide.
    let (_, kept) = corrected(&Array1::zeros(2));
    assert!(kept > 1.15, "the slope must matter here for the two bounds to test it: {kept}");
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
    let posterior = geometry.constrained_posterior.as_ref().expect("a truncated posterior");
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
            &posterior.slope_at_mode(hessian, scale).expect("available moments"),
        )
        .expect("the corrected law");
    let rebuilt = law.covariance(&ambient).expect("a covariance");
    let published = fit.covariance_corrected.as_ref().expect("a corrected covariance");
    for ((i, j), &value) in published.indexed_iter() {
        let unit = (published[[i, i]] * published[[j, j]]).sqrt();
        assert!((value - rebuilt[[i, j]]).abs() <= 1e-6 * unit, "({i}, {j}): {rebuilt} for {published}");
    }
}
