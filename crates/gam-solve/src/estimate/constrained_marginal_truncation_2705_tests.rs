//! #2705 group A — two defects in one composition, pinned separately.
//!
//! **(1) The wrong covariance was truncated.** `beta_covariance_corrected` used
//! to be assembled as
//!
//! ```text
//!     (Σ − GΔGᵀ)  +  (Vp − Σ)  =  Vp − GΔGᵀ,      G, Δ derived from Σ
//! ```
//!
//! where `Σ = Vb` is the ρ̂-conditional covariance and `Vp = Vb + J·V_ρ·Jᵀ` is
//! the ρ-marginal one. Along a coordinate the constraint pins, `(GΔGᵀ)_ii`
//! cancels `Σ_ii` to the last digit, so the residue `(Vp − Σ)_ii` — a
//! second-order, legitimately sign-indefinite increment — becomes the entire
//! published variance and can be negative. The truncation belongs on `Vp`, with
//! its own lift and its own orthant moments
//! ([`ConstrainedPosteriorGeometry::smoothing_corrected`]).
//!
//! **(2) The subtraction itself has no digits left on a pinned coordinate.**
//! `Σ − GΔGᵀ` is a cancellation whose residue carries a sign. `Δ` is a cubature
//! result certified to `1e-3` RELATIVE, so `Δ_ii` exceeding `Σ_ii` by an ulp is
//! admissible arithmetic — and it publishes a negative variance. The identical
//! quantity written as `(P L)(P L)ᵀ + (G L_C)(G L_C)ᵀ` has a sum-of-squares
//! diagonal and cannot.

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
        .expect("a 1x2 inequality system with a matching bound is well formed")
}

fn conditional_covariance() -> Array2<f64> {
    array![[4.0e-2_f64, 6.0e-3], [6.0e-3, 9.0e-2]]
}

/// The correction a FULLY pinned coordinate produces, built by hand so the
/// pathology is exact rather than reverse-engineered from a slack.
///
/// `W = A Σ Aᵀ = Σ₀₀`, `G = Σ Aᵀ W⁻¹ = (1, Σ₁₀/Σ₀₀)ᵀ`, and the removed variance
/// is `W` overshot by `overshoot_ulps` ulps — which is exactly what a cubature
/// certified to `1e-3` relative is allowed to return, and exactly what makes
/// `Σ₀₀ − (GΔGᵀ)₀₀` negative.
fn fully_pinned_correction(covariance: &Array2<f64>, overshoot_ulps: f64) -> ConstrainedPosteriorCorrection {
    let w = covariance[[0, 0]];
    ConstrainedPosteriorCorrection {
        lift: array![[1.0_f64], [covariance[[1, 0]] / w]],
        removed_normal_variance: array![[w * (1.0 + overshoot_ulps * f64::EPSILON)]],
        normal_mean_shift: array![0.0_f64],
        rows: vec![0],
        walls: gam_problem::LinearInequalityConstraints { a: Array2::zeros((0, 1)), b: Array1::zeros(0) },
    }
}

/// The `Vp − Σ` increment: sign-indefinite, and negative exactly on the pinned
/// coordinate. This is the shape a cubature smoothing correction
/// `φ̂·E_ρ[H(ρ)⁻¹] + Cov_ρ[β̂] − φ̂·H_opt⁻¹` genuinely takes.
fn smoothing_increment() -> Array2<f64> {
    array![[-3.0e-9_f64, 1.0e-9], [1.0e-9, 5.0e-3]]
}

/// Defect (1), reproduced arithmetically so the regression cannot pass by
/// accident: subtracting the CONDITIONAL lift from the MARGINAL covariance
/// publishes a negative variance, which is what `se_from_covariance` refused.
#[test]
fn conditional_lift_subtracted_from_the_marginal_covariance_goes_negative_2705() {
    let conditional = conditional_covariance();
    let correction = fully_pinned_correction(&conditional, 0.0);

    let conditional_truncated = correction.apply_to_covariance(&conditional);
    assert!(
        conditional_truncated[[0, 0]].abs() < 1e-12 * conditional[[0, 0]],
        "the fixture must pin coordinate 0 essentially completely: {:.6e} against {:.6e}",
        conditional_truncated[[0, 0]],
        conditional[[0, 0]]
    );

    let old_composition = &conditional_truncated + &smoothing_increment();
    assert!(
        old_composition[[0, 0]] < 0.0,
        "the pre-#2705 composition must produce the negative variance this issue reports, \
         otherwise this test is not measuring the defect: {:.6e}",
        old_composition[[0, 0]]
    );

    // The fixed order: the truncation is rebuilt at the MARGINAL covariance, so
    // the removed variance is the marginal one and nothing is left over.
    let marginal = &conditional + &smoothing_increment();
    let marginal_correction = fully_pinned_correction(&marginal, 0.0);
    let published = marginal_correction
        .truncated_covariance_psd(&marginal, &pinning_constraints())
        .expect("the marginal covariance is SPD and its truncated normal block is not indefinite");
    assert!(
        published[[0, 0]] >= 0.0,
        "truncating the marginal covariance at ITSELF cannot leave a negative variance: {:.6e}",
        published[[0, 0]]
    );
}

/// Defect (2): a removed variance that overshoots `W` by two ulps — admissible
/// for a cubature certified to `1e-3` relative — drives the SUBTRACTIVE form
/// negative and leaves the Gram form non-negative, on the identical correction.
#[test]
fn a_two_ulp_cubature_overshoot_is_negative_subtractively_and_zero_as_a_gram_2705() {
    let conditional = conditional_covariance();
    let constraints = pinning_constraints();
    let correction = fully_pinned_correction(&conditional, 2.0);

    let subtractive = correction.apply_to_covariance(&conditional);
    assert!(
        subtractive[[0, 0]] < 0.0,
        "a two-ulp overshoot must make the subtraction negative, or this test is not \
         reproducing the arithmetic #2705 measured: {:.6e}",
        subtractive[[0, 0]]
    );

    let gram = correction
        .truncated_covariance_psd(&conditional, &constraints)
        .expect("a two-ulp negative eigenvalue is inside the cubature's own resolution");
    for index in 0..gram.nrows() {
        assert!(
            gram[[index, index]] >= 0.0,
            "the Gram assembly's diagonal is a sum of squares and cannot be negative at \
             {index}: {:.6e}",
            gram[[index, index]]
        );
    }
    // The two forms are the same quantity, so they must agree wherever the
    // arithmetic can see anything at all.
    let scale = conditional.iter().fold(0.0_f64, |worst, &v| worst.max(v.abs()));
    let arithmetic_bound = 64.0 * (conditional.nrows() as f64) * f64::EPSILON * scale;
    for ((row, col), &value) in gram.indexed_iter() {
        let reference = subtractive[[row, col]];
        assert!(
            (value - reference).abs() <= arithmetic_bound,
            "the two assemblies of Σ_π disagree at ({row},{col}): {value:.6e} against \
             {reference:.6e}, bound {arithmetic_bound:.6e}"
        );
    }
}

/// A materially indefinite truncated normal covariance is a broken moment
/// computation, not a rounding question, and must be refused rather than
/// clamped into a covariance that looks fine.
#[test]
fn a_materially_indefinite_truncated_normal_block_is_refused_2705() {
    let conditional = conditional_covariance();
    let constraints = pinning_constraints();
    // Overshoot `W` by 10% — three orders past the cubature's `1e-3` relative
    // certificate, so no allowance covers it.
    let mut correction = fully_pinned_correction(&conditional, 0.0);
    correction.removed_normal_variance[[0, 0]] *= 1.1;
    let refusal = correction
        .truncated_covariance_psd(&conditional, &constraints)
        .expect_err("a 10% overshoot is outside every declared resolution");
    assert!(
        refusal.contains("materially indefinite"),
        "the refusal must name what it refused: {refusal}"
    );
}

/// The real end-to-end route, with the correction built by the shipped orthant
/// moments rather than by hand: truncating a covariance at itself yields a
/// genuine truncated-Gaussian covariance — non-negative diagonal, and no larger
/// than what it came from, because truncating a Gaussian to a convex set cannot
/// increase its covariance.
#[test]
fn marginal_covariance_truncated_at_itself_is_a_valid_covariance_2705() {
    let conditional = conditional_covariance();
    let constraints = pinning_constraints();
    let marginal = &conditional + &smoothing_increment();
    // Twelve pre-truncation standard deviations below the bound: strongly
    // binding, and still inside the range where the one-dimensional closed form
    // is the authority.
    let centre = Array1::from_vec(vec![-12.0 * marginal[[0, 0]].sqrt(), 0.5]);

    let correction = constrained_posterior_correction_from_covariance(&marginal, &centre, &constraints)
        .expect("the one-dimensional orthant moment is a closed form")
        .expect("a bound twelve standard deviations away is visible at f64 resolution");
    let published = correction
        .truncated_covariance_psd(&marginal, &constraints)
        .expect("the marginal covariance is SPD");

    for index in 0..published.nrows() {
        assert!(
            published[[index, index]] >= 0.0,
            "truncation must leave a non-negative variance at {index}: {:.6e}",
            published[[index, index]]
        );
        assert!(
            published[[index, index]] <= marginal[[index, index]] * (1.0 + 1e-9),
            "truncation cannot increase a variance: {:.6e} against {:.6e} at {index}",
            published[[index, index]],
            marginal[[index, index]]
        );
    }
    // `Cov_π ⪯ Vp` in the PSD order, so `Vp − Cov_π` is PSD in every direction.
    let residual = &marginal - &published;
    for direction in [
        array![1.0_f64, 0.0],
        array![0.0, 1.0],
        array![1.0, 1.0],
        array![1.0, -1.0],
    ] {
        let quadratic = direction.dot(&residual.dot(&direction));
        assert!(
            quadratic >= -1e-12,
            "the variance truncation removed must be non-negative in every direction: \
             {quadratic:.6e}"
        );
    }
    assert!(
        published[[0, 0]] < 0.05 * marginal[[0, 0]],
        "a bound twelve standard deviations away must remove most of the constrained \
         coordinate's variance: {:.6e} against {:.6e}",
        published[[0, 0]],
        marginal[[0, 0]]
    );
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
            boundary_approximation_refusal: None,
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
