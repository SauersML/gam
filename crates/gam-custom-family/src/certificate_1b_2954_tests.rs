//! The ρ domain of a custom family declares which of its faces are the terms' limit models (#2954).

use super::*;
use crate::test_support::label_layout;
use gam_problem::test_support::spec_from_dense;
use ndarray::array;

/// One block whose design is `diag(√γ₁, √γ₂)` under an identity penalty, so its
/// penalty-range spectrum is exactly `{γ₁, γ₂}`.
fn diagonal_term(gammas: [f64; 2]) -> (Vec<ParameterBlockSpec>, PenaltyLabelLayout) {
    let specs = vec![ParameterBlockSpec {
        penalties: vec![PenaltyMatrix::Dense(Array2::eye(2))],
        nullspace_dims: vec![0],
        initial_log_lambdas: array![0.0],
        initial_beta: Some(array![0.0, 0.0]),
        ..spec_from_dense("wiggle", Array2::from_diag(&array![gammas[0].sqrt(), gammas[1].sqrt()]))
    }];
    let layout = label_layout(&specs);
    (specs, layout)
}

#[test]
fn an_edge_is_a_limit_face_where_the_term_s_own_curvature_sets_it_2954() {
    let domain = |gammas: [f64; 2], floor: Option<f64>| {
        let (specs, layout) = diagonal_term(gammas);
        resolvability_rho_domain_and_limit_faces(&specs, &layout, 1, floor, None)
            .expect("domain construction")
    };
    let faces = |domain: &ResolvabilityRhoDomain| {
        (domain.lower_is_limit.clone(), domain.upper_is_limit.clone())
    };
    assert_eq!(faces(&domain([1.0, 4.0], None)), (vec![true], vec![true]));

    // The representable log strengths end before the λ → ∞ edge. The λ → 0 edge is the term's own,
    // although `Σγ²` overflows unscaled.
    let cut = domain([1.0e300, 1.0e300], None);
    assert_eq!(cut.upper[0], gam_problem::LOG_STRENGTH_MAX);
    assert_eq!(faces(&cut), (vec![true], vec![false]));

    // A family's floor lies above the term's own λ → 0 edge.
    let floored = domain([1.0, 4.0], Some(0.0));
    assert_eq!(floored.lower[0], 0.0);
    assert_eq!(faces(&floored), (vec![false], vec![true]));

    // Without curvature in the design the precision box stands.
    assert_eq!(faces(&domain([0.0, 0.0], None)), (vec![false], vec![false]));

    // `γ₂ = 1e-20` is inside the rounding of its Gram, about 4.4e-16, so only the penalty identifies
    // that coefficient as `λ → 0`, and the range is the one of `γ₁`.
    let unseen = domain([1.0, 1.0e-20], None);
    assert_eq!(faces(&unseen), (vec![false], vec![true]));
    assert!((unseen.lower[0] - 0.5 * f64::EPSILON.ln()).abs() < 1e-9, "{}", unseen.lower[0]);
}

/// A family that moves the likelihood's curvature widens a strength's range at both ends, so that
/// each end is its limit model at every curvature. A term without curvature in its design keeps
/// the precision box, and the family's own parameters follow.
#[test]
fn a_strength_s_range_covers_every_curvature_the_family_can_end_at() {
    let parameters = OuterParameterDomain {
        start: array![0.5],
        lower: array![-4.0],
        upper: array![3.0],
        lower_is_limit: vec![true],
        log_curvature: (-3.0, 4.0),
    };
    let (specs, layout) = diagonal_term([1.0, 4.0]);
    let (lower, upper) = resolvability_rho_domain(&specs, &layout, 1, None).expect("domain");
    let moved =
        resolvability_rho_domain_and_limit_faces(&specs, &layout, 1, None, Some(&parameters))
            .expect("domain");
    assert_eq!(moved.lower, array![lower[0] - 3.0, -4.0]);
    assert_eq!(moved.upper, array![upper[0] + 4.0, 3.0]);
    assert_eq!(moved.lower_is_limit, [true, true]);
    assert_eq!(moved.upper_is_limit, [true, false]);

    let (specs, layout) = diagonal_term([0.0, 0.0]);
    let kept =
        resolvability_rho_domain_and_limit_faces(&specs, &layout, 1, None, Some(&parameters))
            .expect("domain");
    let (floor, ceiling) = gam_solve::estimate::rho_domain::precision_box();
    assert_eq!((kept.lower[0], kept.upper[0]), (floor, ceiling));
}
