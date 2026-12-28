//! The ρ domain of a custom family declares which of its faces are the terms' limit models (#2954).

use super::*;
use crate::test_support::label_layout;
use gam_problem::test_support::spec_from_dense;
use ndarray::array;

/// One block of two coefficients with `design` under an identity penalty.
fn ridge(design: Array2<f64>) -> (Vec<ParameterBlockSpec>, PenaltyLabelLayout) {
    let specs = vec![ParameterBlockSpec {
        penalties: vec![PenaltyMatrix::Dense(Array2::eye(2))],
        nullspace_dims: vec![0],
        initial_log_lambdas: array![0.0],
        initial_beta: Some(array![0.0, 0.0]),
        ..spec_from_dense("wiggle", design)
    }];
    let layout = label_layout(&specs);
    (specs, layout)
}

/// The term with design `diag(√γ₁, √γ₂)`: its penalty-range spectrum is exactly `{γ₁, γ₂}`.
fn diagonal_term(gammas: [f64; 2]) -> (Vec<ParameterBlockSpec>, PenaltyLabelLayout) {
    ridge(Array2::from_diag(&array![gammas[0].sqrt(), gammas[1].sqrt()]))
}

#[test]
fn an_edge_is_a_limit_face_where_the_term_s_own_curvature_sets_it_2954() {
    let domain_of = |(specs, layout): (Vec<ParameterBlockSpec>, PenaltyLabelLayout), floor| {
        resolvability_rho_domain_and_limit_faces(&specs, &layout, 1, floor, None, None)
            .expect("domain construction")
    };
    let domain = |gammas, floor| domain_of(diagonal_term(gammas), floor);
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

    // A coefficient in a tiny unit is identified by its own rows. Where the columns mix the same two
    // directions, the weak one is inside the rounding of the Gram, and only the penalty holds it.
    assert_eq!(faces(&domain([1.0, 1.0e-20], None)), (vec![true], vec![true]));
    let mixed = array![[1.0, 1.0], [1.0e-10, -1.0e-10]];
    assert_eq!(faces(&domain_of(ridge(mixed), None)), (vec![false], vec![true]));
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
        resolvability_rho_domain_and_limit_faces(&specs, &layout, 1, None, Some(&parameters), None)
            .expect("domain");
    assert_eq!(moved.lower, array![lower[0] - 3.0, -4.0]);
    assert_eq!(moved.upper, array![upper[0] + 4.0, 3.0]);
    assert_eq!(moved.lower_is_limit, [true, true]);
    assert_eq!(moved.upper_is_limit, [true, false]);

    let (specs, layout) = diagonal_term([0.0, 0.0]);
    let kept =
        resolvability_rho_domain_and_limit_faces(&specs, &layout, 1, None, Some(&parameters), None)
            .expect("domain");
    let (floor, ceiling) = gam_solve::estimate::rho_domain::precision_box();
    assert_eq!((kept.lower[0], kept.upper[0]), (floor, ceiling));
}

/// A row that counts twice gives the range that the row given twice gives.
#[test]
fn a_strength_s_range_counts_a_row_as_often_as_it_was_observed_4639() {
    let domain = |design, counts: Option<&Array1<f64>>| {
        let (specs, layout) = ridge(design);
        let domain = resolvability_rho_domain_and_limit_faces(&specs, &layout, 1, None, None, counts)
            .expect("domain construction");
        [domain.lower[0], domain.upper[0]]
    };
    let once = array![[1.0, 0.5], [0.0, 2.0], [7.0, 7.0]];
    let often = array![[1.0, 0.5], [1.0, 0.5], [1.0, 0.5], [0.0, 2.0]];
    let counted = domain(once.clone(), Some(&array![3.0, 1.0, 0.0]));
    assert_eq!(counted, domain(often, None));
    assert_ne!(counted, domain(once, None));
}
