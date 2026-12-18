//! A log strength is searched where its term is neither free nor gone. Both ends come from the
//! generalized eigenvalues γ of the term's own Gram matrix and penalty: `[ln(√ε·γ_min),
//! ln(γ_max/√ε)]`, within the strengths the engine represents (#2812).
use super::*;

/// A term with the penalties given as matrices with their nullities.
fn term(design: Array2<f64>, penalties: Vec<(Array2<f64>, usize)>) -> ParameterBlockSpec {
    let (matrices, nullities): (Vec<_>, Vec<_>) = penalties.into_iter().unzip();
    ParameterBlockSpec {
        initial_log_lambdas: Array1::zeros(matrices.len()),
        penalties: matrices.into_iter().map(PenaltyMatrix::Dense).collect(),
        nullspace_dims: nullities,
        ..spec_from_dense("term", design)
    }
}

/// Two directions under one ridge, both with the generalized eigenvalue `gamma`.
fn ridge(gamma: f64) -> ParameterBlockSpec {
    term(Array2::eye(2) * gamma.sqrt(), vec![(Array2::eye(2), 0)])
}

/// The domain of the outer strengths. `to_outer` names the strength of every penalty, and a penalty
/// without one is held at unit strength.
fn domain(
    specs: &[ParameterBlockSpec],
    to_outer: &[Option<usize>],
    floor: Option<f64>,
) -> Result<(Array1<f64>, Array1<f64>), CustomFamilyError> {
    let strengths = to_outer.iter().flatten().max().map_or(0, |last| last + 1);
    let layout = PenaltyLabelLayout {
        penalty_counts: specs.iter().map(|spec| spec.penalties.len()).collect(),
        physical_to_outer: to_outer.to_vec(),
        fixed_log_lambdas: to_outer.iter().map(|outer| outer.is_none().then_some(0.0)).collect(),
        initial_rho: Array1::zeros(strengths),
        family_parameters: 0,
        joint_specs: Arc::new(Vec::new()),
        joint_roots: Arc::new(Vec::new()),
        joint_to_outer: Vec::new(),
    };
    resolvability_rho_domain(specs, &layout, strengths, floor)
}

#[test]
fn the_domain_is_the_resolvability_interval_of_the_terms_own_spectrum_2812() {
    let root = 0.5 * f64::EPSILON.ln();
    for gamma in [1.0e-6_f64, 2.0e-5, 1.0, 3.0e4] {
        let (lower, upper) = domain(&[ridge(gamma)], &[Some(0)], None).expect("a domain");
        let (free, gone) = (gamma.ln() + root, gamma.ln() - root);
        assert!(
            (lower[0] - free).abs() < 1e-9 && (upper[0] - gone).abs() < 1e-9,
            "γ={gamma}: [{lower}, {upper}] against [{free}, {gone}]"
        );
    }
    // `ln(1e300/√ε)` is above the largest log strength.
    let (lower, upper) = domain(&[ridge(1.0e300)], &[Some(0)], None).expect("a domain");
    assert_eq!(upper[0], gam_problem::LOG_STRENGTH_MAX);
    assert!(lower[0] < upper[0]);
    // A design of zeros has no γ, and its strength keeps the box around one.
    let (lower, upper) = domain(&[ridge(0.0)], &[Some(0)], None).expect("a domain");
    assert_eq!((lower[0], upper[0]), (root, -root));
    // A penalty of fixed strength is no coordinate of the search.
    let (lower, upper) = domain(&[ridge(1.0)], &[None], None).expect("an empty domain");
    assert!(lower.is_empty() && upper.is_empty());
}

/// A family's floor raises the lower end alone. Above the upper end it leaves nothing to search and
/// is refused (#2370).
#[test]
fn a_family_floor_raises_the_lower_end_alone_2370() {
    let specs = [ridge(2.0e-5)];
    let (_, upper) = domain(&specs, &[Some(0)], None).expect("a domain");
    let (floored, same) = domain(&specs, &[Some(0)], Some(-10.0)).expect("a floored domain");
    assert!((floored[0] + 10.0).abs() < 1e-12, "{floored}");
    assert_eq!(same, upper);
    assert!(domain(&specs, &[Some(0)], Some(upper[0] + 1.0)).is_err());
}

/// Two penalties share the data of their terms (#1082). Two that act on the same function, as those
/// of a smooth and its by-factor copy do, are no nuisance to each other: at equal strengths their sum
/// is a ridge. One strength for two terms stays free while either of them is resolvable.
#[test]
fn penalties_that_share_data_or_a_strength_keep_their_whole_domain_1082() {
    let root = 0.5 * f64::EPSILON.ln();
    let overlapping = term(
        array![[1.0, 1.0], [0.0, 0.0]],
        vec![(array![[1.0, 0.0], [0.0, 0.0]], 1), (array![[0.0, 0.0], [0.0, 1.0]], 1)],
    );
    let (lower, upper) = domain(&[overlapping], &[Some(0), Some(1)], None).expect("a domain");
    for k in 0..2 {
        assert!((lower[k] - root).abs() < 1e-9 && (upper[k] + root).abs() < 1e-9, "{lower}, {upper}");
    }
    let (weak, strong) = (1.0e-6_f64, 1.0e6_f64);
    let (lower, upper) =
        domain(&[ridge(weak), ridge(strong)], &[Some(0), Some(0)], None).expect("a domain");
    assert!((lower[0] - weak.ln() - root).abs() < 1e-9, "{lower}");
    assert!((upper[0] - strong.ln() + root).abs() < 1e-9, "{upper}");
}

/// A null-space ridge along `v` beside a bending penalty that leaves only `e₃` free. With the
/// bending penalty dominant the ridge charges `e₃` just `v₃²` of its strength, so the strength
/// that switches the term off lies far above the one its own range shows (#1561). The domain is
/// the standard engine's.
#[test]
fn a_ridge_beside_a_bending_penalty_is_free_up_to_its_switch_off_1561() {
    let x = array![[2.0, 0.2, 0.1], [0.0, 1.7, 0.1], [0.0, 0.0, 2.2]];
    let gram = x.t().dot(&x);
    let bend = array![[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 0.0]];
    let v = array![6.0, 0.0, 1.0] / 37.0_f64.sqrt();
    let ridge = Array2::from_shape_fn((3, 3), |(i, j)| v[i] * v[j]);
    let specs = [term(x, vec![(bend.clone(), 1), (ridge.clone(), 2)])];
    let (lower, upper) = domain(&specs, &[Some(0), Some(1)], None).expect("a domain");
    let switch_off = (gram[[2, 2]] / (v[2] * v[2])).ln() - 0.5 * f64::EPSILON.ln();
    assert!(
        upper[1] >= switch_off * (1.0 - 64.0 * f64::EPSILON),
        "upper end {} below the switch-off strength {switch_off}",
        upper[1]
    );
    let standard = gam_solve::estimate::rho_domain::resolvability_domain_from_gram_blocks(
        &gram,
        [(0..3, &bend), (0..3, &ridge)],
        2,
    );
    assert_eq!((lower, upper), standard);
}
