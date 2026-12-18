//! What a penalty charges and leaves free, the ridge on its free functions, and ends of a curve
//! that are pinned.

use super::*;
use ndarray::array;

fn largest(matrix: &Array2<f64>) -> f64 {
    matrix.iter().fold(0.0_f64, |top, value| top.max(value.abs()))
}

fn assert_near(what: &str, found: &Array2<f64>, want: &Array2<f64>, bar: f64) {
    let gap = largest(&(found - want));
    assert!(gap <= bar, "{what} is off by {gap:e}: {found} and not {want}");
}

/// The penalty in other coefficients, `MᵀSM`.
fn congruence(matrix: &Array2<f64>, transform: &Array2<f64>) -> Array2<f64> {
    transform.t().dot(matrix).dot(transform)
}

/// A penalty is decomposed in the sets of coefficients that it couples, and the parts have to make
/// one spectrum. The second differences of three neighbours have the eigenvalues 0, 0 and 6. Two
/// such sets lie among each other here, one of them at half the size.
#[test]
fn a_penalty_of_uncoupled_parts_has_one_spectrum() {
    let second = array![1.0, -2.0, 1.0];
    let mut coupled = Array2::<f64>::zeros((7, 7));
    for (members, scale) in [([0, 3, 5], 1.0), ([6, 1, 4], 0.5)] {
        for (i, &row) in members.iter().enumerate() {
            for (j, &column) in members.iter().enumerate() {
                coupled[[row, column]] = scale * second[i] * second[j];
            }
        }
    }
    coupled[[2, 2]] = 1.0;
    assert_eq!(coupled_coefficients(&coupled), [vec![0, 3, 5], vec![1, 4, 6], vec![2]]);
    let apart = Array2::from_diag(&array![3.0, 0.0, 1.5, 3.0, 0.0, 0.25]);
    for (penalty, eigenvalues, free) in [
        (apart, vec![0.0, 0.0, 0.25, 1.5, 3.0, 3.0], 2),
        (coupled, vec![0.0, 0.0, 0.0, 0.0, 1.0, 3.0, 6.0], 4),
    ] {
        let block = analyze_penalty_block(&penalty).expect("a spectrum");
        let count = eigenvalues.len();
        assert_eq!((block.rank, block.nullity, block.negative_dim), (count - free, free, 0));
        let (found, vectors) = (&block.eigenvalues, &block.eigenvectors);
        assert!(found.iter().zip(&eigenvalues).all(|(a, b)| (a - b).abs() < 1e-13), "{found}");
        assert_near("the length", &vectors.t().dot(vectors), &Array2::eye(count), 1e-13);
        let back = (vectors * found).dot(&vectors.t());
        assert_near("the penalty", &back, &penalty, 1e-13);
    }
}

/// The roughness of a circle leaves a level and one wave free. With three functions there is
/// nothing else, and what the spectrum sees is the wave that a spline misses (#2445).
#[test]
fn a_penalty_that_charges_nothing_is_dropped() {
    let split = |count: usize| {
        let factor = cyclic_bspline_harmonic_penalty_factor(2, count, 1.0, 2).expect("factor");
        let frame = cyclic_harmonic_null_frame(count).expect("frame");
        let matrix = ConstructiveQuadratic::from_energy_factor(factor, "circle")
            .and_then(|penalty| penalty.with_structural_null_frame(frame, "circle"))
            .expect("a penalty");
        assert!(analyze_penalty_block(matrix.dense()).expect("a spectrum").rank > 0);
        let candidate =
            PenaltyCandidate { matrix, source: PenaltySource::Primary, normalization_scale: 1.0 };
        filter_penalty_candidates(vec![candidate]).expect("penalties")
    };
    let three = split(3);
    assert!(three.active.is_empty());
    assert_eq!(three.dropped[0].reason, PenaltyDropReason::DeclaredNullOnWholeChart);
    let five = split(5);
    assert!(five.dropped.is_empty());
    assert_eq!((five.active[0].nullity, five.active[0].info.effective_rank), (3, 2));
}

/// The strengths of a smooth go by these records. With one penalty dropped, the next ones must not
/// have the name and the scale of their neighbour (#2315).
#[test]
fn a_dropped_penalty_moves_no_name_2315() {
    let named = |diagonal: [f64; 3], source: PenaltySource, normalization_scale: f64| {
        let dense = Array2::from_diag(&Array1::from(diagonal.to_vec()));
        let matrix = ConstructiveQuadratic::try_from_dense_psd(dense, "diagonal").expect("PSD");
        PenaltyCandidate { matrix, source, normalization_scale }
    };
    let split = filter_penalty_candidates(vec![
        named([0.0; 3], PenaltySource::Other("nothing".to_string()), 11.0),
        named([4.0, 0.0, 0.0], PenaltySource::Primary, 13.0),
        named([0.0, 3.0, 2.0], PenaltySource::DoublePenaltyNullspace, 17.0),
    ])
    .expect("penalties");
    let [dropped] = &split.dropped[..] else { panic!("{} dropped", split.dropped.len()) };
    assert_eq!((dropped.original_index, dropped.normalization_scale), (0, 11.0));
    assert_eq!(dropped.source, PenaltySource::Other("nothing".to_string()));
    assert_eq!(dropped.reason, PenaltyDropReason::ZeroMatrix);
    let wanted = [
        (1, PenaltySource::Primary, 13.0, 1, [4.0, 0.0, 0.0]),
        (2, PenaltySource::DoublePenaltyNullspace, 17.0, 2, [0.0, 3.0, 2.0]),
    ];
    assert_eq!(split.active.len(), wanted.len());
    for (penalty, (index, source, scale, rank, diagonal)) in split.active.iter().zip(wanted) {
        let info = &penalty.info;
        assert_eq!((info.original_index, info.normalization_scale), (index, scale));
        assert_eq!(info.source, source);
        assert_eq!((info.effective_rank, penalty.nullity), (rank, 3 - rank));
        let diagonal = Array2::from_diag(&Array1::from(diagonal.to_vec()));
        assert_near("the matrix", &penalty.matrix, &diagonal, 1e-13);
    }
}

/// The ridge is `∫ (free part of f)²`, for the nearest free function: `G Z (ZᵀGZ)⁻¹ ZᵀG` with the
/// functions' products `G`. In other coefficients it is the same number, also when one of the
/// functions is a million times smaller.
#[test]
fn a_ridge_is_the_square_of_the_free_part_of_a_function() {
    let three = array![[2.0, 0.4, 0.2], [0.4, 1.5, 0.1], [0.2, 0.1, 1.2]];
    let sheared = array![[1.0, 0.3, 0.0], [0.0, 1.0, 0.2], [0.0, 0.0, 1e-6]];
    for (products, free, transform, bar) in [
        (three, 2, Array2::eye(3), 1e-12),
        (Array2::eye(3), 1, sheared, 2e-9),
    ] {
        let penalty =
            Array2::from_diag(&Array1::from_shape_fn(3, |i| if i < free { 0.0 } else { 2.0 }));
        // The free functions are the first ones.
        let along = products.slice(s![.., ..free]);
        let inverse = if free == 1 {
            array![[1.0 / products[[0, 0]]]]
        } else {
            let (a, b, c) = (products[[0, 0]], products[[0, 1]], products[[1, 1]]);
            array![[c, -b], [-b, a]] / (a * c - b * b)
        };
        let ridge = along.dot(&inverse).dot(&along.t());
        let found = function_space_nullspace_shrinkage(
            &congruence(&penalty, &transform),
            &congruence(&products, &transform),
        )
        .expect("a ridge")
        .expect("free functions");
        assert_near("the ridge", &found, &congruence(&ridge, &transform), bar);
    }

    let no_metric = Array2::from_diag(&array![0.0, 1.0]);
    let refused = function_space_nullspace_shrinkage(&no_metric, &no_metric).expect_err("singular");
    assert!(refused.to_string().contains("not strictly positive definite"), "{refused}");
}

/// A constraint can take free functions away. The ridge then has the energy of those that are left
/// and nothing of what the penalty charges, or the strengths of the two are not apart (#2372).
#[test]
fn a_ridge_follows_its_penalty_into_a_constraint_2372() {
    let products = array![
        [2.0, 0.2, 0.1, 0.0],
        [0.2, 1.7, 0.3, 0.1],
        [0.1, 0.3, 1.5, 0.2],
        [0.0, 0.1, 0.2, 1.3]
    ];
    // Of the two free functions, the second one now comes with the third.
    let constraint =
        array![[1.0, 0.2, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.3], [0.0, 0.0, 1.0]];
    let factor = array![[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 2.0_f64.sqrt()]];
    let ridge = function_space_nullspace_shrinkage(&factor.t().dot(&factor), &products)
        .expect("a ridge")
        .expect("free functions");
    let ridge = ConstructiveQuadratic::try_from_dense_psd(ridge, "ridge").expect("PSD");
    let constrained = |factor: &Array2<f64>| {
        ConstructiveQuadratic::from_energy_factor(factor.dot(&constraint), "constrained")
            .expect("a penalty")
    };
    let rebuilt =
        rebuild_metric_consistent_ridge(&constrained(&factor), &constrained(ridge.factor()))
            .expect("a ridge")
            .expect("a free function");
    let want = Array2::from_diag(&array![2.0, 0.0, 0.0]);
    assert_near("the ridge", rebuilt.dense(), &want, 1e-10);
}

/// In an ill-scaled metric, the rounding `−1e-14` of a dense penalty beside a ridge of `1e-12` was
/// a negative curvature, and the smooth was refused. The factors have no such sign.
#[test]
fn a_tiny_ridge_is_rebuilt_as_it_was_2318() {
    let quadratic = |factor: Array2<f64>| {
        ConstructiveQuadratic::from_energy_factor(factor, "test").expect("a penalty")
    };
    let penalty = quadratic(array![[0.0, 1.0, 0.0], [0.0, 0.0, 2.0_f64.sqrt()]]);
    let ridge = quadratic(array![[1e-6, 0.0, 0.0]]);
    let rebuilt = rebuild_metric_consistent_ridge(&penalty, &ridge)
        .expect("a ridge")
        .expect("a free function");
    assert_near("the ridge", rebuilt.dense(), ridge.dense(), 1e-20);
}

/// What is free is decided by the penalty, not by whether its factor was made before or after a
/// constraint. A Duchon smooth once had a ridge on its slopes in one of the two (#2433).
#[test]
fn a_factor_and_its_penalty_leave_the_same_free_2433() {
    // An eigenvalue of 1e-20 is far below the band of the matrix, and its root far above that of
    // the factor.
    let direct = ConstructiveQuadratic::from_energy_factor(array![[1.0, 0.0], [0.0, 1e-10]], "test")
        .expect("a penalty");
    // The second direction is 1e-8 before the constraint and 1e-18 after it.
    let tiny = 1e-5_f64;
    let constraint = array![[1.0, 0.0], [0.0, (1.0 - tiny * tiny).sqrt()], [0.0, -tiny]];
    let dense = Array2::from_diag(&array![1.0, 0.0, 1e-8]);
    let whole = ConstructiveQuadratic::try_from_dense_psd(dense.clone(), "test").expect("PSD");
    let before =
        ConstructiveQuadratic::from_energy_factor(whole.factor().dot(&constraint), "test")
            .expect("a penalty");
    let after = ConstructiveQuadratic::try_from_dense_psd(congruence(&dense, &constraint), "test")
        .expect("PSD");
    for (case, penalty) in [("direct", direct), ("before", before), ("after", after)] {
        let block = analyze_penalty_block(penalty.dense()).expect("a spectrum");
        assert_eq!(block.nullity, 1, "{case}");
        let free = constructive_nullspace_basis(&penalty)
            .expect("a rank")
            .expect("a free direction");
        assert_eq!(free.ncols(), 1, "{case}");
        assert!(free[[0, 0]].abs() < 1e-12, "{case}: {free}");
    }
}

/// `−1e-13` beside 1 is rounding, though it is beyond the cutoff at which the rank is counted.
/// `−1e-3` is not.
#[test]
fn a_negative_eigenvalue_is_refused_beyond_rounding_alone() {
    let evals = array![-1e-13, 1.0];
    assert!(evals[0] < -spectral_tolerance(&evals));
    let check = |smallest: f64| {
        validate_psd_penalty(&array![[1.0, 0.0], [0.0, smallest]], "a penalty", "")
    };
    check(-1e-13).expect("rounding is accepted");
    assert!(matches!(check(-1e-3), Err(BasisError::IndefinitePenalty { .. })));
}

/// The curve through pinned ends is a fixed one plus the splines that are zero there. The fixed one
/// has no part of these, so nothing is counted twice.
#[test]
fn a_pinned_end_has_its_value_and_no_slope() {
    use BSplineEndpointBoundaryCondition::{Anchored, Clamped, Free};
    let knots = generate_full_knot_vector((0.0, 1.0), 5, 3).expect("knots");
    let pin = |value: f64| Anchored { value };
    for (left, right, values) in [
        (pin(1.7), Free, [Some(1.7), None]),
        (Free, pin(-3.0), [None, Some(-3.0)]),
        (pin(2.0), pin(-0.5), [Some(2.0), Some(-0.5)]),
        (pin(0.0), pin(4.0), [Some(0.0), Some(4.0)]),
    ] {
        let case = format!("{left:?}, {right:?}");
        let ends = BSplineBoundaryConditions { left, right };
        let fixed = bspline_anchor_offset_coeffs(&knots, 3, ends)
            .expect("coefficients")
            .expect("a fixed curve");
        for (right, value) in [false, true].into_iter().zip(values) {
            let Some(value) = value else { continue };
            let at = |order: usize| {
                bspline_endpoint_row(&knots, 3, order, right).expect("a row").dot(&fixed)
            };
            assert!((at(0) - value).abs() < 1e-10, "{case}: {} at an end", at(0));
            assert!(at(1).abs() < 1e-9, "{case}: slope {}", at(1));
        }
        let zero = bspline_boundary_nullspace_transform(&knots, 3, ends)
            .expect("a basis")
            .expect("splines");
        assert!(zero.t().dot(&fixed).iter().all(|part| part.abs() < 1e-9), "{case}");
    }
    let nothing = BSplineBoundaryConditions { left: pin(0.0), right: Clamped };
    assert!(bspline_anchor_offset_coeffs(&knots, 3, nothing).expect("coefficients").is_none());
}

/// Its ends are straight, which is a condition of its own.
#[test]
fn a_natural_spline_takes_no_other_condition_at_an_end() {
    let spec = BSplineBasisSpec {
        degree: 3,
        penalty_order: 2,
        knotspec: BSplineKnotSpec::NaturalCubicRegression { knots: Array1::linspace(0.0, 1.0, 6) },
        double_penalty: true,
        identifiability: BSplineIdentifiability::None,
        boundary: OneDimensionalBoundary::Open,
        boundary_conditions: BSplineBoundaryConditions {
            left: BSplineEndpointBoundaryCondition::Clamped,
            right: BSplineEndpointBoundaryCondition::Free,
        },
    };
    let refused = build_bspline_basis_1d(Array1::linspace(0.0, 1.0, 16).view(), &spec)
        .expect_err("a clamped natural spline");
    assert!(refused.to_string().contains("do not support additional endpoint"), "{refused}");
}
