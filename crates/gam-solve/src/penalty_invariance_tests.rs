//! Which directions of the strengths leave a penalty unchanged, and what the curvature along them
//! is (#2676).

use super::*;
use gam_linalg::faer_ndarray::FaerEigh;
use ndarray::{Array1, Array2, array, s};

/// The rows and columns `start..` of seven coefficients. The map reads the matrix and its place.
fn penalty(local: &Array2<f64>, start: usize) -> CanonicalPenalty {
    let block = local.nrows();
    CanonicalPenalty {
        root: Array2::zeros((0, block)).into_shared(),
        col_range: start..start + block,
        total_dim: 7,
        nullity: block,
        local: local.clone().into_shared(),
        positive_eigenvalues: Vec::new(),
    }
}

/// Two penalties that share a coefficient.
fn pair() -> [Array2<f64>; 2] {
    [
        array![[2.0, 0.5, 0.0], [0.5, 1.0, 0.0], [0.0, 0.0, 0.0]],
        array![[0.0, 0.0, 0.0], [0.0, 3.0, 1.0], [0.0, 1.0, 2.0]],
    ]
}

fn invariance(penalties: &[CanonicalPenalty]) -> PenaltyMapInvariance {
    PenaltyMapInvariance::from_canonical_penalties(penalties, 7).expect("finite penalties")
}

/// A penalty that is a combination of the others leaves one direction of the strengths without
/// effect, in whatever frame and units the penalties are given. One that is nearly a combination
/// leaves none: `1.24e-8` from it is the distance of two penalties of a Matérn smooth, and its square
/// is all that a Gram matrix in `f64` would show.
#[test]
fn a_direction_is_invariant_where_the_penalties_are_dependent() {
    const DEFECT: f64 = 1.238_259e-8;
    let [first, second] = pair();
    let own = |local: &Array2<f64>| penalty(local, 0);
    let part = &first * 0.75;
    let mut last_bit = part.clone();
    last_bit[[0, 0]] = f64::from_bits(last_bit[[0, 0]].to_bits() + 1);
    // Orthogonal to the first, so its size is the defect.
    let mut beside = Array2::<f64>::zeros((3, 3));
    (beside[[0, 2]], beside[[2, 0]]) = (1.0, 1.0);
    let size = |matrix: &Array2<f64>| matrix.iter().map(|value| value * value).sum::<f64>().sqrt();
    let nearly = &first + &(&beside * (DEFECT * size(&first) / size(&beside)));
    let other = array![[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 4.0]];
    let nothing = Array2::<f64>::zeros((3, 3));
    let small = array![[4.0, -1.0], [-1.0, 2.0]];

    // Three penalties of which the third is the first again, in a frame with no zero.
    let along = array![1.0, -2.0, 0.5, 1.5, -0.7, 0.3, 0.9];
    let turn = Array2::from_shape_fn((7, 7), |(i, j)| {
        f64::from(u8::from(i == j)) - 2.0 * along[i] * along[j] / along.dot(&along)
    });
    let turned = |local: &Array2<f64>, start: usize| {
        let mut all = Array2::<f64>::zeros((7, 7));
        let range = start..start + local.nrows();
        all.slice_mut(s![range.clone(), range]).assign(local);
        let all = turn.dot(&all).dot(&turn);
        penalty(&((&all + &all.t()) * 0.5), 0)
    };

    let one = |direction: &[f64]| vec![direction.to_vec()];
    for (name, penalties, expected) in [
        ("independent", vec![own(&first), own(&second), own(&other)], vec![]),
        ("a multiple", vec![own(&first), own(&second), own(&part)], one(&[0.75, 0.0, -1.0])),
        ("one bit off", vec![own(&first), own(&second), own(&last_bit)], one(&[0.75, 0.0, -1.0])),
        ("nearly", vec![own(&first), own(&second), own(&nearly)], vec![]),
        (
            "a sum, and no pair is alike",
            vec![own(&first), own(&second), own(&(&first + &second))],
            one(&[1.0, 1.0, -1.0]),
        ),
        ("apart", vec![own(&second), penalty(&other, 3)], vec![]),
        ("apart but for a row of zeros", vec![own(&first), penalty(&small, 2)], vec![]),
        ("nothing", vec![own(&nothing), own(&nothing)], vec![vec![1.0, 0.0], vec![0.0, 1.0]]),
        (
            "in another frame",
            vec![turned(&first, 0), turned(&second, 2), turned(&part, 0), turned(&small, 5)],
            one(&[0.75, 0.0, -1.0, 0.0]),
        ),
    ] {
        for unit in [1.0, 1e-8, 1e8] {
            let mut penalties = penalties.clone();
            for own in &mut penalties {
                own.local = own.local.mapv(|value| unit * value).into_shared();
            }
            let found = invariance(&penalties);
            assert_eq!(found.dimension(), expected.len(), "{name} in units of {unit:e}");
            assert!(found.resolution() < DEFECT * unit, "{name}: {:e}", found.resolution());
            let Some(basis) = found.directions_at(&Array1::ones(penalties.len())) else {
                assert!(expected.is_empty(), "{name}");
                continue;
            };
            for direction in &expected {
                let direction = Array1::from(direction.clone());
                let missed = &direction - &basis.dot(&basis.t().dot(&direction));
                assert!(missed.dot(&missed).sqrt() < 1e-12, "{name}: {basis}");
            }
        }
    }
}

/// A criterion of `λ_0 + 0.75λ_2` and `λ_1` alone, convex in both, at one point: its Hessian and its
/// gradient in `ρ`, and the direction that leaves it constant.
fn criterion_with_an_invariance() -> (Array2<f64>, Array1<f64>, Array2<f64>) {
    let strengths = array![1.5, 4.0, 2.25];
    let scale = Array2::from_diag(&strengths);
    let jacobian = scale.dot(&array![[1.0, 0.0], [0.0, 1.0], [0.75, 0.0]]);
    let gradient = jacobian.dot(&array![-3.0e-5, 7.0e-6]);
    let hessian = jacobian.dot(&array![[0.8, -0.2], [-0.2, 0.5]]).dot(&jacobian.t())
        + Array2::from_diag(&gradient);
    let [first, second] = pair();
    let penalties = [&first, &second, &(&first * 0.75)].map(|local| penalty(local, 0));
    let directions = invariance(&penalties).directions_at(&strengths).expect("one direction");
    (hessian, gradient, directions)
}

/// Along the invariance the curvature in `ρ` is `Σ_k g_kt_k²` and nothing else, at strengths that
/// differ too. It can be negative though the criterion is convex. Set aside, it leaves the rest
/// positive.
#[test]
fn the_curvature_along_an_invariance_is_that_of_the_gradient_2676() {
    let (hessian, gradient, directions) = criterion_with_an_invariance();
    let t = directions.column(0);
    assert!((t[0] / t[2] + 0.75 * 2.25 / 1.5).abs() < 1e-12 && t[1].abs() < 1e-15, "{t}");
    let chain_rule: f64 = gradient.iter().zip(t).map(|(slope, along)| slope * along * along).sum();
    let curvature = t.dot(&hessian.dot(&t));
    assert!((curvature / chain_rule - 1.0).abs() <= 1e-9, "{curvature:e} and {chain_rule:e}");

    let smallest = |matrix: &Array2<f64>| {
        let (sizes, _) = matrix.eigh(faer::Side::Lower).expect("a spectrum");
        sizes.iter().copied().fold(f64::INFINITY, f64::min)
    };
    assert!(smallest(&hessian) < 0.0);
    let judged = judged_subspace_basis(3, &[], Some(&directions)).expect("two directions are left");
    assert_eq!(judged.ncols(), 2);
    assert!(smallest(&compress_to_judged_subspace(&hessian, &judged)) > 0.0);
    let removed = deflated_directions(3, &judged).expect("one direction is not");
    assert!((removed.column(0).dot(&t).abs() - 1.0).abs() < 1e-12);
}

/// So whatever else is measured there is the error of the assembly, to the rounding of the matrix.
/// An error elsewhere isn't seen (#2748).
#[test]
fn the_residual_along_an_invariance_is_the_error_of_the_assembly_2748() {
    let (hessian, gradient, directions) = criterion_with_an_invariance();
    let rounding = 64.0 * f64::EPSILON * hessian.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let elsewhere = judged_subspace_basis(3, &[], Some(&directions)).expect("the rest");
    for (error, seen) in [
        (Array2::zeros((3, 3)), 0.0),
        (directions.dot(&directions.t()) * 3.5e-7, 3.5e-7),
        (elsewhere.dot(&elsewhere.t()) * 1e-3, 0.0),
    ] {
        let found = invariance_residual_2norm(&(&hessian + &error), &gradient, &directions)
            .expect("a finite residual");
        assert!((found - seen).abs() <= rounding, "{found:e} and not {seen:e}");
    }
}

/// Where nothing is deflated, the judged block is the matrix without the excluded rows, to the bit.
#[test]
fn without_an_invariance_the_judged_block_is_a_part_of_the_matrix() {
    let hessian = array![
        [4.0, 1.0, -0.5, 0.25],
        [1.0, 3.0, 0.75, -0.125],
        [-0.5, 0.75, 2.5, 0.5],
        [0.25, -0.125, 0.5, 1.75],
    ];
    let judged = judged_subspace_basis(4, &[1, 3], None).expect("two directions");
    let block = compress_to_judged_subspace(&hessian, &judged);
    assert_eq!(block, array![[4.0, -0.5], [-0.5, 2.5]]);
    assert_eq!(judged_subspace_basis(2, &[0, 1], None), None);
}
