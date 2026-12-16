//! Finite-difference check of the Matérn design and penalty derivatives in
//! `ψ = log κ` (#1122), on both penalty paths and for every block they emit.
//!
//! The κ search stalled at its iteration cap with a large gradient left over,
//! because a penalty derivative disagreed with the penalty:
//!
//! * with `double_penalty` the `DoublePenaltyNullspace` block's derivative was
//!   set to zero, although its function metric moves with κ;
//! * without it, the stiffness operator's mixed-curvature term used a wrong
//!   chain rule.

use gam::terms::basis::{
    BasisMetadata, CenterStrategy, MaternBasisSpec, MaternIdentifiability, MaternLengthScale,
    MaternNu, build_matern_basis, build_matern_basis_log_kappa_derivatives,
};
use gam::test_support::rng::TestRng;
use ndarray::Array2;

fn largest(m: &Array2<f64>) -> f64 {
    m.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()))
}

/// The points `(i, j) / (side - 1)` of a square grid.
fn grid(side: usize) -> Vec<[f64; 2]> {
    let at = |i: usize| i as f64 / (side - 1) as f64;
    (0..side * side).map(|k| [at(k / side), at(k % side)]).collect()
}

/// Centers for the double penalty: a 5 by 5 grid and three points 1e-5 away from
/// grid points. Each near-coincident pair gives the kernel Gram an eigenvalue of
/// about 1.5e-10, far below the shrinkage tolerance and far above rounding, so the
/// null space has a stable rank of 3 and rotates with κ. An exact duplicate would
/// give a null space that does not move. The 36 data rows support all 28 centers,
/// so no center is pruned and the block lists stay aligned.
fn near_duplicate_centers() -> Array2<f64> {
    let mut points = grid(5);
    points.extend([[1e-5, 0.0], [0.5 + 1e-5, 0.75], [1.0 + 1e-5, 0.25]]);
    Array2::from(points)
}

fn check(data: &Array2<f64>, centers: &Array2<f64>, double_penalty: bool, rho: f64, h: f64) {
    for nu in [MaternNu::ThreeHalves, MaternNu::FiveHalves, MaternNu::SevenHalves] {
        let spec = |rho: f64| MaternBasisSpec {
            center_strategy: CenterStrategy::UserProvided(centers.clone()),
            periodic: None,
            length_scale: MaternLengthScale::fixed((-rho).exp()),
            nu,
            include_intercept: double_penalty,
            double_penalty,
            identifiability: Default::default(),
            aniso_log_scales: None,
        };
        let penalties = |rho: f64| -> Vec<Array2<f64>> {
            let basis = build_matern_basis(data.view(), &spec(rho)).expect("Matérn basis");
            basis.active_penalties.into_iter().map(|p| p.matrix).collect()
        };
        let analytic = build_matern_basis_log_kappa_derivatives(data.view(), &spec(rho))
            .expect("Matérn derivatives")
            .first
            .penalties_derivative;
        let (plus, minus) = (penalties(rho + h), penalties(rho - h));
        assert_eq!(analytic.len(), plus.len(), "{nu:?}: one derivative per penalty block");
        assert!(
            !double_penalty || plus.len() >= 2,
            "{nu:?}: the fixture must emit the null-space block"
        );
        for (block, exact) in analytic.iter().enumerate() {
            let numeric = (&plus[block] - &minus[block]) / (2.0 * h);
            let error = largest(&(exact - &numeric));
            let bound = 1e-4 * largest(exact).max(largest(&numeric)).max(1.0);
            assert!(
                error < bound,
                "{nu:?} double_penalty={double_penalty} block {block}: the derivative is off by \
                 {error:.3e}, more than {bound:.3e} (#1122)"
            );
        }
    }
}

#[test]
fn matern_double_penalty_log_kappa_first_derivative_matches_finite_difference() {
    check(&Array2::from(grid(6)), &near_duplicate_centers(), true, 0.0, 1e-6);
}

#[test]
fn matern_penalty_log_kappa_first_derivative_matches_finite_difference() {
    let points = [[0.0, 0.0], [0.2, 0.4], [0.7, 0.1], [1.0, 0.8], [1.3, 1.1], [0.5, 0.9]];
    let points = Array2::from(points.to_vec());
    check(&points, &points, false, 0.3, 1e-5);
}

/// A fit chooses the centers and takes out the constant at its first κ, and holds both
/// while κ moves on. A loose fit of the two once moved the derivative of the design.
#[test]
fn matern_design_derivative_holds_away_from_the_first_length_scale() {
    let mut rng = TestRng::new(1122);
    let data = Array2::from_shape_simple_fn((150, 2), || rng.unit());
    for nu in [MaternNu::ThreeHalves, MaternNu::FiveHalves] {
        for (first, rho) in [(0.0, 0.0), (0.0, 0.6), (0.0, -0.6), (-0.4, 0.8)] {
            let cold = MaternBasisSpec {
                center_strategy: CenterStrategy::Auto(Box::new(CenterStrategy::FarthestPoint {
                    num_centers: 40,
                })),
                periodic: None,
                length_scale: MaternLengthScale::fixed(f64::exp(-first)),
                nu,
                include_intercept: false,
                double_penalty: false,
                identifiability: MaternIdentifiability::CenterSumToZero,
                aniso_log_scales: None,
            };
            let built = build_matern_basis(data.view(), &cold).expect("the first basis");
            let BasisMetadata::Matern {
                centers,
                identifiability_transform: Some(transform),
                ..
            } = built.metadata
            else {
                panic!("the metadata are {:?}", built.metadata);
            };
            let at = |rho: f64| MaternBasisSpec {
                center_strategy: CenterStrategy::UserProvided(centers.clone()),
                length_scale: MaternLengthScale::fixed((-rho).exp()),
                identifiability: MaternIdentifiability::FrozenTransform {
                    transform: transform.clone(),
                },
                ..cold.clone()
            };
            let design = |rho: f64| {
                build_matern_basis(data.view(), &at(rho)).expect("a basis").design.to_dense()
            };
            let exact = build_matern_basis_log_kappa_derivatives(data.view(), &at(rho))
                .expect("the derivatives")
                .implicit_operator
                .expect("the operator of the design")
                .materialize_first(0)
                .expect("the derivative of the design");
            let numeric = (design(rho + 1e-6) - design(rho - 1e-6)) / 2e-6;
            assert!(largest(&exact) > 1e-3, "{nu:?}: the derivative is zero");
            let error = largest(&(exact - numeric));
            assert!(error < 1e-5, "{nu:?}, from {first} to {rho}: off by {error:.3e}");
        }
    }
}

#[test]
fn matern_derivatives_are_finite_at_extreme_length_scales() {
    let points = Array2::from(vec![[0.0, 0.0], [0.5, 0.2], [1.0, 0.9], [1.5, 1.2]]);
    for rho in [-20.0_f64, 20.0] {
        let spec = MaternBasisSpec {
            center_strategy: CenterStrategy::UserProvided(points.clone()),
            periodic: None,
            length_scale: MaternLengthScale::fixed((-rho).exp()),
            nu: MaternNu::SevenHalves,
            include_intercept: false,
            double_penalty: false,
            identifiability: Default::default(),
            aniso_log_scales: None,
        };
        let design = build_matern_basis_log_kappa_derivatives(points.view(), &spec)
            .expect("the derivatives")
            .implicit_operator
            .expect("the operator of the design");
        for matrix in [design.materialize_first(0), design.materialize_second_diag(0)] {
            let matrix = matrix.expect("a derivative of the design");
            assert!(matrix.iter().all(|v| v.is_finite()), "log κ = {rho}: {matrix}");
        }
    }
}
