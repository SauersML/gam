//! Finite-difference check of the Matérn penalty derivatives in `ψ = log κ`
//! (#1122), on both penalty paths and for every block they emit.
//!
//! The κ search stalled at its iteration cap with a large gradient left over,
//! because a penalty derivative disagreed with the penalty:
//!
//! * with `double_penalty` the `DoublePenaltyNullspace` block's derivative was
//!   set to zero, although its function metric moves with κ;
//! * without it, the stiffness operator's mixed-curvature term used a wrong
//!   chain rule.

use gam::terms::basis::{
    CenterStrategy, MaternBasisSpec, MaternLengthScale, MaternNu, build_matern_basis,
    build_matern_basis_log_kappa_derivatives,
};
use ndarray::Array2;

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
            let largest = |m: &Array2<f64>| m.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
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
