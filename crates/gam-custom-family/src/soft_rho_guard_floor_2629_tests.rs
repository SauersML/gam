#![cfg(test)]
//! The custom-family outer criterion, which the gamlss mean-wiggle and spatial-adaptive fits take
//! too, carries no soft ρ-guard barrier (#2629). The barrier's gradient would be a standing 1.3e-7
//! at every saturated ρ, which no convergence clears.

use super::*;
use crate::tests::{OneBlockGaussianFamily, test_design_hyper_layout};
use ndarray::array;

/// As `λ → ∞` the fit runs onto the penalty's null space and the outer gradient is `c·e^{−ρ}`, so
/// `g·e^ρ` is one constant. A floor in the gradient would grow in it by `e⁹` from the first rung to
/// the last.
#[test]
fn the_custom_family_engine_carries_no_soft_rho_guard_floor_2629() {
    const N: usize = 64;
    let design = Array2::from_shape_fn((N, 4), |(row, column)| {
        let x = -1.5 + 3.0 * (row as f64 + 0.5) / N as f64;
        [1.0, x, x * x, (2.1 * x).sin()][column]
    });
    let family = OneBlockGaussianFamily { y: design.dot(&array![0.4, 0.8, -0.3, 0.5]) };
    let specs = [ParameterBlockSpec {
        penalties: vec![PenaltyMatrix::Dense(Array2::from_diag(&array![0.0, 1.0, 1.0, 1.0]))],
        nullspace_dims: vec![1],
        initial_log_lambdas: Array1::zeros(1),
        initial_beta: Some(Array1::zeros(4)),
        ..gam_problem::test_support::spec_from_dense("gaussian_face", design)
    }];
    let options = BlockwiseFitOptions {
        use_outer_hessian: false,
        ..BlockwiseFitOptions::default()
    };
    let face = [21.0, 24.0, 27.0, 30.0].map(|rho: f64| {
        let result = evaluate_custom_family_joint_hyper(
            &family,
            &specs,
            &options,
            &array![rho],
            &test_design_hyper_layout(vec![vec![]]),
            None,
            EvalMode::ValueAndGradient,
        )
        .unwrap_or_else(|error| panic!("rho={rho}: {error}"));
        assert!(result.inner_converged, "rho={rho}: the gradient is one at a mode only");
        assert_eq!(result.gradient.len(), 1);
        result.gradient[0] * rho.exp()
    });
    let least = face.iter().copied().fold(f64::INFINITY, f64::min);
    let most = face.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    assert!(
        face.iter().all(|constant| constant.is_finite()) && least * most > 0.0,
        "the gradient is not the face of this fixture: g·e^rho = {face:?}"
    );
    assert!(
        most - least <= 1.0e-4 * most.abs().max(least.abs()),
        "something beside the face is in the gradient: g·e^rho = {face:?}"
    );
}
