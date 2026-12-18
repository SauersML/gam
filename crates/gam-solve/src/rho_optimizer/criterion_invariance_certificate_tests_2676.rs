//! A direction the criterion does not depend on is no saddle, whatever rounding makes of it
//! (#2676).
//!
//! A criterion sees `λ = exp(ρ)` through `Σ λᵢSᵢ` alone, so `Σ wᵢSᵢ = 0` makes it constant along
//! `λ + s·w`. In `ρ` that is the direction `t = w/λ`, where
//!
//! ```text
//! tᵀ(H + diag|g|)t = 2·Σ max(gₖ, 0)·tₖ².
//! ```
//!
//! With negative slopes on `t` this is exactly zero, and the sign of a computed one is the sign of
//! an error. The certificate therefore judges the curvature off the declared directions, and reads
//! on them how large the errors of its Hessian are (#2748).

use crate::rho_optimizer::run::{
    certificate_hessian_is_psd_off_railed_above_gradient_floor as convex,
    interior_curvature_floor_clearance, measured_outer_curvature_resolution,
};
use ndarray::{Array1, Array2, array};

/// Three penalties of which the last is a multiple of the first, at a point where the slopes of
/// both are negative: the Hessian and the gradient in `ρ`, and the direction `t`. The criterion
/// curves upwards in the two directions it depends on.
fn one_penalty_twice() -> (Array2<f64>, Array1<f64>, Array2<f64>) {
    let share = 0.75_f64;
    let lambdas = array![1.5, 4.0, 1.5 / share];
    let moved = Array2::from_diag(&lambdas).dot(&array![[1.0, 0.0], [0.0, 1.0], [share, 0.0]]);
    let gradient = moved.dot(&array![-3.0e-5_f64, 7.0e-6]);
    let curvature = array![[0.8_f64, -0.2], [-0.2, 0.5]];
    let hessian = moved.dot(&curvature).dot(&moved.t()) + Array2::from_diag(&gradient);
    let along = array![[share / lambdas[0]], [0.0], [-1.0 / lambdas[2]]];
    let length = along.iter().map(|entry| entry * entry).sum::<f64>().sqrt();
    (hessian, gradient, along / length)
}

/// An error of half the largest slope along `t` turns the verdict one way or the other as long as
/// `t` is judged, and does nothing once it is declared. A real saddle is refused either way.
#[test]
fn the_verdict_does_not_hang_on_a_direction_nothing_depends_on_2676() {
    let (hessian, gradient, along) = one_penalty_twice();
    let slope = gradient.iter().fold(0.0_f64, |largest, slope| largest.max(slope.abs()));
    let error = along.dot(&along.t()) * (0.5 * slope);
    let mut saddle = hessian.clone();
    saddle[[1, 1]] = -1.5;
    for (hessian, undeclared, declared) in [
        (&hessian - &error, false, true),
        (&hessian + &error, true, true),
        (saddle, false, false),
    ] {
        assert_eq!(convex(&hessian, &[], &gradient, None), Some(undeclared), "{hessian}");
        assert_eq!(convex(&hessian, &[], &gradient, Some(&along)), Some(declared), "{hessian}");
    }

    // The curvature the refusal names is that of the directions it judged.
    let least = |along| interior_curvature_floor_clearance(&hessian, &[], &gradient, along);
    let (raw, judged) = (least(None).expect("finite"), least(Some(&along)).expect("finite"));
    assert!(raw.interior_min_eigenvalue < 1.0e-4, "{}", raw.interior_min_eigenvalue);
    assert!(judged.interior_min_eigenvalue > 1.0e-3, "{}", judged.interior_min_eigenvalue);
    assert_eq!(raw.gradient_floor, judged.gradient_floor);
}

/// A coordinate held on its face is not judged, and hides no other.
#[test]
fn the_curvature_of_a_railed_coordinate_is_not_judged() {
    let hessian = Array2::from_diag(&array![1.0, -3.0, 2.0]);
    for (railed, verdict) in [(1, true), (0, false)] {
        assert_eq!(convex(&hessian, &[railed], &Array1::zeros(3), None), Some(verdict));
    }
}

/// Without slopes the curvature along `t` is an error and nothing else. A negative curvature
/// elsewhere is a saddle when it is larger than that error, and what passes without an error
/// passes with one.
#[test]
fn a_curvature_within_the_measured_error_is_no_saddle_2748() {
    let half = 0.5_f64.sqrt();
    let along = array![[half], [0.0], [-half]];
    let across = array![[half], [0.0], [half]];
    let gradient = Array1::zeros(3);
    for (fall, error, verdict) in [
        (5.0e-7, 0.0, false),
        (5.0e-7, 1.0e-6, true),
        (1.0e-5, 1.0e-6, false),
        (1.0e-12, 0.0, true),
        (1.0e-12, 1.0e-6, true),
    ] {
        let mut hessian = across.dot(&across.t()) + along.dot(&along.t()) * error;
        hessian[[1, 1]] = -fall;
        let measured = measured_outer_curvature_resolution(&hessian, &[], &gradient, Some(&along));
        let measured = measured.expect("a finite Hessian");
        assert!((measured - error).abs() <= 64.0 * f64::EPSILON, "{measured} for {error}");
        assert_eq!(convex(&hessian, &[], &gradient, Some(&along)), Some(verdict), "{fall}");
        let undeclared = measured_outer_curvature_resolution(&hessian, &[], &gradient, None);
        assert_eq!(undeclared, Some(0.0));
    }
}
