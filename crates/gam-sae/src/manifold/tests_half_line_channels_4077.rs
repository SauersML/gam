#![cfg(test)]
//! #4077 / #2822 — finite differences of the half-line mass's derivative channels at slots an
//! interval atom pins at an active bound.
//!
//! `tests_interval_active_bound_3438` differences the ARD partial, which contracts the
//! θ-adjoint along the one response direction. Here the θ-adjoint is differenced along an
//! arbitrary inner direction, the crosscoder span leg is differenced on its own, and the
//! complete outer gradient is differenced through the value each fit reports: for the plain
//! objective, a crosscoder block, and the global dispersion with and without a null dimension.

use super::construction::PinnedHalfLineSlot;
use super::tests_interval_active_bound_3438::{
    converged_interval_state, displaced_interval, fitted_cache,
};
use super::tests_kappa_outer_gradient_2935::richardson;
use super::*;
use ndarray::{Array1, s};

/// The θ-adjoint is the derivative of `Σ_u c_u` in full `log|A|` units along any direction that
/// leaves the pinned coordinates still, and `row_curvature` / `border_curvature` are the
/// Jacobian of the raw slot gradient `g_u`.
#[test]
fn half_line_theta_adjoint_is_the_inner_derivative_of_the_mass_4077() {
    let (mut term, target, rho) = converged_interval_state();
    let (_, cache) = fitted_cache(&mut term, &target, &rho);
    let slots_at = |scale: f64, direction: &SaeArrowVector| -> Vec<PinnedHalfLineSlot> {
        let mut moved = displaced_interval(&term, direction, scale);
        moved
            .refresh_basis_from_current_coords()
            .expect("the basis refreshes at the displaced coordinates");
        moved
            .pinned_half_line_slots(&rho, target.view(), &cache)
            .expect("half-line operands at the displaced state")
    };
    let pinned_rows: Vec<usize> =
        term.last_pinned_bound_slots.iter().map(|&(row, _)| row).collect();
    let direction = SaeArrowVector {
        t: Array1::from_shape_fn(term.n_obs(), |row| {
            if pinned_rows.contains(&row) { 0.0 } else { 0.7 - 0.11 * row as f64 }
        }),
        beta: Array1::from_shape_fn(cache.k, |j| 0.31 - 0.07 * j as f64),
    };
    let slots = slots_at(0.0, &direction);
    assert!(!slots.is_empty(), "no slot is pinned at the fitted state");
    let (_, gamma) = term
        .pinned_half_line_channels(&rho, target.view(), &cache)
        .expect("the channels price at the fitted state")
        .expect("a pinned slot has half-line channels");

    let step = 1.0e-4_f64;
    let mass = |scale: f64| -> f64 {
        slots_at(scale, &direction).iter().map(PinnedHalfLineSlot::log_det_correction).sum()
    };
    let slope = |h: f64| (mass(h) - mass(-h)) / (2.0 * h);
    let (mass_fd, spread) = richardson(slope(step), slope(0.5 * step));
    let analytic = gamma.t.dot(&direction.t) + gamma.beta.dot(&direction.beta);
    let tolerance = 10.0 * spread + 1.0e-6 * mass_fd.abs().max(1.0);
    assert!(
        (analytic - mass_fd).abs() <= tolerance,
        "the θ-adjoint {analytic:.12e} is not the mass's inner derivative {mass_fd:.12e} \
         (tolerance {tolerance:.3e})"
    );

    let (plus, minus) = (slots_at(step, &direction), slots_at(-step, &direction));
    for (slot, (up, down)) in slots.iter().zip(plus.iter().zip(&minus)) {
        let fd = (up.gradient - down.gradient) / (2.0 * step);
        let base = cache.row_offsets[slot.row];
        let row = direction.t.slice(s![base..base + slot.row_curvature.len()]);
        let border: f64 =
            slot.border_curvature.iter().map(|&(index, value)| value * direction.beta[index]).sum();
        let analytic = slot.row_curvature.dot(&row) + border;
        assert!(
            (analytic - fd).abs() <= 1.0e-6 * fd.abs().max(1.0e-3),
            "slot {}: the raw curvature row gives dg_u = {analytic:.12e}, measured {fd:.12e}",
            slot.index
        );
    }
}

/// #2231 — with a crosscoder block installed, the span leg reads `∂σ_u/∂log λ` off one probe of
/// the target scaled by 1.5, and the block's implicit right-hand side carries `∂g_u/∂log λ`.
#[test]
fn crosscoder_span_leg_is_the_block_derivative_of_the_slot_operands_4077() {
    let (mut term, target, mut rho) = converged_interval_state();
    let (_, cache) = fitted_cache(&mut term, &target, &rho);
    rho.log_lambda_block = vec![0.0];
    term.crosscoder_pricing_spans = Some((0, vec![target.ncols()]));
    let (trace, _) = term
        .pinned_half_line_channels(&rho, target.view(), &cache)
        .expect("the channels price with a block installed")
        .expect("a pinned slot has half-line channels");
    let rhs = term
        .crosscoder_block_ift_rhs(&cache, target.view(), 0..target.ncols())
        .expect("the block's implicit right-hand side");

    // The target enters scaled by √λ and both operands are affine in it.
    let slots_at = |log_lambda: f64| {
        term.pinned_half_line_slots(&rho, (&target * (0.5 * log_lambda).exp()).view(), &cache)
            .expect("half-line operands at the scaled target")
    };
    let h = 1.0e-4_f64;
    let (plus, minus) = (slots_at(h), slots_at(-h));
    let mut curvature_leg = 0.0_f64;
    for (slot, (up, down)) in slots_at(0.0).iter().zip(plus.iter().zip(&minus)) {
        curvature_leg += 0.5 * slot.curvature_coefficient() * (up.curvature - down.curvature)
            / (2.0 * h);
        let gradient_fd = (up.gradient - down.gradient) / (2.0 * h);
        assert!(
            (rhs.t[slot.index] - gradient_fd).abs() <= 1.0e-6 * gradient_fd.abs().max(1.0e-3),
            "slot {}: the block right-hand side {:.12e} is not ∂g_u/∂log λ = {gradient_fd:.12e}",
            slot.index,
            rhs.t[slot.index]
        );
    }
    let entry = trace[rho.block_flat_range().start];
    assert!(
        curvature_leg.abs() > 1.0e-6 && (entry - curvature_leg).abs() <= 1.0e-6 * curvature_leg.abs(),
        "the block trace {entry:.12e} is not the slots' curvature leg {curvature_leg:.12e}"
    );
}

/// Every entry of the outer gradient is the derivative of the value `fit_at_fixed_rho` reports,
/// each arm through its own inner solve from the same state, with slots pinned throughout.
fn assert_outer_gradient_is_the_repriced_derivative(
    label: &str,
    log_lambda_block: Vec<f64>,
    install: impl Fn(SaeManifoldOuterObjective) -> Result<SaeManifoldOuterObjective, String>,
) {
    let (state, target, mut rho) = converged_interval_state();
    rho.log_lambda_block = log_lambda_block;
    let priced = |flat: &Array1<f64>| -> (SaeManifoldOuterObjective, f64) {
        let mut arm = install(SaeManifoldOuterObjective::new(
            state.clone(),
            target.clone(),
            None,
            rho.clone(),
            60,
            0.4,
            1.0e-8,
            1.0e-8,
        ))
        .unwrap_or_else(|err| panic!("{label}: the objective installs: {err}"));
        arm.fit_at_fixed_rho(flat.view())
            .unwrap_or_else(|err| panic!("{label}: the arm at {flat} prices: {err}"));
        let value = arm
            .terminal_penalized_quasi_laplace_criterion
            .unwrap_or_else(|| panic!("{label}: the arm at {flat} reports no value"));
        (arm, value)
    };
    let centre = rho
        .clone()
        .for_assignment(&state.assignment)
        .flat_coordinates();
    let (mut fitted, value) = priced(&centre);
    let pinned = fitted.term.last_pinned_bound_slots.clone();
    assert!(!pinned.is_empty(), "{label}: no slot is pinned at the fitted state");
    let at = fitted.baseline_rho.clone();
    let evaluation = fitted
        .evaluate_outer_criterion_route(&at, true, false)
        .unwrap_or_else(|err| panic!("{label}: the dense route prices the fitted state: {err:?}"));
    assert!(
        (evaluation.cost - value).abs() <= 1.0e-9 * value.abs().max(1.0),
        "{label}: the dense route prices {} where the fit reports {value}",
        evaluation.cost
    );
    let analytic = fitted
        .analytic_gradient_for_outer_evaluation(&at, &evaluation)
        .unwrap_or_else(|err| panic!("{label}: the dense route differentiates the fit: {err:?}"));
    assert_eq!(analytic.len(), centre.len());
    for coordinate in 0..centre.len() {
        let slope = |h: f64| -> f64 {
            let value_at = |shift: f64| {
                let mut moved = centre.clone();
                moved[coordinate] += shift;
                let (arm, value) = priced(&moved);
                assert_eq!(
                    arm.term.last_pinned_bound_slots, pinned,
                    "{label}: the pinned set moved with coordinate {coordinate}"
                );
                value
            };
            (value_at(h) - value_at(-h)) / (2.0 * h)
        };
        let (derivative, spread) = richardson(slope(1.25e-2), slope(6.25e-3));
        println!(
            "[#4077 {label}] coordinate {coordinate}: analytic {:.12e} repriced {derivative:.12e} \
             (spread {spread:.3e})",
            analytic[coordinate]
        );
        let tolerance = 10.0 * spread + 1.0e-8 * derivative.abs().max(1.0);
        assert!(
            (analytic[coordinate] - derivative).abs() <= tolerance,
            "{label}: gradient entry {coordinate} is {:.12e}, the repriced value's derivative is \
             {derivative:.12e} (tolerance {tolerance:.3e})",
            analytic[coordinate]
        );
    }
}

#[test]
fn outer_gradient_is_the_repriced_derivative_with_pinned_slots_4077() {
    assert_outer_gradient_is_the_repriced_derivative("plain", Vec::new(), Ok);
}

#[test]
fn crosscoder_block_gradient_is_the_repriced_derivative_with_pinned_slots_4077() {
    assert_outer_gradient_is_the_repriced_derivative("crosscoder block", vec![0.0], |objective| {
        objective.with_crosscoder_blocks(1, vec![1])
    });
}

#[test]
fn global_dispersion_gradient_is_the_repriced_derivative_with_pinned_slots_2822() {
    for extra_null_dims in [0, 1] {
        assert_outer_gradient_is_the_repriced_derivative(
            &format!("global dispersion, {extra_null_dims} extra null dimensions"),
            vec![0.0],
            |objective| objective.with_global_dispersion(extra_null_dims),
        );
    }
}
