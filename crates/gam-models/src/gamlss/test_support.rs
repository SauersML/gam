//! Shared test-only oracles for the gamlss family stack.
//!
//! Items here exist purely to pin production fast paths against a dense,
//! single-source reference. They are exercised from more than one gamlss test
//! module (the `dispersion_family` unit tests and the family-level behaviour
//! tests in `tests.rs`), so they live at the common parent.

use super::channel_rows::ChannelRow;
use super::dispersion_family::{DispersionFamilyKind, DispersionRow};
use crate::custom_family::{CustomFamily, ParameterBlockSpec, ParameterBlockState};
use gam_problem::custom_family::jeffreys_rotated_axis_rows;
use ndarray::{Array1, Array2, Axis};

/// The derivatives of the Jeffreys information that `family` forms along every coefficient in one
/// walk over its rows, against its derivatives along one direction at a time.
pub(crate) fn assert_jeffreys_walks(
    family: &(impl CustomFamily + Sync),
    states: &[ParameterBlockState],
    specs: &[ParameterBlockSpec],
    u: &Array1<f64>,
) {
    let p = u.len();
    let basis = Array2::from_shape_fn((p, p.min(3)), |(i, j)| {
        (0.7 + 1.9 * i as f64 - 0.8 * j as f64).sin()
    });
    let axis = |a: usize| Array1::from_shape_fn(p, |b| if a == b { 1.0 } else { 0.0 });
    let axes = |along: &dyn Fn(&Array1<f64>) -> Result<Option<Array2<f64>>, String>| {
        (0..p)
            .map(|a| along(&axis(a)).expect("one direction").expect("the information moves"))
            .collect::<Vec<_>>()
    };
    let rotated =
        |axes: &[Array2<f64>]| jeffreys_rotated_axis_rows(axes, basis.view()).expect("rotation");
    let close = |got: &Array2<f64>, want: &Array2<f64>, label: &str| {
        assert_eq!(got.dim(), want.dim(), "{label}: shape");
        let largest = want.iter().fold(0.0_f64, |largest, v| largest.max(v.abs()));
        let worst = (got - want).iter().fold(0.0_f64, |worst, v| worst.max(v.abs()));
        assert!(largest > 1e-6, "{label}: the reference vanishes");
        assert!(worst <= 1e-11 * largest, "{label}: {worst:.3e} off on a scale of {largest:.3e}");
    };

    let first = axes(&|axis| {
        family.joint_jeffreys_information_directional_derivative_with_specs(states, specs, axis)
    });
    let walk = family
        .jeffreys_rotated_first_derivative()
        .expect("a first derivative in one walk")
        .first_directional_rotated_all_axes(states, specs, basis.view())
        .expect("first derivative");
    close(&walk, &rotated(&first), "first derivative");

    let weight = Array2::from_shape_fn((p, p), |(i, j)| (1.3 * (i + j) as f64).cos());
    let slope = family
        .joint_jeffreys_information_trace_slope_with_specs(states, specs, &weight)
        .expect("slope of a trace")
        .expect("the information moves");
    let want: Array1<f64> = first.iter().map(|axis| (axis * &weight).sum()).collect();
    close(&slope.insert_axis(Axis(1)), &want.insert_axis(Axis(1)), "slope of a trace");

    let second = [u.clone(), u.mapv(|entry| 0.4 - entry * entry)].map(|u| {
        let second = axes(&|axis| {
            family.joint_jeffreys_information_second_directional_derivative_with_specs(
                states, specs, &u, axis,
            )
        });
        (u, second)
    });
    let directions = second.each_ref().map(|(u, _)| u.clone());
    let mut seen = Vec::new();
    let formed = family
        .joint_jeffreys_information_second_directional_rotated_all_axes_each_with_specs(
            states,
            specs,
            &directions,
            basis.view(),
            &mut |index, walk| {
                close(&walk, &rotated(&second[index].1), "second derivative");
                seen.push(index);
                Ok(())
            },
        )
        .expect("second derivative");
    assert!(formed && seen == [0, 1], "a second derivative for each direction, got {seen:?}");

    let kernels: Vec<Array2<f64>> = (0..p)
        .map(|b| {
            Array2::from_shape_fn((p, p), |(i, j)| {
                (0.3 * b as f64 + 1.1 * (i + j) as f64).cos() + 0.2 * (i * j) as f64
            })
        })
        .collect();
    let mut seen = Vec::new();
    family
        .jeffreys_axis_contractions()
        .expect("contractions in one walk")
        .second_directional_axis_contractions_each(
            states,
            specs,
            &directions,
            &|| kernels.clone(),
            &mut |index, walk| {
                let want = Array2::from_shape_fn((p, p), |(a, b)| {
                    (&second[index].1[a] * &kernels[b]).sum()
                });
                close(&walk, &want, "contractions of the second derivative");
                seen.push(index);
                Ok(())
            },
        )
        .expect("contractions");
    assert_eq!(seen, [0, 1], "contractions for each direction");

    let Some(third) = family.jeffreys_third_information_derivative() else { return };
    let [u, v] = &directions;
    let every_axis = third
        .third_directional_all_axes(states, specs, u, v)
        .expect("third derivative")
        .expect("the family declares it");
    let walk = third
        .third_directional_rotated_all_axes(states, specs, u, v, basis.view())
        .expect("rotated third derivative")
        .expect("the family declares it");
    close(&walk, &rotated(&every_axis), "third derivative");

    // The families with a third derivative also contract the second one with a fixed matrix.
    let contracted = family
        .joint_jeffreys_information_contracted_trace_hessian_with_specs(states, specs, &kernels[0])
        .expect("contracted trace")
        .expect("the family contracts its information");
    let mut traces = Array2::<f64>::zeros((p, p));
    for a in 0..p {
        let second = axes(&|b| {
            family.joint_jeffreys_information_second_directional_derivative_with_specs(
                states, specs, &axis(a), b,
            )
        });
        for (b, second) in second.iter().enumerate() {
            traces[[a, b]] = (second * &kernels[0]).sum();
        }
    }
    close(&contracted, &traces, "contracted trace of the second derivative");
}

fn upper(matrix: [[f64; 2]; 2]) -> (f64, f64, f64) {
    (matrix[0][0], matrix[0][1], matrix[1][1])
}

/// The entries `(μμ, μd, dd)` of a dispersion row's Hessian of the loss.
pub(crate) fn dispersion_row_observed_hessian_weights(
    kind: DispersionFamilyKind,
    yi: f64,
    eta_mu: f64,
    eta_d: f64,
    prior_weight: f64,
) -> (f64, f64, f64) {
    upper(DispersionRow::at(kind, yi, eta_mu, eta_d, prior_weight, 2).gradient_hessian().1)
}

/// The derivative of [`dispersion_row_observed_hessian_weights`] along `(du_mu, du_d)`.
pub(crate) fn dispersion_row_observed_hessian_directional(
    kind: DispersionFamilyKind,
    yi: f64,
    eta_mu: f64,
    eta_d: f64,
    prior_weight: f64,
    du_mu: f64,
    du_d: f64,
) -> (f64, f64, f64) {
    upper(DispersionRow::at(kind, yi, eta_mu, eta_d, prior_weight, 3).third(&[du_mu, du_d]))
}
