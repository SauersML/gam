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

/// What the Jeffreys information of `family` forms along every coefficient in one walk over its
/// rows, against its derivatives along one direction at a time.
pub(crate) fn assert_jeffreys_walks(
    family: &(impl CustomFamily + Clone + Send + Sync + 'static),
    states: &[ParameterBlockState],
    specs: &[ParameterBlockSpec],
    u: &Array1<f64>,
) {
    let p = u.len();
    let information = family.joint_jeffreys_information(states, specs);
    let basis = Array2::from_shape_fn((p, p.min(3)), |(i, j)| {
        (0.7 + 1.9 * i as f64 - 0.8 * j as f64).sin()
    });
    let axis = |a: usize| Array1::from_shape_fn(p, |b| if a == b { 1.0 } else { 0.0 });
    let axes = |fixed: &[&Array1<f64>]| {
        (0..p)
            .map(|a| {
                let axis = axis(a);
                let along: Vec<&Array1<f64>> = fixed.iter().copied().chain([&axis]).collect();
                information.matrix(&along).expect("one direction")
            })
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

    let first = axes(&[]);
    let walk = information.along_each_within(&[], basis.view()).expect("first derivative");
    close(&walk, &rotated(&first), "first derivative");

    let weight = Array2::from_shape_fn((p, p), |(i, j)| (1.3 * (i + j) as f64).cos());
    let slope = information
        .trace_gradient(&weight)
        .expect("slope of a trace")
        .expect("the rows have a pass for it");
    let want: Array1<f64> = first.iter().map(|axis| (axis * &weight).sum()).collect();
    close(&slope.insert_axis(Axis(1)), &want.insert_axis(Axis(1)), "slope of a trace");

    let directions = [u.clone(), u.mapv(|entry| 0.4 - entry * entry)];
    let second = directions.each_ref().map(|u| axes(&[u]));
    let mut seen = Vec::new();
    information
        .each_along_within(&directions, basis.view(), &mut |index, walk| {
            close(&walk, &rotated(&second[index]), "second derivative");
            seen.push(index);
            Ok(())
        })
        .expect("second derivative");
    assert_eq!(seen, [0, 1], "a second derivative for each direction");

    let kernels: Vec<Array2<f64>> = (0..p)
        .map(|b| {
            Array2::from_shape_fn((p, p), |(i, j)| {
                (0.3 * b as f64 + 1.1 * (i + j) as f64).cos() + 0.2 * (i * j) as f64
            })
        })
        .collect();
    let contracted = information
        .along_each_against(&directions, &|| kernels.clone())
        .expect("contractions")
        .expect("the rows have a pass for them");
    assert_eq!(contracted.len(), 2, "contractions for each direction");
    for (walk, second) in contracted.iter().zip(&second) {
        let want = Array2::from_shape_fn((p, p), |(a, b)| (&second[a] * &kernels[b]).sum());
        close(walk, &want, "contractions of the second derivative");
    }

    if family.jeffreys_information_order() < 3 {
        return;
    }
    let fixed = directions.each_ref();
    let walk = information.along_each_within(&fixed, basis.view()).expect("third derivative");
    close(&walk, &rotated(&axes(&fixed)), "third derivative");

    let curvature = information
        .trace_curvature(&kernels[0], &[])
        .expect("curvature of a trace")
        .expect("the rows have a pass for it");
    let mut want = Array2::<f64>::zeros((p, p));
    for a in 0..p {
        for (b, second) in axes(&[&axis(a)]).iter().enumerate() {
            want[[a, b]] = (second * &kernels[0]).sum();
        }
    }
    close(&curvature, &want, "curvature of a trace");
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
