//! The derivatives of the multinomial information that are formed for all axes at once, against the
//! derivative along one axis at a time (#2612).

use gam_models::MultinomialFamily;
use gam_models::custom_family::{CustomFamily, ParameterBlockState, PenaltyMatrix};
use ndarray::{Array1, Array2};
use std::sync::Arc;

/// Four classes, so three blocks, with three columns each.
const COLUMNS: usize = 3;
const AXES: usize = 3 * COLUMNS;

fn fixture() -> (MultinomialFamily, Vec<ParameterBlockState>) {
    let response =
        Array2::from_shape_fn((7, 4), |(row, k)| f64::from(u8::from((2 * row + 1) % 4 == k)));
    let design = Arc::new(Array2::from_shape_fn((7, COLUMNS), |(row, column)| {
        let phase = (row + 2 * column + 1) as f64;
        phase.sin() + 0.3 * (phase / 2.0).cos()
    }));
    let penalties = Arc::new(vec![PenaltyMatrix::Dense(Array2::eye(COLUMNS))]);
    let states = (0..3).map(|class| {
        let beta = Array1::from_shape_fn(COLUMNS, |column| {
            0.13 * (class + 1) as f64 - 0.07 * (column + 1) as f64
        });
        ParameterBlockState { eta: design.dot(&beta), beta }
    });
    let states = states.collect();
    let family = MultinomialFamily::new(response, Array1::ones(7), 4, design, penalties);
    (family.expect("a family"), states)
}

fn axis(axis: usize) -> Array1<f64> {
    Array1::from_shape_fn(AXES, |j| f64::from(u8::from(j == axis)))
}

fn assert_close(what: &str, found: f64, expected: f64) {
    let limit = 2e-10 * (1.0 + expected.abs());
    assert!((found - expected).abs() <= limit, "{what}: {found:.16e}, {expected:.16e}");
}

#[test]
fn contracted_jeffreys_trace_hessian_matches_every_pairwise_axis() {
    let (family, states) = fixture();
    let specs = family.build_block_specs();
    let weight = Array2::from_shape_fn((AXES, AXES), |(i, j)| ((i + j + 1) as f64).sin());
    let contracted = family
        .joint_jeffreys_information_contracted_trace_hessian_with_specs(&states, &specs, &weight)
        .expect("no error")
        .expect("a contraction");
    for ((left, right), &found) in contracted.indexed_iter() {
        let second = family
            .exact_newton_joint_hessiansecond_directional_derivative(
                &states,
                &axis(left),
                &axis(right),
            )
            .expect("no error")
            .expect("a second derivative");
        assert_close(&format!("axes {left}, {right}"), found, (&weight * &second).sum());
    }
    assert_eq!(contracted.dim(), (AXES, AXES));
}

#[test]
fn batched_jeffreys_axis_derivatives_match_the_defining_directional_hooks() {
    let (family, states) = fixture();
    let specs = family.build_block_specs();
    let fixed = Array1::from_shape_fn(AXES, |j| 0.17 * (j + 1) as f64 - 0.31);
    let first = family
        .joint_jeffreys_information_directional_derivative_all_axes_with_specs(&states, &specs)
        .expect("no error")
        .expect("first derivatives");
    let second = family
        .joint_jeffreys_information_second_directional_all_axes_with_specs(&states, &specs, &fixed)
        .expect("no error")
        .expect("second derivatives");
    assert_eq!([first.len(), second.len()], [AXES; 2]);
    for (j, (first, second)) in first.iter().zip(&second).enumerate() {
        let one = family
            .joint_jeffreys_information_directional_derivative_with_specs(&states, &specs, &axis(j))
            .expect("no error")
            .expect("a first derivative");
        let two = family
            .joint_jeffreys_information_second_directional_derivative_with_specs(
                &states,
                &specs,
                &fixed,
                &axis(j),
            )
            .expect("no error")
            .expect("a second derivative");
        for (what, found, expected) in [("first", first, one), ("second", second, two)] {
            assert_eq!(found.dim(), expected.dim());
            for (found, expected) in found.iter().zip(&expected) {
                assert_close(&format!("{what} derivative, axis {j}"), *found, *expected);
            }
        }
    }
}
