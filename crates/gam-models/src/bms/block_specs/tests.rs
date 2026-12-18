#![cfg(test)]
//! Which directions of the slope the data can tell from the marginal surface, and when they identify
//! a frailty.

use super::*;
use ndarray::{Axis, array};

/// A learned frailty scales the slope, so only a fixed part of the slope that its design cannot
/// absorb identifies it (#3059). The fixed part is the pilot's 0.8 and the offset.
#[test]
fn a_frailty_is_identified_by_a_fixed_slope_outside_the_span_3059() {
    let x = Array1::from_shape_fn(50, |i| (i as f64 * 0.37).sin() + 0.1 * i as f64);
    let one = Array1::ones(50);
    let verdict = |columns: &[&Array1<f64>], offset: &Array1<f64>| {
        let columns: Vec<_> = columns.iter().map(|column| column.view()).collect();
        let slope = ndarray::stack(Axis(1), &columns).expect("columns of one length");
        learned_frailty_identification(slope.view(), offset, 0.8)
    };
    for (columns, offset, identified) in [
        (vec![&one], Array1::zeros(50), false),
        (vec![&x], Array1::zeros(50), true),
        (vec![&one, &x], 2.5 * &x - 0.3, false),
        (vec![&one, &x], &x * &x, true),
    ] {
        let found = verdict(&columns, &offset).expect("a decision");
        let right = match found {
            FrailtyIdentification::NotIdentified { .. } => !identified,
            FrailtyIdentification::IdentifiedByOffset { surface, .. } => {
                identified && surface == 0
            }
            FrailtyIdentification::Undecided { .. } => false,
        };
        assert!(right, "{found:?}");
    }
    let refusal = verdict(&[&one], &Array1::zeros(49)).expect_err("49 offsets for 50 rows");
    assert!(refusal.contains("frailty identification"), "{refusal}");
}

/// The audit of a slope design beside a marginal intercept. Offsets and baselines are zero, so what
/// the fit sees of the marginal design is the intercept itself, and of the slope design `z` times
/// it.
fn audit(slope: &Array2<f64>, z: &Array1<f64>, row_metric: &Array1<f64>) -> ReducedSlopeOutcome {
    let zero = Array1::zeros(z.len());
    let surfaces = BmsSurfaces {
        marginal: Arc::new(Array2::ones((z.len(), 1))),
        slope: Arc::new(slope.clone()),
        marginal_offset: zero.clone(),
        slope_offset: zero,
        z: Arc::new(z.clone()),
    };
    reduced_slope_transform_effective(&surfaces, row_metric, 1.0).expect("a decision")
}

/// No column of this slope design is constant, but `z` times the first one is. The audit drops that
/// direction and keeps the one whose image is orthogonal to it, in whatever units the second column
/// is recorded (#3045).
#[test]
fn the_audit_drops_the_slope_whose_image_is_the_intercept_3045() {
    let z = array![1.0, 0.5, 1.0 / 3.0];
    let kept_image = |units: f64| {
        let slope = array![[1.0, units], [2.0, 2.0 * units], [3.0, 9.0 * units]];
        let kept = match audit(&slope, &z, &Array1::ones(3)) {
            ReducedSlopeOutcome::Reduced(kept) => kept,
            other => panic!("units {units}: one direction must be dropped, got {other:?}"),
        };
        assert_eq!(kept.ncols(), 1, "units {units}");
        let image = slope.dot(&kept.column(0)) * &z;
        let norm = image.dot(&image).sqrt() * image[2].signum();
        image / norm
    };
    let image = kept_image(1.0);
    assert!(image.sum().abs() < 1.0e-9, "{image}");
    for units in [1.0e-6, 355.0, 1.0e6] {
        let apart = kept_image(units) - &image;
        assert!(apart.iter().all(|gap| gap.abs() < 1.0e-9), "units {units}: {apart:e}");
    }
}

/// The three answers without a reduction are different things: a slope whose whole image is the
/// intercept, one that shares nothing with it in any units (#3045), and a row metric that vanished
/// on every row, as that of a separated pilot does, and so measures neither (#3217).
#[test]
fn the_audit_tells_a_confound_from_a_healthy_slope_and_from_a_vanished_metric() {
    let ones = Array1::ones(3);
    let z = array![1.0, 0.5, 1.0 / 3.0];
    let confounded = array![[1.0], [2.0], [3.0]];
    for live in [&ones, &array![0.0, 1.0, 0.0]] {
        let found = audit(&confounded, &z, live);
        assert!(matches!(found, ReducedSlopeOutcome::FullyConfounded), "{live}: {found:?}");
    }
    let found = audit(&confounded, &z, &Array1::zeros(3));
    assert!(matches!(found, ReducedSlopeOutcome::VanishingMetric), "{found:?}");

    let z = array![1.0, 2.0, 3.0];
    for units in [1.0, 355.0, 1.0e4, 1.0e8, 1.0e-8] {
        let healthy = array![[1.0, 0.0], [0.0, units], [0.0, 0.0]];
        let found = audit(&healthy, &z, &ones);
        assert!(matches!(found, ReducedSlopeOutcome::FullRank), "units {units}: {found:?}");
    }
}

/// A direction is kept for the curvature the joint Hessian forms, not for its angle (#3045). The
/// image of this slope is the intercept plus `δ` times an independent column, so its curvature is
/// `sin²θ ≈ δ²/2`. At `δ = 1e-9` that is 5e-19, far inside the 1e-13 within which a sum over the
/// rows is formed, although `sin θ` is far above the 9e-14 to which an angle is known.
#[test]
fn the_audit_drops_a_direction_the_hessian_cannot_resolve_3045() {
    const ROWS: usize = 400;
    let z = Array1::from_shape_fn(ROWS, |i| 0.5 + (i as f64 * 0.37).sin().abs());
    let with = |delta: f64| {
        let slope = Array2::from_shape_fn((ROWS, 1), |(i, _)| {
            (1.0 + delta * (i as f64 * 0.71).cos()) / z[i]
        });
        audit(&slope, &z, &Array1::ones(ROWS))
    };
    let (lost, resolved) = (with(1.0e-9), with(1.0e-3));
    assert!(matches!(lost, ReducedSlopeOutcome::FullyConfounded), "{lost:?}");
    assert!(matches!(resolved, ReducedSlopeOutcome::FullRank), "{resolved:?}");
}
