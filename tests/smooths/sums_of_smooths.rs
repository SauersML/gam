//! Sums of smooths on a line, a circle and a sphere. Every term gives its level to the
//! intercept, or, with an anchored end, takes the level itself.

use crate::common::recovery::{Truth, assert_recovery};
use gam::test_support::rng::TestRng;
use std::f64::consts::TAU;

#[test]
fn sums_of_smooths_recover_the_truth() {
    let mut rng = TestRng::new(7);
    let mut row = || {
        vec![rng.unit(), TAU * rng.unit(), 160.0 * rng.unit() - 80.0, 358.0 * rng.unit() - 179.0]
    };
    let mut train: Vec<Vec<f64>> = (0..800).map(|_| row()).collect();
    let probes: Vec<Vec<f64>> = (0..50).map(|_| row()).collect();
    // The smooth on the circle has mean zero over the rows. Without an intercept the wave in
    // the truth needs that too, so its angles are even.
    for (i, row) in train.iter_mut().enumerate() {
        row[1] = TAU * i as f64 / 800.0;
    }
    // The part in `x` has value zero and slope zero at both ends, as an anchor asks.
    let line: Truth = |p| 8.0 * (p[0] * (1.0 - p[0])).powi(2) + 0.2 * p[2].to_radians().sin();
    let turn: Truth = |p| 0.5 + 0.4 * p[1].cos() + 0.2 * p[2].to_radians().sin();
    let anchored: Truth = |p| 8.0 * (p[0] * (1.0 - p[0])).powi(2) + 0.4 * p[1].cos();
    let all: Truth = |p| {
        let line = 8.0 * (p[0] * (1.0 - p[0])).powi(2);
        line + 0.4 * p[1].cos() + 0.2 * p[2].to_radians().sin()
    };
    let cases: [(&str, Truth); 6] = [
        ("y ~ s(x, k=8) + sphere(lat, lon, k=20)", line),
        ("y ~ s(x, k=10, bc=clamped) + sphere(lat, lon, max_degree=4)", line),
        ("y ~ s(t, periodic=true, period=2*pi) + sphere(lat, lon, max_degree=4)", turn),
        ("y ~ s(x, k=10, bc=anchored) + s(t, periodic=true, period=2*pi)", anchored),
        ("y ~ s(x, k=8) + s(t, periodic=true, period=2*pi) + sphere(lat, lon, k=15)", all),
        (
            "y ~ cyclic(t, origin=0, period=2*pi) \
             + s(x, bc_left=anchored, anchor_left=0) + sphere(lat, lon, max_degree=3)",
            all,
        ),
    ];
    assert_recovery(&["x", "t", "lat", "lon"], &train, &probes, 0.05, &cases);
}
