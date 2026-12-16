//! A dual number whose parts are dual numbers, against the tower of all derivatives (#932).

use gam_math::jet_tower::Tower4;
use gam_math::nested_dual::{Dual2, JetField};

/// `exp(x y + 0.3 x) + ln(1 + x² + 0.5 y² + 0.2 x y) - 0.7 (x - y)²`.
fn function<J: JetField>(x: &J, y: &J) -> J {
    let exponent = x.mul(y).add(&x.scale(0.3));
    let argument = x
        .constant_like(1.0)
        .add(&x.mul(x))
        .add(&y.mul(y).scale(0.5))
        .add(&x.mul(y).scale(0.2));
    let [value, one] = [argument.value(), 1.0 / argument.value()];
    let logarithm =
        [value.ln(), one, -one.powi(2), 2.0 * one.powi(3), -6.0 * one.powi(4)];
    let gap = x.sub(y);
    exponent
        .compose_unary([exponent.value().exp(); 5])
        .add(&argument.compose_unary(logarithm))
        .sub(&gap.mul(&gap).scale(0.7))
}

/// A value that the outer dual moves at the rate `u` and the inner ones at the rate `v`.
fn moving(value: f64, u: f64, v: f64) -> Dual2<Dual2<f64>> {
    let inner = Dual2 { v: value, g: v, h: 0.0 };
    Dual2 { v: inner, g: Dual2::constant(u), h: Dual2::constant(0.0) }
}

/// The derivatives along `u` and `v` in the order of the channels: none, u, v, uu, uv, vv, uuv,
/// uvv, uuvv.
fn along(tower: &Tower4<2>, u: [f64; 2], v: [f64; 2]) -> [f64; 9] {
    let one = |t: [f64; 2], a: [f64; 2]| t[0] * a[0] + t[1] * a[1];
    let two = |t: [[f64; 2]; 2], a, b| one(t.map(|t| one(t, b)), a);
    let three = |t: [[[f64; 2]; 2]; 2], a, b, c| one(t.map(|t| two(t, b, c)), a);
    let four = one(tower.t4.map(|t| three(t, u, v, v)), u);
    let (g, h, t) = (tower.g, tower.h, tower.t3);
    let [uu, uv, vv] = [two(h, u, u), two(h, u, v), two(h, v, v)];
    [tower.v, one(g, u), one(g, v), uu, uv, vv, three(t, u, u, v), three(t, u, v, v), four]
}

#[test]
fn nested_duals_are_the_derivatives_along_two_directions_932() {
    for [u, v] in [[[1.0, 0.0], [0.0, 1.0]], [[0.0, 1.0], [1.0, 0.0]], [[0.7, -0.3], [0.4, 0.9]]] {
        for (x, y) in [(0.31, -0.42), (-0.85, 0.17), (0.05, 0.93), (1.2, -0.6)] {
            let tower = function(&Tower4::variable(x, 0), &Tower4::variable(y, 1));
            let expected = along(&tower, u, v);
            let found = function(&moving(x, u[0], v[0]), &moving(y, u[1], v[1])).channels();
            for (found, expected) in found.iter().zip(expected) {
                let gap = (found - expected).abs();
                assert!(gap <= 1e-12 * expected.abs().max(1.0), "at {x}, {y}: {found}, {expected}");
            }
        }
    }
}

/// `1 + 2x + 3y + 2x² + 5xy + 3y² + 3.5x²y + 4xy² + 2.25x²y²` has the derivatives 1 to 9.
#[test]
fn the_channels_are_derivatives_in_their_order_932() {
    let x = Dual2::variable(Dual2::constant(0.0));
    let y = Dual2::constant(Dual2::variable(0.0));
    let [xx, xy, yy] = [x.mul(&x), x.mul(&y), y.mul(&y)];
    let terms = [
        (2.0, x),
        (3.0, y),
        (2.0, xx),
        (5.0, xy),
        (3.0, yy),
        (3.5, xx.mul(&y)),
        (4.0, x.mul(&yy)),
        (2.25, xx.mul(&yy)),
    ];
    let one = x.constant_like(1.0);
    let sum = terms.iter().fold(one, |sum, (factor, term)| sum.add(&term.scale(*factor)));
    assert_eq!(sum.channels(), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
}
