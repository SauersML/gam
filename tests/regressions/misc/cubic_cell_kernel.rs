use gam::families::cubic_cell_kernel::{
    LocalSpanCubic, affine_anchor_moment_vector, transformed_link_cubic,
};

/// With `1 + erf` the mass of a window far from zero was 0 instead of about 1e-23 (#352), and
/// with `2 - erfc - erfc` that of a very narrow one at zero is 0. The values are exact.
#[test]
fn the_mass_of_a_window_keeps_its_digits_in_both_tails_352() {
    let mass = |a: f64, b: f64| affine_anchor_moment_vector(0.0, 0.0, a, b, 2)[0];
    for (a, b, exact) in [
        (-1.0, 2.0, 2.051912405214757),
        (2.0, 4.0, 0.056946735962620474),
        (8.0, 9.0, 1.5590806719225576e-15),
        (10.0, 12.0, 1.9100139034440331e-23),
        (10.0, f64::INFINITY, 1.9100139038893311e-23),
        (12.0, 13.0, 4.4529649580528637e-33),
        (-1e-300, 1e-300, 2e-300),
    ] {
        for got in [mass(a, b), mass(-b, -a)] {
            assert!((got / exact - 1.0).abs() <= 1e-12, "{a} to {b}: {got:e}, not {exact:e}");
        }
    }
}

/// The four numbers are the coefficients of a polynomial in z, not its derivatives at zero.
#[test]
fn a_transformed_span_is_the_span_at_a_plus_b_z() {
    let span = LocalSpanCubic { left: -0.7, right: 2.0, c0: 0.21, c1: -0.43, c2: 0.37, c3: -0.19 };
    let (a, b) = (0.38, -1.17);
    let (d0, d1, d2, d3) = transformed_link_cubic(span, a, b);
    for z in [-0.9, -0.3, 0.0, 0.25, 0.7, 1.4] {
        let gap = d0 + z * (d1 + z * (d2 + z * d3)) - span.evaluate(a + b * z);
        assert!(gap.abs() <= 1e-12, "at {z} the two differ by {gap:e}");
    }
}
