use gam::terms::basis::{BasisOptions, Dense, KnotSource, create_basis};
use ndarray::{array, s};

#[test]
fn bug_first_derivative_matches_analytic_difference_identity_including_multiplicity_points() {
    let knots = array![0.0, 0.0, 0.0, 0.5, 0.5, 1.0, 1.5, 2.0, 2.0, 2.0];
    let degree = 2usize;
    let n = knots.len() - degree - 1;
    let xs = array![0.25, 0.5, 0.75, 1.25];
    let rows = |knots, degree, options| {
        create_basis::<Dense>(xs.view(), KnotSource::Provided(knots), degree, options)
            .expect("spline rows")
            .0
    };
    let slopes = rows(knots.view(), degree, BasisOptions::first_derivative());
    // The outermost functions of the lower degree have no support on these
    // knots, so function `i` is column `i - 1` of the vector without its ends.
    let inner = knots.slice(s![1..knots.len() - 1]);
    let lower = rows(inner, degree - 1, BasisOptions::value());

    for (row, &x) in xs.iter().enumerate() {
        let db = slopes.row(row);
        let mut b_km1 = vec![0.0; n + 1];
        for (value, &inside) in b_km1[1..].iter_mut().zip(lower.row(row)) {
            *value = inside;
        }

        for i in 0..n {
            let term1 = if knots[i + degree] > knots[i] {
                degree as f64 / (knots[i + degree] - knots[i]) * b_km1[i]
            } else {
                0.0
            };
            let term2 = if i + 1 < b_km1.len() && knots[i + degree + 1] > knots[i + 1] {
                degree as f64 / (knots[i + degree + 1] - knots[i + 1]) * b_km1[i + 1]
            } else {
                0.0
            };
            let rhs = term1 - term2;
            assert!(
                (db[i] - rhs).abs() < 2e-11,
                "identity mismatch at x={x}, i={i}: dB={} rhs={rhs}",
                db[i]
            );
        }
    }
}
