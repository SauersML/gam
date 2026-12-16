//! gam#1348: outside the knots' domain the derivative of a B-spline basis is the
//! derivative of its continued values, whichever evaluator computes it. Open
//! knots keep the boundary value, so the derivative is zero there; clamped knots
//! continue linearly, so it is the boundary slope. Sparse and dense evaluation
//! must agree on both.

use gam::terms::basis::{BasisOptions, Dense, KnotSource, Sparse, create_basis};
use ndarray::{Array1, Array2};

fn open_knots(a: f64, b: f64, m: usize) -> Array1<f64> {
    Array1::from_iter((0..m).map(|i| a + (b - a) * i as f64 / (m as f64 - 1.0)))
}

fn clamped_knots(degree: usize, internal: &[f64], span: f64) -> Array1<f64> {
    let mut k = vec![0.0; degree + 1];
    k.extend_from_slice(internal);
    k.extend(std::iter::repeat(span).take(degree + 1));
    Array1::from(k)
}

fn dense_derivative(
    t: &Array1<f64>,
    knots: &Array1<f64>,
    degree: usize,
    order: usize,
) -> Array2<f64> {
    let options = if order == 1 {
        BasisOptions::first_derivative()
    } else {
        BasisOptions::second_derivative()
    };
    let (b, _) = create_basis::<Dense>(
        t.view(),
        KnotSource::Provided(knots.view()),
        degree,
        options,
    )
    .expect("dense derivative");
    (*b).clone()
}

fn sparse_derivative_dense(
    t: &Array1<f64>,
    knots: &Array1<f64>,
    degree: usize,
    order: usize,
) -> Array2<f64> {
    let options = if order == 1 {
        BasisOptions::first_derivative()
    } else {
        BasisOptions::second_derivative()
    };
    let (sparse, _) = create_basis::<Sparse>(
        t.view(),
        KnotSource::Provided(knots.view()),
        degree,
        options,
    )
    .expect("sparse derivative");
    let mut dense = Array2::<f64>::zeros((sparse.nrows(), sparse.ncols()));
    let (symbolic, values) = sparse.parts();
    let col_ptr = symbolic.col_ptr();
    let row_idx = symbolic.row_idx();
    for col in 0..sparse.ncols() {
        for idx in col_ptr[col]..col_ptr[col + 1] {
            dense[[row_idx[idx], col]] += values[idx];
        }
    }
    dense
}

/// The sparse derivative design must equal the dense one bit-for-bit on an open
/// knot vector — including the exterior boundary spans, where both must be zero.
/// Before the per-point fix the sparse path left the raw nonzero derivative
/// there while the dense path zeroed it.
#[test]
fn sparse_open_knot_derivative_matches_dense_including_exterior() {
    for degree in [2usize, 3, 4] {
        let knots = open_knots(-2.0, 3.0, degree + 9);
        let num_basis = knots.len() - degree - 1;
        let left = knots[degree];
        let right = knots[num_basis];

        // Points across the FULL knot range: interior + both exterior spans.
        let t = Array1::from_iter(
            (0..97).map(|i| knots[0] + (knots[knots.len() - 1] - knots[0]) * i as f64 / 96.0),
        );

        for order in [1usize, 2] {
            let dense = dense_derivative(&t, &knots, degree, order);
            let sparse = sparse_derivative_dense(&t, &knots, degree, order);
            assert_eq!(dense.dim(), sparse.dim());
            let mut max_diff = 0.0_f64;
            let mut exterior_checked = false;
            for i in 0..dense.nrows() {
                let x = t[i];
                for j in 0..dense.ncols() {
                    max_diff = max_diff.max((dense[[i, j]] - sparse[[i, j]]).abs());
                }
                if x < left || x > right {
                    exterior_checked = true;
                    // Both paths must be exactly zero in the exterior.
                    for j in 0..sparse.ncols() {
                        assert_eq!(
                            sparse[[i, j]],
                            0.0,
                            "degree={degree} order={order}: sparse derivative nonzero at exterior x={x}, col {j}"
                        );
                    }
                }
            }
            assert!(
                exterior_checked,
                "degree={degree}: no exterior sample points"
            );
            assert!(
                max_diff < 1e-12,
                "degree={degree} order={order}: sparse and dense open-knot derivative disagree by {max_diff}"
            );
        }
    }
}

/// Guard the *clamped* geometry: a clamped knot vector extends the value
/// linearly, so its exterior derivative must be the NONZERO boundary slope —
/// the open-knot zeroing must not bleed into the clamped path. The exterior
/// derivative equals the derivative evaluated at the clamped boundary (constant
/// continuation).
#[test]
fn clamped_knot_exterior_derivative_is_boundary_slope_not_zero() {
    let degree = 3usize;
    let knots = clamped_knots(degree, &[0.4, 0.9, 1.5], 2.0);
    let num_basis = knots.len() - degree - 1;
    let right = knots[num_basis];
    let left = knots[degree];

    // Under linear extension a boundary knot and a point beyond it have the
    // same slope.
    let slopes_at = |x: f64, beyond: f64| {
        let points = Array1::from(vec![x, beyond]);
        let options = BasisOptions::first_derivative();
        create_basis::<Dense>(points.view(), KnotSource::Provided(knots.view()), degree, options)
            .expect("boundary slopes")
            .0
    };
    let slopes = slopes_at(right, right + 0.7);
    let (at_boundary, at_exterior) = (slopes.row(0), slopes.row(1));

    let boundary_norm: f64 = at_boundary.iter().map(|v| v.abs()).sum();
    assert!(
        boundary_norm > 1e-6,
        "clamped boundary slope should be nonzero; got {at_boundary:?}"
    );
    for i in 0..num_basis {
        assert!(
            (at_boundary[i] - at_exterior[i]).abs() < 1e-12,
            "clamped exterior derivative must equal the boundary slope (linear extension); \
             col {i}: {} vs {}",
            at_boundary[i],
            at_exterior[i]
        );
    }

    // Same on the left side.
    let slopes = slopes_at(left, left - 0.7);
    let (at_boundary, at_exterior) = (slopes.row(0), slopes.row(1));
    for i in 0..num_basis {
        assert!(
            (at_boundary[i] - at_exterior[i]).abs() < 1e-12,
            "clamped left exterior derivative must equal the boundary slope; col {i}"
        );
    }
}
