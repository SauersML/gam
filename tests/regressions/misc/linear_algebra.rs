//! Products, factors and sums that the fits are built on, against plain references.

use faer::{Mat, Side};
use gam::faer_ndarray::{FaerEigh, fast_xt_diag_y};
use gam::linalg::faer_ndarray::factorize_symmetricwith_fallback;
use gam::linalg::matrix::FactorizedSystem;
use gam::linalg::pairwise_reduce::{BASE_CHUNK, pairwise_sum};
use gam::linalg::sparse_exact::{assemble_sparse_factor_h_dense, factorize_sparse_spd};
use gam::test_support::dense_to_upper_csc;
use ndarray::{Array1, Array2, Axis};

/// Where Cholesky refuses, the solve must still be exact up to rounding. Without pivots the
/// second system gave (0, 1), which misses the right side by 1 (#3519).
#[test]
fn an_indefinite_system_is_solved_to_rounding_3519() {
    for (a, b) in [
        ([[0.0, 1.0], [1.0, 0.0]], [2.0, -3.0]),
        ([[1e-17, 1.0], [1.0, 1.0]], [1.0, 2.0]),
    ] {
        let matrix = Mat::from_fn(2, 2, |i, j| a[i][j]);
        let right = Mat::from_fn(2, 1, |i, _| b[i]);
        let factor = factorize_symmetricwith_fallback(matrix.as_ref(), Side::Lower)
            .expect("an invertible matrix");
        let x = factor.solve(right.as_ref());
        for i in 0..2 {
            let gap = a[i][0] * x[(0, 0)] + a[i][1] * x[(1, 0)] - b[i];
            assert!(gap.abs() <= 1e-14, "{a:?}: row {i} misses by {gap:e}");
        }
    }
}

/// Two negative eigenvalues have a positive product, and still no log-determinant (#3519).
#[test]
fn a_matrix_with_a_negative_eigenvalue_has_no_log_determinant_3519() {
    for a in [[[1e-17, 1.0], [1.0, 1.0]], [[-1.0, 0.0], [0.0, -1.0]]] {
        let matrix = Mat::from_fn(2, 2, |i, j| a[i][j]);
        let factor = factorize_symmetricwith_fallback(matrix.as_ref(), Side::Lower)
            .expect("an invertible matrix");
        assert!(factor.logdet().is_nan(), "{a:?}: {}", factor.logdet());
    }
}

fn waves(rows: usize, columns: usize, phase: f64) -> Array2<f64> {
    Array2::from_shape_fn((rows, columns), |(i, j)| {
        let (x, y) = (i as f64, j as f64);
        (0.13 * x + 0.27 * y + phase).sin() + (0.07 * x - 0.11 * y + phase).cos()
    })
}

#[test]
fn a_weighted_cross_product_of_many_rows_is_the_plain_one() {
    let (x, y) = (waves(4097, 19, 0.8), waves(4097, 13, 1.8));
    let weights = Array1::from_shape_fn(4097, |i| (i as f64 * 0.03).cos());
    let plain = x.t().dot(&(&y * &weights.view().insert_axis(Axis(1))));
    let gap = fast_xt_diag_y(&x, &weights, &y) - plain;
    assert!(gap.iter().all(|gap| gap.abs() <= 1e-9), "{gap:e}");
}

#[test]
fn eigenvectors_and_eigenvalues_rebuild_the_matrix() {
    let half = waves(25, 25, 0.6);
    let matrix = half.t().dot(&half) + Array2::<f64>::eye(25) * 1e-2;
    let (values, vectors) = matrix.eigh(Side::Lower).expect("a symmetric matrix");
    assert!(values.iter().all(|&value| value > 0.0), "{values}");
    let gap = (&vectors * &values).dot(&vectors.t()) - matrix;
    assert!(gap.iter().all(|gap| gap.abs() <= 1e-9), "{gap:e}");
}

#[test]
fn a_sparse_factor_rebuilds_the_matrix() {
    let matrix = Array2::from_shape_fn((8, 8), |(i, j)| match i.abs_diff(j) {
        0 => 3.0 + i as f64,
        1 => 0.7,
        2 => -0.4,
        _ => 0.0,
    });
    let factor = factorize_sparse_spd(&dense_to_upper_csc(&matrix)).expect("a positive matrix");
    let gap = assemble_sparse_factor_h_dense(&factor).expect("the product") - matrix;
    assert!(gap.iter().all(|gap| gap.abs() <= 1e-12), "{gap:e}");
}

/// From left to right, every 1 after 1e16 is lost. In pairs, only the block that holds 1e16
/// loses its own.
#[test]
fn a_pairwise_sum_keeps_small_terms_beside_a_large_one_973() {
    let mut terms = vec![1.0; 5 * BASE_CHUNK + 38];
    terms[0] = 1e16;
    let exact = 1e16 + (terms.len() - 1) as f64;
    let plain: f64 = terms.iter().sum();
    assert!(exact - plain > 0.5 * terms.len() as f64, "the plain sum is {plain}");
    let gap = (pairwise_sum(&terms) - exact).abs();
    assert!(gap < BASE_CHUNK as f64, "the pairwise sum is off by {gap}");
}
