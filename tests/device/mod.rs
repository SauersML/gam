//! A graphics card gives the numbers of the processor. A machine without one has nothing to
//! compare, and then this only checks that no product claims to come from a card.

use gam::gpu::GpuPolicy;
use gam::gpu::device_runtime::GpuRuntime;
use gam::gpu::linalg_dispatch::{try_fast_spectral_leverage_diagonal, try_fast_xt_diag_x};
use gam::linalg::matrix::{DenseDesignMatrix, DesignMatrix};
use ndarray::{Array1, Array2};

#[track_caller]
fn assert_near(found: &[f64], expected: &[f64], limit: f64) {
    assert_eq!(found.len(), expected.len());
    let size = expected.iter().fold(1.0_f64, |size, value| size.max(value.abs()));
    for (found, expected) in found.iter().zip(expected) {
        assert!((found - expected).abs() <= limit * size, "{found}, not {expected}");
    }
}

/// With `2 n p^2 = 1.9e8` operations the products are large enough for a card.
#[test]
fn a_card_gives_the_gram_matrix_and_the_leverages_of_the_processor() {
    let card = GpuRuntime::resolve(GpuPolicy::Auto).expect("a card that works, or none");
    let x = Array2::from_shape_fn((60_000, 40), |(i, j)| ((7 * i + 3 * j + 1) as f64 * 0.001).sin());
    // Weights of both signs have no square root.
    let weights = Array1::from_shape_fn(x.nrows(), |i| ((i + 1) as f64 * 0.0193).sin());
    let factor = Array2::from_shape_fn((40, 40), |(i, j)| ((i + 2 * j + 1) as f64 * 0.013).cos());

    let mut weighted = x.clone();
    for (mut row, weight) in weighted.outer_iter_mut().zip(&weights) {
        row *= *weight;
    }
    let gram: Vec<f64> = x.t().dot(&weighted).iter().copied().collect();
    let leverages: Vec<f64> = x.dot(&factor).outer_iter().map(|row| row.dot(&row)).collect();

    let found = try_fast_xt_diag_x(x.view(), weights.view());
    assert!(found.is_none() || card.is_some(), "a product from a card that is not there");
    if let Some(found) = found {
        assert_near(&found.iter().copied().collect::<Vec<f64>>(), &gram, 1e-9);
    }
    let design = DesignMatrix::Dense(DenseDesignMatrix::from(x));
    let found = try_fast_spectral_leverage_diagonal(&design, factor.view());
    assert_eq!(found.is_some(), card.is_some(), "the leverages do not come from the card");
    if let Some(found) = found {
        assert_near(&found.to_vec(), &leverages, 1e-8);
    }
}
