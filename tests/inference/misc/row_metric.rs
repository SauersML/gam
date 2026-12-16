//! The metric `U Uᵀ` of each row, which only its factor `U` represents.

use gam::inference::row_metric::{MetricProvenance, RowMetric};
use ndarray::{Array2, array};
use std::sync::Arc;

/// Two rows, two outputs, rank one.
#[test]
fn only_an_estimated_noise_model_whitens_the_likelihood_980() {
    let factor = Arc::new(array![[1.3, 0.4], [0.7, 0.9]]);
    let gauge = RowMetric::output_fisher(Arc::clone(&factor), 2, 1).expect("output Fisher");
    assert_eq!(gauge.provenance(), MetricProvenance::OutputFisher { rank: 1 });
    // This would replace the loss by another one.
    assert!(gauge.drives_gauge() && !gauge.whitens_likelihood());

    let noise = RowMetric::whitened_structured(factor, 2, 1).expect("structured noise");
    assert_eq!(noise.provenance(), MetricProvenance::WhitenedStructured { factor_rank: 1 });
    assert!(noise.drives_gauge() && noise.whitens_likelihood());
}

#[test]
fn products_with_the_factor_are_those_with_the_matrix() {
    let (rows, outputs, rank) = (5, 4, 2);
    let factor = Arc::new(Array2::from_shape_fn((rows, outputs * rank), |(row, i)| {
        0.3 + 0.17 * row as f64 + 0.11 * (i / rank) as f64 - 0.07 * (i % rank) as f64
    }));
    let metrics = [RowMetric::output_fisher, RowMetric::whitened_structured]
        .map(|new| new(Arc::clone(&factor), outputs, rank).expect("a metric"));
    for row in 0..rows {
        let u = factor.row(row).into_shape_with_order((outputs, rank)).expect("a factor");
        let residual = array![0.5, 0.29, 0.08, -0.13] + 0.4 * row as f64;
        let square = residual.dot(&u.dot(&u.t()).dot(&residual));
        for metric in &metrics {
            let white = metric.whiten_residual_row(row, residual.view());
            let expected = u.t().dot(&residual);
            assert!(white.iter().zip(&expected).all(|(a, b)| (a - b).abs() < 1e-12), "{white:?}");
            for found in
                [metric.quad_form(row, residual.view()), metric.fisher_mass(row, residual.view())]
            {
                assert!((found - square).abs() <= 1e-12 * (1.0 + square), "{found}, {square}");
            }
        }
    }
}
