//! #980: an output-Fisher row metric is a gauge. It must not whiten the likelihood,
//! which would replace the reconstruction loss by another one. Only an estimated
//! noise model may do that.

use gam::inference::row_metric::{MetricProvenance, RowMetric};
use ndarray::array;
use std::sync::Arc;

#[test]
fn only_an_estimated_noise_model_whitens_the_likelihood_980() {
    // Two rows, two outputs, rank one.
    let factor = Arc::new(array![[1.3, 0.4], [0.7, 0.9]]);
    let gauge = RowMetric::output_fisher(Arc::clone(&factor), 2, 1).expect("output Fisher");
    assert_eq!(gauge.provenance(), MetricProvenance::OutputFisher { rank: 1 });
    assert!(gauge.drives_gauge() && !gauge.whitens_likelihood());

    let noise = RowMetric::whitened_structured(factor, 2, 1).expect("structured noise");
    assert!(noise.drives_gauge() && noise.whitens_likelihood());
}
