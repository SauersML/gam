use crate::common::{config, dataset, fit_standard, grid};
use gam::matrix::LinearOperator;

/// At 600 rows the search began outside its box, and at 8,000 the gradient's rounding exceeded its
/// bound. Between 8,000 and 16,000 rows the strength of the first penalty crosses the edge of the
/// box, and the search stopped there.
///
/// A search that ends at a flat curve or a line has a certificate too. The best line misses
/// `sin(x)` by 0.9 here, and a cubic spline on 12 even knots by `(5/384)·h⁴ = 1.2e-3`.
#[test]
fn the_search_for_a_length_scale_ends_at_a_certified_optimum_2760() {
    for (n, scales) in [(600, ""), (600, ", scale_dims=true"), (8_000, ""), (16_000, "")] {
        let x: Vec<f64> = grid(n).iter().map(|share| 6.0 * share - 3.0).collect();
        let y: Vec<f64> = x.iter().map(|x| x.sin()).collect();
        let smooth = format!("duchon(x, centers=12, order=1, power=1, length_scale=auto{scales})");
        let data = dataset(&[("x", &x), ("y", &y)]);
        let fit = fit_standard(&format!("y ~ {smooth}"), &data, &config("gaussian"));
        let fitted = fit.design.design.apply(&fit.fit.beta);
        let error = fitted.iter().zip(&y).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        let evidence = fit.fit.convergence_evidence();
        let certificate = evidence.outer_certificate().map(|found| found.summary());
        println!("{smooth}, {n} rows: at most {error:.1e} from the sine, {certificate:?}");
        let finite = fitted.iter().all(|value| value.is_finite());
        assert!(finite && error <= 1e-2, "{smooth}, {n} rows");
        // Its two strengths and its scale are searched for, so there is an optimum to certify.
        assert!(certificate.is_some(), "{smooth}, {n} rows: no certificate");
    }
}
