//! The penalty of a step `s` against a monotone shape is `w eps softplus(-s / eps)`. Its second
//! derivative `w p (1 - p) / eps`, with `p = logistic(-s / eps)`, was too large by `1 / eps`.

use gam::terms::analytic_penalties::{AnalyticPenalty, ShapeMonotonicityPenalty};
use gam_math::special::logistic;
use ndarray::{Array1, array};

#[test]
fn monotonicity_hvp_matches_exact_hessian() {
    let penalty = ShapeMonotonicityPenalty::new(1.3, 2, 1.0, 0.5, false).expect("a penalty");
    let (at, first) = (array![0.0, 0.3], array![1.0, 0.0]);
    let column = penalty.hvp(at.view(), Array1::zeros(0).view(), first.view());
    let p = logistic(-0.3 / 0.5);
    let curvature = 1.3 * p * (1.0 - p) / 0.5;
    assert!((column[0] - curvature).abs() < 1e-12, "{column} for {curvature}");
    assert!((column[1] + curvature).abs() < 1e-12, "{column} for {curvature}");
}

#[test]
fn monotonicity_hvp_matches_finite_difference_of_gradient() {
    let penalty = ShapeMonotonicityPenalty::new(0.9, 3, 1.0, 0.25, true).expect("a penalty");
    let at = array![0.37, -1.2, 0.8, -0.4, 1.7, -0.9];
    let along = array![0.6, -1.1, 0.4, 0.9, -0.7, 1.3];
    let rho = array![0.15];
    let step = 1e-6;
    let [up, down] = [step, -step].map(|step| &at + &(step * &along));
    let values = [&up, &down].map(|at| penalty.value(at.view(), rho.view()));
    let slope = penalty.grad_target(at.view(), rho.view()).dot(&along);
    let expected = (values[0] - values[1]) / (2.0 * step);
    assert!((slope - expected).abs() < 1e-6, "the slope is {slope}, not {expected}");
    let slopes = [&up, &down].map(|at| penalty.grad_target(at.view(), rho.view()));
    let expected = (&slopes[0] - &slopes[1]) / (2.0 * step);
    let product = penalty.hvp(at.view(), rho.view(), along.view());
    for (product, expected) in product.iter().zip(&expected) {
        assert!((product - expected).abs() < 1e-5, "the product is {product}, not {expected}");
    }
}
