use super::*;
use crate::estimate::summary::compute_continuous_smoothness_order;

/// Strengths and scales with the ratio `R`, the order `ν` and `κ²` they stand for, worked out by
/// hand. The two with a vanishing mass or stiffness reach the limits without one.
#[test]
fn the_order_follows_from_the_ratio_of_the_three_strengths() {
    use ContinuousSmoothnessOrderStatus::*;
    let ones = [1.0; 3];
    let ratio = 100.0 / 6.0;
    let wide = Some([25.0 / 22.0, 5.0 / 22.0]);
    for (lambda_tilde, scale, r_ratio, matern, status) in [
        ([2.0, 10.0, 3.0], ones, Some(ratio), wide, Ok),
        ([8.0, 5.0, 24.0], [4.0, 0.5, 8.0], Some(ratio), wide, Ok),
        ([1.0, 2.0, 1.0], ones, Some(4.0), Some([2.0, 1.0]), Ok),
        ([1.0, 3.0, 3.0], ones, Some(3.0), Some([3.0, 1.0]), NonMaternRegime),
        ([1.0, 1.0, 1.0], ones, Some(1.0), None, NonMaternRegime),
        ([0.0, 4.0, 2.0], ones, None, Some([1.0, 0.0]), IntrinsicLimit),
        ([1e-20, 4.0, 2.0], ones, Some(8e20), Some([1.0, 2.5e-21]), Ok),
        ([2.0, 4.0, 0.0], ones, None, Some([1.0, 0.5]), FirstOrderLimit),
        ([2.0, 4.0, 1e-20], ones, Some(8e20), Some([1.0, 0.5]), Ok),
        ([0.0, 4.0, 0.0], ones, None, None, UndefinedZeroLambda),
        ([1.0, 1.0, 1.0], [1.0, 0.0, 1.0], None, None, UndefinedZeroLambda),
    ] {
        let order = compute_continuous_smoothness_order(lambda_tilde, scale);
        let case = format!("{lambda_tilde:?} over {scale:?}: {order:?}");
        assert_eq!(order.status, status, "{case}");
        for (found, expected) in [
            (order.r_ratio, r_ratio),
            (order.nu, matern.map(|law: [f64; 2]| law[0])),
            (order.kappa2, matern.map(|law: [f64; 2]| law[1])),
        ] {
            assert_eq!(found.is_some(), expected.is_some(), "{case}");
            let (found, expected) = (found.unwrap_or(0.0), expected.unwrap_or(0.0));
            assert!((found - expected).abs() <= 1e-12 * expected, "{case}");
        }
    }
}
