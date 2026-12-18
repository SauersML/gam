//! The criterion along the shape of a link: its skewness `ε` and its tail weight `ln δ`.

use super::criterion_fixture::{CriterionFixture, Probe};
use super::*;
use gam_problem::EvalMode;
use ndarray::array;

fn coins_under(shape: &[f64]) -> LikelihoodSpec {
    let state = BetaLogisticState { epsilon: shape[0], log_delta: shape[1] };
    LikelihoodSpec::new(ResponseFamily::Binomial, InverseLink::BetaLogistic(state))
}

/// Sixty coins on `1`, `x` and `sin 2.1x`, the last two under a ridge.
fn coins(shape: &[f64]) -> CriterionFixture {
    let n = 60;
    let x = Array2::from_shape_fn((n, 3), |(row, column)| {
        let x = -1.5 + 3.0 * (row as f64 + 0.5) / n as f64;
        [1.0, x, (2.1 * x).sin()][column]
    });
    let y = Array1::from_shape_fn(n, |row| if (row * 7 + 3) % 5 < 2 { 1.0 } else { 0.0 });
    let ridge = BlockwisePenalty::new(1..3, Array2::eye(2));
    CriterionFixture::new(x, y, vec![(ridge, 0)], coins_under(shape))
}

/// The second derivatives of the log-likelihood along the shape were once missing from the Hessian,
/// and with them its largest part (#2665). A gradient that disagrees with its value stalls a search
/// where the tails are heavy.
#[test]
fn the_derivatives_are_exact_along_the_shape_of_a_link_2665() {
    let hessian = Some((1e-4, 1e-2));
    for (at, hessian) in [
        ([1.0, 0.3, 0.2], hessian),
        ([4.8, 0.12, -2.1], hessian),
        ([-2.6, 0.12, -2.1], hessian),
        ([1.0, 0.0, 0.0], None),
        ([1.0, -0.5, 1.0], None),
        ([-5.0, 3.0, 0.0], None),
    ] {
        Probe {
            name: "coins under a link with a shape".to_string(),
            fit: coins(&at[1..]),
            searched: Some(coins_under),
            at: at.to_vec(),
            gradient: (1e-5, 1e-6),
            hessian,
        }
        .check();
    }
}

/// The determinants of the criterion together stay positive at every shape, so it has a floor.
#[test]
fn the_determinants_of_a_learned_link_have_a_floor() {
    for at in [[1.0, 0.3, 0.2], [4.8, 0.12, -2.1], [-2.6, 0.12, -2.1], [1.0, -0.5, 1.0]] {
        let fit = coins(&at[1..]);
        let read = fit.state().evaluate_unified_with_link_ext(&array![at[0]], EvalMode::ValueOnly);
        let parts = read.expect("the criterion").criterion_components;
        assert!(parts.logdet_h + parts.logdet_s >= -1e-9, "at {at:?}: {parts:?}");
    }
}
