//! The predictor of a marginal-slope model is `q √(1 + (s g)²) + s g z`, where `q` is the risk,
//! `g` the slope of the score `z` and `s` the scale of a frailty. It is not linear in the
//! coefficients, so the Jacobians of the two blocks depend on them.

use gam::families::bms::{BmsMarginalJacobian, BmsSlopeJacobian};
use gam::families::custom_family::{BlockEffectiveJacobian, FamilyLinearizationState};
use gam::test_support::rng::TestRng;
use ndarray::{Array1, Array2, s};
use std::sync::Arc;

/// The slope that a fit starts from is part of its offset, so the slope is not 0 where the
/// coefficients are. The check of the columns before a fit was once refused there, for every such
/// model (#367, #370).
#[test]
fn the_jacobian_of_each_block_is_the_derivative_of_the_predictor_367() {
    const ROWS: usize = 20;
    const SCALE: f64 = 0.8;
    let mut rng = TestRng::new(367);
    let mut draws = |columns: usize| {
        Array2::from_shape_fn((ROWS, columns), |_| 2.0 * rng.unit() - 1.0)
    };
    let [risk, slope, rest] = [3, 4, 3].map(|columns| Arc::new(draws(columns)));
    let (risk_offset, slope_offset) = (rest.column(0).to_owned(), &rest.column(1) + 1.5);
    let z = Arc::new(rest.column(2).to_owned());
    let predictor = |beta: &Array1<f64>| {
        let q = risk.dot(&beta.slice(s![..3])) + &risk_offset;
        let g = (slope.dot(&beta.slice(s![3..])) + &slope_offset) * SCALE;
        q * g.mapv(|g| g.hypot(1.0)) + g * &*z
    };
    let offsets = || (risk_offset.clone(), slope_offset.clone());
    let designs = || (Arc::clone(&risk), Arc::clone(&slope));
    let blocks: [Box<dyn BlockEffectiveJacobian>; 2] = {
        let ((risk, slope), (of_risk, of_slope)) = (designs(), offsets());
        let first = BmsMarginalJacobian::new(risk, slope, of_risk, of_slope, 3);
        let ((risk, slope), (of_risk, of_slope)) = (designs(), offsets());
        let second = BmsSlopeJacobian::new(risk, slope, of_risk, of_slope, Arc::clone(&z), 3);
        [Box::new(first), Box::new(second)]
    };
    let somewhere = Array1::from_shape_fn(7, |j| 0.4 * (j as f64 + 1.0).sin());
    for (place, beta) in
        [("no", Array1::zeros(0)), ("zero", Array1::zeros(7)), ("other", somewhere)]
    {
        let state = FamilyLinearizationState {
            beta: beta.as_slice().expect("coefficients in a row"),
            family_scalars: None,
            channel_hessian: None,
            probit_frailty_scale: SCALE,
        };
        let jacobians = blocks.each_ref().map(|block| {
            block.effective_jacobian_at(&state).expect("a Jacobian")
        });
        assert_eq!(jacobians.each_ref().map(|jacobian| jacobian.dim()), [(ROWS, 3), (ROWS, 4)]);
        let columns = jacobians.iter().flat_map(|jacobian| jacobian.columns());
        for (j, column) in columns.enumerate() {
            let change = |h: f64| {
                let moved = |h: f64| {
                    let mut at = if beta.is_empty() { Array1::zeros(7) } else { beta.clone() };
                    at[j] += h;
                    predictor(&at)
                };
                (moved(h) - moved(-h)) / (2.0 * h)
            };
            let gaps = (change(1e-3) * 4.0 - change(2e-3)) / 3.0 - column;
            assert!(gaps.iter().all(|gap| gap.abs() < 1e-9), "{place} coefficients, {j}: {gaps:e}");
        }
    }
}
