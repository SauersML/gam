//! A smooth anchored at a non-zero value keeps that value at the endpoint through fit, save, load and
//! predict (#2297). The anchor is a fixed offset of the design: the free columns vanish at the endpoint,
//! so the prediction there is the anchor whatever the data say. The data lie near 5 at `x = 0` and near
//! 8 at `x = 1`.

use crate::support::{Scratch, fixture};

/// The predicted means on the grid of new data, which starts at `x = 0` and ends at `x = 1`.
fn fit_and_predict_mean(formula: &str) -> Vec<f64> {
    let scratch = Scratch::new();
    let train = fixture("bspline_nonzero_anchor_train.csv");
    let new_data = fixture("bspline_nonzero_anchor_newdata.csv");
    scratch.gam(&["fit", &train, formula, "--family", "gaussian", "--out", "model.gam"]);
    scratch.gam(&["predict", "model.gam", &new_data, "--out", "predicted.csv"]);
    scratch.column("predicted.csv", "posterior_mean")
}

#[test]
fn nonzero_left_anchor_pins_prediction_to_value_end_to_end() {
    let anchored = fit_and_predict_mean("y ~ s(x, bc_left=anchored, anchor_left=1.0)");
    let free = fit_and_predict_mean("y ~ s(x)");
    assert_eq!((anchored.len(), free.len()), (7, 7));
    assert!(anchored.iter().chain(&free).all(|mean| mean.is_finite()));

    let (pin, unpinned) = (anchored[0], free[0]);
    assert!((pin - 1.0).abs() < 1e-4, "the anchor is 1, the prediction {pin}");
    assert!(unpinned > 3.0, "without an anchor the data decide, not {unpinned}");

    // The anchor holds one endpoint and moves nothing far from it.
    let (right, free_right) = (anchored[6], free[6]);
    assert!((right - free_right).abs() < 1.0, "{right} and {free_right} at the free endpoint");
    assert!(right - pin > 2.0, "the smooth rises from {pin} to the data, not to {right}");
}
