//! A perfectly separated binomial fit is saved, and `predict` and `report` load it in processes of their
//! own (#2273). The save and the load each check the fit's convergence evidence, and the load once
//! refused what the save had accepted (#2316).

use crate::support::{Scratch, fixture};

#[test]
fn exact_separation_binomial_fit_saves_and_predicts_after_reload() {
    let scratch = Scratch::new();
    let data = fixture("exact_separation_binomial_n40_2273.csv");
    scratch.gam(&["fit", &data, "y ~ x", "--family", "binomial-logit", "--out", "model.gam"]);
    // The zeros lie in [1, 3], the ones in [10, 12].
    scratch.write("grid.csv", "x\n2\n6\n11\n");
    scratch.gam(&["predict", "model.gam", "grid.csv", "--out", "predicted.csv"]);
    scratch.gam(&["report", "model.gam", &data, "report.html"]);

    let means = scratch.column("predicted.csv", "posterior_mean");
    let [zeros, between, ones] = means[..] else {
        panic!("one prediction per row of the grid: {means:?}");
    };
    assert!(zeros < 0.3 && ones > 0.7, "the fit separates the classes: {means:?}");
    assert!(zeros < between && between < ones, "{means:?}");
}
