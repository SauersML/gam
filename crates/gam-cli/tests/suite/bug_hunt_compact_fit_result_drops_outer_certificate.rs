//! A smooth fit that converged is saved. Compacting the fit before the save once dropped the outer
//! search's certificate, and the check at the save then refused the fit (#934).

use crate::support::{Scratch, fixture};

#[test]
fn standard_smooth_fit_saves_successfully_with_out() {
    let scratch = Scratch::new();
    let data = fixture("bug_hunt_uncertainty_point_swap_gaussian_train.csv");
    scratch.gam(&["fit", &data, "y ~ s(x)", "--family", "gaussian", "--out", "model.gam"]);
    assert!(!scratch.read("model.gam").is_empty());
}
