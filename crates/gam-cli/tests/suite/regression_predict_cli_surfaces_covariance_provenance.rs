//! `gam predict --uncertainty` says which coefficient covariance its band comes from (#2296), and a
//! point prediction that used none says nothing.

use crate::support::{Scratch, fixture};

#[test]
fn predict_uncertainty_surfaces_resolved_covariance_source() {
    let scratch = Scratch::new();
    let train = fixture("bug_hunt_uncertainty_point_swap_gaussian_train.csv");
    let new_data = fixture("bug_hunt_uncertainty_point_swap_newdata.csv");
    scratch.gam(&["fit", &train, "y ~ s(x)", "--family", "gaussian", "--out", "model.gam"]);
    let predict = |extra: &[&str]| {
        let files = ["predict", "model.gam", &new_data, "--out", "out.csv"];
        scratch.gam(&[&files[..], extra].concat()).stdout
    };

    let plain = predict(&[]);
    assert!(!plain.contains("[covariance="), "{plain}");
    for (mode, source) in [("corrected", "smoothing-corrected"), ("conditional", "conditional")] {
        let printed = predict(&["--uncertainty", "--covariance-mode", mode]);
        assert!(printed.contains(&format!("[covariance={source}]")), "{mode}: {printed}");
    }
}
