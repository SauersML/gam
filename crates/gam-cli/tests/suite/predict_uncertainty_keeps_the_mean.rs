//! The point prediction belongs to the model and its inputs, so `--uncertainty` only adds columns
//! beside it (#398). It once moved the mean by 1.45e-2 under a logit link (#1787) and by about 2.5 %
//! under the identity link (#2115).

use crate::support::{Scratch, fixture};

#[test]
fn predict_uncertainty_does_not_move_the_posterior_mean() {
    let new_data = fixture("bug_hunt_uncertainty_point_swap_newdata.csv");
    for (family, train) in [
        ("gaussian", "bug_hunt_uncertainty_point_swap_gaussian_train.csv"),
        ("binomial-logit", "bug_hunt_uncertainty_point_swap_train.csv"),
    ] {
        let scratch = Scratch::new();
        let train = fixture(train);
        scratch.gam(&["fit", &train, "y ~ s(x)", "--family", family, "--out", "model.gam"]);
        scratch.gam(&["predict", "model.gam", &new_data, "--out", "plain.csv"]);
        scratch.gam(&["predict", "model.gam", &new_data, "--uncertainty", "--out", "band.csv"]);
        let plain = scratch.column("plain.csv", "posterior_mean");
        let beside_band = scratch.column("band.csv", "posterior_mean");
        assert!(!plain.is_empty());
        assert_eq!(plain.len(), beside_band.len());
        for (row, (plain, beside_band)) in plain.iter().zip(&beside_band).enumerate() {
            assert!(
                (plain - beside_band).abs() <= 1e-9,
                "{family}, row {row}: the mean is {plain} alone and {beside_band} beside its band"
            );
        }
    }
}
