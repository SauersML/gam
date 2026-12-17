//! A binomial smooth with the documented sinh-arcsinh link fits through the program. One of these data
//! sets once stopped at "Lambda count mismatch: expected 2 lambdas for 2 penalties, got 4", because
//! the two link parameters were counted as smoothing parameters. The other stopped at "did not converge
//! within 3 iterations", because an iteration cap of the search reached the final solve (#3536).

use crate::support::{Scratch, fixture};

#[test]
fn a_binomial_smooth_with_the_sas_link_fits() {
    for data in ["bug_hunt_sas_link_cap_guard.csv", "bug_hunt_sas_link_finalize_cap.csv"] {
        let formula = "y ~ s(x) + link(type=sas)";
        Scratch::new().gam(&["fit", &fixture(data), formula, "--out", "model.gam"]);
    }
}
