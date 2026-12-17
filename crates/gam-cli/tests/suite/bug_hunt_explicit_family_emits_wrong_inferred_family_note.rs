//! With an explicit `--family` nothing is inferred from the data, so no note may say so. `--family
//! gamma-log` once printed "Inferred gaussian-identity family for response 'y'" (#1781).
//!
//! The fixture is a draw from the Gamma law it names, `y ~ Gamma(shape 4, mean exp(0.3 x + 0.5))`, with
//! numpy's `default_rng(20260801)`. Data without dispersion has no finite Gamma shape, and the fit is
//! rightly refused before it prints anything (#2665).

use crate::support::{Scratch, fixture};

#[test]
fn explicit_family_does_not_emit_wrong_inferred_family_note() {
    let data = fixture("bug_hunt_explicit_family_gamma.csv");
    let family = ["--family", "gamma(log)", "--out", "model.gam"];
    let ran = Scratch::new().gam(&[&["fit", &data, "y ~ s(x)"][..], &family].concat());
    assert!(!ran.stderr.contains("Inferred gaussian-identity family"), "{}", ran.stderr);
}
