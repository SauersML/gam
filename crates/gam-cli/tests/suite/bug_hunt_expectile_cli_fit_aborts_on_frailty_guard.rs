//! `gam fit --family expectile` fits and keeps its estimator. It once stopped on every data set at
//! "config.frailty is not supported for standard family", because the inner Gaussian fit inherited the
//! program's explicit "no frailty" (#1780).

use crate::support::{Scratch, fixture};

#[test]
fn expectile_cli_fit_does_not_abort_on_standard_frailty_guard() {
    let scratch = Scratch::new();
    let data = fixture("bug_hunt_expectile_frailty_guard.csv");
    let family = ["--family", "expectile", "--expectile-tau", "0.5", "--out", "model.gam"];
    let ran = scratch.gam(&[&["fit", &data, "y ~ s(x)"][..], &family].concat());
    // The line names the estimator, as Python's `family_name` does, not the working likelihood.
    assert!(ran.stdout.contains("Expectile(tau=0.5) fit | "), "{}", ran.stdout);

    let saved: serde_json::Value =
        serde_json::from_str(&scratch.read("model.gam")).expect("the saved model is JSON");
    assert_eq!(
        saved["model"]["estimator"],
        serde_json::json!({"estimator_kind": "expectile", "tau": 0.5}),
    );

    // An expectile is no law of the observations, so there is nothing to draw replicates from.
    let draws = ["--n-draws", "2", "--out", "draws.csv"];
    let error = scratch.refused(&[&["generate", "model.gam", &data][..], &draws].concat());
    assert!(error.contains("expectile"), "{error}");
    assert!(error.contains("no observation-replicate sampler"), "{error}");
}
