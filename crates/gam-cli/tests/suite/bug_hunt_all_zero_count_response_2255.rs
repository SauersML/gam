//! All-zero counts are refused by their family, in its own words, before any optimization (#2255).

use crate::support::{Scratch, fixture};

#[test]
fn cli_refuses_all_zero_poisson_and_negative_binomial_before_optimization() {
    let data = fixture("bug_hunt_all_zero_count_2255.csv");
    for family in ["poisson-log", "negative-binomial"] {
        let error = Scratch::new()
            .refused(&["fit", &data, "y ~ 1", "--family", family, "--out", "model.gam"]);
        for part in [
            "all counts are 0",
            "no finite fitted mode or finite posterior mean/variance",
            "at least one positive count",
        ] {
            assert!(error.contains(part), "{family} does not say {part:?}: {error}");
        }
        for inner in [
            "StalledAtValidMinimum",
            "IntegrationError",
            "NegativeBinomialAlternationDidNotConverge",
        ] {
            assert!(!error.contains(inner), "{family} reached the optimizer: {error}");
        }
    }
}
