//! A smooth of a constant covariate once gave the mean of the response for every new value.
//! With two covariates it is an error if both are constant: a surface over one that varies
//! is a curve.

use crate::common::{dataset, grid, refusal};

#[test]
fn smooth_on_constant_column_errors_with_clear_message() {
    let data = dataset(&[("x", &[0.5; 50]), ("z", &[2.0; 50]), ("y", &grid(50))]);
    for term in ["s(x)", "tps(x, z)", "matern(x)", "duchon(x)"] {
        let error = refusal(&format!("y ~ {term}"), &data).to_lowercase();
        let named = ["'x'", " x ", "`x`", "(x, z)"].iter().any(|name| error.contains(name));
        let told = ["constant", "one unique value", "degenerate"].iter();
        assert!(named && told.into_iter().any(|word| error.contains(word)), "{term}: {error}");
    }
}
