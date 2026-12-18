#![cfg(test)]
//! #1629: a Matérn smooth starts its range search from a basis that keeps its columns.
//!
//! The design is realized at the seed length scale, and the columns that its rank-revealing
//! orthogonality transform keeps are frozen before the search starts. A seed as wide as the data
//! made every kernel column nearly constant, so 50 of 199 columns were left, `k=` had no effect,
//! and the search could not leave the flat basin: `matern(x1, x2)` recovered a fine surface six
//! times worse than `tps()` and `te()`. The seed is now the resolving end, `max_range/√n`. The
//! width before the search stands in for the comparison of whole fits, which takes 1000 s.

use crate::fit_orchestration::{FitConfig, FitRequest, materialize};
use gam_data::EncodedDataset;
use gam_terms::smooth::build_term_collection_design;
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal, Uniform};

fn surface(a: f64, b: f64) -> f64 {
    (1.2 * a).sin() * (1.1 * b).cos()
        + 0.6 * (3.0 * a).sin() * (2.8 * b).cos()
        + 0.4 * (5.0 * a + 0.5 * b).sin()
}

#[test]
fn matern_cold_design_does_not_collapse_and_k_has_effect_1629() {
    let mut rng = StdRng::seed_from_u64(424242);
    let coordinate = Uniform::new(-3.0, 3.0).unwrap();
    let noise = Normal::new(0.0, 0.15).unwrap();
    let rows = (0..2000).map(|_| {
        let (a, b) = (coordinate.sample(&mut rng), coordinate.sample(&mut rng));
        [a, b, surface(a, b) + noise.sample(&mut rng)]
    });
    let data = EncodedDataset::from_rows(["x1", "x2", "y"], rows);
    let config = FitConfig { family: Some("gaussian".to_string()), ..FitConfig::default() };
    let width = |term: &str| {
        let materialized = materialize(&format!("y ~ {term}"), &data, &config).expect(term);
        let FitRequest::Standard(request) = &materialized.request else {
            panic!("{term}: expected a standard fit request");
        };
        let design = build_term_collection_design(request.data.view(), &request.spec);
        design.expect(term).design.ncols()
    };

    // The intercept and `centers − 1` centered kernel columns, at either smoothness.
    let planned = gam_terms::basis::default_num_centers(2000, 2);
    let matern = width("matern(x1, x2)");
    assert!(matern >= planned, "{matern} of {planned} columns");
    let rough = width("matern(x1, x2, nu=3/2)");
    assert!(rough >= planned, "nu=3/2: {rough} of {planned} columns");
    for other in ["tps(x1, x2)", "te(x1, x2)"] {
        let reference = width(other);
        assert!(matern + 40 >= reference, "{matern} columns beside {reference} of {other}");
    }

    let [large, middle, small] =
        [150, 100, 60].map(|k| (k, width(&format!("matern(x1, x2, k={k})"))));
    for (k, columns) in [large, middle, small] {
        assert!(columns + 25 >= k, "k={k} gives {columns} columns");
    }
    assert!(large.1 > middle.1 && middle.1 > small.1, "{large:?}, {middle:?}, {small:?}");
}
