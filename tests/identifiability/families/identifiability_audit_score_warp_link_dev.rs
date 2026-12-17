//! A flex block of the survival marginal-slope family yields the directions it
//! shares with a parametric block, under the family's gauge priorities.

use gam::identifiability::audit::audit_identifiability;
use gam_problem::test_support::spec_from_dense_with_priority;
use ndarray::Array2;
use std::f64::consts::PI;

const ROWS: usize = 128;

fn columns(functions: &[&dyn Fn(f64) -> f64]) -> Array2<f64> {
    Array2::from_shape_fn((ROWS, functions.len()), |(row, column)| {
        functions[column](row as f64 / (ROWS as f64 - 1.0))
    })
}

#[test]
fn flex_blocks_yield_what_the_parametric_blocks_own() {
    let wave = |frequency: f64| move |t: f64| (frequency * PI * t).sin();
    // A covariate that is no polynomial of time.
    let z = |t: f64| (2.7 * t + 0.3).sin();
    let own_warp = columns(&[&wave(5.0), &wave(7.0)]);
    let shared_warp = columns(&[&z, &|t| z(t).powi(3) - 0.6 * z(t)]);
    let own_link = columns(&[&wave(11.0), &wave(13.0)]);
    let shared_link = columns(&[&wave(1.0), &wave(9.0)]);
    for (score_warp, link, expected) in [
        (&own_warp, &own_link, vec![]),
        (&shared_warp, &own_link, vec![("score_warp_dev", 0)]),
        (&own_warp, &shared_link, vec![("link_dev", 0)]),
        (&shared_warp, &shared_link, vec![("score_warp_dev", 0), ("link_dev", 0)]),
    ] {
        let block = |name: &str, design: &Array2<f64>, priority: u8| {
            spec_from_dense_with_priority(name, design.clone(), priority)
        };
        let audit = audit_identifiability(&[
            block("time", &columns(&[&|_| 1.0, &|t| t, &|t| t * t]), 200),
            block("marginal", &columns(&[&z, &|t| z(t) * z(t)]), 150),
            block("slope", &columns(&[&wave(1.0), &wave(2.0)]), 120),
            block("score_warp_dev", score_warp, 80),
            block("link_dev", link, 60),
        ])
        .expect("audit");
        assert!(!audit.fatal, "{}", audit.summary);
        let dropped: Vec<(&str, usize)> = audit
            .dropped_columns
            .iter()
            .map(|dropped| (dropped.block.as_str(), dropped.column))
            .collect();
        assert_eq!(dropped, expected, "{}", audit.summary);
    }
}
