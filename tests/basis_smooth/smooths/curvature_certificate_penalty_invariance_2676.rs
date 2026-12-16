//! Two penalties can be the same up to a factor. Only the sum of their weights then matters,
//! and the curvature of the criterion along the other direction is rounding error, whose sign
//! once decided whether a fit was refused (#2676).

use crate::common::{config, dataset, fit_standard};
use gam::StandardFitResult;
use gam::solver::penalty_invariance::PenaltyMapInvariance;
use gam::terms::PenaltySpec;
use gam::terms::construction::canonicalize_penalty_specs;
use gam::test_support::synthetic::geo_disease_columns;

fn fit(length_scale: &str) -> StandardFitResult {
    let (x, y) = geo_disease_columns(1500, 20260226);
    let mut columns = vec![("y".to_string(), y.to_vec())];
    columns.extend((0..16).map(|j| (format!("pc{j}"), x.column(j).to_vec())));
    let named: Vec<(&str, &[f64])> =
        columns.iter().map(|(name, values)| (&name[..], &values[..])).collect();
    let axes: Vec<String> = (0..16).map(|j| format!("pc{j}")).collect();
    let formula = format!(
        "y ~ matern({}, centers=10, double_penalty=false{length_scale})",
        axes.join(", ")
    );
    fit_standard(&formula, &dataset(&named), &config("binomial"))
}

/// The number of directions along which no penalty changes, the least difference that this
/// count can see, and the least difference `‖S − c T‖ / ‖T‖` of two penalties.
fn redundancy(fit: &StandardFitResult) -> (usize, f64, f64) {
    let specs: Vec<PenaltySpec> = fit
        .design
        .penalties
        .iter()
        .map(|penalty| PenaltySpec::Block {
            local: penalty.local.clone(),
            col_range: penalty.col_range.clone(),
            structure_hint: penalty.structure_hint.clone(),
            op: penalty.op.clone(),
        })
        .collect();
    let width = fit.design.design.ncols();
    let (penalties, _) = canonicalize_penalty_specs(&specs, &vec![0; specs.len()], width, "test")
        .expect("the penalties");
    let count = PenaltyMapInvariance::from_canonical_penalties(&penalties, width)
        .expect("the redundant directions");
    let mut least = f64::INFINITY;
    for (i, s) in penalties.iter().enumerate() {
        for t in penalties[..i].iter().filter(|t| t.col_range == s.col_range) {
            let square = (&t.local * &t.local).sum();
            let rest = &s.local - &(&t.local * ((&s.local * &t.local).sum() / square));
            least = least.min(((&rest * &rest).sum() / square).sqrt());
        }
    }
    (count.dimension(), count.resolution(), least)
}

#[test]
fn the_auto_geometry_carries_no_exact_invariance_and_still_certifies_2676() {
    let (count, resolution, least) = redundancy(&fit(""));
    assert_eq!(count, 0, "penalties that differ by {least} count as the same");
    assert!(least > resolution, "{least} is not above {resolution}");
}

/// With a length scale far below the distance of the centers the penalties become the same.
/// The scale is fixed, since the search for it would leave this region.
#[test]
fn a_redundant_penalty_map_still_fits_and_certifies_2676() {
    let (count, _, least) = redundancy(&fit(", length_scale=0.02"));
    assert!(least < 1e-10, "the penalties differ by {least}");
    assert!(count >= 1, "penalties that differ by {least} do not count as the same");
}
