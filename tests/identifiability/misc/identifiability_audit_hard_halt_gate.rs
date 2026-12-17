//! A cross-block alias is resolved by gauge priority, and refused without one (#292).

use gam::identifiability::audit::audit_identifiability;
use gam_problem::test_support::spec_from_dense_with_priority;
use ndarray::Array2;
use std::f64::consts::PI;

const ROWS: usize = 200;

/// The survival marginal-slope shape: marginal and slope share one spatial basis,
/// and only the slope's row scaling by the score separates them.
#[test]
fn marginal_and_slope_on_one_basis_resolve_by_priority_292() {
    let x = |row: usize| -1.0 + 2.0 * row as f64 / (ROWS as f64 - 1.0);
    // Chebyshev polynomials of the row's own time, a different covariate from `x`.
    let time = Array2::from_shape_fn((ROWS, 12), |(row, degree)| {
        let t = -1.0 + 2.0 * ((row * 83) % 199) as f64 / 198.0;
        (degree as f64 * t.acos()).cos()
    });
    let sines = |columns: usize| {
        Array2::from_shape_fn((ROWS, columns), |(row, k)| ((k + 1) as f64 * PI * x(row)).sin())
    };
    let score = Array2::from_shape_fn((ROWS, 1), |(row, _)| 0.6 + 0.4 * x(row));
    for (priorities, slope, fatal, kept) in [
        ([100, 100, 100], sines(10), true, 23),
        ([200, 150, 120], sines(10), false, 23),
        ([200, 150, 120], sines(10) * &score, false, 33),
    ] {
        let specs = [
            spec_from_dense_with_priority("time_surface", time.clone(), priorities[0]),
            spec_from_dense_with_priority("marginal_surface", sines(11), priorities[1]),
            spec_from_dense_with_priority("slope_surface", slope, priorities[2]),
        ];
        let audit = audit_identifiability(&specs).expect("audit");
        assert_eq!(audit.fatal, fatal, "{}", audit.summary);
        let total: usize = audit.blocks.iter().map(|block| block.effective_dim).sum();
        assert_eq!(total, kept, "{}", audit.summary);
        if !fatal {
            for dropped in &audit.dropped_columns {
                assert_eq!(dropped.block, "slope_surface", "{}", audit.summary);
            }
        }
    }
}
