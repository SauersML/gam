//! What follows a refused certificate: another search, from the point the refusal names, as long as
//! the certified value falls from one refusal to the next.

use super::*;
use ndarray::array;

/// A flat valley is left by very small steps, here one in 10⁵ and one in 10⁶ of the value. A search
/// that asked for more stopped in it (#2374). Only what the rounding of the values can explain is
/// no descent.
#[test]
fn a_search_goes_on_after_a_refusal_if_the_value_fell_2374() {
    for (before, now, goes_on) in [
        (None, 455.4, true),
        (Some(342.0730), 342.0580, true),
        (Some(455.4), 455.4 - 5.0e-4, true),
        (Some(1.0e-2), 1.0e-3, true),
        (Some(455.4), 455.4, false),
        (Some(455.4), 455.4 - 4.0 * f64::EPSILON * 456.4, false),
        (Some(455.4), 455.41, false),
        (Some(455.4), f64::NAN, false),
        (Some(455.4), f64::NEG_INFINITY, false),
    ] {
        assert_eq!(certify_reseed_admitted(before, now), goes_on, "{before:?} to {now}");
    }
}

/// A refusal that names no other point stands: the same search from the same point would only have
/// more iterations (#2817). Of several points the one below a saddle is taken, and none is kept
/// for later.
#[test]
fn a_refusal_names_at_most_one_point_to_go_on_from_2817() {
    let plan = plan(&analytic(2, Derivative::Analytic).capability());
    let mut refused = OuterResult::new(array![1.0, 2.0], 3.0, 4, true, plan);
    assert!(take_certify_reseed(&mut refused).is_none());
    refused.saddle_escape_reseed = Some(array![1.0, 3.0]);
    refused.wrong_rail_reseed = Some(array![1.5, 2.0]);
    refused.active_set_reseed = Some(ActiveSetReseed {
        rho: array![1.0, 2.0],
        bounds: (array![-4.0, 2.0], array![4.0, 2.0]),
    });
    let taken = take_certify_reseed(&mut refused).expect("a point below the saddle");
    assert_eq!((taken.kind, taken.rho), (CertifyReseedKind::SaddleEscape, array![1.0, 3.0]));
    assert!(taken.search_bounds_override.is_none());
    assert!(take_certify_reseed(&mut refused).is_none());
}

/// Two criteria are told apart to `1/(2n)`, whatever the tolerance of the search and the size of
/// the value (#2954). A row of weight `c` counts as `c` rows where the caller says so; the sums
/// still run over the rows (#3192). A criterion without a size, or with a count that is none,
/// tells nothing apart.
#[test]
fn a_criterion_is_resolved_by_what_its_rows_tell_3192() {
    let resolved = |problem_size: OuterProblemSize, tolerance: f64| {
        outer_criterion_resolution(&OuterConfig { problem_size, tolerance, ..Default::default() })
    };
    for tolerance in [1.0e-12, 1.0e-2, 10.0] {
        for n_obs in [1_usize, 50, 1_000_000] {
            assert_eq!(resolved(sized(n_obs, 3), tolerance), 0.5 / n_obs as f64);
        }
        assert_eq!(resolved(OuterProblemSize::default(), tolerance), 0.0);
    }
    for (count, resolution) in
        [(7_000.0, 0.5 / 7_000.0), (0.0, 0.0), (-1.0, 0.0), (f64::NAN, 0.0), (f64::INFINITY, 0.0)]
    {
        let counted = OuterProblem::new(2).with_information_count(count);
        let before = counted.with_problem_size(1_000, 5).config().problem_size;
        let rows = OuterProblem::new(2).with_problem_size(1_000, 5);
        let after = rows.with_information_count(count).config().problem_size;
        assert_eq!((before.n_obs, after.n_obs), (Some(1_000), Some(1_000)));
        assert_eq!([before, after].map(|size| resolved(size, 1.0e-5)), [resolution; 2]);
    }
}
