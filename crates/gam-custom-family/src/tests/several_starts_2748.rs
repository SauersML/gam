//! gam#2748: the starts a family declares, and when a certified optimum may not be published.

use super::*;
use crate::fit::{declared_outer_starts, refused_search_came_lower};
use gam_problem::custom_family::OuterStart;
use gam_solve::rho_optimizer::{MultistartOutcome, OuterProblem};
use ndarray::array;

#[test]
fn a_smoothed_block_starts_at_n_times_its_largest_eigenvalue() {
    let layout = PenaltyLabelLayout {
        penalty_counts: vec![1, 2],
        // The block's first penalty is held fixed, so it has no coordinate in the search.
        physical_to_outer: vec![Some(0), None, Some(1)],
        fixed_log_lambdas: vec![None, Some(0.0), None],
        initial_rho: array![0.5, -1.0],
        joint_specs: std::sync::Arc::new(Vec::new()),
        joint_roots: std::sync::Arc::new(Vec::new()),
        joint_to_outer: Vec::new(),
    };
    let largest = 7.0;
    let upper = array![20.0, largest - gam_problem::log_gradient_resolution()];
    let declared = [OuterStart::SmoothedBlock(1), OuterStart::Level(2.0)];
    let starts = declared_outer_starts(&declared, &layout.initial_rho, &upper, &layout, 100);
    assert_eq!(starts[0][0], 0.5, "the other block keeps the fit's own start");
    let expected = largest + 100.0_f64.ln();
    assert!((starts[0][1] - expected).abs() < 1e-12, "the block starts at {}", starts[0][1]);
    assert_eq!(starts[1], array![2.0, 2.0]);
}

/// The second of two searches certified `certified`; the first was refused after it had seen `lowest`.
fn refusal(certified: f64, lowest: f64) -> Option<EstimationError> {
    let state = CustomOuterState::new_with_cold_signal(
        None,
        Arc::new(AtomicBool::new(false)),
        Arc::new(AtomicUsize::new(0)),
    );
    let mut outcome = MultistartOutcome {
        seeds: vec![array![0.0], array![8.0]],
        outcomes: vec![
            Err(EstimationError::InvalidInput("no certificate".to_string())),
            Ok(certified_test_outer(array![8.0], certified)),
        ],
        winner: Some(1),
        payload: state,
        lanes: 1,
        most_live: 1,
    };
    refused_search_came_lower(&mut outcome, &OuterProblem::new(1), (0, (lowest, array![-1.0])))
}

#[test]
fn an_optimum_above_a_refused_search_is_not_published() {
    assert!(refusal(151.18, 153.47).is_none(), "the refused search only came as low as 153.47");
    let error = refusal(151.18, 40.0).expect("the refused search came down to 40");
    assert!(
        matches!(
            &error,
            EstimationError::DominatedCertifiedPlateau { plateau_value, incumbent_value, incumbent_rho, .. }
                if *plateau_value == 151.18 && *incumbent_value == 40.0 && incumbent_rho == &vec![-1.0]
        ),
        "{error}"
    );
    let text = error.to_string();
    assert!(text.contains("another solution likelier"), "{text}");
    assert!(text.contains("no certificate"), "the refused search's own reason is lost: {text}");
}
