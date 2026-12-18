//! A step has gained nothing when it lowers the criterion by less than its two values may be off,
//! and its model promised no more (#3018). A search in which a step stalls while the slope is far
//! from zero goes on once and then stops.
//!
//! How far a value may be off is a matter of its evaluation alone. A share of the value, which was
//! once asked of every step, stopped a search at `V = 1e5` that descended by 0.0025 a step.

use super::*;
use crate::estimate::outer_eval_capture::{
    CertificateCriterion, CertificateEvidence, InnerFactorCondition,
    record_certificate_inner_residual,
};
use crate::rho_optimizer::decrement_bands::{DecrementVerdictNotTaken, outer_objective_band};
use gam_linalg::roundoff::accumulation_growth;
use ndarray::array;

const START: f64 = 1.0e5;

/// The evidence of an evaluation whose inner solve leaves the value `energy` off, if it says so.
fn left_off(energy: Option<f64>) -> CertificateEvidence {
    CertificateEvidence { inner_residual: energy.map(inner_error), ..Default::default() }
}

/// The error of a value has a term for the rounding of what it is summed from, one for the factor
/// its log-determinant is read from, and one for its inner solve. An evaluation that leaves out
/// what one of them needs has no such sum; its value is off by its own rounding at least (#3287).
#[test]
fn the_error_of_a_value_is_summed_from_what_its_evaluation_says_3018() {
    let bare = claim_band_config(1.0e-3);
    let of_1000 = OuterConfig { problem_size: sized(1_000, 10), ..bare.clone() };
    let solved = left_off(Some(1.0e-9));
    let criterion = CertificateCriterion {
        cost: START,
        fixed_beta: START,
        logdet_h: 10.0,
        logdet_s: 0.0,
        kkt: 0.0,
        inner_residual_energy: Some(1.0e-9),
    };
    let summed = CertificateEvidence { criterion: Some(criterion), ..solved.clone() };
    let factor = InnerFactorCondition { logdet_forward_error: 4.0e-12, penalty_forward_error: 0.0 };
    let factored = CertificateEvidence { inner_factor: Some(factor), ..summed.clone() };

    let rounding = accumulation_growth(1) * START;
    let of_the_sum = accumulation_growth(1_000 + 10 * 10) * (START + 10.0);
    for (config, evidence, error) in [
        (&bare, &solved, Ok([rounding, 0.0, 1.0e-9])),
        (&of_1000, &factored, Ok([of_the_sum, 2.0e-12, 1.0e-9])),
        (&bare, &left_off(None), Err(DecrementVerdictNotTaken::NoInnerResidual)),
        (&bare, &left_off(Some(f64::NAN)), Err(DecrementVerdictNotTaken::NoInnerResidual)),
        (&of_1000, &summed, Err(DecrementVerdictNotTaken::NoLogdetForwardError)),
        (&bare, &factored, Err(DecrementVerdictNotTaken::NoProblemSize)),
    ] {
        let band = outer_objective_band(config, START, evidence);
        assert_eq!(band.map(|band| [band.channels, band.factor, band.inner_residual]), error);
    }
    assert_eq!(sample_resolution(&bare, START, &solved), rounding + 1.0e-9);
    assert_eq!(sample_resolution(&bare, START, &left_off(None)), rounding);
}

/// `V = 1e5 − ρ`, whose slope is a thousand times what the guard would claim an optimum at.
fn falling(off: Option<f64>) -> impl FnMut(&Array1<f64>) -> Result<OuterEval, EstimationError> {
    move |rho: &Array1<f64>| {
        if let Some(energy) = off {
            record_certificate_inner_residual(inner_error(energy));
        }
        Ok(evaluation(START - rho[0], array![-1.0], Some(array![[1.0]])))
    }
}

/// Eighteen steps of a line search, reported `at_once` together: how many stalled, and whether
/// that ended the search. Every model promises just what its step gains.
fn by_slope(config: &OuterConfig, step: f64, off: Option<f64>, at_once: usize) -> (usize, bool) {
    let mut objective = analytic(1, Derivative::Unavailable).closed_form(falling(off));
    let mut guard = CostStallGuard::new(config, Arc::default());
    let resolution = sample_resolution(config, START, &left_off(off));
    guard.observe_seed(&array![0.0], START, resolution, 1.0);
    let ledger: Arc<AcceptedStepLedger> = Arc::default();
    let start = OuterIncumbent { rho: array![0.0], cost: START, gradient: array![-1.0] };
    let mut bridge = OuterFirstOrderBridge {
        cost_stall: Some(guard),
        cost_stall_bounds: Some((array![-30.0], array![30.0])),
        accepted_steps: Arc::clone(&ledger),
        incumbent: Some(start),
        ..first_order_bridge(&mut objective, 1)
    };
    let mut stopped = false;
    for taken in 1..=18_usize {
        let rho = array![taken as f64 * step];
        if FirstOrderObjective::eval_grad(&mut bridge, &rho).is_err() {
            stopped = true;
            break;
        }
        if taken % at_once == 0 {
            for iter in taken - at_once..taken {
                ledger.push(AcceptedOuterStep {
                    iter,
                    step_norm: step,
                    actual_decrease: step,
                    predicted_decrease: step,
                });
            }
        }
    }
    (bridge.cost_stall.as_ref().map_or(0, CostStallGuard::stuck_escapes), stopped)
}

/// Twelve steps of the trust region, whose models promise nothing: what ended the search.
fn by_curvature(config: &OuterConfig, step: f64, off: Option<f64>) -> Option<String> {
    let mut objective = analytic(1, Derivative::Analytic).closed_form(falling(off));
    let bounds = (array![-30.0], array![30.0]);
    let (mut bridge, ledger, _) = guarded_bridge(&mut objective, config, bounds);
    let resolution = sample_resolution(config, START, &left_off(off));
    let guard = bridge.cost_stall.as_mut().expect("the guard");
    guard.observe_second_order_seed(&array![0.0], START, resolution, 1.0, Some(true));
    let stop = (0..12_usize).find_map(|iter| {
        let rho = array![(iter + 1) as f64 * step];
        eval_accepted_hessian_3017(&mut bridge, &ledger, &rho, iter).err()
    });
    let stalls = bridge.cost_stall.as_ref().map_or(0, CostStallGuard::stuck_escapes);
    assert!(stop.is_some() || stalls == 0, "{stalls} stalls");
    stop.map(|stop| stop.into_message())
}

/// Fifty rows tell criteria apart to a hundredth. That says how much may be left to gain at an
/// optimum, not what a step has gained: a quarter of it is progress (#3286). A step within the
/// error of the inner solves is none, however large, and neither is the least one a number of
/// this size can make, where the evaluations say nothing of their error or of the rows.
#[test]
fn a_step_stalls_within_the_error_of_its_values_3018() {
    let unsized_criterion = claim_band_config(1.0e-3);
    let of_50 = OuterConfig { problem_size: sized(50, 1), ..unsized_criterion.clone() };
    let least = START - START.next_down();
    for (config, step, off, stalls) in [
        (&of_50, 0.0025, Some(1.0e-9), false),
        (&of_50, 0.0025, None, false),
        (&of_50, 0.025, Some(0.05), true),
        (&of_50, 0.025, None, false),
        (&of_50, least, None, true),
        (&unsized_criterion, least, None, true),
    ] {
        let expected = if stalls { (2, true) } else { (0, false) };
        assert_eq!(by_slope(config, step, off, 1), expected, "{step}, {off:?}");
        let stop = stalls.then_some(ARC_UNPROGRESSING_STALL_SENTINEL);
        assert_eq!(by_curvature(config, step, off).as_deref(), stop, "{step}, {off:?}");
    }
    // Two stalls reported together count as two.
    assert_eq!(by_slope(&of_50, 0.025, Some(0.05), 2), (2, true));
}
