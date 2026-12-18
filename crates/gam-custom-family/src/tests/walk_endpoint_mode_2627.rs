//! A certified inner mode is solved once: an evaluation at a θ the search has accepted, or has just
//! priced, starts from the mode found there (#2627, #979).
use super::*;
use crate::test_support::outerobjectivegradienthessian_labeled;
use gam_solve::estimate::outer_eval_capture::{
    begin_certificate_parts_capture, take_certificate_evidence,
};
use gam_solve::rho_optimizer::OuterEvalOrder;

/// A Gaussian line that counts its evaluations.
#[derive(Clone)]
struct CountingGaussianFamily {
    gaussian: OneBlockGaussianFamily,
    evaluations: Arc<AtomicUsize>,
    /// Whether the curvature counts as moving with β, so that a gradient asks for its drift, which
    /// counts as an evaluation.
    weights_move: bool,
}

impl CustomFamily for CountingGaussianFamily {
    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        self.evaluations.fetch_add(1, Ordering::Relaxed);
        self.gaussian.evaluate(block_states)
    }

    fn exact_newton_joint_hessian_beta_dependent(&self) -> bool {
        self.weights_move
    }

    fn exact_newton_joint_hessian_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        direction: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        assert_joint_direction(block_states, direction, "counted Hessian drift");
        if self.weights_move {
            self.evaluations.fetch_add(1, Ordering::Relaxed);
        }
        Ok(Some(Array2::zeros((direction.len(), direction.len()))))
    }
}

fn counting_family(weights_move: bool) -> (CountingGaussianFamily, Arc<AtomicUsize>) {
    let evaluations = Arc::new(AtomicUsize::new(0));
    let gaussian = OneBlockGaussianFamily { y: array![0.3, -1.1, 0.8, 2.0, -0.4, 1.5] };
    let family =
        CountingGaussianFamily { gaussian, evaluations: Arc::clone(&evaluations), weights_move };
    (family, evaluations)
}

fn bits(values: &Array1<f64>) -> Vec<u64> {
    values.iter().map(|value| value.to_bits()).collect()
}

/// After a search the winner's θ is evaluated six times more, for its certificates and the fit, with
/// four resets in between. Each of the six starts from the mode the walk certified there, which is
/// still that of a pending step when the optimizer stops, and gives its numbers bit for bit (#2627).
#[test]
fn terminal_installations_reuse_the_walks_certified_mode_after_reset_2627() {
    let (family, evaluations) = counting_family(false);
    let specs = vec![penalized_line("walk_endpoint")];
    let options = BlockwiseFitOptions::default();
    let layout = label_layout(&specs);
    // An outer evaluation from `seed`, and how often it evaluated the family.
    let evaluate = |seed: Option<&ConstrainedWarmStart>, theta: &Array1<f64>, mode: EvalMode| {
        evaluations.store(0, Ordering::Relaxed);
        let eval = outerobjectivegradienthessian_labeled(
            &family,
            &specs,
            &options,
            &layout,
            theta,
            seed,
            &gam_problem::RhoPrior::Flat,
            mode,
        )
        .expect("an outer evaluation");
        assert!(eval.inner_converged, "the Gaussian inner solve converges at {theta:?}");
        (eval, evaluations.load(Ordering::Relaxed))
    };

    let accepted_steps = Arc::new(AtomicUsize::new(0));
    let mut state = CustomOuterState::with_accepted_steps(None, Arc::clone(&accepted_steps));

    // The walk accepts its first iterate as soon as it is evaluated, rejects the trial at 3.0,
    // accepts the one at 1.5 and stops there.
    let start_theta = array![0.5];
    let rejected_theta = array![3.0];
    let final_theta = array![1.5];
    for theta in [&start_theta, &rejected_theta, &final_theta] {
        state.adopt_accepted_steps();
        let eval = evaluate(state.seed_for(theta), theta, EvalMode::ValueAndGradient).0;
        state.record_first_order_mode(eval.warm_start.clone());
    }
    accepted_steps.fetch_add(1, Ordering::Relaxed);
    let certified_mode = state
        .pending_first_order_mode
        .clone()
        .expect("the accepted final step is still pending when the walk stops");
    assert_eq!(certified_mode.rho, final_theta);

    let (reuse_gradient, reuse_count) =
        evaluate(Some(&certified_mode), &final_theta, EvalMode::ValueAndGradient);
    let (reuse_value, reuse_value_count) =
        evaluate(Some(&certified_mode), &final_theta, EvalMode::ValueOnly);
    let cold_count = evaluate(None, &final_theta, EvalMode::ValueAndGradient).1;
    assert!(cold_count > reuse_count, "a cold solve costs {cold_count}, a reuse {reuse_count}");

    // Whether a reset comes first, and what is asked for.
    let terminal_sequence = [
        (true, EvalMode::ValueOnly),
        (false, EvalMode::ValueAndGradient),
        (true, EvalMode::ValueAndGradient),
        (true, EvalMode::ValueAndGradient),
        (true, EvalMode::ValueOnly),
        (false, EvalMode::ValueAndGradient),
    ];
    for (installation, (reset_first, mode)) in terminal_sequence.into_iter().enumerate() {
        if reset_first {
            state.reset();
        }
        state.adopt_accepted_steps();
        let (eval, count) = evaluate(state.seed_for(&final_theta), &final_theta, mode);
        let (control, control_count) = if mode == EvalMode::ValueOnly {
            (&reuse_value, reuse_value_count)
        } else {
            (&reuse_gradient, reuse_count)
        };
        assert_eq!(count, control_count, "evaluations of installation {installation} ({mode:?})");
        assert_eq!(eval.objective.to_bits(), control.objective.to_bits(), "{installation}");
        assert_eq!(bits(&eval.gradient), bits(&control.gradient), "{installation}");
        let beta = |eval: &OuterObjectiveEvalResult| bits(&eval.inner.block_states[0].beta);
        assert_eq!(beta(&eval), beta(control), "{installation}");
        if mode != EvalMode::ValueOnly {
            state.record_first_order_mode(eval.warm_start.clone());
        }
    }

    // The rejected trial and the iterate left behind still start from the caller's seed.
    state.reset();
    assert!(state.seed_for(&rejected_theta).is_none());
    assert!(state.seed_for(&start_theta).is_none());
    assert_eq!(
        state.seed_for(&final_theta).map(|seed| seed.rho.clone()),
        Some(final_theta),
    );
}

/// A line search prices a trial θ by value and then asks for its gradient there. The gradient
/// prices the mode the value published, solves nothing and gives the numbers of a gradient from the
/// same seed bit for bit. Asked again, the finished evaluation is handed back (#979).
#[test]
fn the_gradient_after_a_value_at_one_theta_solves_nothing_979() {
    let (family, evaluations) = counting_family(true);
    let specs = vec![penalized_line("published_mode")];
    let options = BlockwiseFitOptions::default();
    let layout = label_layout(&specs);
    let criterion = crate::outer_search::OuterCriterion {
        specs: &specs,
        options: &options,
        layout: &layout,
        rho_prior: &gam_problem::RhoPrior::Flat,
        hessian_declared: true,
    };
    let evaluate = |state: &mut CustomOuterState, theta: &Array1<f64>, order: OuterEvalOrder| {
        evaluations.store(0, Ordering::Relaxed);
        let eval = criterion
            .evaluate(&family, state, theta, order)
            .expect("the Gaussian criterion is priced everywhere");
        (eval, evaluations.load(Ordering::Relaxed))
    };
    let accepted_steps = Arc::new(AtomicUsize::new(0));
    let walk = || CustomOuterState::with_accepted_steps(None, Arc::clone(&accepted_steps));
    let (start_theta, trial_theta) = (array![0.5], array![1.5]);

    let mut control = walk();
    evaluate(&mut control, &start_theta, OuterEvalOrder::ValueAndGradient);
    let (fresh, fresh_count) = evaluate(&mut control, &trial_theta, OuterEvalOrder::ValueAndGradient);

    let mut state = walk();
    evaluate(&mut state, &start_theta, OuterEvalOrder::ValueAndGradient);
    evaluate(&mut state, &trial_theta, OuterEvalOrder::Value);
    let (served, served_count) = evaluate(&mut state, &trial_theta, OuterEvalOrder::ValueAndGradient);
    assert!(served_count < fresh_count, "the gradient solves its mode again");
    assert_eq!(served.cost.to_bits(), fresh.cost.to_bits());
    assert_eq!(bits(&served.gradient), bits(&fresh.gradient));

    // The finished evaluation answers what it holds and evaluates nothing. A certificate that
    // listens where none did has it evaluated once more, and is then told the same from the
    // stored one.
    let evidence = |state: &mut CustomOuterState, order: OuterEvalOrder| {
        begin_certificate_parts_capture();
        let (eval, count) = evaluate(state, &trial_theta, order);
        assert_eq!(eval.cost.to_bits(), fresh.cost.to_bits());
        let parts = take_certificate_evidence().parts;
        assert!(!parts.is_empty(), "the evaluation tells its certificate nothing");
        (format!("{parts:?}"), count)
    };
    for order in [OuterEvalOrder::ValueAndGradient, OuterEvalOrder::Value] {
        let (again, count) = evaluate(&mut state, &trial_theta, order);
        assert_eq!((again.cost.to_bits(), count), (fresh.cost.to_bits(), 0), "{order:?}");
    }
    let (told, told_count) = evidence(&mut state, OuterEvalOrder::ValueAndGradient);
    assert!(told_count > 0, "a gradient at a known mode evaluates the family, or a count of 0 says nothing");
    assert_eq!(served_count, told_count, "a gradient after a value only prices its mode");
    let told_again = evidence(&mut state, OuterEvalOrder::ValueAndGradient);
    assert_eq!(told_again, (told, 0));

    // The mode is served to its own seed and, once its step is accepted, to itself. It is
    // served at no other θ and to no other seed.
    let seed = |state: &CustomOuterState, theta: &Array1<f64>| {
        crate::outer_search::SeedIdentity::of(state.seed_for(theta))
    };
    let other_theta = array![2.0];
    assert!(state.published_at(&trial_theta, &seed(&state, &trial_theta)).is_some());
    assert!(state.published_at(&other_theta, &seed(&state, &other_theta)).is_none());
    assert!(state.published_at(&trial_theta, &None).is_none());
    let before = seed(&state, &trial_theta);
    accepted_steps.fetch_add(1, Ordering::Relaxed);
    state.adopt_accepted_steps();
    let after = seed(&state, &trial_theta);
    assert!(before != after, "the accepted step moves the seed");
    assert!(state.published_at(&trial_theta, &after).is_some());
}
