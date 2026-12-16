//! #2627: an evaluation at a θ the outer walk accepted is solved from that
//! iterate's certified inner mode, including after the reset that precedes each
//! terminal installation.
//!
//! After the search converges, the runner installs the winner's θ six times:
//! the Screening certificate's value and analytic lanes, two
//! `finalize_outer_result` calls, and the Mint certificate's two lanes. Four
//! resets separate them. Each reset used to leave only the caller's seed, and it
//! also dropped the final accepted step, which is still pending when the
//! optimizer stops. So all six re-solved the inner problem cold at a θ whose mode
//! the walk had already certified. On the event-history prior-centred fit that
//! was six identical 26-cycle solves, about 61 s (job 1212656). This replays that
//! sequence against `CustomOuterState` and counts the family evaluations.
use super::*;
use crate::penalty_labels::penalty_label_layout_with_joint;
use crate::test_support::outerobjectivegradienthessian_labeled;
use gam_solve::estimate::outer_eval_capture::{
    begin_certificate_parts_capture, take_certificate_evidence,
};
use gam_solve::rho_optimizer::OuterEvalOrder;

/// The Gaussian fixture, counting every family evaluation. The inner solve's
/// share of the count is the work a cold re-solve repeats.
#[derive(Clone)]
struct CountingGaussianFamily {
    gaussian: OneBlockGaussianFamily,
    evaluations: Arc<AtomicUsize>,
}

impl CustomFamily for CountingGaussianFamily {
    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        self.evaluations.fetch_add(1, Ordering::Relaxed);
        self.gaussian.evaluate(block_states)
    }

    fn diagonalworking_weights_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        block_idx: usize,
        d_eta: &Array1<f64>,
    ) -> Result<Option<Array1<f64>>, String> {
        self.gaussian
            .diagonalworking_weights_directional_derivative(block_states, block_idx, d_eta)
    }
}

#[test]
fn terminal_installations_reuse_the_walks_certified_mode_after_reset_2627() {
    let evaluations = Arc::new(AtomicUsize::new(0));
    let family = CountingGaussianFamily {
        gaussian: OneBlockGaussianFamily {
            y: array![0.3, -1.1, 0.8, 2.0, -0.4, 1.5],
        },
        evaluations: Arc::clone(&evaluations),
    };
    let specs = vec![ParameterBlockSpec {
        name: "walk_endpoint".to_string(),
        design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(array![
            [1.0, -1.0],
            [1.0, -0.6],
            [1.0, -0.2],
            [1.0, 0.2],
            [1.0, 0.6],
            [1.0, 1.0],
        ])),
        offset: Array1::zeros(6),
        penalties: vec![PenaltyMatrix::Dense(Array2::<f64>::eye(2))],
        nullspace_dims: vec![0],
        initial_log_lambdas: array![0.0],
        initial_beta: Some(Array1::zeros(2)),
        gauge_priority: 100,
        jacobian_callback: None,
        stacked_design: None,
        stacked_offset: None,
    }];
    let options = BlockwiseFitOptions {
        compute_covariance: false,
        ..BlockwiseFitOptions::default()
    };
    let penalty_counts = validate_blockspecs(&specs).expect("valid walk-endpoint spec");
    let layout = penalty_label_layout_with_joint(&specs, penalty_counts, Vec::new())
        .expect("valid walk-endpoint layout");
    // One outer evaluation from `seed`, with the number of family evaluations
    // it made.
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
        .expect("walk-endpoint outer evaluation");
        assert!(eval.inner_converged, "the Gaussian inner solve converges at {theta:?}");
        (eval, evaluations.load(Ordering::Relaxed))
    };

    let accepted_steps = Arc::new(AtomicUsize::new(0));
    let mut state = CustomOuterState::new_with_cold_signal(
        None,
        Arc::new(AtomicBool::new(false)),
        Arc::clone(&accepted_steps),
    );

    // The walk. Its starting iterate is accepted as soon as it is evaluated. A
    // trial at 3.0 is rejected; the trial at 1.5 is accepted, and the optimizer
    // stops there without evaluating again, so that step is still pending.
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

    // Controls at the final θ. The positive control solves from the walk's own
    // certified mode, which is a same-ρ reuse. The negative control solves cold
    // from the caller's seed, which is what every terminal installation did.
    let (reuse_gradient, reuse_count) = evaluate(
        Some(&certified_mode),
        &final_theta,
        EvalMode::ValueAndGradient,
    );
    let (reuse_value, reuse_value_count) =
        evaluate(Some(&certified_mode), &final_theta, EvalMode::ValueOnly);
    let cold_count = evaluate(None, &final_theta, EvalMode::ValueAndGradient).1;
    assert!(
        cold_count > reuse_count,
        "the evaluation count must tell a cold solve ({cold_count}) from a reuse \
         ({reuse_count}), or this test cannot see the defect",
    );

    // The runner's terminal sequence at the final θ. Each installation must cost
    // exactly a reuse and reproduce the certified mode's evaluation bit for bit.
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
        assert_eq!(
            count, control_count,
            "terminal installation {installation} ({mode:?}) made {count} family evaluations; \
             a reuse of the certified mode makes {control_count} and a cold solve {cold_count}",
        );
        assert_eq!(
            eval.objective.to_bits(),
            control.objective.to_bits(),
            "terminal installation {installation} priced {:.17e}, the certified mode {:.17e}",
            eval.objective,
            control.objective,
        );
        let gradient_bits = |g: &Array1<f64>| g.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(gradient_bits(&eval.gradient), gradient_bits(&control.gradient));
        let beta_bits = |e: &OuterObjectiveEvalResult| {
            e.inner.block_states[0].beta.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        };
        assert_eq!(beta_bits(&eval), beta_bits(control));
        if mode != EvalMode::ValueOnly {
            state.record_first_order_mode(eval.warm_start.clone());
        }
    }

    // Only the accepted final iterate was filed. The rejected trial and the
    // superseded starting iterate still solve from the caller's seed.
    state.reset();
    assert!(state.seed_for(&rejected_theta).is_none());
    assert!(state.seed_for(&start_theta).is_none());
    assert_eq!(
        state.seed_for(&final_theta).map(|seed| seed.rho.clone()),
        Some(final_theta),
    );
}

/// #979: a line search prices a trial θ by value and then asks for its gradient at the same θ.
/// The gradient prices the mode the value published. The two together evaluate the family as
/// often as one gradient from the same seed does, and read the same numbers, bit for bit. Asked
/// again, the finished evaluation is handed back.
#[test]
fn the_gradient_after_a_value_at_one_theta_solves_nothing_979() {
    let evaluations = Arc::new(AtomicUsize::new(0));
    let family = CountingGaussianFamily {
        gaussian: OneBlockGaussianFamily {
            y: array![0.3, -1.1, 0.8, 2.0, -0.4, 1.5],
        },
        evaluations: Arc::clone(&evaluations),
    };
    let specs = vec![ParameterBlockSpec {
        name: "published_mode".to_string(),
        design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(array![
            [1.0, -1.0],
            [1.0, -0.6],
            [1.0, -0.2],
            [1.0, 0.2],
            [1.0, 0.6],
            [1.0, 1.0],
        ])),
        offset: Array1::zeros(6),
        penalties: vec![PenaltyMatrix::Dense(Array2::<f64>::eye(2))],
        nullspace_dims: vec![0],
        initial_log_lambdas: array![0.0],
        initial_beta: Some(Array1::zeros(2)),
        gauge_priority: 100,
        jacobian_callback: None,
        stacked_design: None,
        stacked_offset: None,
    }];
    let options = BlockwiseFitOptions {
        compute_covariance: false,
        ..BlockwiseFitOptions::default()
    };
    let penalty_counts = validate_blockspecs(&specs).expect("valid value-probe spec");
    let layout = penalty_label_layout_with_joint(&specs, penalty_counts, Vec::new())
        .expect("valid value-probe layout");
    let criterion = crate::outer_search::OuterCriterion {
        specs: &specs,
        options: &options,
        layout: &layout,
        rho_prior: &gam_problem::RhoPrior::Flat,
        canonical_start: None,
        store: None,
        hessian_declared: true,
    };
    let evaluate = |state: &mut CustomOuterState, theta: &Array1<f64>, order: OuterEvalOrder| {
        evaluations.store(0, Ordering::Relaxed);
        let eval = criterion
            .evaluate(&family, state, theta, order)
            .expect("the Gaussian criterion is priced everywhere");
        (eval, evaluations.load(Ordering::Relaxed))
    };
    let bits = |values: &Array1<f64>| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let accepted_steps = Arc::new(AtomicUsize::new(0));
    let walk = || {
        CustomOuterState::new_with_cold_signal(
            None,
            Arc::new(AtomicBool::new(false)),
            Arc::clone(&accepted_steps),
        )
    };
    let (start_theta, trial_theta) = (array![0.5], array![1.5]);

    let mut control = walk();
    evaluate(&mut control, &start_theta, OuterEvalOrder::ValueAndGradient);
    let (fresh, fresh_count) = evaluate(&mut control, &trial_theta, OuterEvalOrder::ValueAndGradient);

    let mut state = walk();
    evaluate(&mut state, &start_theta, OuterEvalOrder::ValueAndGradient);
    let (_, value_count) = evaluate(&mut state, &trial_theta, OuterEvalOrder::Value);
    assert!(value_count > 0, "a solve evaluates the family, or the sum below says nothing");
    let (served, served_count) = evaluate(&mut state, &trial_theta, OuterEvalOrder::ValueAndGradient);
    assert_eq!(value_count + served_count, fresh_count, "the gradient solves no mode again");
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
