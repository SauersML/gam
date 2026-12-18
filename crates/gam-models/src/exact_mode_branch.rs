use crate::custom_family::{
    CustomFamily, CustomFamilyError, CustomFamilyJointHyperModeSelection, CustomFamilyWarmStart,
    EvalMode, JointPoint, ModeLine,
};
use crate::fit_orchestration::drivers::ExactJointEvaluation;
use ndarray::Array1;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// What a coefficient-mode branch and its driver tell each other about the outer walk.
///
/// `accepted_steps` is advanced by the optimizer's accept observer on every outer
/// step it accepts, through `OuterProblem::with_accepted_step_counter`
/// (#2613, #2668). `walk_resets` is advanced by the objective's reset, which the
/// driver fires before each seed's walk and before terminal certification.
/// `mode_was_followed` is the branch's answer: whether the latest evaluation solved its
/// mode from the incumbent alone (gam#3173). `search_has_ended` is the driver's question whether the
/// posterior at the next point has a second solution that counts, and `averages` the branch's answer:
/// whether its criterion is the average over two. It is `pub` because the `pub` spatial exact-joint
/// drivers take it as a parameter.
#[derive(Clone, Default)]
pub struct OuterWalkSignals {
    pub(crate) accepted_steps: Arc<AtomicUsize>,
    pub(crate) walk_resets: Arc<AtomicUsize>,
    pub(crate) mode_was_followed: Arc<AtomicBool>,
    pub(crate) search_has_ended: Arc<AtomicBool>,
    pub(crate) averages: Arc<AtomicBool>,
}

impl OuterWalkSignals {
    /// `problem` with its accept observer advancing `accepted_steps`, as in the
    /// custom-family outer loop (#2668).
    pub(crate) fn subscribe(
        &self,
        problem: gam_solve::rho_optimizer::OuterProblem,
    ) -> gam_solve::rho_optimizer::OuterProblem {
        problem.with_accepted_step_counter(Arc::clone(&self.accepted_steps))
    }

    /// The objective's reset callback: it advances `walk_resets` so the branch
    /// anchors the next walk's starting iterate at once. The driver keeps the mode it
    /// holds, unless the walk only followed that mode: `forget_mode` then drops it, so
    /// the terminal evaluation solves every start at the certified point.
    pub(crate) fn on_reset<S, F: FnMut(&mut S)>(
        &self,
        mut forget_mode: F,
    ) -> impl FnMut(&mut S) + use<S, F> {
        let signals = self.clone();
        move |state: &mut S| {
            signals.walk_resets.fetch_add(1, Ordering::Relaxed);
            if signals.mode_was_followed.load(Ordering::Relaxed) {
                forget_mode(state);
            }
        }
    }
}

/// The coefficient mode an exact profiled objective is solved from.
///
/// The profiled objective `V(θ) = min_β J(β; θ)` is a function of `θ` only when
/// the inner minimizer is reached from a start that does not depend on which outer
/// trials were evaluated before it. A warm start from the last trial breaks that: a
/// rejected line-search probe would choose the basin of the next one. A cold solve
/// at every trial keeps the value history-free but is fragile far from the seed
/// (gam#2765: at `ρ = 12` with the Jeffreys term armed, every cold start stalled
/// where the reduced information is singular, while the accepted iterates solved).
///
/// So there is one anchor, the certified mode of the current accepted outer
/// iterate, and every evaluation warm-starts from it. Value-only probes read it and
/// never write it. A derivative-bearing evaluation is not evidence of acceptance
/// either: the Strong-Wolfe line search evaluates the gradient at every trial that
/// clears Armijo (#2613), and with trials that replace the anchor two certified
/// modes alternate in the criterion at one outer point (#2973). The latest one is
/// held pending and becomes the anchor when the optimizer reports its step accepted,
/// the rule `CustomOuterState` applies to the custom-family outer loop (#2668). The
/// first one after a walk reset is that walk's starting iterate and anchors at once.
/// Before it there is no accepted iterate, so the value-only seed probes carry their
/// converged mode forward.
///
/// An evaluation at a `θ` the walk has already accepted is solved from that
/// iterate's own certified mode. After a multi-start the anchor belongs to whichever
/// walk accepted last, while the terminal certification re-evaluates the winner's
/// iterate; from another walk's mode that is a different inner problem (gam#2765: it
/// diverged onto the singular Jeffreys face). The modes are keyed by the bits of the
/// full `θ`, so a ψ move is a different iterate even where `ρ` did not move.
///
/// [`Self::evaluate`] completes this start with the fit's fixed start, and publishes the certified
/// mode with the lowest penalized objective. The anchor alone names the basin: a walk that follows a
/// mode into its saddle-node fold prices `½log σ → −∞` at a `θ` that no longer moves, with no lower
/// mode to hand over to, and does not terminate (gam#3173, gam#3209, gam#3005).
///
/// Where a search has ended, the branch looks for a second solution that counts. If there is one, its
/// criterion is from then on the average over both ([`ModeLine`]), and the driver searches on from
/// there. A branch that averages [`Self::along`] a line from the start is not asked.
pub(crate) struct ExactCoefficientModeBranch {
    /// The incumbent mode every evaluation is solved from, beside the fit's
    /// fixed start.
    anchor: Option<CustomFamilyWarmStart>,
    /// Whether `anchor` is the certified mode of an accepted outer iterate
    /// rather than a seed-time carry. Once true, seeds and value-only probes can
    /// no longer write it.
    anchored_at_iterate: bool,
    /// The certified mode of every accepted outer iterate, keyed by its `θ` bits.
    iterate_modes: Vec<(Vec<u64>, CustomFamilyWarmStart)>,
    /// The driver events this branch folds in.
    signals: OuterWalkSignals,
    /// How many accepted steps have been folded in.
    accepted_steps_adopted: usize,
    /// How many walk resets have been folded in.
    walk_resets_adopted: usize,
    /// Whether the current walk's starting iterate has anchored.
    walk_started: bool,
    /// Whether the current walk has accepted a step. Until then every evaluation solves from
    /// every start (gam#3173): the certificate moves its point after the last reset, and the
    /// fit is built from the mode found there.
    walk_has_stepped: bool,
    /// The latest converged derivative-bearing evaluation since the last accepted
    /// step, held until the optimizer reports that step accepted.
    pending_iterate: Option<(Vec<u64>, CustomFamilyWarmStart)>,
    /// The line along which every evaluation is averaged.
    line: Option<ModeLine>,
}

fn theta_bits(theta: &Array1<f64>) -> Vec<u64> {
    theta.iter().map(|value| value.to_bits()).collect()
}

impl ExactCoefficientModeBranch {
    pub(crate) fn new(signals: OuterWalkSignals) -> Self {
        let accepted_steps_adopted = signals.accepted_steps.load(Ordering::Relaxed);
        let walk_resets_adopted = signals.walk_resets.load(Ordering::Relaxed);
        Self {
            anchor: None,
            anchored_at_iterate: false,
            iterate_modes: Vec::new(),
            signals,
            accepted_steps_adopted,
            walk_resets_adopted,
            walk_started: false,
            walk_has_stepped: false,
            pending_iterate: None,
            line: None,
        }
    }

    /// A branch whose criterion is the average along `line`.
    pub(crate) fn along(line: ModeLine, signals: OuterWalkSignals) -> Self {
        Self { line: Some(line), ..Self::new(signals) }
    }

    pub(crate) fn averages(&self) -> bool {
        self.line.is_some()
    }

    /// Fold in the accepted steps and walk resets reported since the previous
    /// evaluation. An accepted step promotes the pending trial, which is the
    /// accepted iterate's own evaluation, because the observer fires after the
    /// line search that produced the step. A reset starts a new walk: its first
    /// derivative-bearing evaluation anchors at once, and a trial the previous
    /// walk never accepted is dropped.
    ///
    /// When both are reported, the step came first: a step is accepted only after
    /// its walk has evaluated, so no step can follow a reset before the next
    /// evaluation. The step is therefore folded in before the reset. A walk that
    /// ends on an accepted step keeps that iterate's certified mode, and the
    /// terminal certification the driver runs after its reset solves the winning
    /// `θ` from it rather than from the iterate before.
    fn adopt_walk_events(&mut self) {
        let accepted = self.signals.accepted_steps.load(Ordering::Relaxed);
        if accepted != self.accepted_steps_adopted {
            self.accepted_steps_adopted = accepted;
            self.walk_has_stepped = true;
            if let Some((key, warm_start)) = self.pending_iterate.take() {
                self.anchor_iterate(key, warm_start);
            }
        }
        let resets = self.signals.walk_resets.load(Ordering::Relaxed);
        if resets != self.walk_resets_adopted {
            self.walk_resets_adopted = resets;
            self.walk_started = false;
            self.walk_has_stepped = false;
            self.pending_iterate = None;
        }
    }

    fn anchor_iterate(&mut self, key: Vec<u64>, warm_start: CustomFamilyWarmStart) {
        self.iterate_modes.retain(|(bits, _)| *bits != key);
        self.iterate_modes.push((key, warm_start.clone()));
        self.anchor = Some(warm_start);
        self.anchored_at_iterate = true;
    }

    /// The criterion at `theta`, whose objective is that of `point`, with the derivatives of
    /// `eval_mode`.
    ///
    /// At the `θ` of a value-only evaluation the driver hands that evaluation over as `priced`, and
    /// the derivatives are taken at its mode. Solving again from the anchor repeated the identical
    /// coefficient solve inside every evaluation with a gradient (#979).
    pub(crate) fn evaluate<F: CustomFamily + Clone + Send + Sync + 'static>(
        &mut self,
        point: &JointPoint<'_, F>,
        theta: &Array1<f64>,
        eval_mode: EvalMode,
        priced: Option<CustomFamilyJointHyperModeSelection>,
    ) -> Result<ExactJointEvaluation<CustomFamilyJointHyperModeSelection>, CustomFamilyError> {
        let selection = match priced {
            Some(priced) => point.with_derivatives(priced, eval_mode)?,
            None => {
                let start = self.start(theta, point.rho());
                match &self.line {
                    Some(line) => point.along(line, start.as_ref(), eval_mode)?,
                    None => point.lowest_mode(&[start], eval_mode)?,
                }
            }
        };
        let search_has_ended = self.signals.search_has_ended.swap(false, Ordering::Relaxed);
        let selection = if search_has_ended && !self.averages() {
            self.averaged_over_two(point, theta, selection)?
        } else {
            self.record(eval_mode, theta, selection.result.warm_start.clone());
            selection
        };
        Ok(ExactJointEvaluation {
            objective: selection.result.objective,
            gradient: selection.result.gradient.clone(),
            hessian: selection.result.outer_hessian.clone(),
            mode: selection,
        })
    }

    /// The value at `theta` as the average over two solutions of the coefficients, which is the
    /// branch's criterion from then on. `found`, the evaluation a search ended with, where no second
    /// solution counts.
    fn averaged_over_two<F: CustomFamily + Clone + Send + Sync + 'static>(
        &mut self,
        point: &JointPoint<'_, F>,
        theta: &Array1<f64>,
        found: CustomFamilyJointHyperModeSelection,
    ) -> Result<CustomFamilyJointHyperModeSelection, CustomFamilyError> {
        let starts = [
            Some(found.result.warm_start.clone()),
            self.start(theta, point.rho()),
            self.pending_iterate.as_ref().map(|(_, mode)| mode.clone()),
        ];
        let Some((line, first)) = point.line_through_two_solutions(&starts)? else {
            return Ok(found);
        };
        let average = point.along(&line, Some(&first), EvalMode::ValueOnly)?;
        *self = Self::along(line, self.signals.clone());
        self.record(EvalMode::ValueOnly, theta, average.result.warm_start.clone());
        self.signals.averages.store(true, Ordering::Relaxed);
        Ok(average)
    }

    /// The incumbent's start for an evaluation at `theta`: the certified mode of the accepted
    /// iterate at `theta` when there is one, otherwise the anchor. `None`, a cold solve, where
    /// neither has the dimensions of `rho`.
    pub(crate) fn start(
        &mut self,
        theta: &Array1<f64>,
        rho: &Array1<f64>,
    ) -> Option<CustomFamilyWarmStart> {
        self.adopt_walk_events();
        let key = theta_bits(theta);
        self.iterate_modes
            .iter()
            .find(|(bits, _)| *bits == key)
            .map(|(_, warm)| warm)
            .or(self.anchor.as_ref())
            .filter(|warm| warm.compatible_with_rho(rho))
            .cloned()
            .map(|warm| if self.walk_has_stepped { warm } else { warm.without_agreement() })
    }

    /// Record the certified mode of an evaluation at `theta`. A derivative-bearing evaluation that
    /// starts a walk anchors at once; any later one is held pending until the optimizer accepts its
    /// step, and the next trial replaces it if it never is. A value-only probe writes only while no
    /// iterate has been accepted yet.
    pub(crate) fn record(
        &mut self,
        eval_mode: EvalMode,
        theta: &Array1<f64>,
        warm_start: CustomFamilyWarmStart,
    ) {
        self.adopt_walk_events();
        self.signals
            .mode_was_followed
            .store(warm_start.was_followed(), Ordering::Relaxed);
        if !matches!(eval_mode, EvalMode::ValueOnly) {
            let key = theta_bits(theta);
            if self.walk_started {
                self.pending_iterate = Some((key, warm_start));
            } else {
                self.anchor_iterate(key, warm_start);
                self.walk_started = true;
            }
        } else if !self.anchored_at_iterate {
            self.anchor = Some(warm_start);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    const VALUE: EvalMode = EvalMode::ValueOnly;
    const GRADIENT: EvalMode = EvalMode::ValueAndGradient;

    /// A branch over one coefficient, with the optimizer's part played by hand.
    struct Walk {
        branch: ExactCoefficientModeBranch,
        signals: OuterWalkSignals,
    }

    impl Walk {
        fn new() -> Self {
            let signals = OuterWalkSignals::default();
            Self { branch: ExactCoefficientModeBranch::new(signals.clone()), signals }
        }

        /// The coefficient an evaluation at `theta` starts from.
        fn start(&mut self, theta: f64) -> Option<f64> {
            let start = self.branch.start(&array![theta], &Array1::zeros(0))?;
            Some(start.block_beta_view(0).expect("one coefficient")[0])
        }

        fn record(&mut self, eval_mode: EvalMode, theta: f64, beta: f64) {
            let mode = CustomFamilyWarmStart::from_cached_beta(&[1], &array![beta]);
            self.branch.record(eval_mode, &array![theta], mode.expect("one coefficient"));
        }

        fn accept_step(&self) {
            self.signals.accepted_steps.fetch_add(1, Ordering::Relaxed);
        }

        fn reset(&self) {
            self.signals.walk_resets.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[test]
    fn the_branch_anchors_on_the_accepted_iterate_2765() {
        let mut walk = Walk::new();
        assert_eq!(walk.start(0.5), None, "no mode exists yet");
        // Before any iterate is accepted, value-only seed probes carry their mode forward.
        walk.record(VALUE, 0.5, 1.0);
        assert_eq!(walk.start(0.5), Some(1.0));
        walk.record(VALUE, 0.5, 2.0);
        assert_eq!(walk.start(0.5), Some(2.0));
        // The first evaluation with derivatives is the walk's starting iterate. A line search's
        // probes start from it and cannot replace it, so the value at a trial θ does not depend on
        // the order of the probes.
        walk.record(GRADIENT, 0.5, 3.0);
        walk.record(VALUE, 0.5, 4.0);
        assert_eq!(walk.start(0.5), Some(3.0));
        walk.record(GRADIENT, 0.5, 8.0);
        walk.accept_step();
        assert_eq!(walk.start(0.5), Some(8.0));
        // An accepted iterate keeps its own mode at its own θ. A multi-start's terminal
        // certification evaluates the winner again, whichever walk moved the anchor since.
        walk.record(GRADIENT, -1.5, 10.0);
        walk.accept_step();
        assert_eq!(walk.start(0.5), Some(8.0));
        assert_eq!(walk.start(2.0), Some(10.0), "a θ no iterate owns starts from the anchor");
    }

    /// #2973: the Strong-Wolfe line search evaluates the gradient at every trial that clears Armijo
    /// (#2613), so an evaluation with derivatives is not an accepted iterate. A trial that moved the
    /// anchor would choose the basin of every later probe.
    #[test]
    fn a_trial_the_optimizer_did_not_accept_leaves_the_anchor_2973() {
        let mut walk = Walk::new();
        walk.record(GRADIENT, 0.0, 1.0);
        assert_eq!(walk.start(0.1), Some(1.0));
        walk.record(GRADIENT, 0.2, -1.0);
        assert_eq!(walk.start(0.3), Some(1.0));
        walk.record(GRADIENT, 0.4, -2.0);
        assert_eq!(walk.start(0.5), Some(1.0));
        // The accepted step promotes the latest trial, which is the accepted iterate's own.
        walk.accept_step();
        assert_eq!(walk.start(0.7), Some(-2.0));
        assert_eq!(walk.start(0.4), Some(-2.0));
        // A walk that ends on an accepted step keeps that iterate's mode across the reset before
        // the terminal certification, which solves the winning θ from it.
        walk.record(GRADIENT, 0.8, 5.0);
        walk.accept_step();
        walk.reset();
        assert_eq!(walk.start(0.8), Some(5.0));
        walk.record(GRADIENT, 0.8, 5.0);
        // A reset drops a trial its walk never accepted, and the next walk's starting iterate
        // anchors at once.
        walk.record(GRADIENT, 0.85, 6.0);
        walk.reset();
        assert_eq!(walk.start(0.9), Some(5.0));
        walk.record(GRADIENT, 3.0, 7.0);
        assert_eq!(walk.start(3.1), Some(7.0));
    }
}
