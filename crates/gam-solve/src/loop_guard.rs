//! Certified termination (#968): ONE exhaustion/stagnation policy for
//! every damped inner loop.
//!
//! # The bug genus this kills
//!
//! Every hang in the tracker's history (#874, #789, #683, #744, the
//! survival-AFT cluster, #826's 42-minute frozen-residual stall) traces to
//! the same structural flaw: termination safety was a per-branch,
//! hand-replicated convention. The #874 postmortem is the canonical
//! specimen — the LM *gain-reject* branch lacked the exhaustion guard its
//! sibling *screening-reject* branch in the SAME file already had. Guard
//! drift between sibling branches is the control-flow twin of the
//! objective↔gradient desync class, and the cure is the same: a single
//! source of truth that branches consume and cannot locally re-derive.
//!
//! # The policy pieces
//!
//! `madsen_can_retry` / `madsen_retry_exhausted` own the damped-retry
//! exhaustion question for Madsen-style Levenberg–Marquardt loops: a retry
//! is alive while the damping is finite and below `MADSEN_DAMPING_CAP`,
//! and dead once attempts run out or damping leaves that window. Both
//! engines (reweight.rs Madsen-LM and the custom_family.rs spectral
//! Newton) must answer this question through these functions — never
//! through a local predicate.
//!
//! [`IterationBound`] and [`RejectEscalator`] are the two *distinct*
//! safety mechanisms of an unbounded damped-retry loop, kept as two types
//! on purpose. The bound owns the per-iteration hard count: it ticks once
//! at the top of EVERY pass — including `continue` paths that neither
//! accept a step nor reach a reject ritual (a failed direction solve,
//! special cases) — and is the net that makes an unbounded `loop {}` safe. The
//! escalator owns the geometric damping discipline applied on REJECTS
//! only. A single type coupling "count++" to "reject" would either
//! double-count iterations or silently assume every non-accepting pass
//! reaches a reject ritual — the exact unbounded-loop hole the guard
//! exists to close (see the #968 thread's design note).
//!
//! [`FlatStreak`] owns the consecutive-window discipline every stagnation
//! detector shares: a streak that grows on "flat" readings, resets on
//! recovery, and fires once it spans the window. Loops that own a
//! scale-aware flatness predicate of their own (the custom_family
//! joint-Newton objective-flat counter, the blockwise frozen-loglik
//! divergence detector) consume it directly — they answer the question
//! attempt caps cannot see: a loop that still "makes progress" every
//! iteration but whose MERIT is frozen. #744 ran to cycle 1199/1200 at a
//! flat residual; #826 burned a CI timeout on a frozen joint residual. The
//! caller feeds its descent quantity (penalized NLL, residual norm, |g|)
//! through its own flatness predicate once per iteration; the streak
//! reports a plateau once flat readings span a consecutive window — long
//! before any iteration cap.
//!
//! # Verdicts, not panics
//!
//! Exhaustion is an escalation event: the consuming loop converts
//! [`LoopVerdict::Plateaued`] / [`LoopVerdict::Exhausted`] into its
//! honest terminal status (`StalledAtValidMinimum`,
//! `LmStepSearchExhausted`, …) and unwinds. Never a hang, never a panic,
//! never a silent wrong answer.
//!
//! # Migration map (each step deleted a hand-rolled guard)
//!
//! 1. (done) reweight.rs `lm_can_retry`/`lm_retry_exhausted` local fns +
//!    the local `LM_MAX_LAMBDA` const deleted; call sites consume this
//!    module's policy.
//! 2. (done) The 7 copies of the reweight.rs reject ritual
//!    (`loop_lambda *= factor; factor *= 2.0; continue`) collapsed onto
//!    `RejectEscalator::escalate`, and the per-iteration hard count
//!    moved into [`IterationBound`], so neither discipline can drift
//!    per-branch.
//! 3. (done) custom_family.rs: the joint-Newton objective-flat counter
//!    and the blockwise frozen-loglik divergence streak both ride
//!    [`FlatStreak`] — the #826-class exit discipline now lives here, not
//!    in per-loop counters. The richer certificate machinery those loops
//!    layer on top (geometric-tail bound, clamped-step side condition)
//!    stays local: it is *policy about what counts as flat*, which the
//!    loops rightly own; the streak/window discipline is what must not
//!    fork.
//! 4. (dropped) Terminal-verdict reporting into heartbeat scopes: the
//!    `[JN-EXIT]`/`[PIRLS]` per-exit log lines already name why a loop
//!    ended; a parallel verdict channel in the process monitor would be
//!    redundant global state.

/// Damping floor for Madsen-style LM loops: the unit roundoff.
///
/// The damping enters as `H_ii + λ·D_ii²` with `D² = diag(H)`, so a relative
/// damping below `u` adds nothing the arithmetic can hold and the damped system
/// IS the Newton system. No smaller value means anything; a larger floor would
/// be a ridge nobody chose.
pub(crate) const MADSEN_DAMPING_FLOOR: f64 = gam_linalg::roundoff::UNIT_ROUNDOFF;

/// Damping ceiling for Madsen-style LM retries: the reciprocal unit roundoff.
///
/// The damped step `(H + λD²)⁻¹g` is `1/λ` of the Newton step along every
/// coordinate once the damping dominates, so beyond `1/u` it is below the
/// roundoff of the step it replaces — numerically a zero step. Retrying cannot
/// make progress, so the retry chain is declared dead.
pub(crate) const MADSEN_DAMPING_CAP: f64 = 1.0 / gam_linalg::roundoff::UNIT_ROUNDOFF;

/// Is a damped retry still alive at this damping level?
#[inline]
pub(crate) fn madsen_can_retry(damping: f64) -> bool {
    damping.is_finite() && damping < MADSEN_DAMPING_CAP
}

/// Has the retry chain exhausted its budget — by attempt count or by the
/// damping leaving the productive window?
#[inline]
pub(crate) fn madsen_retry_exhausted(damping: f64, attempts: usize, max_attempts: usize) -> bool {
    attempts >= max_attempts || !damping.is_finite() || damping > MADSEN_DAMPING_CAP
}

/// Terminal verdict of a guarded loop. `Continue` is the only
/// non-terminal answer; the two terminal verdicts are ESCALATION events
/// the consumer must convert into an honest status, never swallow.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoopVerdict {
    Continue,
    /// The merit stream is frozen: stop and report the current iterate as
    /// the honest answer (StalledAtValidMinimum if KKT-near, else a named
    /// stall) instead of grinding out the remaining budget (#744, #826).
    Plateaued,
    /// Attempts or damping window exhausted (#874's missing branch guard).
    Exhausted,
}

/// Consecutive-flatness streak: the window discipline shared by every
/// stagnation detector in the tree. The caller owns the flatness
/// predicate (scale-aware objective tolerance, frozen log-likelihood,
/// sub-tolerance relative improvement, …); this type owns the part that
/// historically forked per loop — grow on flat, reset on recovery, fire
/// once the streak spans the window, and keep firing while it persists.
#[derive(Clone, Debug)]
pub struct FlatStreak {
    window: usize,
    streak: usize,
}

impl FlatStreak {
    pub fn new(window: usize) -> Self {
        Self {
            window: window.max(1),
            streak: 0,
        }
    }

    /// Record one pre-judged flatness reading; returns the current verdict.
    pub fn note(&mut self, flat: bool) -> LoopVerdict {
        if flat {
            self.streak += 1;
            if self.streak >= self.window {
                return LoopVerdict::Plateaued;
            }
        } else {
            self.streak = 0;
        }
        LoopVerdict::Continue
    }

    /// Hard reset, e.g. after a non-finite merit re-baselines the stream.
    pub fn reset(&mut self) {
        self.streak = 0;
    }

    /// Current consecutive-flat count (diagnostic; the verdict is the
    /// contract).
    pub fn streak(&self) -> usize {
        self.streak
    }
}

/// Per-iteration hard bound for a damped retry loop: the net that makes
/// an unbounded `loop {}` safe. Tick it once at the top of EVERY pass —
/// accepted, rejected, or any `continue` path that reaches neither — and
/// ask `IterationBound::exhausted_at` wherever the loop's exhaustion
/// question is posed. Created fresh per outer iteration.
#[derive(Clone, Debug)]
pub struct IterationBound {
    used: usize,
    max: usize,
}

impl IterationBound {
    pub fn new(max: usize) -> Self {
        Self {
            used: 0,
            max: max.max(1),
        }
    }

    /// Count one loop pass. Top-of-loop, unconditionally.
    pub fn tick(&mut self) {
        self.used += 1;
    }

    /// Passes counted so far (diagnostics: `last_step_halving`, logs).
    pub fn used(&self) -> usize {
        self.used
    }

    /// The configured cap (diagnostics).
    pub fn max(&self) -> usize {
        self.max
    }

    /// Has the pass count alone exhausted the budget?
    pub(crate) fn count_exhausted(&self) -> bool {
        self.used >= self.max
    }

    /// The single exhaustion question: count OR damping window
    /// (`madsen_retry_exhausted`, answered from owned state).
    pub(crate) fn exhausted_at(&self, damping: f64) -> bool {
        madsen_retry_exhausted(damping, self.used, self.max)
    }

}

/// Initial damping multiplier on the first rejection of an iteration.
/// Doubles on every further rejection (geometric escalation), reaching
/// `MADSEN_DAMPING_CAP` from `MADSEN_DAMPING_FLOOR` in 15 rejections — the established
/// reweight.rs schedule, now owned here.
pub(crate) const MADSEN_INITIAL_REJECT_FACTOR: f64 = 2.0;

/// Moré's (1978, §4; MINPACK `lmder`) lower safeguard on the interpolated
/// step fraction after a rejection: one rejection shrinks the trust radius
/// by at most ×10, so a single wild trial cannot over-damp the iteration.
pub(crate) const MORE_REJECT_INTERPOLATION_FLOOR: f64 = 0.1;

/// Geometric damping escalator for one reject chain
/// (Madsen–Nielsen–Tingleff eq 3.16: the multiplier starts at 2 and
/// doubles on every rejection, so successive bumps are ×2, ×4, ×8, …).
/// Owns the factor and the reject count as one indivisible discipline —
/// no branch can bump the damping without advancing the schedule, the
/// drift mode behind #874. Deliberately does NOT own the per-iteration
/// count; that is [`IterationBound`]'s job (see module docs for why the
/// two must not be one type).
#[derive(Clone, Debug)]
pub struct RejectEscalator {
    factor: f64,
    rejects: usize,
}

impl Default for RejectEscalator {
    fn default() -> Self {
        Self::new()
    }
}

impl RejectEscalator {
    pub fn new() -> Self {
        Self {
            factor: MADSEN_INITIAL_REJECT_FACTOR,
            rejects: 0,
        }
    }

    /// Record a rejection: bumps the damping and advances the geometric
    /// schedule in one indivisible step.
    pub(crate) fn escalate(&mut self, damping: &mut f64) {
        *damping *= self.factor;
        self.factor *= 2.0;
        self.rejects += 1;
    }

    /// Record a rejection whose trial objective was evaluated: the damping
    /// jumps to the value the rejected trial itself indicates, never less
    /// than the geometric schedule's bump (which advances as in
    /// [`Self::escalate`], so the exhaustion guarantees are unchanged).
    ///
    /// Moré (1978, "The Levenberg–Marquardt algorithm: implementation and
    /// theory", §4; MINPACK `lmder`) shrinks the trust region after a
    /// rejected step by minimising the quadratic through `f(0)`, `f'(0)` and
    /// the observed `f(1)` along the step:
    ///
    /// ```text
    ///   φ(t) = f + t·g'δ + t²·(−ared − g'δ),   φ(1) = f − ared
    ///   t*   = argmin φ = ½·g'δ / (g'δ + ared)
    /// ```
    ///
    /// with `ared = f(β) − f(β+δ) ≤ 0` and `g'δ < 0`, so `t* ≤ ½`; Moré's
    /// safeguard keeps `t* ≥ 1/10`. That fixes the new radius `t*·‖δ‖_D`.
    /// In the damping parametrisation the step length along δ behaves as
    /// `1/(σ + λ)` where `σ = δᵀHδ / δᵀD²δ` is the Rayleigh quotient of the
    /// bare curvature in the damping metric, so the radius `t*·‖δ‖_D` is
    /// reached at `λ' = (σ + λ)/t* − σ`. `σ + λ = δᵀ(H+λD²)δ / δᵀD²δ > 0`
    /// for any solvable damped system, so `λ' > λ`.
    ///
    /// This is what lets an iteration whose undamped Newton step overshoots
    /// by orders of magnitude (the rare-event binomial cold start, where the
    /// damping must cross from `u` to `O(1)`) reach the right damping in one
    /// or two trials instead of the ~log₂-many doublings of the geometric
    /// schedule, each of which re-solves an unchanged step.
    ///
    /// Falls back to [`Self::escalate`] when the trial carries no usable
    /// interpolation information (non-finite inputs, a non-descent step, or
    /// a non-negative actual reduction — e.g. a rejection for non-finite
    /// gradient arithmetic).
    pub(crate) fn escalate_from_rejected_trial(
        &mut self,
        damping: &mut f64,
        directional_derivative: f64,
        actual_reduction: f64,
        rayleigh_curvature: f64,
    ) {
        let lambda = *damping;
        let shifted = rayleigh_curvature + lambda;
        let informative = directional_derivative.is_finite()
            && directional_derivative < 0.0
            && actual_reduction.is_finite()
            && actual_reduction < 0.0
            && shifted.is_finite()
            && shifted > 0.0;
        self.escalate(damping);
        if !informative {
            return;
        }
        let t_star = (0.5 * directional_derivative
            / (directional_derivative + actual_reduction))
            .max(MORE_REJECT_INTERPOLATION_FLOOR);
        let interpolated = shifted / t_star - rayleigh_curvature;
        if interpolated.is_finite() && interpolated > *damping {
            *damping = interpolated;
        }
    }

    /// Rejections recorded since construction (diagnostics).
    pub fn rejects(&self) -> usize {
        self.rejects
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// #874 regression shape: a reject storm must reach the damping
    /// ceiling in a bounded number of escalations no matter which branch
    /// asks — the escalator owns the schedule, the predicates own the
    /// window.
    #[test]
    fn reject_storm_exhausts_in_bounded_steps() {
        let mut esc = RejectEscalator::new();
        let mut damping = 1.0;
        let mut steps = 0usize;
        while madsen_can_retry(damping) {
            esc.escalate(&mut damping);
            steps += 1;
            assert!(steps <= 64, "escalation must reach the damping cap");
        }
        // Geometric doubling of the factor reaches 1e12 in ~9 escalations.
        assert!(steps <= 16, "escalation took {steps} steps");
        assert_eq!(esc.rejects(), steps);
        assert!(madsen_retry_exhausted(damping, 0, usize::MAX));
    }

    /// And the dual: escalations do NOT advance the iteration bound on
    /// their own — collapsing the rituals onto the escalator must not
    /// double-count attempts against the per-iteration budget.
    #[test]
    fn escalations_do_not_double_count_iterations() {
        let mut bound = IterationBound::new(10);
        let mut esc = RejectEscalator::new();
        let mut damping = 1.0;
        bound.tick();
        for _ in 0..3 {
            esc.escalate(&mut damping);
        }
        assert_eq!(bound.used(), 1);
        assert_eq!(esc.rejects(), 3);
        assert!(!bound.count_exhausted());
    }

    /// A 1-D quadratic model `f(β) = ½σβ²` with gradient `σβ₀` has exact
    /// damped steps `δ(λ) = −σβ₀/(σ+λ)` (D² = 1). When the observed trial
    /// is a much stronger overshoot than the model predicts, the
    /// interpolated damping must land where the step shrinks to Moré's
    /// `t*` fraction — `(σ+λ)/t* − σ` — in one rejection, far beyond the
    /// geometric bump, while the schedule still advances.
    #[test]
    fn rejected_trial_interpolation_jumps_to_mores_radius() {
        let sigma = 1.0;
        let mut esc = RejectEscalator::new();
        let mut damping = MADSEN_DAMPING_FLOOR;
        // g'δ = −1; observed f(1) − f(0) = +3 ⇒ ared = −3 ⇒ t* = ½·1/4 = 1/8.
        esc.escalate_from_rejected_trial(&mut damping, -1.0, -3.0, sigma);
        let expected = (sigma + MADSEN_DAMPING_FLOOR) / 0.125 - sigma;
        assert!((damping - expected).abs() <= 1e-12 * expected);
        assert_eq!(esc.rejects(), 1);
        // The step length ratio δ(λ')/δ(λ) equals t*.
        let ratio = (sigma + MADSEN_DAMPING_FLOOR) / (sigma + damping);
        assert!((ratio - 0.125).abs() < 1e-12);
    }

    /// A catastrophic overshoot is bounded by Moré's ×10 radius safeguard.
    #[test]
    fn rejected_trial_interpolation_respects_mores_safeguard() {
        let mut esc = RejectEscalator::new();
        let mut damping = 1.0;
        esc.escalate_from_rejected_trial(&mut damping, -1.0, -1.0e12, 2.0);
        assert!((damping - ((2.0 + 1.0) / MORE_REJECT_INTERPOLATION_FLOOR - 2.0)).abs() < 1e-9);
    }

    /// Mild rejections never escalate slower than the geometric schedule,
    /// and uninformative trials fall back to it exactly.
    #[test]
    fn rejected_trial_interpolation_never_undercuts_the_schedule() {
        // Tiny curvature: interpolation suggests (σ+λ)/t*−σ ≈ 2λ + σ, but the
        // schedule's ×2 bump must still be honoured (max of the two).
        let mut esc = RejectEscalator::new();
        let mut damping = 1.0;
        esc.escalate_from_rejected_trial(&mut damping, -1.0, -1.0e-9, 0.0);
        assert!(damping >= 2.0);
        for (lin, ared, sigma) in [
            (1.0, -1.0, 1.0),           // ascent direction
            (-1.0, 0.5, 1.0),           // positive actual reduction
            (-1.0, f64::INFINITY, 1.0), // non-finite trial
            (-1.0, f64::NAN, 1.0),
            (-1.0, -1.0, f64::NAN),
            (-1.0, -1.0, -2.0), // σ + λ ≤ 0: no solvable damped model
        ] {
            let mut esc = RejectEscalator::new();
            let mut damping = 1.0;
            esc.escalate_from_rejected_trial(&mut damping, lin, ared, sigma);
            assert_eq!(damping, MADSEN_INITIAL_REJECT_FACTOR);
            assert_eq!(esc.rejects(), 1);
        }
    }

    /// The streak discipline alone (caller-owned flatness predicate, the
    /// custom_family consumption shape): grows on flat, resets on
    /// recovery, fires at the window and keeps firing while flat.
    #[test]
    fn flat_streak_pins_the_window_discipline() {
        let mut streak = FlatStreak::new(3);
        assert_eq!(streak.note(true), LoopVerdict::Continue); // 1
        assert_eq!(streak.note(true), LoopVerdict::Continue); // 2
        assert_eq!(streak.note(false), LoopVerdict::Continue); // reset
        assert_eq!(streak.streak(), 0);
        assert_eq!(streak.note(true), LoopVerdict::Continue); // 1
        assert_eq!(streak.note(true), LoopVerdict::Continue); // 2
        assert_eq!(streak.note(true), LoopVerdict::Plateaued); // 3 fires
        assert_eq!(streak.note(true), LoopVerdict::Plateaued); // persists
        assert_eq!(streak.streak(), 4);
    }

    /// The shared predicates pin the exact reweight.rs semantics they
    /// replaced (finite + strictly-below cap to retry; count OR window
    /// exit to exhaust).
    #[test]
    fn policy_predicates_pin_the_reweight_semantics() {
        assert!(madsen_can_retry(1e11));
        assert!(!madsen_can_retry(MADSEN_DAMPING_CAP));
        assert!(!madsen_can_retry(f64::INFINITY));
        assert!(madsen_retry_exhausted(1.0, 5, 5));
        assert!(madsen_retry_exhausted(f64::NAN, 0, 5));
        assert!(madsen_retry_exhausted(2.0 * MADSEN_DAMPING_CAP, 0, 5));
        assert!(!madsen_retry_exhausted(1.0, 4, 5));
    }
}
