//! The options of a custom-family fit, its warm start, which outer derivatives a family offers,
//! and the argument checks that the family hooks share.

use crate::custom_family::psi_design::CustomFamilyHyperLayout;
use crate::{ParameterBlockSpec, ParameterBlockState};
use ndarray::Array1;
use std::ops::Range;
use std::sync::Arc;

pub use crate::ExactOuterDerivativeOrder;

// There is no damping option: the solver derives any transient shift from the current
// curvature and must converge the undamped score equation.
pub use crate::validate_blockspec_consistency;

/// Check that the specs given to a family hook are consistent. An empty set passes, as a probe
/// that does nothing; only the fit's entry points ask for at least one block
/// (`validate_blockspecs`).
pub(crate) fn assert_valid_blockspecs(specs: &[ParameterBlockSpec], context: &str) {
    assert!(
        validate_blockspec_consistency(specs).is_ok(),
        "{context}: inconsistent parameter block specs"
    );
}

pub(crate) fn assert_valid_options(options: &BlockwiseFitOptions, context: &str) {
    assert!(
        options.inner_tol.is_finite() && options.inner_tol >= 0.0,
        "{context}: inner_tol must be finite and non-negative"
    );
    assert!(
        options.outer_tol.is_finite() && options.outer_tol >= 0.0,
        "{context}: outer_tol must be finite and non-negative"
    );
    if let Some(threshold) = options.early_exit_threshold {
        assert!(
            threshold.is_finite(),
            "{context}: early_exit_threshold must be finite"
        );
    }
}

pub(crate) fn assert_states_match_specs(
    states: &[ParameterBlockState],
    specs: &[ParameterBlockSpec],
    context: &str,
) {
    assert_eq!(
        states.len(),
        specs.len(),
        "{context}: state/spec block count mismatch"
    );
    for (block, (state, spec)) in states.iter().zip(specs).enumerate() {
        assert_eq!(
            state.beta.len(),
            spec.design.ncols(),
            "{context}: beta length mismatch in block {block}"
        );
        // `state.eta` comes from `solver_design()`, which is `stacked_design` where that is set
        // (3·n_obs rows for time-varying survival blocks) and `design` (n_obs rows) otherwise.
        assert_eq!(
            state.eta.len(),
            spec.solver_design().nrows(),
            "{context}: eta length mismatch in block {block}"
        );
    }
}

/// Check the block states given to a hook without their specs (`exact_newton_outer_curvature`,
/// ...). A NaN beta or eta is no point to take a curvature at. A family that returns `None`, the
/// trait's default, would pass the NaN on to the caller's fallback, where nobody can tell which
/// block a non-finite outer derivative came from.
pub(crate) fn assert_blockstates_are_a_point(states: &[ParameterBlockState], context: &str) {
    for (block, state) in states.iter().enumerate() {
        assert!(
            state.beta.iter().all(|v| !v.is_nan()),
            "{context}: NaN beta in block {block}"
        );
        assert!(
            state.eta.iter().all(|v| !v.is_nan()),
            "{context}: NaN eta in block {block}"
        );
    }
}

/// Check that `block_index` selects a block of `states` and that `spec` is that block's. The two
/// name the block independently, so a caller that advances only one would project the
/// coefficients of block `i` onto the geometry of block `j`.
pub(crate) fn assert_block_index_matches_spec(
    states: &[ParameterBlockState],
    block_index: usize,
    spec: &ParameterBlockSpec,
    context: &str,
) {
    assert!(
        block_index < states.len(),
        "{context}: block index {block_index} out of range for {} blocks",
        states.len()
    );
    assert_eq!(
        states[block_index].beta.len(),
        spec.design.ncols(),
        "{context}: spec does not describe block {block_index}"
    );
}

/// Check a direction in the coefficient space of its block
/// (`exact_newton_hessian_directional_derivative`, `max_feasible_step_size`, ...).
pub(crate) fn assert_block_local_beta_direction(
    states: &[ParameterBlockState],
    block_index: usize,
    direction: &Array1<f64>,
    context: &str,
) {
    assert!(
        block_index < states.len(),
        "{context}: block index {block_index} out of range for {} blocks",
        states.len()
    );
    assert_eq!(
        direction.len(),
        states[block_index].beta.len(),
        "{context}: direction is not in block {block_index}'s coefficient space"
    );
    assert!(
        direction.iter().all(|v| !v.is_nan()),
        "{context}: NaN entry in block {block_index} coefficient direction"
    );
}

/// Check a direction in the predictor space of its block
/// (`diagonalworking_weights_directional_derivative`). `dw` has one entry per row, so a vector of
/// coefficients would give a weight derivative of the wrong length.
pub(crate) fn assert_block_local_eta_direction(
    states: &[ParameterBlockState],
    block_index: usize,
    d_eta: &Array1<f64>,
    context: &str,
) {
    assert!(
        block_index < states.len(),
        "{context}: block index {block_index} out of range for {} blocks",
        states.len()
    );
    assert_eq!(
        d_eta.len(),
        states[block_index].eta.len(),
        "{context}: direction is not in block {block_index}'s predictor space"
    );
    assert!(
        d_eta.iter().all(|v| !v.is_nan()),
        "{context}: NaN entry in block {block_index} predictor direction"
    );
}

/// Check that an outer coordinate, named by its index in the hyper-layout, is an axis of it.
pub(crate) fn assert_psi_index_in_layout(
    hyper_layout: &CustomFamilyHyperLayout,
    psi_index: usize,
    context: &str,
) {
    assert!(
        hyper_layout.axis(psi_index).is_some(),
        "{context}: psi index {psi_index} is not an axis of a layout with {} coordinates",
        hyper_layout.len()
    );
}

pub(crate) fn assert_hyper_layout_matches_specs(
    hyper_layout: &CustomFamilyHyperLayout,
    specs: &[ParameterBlockSpec],
    context: &str,
) {
    assert_eq!(
        hyper_layout.block_count(),
        specs.len(),
        "{context}: hyper-layout/spec block count mismatch"
    );
}

/// The outer derivatives a family offers, as the outer planner asks for them.
///
/// Only the family's capability decides whether an exact Hessian is declared. A large problem
/// keeps it and takes an operator in place of a dense matrix; it does not fall back to BFGS here.
#[derive(Clone, Copy, Debug)]
pub struct OuterDerivativePolicy {
    /// The exact derivatives that the family can produce.
    pub capability: ExactOuterDerivativeOrder,
}

impl OuterDerivativePolicy {
    /// The highest order the family can give for `requested`: a Hessian only if it declares one.
    /// The value and the gradient are always there.
    pub fn order_for_evaluation(&self, requested: crate::OuterEvalOrder) -> crate::OuterEvalOrder {
        use crate::OuterEvalOrder;
        match requested {
            OuterEvalOrder::Value => OuterEvalOrder::Value,
            OuterEvalOrder::ValueAndGradient => OuterEvalOrder::ValueAndGradient,
            OuterEvalOrder::ValueGradientHessian => {
                if self.declared_hessian().is_analytic() {
                    OuterEvalOrder::ValueGradientHessian
                } else {
                    OuterEvalOrder::ValueAndGradient
                }
            }
        }
    }

    /// Whether the family has an exact outer Hessian.
    pub fn declared_hessian(&self) -> crate::Derivative {
        if self.capability.has_hessian() {
            crate::Derivative::Analytic
        } else {
            crate::Derivative::Unavailable
        }
    }
}

/// The column range of each spec in the concatenated β, in order and without gaps. A spec without
/// columns gets an empty range.
pub fn block_offsets_from_specs(specs: &[ParameterBlockSpec]) -> Arc<[Range<usize>]> {
    let mut ranges: Vec<Range<usize>> = Vec::with_capacity(specs.len());
    let mut cursor = 0usize;
    for spec in specs {
        let p = spec.design.ncols();
        ranges.push(cursor..cursor + p);
        cursor += p;
    }
    Arc::from(ranges.into_boxed_slice())
}

/// The certified outer point of an earlier fit as the start of a new one (`warm_start_from`,
/// #3002). Every outer search takes it through `OuterProblem::with_warm_start`.
///
/// A certificate belongs to a point and a criterion, so a warm start never changes which point a
/// search reports for its own criterion V:
/// - With [`same_inputs`](Self::same_inputs), every search of the fit is offered `theta` as a
///   prior certificate. A search accepts it, without an outer iteration, only where it is
///   certified for its own V: V(theta) agrees with [`value`](Self::value) within the rounding
///   envelope and the projected gradient is inside the band. A search with another V (a pilot,
///   an unarmed evidence fit, an earlier alternation round) declines and runs as from cold.
///   The fit replays the parent's searches, and the one that accepts is the one the parent
///   published.
/// - On other inputs `theta` is one more seed of a search that returns the best of its seeds
///   (the independent multistart), whose V is then at most its cold one. A search that stops at
///   its first certified seed does not use it, because a new first seed would change which point
///   it certifies; it records [`WarmStartOutcome::NotUsed`].
#[derive(Clone, Debug)]
pub struct WarmStart {
    /// The certified outer coordinates in the order of the fit's outer problem: ρ, then the log
    /// length scales, then the auxiliary ones.
    pub theta: Array1<f64>,
    /// The coefficients at `theta`, block after block.
    pub beta: Array1<f64>,
    /// The parent's outer criterion at `theta`.
    pub value: f64,
    /// Whether this fit has the parent's data, weights, offsets and model request, by their
    /// fingerprint.
    pub same_inputs: bool,
    /// The most that any outer search did with the point; see [`WarmStart::record`]. `None`
    /// after the fit means that no search received it.
    pub outcome: Arc<std::sync::Mutex<Option<WarmStartOutcome>>>,
}

/// What an outer search did with a [`WarmStart`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WarmStartOutcome {
    /// Accepted as it is, as a prior certificate for the search's criterion.
    Resumed,
    /// One more seed of a multistart that returns the best of its seeds.
    JoinedMultistart,
    /// Not used, for this reason.
    NotUsed(&'static str),
}

impl WarmStart {
    /// Record what one outer search did. A fit can run several (a pilot, an evidence fit,
    /// alternation rounds), so the most that any did is kept: a search that declined does not
    /// hide one that resumed.
    pub fn record(&self, outcome: WarmStartOutcome) {
        let rank = |outcome: &WarmStartOutcome| match outcome {
            WarmStartOutcome::NotUsed(_) => 0,
            WarmStartOutcome::JoinedMultistart => 1,
            WarmStartOutcome::Resumed => 2,
        };
        if let Ok(mut slot) = self.outcome.lock()
            && slot
                .as_ref()
                .is_none_or(|held| rank(&outcome) >= rank(held))
        {
            *slot = Some(outcome);
        }
    }

    /// What the outer searches did with the point, if any received it.
    pub fn recorded(&self) -> Option<WarmStartOutcome> {
        self.outcome.lock().ok().and_then(|slot| slot.clone())
    }
}

/// The options of a custom-family fit.
#[derive(Clone)]
pub struct BlockwiseFitOptions {
    /// Most coefficient cycles before the inner solve is refused as not converged.
    pub inner_max_cycles: usize,
    /// Tolerance of the coefficients' stationarity test. Finite.
    pub inner_tol: f64,
    /// Most REML/LAML outer iterations before the fit is refused as not converged.
    pub outer_max_iter: usize,
    /// Absolute tolerance of the outer stationarity test. Finite.
    pub outer_tol: f64,
    /// A lower bound of the family for the coordinates ρ = log λ.
    ///
    /// `None` leaves the domain to the engine: for each coordinate the interval on which the
    /// penalty can be resolved against the curvature of the term's own design (#2812). A family
    /// whose calibration fails as the penalty vanishes raises the lower edge here, as the
    /// multinomial does. Nothing here bounds ρ from above.
    pub rho_lower_bound: Option<f64>,
    /// If false, the outer optimizer asks the family for exact gradients but for no Hessian.
    pub use_outer_hessian: bool,
    /// If false, no joint covariance is assembled after the fit.
    pub compute_covariance: bool,
    /// Objective ceiling of a line-search trial that needs only the log-likelihood. A family
    /// whose rows contribute at most zero may stop once the partial negative log-likelihood is
    /// above it, because the remaining rows cannot bring the trial back under it. `None` sums
    /// every row; only the backtracking test sets it.
    pub early_exit_threshold: Option<f64>,
    /// Stable public API for installing outer-score subsampling.
    ///
    /// Optional stratified row subsample used by outer-only score/gradient
    /// passes. When `Some(s)`, outer score/gradient hot loops should iterate
    /// only over `s.rows` and multiply each contribution by that row's
    /// Horvitz-Thompson inverse-inclusion weight. Inner-PIRLS and final
    /// covariance passes always run on the full data, so this field is
    /// consulted only by outer-only call sites. Default `None` preserves the
    /// full-data behavior. Wrapping in `Arc` keeps `Clone` cheap across the
    /// many places `BlockwiseFitOptions` is duplicated per-eval.
    pub outer_score_subsample: Option<Arc<crate::outer_subsample::OuterScoreSubsample>>,
    /// Gate for marginal-slope families to auto-derive a stratified
    /// outer-score subsample whenever the shared size rule picks `K < n` (see
    /// `gam_models::marginal_slope_shared::auto_outer_score_subsample`).
    ///
    /// **Default `true`.** Auto-subsampling makes the early rho-gradient
    /// evaluations unbiased stochastic estimators with relative noise about
    /// `1/√K` (1 % at `K = 10_000`, 2 % at `K = 2_000`), then the family switches
    /// back to full-data gradients for the remaining outer iterations. That
    /// keeps large marginal-slope fits fast during the high-motion part of the
    /// trajectory while preserving the default tight `outer_tol` polish on
    /// exact gradients. For small datasets the auto path declines to install a
    /// mask and the fit remains full-data throughout.
    ///
    /// When `outer_score_subsample` is already `Some(...)` the auto
    /// path is bypassed entirely (caller-provided masks always win).
    pub auto_outer_subsample: bool,
    /// The earlier fit's certified outer point to start from; see [`WarmStart`].
    pub warm_start: Option<WarmStart>,
    /// Penalties that span the blocks, with their current `log λ` from the outer ρ. They add
    ///
    /// * to the objective `½ Σ_j exp(ρ_j) βᵀ S_j β`,
    /// * to the gradient `Σ_j exp(ρ_j) S_j β`,
    /// * to the Hessian `Σ_j exp(ρ_j) S_j`,
    ///
    /// beside the penalties of each `ParameterBlockSpec`.
    pub joint_penalties: Option<Arc<crate::JointPenaltyBundle>>,
}

/// Most coefficient cycles of a custom-family fit unless the options say otherwise.
///
/// Marginal-slope fits on large data have a long monotone tail: the objective and the step keep
/// shrinking while the KKT residual still needs several hundred cycles. The outer derivatives are
/// correct only at a stationary mode, so an iterate that merely descends is no substitute.
/// Well-conditioned fits leave early on their KKT and objective certificates.
pub const DEFAULT_CUSTOM_FAMILY_INNER_MAX_CYCLES: usize = 1200;

/// The outer search of a custom-family fit has no iteration count, as in the shared engine
/// (`gam_solve::rho_optimizer::run::UNBOUNDED_OUTER_ITERATIONS`).
///
/// A count refuses a search for its budget and says nothing about the problem (#2817). Each route
/// ends a stalled search on a certificate instead:
///
/// * the ARC bridge and the host BFGS go on after a filled cost-stall window only for a resolved
///   descent or a smaller residual (`opt::StallMonitor::license_continuation`);
/// * the device BFGS has opt's own cost-stall test.
///
/// These tests read measured progress at the iterate, and each fires after a bounded number of
/// evaluations without any. So a search that stops improving ends, and one that still improves is
/// not cut off. A stationary point ends the search on the certificate's own bounds: the
/// criterion's statistical resolution `1/(2·n_eff)` and the rounding bands measured at the point.
pub const DEFAULT_CUSTOM_FAMILY_OUTER_MAX_ITER: usize = usize::MAX;

impl Default for BlockwiseFitOptions {
    fn default() -> Self {
        Self {
            inner_max_cycles: DEFAULT_CUSTOM_FAMILY_INNER_MAX_CYCLES,
            inner_tol: 1e-6,
            outer_max_iter: DEFAULT_CUSTOM_FAMILY_OUTER_MAX_ITER,
            outer_tol: 1e-5,
            rho_lower_bound: None,
            use_outer_hessian: true,
            compute_covariance: false,
            early_exit_threshold: None,
            outer_score_subsample: None,
            auto_outer_subsample: true,
            warm_start: None,
            joint_penalties: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gam_linalg::matrix::DesignMatrix;
    use ndarray::Array2;

    fn make_spec(nrows: usize, ncols: usize) -> ParameterBlockSpec {
        ParameterBlockSpec {
            design: DesignMatrix::from(Array2::<f64>::zeros((nrows, ncols))),
            ..ParameterBlockSpec::defaults()
        }
    }

    // -----------------------------------------------------------------------
    // block_offsets_from_specs
    // -----------------------------------------------------------------------

    #[test]
    fn block_offsets_zero_width_block() {
        // p = [2, 0, 1] → [0..2, 2..2, 2..3]
        let specs = [make_spec(1, 2), make_spec(1, 0), make_spec(1, 1)];
        let offsets = block_offsets_from_specs(&specs);
        assert_eq!(&offsets[0], &(0..2));
        assert_eq!(&offsets[1], &(2..2));
        assert_eq!(&offsets[2], &(2..3));
    }
}
