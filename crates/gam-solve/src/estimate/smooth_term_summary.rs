//! One walk of the fit's penalty layout, shared by every summary surface (#2470).
//!
//! Presenting a fitted model's smooth terms means walking two structures at once: the design's
//! term list, and the fit's FLAT penalty layout (`lambdas` / `penalty_block_trace` /
//! `edf_by_block`).
//!
//! * The flat layout opens with one `LinearTermRidge` block per double-penalized linear term
//!   (#1372).
//! * An unpenalized or empty random-effect block owns NO entry, so the cursor advances by the
//!   blocks a term actually owns (#1368).
//! * `SmoothTerm::coeff_range` is block-local while the covariance it indexes is global
//!   (#1360).
//! * A term's EDF is the influence trace over its coefficients, not a sum over blocks (#1219,
//!   #1277).
//!
//! The surfaces differ only in the term structure they present: the real training design in
//! process, the frozen-basis replay for a persisted model. Every fitted quantity the
//! significance test reads comes from the fit itself, the inputs of the reference distribution
//! included: `LikelihoodScaleMetadata::wald_scale_is_estimated` for the known-vs-estimated
//! choice, and, for an estimated scale, the fit's persisted working residual
//! (`FitInference::working_residual`), from which the score test forms the full model's
//! unpenalized residual `D′` on `ν = n⁺ − rank(X'WX)` (gam#3832).
//!
//! `continuous_order` and `basis_note` are computed for every caller, but the persisted-model
//! payload has no field for them.

use crate::estimate::summary::{
    SmoothPValueUnavailable, SmoothTermSummary, compute_continuous_smoothness_order,
};
use crate::model_types::result_types::UnifiedFitResult;
use gam_terms::basis::{BasisMetadata, PenaltySource};
use gam_terms::inference::random_effect_test::RandomEffectTestOutcome;
use gam_terms::inference::smooth_score_test::{
    ScoreTestScale, SmoothScoreTestInput, smooth_score_test_at_working_score,
};
use gam_terms::inference::smooth_test::SmoothTestResult;
use gam_terms::smooth::{
    BOUNDED_SHRINKAGE_PENALTY_SOURCE, ShapeSpec, SmoothTerm, TermCollectionDesign,
};
use ndarray::Array2;

/// Where the presented design's predictor block sits in the fit's flat
/// coefficient and penalty layouts.
///
/// A single-predictor fit is the whole layout, [`SummaryBlockOffset::default`].
/// A multi-predictor fit (the Bernoulli marginal-slope marginal and slope
/// surfaces, #2997) presents each predictor from its own frozen design, and
/// that design's block-local coefficient columns and penalty blocks start after
/// the coefficients and λ of every block the fit orders before it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SummaryBlockOffset {
    /// Coefficients of the fit's blocks before this one.
    pub coefficients: usize,
    /// Penalty blocks (λ) of the fit's blocks before this one.
    pub penalties: usize,
}

/// Build the smooth/random-effect rows of a model summary.
///
/// `design` describes the term structure being presented — the real
/// training design on the in-process path, the frozen-basis replay on the
/// persisted one. `fit` owns every fitted quantity: the smooth test is the
/// variance-component score test of
/// [`gam_terms::inference::smooth_score_test`], read off the fit's exact
/// penalized Hessian and weighted Gram, and a term the test cannot be computed
/// for carries the typed [`SmoothPValueUnavailable`] reason instead. `offset`
/// places `design` inside the fit's layouts: every index into `fit` (β,
/// penalized Hessian, weighted Gram, covariance, influence matrix, λ, traces)
/// is global, every index into `design` is block-local.
///
/// Random-effect rows do not use the Wald test: their null `σ²_b = 0` is on the
/// boundary, where a coefficient Wald `χ²` has no valid reference. They carry
/// the variance-component score test the fit recorded in
/// `FitArtifacts::random_effect_tests` (exact spectral reference; see
/// `gam_terms::inference::random_effect_test`), or its typed absence.
pub fn smooth_term_summary_rows(
    design: &TermCollectionDesign,
    fit: &UnifiedFitResult,
    offset: SummaryBlockOffset,
) -> Vec<SmoothTermSummary> {
    // The score test's inputs are fit-level and shared by every smooth: `H =
    // X'WX + S(λ)` and `X'WX` from the one inference block, stored in the
    // coefficient gauge's active frame and pushed forward to the saved frame
    // of `beta` and the terms' coefficient ranges, so they belong to the same
    // fit and the same layout (gam#3346). A Gram rebuilt without the fitted
    // weights is not a substitute.
    let score_fit = ScoreTestFit::of(fit);

    let shift = |range: &std::ops::Range<usize>| {
        (offset.coefficients + range.start)..(offset.coefficients + range.end)
    };

    let random_effects: Vec<_> = design.exchangeable_ranges.iter().map(shift).collect();

    let mut rows = Vec::<SmoothTermSummary>::new();

    // The fit's GLOBAL penalty layout opens with one block PER linear term carrying
    // `double_penalty=true` (`LinearTermRidge`) or a shrinkage prior (`BoundedShrinkage`);
    // random-effect and smooth penalty blocks follow them. The cursor starts past them by
    // COUNTING them in the recorded global ordering (#1372).
    let mut penalty_cursor = offset.penalties
        + design
            .penaltyinfo
            .iter()
            .filter(|info| {
                matches!(
                    &info.penalty.source,
                    PenaltySource::Other(s)
                        if s == "LinearTermRidge" || s == BOUNDED_SHRINKAGE_PENALTY_SOURCE
                )
            })
            .count();

    for (name, local_range) in design.random_effect_ranges.iter() {
        let range = &shift(local_range);
        // Every random-effect block owns exactly one ridge in the flat
        // `lambdas`/`penalty_block_trace`/`edf_by_block` layout, placed after
        // the linear ridges and before the smooths in the design's order.
        let k_pen = 1;
        // Per-term EDF as the influence-matrix trace over the term's coefficient block (#1219,
        // #1277).
        let edf = fit.per_term_edf(range.clone(), penalty_cursor, k_pen);
        let edf_rank_bound = edf_rank_bound_label(fit, penalty_cursor, k_pen);
        let lambdas = term_lambdas(fit, penalty_cursor, k_pen);
        penalty_cursor += k_pen;
        // The variance component's null is on the boundary, so the row reports
        // the score test the fit recorded for this exact term — matched by name
        // AND coefficient range, so a replayed design whose layout drifted from
        // the training one finds no record rather than a neighbour's.
        let recorded = fit
            .artifacts
            .random_effect_tests
            .iter()
            .find(|record| record.term == *name && record.coefficient_range == *range)
            .map(|record| &record.outcome);
        let (ref_df, chi_sq, pvalue, pvalue_unavailable) = match recorded {
            Some(RandomEffectTestOutcome::Tested(test)) => {
                (test.reference_df, Some(test.statistic), Some(test.p_value), None)
            }
            Some(RandomEffectTestOutcome::Unavailable { reason }) => (
                edf.max(0.0),
                None,
                None,
                Some(SmoothPValueUnavailable::RandomEffect(*reason)),
            ),
            None => (
                edf.max(0.0),
                None,
                None,
                Some(SmoothPValueUnavailable::RandomEffectTestNotRecorded),
            ),
        };
        rows.push(SmoothTermSummary {
            name: name.clone(),
            edf,
            ref_df,
            chi_sq,
            pvalue,
            continuous_order: None,
            basis_note: None,
            edf_rank_bound,
            lambdas,
            pvalue_unavailable,
        });
    }

    // `SmoothTerm::coeff_range` is block-local (0-based within the smooth block); the global
    // coefficient layout is [intercept | linear | random | smooth], so every term's block is
    // shifted by `smooth_start` before it indexes the global `fit.beta`, covariance or
    // influence matrix (#1360).
    let smooth_start = offset.coefficients
        + design
            .design
            .ncols()
            .saturating_sub(design.smooth.total_smooth_cols());

    for term in &design.smooth.terms {
        let k = term.active_penalties.len();
        let term_penalty_start = penalty_cursor;
        // Per-term EDF as the influence-matrix trace over the term's coefficient block. The
        // penalty blocks of a tensor product (and of anisotropic and adaptive smooths) span the
        // SAME coefficient range, so a sum of per-block EDFs would double-count (#1219, #1277).
        let global_range =
            (smooth_start + term.coeff_range.start)..(smooth_start + term.coeff_range.end);
        let edf = fit.per_term_edf(global_range.clone(), penalty_cursor, k);
        let edf_rank_bound = edf_rank_bound_label(fit, penalty_cursor, k);
        let lambdas = term_lambdas(fit, penalty_cursor, k);
        penalty_cursor += k;
        let smooth_test = match (smooth_pvalue_unavailable(&term.shape), &score_fit) {
            (Some(reason), _) => Err(reason),
            (None, Err(reason)) => Err(*reason),
            (None, Ok(score_fit)) => score_fit.test_term(term, global_range.clone(), &random_effects),
        };
        let (smooth_test, pvalue_unavailable) = match smooth_test {
            Ok(test) => (Some(test), None),
            Err(reason) => (None, Some(reason)),
        };
        rows.push(SmoothTermSummary {
            name: term.name.clone(),
            edf,
            ref_df: smooth_test
                .as_ref()
                .map(|test| test.ref_df)
                .unwrap_or(edf.max(0.0)),
            chi_sq: smooth_test.as_ref().map(|test| test.statistic),
            pvalue: smooth_test.as_ref().map(|test| test.p_value),
            continuous_order: continuous_order_for_term(
                design,
                fit,
                term_penalty_start,
                term_penalty_start - offset.penalties,
                k,
            ),
            basis_note: match &term.metadata {
                BasisMetadata::BSpline1D {
                    auto_shrink_note, ..
                } => auto_shrink_note.clone(),
                _ => None,
            },
            edf_rank_bound,
            lambdas,
            pvalue_unavailable,
        });
    }

    rows
}

/// The fit-level inputs of the smooth score test, shared by every term.
struct ScoreTestFit<'a> {
    /// The mode, measured from the penalty's centre `a`.
    mode: std::borrow::Cow<'a, ndarray::Array1<f64>>,
    /// `b = XᵀWz` at that mode.
    working_score: ndarray::Array1<f64>,
    penalized_hessian: std::borrow::Cow<'a, Array2<f64>>,
    weighted_gram: std::borrow::Cow<'a, Array2<f64>>,
    scale: ScoreTestScale,
}

impl<'a> ScoreTestFit<'a> {
    fn of(fit: &'a UnifiedFitResult) -> Result<Self, SmoothPValueUnavailable> {
        // Both curvatures are read in the saved frame, the frame of `beta` and
        // of every term's coefficient range; a fit whose gauge leaves them no
        // unique saved-frame form has no score test (gam#3346).
        if fit.inference.is_none() {
            return Err(SmoothPValueUnavailable::FitCurvatureUnavailable);
        }
        let saved = |form: Result<Option<std::borrow::Cow<'a, Array2<f64>>>, String>| {
            form.ok()
                .flatten()
                .ok_or(SmoothPValueUnavailable::FitCurvatureUnavailable)
        };
        let penalized_hessian = saved(fit.saved_frame_penalized_hessian())?;
        let weighted_gram = saved(fit.saved_frame_weighted_gram())?;
        // Every penalty is centred at the origin (gam#3443), which under an
        // affine gauge is the shift (gam#3346).
        let [mode, solution] = fit
            .mode_and_working_solution()
            .map_err(|_| SmoothPValueUnavailable::FitCurvatureUnavailable)?;
        let working_score = penalized_hessian.dot(&*solution);
        // A known scale is the fit's; an estimated one is re-estimated from the
        // full model's unpenalized residual, which the fit's working residual
        // carries (gam#3832). Both are fit-owned, so no presentation surface
        // chooses them.
        let scale = if fit.likelihood_scale.wald_scale_is_estimated() {
            ScoreTestScale::Estimated {
                residual: fit.inference.as_ref().and_then(|inference| inference.working_residual),
            }
        } else {
            ScoreTestScale::Known {
                covariance_scale: fit
                    .coefficient_covariance_scale()
                    .map_err(|_| SmoothPValueUnavailable::DispersionUnavailable)?,
            }
        };
        Ok(Self { mode, working_score, penalized_hessian, weighted_gram, scale })
    }

    /// The score test of one smooth term against its active structural
    /// penalties, one variance component per penalty.
    ///
    /// The penalties are passed at the scale their bases were built at; the
    /// test puts each on its own null scale, so it is invariant to rescaling
    /// any one of them. A penalty that is neither a dense `m × m` block nor an
    /// operator of that dimension cannot be read, and the term is refused
    /// rather than tested against part of its penalty.
    fn test_term(
        &self,
        term: &SmoothTerm,
        coeff_range: std::ops::Range<usize>,
        random_effects: &[std::ops::Range<usize>],
    ) -> Result<SmoothTestResult, SmoothPValueUnavailable> {
        let m = coeff_range.len();
        if term.active_penalties.is_empty() {
            return Err(SmoothPValueUnavailable::UnpenalizedDirection);
        }
        let mut structural_penalties = Vec::with_capacity(term.active_penalties.len());
        for penalty in &term.active_penalties {
            let matrix = if penalty.matrix.dim() == (m, m) {
                penalty.matrix.clone()
            } else {
                match &penalty.op {
                    Some(op) if op.dim() == m => op.as_dense(),
                    _ => return Err(SmoothPValueUnavailable::FitCurvatureUnavailable),
                }
            };
            if !matrix.iter().any(|v| *v != 0.0) || matrix.iter().any(|v| !v.is_finite()) {
                return Err(SmoothPValueUnavailable::FitCurvatureUnavailable);
            }
            structural_penalties.push(matrix);
        }
        smooth_score_test_at_working_score(
            SmoothScoreTestInput {
                beta: self.mode.view(),
                penalized_hessian: &self.penalized_hessian,
                weighted_gram: &self.weighted_gram,
                coeff_range,
                structural_penalties: &structural_penalties,
                random_effects,
                scale: self.scale,
            },
            self.working_score.view(),
        )
        .map_err(SmoothPValueUnavailable::from)
    }
}

/// The reason a smooth of this shape has no valid significance reference, if
/// any. One predicate for every p-value surface (the Wald summary table and the
/// likelihood-ratio `smooth_significance`), so they cannot disagree about which
/// terms are testable.
pub fn smooth_pvalue_unavailable(shape: &ShapeSpec) -> Option<SmoothPValueUnavailable> {
    // Any held shape (an atom, a conjunction, or a per-margin tensor request)
    // restricts the coefficients to a cone, so the unconstrained reference
    // distribution does not apply.
    if shape.is_none() {
        None
    } else {
        Some(SmoothPValueUnavailable::ShapeConstrained)
    }
}

/// The smoothing parameters of the `count` penalty blocks a term owns from
/// `start` in the fit's flat layout — the same window its EDF is read over.
fn term_lambdas(fit: &UnifiedFitResult, start: usize, count: usize) -> Vec<f64> {
    fit.lambdas
        .as_slice()
        .and_then(|all| all.get(start..start + count))
        .map(<[f64]>::to_vec)
        .unwrap_or_default()
}

/// The label a term's EDF carries when a penalty block among its `count` blocks from
/// `start` is not rank-bound certified (#2901): "rank bound not assessed" when the
/// governor refused a certificate, else "rank bound not certified". Such a block's
/// trace is published raw, so the term's EDF is not clamped to its dimension.
fn edf_rank_bound_label(fit: &UnifiedFitResult, start: usize, count: usize) -> Option<String> {
    let bounds = fit.edf_rank_bound().get(start..start + count)?;
    if bounds
        .iter()
        .any(|bound| matches!(bound, crate::estimate::EdfRankBound::NotAssessed { .. }))
    {
        Some("rank bound not assessed".to_string())
    } else if bounds.iter().any(|bound| !bound.is_certified()) {
        Some("rank bound not certified".to_string())
    } else {
        None
    }
}

/// Invert the three-λ Matérn identity for a continuous-order smooth, in
/// PHYSICAL λ.
///
/// Unscaling identity: `S̃_k = S_k / c_k`, so `λ̃_k·S̃_k = (λ̃_k/c_k)·S_k` and
/// the physical λ the diagnostic needs is `λ_k = λ̃_k / c_k`. Returns `None`
/// unless the term owns exactly the three penalty blocks the identity is
/// written over and every one of them reports a usable normalization scale.
/// `term_penalty_start` indexes the fit's λ, `local_penalty_start` the same
/// blocks in `design`'s own penalty list.
fn continuous_order_for_term(
    design: &TermCollectionDesign,
    fit: &UnifiedFitResult,
    term_penalty_start: usize,
    local_penalty_start: usize,
    k: usize,
) -> Option<crate::estimate::summary::ContinuousSmoothnessOrder> {
    if k != 3
        || term_penalty_start + 2 >= fit.lambdas.len()
        || local_penalty_start + 2 >= design.penaltyinfo.len()
    {
        return None;
    }
    let normalized_scale = |idx: usize| {
        let c = design.penaltyinfo[local_penalty_start + idx].penalty.normalization_scale;
        (c.is_finite() && c > 0.0).then_some(c)
    };
    let lambda_tilde = [
        fit.lambdas[term_penalty_start],
        fit.lambdas[term_penalty_start + 1],
        fit.lambdas[term_penalty_start + 2],
    ];
    let scales = [normalized_scale(0)?, normalized_scale(1)?, normalized_scale(2)?];
    Some(compute_continuous_smoothness_order(lambda_tilde, scales))
}
