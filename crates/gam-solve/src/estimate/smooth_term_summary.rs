//! The smooth and random-effect rows of every model summary (#2470).
//!
//! Presenting them means walking the design's term list and the fit's flat penalty layout
//! (`lambdas`, `penalty_block_trace`, `edf_by_block`) side by side:
//!
//! - The layout opens with one block for each penalized linear term (#1372). One block for each
//!   random effect follows, and then those of the smooths.
//! - `SmoothTerm::coeff_range` starts at the first smooth column, while the covariance starts at
//!   the first coefficient of the fit (#1360).
//! - The degrees of freedom of a term are the trace of the influence matrix over its coefficients
//!   and not the sum over its penalty blocks, which counts shared coefficients twice (#1219, #1277).
//!
//! The fit in memory and a saved model differ only in the design they present. Every fitted
//! quantity comes from the fit, also whether the scale was estimated and the residual it is then
//! tested against (`FitArtifacts::working_model`, #3832).

use crate::estimate::summary::{
    PValueUnavailable, SmoothTermSummary, compute_continuous_smoothness_order,
};
use crate::model_types::result_types::UnifiedFitResult;
use gam_terms::basis::{BasisMetadata, PenaltySource};
use gam_terms::inference::smooth_score_test::{
    EffectPrior, PriorUncertainty, ScoreTestScale, SmoothScoreTestInput, SmoothTestResult,
    smooth_score_test,
};
use gam_terms::smooth::{
    BOUNDED_SHRINKAGE_PENALTY_SOURCE, PenaltyStructureHint, ShapeSpec, SmoothTerm,
    TermCollectionDesign,
};
use ndarray::{Array1, Array2};
use std::borrow::Cow;
use std::ops::Range;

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

impl SummaryBlockOffset {
    /// A block-local coefficient range in the fit's layout.
    fn global(self, range: &Range<usize>) -> Range<usize> {
        self.coefficients + range.start..self.coefficients + range.end
    }
}

/// Build the smooth/random-effect rows of a model summary.
///
/// `design` describes the term structure being presented — the real
/// training design on the in-process path, the frozen-basis replay on the
/// persisted one. `fit` owns every fitted quantity: the test of a row is the
/// variance-component score test of
/// [`gam_terms::inference::smooth_score_test`], read off the fit's exact
/// penalized Hessian and weighted Gram, and a term the test cannot be computed
/// for carries the typed [`PValueUnavailable`] reason instead. `offset`
/// places `design` inside the fit's layouts: every index into `fit` (β,
/// penalized Hessian, weighted Gram, covariance, influence matrix, λ, traces)
/// is global, every index into `design` is block-local.
pub fn smooth_term_summary_rows(
    design: &TermCollectionDesign,
    fit: &UnifiedFitResult,
    offset: SummaryBlockOffset,
) -> Vec<SmoothTermSummary> {
    let score_fit = ScoreTestFit::of(fit, design, offset);

    let mut rows = Vec::<SmoothTermSummary>::new();

    // Past the blocks of the penalized linear terms.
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
        let range = offset.global(local_range);
        let k_pen = 1;
        let edf = fit.per_term_edf(range.clone(), penalty_cursor, k_pen);
        let edf_rank_bound = edf_rank_bound_label(fit, penalty_cursor, k_pen);
        let lambdas = term_lambdas(fit, penalty_cursor, k_pen);
        // The levels of a factor are independent. The cells of an interaction are deviations from
        // its parents, and their penalty says how they depend on each other.
        let penalty = &design.penalties[penalty_cursor - offset.penalties];
        let prior = match penalty.structure_hint {
            Some(PenaltyStructureHint::Ridge(_)) => EffectPrior::Independent,
            _ => EffectPrior::Penalties(std::slice::from_ref(&penalty.local)),
        };
        penalty_cursor += k_pen;
        let test = score_fit
            .as_ref()
            .map_err(|reason| *reason)
            .and_then(|score_fit| score_fit.test(range, prior));
        rows.push(term_row(name.clone(), edf, edf_rank_bound, lambdas, test));
    }

    let smooth_start = offset.coefficients
        + design
            .design
            .ncols()
            .saturating_sub(design.smooth.total_smooth_cols());

    for term in &design.smooth.terms {
        let k = term.active_penalties.len();
        let term_penalty_start = penalty_cursor;
        let global_range =
            (smooth_start + term.coeff_range.start)..(smooth_start + term.coeff_range.end);
        let edf = fit.per_term_edf(global_range.clone(), penalty_cursor, k);
        let edf_rank_bound = edf_rank_bound_label(fit, penalty_cursor, k);
        let lambdas = term_lambdas(fit, penalty_cursor, k);
        penalty_cursor += k;
        let test = match (smooth_pvalue_unavailable(&term.shape), &score_fit) {
            (Some(reason), _) => Err(reason),
            (None, Err(reason)) => Err(*reason),
            (None, Ok(score_fit)) => structural_penalties(term, global_range.len())
                .and_then(|penalties| score_fit.test(global_range, EffectPrior::Penalties(&penalties))),
        };
        rows.push(SmoothTermSummary {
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
            ..term_row(term.name.clone(), edf, edf_rank_bound, lambdas, test)
        });
    }

    rows
}

/// The row of a term with this test, or the reason it has none.
fn term_row(
    name: String,
    edf: f64,
    edf_rank_bound: Option<String>,
    lambdas: Vec<f64>,
    test: Result<SmoothTestResult, PValueUnavailable>,
) -> SmoothTermSummary {
    let (test, pvalue_unavailable) = match test {
        Ok(test) => (Some(test), None),
        Err(reason) => (None, Some(reason)),
    };
    SmoothTermSummary {
        name,
        edf,
        ref_df: test.as_ref().map_or(edf.max(0.0), |test| test.ref_df),
        chi_sq: test.as_ref().map(|test| test.statistic),
        pvalue: test.as_ref().map(|test| test.p_value),
        continuous_order: None,
        basis_note: None,
        edf_rank_bound,
        lambdas,
        pvalue_unavailable,
    }
}

/// The fit-level inputs of the score test, shared by every term: `H = X'WX + S(λ)`
/// and `X'WX` of the one inference block, pushed forward from the coefficient
/// gauge's active frame to the saved frame of `beta` and the terms' coefficient
/// ranges (gam#3346).
pub(super) struct ScoreTestFit<'a> {
    working_moment: Array1<f64>,
    penalized_hessian: Cow<'a, Array2<f64>>,
    weighted_gram: Cow<'a, Array2<f64>>,
    score_gram: Option<&'a Array2<f64>>,
    random_effects: Vec<Range<usize>>,
    prior_uncertainty: Option<&'a PriorUncertainty>,
    scale: ScoreTestScale,
}

impl<'a> ScoreTestFit<'a> {
    pub(super) fn of(
        fit: &'a UnifiedFitResult,
        design: &TermCollectionDesign,
        offset: SummaryBlockOffset,
    ) -> Result<Self, PValueUnavailable> {
        let saved = |form: Result<Option<Cow<'a, Array2<f64>>>, String>| {
            form.ok().flatten().ok_or(PValueUnavailable::FitCurvatureUnavailable)
        };
        if fit.inference.is_none() {
            return Err(PValueUnavailable::FitCurvatureUnavailable);
        }
        let penalized_hessian = saved(fit.saved_frame_penalized_hessian())?;
        let weighted_gram = saved(fit.saved_frame_weighted_gram())?;
        // Under an affine gauge the penalties are centred at the shift, which
        // every `τ = 0` null keeps as a known offset (gam#3346).
        let centred = fit
            .beta_from_gauge_shift()
            .map_err(|_| PValueUnavailable::FitCurvatureUnavailable)?;
        let working_moment = match &fit.artifacts.working_model {
            Some(working) if working.moment.len() == fit.beta.len() => {
                &working.moment - &weighted_gram.dot(&(&fit.beta - &*centred))
            }
            Some(_) => return Err(PValueUnavailable::FitCurvatureUnavailable),
            // A family that records no working model is stationary at `β̂`, where
            // `H·β̂ = XᵀWz`. Under a coefficient constraint it is not, and the
            // centre of the untruncated posterior, `β̂ − H⁻¹∇`, takes its place.
            None => match fit.geometry.as_ref().and_then(|geometry| {
                Some((&geometry.coefficient_gauge.t_full, geometry.constrained_posterior.as_ref()?))
            }) {
                Some((lift, constrained)) => {
                    let centre = constrained
                        .unconstrained_center()
                        .map_err(|_| PValueUnavailable::FitCurvatureUnavailable)?;
                    penalized_hessian.dot(&lift.dot(centre))
                }
                None => penalized_hessian.dot(&*centred),
            },
        };
        let score_gram =
            fit.artifacts.working_model.as_ref().and_then(|working| working.score_gram.as_ref());
        // Both scales are fit-owned, so no presentation surface chooses one.
        let scale = if score_gram.is_none() && fit.likelihood_scale.wald_scale_is_estimated() {
            fit.artifacts
                .working_model
                .as_ref()
                .ok_or(PValueUnavailable::ResidualDfUnavailable)?
                .unpenalized_residual(&weighted_gram)?
        } else {
            ScoreTestScale::Known {
                covariance_scale: fit
                    .coefficient_covariance_scale()
                    .map_err(|_| PValueUnavailable::DispersionUnavailable)?,
            }
        };
        let random_effects =
            design.exchangeable_ranges.iter().map(|range| offset.global(range)).collect();
        Ok(Self {
            working_moment,
            penalized_hessian,
            weighted_gram,
            score_gram,
            random_effects,
            prior_uncertainty: fit
                .artifacts
                .working_model
                .as_ref()
                .and_then(|working| working.prior_uncertainty.as_ref()),
            scale,
        })
    }

    /// The score test of the coefficients `coeff_range` under `prior`.
    pub(super) fn test(
        &self,
        coeff_range: Range<usize>,
        prior: EffectPrior<'_>,
    ) -> Result<SmoothTestResult, PValueUnavailable> {
        Ok(smooth_score_test(SmoothScoreTestInput {
            working_moment: self.working_moment.view(),
            penalized_hessian: &self.penalized_hessian,
            weighted_gram: &self.weighted_gram,
            score_gram: self.score_gram.unwrap_or(&self.weighted_gram),
            coeff_range,
            prior,
            random_effects: &self.random_effects,
            prior_uncertainty: self.prior_uncertainty,
            scale: self.scale,
        })?)
    }
}

/// A smooth's active structural penalties, at the scale their bases were built
/// at; the test puts each on its own null scale. A term with a penalty of another
/// size is refused rather than tested against part of its penalty.
fn structural_penalties(term: &SmoothTerm, m: usize) -> Result<Vec<Array2<f64>>, PValueUnavailable> {
    if m == 0 {
        // Other terms carry everything this one could.
        return Err(PValueUnavailable::NotIdentified);
    }
    term.active_penalties
        .iter()
        .map(|penalty| {
            let matrix = &penalty.matrix;
            if matrix.dim() != (m, m)
                || matrix.iter().all(|v| *v == 0.0)
                || matrix.iter().any(|v| !v.is_finite())
            {
                return Err(PValueUnavailable::FitCurvatureUnavailable);
            }
            Ok(matrix.clone())
        })
        .collect()
}

/// The reason a smooth of this shape has no valid significance reference, if
/// any.
pub fn smooth_pvalue_unavailable(shape: &ShapeSpec) -> Option<PValueUnavailable> {
    // Any held shape (an atom, a conjunction, or a per-margin tensor request)
    // restricts the coefficients to a cone, so the unconstrained reference
    // distribution does not apply.
    if shape.is_none() {
        None
    } else {
        Some(PValueUnavailable::ShapeConstrained)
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
