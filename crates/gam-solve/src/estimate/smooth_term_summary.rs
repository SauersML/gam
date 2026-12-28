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

use super::strengths_beside_average::{ModelAtMode, Noise, StrengthsBesideAverage};
use crate::constrained_posterior::ConstrainedPosteriorGeometry;
use crate::estimate::summary::{
    PValueUnavailable, SmoothTermSummary, compute_continuous_smoothness_order,
};
use crate::model_types::result_types::UnifiedFitResult;
use gam_linalg::faer_ndarray::{
    FaerArrayView, col_piv_qr_solve_lstsq, rrqr_nullspace_basis, rrqr_with_permutation,
};
use gam_terms::basis::{ActivePenalty, PenaltySource};
use gam_terms::inference::smooth_score_test::{
    EffectPrior, KeptPrior, NeighbourSmooth, PriorStrength, PriorUncertainty, ScoreTestScale,
    SmoothScoreTestInput, SmoothTestResult, WorkingModel, smooth_score_test,
};
use gam_terms::smooth::{
    BOUNDED_SHRINKAGE_PENALTY_SOURCE, CurveAverage, PenaltyStructureHint, ShapeSpec, SmoothTerm,
    TermCollectionDesign, starting_bends,
};
use ndarray::{Array1, Array2, Axis, concatenate, s};
use std::borrow::Cow;
use std::cell::RefCell;
use std::ops::Range;
use std::rc::Rc;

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

    /// The random effects of this block, in the fit's layout.
    pub(super) fn random_effects(self, design: &TermCollectionDesign) -> Vec<Range<usize>> {
        design.exchangeable_ranges.iter().map(|range| self.global(range)).collect()
    }

    /// The averages of the random curves of this block, in a fit with `size` coefficients.
    fn averages(self, design: &TermCollectionDesign, size: usize) -> Vec<FreeAverage> {
        let place = |average: &CurveAverage| {
            let CurveAverage { columns, levels, described_by } = average.shifted(self.coefficients);
            let width = columns.len() / levels.max(1);
            let mut directions = Array2::zeros((size, width));
            for (at, row) in columns.enumerate() {
                directions[[row, at % width]] = 1.0;
            }
            FreeAverage { directions, described_by }
        };
        design.curve_averages.iter().map(place).collect()
    }

    /// The first smooth column of this block, in the fit's layout.
    fn first_smooth(self, design: &TermCollectionDesign) -> usize {
        let columns = design.design.ncols();
        self.coefficients + columns.saturating_sub(design.smooth.total_smooth_cols())
    }

    /// The first penalty of the random effects of this block, past those of its linear terms.
    fn first_random_effect_penalty(self, design: &TermCollectionDesign) -> usize {
        let linear = design.penaltyinfo.iter().filter(|info| {
            matches!(
                &info.penalty.source,
                PenaltySource::Other(s)
                    if s == "LinearTermRidge" || s == BOUNDED_SHRINKAGE_PENALTY_SOURCE
            )
        });
        self.penalties + linear.count()
    }

    /// The smooths of this block that keep a prior beside a tested term, in `fit`, which has
    /// `rows` rows: those with more functions than [`starting_bends`] says. A curve held to a shape
    /// is projected out whole.
    fn neighbours(
        self,
        design: &TermCollectionDesign,
        fit: &UnifiedFitResult,
        rows: usize,
    ) -> Vec<NeighbourSmooth> {
        let first = self.first_smooth(design);
        let mut penalty =
            self.first_random_effect_penalty(design) + design.random_effect_ranges.len();
        let neighbour = |term: &SmoothTerm| {
            let penalties = &term.active_penalties;
            let strengths = term_lambdas(fit, penalty, penalties.len());
            penalty += penalties.len();
            let projected = starting_bends(&term.basis, rows)?;
            let columns = first + term.coeff_range.start..first + term.coeff_range.end;
            if !term.shape.is_none()
                || columns.len() <= projected
                || strengths.len() != penalties.len()
            {
                return None;
            }
            let shapes: Vec<(&ActivePenalty, f64)> = penalties
                .iter()
                .zip(strengths)
                .filter(|(penalty, _)| !ridges_null_functions(penalty))
                .collect();
            // In units of the largest, so that a single penalty enters as it is.
            let largest = shapes.iter().map(|(_, strength)| *strength).fold(0.0_f64, f64::max);
            let mut shape = Array2::<f64>::zeros((columns.len(), columns.len()));
            for (penalty, strength) in shapes {
                if penalty.matrix.dim() != shape.dim() || !(largest > 0.0 && largest.is_finite()) {
                    return None;
                }
                shape.scaled_add(strength / largest, &penalty.matrix);
            }
            Some(NeighbourSmooth { columns, shape, projected })
        };
        design.smooth.terms.iter().filter_map(neighbour).collect()
    }
}

/// A [`CurveAverage`] among the coefficients of a fit. The test of a term that is no part of it
/// takes it out like an unpenalized smooth; see
/// [`gam_terms::inference::smooth_score_test`].
#[derive(Debug, Clone)]
struct FreeAverage {
    /// A column for each function: what a unit of it adds to every coefficient.
    directions: Array2<f64>,
    described_by: Vec<Range<usize>>,
}

impl FreeAverage {
    fn is_beside(&self, term: &Range<usize>) -> bool {
        !self.described_by.iter().any(|range| range.start <= term.start && term.end <= range.end)
    }
}

/// `[I U]ᵀ M [I U]` for a symmetric `M`.
fn with_directions(form: &Array2<f64>, directions: &Array2<f64>) -> Array2<f64> {
    let cross = form.dot(directions);
    let corner = directions.t().dot(&cross);
    let above = concatenate![Axis(1), form.view(), cross.view()];
    let below = concatenate![Axis(1), cross.t(), corner.view()];
    concatenate![Axis(0), above, below]
}

/// Whether `penalty` is a ridge on functions that the penalties on shape leave free.
fn ridges_null_functions(penalty: &ActivePenalty) -> bool {
    matches!(
        penalty.info.source,
        PenaltySource::DoublePenaltyNullspace | PenaltySource::TensorGlobalRidge
    )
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
    let score_fit = ScoreTestFit::of_design(fit, design, offset);

    let mut rows = Vec::<SmoothTermSummary>::new();

    let mut penalty_cursor = offset.first_random_effect_penalty(design);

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

    let smooth_start = offset.first_smooth(design);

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
        edf_rank_bound,
        lambdas,
        pvalue_unavailable,
    }
}

/// The fit carries no curvature the test can be read off.
const UNAVAILABLE: PValueUnavailable = PValueUnavailable::FitCurvatureUnavailable;

/// The least-squares solution of `a x = b`.
fn least_squares(a: &Array2<f64>, b: &Array2<f64>) -> Array2<f64> {
    let solved = col_piv_qr_solve_lstsq(
        FaerArrayView::new(a).as_ref(),
        FaerArrayView::new(b).as_ref(),
    );
    Array2::from_shape_fn((solved.nrows(), solved.ncols()), |(i, j)| solved[(i, j)])
}

/// [`least_squares`] with one right-hand side.
fn solve(a: &Array2<f64>, b: &Array1<f64>) -> Array1<f64> {
    least_squares(a, &b.view().insert_axis(Axis(1)).to_owned()).column(0).to_owned()
}

/// The face `θ = θ₀ + Fφ` of the constraints that the mode of a fit binds (gam#3568).
///
/// The active set is the mode's own and is taken as given, as in the effective degrees of
/// freedom: freeing a coefficient at its bound would test a term beside values the model rules out.
struct Face {
    /// `F`.
    directions: Array2<f64>,
    /// `θ₀`, unless every binding bound is zero.
    origin: Option<Array1<f64>>,
}

impl Face {
    /// `None` where the mode binds no constraint.
    fn of(posterior: &ConstrainedPosteriorGeometry) -> Result<Option<Self>, PValueUnavailable> {
        let (rows, bounds) = posterior.binding();
        if bounds.is_empty() {
            return Ok(None);
        }
        let (directions, _) = rrqr_nullspace_basis(&rows.t()).map_err(|_| UNAVAILABLE)?;
        let origin = bounds
            .iter()
            .any(|&bound| bound != 0.0)
            .then(|| rows.t().dot(&solve(&rows.dot(&rows.t()), &bounds)));
        Ok(Some(Self { directions, origin }))
    }
}

/// The fit-level inputs of the score test, shared by every term.
///
/// They are held in coordinates `φ` that reach the saved coefficients as `β = β₀ + Bφ`: those of
/// the active frame `θ` of the coefficient gauge `β = Tθ + a` (gam#3346), on the [`Face`] of a
/// constrained fit. A term is tested in the saved coefficients again.
pub(crate) struct ScoreTestFit<'a> {
    /// `XᵀWz`, with the predictor at `β₀` taken out of `z`.
    working_moment: Array1<f64>,
    penalized_hessian: Cow<'a, Array2<f64>>,
    weighted_gram: Cow<'a, Array2<f64>>,
    score_gram: Option<Cow<'a, Array2<f64>>>,
    /// `B`, unless `φ` are the saved coefficients.
    lift: Option<Array2<f64>>,
    /// `Tθ₀`, unless it is zero.
    origin: Option<Array1<f64>>,
    random_effects: Vec<Range<usize>>,
    prior_uncertainty: Option<Cow<'a, PriorUncertainty>>,
    neighbours: Vec<NeighbourSmooth>,
    averages: Vec<FreeAverage>,
    /// The saved coefficients at the mode, without `β₀`.
    mode: Array1<f64>,
    rows: usize,
    /// What an estimated scale is read from, with `Xᵀu` at the mode.
    residual: Option<(Cow<'a, WorkingModel>, Array1<f64>)>,
    /// The scale where no neighbour keeps a prior.
    scale: Result<ScoreTestScale, PValueUnavailable>,
    /// The strengths of the random effects where an average is free, in place of the fit's.
    strengths: Option<StrengthsBesideAverage>,
    /// The same inputs with some of `averages` free, by their places there.
    freed: RefCell<Vec<(Vec<usize>, Rc<ScoreTestFit<'a>>)>>,
}

impl<'a> ScoreTestFit<'a> {
    /// The inputs for the terms of `design`, which `offset` places in the fit.
    pub(crate) fn of_design(
        fit: &'a UnifiedFitResult,
        design: &TermCollectionDesign,
        offset: SummaryBlockOffset,
    ) -> Result<Self, PValueUnavailable> {
        let random_effects = offset.random_effects(design);
        let Some((working, expected)) = fit
            .artifacts
            .working_model
            .as_ref()
            .and_then(|working| Some((working, working.expected.as_ref()?)))
            .filter(|(working, expected)| expected.mean < working.moment.len())
        else {
            let mut inputs = Self::of(fit, random_effects)?;
            inputs.averages = offset.averages(design, fit.beta.len());
            if let Some(working) = &fit.artifacts.working_model {
                inputs.neighbours = offset.neighbours(design, fit, working.rows);
            }
            return Ok(inputs);
        };
        if working.moment.len() != fit.beta.len() {
            return Err(UNAVAILABLE);
        }
        let residual = (offset.coefficients < expected.mean).then(|| {
            (Cow::Borrowed(working), working.gradient.slice(s![..expected.mean]).to_owned())
        });
        let scale = match &residual {
            Some((working, gradient)) => {
                let mean = s![..expected.mean, ..expected.mean];
                working
                    .unpenalized_residual(gradient, &expected.gram.slice(mean).to_owned())
                    .map_err(PValueUnavailable::from)
            }
            None => Ok(ScoreTestScale::Known { covariance_scale: 1.0 }),
        };
        Ok(Self {
            working_moment: working.moment.clone(),
            penalized_hessian: Cow::Borrowed(&expected.penalized),
            weighted_gram: Cow::Borrowed(&expected.gram),
            score_gram: None,
            lift: None,
            origin: None,
            random_effects,
            prior_uncertainty: working.prior_uncertainty.as_ref().map(Cow::Borrowed),
            neighbours: offset.neighbours(design, fit, working.rows),
            averages: offset.averages(design, fit.beta.len()),
            mode: fit.beta.clone(),
            rows: working.rows,
            residual,
            scale,
            strengths: None,
            freed: RefCell::default(),
        })
    }

    pub(crate) fn of(
        fit: &'a UnifiedFitResult,
        random_effects: Vec<Range<usize>>,
    ) -> Result<Self, PValueUnavailable> {
        let (Some(inference), Some(penalized_hessian)) =
            (fit.inference.as_ref(), fit.penalized_hessian())
        else {
            return Err(UNAVAILABLE);
        };
        let weighted_gram = inference.weighted_gram.as_ref().ok_or(UNAVAILABLE)?;
        let working = fit.artifacts.working_model.as_ref();
        let expected = working.and_then(|working| working.expected.as_ref());
        if working.is_some_and(|working| working.moment.len() != fit.beta.len()) {
            return Err(UNAVAILABLE);
        }
        let geometry = fit.geometry.as_ref();
        let gauge = geometry
            .map(|geometry| &geometry.coefficient_gauge)
            .filter(|gauge| !gauge.is_identity());
        let restrict = |form: Cow<'a, Array2<f64>>, columns: Option<&Array2<f64>>| match columns {
            Some(columns) => Cow::Owned(columns.t().dot(&form.dot(columns))),
            None => form,
        };
        // The expected information is recorded in the frame of the design's columns.
        let [penalized_hessian, weighted_gram] = match expected {
            Some(expected) => [&expected.penalized, &expected.gram]
                .map(|form| restrict(Cow::Borrowed(form), gauge.map(|gauge| &gauge.t_full))),
            None => [Cow::Borrowed(penalized_hessian), Cow::Borrowed(weighted_gram)],
        };
        let posterior = geometry.and_then(|geometry| geometry.constrained_posterior.as_ref());
        let (directions, face_origin) = match posterior.map(Face::of).transpose()?.flatten() {
            Some(face) => (Some(face.directions), face.origin),
            None => (None, None),
        };
        let lift = match (gauge, &directions) {
            (Some(gauge), Some(directions)) => Some(gauge.t_full.dot(directions)),
            (Some(gauge), None) => Some(gauge.t_full.clone()),
            (None, directions) => directions.clone(),
        };
        let on_face = |score: Array1<f64>| match &directions {
            Some(directions) => directions.t().dot(&score),
            None => score,
        };

        // The multipliers of the binding constraints are orthogonal to the face, so both forms of
        // the moment agree there. Neither is read at the reported coefficients of a constrained
        // fit, which are its posterior's mean.
        let mut working_moment = match working {
            Some(working) => match &lift {
                Some(lift) => lift.t().dot(&working.moment),
                None => working.moment.clone(),
            },
            // A family that records no working model is stationary at its mode, where
            // `Hθ̂ = XᵀWz`: every penalty is centred at the origin of `θ` (gam#3443).
            None => on_face(match (posterior, gauge) {
                (Some(posterior), _) => penalized_hessian.dot(&posterior.mode),
                (None, Some(gauge)) => {
                    let centred = fit.beta_from_gauge_shift().map_err(|_| UNAVAILABLE)?;
                    penalized_hessian.dot(&solve(&gauge.t_full, &centred))
                }
                (None, None) => penalized_hessian.dot(&fit.beta),
            }),
        };
        // Every `τ = 0` null keeps the shift and the bounds as known offsets.
        if let Some(gauge) = gauge
            && working.is_some()
            && gauge.affine_shift.iter().any(|&shift| shift != 0.0)
        {
            if !gauge.t_full.is_square() {
                return Err(UNAVAILABLE);
            }
            let shift = solve(&gauge.t_full, &gauge.affine_shift);
            working_moment -= &on_face(weighted_gram.dot(&shift));
        }
        if let Some(origin) = &face_origin {
            working_moment -= &on_face(weighted_gram.dot(origin));
        }

        let score_gram = working
            .and_then(|working| working.score_gram.as_ref())
            .map(|gram| restrict(Cow::Borrowed(gram), lift.as_ref()));
        let penalized_hessian = restrict(penalized_hessian, directions.as_ref());
        let weighted_gram = restrict(weighted_gram, directions.as_ref());
        // Both scales are fit-owned, so no presentation surface chooses one.
        // The scale of an expected information comes from the same rows as the fit.
        let estimated = fit.likelihood_scale.wald_scale_is_estimated() || expected.is_some();
        let residual = if score_gram.is_none() && estimated {
            let working = working.ok_or(PValueUnavailable::ResidualDfUnavailable)?;
            let gradient = match &lift {
                Some(lift) => lift.t().dot(&working.gradient),
                None => working.gradient.clone(),
            };
            Some((Cow::Borrowed(working), gradient))
        } else {
            None
        };
        let scale = match &residual {
            Some((working, gradient)) => working
                .unpenalized_residual(gradient, &weighted_gram)
                .map_err(PValueUnavailable::from),
            None => Ok(ScoreTestScale::Known {
                covariance_scale: fit
                    .coefficient_covariance_scale()
                    .map_err(|_| PValueUnavailable::DispersionUnavailable)?,
            }),
        };
        let origin = face_origin.map(|origin| match gauge {
            Some(gauge) => gauge.t_full.dot(&origin),
            None => origin,
        });
        let mut mode = match (posterior, gauge) {
            (Some(posterior), Some(gauge)) => gauge.t_full.dot(&posterior.mode),
            (Some(posterior), None) => posterior.mode.clone(),
            (None, _) => fit.beta_from_gauge_shift().map_err(|_| UNAVAILABLE)?.into_owned(),
        };
        if let Some(origin) = &origin {
            mode -= origin;
        }
        Ok(Self {
            working_moment,
            penalized_hessian,
            weighted_gram,
            score_gram,
            lift,
            origin,
            random_effects,
            prior_uncertainty: working
                .and_then(|working| working.prior_uncertainty.as_ref())
                .map(Cow::Borrowed),
            neighbours: Vec::new(),
            averages: Vec::new(),
            mode,
            rows: working.map_or(0, |working| working.rows),
            residual,
            scale,
            strengths: None,
            freed: RefCell::default(),
        })
    }

    /// The score test of the saved coefficients `coeff_range` under `prior`.
    pub(crate) fn test(
        &self,
        coeff_range: Range<usize>,
        prior: EffectPrior<'_>,
    ) -> Result<SmoothTestResult, PValueUnavailable> {
        if let Some(lift) = &self.lift {
            let term = 0..coeff_range.len();
            return self.in_saved_coefficients(lift, coeff_range)?.test(term, prior);
        }
        let beside = |&i: &usize| self.averages[i].is_beside(&coeff_range);
        let beside: Vec<usize> = (0..self.averages.len()).filter(beside).collect();
        if !beside.is_empty() {
            return self.with_free_averages(beside)?.test(coeff_range, prior);
        }
        let gram: &Array2<f64> = &self.weighted_gram;
        let kept =
            KeptPrior::beside(&coeff_range, &self.neighbours, &self.penalized_hessian, gram)?;
        let charged = match &self.strengths {
            Some(strengths) => strengths.charged(&coeff_range, kept.clone()),
            None => kept.clone(),
        };
        let mut scale = match (&self.residual, &charged) {
            (Some((working, gradient)), Some(charged)) => {
                let block = s![..gradient.len(), ..gradient.len()];
                let gram = gram.slice(block).to_owned();
                working.residual_beside(gradient, &gram, Some((charged, &self.mode)))?
            }
            _ => self.scale?,
        };
        let mut prior_uncertainty = self.prior_uncertainty.as_deref().map(Cow::Borrowed);
        if let Some(strengths) = &self.strengths {
            let (known, moved) = strengths.uncertainty(&coeff_range);
            prior_uncertainty = Some(Cow::Owned(known));
            if let ScoreTestScale::Estimated { deviance, df } = scale {
                let less = 1.0 / (1.0 + df * moved);
                scale = ScoreTestScale::Estimated { deviance: deviance * less, df: df * less };
            }
        }
        Ok(smooth_score_test(SmoothScoreTestInput {
            working_moment: self.working_moment.view(),
            penalized_hessian: &self.penalized_hessian,
            weighted_gram: &self.weighted_gram,
            score_gram: self.score_gram.as_deref().unwrap_or(&self.weighted_gram),
            coeff_range,
            prior,
            random_effects: &self.random_effects,
            kept_prior: kept.as_ref(),
            prior_uncertainty: prior_uncertainty.as_deref(),
            scale,
        })?)
    }

    /// The same inputs with the averages at `beside` free, and the priors of the random effects as
    /// that model has them. A fit that doesn't record their strengths keeps the priors it has.
    fn with_free_averages(
        &self,
        beside: Vec<usize>,
    ) -> Result<Rc<ScoreTestFit<'a>>, PValueUnavailable> {
        if let Some((_, fit)) = self.freed.borrow().iter().find(|(own, _)| *own == beside) {
            return Ok(Rc::clone(fit));
        }
        let directions: Vec<_> =
            beside.iter().map(|&i| self.averages[i].directions.view()).collect();
        let directions = concatenate(Axis(1), &directions).map_err(|_| UNAVAILABLE)?;
        let mut fit = self.with_coefficients_along(&directions);
        fit.find_strengths()?;
        let fit = Rc::new(fit);
        self.freed.borrow_mut().push((beside, Rc::clone(&fit)));
        Ok(fit)
    }

    /// Finds the strengths of the random effects again and moves to the mode they give.
    fn find_strengths(&mut self) -> Result<(), PValueUnavailable> {
        let Some(known) = &self.prior_uncertainty else {
            return Ok(());
        };
        let gram: &Array2<f64> = &self.weighted_gram;
        let (gradient, noise) = match (&self.residual, self.scale) {
            // The scale is that of one predictor of two.
            (Some((_, gradient)), _) if gradient.len() < self.mode.len() => return Ok(()),
            (Some((working, gradient)), _) => {
                (Cow::Borrowed(gradient), Noise::Estimated(working.weighted_norm))
            }
            (None, Ok(ScoreTestScale::Known { covariance_scale })) => {
                let gradient = &self.working_moment - &gram.dot(&self.mode);
                (Cow::Owned(gradient), Noise::Known(covariance_scale))
            }
            (None, scale) => return scale.map(|_| ()),
        };
        let kept = KeptPrior::beside(&(0..0), &self.neighbours, &self.penalized_hessian, gram)?;
        let model = ModelAtMode {
            gram,
            gradient: &gradient,
            mode: &self.mode,
            rows: self.rows,
            kept: kept.as_ref(),
            noise,
        };
        let found = StrengthsBesideAverage::find(&model, known, &self.random_effects)?;
        let hessian = self.penalized_hessian.to_mut();
        for PriorStrength { columns, .. } in &known.strengths {
            for (&row, &column) in columns.iter().flat_map(|row| columns.iter().map(move |c| (row, c))) {
                hessian[[row, column]] = gram[[row, column]];
            }
        }
        for (_, prior) in &found.effects {
            *hessian += &prior.precision;
        }
        if let Some((working, gradient)) = &mut self.residual {
            let fall = self.weighted_gram.dot(&found.step);
            working.to_mut().weighted_norm += found.step.dot(&(&fall - &(2.0 * &*gradient)));
            *gradient -= &fall;
        }
        self.mode += &found.step;
        self.strengths = Some(found);
        Ok(())
    }

    /// The same inputs with a coefficient more for each of `directions`, without a prior.
    fn with_coefficients_along(&self, directions: &Array2<f64>) -> ScoreTestFit<'a> {
        let wide = |form: &Array2<f64>| Cow::Owned(with_directions(form, directions));
        let along = directions.t().dot(&self.working_moment);
        ScoreTestFit {
            working_moment: concatenate![Axis(0), self.working_moment.view(), along.view()],
            penalized_hessian: wide(&self.penalized_hessian),
            weighted_gram: wide(&self.weighted_gram),
            score_gram: self.score_gram.as_deref().map(wide),
            lift: None,
            origin: None,
            random_effects: self.random_effects.clone(),
            prior_uncertainty: self.prior_uncertainty.clone(),
            neighbours: self.neighbours.clone(),
            averages: Vec::new(),
            mode: concatenate![Axis(0), self.mode.view(), Array1::zeros(along.len()).view()],
            rows: self.rows,
            residual: self.residual.clone().map(|(working, gradient)| {
                if gradient.len() < self.mode.len() {
                    return (working, gradient);
                }
                let along = directions.t().dot(&gradient);
                (working, concatenate![Axis(0), gradient, along])
            }),
            scale: self.scale,
            strengths: None,
            freed: RefCell::default(),
        }
    }

    /// The same inputs in saved coefficients: those of `term` first, and then as many others as
    /// complete a frame, so that a random effect among them is found again beside its prior.
    ///
    /// The others are picked by pivoting on what the rows of `B` add beyond the term's. A
    /// coefficient the fit holds fixed is a zero row and never enters.
    fn in_saved_coefficients(
        &self,
        lift: &Array2<f64>,
        term: Range<usize>,
    ) -> Result<ScoreTestFit<'a>, PValueUnavailable> {
        // The penalties of the term and of a random effect are centred at zero, so the face has to
        // hold a point where they are zero.
        let centred = |range: &Range<usize>| {
            range.end <= lift.nrows()
                && self.origin.as_ref().is_none_or(|origin| {
                    origin.slice(s![range.clone()]).iter().all(|&value| value == 0.0)
                })
        };
        if !std::iter::once(&term).chain(&self.random_effects).all(centred) {
            return Err(UNAVAILABLE);
        }
        let m = term.len();
        let averages: Vec<_> =
            self.averages.iter().filter(|average| average.is_beside(&term)).collect();
        let mut saved: Vec<usize> = term.collect();
        let mut others = Vec::new();
        let (free, rank) = rrqr_nullspace_basis(&lift.select(Axis(0), &saved).t())
            .map_err(|_| UNAVAILABLE)?;
        if rank < m {
            return Err(PValueUnavailable::NotIdentified);
        }
        if free.ncols() > 0 {
            let rest: Vec<usize> = (0..lift.nrows()).filter(|i| !saved.contains(i)).collect();
            let added = lift.select(Axis(0), &rest).dot(&free);
            let pivots = rrqr_with_permutation(&added.t()).map_err(|_| UNAVAILABLE)?;
            if pivots.rank < free.ncols() {
                return Err(UNAVAILABLE);
            }
            others.extend(pivots.column_permutation[..free.ncols()].iter().map(|&i| rest[i]));
            others.sort_unstable();
            saved.extend(&others);
        }
        let place = |i: usize| m + others.partition_point(|&other| other < i);
        let frame = least_squares(&lift.select(Axis(0), &saved), &Array2::eye(saved.len()));
        let restrict = |form: &Array2<f64>| Cow::Owned(frame.t().dot(&form.dot(&frame)));
        // It belongs to the coefficients themselves: where one of them is not in the frame, the
        // priors count as known.
        let prior_uncertainty = self.prior_uncertainty.as_deref().and_then(|known| {
            let mut known = known.clone();
            for column in known.strengths.iter_mut().flat_map(|strength| &mut strength.columns) {
                *column = saved.iter().position(|&i| i == *column)?;
            }
            Some(Cow::Owned(known))
        });
        // A neighbour is the curve that its coefficients in the frame give. Its prior is centred at
        // zero too, and one that a bound moves from there is projected out whole.
        let neighbours = self.neighbours.iter().filter(|smooth| centred(&smooth.columns));
        let neighbours = neighbours.filter_map(|smooth| {
            let columns = place(smooth.columns.start)..place(smooth.columns.end);
            let curve = lift.slice(s![smooth.columns.clone(), ..]).dot(&frame);
            let curve = curve.slice(s![.., columns.clone()]);
            let shape = curve.t().dot(&smooth.shape.dot(&curve));
            let projected = smooth.projected;
            (!columns.is_empty()).then_some(NeighbourSmooth { columns, shape, projected })
        });
        Ok(ScoreTestFit {
            neighbours: neighbours.collect(),
            averages: averages
                .into_iter()
                .map(|average| FreeAverage {
                    directions: average.directions.select(Axis(0), &saved),
                    described_by: Vec::new(),
                })
                .collect(),
            mode: self.mode.select(Axis(0), &saved),
            rows: self.rows,
            residual: self
                .residual
                .as_ref()
                .map(|(working, gradient)| (working.clone(), frame.t().dot(gradient))),
            working_moment: frame.t().dot(&self.working_moment),
            penalized_hessian: restrict(&self.penalized_hessian),
            weighted_gram: restrict(&self.weighted_gram),
            score_gram: self.score_gram.as_deref().map(restrict),
            lift: None,
            origin: None,
            random_effects: self
                .random_effects
                .iter()
                .map(|range| place(range.start)..place(range.end))
                .collect(),
            prior_uncertainty,
            scale: self.scale,
            strengths: None,
            freed: RefCell::default(),
        })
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::estimate::{FitOptions, fit_gamwith_heuristic_log_lambdas};
    use gam_linalg::matrix::DesignMatrix;
    use gam_problem::{LikelihoodSpec, LinearInequalityConstraints};
    use gam_terms::inference::smooth_score_test::ExpectedInformation;
    use gam_terms::smooth::BlockwisePenalty;

    const ROWS: usize = 120;

    /// Ridge regression of a fixed response on the harmonics `columns` beside `offset`, with the
    /// working model a formula fit records. The first harmonic's coefficient is near one.
    fn fit(
        columns: &[usize],
        offset: &Array1<f64>,
        constraints: Option<LinearInequalityConstraints>,
    ) -> UnifiedFitResult {
        let turn = std::f64::consts::TAU;
        let noise =
            |i: usize| 0.4 * (turn * (0.618_033_988_749_895 * (i * i) as f64).fract()).sin();
        let y = Array1::from_shape_fn(ROWS, |i| harmonic(i, 1) + 0.5 * harmonic(i, 2) + noise(i));
        let weight = |i: usize| if i % 40 == 3 { 0.0 } else { 0.5 + (i % 3) as f64 };
        let weights = Array1::from_shape_fn(ROWS, weight);
        let x = Array2::from_shape_fn((ROWS, columns.len()), |(i, j)| harmonic(i, columns[j]));
        let p = columns.len();
        let mut fit = fit_gamwith_heuristic_log_lambdas(
            x.clone(),
            y.view(),
            weights.view(),
            offset.view(),
            &[BlockwisePenalty::new(1..p, Array2::eye(p - 1))],
            None,
            LikelihoodSpec::gaussian_identity(),
            &FitOptions {
                max_iter: 200,
                tol: 1e-11,
                nullspace_dims: vec![0],
                linear_constraints: constraints,
                ..FitOptions::default()
            },
        )
        .expect("the ridge regression fits");
        let posterior =
            fit.geometry.as_ref().and_then(|geometry| geometry.constrained_posterior.as_ref());
        let eta = x.dot(posterior.map_or(&fit.beta, |posterior| &posterior.mode));
        let scores = &weights * &(&y - offset - &eta);
        fit.artifacts.working_model = WorkingModel::new(
            &DesignMatrix::from(x),
            eta.view(),
            weights.view(),
            weights.view(),
            scores.view(),
        );
        fit
    }

    /// One, and then the sines and cosines on a grid.
    fn harmonic(row: usize, column: usize) -> f64 {
        let turns = std::f64::consts::PI * column.div_ceil(2) as f64 * row as f64;
        let angle = turns / (ROWS - 1) as f64;
        if column % 2 == 1 { angle.sin() } else { angle.cos() }
    }

    /// The first ten harmonics, with a coefficient of at least 2 for the first.
    fn held_at_its_bound() -> UnifiedFitResult {
        let all: Vec<usize> = (0..10).collect();
        let mut row = Array2::<f64>::zeros((1, all.len()));
        row[[0, 1]] = 1.0;
        let bound = LinearInequalityConstraints::new(row, Array1::from_elem(1, 2.0));
        let held = fit(&all, &Array1::zeros(ROWS), Some(bound.expect("a finite row")));
        assert!(held.beta[1] > 2.0 + 1e-3, "the reported mean lies inside: {}", held.beta[1]);
        held
    }

    fn test(fit: &UnifiedFitResult, range: Range<usize>) -> SmoothTestResult {
        let fit = ScoreTestFit::of(fit, Vec::new()).expect("the fit carries its curvatures");
        let penalty = [Array2::eye(range.len())];
        fit.test(range, EffectPrior::Penalties(&penalty)).expect("the term is testable")
    }

    /// The information of a Gaussian response is the same observed and expected, and so are the
    /// tests that read it from either place, also beside a coefficient at its bound.
    #[test]
    fn a_recorded_expected_information_takes_the_place_of_the_observed_one() {
        let observed = held_at_its_bound();
        let mut expected = observed.clone();
        let inference = observed.inference.as_ref().expect("the fit carries its curvatures");
        let working = expected.artifacts.working_model.as_mut().expect("a working model");
        working.expected = Some(ExpectedInformation {
            gram: inference.weighted_gram.clone().expect("a Gram"),
            penalized: inference.penalized_hessian.as_array().clone(),
            mean: observed.beta.len(),
        });
        // Nothing may be read from the fit's own curvature any more.
        let inference = expected.inference.as_mut().expect("the fit carries its curvatures");
        inference.weighted_gram.as_mut().expect("a Gram").fill(f64::NAN);
        for first in [2, 5, 7] {
            let [got, want] = [&expected, &observed].map(|fit| test(fit, first..first + 3));
            assert_eq!([got.statistic, got.p_value], [want.statistic, want.p_value]);
        }
    }

    /// gam#3568: a coefficient that a constraint holds at its bound is a known part of the
    /// predictor, so the score test of another term is the one of the model that has the
    /// column in its offset. The reported coefficients are a posterior mean inside the bound;
    /// read from there, the full model's unpenalized residual came out negative.
    #[test]
    fn a_coefficient_at_its_bound_is_an_offset_to_the_score_test_3568() {
        let held = held_at_its_bound();
        let others: Vec<usize> = (0..10).filter(|&j| j != 1).collect();
        let moved = fit(&others, &Array1::from_shape_fn(ROWS, |i| 2.0 * harmonic(i, 1)), None);
        for first in [2, 5, 7] {
            let got = test(&held, first..first + 3);
            let want = test(&moved, first - 1..first + 2);
            assert!(want.p_value > 0.0 && want.p_value < 1.0);
            assert!(
                (got.statistic - want.statistic).abs() <= 1e-7 * want.statistic
                    && (got.p_value - want.p_value).abs() <= 1e-7,
                "columns from {first} on: {got:?} beside {want:?}"
            );
        }
    }
}
