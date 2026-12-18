//! Growing a smooth's basis while the evidence certifies the larger one.

use super::*;
use crate::inference::model_payload_builders::standard_fit_comparable_reml_score;
use gam_linalg::matrix::{DesignMatrix, LinearOperator};
use gam_problem::FailureCategory;
use gam_runtime::resource::MemoryGovernor;
use gam_solve::rho_optimizer::OuterCriterionCertificate;
use gam_terms::smooth::{AdaptiveResolution, LoneSmooth, NeededSizes, ScoredSize};
use rayon::prelude::*;

/// Grow every formula-default smooth basis while the converged fits' own
/// evidence certifies that the larger basis is better (#1689, #3078, #3331).
///
/// Every open adaptive term proposes a level of its NESTED refinement chain: the size
/// that the working model of the current fit needs ([`needed_sizes`]), but for what all
/// smooths may give up together ([`LOSS_PER_DEGREE_OF_FREEDOM`]). A smooth without a
/// score proposes the next one
/// ([`gam_terms::smooth::refined_adaptive_resolution`]). A tensor smooth
/// proposes larger margins only where the residuals follow the columns they add, and a smooth with
/// centers proposes anything only where they follow finer ones ([`REFIT_LEVEL`]): scores and
/// refits take longer than the fit in hand. The
/// refit's REML/LAML evidence decides whether to keep a size, and only through
/// a comparison that is valid:
///
/// * the two bases are nested with the same unpenalized null space and the
///   same penalty order (checked on the realized, frozen knots and centers,
///   not on the request), so the evidence difference is a Bayes factor between
///   two smoothing priors on nested spaces rather than a difference of two
///   unrelated improper-prior normalizers. The penalties of a curve or a tensor are integrals
///   of the curve or surface, whatever its knots, so its two sizes have priors of one kind
///   without being nested: they only have to cover the same ranges with the same penalties and
///   null space ([`gam_terms::smooth::realized_basis_nests`]). So a curve on the fullest
///   intervals can change to fewer even knots, and one with a given number of knots at the
///   quantiles to as many even ones;
/// * the candidate's ceiling lies below the incumbent's floor
///   ([`CriterionBounds`]), both at the scale that the rows show
///   ([`certified_gain`]); a difference inside their errors is not evidence
///   and the smaller basis stands;
/// * a refit that does not CONVERGE certifies nothing either, so it closes the
///   attempt on that same rule and the certified incumbent stands (#4529). It
///   is the absence of evidence, not a verdict on the model the caller asked
///   for: a refusal there is the outcome of an experiment the engine chose to
///   run.
///
/// The refinements are tried jointly for the terms that fit the residual rank
/// together, then smooth by smooth in formula order. The levels of a factor
/// `by=` are one smooth: a factor with twenty levels is one refit and not
/// twenty. A tensor smooth splits the margins that its residuals ask for
/// ([`margins_asked_for`]). Two split margins are four times the coefficients, so where that is
/// declined it may try one step of half as much ([`half_a_split`]), its last. A smooth whose
/// refinement is not
/// certified better, does not converge or is not nested
/// is closed and never proposed again; the levels of a `by=` factor that do
/// nest are proposed again without the one that doesn't. A number of
/// knots declined that way closes only itself and what lies above it: the
/// working model may have asked for more than one level, and the best size
/// below is still open. No size of a smooth is refitted after it was declined,
/// so the loop terminates.
///
/// The sizes are compared by their Laplace evidence. The model returned is one
/// complete fit at the size they settle on; where that fit does not converge,
/// the next smaller accepted size is completed instead, on the rule for a
/// refinement that does not.
pub(super) fn fit_at_certified_resolution(
    formula: &str,
    data: &Dataset,
    config: &FitConfig,
) -> Result<FormulaFitResult, WorkflowError> {
    let mut config = FitConfig {
        adaptive_resolution: Some(Vec::new()),
        evidence_only: true,
        ..config.clone()
    };
    let mut current = fit_once(formula, data, &config)?;
    let mut open: Vec<usize> = standard_result(&current).map_or_else(Vec::new, |first| {
        let can_nest = gam_terms::smooth::adaptive_refinement_can_nest;
        let nests = first.adaptive_bases.iter().map(|basis| basis.as_ref().is_some_and(can_nest));
        nests.map(|nests| if nests { usize::MAX } else { 0 }).collect()
    });
    let mut notes = FitNotes::default();
    let mut smaller: Vec<(FitConfig, FormulaFitResult)> = Vec::new();
    loop {
        if standard_result(&current).is_some_and(grows_by_degree) {
            current.check_bases(data);
        }
        let larger = certified_refinement(formula, data, &config, &current, &mut open, &mut notes)?;
        let Some(larger) = larger else {
            break;
        };
        smaller.push((config, current));
        (config, current) = larger;
    }
    loop {
        match complete_fit(formula, data, &config, current) {
            Ok(mut fitted) => {
                fitted.check_bases(data);
                let coarse = standard_result(&fitted).map_or_else(Vec::new, |standard| {
                    crate::fit_orchestration::drivers::basis_adequacy_notes(&standard.basis_adequacy)
                });
                fitted.inference_notes.advisories.extend(coarse);
                // Advisories, because the basis returned is smaller than the
                // one the loop proposed.
                fitted.inference_notes.advisories.append(&mut notes.advisories);
                fitted.inference_notes.informational.append(&mut notes.informational);
                return Ok(fitted);
            }
            Err(error) => {
                let Some(previous) = smaller.pop() else {
                    return Err(error);
                };
                notes.advisories.push(format!(
                    "Adaptive resolution: returned a smaller basis than the evidence chose, \
                     because the complete fit there did not converge. That fit reported: {error}"
                ));
                (config, current) = previous;
            }
        }
    }
}

/// Whether a smooth of `fit` is sized by its harmonic degree. It grows by as many directions as
/// the basis check finds in its residuals.
fn grows_by_degree(fit: &StandardFitResult) -> bool {
    let sizes = fit.adaptive_bases.iter().flatten();
    let mut sizes = sizes.filter_map(gam_terms::smooth::adaptive_resolution_of);
    sizes.any(|size| matches!(size, AdaptiveResolution::HarmonicDegree(_)))
}

/// The complete fit at the size and strengths `evidence` settled on, which is
/// `evidence` itself unless it stopped at its Laplace evidence.
fn complete_fit(
    formula: &str,
    data: &Dataset,
    config: &FitConfig,
    evidence: FormulaFitResult,
) -> Result<FormulaFitResult, WorkflowError> {
    match standard_result(&evidence) {
        Some(standard) if standard.evidence_only => {
            let complete = FitConfig {
                evidence_only: false,
                start_log_strengths: standard.log_strengths(),
                start_lengths: standard.learned_lengths(),
                start_likelihood: standard.fit.likelihood_family.clone(),
                ..config.clone()
            };
            fit_once(formula, data, &complete)
        }
        _ => Ok(evidence),
    }
}

/// The next size of `current` whose evidence is certified better, with the
/// configuration that fits it, or `None` where growth ends. A term is `open` to
/// numbers of knots below its entry, and closed at zero. A tensor is open to splits until one is
/// declined, and then to [`HALF_A_SPLIT`].
fn certified_refinement(
    formula: &str,
    data: &Dataset,
    config: &FitConfig,
    current: &FormulaFitResult,
    open: &mut [usize],
    notes: &mut FitNotes,
) -> Result<Option<(FitConfig, FormulaFitResult)>, WorkflowError> {
    let Some(current_standard) = standard_result(current) else {
        return Ok(None);
    };
    let mut refinements =
        adaptive_refinements(current_standard, data, open, &mut notes.advisories)?;
    if refinements.is_empty() {
        return Ok(None);
    }
    // Without a floor under the current criterion there is no honest
    // comparison to make, so the basis stays where it is.
    let current_bounds = fit_criterion_bounds(current_standard)?;
    let Some(current_bounds) = current_bounds.filter(|bounds| bounds.floor.is_finite()) else {
        let kept = |refinement: &AdaptiveRefinement| {
            format!("'{}' at {}", refinement.term_name, refinement.current)
        };
        notes.advisories.push(format!(
            "Adaptive resolution: kept {}, because this fit states no error for its criterion \
             and so cannot be compared with a larger basis. Choose a size with k= to check.",
            refinements.iter().map(kept).collect::<Vec<_>>().join(", ")
        ));
        return Ok(None);
    };
    let term_count = current_standard.adaptive_bases.len();
    let spare_rank = spare_design_rank(current_standard, data);

    while !refinements.is_empty() {
        let smooths = refined_smooths(&refinements, spare_rank, |term_index| {
            &current_standard.resolvedspec.smooth_terms[term_index].basis
        });
        let joint = joint_refinement_prefix(&refinements, spare_rank);
        let first = smooths.first().map_or(0, Vec::len);
        let joint = (joint.len() > first).then_some((joint, false));
        let smooths = smooths.into_iter().map(|smooth| (smooth, true));

        for (attempt, one_smooth) in joint.into_iter().chain(smooths) {
            if attempt
                .iter()
                .any(|refinement| open[refinement.term_index] == 0)
            {
                continue;
            }
            let candidate_config = FitConfig {
                // The strengths belong to these lengths.
                start_log_strengths: refit_start(current_standard, &attempt),
                start_lengths: current_standard.learned_lengths(),
                start_likelihood: current_standard.fit.likelihood_family.clone(),
                ..config_with_refinements(config, term_count, &attempt)
            };
            // A refit that does not converge certifies nothing, which is the
            // same state as one that converges and certifies no criterion gain:
            // the absence of evidence that the larger basis is better. It used
            // to be the one outcome that discarded the incumbent — a converged,
            // certified fit was thrown away because a refinement this loop
            // proposed refused, and the refusal reported the caller's own model
            // as under-resolved (#4529). It now closes the attempt on the same
            // rule as a non-improving refit, records why, and leaves the
            // incumbent standing. Only a refit that breaks the loop's own
            // invariant — a different estimator representation for the same
            // formula — is still an error.
            let candidate = match fit_once(formula, data, &candidate_config) {
                Ok(candidate) => candidate,
                Err(error) => {
                    let note = refinement_declined_note(&attempt, &error.to_string());
                    notes.advisories.push(note);
                    log_refinements(&attempt, "the refit failed");
                    if one_smooth {
                        attempt.iter().for_each(|level| open[level.term_index] = level.sizes_left());
                    }
                    continue;
                }
            };
            let Some(candidate_standard) = standard_result(&candidate) else {
                return Err(refinement_failure(
                    &attempt,
                    "the refinement refit changed estimator representation".to_string(),
                    None,
                ));
            };
            // Evidence is compared only where `realized_basis_nests` allows it. A realized
            // refinement that is not nested (farthest-point tie orbits capped
            // differently, a range that moved) is never compared, and its terms
            // are closed: there is no valid evidence statement about them.
            let not_nested =
                non_nested_refinements(current_standard, candidate_standard, &attempt)?;
            if !not_nested.is_empty() {
                for term_index in not_nested {
                    open[term_index] = 0;
                }
                continue;
            }
            let gain = certified_gain(current_standard, current_bounds, candidate_standard)?;
            let improves = gain.is_some_and(|gain| gain > 0.0);
            let verdict = format!(
                "{} -> {} columns, criterion at least {gain:?} lower: {}",
                current_standard.design.design.ncols(),
                candidate_standard.design.design.ncols(),
                if improves { "certified better" } else { "not better" },
            );
            log_refinements(&attempt, &verdict);
            if improves {
                for level in &attempt {
                    if open[level.term_index] == HALF_A_SPLIT {
                        open[level.term_index] = 0;
                    }
                }
                return Ok(Some((candidate_config, candidate)));
            }
            if one_smooth {
                attempt.iter().for_each(|level| open[level.term_index] = level.sizes_left());
            }
        }
        refinements = adaptive_refinements(current_standard, data, open, &mut notes.advisories)?;
    }
    Ok(None)
}

/// The p-value of a smooth's lack-of-fit test below which its residuals ask for more columns.
///
/// The refit's evidence decides about the size, and this test only spares refits that would seldom
/// be kept. So it is far above the level at which a note tells the user that a basis is too small:
/// at that level, 0.001, 54 of 82 simulated surfaces with 400 rows that a larger tensor fits better
/// stayed at their first one. Matérn smooths of six simulated surfaces were as accurate with such
/// a test as without it, and planes and bowls had a quarter of the refits.
const REFIT_LEVEL: f64 = 0.3;

/// The model of the level and of smooth `term` with this `basis` at `size`, without the other
/// terms. Its kernel has the length that `result` learned for it. `None` where the data do not
/// carry it.
fn model_alone(
    result: &StandardFitResult,
    basis: &gam_terms::smooth::SmoothBasisSpec,
    term: usize,
    data: &Dataset,
    size: &AdaptiveResolution,
) -> Option<TermCollectionSpec> {
    let values = data.values.view();
    let mut basis = basis.clone();
    gam_terms::smooth::apply_adaptive_resolution(&mut basis, values, size).ok()?;
    let mut alone = TermCollectionSpec {
        linear_terms: Vec::new(),
        random_effect_terms: Vec::new(),
        smooth_terms: vec![gam_terms::smooth::SmoothTermSpec {
            basis,
            frozen_parametric_residualization: None,
            ..result.resolvedspec.smooth_terms[term].clone()
        }],
        level: result.resolvedspec.level.clone(),
    };
    if let Some(length) = result.learned_length(term) {
        gam_terms::smooth::set_spatial_length_scale(&mut alone, 0, length).ok()?;
    }
    Some(alone)
}

/// The design of [`model_alone`].
fn smooth_alone(
    result: &StandardFitResult,
    basis: &gam_terms::smooth::SmoothBasisSpec,
    term: usize,
    data: &Dataset,
    size: &AdaptiveResolution,
) -> Option<gam_terms::smooth::TermCollectionDesign> {
    let alone = model_alone(result, basis, term, data, size)?;
    gam_terms::smooth::build_term_collection_design(data.values.view(), &alone).ok()
}

/// The margins of tensor smooth `term` to split, out of those that `all` splits: `None` where the
/// residuals of the converged `result` do not follow the columns that `all` adds.
///
/// Every split margin multiplies the coefficients by two, and a surface is often rough along one
/// covariate only. So a margin is split only if the residuals also follow what its split adds to
/// the splits of the others. Where that holds for no margin the residuals cannot tell them apart,
/// and all are split. A design that cannot be built and residuals that leave no test count as a
/// reason to split: the refit then decides.
fn margins_asked_for(
    result: &StandardFitResult,
    basis: &gam_terms::smooth::SmoothBasisSpec,
    term: usize,
    data: &Dataset,
    current: &[usize],
    all: &[usize],
) -> Option<Vec<usize>> {
    let design = |margins: &[usize]| {
        let size = AdaptiveResolution::TensorIntervals(margins.to_vec());
        smooth_alone(result, basis, term, data, &size)
    };
    let Some(finest) = design(all) else {
        return Some(all.to_vec());
    };
    let asked = |given: Option<&DesignMatrix>| {
        let p_value = crate::fit_orchestration::drivers::refinement_lack_of_fit(
            &result.design.design,
            given,
            &finest.design,
            &result.fit,
        );
        p_value.is_none_or(|p_value| p_value < REFIT_LEVEL)
    };
    if !asked(None) {
        return None;
    }
    let margins = (0..all.len()).map(|margin| {
        let mut others = all.to_vec();
        others[margin] = current[margin];
        let needed = design(&others).is_none_or(|others| asked(Some(&others.design)));
        if needed { all[margin] } else { current[margin] }
    });
    let margins: Vec<usize> = margins.collect();
    Some(if margins == current { all.to_vec() } else { margins })
}

fn log_refinements(attempt: &[&AdaptiveRefinement], verdict: &str) {
    for AdaptiveRefinement { term_name, current, proposed, .. } in attempt {
        log::debug!("[growth] '{term_name}' {current} -> {proposed}, {verdict}");
    }
}

/// The working response of smooth `term` around the converged `result`, the other terms held
/// where the fit left them, and the weighted sum of squares that the fit misses of it.
fn partial_response(result: &StandardFitResult, term: usize) -> Option<(Array1<f64>, f64)> {
    let (missed, weights) = (result.working_misses()?, result.working_weights()?);
    let columns = result.design.column_layout().smooth_ranges[term].1.clone();
    let mut own = Array1::<f64>::zeros(result.design.design.ncols());
    own.slice_mut(s![columns.clone()]).assign(&result.fit.beta.slice(s![columns]));
    let misfit = (&missed * &missed).dot(&weights);
    Some((result.design.design.apply(&own) + missed, misfit))
}

/// The scale that the working weights leave out.
///
/// An estimated one still holds the signal that this basis is too small for, so every size
/// profiles its own. The weights' own estimate is a constant factor. Counts often vary more than
/// their law says, up to once for each trial. Held at one, larger sizes would follow that excess
/// as if it were the curve.
fn working_scale(result: &StandardFitResult) -> gam_terms::smooth::Scale {
    if result.fit.likelihood_scale.wald_scale_is_estimated() {
        gam_terms::smooth::Scale::PROFILED
    } else {
        result.row_scale
    }
}

/// The scale that the rows of `result` show around its fit and that its criterion leaves out.
/// `None` where the fit keeps no rows to read it from.
fn excess_scale(result: &StandardFitResult) -> Option<f64> {
    let scale = working_scale(result);
    let own = result.fit.likelihood_scale.wald_scale_is_estimated();
    if own || scale == gam_terms::smooth::Scale::known(1.0) {
        return Some(1.0);
    }
    let mode = result.fit.artifacts.pirls.as_ref();
    let edf = result.fit.edf_total().or(mode.map(|mode| mode.edf))?;
    let missed = result.working_misses()?;
    let squares = (&missed * &missed).dot(&result.working_weights()?);
    let rows = match &result.row_copies {
        Some(copies) => copies.sum(),
        None => result.fit.training_sample_size() as f64,
    };
    Some(scale.hold(squares / (rows - edf)))
}

fn working_data<'a>(
    result: &'a StandardFitResult,
    response: &'a Array1<f64>,
) -> Option<gam_terms::smooth::WorkingData<'a>> {
    Some(gam_terms::smooth::WorkingData {
        response: response.view(),
        weights: result.working_weights()?,
        scale: working_scale(result),
        copies: result.row_copies.as_ref().map(|copies| copies.view()),
    })
}

/// The log evidence that the smooths of a fit may give up together before one of them grows, for
/// each degree of freedom of the fit.
///
/// A fit with `e` degrees of freedom misses the truth by about `e/2` in log likelihood over all
/// rows, because it estimates them. What a size gives up counts in the same unit. An error that is
/// 1 % larger is 2 % more of that, `e/100`, and a refit takes longer than the fit in hand. Without
/// a limit a gain of any size asks for one, down to the `1/2n` that the criterion resolves. The
/// allowance is one for the whole fit, so small gains of many smooths still count together.
const LOSS_PER_DEGREE_OF_FREEDOM: f64 = 0.01;

/// Which of its sizes each smooth gets: the smallest ones that together give up no more than
/// `allowance`, found by the cheapest step down first. The losses of a smooth fall along its
/// `choices` to zero. Another order of the steps can save more columns, but none gives up more.
fn sizes_within(choices: &[Vec<ScoredSize>], allowance: f64) -> Vec<usize> {
    let mut chosen: Vec<usize> = choices.iter().map(|sizes| sizes.len() - 1).collect();
    let mut left = allowance;
    loop {
        let steps = choices.iter().zip(&chosen).enumerate().filter_map(|(smooth, (sizes, &at))| {
            let below = at.checked_sub(1)?;
            Some((smooth, sizes[below].loss - sizes[at].loss))
        });
        let cheapest = steps.min_by(|a, b| a.1.total_cmp(&b.1));
        let Some((smooth, loss)) = cheapest.filter(|&(_, loss)| loss <= left) else {
            return chosen;
        };
        chosen[smooth] -= 1;
        left -= loss;
    }
}

/// How many sizes may be no better than a smooth's first one before its scores end. A wave can
/// need a basis two steps up while the one between carries none of it. Beyond a better size one
/// more is enough: that one gets a refit, and the scores start again from there.
const SIZES_LOOKED_AHEAD: usize = 2;

/// Whether the `scores` of a smooth's sizes so far, from its first one up, leave a reason to score
/// the next. A gain that the fit may give up ([`LOSS_PER_DEGREE_OF_FREEDOM`]) is none, because a
/// score takes up to eight times as long as that of the size before it.
fn asks_for_a_larger_size(scores: &[gam_terms::smooth::SmoothScore]) -> bool {
    let mut better = 0;
    for (size, score) in scores.iter().enumerate() {
        let last = &scores[better];
        if score.value < last.value - LOSS_PER_DEGREE_OF_FREEDOM * last.edf {
            better = size;
        }
    }
    scores.len() <= better + if better == 0 { SIZES_LOOKED_AHEAD } else { 1 }
}

/// The sizes of a smooth with this `basis` up to the one it needs by the evidence of its working
/// model. An open B-spline has every size up to `limit` scored
/// ([`gam_terms::smooth::needed_internal_knots`]). For any other smooth with one shape penalty
/// `larger` gives the next size for as long as the scores ask for one
/// ([`asks_for_a_larger_size`]). Only sizes better than all smaller ones are choices. `None` for a
/// smooth that has no score.
fn needed_sizes(
    basis: &gam_terms::smooth::SmoothBasisSpec,
    data: &Dataset,
    limit: &AdaptiveResolution,
    working: &gam_terms::smooth::WorkingData<'_>,
    alone: impl Fn(&AdaptiveResolution) -> Option<LoneSmooth>,
    larger: impl Fn(&AdaptiveResolution) -> Option<AdaptiveResolution>,
) -> Result<Option<NeededSizes>, gam_terms::basis::BasisError> {
    if let AdaptiveResolution::InternalKnots(limit) = limit {
        let values = data.values.view();
        let needed = gam_terms::smooth::needed_internal_knots(basis, values, *limit, working)?;
        if needed.is_some() {
            return Ok(needed);
        }
    }
    let Some(current) = gam_terms::smooth::adaptive_resolution_of(basis) else {
        return Ok(None);
    };
    let mut scored: Vec<(AdaptiveResolution, gam_terms::smooth::SmoothScore)> = Vec::new();
    let mut next = Some(current).filter(|size| size.scalar().is_some());
    let mut scores = Vec::new();
    while let Some(size) = next.filter(|_| asks_for_a_larger_size(&scores)) {
        let score = match alone(&size) {
            Some(smooth) => gam_terms::smooth::smooth_score(&smooth, working)?,
            None => None,
        };
        let Some(score) = score else {
            // Nothing is known of the next size yet, so a refit has to say.
            if scores.len() == 1 {
                scored.clear();
            }
            break;
        };
        scores.push(score);
        next = if score.met { None } else { larger(&size) };
        let best = scored.last().map(|(_, best)| best.value - score.resolution);
        if best.is_none_or(|best| score.value < best) {
            scored.push((size, score));
        }
    }
    let Some((needed, edf)) = scored.last().map(|(_, last)| (last.value, scored[0].1.edf)) else {
        return Ok(None);
    };
    let sizes = scored.into_iter().map(|(resolution, score)| ScoredSize {
        resolution,
        log_strength: score.log_strength,
        loss: score.value - needed,
    });
    Ok(Some(NeededSizes { sizes: sizes.collect(), edf, certified: true }))
}

/// Where the minimum of a fit's comparable REML/LAML criterion lies (lower is
/// better). A larger basis whose ceiling is below this basis' floor is better.
#[derive(Clone, Copy, Debug, PartialEq)]
struct CriterionBounds {
    floor: f64,
    /// Holds wherever the search stopped.
    ceiling: f64,
}

/// The bounds of a fit with `strengths` smoothing parameters that returned the
/// criterion `value`, or `None` where the rounding of that value is unknown.
///
/// The Newton decrement bounds how far the minimum lies below the value. A
/// smoothing parameter that ends at an edge of its range gets none, and an edge
/// is where a basis too small for the signal sends it (#3993). The criterion
/// settles exponentially there, so its slope is the distance left. At an inner
/// point without a decrement the slope is no bound: what lies below this floor is
/// then better than the fit in hand, which may not be the best of its basis.
fn criterion_bounds(
    value: f64,
    certificate: &OuterCriterionCertificate,
    strengths: usize,
) -> Option<CriterionBounds> {
    let error = certificate.criterion_error;
    let band = error.map(|error| error.value_band).or(certificate.value_band)?;
    let decrease_left = match (error, &certificate.stationarity) {
        (Some(error), _) => error.decrease_left,
        (None, slopes) => {
            (strengths as f64).sqrt() * slopes.raw_norm()
                + slopes.rails().iter().map(|rail| rail.value_gap).sum::<f64>()
        }
    };
    let bounds = CriterionBounds { floor: value - band - decrease_left, ceiling: value + band };
    bounds.ceiling.is_finite().then_some(bounds)
}

/// [`criterion_bounds`] of a converged standard fit. The null-space normalizer
/// in [`standard_fit_comparable_reml_score`] is a closed-form determinant of the
/// realized penalties and carries no optimization error of its own.
fn fit_criterion_bounds(
    result: &StandardFitResult,
) -> Result<Option<CriterionBounds>, WorkflowError> {
    let Some(certificate) = result.fit.artifacts.criterion_certificate.as_ref() else {
        return Ok(None);
    };
    let value = standard_fit_comparable_reml_score(result)
        .map_err(|reason| raised_fit_failure(FailureCategory::Invariant, reason))?;
    let strengths = result.fit.lambdas.len();
    Ok(value.and_then(|value| criterion_bounds(value, certificate, strengths)))
}

/// How far the criterion of `candidate` lies below that of `current` at least, at the scale that
/// the rows show. `None` where the bounds of the candidate or that scale are unknown.
///
/// Rows that vary `φ` times as much as their law says carry `1/φ` of its evidence, and a penalty
/// counts beside them in the same unit. Without that a larger basis is better for following the
/// excess. Both fits take `φ` from the candidate: a wave that only the larger basis follows is
/// noise around the smaller one.
fn certified_gain(
    current: &StandardFitResult,
    current_bounds: CriterionBounds,
    candidate: &StandardFitResult,
) -> Result<Option<f64>, WorkflowError> {
    let bounds = fit_criterion_bounds(candidate)?;
    let Some((bounds, scale)) = bounds.zip(excess_scale(candidate)) else {
        return Ok(None);
    };
    let misfit = |fit: &UnifiedFitResult| {
        0.5 * fit.stable_penalty_term - fit.log_likelihood_at_mode()
    };
    let excess = 1.0 - scale.recip();
    let followed = excess * (misfit(&current.fit) - misfit(&candidate.fit));
    Ok(Some(current_bounds.floor - bounds.ceiling - followed))
}

/// The terms of `attempt` whose realized refinement in `candidate` does not
/// nest the basis `current` realized: the frozen knots or centers of the
/// current fit must all reappear in the candidate's, with the same degree,
/// penalty order, penalty count and unpenalized null-space dimension.
fn non_nested_refinements(
    current: &StandardFitResult,
    candidate: &StandardFitResult,
    attempt: &[&AdaptiveRefinement],
) -> Result<Vec<usize>, WorkflowError> {
    let freeze = |result: &StandardFitResult| {
        gam_terms::smooth::freeze_term_collection_from_design(&result.resolvedspec, &result.design)
            .map_err(|error| {
                raised_fit_failure(
                    FailureCategory::Invariant,
                    format!("adaptive refinement could not freeze its realized basis: {error}"),
                )
            })
    };
    let penalty_count = |result: &StandardFitResult, term_index: usize| {
        result
            .design
            .smooth_term_penalty_range(term_index)
            .map(|range| range.map_or(0, |range| range.len()))
            .map_err(|reason| raised_fit_failure(FailureCategory::Invariant, reason))
    };
    let current_frozen = freeze(current)?;
    let candidate_frozen = freeze(candidate)?;
    let mut not_nested = Vec::new();
    for refinement in attempt {
        let t = refinement.term_index;
        let (Some(coarse), Some(fine), Some(coarse_term), Some(fine_term)) = (
            current_frozen.smooth_terms.get(t),
            candidate_frozen.smooth_terms.get(t),
            current.design.smooth.terms.get(t),
            candidate.design.smooth.terms.get(t),
        ) else {
            not_nested.push(t);
            continue;
        };
        let nests = gam_terms::smooth::realized_basis_nests(&coarse.basis, &fine.basis)
            && coarse_term.wald_unpenalized_dim() == fine_term.wald_unpenalized_dim()
            && penalty_count(current, t)? == penalty_count(candidate, t)?;
        if !nests {
            not_nested.push(t);
        }
    }
    Ok(not_nested)
}

/// The formula-order prefix of `refinements` whose added coefficients fit the
/// design's residual rank together.
fn joint_refinement_prefix<'a>(
    refinements: impl IntoIterator<Item = &'a AdaptiveRefinement>,
    spare_rank: usize,
) -> Vec<&'a AdaptiveRefinement> {
    let mut spare = spare_rank;
    refinements
        .into_iter()
        .take_while(|refinement| match spare.checked_sub(refinement.added_width) {
            Some(rest) => {
                spare = rest;
                true
            }
            None => false,
        })
        .collect()
}

/// `refinements` cut into the attempts for one smooth: the levels of a factor `by=`
/// together, unless the design's residual rank does not hold them all at once.
fn refined_smooths<'a>(
    refinements: &'a [AdaptiveRefinement],
    spare_rank: usize,
    basis: impl Fn(usize) -> &'a gam_terms::smooth::SmoothBasisSpec,
) -> Vec<Vec<&'a AdaptiveRefinement>> {
    refinements
        .chunk_by(|a, b| {
            gam_terms::smooth::levels_of_one_smooth(basis(a.term_index), basis(b.term_index))
        })
        .flat_map(|levels| {
            let whole = joint_refinement_prefix(levels, spare_rank).len() == levels.len();
            levels.chunks(if whole { levels.len() } else { 1 })
        })
        .map(|levels| levels.iter().collect())
        .collect()
}

/// Where the search of a refit starts. A smooth of a new size starts at the strength that size was
/// chosen for: the strength of a basis that missed a signal flattens the signal at every size, and
/// the flat curve can be an optimum of the larger basis as well. Where the size came without a
/// strength, none of that smooth's is known. The other strengths carry over. One that ran to a face
/// of its domain is not known, because the larger basis may resolve what this one could not.
fn refit_start(
    current: &StandardFitResult,
    refinements: &[&AdaptiveRefinement],
) -> Option<Vec<f64>> {
    let mut start = current.log_strengths()?;
    let certificate = current.fit.artifacts.criterion_certificate.as_ref();
    for &railed in certificate.iter().flat_map(|certificate| &certificate.lambdas_railed) {
        // The dispersion that a fit searches with its strengths comes after them.
        if let Some(strength) = start.get_mut(railed) {
            *strength = f64::NAN;
        }
    }
    for refinement in refinements {
        let term = Some(refinement.term_name.as_str());
        let blocks = start.iter_mut().zip(&current.design.penaltyinfo);
        let mut own = blocks.filter(|(_, block)| block.termname.as_deref() == term);
        let Some(strength) = refinement.log_strength else {
            own.for_each(|(start, _)| *start = f64::NAN);
            continue;
        };
        // An `fs` smooth names the penalties on the levels and slopes of its groups like the
        // one on their curvature, which comes first. No size changes what those two measure.
        let shape = own.find(|(_, block)| {
            matches!(block.penalty.source, gam_terms::basis::PenaltySource::Primary)
        });
        if let Some((start, _)) = shape {
            *start = strength;
        }
    }
    Some(start)
}

fn config_with_refinements(
    config: &FitConfig,
    term_count: usize,
    refinements: &[&AdaptiveRefinement],
) -> FitConfig {
    let mut candidate = config.clone();
    let plan = candidate.adaptive_resolution.get_or_insert_with(Vec::new);
    if plan.len() < term_count {
        plan.resize(term_count, None);
    }
    for refinement in refinements {
        plan[refinement.term_index] = Some(refinement.proposed.clone());
    }
    candidate
}

fn refinement_failure(
    refinements: &[&AdaptiveRefinement],
    reason: String,
    refit_failure: Option<WorkflowError>,
) -> WorkflowError {
    let join = |part: &dyn Fn(&AdaptiveRefinement) -> String| {
        refinements.iter().map(|refinement| part(refinement)).collect::<Vec<_>>().join(", ")
    };
    WorkflowError::SpatialUnderresolved {
        term: join(&|refinement| refinement.term_name.clone()),
        current_resolution: join(&|refinement| refinement.current.to_string()),
        attempted_resolution: join(&|refinement| refinement.proposed.to_string()),
        reason,
        refit_failure: refit_failure.map(Box::new),
    }
}

/// The advisory a declined refinement records: which terms were proposed, from
/// which resolution to which, and what the refit said.
///
/// The fit the caller receives is the certified incumbent, so this note is the
/// only place the refused experiment is visible; printing it is what keeps
/// "the engine stopped growing this basis" from being silent (#4529).
fn refinement_declined_note(refinements: &[&AdaptiveRefinement], reason: &str) -> String {
    let proposals = refinements
        .iter()
        .map(|refinement| {
            format!(
                "'{}' {} -> {}",
                refinement.term_name, refinement.current, refinement.proposed
            )
        })
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "Adaptive resolution: kept the certified basis and closed the refinement {proposals} \
         because that refit did not converge, so it is no evidence that the larger basis is \
         better. The refit reported: {reason}"
    )
}

#[derive(Clone, Debug, PartialEq)]
struct AdaptiveRefinement {
    term_index: usize,
    term_name: String,
    current: AdaptiveResolution,
    proposed: AdaptiveResolution,
    /// `ln λ` of the smooth's roughness penalty where the evidence of `proposed` is best.
    log_strength: Option<f64>,
    /// Raw coefficients the refinement adds to the design.
    added_width: usize,
}

/// What a tensor stays open to once a split of its margins was declined: one step of half as much.
const HALF_A_SPLIT: usize = 1;

impl AdaptiveRefinement {
    /// What its term stays open to once a refit of its smooth declined it.
    fn sizes_left(&self) -> usize {
        use AdaptiveResolution::TensorIntervals;
        match (&self.current, &self.proposed) {
            (TensorIntervals(now), TensorIntervals(next)) => {
                let split = now.iter().zip(next).all(|(now, next)| [*now, 2 * now].contains(next));
                if split { HALF_A_SPLIT } else { 0 }
            }
            (_, proposed) => proposed.scalar().unwrap_or(0),
        }
    }
}

/// The size halfway to a split of every margin of tensor smooth `term`, for one whose split was
/// declined. `None` unless the residuals of `result` follow its columns at the level at which a
/// note tells the user that a basis is too coarse.
///
/// Weaker patterns are not worth the refit: on 120 random surfaces with 400 rows there were 14 of
/// them, with p from 0.007 to 0.25, and no refit gained more than 0.5 in log evidence. Waves
/// across both covariates of 800 rows had p < 1e-17 and gained 28 to 48.
fn half_a_split(
    result: &StandardFitResult,
    basis: &gam_terms::smooth::SmoothBasisSpec,
    term: usize,
    data: &Dataset,
    current: &AdaptiveResolution,
    support: &AdaptiveResolution,
) -> Option<AdaptiveResolution> {
    let split = gam_terms::smooth::refined_adaptive_resolution(current, support);
    let halfway = current.halfway_to(&split)?;
    let finer = smooth_alone(result, basis, term, data, &halfway)?;
    let p_value = crate::fit_orchestration::drivers::refinement_lack_of_fit(
        &result.design.design,
        None,
        &finer.design,
        &result.fit,
    )?;
    (p_value < crate::fit_orchestration::drivers::BASIS_ADEQUACY_NOTE_LEVEL).then_some(halfway)
}

/// The furthest point of `current`'s nested refinement chain one proposal
/// takes, or `None` when even one level is unidentifiable.
///
/// A level is taken only when it stays within the covariate `support` (a
/// clamped level would not be nested in the chain) and its added width fits
/// the `spare_rank` residual degrees of freedom. The chain stops after one
/// level unless the term's lack-of-fit alternative needs `directions`
/// coefficients: a harmonic basis is orthogonal across degrees, so a signal of
/// degree `L` is invisible to every span below `L` and a one-level step shows
/// no evidence gain. `directions` is the rank of the screen's enrichment
/// alternative, a structural dimension, not a significance threshold.
fn chain_proposal(
    current: &AdaptiveResolution,
    support: &AdaptiveResolution,
    directions: usize,
    spare_rank: usize,
    width: impl Fn(&AdaptiveResolution) -> usize,
) -> Option<(AdaptiveResolution, usize)> {
    let base = width(current);
    let mut point = current.clone();
    let mut proposal = None;
    loop {
        let next = gam_terms::smooth::refined_adaptive_resolution(&point, support);
        let added = width(&next).saturating_sub(base);
        if !next.exceeds(&point) || added > spare_rank {
            break;
        }
        point = next;
        proposal = Some((point.clone(), added));
        if added >= directions {
            break;
        }
    }
    proposal
}

fn standard_result(outcome: &FormulaFitResult) -> Option<&StandardFitResult> {
    match &outcome.result {
        FitResult::Standard(result) => Some(result),
        _ => None,
    }
}

/// The coefficients a refit can add to the design. It keeps `p < n` with one
/// degree of freedom for the scale (a `p >= n` design is not identified by the
/// data, and the REML surface is flat along directions the data never see), and
/// its dense `p × p` Hessian has to fit this machine's memory.
fn spare_design_rank(result: &StandardFitResult, data: &Dataset) -> usize {
    let identified = data.values.nrows().saturating_sub(1);
    identified.min(widest_dense_hessian()).saturating_sub(result.design.design.ncols())
}

fn widest_dense_hessian() -> usize {
    let bytes = MemoryGovernor::global().single_materialization_cap_bytes();
    (bytes / size_of::<f64>()).isqrt()
}

/// A smooth that may grow, with what decides about it.
struct OpenTerm {
    current: AdaptiveResolution,
    /// The largest size that the data and the sizes declined before leave it.
    support: AdaptiveResolution,
    /// The rank of the basis check's alternative, where the size is a harmonic degree.
    directions: usize,
    compared: Result<Option<NeededSizes>, gam_terms::basis::BasisError>,
}

/// Compare the sizes of smooth `term_index`, which has this `basis` and the `partial` response
/// ([`partial_response`]), up to `most`. `None` where the fit meets the data already, or where its
/// residuals follow no finer centers.
fn open_term(
    result: &StandardFitResult,
    data: &Dataset,
    (term_index, basis): (usize, &gam_terms::smooth::SmoothBasisSpec),
    partial: Option<&(Array1<f64>, f64)>,
    most: usize,
    spare_rank: usize,
) -> Result<Option<OpenTerm>, WorkflowError> {
    let values = data.values.view();
    let invariant = |what: &str| {
        let term_name = &result.resolvedspec.smooth_terms[term_index].name;
        raised_fit_failure(
            FailureCategory::Invariant,
            format!("adaptive smooth term '{term_name}' {what}"),
        )
    };
    let working = partial.and_then(|(response, _)| working_data(result, response));
    // Without noise a larger basis is better for ever, and nobody sees the difference.
    if let (Some(working), Some((_, misfit))) = (&working, partial)
        && working.is_met_by(*misfit)
    {
        return Ok(None);
    }
    let current = gam_terms::smooth::adaptive_resolution_of(basis)
        .ok_or_else(|| invariant("lost its adaptive provenance"))?;
    let support = gam_terms::smooth::adaptive_resolution_support(basis, values)
        .ok_or_else(|| invariant("references covariates the data does not carry"))?
        .at_most(most);
    let directions = match current {
        AdaptiveResolution::HarmonicDegree(_) => result
            .basis_adequacy
            .iter()
            .filter(|row| row.term_idx == term_index)
            .filter_map(|row| row.enrichment_rank)
            .max()
            .unwrap_or(0),
        _ => 0,
    };
    let width = |resolution: &AdaptiveResolution| {
        gam_terms::smooth::adaptive_resolution_width(basis, values, resolution)
    };
    let limit = match (&current, &support) {
        (
            AdaptiveResolution::InternalKnots(now) | AdaptiveResolution::EvenKnots(now),
            AdaptiveResolution::InternalKnots(most),
        ) => {
            // A knot adds a coefficient to the curve of every group of an `fs` smooth.
            let more = width(&AdaptiveResolution::InternalKnots(now + 1));
            let each = more.saturating_sub(width(&current)).max(1);
            AdaptiveResolution::InternalKnots(*most.min(&(now + spare_rank / each)))
        }
        _ => support.clone(),
    };
    let alone = |size: &AdaptiveResolution| {
        let model = model_alone(result, basis, term_index, data, size)?;
        LoneSmooth::build(values, &model).ok()
    };
    let larger = |size: &AdaptiveResolution| {
        let spare = (spare_rank + width(&current)).saturating_sub(width(size));
        chain_proposal(size, &support, directions, spare, width).map(|(size, _)| size)
    };
    if let AdaptiveResolution::Centers(centers) = current {
        // The next two sizes, for a wave that needs the second.
        let sizes = std::iter::successors(larger(&current), &larger);
        let finer: Vec<usize> = sizes.take(2).filter_map(|size| size.scalar()).collect();
        let own = result.design.column_layout().smooth_ranges[term_index].1.clone();
        let design = &result.design.design;
        let p_value = crate::fit_orchestration::drivers::finer_centers_lack_of_fit(
            (basis, own), values, design, &finer, &result.fit,
        );
        if let Some(p_value) = p_value.filter(|&p_value| p_value >= REFIT_LEVEL) {
            log::debug!("[growth] {centers} centers, none finer asked for: p={p_value:.3}");
            return Ok(None);
        }
    }
    let compared = working.as_ref().map_or(Ok(None), |working| {
        needed_sizes(basis, data, &limit, working, alone, larger)
    });
    Ok(Some(OpenTerm { current, support, directions, compared }))
}

/// The next nested chain level of every `open` adaptive term of the converged
/// `result`, in formula order, where the fit gives a reason for
/// it. A term with no identifiable next level is closed; one that
/// needs none stays open. The B-splines that are sized by their evidence share one allowance
/// ([`LOSS_PER_DEGREE_OF_FREEDOM`]). `notes` says where this machine's memory
/// ends the sizes compared, and where a size is not certified.
fn adaptive_refinements(
    result: &StandardFitResult,
    data: &Dataset,
    open: &mut [usize],
    notes: &mut Vec<String>,
) -> Result<Vec<AdaptiveRefinement>, WorkflowError> {
    let term_count = result.resolvedspec.smooth_terms.len();
    if result.adaptive_bases.len() != term_count
        || result.design.smooth.terms.len() != term_count
        || open.len() != term_count
    {
        return Err(raised_fit_failure(
            FailureCategory::Invariant,
            format!(
                "adaptive resolution provenance mismatch: resolved terms={term_count}, \
                 adaptive bases={}, realized terms={}, open terms={}",
                result.adaptive_bases.len(),
                result.design.smooth.terms.len(),
                open.len(),
            ),
        ));
    }
    let values = data.values.view();
    let spare_rank = spare_design_rank(result, data);
    let mut refinements: Vec<AdaptiveRefinement> = Vec::new();
    // The sizes to choose from, each with its place in `refinements`.
    let (mut places, mut choices) = (Vec::new(), Vec::new());
    // Every smooth has the constant among its own degrees of freedom.
    let mut degrees_of_freedom = 1.0;
    let partials: Vec<_> = (0..term_count)
        .map(|term| {
            let grows = open[term] > 0 && result.adaptive_bases[term].is_some();
            grows.then(|| partial_response(result, term)).flatten()
        })
        .collect();
    // The sizes of a smooth double along its chain, so its largest one is half of its work. The
    // threads therefore take the smooths side by side, and not only the sizes of one.
    let terms = result
        .adaptive_bases
        .par_iter()
        .zip(&partials)
        .enumerate()
        .map(|(term_index, (basis, partial))| match (basis, open[term_index].checked_sub(1)) {
            (Some(basis), Some(most)) => {
                open_term(result, data, (term_index, basis), partial.as_ref(), most, spare_rank)
            }
            _ => Ok(None),
        })
        .collect::<Result<Vec<_>, WorkflowError>>()?;
    for (term_index, (basis, term)) in result.adaptive_bases.iter().zip(terms).enumerate() {
        let (Some(basis), Some(term)) = (basis, term) else {
            continue;
        };
        let OpenTerm { current, support, directions, compared } = term;
        let term_name = &result.resolvedspec.smooth_terms[term_index].name;
        let width = |resolution: &AdaptiveResolution| {
            gam_terms::smooth::adaptive_resolution_width(basis, values, resolution)
        };
        let mut level: Option<(AdaptiveResolution, usize)> = None;
        let (needed, doubt) = match compared {
            Ok(Some(NeededSizes { mut sizes, certified: false, .. })) => {
                let reason = "too few rows carry weight, and rounding hides how well it fits";
                // It hides what the smaller sizes give up as well.
                sizes.drain(..sizes.len() - 1);
                sizes.iter_mut().for_each(|size| size.log_strength = f64::NAN);
                (Some(sizes), Some(reason.to_string()))
            }
            Ok(Some(NeededSizes { sizes, edf, .. })) => {
                degrees_of_freedom += edf - 1.0;
                (Some(sizes), None)
            }
            Ok(None) => (None, None),
            Err(error) => (Some(Vec::new()), Some(error.to_string())),
        };
        if let Some(reason) = doubt {
            let note = format!(
                "Adaptive resolution: the size of '{term_name}' is not certified: {reason}."
            );
            if !notes.contains(&note) {
                notes.push(note);
            }
        }
        let most = needed.as_ref().and_then(|sizes| sizes.last().cloned());
        let log_strength = most.as_ref().map(|size| size.log_strength);
        if let Some(sizes) = needed {
            // The term stays open where it needs no more: another term's
            // growth can uncover what this one is short of.
            let added = |to: &AdaptiveResolution| width(to).saturating_sub(width(&current));
            let next = gam_terms::smooth::refined_adaptive_resolution(&current, &support);
            let most = most.map(|size| size.resolution);
            if let Some(proposed) = most.filter(|most| *most != current) {
                log::debug!("[growth] '{term_name}' {current}, evidence given up: {sizes:?}");
                places.push(refinements.len());
                choices.push(sizes);
                let added_width = added(&proposed);
                level = Some((proposed, added_width));
            } else if next.exceeds(&current)
                && added(&next) > spare_rank
                && result.design.design.ncols() + added(&next) < data.values.nrows()
            {
                let note = format!(
                    "Adaptive resolution: '{term_name}' stays at {current}. Larger sizes were not \
                     compared, because their dense matrix would exceed this machine's memory limit."
                );
                if !notes.contains(&note) {
                    notes.push(note);
                }
            }
        } else {
            use AdaptiveResolution::TensorIntervals;
            level = match (&current, open[term_index]) {
                (TensorIntervals(_), HALF_A_SPLIT) => {
                    let half = half_a_split(result, basis, term_index, data, &current, &support);
                    let added = |size: &AdaptiveResolution| width(size) - width(&current);
                    half.map(|size| (size.clone(), added(&size)))
                        .filter(|&(_, added)| added <= spare_rank)
                }
                _ => chain_proposal(&current, &support, directions, spare_rank, width),
            };
            if level.is_none() {
                open[term_index] = 0;
            }
            if let (TensorIntervals(now), Some((TensorIntervals(all), _))) = (&current, &level) {
                level = margins_asked_for(result, basis, term_index, data, now, all).map(|asked| {
                    let proposed = TensorIntervals(asked);
                    let added_width = width(&proposed).saturating_sub(width(&current));
                    (proposed, added_width)
                });
            }
        }
        refinements.extend(level.map(|(proposed, added_width)| AdaptiveRefinement {
            term_index,
            term_name: term_name.clone(),
            current,
            proposed,
            log_strength,
            added_width,
        }));
    }
    let chosen = sizes_within(&choices, LOSS_PER_DEGREE_OF_FREEDOM * degrees_of_freedom);
    for ((place, sizes), at) in places.into_iter().zip(&choices).zip(chosen) {
        let refinement = &mut refinements[place];
        let width = |resolution: &AdaptiveResolution| {
            result.adaptive_bases[refinement.term_index].as_ref().map_or(0, |basis| {
                gam_terms::smooth::adaptive_resolution_width(basis, values, resolution)
            })
        };
        let proposed = sizes[at].resolution.clone();
        let added_width = width(&proposed).saturating_sub(width(&refinement.current));
        refinement.proposed = proposed;
        refinement.added_width = added_width;
        refinement.log_strength = Some(sizes[at].log_strength);
    }
    refinements.retain(|refinement| refinement.proposed != refinement.current);
    Ok(refinements)
}

#[cfg(test)]
mod adaptive_spatial_resolution_tests {
    use super::{
        AdaptiveRefinement, AdaptiveResolution, Dataset, FitConfig, FitResult, FormulaFitResult,
        HALF_A_SPLIT, LoneSmooth, OuterCriterionCertificate, ScoredSize, StandardFitResult,
        adaptive_refinements, asks_for_a_larger_size, certified_gain, chain_proposal, complete_fit,
        criterion_bounds, excess_scale, fit_criterion_bounds, fit_once, joint_refinement_prefix,
        model_alone, partial_response, refit_start, sizes_within, smooth_alone, standard_result,
        working_data, working_scale,
    };
    use csv::StringRecord;
    use gam_solve::rho_optimizer::{
        CriterionErrorBound, CurvatureEvidence, OuterStationarityCertificate,
    };

    fn width(resolution: &AdaptiveResolution) -> usize {
        match resolution {
            AdaptiveResolution::InternalKnots(k) | AdaptiveResolution::EvenKnots(k) => k + 4,
            AdaptiveResolution::Centers(c) | AdaptiveResolution::PeriodicBasis(c) => *c,
            AdaptiveResolution::HarmonicDegree(l) => l * (l + 2),
            AdaptiveResolution::TensorIntervals(m) => m.iter().map(|m| m + 1).product(),
        }
    }

    fn refinement(term_index: usize, added_width: usize) -> AdaptiveRefinement {
        AdaptiveRefinement {
            term_index,
            term_name: format!("s{term_index}"),
            current: AdaptiveResolution::InternalKnots(8),
            proposed: AdaptiveResolution::InternalKnots(17),
            log_strength: None,
            added_width,
        }
    }

    /// A tone of 20 cycles asks for several levels at once. With that size
    /// declined, the next proposal lies strictly between it and the current one.
    #[test]
    fn a_declined_size_leaves_only_smaller_ones_open() {
        let turn = std::f64::consts::TAU;
        let rows = (0..1500).map(|i| {
            let x = (f64::from(i) + 0.5) / 1500.0;
            let noise = 0.3 * (turn * (0.618_033_988_749_895 * f64::from(i * i)).fract()).sin();
            StringRecord::from(vec![((turn * 20.0 * x).sin() + noise).to_string(), x.to_string()])
        });
        let headers = vec!["y".to_string(), "x".to_string()];
        let data = gam_data::encode_recordswith_inferred_schema(headers, rows.collect())
            .expect("encode the tone");
        let config = FitConfig {
            family: Some("gaussian".to_string()),
            adaptive_resolution: Some(Vec::new()),
            evidence_only: true,
            ..FitConfig::default()
        };
        let outcome = fit_once("y ~ s(x)", &data, &config).expect("the tone fits");
        let fit = standard_result(&outcome).expect("a standard fit");
        let ask = |open: usize| {
            let found = adaptive_refinements(fit, &data, &mut [open], &mut Vec::new());
            found.expect("a matching term list").pop()
        };
        let knots = |resolution: &AdaptiveResolution| resolution.scalar().unwrap_or(0);
        let first = ask(usize::MAX).expect("the tone needs a larger basis");
        let (current, declined) = (knots(&first.current), knots(&first.proposed));
        let next_level = gam_terms::basis::refined_internal_knots(current);
        assert!(current > 0 && declined > next_level, "{current} -> {declined} is one level");
        let below = ask(first.sizes_left()).map(|next| knots(&next.proposed));
        assert!(
            below.is_none_or(|below| current < below && below < declined),
            "{current} -> {declined} declined, then {below:?}"
        );
    }

    /// Small gains of many smooths count together: the allowance covers the smallest of them only.
    /// A smooth that gains a lot grows whatever the others do.
    #[test]
    fn the_smooths_of_a_fit_share_one_allowance() {
        let sizes = |losses: &[f64]| -> Vec<ScoredSize> {
            let knots = [20, 41, 83].into_iter().zip(losses);
            let size = |(knots, &loss)| {
                let resolution = AdaptiveResolution::InternalKnots(knots);
                ScoredSize { resolution, log_strength: 0.0, loss }
            };
            knots.map(size).collect()
        };
        let grown = |choices: &[Vec<ScoredSize>]| {
            sizes_within(choices, 1.0).into_iter().filter(|&at| at > 0).count()
        };
        assert_eq!(grown(&vec![sizes(&[0.04, 0.0]); 20]), 0);
        assert_eq!(grown(&vec![sizes(&[0.24, 0.0]); 20]), 16);
        let one_signal = [sizes(&[0.3, 0.0]), sizes(&[9.0, 0.5, 0.0]), sizes(&[0.0])];
        assert_eq!(sizes_within(&one_signal, 1.0), [0, 1, 0]);
    }

    /// The scores that two smooths on a sphere had for 16, 32, 64, … functions, with their degrees
    /// of freedom. The first gains less at each size than its fit may give up, and used to be
    /// scored up to 2,048 functions. The second hides its wave from 32 functions.
    #[test]
    fn gains_that_a_fit_may_give_up_end_the_scores() {
        let looked_at = |scores: &[(f64, f64)]| {
            let score = |&(value, edf): &(f64, f64)| gam_terms::smooth::SmoothScore {
                value,
                edf,
                resolution: 0.5 / 3000.0,
                log_strength: 0.0,
                met: false,
            };
            let scores: Vec<_> = scores.iter().map(score).collect();
            (0..scores.len()).take_while(|&size| asks_for_a_larger_size(&scores[..size])).count()
        };
        let slow = [
            (-558.3813, 4.0),
            (-558.4908, 7.08),
            (-558.5218, 7.72),
            (-558.5454, 8.11),
            (-558.5480, 8.28),
            (-558.5512, 8.42),
        ];
        assert_eq!(looked_at(&slow), 3);
        let hidden = [
            (203.4738, 4.0),
            (203.4738, 4.0),
            (-311.0815, 62.9),
            (-397.7944, 107.26),
            (-398.9853, 156.38),
            (-396.6418, 196.43),
            (-395.7342, 226.73),
            (-395.0, 240.0),
        ];
        assert_eq!(looked_at(&hidden), 6);
    }

    /// A trial size under constraints is judged by its evidence and forms no moments, whatever
    /// the units of the response. The complete fit at that size has the same evidence and forms
    /// them.
    #[test]
    fn a_constrained_trial_forms_no_moments() {
        let headers = vec!["y".to_string(), "x".to_string()];
        let formula = "y ~ s(x, shape=monotone_increasing)";
        for unit in [1.0, 1.0e6] {
            let rows = (0..300).map(|i| {
                let x = (f64::from(i) + 0.5) / 300.0;
                let turn = (0.618_033_988_749_895 * f64::from(i * i)).fract();
                let noise = 0.1 * (std::f64::consts::TAU * turn).sin();
                let y = unit * ((20.0 * (x - 0.3)).tanh() + noise);
                StringRecord::from(vec![y.to_string(), x.to_string()])
            });
            let data = gam_data::encode_recordswith_inferred_schema(headers.clone(), rows.collect())
                .expect("encode the step");
            let config = FitConfig {
                family: Some("gaussian".to_string()),
                adaptive_resolution: Some(Vec::new()),
                evidence_only: true,
                ..FitConfig::default()
            };
            let trial = fit_once(formula, &data, &config).expect("the trial size fits");
            let standard = standard_result(&trial).expect("a standard fit");
            assert!(standard.evidence_only);
            let posterior = |fit: &StandardFitResult| {
                let geometry = fit.fit.geometry.as_ref().expect("a constrained fit keeps it");
                geometry.constrained_posterior.is_some()
            };
            assert!(!posterior(standard));
            assert!(standard.fit.beta_covariance().is_none());
            let evidence = standard.fit.reml_score().expect("the trial states its evidence");
            let complete = complete_fit(formula, &data, &config, trial).expect("the size completes");
            let complete = standard_result(&complete).expect("a standard fit");
            assert!(posterior(complete) && complete.fit.beta_covariance().is_some());
            let again = complete.fit.reml_score().expect("the complete fit states its evidence");
            assert!((again - evidence).abs() < 1e-3, "{evidence} and then {again}");
        }
    }

    /// The complete fit at the size that was chosen goes on where the trial of that size ended. It
    /// used to look for the shape of the link and for `θ` from the beginning.
    #[test]
    fn a_complete_fit_goes_on_from_the_shape_of_its_trial() {
        let counts: Drawn = ("negative-binomial", SCATTERED_COUNTS.1);
        // The power of a logistic curve is the beta-logistic link with the shapes 0.4 and 1.
        let yes_or_no: Drawn = ("binomial", |eta, turn| {
            let mean = (1.0 + (-3.0 * eta - 1.0).exp()).recip().powf(0.4);
            if turn < mean { 1.0 } else { 0.0 }
        });
        let models =
            [("y ~ s(x)", counts), ("y ~ s(x) + link(type=beta-logistic)", yes_or_no)];
        for (formula, drawn) in models {
            let rows = drawn_rows(drawn, 1.0, 0.0).map(|[y, x, z]| [y, x, z, 1.0]);
            let (data, trial) = fit_rows(formula, drawn.0, rows, Some(9));
            let config = FitConfig {
                family: Some(drawn.0.to_string()),
                weight_column: Some("weight".to_string()),
                adaptive_resolution: Some(vec![Some(AdaptiveResolution::InternalKnots(9))]),
                evidence_only: true,
                ..FitConfig::default()
            };
            let first = standard_result(&trial).expect("a standard fit").fit.outer_iterations;
            let complete = complete_fit(formula, &data, &config, trial).expect("the size completes");
            let again = standard_result(&complete).expect("a standard fit").fit.outer_iterations;
            assert!(again < first && again <= 2, "{}: {first} steps and then {again}", drawn.0);
        }
    }

    /// 1,500 rows of `surface` with `noise`, and their fit at the size `start`.
    fn fitted(
        formula: &str,
        start: Option<AdaptiveResolution>,
        noise: fn(f64) -> f64,
        surface: fn(f64, f64) -> f64,
    ) -> (Dataset, FormulaFitResult) {
        let rows = (0..1500).map(|i| {
            let i = f64::from(i);
            let (x, z) = ((i + 0.5) / 1500.0, (0.618_033_988_749_895 * i).fract());
            StringRecord::from([surface(x, z) + noise(i), x, z].map(|v| v.to_string()).to_vec())
        });
        let headers = ["y", "x", "z"].map(String::from).to_vec();
        let data = gam_data::encode_recordswith_inferred_schema(headers, rows.collect())
            .expect("encode the surface");
        let config = FitConfig {
            family: Some("gaussian".to_string()),
            adaptive_resolution: Some(vec![start]),
            ..FitConfig::default()
        };
        let outcome = fit_once(formula, &data, &config).expect("the surface fits");
        (data, outcome)
    }

    /// The size that such a fit gives a reason for.
    fn wanted(
        formula: &str,
        start: Option<AdaptiveResolution>,
        noise: fn(f64) -> f64,
        surface: fn(f64, f64) -> f64,
    ) -> Vec<AdaptiveResolution> {
        let (data, outcome) = fitted(formula, start, noise, surface);
        let fit = standard_result(&outcome).expect("a standard fit");
        let levels = adaptive_refinements(fit, &data, &mut [usize::MAX], &mut Vec::new())
            .expect("a matching term list");
        levels.into_iter().map(|level| level.proposed).collect()
    }

    /// An open B-spline has both scores, the one from its banded rows and the one from its
    /// realized design. They give up the same evidence at every size.
    #[test]
    fn both_scores_of_an_open_b_spline_agree() {
        let noise = |i: f64| if i % 2.0 == 0.0 { 0.3 } else { -0.3 };
        let wave = |x: f64, _: f64| (std::f64::consts::TAU * 12.0 * x).sin();
        let (data, outcome) = fitted("y ~ s(x)", None, noise, wave);
        let fit = standard_result(&outcome).expect("a standard fit");
        let (response, _) = partial_response(fit, 0).expect("a working response");
        let working = working_data(fit, &response).expect("working data");
        let basis = fit.adaptive_bases[0].as_ref().expect("a default size");
        let values = data.values.view();
        let banded = gam_terms::smooth::needed_internal_knots(basis, values, 400, &working)
            .expect("a valid basis")
            .expect("an open B-spline");
        assert!(banded.sizes.len() > 1, "{banded:?}");
        let realized = |size: &ScoredSize| {
            let model = model_alone(fit, basis, 0, &data, &size.resolution).expect("a model");
            let alone = LoneSmooth::build(values, &model).expect("a smooth");
            let score = gam_terms::smooth::smooth_score(&alone, &working).expect("finite rows");
            score.expect("one shape penalty")
        };
        let needed = realized(&banded.sizes[banded.sizes.len() - 1]);
        for size in &banded.sizes {
            let score = realized(size);
            let loss = score.value - needed.value;
            assert!((loss - size.loss).abs() < 4.0 * score.resolution, "{size:?} against {loss}");
        }
        let edf = realized(&banded.sizes[0]).edf;
        assert!((edf - banded.edf).abs() < 0.05, "{edf} against {}", banded.edf);
    }

    /// An `fs` smooth is sized by the rows of its groups, in one step. The refit starts from
    /// the strength that this size has for the curvature, and from the spreads that the fit in
    /// hand found for the levels and slopes of the groups.
    #[test]
    fn a_curve_for_each_group_asks_for_the_size_it_needs() {
        let rows = (0..1500).map(|i| {
            let (x, group) = ((f64::from(i) + 0.5) / 1500.0, i % 3);
            let wave = (std::f64::consts::TAU * (12.0 * x + f64::from(group) / 3.0)).sin();
            let noise = if (i / 3) % 2 == 0 { 0.3 } else { -0.3 };
            let y = f64::from(group) + wave + noise;
            StringRecord::from(vec![y.to_string(), x.to_string(), format!("g{group}")])
        });
        let headers = ["y", "x", "g"].map(String::from).to_vec();
        let data = gam_data::encode_recordswith_inferred_schema(headers, rows.collect())
            .expect("encode the waves");
        let config = FitConfig {
            family: Some("gaussian".to_string()),
            adaptive_resolution: Some(Vec::new()),
            ..FitConfig::default()
        };
        let outcome = fit_once("y ~ fs(x, g)", &data, &config).expect("the waves fit");
        let fit = standard_result(&outcome).expect("a standard fit");
        let found = adaptive_refinements(fit, &data, &mut [usize::MAX], &mut Vec::new());
        let found = found.expect("a matching term list");
        let [refinement] = found.as_slice() else { panic!("{found:?}") };
        let size = refinement.proposed.scalar();
        assert!(size.is_some_and(|size| (27..=111).contains(&size)), "{size:?}");
        let strength = refinement.log_strength.expect("a score");
        let start = refit_start(fit, &[refinement]).expect("strengths");
        assert_eq!((start.len(), start[0]), (3, strength), "{start:?}");
        assert!(start[1..].iter().all(|&spread| spread != strength), "{start:?}");
    }

    /// Beside a learned link the sizes are scored on the rows of its index: a wave that the first
    /// basis follows asks for no refit, and a faster one for the size that carries it.
    #[test]
    fn a_smooth_beside_a_learned_link_asks_for_the_size_it_needs() {
        let asked = |waves: f64| {
            let rows = (0..2000).map(|i| {
                let x = (f64::from(i) + 0.5) / 2000.0;
                let odds = (2.0 * (std::f64::consts::TAU * waves * x).sin()).exp();
                let drawn = (f64::from(i) + 1.0) * 0.618_033_988_749_894_9 % 1.0;
                let y = u8::from(drawn < odds / (1.0 + odds));
                StringRecord::from(vec![y.to_string(), x.to_string()])
            });
            let headers = ["y", "x"].map(String::from).to_vec();
            let data = gam_data::encode_recordswith_inferred_schema(headers, rows.collect())
                .expect("encode the waves");
            let config = FitConfig {
                family: Some("binomial".to_string()),
                adaptive_resolution: Some(Vec::new()),
                evidence_only: true,
                ..FitConfig::default()
            };
            let formula = "y ~ s(x) + link(type=flexible(probit))";
            let outcome = fit_once(formula, &data, &config).expect("the waves fit");
            let fit = standard_result(&outcome).expect("a standard fit");
            assert!(!fit.evidence_only, "the fit has its posterior already");
            let found = adaptive_refinements(fit, &data, &mut [usize::MAX], &mut Vec::new());
            let found = found.expect("a matching term list");
            found.first().and_then(|refinement| refinement.proposed.scalar())
        };
        assert_eq!(asked(1.0), None);
        let size = asked(12.0);
        assert!(size.is_some_and(|size| (20..=140).contains(&size)), "{size:?}");
    }

    /// A family, and a response from its predictor and a number between zero and one.
    type Drawn = (&'static str, fn(f64, f64) -> f64);

    /// Counts with about four times the variance of a Poisson law.
    const SCATTERED_COUNTS: Drawn =
        ("poisson", |eta, turn| ((1.5 + eta).exp() * 3.0 * turn * turn).round());

    /// Shares out of ten trials, with about eight times the variance of a binomial law.
    const SCATTERED_SHARES: Drawn = ("binomial", |eta, turn| {
        let mean = (1.0 + (-eta).exp()).recip();
        if turn < 0.8 * mean {
            1.0
        } else if turn < 1.2 * mean {
            0.5
        } else {
            0.0
        }
    });

    /// 1,500 rows of `drawn` around `waves` periods, those of a binomial law with weight ten,
    /// and their fit with `knots`.
    fn scattered(drawn: Drawn, waves: f64, knots: Option<usize>) -> (Dataset, FormulaFitResult) {
        let weight = if drawn.0 == "binomial" { 10.0 } else { 1.0 };
        let rows = drawn_rows(drawn, waves, 0.0).map(|[y, x, z]| [y, x, z, weight]);
        fit_rows("y ~ s(x)", drawn.0, rows, knots)
    }

    /// `y`, `x` and `z` of those rows, with this slope along `z`.
    fn drawn_rows(drawn: Drawn, waves: f64, slope: f64) -> impl Iterator<Item = [f64; 3]> {
        (0..1500).map(move |i| {
            let x = (f64::from(i) + 0.5) / 1500.0;
            let z = (0.754_877_666_246_693 * f64::from(i)).fract();
            let turn = (0.618_033_988_749_895 * f64::from(i * i)).fract();
            let eta = (std::f64::consts::TAU * waves * x).sin() + slope * z;
            [(drawn.1)(eta, turn), x, z]
        })
    }

    fn fit_rows(
        formula: &str,
        family: &str,
        rows: impl Iterator<Item = [f64; 4]>,
        knots: Option<usize>,
    ) -> (Dataset, FormulaFitResult) {
        let rows = rows.map(|row| StringRecord::from(row.map(|v| v.to_string()).to_vec()));
        let headers = ["y", "x", "z", "weight"].map(String::from).to_vec();
        let data = gam_data::encode_recordswith_inferred_schema(headers, rows.collect())
            .expect("encode the rows");
        let config = FitConfig {
            family: Some(family.to_string()),
            weight_column: Some("weight".to_string()),
            adaptive_resolution: Some(vec![knots.map(AdaptiveResolution::InternalKnots)]),
            evidence_only: true,
            ..FitConfig::default()
        };
        let outcome = fit_once(formula, &data, &config).expect("the rows fit");
        (data, outcome)
    }

    /// The size that a fit of one smooth asks for.
    fn asked_size(data: &Dataset, outcome: &FormulaFitResult) -> Option<usize> {
        let fit = standard_result(outcome).expect("a standard fit");
        let found = adaptive_refinements(fit, data, &mut [usize::MAX], &mut Vec::new());
        let found = found.expect("a matching term list");
        found.first().and_then(|refinement| refinement.proposed.scalar())
    }

    /// A fit with a bounded slope keeps its rows elsewhere. Its smooth is sized by them as any
    /// other is, and its refit is compared.
    #[test]
    fn a_smooth_beside_a_bounded_slope_is_sized_by_its_rows() {
        let formula = "y ~ bounded(z, min=0, max=1) + s(x)";
        let fit = |waves: f64| {
            let rows = drawn_rows(SCATTERED_COUNTS, waves, 0.5).map(|[y, x, z]| [y, x, z, 1.0]);
            fit_rows(formula, "poisson", rows, None)
        };
        let (data, calm) = fit(1.0);
        assert_eq!(asked_size(&data, &calm), None);
        let (data, wave) = fit(12.0);
        let size = asked_size(&data, &wave);
        assert!(size.is_some_and(|size| (20..=140).contains(&size)), "{size:?}");
        let scale = excess_scale(standard_result(&wave).expect("a standard fit"));
        assert!(scale.is_some_and(|scale| scale > 3.0), "{scale:?}");
    }

    /// A Gaussian fit with a bounded slope searches its dispersion after its strengths. One at the
    /// edge of that search is named by an index that no strength has, and the refit still starts.
    #[test]
    fn a_dispersion_at_its_edge_is_no_strength_to_start_from() {
        let measured: Drawn = ("gaussian", |eta, turn| eta + turn - 0.5);
        let rows = drawn_rows(measured, 1.0, 0.5).map(|[y, x, z]| [y, x, z, 1.0]);
        let (_, outcome) = fit_rows("y ~ bounded(z, min=0, max=1) + s(x)", "gaussian", rows, None);
        let FitResult::Standard(mut fit) = outcome.result else {
            panic!("a standard fit");
        };
        let strengths = fit.log_strengths().expect("strengths");
        let certificate = fit.fit.artifacts.criterion_certificate.as_mut();
        certificate.expect("a certificate").lambdas_railed = vec![0, strengths.len()];
        let start = refit_start(&fit, &[]).expect("a start");
        assert!(start[0].is_nan());
        assert_eq!(start[1..], strengths[1..]);
    }

    /// The weight of a count says how often its row was seen, so a table with weights and the
    /// same rows written out get one fit, show one scale and give up the same evidence at every
    /// size.
    #[test]
    fn counts_with_weights_are_their_rows_written_out() {
        let weighted = || {
            let rows = drawn_rows(SCATTERED_COUNTS, 12.0, 0.0);
            rows.enumerate().map(|(i, [y, x, z])| [y, x, z, (1 + i % 3) as f64])
        };
        let written_out = weighted()
            .flat_map(|[y, x, z, weight]| std::iter::repeat_n([y, x, z, 1.0], weight as usize));
        let seen = |(data, outcome): (Dataset, FormulaFitResult)| {
            let fit = standard_result(&outcome).expect("a standard fit");
            let (response, _) = partial_response(fit, 0).expect("a working response");
            let working = working_data(fit, &response).expect("working data");
            let basis = fit.adaptive_bases[0].as_ref().expect("a smooth of its own size");
            let needed =
                gam_terms::smooth::needed_internal_knots(basis, data.values.view(), 79, &working);
            let sizes = needed.expect("a valid basis").expect("an open B-spline").sizes;
            (fit.fit.deviance, excess_scale(fit).expect("working rows"), sizes)
        };
        let (deviance, scale, sizes) = seen(fit_rows("y ~ s(x)", "poisson", weighted(), Some(9)));
        let (missed, again, copies) = seen(fit_rows("y ~ s(x)", "poisson", written_out, Some(9)));
        assert!((deviance / missed - 1.0).abs() < 1e-5, "{deviance} and {missed}");
        assert!((scale / again - 1.0).abs() < 1e-3, "{scale} and {again}");
        assert!(sizes.len() > 1, "{sizes:?}");
        assert_eq!(sizes.len(), copies.len(), "{sizes:?} and {copies:?}");
        for (size, copy) in sizes.iter().zip(&copies) {
            assert_eq!(size.resolution, copy.resolution);
            assert!((size.loss - copy.loss).abs() < 0.01 * (1.0 + copy.loss), "{size:?} {copy:?}");
        }
    }

    /// Rows that vary more than their law says ask for no larger basis, and a wave that the first
    /// one misses still gets the size that carries it.
    #[test]
    fn extra_variance_of_counts_asks_for_no_refit() {
        let asked = |drawn: Drawn, waves: f64| {
            let (data, outcome) = scattered(drawn, waves, None);
            asked_size(&data, &outcome)
        };
        for drawn in [SCATTERED_COUNTS, SCATTERED_SHARES] {
            assert_eq!(asked(drawn, 1.0), None, "{}", drawn.0);
            let size = asked(drawn, 12.0);
            assert!(size.is_some_and(|size| (20..=140).contains(&size)), "{}: {size:?}", drawn.0);
        }
    }

    /// Nor does a refit keep a larger basis for following that excess, as it did when it was
    /// judged at the variance of the law. One that follows a wave is kept.
    #[test]
    fn extra_variance_of_counts_keeps_no_larger_basis() {
        let gains = |drawn: Drawn, waves: f64, knots: usize| {
            let [small, large] = [9, knots].map(|knots| scattered(drawn, waves, Some(knots)).1);
            let [small, large] =
                [&small, &large].map(|fit| standard_result(fit).expect("a standard fit"));
            let bounds = |fit| fit_criterion_bounds(fit).expect("a criterion").expect("its error");
            let (floor, ceiling) = (bounds(small).floor, bounds(large).ceiling);
            let gain = certified_gain(small, bounds(small), large).expect("the same rows");
            (floor - ceiling, gain.expect("bounds of the larger fit"))
        };
        for drawn in [SCATTERED_COUNTS, SCATTERED_SHARES] {
            let (at_one, gain) = gains(drawn, 1.0, 159);
            assert!(at_one > 0.0 && gain < 0.0, "{}: {at_one} and {gain}", drawn.0);
            let (at_one, gain) = gains(drawn, 12.0, 79);
            assert!(at_one > gain && gain > 0.0, "{}: {at_one} and {gain}", drawn.0);
        }
    }

    /// Yes/no rows say nothing of their variance, whatever their weights are.
    #[test]
    fn yes_no_rows_have_the_scale_of_their_law() {
        let answers: Drawn =
            ("binomial", |eta, turn| f64::from(u8::from(turn * (1.0 + (-eta).exp()) < 1.0)));
        let (_, outcome) = scattered(answers, 1.0, None);
        let fit = standard_result(&outcome).expect("a standard fit");
        assert_eq!(working_scale(fit), gam_terms::smooth::Scale::known(1.0));
        assert_eq!(excess_scale(fit), Some(1.0));
    }

    /// The ridge of a harmonic sphere holds every coefficient, so it shapes the curve. The score
    /// leaves ridges out and would miss waves the fit finds, so there is none.
    #[test]
    fn a_ridge_on_every_coefficient_leaves_no_score() {
        let noise = |i: f64| if i % 2.0 == 0.0 { 0.3 } else { -0.3 };
        let slow = |x: f64, _: f64| 0.5 * (std::f64::consts::TAU * x).sin();
        for (method, scored) in [("harmonic", false), ("sobolev", true)] {
            let formula = format!("y ~ sphere(x, z, method={method})");
            let (data, outcome) = fitted(&formula, None, noise, slow);
            let fit = standard_result(&outcome).expect("a standard fit");
            let (response, _) = partial_response(fit, 0).expect("a working response");
            let working = working_data(fit, &response).expect("working data");
            let basis = fit.adaptive_bases[0].as_ref().expect("a default size");
            let size = gam_terms::smooth::adaptive_resolution_of(basis).expect("a size");
            let model = model_alone(fit, basis, 0, &data, &size).expect("a model");
            let alone = LoneSmooth::build(data.values.view(), &model).expect("a smooth");
            let score = gam_terms::smooth::smooth_score(&alone, &working).expect("finite rows");
            assert_eq!(score.is_some(), scored, "{method}: {score:?}");
        }
    }

    /// A model gives a smooth other coefficients, orthogonal to the constant and scaled by the
    /// rows. The functions stay, and so does the score. Two of these smooths make the constant
    /// themselves, the others stand beside it. With 600 functions the matrices are badly
    /// conditioned: a penalized function that rounding takes for a free one changes the value, and
    /// a failed factorization leaves no score. Sizes can be compared only if the penalty leaves the
    /// same number of functions free in each.
    #[test]
    fn a_score_does_not_depend_on_the_coefficients() {
        let noise = |i: f64| if i % 2.0 == 0.0 { 0.3 } else { -0.3 };
        let wave = |x: f64, z: f64| (std::f64::consts::TAU * 2.0 * x).sin() * (3.0 * z).cos();
        let mut apart = Vec::new();
        for formula in [
            "y ~ s(x, z, bs=tps)",
            "y ~ duchon(x, z)",
            "y ~ sphere(x, z, method=sobolev, radians=true)",
            "y ~ curv(x, z, kappa=1)",
            "y ~ cyclic(x, period=1, origin=0)",
        ] {
            let (data, outcome) = fitted(formula, None, noise, wave);
            let fit = standard_result(&outcome).expect("a standard fit");
            let (response, _) = partial_response(fit, 0).expect("a working response");
            let working = working_data(fit, &response).expect("working data");
            let basis = fit.adaptive_bases[0].as_ref().expect("a default size");
            let start = gam_terms::smooth::adaptive_resolution_of(basis).expect("a size");
            let large = match start {
                AdaptiveResolution::PeriodicBasis(_) => AdaptiveResolution::PeriodicBasis(600),
                _ => AdaptiveResolution::Centers(600),
            };
            let mut free = Vec::new();
            for size in [start, large] {
                let model = model_alone(fit, basis, 0, &data, &size).expect("a model");
                let alone = LoneSmooth::build(data.values.view(), &model).expect("a smooth");
                let shape = alone.smooth.active_penalties.iter().find(|penalty| {
                    matches!(penalty.info.source, gam_terms::basis::PenaltySource::Primary)
                });
                let rank = shape.expect("a penalty on the shape").info.effective_rank;
                free.push(alone.smooth.design.ncols() - rank);
                let design = smooth_alone(fit, basis, 0, &data, &size).expect("a design");
                let mut placed = alone.clone();
                placed.smooth.design = design.smooth.term_designs[0].clone();
                placed.smooth.active_penalties = design.smooth.terms[0].active_penalties.clone();
                let scores = [&alone, &placed].map(|smooth| {
                    gam_terms::smooth::smooth_score(smooth, &working).expect("finite rows")
                });
                let same = matches!(&scores, [Some(own), Some(placed)] if {
                    let near = 1e-6 + 4.0 * own.resolution.max(placed.resolution);
                    (own.value - placed.value).abs() < near
                        && (own.edf - placed.edf).abs() < 1e-3
                        && (own.log_strength - placed.log_strength).abs() < 1e-3
                });
                if !same {
                    apart.push(format!("{formula}, {size}: {scores:?}"));
                }
            }
            if free[0] != free[1] {
                apart.push(format!("{formula}: {free:?} functions free of the penalty"));
            }
        }
        assert!(apart.is_empty(), "{}", apart.join("\n"));
    }

    /// Smooths whose rows are not banded get their size the same way: a wave their first basis
    /// follows asks for no refit, and a faster one for the size that carries it at once.
    #[test]
    fn a_smooth_of_another_basis_asks_for_the_size_it_needs() {
        let noise = |i: f64| if i % 2.0 == 0.0 { 0.3 } else { -0.3 };
        let slow = |x: f64, _: f64| 0.5 * (std::f64::consts::TAU * x).sin();
        let fast = |x: f64, _: f64| (std::f64::consts::TAU * 10.0 * x).sin();
        for formula in ["y ~ cyclic(x, period=1, origin=0)", "y ~ s(x, bs=tps)"] {
            let calm = wanted(formula, None, noise, slow);
            assert!(calm.is_empty(), "{formula}: {calm:?}");
            let size = wanted(formula, None, noise, fast).first().and_then(|size| size.scalar());
            assert!(size.is_some_and(|size| (36..=130).contains(&size)), "{formula}: {size:?}");
        }
    }

    /// A refit takes longer than the fit in hand, so a curve that its basis follows must not ask
    /// for one, and one that turns too often must.
    #[test]
    fn only_a_curve_the_basis_cannot_follow_asks_for_a_refit() {
        // Faster than any basis compared here can follow.
        let noise = |i: f64| if i % 2.0 == 0.0 { 0.3 } else { -0.3 };
        let wants = |formula: &str, noise: fn(f64) -> f64, curve: fn(f64, f64) -> f64| {
            !wanted(formula, None, noise, curve).is_empty()
        };
        assert!(!wants("y ~ s(x)", noise, |x, _| 2.0 * x));
        assert!(wants("y ~ s(x)", noise, |x, _| (60.0 * x).sin()));
        // Without noise a larger basis is better for ever, but no reason to refit.
        assert!(!wants("y ~ s(x)", |_| 0.0, |x, _| (6.0 * x).sin()));
        // Both ends are flat.
        assert!(!wants("y ~ s(x, bc=clamped)", noise, |_, _| 1.0));
        let wave = |x: f64, _: f64| (std::f64::consts::TAU * 10.0 * x).cos();
        assert!(wants("y ~ s(x, bc=clamped)", noise, wave));
    }

    /// The same for a tensor smooth: one whose basis already carries its
    /// surface must not ask for one. A wave along `z` asks for finer intervals of `z` alone, and a
    /// wave across both covariates for finer ones of
    /// both. The question has an answer for a wide basis too, where a refit
    /// takes longest.
    #[test]
    fn only_a_surface_the_tensor_cannot_follow_asks_for_a_refit() {
        let noise = |i: f64| {
            let turns = (0.618_033_988_749_895 * i * i).fract();
            0.3 * (std::f64::consts::TAU * turns).sin()
        };
        for start in [None, Some(AdaptiveResolution::TensorIntervals(vec![16, 16]))] {
            let plane = wanted("y ~ te(x, z)", start, noise, |x, z| x - 0.5 * z);
            assert!(plane.is_empty(), "{plane:?}");
        }
        let along_z = wanted("y ~ te(x, z)", None, noise, |x, z| x * (40.0 * z).sin());
        let across = wanted("y ~ te(x, z)", None, noise, |x, z| (12.0 * (x + z)).sin());
        let split = |levels: &[AdaptiveResolution]| match levels {
            [AdaptiveResolution::TensorIntervals(margins)] => margins.clone(),
            _ => panic!("one size of a tensor: {levels:?}"),
        };
        let (along_z, across) = (split(&along_z), split(&across));
        assert_eq!(across[0], across[1]);
        assert_eq!(along_z[1], across[1]);
        assert!(along_z[0] < across[0], "{along_z:?} and {across:?}");
    }

    #[test]
    fn only_a_surface_the_centers_cannot_follow_asks_for_a_refit() {
        // Faster than any basis compared here can follow.
        let noise = |i: f64| if i % 2.0 == 0.0 { 0.3 } else { -0.3 };
        for formula in ["y ~ matern(x, z)", "y ~ duchon(x, z)", "y ~ s(x, z)"] {
            let plane = wanted(formula, None, noise, |x, z| x - 0.5 * z);
            assert!(plane.is_empty(), "{formula}: {plane:?}");
            let waves = wanted(formula, None, noise, |x, z| (12.0 * x).sin() * (12.0 * z).cos());
            assert!(matches!(waves[..], [AdaptiveResolution::Centers(_)]), "{formula}: {waves:?}");
        }
    }

    #[test]
    fn chain_takes_one_nested_level() {
        use AdaptiveResolution::InternalKnots;
        assert_eq!(
            chain_proposal(&InternalKnots(8), &InternalKnots(996), 0, 1000, width),
            Some((InternalKnots(17), 9))
        );
    }

    #[test]
    fn chain_level_beyond_support_or_rank_is_not_proposed() {
        use AdaptiveResolution::{Centers, InternalKnots};
        // Clamping 17 knots to a support of 12 would leave the chain and lose
        // nesting, so no level is proposed.
        assert_eq!(
            chain_proposal(&InternalKnots(8), &InternalKnots(12), 0, 1000, width),
            None
        );
        assert_eq!(
            chain_proposal(&InternalKnots(8), &InternalKnots(996), 0, 8, width),
            None
        );
        assert_eq!(
            chain_proposal(&InternalKnots(8), &InternalKnots(996), 0, 9, width),
            Some((InternalKnots(17), 9))
        );
        // Far beyond any fixed default: only the data's distinct rows bound it.
        assert_eq!(
            chain_proposal(&Centers(4096), &Centers(9000), 0, 100_000, width),
            Some((Centers(8192), 4096))
        );
    }

    /// A tensor splits the margins its covariates still resolve and holds the
    /// saturated one, so the proposal stays nested.
    #[test]
    fn tensor_chain_splits_only_the_margins_that_resolve() {
        use AdaptiveResolution::TensorIntervals;
        assert_eq!(
            chain_proposal(
                &TensorIntervals(vec![4, 6]),
                &TensorIntervals(vec![7, 40]),
                0,
                1000,
                width
            ),
            Some((TensorIntervals(vec![4, 12]), 30))
        );
        assert_eq!(
            chain_proposal(
                &TensorIntervals(vec![4, 6]),
                &TensorIntervals(vec![7, 11]),
                0,
                1000,
                width
            ),
            None
        );
    }

    /// A declined split leaves half a step, and a declined half step nothing.
    #[test]
    fn a_tensor_takes_half_a_step_once() {
        let left = |proposed: [usize; 2]| {
            let [current, proposed] =
                [[8, 8], proposed].map(|size| AdaptiveResolution::TensorIntervals(size.to_vec()));
            AdaptiveRefinement { current, proposed, ..refinement(0, 0) }.sizes_left()
        };
        assert_eq!([left([16, 16]), left([8, 16])], [HALF_A_SPLIT; 2]);
        assert_eq!([left([11, 11]), left([8, 11])], [0, 0]);
    }

    #[test]
    fn harmonic_chain_spans_the_screen_alternative() {
        use AdaptiveResolution::HarmonicDegree;
        // Degree 3 spans 15 directions; the chain is 3 -> 5 -> 8. A 60-direction
        // alternative needs the second level.
        assert_eq!(
            chain_proposal(&HarmonicDegree(3), &HarmonicDegree(20), 60, 1000, width),
            Some((HarmonicDegree(8), 65))
        );
        // The residual rank stops the chain at the last level that fits.
        assert_eq!(
            chain_proposal(&HarmonicDegree(3), &HarmonicDegree(20), 60, 30, width),
            Some((HarmonicDegree(5), 20))
        );
    }

    #[test]
    fn joint_attempt_is_the_formula_order_prefix_that_fits() {
        let refinements = vec![refinement(0, 9), refinement(1, 9), refinement(2, 9)];
        let prefix = joint_refinement_prefix(&refinements, 20);
        assert_eq!(
            prefix.iter().map(|r| r.term_index).collect::<Vec<_>>(),
            vec![0, 1]
        );
        assert!(joint_refinement_prefix(&refinements, 8).is_empty());
    }

    fn certificate(slope: f64, value_band: f64) -> OuterCriterionCertificate {
        OuterCriterionCertificate {
            stationarity: OuterStationarityCertificate::AnalyticGradient {
                grad_norm: slope,
                projected_grad_norm: 0.0,
                bound: 0.0,
                rung: gam_problem::StationarityRung::EMPTY_ESTIMAND.into(),
            },
            curvature: CurvatureEvidence::NotAvailable,
            lambdas_railed: Vec::new(),
            railed_facts: Vec::new(),
            newton_polish: None,
            curvature_floor: None,
            criterion_error: None,
            value_band: Some(value_band),
        }
    }

    #[test]
    fn growth_requires_a_gain_beyond_both_fits_errors() {
        // One fit has a decrement, the other ends at an edge with a slope.
        let mut decided = certificate(0.0, 1.0e-8);
        decided.criterion_error =
            Some(CriterionErrorBound { decrease_left: 1.0e-6, value_band: 1.0e-8 });
        for current in [decided, certificate(1.0e-6, 1.0e-8)] {
            let current = criterion_bounds(1000.0, &current, 1).expect("bounds");
            let gains = |value: f64, band: f64| {
                let candidate = criterion_bounds(value, &certificate(1.0, band), 1);
                candidate.expect("bounds").ceiling < current.floor
            };
            assert!(gains(999.0, 1.0e-8));
            // The candidate's own slope only lowers its minimum.
            assert!(gains(1000.0 - 1.0e-5, 1.0e-8));
            // Less than the current fit may still decrease.
            assert!(!gains(1000.0 - 5.0e-7, 1.0e-8));
            // Less than the candidate's rounding.
            assert!(!gains(1000.0 - 1.0e-5, 2.0e-5));
            assert!(!gains(1000.5, 1.0e-8));
        }
        let mut unknown = certificate(0.0, 0.0);
        unknown.value_band = None;
        assert_eq!(criterion_bounds(1000.0, &unknown, 1), None);
    }
}

#[cfg(test)]
mod sz_factor_smooth_recovery_tests {
    // `super::*` brings in `Dataset` (= gam_data::EncodedDataset), `FitConfig`,
    // `FitResult`, `StandardFitResult`, and `fit_from_formula`.
    use super::*;

    const NOISE_SD: f64 = 0.20;
    const N: usize = 4000;
    const N_GROUPS: usize = 4;

    /// A simple deterministic LCG so the dataset is reproducible without pulling
    /// an RNG dependency into the test.
    struct Lcg(u64);
    impl Lcg {
        fn next_u64(&mut self) -> u64 {
            // Numerical Recipes LCG constants.
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0
        }
        /// Uniform in [0, 1).
        fn unif(&mut self) -> f64 {
            (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
        }
        /// Standard normal via Box–Muller (one of the pair).
        fn normal(&mut self) -> f64 {
            // `unif` is in [0, 1); its complement is in (0, 1], so `ln u1` is finite.
            let u1 = 1.0 - self.unif();
            let u2 = self.unif();
            (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
        }
    }

    /// Data drawn from EXACTLY the `sz` model class: a shared smooth `f0(x)` plus
    /// zero-sum per-group deviations `d_g(x)` (phase-shifted sinusoids whose
    /// cross-group mean is removed at every `x`), plus observation noise. This
    /// mirrors the (blocked) Python bug-hunt test `tests/bug_hunt_sz_factor_
    /// smooth_underfits_own_model_class_test.py`.
    ///
    /// Written to a CSV and loaded through the real `load_dataset_projected`
    /// inferer so the grouping column `g` (string levels) is encoded as a genuine
    /// categorical exactly as production does — hand-built `EncodedDataset`s do
    /// not carry the categorical level map the factor-smooth level resolver needs.
    fn sz_class_dataset() -> (Dataset, tempfile::TempDir) {
        let mut rng = Lcg(0x5326_2026_0628_1605);
        let phases: Vec<f64> = (0..N_GROUPS)
            .map(|k| 1.2 * k as f64 / (N_GROUPS as f64 - 1.0))
            .collect();
        let deviations = |xi: f64| -> Vec<f64> {
            let vals: Vec<f64> = phases
                .iter()
                .map(|p| 0.6 * (std::f64::consts::TAU * xi + std::f64::consts::TAU * p).sin())
                .collect();
            let mean = vals.iter().sum::<f64>() / vals.len() as f64;
            vals.iter().map(|v| v - mean).collect()
        };

        let mut csv = String::from("y,x,g\n");
        for _ in 0..N {
            let x = rng.unif();
            // Use the HIGH bits (via `unif`) for the group draw — an LCG's low
            // bits have a tiny period and would collapse `% N_GROUPS` to a near
            // constant.
            let g = ((rng.unif() * N_GROUPS as f64) as usize).min(N_GROUPS - 1);
            let f0 = (std::f64::consts::TAU * x).sin();
            let mu = f0 + deviations(x)[g];
            let y = mu + NOISE_SD * rng.normal();
            csv.push_str(&format!("{y},{x},g{g}\n"));
        }
        let td = tempfile::tempdir().expect("tempdir");
        let path = td.path().join("sz_class.csv");
        std::fs::write(&path, csv).expect("write sz-class csv");
        // Force `g` into a categorical role exactly as the formula intends so the
        // factor-smooth level resolver sees all `N_GROUPS` distinct levels.
        let mut roles = std::collections::HashSet::new();
        roles.insert("g");
        let data = gam_data::load_dataset_projected_with_categorical_roles(
            &path,
            &["y".to_string(), "x".to_string(), "g".to_string()],
            &roles,
        )
        .expect("load sz-class dataset");
        (data, td)
    }

    fn gaussian_config() -> FitConfig {
        FitConfig {
            family: Some("gaussian".to_string()),
            ..FitConfig::default()
        }
    }

    /// In-sample residual sd of a fitted standard GAM: `sd(y − Xβ̂)`.
    fn residual_sd(fit: &StandardFitResult, data: &Dataset) -> f64 {
        let beta = &fit.fit.beta;
        let design = &fit.design.design;
        let n = design.nrows();
        assert_eq!(design.ncols(), beta.len(), "design/beta width mismatch");
        let mut fitted = vec![0.0f64; n];
        // `try_row_chunk` materializes contiguous row blocks of whatever design
        // storage the fit used (dense or block-lazy) — robust to the storage kind.
        const CHUNK: usize = 512;
        let mut start = 0usize;
        while start < n {
            let end = (start + CHUNK).min(n);
            let block = design
                .try_row_chunk(start..end)
                .expect("materialize design row chunk");
            for (r, row) in block.rows().into_iter().enumerate() {
                let mut acc = 0.0;
                for (c, &xv) in row.iter().enumerate() {
                    acc += xv * beta[c];
                }
                fitted[start + r] = acc;
            }
            start = end;
        }
        let y = data.values.column(0);
        let resid: Vec<f64> = y
            .iter()
            .zip(fitted.iter())
            .map(|(&yi, &fi)| yi - fi)
            .collect();
        let mean = resid.iter().sum::<f64>() / resid.len() as f64;
        let var = resid.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / resid.len() as f64;
        var.sqrt()
    }

    fn fit_standard(formula: &str, data: &Dataset) -> StandardFitResult {
        match fit_from_formula(formula, data, &gaussian_config())
            .unwrap_or_else(|e| panic!("fit `{formula}` failed: {e:?}"))
        {
            FitResult::Standard(r) => r,
            other => panic!(
                "expected Standard fit for `{formula}`, got a different variant: {}",
                std::any::type_name_of_val(&other)
            ),
        }
    }

    /// #1605 (gold standard, end-to-end REML fit): the sum-to-zero factor smooth
    /// `s(x) + s(g, x, bs="sz")` must RECOVER data drawn from its own model class
    /// to the observation-noise floor, exactly as the strictly-more-general
    /// `s(x, g, bs="fs")` superset provably does.
    ///
    /// The recovery gap (`sz` resid ≈ 0.43 ≈ 2.1× the 0.20 floor while `fs`
    /// reaches the floor) was closed by THREE mgcv-faithful corrections, each
    /// necessary, that this end-to-end fit jointly exercises:
    ///   1. marginal basis (baef17e): cr → curvature-capable B-spline, so a
    ///      deviation with non-zero boundary curvature is representable;
    ///   2. ownership/overlap residualization (b49bb5c): the `sz` deviation is
    ///      sum-to-zero ACROSS the grouping factor, hence orthogonal to a
    ///      factor-independent owner like the shared `s(x)`. Residualizing it
    ///      against `s(x)`'s realized span (the #978 chart) collapsed every
    ///      group's curve to a flat per-group contrast; skipping that ownership
    ///      (same family as the #1276 factor-`by` level gate) restores the curve
    ///      shape and stops REML railing the shared `s(x)` wiggliness λ;
    ///   3. null-space ridge (this change): the `sz` deviation blocks now carry
    ///      the per-null-dimension ridge structure of `fs`, mapped into the
    ///      zero-sum contrast space, so the {const, linear} null space is
    ///      shrinkable per dimension (the #700/#712/#713 partial-pooling form)
    ///      rather than left free — without breaking the zero-sum constraint.
    ///
    /// This is the gold-standard verification: it drives the real
    /// `fit_from_formula` REML λ-selection on data drawn from exactly the `sz`
    /// model class and asserts `sz` reaches the floor (and a `fs` control does
    /// too). It failed before the fixes and passes after.
    #[test]
    fn sz_factor_smooth_recovers_its_own_model_class_end_to_end() {
        let (data, _td) = sz_class_dataset();

        // Control: bs="fs", a strict superset of the sz span, must reach the
        // noise floor — proves the data is well-posed and pins the floor.
        let fs_fit = fit_standard("y ~ s(x, g, bs='fs')", &data);
        let fs_resid = residual_sd(&fs_fit, &data);
        assert!(
            fs_resid < 1.2 * NOISE_SD,
            "control bs='fs' did not reach the noise floor: resid_sd={fs_resid:.4} \
             vs noise_sd={NOISE_SD} (data/floor sanity check)",
        );

        // The documented sz idiom on data drawn from the sz model class.
        let sz_fit = fit_standard("y ~ s(x) + s(g, x, bs='sz')", &data);
        let sz_resid = residual_sd(&sz_fit, &data);

        // A smoother whose span contains the truth, fit at large n, must explain
        // the systematic structure and leave ~only observation noise.
        assert!(
            sz_resid < 1.4 * NOISE_SD,
            "bs='sz' under-fits its own model class: resid_sd={sz_resid:.4} \
             ({:.2}x the noise floor {NOISE_SD}); the bs='fs' superset reached \
             {fs_resid:.4}. The sz fit leaves systematic signal in the residual.",
            sz_resid / NOISE_SD,
        );

        // Comparative guard: sz must not be dramatically worse than the fs
        // superset that recovers the same data.
        assert!(
            sz_resid < 1.5 * fs_resid,
            "bs='sz' residual {sz_resid:.4} is {:.2}x the bs='fs' residual \
             {fs_resid:.4} on identical sz-class data",
            sz_resid / fs_resid,
        );
    }
}
