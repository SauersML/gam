//! Growing a smooth's basis while the evidence certifies the larger one.

use super::*;
use crate::inference::model_payload_builders::standard_fit_comparable_reml_score;
use gam_linalg::matrix::LinearOperator;
use gam_problem::FailureCategory;
use gam_runtime::resource::ResourcePolicy;
use gam_solve::rho_optimizer::{OuterCriterionCertificate, OuterStationarityCertificate};
use gam_terms::smooth::{AdaptiveResolution, NeededSizes, ScoredSize};

/// Grow every formula-default smooth basis while the converged fits' own
/// evidence certifies that the larger basis is better (#1689, #3078, #3331).
///
/// Every open adaptive term proposes a level of its NESTED refinement chain: the size
/// that the working model of the current fit needs ([`needed_sizes`]), but for what all
/// smooths may give up together ([`LOSS_PER_DEGREE_OF_FREEDOM`]). A smooth without a
/// score proposes the next one
/// ([`gam_terms::smooth::refined_adaptive_resolution`]). A tensor smooth
/// proposes the splits whose columns the residuals follow ([`residuals_want`]):
/// a refit takes longer than the fit in hand, and most surfaces need none. The
/// refit's REML/LAML evidence decides whether to keep a size, and only through
/// a comparison that is valid:
///
/// * the two bases are nested with the same unpenalized null space and the
///   same penalty order (checked on the realized, frozen knots and centers,
///   not on the request), so the evidence difference is a Bayes factor between
///   two smoothing priors on nested spaces rather than a difference of two
///   unrelated improper-prior normalizers;
/// * the candidate's ceiling lies below the incumbent's floor
///   ([`CriterionBounds`]); a difference inside their errors is not evidence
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
/// twenty. A tensor smooth has several refinements ([`growth_directions`]) and
/// joins no other term: its margins are compared with each other, and the one
/// with the best criterion is split. A smooth none of whose refinements is
/// certified better or converges, or one of whose realized refinements is not
/// nested, is closed and never proposed again; the levels of a `by=` factor
/// that do nest are proposed again without the one that doesn't. A number of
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
    let most_centers: Vec<usize> = standard_result(&current).map_or_else(Vec::new, |first| {
        let start = |basis: &_| gam_terms::smooth::adaptive_resolution_of(basis)?.scalar();
        let starts = first.adaptive_bases.iter().map(|basis| basis.as_ref().and_then(start));
        starts.map(|start| most_grown_centers(data.values.nrows(), start.unwrap_or(0))).collect()
    });
    let mut notes = FitNotes::default();
    let mut smaller: Vec<(FitConfig, FormulaFitResult)> = Vec::new();
    loop {
        if standard_result(&current).is_some_and(grows_by_degree) {
            current.check_bases(data);
        }
        let sizes = (&mut open[..], &most_centers[..]);
        let larger = certified_refinement(formula, data, &config, &current, sizes, &mut notes)?;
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
                ..config.clone()
            };
            fit_once(formula, data, &complete)
        }
        _ => Ok(evidence),
    }
}

/// The next size of `current` whose evidence is certified better, with the
/// configuration that fits it, or `None` where growth ends. A term is `open` to
/// numbers of knots below its entry, and closed at zero.
fn certified_refinement(
    formula: &str,
    data: &Dataset,
    config: &FitConfig,
    current: &FormulaFitResult,
    (open, most_centers): (&mut [usize], &[usize]),
    notes: &mut FitNotes,
) -> Result<Option<(FitConfig, FormulaFitResult)>, WorkflowError> {
    let Some(current_standard) = standard_result(current) else {
        return Ok(None);
    };
    let mut refinements =
        adaptive_refinements(current_standard, data, open, most_centers, &mut notes.advisories)?;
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
            refinements.iter().filter(|level| level.last).map(kept).collect::<Vec<_>>().join(", ")
        ));
        return Ok(None);
    };
    let term_count = current_standard.adaptive_bases.len();
    let spare_rank = spare_design_rank(current_standard, data);

    while !refinements.is_empty() {
        let smooths = refined_smooths(&refinements, spare_rank, |term_index| {
            &current_standard.resolvedspec.smooth_terms[term_index].basis
        });
        let single_direction = refinements.iter().filter(|refinement| refinement.only);
        let joint = joint_refinement_prefix(single_direction, spare_rank);
        let first = smooths.iter().find(|smooth| smooth[0].only).map_or(0, Vec::len);
        let joint = (joint.len() > first).then_some((joint, false));
        let smooths = smooths.into_iter().map(|smooth| (smooth, true));

        let mut best: Option<Larger> = None;
        for (attempt, one_smooth) in joint.into_iter().chain(smooths) {
            // Only the other margins of the same tensor compete with a gain in hand.
            if best.as_ref().is_some_and(|best| !best.competes_with(&attempt)) {
                break;
            }
            if attempt
                .iter()
                .any(|refinement| open[refinement.term_index] == 0)
            {
                continue;
            }
            let candidate_config = FitConfig {
                start_log_strengths: refit_start(current_standard, &attempt),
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
            // Evidence is compared only between truly nested bases. A realized
            // refinement that is not nested (farthest-point tie orbits capped
            // differently, a knot that moved) is never compared, and its terms
            // are closed: there is no valid evidence statement about them.
            let not_nested =
                non_nested_refinements(current_standard, candidate_standard, &attempt)?;
            if !not_nested.is_empty() {
                for term_index in not_nested {
                    open[term_index] = 0;
                }
                continue;
            }
            let ceiling = fit_criterion_bounds(candidate_standard)?.map(|bounds| bounds.ceiling);
            let improves = ceiling.is_some_and(|ceiling| ceiling < current_bounds.floor);
            let verdict = format!(
                "{} -> {} columns, criterion at least {} -> at most {ceiling:?}: {}",
                current_standard.design.design.ncols(),
                candidate_standard.design.design.ncols(),
                current_bounds.floor,
                if improves { "certified better" } else { "not better" },
            );
            log_refinements(&attempt, &verdict);
            if let Some(ceiling) = ceiling.filter(|_| improves) {
                if best.as_ref().is_none_or(|best| ceiling < best.ceiling) {
                    let one_margin = match attempt.as_slice() {
                        [single] if !single.last => Some(single.term_index),
                        _ => None,
                    };
                    let fit = (candidate_config, candidate);
                    best = Some(Larger { ceiling, one_margin, fit });
                }
            } else if one_smooth {
                attempt.iter().for_each(|level| open[level.term_index] = level.sizes_left());
            }
        }
        if let Some(best) = best {
            return Ok(Some(best.fit));
        }
        let notes = &mut notes.advisories;
        refinements = adaptive_refinements(current_standard, data, open, most_centers, notes)?;
    }
    Ok(None)
}

/// A refinement certified better than the current fit.
struct Larger {
    ceiling: f64,
    /// The tensor term it splits one of several margins of.
    one_margin: Option<usize>,
    fit: (FitConfig, FormulaFitResult),
}

impl Larger {
    /// Whether `attempt` splits another single margin of the same tensor.
    fn competes_with(&self, attempt: &[&AdaptiveRefinement]) -> bool {
        matches!(attempt, [single] if self.one_margin == Some(single.term_index)
            && !single.splits_several_margins())
    }
}

/// The design of the level and of smooth `term` with this `basis` at `size`, without the model's
/// other terms. `None` where the data do not carry it.
fn smooth_alone(
    result: &StandardFitResult,
    basis: &gam_terms::smooth::SmoothBasisSpec,
    term: usize,
    data: &Dataset,
    size: &AdaptiveResolution,
) -> Option<gam_terms::smooth::TermCollectionDesign> {
    let values = data.values.view();
    let mut basis = basis.clone();
    gam_terms::smooth::apply_adaptive_resolution(&mut basis, values, size, size).ok()?;
    let alone = TermCollectionSpec {
        linear_terms: Vec::new(),
        random_effect_terms: Vec::new(),
        smooth_terms: vec![gam_terms::smooth::SmoothTermSpec {
            basis,
            frozen_parametric_residualization: None,
            ..result.resolvedspec.smooth_terms[term].clone()
        }],
        level: result.resolvedspec.level.clone(),
    };
    gam_terms::smooth::build_term_collection_design(values, &alone).ok()
}

/// Whether the converged `result` gives a reason to refit smooth `term` at `proposed`: for a
/// tensor smooth its residuals have to follow the columns that `proposed` adds, or leave no
/// test. No such question is asked for a smooth of another kind that has no score
/// ([`needed_sizes`]), nor of a basis that cannot be built: the refit then says why and `result`
/// stands.
fn residuals_want(
    result: &StandardFitResult,
    basis: &gam_terms::smooth::SmoothBasisSpec,
    term: usize,
    data: &Dataset,
    proposed: &AdaptiveResolution,
) -> bool {
    let AdaptiveResolution::TensorIntervals(_) = proposed else {
        return true;
    };
    let Some(finer) = smooth_alone(result, basis, term, data, proposed) else {
        return true;
    };
    let p_value = crate::fit_orchestration::drivers::refinement_lack_of_fit(
        &result.design.design,
        &finer.design,
        &result.fit,
    );
    let level = crate::fit_orchestration::drivers::BASIS_ADEQUACY_NOTE_LEVEL;
    p_value.is_none_or(|p_value| p_value < level)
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

fn working_data<'a>(
    result: &'a StandardFitResult,
    response: &'a Array1<f64>,
) -> Option<gam_terms::smooth::WorkingData<'a>> {
    Some(gam_terms::smooth::WorkingData {
        response: response.view(),
        weights: result.working_weights()?,
        scale: working_scale(result),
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

/// The most internal knots that a B-spline without a size of its own grows to. A refit takes time
/// in proportion to the cube of the columns, and on even knots a skewed covariate asks for hundreds
/// that lie where hardly any row is. A basis that starts with more keeps them, `k=` sets any
/// number, and the basis check says where the residuals still follow finer columns.
const MOST_GROWN_KNOTS: usize = 287;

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

/// The most work, rows times the square of the columns, up to which every size is looked at. It is
/// under a tenth of a second. A periodic smooth starts with 11 columns in 1,000 rows, and a wave
/// with 40 periods shows nothing of itself in 22 or 44.
const WORK_OF_ANY_LOOK: f64 = 1e8;

/// The most work, rows times the square of the columns, that a second look ahead may take. It is
/// under a second on four cores. Larger tables look one size ahead: 50,000 rows with 432 centers
/// take five times as long, and most smooths need no larger size at all.
const WORK_OF_A_SECOND_LOOK: f64 = 2e9;

/// How many sizes in a row a table with `rows` may score without a gain, `next` being the last.
fn sizes_looked_ahead(rows: usize, next: &AdaptiveResolution) -> usize {
    let columns = next.scalar().map_or(f64::INFINITY, |columns| columns as f64);
    match rows as f64 * columns * columns {
        work if work <= WORK_OF_ANY_LOOK => usize::MAX,
        work if work <= WORK_OF_A_SECOND_LOOK => SIZES_LOOKED_AHEAD,
        _ => 1,
    }
}

/// Whether the `scores` of a smooth's sizes so far, from its first one up, leave a reason to score
/// the next, `ahead` of the first one at most. A gain that the fit may give up
/// ([`LOSS_PER_DEGREE_OF_FREEDOM`]) is none, because a score takes up to eight times as long as
/// that of the size before it.
fn asks_for_a_larger_size(scores: &[gam_terms::smooth::SmoothScore], ahead: usize) -> bool {
    let mut better = 0;
    for (size, score) in scores.iter().enumerate() {
        let last = &scores[better];
        if score.value < last.value - LOSS_PER_DEGREE_OF_FREEDOM * last.edf {
            better = size;
        }
    }
    scores.len() <= better + if better == 0 { ahead } else { 1 }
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
    alone: impl Fn(&AdaptiveResolution) -> Option<gam_terms::smooth::TermCollectionDesign>,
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
    let rows = data.values.nrows();
    while let Some(size) =
        next.filter(|next| asks_for_a_larger_size(&scores, sizes_looked_ahead(rows, next)))
    {
        let score = match alone(&size) {
            Some(design) => gam_terms::smooth::smooth_score(&design, working)?,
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
        // Its residual is not the criterion's slope.
        (None, OuterStationarityCertificate::FixedPoint { .. }) => f64::INFINITY,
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
/// together, unless the design's residual rank does not hold them all at once, and each
/// of several refinements of a term alone.
fn refined_smooths<'a>(
    refinements: &'a [AdaptiveRefinement],
    spare_rank: usize,
    basis: impl Fn(usize) -> &'a gam_terms::smooth::SmoothBasisSpec,
) -> Vec<Vec<&'a AdaptiveRefinement>> {
    refinements
        .chunk_by(|a, b| {
            a.only
                && b.only
                && gam_terms::smooth::levels_of_one_smooth(basis(a.term_index), basis(b.term_index))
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
    /// Whether the term proposes no other refinement of `current`.
    only: bool,
    /// Whether the term's other refinements of `current` come before this one.
    last: bool,
}

impl AdaptiveRefinement {
    /// What its term stays open to once a refit of its smooth declined it.
    fn sizes_left(&self) -> usize {
        match self.proposed.scalar() {
            Some(size) => size,
            None if self.last => 0,
            None => usize::MAX,
        }
    }

    fn splits_several_margins(&self) -> bool {
        use AdaptiveResolution::TensorIntervals;
        let (TensorIntervals(from), TensorIntervals(to)) = (&self.current, &self.proposed) else {
            return false;
        };
        from.iter().zip(to).filter(|(from, to)| to > from).count() > 1
    }
}

/// The supports the next level of a term is looked for in, in their order.
///
/// Splitting every interval of a tensor smooth multiplies its coefficients by
/// two for each margin, and a surface is often rough along one covariate only.
/// So each margin is split alone first. All margins together come last, for a
/// ridge across the covariates, which no margin shows alone.
fn growth_directions(
    current: &AdaptiveResolution,
    support: AdaptiveResolution,
) -> Vec<AdaptiveResolution> {
    use AdaptiveResolution::TensorIntervals;
    let (TensorIntervals(now), TensorIntervals(most)) = (current, &support) else {
        return vec![support];
    };
    let alone = (0..now.len()).map(|margin| {
        let mut bounds = now.clone();
        bounds[margin] = most[margin];
        TensorIntervals(bounds)
    });
    alone.chain([support.clone()]).collect()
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
    let bytes = ResourcePolicy::default_library().max_single_materialization_bytes;
    (bytes / size_of::<f64>()).isqrt()
}

/// The most work ([`work_of_a_fit`]) for which a smooth without a size of its own grows. It takes
/// about ten seconds on four cores, whatever the shape of the table: 520 centers in 2,000 rows, 350
/// in 50,000, 200 in 200,000. Every smooth may still take the first step up from its start, which
/// grows with the rows, and `k=` sets any number. A wave with twelve periods around a sphere needs
/// 512 in 3,000 rows: 256 show nothing of it.
const WORK_OF_THE_LARGEST_GROWTH: f64 = 9e9;

/// The operations of a fit with `centers` dense columns, up to one common factor: `n·k²` for their
/// products, and `k³` at each strength that the search visits. Fits of a sphere with 200 and 400
/// centers in 2,000 rows and of a surface with 108 to 432 in 50,000 put the weight of the second
/// near sixty.
fn work_of_a_fit(rows: usize, centers: usize) -> f64 {
    let (rows, centers) = (rows as f64, centers as f64);
    centers * centers * (rows + 60.0 * centers)
}

/// The most centers that a smooth which starts with `start` grows to in a table with `rows`.
fn most_grown_centers(rows: usize, start: usize) -> usize {
    let affordable = |&centers: &usize| work_of_a_fit(rows, centers) <= WORK_OF_THE_LARGEST_GROWTH;
    let most = (1..).take_while(affordable).last().unwrap_or(0);
    most.max(gam_terms::basis::refined_num_centers(start))
}

/// The next nested chain level of every `open` adaptive term of the converged
/// `result`, in formula order, in each of its [`growth_directions`] that the fit
/// gives a reason for. A term with no identifiable next level is closed; one that
/// needs none stays open, and one on centers grows to its `most_centers` at most. The B-splines
/// that are sized by their evidence share one allowance ([`LOSS_PER_DEGREE_OF_FREEDOM`]). `notes`
/// says where this machine's memory ends the sizes compared, and where a size is not certified.
fn adaptive_refinements(
    result: &StandardFitResult,
    data: &Dataset,
    open: &mut [usize],
    most_centers: &[usize],
    notes: &mut Vec<String>,
) -> Result<Vec<AdaptiveRefinement>, WorkflowError> {
    let term_count = result.resolvedspec.smooth_terms.len();
    if result.adaptive_bases.len() != term_count
        || result.design.smooth.terms.len() != term_count
        || open.len() != term_count
        || most_centers.len() != term_count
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
    for (term_index, basis) in result.adaptive_bases.iter().enumerate() {
        let Some(basis) = basis.as_ref().filter(|_| open[term_index] > 0) else {
            continue;
        };
        let term_name = &result.resolvedspec.smooth_terms[term_index].name;
        let invariant = |what: &str| {
            raised_fit_failure(
                FailureCategory::Invariant,
                format!("adaptive smooth term '{term_name}' {what}"),
            )
        };
        let partial = partial_response(result, term_index);
        let working = partial.as_ref().and_then(|(response, _)| working_data(result, response));
        // Without noise a larger basis is better for ever, and nobody sees the difference.
        if let (Some(working), Some((_, misfit))) = (&working, &partial)
            && working.is_met_by(*misfit)
        {
            continue;
        }
        let current = gam_terms::smooth::adaptive_resolution_of(basis)
            .ok_or_else(|| invariant("lost its adaptive provenance"))?;
        let support = gam_terms::smooth::adaptive_resolution_support(basis, values)
            .ok_or_else(|| invariant("references covariates the data does not carry"))?;
        let mut support = support.at_most(open[term_index] - 1);
        if let AdaptiveResolution::Centers(_) = current {
            let grown = |support: &AdaptiveResolution| {
                gam_terms::smooth::refined_adaptive_resolution(&current, support).exceeds(&current)
            };
            let within_reach = support.clone().at_most(most_centers[term_index]);
            if grown(&support) && !grown(&within_reach) {
                let note = format!(
                    "Adaptive resolution: '{term_name}' has {current}, and a smooth without a size \
                     of its own grows no further. Larger sizes were not compared; k= sets one."
                );
                if !notes.contains(&note) {
                    notes.push(note);
                }
            }
            support = within_reach;
            // Its score would only say what the other smooths may give up.
            if !grown(&support) && result.adaptive_bases.iter().flatten().count() == 1 {
                continue;
            }
        }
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
            (AdaptiveResolution::InternalKnots(now), AdaptiveResolution::InternalKnots(most)) => {
                // A knot adds a coefficient to the curve of every group of an `fs` smooth.
                let more = width(&AdaptiveResolution::InternalKnots(now + 1));
                let each = more.saturating_sub(width(&current)).max(1);
                let most = *most.min(&(now + spare_rank / each));
                AdaptiveResolution::InternalKnots(most.min(MOST_GROWN_KNOTS.max(*now)))
            }
            _ => support.clone(),
        };
        let mut levels: Vec<(AdaptiveResolution, usize)> = Vec::new();
        let alone = |size: &AdaptiveResolution| smooth_alone(result, basis, term_index, data, size);
        let larger = |size: &AdaptiveResolution| {
            let spare = (spare_rank + width(&current)).saturating_sub(width(size));
            chain_proposal(size, &support, directions, spare, width).map(|(size, _)| size)
        };
        let compared = working.as_ref().map_or(Ok(None), |working| {
            needed_sizes(basis, data, &limit, working, alone, larger)
        });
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
            if let Some(proposed) = most.filter(|most| most.exceeds(&current)) {
                log::debug!("[growth] '{term_name}' {current}, evidence given up: {sizes:?}");
                places.push(refinements.len());
                choices.push(sizes);
                let added_width = added(&proposed);
                levels.push((proposed, added_width));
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
            for support in growth_directions(&current, support) {
                let level = chain_proposal(&current, &support, directions, spare_rank, width);
                levels.extend(level.filter(|level| !levels.contains(level)));
            }
            if levels.is_empty() {
                open[term_index] = 0;
            }
            levels.retain(|(level, _)| residuals_want(result, basis, term_index, data, level));
        }
        let count = levels.len();
        let numbered = levels.into_iter().enumerate();
        refinements.extend(numbered.map(|(i, (proposed, added_width))| AdaptiveRefinement {
            term_index,
            term_name: term_name.clone(),
            current: current.clone(),
            proposed,
            log_strength,
            added_width,
            only: count == 1,
            last: i + 1 == count,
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
    refinements.retain(|refinement| refinement.proposed.exceeds(&refinement.current));
    Ok(refinements)
}

#[cfg(test)]
mod adaptive_spatial_resolution_tests {
    use super::{
        AdaptiveRefinement, AdaptiveResolution, Dataset, FitConfig, FormulaFitResult,
        OuterCriterionCertificate, OuterStationarityCertificate, ScoredSize, StandardFitResult,
        adaptive_refinements, asks_for_a_larger_size, chain_proposal, complete_fit,
        criterion_bounds, fit_once, growth_directions, joint_refinement_prefix, most_grown_centers,
        partial_response, refit_start, sizes_looked_ahead, sizes_within, smooth_alone,
        standard_result, working_data, working_scale, SIZES_LOOKED_AHEAD,
    };
    use csv::StringRecord;
    use gam_solve::rho_optimizer::{CriterionErrorBound, CurvatureEvidence};

    fn width(resolution: &AdaptiveResolution) -> usize {
        match resolution {
            AdaptiveResolution::InternalKnots(k) => k + 4,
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
            only: true,
            last: true,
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
            let found =
                adaptive_refinements(fit, &data, &mut [open], &[usize::MAX], &mut Vec::new());
            found.expect("a matching term list").pop()
        };
        let knots = |resolution: &AdaptiveResolution| match resolution {
            AdaptiveResolution::InternalKnots(knots) => *knots,
            _ => 0,
        };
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
            let asks = |size: &usize| asks_for_a_larger_size(&scores[..*size], SIZES_LOOKED_AHEAD);
            (0..scores.len()).take_while(asks).count()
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
        // A second look is for tables where it is cheap.
        let ahead = |rows, centers| sizes_looked_ahead(rows, &AdaptiveResolution::Centers(centers));
        assert_eq!([ahead(3_000, 512), ahead(50_000, 216), ahead(50_000, 432)], [2, 1, 1]);
        assert_eq!([ahead(1_000, 176), ahead(3_000, 128)], [usize::MAX; 2]);
    }

    /// A small table follows a fine wave on a sphere, which needs 512 centers. A large one stops
    /// before a fit takes minutes, and a few thousand rows more never allow more centers.
    #[test]
    fn a_smooth_grows_as_far_as_one_fit_is_affordable() {
        let most = [2_000, 3_000, 20_000, 50_000, 200_000, 1_000_000];
        let most = most.map(|rows| most_grown_centers(rows, 10));
        assert!(most.is_sorted_by(|a, b| a > b), "{most:?}");
        assert!((512..896).contains(&most[1]) && most[0] < 896, "{most:?}");
        assert!((216..432).contains(&most[3]), "{most:?}");
        // The start grows with the rows, and the first step up from it is always open.
        assert_eq!([100_000, 1_000_000].map(|rows| most_grown_centers(rows, 143)), [286, 286]);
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

    /// The sizes that such a fit gives a reason for, in the order they would be tried.
    fn wanted(
        formula: &str,
        start: Option<AdaptiveResolution>,
        noise: fn(f64) -> f64,
        surface: fn(f64, f64) -> f64,
    ) -> Vec<AdaptiveResolution> {
        let (data, outcome) = fitted(formula, start, noise, surface);
        let fit = standard_result(&outcome).expect("a standard fit");
        let levels =
            adaptive_refinements(fit, &data, &mut [usize::MAX], &[usize::MAX], &mut Vec::new())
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
            let design = smooth_alone(fit, basis, 0, &data, &size.resolution).expect("a design");
            let score = gam_terms::smooth::smooth_score(&design, &working).expect("finite rows");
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
        let found =
            adaptive_refinements(fit, &data, &mut [usize::MAX], &[usize::MAX], &mut Vec::new());
        let found = found.expect("a matching term list");
        let [refinement] = found.as_slice() else { panic!("{found:?}") };
        let size = refinement.proposed.scalar();
        assert!(size.is_some_and(|size| (27..=111).contains(&size)), "{size:?}");
        let strength = refinement.log_strength.expect("a score");
        let start = refit_start(fit, &[refinement]).expect("strengths");
        assert_eq!((start.len(), start[0]), (3, strength), "{start:?}");
        assert!(start[1..].iter().all(|&spread| spread != strength), "{start:?}");
    }

    /// 1,500 rows of `y` and `x` around `waves` periods, with about four times the variance of a
    /// Poisson law, and with weights of one to three where `weighted`.
    fn scattered_counts(waves: f64, weighted: bool) -> impl Iterator<Item = [f64; 3]> {
        (0..1500).map(move |i| {
            let x = (f64::from(i) + 0.5) / 1500.0;
            let mean = (1.5 + (std::f64::consts::TAU * waves * x).sin()).exp();
            let turn = (0.618_033_988_749_895 * f64::from(i * i)).fract();
            let weight = if weighted { f64::from(1 + i % 3) } else { 1.0 };
            [(mean * 3.0 * turn * turn).round(), x, weight]
        })
    }

    fn fit_counts(
        rows: impl Iterator<Item = [f64; 3]>,
        knots: Option<usize>,
    ) -> (Dataset, FormulaFitResult) {
        let rows = rows.map(|row| StringRecord::from(row.map(|v| v.to_string()).to_vec()));
        let headers = ["y", "x", "weight"].map(String::from).to_vec();
        let data = gam_data::encode_recordswith_inferred_schema(headers, rows.collect())
            .expect("encode the counts");
        let config = FitConfig {
            family: Some("poisson".to_string()),
            weight_column: Some("weight".to_string()),
            adaptive_resolution: Some(vec![knots.map(AdaptiveResolution::InternalKnots)]),
            evidence_only: true,
            ..FitConfig::default()
        };
        let outcome = fit_once("y ~ s(x)", &data, &config).expect("the counts fit");
        (data, outcome)
    }

    /// The size that a fit of one smooth asks for.
    fn asked_size(data: &Dataset, outcome: &FormulaFitResult) -> Option<usize> {
        let fit = standard_result(outcome).expect("a standard fit");
        let found =
            adaptive_refinements(fit, data, &mut [usize::MAX], &[usize::MAX], &mut Vec::new());
        let found = found.expect("a matching term list");
        found.first().and_then(|refinement| refinement.proposed.scalar())
    }

    /// Counts that vary more than a Poisson law says ask for no larger basis, and a wave that the
    /// first one misses still gets the size that carries it.
    #[test]
    fn extra_variance_of_counts_asks_for_no_refit() {
        let asked = |waves: f64| {
            let (data, outcome) = fit_counts(scattered_counts(waves, false), None);
            asked_size(&data, &outcome)
        };
        assert_eq!(asked(1.0), None);
        let size = asked(12.0);
        assert!(size.is_some_and(|size| (20..=140).contains(&size)), "{size:?}");
    }

    /// A fit with a bounded slope keeps its rows elsewhere. Its smooth is sized by them as any
    /// other is: a slow wave asks for no refit, and a fast one for the size that carries it.
    #[test]
    fn a_smooth_beside_a_bounded_slope_is_sized_by_its_rows() {
        let asked = |family: &str, waves: f64| {
            let rows = (0..1500).map(|i| {
                let x = (f64::from(i) + 0.5) / 1500.0;
                let z = (0.754_877_666_246_693 * f64::from(i)).fract();
                let turn = (0.618_033_988_749_895 * f64::from(i * i)).fract();
                let eta = (std::f64::consts::TAU * waves * x).sin() + 0.5 * z;
                let y = match family {
                    "gaussian" => eta + turn - 0.5,
                    _ => ((1.5 + eta).exp() * 3.0 * turn * turn).round(),
                };
                StringRecord::from([y, x, z].map(|value| value.to_string()).to_vec())
            });
            let headers = ["y", "x", "z"].map(String::from).to_vec();
            let data = gam_data::encode_recordswith_inferred_schema(headers, rows.collect())
                .expect("encode the rows");
            let config = FitConfig {
                family: Some(family.to_string()),
                adaptive_resolution: Some(Vec::new()),
                evidence_only: true,
                ..FitConfig::default()
            };
            let outcome = fit_once("y ~ bounded(z, min=0, max=1) + s(x)", &data, &config);
            asked_size(&data, &outcome.expect("the rows fit"))
        };
        for family in ["gaussian", "poisson"] {
            assert_eq!(asked(family, 1.0), None, "{family}");
            let size = asked(family, 12.0);
            assert!(size.is_some_and(|size| (20..=140).contains(&size)), "{family}: {size:?}");
        }
    }

    /// The scale of 1,500 shares out of ten trials that `response` draws from their mean and a
    /// number between zero and one, and the size that a smooth of `waves` periods asks for.
    fn shares(
        waves: f64,
        response: fn(f64, f64) -> f64,
    ) -> (gam_terms::smooth::Scale, Option<usize>) {
        let rows = (0..1500).map(|i| {
            let x = (f64::from(i) + 0.5) / 1500.0;
            let mean = (1.0 + (-(std::f64::consts::TAU * waves * x).sin()).exp()).recip();
            let turn = (0.618_033_988_749_895 * f64::from(i * i)).fract();
            let row = [response(mean, turn), x, 10.0];
            StringRecord::from(row.map(|value| value.to_string()).to_vec())
        });
        let headers = ["y", "x", "trials"].map(String::from).to_vec();
        let data = gam_data::encode_recordswith_inferred_schema(headers, rows.collect())
            .expect("encode the shares");
        let config = FitConfig {
            family: Some("binomial".to_string()),
            weight_column: Some("trials".to_string()),
            adaptive_resolution: Some(Vec::new()),
            evidence_only: true,
            ..FitConfig::default()
        };
        let outcome = fit_once("y ~ s(x)", &data, &config).expect("the shares fit");
        let scale = working_scale(standard_result(&outcome).expect("a standard fit"));
        (scale, asked_size(&data, &outcome))
    }

    /// Shares with about eight times the variance of a binomial law ask for no larger basis
    /// either. Yes/no rows say nothing of their variance, whatever their weights are.
    #[test]
    fn extra_variance_of_shares_asks_for_no_refit() {
        use gam_terms::smooth::Scale;
        let scattered = |mean: f64, turn: f64| {
            if turn < 0.8 * mean {
                1.0
            } else if turn < 1.2 * mean {
                0.5
            } else {
                0.0
            }
        };
        assert_eq!(shares(1.0, scattered), (Scale::between(1.0, 10.0), None));
        let (_, size) = shares(12.0, scattered);
        assert!(size.is_some_and(|size| (20..=140).contains(&size)), "{size:?}");
        let (scale, _) = shares(1.0, |mean, turn| f64::from(u8::from(turn < mean)));
        assert_eq!(scale, Scale::known(1.0));
    }

    /// The weight of a count says how often its row was seen, so a table with weights and the
    /// same rows written out get the same fit and ask for the same larger basis.
    #[test]
    fn counts_with_weights_are_their_rows_written_out() {
        let written_out = scattered_counts(12.0, true)
            .flat_map(|[y, x, weight]| std::iter::repeat_n([y, x, 1.0], weight as usize));
        let seen = |(data, outcome): (Dataset, FormulaFitResult)| {
            let fit = standard_result(&outcome).expect("a standard fit");
            let (response, _) = partial_response(fit, 0).expect("a working response");
            let working = working_data(fit, &response).expect("working data");
            let basis = fit.adaptive_bases[0].as_ref().expect("a smooth of its own size");
            let needed =
                gam_terms::smooth::needed_internal_knots(basis, data.values.view(), 79, &working);
            let sizes = needed.expect("a valid basis").expect("an open B-spline").sizes;
            (fit.fit.deviance, asked_size(&data, &outcome), sizes)
        };
        let (deviance, asked, sizes) = seen(fit_counts(scattered_counts(12.0, true), Some(9)));
        let (again, asked_again, copies) = seen(fit_counts(written_out, Some(9)));
        assert!((deviance / again - 1.0).abs() < 1e-5, "{deviance} and {again}");
        assert!(asked.is_some_and(|size| size > 9), "{asked:?}");
        assert_eq!(asked, asked_again);
        assert_eq!(sizes.len(), copies.len(), "{sizes:?} and {copies:?}");
        for (size, copy) in sizes.iter().zip(&copies) {
            assert_eq!(size.resolution, copy.resolution);
            assert!((size.loss - copy.loss).abs() < 0.01 * (1.0 + copy.loss), "{size:?} {copy:?}");
        }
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
            let found =
                adaptive_refinements(fit, &data, &mut [usize::MAX], &[usize::MAX], &mut Vec::new());
            let found = found.expect("a matching term list");
            found.first().and_then(|refinement| refinement.proposed.scalar())
        };
        assert_eq!(asked(1.0), None);
        let size = asked(12.0);
        assert!(size.is_some_and(|size| (20..=140).contains(&size)), "{size:?}");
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
            let design = smooth_alone(fit, basis, 0, &data, &size).expect("a design");
            let score = gam_terms::smooth::smooth_score(&design, &working).expect("finite rows");
            assert_eq!(score.is_some(), scored, "{method}: {score:?}");
        }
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
        // Two sizes in a row show nothing of this one.
        let faster = |x: f64, _: f64| (std::f64::consts::TAU * 40.0 * x).sin();
        let sizes = wanted("y ~ cyclic(x, period=1, origin=0)", None, noise, faster);
        let size = sizes.first().and_then(|size| size.scalar());
        assert!(size.is_some_and(|size| (80..=400).contains(&size)), "{size:?}");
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
    /// surface must not ask for one, and a wave along `z` asks for a finer margin of `z` and not
    /// of `x`. The question has an answer for a wide basis too, where a refit takes longest.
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
        let AdaptiveResolution::TensorIntervals(first) = &along_z[0] else {
            panic!("a tensor proposes intervals, not {:?}", along_z[0]);
        };
        assert!(first[1] > first[0], "the first split is along z: {first:?}");
        let along_x_only = |level: &AdaptiveResolution| match level {
            AdaptiveResolution::TensorIntervals(m) => m[0] > m[1],
            _ => false,
        };
        assert!(!along_z.iter().any(along_x_only), "{along_z:?}");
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

    #[test]
    fn a_tensor_splits_each_margin_alone_and_all_together_last() {
        use AdaptiveResolution::{InternalKnots, TensorIntervals};
        let current = TensorIntervals(vec![4, 8]);
        let supports = growth_directions(&current, TensorIntervals(vec![99, 99]));
        let levels: Vec<_> = supports
            .iter()
            .filter_map(|support| chain_proposal(&current, support, 0, 1000, width))
            .map(|(level, _)| level)
            .collect();
        assert_eq!(levels, [vec![8, 8], vec![4, 16], vec![8, 16]].map(TensorIntervals));
        let one = growth_directions(&InternalKnots(8), InternalKnots(99));
        assert_eq!(one, [InternalKnots(99)]);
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
