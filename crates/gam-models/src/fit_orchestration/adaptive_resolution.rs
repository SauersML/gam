//! Growing a smooth's basis while the evidence certifies the larger one.

use super::*;
use crate::inference::model_payload_builders::standard_fit_comparable_reml_score;
use gam_linalg::matrix::LinearOperator;
use gam_problem::FailureCategory;
use gam_solve::rho_optimizer::{OuterCriterionCertificate, OuterStationarityCertificate};
use gam_terms::smooth::AdaptiveResolution;

/// Grow every formula-default smooth basis while the converged fits' own
/// evidence certifies that the larger basis is better (#1689, #3078, #3331).
///
/// Every open adaptive term proposes the next level of its NESTED refinement
/// chain ([`gam_terms::smooth::refined_adaptive_resolution`]). A refit costs as
/// much as the fit in hand or more, so one is made only when that fit gives a
/// reason for it ([`wants_refinement`]). The refit's REML/LAML evidence decides
/// whether to keep the level, and only through a comparison that is valid:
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
/// together, then alone in formula order. A tensor smooth has several
/// ([`growth_directions`]) and joins no other term. A joint refit is made when
/// one of its terms has a reason to grow, for growth of one can show what
/// another is short of. A term none of whose refinements is certified better or
/// converges, or one of whose realized refinements is not nested, is closed and
/// never proposed again, so the loop terminates.
pub(super) fn finish_adaptive_spatial_fit(
    formula: &str,
    data: &Dataset,
    mut config: FitConfig,
    mut current: FormulaFitResult,
) -> Result<FormulaFitResult, WorkflowError> {
    let mut open: Option<Vec<bool>> = None;
    let mut declined: Vec<String> = Vec::new();
    loop {
        let Some(current_standard) = standard_result(&current) else {
            return Ok(with_declined_refinements(current, &mut declined));
        };
        let open = open.get_or_insert_with(|| {
            current_standard
                .adaptive_bases
                .iter()
                .map(|basis| {
                    basis
                        .as_ref()
                        .is_some_and(gam_terms::smooth::adaptive_refinement_can_nest)
                })
                .collect()
        });
        let refinements = adaptive_refinements(current_standard, data, open)?;
        if refinements.is_empty() {
            return Ok(with_declined_refinements(current, &mut declined));
        }
        // Without a floor under the current criterion there is no honest
        // comparison to make, so the basis stays where it is.
        let current_bounds = fit_criterion_bounds(current_standard)?;
        let Some(current_bounds) = current_bounds.filter(|bounds| bounds.floor.is_finite()) else {
            let kept = |refinement: &AdaptiveRefinement| {
                format!("'{}' at {}", refinement.term_name, refinement.current)
            };
            declined.push(format!(
                "Adaptive resolution: kept {}, because this fit states no error for its criterion \
                 and so cannot be compared with a larger basis. Choose a size with k= to check.",
                refinements.iter().filter(|level| level.last).map(kept).collect::<Vec<_>>().join(", ")
            ));
            return Ok(with_declined_refinements(current, &mut declined));
        };
        let term_count = current_standard.adaptive_bases.len();
        let spare_rank = spare_design_rank(current_standard, data);

        let mut attempts: Vec<Vec<&AdaptiveRefinement>> = Vec::new();
        let single_direction = refinements.iter().filter(|refinement| refinement.only);
        let joint = joint_refinement_prefix(single_direction, spare_rank);
        if joint.len() > 1 {
            attempts.push(joint);
        }
        attempts.extend(refinements.iter().map(|refinement| vec![refinement]));

        let mut accepted = None;
        for attempt in attempts {
            if attempt
                .iter()
                .any(|refinement| !open[refinement.term_index])
            {
                continue;
            }
            if !attempt.iter().any(|refinement| refinement.wanted) {
                log_refinements(&attempt, "not tried, this fit gives no reason to");
                continue;
            }
            let candidate_config = config_with_refinements(&config, term_count, &attempt);
            // A refit that does not converge certifies nothing, which is the
            // same state as one that converges and certifies no criterion gain:
            // the absence of evidence that the larger basis is better. It used
            // to be the one outcome that discarded the incumbent — a converged,
            // certified fit was thrown away because a refinement this loop
            // proposes refused, and the refusal reported the caller's own model
            // as under-resolved (#4529). It now closes the attempt on the same
            // rule as a non-improving refit, records why, and leaves the
            // incumbent standing. Only a refit that breaks the loop's own
            // invariant — a different estimator representation for the same
            // formula — is still an error.
            let candidate = match fit_once(formula, data, &candidate_config) {
                Ok(candidate) => candidate,
                Err(error) => {
                    declined.push(refinement_declined_note(&attempt, &error.to_string()));
                    log_refinements(&attempt, "the refit failed");
                    if let [single] = attempt.as_slice() {
                        open[single.term_index] = !single.last;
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
                    open[term_index] = false;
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
            if improves {
                accepted = Some((candidate_config, candidate));
                break;
            }
            if let [single] = attempt.as_slice() {
                open[single.term_index] = !single.last;
            }
        }
        match accepted {
            Some((candidate_config, candidate)) => {
                config = candidate_config;
                current = candidate;
            }
            None => return Ok(with_declined_refinements(current, &mut declined)),
        }
    }
}

/// Whether the converged `result` itself gives a reason to refit smooth `term`
/// at `proposed`.
///
/// For a one-dimensional B-spline the evidence at both sizes is read from the
/// working model, the other terms held where the fit left them
/// ([`gam_terms::smooth::needed_internal_knots`]). For a tensor smooth the
/// residuals have to follow the columns that `proposed` adds. A term that
/// neither question covers is always worth a refit.
fn wants_refinement(
    result: &StandardFitResult,
    basis: &gam_terms::smooth::SmoothBasisSpec,
    term: usize,
    data: &Dataset,
    proposed: &AdaptiveResolution,
) -> Result<bool, WorkflowError> {
    let next = match proposed {
        AdaptiveResolution::InternalKnots(next) => *next,
        AdaptiveResolution::TensorIntervals(_) => {
            let finer = finer_design(result, basis, term, data, proposed)?;
            let p_value = crate::fit_orchestration::drivers::refinement_lack_of_fit(
                &result.design.design,
                &finer.design,
                &result.fit,
            );
            let level = crate::fit_orchestration::drivers::BASIS_ADEQUACY_NOTE_LEVEL;
            return Ok(p_value.is_none_or(|p_value| p_value < level));
        }
        AdaptiveResolution::Centers(_)
        | AdaptiveResolution::PeriodicBasis(_)
        | AdaptiveResolution::HarmonicDegree(_) => return Ok(true),
    };
    let Some(mode) = result.fit.artifacts.pirls.as_ref() else {
        return Ok(true);
    };
    let columns = result.design.column_layout().smooth_ranges[term].1.clone();
    let mut own = Array1::<f64>::zeros(result.fit.beta.len());
    own.slice_mut(s![columns.clone()]).assign(&result.fit.beta.slice(s![columns]));
    let response =
        result.design.design.apply(&own) + &mode.solveworking_response - &mode.final_eta;
    let working = gam_terms::smooth::WorkingData {
        response: response.view(),
        weights: mode.solveweights.view(),
        // An estimated scale still holds the signal that this basis is too small for, so
        // every size profiles its own. The weights' own estimate is a constant factor.
        scale: (!result.fit.likelihood_scale.wald_scale_is_estimated()).then_some(1.0),
    };
    gam_terms::smooth::needed_internal_knots(basis, data.values.view(), next, &working)
        .map(|needed| needed.is_none_or(|needed| needed == next))
        .map_err(|error| raised_fit_failure(FailureCategory::Invariant, error.to_string()))
}

/// Smooth `term` alone, built at the size `proposed`.
fn finer_design(
    result: &StandardFitResult,
    basis: &gam_terms::smooth::SmoothBasisSpec,
    term: usize,
    data: &Dataset,
    proposed: &AdaptiveResolution,
) -> Result<TermCollectionDesign, WorkflowError> {
    let invariant = |reason: String| raised_fit_failure(FailureCategory::Invariant, reason);
    let values = data.values.view();
    let mut basis = basis.clone();
    gam_terms::smooth::apply_adaptive_resolution(&mut basis, values, proposed, proposed)
        .map_err(invariant)?;
    let finer = TermCollectionSpec {
        linear_terms: Vec::new(),
        random_effect_terms: Vec::new(),
        smooth_terms: vec![gam_terms::smooth::SmoothTermSpec {
            basis,
            joint_null_rotation: None,
            frozen_parametric_residualization: None,
            ..result.resolvedspec.smooth_terms[term].clone()
        }],
        level: result.resolvedspec.level.clone(),
    };
    build_term_collection_design(values, &finer).map_err(|error| invariant(error.to_string()))
}

fn log_refinements(attempt: &[&AdaptiveRefinement], verdict: &str) {
    for AdaptiveRefinement { term_name, current, proposed, .. } in attempt {
        log::debug!("[growth] '{term_name}' {current} -> {proposed}, {verdict}");
    }
}

/// Carry the declined-refinement advisories out on the fit the loop returns.
///
/// The loop holds `current` borrowed while it reasons about the refinements, so
/// the notes are accumulated beside it and attached at the one point the fit
/// leaves the loop. They are advisories rather than informational notes because
/// the basis the caller receives is smaller than the one the engine would have
/// grown, which is the fitted model differing from the request's intent.
fn with_declined_refinements(
    mut current: FormulaFitResult,
    declined: &mut Vec<String>,
) -> FormulaFitResult {
    current.inference_notes.advisories.append(declined);
    current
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
    let mut used = 0usize;
    let mut prefix = Vec::new();
    for refinement in refinements {
        match used.checked_add(refinement.added_width) {
            Some(total) if total <= spare_rank => {
                used = total;
                prefix.push(refinement);
            }
            _ => break,
        }
    }
    prefix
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
        refinements
            .iter()
            .map(|refinement| part(refinement))
            .collect::<Vec<_>>()
            .join(", ")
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
        "A larger basis was tried ({proposals}), but that fit did not converge, so the smaller one is \
         kept. The basis check shows whether it is large enough. The larger fit reported: {reason}"
    )
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct AdaptiveRefinement {
    term_index: usize,
    term_name: String,
    current: AdaptiveResolution,
    proposed: AdaptiveResolution,
    /// Raw coefficients the refinement adds to the design.
    added_width: usize,
    /// Whether the term has no other refinement of `current`.
    only: bool,
    /// Whether the term's other refinements of `current` come before this one.
    last: bool,
    /// Whether the fit at `current` gives a reason to try this one
    /// ([`wants_refinement`]).
    wanted: bool,
}

/// The supports the next level of a term is looked for in, in their order.
///
/// Splitting every interval of a tensor smooth multiplies its coefficients by
/// two for each margin, and a surface is often rough along one covariate only.
/// So each margin is split alone first, the finest one before the others, since
/// it is the one the data have asked for so far. All margins together come last,
/// for a ridge across the covariates, which no margin shows alone. That is the
/// largest refit of all and usually declined.
fn growth_directions(
    current: &AdaptiveResolution,
    support: AdaptiveResolution,
) -> Vec<AdaptiveResolution> {
    use AdaptiveResolution::TensorIntervals;
    let (TensorIntervals(now), TensorIntervals(most)) = (current, &support) else {
        return vec![support];
    };
    let mut margins: Vec<usize> = (0..now.len()).collect();
    margins.sort_by_key(|&margin| std::cmp::Reverse(now[margin]));
    let alone = margins.into_iter().map(|margin| {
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

/// Residual degrees of freedom the design leaves after one for the scale, so
/// every refit keeps `p < n` (a `p >= n` design is not identified by the data,
/// and the REML surface is flat along directions the data never see).
fn spare_design_rank(result: &StandardFitResult, data: &Dataset) -> usize {
    data.values
        .nrows()
        .saturating_sub(1)
        .saturating_sub(result.design.design.ncols())
}

/// The next nested chain level of every `open` adaptive term of the converged
/// `result`, in formula order, in each of its [`growth_directions`]. A term with
/// no identifiable next level is closed.
fn adaptive_refinements(
    result: &StandardFitResult,
    data: &Dataset,
    open: &mut [bool],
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
    let mut refinements = Vec::new();
    for (term_index, basis) in result.adaptive_bases.iter().enumerate() {
        let Some(basis) = basis.as_ref().filter(|_| open[term_index]) else {
            continue;
        };
        let term_name = &result.resolvedspec.smooth_terms[term_index].name;
        let invariant = |what: &str| {
            raised_fit_failure(
                FailureCategory::Invariant,
                format!("adaptive smooth term '{term_name}' {what}"),
            )
        };
        let current = gam_terms::smooth::adaptive_resolution_of(basis)
            .ok_or_else(|| invariant("lost its adaptive provenance"))?;
        let support = gam_terms::smooth::adaptive_resolution_support(basis, values)
            .ok_or_else(|| invariant("references covariates the data does not carry"))?;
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
        let mut levels: Vec<(AdaptiveResolution, usize)> = Vec::new();
        for support in growth_directions(&current, support) {
            let level = chain_proposal(&current, &support, directions, spare_rank, width);
            levels.extend(level.filter(|level| !levels.contains(level)));
        }
        open[term_index] = !levels.is_empty();
        let count = levels.len();
        for (i, (proposed, added_width)) in levels.into_iter().enumerate() {
            refinements.push(AdaptiveRefinement {
                term_index,
                term_name: term_name.clone(),
                current: current.clone(),
                wanted: wants_refinement(result, basis, term_index, data, &proposed)?,
                proposed,
                added_width,
                only: count == 1,
                last: i + 1 == count,
            });
        }
    }
    Ok(refinements)
}

#[cfg(test)]
mod adaptive_spatial_resolution_tests {
    use super::{
        AdaptiveRefinement, AdaptiveResolution, FitConfig, OuterCriterionCertificate,
        OuterStationarityCertificate, adaptive_refinements, chain_proposal, criterion_bounds,
        fit_once, growth_directions, joint_refinement_prefix, standard_result,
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
            added_width,
            only: true,
            last: true,
            wanted: true,
        }
    }

    /// Which refinements a fit of 1,500 rows of `surface` with `noise` at the size
    /// `start` gives a reason for, in the order they would be tried.
    fn wanted(
        formula: &str,
        start: Option<AdaptiveResolution>,
        noise: fn(i32) -> f64,
        surface: fn(f64, f64) -> f64,
    ) -> Vec<bool> {
        let rows = (0..1500).map(|i| {
            let x = (f64::from(i) + 0.5) / 1500.0;
            let z = (0.618_033_988_749_895 * f64::from(i)).fract();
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
        let outcome = fit_once(formula, &data, &config);
        let outcome = outcome.expect("the surface fits");
        let fit = standard_result(&outcome).expect("a standard fit");
        let levels = adaptive_refinements(fit, &data, &mut [true]).expect("a matching term list");
        levels.iter().map(|level| level.wanted).collect()
    }

    /// A refit costs more than the fit in hand, so a smooth whose basis already
    /// carries its curve must not ask for one. A curve that turns more often than
    /// the first basis can follow must.
    #[test]
    fn only_a_curve_the_basis_cannot_follow_asks_for_a_refit() {
        // Faster than any basis compared here can follow.
        let noise = |i: i32| if i % 2 == 0 { 0.3 } else { -0.3 };
        assert_eq!(wanted("y ~ s(x)", None, noise, |x, _| 2.0 * x), [false]);
        assert_eq!(wanted("y ~ s(x)", None, noise, |x, _| (60.0 * x).sin()), [true]);
    }

    /// The same for a tensor smooth, split by split: a wave along `z` asks for a
    /// finer margin of `z` and not of `x`. The question has an answer for a wide
    /// basis too, where a refit takes longest.
    #[test]
    fn only_a_surface_the_tensor_cannot_follow_asks_for_a_refit() {
        let noise = |i: i32| {
            let turns = (0.618_033_988_749_895 * f64::from(i * i)).fract();
            0.3 * (std::f64::consts::TAU * turns).sin()
        };
        for start in [None, Some(AdaptiveResolution::TensorIntervals(vec![16, 16]))] {
            let flat = wanted("y ~ te(x, z)", start, noise, |x, z| x - 0.5 * z);
            assert_eq!(flat, [false; 3]);
        }
        let along_z = wanted("y ~ te(x, z)", None, noise, |x, z| x * (40.0 * z).sin());
        assert_eq!(along_z[..2], [false, true]);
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
    fn a_tensor_grows_its_finest_margin_first_and_all_together_last() {
        use AdaptiveResolution::{InternalKnots, TensorIntervals};
        let current = TensorIntervals(vec![4, 8]);
        let supports = growth_directions(&current, TensorIntervals(vec![99, 99]));
        let levels: Vec<_> = supports
            .iter()
            .filter_map(|support| chain_proposal(&current, support, 0, 1000, width))
            .map(|(level, _)| level)
            .collect();
        assert_eq!(levels, [vec![4, 16], vec![8, 8], vec![8, 16]].map(TensorIntervals));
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
