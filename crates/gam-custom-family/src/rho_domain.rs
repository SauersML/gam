//! The interval of log smoothing strengths on which each penalized term is resolvable
//! against its own design curvature (#2812).

use super::*;

pub(crate) use gam_solve::estimate::rho_domain::penalty_range_gammas_from_gram;
use gam_solve::estimate::rho_domain::resolvability_interval;

/// The ρ at which one penalized term is switched off to the gradient's resolution —
/// the upper edge of its resolvability interval — for a caller that seeds a
/// term at its null space (the constant-scale AFT time warp). `None` when the
/// term carries no data curvature against its penalty.
pub fn penalized_term_switch_off_rho(design: &DesignMatrix, penalty: &Array2<f64>) -> Option<f64> {
    let p = design.ncols();
    if p == 0 || penalty.nrows() != p || penalty.ncols() != p {
        return None;
    }
    let x = design.to_dense();
    let gram = x.t().dot(&x);
    let gammas = penalty_range_gammas_from_gram(&gram, penalty)?;
    resolvability_interval(&gammas).map(|(_, upper)| upper.min(gam_problem::LOG_STRENGTH_MAX))
}

/// The blocks at the coefficients they start from, and what the family finds there.
fn evaluation_at_start<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
) -> Result<(Vec<ParameterBlockState>, FamilyEvaluation), CustomFamilyError> {
    let mut states = buildblock_states(family, specs)?;
    refresh_all_block_etas(family, specs, &mut states)?;
    seat_inner_start_inside_constraints(family, specs, &mut states)?;
    let evaluation = family.evaluate(&states).map_err(CustomFamilyError::trial_point)?;
    Ok((states, evaluation))
}

/// The weighted regression on the design of block `block` that the block's next step solves from the
/// coefficients the blocks start from: its response and its weights. `None` where the step is no such
/// regression: the block's curvature is not that of single rows, or a row has a score without
/// curvature.
pub fn working_regression_at_start<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    block: usize,
) -> Result<Option<[Array1<f64>; 2]>, CustomFamilyError> {
    let (states, evaluation) = evaluation_at_start(family, specs)?;
    let (mut response, weights) = match &evaluation.blockworking_sets[block] {
        BlockWorkingSet::Diagonal { working_response, working_weights } => {
            (working_response.clone(), working_weights)
        }
        BlockWorkingSet::NaturalDiagonal { score, observed_curvature } => {
            if score.iter().zip(observed_curvature).any(|(&s, &c)| c == 0.0 && s != 0.0) {
                return Ok(None);
            }
            (&states[block].eta + &(score / observed_curvature), observed_curvature)
        }
        BlockWorkingSet::ExactNewton { .. } => return Ok(None),
    };
    response -= &specs[block].offset;
    // The response of a row without weight is arbitrary, and 0/0 above.
    response.zip_mut_with(weights, |response, &weight| {
        if weight == 0.0 {
            *response = 0.0;
        }
    });
    Ok(Some([response, weights.clone()]))
}

/// For each penalty of block `block`, the log strength at which it weighs as much as the data do over
/// the columns it acts on, read at the coefficients the blocks start from. `None` for a penalty whose
/// columns carry no curvature there.
pub fn balanced_block_start<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    block: usize,
) -> Result<Vec<Option<f64>>, CustomFamilyError> {
    let spec = &specs[block];
    if spec.penalties.is_empty() {
        return Ok(Vec::new());
    }
    let (_, evaluation) = evaluation_at_start(family, specs)?;
    let curvature = match &evaluation.blockworking_sets[block] {
        BlockWorkingSet::Diagonal { working_weights: weights, .. }
        | BlockWorkingSet::NaturalDiagonal { observed_curvature: weights, .. } => {
            spec.design.diag_gram(weights).map_err(CustomFamilyError::trial_point)?
        }
        BlockWorkingSet::ExactNewton { hessian, .. } => hessian.to_dense().diag().to_owned(),
    };
    Ok(spec
        .penalties
        .iter()
        .map(|penalty| {
            let penalty = penalty.to_dense();
            let trace = penalty.diag();
            gam_solve::seeding::commensurate_curvature_rho(
                curvature.view(),
                (0..trace.len()).filter(|&column| trace[column] > 0.0),
                trace.sum(),
            )
        })
        .collect())
}

/// The interval on which a term is resolvable, and whether its lower edge is the limit model of
/// the term's unpenalized fit (`gam_solve::estimate::rho_domain::term_resolvability`).
type TermSpan = ((f64, f64), bool);

fn union(left: Option<TermSpan>, right: Option<TermSpan>) -> Option<TermSpan> {
    match (left, right) {
        (Some((a, a_identified)), Some((b, b_identified))) => {
            Some(((a.0.min(b.0), a.1.max(b.1)), a_identified && b_identified))
        }
        (left, right) => left.or(right),
    }
}

/// Per outer coordinate, the ρ interval on which the terms it drives are resolvable against
/// their own design curvature: the domain the smoothing strengths are selected on (#2812).
///
/// A term is read by the rule the standard REML engine uses, among the other penalties on its
/// columns. A coordinate that drives several terms stays free while any of them is resolvable,
/// so it spans their union, and so does every member of a group of joint penalties (#2579). A
/// coordinate whose terms have no curvature to compare keeps the precision box. A family's own
/// floor (`options.rho_lower_bound`, the multinomial's smallest strength) raises the lower edge.
pub(crate) fn resolvability_rho_domain(
    specs: &[ParameterBlockSpec],
    layout: &PenaltyLabelLayout,
    n_rho: usize,
    family_floor: Option<f64>,
) -> Result<(Array1<f64>, Array1<f64>), CustomFamilyError> {
    resolvability_rho_domain_and_limit_faces(specs, layout, n_rho, family_floor, None)
        .map(|domain| (domain.lower, domain.upper))
}

/// [`resolvability_rho_domain`] with the kind of each face (#2954). An edge that is the terms' own
/// is their limit model: the null-space fit above, and below the unpenalized fit where the data
/// identify it. The precision box, the cut at the representable strengths and a family's floor
/// are literal faces.
pub(crate) struct ResolvabilityRhoDomain {
    pub(crate) lower: Array1<f64>,
    pub(crate) upper: Array1<f64>,
    pub(crate) lower_is_limit: Vec<bool>,
    pub(crate) upper_is_limit: Vec<bool>,
}

/// `parameters` are the family's own that the search moves too. They measure the strengths against
/// the likelihood's curvature, and their intervals follow those of the strengths.
pub(crate) fn resolvability_rho_domain_and_limit_faces(
    specs: &[ParameterBlockSpec],
    layout: &PenaltyLabelLayout,
    n_rho: usize,
    family_floor: Option<f64>,
    parameters: Option<&OuterParameterDomain>,
) -> Result<ResolvabilityRhoDomain, CustomFamilyError> {
    use gam_solve::estimate::rho_domain::{coordinate_domain, term_resolvability};
    let mut spans: Vec<Option<TermSpan>> = vec![None; n_rho];
    // The joint penalties act on every block's coefficients stacked in order.
    let has_joint = !layout.joint_specs.is_empty();
    let total = if has_joint {
        specs.iter().map(|spec| spec.design.ncols()).sum()
    } else {
        0
    };
    let mut stacked_gram = Array2::<f64>::zeros((total, total));
    let mut stacked_penalty = Array2::<f64>::zeros((total, total));
    let (mut start, mut slot) = (0, 0);
    for spec in specs {
        if spec.penalties.is_empty() && !has_joint {
            continue;
        }
        let x = spec.design.to_dense();
        let gram = x.t().dot(&x);
        let penalties: Vec<Array2<f64>> =
            spec.penalties.iter().map(|penalty| penalty.to_dense()).collect();
        for (k, penalty) in penalties.iter().enumerate() {
            let outer = layout.physical_to_outer[slot];
            slot += 1;
            let Some(outer) = outer else {
                continue;
            };
            let companions = penalties
                .iter()
                .enumerate()
                .filter(|(other, _)| *other != k)
                .map(|(_, other)| other.clone())
                .reduce(|sum, other| sum + other);
            let span = term_resolvability(&gram, penalty, companions.as_ref());
            spans[outer] = union(spans[outer], span);
        }
        if has_joint {
            let end = start + spec.design.ncols();
            stacked_gram
                .slice_mut(s![start..end, start..end])
                .assign(&gram);
            for penalty in &penalties {
                let mut block = stacked_penalty.slice_mut(s![start..end, start..end]);
                block += penalty;
            }
            start = end;
        }
    }
    let joint_spans: Vec<Option<TermSpan>> = (0..layout.joint_specs.len())
        .map(|k| {
            let mut companions = stacked_penalty.clone();
            for (other, joint) in layout.joint_specs.iter().enumerate() {
                if other != k {
                    companions += &joint.matrix;
                }
            }
            term_resolvability(
                &stacked_gram,
                &layout.joint_specs[k].matrix,
                Some(&companions),
            )
        })
        .collect();
    for (k, &outer) in layout.joint_to_outer.iter().enumerate() {
        let group = layout.joint_specs[k].group;
        for (other, &span) in joint_spans.iter().enumerate() {
            if other == k || (group.is_some() && layout.joint_specs[other].group == group) {
                spans[outer] = union(spans[outer], span);
            }
        }
    }

    let mut domain = ResolvabilityRhoDomain {
        lower: Array1::zeros(n_rho),
        upper: Array1::zeros(n_rho),
        lower_is_limit: vec![false; n_rho],
        upper_is_limit: vec![false; n_rho],
    };
    let (smallest, largest) = parameters.map_or((0.0, 0.0), |own| own.log_curvature);
    for (outer, span) in spans.into_iter().enumerate() {
        let span = span.map(|((lower, upper), identified)| {
            ((lower + smallest, upper + largest), identified)
        });
        let (lower, upper) = coordinate_domain(span.map(|(interval, _)| interval), family_floor);
        if !(lower <= upper) {
            return Err(CustomFamilyError::InvalidInput {
                context: "resolvability rho domain",
                reason: format!(
                    "coordinate {outer}: the family floor {family_floor:?} lies above {upper}, \
                     where its terms are switched off"
                ),
            });
        }
        domain.lower[outer] = lower;
        domain.upper[outer] = upper;
        if let Some((interval, identified)) = span {
            domain.lower_is_limit[outer] = identified && lower == interval.0;
            domain.upper_is_limit[outer] = upper == interval.1;
        }
    }
    if let Some(own) = parameters {
        domain.lower = domain.lower.iter().chain(&own.lower).copied().collect();
        domain.upper = domain.upper.iter().chain(&own.upper).copied().collect();
        domain.lower_is_limit.extend(&own.lower_is_limit);
        domain.upper_is_limit.resize(domain.upper.len(), false);
    }
    Ok(domain)
}

/// The #2812 ρ domain of per-block penalties, by the same law
/// [`fit_custom_family`] applies to its outer search, for a driver that
/// searches these blocks' ρ jointly with other hyperparameters and would
/// otherwise keep the precision box (the spatial length-scale route, #2896).
/// Joint cross-block penalties are not part of `specs`, so none are folded in.
pub fn per_block_resolvability_rho_domain(
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
) -> Result<(Array1<f64>, Array1<f64>), CustomFamilyError> {
    let penalty_counts = validate_blockspecs(specs)?;
    let label_layout = penalty_label_layout_with_joint(specs, penalty_counts, Vec::new())?;
    let n_rho = label_layout.initial_rho.len();
    resolvability_rho_domain(specs, &label_layout, n_rho, options.rho_lower_bound)
}
