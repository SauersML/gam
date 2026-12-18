//! Where a coefficient solve starts, and the constraint face it ends on. The solve itself
//! is [`exact_joint_fit`].

use super::*;
use crate::face_model::{onto_bounds, rows_on_their_bound};

mod exact_joint_fit;

use exact_joint_fit::fit_exact_joint;

/// The first row of each independent direction among the rows on their bound at `beta`, so that two
/// paths to one point record one face. The steps pin rows by the same rule: a row called tight at
/// any larger distance would take from the criterion a direction in which the mode is free.
fn tight_face(
    constraints: &ConstraintSet,
    beta: &Array1<f64>,
) -> Result<Option<ActiveLinearConstraintBlock>, CustomFamilyError> {
    let (tight, rows) = rows_on_their_bound(constraints, beta)?;
    let kept = gam_solve::active_set::independent_row_positions(rows.view());
    if kept.is_empty() {
        return Ok(None);
    }
    Ok(Some(ActiveLinearConstraintBlock {
        a: rows.select(ndarray::Axis(0), &kept),
        sources: Some(kept.iter().map(|&place| tight[place]).collect()),
    }))
}

#[cfg(test)]
mod accepted_face_tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn a_degenerate_vertex_has_one_canonical_face() {
        let constraints = ConstraintSet::Dense(
            LinearInequalityConstraints::new(
                array![[1.0, 0.0], [2.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
                Array1::zeros(4),
            )
            .expect("degenerate vertex"),
        );
        let face = tight_face(&constraints, &Array1::zeros(2)).expect("canonical face");
        assert_eq!(face.expect("two walls meet here").a, array![[1.0, 0.0], [0.0, 1.0]]);
    }

    /// A mode 5e-9 inside a bound is free, and one that a rounding separates from it is not.
    #[test]
    fn a_mode_beside_a_wall_is_not_on_it() {
        let wall = ConstraintSet::Dense(
            LinearInequalityConstraints::new(array![[1.0, 0.0]], array![1.0]).expect("one wall"),
        );
        let face = |first: f64| tight_face(&wall, &array![first, 3.0]).expect("a face");
        assert!(face(1.0 + 5e-9).is_none());
        assert_eq!(face(1.0 + f64::EPSILON).expect("on the wall").sources, Some(vec![0]));
    }

    /// A cone numbers its rows slot by slot, and each slot has a face of its own.
    #[test]
    fn a_cone_has_the_tight_rows_of_every_slot() {
        let psi = Arc::new(array![[1.0, 0.0], [0.0, 1.0], [2.0, 0.0]]);
        let cone = gam_problem::KhatriRaoConeConstraints::new(psi, vec![1, 2], 3).expect("a cone");
        let cone = ConstraintSet::KhatriRaoCone(cone);
        let rows = |beta: Array1<f64>| {
            tight_face(&cone, &beta).expect("a face").and_then(|face| face.sources)
        };
        assert_eq!(rows(Array1::zeros(6)), Some(vec![0, 1, 3, 4]));
        assert_eq!(rows(array![0.0, 0.0, 1.0, 0.0, 1.0, 1.0]), Some(vec![1]));
        assert_eq!(rows(Array1::ones(6)), None);
    }

    /// The face numbers its rows through every constrained block, the order in which the
    /// constrained Laplace term stacks them. A row taken for another block's would move with it.
    #[test]
    fn active_rows_are_numbered_through_every_constrained_block() {
        let block = |a: Array2<f64>, b: Array1<f64>| {
            Some(ConstraintSet::Dense(LinearInequalityConstraints { a, b }))
        };
        let blocks = [
            block(array![[1.0], [2.0]], array![-1.0, -1.0]),
            None,
            block(array![[3.0, 0.0], [0.0, 4.0], [5.0, 6.0]], array![-1.0, -1.0, 0.0]),
        ];
        let joint = assemble_joint_linear_constraints(&blocks, &[(0, 1), (1, 3), (3, 5)], 5)
            .expect("joint rows")
            .expect("two constrained blocks");
        let face = tight_face(&joint, &Array1::zeros(5)).expect("face").expect("one tight row");
        assert_eq!(face.sources, Some(vec![4]));
        assert_eq!(face.a, array![[0.0, 0.0, 0.0, 5.0, 6.0]]);
    }
}

/// Seat every constrained block's starting β inside the constraints this evaluation
/// declares, before the family is evaluated there (#2714).
///
/// A warm start is a mode of another evaluation. Where a family's constraints move with an
/// outer coordinate it can lie outside the moved set, although that set has points. A start
/// within the solver's own feasibility contract keeps its exact bits, but a row beyond its
/// bound goes onto it ([`onto_bounds`]). A start beyond the contract is projected strictly
/// inside. A set without a certified interior point refuses the trial point.
fn seat_inner_start_inside_constraints<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    states: &mut [ParameterBlockState],
) -> Result<(), CustomFamilyError> {
    for b in 0..specs.len() {
        if let Some(constraints) = family.block_linear_constraints(states, b, &specs[b])?
            && let Some(seat) = seat_of(&states[b].beta, &constraints, &specs[b].name)?
        {
            states[b].beta.assign(&seat);
            // A later block's constraints may read this block's predictor, and a block whose
            // design moves with this one has a new predictor too.
            refresh_all_block_etas(family, specs, states)?;
        }
    }
    // The rows that read several blocks come last, and every block's own rows with them: the way
    // onto the one must not leave the other.
    if family.joint_linear_constraints(states, specs)?.is_some()
        && let Some(constraints) = joint_constraint_set(family, states, specs)?
        && let Some(seat) =
            seat_of(&flatten_state_betas(states, specs), &constraints, "all blocks")?
    {
        for (state, (start, end)) in states.iter_mut().zip(block_param_ranges(specs)) {
            state.beta.assign(&seat.slice(s![start..end]));
        }
        refresh_all_block_etas(family, specs, states)?;
    }
    Ok(())
}

/// Where a start at `beta` begins under `constraints`, `None` where it stays. `name` says whose
/// coefficients these are.
fn seat_of(
    beta: &Array1<f64>,
    constraints: &ConstraintSet,
    name: &str,
) -> Result<Option<Array1<f64>>, CustomFamilyError> {
    let Err(infeasible) = check_linear_feasibility(beta, constraints) else {
        let (still, plain) = (Array1::zeros(beta.len()), Array2::eye(beta.len()));
        let back = onto_bounds(still, beta, constraints, &[], &plain)?;
        return Ok(back.iter().any(|&way| way != 0.0).then(|| beta + &back));
    };
    let seat = gam_solve::active_set::project_point_strictly_into_feasible_constraint_set(
        beta,
        constraints,
    )
    .map_err(|error| {
        CustomFamilyError::trial_point(format!(
            "inner start of '{name}' lies outside this evaluation's constraints ({infeasible}) \
             and the constraint set has no certified interior point: {error}"
        ))
    })?;
    log::debug!(
        "[PIRLS/inner start] '{name}' starts outside this evaluation's constraints \
         ({infeasible}); seated strictly inside them before the first evaluation (#2714)"
    );
    Ok(Some(seat))
}

/// Solve the coefficient mode at the given penalty strengths.
///
/// A warm start only says where to begin: at a mode of this same objective the first
/// cycle certifies it and takes no step.
pub(crate) fn inner_blockwise_fit<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    block_log_lambdas: &[Array1<f64>],
    options: &BlockwiseFitOptions,
    warm_start: Option<&ConstrainedWarmStart>,
) -> Result<BlockwiseInnerResult, CustomFamilyError> {
    let mut states = buildblock_states(family, specs)?;
    refresh_all_block_etas(family, specs, &mut states)?;
    let total_joint_p = specs.iter().map(|spec| spec.design.ncols()).sum::<usize>();
    let joint_bundle: Option<&gam_problem::JointPenaltyBundle> = options.joint_penalties.as_deref();
    if let Some(bundle) = joint_bundle {
        for (i, spec) in bundle.specs().iter().enumerate() {
            if spec.dim() != total_joint_p {
                return Err(CustomFamilyError::trial_point(format!(
                    "joint penalty {i}: dim {} != total compiled p {}",
                    spec.dim(),
                    total_joint_p,
                )));
            }
        }
        let held = bundle.held().map(|held| &held.direction);
        let direction = held.or(bundle.volume().map(|volume| &volume.direction));
        if let Some(direction) = direction.filter(|direction| direction.len() != total_joint_p) {
            return Err(CustomFamilyError::trial_point(format!(
                "held direction or volume: length {} != total compiled p {total_joint_p}",
                direction.len(),
            )));
        }
        assert_eq!(bundle.specs().len(), bundle.log_lambdas().len());
    }
    // The penalty as one function (#2954): every value, increment and curvature
    // below reads these roots.
    let penalty_roots = BlockPenaltyRoots::new(specs, block_log_lambdas, joint_bundle)?;
    if let Some(seed) = warm_start
        && seed.block_beta.len() == states.len()
    {
        // A block whose width differs keeps its own start. A constrained block's hook may
        // only refuse a β outside its constraints, and a start can lie there: the one past
        // a mode's saddle does. Such a block's start is seated below.
        for (b, beta_seed) in seed.block_beta.iter().enumerate() {
            if beta_seed.len() == states[b].beta.len() {
                let start = if family.block_linear_constraints(&states, b, &specs[b])?.is_some() {
                    beta_seed.clone()
                } else {
                    family.post_update_block_beta(&states, b, &specs[b], beta_seed.clone())?
                };
                states[b].beta.assign(&start);
            }
        }
        refresh_all_block_etas(family, specs, &mut states)?;
    }
    seat_inner_start_inside_constraints(family, specs, &mut states)?;
    fit_exact_joint(family, specs, options, states, penalty_roots)
}

