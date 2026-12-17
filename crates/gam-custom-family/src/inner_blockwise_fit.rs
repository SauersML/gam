//! Where a coefficient solve starts, and the constraint face it ends on. The solve itself
//! is [`exact_joint_fit`].

use super::*;

mod exact_joint_fit;

use exact_joint_fit::fit_exact_joint;

/// The constraint face at `beta`: independent rows spanning every row tight there to the
/// solver's own feasibility contract, so two paths to one point record one face.
fn tight_face(
    constraints: &ConstraintSet,
    beta: &Array1<f64>,
) -> Result<Option<ActiveLinearConstraintBlock>, CustomFamilyError> {
    let rows = gam_solve::active_set::independent_tight_rows(
        constraints,
        beta.view(),
        gam_solve::active_set::ACTIVE_SET_PRIMAL_FEASIBILITY_TOL,
    )
    .map_err(|error| {
        CustomFamilyError::trial_point(format!("reducing the tight constraint face: {error}"))
    })?;
    if rows.is_empty() {
        return Ok(None);
    }
    Ok(Some(ActiveLinearConstraintBlock {
        a: constraints.gather_rows(&rows)?.a,
        sources: Some(rows),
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
/// within the solver's own feasibility contract keeps its exact bits; one beyond it is
/// projected strictly inside. A set without a certified interior point refuses the trial point.
fn seat_inner_start_inside_block_constraints<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    states: &mut [ParameterBlockState],
) -> Result<(), CustomFamilyError> {
    for b in 0..specs.len() {
        let Some(constraints) = family.block_linear_constraints(states, b, &specs[b])? else {
            continue;
        };
        let Err(infeasible) =
            crate::blockwise_solve::check_linear_feasibility(&states[b].beta, &constraints)
        else {
            continue;
        };
        let seated = gam_solve::active_set::project_point_strictly_into_feasible_constraint_set(
            &states[b].beta,
            &constraints,
        )
        .map_err(|error| {
            CustomFamilyError::trial_point(format!(
                "inner start of block '{}' lies outside this evaluation's constraints ({infeasible}) \
                 and the constraint set has no certified interior point: {error}",
                specs[b].name
            ))
        })?;
        log::debug!(
            "[PIRLS/inner start] block '{}' seed lies outside this evaluation's constraints \
             ({infeasible}); seated strictly inside them before the first evaluation (#2714)",
            specs[b].name
        );
        states[b].beta.assign(&seated);
        // A later block's constraints may read this block's predictor, and a block whose
        // design moves with this one has a new predictor too.
        refresh_all_block_etas(family, specs, states)?;
    }
    Ok(())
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
    // The line search always applies `outer_score_subsample`, so the solve may see it
    // only when its gradient and Hessian apply it too, which is what a workspace
    // gradient does. Otherwise the trust region would compare the full-data objective
    // with the reweighted one, a constant apart, and reject every step (gam#1135).
    let inner_consumes_subsample = family.inner_coefficient_hessian_hvp_available(specs)
        && family.inner_joint_workspace_gradient_available(specs);
    let stripped_subsample_options;
    let options = if !inner_consumes_subsample && options.outer_score_subsample.is_some() {
        let mut cleaned = options.clone();
        cleaned.outer_score_subsample = None;
        stripped_subsample_options = cleaned;
        &stripped_subsample_options
    } else {
        options
    };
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
        if let Some(held) = bundle.held().filter(|held| held.direction.len() != total_joint_p) {
            return Err(CustomFamilyError::trial_point(format!(
                "held direction: length {} != total compiled p {total_joint_p}",
                held.direction.len(),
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
    seat_inner_start_inside_block_constraints(family, specs, &mut states)?;
    fit_exact_joint(family, specs, options, states, penalty_roots)
}

