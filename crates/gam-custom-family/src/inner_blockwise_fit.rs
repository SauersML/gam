//! The blockwise inner-fit driver (`inner_blockwise_fit`) and inner-result
//! assembly, split out of
//! `outer_objective.rs` by concern (#1145). Re-exported via
//! `custom_family` so existing paths stay stable.

use super::*;

mod exact_joint_fit;

use exact_joint_fit::fit_exact_joint;

/// The constraint face at `beta`: independent rows spanning every row tight there to the
/// solver's own feasibility contract, so two paths to one point record one face.
fn tight_face(
    constraints: &ConstraintSet,
    beta: &Array1<f64>,
) -> Result<Option<ActiveLinearConstraintBlock>, CustomFamilyError> {
    let face = gam_solve::active_set::ConstraintSetReducedFace::reduced_face(
        constraints,
        beta.view(),
        gam_solve::active_set::ACTIVE_SET_PRIMAL_FEASIBILITY_TOL,
    )
    .map_err(|error| {
        CustomFamilyError::trial_point(format!("reducing the tight constraint face: {error}"))
    })?;
    let rows: Vec<usize> = face.representatives.into_iter().map(|row| row.index()).collect();
    if rows.is_empty() {
        return Ok(None);
    }
    Ok(Some(ActiveLinearConstraintBlock {
        a: constraints.gather_rows(&rows)?.a,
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
}

pub(crate) fn fused_first_attempt_log_likelihood<
    F: CustomFamily + Clone + Send + Sync + 'static,
>(
    family: &F,
    options: &BlockwiseFitOptions,
    specs: &[ParameterBlockSpec],
    states: &[ParameterBlockState],
    trust_attempt: usize,
    joint_workspace_requested: bool,
) -> Result<Option<(f64, Arc<dyn ExactNewtonJointHessianWorkspace>)>, CustomFamilyError> {
    if trust_attempt == 0 && joint_workspace_requested {
        joint_line_search_log_likelihood_with_workspace(family, options, specs, states)
    } else {
        Ok(None)
    }
}

/// The exact Jeffreys second-order remainder at one coefficient vector.
///
/// Once `H_Φ` is active, omitting this term changes the Hessian of the inner
/// objective. Returned-mode certification therefore requires an exact
/// completion: a fused contracted implementation when the family supplies one,
/// otherwise the mathematically identical pairwise directional assembly. An
/// unavailable completion is a derivative-contract error, never permission to
/// certify a different objective.
fn exact_joint_jeffreys_completion_at<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    states: &[ParameterBlockState],
    specs: &[ParameterBlockSpec],
    z_joint: &Array2<f64>,
    total_p: usize,
    context: &str,
) -> Result<Array2<f64>, CustomFamilyError> {
    let h_information = family
        .joint_jeffreys_information_with_specs(states, specs)?
        .ok_or_else(|| {
            CustomFamilyError::trial_point(format!(
                "{context}: active Jeffreys term has no information matrix"
            ))
        })?;
    if h_information.dim() != (total_p, total_p) {
        return Err(CustomFamilyError::trial_point(format!(
            "{context}: Jeffreys information shape {:?}, expected ({total_p}, {total_p})",
            h_information.dim(),
        )));
    }
    // An inactive plan has a vanishing completion.
    let completion = custom_family_joint_jeffreys_second_order_completion(
        family,
        states,
        specs,
        &h_information,
        z_joint,
    )?
    .unwrap_or_else(|| Array2::zeros((total_p, total_p)));
    if completion.dim() != (total_p, total_p) || completion.iter().any(|value| !value.is_finite()) {
        return Err(CustomFamilyError::trial_point(format!(
            "{context}: Jeffreys completion is non-finite or has shape {:?}, expected ({total_p}, {total_p})",
            completion.dim(),
        )));
    }
    Ok(completion)
}

/// Seat every constrained block's starting β inside the constraint set THIS
/// evaluation declares, before anything evaluates the family there (#2714).
///
/// A warm seed is the mode another evaluation solved, under that evaluation's
/// constraints. When a family's constraints move with an outer coordinate, the
/// seed can sit outside the moved set. The latent survival chart is the case
/// this was measured on: its derivative guard `X_D β + o_D(θ) ≥ guard` moves
/// with θ, and job 657828 (`8c00ee3bb`) refused every backtracking probe of
/// `latent_loaded_vs_unloaded_fit_selects_its_background_with_rho_2714` at
/// entry, 0.009 s each, with `latent survival exact event requires positive
/// finite baseline hazard derivative, got -0.558`. No inner cycle ran. Those
/// trial points have nonempty feasible sets. They were refused only because the
/// seed came from an earlier probe at another θ. Seeds 1–8 then inherited the
/// same seed and were refused before solver start with the identical value.
///
/// `post_update_block_beta` cannot supply this. A constrained block's hook may
/// not repair (`reject_constrained_post_update_repair`), and the latent families
/// answer with the identity. The constraint is represented analytically, so the
/// repair belongs here, once, against the represented set. The gate is the one
/// the constrained joint-Newton cycle already refuses on
/// (`check_linear_feasibility`). A seed within the solver's own primal-feasibility
/// contract passes through unchanged, so feasible warm starts keep their exact
/// bits. A seed beyond it takes the strictly interior projection that the
/// reduced-face solve uses for an infeasible base. A set with no certified
/// interior point stays a typed trial-point refusal.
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
        // A later block's constraints may read this block's predictor.
        refresh_single_block_eta(family, specs, states, b)?;
    }
    Ok(())
}

/// Refuse a workspace-source family whose declared dense joint curvature carries a
/// non-finite entry at the spec seed state (gam#1088, #979).
///
/// An inner solve of a workspace-source family consumes the workspace's source, not
/// the dense matrix the family declares through `exact_newton_joint_hessian_with_specs`,
/// so the solve examines only what it consumes: its prevalidation forms that source
/// through `exact_newton_joint_hessian_source_from_workspace`, which refuses a non-finite
/// dense build or operator diagonal as a `NumericalFailure` naming the inner-solve boundary.
/// This examines the declaration itself, once per fit, at the state `buildblock_states`
/// builds from the specs' `initial_beta`, with the canonical message the per-solve probe
/// of a no-workspace family raises. A family answering `false` to
/// `has_explicit_joint_hessian` materializes nothing here, and a family with no HVP
/// workspace is examined by each of its inner solves instead.
///
/// Every fit entry calls this. A route that searches through the joint-hyper evaluators
/// without entering one, such as the spatial exact-joint drivers BMS flex uses, reaches
/// it at its owned-mode finish. During that search each solve's prevalidation refuses a
/// non-finite entry in the source it consumes; an entry present only in the declaration
/// is refused at the finish.
pub(crate) fn refuse_non_finite_declared_joint_curvature<
    F: CustomFamily + Clone + Send + Sync + 'static,
>(
    family: &F,
    specs: &[ParameterBlockSpec],
) -> Result<(), CustomFamilyError> {
    if !(family.inner_coefficient_hessian_hvp_available(specs) && family.has_explicit_joint_hessian()) {
        return Ok(());
    }
    let mut states = buildblock_states(family, specs)?;
    refresh_all_block_etas(family, specs, &mut states)?;
    match family.exact_newton_joint_hessian_with_specs(&states, specs)? {
        Some(joint_hessian) => crate::joint_newton::joint_hessian_source_finite_check(
            &crate::joint_newton::JointHessianSource::Dense(joint_hessian),
        ),
        None => Ok(()),
    }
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
    let inner_tol = options.inner_tol;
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
        assert_eq!(bundle.specs().len(), bundle.log_lambdas().len());
    }
    // The penalty as one function (#2954): every value, increment and curvature
    // below reads these roots.
    let penalty_roots = BlockPenaltyRoots::new(specs, block_log_lambdas, joint_bundle)?;
    let s_lambdas = penalty_roots.s_lambdas().to_vec();
    if let Some(seed) = warm_start
        && seed.block_beta.len() == states.len()
    {
        // A block whose width differs keeps its own start.
        for (b, beta_seed) in seed.block_beta.iter().enumerate() {
            if beta_seed.len() == states[b].beta.len() {
                let beta_projected =
                    family.post_update_block_beta(&states, b, &specs[b], beta_seed.clone())?;
                states[b].beta.assign(&beta_projected);
            }
        }
        refresh_all_block_etas(family, specs, &mut states)?;
    }
    seat_inner_start_inside_block_constraints(family, specs, &mut states)?;
    fit_exact_joint(
        family,
        specs,
        options,
        states,
        &penalty_roots,
    )
}

