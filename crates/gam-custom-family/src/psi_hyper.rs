//! Builds the unified ψ `HyperCoord` objects + pair/drift callbacks from the
//! family-provided penalty derivatives, and evaluates the custom-family
//! hyper-objective (joint and EFS variants, shared + public entry points).

use super::*;

/// Explicit Jeffreys curvature derivatives, sharing one spectral preparation
/// and the same immutable information/row measure as the psi workspace.
pub struct ExplicitJeffreysCurvatureDrifts {
    completion_psi: CompletionPsiAction,
    completion_psi_partial: CompletionPsiPartial,
    completion_psi_pair: Option<CompletionPsiPair>,
    completion_beta_psi: Option<CompletionBetaPsi>,
    psi_pair: Arc<
        dyn Fn(usize, &[f64], &Array2<f64>) -> Result<(Array2<f64>, Array1<f64>), CustomFamilyError> + Send + Sync,
    >,
    beta_psi:
        Arc<dyn Fn(usize, &Array1<f64>) -> Result<Array2<f64>, CustomFamilyError> + Send + Sync>,
}

/// The rows the explicit Jeffreys ψ calculus reads `∂_ψH_info`, `∂²_ψH_info` and their
/// coefficient-axis drifts from (gam#4313).
///
/// `Φ = ½ log|Z_Jᵀ H_info Z_J|₊` is priced on the full-data information. It is a
/// log-determinant, not a row sum, so a Horvitz–Thompson reweighting of its rows
/// estimates neither `Φ` nor its ψ motion. The likelihood ψ workspace follows the outer
/// score subsample; the Jeffreys terms differentiate the `Φ` the criterion prices.
#[derive(Clone)]
pub enum JeffreysPsiWorkspace {
    /// The likelihood ψ calculus reads every row, so it also serves `Φ`.
    Likelihood,
    /// The likelihood ψ workspace reads an outer score subsample. `Φ` reads this
    /// full-data workspace, or the family's full-data per-axis ψ hooks when it is `None`.
    FullData(Option<Arc<dyn ExactNewtonJointPsiWorkspace>>),
}

impl JeffreysPsiWorkspace {
    /// The Jeffreys ψ rows for an evaluation whose likelihood ψ calculus reads
    /// `likelihood`, built with `options`.
    ///
    /// Only an observed-Hessian Jeffreys information that moves with ψ reads the ψ
    /// workspace; another information publishes its own full-data motion (gam#2922), and
    /// no likelihood workspace means the family's full-data per-axis hooks serve both.
    pub fn for_evaluation<F: CustomFamily + ?Sized>(
        family: &F,
        states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &CustomFamilyHyperLayout,
        options: &BlockwiseFitOptions,
        likelihood: Option<&Arc<dyn ExactNewtonJointPsiWorkspace>>,
    ) -> Result<Self, CustomFamilyError> {
        if likelihood.is_none()
            || options.outer_score_subsample.is_none()
            || !family.joint_jeffreys_term_required()
            || !family.joint_jeffreys_information_depends_on_psi()
            || !family.joint_jeffreys_information_matches_observed_hessian()
        {
            return Ok(Self::Likelihood);
        }
        Ok(Self::FullData(
            family.exact_newton_joint_psi_workspace(states, specs, hyper_layout)?,
        ))
    }

    /// The workspace the Jeffreys terms read, given the likelihood's.
    pub fn information_workspace(
        &self,
        likelihood: Option<&Arc<dyn ExactNewtonJointPsiWorkspace>>,
    ) -> Option<Arc<dyn ExactNewtonJointPsiWorkspace>> {
        match self {
            Self::Likelihood => likelihood.cloned(),
            Self::FullData(workspace) => workspace.clone(),
        }
    }
}

/// `∂²_ψH` of one axis pair as a dense `total × total` matrix, when it has one.
fn dense_psi_psi_hessian(
    dense: &Array2<f64>,
    operator: Option<&Arc<dyn HyperOperator>>,
    total: usize,
) -> Option<Array2<f64>> {
    if dense.dim() == (total, total) {
        Some(dense.clone())
    } else {
        operator.map(|op| op.mul_mat(&Array2::<f64>::eye(total)))
    }
}

/// One drift as a dense `total × total` matrix.
fn densify_drift(drift: &DriftDerivResult, total: usize) -> Array2<f64> {
    match drift {
        DriftDerivResult::Dense(matrix) => matrix.clone(),
        DriftDerivResult::Operator(operator) => operator.mul_mat(&Array2::<f64>::eye(total)),
    }
}

/// `∂_ψH` of one axis's first-order terms as a dense `total × total` matrix, when it has one.
fn dense_psi_hessian(terms: &ExactNewtonJointPsiTerms, total: usize) -> Option<Array2<f64>> {
    if let Some(op) = terms.hessian_psi_operator.as_ref() {
        Some(op.mul_mat(&Array2::<f64>::eye(total)))
    } else if terms.hessian_psi.dim() == (total, total) {
        Some(terms.hessian_psi.clone())
    } else {
        None
    }
}

/// The typed refusal of an explicit-ψ Jeffreys term when the Jeffreys information is not the
/// observed joint Hessian and the family publishes no motion of it (gam#2922), carrying the
/// family's reason. The observed Hessian's motion would differentiate a different matrix than the
/// value prices.
/// A family's batched outer-gradient terms must carry one entry per outer hyperparameter
/// (ρ then ψ) in each of their three vectors. A length that disagrees is a family bug, not a
/// decline, so it is reported rather than silently replaced by the generic path.
fn batched_outer_gradient_terms_match(
    batch: &BatchedOuterGradientTerms,
    expected: usize,
) -> Result<(), CustomFamilyError> {
    let lengths = [
        batch.objective_theta.len(),
        batch.trace_h_inv_hdot.len(),
        batch.trace_s_pinv_sdot.len(),
    ];
    if lengths.iter().any(|&len| len != expected) {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: format!(
                "batched outer gradient terms: objective_theta/trace_h_inv_hdot/trace_s_pinv_sdot \
                 lengths {}/{}/{} disagree with the {expected} outer hyperparameters",
                lengths[0], lengths[1], lengths[2],
            ),
        });
    }
    Ok(())
}

fn unpublished_jeffreys_information_psi_motion(psi: usize, reason: &str) -> CustomFamilyError {
    CustomFamilyError::UnsupportedConfiguration {
        reason: format!(
            "hyper axis {psi}: the Jeffreys information is not the observed joint Hessian and \
             moves with this hyperparameter, but {reason}"
        ),
    }
}

fn prepare_explicit_jeffreys_curvature_drifts<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    states: &[ParameterBlockState],
    specs: &[ParameterBlockSpec],
    layout: SharedCustomFamilyHyperLayout,
    workspace: Option<Arc<dyn ExactNewtonJointPsiWorkspace>>,
    context: Option<&(Array2<f64>, Array2<f64>)>,
) -> Result<Option<Arc<ExplicitJeffreysCurvatureDrifts>>, CustomFamilyError> {
    let Some((z, h)) = context else {
        return Ok(None);
    };
    let axes = family.joint_jeffreys_information_directional_derivative_all_axes_with_specs(states, specs)?
        .ok_or_else(|| CustomFamilyError::trial_point("active explicit Jeffreys curvature requires coefficient-axis information derivatives"))?;
    let Some(base) =
        gam_solve::estimate::reml::jeffreys_subspace::JeffreysHphiDriftBase::prepare_with_axes(
            h.view(),
            z.view(),
            axes,
        )?
    else {
        return Ok(None);
    };
    let total = h.nrows();
    // gam#2922: `hessian_psi` and its drifts move the observed joint Hessian. Another
    // information moves by the family's own derivatives, or the curvature refuses.
    let information_is_observed = family.joint_jeffreys_information_matches_observed_hessian();
    let mut first = Vec::with_capacity(layout.len());
    let mut first_axes = Vec::with_capacity(layout.len());
    for psi in 0..layout.len() {
        if !information_is_observed {
            let information = family
                .joint_jeffreys_information_psi_derivative(states, specs, &layout, psi)?
                .published()
                .map_err(|reason| unpublished_jeffreys_information_psi_motion(psi, &reason))?;
            let axes = family
                .joint_jeffreys_information_psi_derivative_all_axes(states, specs, &layout, psi)?
                .published()
                .map_err(|reason| unpublished_jeffreys_information_psi_motion(psi, &reason))?;
            if information.dim() != (total, total) || axes.len() != total {
                return Err(CustomFamilyError::trial_point(
                    "explicit Jeffreys information psi motion has wrong dimension",
                ));
            }
            first.push(information);
            first_axes.push(axes);
            continue;
        }
        let terms = if let Some(ws) = workspace.as_ref() {
            ws.first_order_terms(psi)?
        } else {
            family.exact_newton_joint_psi_terms(states, specs, &layout, psi)?
        }
        .ok_or_else(|| {
            CustomFamilyError::trial_point(format!(
                "active Jeffreys psi axis {psi} has no information derivative"
            ))
        })?;
        let matrix = if let Some(op) = terms.hessian_psi_operator {
            op.mul_mat(&Array2::eye(total))
        } else {
            terms.hessian_psi
        };
        if matrix.dim() != (total, total) {
            return Err(CustomFamilyError::trial_point(
                "explicit Jeffreys information derivative has wrong dimension",
            ));
        }
        first.push(matrix);
        first_axes.push(materialize_authoritative_psi_hessian_directional_derivatives_all_beta_axes(
            family, states, specs, &layout, workspace.as_deref(), psi, total,
        )?.ok_or_else(|| CustomFamilyError::trial_point(format!("active Jeffreys psi axis {psi} has no mixed coefficient-axis information derivatives")))?);
    }
    let base = Arc::new(base);
    let first = Arc::new(first);
    let first_axes = Arc::new(first_axes);
    let family = Arc::new(family.clone());
    let states = Arc::new(states.to_vec());
    let specs = Arc::new(specs.to_vec());
    // gam#2979: the completion drifts below contract the trace Hessian once per ψ axis, once
    // per ψ PAIR and once per mixed β-ψ direction, all at THIS snapshot. A family whose
    // contraction builds a per-row object out of `β` alone builds it once for every one of
    // them; the handle is resolved on the first contraction, so a drift set that is never
    // asked for a weight costs what the per-weight entry point costs today.
    let contracted_batch = Arc::new(crate::jeffreys::ContractedTraceHessianBatch::new(
        family.clone(),
        states.clone(),
        specs.clone(),
    ));
    let strength = family.joint_jeffreys_term_strength();
    let psi_pair = {
        let (base, first, first_axes, family, states, specs, layout, workspace) = (
            base.clone(),
            first.clone(),
            first_axes.clone(),
            family.clone(),
            states.clone(),
            specs.clone(),
            layout.clone(),
            workspace.clone(),
        );
        Arc::new(
            move |i: usize,
                  alpha: &[f64],
                  mixed: &Array2<f64>|
                  -> Result<(Array2<f64>, Array1<f64>), CustomFamilyError> {
                if i >= first.len() || alpha.len() != first.len() {
                    return Err(CustomFamilyError::trial_point(
                        "explicit Jeffreys psi pair dimension mismatch",
                    ));
                }
                let mut h_alpha = Array2::zeros((total, total));
                let mut axes_alpha = vec![Array2::zeros((total, total)); total];
                let mut axes_mixed = vec![Array2::zeros((total, total)); total];
                for (j, &weight) in alpha.iter().enumerate() {
                    if weight == 0.0 {
                        continue;
                    }
                    h_alpha.scaled_add(weight, &first[j]);
                    let third = if !information_is_observed {
                        family
                            .joint_jeffreys_information_psi_second_derivative_all_axes(&states, &specs, &layout, i, j)?
                            .published()
                            .map_err(|reason| unpublished_jeffreys_information_psi_motion(i, &reason))?
                    } else {
                        if let Some(ws) = workspace.as_ref() {
                            ws.second_order_hessian_directional_derivative_all_beta_axes(i, j)?
                        } else {
                            family.exact_newton_joint_psisecond_order_hessian_directional_derivative_all_beta_axes(&states, &specs, &layout, i, j)?
                        }
                        .ok_or_else(|| CustomFamilyError::trial_point(format!("active Jeffreys psi pair ({i},{j}) requires exact third information derivatives")))?
                    };
                    if third.len() != total || first_axes[j].len() != total {
                        return Err(CustomFamilyError::trial_point(
                            "explicit Jeffreys third information derivative axis count mismatch",
                        ));
                    }
                    for a in 0..total {
                        axes_alpha[a].scaled_add(weight, &first_axes[j][a]);
                        axes_mixed[a].scaled_add(weight, &third[a]);
                    }
                }
                let score = base.explicit_score_pair(&first[i], &h_alpha, mixed,
                    &first_axes[i], &axes_alpha, &axes_mixed)? * strength;
                let mut result = base.mixed_perturbation_derivative_batched_axes(
                    &first[i],
                    &h_alpha,
                    mixed,
                    &first_axes[i],
                    &axes_alpha,
                    &axes_mixed,
                )?;
                result *= strength;
                Ok((result, score))
            },
        )
            as Arc<
                dyn Fn(usize, &[f64], &Array2<f64>) -> Result<(Array2<f64>, Array1<f64>), CustomFamilyError>
                    + Send
                    + Sync,
            >
    };
    let completion_psi: CompletionPsiAction = {
        let (base, first, first_axes, family, states, specs, layout, workspace) = (
            base.clone(), first.clone(), first_axes.clone(), family.clone(), states.clone(), specs.clone(), layout.clone(), workspace.clone(),
        );
        Arc::new(move |psi, v| {
            let h = first.get(psi).ok_or_else(|| CustomFamilyError::trial_point("Jeffreys completion psi index out of range"))?;
            let axes = family.joint_jeffreys_information_second_directional_all_axes_with_specs(&states, &specs, v)?
                .ok_or_else(|| CustomFamilyError::trial_point("Jeffreys completion requires second information derivatives"))?;
            let moving = if !information_is_observed {
                family
                    .joint_jeffreys_information_psi_directional_second_all_axes(&states, &specs, &layout, psi, v)?
                    .published()
                    .map_err(|reason| unpublished_jeffreys_information_psi_motion(psi, &reason))?
            } else {
                if let Some(ws) = &workspace {
                    ws.hessian_second_directional_derivative_all_beta_axes(psi, v)?
                } else {
                    family.exact_newton_joint_psihessian_second_directional_derivative_all_beta_axes(&states, &specs, &layout, psi, v)?
                }
                .ok_or_else(|| CustomFamilyError::trial_point("Jeffreys completion requires mixed third information derivatives"))?
            };
            // #1082: where the conditioning gate or the relative floor moves, the
            // completion carries their motion. Its psi-drift perturbs the coefficient-axis
            // information derivatives by `d_psi Hdot[e_a]`.
            let axes_psi = if base.hessian_motion_active() {
                let psi_axes = first_axes.get(psi).ok_or_else(|| {
                    CustomFamilyError::trial_point("Jeffreys completion psi axis derivatives out of range")
                })?;
                Some(base.rotate_axes(psi_axes)?)
            } else {
                None
            };
            Ok(base.completion_drift_action_from_rotated(v, h, &base.rotate_axes(&axes)?, axes_psi.as_ref(), &base.rotate_axes(&moving)?)? * strength)
        })
    };
    // gam#2930: `∂C/∂ψ|_β` as a matrix. Where the workspace contracts the ψ-moved trace Hessian in
    // one pass, the completion's first-drift algebra forms it directly from `∂_ψ H_info`; elsewhere
    // every column is the exact action above along one coefficient axis.
    let completion_psi_partial: CompletionPsiPartial = {
        let (base, first, first_axes, contracted_batch, workspace, completion_psi) = (
            base.clone(),
            first.clone(),
            first_axes.clone(),
            contracted_batch.clone(),
            workspace.clone(),
            Arc::clone(&completion_psi),
        );
        Arc::new(move |psi| {
            let h = first
                .get(psi)
                .ok_or_else(|| CustomFamilyError::trial_point("Jeffreys completion psi index out of range"))?;
            let total = h.nrows();
            // gam#2922: the workspace contracts the observed Hessian's ψ motion.
            let served = information_is_observed
                && match workspace.as_ref() {
                    Some(ws) => ws.contracted_trace_hessian_psi_axes()?.contains(&psi),
                    None => false,
                };
            match (served, workspace.as_ref()) {
                (true, Some(ws)) => {
                    let second = if base.hessian_motion_active() {
                        let psi_axes = first_axes.get(psi).ok_or_else(|| {
                            CustomFamilyError::trial_point("Jeffreys completion psi axis derivatives out of range")
                        })?;
                        Some(base.rotate_axes(psi_axes)?)
                    } else {
                        None
                    };
                    let contracted = |weight: &Array2<f64>| -> Result<Array2<f64>, String> {
                        contracted_batch.contract(weight)?.ok_or_else(|| {
                            "priced Jeffreys completion requires the contracted trace Hessian".to_string()
                        })
                    };
                    let along = |weight: &Array2<f64>| -> Result<Array2<f64>, String> {
                        ws.contracted_trace_hessian_psi(psi, weight)?.ok_or_else(|| {
                            format!(
                                "psi axis {psi} declared its contracted trace Hessian derivative available and served none"
                            )
                        })
                    };
                    Ok(base.completion_drift_matrix(h, second.as_ref(), &contracted, &along)? * strength)
                }
                _ => {
                    let mut columns = Array2::<f64>::zeros((total, total));
                    let mut unit = Array1::<f64>::zeros(total);
                    for axis in 0..total {
                        unit[axis] = 1.0;
                        columns.column_mut(axis).assign(&completion_psi(psi, &unit)?);
                        unit[axis] = 0.0;
                    }
                    Ok(columns)
                }
            }
        })
    };
    // gam#2930: the completion's second explicit ψ partial `∂²C/∂ψ_i∂ψ_j|_β` and its mixed drift
    // `∂_ψ D_β C[v]`, from the completion's second-drift algebra with ψ directions in place of
    // coefficient directions. Served only where the workspace contracts every ψ-moved trace Hessian
    // in one pass; elsewhere a criterion that prices the completion declares no outer Hessian.
    // Those passes move the observed Hessian, so another information is never served (gam#2922).
    let every_axis_served = information_is_observed
        && match workspace.as_ref() {
            Some(ws) => {
                let served = ws.contracted_trace_hessian_psi_axes()?;
                (0..layout.len()).all(|psi| served.contains(&psi))
            }
            None => false,
        };
    let (completion_psi_pair, completion_beta_psi): (
        Option<CompletionPsiPair>,
        Option<CompletionBetaPsi>,
    ) = match workspace.as_ref().filter(|_| every_axis_served) {
        Some(ws) => {
            let pair: CompletionPsiPair = {
                let (base, first, first_axes, contracted_batch, ws) = (
                    base.clone(),
                    first.clone(),
                    first_axes.clone(),
                    contracted_batch.clone(),
                    Arc::clone(ws),
                );
                Arc::new(move |psi_i, psi_j| {
                    let out_of_range = || {
                        CustomFamilyError::trial_point("Jeffreys completion psi pair index out of range")
                    };
                    let h_i = first.get(psi_i).ok_or_else(out_of_range)?;
                    let h_j = first.get(psi_j).ok_or_else(out_of_range)?;
                    let total = h_i.nrows();
                    let terms = ws.second_order_terms(psi_i, psi_j)?.ok_or_else(|| {
                        CustomFamilyError::trial_point(format!(
                            "psi pair ({psi_i}, {psi_j}) has no exact second-order information terms"
                        ))
                    })?;
                    let h_ij = if terms.hessian_psi_psi.dim() == (total, total) {
                        terms.hessian_psi_psi.clone()
                    } else {
                        terms
                            .hessian_psi_psi_operator
                            .as_ref()
                            .map(|operator| operator.mul_mat(&Array2::<f64>::eye(total)))
                            .ok_or_else(|| {
                                CustomFamilyError::trial_point(format!(
                                    "psi pair ({psi_i}, {psi_j}) has no second information derivative"
                                ))
                            })?
                    };
                    let (second_i, second_j, third_ij) = if base.hessian_motion_active() {
                        let axes_i = first_axes.get(psi_i).ok_or_else(out_of_range)?;
                        let axes_j = first_axes.get(psi_j).ok_or_else(out_of_range)?;
                        let third = ws
                            .second_order_hessian_directional_derivative_all_beta_axes(psi_i, psi_j)?
                            .ok_or_else(|| {
                                CustomFamilyError::trial_point(format!(
                                    "psi pair ({psi_i}, {psi_j}) has no exact third information derivative"
                                ))
                            })?;
                        (
                            Some(base.rotate_axes(axes_i)?),
                            Some(base.rotate_axes(axes_j)?),
                            Some(base.rotate_axes(&third)?),
                        )
                    } else {
                        (None, None, None)
                    };
                    let contracted = |weight: &Array2<f64>| -> Result<Array2<f64>, String> {
                        contracted_batch.contract(weight)?.ok_or_else(|| {
                            "priced Jeffreys completion requires the contracted trace Hessian".to_string()
                        })
                    };
                    let along_i = |weight: &Array2<f64>| -> Result<Array2<f64>, String> {
                        ws.contracted_trace_hessian_psi(psi_i, weight)?.ok_or_else(|| {
                            format!("psi axis {psi_i} served no contracted trace Hessian derivative")
                        })
                    };
                    let along_j = |weight: &Array2<f64>| -> Result<Array2<f64>, String> {
                        ws.contracted_trace_hessian_psi(psi_j, weight)?.ok_or_else(|| {
                            format!("psi axis {psi_j} served no contracted trace Hessian derivative")
                        })
                    };
                    let along_ij = |weight: &Array2<f64>| -> Result<Array2<f64>, String> {
                        ws.contracted_trace_hessian_psi_pair(psi_i, psi_j, weight)?.ok_or_else(|| {
                            format!(
                                "psi pair ({psi_i}, {psi_j}) served no contracted trace Hessian second derivative"
                            )
                        })
                    };
                    Ok(base.completion_second_drift_matrix(
                        h_i,
                        h_j,
                        &h_ij,
                        second_i.as_ref(),
                        second_j.as_ref(),
                        third_ij.as_ref(),
                        &contracted,
                        &along_i,
                        &along_j,
                        &along_ij,
                    )? * strength)
                })
            };
            let beta: CompletionBetaPsi = {
                let (base, first, first_axes, family, states, specs, contracted_batch, ws) = (
                    base.clone(),
                    first.clone(),
                    first_axes.clone(),
                    family.clone(),
                    states.clone(),
                    specs.clone(),
                    contracted_batch.clone(),
                    Arc::clone(ws),
                );
                Arc::new(move |psi, direction: &Array1<f64>| {
                    let missing = |what: &str| {
                        CustomFamilyError::trial_point(format!(
                            "a criterion priced on the complete Jeffreys curvature requires exact {what} (gam#2930)"
                        ))
                    };
                    let h_psi = first
                        .get(psi)
                        .ok_or_else(|| CustomFamilyError::trial_point("Jeffreys completion psi index out of range"))?;
                    let total = h_psi.nrows();
                    let h_v = family
                        .joint_jeffreys_information_directional_derivative_with_specs(&states, &specs, direction)?
                        .ok_or_else(|| missing("first information derivatives"))?;
                    let h_psi_v = match ws
                        .hessian_directional_derivative(psi, direction)?
                        .ok_or_else(|| missing("psi-coefficient information derivatives"))?
                    {
                        DriftDerivResult::Dense(matrix) => matrix,
                        DriftDerivResult::Operator(operator) => operator.mul_mat(&Array2::<f64>::eye(total)),
                    };
                    let (second_psi, second_v, third) = if base.hessian_motion_active() {
                        let axes_psi = first_axes.get(psi).ok_or_else(|| {
                            CustomFamilyError::trial_point("Jeffreys completion psi axis derivatives out of range")
                        })?;
                        let axes_v = family
                            .joint_jeffreys_information_second_directional_all_axes_with_specs(&states, &specs, direction)?
                            .ok_or_else(|| missing("second information derivatives"))?;
                        let moving = ws
                            .hessian_second_directional_derivative_all_beta_axes(psi, direction)?
                            .ok_or_else(|| missing("mixed third information derivatives"))?;
                        (
                            Some(base.rotate_axes(axes_psi)?),
                            Some(base.rotate_axes(&axes_v)?),
                            Some(base.rotate_axes(&moving)?),
                        )
                    } else {
                        (None, None, None)
                    };
                    let contracted = |weight: &Array2<f64>| -> Result<Array2<f64>, String> {
                        contracted_batch.contract(weight)?.ok_or_else(|| {
                            "priced Jeffreys completion requires the contracted trace Hessian".to_string()
                        })
                    };
                    let along_psi = |weight: &Array2<f64>| -> Result<Array2<f64>, String> {
                        ws.contracted_trace_hessian_psi(psi, weight)?.ok_or_else(|| {
                            format!("psi axis {psi} served no contracted trace Hessian derivative")
                        })
                    };
                    let along_v = |weight: &Array2<f64>| -> Result<Array2<f64>, String> {
                        family
                            .jeffreys_completion_outer_derivatives()
                            .ok_or_else(|| {
                                "priced Jeffreys completion requires the completion outer derivatives".to_string()
                            })?
                            .contracted_trace_hessian_directional(&states, &specs, weight, direction)?
                            .ok_or_else(|| {
                                "priced Jeffreys completion requires the directional contracted trace Hessian"
                                    .to_string()
                            })
                    };
                    let along_psi_v = |weight: &Array2<f64>| -> Result<Array2<f64>, String> {
                        ws.contracted_trace_hessian_psi_directional(psi, weight, direction)?
                            .ok_or_else(|| {
                                format!(
                                    "psi axis {psi} served no directional contracted trace Hessian derivative"
                                )
                            })
                    };
                    Ok(base.completion_second_drift_matrix(
                        h_psi,
                        &h_v,
                        &h_psi_v,
                        second_psi.as_ref(),
                        second_v.as_ref(),
                        third.as_ref(),
                        &contracted,
                        &along_psi,
                        &along_v,
                        &along_psi_v,
                    )? * strength)
                })
            };
            (Some(pair), Some(beta))
        }
        None => (None, None),
    };
    let beta_psi = Arc::new(
        move |psi: usize, direction: &Array1<f64>| -> Result<Array2<f64>, CustomFamilyError> {
            if psi >= first.len() || direction.len() != total {
                return Err(CustomFamilyError::trial_point(
                    "explicit Jeffreys beta-psi direction dimension mismatch",
                ));
            }
            let h_beta = family
                .joint_jeffreys_information_directional_derivative_with_specs(
                    &states, &specs, direction,
                )?
                .ok_or_else(|| {
                    CustomFamilyError::trial_point(
                        "active Jeffreys beta-psi drift requires first information derivative",
                    )
                })?;
            let axes_beta = family
                .joint_jeffreys_information_second_directional_all_axes_with_specs(
                    &states, &specs, direction,
                )?
                .ok_or_else(|| {
                    CustomFamilyError::trial_point(
                        "active Jeffreys beta-psi drift requires second information derivatives",
                    )
                })?;
            let axes_mixed = if !information_is_observed {
                family
                    .joint_jeffreys_information_psi_directional_second_all_axes(&states, &specs, &layout, psi, direction)?
                    .published()
                    .map_err(|reason| unpublished_jeffreys_information_psi_motion(psi, &reason))?
            } else {
                if let Some(ws) = workspace.as_ref() {
                    ws.hessian_second_directional_derivative_all_beta_axes(psi, direction)?
                } else {
                    family.exact_newton_joint_psihessian_second_directional_derivative_all_beta_axes(&states, &specs, &layout, psi, direction)?
                }
                .ok_or_else(|| CustomFamilyError::trial_point(format!("active Jeffreys beta-psi axis {psi} requires exact third information derivatives")))?
            };
            let mut mixed = Array2::zeros((total, total));
            for (a, &value) in direction.iter().enumerate() {
                if value != 0.0 {
                    mixed.scaled_add(value, &first_axes[psi][a]);
                }
            }
            let mut result = base.mixed_perturbation_derivative_batched_axes(
                &first[psi],
                &h_beta,
                &mixed,
                &first_axes[psi],
                &axes_beta,
                &axes_mixed,
            )?;
            result *= strength;
            Ok(result)
        },
    );
    Ok(Some(Arc::new(ExplicitJeffreysCurvatureDrifts {
        completion_psi,
        completion_psi_partial,
        completion_psi_pair,
        completion_beta_psi,
        psi_pair,
        beta_psi,
    })))
}

/// Materialize `D_beta(∂_psi H_info)[direction]` from the same ψ authority
/// that supplied `∂_psi H_info`.
///
/// An exact-ψ workspace owns more than a representation cache: it also owns
/// the evaluation options and row measure used by its first-order terms. In
/// particular, survival marginal-slope's early outer pilot installs a
/// Horvitz-Thompson row measure in that workspace. Replaying the direct family
/// hook here would combine a workspace `∂_psi H_info` with a full-data
/// `D_beta(∂_psi H_info)` inside one Jeffreys derivative. That pair is not the
/// derivative of any information matrix.
///
/// This is the materializing counterpart of
/// `build_psi_drift_deriv_callback`: a present workspace is the exclusive
/// authority, while the direct family hook is used only when no workspace was
/// constructed.
fn materialize_authoritative_psi_hessian_directional_derivative<
    F: CustomFamily + Clone + Send + Sync + 'static,
>(
    family: &F,
    synced_states: &[ParameterBlockState],
    specs: &[ParameterBlockSpec],
    hyper_layout: &CustomFamilyHyperLayout,
    psi_workspace: Option<&dyn ExactNewtonJointPsiWorkspace>,
    psi_index: usize,
    direction: &Array1<f64>,
    total: usize,
) -> Result<Option<Array2<f64>>, CustomFamilyError> {
    let drift = if let Some(workspace) = psi_workspace {
        workspace.hessian_directional_derivative(psi_index, direction)?
    } else {
        family
            .exact_newton_joint_psihessian_directional_derivative(
                synced_states,
                specs,
                hyper_layout,
                psi_index,
                direction,
            )?
            .map(DriftDerivResult::Dense)
    };
    match drift {
        Some(DriftDerivResult::Dense(matrix)) => {
            if matrix.dim() != (total, total) {
                return Err(CustomFamilyError::trial_point(format!(
                    "authoritative psi Hessian directional derivative for axis {psi_index} \
                     has dense shape {:?}, expected ({total}, {total})",
                    matrix.dim(),
                )));
            }
            Ok(Some(matrix))
        }
        Some(DriftDerivResult::Operator(operator)) => {
            if operator.dim() != total {
                return Err(CustomFamilyError::trial_point(format!(
                    "authoritative psi Hessian directional derivative for axis {psi_index} \
                     has operator dimension {}, expected {total}",
                    operator.dim(),
                )));
            }
            Ok(Some(operator.mul_mat(&Array2::<f64>::eye(total))))
        }
        None => Ok(None),
    }
}

/// [`materialize_authoritative_psi_hessian_directional_derivative`] along every
/// joint coefficient axis at one ψ axis, in axis order, from the workspace when
/// one is present and from the family otherwise — each of which may build the
/// whole set from one row sweep (gam#979). `None` means no axis is available,
/// exactly as the per-axis materializer's `None` on the first axis would.
fn materialize_authoritative_psi_hessian_directional_derivatives_all_beta_axes<
    F: CustomFamily + Clone + Send + Sync + 'static,
>(
    family: &F,
    synced_states: &[ParameterBlockState],
    specs: &[ParameterBlockSpec],
    hyper_layout: &CustomFamilyHyperLayout,
    psi_workspace: Option<&dyn ExactNewtonJointPsiWorkspace>,
    psi_index: usize,
    total: usize,
) -> Result<Option<Vec<Array2<f64>>>, CustomFamilyError> {
    // #2714 — announce and time the sweep: one directional-derivative pass per
    // coefficient axis is the wall clock of an outer gradient evaluation for a
    // family without a batched route, and a capped run never reaches a
    // completion line.
    let sweep_started = std::time::Instant::now();
    log::debug!(
        "[STAGE] psi Hessian all-beta-axes sweep start psi_index={psi_index} axes={total} \
         route={}",
        if psi_workspace.is_some() {
            "workspace"
        } else {
            "family"
        },
    );
    let drifts = if let Some(workspace) = psi_workspace {
        workspace.hessian_directional_derivatives_all_beta_axes(psi_index, total)?
    } else {
        family
            .exact_newton_joint_psihessian_directional_derivatives_all_beta_axes(
                synced_states,
                specs,
                hyper_layout,
                psi_index,
            )?
            .map(|axes| {
                axes.into_iter()
                    .map(DriftDerivResult::Dense)
                    .collect::<Vec<_>>()
            })
    };
    log::debug!(
        "[STAGE] psi Hessian all-beta-axes sweep done psi_index={psi_index} axes={total} \
         elapsed={:.2}s declined={}",
        sweep_started.elapsed().as_secs_f64(),
        drifts.is_none(),
    );
    let Some(drifts) = drifts else {
        return Ok(None);
    };
    if drifts.len() != total {
        return Err(CustomFamilyError::trial_point(format!(
            "authoritative psi Hessian all-axes derivative for axis {psi_index} produced {} \
             axes, expected {total}",
            drifts.len()
        )));
    }
    let mut axes = Vec::with_capacity(total);
    for drift in drifts {
        axes.push(match drift {
            DriftDerivResult::Dense(matrix) => {
                if matrix.dim() != (total, total) {
                    return Err(CustomFamilyError::trial_point(format!(
                        "authoritative psi Hessian all-axes derivative for axis {psi_index} \
                         has dense shape {:?}, expected ({total}, {total})",
                        matrix.dim(),
                    )));
                }
                matrix
            }
            DriftDerivResult::Operator(operator) => {
                if operator.dim() != total {
                    return Err(CustomFamilyError::trial_point(format!(
                        "authoritative psi Hessian all-axes derivative for axis {psi_index} \
                         has operator dimension {}, expected {total}",
                        operator.dim(),
                    )));
                }
                operator.mul_mat(&Array2::<f64>::eye(total))
            }
        });
    }
    Ok(Some(axes))
}

/// Build `HyperCoord` objects for ψ (custom family) hyperparameters.
///
/// Converts family-provided (a^ℓ, q, L) objects and penalty derivatives
/// into the unified (a, g, B, ld_s) format. Each ψ coordinate produces
/// one `HyperCoord` in the flattened joint coefficient space.
///
/// The mapping from family objects to HyperCoord is:
///
///   a    = a^ℓ_ψ + 0.5 β̂^T S_ψ β̂
///   g    = q_ψ + S_ψ β̂
///   B    = L_ψ + S_ψ
///   ld_s = tr(S₊⁻¹ S_ψ)
///
/// where S_ψ is the assembled penalty derivative in joint coefficient space.
pub fn build_psi_hyper_coords<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    synced_states: &[ParameterBlockState],
    specs: &[ParameterBlockSpec],
    hyper_layout: &CustomFamilyHyperLayout,
    beta_flat: &Array1<f64>,
    rho: &[f64],
    penalty_counts: &[usize],
    s_logdet_blocks: Option<&[PenaltyPseudologdet]>,
    hessian_beta_independent: bool,
    psi_workspace: Option<Arc<dyn ExactNewtonJointPsiWorkspace>>,
    jeffreys_psi_workspace: &JeffreysPsiWorkspace,
) -> Result<Vec<HyperCoord>, CustomFamilyError> {
    let ranges = block_param_ranges(specs);
    let total = beta_flat.len();
    let per_block = split_log_lambdas(&Array1::from_vec(rho.to_vec()), penalty_counts)?;
    let per_block_lambdas = exact_lambdas_by_block(&per_block, "psi hyper log strength")?;

    let mut coords = Vec::new();

    let build_psi_hyper_coords_start = std::time::Instant::now();
    let total_axes = hyper_layout.len();
    // #2714 — announce the build before it runs: a ψ-hyper build that takes
    // the wall clock of an outer gradient evaluation was invisible until its
    // completion line, which a capped run never reaches.
    log::debug!(
        "[STAGE] build_psi_hyper_coords start axis_count={total_axes} beta_dim={total} \
         workspace_present={}",
        psi_workspace.is_some(),
    );

    let batched_terms: Option<Vec<ExactNewtonJointPsiTerms>> = match psi_workspace.as_ref() {
        Some(workspace) => workspace.first_order_terms_all()?,
        None => None,
    };
    if let Some(terms) = batched_terms.as_ref()
        && terms.len() != total_axes
    {
        return Err(CustomFamilyError::trial_point(format!(
            "custom-family hyper workspace returned {} first-order axes for layout length {total_axes}",
            terms.len()
        )));
    }

    // EXPLICIT ∂_ρ H_Φ context (gam#854). The joint-Jeffreys curvature `H_Φ` is
    // built from the JOINT Hessian `H_joint(β, ρ)`, so for a family whose
    // `H_joint` depends on a ψ hyperparameter (the adaptive penalty's `λ_m`/`ε_m`,
    // or any penalty folded into `H_joint`) it depends on ρ EXPLICITLY, not only
    // through β̂. The augmented-LAML score `½ tr[(H+S_λ+H_Φ)⁻¹ ∂_ρ(H+S_λ+H_Φ)]` then
    // needs the explicit term `∂_ρ_i H_Φ|_β` added to each ψ coord's drift (the
    // mode-response part `D_β H_Φ[v_k]` is already folded in elsewhere). We form it
    // from the SAME pieces the value path uses — the full identifiable Jeffreys span
    // `Z_J` and the snapshot joint Hessian `H_joint(β̂)` — once per evaluation, and
    // contract it per coord with `∂_ρ_i H_joint|_β` (the coord drift `dense_b`) and
    // `∂_ρ_i Hdot[e_a]|_β` (the family's ψ-Hessian directional derivative). `None`
    // unless the family uses the Jeffreys term and exposes a dense joint Hessian, so
    // every non-Jeffreys / operator-only family is byte-unchanged.
    let jeffreys_hphi_ctx: Option<(Array2<f64>, Array2<f64>)> =
        if family.joint_jeffreys_term_required() && !hyper_layout.is_empty() {
            match (
                build_joint_jeffreys_subspace(family, specs, &ranges)?,
                family.joint_jeffreys_information_with_specs(synced_states, specs)?,
            ) {
                (Some(z), Some(h))
                    if z.nrows() == total && h.nrows() == total && h.ncols() == total =>
                {
                    Some((z, h))
                }
                _ => None,
            }
        } else {
            None
        };

    // Whether the Jeffreys information `H_info` depends EXPLICITLY on ψ
    // (gam#1607). When `false` (penalty/prior ψ that leave the design — hence
    // the likelihood Fisher information — fixed, e.g. spatial-adaptive
    // Charbonnier), `∂_ψ H_info|_β ≡ 0`, so the three explicit-ψ Firth terms
    // (`−∂_ψΦ`, `−∂_β∂_ψΦ`, `∂_ψ H_Φ`) vanish identically and must NOT be formed
    // from `hessian_psi` (which is `∂_ψ(penalty)`, the WRONG perturbation —
    // the penalty's ψ-derivative, not the information's). The implicit
    // β-mode-response of `Φ` (the operator `H_Φ` and its `D_β H_Φ[β̇]` drift)
    // is independent of this flag and stays folded.
    let jeffreys_info_depends_on_psi = family.joint_jeffreys_information_depends_on_psi();
    // gam#2922: `hessian_psi` is the ψ-derivative of the OBSERVED joint Hessian, so it is the
    // Jeffreys information's motion only for a family whose information is that Hessian. Any
    // other information supplies its own motion through `joint_jeffreys_information_psi_derivative`
    // and its companions, and the batched and contracted routes below, which read `hessian_psi`
    // and the observed axis tensors, stay closed to it.
    let jeffreys_information_is_observed =
        family.joint_jeffreys_information_matches_observed_hessian();

    // gam#4313: the explicit Jeffreys terms read `∂_ψH_info` and its drifts on the rows
    // that price `Φ`, which a subsampled likelihood workspace does not.
    let jeffreys_workspace: Option<Arc<dyn ExactNewtonJointPsiWorkspace>> =
        jeffreys_psi_workspace.information_workspace(psi_workspace.as_ref());
    let full_data_jeffreys_terms: Option<Vec<ExactNewtonJointPsiTerms>> =
        match (jeffreys_psi_workspace, jeffreys_workspace.as_ref()) {
            (JeffreysPsiWorkspace::FullData(_), Some(workspace))
                if jeffreys_hphi_ctx.is_some()
                    && jeffreys_info_depends_on_psi
                    && jeffreys_information_is_observed =>
            {
                workspace.first_order_terms_all()?
            }
            _ => None,
        };
    if let Some(terms) = full_data_jeffreys_terms.as_ref()
        && terms.len() != total_axes
    {
        return Err(CustomFamilyError::trial_point(format!(
            "custom-family full-data Jeffreys workspace returned {} first-order axes for layout \
             length {total_axes}",
            terms.len()
        )));
    }
    let jeffreys_batched_terms: Option<&Vec<ExactNewtonJointPsiTerms>> =
        match jeffreys_psi_workspace {
            JeffreysPsiWorkspace::Likelihood => batched_terms.as_ref(),
            JeffreysPsiWorkspace::FullData(_) => full_data_jeffreys_terms.as_ref(),
        };

    // The reduced Jeffreys spectrum — `Z_Jᵀ H_info Z_J`, its eigendecomposition,
    // the conditioning gate, the relative floor and the dominant/worst
    // eigenvalue indices — is a property of the SNAPSHOT `(H_info, Z_J)` alone.
    // It does not move with the ψ axis being differentiated, nor with the
    // coefficient axis of a mixed derivative. gam#979: every explicit-ψ Jeffreys
    // derivative below used to rebuild it from scratch, so one outer gradient
    // paid `axes × coefficients` eigendecompositions of the reduced information
    // for one distinct spectrum. Prepare it once here and hand the prepared plan
    // to each derivative; the arithmetic each of them performs is unchanged.
    let jeffreys_plan: Option<gam_solve::estimate::reml::jeffreys_subspace::JointJeffreysPlan> =
        match jeffreys_hphi_ctx
            .as_ref()
            .filter(|_| jeffreys_info_depends_on_psi)
        {
            Some((z_j, h_joint)) => Some(
                gam_solve::estimate::reml::jeffreys_subspace::JointJeffreysPlan::prepare(
                    h_joint.view(),
                    z_j.view(),
                )?,
            ),
            None => None,
        };

    // The explicit-ψ Jeffreys score and curvature use the SAME canonical
    // coefficient-axis derivatives {Hdot[e_a]}. Previously each ψ axis rebuilt
    // those p matrices once in the mixed-score loop and AGAIN while preparing
    // ∂ψH_Φ: 2·K·p full row streams at one fixed β. Acquire the family's
    // authoritative build-once all-axes batch exactly once and prepare the
    // reduced Jeffreys base from that same batch. The original per-axis
    // capability path remains below only for families without an all-axes
    // provider; there is no approximate reuse.
    let jeffreys_base_axis_derivatives: Option<Vec<Array2<f64>>> =
        if jeffreys_hphi_ctx.is_some() && jeffreys_info_depends_on_psi {
            family.joint_jeffreys_information_directional_derivative_all_axes_with_specs(
                synced_states,
                specs,
            )?
        } else {
            None
        };
    let jeffreys_hphi_base = match (
        jeffreys_hphi_ctx.as_ref(),
        jeffreys_base_axis_derivatives.as_ref(),
    ) {
        (Some((z_j, h_joint)), Some(axis_derivatives)) => {
            gam_solve::estimate::reml::jeffreys_subspace::JeffreysHphiDriftBase::prepare_with_axes(
                h_joint.view(),
                z_j.view(),
                axis_derivatives.clone(),
            )?
        }
        _ => None,
    };

    // Both explicit-ψ Jeffreys terms read `∂_ψH_info` and the mixed trace weights it
    // prepares. When every axis's first-order terms are already batched in memory, form
    // them once here; the axis loop reads them.
    let batched_explicit_jeffreys: Option<(
        Vec<Array2<f64>>,
        Vec<gam_solve::estimate::reml::jeffreys_subspace::JointJeffreysExplicitMixedTraceWeights>,
    )> = match (
        jeffreys_batched_terms,
        jeffreys_plan.as_ref(),
        jeffreys_hphi_base.as_ref(),
    ) {
        (Some(terms), Some(plan), Some(_)) if jeffreys_information_is_observed => {
            let infos: Vec<Array2<f64>> = terms
                .iter()
                .filter_map(|axis_terms| dense_psi_hessian(axis_terms, total))
                .collect();
            if infos.len() == total_axes {
                let weights = infos
                    .iter()
                    .map(|info| plan.explicit_param_mixed_trace_weights(info))
                    .collect::<Result<Vec<_>, String>>()?;
                Some((infos, weights))
            } else {
                None
            }
        }
        _ => None,
    };

    // gam#979: a workspace that contracts every axis's coefficient-axis tensor
    // `{∂_ψHdot[e_a]}` on its two information slots in one row pass serves both
    // explicit-ψ Jeffreys terms without forming any axis tensor. The score correction
    // reads `⟨mixed_information, ∂_ψHdot[e_a]⟩`, and the curvature drift reads
    // `⟨∂_ψHdot[e_a], K_b⟩` against the drift base's ambient kernels.
    let contracted_explicit_jeffreys: Option<Vec<(Array2<f64>, Array1<f64>)>> = match (
        jeffreys_workspace
            .as_ref()
            .and_then(|workspace| workspace.all_beta_axes_contractions()),
        batched_explicit_jeffreys.as_ref(),
        jeffreys_hphi_base.as_ref(),
    ) {
        (Some(contractor), Some((_, weights)), Some(base)) => {
            let mixed_weights: Vec<Array2<f64>> = weights
                .iter()
                .map(|prepared| prepared.mixed_information.clone())
                .collect();
            match contractor
                .hessian_all_beta_axes_contractions(&|| base.ambient_axis_kernels(), &mixed_weights)?
            {
                Some(contractions)
                    if contractions.len() == total_axes
                        && contractions.iter().all(|(kernel, mixed)| {
                            kernel.dim() == (total, total) && mixed.len() == total
                        }) =>
                {
                    Some(contractions)
                }
                Some(contractions) => {
                    return Err(CustomFamilyError::trial_point(format!(
                        "custom-family hyper workspace returned {} explicit Jeffreys axis \
                         contractions of the wrong shape for layout length {total_axes}",
                        contractions.len()
                    )));
                }
                None => None,
            }
        }
        _ => None,
    };

    for psi_global in 0..total_axes {
        let axis = hyper_layout.axis(psi_global).ok_or_else(|| {
            CustomFamilyError::trial_point(format!("missing typed hyper axis {psi_global}"))
        })?;
        // 1. Get family-provided likelihood objects (joint flattened space).
        let psi_terms = if let Some(batched) = batched_terms.as_ref() {
            Some(batched[psi_global].clone())
        } else if let Some(workspace) = psi_workspace.as_ref() {
            match workspace.first_order_terms(psi_global)? {
                Some(terms) => Some(terms),
                None => family.exact_newton_joint_psi_terms(
                    synced_states,
                    specs,
                    hyper_layout,
                    psi_global,
                )?,
            }
        } else {
            family.exact_newton_joint_psi_terms(synced_states, specs, hyper_layout, psi_global)?
        };
        let psi_terms = match (axis, psi_terms) {
            (_, Some(terms)) => terms,
            (CustomFamilyHyperAxis::DesignPenalty { .. }, None) => {
                ExactNewtonJointPsiTerms::zeros(total)
            }
            (CustomFamilyHyperAxis::Family { family_axis }, None) => {
                return Err(CustomFamilyError::trial_point(format!(
                    "family-owned hyper axis {family_axis} has no exact first-order V_i/g_i/H_i terms"
                )));
            }
        };

        // 2. Assemble generic penalty motion only for a typed design/penalty
        // axis. Family axes have no fabricated block owner and therefore carry
        // exactly zero S_i.
        let penalty_motion =
            hyper_layout
                .design_derivative(psi_global)
                .map(|(block_idx, _, deriv)| {
                    let (start, end) = ranges[block_idx];
                    let p_block = end - start;
                    let s_psi_local =
                        assemble_block_local_s_psi(deriv, &per_block_lambdas[block_idx], p_block);
                    (block_idx, start, end, s_psi_local)
                });

        // 3. Build HyperCoord using block-local S_ψ when present.
        let mut a = psi_terms.objective_psi;
        let mut s_psi_beta = Array1::zeros(total);
        if let Some((_, start, end, s_psi_local)) = penalty_motion.as_ref() {
            let beta_block = beta_flat.slice(ndarray::s![*start..*end]);
            let s_psi_beta_local = s_psi_local.dot(&beta_block);
            a += 0.5 * beta_block.dot(&s_psi_beta_local);
            s_psi_beta
                .slice_mut(ndarray::s![*start..*end])
                .assign(&s_psi_beta_local);
        }

        // EXPLICIT Firth VALUE ψ-derivative (gam#1607). The outer LAML cost folds
        // `−Φ(β̂)` where `Φ = ½ log|Z_Jᵀ H_info Z_J|₊` (gated), and the Jeffreys
        // information `H_info` is the data joint Hessian — so for a ψ hyperparameter
        // that reshapes the design (matern/duchon length-scale) it depends on ψ
        // EXPLICITLY, with `∂_ψ H_info|_β` the family's ψ-Hessian derivative (the
        // dense `hessian_psi`, or the materialized operator when the workspace path
        // streams it). The companion CURVATURE term `∂_ψ H_Φ` is added to the dense
        // drift below (gam#854); but the VALUE term `−∂_ψΦ` was dropped on EVERY ψ
        // axis (and entirely on the operator path), leaving the outer ψ-gradient
        // short by the full Firth value motion (dominant on the spatial axis). The
        // helper returns `0.0` when the conditioning gate skips the term, so a clean
        // / well-conditioned fit is byte-unchanged.
        // `∂_ψ H_info|_β` (the explicit ψ-derivative of the Jeffreys information),
        // materialized once and reused for BOTH the VALUE gradient term `−∂_ψΦ`
        // (here) and the Hessian β-coupling term `−∂_β∂_ψΦ` (the score below).
        let firth_pert_info: Option<Array2<f64>> =
            if jeffreys_hphi_ctx.is_some()
                && jeffreys_info_depends_on_psi
                && !jeffreys_information_is_observed
            {
                Some(
                    family
                        .joint_jeffreys_information_psi_derivative(
                            synced_states,
                            specs,
                            hyper_layout,
                            psi_global,
                        )?
                        .published()
                        .map_err(|reason| unpublished_jeffreys_information_psi_motion(psi_global, &reason))?,
                )
            } else if let Some((infos, _)) = batched_explicit_jeffreys.as_ref() {
                Some(infos[psi_global].clone())
            } else if jeffreys_hphi_ctx.is_some() && jeffreys_info_depends_on_psi {
                match jeffreys_psi_workspace {
                    JeffreysPsiWorkspace::Likelihood => dense_psi_hessian(&psi_terms, total),
                    JeffreysPsiWorkspace::FullData(_) => {
                        let full_data_terms = match jeffreys_workspace.as_ref() {
                            Some(workspace) => match workspace.first_order_terms(psi_global)? {
                                Some(terms) => Some(terms),
                                None => family.exact_newton_joint_psi_terms(
                                    synced_states,
                                    specs,
                                    hyper_layout,
                                    psi_global,
                                )?,
                            },
                            None => family.exact_newton_joint_psi_terms(
                                synced_states,
                                specs,
                                hyper_layout,
                                psi_global,
                            )?,
                        };
                        full_data_terms
                            .as_ref()
                            .and_then(|terms| dense_psi_hessian(terms, total))
                    }
                }
            } else {
                None
            };
        if let (Some(plan), Some(pert_info)) = (jeffreys_plan.as_ref(), firth_pert_info.as_ref()) {
            let phi_psi = plan.explicit_param_derivative(pert_info)?;
            a -= phi_psi;
        }
        let mut g = &psi_terms.score_psi + &s_psi_beta;

        // EXPLICIT Firth Hessian β-COUPLING (gam#1607). The outer Hessian's
        // mode-response term is `−g_ψ·β̇`, with the coord score `g_ψ = ∂_β∂_ψV|_β`.
        // The Firth value `−Φ(β̂)` contributes `−∂_β∂_ψΦ` to that score (β̂ moves
        // with ψ as the length-scale reshapes the design, so the Firth value's
        // ψ-gradient has a genuine β-response), EXACTLY mirroring the ρ-coord path
        // (`g_j -= gphi_τ`, gam#854/#979). The per-β-axis mixed second derivative
        // `∂_β_a∂_ψΦ` is the validated explicit second-derivative helper applied to
        // the perturbation pair `(∂_ψH_info, ∂_β_a H_info = Hdot[e_a])` with mixed
        // `∂_ψ∂_β_a H_info = ∂_ψHdot[e_a]` — the SAME family directional derivatives
        // the `∂_ψH_Φ` curvature term consumes. The helper returns `0.0` when the
        // conditioning gate skips the term, so a clean fit is byte-unchanged.
        // Materialize the ψ-mixed canonical-axis batch once for this ψ axis.
        // Both −∂β∂ψΦ below and ∂ψH_Φ below consume these exact matrices; the
        // former code called the row-streaming provider independently in each
        // location, doubling the genuinely ψ-dependent work as well as the base
        // work. Keep canonical axis order so every contraction is unchanged.
        // One sweep for all `total` axes where the family or workspace can build
        // it (gam#979: this loop used to materialize each axis with its own row
        // sweep, 58 s per gradient on the rigid marginal-slope arm).
        let firth_pert_axis_derivatives: Option<Vec<Array2<f64>>> =
            if contracted_explicit_jeffreys.is_none()
                && jeffreys_hphi_ctx.is_some()
                && firth_pert_info.is_some()
            {
                if jeffreys_information_is_observed {
                    materialize_authoritative_psi_hessian_directional_derivatives_all_beta_axes(
                        family,
                        synced_states,
                        specs,
                        hyper_layout,
                        jeffreys_workspace.as_deref(),
                        psi_global,
                        total,
                    )?
                } else {
                    Some(
                        family
                            .joint_jeffreys_information_psi_derivative_all_axes(
                                synced_states,
                                specs,
                                hyper_layout,
                                psi_global,
                            )?
                            .published()
                            .map_err(|reason| {
                                unpublished_jeffreys_information_psi_motion(psi_global, &reason)
                            })?,
                    )
                }
            } else {
                None
            };
        if let (Some(plan), Some(pert_info)) = (jeffreys_plan.as_ref(), firth_pert_info.as_ref()) {
            if let (Some(contractions), Some((_, weights)), Some(base_axes)) = (
                contracted_explicit_jeffreys.as_ref(),
                batched_explicit_jeffreys.as_ref(),
                jeffreys_base_axis_derivatives.as_ref(),
            ) {
                // `weights.contract(Hdot[e_a], ∂_ψHdot[e_a])`, with its mixed half read
                // from the workspace's contraction of the axis tensor.
                let weights = &weights[psi_global];
                let mixed = &contractions[psi_global].1;
                for (a_idx, hdot_a) in base_axes.iter().enumerate() {
                    let beta_term = weights
                        .beta_information
                        .iter()
                        .zip(hdot_a.iter())
                        .map(|(&weight, &value)| weight * value)
                        .sum::<f64>();
                    let phi_psi_beta_a = beta_term + mixed[a_idx];
                    if !phi_psi_beta_a.is_finite() {
                        return Err(CustomFamilyError::trial_point(
                            "joint Jeffreys explicit mixed contraction produced a non-finite value",
                        ));
                    }
                    g[a_idx] -= phi_psi_beta_a;
                }
            } else if let (Some(base_axes), Some(pert_axes)) = (
                jeffreys_base_axis_derivatives.as_ref(),
                firth_pert_axis_derivatives.as_ref(),
            ) {
                if base_axes.len() != total || pert_axes.len() != total {
                    return Err(CustomFamilyError::trial_point(format!(
                        "explicit-psi Jeffreys axis batch lengths ({}, {}) != coefficient dimension {total}",
                        base_axes.len(),
                        pert_axes.len(),
                    )));
                }
                // The ambient trace weights depend on the snapshot spectrum and on
                // `∂_ψH_info` — NOT on the coefficient axis. One preparation serves
                // every axis; each axis pays only its own Frobenius contraction
                // (gam#979: this preparation used to run once per coefficient axis).
                let weights = plan.explicit_param_mixed_trace_weights(pert_info)?;
                for (a_idx, (hdot_a, psi_hdot_a)) in
                    base_axes.iter().zip(pert_axes.iter()).enumerate()
                {
                    let phi_psi_beta_a = weights.contract(hdot_a, psi_hdot_a)?;
                    g[a_idx] -= phi_psi_beta_a;
                }
            } else {
                // Typed capability path for families without a build-once
                // canonical batch. Exact and intentionally isolated from the
                // authoritative batched path above.
                // Both sets from one sweep each where the family can (gam#979);
                // the per-axis sweep is the fallback for a family that answers
                // one axis at a time.
                let batched = match (
                    family.joint_jeffreys_information_directional_derivative_all_axes_with_specs(
                        synced_states,
                        specs,
                    )?,
                    materialize_authoritative_psi_hessian_directional_derivatives_all_beta_axes(
                        family,
                        synced_states,
                        specs,
                        hyper_layout,
                        jeffreys_workspace.as_deref(),
                        psi_global,
                        total,
                    )?,
                ) {
                    (Some(hdots), Some(psi_hdots))
                        if hdots.len() == total && psi_hdots.len() == total =>
                    {
                        Some((hdots, psi_hdots))
                    }
                    _ => None,
                };
                if let Some((hdots, psi_hdots)) = batched {
                    let weights = plan.explicit_param_mixed_trace_weights(pert_info)?;
                    for a_idx in 0..total {
                        let phi_psi_beta_a =
                            weights.contract(&hdots[a_idx], &psi_hdots[a_idx])?;
                        g[a_idx] -= phi_psi_beta_a;
                    }
                } else {
                    // Prepared on the first axis the family actually serves, so an
                    // evaluation where every axis declines behaves exactly as before.
                    let mut weights: Option<
                        gam_solve::estimate::reml::jeffreys_subspace::JointJeffreysExplicitMixedTraceWeights,
                    > = None;
                    for a_idx in 0..total {
                        let mut e_a = Array1::<f64>::zeros(total);
                        e_a[a_idx] = 1.0;
                        let hdot_a = family
                            .joint_jeffreys_information_directional_derivative_with_specs(
                                synced_states,
                                specs,
                                &e_a,
                            )?;
                        let psi_hdot_a =
                            materialize_authoritative_psi_hessian_directional_derivative(
                                family,
                                synced_states,
                                specs,
                                hyper_layout,
                                jeffreys_workspace.as_deref(),
                                psi_global,
                                &e_a,
                                total,
                            )?;
                        if let (Some(hdot_a), Some(psi_hdot_a)) = (hdot_a, psi_hdot_a) {
                            if weights.is_none() {
                                weights =
                                    Some(plan.explicit_param_mixed_trace_weights(pert_info)?);
                            }
                            let prepared =
                                weights.as_ref().expect("weights prepared on this axis");
                            let phi_psi_beta_a = prepared.contract(&hdot_a, &psi_hdot_a)?;
                            g[a_idx] -= phi_psi_beta_a;
                        }
                    }
                }
            }
        }
        let ld_s = match (s_logdet_blocks, penalty_motion.as_ref()) {
            (Some(blocks), Some((block_idx, _, _, s_psi_local))) => {
                blocks[*block_idx].tau_gradient_component(s_psi_local)
            }
            _ => 0.0,
        };

        // Explicit ψ motion of the Jeffreys curvature. This is a dense
        // correction even when the likelihood's ψ Hessian drift is carried by
        // an operator, so build it from the unpenalized information derivative
        // and compose it onto either representation below. The old code formed
        // this only in the dense branch and used the penalty-augmented `dense_b`
        // as ∂ψH_info; operator-backed spatial axes therefore omitted the term
        // entirely, while dense axes could contaminate it with ∂ψS.
        let explicit_jeffreys_hphi = if let (Some((z_j, h_joint)), Some(pert_info)) = (
            jeffreys_hphi_ctx
                .as_ref()
                .filter(|_| jeffreys_info_depends_on_psi),
            firth_pert_info.as_ref(),
        ) {
            match (jeffreys_hphi_base.as_ref(), contracted_explicit_jeffreys.as_ref()) {
                (Some(base), Some(contractions)) => Some(
                    base.perturbation_derivative_from_axis_contractions(
                        pert_info,
                        &contractions[psi_global].0,
                    )?,
                ),
                (Some(base), None) => Some(base.perturbation_derivative_batched_axes(
                    pert_info,
                    firth_pert_axis_derivatives,
                )?),
                (None, _) => Some(
                    gam_solve::estimate::reml::jeffreys_subspace::joint_jeffreys_hphi_explicit_param_derivative(
                        h_joint.view(),
                        z_j.view(),
                        pert_info,
                        |dir: &Array1<f64>| {
                            family.joint_jeffreys_information_directional_derivative_with_specs(
                                synced_states,
                                specs,
                                dir,
                            )
                        },
                        |dir: &Array1<f64>| {
                            if !jeffreys_information_is_observed {
                                // The family's own information motion, linear in the direction.
                                return Ok(firth_pert_axis_derivatives.as_ref().map(|axes| {
                                    axes.iter().zip(dir.iter()).fold(
                                        Array2::<f64>::zeros((total, total)),
                                        |mut sum, (axis_derivative, &component)| {
                                            sum.scaled_add(component, axis_derivative);
                                            sum
                                        },
                                    )
                                }));
                            }
                            // Display boundary (gam#2689): the gam-solve
                            // explicit-parameter-derivative entry point takes
                            // `String`-erroring probes.
                            materialize_authoritative_psi_hessian_directional_derivative(
                                family,
                                synced_states,
                                specs,
                                hyper_layout,
                                jeffreys_workspace.as_deref(),
                                psi_global,
                                dir,
                                total,
                            )
                            .map_err(|error| error.to_string())
                        },
                    )?,
                ),
            }
        } else {
            None
        };

        // Build drift: use block-local representation when possible to avoid
        // materializing full p×p dense matrices.
        let drift = if let Some(operator) = psi_terms.hessian_psi_operator {
            let mut drift = if let Some((_, start, end, s_psi_local)) = penalty_motion {
                // No dense Hessian contribution — penalty is block-local, operator
                // (if present) handles the likelihood part. O(p_block²) fast path.
                HyperCoordDrift::from_block_local_and_operator(
                    s_psi_local,
                    start,
                    end,
                    total,
                    Some(operator),
                )
            } else {
                HyperCoordDrift::from_parts(None, Some(operator))
            };
            drift.dense = explicit_jeffreys_hphi;
            drift
        } else {
            // Dense Hessian term exists (e.g., from non-implicit family).
            // Add block-local penalty motion only for DesignPenalty axes.
            let mut dense_b = psi_terms.hessian_psi;
            if let Some((_, start, end, s_psi_local)) = penalty_motion {
                dense_b
                    .slice_mut(ndarray::s![start..end, start..end])
                    .scaled_add(1.0, &s_psi_local);
            }
            if let Some(explicit_hphi) = explicit_jeffreys_hphi {
                dense_b += &explicit_hphi;
            }
            HyperCoordDrift::from_parts(Some(dense_b), None)
        };

        coords.push(HyperCoord {
            a,
            g,
            drift,
            ld_s,
            b_depends_on_beta: !hessian_beta_independent,
            is_penalty_like: false,
            firth_g: None,
            tk_eta_fixed: None,
            tk_x_fixed: None,
        });
    }

    log::debug!(
        "[STAGE] build_psi_hyper_coords axis_count={} workspace_present={} elapsed={:.3}s",
        total_axes,
        psi_workspace.is_some(),
        build_psi_hyper_coords_start.elapsed().as_secs_f64(),
    );

    Ok(coords)
}

/// Build the direction-contracted ψψ second-order hook for the profiled θ-HVP
/// (#740).
///
/// Returns `Some(hook)` only when the family's psi workspace supplies a
/// combined-direction likelihood kernel (`second_order_terms_contracted`) that
/// covers every ψ basis axis; otherwise `None`, which keeps the outer-Hessian
/// operator on the exact per-pair `ext_ext_fn` assembly.
///
/// The hook produces, for the ψ-direction weights `α_ψ`, the
/// [`ContractedPsiSecondOrder`] ψψ-block contraction: it sums the family
/// likelihood contraction (from the workspace) with the generic ψψ penalty
/// motion, mirroring exactly the `α`-contraction of the per-pair `ext_ext`
/// callback's penalty terms (`½βᵀS_{ψiψj}β` into `objective`, `S_{ψiψj}β` into
/// `score`, `S_{ψiψj}` as a `BlockLocalDrift` into `hessian`, and the
/// `tau_hessian_component` into `ld_s`). Same-block-only, matching `ext_ext`.
///
/// `pub(crate)` so the #740 in-crate gate
/// `bernoulli_contracted_psi_hook_matches_per_pair_with_penalty` can assert the
/// generic penalty fold here equals `Σ_j α_j · build_psi_pair_callbacks().ext_ext(i, j)`.
///
/// Build the `(Z_J, H_info)` joint-Jeffreys/Firth context (gam#1607), mirroring
/// the inline construction in [`build_psi_hyper_coords`]. Returns `None` unless
/// the family uses the joint-Jeffreys term and exposes a dense joint Hessian, so
/// every non-Jeffreys / operator-only family is byte-unchanged.
/// The snapshot Jeffreys spectrum together with the per-ψ-axis information
/// derivatives `∂_{ψ_a}H_info|_β` and the ambient trace weights they induce.
///
/// The ψψ value second derivative `∂_{ψ_i}∂_{ψ_j}Φ` is `weights(ψ_i)` contracted
/// with `(∂_{ψ_j}H_info, ∂_{ψ_i}∂_{ψ_j}H_info)`. Both the spectrum and the
/// weights of a given first leg are fixed for the whole evaluation: the spectrum
/// by `(H_info, Z_J)` and the weights additionally by `∂_{ψ_i}H_info`, none of
/// which move with the second leg. gam#979: forming them inside the pair loop
/// cost one reduced-information eigendecomposition per PAIR — `axes²` of them
/// for one spectrum — which is what this cache removes. Each axis's weights are
/// prepared on first use, so an evaluation that never reaches an axis keeps its
/// exact previous outcome, including a stratum refusal it never provoked.
pub(crate) struct JeffreysPsiWeightCache {
    plan: gam_solve::estimate::reml::jeffreys_subspace::JointJeffreysPlan,
    /// `∂_{ψ_a}H_info|_β` for every ψ axis, in layout order.
    pub pert_first: Vec<Array2<f64>>,
    weights: Vec<
        std::sync::OnceLock<
            gam_solve::estimate::reml::jeffreys_subspace::JointJeffreysExplicitMixedTraceWeights,
        >,
    >,
}

impl JeffreysPsiWeightCache {
    /// Prepare the snapshot spectrum once and retain the axis derivatives.
    pub fn new(
        z_j: &Array2<f64>,
        h_joint: &Array2<f64>,
        pert_first: Vec<Array2<f64>>,
    ) -> Result<Self, CustomFamilyError> {
        let plan = gam_solve::estimate::reml::jeffreys_subspace::JointJeffreysPlan::prepare(
            h_joint.view(),
            z_j.view(),
        )?;
        let weights = (0..pert_first.len())
            .map(|_| std::sync::OnceLock::new())
            .collect();
        Ok(Self {
            plan,
            pert_first,
            weights,
        })
    }

    /// Number of ψ axes the cache carries derivatives for.
    #[must_use]
    pub fn axes(&self) -> usize {
        self.pert_first.len()
    }

    /// The ambient trace weights for first leg `axis`, prepared on first use.
    ///
    /// A concurrent first use recomputes rather than blocks; the result is a
    /// pure function of the plan and the axis derivative, so either writer
    /// stores the same weights.
    pub(crate) fn weights_for_axis(
        &self,
        axis: usize,
    ) -> Result<
        &gam_solve::estimate::reml::jeffreys_subspace::JointJeffreysExplicitMixedTraceWeights,
        CustomFamilyError,
    > {
        let slot = self.weights.get(axis).ok_or_else(|| {
            CustomFamilyError::trial_point(format!(
                "Jeffreys ψ weight cache has {} axes, asked for axis {axis}",
                self.weights.len()
            ))
        })?;
        if let Some(prepared) = slot.get() {
            return Ok(prepared);
        }
        let prepared = self
            .plan
            .explicit_param_mixed_trace_weights(&self.pert_first[axis])?;
        // `set` hands the weights back when a concurrent first use filled the
        // slot first. They are a pure function of the plan and this axis's
        // derivative, so whose copy the slot holds does not matter: the loser's
        // is dropped and every caller reads the stored one.
        if let Err(duplicate) = slot.set(prepared) {
            drop(duplicate);
        }
        Ok(slot.get().expect("weights stored for this axis"))
    }
}

pub(crate) fn build_jeffreys_hphi_ctx<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    synced_states: &[ParameterBlockState],
    specs: &[ParameterBlockSpec],
    hyper_layout: &CustomFamilyHyperLayout,
    total: usize,
) -> Result<Option<(Array2<f64>, Array2<f64>)>, CustomFamilyError> {
    if family.joint_jeffreys_term_required() && !hyper_layout.is_empty() {
        let ranges = block_param_ranges(specs);
        Ok(
            match (
                build_joint_jeffreys_subspace(family, specs, &ranges)?,
                family.joint_jeffreys_information_with_specs(synced_states, specs)?,
            ) {
                (Some(z), Some(h))
                    if z.nrows() == total && h.nrows() == total && h.ncols() == total =>
                {
                    Some((z, h))
                }
                _ => None,
            },
        )
    } else {
        Ok(None)
    }
}

pub fn build_contracted_psi_hook(
    specs: &[ParameterBlockSpec],
    hyper_layout: SharedCustomFamilyHyperLayout,
    beta_flat: &Array1<f64>,
    rho: &[f64],
    penalty_counts: &[usize],
    s_logdet_blocks: Option<&[PenaltyPseudologdet]>,
    psi_workspace: Option<Arc<dyn ExactNewtonJointPsiWorkspace>>,
    jeffreys_psi_workspace: JeffreysPsiWorkspace,
    jeffreys_ctx: Option<(Array2<f64>, Array2<f64>)>,
    explicit_curvature: Option<Arc<ExplicitJeffreysCurvatureDrifts>>,
) -> Result<Option<ContractedPsiSecondOrderFn>, CustomFamilyError> {
    // The contraction is a representation/cost choice for the family likelihood
    // ψψ second-order; without a contracted family kernel there is nothing to
    // accelerate, so decline (the per-pair `ext_ext_fn` path stays).
    let Some(workspace) = psi_workspace else {
        return Ok(None);
    };
    // gam#4313: the explicit Jeffreys ψψ terms read the full-data information motion when
    // the likelihood workspace reads a score subsample. Without a full-data workspace the
    // per-pair path, which reads the family's full-data hooks, serves them.
    let information_workspace: Option<Arc<dyn ExactNewtonJointPsiWorkspace>> =
        match (&jeffreys_psi_workspace, jeffreys_ctx.as_ref()) {
            (_, None) | (JeffreysPsiWorkspace::Likelihood, _) => None,
            (JeffreysPsiWorkspace::FullData(Some(full_data)), Some(_)) => {
                Some(Arc::clone(full_data))
            }
            (JeffreysPsiWorkspace::FullData(None), Some(_)) => {
                log::debug!(
                    "[outer-hvp contracted-psi] declined: the Jeffreys information has no \
                     full-data psi workspace"
                );
                return Ok(None);
            }
        };

    let total = beta_flat.len();
    let ranges = block_param_ranges(specs);
    let per_block = Arc::new(split_log_lambdas(
        &Array1::from_vec(rho.to_vec()),
        penalty_counts,
    )?);
    let per_block_lambdas = Arc::new(exact_lambdas_by_block(
        &per_block,
        "contracted psi log strength",
    )?);
    let beta_arc = Arc::new(beta_flat.clone());
    let ranges_arc = Arc::new(ranges);
    let s_logdet_block_cache = Arc::new(s_logdet_blocks.map(|blocks| blocks.to_vec()));

    // ψ → (block, local) location and block-local S_ψ for every ψ axis, built
    // once. `s_local` (block-local S_ψ) is reused for the τ-Hessian and as the
    // first leg of the bilinear `tr(S⁺ S_ψi S⁺ S_ψj)` penalty-logdet term.
    struct DesignPsiAxis {
        pub(crate) block: usize,
        pub(crate) local: usize,
        pub(crate) start: usize,
        pub(crate) end: usize,
        pub(crate) s_psi_local: Array2<f64>,
    }
    let mut axes: Vec<Option<DesignPsiAxis>> = Vec::with_capacity(hyper_layout.len());
    for axis_idx in 0..hyper_layout.len() {
        if let Some((block_idx, local_idx, deriv)) = hyper_layout.design_derivative(axis_idx) {
            let (start, end) = ranges_arc[block_idx];
            let p_block = end - start;
            let s_psi_local =
                assemble_block_local_s_psi(deriv, &per_block_lambdas[block_idx], p_block);
            axes.push(Some(DesignPsiAxis {
                block: block_idx,
                local: local_idx,
                start,
                end,
                s_psi_local,
            }));
        } else {
            axes.push(None);
        }
    }
    let axes = Arc::new(axes);
    let psi_dim = hyper_layout.len();
    if psi_dim == 0 {
        return Ok(None);
    }

    for axis_idx in 0..psi_dim {
        let mut basis = vec![0.0; psi_dim];
        basis[axis_idx] = 1.0;
        let Some(terms) = workspace.second_order_terms_contracted(&basis)? else {
            log::debug!(
                "[outer-hvp contracted-psi] declined: workspace does not cover psi basis axis {}",
                axis_idx
            );
            return Ok(None);
        };
        if terms.objective.len() != psi_dim
            || terms.score.nrows() != psi_dim
            || terms.score.ncols() != total
            || terms.hessian.len() != psi_dim
        {
            return Err(CustomFamilyError::trial_point(format!(
                "contracted ψψ hook basis probe shape mismatch at axis {axis_idx}: \
                 objective={}, score={}x{}, hessian={}, psi_dim={psi_dim}, beta_dim={total}",
                terms.objective.len(),
                terms.score.nrows(),
                terms.score.ncols(),
                terms.hessian.len(),
            )));
        }
        if let Some(information) = information_workspace.as_ref()
            && information.second_order_terms_contracted(&basis)?.is_none()
        {
            log::debug!(
                "[outer-hvp contracted-psi] declined: full-data Jeffreys workspace does not \
                 cover psi basis axis {axis_idx}"
            );
            return Ok(None);
        }
    }

    let hyper_layout = Arc::clone(&hyper_layout);

    // EXPLICIT Firth/Jeffreys ψψ VALUE second derivative context (gam#1607). The
    // outer LAML cost folds `−Φ(β̂)` with `Φ = ½ log|Z_Jᵀ H_info Z_J|₊` (gated),
    // and for a ψ length-scale that reshapes the design `H_info` depends on ψ
    // EXPLICITLY. The outer-Hessian ψψ block therefore needs the explicit second
    // derivative `−∂²_ψΦ` folded into each per-direction `objective[i]` (the
    // companion to the value gradient term `−∂_ψΦ` wired in
    // `build_psi_hyper_coords`). The exact contracted form for output row `i` and
    // applied ψ-direction `ψ(α)` is `−∂_{ψ_i}∂_{ψ(α)}Φ`, which the validated
    // Daleckii–Krein helper computes bilinearly from the three perturbations
    // `∂_{ψ_i}H_info`, `∂_{ψ(α)}H_info = Σ_j α_j ∂_{ψ_j}H_info`, and
    // `∂_{ψ_i}∂_{ψ(α)}H_info` (the contracted likelihood `hessian[i]`). We
    // precompute the per-axis first derivatives `∂_{ψ_j}H_info` here (β-fixed,
    // data-only — no penalty drift, matching the unpenalized Jeffreys info).
    // `None` (no Jeffreys term, or first-order terms unavailable) leaves a clean
    // / well-conditioned fit byte-unchanged.
    let firth_ctx: Option<Arc<JeffreysPsiWeightCache>> =
        match jeffreys_ctx {
            Some((z_j, h_joint))
                if z_j.nrows() == total && h_joint.nrows() == total && h_joint.ncols() == total =>
            {
                let first_workspace = information_workspace.as_ref().unwrap_or(&workspace);
                let first_terms: Option<Vec<ExactNewtonJointPsiTerms>> =
                    match first_workspace.first_order_terms_all()? {
                        Some(all) if all.len() == psi_dim => Some(all),
                        _ => {
                            let mut per_axis = Vec::with_capacity(psi_dim);
                            let mut ok = true;
                            for j in 0..psi_dim {
                                match first_workspace.first_order_terms(j)? {
                                    Some(t) => per_axis.push(t),
                                    None => {
                                        ok = false;
                                        break;
                                    }
                                }
                            }
                            if ok { Some(per_axis) } else { None }
                        }
                    };
                match first_terms {
                    Some(terms) => {
                        let pert_first: Vec<Array2<f64>> = terms
                            .iter()
                            .filter_map(|t| dense_psi_hessian(t, total))
                            .collect();
                        if pert_first.len() == psi_dim {
                            Some(Arc::new(JeffreysPsiWeightCache::new(
                                &z_j, &h_joint, pert_first,
                            )?))
                        } else {
                            None
                        }
                    }
                    None => None,
                }
            }
            _ => None,
        };

    let hook =
        move |alpha_psi: &[f64]| -> Result<Option<ContractedPsiSecondOrder>, CustomFamilyError> {
            if alpha_psi.len() != psi_dim {
                return Err(CustomFamilyError::trial_point(format!(
                    "contracted ψψ hook: alpha_psi length {} != psi_dim {psi_dim}",
                    alpha_psi.len()
                )));
            }
            // Family likelihood ψψ contraction (one combined-direction row pass).
            // The basis-axis probe above rejects partial kernels before the operator
            // skips per-pair ψψ tables; a decline here means the workspace violated
            // that coverage contract for a combined direction.
            let Some(likelihood) = workspace.second_order_terms_contracted(alpha_psi)? else {
                return Ok(None);
            };
            let mut objective = likelihood.objective;
            let mut score = likelihood.score;
            let mut ld_s = Array1::<f64>::zeros(psi_dim);
            // Per-output-row penalty drift `Σ_j α_j S_{ψi ψj}` (block-local),
            // composed onto the likelihood `hessian[i]` operator below.
            let mut hessian: Vec<DriftDerivResult> = likelihood.hessian;
            if objective.len() != psi_dim
                || score.nrows() != psi_dim
                || score.ncols() != total
                || hessian.len() != psi_dim
            {
                return Err(CustomFamilyError::trial_point(format!(
                    "contracted ψψ hook: family kernel shape mismatch (objective={}, score={}x{}, hessian={}, psi_dim={psi_dim}, beta_dim={total})",
                    objective.len(),
                    score.nrows(),
                    score.ncols(),
                    hessian.len(),
                )));
            }
            // `∂_{ψ_i}∂_{ψ(α)}H_info` on the rows that price `Φ` (gam#4313).
            let information_mixed: Option<Vec<Array2<f64>>> =
                match (firth_ctx.as_ref(), information_workspace.as_ref()) {
                    (Some(_), Some(information)) => {
                        let Some(terms) = information.second_order_terms_contracted(alpha_psi)?
                        else {
                            return Err(CustomFamilyError::trial_point(
                                "contracted ψψ hook: the full-data Jeffreys workspace declined a \
                                 combined psi direction its likelihood workspace serves",
                            ));
                        };
                        if terms.hessian.len() != psi_dim {
                            return Err(CustomFamilyError::trial_point(format!(
                                "contracted ψψ hook: full-data Jeffreys workspace returned {} \
                                 hessian rows, psi_dim={psi_dim}",
                                terms.hessian.len()
                            )));
                        }
                        Some(
                            terms
                                .hessian
                                .iter()
                                .map(|drift| densify_drift(drift, total))
                                .collect(),
                        )
                    }
                    _ => None,
                };

        for i in 0..psi_dim {
            // EXPLICIT Firth/Jeffreys ψψ VALUE second derivative (gam#1607):
            //   objective[i] -= ∂_{ψ_i}∂_{ψ(α)}Φ.
            // This applies to both design/penalty and family-owned axes.
            if let Some(jeffreys) = firth_ctx.as_ref() {
                let pert_i_alpha = match information_mixed.as_ref() {
                    Some(mixed) => mixed[i].clone(),
                    None => densify_drift(&hessian[i], total),
                };
                let mut pert_alpha = Array2::<f64>::zeros((total, total));
                for (j, &aj) in alpha_psi.iter().enumerate() {
                    if aj != 0.0 {
                        pert_alpha.scaled_add(aj, &jeffreys.pert_first[j]);
                    }
                }
                let phi_psi_psi = jeffreys
                    .weights_for_axis(i)?
                    .contract(&pert_alpha, &pert_i_alpha)?;
                objective[i] -= phi_psi_psi;
                if let Some(curvature) = explicit_curvature.as_ref() {
                    let (correction, score_correction) =
                        (curvature.psi_pair)(i, alpha_psi, &pert_i_alpha)?;
                    score.row_mut(i).scaled_add(-1.0, &score_correction);
                    hessian[i] = match &hessian[i] {
                        DriftDerivResult::Dense(matrix) => {
                            DriftDerivResult::Dense(matrix + &correction)
                        }
                        DriftDerivResult::Operator(operator) => {
                            DriftDerivResult::Operator(Arc::new(CompositeHyperOperator {
                                dense: Some(correction),
                                operators: vec![operator.clone()],
                                dim_hint: total,
                            }))
                        }
                    };
                }
            }

                // Family-owned axes have no generic penalty motion. Their complete
                // V_ij/g_ij/H_ij contribution is already in the workspace result.
                let Some(axis_i) = axes[i].as_ref() else {
                    continue;
                };
                let p_block = axis_i.end - axis_i.start;
                let beta_block = beta_arc.slice(s![axis_i.start..axis_i.end]).to_owned();
                // Combined same-block penalty second derivative
                //   S_{ψi ψ(α)}_local = Σ_{j: block_j == block_i} α_j S_{ψi ψj}_local,
                // and the combined first-leg penalty derivative
                //   S_ψ(α)_local = Σ_{j: block_j == block_i} α_j S_ψj_local
                // (the second leg of the bilinear penalty-logdet cross term).
                let mut s_psi_psi_alpha = Array2::<f64>::zeros((p_block, p_block));
                let mut s_psi_alpha = Array2::<f64>::zeros((p_block, p_block));
                for (j, axis_j) in axes.iter().enumerate() {
                    let Some(axis_j) = axis_j.as_ref() else {
                        continue;
                    };
                    let aj = alpha_psi[j];
                    if aj == 0.0 || axis_j.block != axis_i.block {
                        continue;
                    }
                    let deriv_i =
                        &hyper_layout.design_derivative_blocks()[axis_i.block][axis_i.local];
                    let s_ij = assemble_block_local_s_psi_psi(
                        deriv_i,
                        axis_j.local,
                        &per_block_lambdas[axis_i.block],
                        p_block,
                    );
                    s_psi_psi_alpha.scaled_add(aj, &s_ij);
                    s_psi_alpha.scaled_add(aj, &axis_j.s_psi_local);
                }

                // objective += 0.5 βᵀ S_{ψi ψ(α)} β  (matches ext_ext `a`).
                let s_beta = s_psi_psi_alpha.dot(&beta_block);
                objective[i] += 0.5 * beta_block.dot(&s_beta);
                // score[i] (block-local slice) += S_{ψi ψ(α)} β  (matches ext_ext `g`).
                {
                    let mut score_local = score.row_mut(i);
                    let mut slot = score_local.slice_mut(s![axis_i.start..axis_i.end]);
                    slot += &s_beta;
                }
                // hessian[i] += S_{ψi ψ(α)} as a block-local drift (matches the
                // ext_ext `b_operator` BlockLocalDrift composite).
                let block_drift: Arc<dyn HyperOperator> = Arc::new(BlockLocalDrift {
                    local: s_psi_psi_alpha.clone(),
                    start: axis_i.start,
                    end: axis_i.end,
                    total_dim: total,
                });
                let combined = match std::mem::replace(
                    &mut hessian[i],
                    DriftDerivResult::Operator(Arc::clone(&block_drift)),
                ) {
                    DriftDerivResult::Operator(existing) => {
                        DriftDerivResult::Operator(Arc::new(CompositeHyperOperator {
                            dense: None,
                            operators: vec![existing, block_drift],
                            dim_hint: total,
                        }))
                    }
                    DriftDerivResult::Dense(dense) => {
                        DriftDerivResult::Operator(Arc::new(CompositeHyperOperator {
                            dense: Some(dense),
                            operators: vec![block_drift],
                            dim_hint: total,
                        }))
                    }
                };
                hessian[i] = combined;

                // ld_s[i] += Σ_j α_j tau_hessian_component(S_ψi, S_ψj, S_{ψiψj})
                //         = tau_hessian_component(S_ψi, S_ψ(α), S_{ψi ψ(α)})
                // by the (linearity in the second leg + bilinearity of the cross)
                // of the τ-Hessian; matches the ext_ext `ld_s` contraction.
                if let Some(ref logdet_blocks) = *s_logdet_block_cache {
                    let pld = &logdet_blocks[axis_i.block];
                    ld_s[i] = pld.tau_hessian_component(
                        &axis_i.s_psi_local,
                        &s_psi_alpha,
                        Some(&s_psi_psi_alpha),
                    );
                }
            }

            Ok(Some(ContractedPsiSecondOrder {
                objective,
                score,
                hessian,
                ld_s,
            }))
        };

    // Display boundary (gam#2689): `ContractedPsiSecondOrderFn` is a gam-problem
    // alias over `Result<_, String>`, so the hook stays typed throughout and is
    // rendered exactly here, once, instead of at every `?` inside it.
    Ok(Some(
        Arc::new(move |alpha_psi: &[f64]| hook(alpha_psi).map_err(|error| error.to_string()))
            as ContractedPsiSecondOrderFn,
    ))
}

/// Build pair callbacks for ψ-ψ and ρ-ψ Hessian entries.
///
/// Returns two closures:
///
/// 1. **ext-ext** `(psi_i, psi_j) -> Result<HyperCoordPair, CustomFamilyError>`: second-order
///    fixed-β objects for a pair of ψ coordinates.
///
/// 2. **rho-ext** `(rho_k, psi_j) -> Result<HyperCoordPair, CustomFamilyError>`: mixed second-order
///    fixed-β objects for a ρ-ψ pair.
///
/// The closures capture (via `Arc`) shared references to penalty derivatives,
/// family state, and the penalty pseudo-inverse needed for logdet terms.
///
/// # Arguments
///
/// * `family` - The custom family instance (must be `Send + Sync + 'static`).
/// * `synced_states` - Synchronized block states at the current inner mode.
/// * `specs` - Parameter block specifications.
/// * `hyper_layout` - Typed global non-rho coordinate layout.
/// * `beta_flat` - Flattened joint coefficient vector at the inner mode.
/// * `rho` - Current log-smoothing parameters (flat).
/// * `penalty_counts` - Number of penalties per block.
/// * `s_logdet_blocks` - Optional exact block-local pseudologdet eigenspaces.
pub fn build_psi_pair_callbacks<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    synced_states: &[ParameterBlockState],
    specs: &[ParameterBlockSpec],
    hyper_layout: SharedCustomFamilyHyperLayout,
    beta_flat: &Array1<f64>,
    rho: &[f64],
    penalty_counts: &[usize],
    s_logdet_blocks: Option<&[PenaltyPseudologdet]>,
    psi_workspace: Option<Arc<dyn ExactNewtonJointPsiWorkspace>>,
    jeffreys_psi_workspace: JeffreysPsiWorkspace,
    jeffreys_ctx: Option<(Array2<f64>, Array2<f64>)>,
    explicit_curvature: Option<Arc<ExplicitJeffreysCurvatureDrifts>>,
) -> Result<
    (
        Box<dyn Fn(usize, usize) -> Result<HyperCoordPair, CustomFamilyError> + Send + Sync>,
        Box<dyn Fn(usize, usize) -> Result<HyperCoordPair, CustomFamilyError> + Send + Sync>,
    ),
    CustomFamilyError,
> {
    // Precompute shared data into Arc-wrapped clones for the closures.
    let ranges = block_param_ranges(specs);
    let total = beta_flat.len();
    let per_block = Arc::new(split_log_lambdas(
        &Array1::from_vec(rho.to_vec()),
        penalty_counts,
    )?);
    let per_block_lambdas = Arc::new(exact_lambdas_by_block(
        &per_block,
        "psi-pair callback log strength",
    )?);
    let specs_arc = Arc::new(specs.to_vec());
    let beta_arc = Arc::new(beta_flat.clone());
    let synced_arc = Arc::new(synced_states.to_vec());
    let ranges_arc = Arc::new(ranges);
    let family_arc = Arc::new(family.clone());

    let s_logdet_block_cache = Arc::new(s_logdet_blocks.map(|blocks| blocks.to_vec()));

    struct PsiPenaltyCacheEntry {
        pub(crate) block_idx: usize,
        pub(crate) local_idx: usize,
        pub(crate) start: usize,
        pub(crate) end: usize,
        /// Block-local S_ψ matrix, stored for use with `PenaltyPseudologdet` methods.
        pub(crate) s_local: Option<Array2<f64>>,
    }

    struct RhoPenaltyCacheEntry {
        pub(crate) block_idx: usize,
        pub(crate) penalty_idx: usize,
        pub(crate) start: usize,
        pub(crate) end: usize,
        /// Unscaled penalty matrix S_k for use with `PenaltyPseudologdet::rho_tau_hessian_component`.
        pub(crate) s_k_unscaled: Array2<f64>,
    }

    // Build the psi coordinate cache once. These block-local S_psi matrices are
    // reused by ψψ and ρψ callbacks, avoiding repeated assembly inside the
    // O(q²) ext-ext loop.
    let mut psi_penalty_cache: Vec<Option<PsiPenaltyCacheEntry>> =
        Vec::with_capacity(hyper_layout.len());
    for axis_idx in 0..hyper_layout.len() {
        if let Some((block_idx, local_idx, deriv)) = hyper_layout.design_derivative(axis_idx) {
            let (start, end) = ranges_arc[block_idx];
            let p_block = end - start;
            let s_local = assemble_block_local_s_psi(deriv, &per_block_lambdas[block_idx], p_block);
            // Store the block-local S_ψ matrix when penalty logdet is active;
            // PenaltyPseudologdet methods will handle pseudoinverse and leakage internally.
            let s_local_opt = if s_logdet_block_cache.is_some() {
                Some(s_local)
            } else {
                None
            };
            psi_penalty_cache.push(Some(PsiPenaltyCacheEntry {
                block_idx,
                local_idx,
                start,
                end,
                s_local: s_local_opt,
            }));
        } else {
            psi_penalty_cache.push(None);
        }
    }
    let psi_penalty_cache = Arc::new(psi_penalty_cache);

    // EXPLICIT Firth/Jeffreys ψψ VALUE second-derivative context (gam#1607). The
    // per-pair ext_ext `a` is the explicit β-fixed second derivative `∂_{ψ_i}∂_{ψ_j}V`,
    // so it must carry `−∂_{ψ_i}∂_{ψ_j}Φ` to stay the exact derivative of the
    // ψ-gradient term `−∂_{ψ_i}Φ` that `build_psi_hyper_coords` adds to each coord's
    // `a` (otherwise the outer Hessian diverges from the FD of the gradient on the
    // per-pair Hessian path — the contracted-hook path carries the matching term in
    // `build_contracted_psi_hook`). We precompute the per-axis first derivatives
    // `∂_{ψ_j}H_info` (β-fixed, data-only, NO penalty drift — the Jeffreys info is the
    // unpenalized data Hessian), keyed by global ψ axis in the SAME order the cache /
    // `build_psi_hyper_coords` use. `None` (no Jeffreys term, or a first-order axis
    // term that can't be materialized total×total — matching the gradient term's own
    // availability gate) leaves a clean / well-conditioned fit byte-unchanged.
    // gam#2922: `hessian_psi` moves the observed joint Hessian; another information moves by
    // the family's own derivatives.
    let jeffreys_information_is_observed = family.joint_jeffreys_information_matches_observed_hessian();
    // gam#4313: `∂_ψH_info` and `∂²_ψH_info` on the rows that price `Φ`.
    let jeffreys_reads_likelihood = matches!(jeffreys_psi_workspace, JeffreysPsiWorkspace::Likelihood);
    let jeffreys_workspace: Option<Arc<dyn ExactNewtonJointPsiWorkspace>> =
        jeffreys_psi_workspace.information_workspace(psi_workspace.as_ref());
    let firth_pair_ctx: Option<Arc<JeffreysPsiWeightCache>> =
        match jeffreys_ctx {
            Some((z_j, h_joint))
                if z_j.nrows() == total && h_joint.nrows() == total && h_joint.ncols() == total =>
            {
                let psi_dim = hyper_layout.len();
                let batched_first: Option<Vec<ExactNewtonJointPsiTerms>> =
                    match jeffreys_workspace.as_ref() {
                        Some(ws) if jeffreys_information_is_observed => ws.first_order_terms_all()?,
                        _ => None,
                    };
                if let Some(all) = batched_first.as_ref()
                    && all.len() != psi_dim
                {
                    return Err(CustomFamilyError::trial_point(format!(
                        "custom-family hyper workspace returned {} first-order axes for layout length {psi_dim}",
                        all.len()
                    )));
                }
                let mut pert_first: Vec<Array2<f64>> = Vec::with_capacity(psi_dim);
                let mut ok = true;
                for axis in 0..psi_dim {
                    if !jeffreys_information_is_observed {
                        pert_first.push(
                            family
                                .joint_jeffreys_information_psi_derivative(
                                    synced_states,
                                    specs,
                                    &hyper_layout,
                                    axis,
                                )?
                                .published()
                                .map_err(|reason| unpublished_jeffreys_information_psi_motion(axis, &reason))?,
                        );
                        continue;
                    }
                    let terms = if let Some(all) = batched_first.as_ref() {
                        all[axis].clone()
                    } else if let Some(ws) = jeffreys_workspace.as_ref() {
                        if let Some(t) = ws.first_order_terms(axis)? {
                            t
                        } else {
                            family
                                .exact_newton_joint_psi_terms(
                                    synced_states,
                                    specs,
                                    &hyper_layout,
                                    axis,
                                )?
                                .ok_or_else(|| {
                                    format!(
                                        "typed hyper axis {axis} has no exact first-order terms"
                                    )
                                })?
                        }
                    } else {
                        family
                            .exact_newton_joint_psi_terms(
                                synced_states,
                                specs,
                                &hyper_layout,
                                axis,
                            )?
                            .ok_or_else(|| {
                                format!("typed hyper axis {axis} has no exact first-order terms")
                            })?
                    };
                    match dense_psi_hessian(&terms, total) {
                        Some(info) => pert_first.push(info),
                        None => {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok {
                    Some(Arc::new(JeffreysPsiWeightCache::new(
                        &z_j, &h_joint, pert_first,
                    )?))
                } else {
                    None
                }
            }
            _ => None,
        };

    // Admission before allocation: the ρ-penalty cache densifies every block
    // penalty and holds them for the whole outer optimization, so its
    // aggregate footprint is charged on the process-wide ledger up front and
    // stays reserved for exactly the cache's lifetime (the `Governed` wrapper
    // couples the reservation to the Vec). A refusal is typed evidence the
    // joint budget cannot fit this dense cache right now.
    let rho_penalty_cache_bytes: usize = penalty_counts
        .iter()
        .enumerate()
        .flat_map(|(block_idx, &count)| (0..count).map(move |penalty_idx| (block_idx, penalty_idx)))
        .map(|(block_idx, penalty_idx)| {
            let (nrows, ncols) = specs_arc[block_idx].penalties[penalty_idx].shape();
            nrows
                .saturating_mul(ncols)
                .saturating_mul(std::mem::size_of::<f64>())
        })
        .fold(0usize, usize::saturating_add);
    let rho_penalty_reservation = gam_runtime::resource::MemoryGovernor::global()
        .try_reserve(
            rho_penalty_cache_bytes,
            "custom_family::psi_hyper::rho_penalty_cache",
        )
        .map_err(|err| {
            CustomFamilyError::trial_point(format!(
                "rho-penalty dense cache refused by memory governor: {err}"
            ))
        })?;
    let mut rho_penalty_cache: Vec<RhoPenaltyCacheEntry> = Vec::new();
    for (block_idx, &count) in penalty_counts.iter().enumerate() {
        let (start, end) = ranges_arc[block_idx];
        for penalty_idx in 0..count {
            let s_k_unscaled = specs_arc[block_idx].penalties[penalty_idx].to_dense();
            rho_penalty_cache.push(RhoPenaltyCacheEntry {
                block_idx,
                penalty_idx,
                start,
                end,
                s_k_unscaled,
            });
        }
    }
    let rho_penalty_cache = Arc::new(rho_penalty_reservation.bind(rho_penalty_cache));

    // A family-owned coordinate changes likelihood geometry directly.  Every
    // pair touching one therefore requires explicit V_ij/g_ij/H_ij coverage;
    // treating a missing pair as zero would silently certify a different
    // objective.  Probe coverage while this constructor can still return a
    // typed error.  The immutable workspace may cache the corresponding row
    // program, so the callback's later lookup remains cheap.
    let mut family_pair_cache =
        vec![
            vec![None::<ExactNewtonJointPsiSecondOrderTerms>; hyper_layout.len()];
            hyper_layout.len()
        ];
    for i in 0..hyper_layout.len() {
        for j in i..hyper_layout.len() {
            if hyper_layout.family_axis(i).is_none() && hyper_layout.family_axis(j).is_none() {
                continue;
            }
            let pair = if let Some(workspace) = psi_workspace.as_ref() {
                workspace.second_order_terms(i, j)?
            } else {
                family.exact_newton_joint_psisecond_order_terms(
                    synced_states,
                    specs,
                    &hyper_layout,
                    i,
                    j,
                )?
            };
            let pair = pair.ok_or_else(|| {
                format!("typed family hyper pair ({i}, {j}) has no exact V_ij/g_ij/H_ij terms")
            })?;
            family_pair_cache[i][j] = Some(pair.clone());
            family_pair_cache[j][i] = Some(pair);
        }
    }
    let family_pair_cache = Arc::new(family_pair_cache);

    // ψ-ψ pair callback
    let ext_ext = {
        let per_block_lambdas = Arc::clone(&per_block_lambdas);
        let hyper_layout = Arc::clone(&hyper_layout);
        let specs_arc = Arc::clone(&specs_arc);
        let beta_arc = Arc::clone(&beta_arc);
        let synced_arc = Arc::clone(&synced_arc);
        let s_logdet_block_cache = Arc::clone(&s_logdet_block_cache);
        let psi_penalty_cache = Arc::clone(&psi_penalty_cache);
        let family_arc = Arc::clone(&family_arc);
        let psi_workspace = psi_workspace.clone();
        let jeffreys_workspace = jeffreys_workspace.clone();
        let firth_pair_ctx = firth_pair_ctx.clone();
        let family_pair_cache = Arc::clone(&family_pair_cache);

        Box::new(
            move |psi_i: usize, psi_j: usize| -> Result<HyperCoordPair, CustomFamilyError> {
                if psi_i >= hyper_layout.len() || psi_j >= hyper_layout.len() {
                    return Err(CustomFamilyError::trial_point(format!(
                        "typed hyper pair index out of bounds: ({psi_i}, {psi_j}) for {} axes",
                        hyper_layout.len()
                    )));
                }
                let cache_i = psi_penalty_cache[psi_i].as_ref();
                let cache_j = psi_penalty_cache[psi_j].as_ref();

                // Get family-provided second-order likelihood terms.
                let family_pair_required = hyper_layout.family_axis(psi_i).is_some()
                    || hyper_layout.family_axis(psi_j).is_some();
                let psi2 = if family_pair_required {
                    Some(family_pair_cache[psi_i][psi_j].clone().ok_or_else(|| {
                    format!(
                        "typed family hyper pair ({psi_i}, {psi_j}) was not retained by its validated pair cache"
                    )
                })?)
                } else {
                    let terms = if let Some(workspace) = psi_workspace.as_ref() {
                        workspace.second_order_terms(psi_i, psi_j)
                    } else {
                        family_arc.exact_newton_joint_psisecond_order_terms(
                            &synced_arc,
                            &specs_arc,
                            &hyper_layout,
                            psi_i,
                            psi_j,
                        )
                    };
                    terms.map_err(|error| {
                    format!(
                        "typed design hyper pair ({psi_i}, {psi_j}) failed during immutable Hessian assembly: {error}"
                    )
                })?
                };

                let (obj_ll, score_ll, hess_ll, hess_ll_op) = match psi2 {
                    Some(t) => (
                        t.objective_psi_psi,
                        t.score_psi_psi,
                        t.hessian_psi_psi,
                        t.hessian_psi_psi_operator,
                    ),
                    None => (
                        0.0,
                        Array1::zeros(total),
                        Array2::zeros((total, total)),
                        None,
                    ),
                };

                let mut a = obj_ll;
                let mut g = score_ll;
                let mut b_mat = hess_ll;
                let mut b_operator = hess_ll_op;
                if g.len() != total {
                    return Err(CustomFamilyError::trial_point(format!(
                        "typed hyper pair ({psi_i}, {psi_j}) returned score length {}, expected {total}",
                        g.len()
                    )));
                }
                if b_mat.dim() != (0, 0) && b_mat.dim() != (total, total) {
                    return Err(CustomFamilyError::trial_point(format!(
                        "typed hyper pair ({psi_i}, {psi_j}) returned dense Hessian shape {:?}, expected (0, 0) or ({total}, {total})",
                        b_mat.dim()
                    )));
                }

                // EXPLICIT Firth/Jeffreys ψψ VALUE second derivative (gam#1607):
                //   a -= ∂_{ψ_i}∂_{ψ_j}Φ
                // the per-pair companion to the gradient term `−∂_{ψ_i}Φ` added to each
                // coord's `a` in `build_psi_hyper_coords` (and to the contracted-hook
                // `objective[i]` in `build_contracted_psi_hook`). Computed from the
                // β-fixed perturbations `∂_{ψ_i}H_info` / `∂_{ψ_j}H_info` (pert_first) and
                // the UNPENALIZED mixed second `∂_{ψ_i}∂_{ψ_j}H_info` (`b_mat`/`b_operator`
                // captured HERE, before the `S_{ψ_i ψ_j}` penalty drift is folded in below
                // — the Jeffreys info is the unpenalized data Hessian). The helper returns
                // `0.0` when the conditioning gate skips the term, so a clean fit is
                // byte-unchanged. Invalid shape/eigensystem evidence propagates through
                // the pair callback together with workspace failures.
                if let Some(jeffreys) = firth_pair_ctx.as_ref()
                    && psi_i < jeffreys.axes()
                    && psi_j < jeffreys.axes()
                {
                    let pert_ij_opt: Option<Array2<f64>> =
                        if !jeffreys_information_is_observed {
                            Some(
                                family_arc
                                    .joint_jeffreys_information_psi_second_derivative(
                                        &synced_arc,
                                        &specs_arc,
                                        &hyper_layout,
                                        psi_i,
                                        psi_j,
                                    )?
                                    .published()
                                    .map_err(|reason| {
                                        unpublished_jeffreys_information_psi_motion(psi_i, &reason)
                                    })?,
                            )
                        } else if jeffreys_reads_likelihood {
                            dense_psi_psi_hessian(&b_mat, b_operator.as_ref(), total)
                        } else {
                            let terms = match jeffreys_workspace.as_ref() {
                                Some(workspace) => workspace.second_order_terms(psi_i, psi_j)?,
                                None => family_arc.exact_newton_joint_psisecond_order_terms(
                                    &synced_arc,
                                    &specs_arc,
                                    &hyper_layout,
                                    psi_i,
                                    psi_j,
                                )?,
                            };
                            match terms {
                                Some(t) => dense_psi_psi_hessian(
                                    &t.hessian_psi_psi,
                                    t.hessian_psi_psi_operator.as_ref(),
                                    total,
                                ),
                                None => Some(Array2::zeros((total, total))),
                            }
                        };
                    if let Some(pert_ij) = pert_ij_opt {
                        let phi_psi_psi = jeffreys
                            .weights_for_axis(psi_i)
                            .and_then(|weights| {
                                weights
                                    .contract(&jeffreys.pert_first[psi_j], &pert_ij)
                                    .map_err(CustomFamilyError::from)
                            })
                            .map_err(|error| {
                                format!(
                                    "typed hyper pair ({psi_i}, {psi_j}) Jeffreys second derivative failed: {error}"
                                )
                            })?;
                        a -= phi_psi_psi;
                        if let Some(curvature) = explicit_curvature.as_ref() {
                            let mut alpha = vec![0.0; hyper_layout.len()];
                            alpha[psi_j] = 1.0;
                            let (correction, score_correction) = (curvature.psi_pair)(psi_i, &alpha, &pert_ij)?;
                            g -= &score_correction;
                            if b_mat.dim() == (total, total) {
                                b_mat += &correction;
                            } else {
                                b_operator = Some(Arc::new(CompositeHyperOperator {
                                    dense: Some(correction),
                                    operators: b_operator.into_iter().collect(),
                                    dim_hint: total,
                                }));
                            }
                        }
                    }
                }

                // Assemble S_{ψ_i ψ_j} only on the touched block.
                let ld_s = if let (Some(cache_i), Some(cache_j)) = (cache_i, cache_j)
                    && cache_i.block_idx == cache_j.block_idx
                {
                    let p_block = cache_i.end - cache_i.start;
                    let deriv_i = &hyper_layout.design_derivative_blocks()[cache_i.block_idx]
                        [cache_i.local_idx];
                    let s_local = assemble_block_local_s_psi_psi(
                        deriv_i,
                        cache_j.local_idx,
                        &per_block_lambdas[cache_i.block_idx],
                        p_block,
                    );

                    let beta_block = beta_arc.slice(s![cache_i.start..cache_i.end]).to_owned();
                    let s_ij_beta_local = s_local.dot(&beta_block);
                    a += 0.5 * beta_block.dot(&s_ij_beta_local);
                    {
                        let mut g_local = g.slice_mut(s![cache_i.start..cache_i.end]);
                        g_local += &s_ij_beta_local;
                    }
                    // The S_{ψ_i ψ_j} block contribution attaches to the dense
                    // Hessian when the family returned a dense `b_mat`, and to
                    // the operator-backed Hessian (via a `BlockLocalDrift`
                    // composite) when the family returned `hessian_psi_psi`
                    // empty alongside an operator. Slicing into a `(0, 0)`
                    // dense matrix would otherwise panic in the matrix-free
                    // path that survival-marginal-slope and other operator-
                    // backed families use.
                    if b_mat.nrows() > 0 {
                        let mut b_local = b_mat
                            .slice_mut(s![cache_i.start..cache_i.end, cache_i.start..cache_i.end]);
                        b_local += &s_local;
                    } else {
                        let block_drift: Arc<dyn HyperOperator> = Arc::new(BlockLocalDrift {
                            local: s_local.clone(),
                            start: cache_i.start,
                            end: cache_i.end,
                            total_dim: total,
                        });
                        b_operator = Some(match b_operator.take() {
                            Some(existing) => Arc::new(CompositeHyperOperator {
                                dense: None,
                                operators: vec![existing, block_drift],
                                dim_hint: total,
                            })
                                as Arc<dyn HyperOperator>,
                            None => block_drift,
                        });
                    }

                    if let Some(ref logdet_blocks) = *s_logdet_block_cache {
                        let pld = &logdet_blocks[cache_i.block_idx];
                        let s_psi_i = cache_i
                        .s_local
                        .as_ref()
                        .ok_or_else(|| {
                            format!(
                                "typed hyper axis {psi_i} has no cached S_psi for active penalty logdet"
                            )
                        })?;
                        let s_psi_j = cache_j
                        .s_local
                        .as_ref()
                        .ok_or_else(|| {
                            format!(
                                "typed hyper axis {psi_j} has no cached S_psi for active penalty logdet"
                            )
                        })?;
                        // τ-Hessian: tr(S⁺ S_{ψi ψj}) − tr(S⁺ S_ψi S⁺ S_ψj) + 2 tr(Σ₊⁻² L_i L_j^T)
                        pld.tau_hessian_component(s_psi_i, s_psi_j, Some(&s_local))
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };

                Ok(HyperCoordPair {
                    a,
                    g,
                    b_mat,
                    b_operator,
                    ld_s,
                })
            },
        )
            as Box<dyn Fn(usize, usize) -> Result<HyperCoordPair, CustomFamilyError> + Send + Sync>
    };

    // ρ-ψ pair callback
    let rho_ext = {
        let per_block_lambdas = Arc::clone(&per_block_lambdas);
        let hyper_layout = Arc::clone(&hyper_layout);
        let beta_arc = Arc::clone(&beta_arc);
        let psi_penalty_cache = Arc::clone(&psi_penalty_cache);
        let rho_penalty_cache = Arc::clone(&rho_penalty_cache);
        let s_logdet_block_cache = Arc::clone(&s_logdet_block_cache);

        Box::new(
            move |rho_k: usize, psi_j: usize| -> Result<HyperCoordPair, CustomFamilyError> {
                if rho_k >= rho_penalty_cache.len() || psi_j >= hyper_layout.len() {
                    return Err(CustomFamilyError::trial_point(format!(
                        "rho×typed-hyper pair index out of bounds: ({rho_k}, {psi_j}) for {} rho and {} non-rho axes",
                        rho_penalty_cache.len(),
                        hyper_layout.len()
                    )));
                }
                let rho_cache = &rho_penalty_cache[rho_k];
                let psi_cache = psi_penalty_cache[psi_j].as_ref();
                let mut a = 0.0;
                let mut g = Array1::<f64>::zeros(total);
                let mut b_mat = Array2::<f64>::zeros((total, total));

                // S_{ρ_k, ψ_j} = λ_k ∂S_k/∂ψ_j.
                // Only nonzero when both coordinates share the same block and the
                // ψ derivative touches the k-th penalty.
                let ld_s = if let Some(psi_cache) = psi_cache
                    && rho_cache.block_idx == psi_cache.block_idx
                {
                    let p_block = rho_cache.end - rho_cache.start;
                    let deriv = &hyper_layout.design_derivative_blocks()[psi_cache.block_idx]
                        [psi_cache.local_idx];
                    let lambda_k = per_block_lambdas[rho_cache.block_idx][rho_cache.penalty_idx];
                    let local = if let Some(ref components) = deriv.s_psi_penalty_components {
                        let mut m = Array2::<f64>::zeros((p_block, p_block));
                        for (penalty_idx, s_part) in components {
                            if *penalty_idx == rho_cache.penalty_idx {
                                s_part.add_scaled_to(lambda_k, &mut m);
                            }
                        }
                        m
                    } else if let Some(ref components) = deriv.s_psi_components {
                        let mut m = Array2::<f64>::zeros((p_block, p_block));
                        for (penalty_idx, s_part) in components {
                            if *penalty_idx == rho_cache.penalty_idx {
                                m.scaled_add(lambda_k, s_part);
                            }
                        }
                        m
                    } else if deriv.penalty_index == Some(rho_cache.penalty_idx) {
                        deriv.s_psi.mapv(|v| lambda_k * v)
                    } else {
                        Array2::<f64>::zeros((p_block, p_block))
                    };

                    let beta_block = beta_arc
                        .slice(s![rho_cache.start..rho_cache.end])
                        .to_owned();
                    let s_kj_beta_local = local.dot(&beta_block);
                    a = 0.5 * beta_block.dot(&s_kj_beta_local);
                    {
                        let mut g_local = g.slice_mut(s![rho_cache.start..rho_cache.end]);
                        g_local += &s_kj_beta_local;
                    }
                    {
                        let mut b_local = b_mat.slice_mut(s![
                            rho_cache.start..rho_cache.end,
                            rho_cache.start..rho_cache.end
                        ]);
                        b_local += &local;
                    }

                    if let Some(ref logdet_blocks) = *s_logdet_block_cache {
                        let pld = &logdet_blocks[rho_cache.block_idx];
                        let s_psi_j = psi_cache
                        .s_local
                        .as_ref()
                        .ok_or_else(|| {
                            format!(
                                "typed hyper axis {psi_j} has no cached S_psi for active penalty logdet"
                            )
                        })?;
                        // ∂S_k/∂ψ_j (unscaled): extract from local by dividing out λ_k.
                        // A strength is `exp(ρ)`, positive unless it has underflowed to
                        // exactly zero; that is the one case with no `S_k/λ_k`.
                        let ds_k_dpsi = if lambda_k != 0.0 {
                            Some(local.mapv(|v| v / lambda_k))
                        } else {
                            None
                        };
                        // Mixed ρ×τ Hessian: λ_k [tr(S⁺ ∂S_k/∂ψ_j) − tr(S⁺ S_k S⁺ S_ψj)]
                        pld.rho_tau_hessian_component(
                            &rho_cache.s_k_unscaled,
                            lambda_k,
                            s_psi_j,
                            ds_k_dpsi.as_ref(),
                        )
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };

                Ok(HyperCoordPair {
                    a,
                    g,
                    b_mat,
                    b_operator: None,
                    ld_s,
                })
            },
        )
            as Box<dyn Fn(usize, usize) -> Result<HyperCoordPair, CustomFamilyError> + Send + Sync>
    };

    Ok((ext_ext, rho_ext))
}

/// Build the `M_i\[u\] = D_β B_i\[u\]` callback for ψ coordinates.
///
/// This wraps `family.exact_newton_joint_psihessian_directional_derivative`
/// into the unified `FixedDriftDerivFn` signature. For each external
/// (ψ) coordinate index `ext_idx`, calling `f(ext_idx, &direction)` returns
/// `Some(D_β H_ψ[u])` when the family provides it, or `None` otherwise.
///
/// The returned closure also adds the penalty-side β-drift when the ψ
/// coordinate moves realized penalties: `D_β S_ψ[u] = 0` for ψ that
/// only enters via the likelihood, so the penalty contribution vanishes
/// and the callback delegates entirely to the family hook. (Penalty
/// matrices S_ψ do not depend on β, so their β-directional derivative
/// is zero.)
///
/// # Returns
///
/// `Some(callback)` when the family potentially provides the drift term.
/// `None` when the family is Gaussian (B_i is β-independent for all
/// coordinates, so M_i ≡ 0).
pub(crate) fn build_psi_drift_deriv_callback<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    synced_states: &[ParameterBlockState],
    specs: &[ParameterBlockSpec],
    hyper_layout: SharedCustomFamilyHyperLayout,
    hessian_beta_independent: bool,
    psi_workspace: Option<Arc<dyn ExactNewtonJointPsiWorkspace>>,
    explicit_curvature: Option<Arc<ExplicitJeffreysCurvatureDrifts>>,
) -> Result<Option<FixedDriftDerivFn>, CustomFamilyError> {
    if hessian_beta_independent {
        // Likelihood Hessian is β-independent; M_i ≡ 0.
        return Ok(None);
    }

    let synced_arc = Arc::new(synced_states.to_vec());
    let specs_arc = Arc::new(specs.to_vec());
    let family_arc = Arc::new(family.clone());
    let psi_workspace = psi_workspace;

    let typed_drift = move |ext_idx: usize,
                            direction: &Array1<f64>|
          -> Result<Option<DriftDerivResult>, CustomFamilyError> {
        // The family hook takes a psi index (0-based within ψ coordinates)
        // and a flattened coefficient direction.
        let result = if let Some(workspace) = psi_workspace.as_ref() {
            workspace.hessian_directional_derivative(ext_idx, direction)
        } else {
            family_arc
                .exact_newton_joint_psihessian_directional_derivative(
                    &synced_arc,
                    &specs_arc,
                    &hyper_layout,
                    ext_idx,
                    direction,
                )
                .map(|drift| drift.map(DriftDerivResult::Dense))
        };
        let correction = explicit_curvature
            .as_ref()
            .map(|curvature| (curvature.beta_psi)(ext_idx, direction))
            .transpose()?;
        match (result?, correction) {
            (Some(DriftDerivResult::Dense(matrix)), Some(correction)) => {
                Ok(Some(DriftDerivResult::Dense(matrix + correction)))
            }
            (Some(DriftDerivResult::Operator(operator)), Some(correction)) => Ok(Some(
                DriftDerivResult::Operator(Arc::new(CompositeHyperOperator {
                    dim_hint: correction.nrows(),
                    dense: Some(correction),
                    operators: vec![operator],
                })),
            )),
            (None, Some(correction)) => Ok(Some(DriftDerivResult::Dense(correction))),
            (Some(drift), None) => Ok(Some(drift)),
            (None, None) if hyper_layout.family_axis(ext_idx).is_some() => {
                Err(CustomFamilyError::trial_point(format!(
                    "family-owned hyper axis {ext_idx} has no exact D_beta H_i[u] term for the requested direction"
                )))
            }
            (None, None) => Ok(None),
        }
    };
    // Display boundary (gam#2689): `FixedDriftDerivFn` is a gam-problem alias
    // over `Result<_, String>`; the drift closure stays typed and is rendered
    // exactly once, here.
    Ok(Some(Box::new(
        move |ext_idx: usize, direction: &Array1<f64>| {
            typed_drift(ext_idx, direction).map_err(|error| error.to_string())
        },
    )))
}

pub(crate) fn evaluate_custom_family_hyper_internal<
    F: CustomFamily + Clone + Send + Sync + 'static,
>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    penalty_counts: &[usize],
    rho_current: &Array1<f64>,
    hyper_layout: &CustomFamilyHyperLayout,
    warm_start: Option<&ConstrainedWarmStart>,
    rho_prior: gam_problem::RhoPrior,
    eval_mode: EvalMode,
) -> Result<OuterObjectiveEvalResult, CustomFamilyError> {
    evaluate_custom_family_hyper_internal_shared(
        family,
        specs,
        options,
        penalty_counts,
        rho_current,
        Arc::new(hyper_layout.clone()),
        warm_start,
        rho_prior,
        eval_mode,
        None,
    )
}

/// The options the ρ-only Laplace criterion's coefficient mode is solved to, where they differ
/// from the caller's: `Some` with `inner_tol` tightened to the stationarity floor, `None` when the
/// caller's options already are the criterion's.
///
/// gam#1820: for a COUPLED family whose joint Hessian depends on β, the
/// exact-Newton LAML outer GRADIENT `½tr(H⁻¹Ḣ)` — including its `D_βH[β_i]`
/// mode-response coupling across blocks — and the inner KKT-residual
/// correction are only mutually consistent at a JOINT-stationary β̂. The
/// inner solve certifies joint stationarity only to `inner_tol` (default
/// 1e-6 ⇒ ‖r‖≈3e-9; a deliberately loose 1e-3 ⇒ ‖r‖≈1.5e-4), and that
/// residual desyncs the analytic trace-gradient from all three autodiff
/// engines / the joint-stationarity requirement. The joint-Newton mode
/// converges quadratically, so tightening the criterion's inner solve to
/// a stationarity floor costs ~one extra step while pinning β̂ at the true
/// optimum where the trace-gradient's block-coupled `D_βH` term is exact.
/// The same accuracy is required for value-only line searches: log|H(β)|
/// has first-order sensitivity to coefficient error even though the
/// penalized likelihood is stationary. Evaluating values at a coarser mode
/// therefore changes the objective seen by the line search relative to its
/// analytic gradient. Coefficient quality belongs to the criterion, not to
/// the requested derivative order (#2668).
/// Restricted to the ρ-only joint path (`psi_dim == 0`): ψ-bearing
/// evaluations already pass through the monotone caller-authority rule in
/// `derivative_quality_options_and_warm_start`; this rule must not impose a
/// second, competing coefficient-quality policy.
///
/// A corrector whose mode the criterion will price solves to these options, so the evaluator
/// consumes the mode as it is instead of solving it again (gam#2973).
pub(crate) fn criterion_inner_solve_options<F: CustomFamily + ?Sized>(
    family: &F,
    options: &BlockwiseFitOptions,
    psi_dim: usize,
) -> Option<BlockwiseFitOptions> {
    const JOINT_LAML_INNER_TOL_FLOOR: f64 = 1e-11;
    let tighten_inner_for_laml = psi_dim == 0
        && include_exact_newton_logdet_h(family, options)
        && family.has_explicit_joint_hessian()
        && options.inner_tol > JOINT_LAML_INNER_TOL_FLOOR;
    tighten_inner_for_laml.then(|| {
        let mut tightened = options.clone();
        tightened.inner_tol = JOINT_LAML_INNER_TOL_FLOOR;
        tightened
    })
}

/// Evaluate the rho-only Laplace criterion in `eval_mode` from a coefficient mode this caller
/// already owns.
///
/// Continuation correctors deliberately produce no determinant artifacts. The
/// endpoint, however, is judged by the same complete criterion as every normal
/// outer evaluation. Consuming the owned mode here avoids a second
/// coefficient solve while leaving the authoritative joint outer evaluator in
/// sole ownership of the endpoint logdet and prior scalar. A derivative-bearing
/// evaluation also files the mode's IFT tangent, which a branch continuation's
/// next sub-step predicts from (gam#2973).
pub(crate) fn evaluate_custom_family_hyper_from_coefficient_mode<
    F: CustomFamily + Clone + Send + Sync + 'static,
>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    penalty_counts: &[usize],
    rho_current: &Array1<f64>,
    rho_prior: gam_problem::RhoPrior,
    inner: BlockwiseInnerResult,
    eval_mode: EvalMode,
) -> Result<OuterObjectiveEvalResult, CustomFamilyError> {
    let hyper_layout = CustomFamilyHyperLayout::new(
        vec![Vec::<CustomFamilyBlockPsiDerivative>::new(); specs.len()],
        Vec::new(),
        Array1::zeros(0),
    )?;
    evaluate_custom_family_hyper_internal_shared(
        family,
        specs,
        options,
        penalty_counts,
        rho_current,
        Arc::new(hyper_layout),
        None,
        rho_prior,
        eval_mode,
        Some(inner),
    )
}

/// Certify a solved coefficient mode as a mode of the trial point's posterior, and refresh its
/// block predictors: the solve converged, and the family does not prove the converged point is no
/// mode of this posterior (gam#3003). Every published mode passes this one certificate, whichever
/// start it was solved from (gam#3173).
pub(crate) fn certify_inner_mode<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    inner: &mut BlockwiseInnerResult,
    rho_dim: usize,
    psi_dim: usize,
) -> Result<(), CustomFamilyError> {
    // The coefficient solver owns convergence, including curvature and
    // constraint checks. A small residual alone cannot turn an unfinished
    // solve (possibly at a saddle) into a Laplace mode.
    if !inner.converged {
        let theta_dim = rho_dim + psi_dim;
        // #2553: the fact that matters is "this trial point is
        // infeasible", and it belongs in the variant rather than the
        // message. `UnsupportedConfiguration` MEANS the configuration is
        // structurally unsupported — a fatal claim — so encoding a
        // recoverable per-theta condition in it forced every downstream
        // consumer to recover the distinction from prose, and two of them
        // reached opposite verdicts.
        return Err(CustomFamilyError::InnerSolveNotConverged {
            cycles: inner.cycles,
            // Carry the quantity the verdict was taken on. `inner.kkt_residual`
            // is live here and was previously dropped, so the refusal could say
            // only how many cycles ran — which cannot tell a budget-limited
            // solve apart from a stalled one.
            kkt_residual: inner
                .kkt_residual
                .as_ref()
                .map(ProjectedKktResidual::inf_norm),
            kkt_tol: inner
                .kkt_residual
                .as_ref()
                .and_then(ProjectedKktResidual::residual_tol),
            // `kkt_residual` is `None` off a converged iterate BY DESIGN — no
            // caller may trust an IFT correction at a non-KKT point, so that
            // field stays empty here and cannot be the diagnostic. The decision
            // variables the loop's verdict was actually taken on can be
            // reported, and they are what separates "needs more cycles" from
            // "the exact joint stationarity gate is the blocker".
            terminal: inner.terminal_convergence_state.clone(),
            theta_dim,
            rho_dim,
            psi_dim,
            cycle_budget: Some(options.inner_max_cycles.max(1)),
            carrying_block: inner.terminal_carrying_block.clone(),
        });
    }

    refresh_all_block_etas(family, specs, &mut inner.block_states)?;
    // gam#3003: a converged mode the family proves is not a mode of this trial
    // point's posterior refuses the trial point, as an unconverged one does.
    if let Some(refusal) = family
        .coefficient_mode_refusal(
            specs,
            &inner.block_states,
            inner.log_likelihood,
            inner.penalty_value,
            &inner.s_lambdas,
        )
        .map_err(CustomFamilyError::from)?
    {
        return Err(match refusal {
            CoefficientModeRefusal::NotIdentified { reason } => {
                CustomFamilyError::ModeNotIdentified { reason }
            }
        });
    }
    Ok(())
}

/// The pseudo-determinant of each block's penalty, which its value and every derivative in
/// ρ and ψ read, from the eigenspace of the assembled matrix (#192, #318, #2954).
fn penalty_logdet_blocks(
    specs: &[ParameterBlockSpec],
    per_block: &[Array1<f64>],
) -> Result<Vec<PenaltyPseudologdet>, CustomFamilyError> {
    use rayon::iter::{IntoParallelIterator, ParallelIterator};
    (0..specs.len())
        .into_par_iter()
        .map(|b| {
            let s_lambda = crate::blockwise_solve::block_s_lambda(b, &specs[b], &per_block[b])?;
            PenaltyPseudologdet::from_assembled(s_lambda, None)
                .map_err(CustomFamilyError::trial_point)
        })
        .collect::<Vec<_>>()
        .into_iter()
        .collect()
}

/// The ψ coordinates of a gradient or Hessian evaluation: their first-order terms, and for a
/// Hessian the pair and drift callbacks.
fn psi_coordinate_bundle<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    penalty_counts: &[usize],
    rho_current: &Array1<f64>,
    hyper_layout: &SharedCustomFamilyHyperLayout,
    mode: &ModeCurvature,
    s_logdet_blocks: Option<Vec<PenaltyPseudologdet>>,
    completion_present: bool,
    eval_mode: EvalMode,
) -> Result<ExtCoordBundle, CustomFamilyError> {
    let states = mode.states.as_slice();
    // gam#2930: a ψ coordinate moves the Jeffreys completion exactly when the Jeffreys
    // information depends on ψ.
    let completion_moves_with_psi = family.joint_jeffreys_information_depends_on_psi();
    let hessian_beta_independent = !family.exact_newton_joint_hessian_beta_dependent();
    let psi_workspace = if eval_mode == EvalMode::ValueGradientHessian
        || family.exact_newton_joint_psi_workspace_for_first_order_terms()
    {
        family.exact_newton_joint_psi_workspace_with_options(
            states,
            specs,
            hyper_layout.as_ref(),
            options,
        )?
    } else {
        None
    };
    let jeffreys_psi_workspace = JeffreysPsiWorkspace::for_evaluation(
        family,
        states,
        specs,
        hyper_layout.as_ref(),
        options,
        psi_workspace.as_ref(),
    )?;
    let jeffreys_information_workspace =
        jeffreys_psi_workspace.information_workspace(psi_workspace.as_ref());

    let rho_slice = rho_current
        .as_slice()
        .ok_or_else(|| "outer rho vector must be contiguous".to_string())?;
    let psi_coords = build_psi_hyper_coords(
        family,
        states,
        specs,
        hyper_layout.as_ref(),
        &mode.beta,
        rho_slice,
        penalty_counts,
        s_logdet_blocks.as_deref(),
        hessian_beta_independent,
        psi_workspace.clone(),
        &jeffreys_psi_workspace,
    )?;

    let (ext_ext_fn, rho_ext_fn, drift_fn, contracted_psi_fn, explicit_completion) =
        if eval_mode == EvalMode::ValueGradientHessian {
            // EXPLICIT Firth/Jeffreys ψψ VALUE second-derivative context
            // (gam#1607). Built ONCE and shared by BOTH the per-pair
            // `ext_ext_fn` and the contracted hook so whichever ψψ Hessian
            // path the outer solver uses carries the `−∂²_ψΦ` term matching
            // the gradient term `−∂_ψΦ` from `build_psi_hyper_coords`.
            // gam#1607 / #901: the explicit-ψ Firth ψψ VALUE second
            // derivative `−∂²_ψΦ` is the second-order analogue of the
            // gradient term `−∂_ψΦ`. It is only well-defined when the
            // Jeffreys information actually carries explicit ψ-dependence
            // (`H_info ≡ H_joint`, length-scale ψ reshaping the design).
            // For families whose Jeffreys info is the data Fisher
            // information `XᵀWX` and whose ψ are penalty hyperparameters
            // (design `X` fixed → `∂_ψ H_info ≡ 0`), the engine would form
            // the second derivative from the WRONG perturbation
            // `∂²_ψ(penalty)`; suppress the context so both the per-pair
            // and contracted ψψ Hessian paths drop `−∂²_ψΦ` (true value 0),
            // mirroring the gradient-side gating in `build_psi_hyper_coords`.
            let jeffreys_ctx = if family.joint_jeffreys_information_depends_on_psi() {
                build_jeffreys_hphi_ctx(
                    family,
                    states,
                    specs,
                    hyper_layout.as_ref(),
                    mode.beta.len(),
                )?
            } else {
                None
            };
            let explicit_curvature = prepare_explicit_jeffreys_curvature_drifts(
                family,
                states,
                specs,
                Arc::clone(hyper_layout),
                jeffreys_information_workspace.clone(),
                jeffreys_ctx.as_ref(),
            )?;
            let (ext_ext_fn, rho_ext_fn) = build_psi_pair_callbacks(
                family,
                states,
                specs,
                Arc::clone(hyper_layout),
                &mode.beta,
                rho_slice,
                penalty_counts,
                s_logdet_blocks.as_deref(),
                psi_workspace.clone(),
                jeffreys_psi_workspace.clone(),
                jeffreys_ctx.clone(),
                explicit_curvature.clone(),
            )?;
            // #740: build the direction-contracted ψψ hook from the same psi
            // workspace + penalty data the per-pair `ext_ext_fn` uses, so the
            // matrix-free outer-Hessian operator collapses the `K²` per-pair
            // ψψ assembly to one combined-direction family row pass per
            // matvec. `None` (no contracted family kernel) keeps the exact
            // per-pair `ext_ext_fn` path. Built before the drift callback
            // moves `psi_workspace`.
            // gam#2922: the contracted hook prices the Jeffreys ψψ value from the observed
            // `hessian_psi`, so another information keeps the exact per-pair path, which
            // reads the family's own information motion.
            let contracted_psi_workspace = psi_workspace.clone().filter(|_| {
                jeffreys_ctx.is_none()
                    || family.joint_jeffreys_information_matches_observed_hessian()
            });
            let contracted_psi_fn = build_contracted_psi_hook(
                specs,
                Arc::clone(hyper_layout),
                &mode.beta,
                rho_slice,
                penalty_counts,
                s_logdet_blocks.as_deref(),
                contracted_psi_workspace,
                jeffreys_psi_workspace.clone(),
                jeffreys_ctx,
                explicit_curvature.clone(),
            )?;
            let explicit_completion = explicit_curvature.clone();
            let drift_fn = build_psi_drift_deriv_callback(
                family,
                states,
                specs,
                Arc::clone(hyper_layout),
                hessian_beta_independent,
                psi_workspace,
                explicit_curvature,
            )?;
            (
                Some(ext_ext_fn),
                Some(rho_ext_fn),
                drift_fn,
                contracted_psi_fn,
                explicit_completion,
            )
        } else if completion_moves_with_psi && completion_present {
            // gam#2930: a gradient of a criterion that prices a ψ-moving completion
            // reads the completion's explicit ψ derivative, from the same explicit
            // Jeffreys curvature a Hessian evaluation builds.
            let jeffreys_ctx = build_jeffreys_hphi_ctx(
                family,
                states,
                specs,
                hyper_layout.as_ref(),
                mode.beta.len(),
            )?;
            let explicit_curvature = prepare_explicit_jeffreys_curvature_drifts(
                family,
                states,
                specs,
                Arc::clone(hyper_layout),
                jeffreys_information_workspace.clone(),
                jeffreys_ctx.as_ref(),
            )?;
            (None, None, None, None, explicit_curvature)
        } else {
            (None, None, None, None, None)
        };

    Ok(ExtCoordBundle {
        completion_psi: explicit_completion
            .as_ref()
            .map(|completion| Arc::clone(&completion.completion_psi)),
        completion_psi_partial: explicit_completion
            .as_ref()
            .map(|completion| Arc::clone(&completion.completion_psi_partial)),
        completion_psi_pair: explicit_completion
            .as_ref()
            .and_then(|completion| completion.completion_psi_pair.clone()),
        completion_beta_psi: explicit_completion
            .as_ref()
            .and_then(|completion| completion.completion_beta_psi.clone()),
        coords: psi_coords,
        ext_ext_fn,
        rho_ext_fn,
        drift_fn,
        contracted_psi_fn,
    })
}

fn evaluate_custom_family_hyper_internal_shared<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    penalty_counts: &[usize],
    rho_current: &Array1<f64>,
    hyper_layout: SharedCustomFamilyHyperLayout,
    warm_start: Option<&ConstrainedWarmStart>,
    rho_prior: gam_problem::RhoPrior,
    eval_mode: EvalMode,
    precomputed_inner: Option<BlockwiseInnerResult>,
) -> Result<OuterObjectiveEvalResult, CustomFamilyError> {
    if hyper_layout.block_count() != specs.len() {
        crate::bail_dim_custom!(
            "joint hyper layout block count mismatch: got {}, expected {}",
            hyper_layout.block_count(),
            specs.len()
        );
    }

    if penalty_counts.len() != specs.len() {
        crate::bail_dim_custom!(
            "joint hyper penalty-count block mismatch: got {}, expected {}",
            penalty_counts.len(),
            specs.len()
        );
    }
    let rho_dim = penalty_counts.iter().sum::<usize>();
    let psi_dim = hyper_layout.len();
    if rho_current.len() != rho_dim {
        crate::bail_dim_custom!(
            "joint hyper rho dimension mismatch: got {}, expected {} (psi={})",
            rho_current.len(),
            rho_dim,
            psi_dim
        );
    }

    let include_logdet_h = include_exact_newton_logdet_h(family, options);
    let include_logdet_s = include_exact_newton_logdet_s(family, options);
    let per_block = split_log_lambdas(rho_current, penalty_counts)?;
    let psi_safe_warm_start =
        warm_start_without_cached_inner_for_psi_derivatives(warm_start, psi_dim > 0);

    let tightened_options = criterion_inner_solve_options(family, options, psi_dim);
    let inner_solve_options = tightened_options.as_ref().unwrap_or(options);
    let mut inner = match precomputed_inner {
        Some(inner) if inner.solved_inner_tol <= inner_solve_options.inner_tol => inner,
        Some(inner) => {
            // Owning a mode does not upgrade its accuracy. Keep its coefficient
            // vector and active face as the corrector seed, and solve the same
            // objective to the accuracy required by this criterion evaluation.
            let seed = constrained_warm_start_from_inner(rho_current, &inner);
            inner_blockwise_fit(family, specs, &per_block, inner_solve_options, Some(&seed))?
        }
        None => inner_blockwise_fit(
            family,
            specs,
            &per_block,
            inner_solve_options,
            psi_safe_warm_start.as_ref().or(warm_start),
        )?,
    };
    certify_inner_mode(family, specs, options, &mut inner, rho_dim, psi_dim)?;
    // gam#2765: the constrained Laplace normalizer's inputs at this mode.
    inner.cone_normalizer = custom_family_cone_normalizer_input(
        family,
        specs,
        options,
        hyper_layout.as_ref(),
        &inner,
    )?;
    let ranges = block_param_ranges(specs);
    let mode = ModeCurvature::at(family, &inner, specs, options)?;
    let robust_jeffreys_hphi =
        custom_family_outer_jeffreys_hphi(family, &inner.block_states, specs, &ranges)?;
    // A family that contracts every gradient trace in one pass over its rows supplies the
    // whole gradient, where it differentiates the same objective: no prior on ρ, no
    // Jeffreys curvature, and a mode at its own KKT tolerance. Its terms are the envelope's;
    // the correction `−gᵀq + ½qᵀḢq` for a residual `r = Hq` left at the mode belongs to the
    // evaluator below, and `‖H⁻¹‖` can make it large.
    let at_kkt_tolerance = inner.kkt_residual.as_ref().is_none_or(|residual| {
        residual
            .residual_tol()
            .is_some_and(|tol| residual.as_array().iter().all(|entry| entry.abs() <= tol))
    });
    let batched_gradient = if eval_mode != EvalMode::ValueOnly
        && matches!(rho_prior, gam_problem::RhoPrior::Flat)
        && at_kkt_tolerance
        && batched_outer_gradient_contract_allows_override(
            robust_jeffreys_hphi.as_ref().map(|(_, hphi, _)| hphi),
        ) {
        family
            .batched_outer_gradient_terms(
                &mode.states,
                specs,
                hyper_layout.as_ref(),
                rho_current,
                options,
                mode.workspace.clone(),
            )?
            .map(|batch| {
                batched_outer_gradient_terms_match(&batch, rho_dim + psi_dim)?;
                let mut gradient = batch.objective_theta;
                if include_logdet_h {
                    gradient.scaled_add(0.5, &batch.trace_h_inv_hdot);
                }
                if include_logdet_s {
                    gradient.scaled_add(-0.5, &batch.trace_s_pinv_sdot);
                }
                Ok::<_, CustomFamilyError>(gradient)
            })
            .transpose()?
    } else {
        None
    };
    // Beside a batched gradient only the value, or the Hessian, is left to assemble.
    let assembly_mode = if batched_gradient.is_some() && eval_mode == EvalMode::ValueAndGradient {
        EvalMode::ValueOnly
    } else {
        eval_mode
    };
    mode.warm_up(assembly_mode)?;
    let ext_bundle = if psi_dim > 0 && assembly_mode != EvalMode::ValueOnly {
        Some(psi_coordinate_bundle(
            family,
            specs,
            options,
            penalty_counts,
            rho_current,
            &hyper_layout,
            &mode,
            include_logdet_s
                .then(|| penalty_logdet_blocks(specs, &per_block))
                .transpose()?,
            robust_jeffreys_hphi
                .as_ref()
                .is_some_and(|(_, _, completion)| completion.is_some()),
            assembly_mode,
        )?)
    } else {
        None
    };
    let drifts = mode.drifts(family, specs);
    let mut result = joint_outer_evaluate(
        &inner,
        specs,
        &per_block,
        rho_current,
        &mode.beta,
        mode.likelihood,
        drifts,
        &ranges,
        include_logdet_h,
        include_logdet_s,
        // The batched gradient contracts its traces through the family's smooth
        // pseudo-logdet, so the value beside it takes the same convention; the projected
        // generalized determinant (#752) belongs to the evaluator's own gradient.
        batched_gradient.is_none() && family.use_projected_penalty_logdet(),
        // gam#2930: decided before the derivative order is looked at, so value screening
        // and derivative assembly price one criterion.
        psi_dim > 0 && family.joint_jeffreys_information_depends_on_psi(),
        assembly_mode,
        options,
        rho_prior,
        family.pseudo_logdet_mode(),
        ext_bundle,
        None,
        robust_jeffreys_hphi,
        custom_family_outer_jeffreys_hphi_drift_batched(
            family,
            &inner.block_states,
            specs,
            &ranges,
        )?,
    )?;
    if let Some(gradient) = batched_gradient {
        result.gradient = gradient;
    }
    result.hyper_values = hyper_layout.values().clone();
    Ok(result)
}

pub fn evaluate_custom_family_joint_hyper<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    rho_current: &Array1<f64>,
    hyper_layout: &CustomFamilyHyperLayout,
    warm_start: Option<&CustomFamilyWarmStart>,
    eval_mode: EvalMode,
) -> Result<CustomFamilyJointHyperResult, CustomFamilyError> {
    Ok(evaluate_custom_family_joint_hyper_owned(
        family,
        specs,
        options,
        rho_current,
        hyper_layout,
        warm_start,
        eval_mode,
    )?
    .result)
}

/// Evaluate a joint hyperparameter point and retain the exact coefficient mode
/// that produced its objective and derivative payload.
pub fn evaluate_custom_family_joint_hyper_owned<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    rho_current: &Array1<f64>,
    hyper_layout: &CustomFamilyHyperLayout,
    warm_start: Option<&CustomFamilyWarmStart>,
    eval_mode: EvalMode,
) -> Result<CustomFamilyJointHyperOwnedResult, CustomFamilyError> {
    let penalty_counts = validate_blockspecs(specs)?;
    let has_psi_derivatives = !hyper_layout.is_empty();
    let (eval_options, strict_warm_start) =
        derivative_quality_options_and_warm_start(options, warm_start, has_psi_derivatives);
    let eval_result = evaluate_custom_family_hyper_internal(
        family,
        specs,
        &eval_options,
        &penalty_counts,
        rho_current,
        hyper_layout,
        strict_warm_start
            .as_ref()
            .map(|w| &w.inner)
            .or_else(|| warm_start.map(|w| &w.inner)),
        gam_problem::RhoPrior::Flat,
        eval_mode,
    )?;
    Ok(outer_eval_result_into_joint_hyper_owned_result(eval_result))
}

pub struct CustomFamilyJointHyperModeSelection {
    pub result: CustomFamilyJointHyperResult,
    pub selected_candidate: usize,
    /// Per start, in order, why it certified no mode; the start past the saddle,
    /// where one certified a mode, is the last entry.
    pub rejected_candidates: Vec<Option<String>>,
    /// Exact owned coefficient mode that produced `result`.
    ///
    /// Crate-internal finalization consumes this directly so a fixed-hyper fit
    /// cannot re-enter the nonconvex inner solver and silently change basins.
    pub(crate) mode: CustomFamilyOwnedMode,
}

/// Preserve the scalar value that ranked a coefficient-mode candidate while
/// proving that derivative assembly still describes that same objective.
///
/// Value-only and derivative-bearing paths can legitimately use different
/// reduction trees, so bitwise equality is not a valid identity test. The
/// outer optimizer already owns the canonical roundoff envelope for two
/// independently assembled values at the same point; mode selection uses that
/// same contract and retains the screened value as the scalar authority.
fn canonicalize_screened_objective(
    screened: f64,
    derivative_sample: f64,
    selected_candidate: usize,
) -> Result<f64, CustomFamilyError> {
    let bound = gam_solve::rho_optimizer::outer_value_agreement_bound(screened, derivative_sample);
    let disagreement = (screened - derivative_sample).abs();
    if !screened.is_finite()
        || !derivative_sample.is_finite()
        || !disagreement.is_finite()
        || disagreement > bound
    {
        return Err(CustomFamilyError::UnsupportedConfiguration {
            reason: format!(
                "best coefficient-mode candidate {selected_candidate} changed profile objective \
                 between value screening and derivative assembly: screened={screened:.16e}, \
                 derivative={derivative_sample:.16e}, disagreement={disagreement:.3e}, \
                 roundoff bound={bound:.3e}"
            ),
        });
    }
    Ok(screened)
}

/// The verdict a mode profile reports when no coefficient-mode candidate
/// survived screening.
///
/// It used to be [`CustomFamilyError::UnsupportedConfiguration`] unconditionally,
/// with every candidate's typed error already rendered to prose. That is the
/// discard [`CustomFamilyError::into_trial_point`] and the [`From<String>`]
/// impl next to it both document: `UnsupportedConfiguration` is what
/// `is_trial_point_infeasible()` answers `false` for, so a profile whose
/// candidates all said "this theta is infeasible" told the outer search the
/// PROBLEM was unsupported. The seed loop then had nothing recoverable to
/// step to and the fit aborted.
///
/// Measured on gam#979's large-scale CTN preprocessor: 25 minutes in, with a
/// certified incumbent already recorded (`best=5.3059e5`), the only candidate
/// refused with `h' has non-positive values` — a monotonicity refusal at one
/// trial β, true or false by moving theta — and the whole fit died. The same
/// mistake is recorded twice before, at #2553 and #2590; this is the third.
///
/// So the aggregate carries the aggregate of the verdicts: rho-local only if
/// EVERY rejection was rho-local. One structural failure among them keeps the
/// whole profile structural, because a configuration error does not become
/// true or false by moving theta and must not be retried at every seed.
fn mode_profile_exhausted_error(
    rejected_candidates: &[Option<String>],
    every_rejection_is_rho_local: bool,
) -> CustomFamilyError {
    let reasons = rejected_candidates
        .iter()
        .enumerate()
        .map(|(idx, reason)| {
            format!(
                "candidate {idx}: {}",
                reason.as_deref().unwrap_or("no finite converged result")
            )
        })
        .collect::<Vec<_>>()
        .join("; ");
    let reason = format!(
        "no coefficient-mode candidate produced a finite converged profile objective: {reasons}"
    );
    if every_rejection_is_rho_local {
        CustomFamilyError::trial_point(reason)
    } else {
        CustomFamilyError::UnsupportedConfiguration { reason }
    }
}

/// The starts one exact-joint evaluation solves its candidate modes from (gam#3173).
///
/// The caller is the driver's coefficient-mode branch (gam-models'
/// `ExactCoefficientModeBranch`), and it carries ONE start: the certified mode of the
/// accepted outer iterate. Which basin that start reaches is chosen by the walk, so `V(θ)`
/// is not a function of `θ`, and where the tracked mode runs into a saddle-node fold the
/// criterion's `½log σ` falls without bound at a `θ` that no longer moves, with no mode
/// below it to hand over to (gam#3173, gam#3209, gam#3005).
///
/// The rule's other half is the fit's fixed starts, whose modes at `θ` are a function of
/// `θ`. These drivers rebuild their blocks at every `θ` from the fit's coefficient hints and
/// solve no branch continuation, so the one start the walk does not choose is the blocks'
/// own seed: the cold candidate. It is completed here for a family whose inner objective may
/// have more than one mode. A family that certifies one mode keeps its single start, and
/// [`fixed_mode_starts`] takes each distinct seed once, so a caller that already carries the
/// cold start keeps the list it passed.
fn joint_mode_starts<F: CustomFamily + ?Sized>(
    family: &F,
    candidates: &[Option<CustomFamilyWarmStart>],
) -> Vec<Option<CustomFamilyWarmStart>> {
    let completed = fixed_mode_starts(
        family,
        candidates
            .iter()
            .map(|start| start.as_ref().map(|start| start.inner.clone()))
            .chain(std::iter::once(None)),
    );
    if completed.is_empty() {
        return candidates.to_vec();
    }
    completed
        .into_iter()
        .map(|start| start.map(|inner| CustomFamilyWarmStart { inner }))
        .collect()
}

/// Evaluate the outer criterion at the published mode (gam#3173).
///
/// The starts are the caller's, completed with the fit's fixed start
/// (`joint_mode_starts`). Each is solved once, and the certified mode with the
/// lowest penalized objective (`lowest_penalized_index`) is the one priced, in
/// `eval_mode`. A published mode that cannot be priced refuses the evaluation: a
/// higher mode in its place would change the profiled objective.
pub fn evaluate_custom_family_joint_hyper_best_mode_shared<
    F: CustomFamily + Clone + Send + Sync + 'static,
>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    rho_current: &Array1<f64>,
    hyper_layout: SharedCustomFamilyHyperLayout,
    candidates: &[Option<CustomFamilyWarmStart>],
    eval_mode: EvalMode,
) -> Result<CustomFamilyJointHyperModeSelection, CustomFamilyError> {
    if candidates.is_empty() {
        return Err(CustomFamilyError::InvalidInput {
            context: "evaluate_custom_family_joint_hyper_best_mode_shared",
            reason: "at least one coefficient-mode candidate is required".to_string(),
        });
    }
    // gam#3173: the published mode is the lowest-`f` certified mode over a set of starts the walk
    // did not choose, so the caller's starts carry the fit's fixed start beside the incumbent's.
    let starts = joint_mode_starts(family, candidates);
    let candidates = starts.as_slice();

    let penalty_counts = validate_blockspecs(specs)?;
    let per_block = split_log_lambdas(rho_current, &penalty_counts)?;
    let has_psi_derivatives = !hyper_layout.is_empty();
    let psi_dim = hyper_layout.len();
    let (eval_options, _) =
        derivative_quality_options_and_warm_start(options, None, has_psi_derivatives);
    let criterion_options = criterion_inner_solve_options(family, &eval_options, psi_dim);
    let solve_options = criterion_options.as_ref().unwrap_or(&eval_options);
    let certified_mode = |start: Option<&ConstrainedWarmStart>| {
        let uncached =
            warm_start_without_cached_inner_for_psi_derivatives(start, has_psi_derivatives);
        let mut inner = inner_blockwise_fit(
            family,
            specs,
            &per_block,
            solve_options,
            uncached.as_ref().or(start),
        )?;
        certify_inner_mode(
            family,
            specs,
            &eval_options,
            &mut inner,
            rho_current.len(),
            psi_dim,
        )?;
        Ok::<_, CustomFamilyError>(inner)
    };
    let priced = |inner: BlockwiseInnerResult| {
        evaluate_custom_family_hyper_internal_shared(
            family,
            specs,
            &eval_options,
            &penalty_counts,
            rho_current,
            Arc::clone(&hyper_layout),
            None,
            gam_problem::RhoPrior::Flat,
            eval_mode,
            Some(inner),
        )
    };
    // The penalty roots at this θ, for comparing candidates' penalized objectives (#2954,
    // gam#3173). One candidate is its own selection.
    let roots = if candidates.len() > 1 {
        Some(BlockPenaltyRoots::new(
            specs,
            &per_block,
            options.joint_penalties.as_deref(),
        )?)
    } else {
        None
    };
    let mut modes = Vec::with_capacity(candidates.len());
    let mut penalized_objectives = Vec::with_capacity(candidates.len());
    let mut rejected_candidates = Vec::with_capacity(candidates.len());
    let mut every_rejection_is_rho_local = true;
    for start in candidates {
        match certified_mode(start.as_ref().map(|start| &start.inner)) {
            Ok(inner) => {
                penalized_objectives.push(match roots.as_ref() {
                    Some(roots) => Some(penalized_objective_at_mode(family, specs, roots, &inner)?),
                    None => None,
                });
                modes.push(Some(inner));
                rejected_candidates.push(None);
            }
            Err(error) => {
                every_rejection_is_rho_local &= error.is_trial_point_infeasible();
                penalized_objectives.push(None);
                modes.push(None);
                rejected_candidates.push(Some(error.to_string()));
            }
        }
    }
    let selected = if roots.is_some() {
        lowest_penalized_index(&penalized_objectives)
    } else {
        modes.iter().position(Option::is_some)
    };
    let Some((mut selected_candidate, published)) =
        selected.and_then(|index| Some((index, modes[index].take()?)))
    else {
        return Err(mode_profile_exhausted_error(
            &rejected_candidates,
            every_rejection_is_rho_local,
        ));
    };
    let mut evaluation = priced(published)?;

    // gam#3173: one start past the saddle, spent only where the published mode's fold record says
    // the barrier to the next basin is below the correction the Laplace series makes for it
    // ([`fold_crossing_seed`]). It can only lower the published `f`, and a probe that certifies no
    // mode discovers nothing.
    if let Some(roots) = roots.as_ref()
        && let Some(seed) = fold_crossing_seed(rho_current, &evaluation)
    {
        match certified_mode(Some(&seed)) {
            Ok(crossed) => {
                penalized_objectives
                    .push(Some(penalized_objective_at_mode(family, specs, roots, &crossed)?));
                rejected_candidates.push(None);
                let probe = penalized_objectives.len() - 1;
                if lowest_penalized_index(&penalized_objectives) == Some(probe) {
                    selected_candidate = probe;
                    evaluation = priced(crossed)?;
                }
            }
            Err(error) => log::debug!(
                "[mode selection #3173] the start past the saddle certified no mode: {error}"
            ),
        }
    }

    // The one line that shows a basin change between two evaluations at one θ: which start the
    // rule published, and how far the nearest rival's `f` sat above it (gam#3173). A single
    // start is its own selection and prices no penalized objective, so it writes no line.
    if let Some(published) = penalized_objectives[selected_candidate].as_ref() {
        let runner_up_gap = penalized_objectives
            .iter()
            .enumerate()
            .filter(|(index, _)| *index != selected_candidate)
            .filter_map(|(_, penalized)| penalized.as_ref().map(|penalized| penalized.value))
            .reduce(f64::min)
            .map(|rival| rival - published.value);
        log::debug!(
            "[mode selection #3173] exact-joint rho=[{}]: {} of {} start(s) certified a mode; \
             published start {selected_candidate}, f={:.9e}; runner-up gap {}",
            join_rho(rho_current),
            penalized_objectives.iter().flatten().count(),
            penalized_objectives.len(),
            published.value,
            runner_up_gap.map_or_else(|| "none".to_string(), |gap| format!("{gap:.3e}")),
        );
    }

    if !matches!(eval_mode, EvalMode::ValueOnly) {
        validate_requested_best_mode_derivatives(
            &evaluation,
            eval_mode,
            rho_current.len() + psi_dim,
            selected_candidate,
        )?;
    } else if !evaluation.objective.is_finite() {
        return Err(CustomFamilyError::trial_point(
            "the published mode's profile objective is not finite",
        ));
    }
    let owned = outer_eval_result_into_joint_hyper_owned_result(evaluation);
    Ok(CustomFamilyJointHyperModeSelection {
        result: owned.result,
        selected_candidate,
        rejected_candidates,
        mode: owned.mode,
    })
}

/// Upgrade a value-only coefficient-mode selection at the identical hyperpoint
/// into its requested analytic derivative payload without re-entering the
/// nonconvex inner solver.
///
/// Ownership is the identity proof: the supplied selection carries the exact
/// converged `BlockwiseInnerResult` that produced its screened scalar value.
/// Smoothing and family-hyper coordinates must match bit-for-bit; a warm start
/// or numerically-near point is deliberately insufficient.
pub fn upgrade_custom_family_joint_hyper_mode_shared<
    F: CustomFamily + Clone + Send + Sync + 'static,
>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    rho_current: &Array1<f64>,
    hyper_layout: SharedCustomFamilyHyperLayout,
    selection: CustomFamilyJointHyperModeSelection,
    eval_mode: EvalMode,
) -> Result<CustomFamilyJointHyperModeSelection, CustomFamilyError> {
    if matches!(eval_mode, EvalMode::ValueOnly) {
        return Ok(selection);
    }

    let CustomFamilyJointHyperModeSelection {
        result: screened_result,
        selected_candidate,
        rejected_candidates,
        mode,
    } = selection;
    let CustomFamilyOwnedMode {
        objective: owned_objective,
        rho: owned_rho,
        hyper_values: owned_hyper_values,
        inner: selected_inner,
        // The derivative evaluation below re-assembles the ψ scores at this mode.
        psi_scores: _,
    } = mode;

    let same_rho = owned_rho.len() == rho_current.len()
        && owned_rho
            .iter()
            .zip(rho_current.iter())
            .all(|(owned, current)| owned.to_bits() == current.to_bits());
    let current_hyper_values = hyper_layout.values();
    let same_hyper_values = owned_hyper_values.len() == current_hyper_values.len()
        && owned_hyper_values
            .iter()
            .zip(current_hyper_values.iter())
            .all(|(owned, current)| owned.to_bits() == current.to_bits());
    if !same_rho || !same_hyper_values {
        return Err(CustomFamilyError::InvalidInput {
            context: "upgrade_custom_family_joint_hyper_mode_shared",
            reason: format!(
                "owned coefficient mode belongs to a different hyperpoint:                  rho_match={same_rho}, family_hyper_match={same_hyper_values}"
            ),
        });
    }
    if owned_objective.to_bits() != screened_result.objective.to_bits() {
        return Err(CustomFamilyError::InvalidInput {
            context: "upgrade_custom_family_joint_hyper_mode_shared",
            reason: format!(
                "owned coefficient mode objective {:.16e} does not match screened authority {:.16e}",
                owned_objective, screened_result.objective,
            ),
        });
    }

    let penalty_counts = validate_blockspecs(specs)?;
    let has_psi_derivatives = !hyper_layout.is_empty();
    let (eval_options, _) =
        derivative_quality_options_and_warm_start(options, None, has_psi_derivatives);
    let mut derivative_eval = evaluate_custom_family_hyper_internal_shared(
        family,
        specs,
        &eval_options,
        &penalty_counts,
        rho_current,
        Arc::clone(&hyper_layout),
        None,
        gam_problem::RhoPrior::Flat,
        eval_mode,
        Some(selected_inner),
    )
    .map_err(|error| CustomFamilyError::UnsupportedConfiguration {
        reason: format!("owned coefficient mode failed requested derivative assembly: {error}"),
    })?;
    let derivative_objective = derivative_eval.objective;
    derivative_eval.objective = canonicalize_screened_objective(
        screened_result.objective,
        derivative_objective,
        selected_candidate,
    )?;
    derivative_eval.criterion_components[0] += derivative_eval.objective - derivative_objective;
    validate_requested_best_mode_derivatives(
        &derivative_eval,
        eval_mode,
        rho_current.len() + hyper_layout.len(),
        selected_candidate,
    )?;
    let owned = outer_eval_result_into_joint_hyper_owned_result(derivative_eval);
    Ok(CustomFamilyJointHyperModeSelection {
        result: owned.result,
        selected_candidate,
        rejected_candidates,
        mode: owned.mode,
    })
}

#[cfg(test)]
mod mode_selection_value_tests {
    use super::*;

    #[test]
    fn screened_objective_is_canonical_within_shared_roundoff_envelope() {
        let screened = 100.0;
        let bound = gam_solve::rho_optimizer::outer_value_agreement_bound(screened, screened);
        let derivative_sample = screened + 0.25 * bound;
        let canonical =
            canonicalize_screened_objective(screened, derivative_sample, 0).expect("same value");
        assert_eq!(canonical.to_bits(), screened.to_bits());

        let inconsistent_sample = screened + 2.0 * bound;
        assert!(
            canonicalize_screened_objective(screened, inconsistent_sample, 0).is_err(),
            "a derivative lane outside the shared roundoff envelope must be rejected"
        );
    }

    /// The fields [`validate_requested_best_mode_derivatives`] reads, with the rest of an
    /// evaluation's payload empty: it looks at the gradient, the objective, the inner solve's
    /// verdict and the outer Hessian, and at nothing else.
    fn requested_payload(
        gradient: Array1<f64>,
        outer_hessian: gam_problem::HessianValue,
        inner_converged: bool,
    ) -> OuterObjectiveEvalResult {
        OuterObjectiveEvalResult {
            objective: 1.5,
            criterion_components: [0.0; 4],
            gradient,
            outer_hessian,
            warm_start: ConstrainedWarmStart {
                rho: Array1::zeros(0),
                block_beta: Vec::new(),
                active_sets: Vec::new(),
                cached_inner: None,
            },
            inner_converged,
            hyper_values: Array1::zeros(0),
            ext_mode_response_cols: None,
            psi_scores: None,
            criterion_rank: None,
            incumbent_mode_excess: None,
            inner_mode_fold: None,
            inner: BlockwiseInnerResult {
                solved_inner_tol: 1e-6,
                block_states: Vec::new(),
                terminal_working_sets: None,
                terminal_likelihood_score: None,
                active_sets: Vec::new(),
                log_likelihood: 0.0,
                penalty_value: 0.0,
                cycles: 1,
                converged: inner_converged,
                terminal_convergence_state: None,
                terminal_carrying_block: None,
                block_logdet_h: None,
                block_logdet_s: None,
                s_lambdas: Vec::new(),
                joint_workspace: None,
                kkt_residual: None,
                active_constraints: None,
                objective_state: crate::assembly::InnerObjectiveState::unaugmented(&[], None),
                cone_normalizer: None,
            },
        }
    }

    /// gam#3173: a payload the published mode could not produce AT THIS θ refuses the trial, not
    /// the fit; a payload of the wrong SHAPE is a configuration defect at every θ.
    ///
    /// `is_trial_point_infeasible` is the one question the exact-joint driver asks of this error
    /// (`ExactJointRefusal::into_trial_error`). Grading the θ-local failures
    /// `UnsupportedConfiguration` answered it `false`, so a trial the line search could have
    /// shortened past aborted the whole fit instead. The shape arms are the control: they must
    /// stay structural, or the search would grind through every trial on a defect no θ repairs.
    #[test]
    fn a_payload_the_mode_cannot_produce_here_refuses_the_trial_not_the_fit_3173() {
        let one_by_one = gam_problem::HessianValue::Dense(Array2::from_elem((1, 1), 1.0));
        let steppable = |gradient: Array1<f64>,
                         hessian: gam_problem::HessianValue,
                         inner_converged: bool,
                         eval_mode: EvalMode| {
            let error = validate_requested_best_mode_derivatives(
                &requested_payload(gradient, hessian, inner_converged),
                eval_mode,
                1,
                0,
            )
            .expect_err("this payload is not one the caller can use");
            assert!(
                error.is_trial_point_infeasible(),
                "the outer search must be able to step away from this θ: {error}"
            );
        };
        // A mode whose curvature is indefinite exposes no analytic outer Hessian here.
        steppable(
            Array1::from_vec(vec![0.25]),
            gam_problem::HessianValue::Unavailable,
            true,
            EvalMode::ValueGradientHessian,
        );
        // An inner solve that missed its condition at this θ, and a gradient that is not finite.
        steppable(
            Array1::from_vec(vec![0.25]),
            one_by_one.clone(),
            false,
            EvalMode::ValueAndGradient,
        );
        steppable(
            Array1::from_vec(vec![f64::NAN]),
            one_by_one.clone(),
            true,
            EvalMode::ValueAndGradient,
        );

        // The control: shape. Neither a gradient of the wrong length nor a Hessian of the wrong
        // order becomes right by moving θ.
        let structural = |gradient: Array1<f64>,
                          hessian: gam_problem::HessianValue,
                          eval_mode: EvalMode| {
            let error = validate_requested_best_mode_derivatives(
                &requested_payload(gradient, hessian, true),
                eval_mode,
                1,
                0,
            )
            .expect_err("this payload does not describe a one-coordinate outer point");
            assert!(
                !error.is_trial_point_infeasible(),
                "no θ repairs a payload of the wrong shape: {error}"
            );
        };
        structural(
            Array1::from_vec(vec![0.25, 0.5]),
            one_by_one.clone(),
            EvalMode::ValueAndGradient,
        );
        structural(
            Array1::from_vec(vec![0.25]),
            gam_problem::HessianValue::Dense(Array2::zeros((2, 2))),
            EvalMode::ValueGradientHessian,
        );

        // A gradient request owes no curvature, and a complete payload is refused at neither
        // order: the refusals above are the two failures and not the fixture.
        validate_requested_best_mode_derivatives(
            &requested_payload(
                Array1::from_vec(vec![0.25]),
                gam_problem::HessianValue::Unavailable,
                true,
            ),
            EvalMode::ValueAndGradient,
            1,
            0,
        )
        .expect("a gradient request owes no outer Hessian");
        validate_requested_best_mode_derivatives(
            &requested_payload(Array1::from_vec(vec![0.25]), one_by_one, true),
            EvalMode::ValueGradientHessian,
            1,
            0,
        )
        .expect("a finite analytic 1x1 Hessian completes a one-coordinate payload");
    }
}

/// The derivative payload the published mode owes its caller, and whose refusal each failure is.
///
/// A payload of the wrong SHAPE is a configuration defect: no θ makes a gradient the wrong length
/// or a Hessian the wrong order, so those keep the structural verdict. Everything else refused
/// here is a property of THIS trial point — an inner solve that missed its condition at this θ, a
/// non-finite objective, gradient or curvature, and a mode whose curvature is indefinite so the
/// evaluation exposes no analytic outer Hessian here, which is a property of the surface and not
/// an implementation fault. Grading those `UnsupportedConfiguration` answered `false` to
/// [`CustomFamilyError::is_trial_point_infeasible`], so a θ the outer search could have stepped
/// away from aborted the whole fit instead: the misclassification #2553, #2590 and gam#979's CTN
/// preprocessor each recorded once. A caller that asks for a Hessian its family never declares is
/// a different failure with its own detector — `rho_optimizer::run` refuses that construction by
/// name ("CONFIGURATION CONTRADICTION"), and the exact-joint drivers request curvature only where
/// the declared form carries it.
fn validate_requested_best_mode_derivatives(
    result: &OuterObjectiveEvalResult,
    eval_mode: EvalMode,
    expected_theta_dim: usize,
    selected_candidate: usize,
) -> Result<(), CustomFamilyError> {
    if result.gradient.len() != expected_theta_dim {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: format!(
                "best coefficient-mode candidate {selected_candidate} produced a gradient of {} \
                 coordinates at an outer point of {expected_theta_dim}",
                result.gradient.len()
            ),
        });
    }
    if !result.inner_converged
        || !result.objective.is_finite()
        || result.gradient.iter().any(|value| !value.is_finite())
    {
        return Err(CustomFamilyError::trial_point(format!(
            "best coefficient-mode candidate {selected_candidate} did not produce finite, \
             converged requested derivatives at this trial point"
        )));
    }
    if eval_mode != EvalMode::ValueGradientHessian {
        return Ok(());
    }
    if let Some(dim) = result.outer_hessian.dim()
        && dim != expected_theta_dim
    {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: format!(
                "best coefficient-mode candidate {selected_candidate} produced a {dim}x{dim} \
                 outer Hessian at an outer point of {expected_theta_dim}"
            ),
        });
    }
    if !result.outer_hessian.is_analytic() {
        return Err(CustomFamilyError::trial_point(format!(
            "best coefficient-mode candidate {selected_candidate} exposes no analytic \
             {expected_theta_dim}x{expected_theta_dim} outer Hessian at this trial point"
        )));
    }
    let dense = result
        .outer_hessian
        .materialize_dense()
        .map_err(|error| {
            CustomFamilyError::trial_point(format!(
                "best coefficient-mode candidate {selected_candidate} could not materialize its \
                 outer Hessian at this trial point: {error}"
            ))
        })?
        .ok_or_else(|| {
            CustomFamilyError::trial_point(format!(
                "best coefficient-mode candidate {selected_candidate} did not expose an analytic \
                 outer Hessian at this trial point"
            ))
        })?;
    if dense.dim() != (expected_theta_dim, expected_theta_dim) {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: format!(
                "best coefficient-mode candidate {selected_candidate} materialized a {}x{} outer \
                 Hessian at an outer point of {expected_theta_dim}",
                dense.nrows(),
                dense.ncols()
            ),
        });
    }
    if dense.iter().any(|value| !value.is_finite()) {
        return Err(CustomFamilyError::trial_point(format!(
            "best coefficient-mode candidate {selected_candidate} materialized a non-finite outer \
             Hessian at this trial point"
        )));
    }
    Ok(())
}

pub(crate) fn derivative_quality_options_and_warm_start(
    options: &BlockwiseFitOptions,
    warm_start: Option<&CustomFamilyWarmStart>,
    has_psi_derivatives: bool,
) -> (BlockwiseFitOptions, Option<CustomFamilyWarmStart>) {
    let mut eval_options = options.clone();
    // With zero ψ coordinates this API is the rho-only outer surface. Preserve
    // its coefficient-solve contract exactly.
    if !has_psi_derivatives {
        return (eval_options, None);
    }

    // A profiled ψ derivative differentiates F_β(β̂, θ) = 0. Its coefficient
    // mode therefore cannot be certified LESS accurately than the caller asked:
    // replacing a tight inner tolerance with a looser outer tolerance changes
    // β̂(θ), while the IFT still treats the selected mode as stationary. That
    // silently made the analytic response disagree with finite differences on
    // the selected Matérn profile (#2460).
    //
    // The relation is one-way. A stricter outer target may require a tighter
    // coefficient solve, but a looser outer target grants no authority to relax
    // the inner stationarity equation. No scale floor or size-dependent escape
    // belongs here: if the requested inner contract cannot be reached, the inner
    // solve must report that honestly instead of returning derivatives of a
    // different profiled objective.
    let derivative_inner_tol = eval_options.inner_tol.min(eval_options.outer_tol);
    let tighten =
        eval_options.inner_max_cycles > 1 && derivative_inner_tol < eval_options.inner_tol;
    let psi_safe_warm_start = warm_start_without_cached_inner_for_psi_derivatives(
        warm_start.map(|warm| &warm.inner),
        true,
    )
    .map(|inner| CustomFamilyWarmStart { inner });
    // The coefficient solve keeps the caller's cycle budget. A budget is not a
    // tolerance: the one-way rule above may tighten the stationarity target, but
    // nothing here raises or lowers the budget. A constructor that passed the
    // outer `max_iter` as the inner budget starved the solve (40 cycles against
    // the family's 1200); the fix was that constructor, not a floor (#2695).
    if !tighten {
        return (eval_options, psi_safe_warm_start);
    }
    eval_options.inner_tol = derivative_inner_tol;
    (eval_options, psi_safe_warm_start)
}

pub fn joint_hyper_options_for_outer_tolerance(
    options: &BlockwiseFitOptions,
    outer_tol: f64,
) -> BlockwiseFitOptions {
    let mut eval_options = options.clone();
    eval_options.outer_tol = eval_options.outer_tol.max(outer_tol);
    eval_options
}

pub(crate) fn evaluate_custom_family_joint_hyper_efs_internal_shared<
    F: CustomFamily + Clone + Send + Sync + 'static,
>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    penalty_counts: &[usize],
    rho_current: &Array1<f64>,
    hyper_layout: SharedCustomFamilyHyperLayout,
    warm_start: Option<&ConstrainedWarmStart>,
) -> Result<
    (
        gam_problem::EfsEval,
        ConstrainedWarmStart,
        bool,
        BlockwiseInnerResult,
        Option<Array2<f64>>,
    ),
    CustomFamilyError,
> {
    if hyper_layout.block_count() != specs.len() {
        crate::bail_dim_custom!(
            "joint hyper layout block count mismatch: got {}, expected {}",
            hyper_layout.block_count(),
            specs.len()
        );
    }
    if penalty_counts.len() != specs.len() {
        crate::bail_dim_custom!(
            "joint hyper penalty-count block mismatch: got {}, expected {}",
            penalty_counts.len(),
            specs.len()
        );
    }

    let rho_dim = penalty_counts.iter().sum::<usize>();
    let psi_dim = hyper_layout.len();
    if psi_dim == 0 {
        return Err(CustomFamilyError::InvalidInput {
            context: "evaluate_custom_family_joint_hyper_efs",
            reason: "joint hyper EFS requires at least one ψ coordinate".to_string(),
        });
    }
    if rho_current.len() != rho_dim {
        crate::bail_dim_custom!(
            "joint hyper rho dimension mismatch: got {}, expected {} (psi={})",
            rho_current.len(),
            rho_dim,
            psi_dim
        );
    }

    let include_logdet_h = include_exact_newton_logdet_h(family, options);
    let include_logdet_s = include_exact_newton_logdet_s(family, options);
    let per_block = split_log_lambdas(rho_current, penalty_counts)?;
    let psi_safe_warm_start = warm_start_without_cached_inner_for_psi_derivatives(warm_start, true);
    let mut inner = inner_blockwise_fit(
        family,
        specs,
        &per_block,
        options,
        psi_safe_warm_start.as_ref().or(warm_start),
    )?;
    if !inner.converged {
        let theta_dim = rho_dim + psi_dim;
        log::debug!(
            "[OUTER] custom-family joint-hyper EFS inner solve did not converge after {} cycle(s); \
             skipping joint-hyper EFS derivative assembly for theta_dim={} (rho_dim={}, psi_dim={})",
            inner.cycles,
            theta_dim,
            rho_dim,
            psi_dim,
        );
        let (eval, warm, converged) = nonconverged_outer_efs_result(
            &inner,
            rho_current,
            theta_dim,
            "custom-family joint-hyper EFS non-converged inner solve",
        )
        .map_err(CustomFamilyError::from)?;
        return Ok((eval, warm, converged, inner, None));
    }

    refresh_all_block_etas(family, specs, &mut inner.block_states)?;
    refuse_efs_where_the_cone_normalizer_is_priced(family, specs, &inner.block_states)?;
    let ranges = block_param_ranges(specs);
    let mode = ModeCurvature::at(family, &inner, specs, options)?;
    mode.warm_up(EvalMode::ValueAndGradient)?;
    let total = mode.beta.len();
    let states = mode.states.as_slice();
    let s_logdet_blocks = include_logdet_s
        .then(|| penalty_logdet_blocks(specs, &per_block))
        .transpose()?;

    let hessian_beta_independent = !family.exact_newton_joint_hessian_beta_dependent();
    let psi_workspace = if family.exact_newton_joint_psi_workspace_for_first_order_terms() {
        family.exact_newton_joint_psi_workspace_with_options(
            states,
            specs,
            hyper_layout.as_ref(),
            options,
        )?
    } else {
        None
    };
    let jeffreys_psi_workspace = JeffreysPsiWorkspace::for_evaluation(
        family,
        states,
        specs,
        hyper_layout.as_ref(),
        options,
        psi_workspace.as_ref(),
    )?;
    let rho_slice = rho_current
        .as_slice()
        .ok_or_else(|| "outer rho vector must be contiguous".to_string())?;
    let psi_coords = build_psi_hyper_coords(
        family,
        states,
        specs,
        hyper_layout.as_ref(),
        &mode.beta,
        rho_slice,
        penalty_counts,
        s_logdet_blocks.as_deref(),
        hessian_beta_independent,
        psi_workspace.clone(),
        &jeffreys_psi_workspace,
    )?;
    if let Some(coord) = psi_coords.iter().find(|coord| coord.g.len() != total) {
        crate::bail_dim_custom!(
            "joint-hyper EFS psi score length {}, expected {total}",
            coord.g.len()
        );
    }
    // The natural-frame ψ scores `g_j = ∂_{ψ_j} ∇_β F` the owned mode carries
    // to fit assembly (#2677); see `CustomFamilyOwnedMode::psi_scores`.
    let mut psi_scores = Array2::<f64>::zeros((total, psi_coords.len()));
    for (column, coord) in psi_coords.iter().enumerate() {
        psi_scores.column_mut(column).assign(&coord.g);
    }
    let ext_bundle = ExtCoordBundle {
        completion_psi: None,
        completion_psi_partial: None,
        completion_psi_pair: None,
        completion_beta_psi: None,
        coords: psi_coords,
        ext_ext_fn: None,
        rho_ext_fn: None,
        drift_fn: None,
        contracted_psi_fn: None,
    };

    let drifts = mode.drifts(family, specs);
    let efs_eval = joint_outer_evaluate_efs(
        &inner,
        specs,
        &per_block,
        rho_current,
        &mode.beta,
        mode.likelihood,
        drifts,
        &ranges,
        include_logdet_h,
        include_logdet_s,
        family.use_projected_penalty_logdet(),
        options,
        gam_problem::RhoPrior::Flat,
        family.pseudo_logdet_mode(),
        Some(ext_bundle),
    )?;

    let warm = ConstrainedWarmStart {
        rho: rho_current.clone(),
        block_beta: inner
            .block_states
            .iter()
            .map(|state| state.beta.clone())
            .collect(),
        active_sets: inner.active_sets.clone(),
        cached_inner: Some(cached_inner_mode_from_result(&inner)),
    };

    Ok((efs_eval, warm, inner.converged, inner, Some(psi_scores)))
}

/// Evaluate the joint custom-family hyper-surface in fixed-point form for the
/// outer EFS / hybrid-EFS planners.
pub fn evaluate_custom_family_joint_hyper_efs<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    rho_current: &Array1<f64>,
    hyper_layout: &CustomFamilyHyperLayout,
    warm_start: Option<&CustomFamilyWarmStart>,
) -> Result<CustomFamilyJointHyperEfsResult, CustomFamilyError> {
    Ok(evaluate_custom_family_joint_hyper_efs_owned(
        family,
        specs,
        options,
        rho_current,
        hyper_layout,
        warm_start,
    )?
    .result)
}

/// Evaluate the EFS joint hyperparameter map and retain the exact coefficient
/// mode that produced it.
pub fn evaluate_custom_family_joint_hyper_efs_owned<
    F: CustomFamily + Clone + Send + Sync + 'static,
>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    rho_current: &Array1<f64>,
    hyper_layout: &CustomFamilyHyperLayout,
    warm_start: Option<&CustomFamilyWarmStart>,
) -> Result<CustomFamilyJointHyperEfsOwnedResult, CustomFamilyError> {
    evaluate_custom_family_joint_hyper_efs_owned_shared(
        family,
        specs,
        options,
        rho_current,
        Arc::new(hyper_layout.clone()),
        warm_start,
    )
}

/// Shared-layout variant of
/// [`evaluate_custom_family_joint_hyper_efs_owned`].
pub(crate) fn evaluate_custom_family_joint_hyper_efs_owned_shared<
    F: CustomFamily + Clone + Send + Sync + 'static,
>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    rho_current: &Array1<f64>,
    hyper_layout: SharedCustomFamilyHyperLayout,
    warm_start: Option<&CustomFamilyWarmStart>,
) -> Result<CustomFamilyJointHyperEfsOwnedResult, CustomFamilyError> {
    let penalty_counts = validate_blockspecs(specs)?;
    if hyper_layout.block_count() != specs.len() {
        crate::bail_dim_custom!(
            "joint hyper layout block count mismatch: got {}, expected {}",
            hyper_layout.block_count(),
            specs.len()
        );
    }
    let hyper_values = hyper_layout.values().clone();
    let (efs_eval, warm_start, inner_converged, inner, psi_scores) = if hyper_layout.is_empty() {
        let (efs_eval, warm_start, inner_converged, inner) = outerobjectiveefs(
            family,
            specs,
            options,
            &penalty_counts,
            rho_current,
            warm_start.map(|w| &w.inner),
            gam_problem::RhoPrior::Flat,
        )
        .map_err(CustomFamilyError::from)?;
        (efs_eval, warm_start, inner_converged, inner, None)
    } else {
        evaluate_custom_family_joint_hyper_efs_internal_shared(
            family,
            specs,
            options,
            &penalty_counts,
            rho_current,
            Arc::clone(&hyper_layout),
            warm_start.map(|w| &w.inner),
        )?
    };
    let mode = CustomFamilyOwnedMode {
        objective: efs_eval.cost,
        rho: warm_start.rho.clone(),
        hyper_values: hyper_values.clone(),
        inner,
        psi_scores,
    };
    Ok(CustomFamilyJointHyperEfsOwnedResult {
        result: outer_efs_result_to_joint_hyper_efs_result(
            efs_eval,
            warm_start,
            inner_converged,
            hyper_values,
        ),
        mode,
    })
}

#[cfg(test)]
mod mode_profile_exhausted_verdict_tests {
    use super::mode_profile_exhausted_error;
    use gam_problem::CustomFamilyError;

    /// gam#979. The aggregate of "this theta is infeasible" is "this theta is
    /// infeasible". `UnsupportedConfiguration` is the variant
    /// `is_trial_point_infeasible()` answers `false` for, so reporting it here
    /// tells the seed loop the PROBLEM is unsupported and it aborts the fit —
    /// which is what killed the large-scale CTN preprocessor 25 minutes in,
    /// with a certified incumbent already in hand, on a single candidate's
    /// monotonicity refusal.
    #[test]
    fn every_rejection_rho_local_makes_the_profile_rho_local_979() {
        let rejected = vec![
            Some("evaluator error: inner solve refused this trial point: h' <= 0".to_string()),
            Some("inner coefficient solve did not converge".to_string()),
        ];
        let error = mode_profile_exhausted_error(&rejected, true);
        assert!(
            error.is_trial_point_infeasible(),
            "a profile whose candidates all refused THIS theta must let the outer \
             search step away, not abort the fit: {error}"
        );
        // The reasons still reach the message; the verdict is what changed.
        let rendered = error.to_string();
        assert!(rendered.contains("candidate 0"), "{rendered}");
        assert!(rendered.contains("candidate 1"), "{rendered}");
        assert!(rendered.contains("h' <= 0"), "{rendered}");
    }

    /// The mirror, and the reason this is not simply "always rho-local": a
    /// structural failure does not become true or false by moving theta, so
    /// one of them among the candidates keeps the whole profile structural and
    /// the seed loop stops instead of retrying it at every seed.
    #[test]
    fn one_structural_rejection_keeps_the_profile_structural_979() {
        let rejected = vec![
            Some("evaluator error: inner solve refused this trial point: h' <= 0".to_string()),
            Some("evaluator error: block layout is over-parameterized".to_string()),
        ];
        let error = mode_profile_exhausted_error(&rejected, false);
        assert!(
            !error.is_trial_point_infeasible(),
            "a structural rejection must not be graded rho-local: {error}"
        );
        assert!(matches!(
            error,
            CustomFamilyError::UnsupportedConfiguration { .. }
        ));
    }

    /// A candidate list with no recorded reason still has to produce a verdict,
    /// and the type system forces a guess there. The guess is the one
    /// `CustomFamilyError`'s own `From<String>` documents: trial point, because
    /// grading a rho-local refusal structural aborts a fit that was fittable
    /// one rho away, while the reverse only costs a bounded number of cheap
    /// identical failures.
    #[test]
    fn a_reasonless_rejection_defaults_to_the_trial_point_verdict_979() {
        let error = mode_profile_exhausted_error(&[None], true);
        assert!(error.is_trial_point_infeasible(), "{error}");
        assert!(error.to_string().contains("no finite converged result"));
    }
}
