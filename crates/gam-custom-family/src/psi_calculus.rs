//! The ψ coordinates of one outer evaluation at fixed β: each axis's first-order terms, the
//! second-order terms of a pair, and the drift of an axis's curvature with the coefficients.
//!
//! Each is the likelihood's share, which the family supplies, plus the penalty's and the
//! Jeffreys term's, which are assembled here and nowhere else.
use super::*;

/// `∂S_λ/∂ψ` of an axis that moves its block's penalties.
struct AxisPenalty {
    block: usize,
    local: usize,
    derivative: Array2<f64>,
}

/// One row of a ψψ block: the pair of an axis with another axis, or with a direction.
struct PsiRow {
    objective: f64,
    score: Array1<f64>,
    hessian: DriftDerivResult,
    ld_s: f64,
}

pub struct PsiCalculus<F> {
    family: F,
    states: Vec<ParameterBlockState>,
    specs: Vec<ParameterBlockSpec>,
    layout: SharedCustomFamilyHyperLayout,
    beta: Array1<f64>,
    ranges: Vec<(usize, usize)>,
    lambdas: Vec<Array1<f64>>,
    logdet_s: Vec<PenaltyPseudologdet>,
    penalties: Vec<Option<AxisPenalty>>,
    workspace: Option<Arc<dyn ExactNewtonJointPsiWorkspace>>,
    jeffreys_rows: JeffreysPsiWorkspace,
    /// The active Jeffreys term.
    jeffreys: Option<Arc<JeffreysCalculus<F>>>,
    /// Whether the criterion's curvature carries the Jeffreys completion.
    completion_priced: bool,
    /// Where the certificate reads which second-order terms the family does not publish.
    missing: Arc<std::sync::OnceLock<&'static str>>,
}

/// The pseudo-determinant of each block's penalty, which its value and every derivative in
/// ρ and ψ read, from the eigenspace of the assembled matrix (#192, #318, #2954).
fn penalty_logdet_blocks(
    s_lambdas: &[Array2<f64>],
) -> Result<Vec<PenaltyPseudologdet>, CustomFamilyError> {
    use rayon::iter::{IntoParallelRefIterator, ParallelIterator};
    s_lambdas
        .par_iter()
        .map(|s_lambda| PenaltyPseudologdet::from_assembled(s_lambda.clone(), None))
        .collect::<Result<_, String>>()
        .map_err(CustomFamilyError::trial_point)
}

/// Whether the axis moves its block's design. The likelihood does not depend on a design axis
/// that moves only the penalty.
fn moves_design(layout: &CustomFamilyHyperLayout, psi: usize) -> bool {
    layout.design_derivative(psi).is_some_and(|(_, _, derivative)| {
        derivative.implicit_operator.is_some()
            || std::iter::once(&derivative.x_psi)
                .chain(derivative.x_psi_psi.iter().flatten())
                .any(|matrix| matrix.iter().any(|&value| value != 0.0))
    })
}

/// A likelihood ψ curvature as one matrix.
pub(crate) fn dense_hessian(
    dense: &Array2<f64>,
    operator: Option<&Arc<dyn HyperOperator>>,
) -> Array2<f64> {
    match operator {
        Some(operator) => operator.mul_mat(&Array2::eye(operator.dim())),
        None => dense.clone(),
    }
}

pub(crate) fn dense_drift(drift: &DriftDerivResult) -> Array2<f64> {
    match drift {
        DriftDerivResult::Dense(matrix) => matrix.clone(),
        DriftDerivResult::Operator(operator) => operator.mul_mat(&Array2::eye(operator.dim())),
    }
}

/// Every axis's exact first-order likelihood terms: from the workspace, and from the family's
/// hook for an axis no workspace serves. Only an axis that moves the penalty alone may go
/// unserved.
pub(crate) fn first_order_terms<F: CustomFamily + ?Sized>(
    family: &F,
    states: &[ParameterBlockState],
    specs: &[ParameterBlockSpec],
    layout: &CustomFamilyHyperLayout,
    workspace: Option<&Arc<dyn ExactNewtonJointPsiWorkspace>>,
    total: usize,
) -> Result<Vec<ExactNewtonJointPsiTerms>, CustomFamilyError> {
    if let Some(workspace) = workspace
        && let Some(terms) = workspace.first_order_terms_all()?
    {
        if terms.len() != layout.len() {
            return Err(CustomFamilyError::trial_point(format!(
                "the hyper workspace returned {} first-order axes for {} hyper axes",
                terms.len(),
                layout.len()
            )));
        }
        return Ok(terms);
    }
    (0..layout.len())
        .map(|psi| {
            let served = match workspace {
                Some(workspace) => workspace.first_order_terms(psi)?,
                None => None,
            };
            let terms = match served {
                Some(terms) => Some(terms),
                None => family.exact_newton_joint_psi_terms(states, specs, layout, psi)?,
            };
            match (terms, layout.family_axis(psi)) {
                (Some(terms), _) => Ok(terms),
                (None, None) if moves_design(layout, psi) => {
                    Err(CustomFamilyError::UnsupportedConfiguration {
                        reason: format!(
                            "hyper axis {psi} moves a design and the family publishes no \
                             first-order likelihood terms for it"
                        ),
                    })
                }
                (None, None) => Ok(ExactNewtonJointPsiTerms::zeros(total)),
                (None, Some(axis)) => Err(CustomFamilyError::trial_point(format!(
                    "family-owned hyper axis {axis} has no exact first-order V_i/g_i/H_i terms"
                ))),
            }
        })
        .collect()
}

/// A pair's exact second-order likelihood terms. A pair that touches a family-owned axis moves
/// the likelihood, so its absence is an error.
pub(crate) fn second_order_terms<F: CustomFamily + ?Sized>(
    family: &F,
    states: &[ParameterBlockState],
    specs: &[ParameterBlockSpec],
    layout: &CustomFamilyHyperLayout,
    workspace: Option<&Arc<dyn ExactNewtonJointPsiWorkspace>>,
    i: usize,
    j: usize,
) -> Result<Option<ExactNewtonJointPsiSecondOrderTerms>, CustomFamilyError> {
    let terms = match workspace {
        Some(workspace) => workspace.second_order_terms(i, j)?,
        None => family.exact_newton_joint_psisecond_order_terms(states, specs, layout, i, j)?,
    };
    if terms.is_none() && (layout.family_axis(i).is_some() || layout.family_axis(j).is_some()) {
        return Err(CustomFamilyError::trial_point(format!(
            "typed family hyper pair ({i}, {j}) has no exact V_ij/g_ij/H_ij terms"
        )));
    }
    Ok(terms)
}

impl<F: CustomFamily + Clone + Send + Sync + 'static> PsiCalculus<F> {
    /// The coordinates at the mode `states`, with their callbacks when `eval_mode` asks for the
    /// Hessian. `completion_priced` states whether the criterion's curvature carries the
    /// completion of `jeffreys`.
    pub fn coordinates(
        family: &F,
        states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        options: &BlockwiseFitOptions,
        layout: &SharedCustomFamilyHyperLayout,
        per_block: &[Array1<f64>],
        s_lambdas: &[Array2<f64>],
        jeffreys: Option<&Arc<JeffreysCalculus<F>>>,
        completion_priced: bool,
        eval_mode: EvalMode,
    ) -> Result<ExtCoordBundle, CustomFamilyError> {
        let second_order = eval_mode == EvalMode::ValueGradientHessian;
        let workspace = if second_order || family.exact_newton_joint_psi_workspace_for_first_order_terms()
        {
            family.exact_newton_joint_psi_workspace_with_options(states, specs, layout, options)?
        } else {
            None
        };
        let jeffreys_rows = JeffreysPsiWorkspace::for_evaluation(
            family,
            states,
            specs,
            layout,
            options,
            workspace.as_ref(),
        )?;
        Self::with_workspace(
            family,
            states,
            specs,
            layout,
            per_block,
            s_lambdas,
            workspace,
            jeffreys_rows,
            jeffreys,
            completion_priced,
            second_order,
        )
    }

    /// [`Self::coordinates`] on the row measures it was given.
    pub(crate) fn with_workspace(
        family: &F,
        states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        layout: &SharedCustomFamilyHyperLayout,
        per_block: &[Array1<f64>],
        s_lambdas: &[Array2<f64>],
        workspace: Option<Arc<dyn ExactNewtonJointPsiWorkspace>>,
        jeffreys_rows: JeffreysPsiWorkspace,
        jeffreys: Option<&Arc<JeffreysCalculus<F>>>,
        completion_priced: bool,
        second_order: bool,
    ) -> Result<ExtCoordBundle, CustomFamilyError> {
        let lambdas = exact_lambdas_by_block(per_block, "psi hyper log strength")?;
        let ranges = block_param_ranges(specs);
        let penalties = (0..layout.len())
            .map(|psi| {
                layout.design_derivative(psi).map(|(block, local, derivative)| AxisPenalty {
                    block,
                    local,
                    derivative: assemble_block_local_s_psi(
                        derivative,
                        &lambdas[block],
                        ranges[block].1 - ranges[block].0,
                    ),
                })
            })
            .collect();
        let calculus = Self {
            family: family.clone(),
            states: states.to_vec(),
            specs: specs.to_vec(),
            layout: Arc::clone(layout),
            beta: flatten_state_betas(states, specs),
            ranges,
            lambdas,
            logdet_s: penalty_logdet_blocks(s_lambdas)?,
            penalties,
            workspace,
            jeffreys_rows,
            jeffreys: jeffreys.cloned(),
            completion_priced,
            missing: gam_solve::estimate::outer_eval_capture::missing_curvature_record(),
        };
        let coords = calculus.first_order(second_order)?;
        if !second_order {
            return Ok(ExtCoordBundle {
                coords,
                ext_ext_fn: None,
                rho_ext_fn: None,
                drift_fn: None,
                contracted_psi_fn: None,
            });
        }
        if completion_priced
            && let Some(jeffreys) = calculus.jeffreys.as_ref()
            && !jeffreys.completion_psi_curvature_is_served()
        {
            return Err(CustomFamilyError::UnsupportedConfiguration {
                reason: "the outer Hessian of a criterion that prices a psi-moving Jeffreys \
                         completion needs the completion's second psi partial and its mixed \
                         psi-beta drift, which this frame's workspace does not contract (gam#2930)"
                    .to_string(),
            });
        }
        let contracts = calculus.contracts_directions()?;
        let calculus = Arc::new(calculus);
        let (pair, rho_pair, contracted) =
            (Arc::clone(&calculus), Arc::clone(&calculus), Arc::clone(&calculus));
        // Display boundary (gam#2689): the drift and contraction callbacks are gam-problem
        // aliases over `Result<_, String>`.
        Ok(ExtCoordBundle {
            coords,
            ext_ext_fn: Some(Box::new(move |i, j| pair.pair(i, j))),
            rho_ext_fn: Some(Box::new(move |k, j| rho_pair.rho_pair(k, j))),
            contracted_psi_fn: contracts.then(|| {
                Arc::new(move |alpha: &[f64]| {
                    contracted.contracted(alpha).map_err(|error| error.to_string())
                }) as ContractedPsiSecondOrderFn
            }),
            drift_fn: family.exact_newton_joint_hessian_beta_dependent().then(|| {
                Box::new(move |psi: usize, direction: &Array1<f64>| {
                    calculus.drift(psi, direction).map_err(|error| error.to_string())
                }) as FixedDriftDerivFn
            }),
        })
    }

    fn total(&self) -> usize {
        self.beta.len()
    }

    fn first_order(&self, second_order: bool) -> Result<Vec<HyperCoord>, CustomFamilyError> {
        let total = self.total();
        let terms = first_order_terms(
            &self.family,
            &self.states,
            &self.specs,
            &self.layout,
            self.workspace.as_ref(),
            total,
        )?;
        let mut jeffreys = match self.jeffreys.as_ref() {
            Some(jeffreys) => jeffreys.psi_motion(
                &self.layout,
                &self.jeffreys_rows,
                self.workspace.as_ref(),
                &terms,
                self.completion_priced,
                second_order,
            )?,
            None => Vec::new(),
        }
        .into_iter();
        let b_depends_on_beta = self.family.exact_newton_joint_hessian_beta_dependent();
        Ok(terms
            .into_iter()
            .zip(&self.penalties)
            .map(|(terms, penalty)| {
                let mut a = terms.objective_psi;
                let mut g = terms.score_psi;
                let mut drift = match terms.hessian_psi_operator {
                    Some(operator) => HyperCoordDrift::from_parts(None, Some(operator)),
                    None => HyperCoordDrift::from_parts(Some(terms.hessian_psi), None),
                };
                let mut ld_s = 0.0;
                if let Some(penalty) = penalty {
                    let (start, end) = self.ranges[penalty.block];
                    let beta = self.beta.slice(s![start..end]);
                    let s_beta = penalty.derivative.dot(&beta);
                    a += 0.5 * beta.dot(&s_beta);
                    g.slice_mut(s![start..end]).scaled_add(1.0, &s_beta);
                    match drift.dense.as_mut() {
                        Some(dense) => dense
                            .slice_mut(s![start..end, start..end])
                            .scaled_add(1.0, &penalty.derivative),
                        None => {
                            drift.block_local = Some(BlockLocalDrift {
                                local: penalty.derivative.clone(),
                                start,
                                end,
                                total_dim: total,
                            })
                        }
                    }
                    ld_s =
                        self.logdet_s[penalty.block].tau_gradient_component(&penalty.derivative);
                }
                // The criterion subtracts `Φ` and its curvature adds the Jeffreys curvature.
                if let Some(motion) = jeffreys.next() {
                    a -= motion.value;
                    g -= &motion.score;
                    match drift.dense.as_mut() {
                        Some(dense) => *dense += &motion.curvature,
                        None => drift.dense = Some(motion.curvature),
                    }
                }
                HyperCoord {
                    a,
                    g,
                    drift,
                    ld_s,
                    b_depends_on_beta,
                    is_penalty_like: false,
                    firth_g: None,
                    tk_eta_fixed: None,
                    tk_x_fixed: None,
                }
            })
            .collect())
    }

    /// Whether the information's second ψ motion is the likelihood's own pair curvature.
    fn information_is_likelihood(&self) -> bool {
        matches!(self.jeffreys_rows, JeffreysPsiWorkspace::Likelihood)
            && self.family.joint_jeffreys_information_matches_observed_hessian()
    }

    /// Add the penalty's and the Jeffreys term's share of `ψ_i` paired with `Σ_j α_j ψ_j`, where
    /// `mixed` is the information's own second derivative along the two, or `None` where it is
    /// the likelihood's.
    fn close(
        &self,
        mut row: PsiRow,
        i: usize,
        alpha: &[f64],
        jeffreys: Option<(&JeffreysCalculus<F>, &PsiDirection)>,
        mixed: Option<Array2<f64>>,
    ) -> Result<PsiRow, CustomFamilyError> {
        let total = self.total();
        if let Some((jeffreys, along)) = jeffreys {
            let mixed = mixed.unwrap_or_else(|| dense_drift(&row.hessian));
            let completion = self.completion_priced
                && !completion_curvature_ablated(CompletionCurvatureAblation::PsiPair);
            let motion = jeffreys.psi_pair(i, along, &mixed, completion)?;
            row.objective -= motion.value;
            row.score -= &motion.score;
            row.hessian = add_dense(Some(row.hessian), motion.curvature, total);
        }
        let Some(own) = self.penalties[i].as_ref() else {
            return Ok(row);
        };
        let moved: Vec<(f64, &AxisPenalty)> = alpha
            .iter()
            .zip(&self.penalties)
            .filter(|(weight, _)| **weight != 0.0)
            .filter_map(|(weight, other)| Some((*weight, other.as_ref()?)))
            .filter(|(_, other)| other.block == own.block)
            .collect();
        if moved.is_empty() {
            return Ok(row);
        }
        let (start, end) = self.ranges[own.block];
        let mut first = Array2::<f64>::zeros((end - start, end - start));
        let mut second = first.clone();
        for (weight, other) in moved {
            first.scaled_add(weight, &other.derivative);
            second.scaled_add(
                weight,
                &assemble_block_local_s_psi_psi(
                    &self.layout.design_derivative_blocks()[own.block][own.local],
                    other.local,
                    &self.lambdas[own.block],
                    end - start,
                ),
            );
        }
        let beta = self.beta.slice(s![start..end]);
        let s_beta = second.dot(&beta);
        row.objective += 0.5 * beta.dot(&s_beta);
        row.score.slice_mut(s![start..end]).scaled_add(1.0, &s_beta);
        row.ld_s = self.logdet_s[own.block].tau_hessian_component(
            &own.derivative,
            &first,
            Some(&second),
        );
        row.hessian = match row.hessian {
            DriftDerivResult::Dense(mut matrix) => {
                matrix
                    .slice_mut(s![start..end, start..end])
                    .scaled_add(1.0, &second);
                DriftDerivResult::Dense(matrix)
            }
            DriftDerivResult::Operator(operator) => {
                DriftDerivResult::Operator(Arc::new(CompositeHyperOperator {
                    dense: None,
                    operators: vec![
                        operator,
                        Arc::new(BlockLocalDrift {
                            local: second,
                            start,
                            end,
                            total_dim: total,
                        }),
                    ],
                    dim_hint: total,
                }))
            }
        };
        Ok(row)
    }

    fn pair(&self, i: usize, j: usize) -> Result<HyperCoordPair, CustomFamilyError> {
        let total = self.total();
        if i.max(j) >= self.layout.len() {
            return Err(CustomFamilyError::trial_point(format!(
                "typed hyper pair index out of bounds: ({i}, {j}) for {} axes",
                self.layout.len()
            )));
        }
        let terms = second_order_terms(
            &self.family,
            &self.states,
            &self.specs,
            &self.layout,
            self.workspace.as_ref(),
            i,
            j,
        )?
        .unwrap_or_else(|| {
            if moves_design(&self.layout, i) && moves_design(&self.layout, j) {
                self.missing.get_or_init(|| {
                    "the likelihood's second derivatives along two moving design axes"
                });
            }
            ExactNewtonJointPsiSecondOrderTerms {
                objective_psi_psi: 0.0,
                score_psi_psi: Array1::zeros(total),
                hessian_psi_psi: Array2::zeros((total, total)),
                hessian_psi_psi_operator: None,
            }
        });
        let hessian = match terms.hessian_psi_psi_operator {
            Some(operator) => DriftDerivResult::Operator(operator),
            None if terms.hessian_psi_psi.dim() == (total, total) => {
                DriftDerivResult::Dense(terms.hessian_psi_psi)
            }
            None => {
                return Err(CustomFamilyError::trial_point(format!(
                    "typed hyper pair ({i}, {j}) returned dense Hessian shape {:?}, expected \
                     ({total}, {total})",
                    terms.hessian_psi_psi.dim()
                )));
            }
        };
        if terms.score_psi_psi.len() != total {
            return Err(CustomFamilyError::trial_point(format!(
                "typed hyper pair ({i}, {j}) returned score length {}, expected {total}",
                terms.score_psi_psi.len()
            )));
        }
        let row = PsiRow {
            objective: terms.objective_psi_psi,
            score: terms.score_psi_psi,
            hessian,
            ld_s: 0.0,
        };
        let mut alpha = vec![0.0; self.layout.len()];
        alpha[j] = 1.0;
        let along = match self.jeffreys.as_ref() {
            Some(jeffreys) => Some((jeffreys.as_ref(), jeffreys.psi_direction(&alpha)?)),
            None => None,
        };
        let mixed = match self.jeffreys.as_ref().filter(|_| !self.information_is_likelihood()) {
            Some(jeffreys) => Some(jeffreys.psi_psi_information(i, j)?),
            None => None,
        };
        let row = self.close(
            row,
            i,
            &alpha,
            along.as_ref().map(|(jeffreys, along)| (*jeffreys, along)),
            mixed,
        )?;
        let (b_mat, b_operator) = match row.hessian {
            DriftDerivResult::Dense(matrix) => (matrix, None),
            DriftDerivResult::Operator(operator) => (Array2::zeros((0, 0)), Some(operator)),
        };
        Ok(HyperCoordPair {
            a: row.objective,
            g: row.score,
            b_mat,
            b_operator,
            ld_s: row.ld_s,
        })
    }

    /// Whether one row pass can apply the ψψ block to every direction.
    ///
    /// A row pass that follows no single pair contracts neither the completion's pair partial nor
    /// the motion of an information that is not the observed Hessian (gam#2922). A workspace
    /// declines a direction by the axes it moves, so one direction that moves every axis decides.
    fn contracts_directions(&self) -> Result<bool, CustomFamilyError> {
        let Some(workspace) = self.workspace.as_ref() else {
            return Ok(false);
        };
        let every = vec![1.0; self.layout.len()];
        if self.jeffreys.is_some() {
            if self.completion_priced
                || !self.family.joint_jeffreys_information_matches_observed_hessian()
            {
                return Ok(false);
            }
            if let JeffreysPsiWorkspace::FullData(rows) = &self.jeffreys_rows
                && match rows {
                    Some(rows) => rows.second_order_terms_contracted(&every)?.is_none(),
                    None => true,
                }
            {
                return Ok(false);
            }
        }
        match workspace.second_order_terms_contracted(&every)? {
            Some(terms) => self.contracted_shape(&terms).map(|()| true),
            None => Ok(false),
        }
    }

    fn contracted_shape(
        &self,
        terms: &ExactNewtonJointPsiSecondOrderContracted,
    ) -> Result<(), CustomFamilyError> {
        let (axes, total) = (self.layout.len(), self.total());
        if terms.objective.len() == axes
            && terms.score.dim() == (axes, total)
            && terms.hessian.len() == axes
        {
            return Ok(());
        }
        Err(CustomFamilyError::trial_point(format!(
            "contracted ψψ hook: family kernel shape mismatch (objective={}, score={}x{}, \
             hessian={}, psi_dim={axes}, beta_dim={total})",
            terms.objective.len(),
            terms.score.nrows(),
            terms.score.ncols(),
            terms.hessian.len(),
        )))
    }

    /// The ψψ block applied to `α`, or `None` where the workspace declines the direction.
    fn contracted(
        &self,
        alpha: &[f64],
    ) -> Result<Option<ContractedPsiSecondOrder>, CustomFamilyError> {
        if alpha.len() != self.layout.len() {
            return Err(CustomFamilyError::trial_point(format!(
                "contracted ψψ hook: alpha_psi length {} != psi_dim {}",
                alpha.len(),
                self.layout.len()
            )));
        }
        let Some(terms) = (match self.workspace.as_ref() {
            Some(workspace) => workspace.second_order_terms_contracted(alpha)?,
            None => None,
        }) else {
            return Ok(None);
        };
        self.contracted_shape(&terms)?;
        let along = match self.jeffreys.as_ref() {
            Some(jeffreys) => Some((jeffreys.as_ref(), jeffreys.psi_direction(alpha)?)),
            None => None,
        };
        let information = match (&self.jeffreys_rows, along.as_ref()) {
            (JeffreysPsiWorkspace::FullData(Some(rows)), Some(_)) => {
                let terms = rows.second_order_terms_contracted(alpha)?.ok_or_else(|| {
                    CustomFamilyError::trial_point(
                        "contracted ψψ hook: the full-data Jeffreys workspace declined a combined \
                         psi direction its likelihood workspace serves",
                    )
                })?;
                self.contracted_shape(&terms)?;
                Some(terms.hessian)
            }
            _ => None,
        };
        let mut block = ContractedPsiSecondOrder {
            objective: terms.objective,
            score: terms.score,
            hessian: Vec::with_capacity(alpha.len()),
            ld_s: Array1::zeros(alpha.len()),
        };
        for (i, hessian) in terms.hessian.into_iter().enumerate() {
            let row = PsiRow {
                objective: block.objective[i],
                score: block.score.row(i).to_owned(),
                hessian,
                ld_s: 0.0,
            };
            let row = self.close(
                row,
                i,
                alpha,
                along.as_ref().map(|(jeffreys, along)| (*jeffreys, along)),
                information.as_ref().map(|rows| dense_drift(&rows[i])),
            )?;
            block.objective[i] = row.objective;
            block.score.row_mut(i).assign(&row.score);
            block.hessian.push(row.hessian);
            block.ld_s[i] = row.ld_s;
        }
        Ok(Some(block))
    }

    /// `ρ_k` with `ψ_j`: `λ_k ∂S_k/∂ψ_j`, nonzero where `ψ_j` moves the penalty `S_k`.
    fn rho_pair(&self, k: usize, j: usize) -> Result<HyperCoordPair, CustomFamilyError> {
        let total = self.total();
        let mut before = k;
        let owner = self.lambdas.iter().position(|lambdas| {
            let here = before < lambdas.len();
            before -= if here { 0 } else { lambdas.len() };
            here
        });
        let (Some(block), Some(penalty)) = (owner, self.penalties.get(j)) else {
            return Err(CustomFamilyError::trial_point(format!(
                "rho×typed-hyper pair index out of bounds: ({k}, {j}) for {} rho and {} non-rho axes",
                self.lambdas.iter().map(|lambdas| lambdas.len()).sum::<usize>(),
                self.layout.len()
            )));
        };
        let mut pair = HyperCoordPair {
            a: 0.0,
            g: Array1::zeros(total),
            b_mat: Array2::zeros((total, total)),
            b_operator: None,
            ld_s: 0.0,
        };
        let Some(axis) = penalty.as_ref().filter(|axis| axis.block == block) else {
            return Ok(pair);
        };
        let (start, end) = self.ranges[block];
        let lambda = self.lambdas[block][before];
        let mut only = Array1::zeros(self.lambdas[block].len());
        only[before] = 1.0;
        let moved = assemble_block_local_s_psi(
            &self.layout.design_derivative_blocks()[axis.block][axis.local],
            &only,
            end - start,
        );
        pair.ld_s = self.logdet_s[block].rho_tau_hessian_component(
            &self.specs[block].penalties[before].to_dense(),
            lambda,
            &axis.derivative,
            Some(&moved),
        );
        let beta = self.beta.slice(s![start..end]);
        let s_beta = moved.dot(&beta) * lambda;
        pair.a = 0.5 * beta.dot(&s_beta);
        pair.g.slice_mut(s![start..end]).assign(&s_beta);
        pair.b_mat
            .slice_mut(s![start..end, start..end])
            .scaled_add(lambda, &moved);
        Ok(pair)
    }

    /// `D_β B_ψ[direction]` of the axis's curvature drift `B_ψ`. The penalty does not move with β.
    fn drift(
        &self,
        psi: usize,
        direction: &Array1<f64>,
    ) -> Result<Option<DriftDerivResult>, CustomFamilyError> {
        let likelihood = match self.workspace.as_ref() {
            Some(workspace) => workspace.hessian_directional_derivative(psi, direction)?,
            None => self
                .family
                .exact_newton_joint_psihessian_directional_derivative(
                    &self.states,
                    &self.specs,
                    &self.layout,
                    psi,
                    direction,
                )?
                .map(DriftDerivResult::Dense),
        };
        if likelihood.is_none() {
            if self.layout.family_axis(psi).is_some() {
                return Err(CustomFamilyError::trial_point(format!(
                    "family-owned hyper axis {psi} has no exact D_beta H_i[u] term for the \
                     requested direction"
                )));
            }
            if moves_design(&self.layout, psi) {
                self.missing.get_or_init(|| {
                    "the likelihood curvature's mixed derivative in a design axis and the \
                     coefficients"
                });
            }
        }
        let Some(jeffreys) = self.jeffreys.as_ref() else {
            return Ok(likelihood);
        };
        let completion = self.completion_priced
            && !completion_curvature_ablated(CompletionCurvatureAblation::BetaPsi);
        let drift = jeffreys.psi_drift(psi, direction, completion)?;
        Ok(Some(add_dense(likelihood, drift, self.total())))
    }
}
