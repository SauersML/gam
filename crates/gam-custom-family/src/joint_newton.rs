//! What the joint Newton solve and the outer derivatives share: the joint Hessian's source and its
//! dense form, the curvature drifts, the trust-region steps and radius, the rounding bands of the
//! objective, the conjugate-gradient forcing, and the coupled line-search and gradient loads.
//!
//! The block-diagonal trait-default assemblers (`exact_newton_joint_hessian_*`
//! from exact blocks / working sets and the cross-block coupling probe) are
//! single-sourced in `gam_problem::custom_family::joint_newton_defaults`,
//! where the `CustomFamily` trait that consumes them lives.

use super::*;

/// The family's own dense joint Hessian. A coupled likelihood that supplies none is
/// refused: its per-block working sets would drop the curvature between blocks.
pub(crate) fn exact_newton_joint_hessian_symmetrized<
    F: CustomFamily + Clone + Send + Sync + 'static,
>(
    family: &F,
    states: &[ParameterBlockState],
    specs: &[ParameterBlockSpec],
    total: usize,
    context: &str,
) -> Result<Array2<f64>, CustomFamilyError> {
    let mut h = family
        .exact_newton_joint_hessian_with_specs(states, specs)?
        .ok_or_else(|| CustomFamilyError::UnsupportedConfiguration {
            reason: format!(
                "{context}: a coupled {}-block likelihood must supply its joint Hessian \
                 (`exact_newton_joint_hessian` with `has_explicit_joint_hessian`); one that does \
                 not couple its blocks must declare `likelihood_blocks_uncoupled`",
                specs.len()
            ),
        })?;
    if h.dim() != (total, total) {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: format!("{context}: got {:?}, expected {total}x{total}", h.dim()),
        });
    }
    symmetrize_dense_in_place(&mut h);
    Ok(h)
}

/// A likelihood's joint Hessian: a matrix, or the products of its workspace.
pub enum JointHessianSource {
    Dense(Array2<f64>),
    Operator(JointHessianOperator),
}

/// The matrix-free joint Hessian of a workspace.
pub struct JointHessianOperator {
    workspace: Arc<dyn ExactNewtonJointHessianWorkspace>,
    pub diagonal: Array1<f64>,
    context: String,
}

impl JointHessianOperator {
    pub fn apply(&self, vector: &Array1<f64>) -> Result<Array1<f64>, CustomFamilyError> {
        let mut out = Array1::<f64>::zeros(self.diagonal.len());
        self.apply_into(vector, &mut out)?;
        Ok(out)
    }

    pub(crate) fn apply_into(
        &self,
        vector: &Array1<f64>,
        out: &mut Array1<f64>,
    ) -> Result<(), CustomFamilyError> {
        if !self.workspace.hessian_matvec_into(vector, out)? {
            return Err(self.without_products());
        }
        if out.iter().any(|value| !value.is_finite()) {
            return Err(CustomFamilyError::NumericalFailure {
                reason: format!("{}: operator matvec returned non-finite values", self.context),
            });
        }
        Ok(())
    }

    /// The workspace's own dense build, or one batched product with the identity, which sweeps
    /// the rows once for all columns.
    fn to_dense(&self) -> Result<Array2<f64>, CustomFamilyError> {
        let total = self.diagonal.len();
        if let Some(matrix) = self.workspace.hessian_dense_forced()? {
            return symmetrized_square_matrix(matrix, total, &self.context);
        }
        let mut matrix = Array2::<f64>::zeros((total, total));
        if !self.workspace.hessian_apply_mat(&Array2::eye(total), &mut matrix)? {
            return Err(self.without_products());
        }
        symmetrized_square_matrix(matrix, total, &self.context)
    }

    fn without_products(&self) -> CustomFamilyError {
        CustomFamilyError::UnsupportedConfiguration {
            reason: format!("{}: the workspace announced Hessian products and served none", self.context),
        }
    }
}

/// Refuse a dense joint Hessian past the memory governor's single-materialization cap. The same
/// cap decides when conjugate gradients are the only solve (`JointHessianWork::pcg_attempt`), so
/// a Hessian whose step may be handed to the dense route is never refused here.
pub(crate) fn ensure_exact_joint_hessian_dense_budget(
    total: usize,
    context: &str,
) -> Result<(), CustomFamilyError> {
    let cap = gam_runtime::resource::MemoryGovernor::global().single_materialization_cap_bytes();
    let bytes = total
        .checked_mul(total)
        .and_then(|cells| cells.checked_mul(std::mem::size_of::<f64>()))
        .unwrap_or(usize::MAX);
    if bytes > cap {
        return Err(CustomFamilyError::UnsupportedConfiguration {
            reason: format!(
                "{context}: the dense joint Hessian of {total} coefficients takes {bytes} bytes, \
                 past the memory governor's single-materialization cap of {cap} bytes"
            ),
        });
    }
    Ok(())
}

/// Refuse a curvature with a non-finite entry, naming the first: its spectrum is NaN, so no
/// certificate could ever be met and no step is defined (gam#1088). An operator is read at its
/// diagonal, where a collapsed row weight shows.
pub(crate) fn joint_hessian_source_finite_check(
    source: &JointHessianSource,
) -> Result<(), CustomFamilyError> {
    let offender = match source {
        JointHessianSource::Dense(hessian) => {
            hessian.indexed_iter().find(|(_, value)| !value.is_finite())
        }
        JointHessianSource::Operator(operator) => operator
            .diagonal
            .iter()
            .enumerate()
            .find(|(_, value)| !value.is_finite())
            .map(|(index, value)| ((index, index), value)),
    };
    match offender {
        None => Ok(()),
        Some(((row, col), value)) => Err(CustomFamilyError::NumericalFailure {
            reason: format!(
                "smooth-regularized logdet Hessian contains non-finite entry at ({row}, {col}): {value}"
            ),
        }),
    }
}

pub(crate) fn materialize_joint_hessian_source(
    source: &JointHessianSource,
    total: usize,
    context: &str,
) -> Result<Array2<f64>, CustomFamilyError> {
    match source {
        JointHessianSource::Dense(matrix) => Ok(matrix.clone()),
        JointHessianSource::Operator(operator) => {
            ensure_exact_joint_hessian_dense_budget(total, context)?;
            operator.to_dense()
        }
    }
}

/// The workspace's joint Hessian in the form it prefers for the inner solve, or `None` where it
/// offers none. A workspace that prefers products and lacks them is refused.
pub fn exact_newton_joint_hessian_source_from_workspace(
    workspace: &Arc<dyn ExactNewtonJointHessianWorkspace>,
    total: usize,
    context: &str,
) -> Result<Option<JointHessianSource>, CustomFamilyError> {
    let prefers_products =
        workspace.hessian_source_preference() == JointHessianSourcePreference::Operator;
    if !prefers_products && let Some(hessian) = workspace.hessian_dense()? {
        return symmetrized_square_matrix(hessian, total, context)
            .map(|hessian| Some(JointHessianSource::Dense(hessian)));
    }
    let diagonal = if workspace.hessian_matvec_available() {
        workspace.hessian_diagonal()?
    } else {
        None
    };
    let Some(diagonal) = diagonal else {
        if prefers_products {
            return Err(CustomFamilyError::UnsupportedConfiguration {
                reason: format!(
                    "{context}: the workspace prefers Hessian products and does not provide them \
                     with a diagonal"
                ),
            });
        }
        return Ok(None);
    };
    if diagonal.len() != total {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: format!(
                "{context}: operator diagonal length mismatch: got {}, expected {total}",
                diagonal.len()
            ),
        });
    }
    if diagonal.iter().any(|value| !value.is_finite()) {
        return Err(CustomFamilyError::NumericalFailure {
            reason: format!("{context}: operator diagonal contains non-finite values"),
        });
    }
    Ok(Some(JointHessianSource::Operator(JointHessianOperator {
        workspace: Arc::clone(workspace),
        diagonal,
        context: context.to_string(),
    })))
}

pub(crate) fn symmetrized_square_matrix(
    mut matrix: Array2<f64>,
    expected: usize,
    context: &str,
) -> Result<Array2<f64>, CustomFamilyError> {
    if matrix.nrows() != expected || matrix.ncols() != expected {
        return Err(CustomFamilyError::DimensionMismatch { reason: format!(
            "{context}: got {}x{}, expected {}x{}",
            matrix.nrows(),
            matrix.ncols(),
            expected,
            expected
        ) });
    }
    if matrix.iter().any(|value| !value.is_finite()) {
        return Err(CustomFamilyError::NumericalFailure {
            reason: format!("{context}: matrix contains non-finite values"),
        });
    }
    symmetrize_dense_in_place(&mut matrix);
    Ok(matrix)
}

/// The likelihood curvature at one mode, in the scale the family states it in.
pub(crate) struct LikelihoodCurvature {
    pub(crate) hessian: Array2<f64>,
    /// The factor every ρ-driven curvature takes in that scale.
    pub(crate) rho_curvature_scale: f64,
    /// `log|H|` less the log-determinant of the scaled Hessian.
    pub(crate) hessian_logdet_correction: f64,
    /// Whether the family states `H` and its β-derivatives in a scale of its own
    /// (`exact_newton_outer_curvature`).
    pub(crate) rescaled: bool,
}

impl LikelihoodCurvature {
    /// The certificate's own matrix, unless the family states one in its own scale.
    fn at<F: CustomFamily + Clone + Send + Sync + 'static>(
        family: &F,
        inner: &BlockwiseInnerResult,
    ) -> Result<Self, CustomFamilyError> {
        let certified = &inner.certified_curvature()?.likelihood;
        let Some(curvature) = family.exact_newton_outer_curvature(&inner.block_states)? else {
            return Ok(Self::unscaled(certified.clone()));
        };
        Ok(Self {
            hessian: symmetrized_square_matrix(
                curvature.hessian,
                certified.nrows(),
                "joint exact-newton Hessian of the outer evaluation",
            )?,
            rho_curvature_scale: curvature.rho_curvature_scale,
            hessian_logdet_correction: curvature.hessian_logdet_correction,
            rescaled: true,
        })
    }

    pub(crate) fn unscaled(hessian: Array2<f64>) -> Self {
        Self {
            hessian,
            rho_curvature_scale: 1.0,
            hessian_logdet_correction: 0.0,
            rescaled: false,
        }
    }
}

/// What the outer criterion reads of the likelihood at one mode.
pub(crate) struct ModeCurvature {
    pub(crate) beta: Array1<f64>,
    pub(crate) states: Arc<Vec<ParameterBlockState>>,
    /// The inner solve's workspace at the mode, or a new one where it kept none.
    pub(crate) workspace: Option<Arc<dyn ExactNewtonJointHessianWorkspace>>,
    pub(crate) likelihood: LikelihoodCurvature,
}

impl ModeCurvature {
    pub(crate) fn at<F: CustomFamily + Clone + Send + Sync + 'static>(
        family: &F,
        inner: &BlockwiseInnerResult,
        specs: &[ParameterBlockSpec],
        options: &BlockwiseFitOptions,
    ) -> Result<Self, CustomFamilyError> {
        let beta = flatten_state_betas(&inner.block_states, specs);
        let workspace = match inner.joint_workspace.clone() {
            Some(workspace) => Some(workspace),
            None => family.exact_newton_joint_hessian_workspace_with_options(
                &inner.block_states,
                specs,
                options,
            )?,
        };
        Ok(Self {
            beta,
            states: Arc::new(inner.block_states.clone()),
            workspace,
            likelihood: LikelihoodCurvature::at(family, inner)?,
        })
    }

    /// Build the caches an evaluation in `eval_mode` reads, here at the top of the thread
    /// pool: a value reads none, a gradient the third derivatives, a Hessian the fourth
    /// (gam#979).
    pub(crate) fn warm_up(&self, eval_mode: EvalMode) -> Result<(), CustomFamilyError> {
        if let Some(workspace) = self.workspace.as_ref() {
            workspace.warm_up_outer_caches_for_mode(eval_mode)?;
        }
        Ok(())
    }

    pub(crate) fn drifts<F: CustomFamily + Clone + Send + Sync + 'static>(
        &self,
        family: &F,
        specs: &[ParameterBlockSpec],
    ) -> JointDerivProvider {
        joint_curvature_drifts(
            family,
            &self.states,
            specs,
            self.beta.len(),
            self.workspace.as_ref().filter(|_| !self.likelihood.rescaled),
        )
    }
}

/// The β-derivatives of the likelihood curvature at `states`: the workspace's operators
/// where it has them, else the family's dense directional derivatives. A family with a
/// rescaled curvature (`exact_newton_outer_curvature`) states only the latter in its scale,
/// so the caller withholds the workspace. Every direction is the perturbation `δβ` itself;
/// [`JointDerivProvider`] owns the sign of the mode response.
///
/// A family whose curvature moves with β and that publishes no second derivative of it has no
/// outer Hessian. It says so in `outer_hyper_hessian_dense_available`.
pub(crate) fn joint_curvature_drifts<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    states: &Arc<Vec<ParameterBlockState>>,
    specs: &[ParameterBlockSpec],
    total: usize,
    workspace: Option<&Arc<dyn ExactNewtonJointHessianWorkspace>>,
) -> JointDerivProvider {
    let point = Arc::new((family.clone(), specs.to_vec(), Arc::clone(states)));
    let dense = move |drift: Array2<f64>, context: &str| {
        symmetrized_square_matrix(drift, total, context).map(DriftDerivResult::Dense)
    };
    let (first_point, first_workspace) = (Arc::clone(&point), workspace.cloned());
    let (second_point, second_workspace) = (point, workspace.cloned());
    let compute_dh: DriftFn = Arc::new(move |direction: &Array1<f64>| {
        if let Some(workspace) = first_workspace.as_ref()
            && let Some(operator) = workspace.directional_derivative_operator(direction)?
        {
            return Ok(Some(DriftDerivResult::Operator(operator)));
        }
        let (family, specs, states) = &*first_point;
        let drift = family
            .exact_newton_joint_hessian_directional_derivative_with_specs(states, specs, direction)?
            .ok_or_else(|| CustomFamilyError::UnsupportedConfiguration {
                reason: "joint exact-newton dH unavailable for analytic outer gradient".to_string(),
            })?;
        dense(drift, "joint exact-newton dH shape mismatch").map(Some)
    });
    let compute_d2h: SecondDriftFn = Arc::new(move |u: &Array1<f64>, v: &Array1<f64>| {
        if let Some(workspace) = second_workspace.as_ref()
            && let Some(operator) = workspace.second_directional_derivative_operator(u, v)?
        {
            return Ok(Some(DriftDerivResult::Operator(operator)));
        }
        let (family, specs, states) = &*second_point;
        let drift = family.exact_newton_joint_hessian_second_directional_derivative_with_specs(
            states, specs, u, v,
        )?;
        let drift = match drift {
            Some(drift) => drift,
            None if family.exact_newton_joint_hessian_beta_dependent() => {
                return Err(CustomFamilyError::UnsupportedConfiguration {
                    reason: "the outer Hessian needs the second derivative of the family's \
                             curvature: implement \
                             `exact_newton_joint_hessiansecond_directional_derivative`, or \
                             return false from `outer_hyper_hessian_dense_available` to search on \
                             the gradient"
                        .to_string(),
                });
            }
            None => Array2::zeros((total, total)),
        };
        dense(drift, "joint exact-newton d2H shape mismatch").map(Some)
    });
    // An operator a batch does not have is asked for on its own, so its drift comes from the
    // family and is not dropped.
    let compute_dh_many = workspace.cloned().map(|workspace| -> DriftManyFn {
        let compute_dh = Arc::clone(&compute_dh);
        Arc::new(move |directions: &[Array1<f64>]| {
            workspace
                .directional_derivative_operators(directions)?
                .into_iter()
                .zip(directions)
                .map(|(operator, direction)| match operator {
                    Some(operator) => Ok(Some(DriftDerivResult::Operator(operator))),
                    None => compute_dh(direction),
                })
                .collect()
        })
    });
    let compute_d2h_many = workspace.cloned().map(|workspace| -> SecondDriftManyFn {
        let compute_d2h = Arc::clone(&compute_d2h);
        Arc::new(move |pairs: &[(Array1<f64>, Array1<f64>)]| {
            workspace
                .second_directional_derivative_operators(pairs)?
                .into_iter()
                .zip(pairs)
                .map(|(operator, (u, v))| match operator {
                    Some(operator) => Ok(Some(DriftDerivResult::Operator(operator))),
                    None => compute_d2h(u, v),
                })
                .collect()
        })
    });
    JointDerivProvider {
        compute_dh,
        compute_dh_many,
        compute_d2h,
        compute_d2h_many,
        second_correction_traces: workspace.cloned().map(second_correction_traces),
    }
}

/// The second-order correction traces from the workspace's row kernels
/// (gam#2922), for the drifts [`joint_curvature_drifts`] forms.
///
/// The correction for `(v_k, v_l, u_kl)` is `D_β H[u_kl] + D²_β H[−v_l, −v_k]`
/// ([`JointDerivProvider`]), so its trace against `F` is the workspace's trace
/// with mode `u_kl` at the direction pair `(v_l, v_k)`: the two sign flips
/// cancel in the bilinear term. The distinct `v` directions are passed once
/// each, so the kernel reads all K(K+1)/2 pairs off one contraction per row. The
/// closure answers `None` when the workspace has no such kernel.
fn second_correction_traces(
    workspace: Arc<dyn ExactNewtonJointHessianWorkspace>,
) -> SecondCorrectionTracesFn {
    Arc::new(
        move |factor: &Array2<f64>, triples: &[(Array1<f64>, Array1<f64>, Array1<f64>)]| {
            let total = factor.nrows();
            let mut second_modes = Array2::<f64>::zeros((total, triples.len()));
            let mut distinct: Vec<&Array1<f64>> = Vec::new();
            let mut pairs = Vec::with_capacity(triples.len());
            for (column, (v_k, v_l, u_kl)) in triples.iter().enumerate() {
                second_modes.column_mut(column).assign(u_kl);
                let l = distinct_direction_index(&mut distinct, v_l);
                let k = distinct_direction_index(&mut distinct, v_k);
                pairs.push((l, k));
            }
            let mut directions = Array2::<f64>::zeros((total, distinct.len()));
            for (column, direction) in distinct.iter().enumerate() {
                directions.column_mut(column).assign(*direction);
            }
            let Some(traces) = workspace.projected_second_correction_traces(
                factor,
                &second_modes,
                &directions,
                &pairs,
            )?
            else {
                return Ok(None);
            };
            if traces.len() != triples.len() {
                return Err(CustomFamilyError::DimensionMismatch {
                    reason: format!(
                        "second-order correction traces: {} traces for {} triples",
                        traces.len(),
                        triples.len()
                    ),
                });
            }
            Ok(Some(traces.to_vec()))
        },
    )
}

/// The index of `direction` among `distinct`, appending it the first time it
/// is seen. Equality is exact.
pub(crate) fn distinct_direction_index<'d>(
    distinct: &mut Vec<&'d Array1<f64>>,
    direction: &'d Array1<f64>,
) -> usize {
    if let Some(index) = distinct.iter().position(|seen| *seen == direction) {
        return index;
    }
    distinct.push(direction);
    distinct.len() - 1
}

pub fn custom_family_outer_derivatives<F: CustomFamily + ?Sized>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
) -> (gam_problem::Derivative, gam_problem::DeclaredHessianForm) {
    use gam_problem::{DeclaredHessianForm, Derivative};

    // The outer declaration follows the family's capability: what it can
    // compute analytically, whatever the problem size.
    let policy = family.outer_derivative_policy(specs, options);
    let gradient = if policy.capability.has_gradient() {
        Derivative::Analytic
    } else {
        Derivative::Unavailable
    };
    let hessian = if custom_family_outer_hessian_absence(family, specs, options).is_none() {
        DeclaredHessianForm::Either
    } else {
        DeclaredHessianForm::Unavailable
    };

    (gradient, hessian)
}

/// Why the custom-family outer search declares no analytic ρ-Hessian, or `None` when it declares
/// one. [`custom_family_outer_derivatives`] and the smoothing-correction mint read this one
/// predicate, so a fit's typed absence names exactly the condition that withheld the Hessian
/// (#2677).
pub fn custom_family_outer_hessian_absence<F: CustomFamily + ?Sized>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
) -> Option<gam_solve::model_types::OuterHessianAbsence> {
    use gam_solve::model_types::OuterHessianAbsence;

    // An armed Jeffreys term needs the family's third information derivative for its exact
    // outer Hessian (`JeffreysCalculus`).
    if !options.use_outer_hessian {
        Some(OuterHessianAbsence::DisabledByOptions)
    } else if !family
        .outer_derivative_policy(specs, options)
        .capability
        .has_hessian()
    {
        Some(OuterHessianAbsence::FirstOrderCapability)
    } else if family.joint_jeffreys_term_required()
        && family.jeffreys_third_information_derivative().is_none()
    {
        Some(OuterHessianAbsence::ArmedJeffreysWithoutThirdInformationDerivative)
    } else {
        None
    }
}

/// The band `ε_f` one evaluation of the inner objective is accurate to, as the
/// Sun–Nocedal ratio of [`opt::TrustRegionPolicy::noise_tolerant`] reads it (gam#3240).
///
/// A realized reduction is a difference of two evaluations.
/// [`ObjectiveAccumulation::between_endpoints`] bounds the rounding of that difference, so half
/// of its ceiling is the band of one evaluation. One evaluation can carry more than half when its
/// rounding sits at one endpoint, so the band is never below what
/// [`ObjectiveResolutionWitness::measured`] has seen. A ceiling that is not finite bounds
/// nothing.
pub(crate) fn joint_objective_evaluation_band(
    measured_resolution: f64,
    evaluation_roundoff_ceiling: f64,
) -> f64 {
    let measured = if measured_resolution.is_finite() && measured_resolution > 0.0 {
        measured_resolution
    } else {
        0.0
    };
    if evaluation_roundoff_ceiling.is_finite() && evaluation_roundoff_ceiling > 0.0 {
        (0.5 * evaluation_roundoff_ceiling).max(measured)
    } else {
        measured
    }
}

/// Judge a step on Sun and Nocedal's noise-tolerant ratio (2023, Algorithm 1)
///
/// ```text
/// rho = (actual + 8·ε_f) / (predicted + 8·ε_f)
/// ```
///
/// and move the radius with it. `actual` is a difference of two evaluations, so
/// rounding puts it off by at most `2·ε_f`. A model that is exact up to rounding
/// therefore reads `|rho − 1| < 1/4` at every scale: it is accepted and never
/// shrinks the region (gam#2637, gam#2977, gam#3240). The region grows only after
/// a very successful step that reached its boundary.
///
/// What the step missed says how far. The error of a quadratic model is cubic in the
/// step, and the decrease along a step that the radius cuts is linear, so their ratio
/// grows with the square of the length. The region grows until that ratio would reach
/// the largest a very successful step may have, and at least twofold. Growing twofold
/// only, a radius that one bad step had cut from `3e5` to `0.3` held the next twenty
/// steps, and the solve was refused as stalled (gam#4592). Two refused steps undo the
/// largest growth, so one accidental agreement costs no more than that.
///
/// `step_norm` and `radius` must be in the same norm. A per-block norm of a
/// jointly scaled step reads `1/√K` of the boundary, and the region could then
/// only ever shrink (gam#2612).
pub(crate) fn update_joint_trust_region_radius(
    radius: f64,
    step_norm: f64,
    actual_reduction: f64,
    predicted_reduction: f64,
    objective_band: f64,
) -> opt::TrustRegionStep {
    let mut policy = opt::TrustRegionPolicy::noise_tolerant(
        JOINT_TRUST_RADIUS_FLOOR,
        JOINT_TRUST_RADIUS_CEILING,
        objective_band,
    );
    let missed = (actual_reduction - predicted_reduction).abs() + 2.0 * objective_band;
    let proven = ((1.0 - policy.eta_expand) * predicted_reduction / missed).sqrt();
    policy.expand_factor = proven
        .max(policy.expand_factor)
        .min(policy.shrink_factor.powi(-2));
    policy.update(
        radius,
        step_norm,
        step_norm >= 0.99 * radius,
        actual_reduction,
        predicted_reduction,
    )
}

/// The smallest change in the inner objective that is a fact about `β` rather
/// than about the arithmetic: what [`ObjectiveResolutionWitness::measured`] has
/// seen, and at least the rounding of an evaluation that does not cancel.
///
/// `ε·|F|` alone is not the resolution. At `λ = 4530` and `|β| = 75` the penalty
/// is a cancellation at `2.5e7` whose result is of order ten, and one evaluation
/// carries `1.5e-10` where `ε·|F|` claims `3.6e-15` (gam#2612). A controller that
/// misses this shrinks on the noise until the radius is at its floor.
pub(crate) fn joint_objective_roundoff_slack(
    old_objective: f64,
    trial_objective: f64,
    measured_resolution: f64,
) -> f64 {
    let arithmetic = 64.0 * f64::EPSILON * (1.0 + old_objective.abs() + trial_objective.abs());
    if measured_resolution.is_finite() && measured_resolution > arithmetic {
        measured_resolution
    } else {
        arithmetic
    }
}

/// What one evaluation of the inner objective accumulates, as opposed to the
/// value it returns, and the largest rounding that can produce (gam#2748).
///
/// Rounding in a sum of `m` terms is at most `γ_m·Σ|terms|`. A backtracking ladder
/// far outside the quadratic model's validity shows a discrepancy that does not
/// decay either, and [`ObjectiveResolutionWitness`] would read that model error as
/// rounding: one such ladder claimed `9.7e8` for an objective of `2.0e3`, and then
/// accepted a step that raised it by `8e8`. No claim above this bound can be true.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct ObjectiveAccumulation {
    /// The likelihood's rows and the penalty's own summands.
    pub(crate) summed_terms: usize,
    /// An upper bound on `Σ|terms|`: the objective values and the penalty's accumulation.
    pub(crate) magnitude: f64,
    /// The certified rounding of the Jeffreys log-determinant at both endpoints
    /// (gam#2718). A direction at the `1e-10·λ_max` floor rounds by `ε·1e10`, orders
    /// above what the summed terms carry.
    pub(crate) logdet_roundoff: f64,
}

impl ObjectiveAccumulation {
    /// `γ_m·Σ|terms| + logdet_roundoff`. A sum whose summands are all zero is exact, so
    /// there is no additive constant (gam#2959). Inputs that are not finite give no
    /// ceiling.
    pub(crate) fn roundoff_ceiling(&self) -> f64 {
        if !self.magnitude.is_finite() || !self.logdet_roundoff.is_finite() {
            return f64::INFINITY;
        }
        let growth = gam_linalg::roundoff::accumulation_growth(self.summed_terms.max(1));
        if !(growth.is_finite() && growth >= 0.0) {
            return f64::INFINITY;
        }
        growth * self.magnitude.abs() + self.logdet_roundoff.max(0.0)
    }

    /// What a comparison of `F = −ℓ + ½βᵀS_λβ − Φ` at two coefficient vectors
    /// accumulates. The penalty is charged as its root form sums it
    /// ([`crate::blockwise_solve::BlockPenaltyRoots::value`], #2954).
    pub(crate) fn between_endpoints(
        likelihood_rows: usize,
        penalty_entries: usize,
        objectives: [f64; 2],
        penalty_accumulations: [f64; 2],
        logdet_roundoffs: [f64; 2],
    ) -> Self {
        Self {
            summed_terms: likelihood_rows + penalty_entries,
            magnitude: objectives[0].abs()
                + objectives[1].abs()
                + penalty_accumulations[0]
                + penalty_accumulations[1],
            logdet_roundoff: logdet_roundoffs[0] + logdet_roundoffs[1],
        }
    }
}

/// The inner objective's evaluation resolution, measured on the trust region's own
/// backtracking ladder (gam#2612).
///
/// The model's error `actual − predicted` falls at least as `‖δ‖²`, and as `‖δ‖³`
/// for an exact Hessian. A discrepancy that survives a shrink of two decades is
/// therefore no model error but what one evaluation carries in rounding, and no
/// smaller change of `F` can be judged. A solve that never backtracks that far
/// measures nothing.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct ObjectiveResolutionWitness {
    /// The largest `‖δ‖` of this ladder and `|actual − predicted|` there.
    coarsest_step_norm: f64,
    coarsest_discrepancy: f64,
    /// The smallest `‖δ‖` of this ladder and its discrepancy.
    finest_step_norm: f64,
    finest_discrepancy: f64,
    /// The largest resolution any ladder of this solve has shown.
    measured: f64,
    /// The largest claim above its ceiling, with that ceiling (gam#2748).
    refused: Option<(f64, f64)>,
}

/// The decades of step norm a ladder must span before its discrepancy says anything,
/// and the rate the model's error falls at.
const OBJECTIVE_RESOLUTION_LADDER_DECADES: f64 = 2.0;
const OBJECTIVE_RESOLUTION_REMAINDER_EXPONENT: i32 = 2;

impl ObjectiveResolutionWitness {
    /// Record one trust-region attempt over a step of metric norm `step_norm`.
    /// `accumulation` bounds the rounding it can carry.
    pub(crate) fn observe(
        &mut self,
        step_norm: f64,
        actual: f64,
        predicted: f64,
        accumulation: ObjectiveAccumulation,
    ) {
        if !(step_norm.is_finite() && step_norm > 0.0)
            || !actual.is_finite()
            || !predicted.is_finite()
        {
            return;
        }
        let discrepancy = (actual - predicted).abs();
        if self.coarsest_step_norm == 0.0 || step_norm > self.coarsest_step_norm {
            self.coarsest_step_norm = step_norm;
            self.coarsest_discrepancy = discrepancy;
        }
        if self.finest_step_norm == 0.0 || step_norm < self.finest_step_norm {
            self.finest_step_norm = step_norm;
            self.finest_discrepancy = discrepancy;
        }
        if let Some(resolution) = self.ladder_verdict() {
            let ceiling = accumulation.roundoff_ceiling();
            if resolution <= ceiling {
                self.measured = self.measured.max(resolution);
            } else {
                let worst = self.refused.map_or(0.0, |(claim, _)| claim);
                if resolution > worst {
                    self.refused = Some((resolution, ceiling));
                }
            }
        }
    }

    /// Start a new ladder. Discrepancies at different `β` are not comparable; what the
    /// solve has measured stays.
    pub(crate) fn start_ladder(&mut self) {
        self.coarsest_step_norm = 0.0;
        self.coarsest_discrepancy = 0.0;
        self.finest_step_norm = 0.0;
        self.finest_discrepancy = 0.0;
    }

    /// The resolution this solve has measured, `0.0` before any ladder spanned enough.
    pub(crate) fn measured(&self) -> f64 {
        self.measured
    }

    /// The largest `(claim, ceiling)` the arithmetic cannot have produced.
    pub(crate) fn refused(&self) -> Option<(f64, f64)> {
        self.refused
    }

    /// The discrepancy at the finest step where it fell more slowly than the model's error.
    fn ladder_verdict(&self) -> Option<f64> {
        if !(self.coarsest_step_norm > 0.0 && self.finest_step_norm > 0.0) {
            return None;
        }
        let ratio = self.finest_step_norm / self.coarsest_step_norm;
        if !(ratio > 0.0 && ratio < 1.0) {
            return None;
        }
        if -ratio.log10() < OBJECTIVE_RESOLUTION_LADDER_DECADES {
            return None;
        }
        let remainder_bound =
            self.coarsest_discrepancy * ratio.powi(OBJECTIVE_RESOLUTION_REMAINDER_EXPONENT);
        (self.finest_discrepancy > remainder_bound).then_some(self.finest_discrepancy)
    }
}

pub(crate) fn joint_trust_region_metric_step_norm(
    delta: &Array1<f64>,
    metric_diag: &Array1<f64>,
) -> f64 {
    assert_eq!(delta.len(), metric_diag.len());
    delta.iter().zip(metric_diag).map(|(step, weight)| step * step * weight).sum::<f64>().sqrt()
}

/// The floor and ceiling of every joint trust radius.
pub(crate) const JOINT_TRUST_RADIUS_FLOOR: f64 = 1.0e-12;
pub(crate) const JOINT_TRUST_RADIUS_CEILING: f64 = 1.0e6;

/// Powell's dogleg in the trust metric: the Newton step when it fits the ball,
/// otherwise the point where the path through the Cauchy point leaves it. As the
/// radius falls the step turns to preconditioned steepest descent.
pub(crate) fn joint_dogleg_step(
    newton: &Array1<f64>,
    cauchy: &Array1<f64>,
    metric_diag: &Array1<f64>,
    radius: f64,
) -> Array1<f64> {
    if joint_trust_region_metric_step_norm(newton, metric_diag) <= radius {
        return newton.clone();
    }
    let cauchy_norm = joint_trust_region_metric_step_norm(cauchy, metric_diag);
    if cauchy_norm >= radius {
        return cauchy * (radius / cauchy_norm);
    }
    let leg = newton - cauchy;
    let weighted_leg = &leg * metric_diag;
    let a = leg.dot(&weighted_leg);
    let half_b = cauchy.dot(&weighted_leg);
    let c = cauchy_norm * cauchy_norm - radius * radius;
    let fraction = ((half_b * half_b - a * c).max(0.0).sqrt() - half_b) / a;
    cauchy + &(leg * fraction.clamp(0.0, 1.0))
}

/// The Cauchy point of the joint quadratic model along `p_sd = M⁻¹·rhs`, with `h_psd = H·p_sd`
/// for the model's own Hessian. Along a direction without positive curvature the model has no
/// minimum, and the step is `p_sd` itself, which the dogleg cuts at the radius.
pub(crate) fn joint_cauchy_step(
    rhs: &Array1<f64>,
    p_sd: &Array1<f64>,
    h_psd: &Array1<f64>,
) -> Array1<f64> {
    let directional = rhs.dot(p_sd);
    if !directional.is_finite() || directional <= 0.0 {
        return Array1::zeros(p_sd.len());
    }
    let curvature = p_sd.dot(h_psd);
    let mut delta = p_sd.clone();
    if curvature.is_finite() && curvature > 0.0 {
        let tau = directional / curvature;
        if tau.is_finite() && tau > 0.0 {
            delta.mapv_inplace(|v| tau * v);
        }
    }
    delta
}

/// The radius after a refused step: a quarter of the last one, and never long
/// enough to admit the same step again.
pub(crate) fn shrunk_trust_radius(radius: f64, refused_step_norm: f64) -> f64 {
    let bound = if refused_step_norm.is_finite() && refused_step_norm > 0.0 {
        0.5 * refused_step_norm
    } else {
        f64::INFINITY
    };
    (0.25 * radius)
        .min(bound)
        .clamp(JOINT_TRUST_RADIUS_FLOOR, JOINT_TRUST_RADIUS_CEILING)
}

/// The largest fraction `α ∈ [0, 1]` of `trial_delta` every family barrier
/// admits, and the block that sets it (`None` for a joint barrier).
///
/// The caller scales the whole step by it. A fraction applied to one block alone would
/// leave a step that is no Newton direction and need not descend. `α = 0` is an answer and
/// not an error: a row is tight at the iterate and the direction points out of it, which no
/// shorter step changes (gam#2719). `Err` is a malformed fraction, or the family's own report
/// that the iterate is infeasible.
pub(crate) fn compute_joint_feasibility_alpha<F: CustomFamily + ?Sized>(
    family: &F,
    states: &[ParameterBlockState],
    ranges: &[(usize, usize)],
    trial_delta: &Array1<f64>,
) -> Result<(f64, Option<usize>), CustomFamilyError> {
    let mut joint_alpha = 1.0_f64;
    let mut limiting_block: Option<usize> = None;
    for (block_idx, (start, end)) in ranges.iter().copied().enumerate() {
        let block_delta = trial_delta.slice(s![start..end]).to_owned();
        if let Some(alpha_max) = family.max_feasible_step_size(states, block_idx, &block_delta)? {
            if !alpha_max.is_finite() || !(0.0..=1.0).contains(&alpha_max) {
                return Err(CustomFamilyError::trial_point(format!(
                    "joint Newton block {block_idx} reported a feasible step fraction of \
                     {alpha_max:.6e}, which is not a fraction in [0, 1]"
                )));
            }
            if alpha_max < joint_alpha {
                joint_alpha = alpha_max;
                limiting_block = Some(block_idx);
            }
        }
    }
    // A domain whose argument reads several blocks cannot be stated per block (gam#2765).
    if let Some(alpha_max) = family.max_feasible_joint_step_size(states, trial_delta)? {
        if !alpha_max.is_finite() || !(0.0..=1.0).contains(&alpha_max) {
            return Err(CustomFamilyError::trial_point(format!(
                "joint Newton reported a JOINT feasible step fraction of {alpha_max:.6e}, \
                 which is not a fraction in [0, 1]"
            )));
        }
        if alpha_max < joint_alpha {
            joint_alpha = alpha_max;
            limiting_block = None;
        }
    }
    Ok((joint_alpha, limiting_block))
}

pub(crate) const PCG_ETA_MAX: f64 = 1.0e-1;

pub(crate) const PCG_GAMMA: f64 = 0.9;

pub(crate) const PCG_ALPHA: f64 = 1.618_033_988_749_895;

/// The smallest relative residual worth asking of the CG solve `(H + S)δ = rhs` (gam#3285).
///
/// `rounding_band` is the `∞`-norm band `rhs` itself is known to, so a residual below it
/// buys no accuracy in the step. `‖r‖₂ ≤ band` implies `‖r‖∞ ≤ band`, the norm the
/// certificate measures. The floor is capped at `PCG_ETA_MAX`, so that an iterate within its
/// band still gets a contracting step, and it is never below `γ_rows`, what the recurrence can
/// resolve.
pub(crate) fn joint_pcg_forcing_floor(rounding_band: f64, rhs_norm_2: f64, rows: usize) -> f64 {
    let arithmetic = gam_linalg::roundoff::accumulation_growth(rows.max(1));
    let band_ratio = rounding_band / rhs_norm_2;
    let resolution = if band_ratio.is_nan() {
        0.0
    } else {
        band_ratio.min(PCG_ETA_MAX)
    };
    resolution.max(arithmetic)
}

/// The Eisenstat–Walker forcing `γ·(‖r_cur‖/‖r_prev‖)^α`, between `resolution_floor`
/// ([`joint_pcg_forcing_floor`]) and `PCG_ETA_MAX`. The first cycle has no ratio and solves
/// loosely; a pair without a finite ratio says nothing and is solved to the floor.
pub(crate) fn joint_pcg_eisenstat_walker_forcing(
    prev_kkt_norm: Option<f64>,
    current_kkt_norm: f64,
    resolution_floor: f64,
) -> f64 {
    let eisenstat_walker = if !current_kkt_norm.is_finite() || current_kkt_norm < 0.0 {
        resolution_floor
    } else {
        match prev_kkt_norm {
            None => PCG_ETA_MAX,
            Some(prev_kkt_norm) => {
                let ratio = current_kkt_norm / prev_kkt_norm;
                if !prev_kkt_norm.is_finite() || prev_kkt_norm <= 0.0 || !ratio.is_finite() {
                    resolution_floor
                } else {
                    (PCG_GAMMA * ratio.powf(PCG_ALPHA)).min(PCG_ETA_MAX)
                }
            }
        }
    };
    eisenstat_walker.max(resolution_floor)
}

#[cfg(test)]
mod joint_pcg_forcing_tests {
    use super::{
        PCG_ALPHA, PCG_ETA_MAX, PCG_GAMMA, joint_pcg_eisenstat_walker_forcing,
        joint_pcg_forcing_floor,
    };

    #[test]
    fn forcing_floor_is_the_rhs_resolution_capped_below_one_3285() {
        let rows = 50;
        let arithmetic = gam_linalg::roundoff::accumulation_growth(rows);
        // Between the arithmetic's resolution and the cap, the band binds.
        let floor = joint_pcg_forcing_floor(1.0e-9, 1.0e-3, rows);
        assert!((floor - 1.0e-6).abs() <= 1.0e-18, "floor {floor:e}");
        // An iterate already stationary within its band keeps a contracting
        // forcing `η < 1`, and a zero right-hand side does too.
        assert_eq!(joint_pcg_forcing_floor(1.0, 1.0e-3, rows), PCG_ETA_MAX);
        assert_eq!(joint_pcg_forcing_floor(1.0, 0.0, rows), PCG_ETA_MAX);
        // Below the arithmetic's resolution only `γ_rows` remains.
        assert_eq!(joint_pcg_forcing_floor(0.0, 1.0, rows), arithmetic);
        assert_eq!(joint_pcg_forcing_floor(f64::NAN, 1.0, rows), arithmetic);
    }

    #[test]
    fn eisenstat_walker_forcing_never_asks_below_the_resolution_floor_3285() {
        let floor = 1.0e-6;
        // Near the mode Eisenstat–Walker asks for about `1e-11`, digits the
        // right-hand side does not have; the floor holds the forcing there.
        assert_eq!(joint_pcg_eisenstat_walker_forcing(Some(1.0), 1.0e-7, floor), floor);
        // Far from the mode the forcing is looser than the floor and unchanged.
        let ratio = 0.1_f64;
        assert_eq!(
            joint_pcg_eisenstat_walker_forcing(Some(1.0), ratio, floor),
            PCG_GAMMA * ratio.powf(PCG_ALPHA)
        );
        assert_eq!(joint_pcg_eisenstat_walker_forcing(Some(1.0), 10.0, floor), PCG_ETA_MAX);
        assert_eq!(joint_pcg_eisenstat_walker_forcing(None, 1.0, floor), PCG_ETA_MAX);
        // A residual pair with no finite ratio solves to the resolution floor.
        assert_eq!(joint_pcg_eisenstat_walker_forcing(Some(0.0), 1.0, floor), floor);
        assert_eq!(joint_pcg_eisenstat_walker_forcing(Some(f64::INFINITY), 1.0, floor), floor);
        assert_eq!(joint_pcg_eisenstat_walker_forcing(Some(1.0), f64::NAN, floor), floor);
        assert_eq!(joint_pcg_eisenstat_walker_forcing(None, f64::NAN, floor), floor);
    }
}

/// The penalized Hessian spectrum a dense joint-Newton step measured, kept to
/// price the CG route of the steps after it (gam#3285).
///
/// `lower` and `upper` are the extreme eigenvalues of `B = D^{-½}(H + S)D^{-½}`
/// for the trust metric `D` the dense step whitened by.
#[derive(Clone, Debug)]
pub(crate) struct JointPcgConditionRecord {
    lower: f64,
    upper: f64,
    metric: Array1<f64>,
}

impl JointPcgConditionRecord {
    /// The record of a positive-definite `H + S`. A spectrum whose smallest
    /// eigenvalue is at or below its machine-rank floor `λ_max·√p·ε` (or is not
    /// finite) is numerically singular and gives CG no condition number, so it
    /// records nothing and the next step stays dense.
    pub(crate) fn from_spectrum(
        spectrum: &WhitenedHessianSpectrum,
    ) -> Option<Self> {
        let (lower, upper) = spectrum
            .gamma
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &g| {
                (lo.min(g), hi.max(g))
            });
        if !(lower.is_finite() && upper.is_finite() && lower > spectrum.numerical_floor.max(0.0)) {
            return None;
        }
        let metric = spectrum.d_inv_sqrt.mapv(|s| 1.0 / (s * s));
        metric
            .iter()
            .all(|d| d.is_finite() && *d > 0.0)
            .then_some(Self {
                lower,
                upper,
                metric,
            })
    }

    /// A bound on the condition number of the CG operator
    /// `M^{-½}(H + S)M^{-½}` for the Jacobi preconditioner `M`, at the Hessian this
    /// record measured.
    ///
    /// With `E² = D/M` the operator is `E B E`, whose eigenvalues lie in
    /// `[lower·min E², upper·max E²]` (Ostrowski). The bound is exact for the recorded
    /// `H`; it does not account for the change of `H` between that step's `β` and this
    /// one.
    pub(crate) fn preconditioned_condition(&self, preconditioner: &Array1<f64>) -> Option<f64> {
        if preconditioner.len() != self.metric.len() {
            return None;
        }
        let mut e2_min = f64::INFINITY;
        let mut e2_max = 0.0_f64;
        for (&d, &m) in self.metric.iter().zip(preconditioner.iter()) {
            if !(m.is_finite() && m > 0.0) {
                return None;
            }
            let e2 = d / m;
            e2_min = e2_min.min(e2);
            e2_max = e2_max.max(e2);
        }
        let low = self.lower * e2_min;
        let condition = self.upper * e2_max / low;
        (condition.is_finite() && low > 0.0).then_some(condition.max(1.0))
    }

    /// The iterations of the CG route when it is cheaper than the dense one.
    ///
    /// CG needs [`gam_linalg::pcg::pcg_iteration_bound`] iterations at the
    /// forcing tolerance `rel_tol` and spends [`gam_linalg::pcg::pcg_products`]
    /// of them. The route is CG only when that is fewer than `dense_products`,
    /// the dense route's cost in products; otherwise it is `None` and the step
    /// goes dense.
    pub(crate) fn cg_iterations(
        &self,
        preconditioner: &Array1<f64>,
        rel_tol: f64,
        dense_products: usize,
    ) -> Option<usize> {
        let condition = self.preconditioned_condition(preconditioner)?;
        let (m_min, m_max) = preconditioner
            .iter()
            .fold((f64::INFINITY, 0.0_f64), |(lo, hi), &m| {
                (lo.min(m), hi.max(m))
            });
        let iterations = gam_linalg::pcg::pcg_iteration_bound(
            condition,
            m_max / m_min,
            rel_tol,
            preconditioner.len(),
        )?;
        (gam_linalg::pcg::pcg_products(iterations) < dense_products).then_some(iterations)
    }
}

/// `out = (H + S)·vector`, with `penalty` as scratch space.
pub(crate) fn apply_joint_penalized_hessian_into(
    source: &JointHessianSource,
    ranges: &[(usize, usize)],
    s_lambdas: &[Array2<f64>],
    vector: &Array1<f64>,
    out: &mut Array1<f64>,
    penalty_scratch: &mut Array1<f64>,
    joint_full_width: Option<&gam_problem::JointPenaltyBundle>,
) -> Result<(), CustomFamilyError> {
    match source {
        JointHessianSource::Dense(h_joint) => {
            gam_linalg::faer_ndarray::fast_av_view_into(h_joint, vector, out.view_mut());
        }
        JointHessianSource::Operator(operator) => operator.apply_into(vector, out)?,
    }
    penalty_scratch.fill(0.0);
    apply_joint_block_penalty_into(
        ranges,
        s_lambdas,
        vector,
        penalty_scratch,
        joint_full_width,
    );
    *out += &*penalty_scratch;
    Ok(())
}

pub(crate) fn joint_quadratic_predicted_reduction(
    rhs: &Array1<f64>,
    hpen_delta: &Array1<f64>,
    delta: &Array1<f64>,
) -> f64 {
    rhs.dot(delta) - 0.5 * delta.dot(hpen_delta)
}

pub(crate) fn joint_line_search_log_likelihood<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    line_search_options: &BlockwiseFitOptions,
    states: &[ParameterBlockState],
) -> Result<(f64, Option<Arc<dyn ExactNewtonJointHessianWorkspace>>), CustomFamilyError> {
    family
        .log_likelihood_only_with_options(states, line_search_options)
        .map(|log_likelihood| (log_likelihood, None))
        .map_err(CustomFamilyError::trial_point)
}

/// The trial's likelihood read off a new workspace, which an accepted step then reads its
/// gradient from, so it streams the rows once instead of twice (gam#979). `None` where the
/// family's workspaces give no likelihood.
///
/// It has no early exit, so it suits only the first trial of a cycle, which is usually accepted.
pub(crate) fn joint_line_search_log_likelihood_with_workspace<
    F: CustomFamily + Clone + Send + Sync + 'static,
>(
    family: &F,
    options: &BlockwiseFitOptions,
    specs: &[ParameterBlockSpec],
    states: &[ParameterBlockState],
) -> Result<Option<(f64, Arc<dyn ExactNewtonJointHessianWorkspace>)>, CustomFamilyError> {
    if !family.inner_joint_workspace_log_likelihood_available(specs) {
        return Ok(None);
    }
    let workspace = family
        .exact_newton_joint_hessian_workspace_with_options(states, specs, options)?
        .ok_or_else(|| {
            "family advertises inner joint workspace log-likelihoods, but returned no workspace"
                .to_string()
        })?;
    let log_likelihood = workspace
        .joint_log_likelihood_evaluation()?
        .ok_or_else(|| {
            "family advertises inner joint workspace log-likelihoods, but its workspace returned no log-likelihood"
                .to_string()
        })?;
    Ok(Some((log_likelihood, workspace)))
}

pub(crate) fn coefficient_line_search_options(
    options: &BlockwiseFitOptions,
    early_exit_threshold: f64,
) -> BlockwiseFitOptions {
    let mut line_search_options = options.clone();
    // The trial keeps the model's rows, or the trust-region ratio compares two objectives.
    line_search_options.auto_outer_subsample = false;
    line_search_options.early_exit_threshold = Some(early_exit_threshold);
    line_search_options
}

pub(crate) type JointGradientLoad = (
    f64,
    Array1<f64>,
    Option<FamilyEvaluation>,
    Option<Arc<dyn ExactNewtonJointHessianWorkspace>>,
);

pub(crate) fn load_joint_gradient_evaluation<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    states: &[ParameterBlockState],
    prefer_workspace: bool,
    preferred_workspace: Option<Arc<dyn ExactNewtonJointHessianWorkspace>>,
) -> Result<JointGradientLoad, CustomFamilyError> {
    let workspace = match preferred_workspace {
        Some(workspace) => Some(workspace),
        None if prefer_workspace => Some(
            family
                .exact_newton_joint_hessian_workspace_with_options(states, specs, options)?
                .ok_or_else(|| {
                    "joint Newton requested an exact Hessian workspace, but the family returned none"
                        .to_string()
                })?,
        ),
        None => None,
    };
    let total_p = specs.iter().map(|spec| spec.design.ncols()).sum::<usize>();
    let sized = |gradient: Array1<f64>| {
        if gradient.len() == total_p {
            Ok(gradient)
        } else {
            Err(CustomFamilyError::DimensionMismatch {
                reason: format!(
                    "the joint gradient has length {} for {total_p} coefficients",
                    gradient.len()
                ),
            })
        }
    };
    if family.inner_joint_workspace_gradient_available(specs) {
        let workspace_ref = workspace.as_ref().ok_or_else(|| {
            "family advertises inner joint workspace gradients, but no workspace was retained"
                .to_string()
        })?;
        let joint_eval = workspace_ref.joint_gradient_evaluation()?.ok_or_else(|| {
            "family advertises inner joint workspace gradients, but its workspace returned none"
                .to_string()
        })?;
        return Ok((
            joint_eval.log_likelihood,
            sized(joint_eval.gradient)?,
            None,
            workspace,
        ));
    }
    if let Some(joint_eval) = family.exact_newton_joint_gradient_evaluation(states, specs)? {
        return Ok((
            joint_eval.log_likelihood,
            sized(joint_eval.gradient)?,
            None,
            workspace,
        ));
    }
    let eval = family.evaluate(states)?;
    let gradient = exact_newton_joint_gradient_from_eval(&eval.blockworking_sets, specs, states)?;
    Ok((eval.log_likelihood, gradient, Some(eval), workspace))
}

#[cfg(test)]
mod penalized_hessian_rank_tests {
    use super::*;

    /// gam#979: a small positive penalty mode is identified coefficient
    /// curvature, not a gauge. At the survival marginal-slope width (`p=26`),
    /// condition `2e14` remains safely inside the exact Newton eigensolver's
    /// machine-rank limit `1 / (sqrt(p) eps) ~= 8.8e14`.
    ///
    /// The Newton step must therefore retain the mode. Historically separate
    /// convergence projectors used `1e-10 * lambda_max`: Newton moved this
    /// coefficient, but an exit could erase its residual as gauge. Those
    /// projectors no longer exist; strict KKT convergence owns acceptance.
    #[test]
    fn p26_penalty_identified_condition_2e14_mode_remains_in_newton_step_979() {
        const P: usize = 26;
        const WEAK_CURVATURE: f64 = 5.0e-15;
        const WEAK_INDEX: usize = P - 1;

        // Likelihood information identifies the first 25 coordinates. The
        // final coordinate is identified only by a strictly positive penalty,
        // so ker(H_lik) intersect ker(S) is empty and H_pen is full rank.
        let mut h_likelihood = Array2::<f64>::eye(P);
        h_likelihood[[WEAK_INDEX, WEAK_INDEX]] = 0.0;
        let mut penalty = Array2::<f64>::zeros((P, P));
        penalty[[WEAK_INDEX, WEAK_INDEX]] = WEAK_CURVATURE;
        let ranges = vec![(0, P)];
        let s_lambdas = vec![penalty.clone()];
        let mut h_penalized = h_likelihood.clone();
        add_joint_penalty_to_matrix(&mut h_penalized, &ranges, &s_lambdas, None);

        let condition = 1.0 / WEAK_CURVATURE;
        assert!(
            (condition / 2.0e14 - 1.0).abs() <= 8.0 * f64::EPSILON,
            "fixture condition must be 2e14, got {condition:.16e}"
        );

        let mut rhs = Array1::<f64>::zeros(P);
        rhs[WEAK_INDEX] = 0.25;
        let metric = Array1::<f64>::ones(P);
        let exact = Array1::zeros(P);
        let spectrum = WhitenedHessianSpectrum::decompose(&h_penalized, &rhs, &exact, &metric)
            .expect("diagonal penalized Hessian must decompose");
        assert!(
            WEAK_CURVATURE > spectrum.numerical_floor,
            "positive penalty mode must be machine-resolvable: weak={WEAK_CURVATURE:.16e}, floor={:.16e}",
            spectrum.numerical_floor,
        );
        assert!(
            WEAK_CURVATURE <= spectrum.null_cutoff,
            "fixture must remain inside the old conditioning band: weak={WEAK_CURVATURE:.16e}, cutoff={:.16e}",
            spectrum.null_cutoff,
        );

        let step = spectrum.trust_region_step(0.5);
        assert!(
            spectrum.gamma.iter().all(|gamma| gamma.abs() > spectrum.numerical_floor),
            "a machine-resolvable penalty mode is not Newton null space"
        );
        assert!(
            step.delta[WEAK_INDEX] > 0.49,
            "trust-region Newton must move the weak identified coefficient; delta={:?}",
            step.delta,
        );
        assert!(
            step.delta
                .slice(ndarray::s![..WEAK_INDEX])
                .iter()
                .all(|value| value.abs() <= 1.0e-12),
            "the diagonal witness has no step on the zero-RHS strong modes; delta={:?}",
            step.delta,
        );
    }
}

#[cfg(test)]
mod objective_accumulation_tests {
    // gam#2959. The objective ceiling is denominated in its summands: the roundoff
    // owner's `γ_m` over `Σ|terms|`, with no additive constant. Doubling the charged
    // magnitude doubles the ceiling, and a sum of zero-magnitude summands, which is
    // exact, has a zero ceiling. The former `m·ε·(1 + Σ|terms|)` fails both.
    #[test]
    fn objective_ceiling_is_denominated_in_its_summands_2959() {
        let charged = super::ObjectiveAccumulation {
            summed_terms: 240,
            magnitude: 1.0e-6,
            logdet_roundoff: 0.0,
        };
        let doubled = super::ObjectiveAccumulation {
            magnitude: 2.0e-6,
            ..charged
        };
        let empty = super::ObjectiveAccumulation {
            magnitude: 0.0,
            ..charged
        };
        assert_eq!(
            charged.roundoff_ceiling(),
            gam_linalg::roundoff::accumulation_growth(240) * 1.0e-6,
            "the ceiling is γ_m over the charged magnitude"
        );
        assert_eq!(
            doubled.roundoff_ceiling(),
            2.0 * charged.roundoff_ceiling(),
            "an additive constant would stop the ceiling scaling with what was summed"
        );
        assert_eq!(
            empty.roundoff_ceiling(),
            0.0,
            "a sum of zero-magnitude summands is exact and carries no rounding"
        );
    }
}

#[cfg(test)]
mod joint_pcg_route_tests {
    use super::{JointPcgConditionRecord, WhitenedHessianSpectrum};
    use ndarray::{Array1, Array2};

    /// `A = Q diag(λ) Qᵀ` with a Householder `Q`, scaled to `D^{½} A D^{½}` so the
    /// metric-whitened spectrum is exactly `λ`.
    fn planted_hessian(eigenvalues: &[f64], metric: &Array1<f64>) -> Array2<f64> {
        let p = eigenvalues.len();
        let u = Array1::from_iter((0..p).map(|i| ((i as f64) * 0.7 + 0.3).sin()));
        let u = &u / u.dot(&u).sqrt();
        let mut q = Array2::<f64>::eye(p);
        for i in 0..p {
            for j in 0..p {
                q[[i, j]] -= 2.0 * u[i] * u[j];
            }
        }
        let mut a = Array2::<f64>::zeros((p, p));
        for i in 0..p {
            for j in 0..p {
                let whitened: f64 = (0..p).map(|k| q[[i, k]] * eigenvalues[k] * q[[j, k]]).sum();
                a[[i, j]] = metric[i].sqrt() * whitened * metric[j].sqrt();
            }
        }
        a
    }

    fn record(hessian: &Array2<f64>, metric: &Array1<f64>) -> Option<JointPcgConditionRecord> {
        let rhs = Array1::from_elem(metric.len(), 1.0);
        let exact = Array1::zeros(metric.len());
        let spectrum = WhitenedHessianSpectrum::decompose(hessian, &rhs, &exact, metric)
            .expect("a finite symmetric matrix decomposes");
        JointPcgConditionRecord::from_spectrum(&spectrum)
    }

    /// The exact condition number of `M^{-½}AM^{-½}`.
    fn preconditioned_condition(a: &Array2<f64>, preconditioner: &Array1<f64>) -> f64 {
        let p = preconditioner.len();
        let mut operator = a.clone();
        for i in 0..p {
            for j in 0..p {
                operator[[i, j]] /= (preconditioner[i] * preconditioner[j]).sqrt();
            }
        }
        let rhs = Array1::from_elem(p, 1.0);
        let spectrum = WhitenedHessianSpectrum::decompose(
            &operator,
            &rhs,
            &Array1::zeros(p),
            &Array1::from_elem(p, 1.0),
        )
        .expect("a finite symmetric matrix decomposes");
        let lower = spectrum.gamma.iter().copied().fold(f64::INFINITY, f64::min);
        let upper = spectrum
            .gamma
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        upper / lower
    }

    fn geometric(lower: f64, upper: f64, p: usize) -> Vec<f64> {
        (0..p)
            .map(|i| lower * (upper / lower).powf(i as f64 / (p - 1) as f64))
            .collect()
    }

    #[test]
    fn the_bound_is_exact_when_the_preconditioner_is_the_metric() {
        let metric = Array1::from(geometric(0.2, 30.0, 10));
        let a = planted_hessian(&geometric(1.0, 250.0, 10), &metric);
        let bound = record(&a, &metric)
            .expect("a positive-definite Hessian records its spectrum")
            .preconditioned_condition(&metric)
            .expect("a positive preconditioner has a condition bound");
        assert!(
            (bound / 250.0 - 1.0).abs() < 1e-9,
            "bound {bound} vs planted 250"
        );
    }

    #[test]
    fn the_bound_contains_the_preconditioned_spectrum() {
        let p = 10;
        let metric = Array1::from(geometric(0.2, 30.0, p));
        let a = planted_hessian(&geometric(0.5, 400.0, p), &metric);
        let recorded = record(&a, &metric).expect("a positive-definite Hessian records");
        for preconditioner in [
            Array1::from(geometric(1.0, 5.0, p)),
            Array1::from(geometric(40.0, 0.1, p)),
            metric.mapv(|d| d * 3.0),
        ] {
            let exact = preconditioned_condition(&a, &preconditioner);
            let bound = recorded
                .preconditioned_condition(&preconditioner)
                .expect("a positive preconditioner has a condition bound");
            assert!(
                exact <= bound * (1.0 + 1e-10),
                "exact condition {exact} exceeds the bound {bound}"
            );
        }
    }

    #[test]
    fn a_non_positive_spectrum_records_nothing() {
        let metric = Array1::from_elem(6, 1.0);
        let indefinite = planted_hessian(&[-1.0, 0.5, 1.0, 2.0, 3.0, 4.0], &metric);
        assert!(record(&indefinite, &metric).is_none());
        let singular = planted_hessian(&[0.0, 0.5, 1.0, 2.0, 3.0, 4.0], &metric);
        assert!(record(&singular, &metric).is_none());
    }

    #[test]
    fn the_route_is_cg_only_when_its_bound_costs_less_than_the_dense_route() {
        let p = 40;
        let metric = Array1::from_elem(p, 1.0);
        let tame = record(&planted_hessian(&geometric(1.0, 10.0, p), &metric), &metric)
            .expect("a positive-definite Hessian records");
        let iterations = gam_linalg::pcg::pcg_iteration_bound(10.0, 1.0, 1e-6, p)
            .expect("a condition number has a bound");
        let products = gam_linalg::pcg::pcg_products(iterations);
        assert_eq!(tame.cg_iterations(&metric, 1e-6, products + 1), Some(iterations));
        let condition = tame.preconditioned_condition(&metric).expect("a condition bound");
        assert!((condition / 10.0 - 1.0).abs() < 1e-9);
        assert!(
            tame.cg_iterations(&metric, 1e-6, products).is_none(),
            "a bound that costs as much as the dense route goes dense"
        );
        let stiff = record(&planted_hessian(&geometric(1.0, 1e10, p), &metric), &metric)
            .expect("a positive-definite Hessian records");
        assert!(
            stiff.cg_iterations(&metric, 1e-6, products + 1).is_none(),
            "an ill-conditioned bound goes dense"
        );
    }
}
