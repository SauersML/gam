//! The joint (cross-block) Newton machinery: the joint-Hessian source
//! (dense / matrix-free operator) and its symmetrized materialization, the
//! drift-derivative closure factories (`build_joint_hessian_closures`),
//! blockwise-logdet terms, the trust-region controller (dogleg / Cauchy /
//! whitened spectral step), the joint PCG solver, and the KKT refusal
//! diagnostics. Hosts the `whitened_spectrum` submodule and its trust-region
//! subproblem tests.
//!
//! The block-diagonal trait-default assemblers (`exact_newton_joint_hessian_*`
//! from exact blocks / working sets and the cross-block coupling probe) are
//! single-sourced in `gam_model_api::families::custom_family::joint_newton_defaults`,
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

pub enum JointHessianSource {
    Dense(Array2<f64>),
    Operator {
        apply: Arc<dyn Fn(&Array1<f64>) -> Result<Array1<f64>, CustomFamilyError> + Send + Sync>,
        /// Write-into matvec used by the inner-Newton PCG hot path so the
        /// matvec result no longer allocates an `Array1<f64>` per CG iter.
        /// At large scale (~6400 inner CG iters per outer iter, p~200) this
        /// removes thousands of small `Vec<f64>` allocations from the tightest
        /// loop. Wired from `workspace.hessian_matvec_into`.
        apply_into: Arc<dyn Fn(&Array1<f64>, &mut Array1<f64>) -> Result<(), CustomFamilyError> + Send + Sync>,
        /// Batched multi-RHS apply: `out = H · V` for `(total, n_rhs)` `V`.
        /// Wired from `workspace.hessian_apply_mat`, which for the BMS tiled
        /// row-primary Hessian sweeps each row tile once and applies its `Hᵢ`
        /// to every column. Column-basis dense reconstruction below uses this
        /// to materialise the operator in one batched sweep (`H = H · I`)
        /// rather than `total` single-vector HVPs, each of which re-reads every
        /// row tile. Numerically identical to looping `apply_into`.
        apply_mat: Arc<dyn Fn(&Array2<f64>, &mut Array2<f64>) -> Result<(), CustomFamilyError> + Send + Sync>,
        diagonal: Array1<f64>,
        /// Forced dense materialization that bypasses the workspace's
        /// `hessian_dense` amortization gate. Returns `Some` when the
        /// workspace can build dense via a structural direct path, `None` when the
        /// caller should fall back to column-basis HVP through `apply`.
        dense_forced: Arc<dyn Fn() -> Result<Option<Array2<f64>>, CustomFamilyError> + Send + Sync>,
    },
}

pub(crate) fn exact_joint_hessian_dense_bytes(total: usize) -> Result<usize, CustomFamilyError> {
    total
        .checked_mul(total)
        .and_then(|n| n.checked_mul(std::mem::size_of::<f64>()))
        .ok_or_else(|| CustomFamilyError::trial_point(format!("joint Hessian dense byte count overflow for dim={total}")))
}

/// Refuse a dense joint Hessian past the memory governor's
/// single-materialization cap. The same cap decides when the inner PCG attempt
/// is the only solve (`JointHessianWork::pcg_attempt`), so a Hessian whose
/// attempt may hand the step to the dense route is never refused here.
pub(crate) fn ensure_exact_joint_hessian_dense_budget(
    total: usize,
    context: &str,
) -> Result<(), CustomFamilyError> {
    let bytes = exact_joint_hessian_dense_bytes(total)?;
    let cap = gam_runtime::resource::MemoryGovernor::global().single_materialization_cap_bytes();
    if bytes > cap {
        return Err(CustomFamilyError::UnsupportedConfiguration {
            reason: format!(
                "{context}: exact dense joint Hessian for dim={total} requires {bytes} bytes \
             ({:.2} GiB), exceeding the memory governor's single-materialization cap of \
             {cap} bytes ({:.2} GiB); refusing approximate determinant algebra",
                bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                cap as f64 / (1024.0 * 1024.0 * 1024.0),
            ),
        });
    }
    Ok(())
}

/// Cheap, deterministic non-finite-curvature probe for the joint Hessian
/// source (gam#1088). A `NaN`/`Inf` in the penalized Hessian `H_pen = H +
/// S(λ)` makes its spectrum (`λ_max`, `λ_min`, `cond`) degenerate to `NaN`,
/// so the KKT certificate — which thresholds on that spectrum — can *never*
/// be satisfied, the spectral step solve returns garbage, and the projected
/// residual neither converges nor early-exits through the finite-comparison
/// guards. Left undetected the coupled joint-Newton loop then grinds the full
/// `inner_loop_hard_ceiling` (1200 cycles) on *every* outer ρ-eval / seed,
/// which is the multi-hour benchmark timeout (link-wiggle & location-scale
/// paths). The penalty `S(λ)` is finite by construction, so a non-finite
/// `H_pen` originates entirely in the family curvature `H` we probe here.
///
/// For the `Dense` variant the matrix is already materialized, so we scan it
/// directly. For the matrix-free `Operator` variant the full operator is never
/// formed; we scan its `diagonal`, which carries the per-row assembled
/// curvature (`XᵀWX`) — exactly where a collapsed/`0÷0` row weight injects the
/// `NaN`, corrupting the whole row block including its diagonal entry. Returns
/// `true` when every probed entry is finite.
pub(crate) fn joint_hessian_source_curvature_is_finite(source: &JointHessianSource) -> bool {
    match source {
        JointHessianSource::Dense(h_joint) => h_joint.iter().all(|v| v.is_finite()),
        JointHessianSource::Operator { diagonal, .. } => diagonal.iter().all(|v| v.is_finite()),
    }
}

/// Loud contract-boundary variant of [`joint_hessian_source_curvature_is_finite`].
/// Where the boolean probe answers "does the joint curvature carry a non-finite
/// entry", this returns an error that locates the first offending entry. It is used at the
/// initial-iterate (cycle 0) boundary: a non-finite entry in the family's
/// analytic joint curvature *at the starting β* is a contract violation against
/// the family's second derivative — the solve cannot even begin — so it is a
/// typed hard failure, not a ρ-rejection. (A non-finite entry that only emerges
/// *after* the coupled Newton loop has driven β to an overflowing operating
/// point is a genuine ρ-degeneracy and stays a graceful non-converged exit;
/// gam#1088.) The `Operator` variant probes its assembled `diagonal`, exactly
/// as the boolean twin does, since the full operator is never materialized here.
pub(crate) fn joint_hessian_source_finite_check(source: &JointHessianSource) -> Result<(), CustomFamilyError> {
    let offender = match source {
        JointHessianSource::Dense(h_joint) => h_joint
            .indexed_iter()
            .find_map(|((row, col), &value)| (!value.is_finite()).then_some((row, col, value))),
        JointHessianSource::Operator { diagonal, .. } => diagonal
            .iter()
            .enumerate()
            .find_map(|(idx, &value)| (!value.is_finite()).then_some((idx, idx, value))),
    };
    match offender {
        None => Ok(()),
        Some((row, col, value)) => Err(CustomFamilyError::NumericalFailure {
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
        JointHessianSource::Operator {
            apply_mat,
            dense_forced,
            ..
        } => {
            ensure_exact_joint_hessian_dense_budget(total, context)?;
            // Preferred path: the workspace exposes a structural direct-dense
            // build. That is `Θ(n·p²)` like column-basis HVP would be, but the constant
            // factor is much better because the structural build sweeps rows
            // once and uses BLAS-3 for the chain-rule pullback. Falling back
            // to column-basis HVP would re-walk all `n` rows once per column.
            if let Some(mut matrix) = dense_forced()? {
                if matrix.nrows() != total || matrix.ncols() != total {
                    return Err(CustomFamilyError::DimensionMismatch { reason: format!(
                        "{context}: dense_forced shape mismatch: got {}x{}, expected {total}x{total}",
                        matrix.nrows(),
                        matrix.ncols()
                    ) });
                }
                if matrix.iter().any(|value| !value.is_finite()) {
                    return Err(CustomFamilyError::NumericalFailure {
                        reason: format!("{context}: dense_forced returned non-finite values"),
                    });
                }
                symmetrize_dense_in_place(&mut matrix);
                return Ok(matrix);
            }
            // Column-basis reconstruction `H = H · I`. Driving it through the
            // batched multi-RHS apply lets a tiled/streamed operator sweep each
            // row tile exactly once for all `total` columns instead of once per
            // column (`total` full sweeps). The result is, column for column,
            // identical to applying the operator to each unit basis vector.
            let identity = Array2::<f64>::eye(total);
            let mut matrix = Array2::<f64>::zeros((total, total));
            apply_mat(&identity, &mut matrix)?;
            if matrix.iter().any(|value| !value.is_finite()) {
                return Err(CustomFamilyError::NumericalFailure {
                    reason: format!("{context}: operator matvec returned non-finite values"),
                });
            }
            symmetrize_dense_in_place(&mut matrix);
            Ok(matrix)
        }
    }
}

pub fn exact_newton_joint_hessian_source_from_workspace(
    workspace: &Arc<dyn ExactNewtonJointHessianWorkspace>,
    total: usize,
    intent: MaterializationIntent,
    context: &str,
) -> Result<Option<JointHessianSource>, CustomFamilyError> {
    if workspace.hessian_source_preference_for_intent(intent)
        == JointHessianSourcePreference::Operator
    {
        return exact_newton_joint_hessian_operator_source_from_workspace(
            workspace, total, intent, context,
        );
    }

    if let Some(mut hessian) = workspace.hessian_dense()? {
        if hessian.nrows() != total || hessian.ncols() != total {
            return Err(CustomFamilyError::DimensionMismatch {
                reason: format!(
                    "{context}: dense Hessian shape mismatch: got {}x{}, expected {total}x{total}",
                    hessian.nrows(),
                    hessian.ncols()
                ),
            });
        }
        if hessian.iter().any(|value| !value.is_finite()) {
            return Err(CustomFamilyError::NumericalFailure {
                reason: format!("{context}: dense Hessian contains non-finite values"),
            });
        }
        symmetrize_dense_in_place(&mut hessian);
        return Ok(Some(JointHessianSource::Dense(hessian)));
    }

    exact_newton_joint_hessian_operator_source_from_workspace(workspace, total, intent, context)
}

pub(crate) fn exact_newton_joint_hessian_operator_source_from_workspace(
    workspace: &Arc<dyn ExactNewtonJointHessianWorkspace>,
    total: usize,
    intent: MaterializationIntent,
    context: &str,
) -> Result<Option<JointHessianSource>, CustomFamilyError> {
    let Some(diagonal) = workspace.hessian_diagonal()? else {
        if workspace.hessian_source_preference_for_intent(intent)
            == JointHessianSourcePreference::Operator
        {
            return Err(CustomFamilyError::UnsupportedConfiguration {
                reason: format!(
                    "{context}: operator-preferred Hessian workspace did not provide a diagonal"
                ),
            });
        }
        return Ok(None);
    };
    if diagonal.len() != total {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: format!(
                "{context}: operator diagonal length mismatch: got {}, expected {}",
                diagonal.len(),
                total
            ),
        });
    }
    if diagonal.iter().any(|value| !value.is_finite()) {
        return Err(CustomFamilyError::NumericalFailure {
            reason: format!("{context}: operator diagonal contains non-finite values"),
        });
    }

    if !workspace.hessian_matvec_available() {
        if workspace.hessian_source_preference_for_intent(intent)
            == JointHessianSourcePreference::Operator
        {
            return Err(CustomFamilyError::UnsupportedConfiguration {
                reason: format!(
                    "{context}: operator-preferred Hessian workspace did not provide HVPs"
                ),
            });
        }
        return Ok(None);
    }

    let workspace_apply = Arc::clone(workspace);
    let workspace_apply_into = Arc::clone(workspace);
    let workspace_apply_mat = Arc::clone(workspace);
    let workspace_dense_forced = Arc::clone(workspace);
    let context_apply: Arc<str> = Arc::from(context);
    let context_apply_into = Arc::clone(&context_apply);
    let context_apply_mat = Arc::clone(&context_apply);
    let context_dense_forced = Arc::clone(&context_apply);
    Ok(Some(JointHessianSource::Operator {
        apply: Arc::new(move |v: &Array1<f64>| {
            if v.len() != total {
                return Err(CustomFamilyError::DimensionMismatch {
                    reason: format!(
                        "{}: operator input length mismatch: got {}, expected {total}",
                        &*context_apply,
                        v.len()
                    ),
                });
            }
            let Some(out) = workspace_apply.hessian_matvec(v)? else {
                return Err(CustomFamilyError::UnsupportedConfiguration {
                    reason: "joint exact-newton operator matvec unavailable".to_string(),
                });
            };
            if out.len() != total {
                return Err(CustomFamilyError::DimensionMismatch {
                    reason: format!(
                        "{}: operator matvec length mismatch: got {}, expected {total}",
                        &*context_apply,
                        out.len()
                    ),
                });
            }
            if out.iter().any(|value| !value.is_finite()) {
                return Err(CustomFamilyError::NumericalFailure {
                    reason: format!(
                        "{}: operator matvec returned non-finite values",
                        &*context_apply
                    ),
                });
            }
            Ok(out)
        }),
        apply_into: Arc::new(move |v: &Array1<f64>, out: &mut Array1<f64>| {
            if v.len() != total || out.len() != total {
                return Err(CustomFamilyError::DimensionMismatch {
                    reason: format!(
                        "{}: operator input/output length mismatch: v={} out={} expected={total}",
                        &*context_apply_into,
                        v.len(),
                        out.len()
                    ),
                });
            }
            if !workspace_apply_into.hessian_matvec_into(v, out)? {
                return Err(CustomFamilyError::UnsupportedConfiguration {
                    reason: "joint exact-newton operator matvec unavailable".to_string(),
                });
            }
            if out.iter().any(|value| !value.is_finite()) {
                return Err(CustomFamilyError::NumericalFailure {
                    reason: format!(
                        "{}: operator matvec returned non-finite values",
                        &*context_apply_into
                    ),
                });
            }
            Ok(())
        }),
        apply_mat: Arc::new(move |v_cols: &Array2<f64>, out: &mut Array2<f64>| {
            if v_cols.nrows() != total || out.nrows() != total {
                return Err(CustomFamilyError::DimensionMismatch {
                    reason: format!(
                        "{}: operator batched apply row mismatch: v_cols={}x{} out={}x{} expected rows={total}",
                        &*context_apply_mat,
                        v_cols.nrows(),
                        v_cols.ncols(),
                        out.nrows(),
                        out.ncols()
                    ),
                });
            }
            if v_cols.ncols() != out.ncols() {
                return Err(CustomFamilyError::DimensionMismatch {
                    reason: format!(
                        "{}: operator batched apply column mismatch: v_cols has {} columns, out has {}",
                        &*context_apply_mat,
                        v_cols.ncols(),
                        out.ncols()
                    ),
                });
            }
            if !workspace_apply_mat.hessian_apply_mat(v_cols, out)? {
                return Err(CustomFamilyError::UnsupportedConfiguration {
                    reason: "joint exact-newton operator batched apply unavailable".to_string(),
                });
            }
            if out.iter().any(|value| !value.is_finite()) {
                return Err(CustomFamilyError::NumericalFailure {
                    reason: format!(
                        "{}: operator batched apply returned non-finite values",
                        &*context_apply_mat
                    ),
                });
            }
            Ok(())
        }),
        diagonal,
        dense_forced: Arc::new(move || -> Result<Option<Array2<f64>>, CustomFamilyError> {
            match workspace_dense_forced.hessian_dense_forced()? {
                Some(mut matrix) => {
                    if matrix.nrows() != total || matrix.ncols() != total {
                        return Err(CustomFamilyError::DimensionMismatch { reason: format!(
                            "{}: hessian_dense_forced shape mismatch: got {}x{}, expected {total}x{total}",
                            &*context_dense_forced,
                            matrix.nrows(),
                            matrix.ncols()
                        ) });
                    }
                    if matrix.iter().any(|value| !value.is_finite()) {
                        return Err(CustomFamilyError::NumericalFailure {
                            reason: format!(
                                "{}: hessian_dense_forced returned non-finite values",
                                &*context_dense_forced
                            ),
                        });
                    }
                    symmetrize_dense_in_place(&mut matrix);
                    Ok(Some(matrix))
                }
                None => Ok(None),
            }
        }),
    }))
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

/// The likelihood's joint Hessian at `states`: the workspace's where it serves one, else the
/// family's own dense matrix.
pub(crate) fn joint_likelihood_hessian<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    states: &[ParameterBlockState],
    specs: &[ParameterBlockSpec],
    total: usize,
    workspace: Option<&Arc<dyn ExactNewtonJointHessianWorkspace>>,
    intent: MaterializationIntent,
    context: &str,
) -> Result<JointHessianSource, CustomFamilyError> {
    if let Some(workspace) = workspace
        && let Some(source) =
            exact_newton_joint_hessian_source_from_workspace(workspace, total, intent, context)?
    {
        return Ok(source);
    }
    ensure_exact_joint_hessian_dense_budget(total, context)?;
    exact_newton_joint_hessian_symmetrized(family, states, specs, total, context)
        .map(JointHessianSource::Dense)
}

/// The likelihood curvature at one mode, in the scale the family states it in.
pub(crate) struct LikelihoodCurvature {
    pub(crate) hessian: JointHessianSource,
    /// The factor every ρ-driven curvature takes in that scale.
    pub(crate) rho_curvature_scale: f64,
    /// `log|H|` less the log-determinant of the scaled Hessian.
    pub(crate) hessian_logdet_correction: f64,
    /// Whether the family states `H` and its β-derivatives in a scale of its own
    /// (`exact_newton_outer_curvature`).
    pub(crate) rescaled: bool,
}

impl LikelihoodCurvature {
    pub(crate) fn at<F: CustomFamily + Clone + Send + Sync + 'static>(
        family: &F,
        states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        total: usize,
        workspace: Option<&Arc<dyn ExactNewtonJointHessianWorkspace>>,
        intent: MaterializationIntent,
        context: &str,
    ) -> Result<Self, CustomFamilyError> {
        if let Some(curvature) = family.exact_newton_outer_curvature(states)? {
            return Ok(Self {
                hessian: JointHessianSource::Dense(symmetrized_square_matrix(
                    curvature.hessian,
                    total,
                    context,
                )?),
                rho_curvature_scale: curvature.rho_curvature_scale,
                hessian_logdet_correction: curvature.hessian_logdet_correction,
                rescaled: true,
            });
        }
        joint_likelihood_hessian(family, states, specs, total, workspace, intent, context)
            .map(Self::unscaled)
    }

    pub(crate) fn unscaled(hessian: JointHessianSource) -> Self {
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
        let states =
            synchronized_states_from_flat_beta(family, specs, &inner.block_states, &beta)?;
        let workspace = match inner.joint_workspace.clone() {
            Some(workspace) => Some(workspace),
            None => {
                family.exact_newton_joint_hessian_workspace_with_options(&states, specs, options)?
            }
        };
        let likelihood = LikelihoodCurvature::at(
            family,
            &states,
            specs,
            beta.len(),
            workspace.as_ref(),
            MaterializationIntent::OuterEvaluation,
            "joint exact-newton Hessian of the outer evaluation",
        )?;
        Ok(Self {
            beta,
            states: Arc::new(states),
            workspace,
            likelihood,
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
        family
            .exact_newton_joint_hessian_second_directional_derivative_with_specs(
                states, specs, u, v,
            )?
            .map(|drift| dense(drift, "joint exact-newton d2H shape mismatch"))
            .transpose()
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

pub(crate) fn include_exact_newton_logdet_h<F: CustomFamily + ?Sized>(
    family: &F,
    options: &BlockwiseFitOptions,
) -> bool {
    options.use_remlobjective
        && matches!(
            family.exact_newton_outerobjective(),
            ExactNewtonOuterObjective::RidgedQuadraticReml
                | ExactNewtonOuterObjective::StrictPseudoLaplace
        )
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

    // The analytic outer Hessian is routed to ARC whenever the realized family
    // exposes second-order calculus. Matrix-free Hessian support is a
    // representation capability used by the evaluator; it must not be hidden
    // from the outer optimizer by a cost-based first-order policy.
    //
    // An armed Jeffreys term is part of that calculus: its exact outer Hessian
    // needs the family's third information derivative for the mode-response
    // completion and the mixed H_Φ drift (`JeffreysCalculus`).
    // Without it no exact curvature exists, and declaring one made every seed
    // evaluation refuse at the completion instead of searching first-order.
    if !options.use_outer_hessian {
        Some(OuterHessianAbsence::DisabledByOptions)
    } else if !include_exact_newton_logdet_h(family, options) {
        Some(OuterHessianAbsence::ObjectiveWithoutLogdetH)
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

pub(crate) fn include_exact_newton_logdet_s<F: CustomFamily + ?Sized>(
    family: &F,
    options: &BlockwiseFitOptions,
) -> bool {
    family.exact_newton_outerobjective() == ExactNewtonOuterObjective::RidgedQuadraticReml
        && options.use_remlobjective
}

pub(crate) fn use_exact_newton_strict_spd<F: CustomFamily + ?Sized>(family: &F) -> bool {
    family.exact_newton_outerobjective() == ExactNewtonOuterObjective::StrictPseudoLaplace
}

/// Evaluate the coefficient-Hessian determinant in the same active-face
/// geometry used by the unified outer evaluator.
///
/// At a locally constant active set, coefficient perturbations live in
/// `null(A_active)`. Curvature normal to that face is neither integrated by the
/// Laplace approximation nor differentiated by the constrained outer kernel,
/// so asking a full-space Cholesky to certify it is mathematically wrong. The
/// fully-pinned convention remains the fixed-mode full-curvature criterion used
/// by `try_tangent_projected_evaluate`.
pub(crate) fn active_face_logdet(
    matrix: &Array2<f64>,
    penalty_ranges: &[(usize, usize)],
    s_lambdas: &[Array2<f64>],
    active_constraints: Option<&ActiveLinearConstraintBlock>,
    strict_spd: bool,
    n_observations: usize,
    full_space_logdet_correction: f64,
) -> Result<f64, CustomFamilyError> {
    let mut tangent = None;
    let mut logdet_correction = full_space_logdet_correction;
    if let Some(active) = active_constraints {
        if active.a.ncols() != matrix.nrows() || matrix.nrows() != matrix.ncols() {
            return Err(CustomFamilyError::trial_point(format!(
                "active-face logdet shape mismatch: Hessian is {}x{}, active block is {}x{}",
                matrix.nrows(),
                matrix.ncols(),
                active.a.nrows(),
                active.a.ncols(),
            )));
        }
        match active_constraint_tangent_geometry(&active.a)? {
            ActiveConstraintTangentGeometry::Tangent(z) => {
                let tangent_dim = z.ncols();
                logdet_correction = if matrix.nrows() == 0 {
                    0.0
                } else {
                    full_space_logdet_correction * tangent_dim as f64 / matrix.nrows() as f64
                };
                tangent = Some(z);
            }
            ActiveConstraintTangentGeometry::FullyPinned => {}
        }
    }
    let projected = tangent.as_ref().map(|z| z.t().dot(matrix).dot(z));
    let determinant_matrix = projected.as_ref().unwrap_or(matrix);
    let logdet = if strict_spd {
        // The kept rank's penalty floor is `S_λ`'s rank on the determinant's geometry.
        let mut penalty = Array2::<f64>::zeros(matrix.raw_dim());
        add_joint_penalty_to_matrix(&mut penalty, penalty_ranges, s_lambdas, None);
        if let Some(z) = tangent.as_ref() {
            penalty = z.t().dot(&penalty).dot(z);
        }
        let penalty_rank = penalty_rank_at_rounding_band(&penalty).map_err(|e| {
            CustomFamilyError::NumericalFailure {
                reason: format!("active-face logdet: {e}"),
            }
        })?;
        strict_exact_pseudo_logdet(determinant_matrix, penalty_rank, n_observations)?
    } else {
        match stable_logdet(determinant_matrix) {
            Ok(value) => value,
            // VALUE-SIDE CONVENTION for a genuinely-indefinite constrained mode
            // (gam#979 survival marginal-slope seed-κ saddle; the same
            // indefinite ⇒ +∞ convention gam#2336 landed for the SAE quotient).
            // A constrained mode whose active-face tangent penalized Hessian
            // carries a certified-negative eigenvalue is NOT a Laplace mode: the
            // Gaussian normalization has no SPD determinant, so the profiled
            // LAML value is +∞ — this ρ/κ is infeasible for the Laplace
            // approximation. Returning +∞ lets the outer REML/κ optimizer REJECT
            // this evaluation (its infeasible-on-non-finite-cost guard fires) and
            // fall back to another seed/step, instead of the fatal Cholesky
            // abort that strands the whole fit at the seed with no feasible
            // history (the measured survival-marginal-slope n=2500 centers=12
            // hard failure). ONLY the certified-negative-spectrum error takes
            // this path — the message the `stable_logdet` PD-vs-indefinite split
            // emits for a genuine SPD-contract violation. A shape or
            // eigendecomposition failure is a real error, not an infeasible
            // mode, and still propagates with the face geometry annotation.
            Err(error) if error.to_string().contains("genuinely indefinite") => f64::INFINITY,
            Err(error) => {
                let face = match (&projected, active_constraints) {
                    (Some(reduced), _) => format!(
                        "tangent-projected face (tangent_dim={}, full_dim={})",
                        reduced.nrows(),
                        matrix.nrows()
                    ),
                    (None, Some(active)) => format!(
                        "fully-pinned face (active_rows={}, full_dim={})",
                        active.a.nrows(),
                        matrix.nrows()
                    ),
                    (None, None) => format!(
                        "no active-constraint block supplied (full_dim={}) — a constrained \
                         mode evaluated here would wrongly ask full-space curvature to be SPD",
                        matrix.nrows()
                    ),
                };
                return Err(CustomFamilyError::trial_point(format!("{error}; geometry: {face}")));
            }
        }
    };
    Ok(logdet + logdet_correction)
}

/// Rebuild `log|S(lambda)|_+` on the same active-face tangent used for the
/// coefficient-Hessian determinant. Returning `None` preserves the existing
/// full-curvature convention when the active rows fully pin coefficient space.
pub(crate) fn active_face_penalty_logdet(
    specs: &[ParameterBlockSpec],
    ranges: &[(usize, usize)],
    block_log_lambdas: &[Array1<f64>],
    active_constraints: &ActiveLinearConstraintBlock,
) -> Result<Option<f64>, CustomFamilyError> {
    let ActiveConstraintTangentGeometry::Tangent(z) =
        active_constraint_tangent_geometry(&active_constraints.a)?
    else {
        return Ok(None);
    };
    let mut tangent_components = Vec::new();
    let mut lambdas = Vec::new();
    for (b, spec) in specs.iter().enumerate() {
        let (start, end) = ranges[b];
        let z_block = z.slice(ndarray::s![start..end, ..]);
        let block_lambdas = exact_lambdas_from_log_strengths(
            &block_log_lambdas[b],
            &format!("active-face penalty logdet block {b} log strength"),
        )?;
        for (penalty, &lambda) in spec.penalties.iter().zip(block_lambdas.iter()) {
            tangent_components.push(z_block.t().dot(&penalty.to_dense()).dot(&z_block));
            lambdas.push(lambda);
        }
    }
    if tangent_components.is_empty() {
        return Ok(Some(0.0));
    }
    let penalty = PenaltyPseudologdet::from_components(&tangent_components, &lambdas, 0.0)
        .map_err(|error| CustomFamilyError::trial_point(format!("active-face penalty pseudo-logdet failed: {error}")))?;
    Ok(Some(penalty.value()))
}

pub(crate) fn blockwise_logdet_terms_with_workspace<
    F: CustomFamily + Clone + Send + Sync + 'static,
>(
    family: &F,
    specs: &[ParameterBlockSpec],
    states: &mut [ParameterBlockState],
    block_log_lambdas: &[Array1<f64>],
    options: &BlockwiseFitOptions,
    preferred_workspace: Option<Arc<dyn ExactNewtonJointHessianWorkspace>>,
    cached_jeffreys_hphi: Option<&Array2<f64>>,
    active_constraints: Option<&ActiveLinearConstraintBlock>,
) -> Result<(f64, f64), CustomFamilyError> {
    let include_logdet_h = include_exact_newton_logdet_h(family, options);
    let include_logdet_s = include_exact_newton_logdet_s(family, options);
    if !include_logdet_h && !include_logdet_s {
        return Ok((0.0, 0.0));
    }
    let strict_spd = use_exact_newton_strict_spd(family);
    refresh_all_block_etas(family, specs, states)?;
    let ranges = block_param_ranges(specs);
    let total = ranges.last().map(|(_, e)| *e).unwrap_or(0);
    // Universal full-span robustness: the outer REML logdet of the
    // penalized Hessian must use the SAME Jeffreys-augmented Hessian
    // `H + S_λ + H_Φ` the inner Newton converged on, or the LAML score and its
    // analytic derivatives describe a different objective. Compute `H_Φ` once
    // over the full-span basis `Z_J` and add it into whichever
    // logdet path runs below. `None` ⇒ no logdet-H contribution (logdet-S only).
    // Cheap matrix-free conditioning pre-check for the OUTER logdet H_Φ. When a
    // matrix-free workspace exposes the Hessian-vector product, bound the joint
    // information's spectrum from a few matvecs (no dense H, no O(p³) eigh): if it
    // certifies well-conditioned the exact gate is certain to return H_Φ = 0, so
    // we skip the whole dense formation and use `None` (no logdet-H Jeffreys
    // contribution), byte-identical to the gated-off path. This keeps the outer
    // LAML logdet consistent with the inner solve (which also gated the term off
    // on the same well-conditioned geometry) while preserving the matrix-free path
    // at outer-eval scale. Returns `false`/unsure ⇒ exact formation below.
    //
    // EXPECTED-INFORMATION GUARD (gam#1020): the matvec certifies the
    // OBSERVED Hessian's conditioning; when the family overrides the Jeffreys
    // information with the expected Fisher information the certificate does
    // not transfer (observed grows on saturated rows where expected decays),
    // so the pre-check is bypassed and the exact gate always runs.
    let outer_precheck_eligible = cached_jeffreys_hphi.is_none()
        && include_logdet_h
        && total > 0
        && family.joint_jeffreys_information_matches_observed_hessian();
    let outer_jeffreys_precheck_skips = match preferred_workspace.as_ref() {
        Some(ws) if outer_precheck_eligible && ws.hessian_matvec_available() => {
            // Display boundary (gam#2689): the gam-solve Jeffreys pre-check
            // entry points are declared over `Result<_, String>`.
            let hv = |v: &Array1<f64>| -> Result<Array1<f64>, String> {
                match ws.hessian_matvec(v)? {
                    Some(out) if out.len() == total => Ok(out),
                    // Workspace declined this matvec ⇒ cannot certify ⇒ do not skip.
                    // Return a non-finite sentinel so the cheap estimator bails to
                    // the conservative `false` (never skip on an unresolved apply).
                    _ => Ok(Array1::from_elem(total, f64::NAN)),
                }
            };
            // When the bounds cannot certify, form H once and run the EXACT
            // conditioning gate — the same #1389 fix as the inner-Newton skip,
            // applied to the OUTER LAML logdet H_Φ so the per-outer-eval Jeffreys
            // all-axes sweep is also skipped on a well-conditioned fit (the
            // constant-scale survival location-scale non-termination paid this term
            // on every outer eval as well as every inner cycle). H comes from the
            // workspace's structural dense build, else from one batched multi-RHS
            // sweep `H · I`, never `total` single products that each re-walk every
            // row. A declined, misshapen or non-finite formation cannot certify, so
            // the exact term runs: the conservative never-skip-on-unresolved contract.
            let dense = || -> Result<Option<Array2<f64>>, String> {
                let h = match ws.hessian_dense_forced()? {
                    Some(h) => h,
                    None => {
                        let mut h = Array2::<f64>::zeros((total, total));
                        if !ws.hessian_apply_mat(&Array2::<f64>::eye(total), &mut h)? {
                            return Ok(None);
                        }
                        h
                    }
                };
                let certifiable =
                    h.dim() == (total, total) && h.iter().all(|value| value.is_finite());
                Ok(certifiable.then_some(h))
            };
            gam_solve::estimate::reml::jeffreys_subspace::jeffreys_term_skippable(hv, total, dense)
                .unwrap_or(false)
        }
        _ => false,
    };
    let logdet_jeffreys_hphi: Option<Array2<f64>> =
        if !include_logdet_h || !family.joint_jeffreys_term_required() {
            None
        } else if let Some(hphi) = cached_jeffreys_hphi {
            if hphi.dim() != (total, total) {
                return Err(CustomFamilyError::DimensionMismatch { reason: format!(
                    "cached joint Jeffreys H_phi has shape {:?}, expected ({total}, {total})",
                    hphi.dim()
                ) });
            }
            // The caller supplies this only after an exact, bitwise beta-key match.
            // Reusing the already-authoritative H_phi keeps the outer logdet on the
            // same augmented Hessian as the converged Newton step without paying a
            // second all-axis Jeffreys sweep at that identical coefficient point.
            Some(hphi.clone())
        } else if !outer_jeffreys_precheck_skips {
            // This per-axis Jeffreys curvature (O(p · per-axis-Hdot)) augments the
            // outer LAML logdet `½ log|H+Sλ+H_Φ|` (gam#729/#808).
            match build_joint_jeffreys_subspace(family, specs, &ranges)? {
                Some(z_joint) => {
                    custom_family_joint_jeffreys_term(family, states, specs, &ranges, &z_joint)?
                        .map(|(_phi, _grad, hphi)| hphi)
                }
                None => None,
            }
        } else {
            None
        };
    let compute_block_logdet_term = |b: usize| -> Result<(Array2<f64>, f64), CustomFamilyError> {
        let spec = &specs[b];
        let (start, end) = ranges[b];
        let p = end - start;
        // The block curvature and components every other consumer reads, on the
        // roots (#2954).
        let (s_lambda, block_terms) =
            crate::blockwise_solve::block_penalty_roots(b, spec, &block_log_lambdas[b])?;
        let block_logdet = if include_logdet_s {
            // Pseudo-logdet of S_λ on the positive eigenspace.
            //
            // CONSISTENCY REQUIREMENT (gam#752/#748/#808 class): this VALUE is
            // the `log|S_λ|₊` term of the outer REML/LAML objective, and its
            // ρ-gradient is supplied separately by
            // `compute_block_penalty_logdet_derivs`, which differentiates the
            // canonical `PenaltyPseudologdet`. If the value used a *different*
            // positive/null eigenspace split (e.g. structural-count `skip(m0)`
            // by COUNT, or a ridge-blind `positive_eigenvalue_threshold`) than
            // the gradient's by-magnitude `> ridge + noise_band` rule, the
            // outer optimizer would see an objective and a gradient that
            // describe different functions near the ridge boundary (a barely-
            // active mode `λ_k σ_k → 0` whose ridged eigenvalue dips below
            // `ridge + noise_band` is kept by the count rule but dropped by the
            // magnitude rule). To guarantee value↔gradient agree by
            // construction, compute the value from the SAME canonical
            // `PenaltyPseudologdet` the gradient differentiates, with the same
            // penalty components (each `RᵀR` on its structural root, #2954) and the
            // same λ.
            let penalties_dense: Vec<Array2<f64>> = block_terms
                .iter()
                .map(|term| term.embedded_penalty(p))
                .collect();
            let lambdas_vec: Vec<f64> = block_terms.iter().map(|term| term.lambda).collect();
            match gam_solve::estimate::reml::penalty_logdet::PenaltyPseudologdet::from_components(
                &penalties_dense,
                &lambdas_vec,
                0.0,
            ) {
                Ok(pld) => pld.value(),
                Err(eigh_err_msg) => {
                    // `from_components` only fails when its single internal
                    // eigendecomposition fails, which for a PSD penalty is purely
                    // numerical. Route the fallback through the SAME canonical
                    // strict pseudo-logdet the joint-Hessian path uses
                    // (`strict_exact_pseudo_logdet`): the exact sum `Σ log σ` over
                    // `S_λ`'s own identified subspace, at its rounding band with no
                    // penalty floor, and NO δ-ridge escalation. A ridge-escalated
                    // Cholesky logdet would
                    // instead carry a ρ-dependent, discontinuous `δ(ρ)` the
                    // derivatives ignore — the "approximate determinant + exact
                    // traces = a Hessian for a different objective" trap (gam#748).
                    // A genuinely un-decomposable penalty now surfaces as a hard
                    // error instead of a masked, biased number.
                    strict_exact_pseudo_logdet(&s_lambda, 0, p).map_err(|strict_err| {
                        format!(
                            "penalty logdet: canonical PenaltyPseudologdet eigendecomposition \
                             failed for block {b} ({eigh_err_msg}); strict pseudo-logdet fallback \
                             (no δ-ridge masking, gam#748) also failed: {strict_err}"
                        )
                    })?
                }
            }
        } else {
            0.0
        };
        Ok((s_lambda, block_logdet))
    };

    // Per-block penalty assembly and eigendecomposition are independent.
    // Fan out only from top level so inner operator/eigendecomp work does not
    // nest under an enclosing parallel region. Collecting an indexed range into
    // a Vec preserves block order; totals are accumulated sequentially below
    // to keep floating-point summation deterministic.
    let block_terms: Vec<Result<(Array2<f64>, f64), CustomFamilyError>> =
        if specs.len() > 1 && gam_runtime::parallel::at_top_level() {
            use rayon::iter::{IntoParallelIterator, ParallelIterator};
            gam_runtime::parallel::fan_out(|| {
                (0..specs.len())
                    .into_par_iter()
                    .map(compute_block_logdet_term)
                    .collect()
            })
        } else {
            (0..specs.len()).map(compute_block_logdet_term).collect()
        };
    let mut s_lambdas = Vec::with_capacity(block_terms.len());
    let mut penalty_logdet_s_total = 0.0;
    for block_term in block_terms {
        let (s_lambda, block_logdet) = block_term?;
        s_lambdas.push(s_lambda);
        penalty_logdet_s_total += block_logdet;
    }
    if include_logdet_s
        && let Some(active) = active_constraints
        && let Some(tangent_logdet) = active_face_penalty_logdet(
            specs,
            &ranges,
            block_log_lambdas,
            active,
        )?
    {
        penalty_logdet_s_total = tangent_logdet;
    }
    if !include_logdet_h {
        return Ok((0.0, penalty_logdet_s_total));
    }
    // The determinant is formed exactly: the derivatives use the exact identities
    // `∂log|A(θ)| = tr(A⁻¹A_θ)`, which an approximate determinant would contradict.
    let context = "joint exact-newton Hessian in logdet terms";
    let curvature = LikelihoodCurvature::at(
        family,
        states,
        specs,
        total,
        preferred_workspace.as_ref(),
        MaterializationIntent::LogdetFactorization,
        context,
    )?;
    let mut h_joint = match curvature.hessian {
        JointHessianSource::Dense(hessian) => hessian,
        source => materialize_joint_hessian_source(&source, total, context)?,
    };
    for (&(start, end), s_lambda) in ranges.iter().zip(&s_lambdas) {
        h_joint
            .slice_mut(ndarray::s![start..end, start..end])
            .scaled_add(curvature.rho_curvature_scale, s_lambda);
    }
    if let Some(hphi) = logdet_jeffreys_hphi.as_ref() {
        h_joint.scaled_add(curvature.rho_curvature_scale, hphi);
    }
    let logdet_h_total = active_face_logdet(
        &h_joint,
        &ranges,
        &s_lambdas,
        active_constraints,
        strict_spd,
        joint_observation_count(states),
        curvature.hessian_logdet_correction,
    )?;
    Ok((logdet_h_total, penalty_logdet_s_total))
}

/// The band `ε_f` one evaluation of the inner objective is accurate to, as the
/// Sun–Nocedal ratio of [`opt::TrustRegionPolicy::noise_tolerant`] reads it:
/// every realized reduction is `F(β) − F(β + δ)`, a difference of two
/// evaluations, so its error is at most `2ε_f` (gam#3240).
///
/// `evaluation_roundoff_ceiling` is [`ObjectiveAccumulation::roundoff_ceiling`]
/// of [`ObjectiveAccumulation::between_endpoints`]: the arithmetic's upper bound
/// on the rounding of that DIFFERENCE, both endpoints' sums and log-determinants
/// charged. Half of it is therefore a per-evaluation band whose `2ε_f` bounds
/// the difference's error, which is exactly the hypothesis of the ratio's
/// lemma. `measured_resolution` is [`ObjectiveResolutionWitness::measured`], a
/// backtracking ladder's reading of what one evaluation carried; the witness
/// refuses readings above the ceiling, but it bounds ONE evaluation, and an
/// evaluation whose rounding is concentrated at one endpoint can carry more
/// than the symmetric half. The band is the larger of the two, so it is never
/// below what the solve has seen.
///
/// A ceiling the accumulation cannot size (`+∞`, non-finite inputs) bounds
/// nothing; the band is then whatever was measured, `0` before any ladder,
/// which is the classical ratio. Every term is computed from this evaluation's
/// own arithmetic: there is no relative constant and no objective scale.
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
    opt::TrustRegionPolicy::noise_tolerant(
        JOINT_TRUST_RADIUS_FLOOR,
        JOINT_TRUST_RADIUS_CEILING,
        objective_band,
    )
    .update(
        radius,
        step_norm,
        step_norm >= 0.99 * radius,
        actual_reduction,
        predicted_reduction,
    )
}

/// The smallest change in the inner objective that is a fact about `β` rather
/// than about the arithmetic.
///
/// `measured_resolution` is [`ObjectiveResolutionWitness::measured`] — the
/// solve's own measurement of what ONE evaluation of `F = −ℓ + ½βᵀS_λβ − Φ`
/// carries in rounding, or `0.0` before any ladder has been able to make that
/// measurement. The `64ε(1 + |old| + |trial|)` term below is the resolution a
/// NON-cancelling evaluation would have, and it is kept as the floor for the
/// (common) case where nothing has been measured yet.
///
/// # Why `ε·|F|` is not the resolution (gam#2612)
///
/// It is the resolution only when `F` is accumulated from terms no larger than
/// `F`. A penalized objective is not: on the #2612 banded witness the armed
/// refit sits at `|β|∞ = 74.7` with a selected `λ` of `e^8.42 = 4530`, so
/// `½βᵀS_λβ` is a cancellation at scale `λ‖β‖² ≈ 2.5e7` whose RESULT is `O(10)`
/// — one evaluation carries `≈1.5e-10` where `ε|F|` claims `3.6e-15`. Measured
/// on that fixture's own backtracking ladder: `‖δ‖` falls six decades, the
/// predicted reduction falls with it from `6.7e-11` to `5.9e-16`, and the
/// realized change does not move off `-1e-10 … -3e-10`. A change that ignores
/// `‖δ‖` is not the objective moving.
///
/// The hard `1e-10` this used to carry instead — introduced in `f0d14c78a`
/// with no derivation — is exactly that quantity guessed. It was 1.5× too
/// small on the banded fixture and 20× too small on penguins, and the cost of
/// missing it is not a slower solve: the trust region shrinks on the noise, a
/// shorter step has a smaller true reduction against the SAME noise, and the
/// radius ratchets to its `1e-12` floor with the residual parked five orders
/// above tolerance.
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

/// The magnitude ONE evaluation of the inner objective ACCUMULATES, as opposed
/// to the value it returns — and the largest rounding that magnitude can
/// produce (gam#2748).
///
/// # Why the measurement needs a ceiling at all
///
/// [`ObjectiveResolutionWitness`] reads a backtracking ladder and concludes
/// "one evaluation of `F` carries this much rounding" from a discrepancy that
/// failed to shrink at the model remainder's rate. Its identity
/// `actual − predicted = O(‖δ‖³)` is an ASYMPTOTIC statement, valid where the
/// Taylor remainder governs the discrepancy. A ladder whose rungs are all far
/// outside that regime — a near-singular Newton system proposing `‖δ‖∞ = 4.1e7`
/// from `‖β‖∞ = 64` — has a discrepancy that is pure model error at every rung,
/// and model error does not obey the remainder's rate either. The witness then
/// reads its non-decay as arithmetic.
///
/// MEASURED on gam#2748's `papuan_oce4_matern_k6` `_flexible` cell: one cycle-0
/// ladder rejected four steps (`Δobj = −2.06e11 … −3.22e9` against predictions
/// of `+2.06e10 … +6.40e8`), and its fifth rung reported
/// `MEASURED resolution = 9.658287e8` — for an objective whose value at the
/// incumbent was `2.0e3`. That number then became the trust controller's noise
/// floor on the SAME attempt, so an `actual_reduction` of `−8.049e8` (an
/// INCREASE of eight hundred million) was `≤ floor` and accepted at `ρ := 1`.
/// `β` moved to `‖β‖∞ = 1.592e5`, the binomial saturated, the gradient went to
/// `1e-13` because saturated rows carry no curvature, and the solve certified
/// the plateau. The measurement licensed its own acceptance.
///
/// # The ceiling, which is not a chosen constant
///
/// Rounding in a sum of `m` terms is bounded by `γ_m·Σ|terms|`, with
/// `γ_m = m·u/(1 − m·u)` — the textbook forward-error bound for the summation
/// the evaluation performs, in the roundoff owner's denomination. Both factors
/// are facts about this evaluation: `m` is the number of summands it charges,
/// and `Σ|terms|` is bounded by the magnitudes the objective accumulates. So no
/// rounding claim above `γ_m·Σ|terms|` can be true, whatever a ladder appears
/// to show.
///
/// The accumulation is NOT `|F|`, which is the whole content of gam#2612: the
/// penalty's rounding is its own accumulation, carried explicitly here as each
/// endpoint's. It was the dense `β·(S_λβ)` pass over signed `S_ij`, summing
/// `½Σ|β_i S_ij β_j|` while returning `O(10)` (gam#2959); it is now the root
/// form's (#2954, [`crate::blockwise_solve::BlockPenaltyRoots::value`]), whose
/// terms `λ‖R_kβ‖²` do not cancel. That charge is what kept the ceiling far above the resolutions gam#2612 was
/// opened to measure (its banded witness measures `6.1e-11` against a ceiling
/// of `1.2e-6`) while refusing this one by nine orders. The cruder
/// `max|S_λ|·‖β‖₁²` it replaced sat four decades higher on the survival
/// marginal-slope fixture and admitted an evaluator gap (gam#2952) as rounding.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct ObjectiveAccumulation {
    /// Number of summands charged: the likelihood's rows, plus the penalty entries
    /// when a caller charges an explicit accumulation of `½βᵀS_λβ`.
    pub(crate) summed_terms: usize,
    /// An upper bound on `Σ|terms|` over everything the evaluation accumulates:
    /// the objective values themselves plus the penalty's own cancellation
    /// scale.
    pub(crate) magnitude: f64,
    /// The rounding the evaluation's NON-summed terms carry, summed over both
    /// endpoints of the comparison: today the Jeffreys log-determinant's
    /// certified `value_roundoff_bound` (gam#2718). A log-determinant with a
    /// direction at the `1e-10·λ_max` floor rounds by `ε·1e10` in that
    /// direction — orders above what the same evaluation's likelihood sum can
    /// carry, and invisible to a ceiling that counts only summed terms. On
    /// the `bms_covariance_declined_2718` fixture the ladder measured
    /// `6e-8..1e-7` five times and a summed-terms ceiling of `1e-11` refused
    /// every one, so the controller kept its `ε|F|` floor and ratcheted the
    /// radius to `1e-12`.
    pub(crate) logdet_roundoff: f64,
}

impl ObjectiveAccumulation {
    /// `γ_m·Σ|terms| + logdet_roundoff` — the largest rounding one evaluation can
    /// carry, with `γ_m = m·u/(1 − m·u)` from the roundoff owner
    /// ([`gam_linalg::roundoff::accumulation_growth`]).
    ///
    /// `m` is the number of summands charged. Any parenthesization of an
    /// `m`-term sum rounds by at most `γ_m·Σ|terms|`, so one `γ_m` covers a
    /// sequential and a tree reduction alike. The magnitude carries no additive
    /// constant: a sum whose summands are all zero is exact, and a `+1` inside
    /// would set a floor unrelated to what was summed (gam#2959).
    ///
    /// Non-finite or absurd inputs yield `f64::INFINITY`, i.e. no ceiling: this
    /// guard exists to refuse an impossible measurement, never to suppress a
    /// legitimate one it cannot size.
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

    /// What comparing one evaluation of `F = −ℓ + ½βᵀS_λβ − Φ` at each of two
    /// coefficient vectors accumulates (gam#2748, gam#2959).
    ///
    /// The summands are the likelihood's rows and the penalty's accumulation
    /// depth. The magnitude is both objective values plus each endpoint's penalty
    /// accumulation, `(depth, magnitude)` of the root form
    /// ([`crate::blockwise_solve::BlockPenaltyRoots::value`], #2954).
    /// The log-determinant rounding is both endpoints' certified bound.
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

/// The inner objective's evaluation resolution, MEASURED from the trust
/// region's own backtracking ladder rather than assumed from `|F|` (gam#2612).
///
/// # The identity it reads
///
/// For a twice-differentiable `F` and the quadratic model `m` the step solves,
/// `actual − predicted = O(‖δ‖³)`: shrink the step by `t` and the discrepancy
/// must shrink by at least `t²` (it shrinks by `t³` when the model carries the
/// exact Hessian, and by `t²` when it carries an approximate one). So a
/// discrepancy that survives a shrink of two decades is NOT the model's
/// remainder. It is what one evaluation of `F` carries in rounding, and it is
/// therefore a lower bound on the smallest objective change this solve can
/// referee.
///
/// That is a measurement, not a bound: it needs no operation count, no
/// per-family statement about its own arithmetic, and no constant. It exists
/// only after a cycle has actually backtracked across two decades — a solve
/// whose cycles accept on the first attempt never makes one, and is therefore
/// byte-unchanged.
///
/// # Why the solver needs it
///
/// The trust controller's ratio and the [`joint_objective_roundoff_slack`] accept
/// band both need it. When the true resolution is four orders above `ε|F|`
/// (see that function's doc block) a rejection is a coin flip, and — because
/// the response to a rejection is to SHRINK, which weakens the next attempt's
/// evidence while leaving the noise untouched — it is a coin flip that only
/// ever falls one way. The measurement is what lets the accept test say "these
/// two points are indistinguishable" instead of "the model was wrong".
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct ObjectiveResolutionWitness {
    /// Largest `‖δ‖` seen this ladder with a finite discrepancy, and the
    /// discrepancy `|actual − predicted|` there.
    coarsest_step_norm: f64,
    coarsest_discrepancy: f64,
    /// Smallest `‖δ‖` seen this ladder, and its discrepancy.
    finest_step_norm: f64,
    finest_discrepancy: f64,
    /// The resolution measured so far in THIS solve, monotone: a later ladder
    /// can only widen it. Rounding does not get smaller because the iterate
    /// moved, and a solve that has once been shown unable to referee changes
    /// of a given size must not forget it on the next cycle (the #2612 ladder
    /// makes its measurement in cycle 4 and every cycle after it has only two
    /// attempts at the radius floor — far too short a ladder to re-measure).
    measured: f64,
    /// The largest `(claim, ceiling)` this solve REFUSED, so the refusal is
    /// reportable rather than silent (gam#2748). A ladder whose non-decay
    /// exceeds what the arithmetic can produce has measured model error, and
    /// the reader needs to know that happened — it is the signature of steps
    /// taken far outside the quadratic model's validity.
    refused: Option<(f64, f64)>,
}

/// The step-norm span a ladder must cover before "the discrepancy did not
/// shrink" is a statement rather than a coincidence, and the exponent the
/// shrink is required to beat.
///
/// Two decades: the model remainder falls by at least `10⁴` across them
/// (`t²` with `t = 10⁻²`), so a discrepancy that falls by less than that is
/// not the remainder. The exponent is `2`, not `3`, so an approximate-Hessian
/// model — divided-difference `H_Φ`, a Gauss–Newton block — is never mistaken
/// for a noise floor.
const OBJECTIVE_RESOLUTION_LADDER_DECADES: f64 = 2.0;
const OBJECTIVE_RESOLUTION_REMAINDER_EXPONENT: i32 = 2;

impl ObjectiveResolutionWitness {
    /// Record one trust-region attempt. `actual`/`predicted` are the same
    /// quantities the accept test compares; `step_norm` is the metric norm of
    /// the step they were measured across.
    /// Record one trust-region attempt. `actual`/`predicted` are the same
    /// quantities the accept test compares; `step_norm` is the metric norm of
    /// the step they were measured across; `accumulation` describes what ONE
    /// evaluation of the objective at these points sums over, and bounds what
    /// rounding it can possibly carry (gam#2748).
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
            // A CLAIM ABOUT ROUNDING THAT THE ARITHMETIC CANNOT PRODUCE IS NOT
            // A MEASUREMENT (gam#2748). See [`ObjectiveAccumulation`] for the
            // bound and for the cell that made this necessary. Refusing is the
            // conservative direction in both consumers: the trust controller
            // keeps its own `ε|F|` floor and goes on shrinking, and the
            // shrink-undo below never fires — which is exactly what a ladder
            // whose rungs are outside the model's validity should get.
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

    /// Start a new ladder. The per-solve `measured` value survives; the
    /// coarsest/finest pair does not, because the two ends must come from ONE
    /// cycle's shrink sequence to be comparable (different cycles are at
    /// different `β` and different radii).
    pub(crate) fn start_ladder(&mut self) {
        self.coarsest_step_norm = 0.0;
        self.coarsest_discrepancy = 0.0;
        self.finest_step_norm = 0.0;
        self.finest_discrepancy = 0.0;
    }

    /// The resolution this solve has measured, or `0.0` if no ladder has yet
    /// spanned enough to make the statement.
    pub(crate) fn measured(&self) -> f64 {
        self.measured
    }

    /// The largest `(claim, ceiling)` pair this solve refused as an impossible
    /// statement about its own arithmetic, if any (gam#2748).
    pub(crate) fn refused(&self) -> Option<(f64, f64)> {
        self.refused
    }

    /// `Some(discrepancy at the finest step)` when this ladder spans at least
    /// [`OBJECTIVE_RESOLUTION_LADDER_DECADES`] and the discrepancy failed to
    /// fall by the model remainder's own rate over that span.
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
    joint_trust_region_metric_step_norm_view(delta.view(), metric_diag.view())
}

pub(crate) fn joint_trust_region_metric_step_norm_view(
    delta: ArrayView1<f64>,
    metric_diag: ArrayView1<f64>,
) -> f64 {
    assert_eq!(delta.len(), metric_diag.len());
    let floor = crate::covariance::joint_metric_resolution_floor(metric_diag);
    delta
        .iter()
        .zip(metric_diag.iter())
        .map(|(step, weight)| step * step * positive_joint_diagonal_entry(*weight, floor))
        .sum::<f64>()
        .sqrt()
}

/// The absolute floor and ceiling every joint trust radius is clamped to.
///
/// [`update_joint_trust_region_radius`] constructs its controller with exactly
/// this pair, so any site that moves a radius WITHOUT going through that call
/// must clamp to the same one or the two disagree about what a collapsed
/// region is.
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
    let floor = crate::covariance::joint_metric_resolution_floor(metric_diag.view());
    let weighted_leg = Array1::from_shape_fn(leg.len(), |i| {
        positive_joint_diagonal_entry(metric_diag[i], floor) * leg[i]
    });
    let a = leg.dot(&weighted_leg);
    let half_b = cauchy.dot(&weighted_leg);
    let c = cauchy_norm * cauchy_norm - radius * radius;
    let fraction = ((half_b * half_b - a * c).max(0.0).sqrt() - half_b) / a;
    cauchy + &(leg * fraction.clamp(0.0, 1.0))
}

/// Unconstrained Cauchy point of the joint penalized quadratic model in the
/// block-diagonal M-metric: `δ_C = τ·p_sd` with `p_sd = M⁻¹·rhs` (the M-metric
/// steepest-descent direction of the model `m(δ) = −rhs·δ + ½·δᵀHδ` at δ=0)
/// and `τ = (rhs·p_sd)/(p_sd·H·p_sd)` minimizing the model along `p_sd`. When
/// the curvature `p_sd·H·p_sd ≤ 0` the model is unbounded below along `p_sd`,
/// so `δ_C` is just `p_sd` (the dogleg's boundary scaling then takes it to the
/// radius — a descent step on the indefinite/flat direction). `h_psd` must be
/// `H_pen·p_sd` for the SAME penalized (and Firth-augmented, when armed) Hessian
/// the trust-region model uses, so the dogleg path is consistent with the
/// accept/reject quadratic.
pub(crate) fn joint_cauchy_step(
    rhs: &Array1<f64>,
    p_sd: &Array1<f64>,
    h_psd: &Array1<f64>,
) -> Array1<f64> {
    let directional = rhs.dot(p_sd);
    if !directional.is_finite() || directional <= 0.0 {
        // `p_sd` is not an ascent direction of −m (no descent on the objective);
        // emit a zero Cauchy step so the dogleg falls back to the Newton leg.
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
    // Non-positive curvature: leave δ_C = p_sd; the dogleg scales it to the
    // trust boundary (the model decreases without bound along p_sd there).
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

/// What the joint fraction-to-boundary rule decided about a trial step.
///
/// The distinction that matters is between a fraction that is a *globalization*
/// and one that is a *refusal in disguise*. Scaling by `α` is a globalization
/// while `α` leaves the step recognizable; at `α = 0` it annihilates the step,
/// and no trust-radius shrink can rescue it — `slack / -drift` is invariant
/// under `δ ↦ cδ` once its numerator is zero, so the attempt ladder re-derives
/// the same zero at every rung (gam#2719: 24 attempts per cycle, all of them).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum JointFeasibilityLimit {
    /// `α = 1`: nothing limits the step; `trial_delta` is untouched.
    Unlimited,
    /// `α ∈ (0, 1)`: the whole joint step was scaled by `α`.
    Scaled { alpha: f64, block: Option<usize> },
    /// `α = 0`: a constraint row is tight at the current iterate and the
    /// direction points out of it. `trial_delta` is left unchanged.
    BlockedByActiveFace { block: Option<usize> },
}

pub(crate) fn apply_joint_feasibility_limit<F: CustomFamily + ?Sized>(
    family: &F,
    states: &[ParameterBlockState],
    ranges: &[(usize, usize)],
    trial_delta: &mut Array1<f64>,
) -> Result<JointFeasibilityLimit, CustomFamilyError> {
    // Collect each block's feasibility α and apply the *minimum* to the
    // JOINT trial step, not to each block in isolation.
    //
    // The joint Newton direction δ̂ = H⁻¹(−g) is the unique descent direction
    // for the local quadratic model up to a positive scalar; any α·δ̂ with
    // α ∈ (0, 1] is still a descent direction on the joint objective.
    // Scaling ONLY one block by α produces (α·δ̂_A, δ̂_B, …), which is
    // neither δ̂ nor α·δ̂ and is not, in general, a descent direction on
    // the joint quadratic.
    //
    // Production survival_marginal_slope failure mode at large scale:
    // the time block returned α ≈ 1e-4 (monotonicity guard); per-block
    // scaling crushed δ_time to ~2.3e-4 while slope kept its full
    // unconstrained Newton step. The joint step was no longer a Newton
    // direction; the time-block gradient stayed at ‖g_time‖ ≈ 5.6e8 for
    // the next 15+ cycles, triggering the linearized-rate stall
    // early-exit on every outer seed.
    //
    // Scaling the joint step by min α preserves Newton direction; the
    // trust-region/line-search already chooses the appropriate step size
    // within direction, this barrier check just enforces feasibility on
    // top of that direction.
    let (joint_alpha, limiting_block) =
        compute_joint_feasibility_alpha(family, states, ranges, trial_delta)?;
    if joint_alpha >= 1.0 {
        return Ok(JointFeasibilityLimit::Unlimited);
    }
    if joint_alpha <= 0.0 {
        log::trace!(
            "[PIRLS/joint-Newton] feasibility blocked by an active face (block {:?})",
            limiting_block,
        );
        return Ok(JointFeasibilityLimit::BlockedByActiveFace {
            block: limiting_block,
        });
    }
    trial_delta.mapv_inplace(|v| joint_alpha * v);
    log::trace!(
        "[PIRLS/joint-Newton] feasibility scaled joint step by α={:.3e} (block {:?} binding)",
        joint_alpha,
        limiting_block,
    );
    Ok(JointFeasibilityLimit::Scaled {
        alpha: joint_alpha,
        block: limiting_block,
    })
}

/// The largest fraction `α ∈ [0, 1]` of `trial_delta` every family barrier
/// admits, and the block that sets it (`None` for a joint barrier).
///
/// `α = 0` is an answer, not an error: a row is tight at the iterate and the
/// direction points out of it (gam#2719). `Err` is a malformed fraction, or the
/// family's own report that the iterate is infeasible.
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
    // The JOINT barrier, after the per-block ones and on the same footing
    // (gam#2765). A domain whose argument reads more than one block cannot be
    // stated per block: every block answers `None` — each is individually free
    // — while the joint ray leaves the domain. `limiting_block` stays `None`
    // when this is what binds, which is exactly the right thing downstream: a
    // joint barrier has no single block's linear cone to project onto, so the
    // `BlockedByActiveFace` handler falls through to shrink-and-retry rather
    // than to a projection that does not exist.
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

/// The smallest relative residual worth asking of the inner joint-Newton CG
/// solve `(H + S)δ = rhs`, with `rhs = ∇L − Sβ` (gam#3285).
///
/// `rounding_band` is the `∞`-norm rounding band of `rhs` itself (the
/// `joint_stationarity_rounding_band` the KKT certificate reads): the
/// right-hand side is only known to that band, so a linear residual below it
/// buys no accuracy in the step. CG stops at `‖r‖₂ ≤ η‖rhs‖₂`. When the floor
/// `η = band/‖rhs‖₂` binds, the stop gives `‖r‖∞ ≤ ‖r‖₂ ≤ band`: the residual
/// the floor accepts is inside the band in the norm the certificate measures,
/// so the floor is conservative and never accepts a residual the band would
/// resolve. It is capped at `PCG_ETA_MAX`, the loosest forcing
/// Eisenstat–Walker admits, so an iterate already stationary to within its
/// band (`‖rhs‖₂ ≤ band`) still gets a contracting step `η < 1`. Below both
/// sits `γ_rows`, the relative residual the recurrence can resolve on `rows`
/// unknowns at all (the band `pcg_core` raises every target to).
///
/// This replaces the literal `1e-8` floor the forcing used to clamp to: near
/// the mode Eisenstat–Walker drives `η` toward zero, and the literal floor
/// then asked CG for digits the right-hand side does not have.
pub(crate) fn joint_pcg_forcing_floor(rounding_band: f64, rhs_norm_2: f64, rows: usize) -> f64 {
    let arithmetic = gam_linalg::roundoff::accumulation_growth(rows.max(1));
    let band_ratio = rounding_band / rhs_norm_2;
    // `rhs = 0` gives `band/0 = ∞`, capped to `PCG_ETA_MAX` (CG returns the
    // zero step at once). A NaN ratio carries no resolution information, so
    // only the arithmetic floor remains.
    let resolution = if band_ratio.is_nan() {
        0.0
    } else {
        band_ratio.min(PCG_ETA_MAX)
    };
    resolution.max(arithmetic)
}

/// Eisenstat–Walker adaptive forcing term for the inner PCG tolerance:
/// when the previous outer KKT residual is known, scale the next inner
/// solve's relative tolerance by `γ·(‖r_cur‖/‖r_prev‖)^α`, capped at
/// `PCG_ETA_MAX` and floored at `resolution_floor`
/// ([`joint_pcg_forcing_floor`]). On the first cycle (no previous
/// residual) we use the loose `PCG_ETA_MAX` to avoid over-solving when
/// the iterate is far from the optimum. A residual pair that gives no finite
/// ratio carries no forcing information, so the step is solved to the
/// resolution floor: as tight as the right-hand side can be resolved.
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
        JointHessianSource::Operator { apply_into, .. } => {
            apply_into(vector, out)?;
        }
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

/// Fused accept-trial likelihood: build the joint-Newton Hessian workspace at
/// the trial β and read its log-likelihood, returning the workspace so the
/// post-accept `gradient_reload` reuses it instead of re-streaming all `n` rows.
///
/// Why this exists (gam#979 inner-loop `gradient_reload` cost). The trust-region
/// accept/reject decision needs only the scalar log-likelihood, and
/// [`joint_line_search_log_likelihood`] supplies it via the family's cheap
/// early-exit row sweep — the right tool for a *rejected* backtracking trial,
/// which short-circuits before the sweep finishes. But on the *accepted* trial
/// that sweep runs to completion (≈ one full row stream) and is then immediately
/// discarded: `gradient_reload` re-streams every row to build the gradient
/// workspace at the same β. At biobank scale (n≈194k, BMS flex) each stream
/// re-runs the per-row intercept Newton + cell-moment math, so the accepted
/// cycle pays the row stream *twice* (~5s of redundant `gradient_reload` work
/// per accepted cycle, the dominant inner cost once the operator-reused Hessian
/// drops to ~0.05s).
///
/// When the workspace can report a joint log-likelihood
/// ([`inner_joint_workspace_log_likelihood_available`]), building the workspace
/// once and reading `joint_log_likelihood_evaluation()` yields the SAME scalar
/// (both evaluate `Σ wᵢ log Φ` at the trial β) while leaving the per-row
/// gradient cache materialised. Threaded forward as the accepted workspace, the
/// reload then short-circuits through `joint_gradient_evaluation()` without a
/// second stream — collapsing the accepted cycle from two row passes to one.
///
/// The early-exit threshold is intentionally NOT applied here: this path is
/// taken only for a trial expected to accept (the caller gates on the first
/// attempt of a cycle), where the full sweep happens regardless, and the
/// workspace build has no monotone-lower-bound short-circuit to exploit. A
/// rejected first attempt simply discards the workspace, costing one full sweep
/// instead of an early-exited one — paid back many-fold on the common
/// accept-on-first-attempt path.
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
    // Preserve `outer_score_subsample` so the trial-objective and the
    // Hessian/gradient share a row measure: the trust-region ratio
    // ρ = [F(β) − F(β + δ)] / [−g·δ − ½·δᵀHδ] is only valid when
    // numerator and denominator evaluate the same measure. Disable
    // *auto*-install so no mid-iteration mask rebuild can occur.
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
        let spectrum = WhitenedHessianSpectrum::decompose(&h_penalized, &rhs, &metric)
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
        let spectrum = WhitenedHessianSpectrum::decompose(hessian, &rhs, metric)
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
