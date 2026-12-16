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

pub(crate) fn exact_newton_joint_hessian_symmetrized<
    F: CustomFamily + Clone + Send + Sync + 'static,
>(
    family: &F,
    states: &[ParameterBlockState],
    specs: &[ParameterBlockSpec],
    total: usize,
    context: &str,
) -> Result<Option<Array2<f64>>, CustomFamilyError> {
    let Some(mut h) = family.exact_newton_joint_hessian_with_specs(states, specs)? else {
        return Ok(None);
    };
    if h.nrows() != total || h.ncols() != total {
        return Err(CustomFamilyError::trial_point(format!(
            "{context}: got {}x{}, expected {}x{}",
            h.nrows(),
            h.ncols(),
            total,
            total
        )));
    }
    symmetrize_dense_in_place(&mut h);
    Ok(Some(h))
}

// `ExactNewtonOuterCurvature` is single-sourced in `gam-problem`
// (`custom_family_blockwise`, re-exported as `gam_problem::ExactNewtonOuterCurvature`).
// The carve left a byte-identical, never-referenced copy here; removed.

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
        /// workspace can build dense via a structural direct path (e.g.
        /// CTN's `scop_gradient_and_negative_hessian`), `None` when the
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

pub(crate) struct JointHessianBundle<'a> {
    pub(crate) source: JointHessianSource,
    pub(crate) beta_flat: Array1<f64>,
    pub(crate) compute_dh: Box<DriftDerivFn<'a>>,
    pub(crate) compute_dh_many: Option<Box<DriftDerivManyFn<'a>>>,
    pub(crate) compute_d2h: Box<DriftSecondDerivFn<'a>>,
    /// Optional batched second-derivative callback. The unified evaluator's
    /// outer-Hessian ρ-ρ pair loop forwards the K(K+1)/2 (v_k, v_l) pairs
    /// here in one call when set, so families that fuse the per-row D²H walk
    /// (e.g. survival marginal-slope scanning n rows once per outer eval)
    /// amortise the row-walk across all pairs instead of paying it per pair.
    pub(crate) compute_d2h_many: Option<Box<DriftSecondDerivManyFn<'a>>>,
    pub(crate) owned_compute_dh:
        Option<Arc<dyn Fn(&Array1<f64>) -> Result<Option<DriftDerivResult>, CustomFamilyError> + Send + Sync>>,
    pub(crate) owned_compute_dh_many: Option<
        Arc<dyn Fn(&[Array1<f64>]) -> Result<Vec<Option<DriftDerivResult>>, CustomFamilyError> + Send + Sync>,
    >,
    pub(crate) owned_compute_d2h: Option<
        Arc<
            dyn Fn(&Array1<f64>, &Array1<f64>) -> Result<Option<DriftDerivResult>, CustomFamilyError>
                + Send
                + Sync,
        >,
    >,
    /// Owned twin of `compute_d2h_many`. Threaded through to
    /// `OwnedJointDerivProvider` so the unified evaluator can share the
    /// callback across rayon worker threads when the outer Hessian routes
    /// through the parallel pair dispatch.
    pub(crate) owned_compute_d2h_many: Option<
        Arc<
            dyn Fn(&[(Array1<f64>, Array1<f64>)]) -> Result<Vec<Option<DriftDerivResult>>, CustomFamilyError>
                + Send
                + Sync,
        >,
    >,
    /// The outer Hessian's second-order correction traces from the workspace's
    /// own row kernels (gam#2922), when it has them. Threaded through to
    /// `OwnedJointDerivProvider`.
    pub(crate) owned_second_correction_traces: Option<Arc<DriftSecondCorrectionTracesFn>>,
    pub(crate) rho_curvature_scale: f64,
    pub(crate) hessian_logdet_correction: f64,
}

pub(crate) type DriftDerivFn<'a> =
    dyn Fn(&Array1<f64>) -> Result<Option<DriftDerivResult>, CustomFamilyError> + Send + Sync + 'a;

pub(crate) type DriftDerivManyFn<'a> =
    dyn Fn(&[Array1<f64>]) -> Result<Vec<Option<DriftDerivResult>>, CustomFamilyError> + Send + Sync + 'a;

pub(crate) type DriftSecondDerivFn<'a> = dyn Fn(&Array1<f64>, &Array1<f64>) -> Result<Option<DriftDerivResult>, CustomFamilyError>
    + Send
    + Sync
    + 'a;

pub(crate) type DriftSecondDerivManyFn<'a> = dyn Fn(&[(Array1<f64>, Array1<f64>)]) -> Result<Vec<Option<DriftDerivResult>>, CustomFamilyError>
    + Send
    + Sync
    + 'a;

/// `tr(Fᵀ·C·F)` of each `(v_k, v_l, u_kl)` triple's second-order correction
/// `C` against the logdet factor `F` (gam#2922); `None` when unavailable.
pub(crate) type DriftSecondCorrectionTracesFn = dyn Fn(
        &Array2<f64>,
        &[(Array1<f64>, Array1<f64>, Array1<f64>)],
    ) -> Result<Option<Vec<f64>>, CustomFamilyError>
    + Send
    + Sync;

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
/// entry", this returns the canonical smooth-regularized logdet-boundary error
/// (the same phrasing `validate_block_hessians_finite` emits for a per-block
/// exact-Newton Hessian) locating the first offending entry. It is used at the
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
            // build (e.g. SCOP's `scop_gradient_and_negative_hessian`). That
            // is `Θ(n·p²)` like column-basis HVP would be, but the constant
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

/// Try exact Newton joint Hessian first, then surrogate. Returns `None` if
/// neither path provides a joint Hessian. When successful, returns the joint
/// Hessian source, flat beta, and boxed closures for computing directional
/// derivatives `dH[v]` and `d²H[u,v]`.
///
/// This eliminates the previously duplicated exact-Newton and surrogate
/// code blocks in `outerobjectivegradienthessian_internal`.
pub(crate) fn build_joint_hessian_closures<'a, F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &'a F,
    block_states: &'a [ParameterBlockState],
    specs: &'a [ParameterBlockSpec],
    total: usize,
    options: &BlockwiseFitOptions,
    preferred_workspace: Option<Arc<dyn ExactNewtonJointHessianWorkspace>>,
    eval_mode: EvalMode,
) -> Result<Option<JointHessianBundle<'a>>, CustomFamilyError> {
    // Path 1: exact Newton joint Hessian (preferred).
    let beta_flat = flatten_state_betas(block_states, specs);
    let synced = Arc::new(synchronized_states_from_flat_beta(
        family,
        specs,
        block_states,
        &beta_flat,
    )?);
    let hessian_workspace = match preferred_workspace {
        Some(workspace) => Some(workspace),
        None => family.exact_newton_joint_hessian_workspace_with_options(
            synced.as_ref(),
            specs,
            options,
        )?,
    };
    // Outer-eval entry: prime any per-row jet caches the workspace will hand
    // to the directional-derivative path. Runs at top-level rayon (we are
    // outside the ext-coord `par_iter` here), so the cache build's own
    // `par_iter` enjoys full thread-pool parallelism. PIRLS-side workspace
    // construction skips this priming because PIRLS never invokes
    // `directional_derivative_operator`.
    //
    // gam#979: pass `eval_mode` so a value-only probe primes nothing and a
    // first-order eval primes only the gradient's third-derivative cache —
    // the dominant per-eval O(n) jet pass at biobank scale.
    if let Some(workspace) = hessian_workspace.as_ref() {
        workspace.warm_up_outer_caches_for_mode(eval_mode)?;
    }
    if let Some(curvature) = family.exact_newton_outer_curvature(block_states)? {
        let h_joint_unpen = JointHessianSource::Dense(symmetrized_square_matrix(
            curvature.hessian,
            total,
            "joint exact-newton Hessian shape mismatch in outer gradient (rescaled)",
        )?);
        let compute_dh = Box::new(exact_newton_dh_closure(
            family,
            Arc::clone(&synced),
            specs,
            total,
            true,
            1.0,
            hessian_workspace.clone(),
        ));
        let compute_dh_many = None;
        let compute_d2h = Box::new(exact_newton_d2h_closure(
            family,
            Arc::clone(&synced),
            specs,
            total,
            true,
            1.0,
            hessian_workspace.clone(),
        ));
        let owned_compute_dh = exact_newton_dh_closure_owned(
            family.clone(),
            Arc::clone(&synced),
            specs.to_vec(),
            total,
            true,
            1.0,
            hessian_workspace.clone(),
        );
        let owned_compute_dh_many = None;
        let owned_compute_d2h = exact_newton_d2h_closure_owned(
            family.clone(),
            Arc::clone(&synced),
            specs.to_vec(),
            total,
            true,
            1.0,
            hessian_workspace.clone(),
        );
        return Ok(Some(JointHessianBundle {
            source: h_joint_unpen,
            beta_flat,
            compute_dh,
            compute_dh_many,
            compute_d2h,
            compute_d2h_many: None,
            owned_compute_dh: Some(owned_compute_dh),
            owned_compute_dh_many,
            owned_compute_d2h: Some(owned_compute_d2h),
            owned_compute_d2h_many: None,
            owned_second_correction_traces: None,
            rho_curvature_scale: curvature.rho_curvature_scale,
            hessian_logdet_correction: curvature.hessian_logdet_correction,
        }));
    }
    let exact_joint_source = if let Some(workspace) = hessian_workspace.as_ref() {
        exact_newton_joint_hessian_source_from_workspace(
            workspace,
            total,
            MaterializationIntent::OuterGradient,
            "joint exact-newton operator mismatch in outer gradient",
        )?
    } else {
        None
    };
    let exact_joint_source = match exact_joint_source {
        Some(source) => Some(source),
        None => exact_newton_joint_hessian_symmetrized(
            family,
            block_states,
            specs,
            total,
            "joint exact-newton Hessian shape mismatch in outer gradient",
        )
        .map(|source| source.map(JointHessianSource::Dense))?,
    };
    if let Some(h_joint_unpen) = exact_joint_source {
        let compute_dh = Box::new(exact_newton_dh_closure(
            family,
            Arc::clone(&synced),
            specs,
            total,
            false,
            1.0,
            hessian_workspace.clone(),
        ));
        let compute_dh_many = exact_newton_dh_many_closure(1.0, hessian_workspace.clone());
        let compute_d2h = Box::new(exact_newton_d2h_closure(
            family,
            Arc::clone(&synced),
            specs,
            total,
            false,
            1.0,
            hessian_workspace.clone(),
        ));
        let owned_compute_dh = exact_newton_dh_closure_owned(
            family.clone(),
            Arc::clone(&synced),
            specs.to_vec(),
            total,
            false,
            1.0,
            hessian_workspace.clone(),
        );
        let owned_compute_dh_many =
            exact_newton_dh_many_closure_owned(1.0, hessian_workspace.clone());
        let owned_compute_d2h = exact_newton_d2h_closure_owned(
            family.clone(),
            Arc::clone(&synced),
            specs.to_vec(),
            total,
            false,
            1.0,
            hessian_workspace.clone(),
        );
        let compute_d2h_many = exact_newton_d2h_many_closure(1.0, hessian_workspace.clone());
        let owned_compute_d2h_many =
            exact_newton_d2h_many_closure_owned(1.0, hessian_workspace.clone());
        let owned_second_correction_traces =
            exact_newton_second_correction_traces_closure_owned(1.0, hessian_workspace.clone());
        return Ok(Some(JointHessianBundle {
            source: h_joint_unpen,
            beta_flat,
            compute_dh,
            compute_dh_many,
            compute_d2h,
            compute_d2h_many,
            owned_compute_dh: Some(owned_compute_dh),
            owned_compute_dh_many,
            owned_compute_d2h: Some(owned_compute_d2h),
            owned_compute_d2h_many,
            owned_second_correction_traces,
            rho_curvature_scale: 1.0,
            hessian_logdet_correction: 0.0,
        }));
    }

    // Path 2: surrogate joint Hessian (fallback).
    if let Some(h_joint_unpen) = family
        .joint_outer_hyper_surrogate_hessian_with_specs(block_states, specs)?
        .map(|h| {
            symmetrized_square_matrix(
                h,
                total,
                "joint outer-hyper surrogate Hessian shape mismatch",
            )
        })
        .transpose()?
    {
        let beta_flat = flatten_state_betas(block_states, specs);

        let compute_dh = Box::new(
            move |v_k: &Array1<f64>| -> Result<Option<DriftDerivResult>, CustomFamilyError> {
                let h_rho = family
                    .joint_outer_hyper_surrogate_hessian_directional_derivative_with_specs(
                        block_states,
                        specs,
                        v_k,
                    )?;
                match h_rho {
                    Some(h) => Ok(Some(DriftDerivResult::Dense(symmetrized_square_matrix(
                        h,
                        total,
                        "joint surrogate dH shape mismatch",
                    )?))),
                    None => Err(CustomFamilyError::UnsupportedConfiguration {
                        reason: "joint surrogate dH unavailable for analytic outer gradient"
                            .to_string(),
                    }),
                }
            },
        );
        let compute_d2h = Box::new(
            move |u: &Array1<f64>, v: &Array1<f64>| -> Result<Option<DriftDerivResult>, CustomFamilyError> {
                match family
                    .joint_outer_hyper_surrogate_hessian_second_directional_derivative_with_specs(
                        block_states,
                        specs,
                        u,
                        v,
                    )? {
                    Some(m) => Ok(Some(DriftDerivResult::Dense(symmetrized_square_matrix(
                        m,
                        total,
                        "joint surrogate d2H shape mismatch",
                    )?))),
                    None => Ok(None),
                }
            },
        );
        let family_owned = family.clone();
        let states_owned = block_states.to_vec();
        let specs_owned = specs.to_vec();
        let owned_compute_dh = Arc::new(
            move |v_k: &Array1<f64>| -> Result<Option<DriftDerivResult>, CustomFamilyError> {
                match family_owned
                    .joint_outer_hyper_surrogate_hessian_directional_derivative_with_specs(
                        &states_owned,
                        &specs_owned,
                        v_k,
                    )? {
                    Some(h) => Ok(Some(DriftDerivResult::Dense(symmetrized_square_matrix(
                        h,
                        total,
                        "joint surrogate dH shape mismatch",
                    )?))),
                    None => Err(CustomFamilyError::UnsupportedConfiguration {
                        reason: "joint surrogate dH unavailable for analytic outer gradient"
                            .to_string(),
                    }),
                }
            },
        );
        let family_owned = family.clone();
        let states_owned = block_states.to_vec();
        let specs_owned = specs.to_vec();
        let owned_compute_d2h = Arc::new(
            move |u: &Array1<f64>, v: &Array1<f64>| -> Result<Option<DriftDerivResult>, CustomFamilyError> {
                match family_owned
                    .joint_outer_hyper_surrogate_hessian_second_directional_derivative_with_specs(
                        &states_owned,
                        &specs_owned,
                        u,
                        v,
                    )? {
                    Some(m) => Ok(Some(DriftDerivResult::Dense(symmetrized_square_matrix(
                        m,
                        total,
                        "joint surrogate d2H shape mismatch",
                    )?))),
                    None => Ok(None),
                }
            },
        );
        return Ok(Some(JointHessianBundle {
            source: JointHessianSource::Dense(h_joint_unpen),
            beta_flat,
            compute_dh,
            compute_dh_many: None,
            compute_d2h,
            compute_d2h_many: None,
            owned_compute_dh: Some(owned_compute_dh),
            owned_compute_dh_many: None,
            owned_compute_d2h: Some(owned_compute_d2h),
            owned_compute_d2h_many: None,
            owned_second_correction_traces: None,
            rho_curvature_scale: 1.0,
            hessian_logdet_correction: 0.0,
        }));
    }

    Ok(None)
}

/// Build a closure computing `dH[v]` using exact Newton derivatives on synced states.
/// Non-finite derivative output is treated as a hard error.
/// Symmetrize-and-scale the dH Dense result, optionally rejecting non-finite
/// values first.  The borrowed factory (`exact_newton_dh_closure`) guards
/// against non-finite output (`check_finite = true`); the owned factory
/// (`exact_newton_dh_closure_owned`) historically does not (`check_finite =
/// false`).  Routing both through this helper keeps that behavioral
/// distinction explicit rather than silently divergent.
pub(crate) fn finalize_dh_dense(
    h: Array2<f64>,
    total: usize,
    scale: f64,
    check_finite: bool,
) -> Result<Option<DriftDerivResult>, CustomFamilyError> {
    if check_finite && h.iter().any(|v| !v.is_finite()) {
        return Err(CustomFamilyError::NumericalFailure {
            reason: "joint exact-newton dH returned non-finite values".to_string(),
        });
    }
    let mut sym = symmetrized_square_matrix(h, total, "joint exact-newton dH shape mismatch")?;
    if scale != 1.0 {
        sym *= scale;
    }
    Ok(Some(DriftDerivResult::Dense(sym)))
}

/// Single source of truth for the `dH[v]` three-way dispatch shared by the
/// borrowed (`exact_newton_dh_closure`) and owned
/// (`exact_newton_dh_closure_owned`) closure factories.  The `check_finite`
/// flag preserves the lone behavioral difference between the two (the borrowed
/// variant rejects non-finite dense output, the owned variant does not); all
/// other logic — outer-curvature path, workspace-operator fast path, and
/// joint-Hessian fallback — is identical and lives here once.
pub(crate) fn exact_newton_dh_apply<F: CustomFamily + Sync>(
    family: &F,
    synced_states: &[ParameterBlockState],
    specs: &[ParameterBlockSpec],
    total: usize,
    use_outer_curvature_derivatives: bool,
    scale: f64,
    workspace: Option<&Arc<dyn ExactNewtonJointHessianWorkspace>>,
    check_finite: bool,
    v_k: &Array1<f64>,
) -> Result<Option<DriftDerivResult>, CustomFamilyError> {
    // `v_k` is ALREADY the perturbation direction `δβ` the caller wants the
    // directional Hessian derivative evaluated along. The `HessianDerivativeProvider`s
    // (`BorrowedJointDerivProvider`/`OwnedJointDerivProvider`) own the implicit-
    // function-theorem sign `δβ = −H⁻¹(A_k β̂)` and negate before calling this
    // closure (matching `exact_newton_d2h_apply` and the owned `_many` closure,
    // which also pass the direction straight through). Re-negating here would
    // double-negate `D_β H[δβ]`, flipping the mode-response drift in the outer
    // LAML trace `½ tr(K · (B_i + D_β H[δβ_i]))` and desynchronising the analytic
    // outer gradient from its objective for every β-dependent-Hessian exact
    // family (spatial-adaptive, survival/bernoulli marginal-slope). Pass through.
    let mode_response = v_k.clone();
    if use_outer_curvature_derivatives {
        let h_rho = family.exact_newton_outer_curvature_directional_derivative_with_specs(
            synced_states,
            specs,
            &mode_response,
        )?;
        return match h_rho {
            Some(h) => finalize_dh_dense(h, total, scale, check_finite),
            None => Err(CustomFamilyError::UnsupportedConfiguration {
                reason: "joint exact-newton dH unavailable for analytic outer gradient".to_string(),
            }),
        };
    }

    if let Some(workspace) = workspace
        && let Some(operator) = workspace.directional_derivative_operator(&mode_response)?
    {
        return Ok(Some(scale_drift_deriv_result(
            DriftDerivResult::Operator(operator),
            scale,
        )));
    }

    match family.exact_newton_joint_hessian_directional_derivative_with_specs(
        synced_states,
        specs,
        &mode_response,
    )? {
        Some(h) => finalize_dh_dense(h, total, scale, check_finite),
        None => Err(CustomFamilyError::UnsupportedConfiguration {
            reason: "joint exact-newton dH unavailable for analytic outer gradient".to_string(),
        }),
    }
}

pub(crate) fn exact_newton_dh_closure<'a, F: CustomFamily + Sync>(
    family: &'a F,
    synced_states: Arc<Vec<ParameterBlockState>>,
    specs: &'a [ParameterBlockSpec],
    total: usize,
    use_outer_curvature_derivatives: bool,
    scale: f64,
    workspace: Option<Arc<dyn ExactNewtonJointHessianWorkspace>>,
) -> impl Fn(&Array1<f64>) -> Result<Option<DriftDerivResult>, CustomFamilyError> + Send + Sync + 'a {
    move |v_k: &Array1<f64>| {
        exact_newton_dh_apply(
            family,
            synced_states.as_ref(),
            specs,
            total,
            use_outer_curvature_derivatives,
            scale,
            workspace.as_ref(),
            true,
            v_k,
        )
    }
}

pub(crate) fn exact_newton_dh_many_closure<'a>(
    scale: f64,
    workspace: Option<Arc<dyn ExactNewtonJointHessianWorkspace>>,
) -> Option<Box<DriftDerivManyFn<'a>>> {
    let workspace = workspace?;
    Some(Box::new(move |directions: &[Array1<f64>]| {
        // `directions` are already the perturbation directions `δβ`; the provider
        // owns the IFT sign and pre-negates (see `exact_newton_dh_apply`). The
        // owned `_many` counterpart passes them straight through, so this borrowed
        // path must too — re-negating here double-flips the mode-response drift.
        workspace
            .directional_derivative_operators(directions)?
            .into_iter()
            .map(|maybe_operator| {
                Ok(maybe_operator.map(|operator| {
                    scale_drift_deriv_result(DriftDerivResult::Operator(operator), scale)
                }))
            })
            .collect()
    }))
}

/// Single source of truth for the `d²H[u,v]` three-way dispatch shared by the
/// borrowed (`exact_newton_d2h_closure`) and owned
/// (`exact_newton_d2h_closure_owned`) closure factories.  Takes references for
/// `family`/`specs` so both ownership flavors can call it; the only difference
/// between the two factories is borrow-vs-own plumbing, which lives in the
/// wrappers, not here.
pub(crate) fn exact_newton_d2h_apply<F: CustomFamily + Sync>(
    family: &F,
    synced_states: &[ParameterBlockState],
    specs: &[ParameterBlockSpec],
    total: usize,
    use_outer_curvature_derivatives: bool,
    scale: f64,
    workspace: Option<&Arc<dyn ExactNewtonJointHessianWorkspace>>,
    u: &Array1<f64>,
    v: &Array1<f64>,
) -> Result<Option<DriftDerivResult>, CustomFamilyError> {
    if use_outer_curvature_derivatives {
        return match family.exact_newton_outer_curvature_second_directional_derivative_with_specs(
            synced_states,
            specs,
            u,
            v,
        )? {
            Some(m) => {
                let mut sym =
                    symmetrized_square_matrix(m, total, "joint exact-newton d2H shape mismatch")?;
                if scale != 1.0 {
                    sym *= scale;
                }
                Ok(Some(DriftDerivResult::Dense(sym)))
            }
            None => Ok(None),
        };
    }

    if let Some(workspace) = workspace
        && let Some(operator) = workspace.second_directional_derivative_operator(u, v)?
    {
        return Ok(Some(scale_drift_deriv_result(
            DriftDerivResult::Operator(operator),
            scale,
        )));
    }

    match family.exact_newton_joint_hessian_second_directional_derivative_with_specs(
        synced_states,
        specs,
        u,
        v,
    )? {
        Some(m) => {
            let mut sym =
                symmetrized_square_matrix(m, total, "joint exact-newton d2H shape mismatch")?;
            if scale != 1.0 {
                sym *= scale;
            }
            Ok(Some(DriftDerivResult::Dense(sym)))
        }
        None => Ok(None),
    }
}

/// Build a closure computing `d²H[u,v]` using exact Newton derivatives on synced states.
pub(crate) fn exact_newton_d2h_closure<'a, F: CustomFamily + Sync>(
    family: &'a F,
    synced_states: Arc<Vec<ParameterBlockState>>,
    specs: &'a [ParameterBlockSpec],
    total: usize,
    use_outer_curvature_derivatives: bool,
    scale: f64,
    workspace: Option<Arc<dyn ExactNewtonJointHessianWorkspace>>,
) -> impl Fn(&Array1<f64>, &Array1<f64>) -> Result<Option<DriftDerivResult>, CustomFamilyError> + Send + Sync + 'a
{
    move |u: &Array1<f64>, v: &Array1<f64>| {
        exact_newton_d2h_apply(
            family,
            synced_states.as_ref(),
            specs,
            total,
            use_outer_curvature_derivatives,
            scale,
            workspace.as_ref(),
            u,
            v,
        )
    }
}

pub(crate) fn exact_newton_d2h_many_closure<'a>(
    scale: f64,
    workspace: Option<Arc<dyn ExactNewtonJointHessianWorkspace>>,
) -> Option<Box<DriftSecondDerivManyFn<'a>>> {
    let workspace = workspace?;
    Some(Box::new(move |pairs: &[(Array1<f64>, Array1<f64>)]| {
        workspace
            .second_directional_derivative_operators(pairs)?
            .into_iter()
            .map(|maybe_operator| {
                Ok(maybe_operator.map(|operator| {
                    scale_drift_deriv_result(DriftDerivResult::Operator(operator), scale)
                }))
            })
            .collect()
    }))
}

pub(crate) fn exact_newton_dh_closure_owned<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: F,
    synced_states: Arc<Vec<ParameterBlockState>>,
    specs: Vec<ParameterBlockSpec>,
    total: usize,
    use_outer_curvature_derivatives: bool,
    scale: f64,
    workspace: Option<Arc<dyn ExactNewtonJointHessianWorkspace>>,
) -> Arc<dyn Fn(&Array1<f64>) -> Result<Option<DriftDerivResult>, CustomFamilyError> + Send + Sync> {
    Arc::new(move |v_k: &Array1<f64>| {
        exact_newton_dh_apply(
            &family,
            synced_states.as_ref(),
            &specs,
            total,
            use_outer_curvature_derivatives,
            scale,
            workspace.as_ref(),
            false,
            v_k,
        )
    })
}

pub(crate) fn exact_newton_dh_many_closure_owned(
    scale: f64,
    workspace: Option<Arc<dyn ExactNewtonJointHessianWorkspace>>,
) -> Option<
    Arc<dyn Fn(&[Array1<f64>]) -> Result<Vec<Option<DriftDerivResult>>, CustomFamilyError> + Send + Sync>,
> {
    let workspace = workspace?;
    Some(Arc::new(move |directions: &[Array1<f64>]| {
        workspace
            .directional_derivative_operators(directions)?
            .into_iter()
            .map(|maybe_operator| {
                Ok(maybe_operator.map(|operator| {
                    scale_drift_deriv_result(DriftDerivResult::Operator(operator), scale)
                }))
            })
            .collect()
    }))
}

pub(crate) fn exact_newton_d2h_closure_owned<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: F,
    synced_states: Arc<Vec<ParameterBlockState>>,
    specs: Vec<ParameterBlockSpec>,
    total: usize,
    use_outer_curvature_derivatives: bool,
    scale: f64,
    workspace: Option<Arc<dyn ExactNewtonJointHessianWorkspace>>,
) -> Arc<dyn Fn(&Array1<f64>, &Array1<f64>) -> Result<Option<DriftDerivResult>, CustomFamilyError> + Send + Sync>
{
    Arc::new(move |u: &Array1<f64>, v: &Array1<f64>| {
        exact_newton_d2h_apply(
            &family,
            synced_states.as_ref(),
            &specs,
            total,
            use_outer_curvature_derivatives,
            scale,
            workspace.as_ref(),
            u,
            v,
        )
    })
}

pub(crate) fn exact_newton_d2h_many_closure_owned(
    scale: f64,
    workspace: Option<Arc<dyn ExactNewtonJointHessianWorkspace>>,
) -> Option<
    Arc<
        dyn Fn(&[(Array1<f64>, Array1<f64>)]) -> Result<Vec<Option<DriftDerivResult>>, CustomFamilyError>
            + Send
            + Sync,
    >,
> {
    let workspace = workspace?;
    Some(Arc::new(move |pairs: &[(Array1<f64>, Array1<f64>)]| {
        workspace
            .second_directional_derivative_operators(pairs)?
            .into_iter()
            .map(|maybe_operator| {
                Ok(maybe_operator.map(|operator| {
                    scale_drift_deriv_result(DriftDerivResult::Operator(operator), scale)
                }))
            })
            .collect()
    }))
}

/// The second-order correction traces from the workspace's row kernels
/// (gam#2922), for the drifts the `scale`d workspace closures above form.
///
/// The correction for `(v_k, v_l, u_kl)` is `D_β H[u_kl] + D²_β H[−v_l, −v_k]`
/// (`joint_second_derivative_correction_result`), so its trace against `F` is
/// the workspace's trace with mode `u_kl` at the direction pair `(v_l, v_k)`:
/// the two sign flips cancel in the bilinear term. The distinct `v` directions
/// are passed once each, so the kernel reads all K(K+1)/2 pairs off one
/// contraction per row. The closure answers `None` when the workspace has no
/// such kernel.
pub(crate) fn exact_newton_second_correction_traces_closure_owned(
    scale: f64,
    workspace: Option<Arc<dyn ExactNewtonJointHessianWorkspace>>,
) -> Option<Arc<DriftSecondCorrectionTracesFn>> {
    let workspace = workspace?;
    Some(Arc::new(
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
            Ok(Some(traces.iter().map(|trace| scale * trace).collect()))
        },
    ))
}

/// The index of `direction` among `distinct`, appending it the first time it
/// is seen. Equality is exact, so a direction repeated across triples is one
/// column of the second-order kernel's direction matrix.
fn distinct_direction_index<'d>(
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
    // completion and the mixed H_Φ drift (`custom_family_outer_jeffreys_hphi_drift_batched`).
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
        add_joint_penalty_to_matrix(&mut penalty, penalty_ranges, s_lambdas, 0.0, None);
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
    // Try the shared scale-aware exact curvature path first.
    if let Some(curvature) = family.exact_newton_outer_curvature(states)? {
        let mut h_joint = symmetrized_square_matrix(
            curvature.hessian,
            total,
            "joint exact-newton Hessian validation in logdet terms (rescaled)",
        )?;
        for (b, s_lambda) in s_lambdas.iter().enumerate() {
            let (start, end) = ranges[b];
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
        return Ok((logdet_h_total, penalty_logdet_s_total));
    }
    let exact_joint_source = if let Some(workspace) = preferred_workspace.as_ref() {
        exact_newton_joint_hessian_source_from_workspace(
            workspace,
            total,
            MaterializationIntent::LogdetFactorization,
            "joint exact-newton operator mismatch in logdet terms",
        )?
    } else {
        None
    };
    if let Some(source) = exact_joint_source {
        // Exact determinant of H + S_λ for operator-backed coefficient Hessians.
        //
        // The REML gradient and Hessian use analytic trace identities such as
        // ∂ log|A(θ)| = tr(A⁻¹ A_θ).  Mixing an approximate determinant with
        // exact traces violates that identity and gives ARC a Hessian for a
        // different objective.  Materializing the coefficient Hessian by
        // canonical-basis HVPs keeps the objective/derivative pair exact.  At
        // large-scale CTN scale `total` is a few hundred, so this is sub-MiB; the
        // materializer below refuses oversized systems before allocation.
        let mut h_joint = materialize_joint_hessian_source(
            &source,
            total,
            "joint exact-newton operator dense logdet materialization",
        )?;
        for (b, s_lambda) in s_lambdas.iter().enumerate() {
            let (start, end) = ranges[b];
            h_joint
                .slice_mut(ndarray::s![start..end, start..end])
                .scaled_add(1.0, s_lambda);
        }
        if let Some(hphi) = logdet_jeffreys_hphi.as_ref() {
            h_joint.scaled_add(1.0, hphi);
        }
        let logdet_h_total = active_face_logdet(
            &h_joint,
            &ranges,
            &s_lambdas,
            active_constraints,
            strict_spd,
            joint_observation_count(states),
            0.0,
        )?;
        return Ok((logdet_h_total, penalty_logdet_s_total));
    }
    // A family that advertises its direct dense joint Hessian builds `total × total`
    // here at every shape, so it is admitted against the memory governor's
    // single-materialization cap first, as an operator source is inside
    // `materialize_joint_hessian_source` (gam#2900).
    if family.has_explicit_joint_hessian() {
        ensure_exact_joint_hessian_dense_budget(total, "joint exact-newton logdet dense Hessian")?;
    }
    // Fallback: try the non-rescaled symmetrized path (for families that
    // don't implement exact_newton_outer_curvature but do provide
    // a plain joint Hessian).
    if let Some(mut h_joint) = exact_newton_joint_hessian_symmetrized(
        family,
        states,
        specs,
        total,
        "joint exact-newton Hessian validation in logdet terms",
    )? {
        for (b, s_lambda) in s_lambdas.iter().enumerate() {
            let (start, end) = ranges[b];
            h_joint
                .slice_mut(ndarray::s![start..end, start..end])
                .scaled_add(1.0, s_lambda);
        }
        if let Some(hphi) = logdet_jeffreys_hphi.as_ref() {
            h_joint.scaled_add(1.0, hphi);
        }
        let logdet_h_total = active_face_logdet(
            &h_joint,
            &ranges,
            &s_lambdas,
            active_constraints,
            strict_spd,
            joint_observation_count(states),
            0.0,
        )?;
        return Ok((logdet_h_total, penalty_logdet_s_total));
    }

    let eval = family.evaluate(states)?;
    if eval.blockworking_sets.len() != specs.len() {
        return Err(CustomFamilyError::DimensionMismatch { reason: format!(
            "family returned {} block working sets, expected {}",
            eval.blockworking_sets.len(),
            specs.len()
        ) });
    }

    let mut logdet_h_total = 0.0;
    let mut active_face_hessian = active_constraints
        .is_some()
        .then(|| Array2::<f64>::zeros((total, total)));
    let logdet_s_total = penalty_logdet_s_total;
    for b in 0..specs.len() {
        let spec = &specs[b];
        let work = &eval.blockworking_sets[b];
        let p = spec.design.ncols();
        let xtwx = match work {
            BlockWorkingSet::Diagonal {
                working_response: _,
                working_weights,
            }
            | BlockWorkingSet::NaturalDiagonal {
                observed_curvature: working_weights,
                ..
            } => with_block_geometry(family, states, spec, b, |x_dyn, _| {
                let w = certify_finite_working_weights(working_weights)?;
                let (xtwx, _) = weighted_normal_equations(x_dyn, w, None)?;
                Ok(xtwx)
            })?,
            BlockWorkingSet::ExactNewton {
                gradient: _,
                hessian,
            } => {
                if hessian.nrows() != p || hessian.ncols() != p {
                    return Err(CustomFamilyError::DimensionMismatch { reason: format!(
                        "block {b} exact-newton Hessian shape mismatch: got {}x{}, expected {}x{}",
                        hessian.nrows(),
                        hessian.ncols(),
                        p,
                        p
                    ) });
                }
                hessian.to_dense()
            }
        };

        let s_lambda = &s_lambdas[b];

        let mut h = xtwx;
        h += s_lambda;
        if let Some(h_joint) = active_face_hessian.as_mut() {
            let (start, end) = ranges[b];
            h_joint
                .slice_mut(ndarray::s![start..end, start..end])
                .assign(&h);
        } else {
            logdet_h_total += active_face_logdet(
                &h,
                &[(0, p)],
                std::slice::from_ref(s_lambda),
                None,
                strict_spd,
                joint_observation_count(states),
                0.0,
            )?;
        }
    }
    if let Some(h_joint) = active_face_hessian {
        logdet_h_total = active_face_logdet(
            &h_joint,
            &ranges,
            &s_lambdas,
            active_constraints,
            strict_spd,
            joint_observation_count(states),
            0.0,
        )?;
    }
    Ok((logdet_h_total, logdet_s_total))
}

/// Snapshot of a single block's eta for line-search rollback.
///
/// Created from a specific block's state; can only restore to or update
/// that same block.  There is no shared buffer across blocks, so
/// cross-block length confusion is structurally impossible.
pub(crate) struct BlockEtaCheckpoint {
    pub(crate) saved: Array1<f64>,
}

impl BlockEtaCheckpoint {
    /// Capture the current eta of `state`.
    pub(crate) fn capture(state: &ParameterBlockState) -> Self {
        Self {
            saved: state.eta.clone(),
        }
    }

    /// Capture into a pre-allocated buffer, returning the filled checkpoint.
    /// The buffer is taken (O(1) move) and filled with eta's data (O(n) copy).
    pub(crate) fn capture_reuse(state: &ParameterBlockState, buf: &mut Array1<f64>) -> Self {
        if buf.len() == state.eta.len() {
            buf.assign(&state.eta);
            Self {
                saved: std::mem::take(buf),
            }
        } else {
            Self::capture(state)
        }
    }

    /// Return the internal buffer for recycling.
    pub(crate) fn into_buffer(self) -> Array1<f64> {
        self.saved
    }

    /// Restore: `state.eta = saved`.
    pub(crate) fn restore_eta(&self, state: &mut ParameterBlockState) {
        state.eta.assign(&self.saved);
    }

    /// Incremental update: `state.eta = saved + alpha * direction`.
    pub(crate) fn restore_eta_with_step(
        &self,
        state: &mut ParameterBlockState,
        alpha: f64,
        direction: &Array1<f64>,
    ) {
        // In-place: eta = eta_backup + alpha * xd (zero allocations).
        state.eta.assign(&self.saved);
        state.eta.scaled_add(alpha, direction);
    }
}

/// Classification of which branch of the trust-region radius policy
/// fired on a single update — surfaced in cycle logs so it is possible
/// to tell at a glance whether the inner solver is being throttled by
/// the TR (e.g., `RejectFloor`/`ShrinkOnRejection`) or, conversely,
/// whether the step is sitting well inside the region (`HoldInside`)
/// so the slow convergence is NOT a TR-policy issue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum JointTrustRegionDecision {
    /// `rho > 0.75`, `step_norm >= 0.99 * old_radius`, AND the model-predicted
    /// decrease exceeds the objective tolerance — model is good, the step is
    /// at the TR boundary, and the constrained decrease is resolvable, so
    /// doubling reflects a real constraint that was just lifted.
    GrowAtBoundary,
    /// `rho > 0.75`, but either the step is well inside the region or its
    /// boundary-model decrease is below objective resolution; radius held
    /// because there is no evidence the TR constrained useful progress. When
    /// the inner is converging linearly and this branch fires every cycle, the
    /// TR is NOT the bottleneck — Newton is finding short or unresolved steps
    /// for a reason unrelated to the trust radius.
    HoldInside,
    /// `0.25 <= rho <= 0.75` (moderate model fidelity) — radius held.
    HoldModerate,
    /// `eta_accept = 0.1 < rho < 0.25`: step accepted, but the model was only
    /// marginally faithful beyond the evaluation band. Radius shrunk to a
    /// quarter to be more conservative next cycle.
    ShrinkOnMarginalAccept,
    /// Step rejected — radius shrunk and capped at half the proposed
    /// step norm so a re-proposal is constrained inside the rejected
    /// region.
    ShrinkOnRejection,
    /// Radius was already at the floor before this update.  Persistent
    /// `RejectFloor` is the unambiguous signal of a degenerate ρ region.
    RejectFloor,
}

impl JointTrustRegionDecision {
    pub(crate) fn label(&self) -> &'static str {
        match self {
            Self::GrowAtBoundary => "grow_at_boundary",
            Self::HoldInside => "hold_inside",
            Self::HoldModerate => "hold_moderate",
            Self::ShrinkOnMarginalAccept => "shrink_marginal_accept",
            Self::ShrinkOnRejection => "shrink_reject",
            Self::RejectFloor => "reject_floor",
        }
    }

    /// Map the shared [`opt::TrustRegionDecision`] onto this crate's
    /// telemetry enum. The two enums are variant-for-variant identical
    /// (the shared controller was defined to be a faithful superset), so
    /// the cycle-log labels are byte-identical to the pre-migration ones.
    fn from_opt(decision: opt::TrustRegionDecision) -> Self {
        match decision {
            opt::TrustRegionDecision::GrowAtBoundary => Self::GrowAtBoundary,
            opt::TrustRegionDecision::HoldInside => Self::HoldInside,
            opt::TrustRegionDecision::HoldModerate => Self::HoldModerate,
            opt::TrustRegionDecision::ShrinkOnMarginalAccept => Self::ShrinkOnMarginalAccept,
            opt::TrustRegionDecision::ShrinkOnRejection => Self::ShrinkOnRejection,
            opt::TrustRegionDecision::RejectFloor => Self::RejectFloor,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct JointTrustRegionUpdate {
    pub(crate) rho: f64,
    pub(crate) radius: f64,
    pub(crate) accepted: bool,
    pub(crate) decision: JointTrustRegionDecision,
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

pub(crate) fn update_joint_trust_region_radius(
    old_radius: f64,
    step_norm: f64,
    actual_reduction: f64,
    predicted_reduction: f64,
    reduction_along_ray: f64,
    objective_tol: f64,
    measured_resolution: f64,
    evaluation_roundoff_ceiling: f64,
    residual_above_tolerance: bool,
) -> JointTrustRegionUpdate {
    // Trust-region radius control, delegated to the shared
    // `opt::TrustRegionPolicy::noise_tolerant` controller: the step is judged
    // on Sun and Nocedal's noise-tolerant ratio (2023, Algorithm 1)
    //
    //     rho = (actual + r·ε_f) / (predicted + r·ε_f),   r = 2/(1 − eta_expand) = 8,
    //
    // with `ε_f` the evaluation band of `joint_objective_evaluation_band`
    // (gam#3240). The realized reduction is a difference of two evaluations,
    // so it is off from the noise-free one by at most `2ε_f`; a model that is
    // exact to within that has `|rho − 1| ≤ 2ε_f/(predicted + 8ε_f) < 1/4`, so
    // it is accepted and never shrunk for rounding, at every scale of
    // prediction. A prediction the band resolves that realizes nothing has
    // `rho ≈ 0 < eta_accept = 0.1` and is rejected. A model that predicts an
    // ascent beyond what the band excuses (`predicted ≤ −8ε_f`) forms no ratio
    // (`rho = −∞`) and is rejected; a prediction that is non-positive only at
    // rounding — the step-floor polish of `fit_exact_joint`, whose `rhs·δ` and
    // `½δᵀHδ` cancel — keeps a positive denominator and is judged on what it
    // realized. The `×0.25` shrink
    // capped at `0.5·step_norm` on rejection, the `×2` grow at a boundary that
    // constrains a model-resolvable decrease, the `[1e-12, 1e6]` clamp and the
    // `RejectFloor` promotion are the controller's.
    //
    // THE BAND REPLACES TWO WORKAROUNDS. The controller used to divide
    // `actual/predicted` and guard it with a relative `|F|·1e-14` floor that
    // forced `rho = 1` inside it, and this function carried a second override
    // (gam#2637) that turned the controller's `predicted <= floor` rejection
    // back into an accept when the realized decrease cleared the floor and the
    // evaluation's ceiling (gam#2977 S2). Both were ways of saying "a ratio of
    // rounding to a promise is not evidence about the region"; the band says it
    // in the ratio itself, from the evaluation's own arithmetic. The measured
    // cases they were written for:
    //
    //   * gam#2637 (`binomial_location_scale_engine_matches_reference_flow`,
    //     cycle 8): realized `+2.090e-9` against a prediction of `+2.944e-13`
    //     was rejected three times running and the radius went `1 → 4.4e-8`.
    //     With the band the ratio is `(a + 8ε_f)/(p + 8ε_f) ≥ 1`: very
    //     successful, taken, and held or grown by the boundary rule below.
    //   * gam#2977 S2 (gnomon#2370): a realized `+2.33e-11` inside a ceiling of
    //     `2.64e-11` was taken as a decrease by the override, after a ladder of
    //     noise-decided shrinks had already put the radius at `1.16e-10`. With
    //     the band none of that ladder's rounding-level attempts is a rejection,
    //     so there are no noise-decided shrinks for the accept to leave standing.
    //
    // Geometry alone is not evidence for growth: when `reduction_along_ray <=
    // objective_tol`, the quadratic model says no larger step in this direction
    // would buy a decrease above the solver's own objective resolution, and
    // where the model is not certified convex that reading is
    // `predicted_reduction`, the constrained step's own. Treating such a chord
    // as a useful boundary hit doubled the next chord and made
    // transformation-normal walk away from its best iterate (gam#2600).
    //
    // DO NOT REPLACE `objective_tol` WITH THE ROUND-OFF FLOOR. It is the
    // obvious-looking repair and it is measurably wrong (gam#2600).
    //
    // The reading that motivates it is that `objective_tol` is a CONVERGENCE
    // tolerance (`inner_tol·(1+|f|)`) sitting eight orders above the
    // `|f|·1e-14` resolution floor, so it disables growth for the whole
    // endgame of any converging solve — which is true, and is exactly what it
    // is for. It is not a resolution test. It is convergence-aware damping:
    // once the model cannot predict a decrease the solver would call
    // significant, enlarging the region cannot be justified BY THE MODEL, and
    // the step is free to wander a flat plateau instead.
    //
    // Measured both ways on the wine arm's endgame, same tree, same fixture.
    // Held (this line), the tail is smooth and monotone —
    //
    //     |delta|inf  4.96e-1 -> 3.96e-1     resid  1.18e-1 -> 5.92e-2
    //
    // — contracting at `0.98/cycle`. With growth gated on
    // `actual_reduction > |f|·1e-14` instead, the same tail becomes
    //
    //     |delta|inf  8.1e-1, 1.6, 3.1, 1.4, 2.8
    //     resid       6.9e-2, 7.9e-1, 2.8, 4.1e-1, 2.1
    //
    // — every step still accepted first try with a good gain ratio, the
    // objective still monotone, and the residual oscillating over two orders.
    // The terminal residual on the arm that had been converging went
    // `6.13e-2 -> 5.755e-1` and its trend flipped from contracting to
    // diverging. Growth is not what this endgame is short of.
    //
    // What it IS short of is recorded with the measurement: the reduced-face
    // step is on the trust boundary EVERY cycle from 34 on
    // (`path=regularized-newton`) because the Hessian is indefinite there, so
    // the iterate inches down a negative-curvature direction at a frozen
    // radius and converges linearly. That is a landscape problem, not a
    // controller one, and neither side of this predicate fixes it.
    // ... AND `objective_tol` STOPS BEING AN APPLICABLE STANDARD ONCE THE
    // OBJECTIVE STOPS BEING READABLE (gam#2612).
    //
    // Everything above is right about what `objective_tol` is for. It is
    // convergence-aware damping against the OBJECTIVE, and the inner solve does
    // not certify on the objective — it certifies on the stationarity residual.
    // While the two agree about where the solve is, damping on one governs the
    // other. They stop agreeing exactly where a single evaluation of `F`
    // carries more rounding than the model's whole predicted decrease: there,
    // `predicted_reduction <= objective_tol` is not "the model has run out of
    // useful descent", it is "the objective has run out of digits", and it
    // holds for every remaining cycle no matter how far the residual still is
    // from its own target.
    //
    // Measured on the penguins witness with the measurement in place and this
    // clause absent: the ratchet is gone and every cycle accepts (`rho = 1`,
    // `hold_inside`), but the radius that the ratchet already collapsed can
    // never grow back — `pred = 3.2e-12` against an `objective_tol` four
    // decades above it — so the Newton proposal `|prop|inf = 1.365e-4` is
    // served in `|d|inf = 1.9e-6` slices, a 70x truncation, and the residual
    // contracts at ~0.95/cycle instead of squaring: `3.57e-6` to `3.72e-7`
    // over 140 cycles and then flat, terminating on the cycle budget. The
    // penguins armed refit showed the same fixed point held for 167 cycles
    // (`r = 1.463e-6`, `|prop|∞ = 8.961e-5` served in `|δ|∞ = 6.023e-8`
    // slices).
    //
    // So in that regime the boundary IS the binding constraint and growth is
    // justified by the criterion the solve is actually judged on: the step sits
    // on the boundary, the model predicts a genuine decrease no larger than one
    // evaluation's band, and the residual is still above its tolerance. All
    // three are required, and the controller grows only on a very successful
    // ratio. "Unreadable" is read against the same band the ratio carries, so a
    // prediction the arithmetic can resolve is judged by `objective_tol` and the
    // gam#2600 / wine-arm behaviour above is unchanged. The growth is
    // self-limiting: once the region is large enough for the Newton step to be
    // interior, the step is no longer on the boundary and this stops.
    let objective_band =
        joint_objective_evaluation_band(measured_resolution, evaluation_roundoff_ceiling);
    let objective_unreadable_at_this_step = objective_band > 0.0
        && predicted_reduction > 0.0
        && predicted_reduction <= objective_band
        && residual_above_tolerance;
    // ... AND THE STANDARD IS READ ON THE RAY, NOT ON THE CHORD (gam#2714).
    //
    // `predicted_reduction` is the decrease at the step the region ALLOWED. On
    // the boundary that step is the proposal cut to the radius, so its
    // prediction shrinks with the radius, and "predicts less than
    // `objective_tol` ⇒ do not grow" becomes "the radius is small ⇒ keep it
    // small": a fixed point, entered once and then held for every remaining
    // cycle while the gain ratio sits at one. The question the gam#2600
    // damping asks is whether a LARGER region would let the model predict a
    // decrease the solver calls significant, and that is `reduction_along_ray`
    // — the model's decrease at its own minimum along the step's direction
    // ([`joint_quadratic_reduction_along_ray`]). It is never below
    // `predicted_reduction`, so this only ever lets a step grow that the old
    // test held. Callers pass it only where the model is known convex, where
    // the minimum exists and bounds what any radius could buy along that ray;
    // everywhere else they pass `predicted_reduction` and the wine-arm
    // behaviour above, measured on an indefinite Hessian, is byte-identical.
    let hit_boundary = joint_block_step_hit_trust_boundary(step_norm, old_radius)
        && (reduction_along_ray > objective_tol || objective_unreadable_at_this_step);
    let policy = opt::TrustRegionPolicy::noise_tolerant(
        JOINT_TRUST_RADIUS_FLOOR,
        JOINT_TRUST_RADIUS_CEILING,
        objective_band,
    );
    let step = policy.update(
        old_radius,
        step_norm,
        hit_boundary,
        actual_reduction,
        predicted_reduction,
    );
    JointTrustRegionUpdate {
        rho: step.rho,
        radius: step.new_radius,
        accepted: step.accepted,
        decision: JointTrustRegionDecision::from_opt(step.decision),
    }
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
/// Three sites currently model this quantity and all three model it as a
/// multiple of `|F|`: the shared trust controller's relative noise floor, the
/// [`joint_objective_roundoff_slack`] accept band, and the `objective_tol`
/// convergence scale. When the true resolution is four orders above `ε|F|`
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

/// Did a step of length `step_norm` reach the boundary of a trust region of
/// radius `radius`?
///
/// **The two arguments must be measured in the same norm.** That is not a
/// style note: the joint solve carries TWO trust constraints — one D-metric
/// ball on the whole step (`WhitenedHessianSpectrum::trust_region_step`, which
/// scales `‖δ‖_D` to `max_b R_b`) and one box per coefficient block — and the
/// per-block norms of a jointly-scaled step are `‖δ_b‖ = ‖δ‖/√K` when `K`
/// blocks carry comparable step mass. Asking this question with a per-block
/// norm and a joint radius therefore answers `false` on a step that is EXACTLY
/// on the joint sphere, for every `K ≥ 2`, and the trust region becomes a
/// one-way ratchet: it shrinks on rejection and can never grow back
/// (gam#2612 — measured on the penguins witness, 4427 accepted attempts at a
/// held radius, of which ZERO ever reached `0.99` and 1295 sat in the
/// `[0.70, 0.99)` band that `1/√2` puts a two-block boundary step into).
pub(crate) fn joint_block_step_hit_trust_boundary(step_norm: f64, radius: f64) -> bool {
    step_norm.is_finite() && radius > 0.0 && step_norm >= 0.99 * radius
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
/// The smallest Newton decrement that promises a correction the returned state
/// can act on, one per mode set (#2977).
///
/// A decrement settles when it is within the rounding its own inputs carry
/// ([`whitened_spectrum::WhitenedHessianSpectrum::decrement_rounding_bands`]),
/// so that it is indistinguishable from zero, or within the change one
/// evaluation of the objective resolves, so that no trust region can referee the
/// correction (#2695). Each mode set has its own band: the weakly identified
/// modes' small curvatures magnify their inputs' rounding, and a band shared with
/// the identified modes would loosen those by it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct DecrementResolution {
    /// The resolution of the decrement over the identified modes.
    pub(crate) identified: f64,
    /// The resolution of the decrement over the weakly identified modes.
    pub(crate) weakly_identified: f64,
}

impl DecrementResolution {
    /// Each band raised to `objective_resolution`, the change one evaluation of
    /// the objective resolves at the returned state: a correction whose promised
    /// decrease one evaluation cannot resolve is no correction the trust region
    /// can referee (#2695).
    pub(crate) fn with_objective_resolution(self, objective_resolution: f64) -> Self {
        let floor = if objective_resolution.is_finite() { objective_resolution.max(0.0) } else { 0.0 };
        Self {
            identified: self.identified.max(floor),
            weakly_identified: self.weakly_identified.max(floor),
        }
    }
}


/// Relative rank tolerance applied to `|λ|/λ_max` when counting the
/// nullity of `H_pen`. Matches the threshold the surrounding REML
/// penalty-rank machinery uses for "structurally zero".
pub(crate) const KKT_REFUSAL_RANK_TOL: f64 = 1e-10;

/// Machine-resolution floor for an eigenvalue of a `dimension`-wide symmetric
/// Hessian whose largest absolute eigenvalue is `lambda_max_abs`.
///
/// This is the single rank boundary shared by the exact joint-Newton step and
/// every range-space convergence projection. A mode above this floor carries
/// numerically resolvable curvature and must remain in the step and in the KKT
/// residual, even when a much wider conditioning diagnostic such as
/// [`KKT_REFUSAL_RANK_TOL`] would label it near-singular.
///
/// # Which curvature law this is (#2690)
///
/// `H_pen` is assembled ANALYTICALLY, so the applicable law is Weyl's: the
/// resolution of an eigenvalue is `‖δH‖₂`, the matrix's own error, with no
/// propagation constant. `‖H‖₂·√n·ε` is this site's measurement of that
/// `‖δH‖₂` — the backward error of a symmetric eigensolve on an `n`-wide
/// matrix. It is stated through
/// [`gam_linalg::curvature_resolution::CurvatureResolution::analytic_weyl`] so
/// the law is recorded at the construction site and cannot be confused with the
/// **finite-difference** law `(2/√3)·√(ε_f·M₄)`, which governs a curvature
/// differenced from criterion VALUES and is orders larger on the same problem.
/// `ε_f` does not enter here at all.
pub(crate) fn joint_hessian_numerical_eigenvalue_floor(
    lambda_max_abs: f64,
    dimension: usize,
) -> f64 {
    let backward_error = lambda_max_abs * (dimension as f64).sqrt() * f64::EPSILON;
    // A non-finite `lambda_max_abs` cannot carry a resolution; propagating NaN
    // is what the bare arithmetic already did, and a floor that silently became
    // zero would admit every direction.
    gam_linalg::curvature_resolution::CurvatureResolution::analytic_weyl(backward_error)
        .map_or(f64::NAN, |resolution| resolution.resolution())
}

#[derive(Clone, Debug)]
pub(crate) struct JointSpectralNewtonStep {
    pub(crate) delta: Array1<f64>,
    /// Moré–Sorensen multiplier `λ` in `(H + λD)δ = rhs`.
    ///
    /// `Some(0)` is the interior exact-Newton solution, `Some(λ>0)` is a
    /// trust-boundary solution, and `None` is the explicit no-trust-region
    /// reflected fallback. Constrained reduced-face callers consume this to
    /// build the same shifted convex model before resolving inactive blockers.
    pub(crate) trust_region_shift: Option<f64>,
    /// Whether the trust-region solution required the singular hard-case
    /// component in the minimum eigenspace.
    pub(crate) trust_region_hard_case: bool,
    /// The curvature below which the solver treats negative curvature as
    /// unresolvable ([`WhitenedHessianSpectrum::negative_curvature_fill_bar`]).
    /// When the hard case declines to fill along such a pole, the step is the
    /// minimum-norm base at `λ = −γ_min`: inside the ball, with a shift no larger
    /// than this. A shift at or below it is a within-resolution convexification,
    /// not a boundary multiplier.
    pub(crate) trust_region_curvature_resolution: f64,
    pub(crate) range_rhs_inf: f64,
    pub(crate) null_rhs_inf: f64,
    pub(crate) lambda_max_abs: f64,
    pub(crate) lambda_min_positive: f64,
    pub(crate) nullity: usize,
    pub(crate) rank_tol: f64,
    /// Number of eigen-directions whose curvature was negative (beyond the
    /// rank cutoff) and was reflected to `|λ|` to form a modified-Newton
    /// descent step. Zero for a genuinely positive-semidefinite model.
    pub(crate) reflected_negative_modes: usize,
    /// Most negative eigenvalue encountered (≤ 0); `0.0` when the model was
    /// positive-semidefinite within the rank cutoff.
    pub(crate) most_negative_eigenvalue: f64,
}

/// Production home for the exact trust-region engine ([`WhitenedHessianSpectrum`]),
/// wired into the unconstrained dense-spectral joint-Newton step in
/// `inner_blockwise_fit` (gam#979). Kept in its own module so the engine's
/// helpers stay namespaced; the parent reaches it via `whitened_spectrum::`.
pub(crate) mod whitened_spectrum {
    use super::super::*;

    /// Eigendecomposition of the metric-whitened penalized Hessian, retained so
    /// every trust-radius shrink within one Newton cycle re-solves the
    /// trust-region subproblem from the SAME `O(p³)` factorization at `O(p)` cost.
    ///
    /// # Why this exists (gam#979)
    ///
    /// The coupled marginal↔slope inner Newton needs ONE globalization, not a
    /// stack of approximations. Historically the joint step was a *modified-Newton*
    /// (reflect indefinite eigenvalues to `|λ|`) wrapped in a *heuristically gated*
    /// multiplicative Marquardt damping (engaged on `nullity>0`, or condition number
    /// over a threshold, or after N non-improving cycles) and then a *dogleg* between
    /// that step and the Cauchy point, truncated to per-block step-norm trust radii.
    /// Each piece approximates a different facet of the one exact object below, and
    /// each had to be gated so it would not re-break the case another piece was added
    /// for (#826 vs #808 vs #733/#734 vs #787). When none of the gates matched the
    /// operating point — well-conditioned `H_pen`, yet a coupled near-aliased
    /// direction with a huge raw Newton component — the truncated direction made only
    /// Cauchy-sized progress, the gain ratio never justified growing the radius, and
    /// the residual crawled for hundreds of cycles (the #979 "phantom multiplier"
    /// grind / survival hang).
    ///
    /// [`Self::trust_region_step`] replaces all of that with the *exact* solution of
    /// the trust-region subproblem
    ///   minimize  `−rhsᵀδ + ½ δᵀ H_pen δ`   subject to  `‖δ‖_D ≤ r`,
    /// via the Moré–Sorensen characterization: the minimizer is `δ(λ) = (H_pen +
    /// λD)⁻¹ rhs` for the unique `λ ≥ max(0, −γ_min)` with `‖δ(λ)‖_D = r` (or `λ = 0`
    /// when the Newton step is interior and `H_pen ≻ 0`). Working in the `D`-metric
    /// generalized eigenbasis this is a scalar secular equation in `λ`, solved by a
    /// safeguarded Newton iteration on the already-computed spectrum. Properties that
    /// make it the right object:
    ///   * indefiniteness is handled exactly (`λ ≥ −γ_min` makes `H_pen+λD ⪰ 0` on
    ///     the boundary — no reflection heuristic, no negative-curvature special case
    ///     other than the rigorous hard case);
    ///   * the damping `λ` is determined by the trust radius, not by nullity /
    ///     condition / stall gates — those gates disappear;
    ///   * it self-vanishes: at the KKT fixed point `rhs → 0 ⇒ δ → 0`, and once the
    ///     iterate is in a region where `H_pen ≻ 0` the Newton step goes interior so
    ///     `λ = 0` and convergence is quadratic — the converged β, the KKT
    ///     certificate, and the REML/LAML the residual feeds are byte-identical to an
    ///     undamped exact-Newton solve;
    ///   * it is affine covariant in the `D` metric, so blocks at wildly different
    ///     curvature scales (the penalty `λ ~ e²⁴` modes vs the `XᵀWX` likelihood
    ///     modes at an oversmoothed seed) are damped uniformly by `1/(γ_k+λ)` — the
    ///     scale-invariance the per-block radii and the multiplicative-Marquardt form
    ///     were each hand-built to approximate.
    ///
    /// The genuine penalty null space (`|γ_k| ≤ null_cutoff`) is still projected out
    /// (the gam#553 Moore–Penrose range restriction): an unidentified gauge direction
    /// carries no finite Newton step and is left unchanged, its stationarity-residual
    /// component reported via [`JointSpectralNewtonStep::null_rhs_inf`].
    pub(crate) struct WhitenedHessianSpectrum {
        /// Generalized eigenvalues `γ_k` of `(H_pen, D)` = eigenvalues of the
        /// whitened matrix `A = D^{-1/2} H_pen D^{-1/2}`.
        pub(crate) gamma: Array1<f64>,
        /// Whitened eigenvectors `v_k` (columns) of `A`.
        pub(crate) evecs: Array2<f64>,
        /// rhs in the whitened eigenbasis: `c_k = v_kᵀ D^{-1/2} rhs`.
        pub(crate) c: Array1<f64>,
        /// `D^{-1/2}` diagonal, mapping a whitened step `η` back to `δ = D^{-1/2} η`.
        pub(crate) d_inv_sqrt: Array1<f64>,
        /// `max_k |γ_k|` (the curvature scale; `D`-whitened).
        pub(crate) lambda_max_abs: f64,
        /// Curvature magnitude at/below which a direction is treated as
        /// numerically unidentified for the CONVERGENCE CERTIFICATE and the
        /// gauge diagnostics (`newton_decrement`):
        /// `null_cutoff = max(rank_tol·λ_max, numerical_floor)`.
        pub(crate) null_cutoff: f64,
        /// Machine-rank floor `λ_max·√p·ε` — the curvature magnitude at/below
        /// which a direction carries NO resolvable curvature (pure numerical
        /// null). This is the threshold the STEP drops at (gam#979/#1449): the
        /// modified-Newton step resolves every mode above it, including the
        /// weakly-identified band `numerical_floor < |γ| ≤ null_cutoff` that
        /// `null_cutoff` (inflated by an over-selected penalty λ_max) would
        /// otherwise swallow — the drop that deadlocked the coupled solve
        /// against the `weakly_identified_decrement` certificate. Keeping the
        /// step floor at the machine-rank cutoff while the certificate keeps
        /// `null_cutoff` closes that step/cert gap without chasing a genuine
        /// numerical-null direction (which stays below this floor).
        pub(crate) numerical_floor: f64,
    }

    impl WhitenedHessianSpectrum {
        /// Eigendecompose the `D`-whitened penalized Hessian once. `metric_diag`
        /// supplies the positive trust-region metric `D` (each entry is passed
        /// through [`positive_joint_diagonal_entry`] at the metric's own
        /// resolution floor, so a non-positive curvature estimate becomes the
        /// smallest scale that metric resolves). `rank_tol` is the relative
        /// near-singularity cutoff; the genuine numerical-rank floor is derived from
        /// the whitened spectrum exactly as the legacy spectral solve did.
        pub(crate) fn decompose(
            h_pen: &Array2<f64>,
            rhs: &Array1<f64>,
            metric_diag: &Array1<f64>,
            rank_tol: f64,
        ) -> Result<Self, CustomFamilyError> {
            let p = h_pen.nrows();
            if h_pen.ncols() != p || rhs.len() != p || metric_diag.len() != p {
                return Err(CustomFamilyError::trial_point(format!(
                    "whitened trust-region decomposition dimension mismatch: H={}x{}, rhs={}, metric={}",
                    h_pen.nrows(),
                    h_pen.ncols(),
                    rhs.len(),
                    metric_diag.len()
                )));
            }
            let floor = crate::covariance::joint_metric_resolution_floor(metric_diag.view());
            let d_inv_sqrt = Array1::from_iter(
                metric_diag
                    .iter()
                    .map(|w| 1.0 / positive_joint_diagonal_entry(*w, floor).sqrt()),
            );
            // A = D^{-1/2} H D^{-1/2}; symmetric since H is symmetric and D
            // diagonal. This runs once per joint-Newton cycle on a ~p²-element
            // matrix (p up to ~382 on the coupled multinomial / survival
            // marginal-slope inner, gam#1082), so it is on the per-cycle hot
            // path alongside the O(p³) eigh below. The prior code was a serial
            // `for i,j in 0..p` double loop followed by a full
            // `symmetrize_dense_in_place` sweep. Two math-identical wins:
            //   1. `A` is exactly symmetric because `H` is symmetric and `D`
            //      diagonal, so row `i` of `A` equals `d_inv_sqrt[i] · (h_pen
            //      row i) ⊙ d_inv_sqrt`. Filling each row from that closed form
            //      yields a fully symmetric matrix with NO separate
            //      `symmetrize_dense_in_place` pass (drops a whole O(p²) sweep
            //      while keeping both triangles consistent, which the rare
            //      `FaerEigh::eigh` repair branch — it averages `[i,j]`/`[j,i]`
            //      — relies on).
            //   2. Rows are independent and own disjoint output slices, so we
            //      fan the fill across the Rayon pool (the same pool faer's eigh
            //      uses) via `outer_iter_mut().into_par_iter()`. No unsafe, no
            //      cross-row writes. The eigh dominates, but this assembly was
            //      otherwise a purely serial bounds-checked scalar loop.
            let mut a = Array2::<f64>::zeros((p, p));
            {
                use rayon::iter::{
                    IndexedParallelIterator, IntoParallelIterator, ParallelIterator,
                };
                let d = d_inv_sqrt.as_slice().expect("contiguous d_inv_sqrt");
                a.outer_iter_mut()
                    .into_par_iter()
                    .enumerate()
                    .for_each(|(i, mut a_row)| {
                        let di = d[i];
                        let h_row = h_pen.row(i);
                        let out = a_row.as_slice_mut().expect("contiguous A row");
                        for (j, out_j) in out.iter_mut().enumerate() {
                            *out_j = h_row[j] * di * d[j];
                        }
                    });
            }
            let (gamma, evecs) = FaerEigh::eigh(&a, Side::Lower)
                .map_err(|e| CustomFamilyError::trial_point(format!("whitened trust-region eigendecomposition failed: {e}")))?;
            // c = Vᵀ (D^{-1/2} rhs).
            let whitened_rhs = &d_inv_sqrt * rhs;
            let c = evecs.t().dot(&whitened_rhs);
            let lambda_max_abs = gamma.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            let numerical_floor = joint_hessian_numerical_eigenvalue_floor(lambda_max_abs, p);
            let rank_cutoff = rank_tol * lambda_max_abs;
            let null_cutoff = rank_cutoff.max(numerical_floor);
            // gam#979 diagnostic (WARN survives the default INFO filter that
            // hides passing-test stdout). Fires ONLY when a mode lands in the
            // weakly-identified band `numerical_floor < |γ| ≤ null_cutoff` — i.e.
            // a direction with condition number > 1/rank_tol (=1e10) relative to
            // λ_max, the ill-conditioned signature of the #979 step/cert
            // deadlock (an over-selected penalty inflating `rank_tol·λ_max` until
            // it swallows a real mode). Well-conditioned solves have an empty
            // band and stay silent. The step now RESOLVES this band (the fix),
            // so the line surfaces the inflated λ_max the deadlock hinged on.
            let band_modes = gamma
                .iter()
                .filter(|g| g.abs() > numerical_floor && g.abs() <= null_cutoff)
                .count();
            if band_modes > 0 {
                let cert_null_modes = gamma.iter().filter(|g| g.abs() <= null_cutoff).count();
                log::debug!(
                    "[joint-newton spectrum gam#979] λ_max={:.6e} null_cutoff={:.6e} numerical_floor={:.6e} band_modes={} cert_null_modes={} (band now resolved by the step; cert still classifies on null_cutoff)",
                    lambda_max_abs,
                    null_cutoff,
                    numerical_floor,
                    band_modes,
                    cert_null_modes,
                );
            }
            Ok(Self {
                gamma,
                evecs,
                c,
                d_inv_sqrt,
                lambda_max_abs,
                null_cutoff,
                numerical_floor,
            })
        }

        /// Whether the penalized coefficient objective has a numerically
        /// resolvable direction of negative curvature at the current iterate.
        ///
        /// First-order stationarity is not a mode certificate for a nonconvex
        /// custom family. In particular, CTN's squared SCOP shape chart has
        /// finite stationary hyperplanes at `gamma_k = 0`; the score vanishes
        /// there while the exact Hessian can be strictly indefinite. Keep the
        /// threshold identical to the trust-region step's numerical-rank
        /// threshold so every direction that blocks convergence is also one the
        /// Moré–Sorensen hard-case step can resolve.
        pub(crate) fn has_resolvable_negative_curvature(&self) -> bool {
            self.gamma
                .iter()
                .any(|&value| value < -self.numerical_floor)
        }

        /// Whether the hard-case escape along a negative direction could lower
        /// the objective by more than `resolution` within a trust step of
        /// `radius`, both in the D-metric this spectrum is whitened in.
        ///
        /// [`Self::has_resolvable_negative_curvature`] names a direction the
        /// EIGENSOLVER resolves; this names one the OBJECTIVE resolves. The
        /// quadratic model's decrease to the boundary along a whitened
        /// eigen-direction with curvature `γ < 0` and gradient component `c` is
        /// `½|γ|r² + |c|r`. When that is below the objective's resolution the
        /// escape the certificate defers to cannot produce a change the accept
        /// test can read, so deferring is not a decision but a loop: on the
        /// #2765 recovery fixture 58,258 of 63,646 cycles were that deferral,
        /// each followed by an accepted escape that changed nothing readable.
        pub(crate) fn negative_curvature_escape_is_resolvable(
            &self,
            radius: f64,
            resolution: f64,
        ) -> bool {
            if !(radius > 0.0) || !radius.is_finite() {
                return false;
            }
            let floor = resolution.max(0.0);
            self.gamma
                .iter()
                .zip(self.c.iter())
                .filter(|(gamma, _)| **gamma < -self.numerical_floor)
                .any(|(gamma, c)| 0.5 * (-*gamma) * radius * radius + c.abs() * radius > floor)
        }

        /// Median `|γ_k|` over the identified modes — a spectrum scale that a
        /// single stiff mode cannot set.
        ///
        /// `lambda_max_abs` is the natural scale for a RELATIVE rank test, but
        /// it is an extremum, and one over-selected penalty mode moves it
        /// arbitrarily far from the curvature the step actually travels. Where
        /// the question is "does this eigenvalue carry curvature worth
        /// exploiting?" rather than "is this matrix near-singular?", the
        /// extremum is the wrong summary and the median is the right one: on a
        /// spectrum `[-1e-3, 2e-3, 1e8]` the median is `2e-3`, so the `-1e-3`
        /// minimum is recognized as the same order as a genuine mode instead of
        /// being eleven orders below `λ_max`.
        ///
        /// Identified means above the machine-rank floor, matching the set the
        /// step's denominators already use. Falls back to `lambda_max_abs` when
        /// nothing is identified, so the caller's `.max(numerical_floor)` still
        /// governs the degenerate case.
        pub(crate) fn median_identified_curvature(&self) -> f64 {
            let mut magnitudes: Vec<f64> = self
                .gamma
                .iter()
                .map(|value| value.abs())
                .filter(|value| *value > self.numerical_floor)
                .collect();
            if magnitudes.is_empty() {
                return self.lambda_max_abs;
            }
            magnitudes.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let mid = magnitudes.len() / 2;
            if magnitudes.len() % 2 == 1 {
                magnitudes[mid]
            } else {
                0.5 * (magnitudes[mid - 1] + magnitudes[mid])
            }
        }

        /// The curvature below which a negative pole is not worth travelling along:
        /// `rank_tol` times the median identified curvature, floored at the
        /// eigensolver resolution. The hard case fills to the boundary only past
        /// it, and a step reports it as its curvature resolution.
        pub(crate) fn negative_curvature_fill_bar(&self) -> f64 {
            if self.lambda_max_abs > 0.0 {
                let relative_tol = self.null_cutoff / self.lambda_max_abs;
                (relative_tol * self.median_identified_curvature()).max(self.numerical_floor)
            } else {
                self.numerical_floor
            }
        }

        /// `‖η(λ)‖²_2 = Σ_{identified k} c_k² / (γ_k + λ)²` — the squared `D`-metric
        /// norm of the trial step as a function of the Levenberg shift `λ`. Only
        /// identified (above-`null_cutoff`) modes participate; the null space carries
        /// no step.
        pub(crate) fn step_norm_sq(&self, lambda: f64) -> f64 {
            let mut acc = 0.0;
            for k in 0..self.gamma.len() {
                // Step floor: resolve every mode above the machine-rank floor
                // (gam#979/#1449), not just those above the penalty-inflated
                // `null_cutoff`.
                if self.gamma[k].abs() <= self.numerical_floor {
                    continue;
                }
                let denom = self.gamma[k] + lambda;
                if denom.abs() <= f64::MIN_POSITIVE {
                    return f64::INFINITY;
                }
                let t = self.c[k] / denom;
                acc += t * t;
            }
            acc
        }

        /// Predicted objective decrease of the *unconstrained* (infinite trust
        /// radius) modified-Newton step on the quadratic model — the Newton
        /// decrement `½ Σ_{identified k} c_k² / |γ_k|`.
        ///
        /// For the exact Newton step `δ = Σ c_k/γ_k v_k` (range modes only) the
        /// model decrease `m(0) − m(δ) = rhsᵀδ − ½δᵀH_pen δ` evaluates to
        /// `½ Σ c_k²/γ_k`; reflecting negative-curvature modes to `|γ_k|` (the
        /// modified-Newton descent step `trust_region_step` takes) makes every
        /// term a genuine decrease, so the unconstrained model can reduce the
        /// objective by AT MOST this amount. The null space (`|γ_k| ≤
        /// null_cutoff`) carries no step and no decrease and is skipped — its
        /// residual mass is a free gauge direction the outer IFT projects out
        /// (gam#553).
        ///
        /// This is the curvature-aware convergence quantity the coupled
        /// joint-Newton needs on a weakly-identified (near-flat) carrying block
        /// (survival marginal↔slope, link-wiggle, location-scale — gam#1040 /
        /// gam#1088): a large penalized stationarity residual `‖∇L − Sβ‖∞` along
        /// a low-curvature direction (`g` large, `γ` tiny) gives an enormous raw
        /// Newton step that the trust region clamps, so the residual- and
        /// step-norm gates never close and the loop grinds to the cycle ceiling
        /// — yet the *achievable* objective improvement `g²/(2γ)` may be far
        /// below `objective_tol`. When it is, the iterate IS the penalized
        /// optimum to within tolerance (Conn–Gould–Toint, *Trust-Region
        /// Methods*, Thm 6.4.6): no step the model can resolve lowers the
        /// objective by more than `objective_tol`, so continuing is wall-clock
        /// waste. A genuine defect (real curvature AND large gradient) produces
        /// a LARGE decrement, so this never masks one.
        pub(crate) fn newton_decrement(&self) -> f64 {
            let mut acc = 0.0;
            for k in 0..self.gamma.len() {
                let abs_gamma = self.gamma[k].abs();
                if abs_gamma <= self.null_cutoff {
                    continue;
                }
                acc += self.c[k] * self.c[k] / abs_gamma;
            }
            0.5 * acc
        }

        /// Achievable objective improvement `½ Σ c_k²/|γ_k|` over modes the raw
        /// [`newton_decrement`] EXCLUDES but that carry GENUINE (above
        /// machine-noise) curvature — the weakly-identified band
        /// `numerical_floor < |γ_k| ≤ null_cutoff` (gam#1449).
        ///
        /// [`newton_decrement`] drops every `|γ_k| ≤ null_cutoff` mode as gauge
        /// null, where `null_cutoff = max(rank_tol·λ_max, numerical_floor)`. That
        /// is correct for the numerical-rank null space (`|γ_k| ≤
        /// numerical_floor = λ_max·√p·ε`): such a mode has no resolvable curvature,
        /// so `c_k²/|γ_k|` is meaningless machine noise and the outer IFT projects
        /// it out. But on a BADLY-SCALED penalized Hessian `rank_tol·λ_max` can
        /// grow large enough to also swallow a mode with small-but-REAL curvature
        /// (`numerical_floor < |γ_k| ≤ rank_tol·λ_max`) AND real signal `c_k` — a
        /// genuinely weakly-identified direction, not gauge. Its achievable
        /// improvement `c_k²/(2|γ_k|)` is real and may exceed `objective_tol`, so
        /// silently excluding it from the convergence decision would certify a
        /// non-converged iterate.
        ///
        /// This sums that real-but-excluded improvement using the
        /// CONDITIONING-ROBUST floor (`numerical_floor`, the machine-rank cutoff)
        /// rather than `rank_tol·λ_max`. The decrement certificate fires only when
        /// it is ALSO `≤ objective_tol`, so a weakly-identified real mode BLOCKS
        /// premature certification while the genuine numerical null space (below
        /// `numerical_floor`) still contributes nothing. The STEP is unchanged
        /// (it keeps dropping the whole `≤ null_cutoff` band); only the stopping
        /// test is hardened.
        pub(crate) fn weakly_identified_decrement(&self) -> f64 {
            let p = self.gamma.len();
            // Reconstruct the genuine numerical-rank floor used by `decompose`.
            let numerical_floor = joint_hessian_numerical_eigenvalue_floor(self.lambda_max_abs, p);
            let mut acc = 0.0_f64;
            for k in 0..p {
                let abs_gamma = self.gamma[k].abs();
                if abs_gamma > numerical_floor && abs_gamma <= self.null_cutoff {
                    acc += self.c[k] * self.c[k] / abs_gamma;
                }
            }
            0.5 * acc
        }

        /// The rounding the two Newton decrements carry, given the rounding band
        /// `rhs_band` of the right-hand side this spectrum was decomposed with,
        /// per coordinate and in that right-hand side's own coordinates (#2977).
        ///
        /// Each decrement is `½ Σ_k c_k²/|γ_k|` over its mode set, with
        /// `c = Vᵀ D^{-1/2} rhs`. A right-hand side read to within `b` moves each
        /// `c_k` by at most `δc_k = Σ_i |v_ik| D^{-1/2}_i b_i`, so `c_k²` by at most
        /// `δc_k (2|c_k| + δc_k)`. The eigensolver resolves each `γ_k` to within the
        /// spectrum's numerical floor `f` (Weyl), which moves `1/|γ_k|` by at most
        /// `f / (|γ_k| (|γ_k| − f))`. Summing both over the mode set and adding the
        /// sum's own rounding gives the band: a decrement within it is
        /// indistinguishable from zero on the arithmetic that formed it. The
        /// rounding of the eigenvectors, of `D`, and of the right-hand side's
        /// terms before their sum is not charged, so the band can only be too
        /// narrow, never settle a resolvable correction.
        ///
        /// Measured on ad-2627a's settle-head print (job 1232311): of 59,466
        /// constrained revokes whose residual met its target, 32,644 had an
        /// identified decrement within `P/2`, where `P` is this band without the
        /// `½` and with the first-order Weyl term `c²f/γ²` (so this band is at
        /// least `P/2`), and `64ε(1 + 2|f|)` revoked every one of them.
        pub(crate) fn decrement_rounding_bands(
            &self,
            rhs_band: &Array1<f64>,
        ) -> Result<DecrementResolution, CustomFamilyError> {
            let p = self.gamma.len();
            if rhs_band.len() != p {
                return Err(CustomFamilyError::DimensionMismatch { reason: format!(
                    "decrement rounding bands: right-hand-side band has {} coordinates for a \
                     spectrum of dimension {p}",
                    rhs_band.len()
                ) });
            }
            let numerical_floor = joint_hessian_numerical_eigenvalue_floor(self.lambda_max_abs, p);
            let whitened_band: Vec<f64> =
                (0..p).map(|i| self.d_inv_sqrt[i] * rhs_band[i].abs()).collect();
            let (mut identified, mut weak) = (0.0_f64, 0.0_f64);
            let (mut identified_terms, mut weak_terms) = (0usize, 0usize);
            let (mut identified_decrement, mut weak_decrement) = (0.0_f64, 0.0_f64);
            for k in 0..p {
                let abs_gamma = self.gamma[k].abs();
                if abs_gamma <= numerical_floor {
                    continue;
                }
                let coefficient = self.c[k].abs();
                let coefficient_band: f64 =
                    (0..p).map(|i| self.evecs[[i, k]].abs() * whitened_band[i]).sum();
                let term = 0.5 * coefficient * coefficient / abs_gamma;
                let band = 0.5
                    * (coefficient_band * (2.0 * coefficient + coefficient_band) / abs_gamma
                        + (coefficient + coefficient_band).powi(2) * numerical_floor
                            / (abs_gamma * (abs_gamma - numerical_floor)));
                if abs_gamma > self.null_cutoff {
                    identified += band;
                    identified_terms += 1;
                    identified_decrement += term;
                } else {
                    weak += band;
                    weak_terms += 1;
                    weak_decrement += term;
                }
            }
            Ok(DecrementResolution {
                identified: identified
                    + gam_linalg::roundoff::accumulation_growth(identified_terms.max(1))
                        * identified_decrement,
                weakly_identified: weak
                    + gam_linalg::roundoff::accumulation_growth(weak_terms.max(1)) * weak_decrement,
            })
        }

        /// Assemble the whitened step `η(λ) = Σ c_k/(γ_k+λ) v_k` over identified
        /// modes and map it back to `δ = D^{-1/2} η`. Returns `(δ, range_rhs_inf,
        /// null_rhs_inf, nullity, lambda_min_positive, reflected_negative_modes,
        /// most_negative)` diagnostics consistent with the legacy spectral step.
        pub(crate) fn assemble(
            &self,
            lambda: f64,
            extra_min_mode: Option<(usize, f64)>,
        ) -> JointSpectralNewtonStep {
            let p = self.gamma.len();
            let mut eta = Array1::<f64>::zeros(p);
            let mut range_rhs_inf = 0.0_f64;
            let mut null_rhs_inf = 0.0_f64;
            let mut lambda_min_positive = f64::INFINITY;
            let mut nullity = 0usize;
            let mut reflected_negative_modes = 0usize;
            let mut most_negative = 0.0_f64;
            for k in 0..p {
                let g = self.gamma[k];
                // Step floor: drop only genuine numerical-null directions
                // (`|γ| ≤ numerical_floor`), and RESOLVE the weakly-identified
                // band `numerical_floor < |γ| ≤ null_cutoff` via the regularized
                // modified-Newton coefficient below (gam#979/#1449 — the band
                // the penalty-inflated `null_cutoff` previously swallowed, which
                // deadlocked the coupled solve against the certificate). The
                // reported `nullity`/`null_rhs_inf` therefore track the step's
                // true (machine-rank) null space, consistent with what it drops.
                if g.abs() <= self.numerical_floor {
                    nullity += 1;
                    null_rhs_inf = null_rhs_inf.max(self.c[k].abs());
                    continue;
                }
                range_rhs_inf = range_rhs_inf.max(self.c[k].abs());
                if g < 0.0 {
                    reflected_negative_modes += 1;
                    most_negative = most_negative.min(g);
                } else {
                    lambda_min_positive = lambda_min_positive.min(g);
                }
                let denom = g + lambda;
                if denom.abs() > f64::MIN_POSITIVE {
                    let coeff = self.c[k] / denom;
                    for i in 0..p {
                        eta[i] += coeff * self.evecs[[i, k]];
                    }
                }
            }
            // Hard case: add τ·v_min along a minimal-curvature eigenvector to reach
            // the trust boundary when rhs has no component there.
            if let Some((k_min, tau)) = extra_min_mode {
                for i in 0..p {
                    eta[i] += tau * self.evecs[[i, k_min]];
                }
            }
            // δ = D^{-1/2} η.
            let delta = &self.d_inv_sqrt * &eta;
            JointSpectralNewtonStep {
                delta,
                trust_region_shift: Some(lambda),
                trust_region_hard_case: extra_min_mode.is_some(),
                trust_region_curvature_resolution: self.negative_curvature_fill_bar(),
                range_rhs_inf,
                null_rhs_inf,
                lambda_max_abs: self.lambda_max_abs,
                lambda_min_positive,
                nullity,
                rank_tol: KKT_REFUSAL_RANK_TOL,
                reflected_negative_modes,
                most_negative_eigenvalue: most_negative,
            }
        }

        /// Exact solution of the trust-region subproblem inside the `D`-metric ball
        /// of radius `trust_radius`. When `trust_radius` is non-finite or `≤ 0` the
        /// unconstrained (Moore–Penrose, range-restricted) Newton step is returned —
        /// i.e. the caller opted out of the trust region.
        pub(crate) fn trust_region_step(&self, trust_radius: f64) -> JointSpectralNewtonStep {
            // Smallest identified curvature (signed). Empty identified set ⇒ pure
            // null space ⇒ zero step.
            let mut gamma_min_id = f64::INFINITY;
            let mut any_identified = false;
            for k in 0..self.gamma.len() {
                // Step floor (gam#979/#1449): the identified set for the
                // Moré–Sorensen subproblem is everything above the machine-rank
                // floor, so the weakly-identified band is resolved (λ regularizes
                // the small-γ modes) rather than dropped.
                if self.gamma[k].abs() <= self.numerical_floor {
                    continue;
                }
                any_identified = true;
                gamma_min_id = gamma_min_id.min(self.gamma[k]);
            }
            if !any_identified {
                return self.assemble(0.0, None);
            }

            let unconstrained_radius = !(trust_radius.is_finite() && trust_radius > 0.0);
            // Interior Newton step is admissible only when the model is convex on the
            // identified range (γ_min > 0); then λ = 0 gives the exact Newton step.
            if gamma_min_id > 0.0 {
                let newton_norm = self.step_norm_sq(0.0).sqrt();
                if unconstrained_radius || newton_norm <= trust_radius {
                    return self.assemble(0.0, None);
                }
            } else if unconstrained_radius {
                // No trust region but an indefinite/semidefinite model: the
                // unconstrained problem is unbounded below. Fall back to the
                // reflected modified-Newton step (|γ| curvature) so the caller still
                // receives a finite descent direction; the downstream accept/reject
                // validates it. This path is only hit when a caller explicitly
                // disables the trust region on an indefinite model.
                return self.assemble_reflected();
            }

            // Boundary solution: find λ ≥ λ_lo with ‖η(λ)‖ = trust_radius.
            let lambda_lo = (-gamma_min_id).max(0.0);
            // Hard case detection uses the ACTUAL pole eigenspace of the
            // computed symmetric problem. The convergence-rank cutoff is much
            // broader and must not be used as an eigenvalue-multiplicity
            // tolerance: on an ill-conditioned CTN Hessian it can group a weak
            // negative minimum with zero or positive modes and choose the
            // hard-case boundary component along the wrong eigenvector.
            //
            // Build the Moore-Penrose base directly at λ_lo, omitting only
            // eigenvalues exactly equal to the computed minimum. This is also
            // the norm of the step that `assemble(lambda_lo, ...)` constructs;
            // the old code estimated it at a λ_max-scaled offset from the pole
            // and then assembled at λ_lo, so its τ did not put the returned
            // step on the trust boundary.
            let mut hard_case_component_sq = 0.0;
            let mut rhs_norm_sq = 0.0;
            let mut hard_case_base_norm_sq = 0.0;
            let mut k_min_witness = None;
            for k in 0..self.gamma.len() {
                if self.gamma[k].abs() <= self.numerical_floor {
                    continue;
                }
                rhs_norm_sq += self.c[k] * self.c[k];
                if self.gamma[k] == gamma_min_id {
                    hard_case_component_sq += self.c[k] * self.c[k];
                    if k_min_witness.is_none() {
                        k_min_witness = Some(k);
                    }
                } else {
                    let denominator = self.gamma[k] + lambda_lo;
                    if denominator > 0.0 {
                        let coefficient = self.c[k] / denominator;
                        hard_case_base_norm_sq += coefficient * coefficient;
                    }
                }
            }
            let hard_case_rhs_floor =
                rhs_norm_sq.sqrt() * (self.gamma.len() as f64).sqrt() * f64::EPSILON;
            if hard_case_component_sq.sqrt() <= hard_case_rhs_floor
                && hard_case_base_norm_sq < trust_radius * trust_radius
            {
                // At the hard case, H+λ_lo D is PSD-singular, the base is its
                // Moore-Penrose solution, and the missing norm is supplied in
                // the true minimum eigenspace. Its sign is immaterial for an
                // exactly orthogonal RHS; preserve the sign of a tiny rounded
                // component to maximize the linear decrease when present.
                //
                // ── but only where there is curvature to exploit (gam#2600) ──
                //
                // The fill's entire payoff is the quadratic term `-½ γ_min τ²`:
                // the linear term is what the branch condition just established
                // is absent (`c[k_min]` at the RHS round-off floor). So it is
                // worth taking exactly when `γ_min` is resolvably negative. The
                // identified set that produced `gamma_min_id` drops at
                // `numerical_floor` (the machine-rank cutoff, gam#979/#1449) —
                // correct for the DENOMINATORS, where `λ` regularizes a
                // weakly-identified mode into a finite `c_k/(γ_k+λ)` — but it is
                // the wrong classification for choosing a DIRECTION TO TRAVEL:
                // this same object calls a mode with `|γ| ≤ null_cutoff`
                // unidentified for its convergence certificate and its gauge
                // diagnostics. Padding the step along such a mode buys a model
                // decrease of `½|γ_min|τ²` with `|γ_min|` at the noise level,
                // and it costs the caller the one signal the radius controller
                // consumes: `‖δ‖ = trust_radius` becomes true BY CONSTRUCTION at
                // every radius, so `GrowAtBoundary` reads a tautology as evidence
                // that the region withheld a better point, doubles, and the fill
                // re-pads to the new radius forever.
                //
                // Measured on the transformation-normal wine arm (gam#2600), one
                // mode sits in exactly that band on every cycle —
                // `[joint-newton spectrum gam#979] λ_max=2.124846e0
                // null_cutoff=2.124846e-10 numerical_floor=1.155695e-15
                // band_modes=1 cert_null_modes=1` — and it is the pole. The
                // radius then doubles for 44 consecutive cycles
                // (8.560e1 -> 1.712e2 -> 3.424e2, `|δ|_D` equal to the radius to
                // every printed digit) while the model decrease it buys stays at
                // `pred = 3.288e-4, 1.298e-4, 3.581e-5` — consistent with
                // `½|γ_min|τ²` at `|γ_min| ~ 6e-10`, and below `objective_tol`
                // (1.42e-4). The unpenalized location field absorbs the growth
                // and the stationarity residual rises 1.74e-1 -> 3.66e0, away
                // from a point the solve had already reached.
                //
                // With no resolvable curvature at the pole and no linear term,
                // the correct answer is the one this branch already computes for a
                // missing witness: the Moore-Penrose base, i.e. the minimum-norm
                // solution of the singular case. Nothing else changes — the
                // identified set, the denominators, and the genuine hard case
                // (`γ_min` materially negative, where filling the radius really
                // does reduce the model quadratically) are untouched.
                // The threshold is `rank_tol` against a spectrum scale that ONE
                // stiff mode cannot set. `null_cutoff = rank_tol·λ_max` fails
                // that: an unrelated penalty mode at `λ_max = 1e8` raises the
                // bar to `1e-2` and vetoes a genuine `γ_min = -1e-3` that sits
                // at the SAME ORDER as another identified mode (`+2e-3`) — the
                // hard case then returns `‖δ‖ = 0` at a strict saddle, while
                // `has_resolvable_negative_curvature` (which reads
                // `numerical_floor`) still refuses to certify. That is a stall
                // with no exit, and it is what `weak_negative_hard_case_uses_
                // true_minimum_mode` pins.
                //
                // Swapping to `numerical_floor` does NOT work: measured, it
                // regresses `hard_case_fill_requires_resolvable_negative_
                // curvature_2600`. Neither `|γ_min|/λ_max` (1e-11 vs 1e-12) nor
                // `|γ_min|/numerical_floor` (2.6e4 vs 3.2e3) separates the two
                // fixtures — both agree to within one order — so no threshold
                // on either yardstick can satisfy both, and picking one is
                // fitting a constant to whichever fixture was looked at last.
                //
                // The MEDIAN identified curvature is the quantity that does
                // separate them, because it is the one `λ_max` was standing in
                // for and is not moved by a single outlier:
                //   #2600 fixture: γ = [1, -1e-12], median 5e-1
                //                  ⇒ bar 5e-11, |γ_min| = 1e-12 ⇒ NO fill
                //   weak-negative: γ = [-1e-3, 2e-3, 1e8], median 2e-3
                //                  ⇒ bar 2e-13, |γ_min| = 1e-3 ⇒ fill
                // Ten orders of separation instead of one, and no new constant:
                // this reuses `rank_tol`, the same relative rank tolerance the
                // rest of the spectrum classification already uses.
                // `null_cutoff / lambda_max_abs` recovers `rank_tol` exactly
                // (they differ only when the floor clamps, which the `.max`
                // below reapplies), so no new constant is introduced.
                let fill_bar = self.negative_curvature_fill_bar();
                if let Some(k_min) = k_min_witness
                    && gamma_min_id < -fill_bar
                {
                    let deficit = (trust_radius * trust_radius - hard_case_base_norm_sq).max(0.0);
                    let tau = deficit.sqrt().copysign(self.c[k_min]);
                    return self.assemble(lambda_lo, Some((k_min, tau)));
                }
                return self.assemble(lambda_lo, None);
            }
            // With a real RHS component at the pole the norm diverges at
            // λ_lo, so the secular root is strictly above it. `next_up` is the
            // closest representable lower bracket and is scale-covariant; an
            // absolute `max(λ_max, 1)·1e-12` offset can jump past the root when
            // the whole problem or its negative mode is small.
            let lambda_lo_eval = lambda_lo.next_up();
            // Safeguarded Newton on φ(λ) = 1/‖η(λ)‖ − 1/r (well-behaved, ~linear),
            // bracketed in [lo, hi]. φ is increasing in λ (‖η‖ decreasing), φ(lo)<0,
            // and we grow hi until φ(hi)>0.
            let target = trust_radius;
            let mut lo = lambda_lo_eval;
            let mut hi = lambda_lo_eval
                .max(self.lambda_max_abs)
                .max(f64::MIN_POSITIVE);
            // Grow the upper bracket until the step norm falls to the radius. The
            // doubling is precision-complete: from `MIN_POSITIVE` it reaches
            // `f64::MAX` in about two thousand steps, so no count is needed.
            while self.step_norm_sq(hi).sqrt() > target && hi < f64::MAX {
                hi = (2.0 * hi).min(f64::MAX);
            }
            // Termination belongs to the arithmetic, not to a count. The loop ends
            // when φ is inside the rounding band of the norm it is computed from,
            // or when no representable λ lies strictly inside the bracket. Every
            // iteration moves `lo` or `hi` onto a point strictly inside, and an
            // iteration that fails to halve the bracket makes the next proposal the
            // midpoint, so the bracket at least halves every two iterations and the
            // loop ends by exhaustion at worst.
            let phi_band =
                gam_linalg::roundoff::accumulation_growth(4 * self.gamma.len() + 3) / target;
            let mut width = hi - lo;
            let mut force_bisection = false;
            let mut lambda = 0.5 * (lo + hi);
            while lambda > lo && lambda < hi {
                let q = self.step_norm_sq(lambda);
                let norm = q.sqrt();
                if !norm.is_finite() {
                    lo = lambda;
                    lambda = 0.5 * (lo + hi);
                    continue;
                }
                // Maintain the bracket on φ(λ) = 1/norm − 1/target.
                if norm > target {
                    lo = lambda;
                } else {
                    hi = lambda;
                }
                let phi = 1.0 / norm - 1.0 / target;
                if phi.abs() <= phi_band {
                    break;
                }
                // q'(λ) = -2 Σ c_k²/(γ_k+λ)³ ⇒ d/dλ (1/norm) = -½ q^{-3/2} q'.
                let mut q_prime = 0.0;
                for k in 0..self.gamma.len() {
                    // Step floor (gam#979/#1449): match the identified set used
                    // by `step_norm_sq` above so the secular derivative is
                    // consistent with the norm it differentiates.
                    if self.gamma[k].abs() <= self.numerical_floor {
                        continue;
                    }
                    let denom = self.gamma[k] + lambda;
                    if denom.abs() <= f64::MIN_POSITIVE {
                        continue;
                    }
                    q_prime += -2.0 * self.c[k] * self.c[k] / (denom * denom * denom);
                }
                let phi_prime = -0.5 * q.powf(-1.5) * q_prime;
                let next = if phi_prime.abs() > f64::MIN_POSITIVE {
                    lambda - phi / phi_prime
                } else {
                    0.5 * (lo + hi)
                };
                let halved = hi - lo <= 0.5 * width;
                width = hi - lo;
                // Safeguard into the bracket, and bisect after an iteration that did
                // not halve it.
                lambda = if !force_bisection && next.is_finite() && next > lo && next < hi {
                    next
                } else {
                    0.5 * (lo + hi)
                };
                force_bisection = !halved;
            }
            self.assemble(lambda, None)
        }

        /// Reflected modified-Newton step (`|γ_k|` curvature, no trust region). Only
        /// used when a caller disables the trust region on an indefinite model — the
        /// trust-region path proper never reflects.
        pub(crate) fn assemble_reflected(&self) -> JointSpectralNewtonStep {
            let p = self.gamma.len();
            let mut eta = Array1::<f64>::zeros(p);
            let mut range_rhs_inf = 0.0_f64;
            let mut null_rhs_inf = 0.0_f64;
            let mut lambda_min_positive = f64::INFINITY;
            let mut nullity = 0usize;
            let mut reflected_negative_modes = 0usize;
            let mut most_negative = 0.0_f64;
            for k in 0..p {
                let g = self.gamma[k];
                // Step floor (gam#979/#1449): mirror `assemble` — resolve every
                // mode above the machine-rank floor, drop only genuine
                // numerical-null directions.
                if g.abs() <= self.numerical_floor {
                    nullity += 1;
                    null_rhs_inf = null_rhs_inf.max(self.c[k].abs());
                    continue;
                }
                range_rhs_inf = range_rhs_inf.max(self.c[k].abs());
                let curvature = if g < 0.0 {
                    reflected_negative_modes += 1;
                    most_negative = most_negative.min(g);
                    g.abs()
                } else {
                    lambda_min_positive = lambda_min_positive.min(g);
                    g
                };
                let coeff = self.c[k] / curvature;
                for i in 0..p {
                    eta[i] += coeff * self.evecs[[i, k]];
                }
            }
            let delta = &self.d_inv_sqrt * &eta;
            JointSpectralNewtonStep {
                delta,
                trust_region_shift: None,
                trust_region_hard_case: false,
                trust_region_curvature_resolution: self.negative_curvature_fill_bar(),
                range_rhs_inf,
                null_rhs_inf,
                lambda_max_abs: self.lambda_max_abs,
                lambda_min_positive,
                nullity,
                rank_tol: KKT_REFUSAL_RANK_TOL,
                reflected_negative_modes,
                most_negative_eigenvalue: most_negative,
            }
        }
    }
}

#[cfg(test)]
mod trust_region_subproblem_tests {
    use super::super::*;
    use super::whitened_spectrum::WhitenedHessianSpectrum;
    use ndarray::array;

    pub(crate) fn metric_norm(delta: &Array1<f64>, d: &Array1<f64>) -> f64 {
        let floor = crate::covariance::joint_metric_resolution_floor(d.view());
        delta
            .iter()
            .zip(d.iter())
            .map(|(x, w)| x * x * positive_joint_diagonal_entry(*w, floor))
            .sum::<f64>()
            .sqrt()
    }

    /// Interior case: a positive-definite model with a generous trust radius
    /// must return the exact (full) Newton step `H⁻¹ rhs`, i.e. λ = 0.
    #[test]
    pub(crate) fn interior_returns_exact_newton_step() {
        let h = array![[3.0, 1.0], [1.0, 2.0]];
        let rhs = array![1.0, -2.0];
        let d = array![1.0, 1.0];
        let spec = WhitenedHessianSpectrum::decompose(&h, &rhs, &d, KKT_REFUSAL_RANK_TOL).unwrap();
        let step = spec.trust_region_step(1e6);
        // Exact Newton: H δ = rhs.
        let resid = h.dot(&step.delta) - &rhs;
        assert!(
            resid.iter().all(|v| v.abs() < 1e-10),
            "interior step must solve H δ = rhs exactly, residual {resid:?}"
        );
    }

    /// Boundary case: a tight radius forces `‖δ‖_D = r` and the KKT condition
    /// `(H + λD) δ = rhs` with `λ > 0`.
    #[test]
    pub(crate) fn boundary_satisfies_more_sorensen_kkt() {
        let h = array![[3.0, 1.0], [1.0, 2.0]];
        let rhs = array![1.0, -2.0];
        let d = array![1.0, 1.0];
        let spec = WhitenedHessianSpectrum::decompose(&h, &rhs, &d, KKT_REFUSAL_RANK_TOL).unwrap();
        let r = 0.3;
        let step = spec.trust_region_step(r);
        let norm = metric_norm(&step.delta, &d);
        assert!(
            (norm - r).abs() < 1e-8,
            "boundary step must lie on the trust boundary: ‖δ‖_D={norm} vs r={r}"
        );
        // Recover λ from one coordinate of (H+λD)δ = rhs and check the whole
        // system is satisfied at that λ.
        let hd = h.dot(&step.delta);
        // Solve λ minimizing ‖(H+λD)δ − rhs‖ in least squares over the single
        // scalar λ: λ* = (Dδ)·(rhs − Hδ) / (Dδ)·(Dδ).
        let dd = &d * &step.delta;
        let lam = dd.dot(&(&rhs - &hd)) / dd.dot(&dd);
        assert!(lam > 0.0, "boundary multiplier must be positive, got {lam}");
        let resid = &hd + &(lam * &dd) - &rhs;
        assert!(
            resid.iter().all(|v| v.abs() < 1e-7),
            "(H+λD)δ = rhs must hold at the recovered λ={lam}, residual {resid:?}"
        );
    }

    /// Indefinite model: the exact subproblem still returns a finite boundary
    /// step that is a descent direction (rhsᵀδ > 0) and lies on the boundary.
    #[test]
    pub(crate) fn indefinite_model_returns_descent_step_on_boundary() {
        // Eigenvalues +4 and -1: genuinely indefinite.
        let h = array![[1.5, 2.5], [2.5, 1.5]];
        let rhs = array![1.0, 0.4];
        let d = array![1.0, 1.0];
        let spec = WhitenedHessianSpectrum::decompose(&h, &rhs, &d, KKT_REFUSAL_RANK_TOL).unwrap();
        let r = 0.7;
        let step = spec.trust_region_step(r);
        assert!(step.reflected_negative_modes >= 1 || step.most_negative_eigenvalue < 0.0);
        let norm = metric_norm(&step.delta, &d);
        assert!(
            (norm - r).abs() < 1e-7,
            "indefinite boundary step ‖δ‖_D={norm} vs r={r}"
        );
        assert!(
            rhs.dot(&step.delta) > 0.0,
            "step must be a descent direction for −rhsᵀδ + ½δᵀHδ (rhsᵀδ>0)"
        );
        // (H+λD) must be PSD at the chosen λ (most negative eigenvalue ≥ -λ).
        let dd = &d * &step.delta;
        let lam = dd.dot(&(&rhs - &h.dot(&step.delta))) / dd.dot(&dd);
        assert!(lam >= 1.0 - 1e-6, "λ must dominate -γ_min=1, got {lam}");
    }

    /// A strict saddle has zero first-order residual, so an unconstrained
    /// reflected-Newton seed is also exactly zero. The finite-radius
    /// Moré–Sorensen solve must nevertheless take its hard-case boundary step
    /// along the negative eigenspace; otherwise a first-order convergence test
    /// can mint the saddle as a fitted Laplace mode.
    #[test]
    pub(crate) fn a_negative_direction_the_objective_cannot_read_is_not_an_escape_2765() {
        // A strict saddle the eigensolver resolves cleanly (γ_min = -1e-3 against
        // λ_max = 1e8, well above the numerical floor) whose escape within the
        // trust radius is worth `½·1e-3·r²`.
        let h = array![[-1.0e-3, 0.0, 0.0], [0.0, 2.0e-3, 0.0], [0.0, 0.0, 1.0e8]];
        let rhs = array![0.0, 0.0, 0.0];
        let d = array![1.0, 1.0, 1.0];
        let spec = WhitenedHessianSpectrum::decompose(&h, &rhs, &d, KKT_REFUSAL_RANK_TOL).unwrap();
        assert!(spec.has_resolvable_negative_curvature());
        // At radius 1e-4 the escape lowers the model by 5e-12: below an
        // objective resolution of 1e-9 it is not a decision the objective can
        // referee; at radius 1 it is worth 5e-4 and is.
        assert!(!spec.negative_curvature_escape_is_resolvable(1.0e-4, 1.0e-9));
        assert!(spec.negative_curvature_escape_is_resolvable(1.0, 1.0e-9));
        // A gradient component along the negative direction counts linearly.
        let rhs_tilted = array![1.0e-3, 0.0, 0.0];
        let tilted =
            WhitenedHessianSpectrum::decompose(&h, &rhs_tilted, &d, KKT_REFUSAL_RANK_TOL).unwrap();
        assert!(tilted.negative_curvature_escape_is_resolvable(1.0e-4, 1.0e-9));
        // A collapsed or unusable radius resolves nothing.
        assert!(!spec.negative_curvature_escape_is_resolvable(0.0, 1.0e-9));
        assert!(!spec.negative_curvature_escape_is_resolvable(f64::NAN, 1.0e-9));
    }

    #[test]
    pub(crate) fn zero_gradient_strict_saddle_takes_hard_case_boundary_step() {
        let h = array![[-2.0, 0.0], [0.0, 1.0]];
        let rhs = array![0.0, 0.0];
        let d = array![1.0, 1.0];
        let spec = WhitenedHessianSpectrum::decompose(&h, &rhs, &d, KKT_REFUSAL_RANK_TOL).unwrap();
        assert!(spec.has_resolvable_negative_curvature());

        let radius = 0.5;
        let step = spec.trust_region_step(radius);
        let norm = metric_norm(&step.delta, &d);
        assert!((norm - radius).abs() < 1e-10, "hard-case step norm {norm}");
        let predicted_reduction = rhs.dot(&step.delta) - 0.5 * step.delta.dot(&h.dot(&step.delta));
        assert!(
            predicted_reduction > 0.0,
            "strict-saddle hard-case step must lower the quadratic model"
        );
    }

    /// The convergence-rank cutoff may be many orders of magnitude wider than
    /// a resolvable negative eigenvalue when an unrelated penalty mode sets the
    /// spectrum scale. The hard-case witness must still be the true minimum
    /// eigenvector, not a nearby positive mode that happens to fall inside that
    /// broad rank band.
    #[test]
    pub(crate) fn weak_negative_hard_case_uses_true_minimum_mode() {
        let h = array![[-1.0e-3, 0.0, 0.0], [0.0, 2.0e-3, 0.0], [0.0, 0.0, 1.0e8]];
        let rhs = array![0.0, 0.0, 0.0];
        let d = array![1.0, 1.0, 1.0];
        let spec = WhitenedHessianSpectrum::decompose(&h, &rhs, &d, KKT_REFUSAL_RANK_TOL).unwrap();
        assert!(spec.has_resolvable_negative_curvature());

        let radius = 0.5;
        let step = spec.trust_region_step(radius);
        let norm = metric_norm(&step.delta, &d);
        assert!((norm - radius).abs() < 1e-10, "hard-case step norm {norm}");
        assert!(
            step.delta[0].abs() > radius * (1.0 - 1e-10),
            "hard case must use the true negative mode, got {:?}",
            step.delta
        );
        assert!(
            step.delta[1].abs() < 1e-12 && step.delta[2].abs() < 1e-12,
            "positive modes must not receive the hard-case witness, got {:?}",
            step.delta
        );
        let predicted_reduction = rhs.dot(&step.delta) - 0.5 * step.delta.dot(&h.dot(&step.delta));
        assert!(
            predicted_reduction > 0.0,
            "true-minimum hard-case step must lower the quadratic model"
        );
    }

    /// Self-vanishing: as rhs → 0 the step → 0 regardless of the radius, so the
    /// converged β and the KKT fixed point are unchanged by the globalization.
    #[test]
    pub(crate) fn step_vanishes_as_rhs_vanishes() {
        let h = array![[3.0, 1.0], [1.0, 2.0]];
        let rhs = array![1e-13, -2e-13];
        let d = array![1.0, 1.0];
        let spec = WhitenedHessianSpectrum::decompose(&h, &rhs, &d, KKT_REFUSAL_RANK_TOL).unwrap();
        let step = spec.trust_region_step(0.5);
        assert!(
            step.delta.iter().all(|v| v.abs() < 1e-11),
            "near-zero rhs must give near-zero step, got {:?}",
            step.delta
        );
    }

    /// Null space: a zero-curvature direction is dropped from the step
    /// (Moore–Penrose range restriction) and reported via `null_rhs_inf`, but a
    /// non-zero score there must still block a convergence certificate.
    #[test]
    pub(crate) fn null_direction_is_dropped_and_reported() {
        // Second coordinate has zero curvature; rhs has mass there.
        let h = array![[2.0, 0.0], [0.0, 0.0]];
        let rhs = array![1.0, 0.5];
        let d = array![1.0, 1.0];
        let spec = WhitenedHessianSpectrum::decompose(&h, &rhs, &d, KKT_REFUSAL_RANK_TOL).unwrap();
        let step = spec.trust_region_step(1e6);
        assert_eq!(step.nullity, 1, "one null direction expected");
        assert!(
            step.null_rhs_inf >= 0.5 - 1e-9,
            "null-space rhs component must be reported, got {}",
            step.null_rhs_inf
        );
        // The identified direction takes its exact Newton component (1/2).
        assert!((step.delta[0] - 0.5).abs() < 1e-10);
        assert!(step.delta[1].abs() < 1e-10, "null coordinate left at 0");
    }

    /// #2977: a Newton decrement settles within the rounding its own inputs
    /// carry, and a decrement well above that band does not.
    ///
    /// On a diagonal `H` with metric `D` the whitened eigenbasis is the
    /// coordinate basis, so each mode's band has a closed form to check against:
    /// `½ [b̃ (2|c| + b̃)/γ + (|c| + b̃)² f / (γ (γ − f))]` with `c = rᵢ/√Dᵢ`,
    /// `b̃ = bᵢ/√Dᵢ`, `γ = Hᵢᵢ/Dᵢ` and `f` the spectrum's numerical floor, plus the
    /// sum's own rounding. A right-hand side read to within `b ~ 1e-5` and lying
    /// inside that band promises a decrement of `2.0e-11`: the objective-scaled
    /// bar `64ε(1 + 2|f|)` at `f = 0` is `1.4e-14` and refuses it, while the band,
    /// `~1e-10`, settles it. The same system at a right-hand side `1e-3`, far
    /// outside its band, promises `1.75e-6` and does not settle.
    #[test]
    pub(crate) fn a_decrement_within_its_rounding_band_settles_and_one_above_it_does_not_2977() {
        let h = array![[3.0, 0.0], [0.0, 8.0]];
        let d = array![1.0, 4.0];
        let rhs_band = array![1.0e-5, 2.0e-5];
        let within = array![6.0e-6, -1.5e-5];
        let spectrum =
            WhitenedHessianSpectrum::decompose(&h, &within, &d, KKT_REFUSAL_RANK_TOL).unwrap();
        let bands = spectrum.decrement_rounding_bands(&rhs_band).unwrap();
        let floor = spectrum.numerical_floor;
        let mode = |r: f64, b: f64, h: f64, d: f64| {
            let (c, band, gamma) = (r.abs() / d.sqrt(), b / d.sqrt(), h / d);
            0.5 * (band * (2.0 * c + band) / gamma
                + (c + band).powi(2) * floor / (gamma * (gamma - floor)))
        };
        let decrement = spectrum.newton_decrement();
        let expected = mode(within[0], rhs_band[0], 3.0, 1.0)
            + mode(within[1], rhs_band[1], 8.0, 4.0)
            + gam_linalg::roundoff::accumulation_growth(2) * decrement;
        assert!(
            (bands.identified - expected).abs() <= 1e-12 * expected,
            "identified band {} against the closed form {expected}",
            bands.identified
        );
        assert_eq!(bands.weakly_identified, 0.0, "no mode is weakly identified here");
        let literal = 64.0 * f64::EPSILON;
        assert!(
            decrement > literal,
            "the fixture's decrement {decrement:.3e} must exceed the literal bar {literal:.3e}"
        );
        assert!(
            decrement <= bands.identified,
            "a decrement {decrement:.3e} of a right-hand side inside its own band must settle \
             within that band {:.3e}",
            bands.identified
        );
        // Negative control: the same system read far outside its band still
        // promises a correction.
        let descending = array![3.0e-3, -2.0e-3];
        let spectrum =
            WhitenedHessianSpectrum::decompose(&h, &descending, &d, KKT_REFUSAL_RANK_TOL).unwrap();
        let bands = spectrum.decrement_rounding_bands(&rhs_band).unwrap();
        assert!(
            spectrum.newton_decrement() > bands.identified,
            "a decrement {:.3e} far above its band {:.3e} must not settle",
            spectrum.newton_decrement(),
            bands.identified
        );
        // A band of the wrong width is refused, not read.
        assert!(spectrum.decrement_rounding_bands(&array![1.0e-5]).is_err());
    }

    /// gam#979/#1449 (completes #1082): a weakly-identified mode below the
    /// penalty-inflated `null_cutoff` but ABOVE the machine-rank
    /// `numerical_floor` is now RESOLVED by the modified-Newton STEP (the
    /// regularized coefficient the Moré–Sorensen λ bounds), while the
    /// convergence CERTIFICATE (`newton_decrement`) still
    /// classifies it as gauge on `null_cutoff`. That asymmetry is exactly the
    /// fix: the step moves the mode the certificate would otherwise wait on
    /// forever, closing the step/cert deadlock. (Pre-#979 the STEP dropped it —
    /// the #1082 over-conservative half — which against the hardened #1449
    /// certificate deadlocked the coupled solve at the cycle cap.)
    #[test]
    pub(crate) fn rank_tolerance_band_mode_resolved_by_step_kept_out_of_cert_979() {
        let h = array![[1.0, 0.0], [0.0, 1e-12]];
        let rhs = array![1.0, 0.5];
        let d = array![1.0, 1.0];
        let spec = WhitenedHessianSpectrum::decompose(&h, &rhs, &d, KKT_REFUSAL_RANK_TOL).unwrap();

        // γ=1e-12 sits in the weakly-identified band:
        // numerical_floor (≈3.1e-16) < 1e-12 ≤ null_cutoff (=1e-10).
        assert!(
            spec.null_cutoff >= KKT_REFUSAL_RANK_TOL,
            "rank tolerance must set the null cutoff; got {}",
            spec.null_cutoff
        );
        assert!(
            spec.numerical_floor < 1e-12 && 1e-12 <= spec.null_cutoff,
            "γ=1e-12 must be in the band (numerical_floor={} null_cutoff={})",
            spec.numerical_floor,
            spec.null_cutoff
        );

        // STEP side: the band mode is RESOLVED, not dropped. `nullity` counts
        // only the (empty) machine-rank null space, nothing is excluded from
        // the step, coordinate 1 carries a real component, and the Moré–Sorensen
        // λ holds the step on the trust boundary (finite — not the ~5e11 raw
        // Newton step for a 1e-12 curvature).
        let step = spec.trust_region_step(1e6);
        assert_eq!(step.nullity, 0, "no machine-rank-null direction here");
        assert!(
            step.null_rhs_inf < 1e-9,
            "the step excludes no residual now; got {}",
            step.null_rhs_inf
        );
        assert!(
            step.delta[1].abs() > 1e-9,
            "the band mode must be resolved (non-zero step component); got {}",
            step.delta[1]
        );
        let step_norm = (step.delta[0] * step.delta[0] + step.delta[1] * step.delta[1]).sqrt();
        assert!(
            step_norm > 0.9e6 && step_norm < 1.1e6,
            "the regularized step sits on the trust boundary, ‖δ‖={step_norm}"
        );

        // CERT side UNCHANGED (still keyed on null_cutoff): the decrement
        // excludes the band mode and the audit witness reports its residual, so
        // the decrement-only stopping decision is byte-identical to before.
        let decrement = spec.newton_decrement();
        assert!(
            (decrement - 0.5).abs() < 1e-10,
            "decrement still excludes the near-null gauge mode; got {decrement}"
        );
    }

    /// gam#1449: a mode the raw decrement excludes (`|γ| ≤ null_cutoff`) but that
    /// has GENUINE curvature (above the machine-rank `numerical_floor`) and real
    /// signal carries real achievable improvement `c²/(2|γ|)` — it must be
    /// surfaced by `weakly_identified_decrement` so the conditioning-robust gate
    /// blocks premature certification, while a mode below `numerical_floor` (true
    /// numerical null) must contribute nothing.
    #[test]
    pub(crate) fn weakly_identified_real_mode_blocks_premature_certification() {
        // λ_max = 1, p = 2 ⇒ numerical_floor = 1·√2·ε ≈ 3.1e-16,
        // null_cutoff = max(rank_tol·λ_max, floor) = KKT_REFUSAL_RANK_TOL = 1e-10.
        // γ = 1e-12 is in the WEAK band: above numerical_floor, below null_cutoff.
        // (γ must sit STRICTLY below null_cutoff — a γ placed *at* the 1e-10
        // cutoff lands on the `|γ| <= null_cutoff` boundary, where eigh round-off
        // can return it marginally above and the raw decrement would wrongly keep
        // it, inflating the decrement to c²/(2γ) instead of excluding the mode.)
        let h = array![[1.0, 0.0], [0.0, 1e-12]];
        let rhs = array![1.0, 0.5];
        let d = array![1.0, 1.0];
        let spec = WhitenedHessianSpectrum::decompose(&h, &rhs, &d, KKT_REFUSAL_RANK_TOL).unwrap();

        // The weak mode is excluded from the step and the raw decrement.
        let raw = spec.newton_decrement();
        assert!(
            (raw - 0.5).abs() < 1e-9,
            "raw decrement excludes the weak mode; got {raw}"
        );

        // ...but its real achievable improvement c²/(2γ) = 0.25/(2·1e-12) is huge,
        // so the conditioning-robust decrement is large and blocks the certificate.
        let weak = spec.weakly_identified_decrement();
        assert!(
            weak > 1e8,
            "weakly-identified real mode must surface its achievable improvement; got {weak}"
        );

        // A genuine numerical-null mode (below numerical_floor) contributes
        // nothing: γ = 1e-300 ≪ floor, so it is true gauge, not weakly identified.
        let h_null = array![[1.0, 0.0], [0.0, 1e-300]];
        let spec_null =
            WhitenedHessianSpectrum::decompose(&h_null, &rhs, &d, KKT_REFUSAL_RANK_TOL).unwrap();
        let weak_null = spec_null.weakly_identified_decrement();
        assert!(
            weak_null < 1e-12,
            "true numerical-null mode must not register as weakly identified; got {weak_null}"
        );
    }

    /// gam#2600: the hard-case fill exists to EXPLOIT negative curvature, so it
    /// must not pad the step out to the trust boundary along a pole whose
    /// curvature this same object classifies as unidentified. Step-side
    /// counterpart of `weakly_identified_real_mode_blocks_premature_certification`
    /// above: that one pins what the weak band means to the CERTIFICATE, this one
    /// pins what it means to the DIRECTION the step travels.
    #[test]
    pub(crate) fn hard_case_fill_requires_resolvable_negative_curvature_2600() {
        // λ_max = 1, p = 2 ⇒ numerical_floor ≈ 3.1e-16, null_cutoff = 1e-10.
        // γ = [1, -1e-12]: the minimum is NEGATIVE but inside the weak band, so
        // it carries no resolvable curvature, and `c` is exactly zero there, so
        // the fill has no linear payoff either. Filling to the radius would buy
        // ½·1e-12·r² — nothing — while forcing ‖δ‖ = r and handing the radius
        // controller a boundary hit that is true at every radius.
        let h = array![[1.0, 0.0], [0.0, -1.0e-12]];
        let rhs = array![1.0, 0.0];
        let d = array![1.0, 1.0];
        let spec = WhitenedHessianSpectrum::decompose(&h, &rhs, &d, KKT_REFUSAL_RANK_TOL).unwrap();
        let radius = 1.0e3;
        let step = spec.trust_region_step(radius);
        let norm = step.delta.dot(&step.delta).sqrt();
        // The Moore-Penrose base is the Newton step on the one identified mode,
        // `c[0]/(γ[0]+λ_lo) = 1/(1+1e-12) ≈ 1` — nowhere near the radius.
        assert!(
            (norm - 1.0).abs() < 1.0e-6,
            "a null-curvature pole must yield the minimum-norm base, not a \
             radius-filling step; norm={norm} against r={radius}"
        );

        // A resolvably negative pole still earns the fill: at γ = -1e-2, eight
        // orders above `null_cutoff`, travelling the radius reduces the model by
        // ½·1e-2·r², so the boundary solution is the right answer.
        let h_real = array![[1.0, 0.0], [0.0, -1.0e-2]];
        let spec_real =
            WhitenedHessianSpectrum::decompose(&h_real, &rhs, &d, KKT_REFUSAL_RANK_TOL).unwrap();
        let step_real = spec_real.trust_region_step(radius);
        let norm_real = step_real.delta.dot(&step_real.delta).sqrt();
        assert!(
            (norm_real - radius).abs() <= 1.0e-6 * radius,
            "a resolvably negative pole must still fill to the boundary; \
             norm={norm_real} against r={radius}"
        );
    }

    /// gam#979 (3-D CTN κ gate): when the hard case declines the fill, the step is
    /// the minimum-norm base at `λ_lo = −γ_min`, inside the ball with a positive
    /// shift. That shift is a within-resolution convexification, not a boundary
    /// multiplier, and the step publishes the resolution it declined at so a
    /// constrained caller can judge complementarity there. A resolvably negative
    /// pole's shift stays above that resolution.
    #[test]
    pub(crate) fn declined_hard_case_fill_publishes_its_curvature_resolution_979() {
        let rhs = array![1.0, 0.0];
        let d = array![1.0, 1.0];
        let radius = 1.0e3;
        let h = array![[1.0, 0.0], [0.0, -1.0e-12]];
        let spec = WhitenedHessianSpectrum::decompose(&h, &rhs, &d, KKT_REFUSAL_RANK_TOL).unwrap();
        let step = spec.trust_region_step(radius);
        let shift = step.trust_region_shift.expect("trust-region solution");
        let norm = step.delta.dot(&step.delta).sqrt();
        assert!(
            shift > 0.0 && norm < radius,
            "the declined fill is an interior step with a positive shift: shift={shift:e}, \
             norm={norm}"
        );
        assert!(
            shift <= step.trust_region_curvature_resolution,
            "the declined fill's shift {shift:e} exceeds the curvature resolution it declined at \
             {:e}",
            step.trust_region_curvature_resolution
        );

        let h_real = array![[1.0, 0.0], [0.0, -1.0e-2]];
        let spec_real =
            WhitenedHessianSpectrum::decompose(&h_real, &rhs, &d, KKT_REFUSAL_RANK_TOL).unwrap();
        let step_real = spec_real.trust_region_step(radius);
        let shift_real = step_real.trust_region_shift.expect("trust-region solution");
        assert!(
            shift_real > step_real.trust_region_curvature_resolution,
            "a resolvably negative pole's shift {shift_real:e} must stay above the resolution {:e}",
            step_real.trust_region_curvature_resolution
        );
    }

    /// Non-identity metric: the boundary is measured in the `D` norm, so a step
    /// with a large lightly-weighted coordinate is admissible.
    #[test]
    pub(crate) fn respects_non_identity_metric() {
        let h = array![[2.0, 0.0], [0.0, 8.0]];
        let rhs = array![1.0, 1.0];
        let d = array![1.0, 16.0];
        let spec = WhitenedHessianSpectrum::decompose(&h, &rhs, &d, KKT_REFUSAL_RANK_TOL).unwrap();
        let r = 0.2;
        let step = spec.trust_region_step(r);
        let norm = metric_norm(&step.delta, &d);
        assert!(
            (norm - r).abs() < 1e-8,
            "step must lie on the D-metric boundary, ‖δ‖_D={norm} vs r={r}"
        );
    }

    /// Shrinking the radius re-solves the subproblem (the direction bends toward
    /// the gradient) rather than rescaling a fixed direction — the property the
    /// dogleg/truncation lacked. A halved radius must not merely halve the step.
    #[test]
    pub(crate) fn radius_shrink_bends_direction_not_just_scale() {
        let h = array![[50.0, 0.0], [0.0, 0.5]];
        let rhs = array![1.0, 1.0];
        let d = array![1.0, 1.0];
        let spec = WhitenedHessianSpectrum::decompose(&h, &rhs, &d, KKT_REFUSAL_RANK_TOL).unwrap();
        let big = spec.trust_region_step(1.0).delta;
        let small = spec.trust_region_step(0.25).delta;
        // Direction (unit vectors) must differ: a pure truncation keeps the
        // direction fixed; the exact subproblem rotates toward the steep mode.
        let big_u = &big / metric_norm(&big, &d);
        let small_u = &small / metric_norm(&small, &d);
        let cos = big_u.dot(&small_u);
        assert!(
            cos < 0.9999,
            "exact TR step must bend the direction under radius shrink (cos={cos})"
        );
    }

    /// gam#979/#1449 (completes #1082) — end-to-end in the BADLY-SCALED regime:
    /// `null_cutoff = max(rank_tol·λ_max, numerical_floor)` scales with `λ_max`,
    /// so on an ill-conditioned penalized Hessian `rank_tol·λ_max` grows large
    /// enough to swallow a mode with small-but-REAL curvature AND real signal.
    /// The CERTIFICATE keeps that (conservative) `null_cutoff` classification —
    /// but the STEP now resolves the mode at the machine-rank `numerical_floor`,
    /// taking its exact Newton component. That is the fix: the step moves the
    /// mode, so `weakly_identified_decrement` → 0 and the certificate clears,
    /// instead of the pre-#979 deadlock (step dropped it — #1082 — while the
    /// hardened #1449 gate refused to certify it).
    ///
    /// Concrete regime: `H = diag(1e12, 1.0)`, `D = I` (whitened spectrum == H),
    /// `rhs = (1, 0.5)`. Then `λ_max = 1e12`, `numerical_floor = 1e12·√2·ε ≈
    /// 3.1e-4`, `null_cutoff = max(1e-10·1e12, 3.1e-4) = 100`. The `γ = 1.0` mode
    /// is a quadrillion times above the machine-rank floor and carries real
    /// signal `c = 0.5`, so the STEP resolves it to `c/γ = 0.5`; the CERT still
    /// excludes it (`1.0 ≤ 100`) and the conditioning-robust decrement recovers
    /// its `c²/(2γ) = 0.125` improvement.
    #[test]
    pub(crate) fn badly_scaled_band_mode_now_resolved_by_step_cert_stays_robust_979() {
        // Badly-scaled: λ_max = 1e12 inflates rank_tol·λ_max to 100.
        let h = array![[1.0e12, 0.0], [0.0, 1.0]];
        let rhs = array![1.0, 0.5];
        let d = array![1.0, 1.0]; // identity metric ⇒ whitened spectrum == H
        let spec = WhitenedHessianSpectrum::decompose(&h, &rhs, &d, KKT_REFUSAL_RANK_TOL).unwrap();

        // 1. The cutoff is driven by rank_tol·λ_max (NOT the machine floor), and
        //    it is large enough to swallow the γ = 1.0 mode for the CERTIFICATE.
        let numerical_floor = 1.0e12 * (2.0_f64).sqrt() * f64::EPSILON;
        assert!(
            spec.null_cutoff >= 1.0,
            "badly-scaled cutoff must exceed the real mode's curvature; \
             null_cutoff={} (numerical_floor={})",
            spec.null_cutoff,
            numerical_floor,
        );
        assert!(
            spec.null_cutoff > numerical_floor * 1.0e3,
            "cutoff must be set by rank_tol·λ_max, not the machine-rank floor; \
             null_cutoff={} numerical_floor={}",
            spec.null_cutoff,
            numerical_floor,
        );

        // 2. STEP side (gam#979 fix): the γ=1 mode is RESOLVED, not discarded.
        //    Unconstrained, the modified-Newton step takes its exact component
        //    δ[1] = c/γ = 0.5/1 = 0.5, and nullity counts only the (empty)
        //    machine-rank null space — γ=1 ≫ numerical_floor.
        let untruncated_delta1 = rhs[1] / h[[1, 1]]; // diagonal ⇒ exact = 0.5
        let step = spec.trust_region_step(f64::INFINITY);
        assert_eq!(
            step.nullity, 0,
            "γ=1 ≫ numerical_floor is resolved, not classified null"
        );
        assert!(
            (step.delta[1] - untruncated_delta1).abs() < 1e-10,
            "the step now resolves the real mode to its exact value \
             {untruncated_delta1}; got δ[1]={}",
            step.delta[1],
        );

        // 4. The raw Newton decrement IGNORES the discarded mode entirely, so on
        //    a residual-stall window it would falsely certify convergence: it
        //    only sees the γ=1e12 mode's tiny improvement c²/(2γ) ≈ 4.2e-25.
        // c²/(2γ) for the surviving γ=1e12 mode is 1/(2e12) ≈ 5e-13.
        let raw = spec.newton_decrement();
        assert!(
            raw < 1e-10,
            "raw decrement is below any realistic objective_tol and would \
             certify; raw={raw}"
        );


        // 6. THE FIX (gam#1449): the conditioning-robust decrement re-includes
        //    the genuinely-curved (above numerical_floor) excluded band, so it
        //    recovers the real achievable improvement c²/(2γ) = 0.25/2 = 0.125.
        //    The certificate gate requires THIS to be ≤ objective_tol too, so a
        //    weakly-identified real mode now BLOCKS premature certification.
        let weak = spec.weakly_identified_decrement();
        assert!(
            (weak - 0.125).abs() < 1e-9,
            "conditioning-robust decrement must recover the real mode's \
             achievable improvement c²/(2γ)=0.125; got {weak}"
        );

        // Contract for the certificate gate (inner_blockwise_fit.rs): with a
        // realistic objective_tol the raw decrement passes (would certify) but
        // the conditioning-robust decrement does NOT, so the combined gate
        // refuses to certify — the real mode is no longer silently discarded
        // from the convergence decision.
        let objective_tol = 1e-8;
        assert!(
            raw <= objective_tol,
            "raw decrement alone would have certified (raw={raw} ≤ {objective_tol})"
        );
        assert!(
            weak > objective_tol,
            "hardened gate must block certification on the real weak mode \
             (weak={weak} > {objective_tol})"
        );
    }
}
#[cfg(test)]
mod kkt_refusal_spectrum_format_tests {
    use super::*;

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

/// The CG route of one joint-Newton step: its iteration budget and the
/// condition bound the budget came from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct JointPcgRoute {
    pub(crate) iterations: usize,
    pub(crate) condition: f64,
}

impl JointPcgConditionRecord {
    /// The record of a positive-definite `H + S`. A spectrum whose smallest
    /// eigenvalue is at or below its machine-rank floor `λ_max·√p·ε` (or is not
    /// finite) is numerically singular and gives CG no condition number, so it
    /// records nothing and the next step stays dense.
    pub(crate) fn from_spectrum(
        spectrum: &whitened_spectrum::WhitenedHessianSpectrum,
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
    /// `P = M^{-½}(H + S + rI)M^{-½}` for the Jacobi preconditioner `M`, at the
    /// Hessian this record measured.
    ///
    /// With `E² = D/M`, `M^{-½}(H + S)M^{-½} = E B E`, whose eigenvalues lie in
    /// `[lower·min E², upper·max E²]` (Ostrowski). The ridge adds `r·M^{-1}`, whose
    /// eigenvalues lie in `[r/max M, r/min M]`, and Weyl bounds the sum. The bound
    /// is exact for the recorded `H`; it does not account for the change of `H`
    /// between that step's `β` and this one.
    pub(crate) fn preconditioned_condition(
        &self,
        preconditioner: &Array1<f64>,
        ridge: f64,
    ) -> Option<f64> {
        if preconditioner.len() != self.metric.len() || !(ridge.is_finite() && ridge >= 0.0) {
            return None;
        }
        let mut e2_min = f64::INFINITY;
        let mut e2_max = 0.0_f64;
        let mut m_min = f64::INFINITY;
        let mut m_max = 0.0_f64;
        for (&d, &m) in self.metric.iter().zip(preconditioner.iter()) {
            if !(m.is_finite() && m > 0.0) {
                return None;
            }
            let e2 = d / m;
            e2_min = e2_min.min(e2);
            e2_max = e2_max.max(e2);
            m_min = m_min.min(m);
            m_max = m_max.max(m);
        }
        let low = self.lower * e2_min + ridge / m_max;
        let high = self.upper * e2_max + ridge / m_min;
        let condition = high / low;
        (condition.is_finite() && low > 0.0).then_some(condition.max(1.0))
    }

    /// The CG route when it is cheaper than the dense one.
    ///
    /// CG needs [`gam_linalg::pcg::pcg_iteration_bound`] iterations at the
    /// forcing tolerance `rel_tol` and spends [`gam_linalg::pcg::pcg_products`]
    /// of them. The route is CG only when that is fewer than `dense_products`,
    /// the dense route's cost in products; otherwise it is `None` and the step
    /// goes dense.
    pub(crate) fn cg_route(
        &self,
        preconditioner: &Array1<f64>,
        ridge: f64,
        rel_tol: f64,
        dense_products: usize,
    ) -> Option<JointPcgRoute> {
        let condition = self.preconditioned_condition(preconditioner, ridge)?;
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
        (gam_linalg::pcg::pcg_products(iterations) < dense_products).then_some(JointPcgRoute {
            iterations,
            condition,
        })
    }
}

/// `out = (H + S + ridge·I)·vector`, with `penalty` as scratch space.
pub(crate) fn apply_joint_penalized_hessian_into(
    source: &JointHessianSource,
    ranges: &[(usize, usize)],
    s_lambdas: &[Array2<f64>],
    diagonal_ridge: f64,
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
        diagonal_ridge,
        penalty_scratch,
        joint_full_width,
    );
    *out += &*penalty_scratch;
    Ok(())
}

pub(crate) fn stabilized_joint_solver_diagonal_ridge<F: CustomFamily + ?Sized>(
    family: &F,
    source: &JointHessianSource,
    ranges: &[(usize, usize)],
    s_lambdas: &[Array2<f64>],
    base_diagonal_ridge: f64,
    ridge_floor: f64,
    joint_full_width: Option<&gam_problem::JointPenaltyBundle>,
) -> f64 {
    if use_exact_newton_strict_spd(family) {
        return base_diagonal_ridge;
    }
    let JointHessianSource::Dense(h_joint) = source else {
        return base_diagonal_ridge;
    };
    let mut lhs = h_joint.clone();
    add_joint_penalty_to_matrix(
        &mut lhs,
        ranges,
        s_lambdas,
        base_diagonal_ridge,
        joint_full_width,
    );
    // The penalty added above is positive-semidefinite by construction (each
    // block penalty is `λ_k·S_k` with `λ_k = exp(ρ_k) > 0` and `S_k ⪰ 0`, plus a
    // non-negative diagonal ridge). Indefiniteness of the penalized Hessian can
    // therefore only originate in the data Hessian `h_joint`, so the stabilizing
    // shift is bounded by the data Hessian's curvature — NOT the penalty's. Pass
    // `h_joint` as the Gershgorin source so the shift stays `O(data scale)` even
    // when the penalty is heavily over-smoothed (gam#979; see the function doc).
    let shift =
        exact_newton_stabilizing_shift_psd_penalized(&lhs, h_joint, ridge_floor).unwrap_or(0.0);
    if shift > 0.0 {
        log::trace!(
            "[PIRLS/joint-Newton] stabilized dense penalized Hessian with diagonal shift {:.3e}",
            shift
        );
    }
    base_diagonal_ridge + shift
}

pub(crate) fn joint_quadratic_predicted_reduction(
    rhs: &Array1<f64>,
    hpen_delta: &Array1<f64>,
    delta: &Array1<f64>,
) -> f64 {
    rhs.dot(delta) - 0.5 * delta.dot(hpen_delta)
}

/// The quadratic model's decrease at its minimum along the ray through
/// `delta`, when that minimum lies beyond `delta`; otherwise the decrease at
/// `delta` itself.
///
/// Along `t·delta` the model decrease is `t·s − ½t²κ` with `s = rhs·delta`
/// and `κ = delta·H·delta`. With `κ > 0` it peaks at `t* = s/κ` at `s²/(2κ)`.
/// `t* > 1` means the step stopped short of the model's own minimum along its
/// direction, so a larger region would buy exactly that much more predicted
/// decrease — it is the trust-region growth decision's evidence, where the
/// decrease AT `delta` is the gain ratio's (gam#2714). Scale-invariant in
/// `delta`, so a chord truncated to the radius reads the same number as the
/// full proposal it was cut from. With `κ ≤ 0` the ray has no minimum and
/// with `t* ≤ 1` the step already reached it, and in both cases the decrease
/// at `delta` is returned unchanged.
pub(crate) fn joint_quadratic_reduction_along_ray(
    rhs: &Array1<f64>,
    hpen_delta: &Array1<f64>,
    delta: &Array1<f64>,
) -> f64 {
    let slope = rhs.dot(delta);
    let curvature = delta.dot(hpen_delta);
    if curvature > 0.0 && slope > curvature {
        slope * slope / (2.0 * curvature)
    } else {
        slope - 0.5 * curvature
    }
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
    Option<Array1<f64>>,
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
            Some(joint_eval.gradient),
            None,
            Some(Arc::clone(workspace_ref)),
        ));
    }
    if let Some(joint_eval) = family.exact_newton_joint_gradient_evaluation(states, specs)? {
        return Ok((
            joint_eval.log_likelihood,
            Some(joint_eval.gradient),
            None,
            workspace,
        ));
    }
    let eval = family.evaluate(states)?;
    let log_likelihood = eval.log_likelihood;
    let gradient = exact_newton_joint_gradient_from_eval(&eval, specs, states)?;
    Ok((log_likelihood, gradient, Some(eval), workspace))
}

pub(crate) fn require_projected_kkt_residual(
    residual: Option<ProjectedKktResidual>,
    context: &str,
) -> Result<ProjectedKktResidual, CustomFamilyError> {
    match residual {
        Some(residual) => Ok(residual),
        None => Err(CustomFamilyError::UnsupportedConfiguration { reason: format!(
            "{context}: converged joint-Newton exact inner solve did not produce a projected KKT \
             residual; refusing to assemble REML/LAML derivatives without the IFT correction input"
        ) }),
    }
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
        add_joint_penalty_to_matrix(&mut h_penalized, &ranges, &s_lambdas, 0.0, None);

        let condition = 1.0 / WEAK_CURVATURE;
        assert!(
            (condition / 2.0e14 - 1.0).abs() <= 8.0 * f64::EPSILON,
            "fixture condition must be 2e14, got {condition:.16e}"
        );

        let mut rhs = Array1::<f64>::zeros(P);
        rhs[WEAK_INDEX] = 0.25;
        let metric = Array1::<f64>::ones(P);
        let spectrum = whitened_spectrum::WhitenedHessianSpectrum::decompose(
            &h_penalized,
            &rhs,
            &metric,
            KKT_REFUSAL_RANK_TOL,
        )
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
        assert_eq!(
            step.nullity, 0,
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
mod constrained_numerical_fixed_point_tests {
    // Reproduces the gam#2358 gaussian/binomial location-scale monotone-wiggle
    // seed numerics: the OBJECTIVE has reached its machine-eps floor with an exact
    // local quadratic model, but the accepted step floors a HAIR above its own
    // eps floor `64·eps·|β|` (gauge drift through the active-set QP + line search)
    // — well below the scale-aware `step_tol`. The fixed-point predicate MUST fire
    // (the old code additionally demanded `accepted_step_inf ≤ 64·eps·|β|`, which
    // this iterate never reaches, so a genuine constrained KKT point was refused
    // and the fit aborted at the seed).
    #[test]
    fn accepts_objective_eps_floor_with_gauge_drift_step_above_eps_step_floor_2358() {
        // Measured on the failing gaussian reference-flow seed.
        let objective_change = 1.421e-13;
        let objective_floor = 1.10e-12; // 64*eps*(1+|obj|), |obj| ~ 76.5
        let scalar_model_relerr = 9.425e-13;
        // The model arm's bound at this iterate: the endpoints' own rounding
        // ceiling, which at `|predicted| < 1` is the ceiling itself.
        let model_relerr_bound = objective_floor;
        let accepted_step_inf = 7.994e-14; // 1.69x the eps step floor 4.73e-14 ...
        let step_tol = 4.328e-11; // ... but 540x BELOW step_tol
        assert!(
            constrained_numerical_fixed_point_reached(
                objective_change,
                objective_floor,
                scalar_model_relerr,
                model_relerr_bound,
                accepted_step_inf,
                step_tol,
            ),
            "a constrained KKT point whose objective is at its machine-eps floor must be \
             recognised as a numerical fixed point even though the accepted step floors a \
             hair above 64*eps*|β| (gauge drift), so long as it is <= step_tol"
        );
    }

    // The strict machine-eps step floor is a SUBSET: an iterate at both floors is
    // (still) a fixed point.
    #[test]
    fn accepts_when_step_also_at_eps_floor() {
        assert!(constrained_numerical_fixed_point_reached(
            1e-14, 1e-12, 1e-10, 1e-9, 4.0e-14, 4.3e-11,
        ));
    }

    // A still-DESCENDING iterate — |Δobjective| ABOVE the machine-eps objective
    // floor — must NOT be certified, however tiny its accepted step. This is the
    // guard that keeps a genuinely non-converged solve from being accepted early.
    #[test]
    fn rejects_when_objective_still_descending_above_eps_floor() {
        let objective_floor = 1.10e-12;
        // |Δobjective| = 3.7e-1 (a big descent step, the early cycles of the seed
        // solve): far above the eps objective floor ⇒ NOT a fixed point.
        assert!(!constrained_numerical_fixed_point_reached(
            3.7e-1,
            objective_floor,
            1e-12,
            objective_floor,
            8e-14,
            4.3e-11,
        ));
        // Even a near-eps but strictly-above descent still fails.
        assert!(!constrained_numerical_fixed_point_reached(
            2.0e-12,
            objective_floor,
            1e-12,
            objective_floor,
            8e-14,
            4.3e-11,
        ));
    }

    // A large accepted step (still moving meaningfully, above step_tol) is not a
    // fixed point regardless of a transiently-flat objective.
    #[test]
    fn rejects_when_accepted_step_exceeds_step_tol() {
        assert!(!constrained_numerical_fixed_point_reached(
            1e-13, 1.10e-12, 1e-12, 1e-9, 1e-6, 4.3e-11,
        ));
    }

    // An inexact local quadratic model — a relative error above the bound the
    // endpoints' rounding allows — means the Hessian/gradient are not trustworthy
    // at this β, so "objective flat" is not a reliable fixed-point signal.
    #[test]
    fn rejects_when_local_model_is_inexact() {
        assert!(!constrained_numerical_fixed_point_reached(
            1e-13, 1.10e-12, 1e-2, 1.10e-12, 8e-14, 4.3e-11,
        ));
    }

    // A non-finite accepted step (diverged) is never a fixed point.
    #[test]
    fn rejects_non_finite_step() {
        assert!(!constrained_numerical_fixed_point_reached(
            1e-13,
            1.10e-12,
            1e-12,
            1e-9,
            f64::INFINITY,
            4.3e-11,
        ));
    }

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
    use super::whitened_spectrum::WhitenedHessianSpectrum;
    use super::{JointPcgConditionRecord, KKT_REFUSAL_RANK_TOL};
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
        let spectrum =
            WhitenedHessianSpectrum::decompose(hessian, &rhs, metric, KKT_REFUSAL_RANK_TOL)
                .expect("a finite symmetric matrix decomposes");
        JointPcgConditionRecord::from_spectrum(&spectrum)
    }

    /// The exact condition number of `M^{-½}(A + rI)M^{-½}`.
    fn preconditioned_condition(a: &Array2<f64>, preconditioner: &Array1<f64>, ridge: f64) -> f64 {
        let p = preconditioner.len();
        let mut operator = a.clone();
        for i in 0..p {
            operator[[i, i]] += ridge;
        }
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
            KKT_REFUSAL_RANK_TOL,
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
            .preconditioned_condition(&metric, 0.0)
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
        for (preconditioner, ridge) in [
            (Array1::from(geometric(1.0, 5.0, p)), 0.0),
            (Array1::from(geometric(40.0, 0.1, p)), 1e-3),
            (metric.mapv(|d| d * 3.0), 2.0),
        ] {
            let exact = preconditioned_condition(&a, &preconditioner, ridge);
            let bound = recorded
                .preconditioned_condition(&preconditioner, ridge)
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
        let route = tame
            .cg_route(&metric, 0.0, 1e-6, products + 1)
            .expect("a bound below the dense cost routes to CG");
        assert_eq!(route.iterations, iterations);
        assert!((route.condition / 10.0 - 1.0).abs() < 1e-9);
        assert!(
            tame.cg_route(&metric, 0.0, 1e-6, products).is_none(),
            "a bound that costs as much as the dense route goes dense"
        );
        let stiff = record(&planted_hessian(&geometric(1.0, 1e10, p), &metric), &metric)
            .expect("a positive-definite Hessian records");
        assert!(
            stiff.cg_route(&metric, 0.0, 1e-6, products + 1).is_none(),
            "an ill-conditioned bound goes dense"
        );
    }
}
