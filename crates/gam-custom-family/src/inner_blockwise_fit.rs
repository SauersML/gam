//! The blockwise inner-fit driver (`inner_blockwise_fit`) and inner-result
//! assembly, split out of
//! `outer_objective.rs` by concern (#1145). Re-exported via
//! `custom_family` so existing paths stay stable.

use super::blockwise_solve::BlockWorkingSetUpdaterExt;
use super::*;
use gam_solve::row_measure::RowSubsampleMaskExt;

mod exact_joint_fit;

use exact_joint_fit::fit_exact_joint;

/// The certified product requested from one coefficient solve.
///
/// A continuation waypoint needs the exact constrained coefficient mode (and
/// its KKT/returned-curvature certificate) to warm-start the next waypoint. It
/// does not need a Laplace scalar. Keeping that distinction typed prevents an
/// interior corrector from paying for determinant artifacts that no caller can
/// consume, without weakening any fact that makes the returned coefficient
/// state a mode.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum InnerFitProduct {
    LaplaceReady,
    CoefficientMode,
}

impl InnerFitProduct {
    fn requires_laplace_artifacts(self) -> bool {
        self == Self::LaplaceReady
    }
}

/// Ownership boundary for the authoritative coupled exact-joint engine.
///
/// The outer driver owns route selection and common setup. Once it selects the
/// exact-joint route, this carrier transfers the complete initialized inner
/// state to that engine; the engine always returns a complete inner result and
/// never falls through to the distinct coordinate/blockwise algorithm.
struct ExactJointFitContext<'a, F> {
    family: &'a F,
    specs: &'a [ParameterBlockSpec],
    block_log_lambdas: &'a [Array1<f64>],
    options: &'a BlockwiseFitOptions,
    states: Vec<ParameterBlockState>,
    s_lambdas: Vec<Array2<f64>>,
    penalty_roots: BlockPenaltyRoots,
    joint_bundle: Option<&'a gam_problem::JointPenaltyBundle>,
    lastobjective: f64,
    converged: bool,
    cycles_done: usize,
    terminal_convergence_state: Option<gam_problem::InnerConvergenceTerminalState>,
    inner_tol: f64,
    inner_max_cycles: usize,
    cached_active_sets: Vec<Option<Vec<usize>>>,
    current_log_likelihood: f64,
    cached_eval: Option<FamilyEvaluation>,
    cached_joint_gradient: Option<Array1<f64>>,
    cached_joint_workspace: Option<Arc<dyn ExactNewtonJointHessianWorkspace>>,
    cached_joint_hessian_source: Option<JointHessianSource>,
    objective_state: crate::assembly::InnerObjectiveState,
    joint_workspace_requested: bool,
    joint_pcg_attempt: gam_linalg::pcg::PcgAttempt,
    total_joint_n: usize,
    prelude_log: bool,
    inner_started: &'a std::time::Instant,
    last_residual_tol: f64,
    product: InnerFitProduct,
}

pub(crate) fn beta_cache_keys_match_bitwise(lhs: &Array1<f64>, rhs: &Array1<f64>) -> bool {
    lhs.len() == rhs.len()
        && lhs
            .iter()
            .zip(rhs.iter())
            .all(|(left, right)| left.to_bits() == right.to_bits())
}

pub(crate) struct ExactJointModeCurvatureCertificate {
    pub(crate) workspace: Option<Arc<dyn ExactNewtonJointHessianWorkspace>>,
    pub(crate) minimum_whitened_eigenvalue: f64,
    pub(crate) numerical_floor: f64,
    /// Whether this certificate actually assembled the active Jeffreys
    /// second-order completion. This is causal accounting, not a proxy based
    /// only on the family's capability flag.
    pub(crate) jeffreys_completion_assembled: bool,
    /// Coefficient-space direction of the minimum-curvature mode, expressed in
    /// the FULL joint layout (mapped through the active-face tangent when the
    /// mode was certified on a reduced face). Populated only when the mode has
    /// resolvable negative curvature — the direction a saddle-escape steps
    /// along. `None` otherwise (PSD mode, fully pinned face, or no free
    /// direction). Its exact curvature is `minimum_whitened_eigenvalue`: for the
    /// whitened unit eigenvector `v` with eigenvalue `γ_min`, the raw
    /// coefficient direction `δ = D^{-1/2} v` satisfies `δᵀ H_pen δ = γ_min`, so
    /// a step `s·δ` lowers the quadratic model by `½ s² |γ_min|`.
    pub(crate) negative_curvature_direction: Option<Array1<f64>>,
    /// Newton decrement `½ Σ c_k²/|γ_k|` of the returned mode's stationarity
    /// system `∇ℓ − Sβ + ∇Φ` over the certified face's identified modes, and its
    /// weakly-identified counterpart (#2695). `NaN` when the family serves no
    /// joint gradient at this point. The curvature verdict says whether the point
    /// can be a mode; the decrements say how much the local model still promises.
    pub(crate) newton_decrement: f64,
    pub(crate) weakly_identified_decrement: f64,
    /// The rounding band of each decrement, from the rounding of the
    /// stationarity system it was formed from (#2977). The settlement raises it
    /// to the objective's measured resolution.
    pub(crate) decrement_bands: DecrementResolution,
    /// Which of the supplied tight rows this certificate actually nulled, as POSITIONS into the
    /// rows it was given (gam#2695). The face is the tight rows carrying a positive KKT
    /// multiplier, plus any the caller forced on; a tight row with a zero multiplier bounds the
    /// mode to a half-space and is left in the tangent, so the saddle-escape must truncate its
    /// chord against that row rather than treat it as already satisfied. `None` on an
    /// unconstrained certificate.
    pub(crate) certified_face_positions: Option<Vec<usize>>,
}

impl ExactJointModeCurvatureCertificate {
    pub(crate) fn has_resolvable_negative_curvature(&self) -> bool {
        self.minimum_whitened_eigenvalue < -self.numerical_floor
    }
}

/// The constraint face at an accepted iterate: independent representatives of
/// every row tight there, so two paths to one point record one face.
fn canonical_accepted_active_rows(
    constraints: &ConstraintSet,
    accepted_beta: &Array1<f64>,
) -> Result<Vec<usize>, CustomFamilyError> {
    let face = gam_solve::active_set::ConstraintSetReducedFace::reduced_face(
        constraints,
        accepted_beta.view(),
        gam_solve::active_set::ACTIVE_SET_WORKING_FACE_TOL,
    )
    .map_err(|error| {
        CustomFamilyError::trial_point(format!(
            "accepted constrained-Newton canonical face reduction failed: {error}"
        ))
    })?;
    Ok(face
        .representatives
        .into_iter()
        .map(|row| row.index())
        .collect())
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
        let face = canonical_accepted_active_rows(&constraints, &Array1::zeros(2))
            .expect("canonical face");
        assert_eq!(face, vec![0, 2]);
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

/// Assemble the one authoritative Hessian of the coefficient objective:
///
/// `M_true = H_likelihood + S_lambda + H_Φ + H_completion`.
///
/// `H_Φ` and its completion are an atomic pair. A caller may assemble the
/// unaugmented objective by passing neither, but it may not certify a
/// Jeffreys-augmented objective with only the divided-difference component.
fn assemble_true_joint_objective_hessian(
    mut likelihood_hessian: Array2<f64>,
    ranges: &[(usize, usize)],
    s_lambdas: &[Array2<f64>],
    joint_bundle: Option<&gam_problem::JointPenaltyBundle>,
    hphi: Option<&Array2<f64>>,
    completion: Option<&Array2<f64>>,
    context: &str,
) -> Result<Array2<f64>, CustomFamilyError> {
    let total_p = likelihood_hessian.nrows();
    if likelihood_hessian.ncols() != total_p {
        return Err(CustomFamilyError::trial_point(format!(
            "{context}: likelihood Hessian is not square: {:?}",
            likelihood_hessian.dim(),
        )));
    }
    add_joint_penalty_to_matrix(
        &mut likelihood_hessian,
        ranges,
        s_lambdas,
        0.0,
        joint_bundle,
    );
    match (hphi, completion) {
        (None, None) => {}
        (Some(hphi), Some(completion))
            if hphi.dim() == (total_p, total_p) && completion.dim() == (total_p, total_p) =>
        {
            likelihood_hessian += hphi;
            likelihood_hessian += completion;
        }
        (Some(hphi), Some(completion)) => {
            return Err(CustomFamilyError::trial_point(format!(
                "{context}: Jeffreys curvature shape mismatch: H_phi={:?}, completion={:?}, expected ({total_p}, {total_p})",
                hphi.dim(),
                completion.dim(),
            )));
        }
        _ => {
            return Err(CustomFamilyError::trial_point(format!(
                "{context}: H_phi and its exact second-order completion must be supplied together"
            )));
        }
    }
    symmetrize_dense_in_place(&mut likelihood_hessian);
    if likelihood_hessian.iter().any(|value| !value.is_finite()) {
        return Err(CustomFamilyError::trial_point(format!(
            "{context}: exact joint objective Hessian contains a non-finite value"
        )));
    }
    Ok(likelihood_hessian)
}

fn symmetric_eigen_extremes(
    matrix: &Array2<f64>,
    context: &str,
) -> Result<(f64, f64), CustomFamilyError> {
    let (eigenvalues, _) = matrix.eigh(Side::Lower).map_err(|error| {
        CustomFamilyError::trial_point(format!(
            "{context}: symmetric eigendecomposition failed: {error}"
        ))
    })?;
    Ok((
        eigenvalues.iter().copied().fold(f64::INFINITY, f64::min),
        eigenvalues
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max),
    ))
}

fn linearized_residual_contraction(
    matrix: &Array2<f64>,
    rhs: &Array1<f64>,
    delta: &Array1<f64>,
) -> f64 {
    let denominator = rhs
        .iter()
        .copied()
        .map(f64::abs)
        .fold(0.0_f64, f64::max)
        .max(f64::MIN_POSITIVE);
    let residual = rhs - &matrix.dot(delta);
    residual
        .iter()
        .copied()
        .map(f64::abs)
        .fold(0.0_f64, f64::max)
        / denominator
}

/// Rebuild the exact penalized coefficient Hessian at the coefficient vector
/// that an inner solve is about to return.
///
/// A first-order/stall exit inside the Newton cycle is only tentative for a
/// nonconvex family: the cycle's spectrum belongs to its head β, while an
/// accepted step changes β before several later exits can fire. This fresh
/// certificate uses the same structural dense materialization required by the
/// Laplace log-determinant, assembles the complete coefficient-objective
/// Hessian `H + S + H_Φ + completion`, and tests its inertia in the penalized
/// joint-diagonal trust metric. Solver stabilization, reflected curvature, trace-only ridge,
/// and component-wise PSD projections are deliberately excluded.
///
/// `retained_workspace` is the workspace the caller already built at `states`,
/// if any. A workspace is a function of the coefficient state, so reusing it
/// reads the same Hessian without a second pass over the rows.
pub(crate) fn exact_joint_mode_curvature_certificate<
    F: CustomFamily + Clone + Send + Sync + 'static,
>(
    family: &F,
    states: &[ParameterBlockState],
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    ranges: &[(usize, usize)],
    s_lambdas: &[Array2<f64>],
    joint_bundle: Option<&gam_problem::JointPenaltyBundle>,
    total_p: usize,
    active_constraints: Option<&ActiveLinearConstraintBlock>,
    forced_face_positions: &[usize],
    retained_workspace: Option<&Arc<dyn ExactNewtonJointHessianWorkspace>>,
) -> Result<ExactJointModeCurvatureCertificate, CustomFamilyError> {
    let workspace = match retained_workspace {
        Some(workspace) => Some(Arc::clone(workspace)),
        None => family.exact_newton_joint_hessian_workspace_with_options(states, specs, options)?,
    };
    let source = match workspace.as_ref() {
        Some(workspace) => exact_newton_joint_hessian_source_from_workspace(
            workspace,
            total_p,
            MaterializationIntent::LogdetFactorization,
            "fresh exact joint-mode curvature certificate",
        )?,
        None => None,
    };
    let likelihood_hessian = match source {
        Some(source) => materialize_joint_hessian_source(
            &source,
            total_p,
            "fresh exact joint-mode curvature certificate",
        )?,
        None => exact_newton_joint_hessian_symmetrized(
            family,
            states,
            specs,
            total_p,
            "fresh exact joint-mode curvature certificate",
        )?
        .ok_or_else(|| {
            "fresh exact joint-mode curvature certificate requires a joint Hessian".to_string()
        })?,
    };
    let metric = joint_penalty_preconditioner_diag(
        &likelihood_hessian.diag().to_owned(),
        ranges,
        s_lambdas,
        0.0,
        joint_bundle,
    );
    // The score `∇Φ` and its rounding band from the same spectrum (#3345).
    let mut jeffreys_score: Option<(Array1<f64>, Array1<f64>)> = None;
    let jeffreys_curvature = if family.joint_jeffreys_term_required() {
        let z_joint = build_joint_jeffreys_subspace(family, specs, ranges)?.ok_or_else(|| {
            "fresh exact joint-mode curvature certificate: Jeffreys family has no coefficient subspace"
                .to_string()
        })?;
        match custom_family_joint_jeffreys_term_with_score_band(
            family, states, specs, ranges, &z_joint,
        )? {
            Some(term) => {
                let completion = exact_joint_jeffreys_completion_at(
                    family,
                    states,
                    specs,
                    &z_joint,
                    total_p,
                    "fresh exact joint-mode curvature certificate",
                )?;
                jeffreys_score = Some((term.gradient, term.score_rounding_band));
                Some((term.curvature, completion))
            }
            None => None,
        }
    } else {
        None
    };
    let jeffreys_completion_assembled = jeffreys_curvature.is_some();
    // The stationarity system this returned β was solved for, `∇ℓ − Sβ + ∇Φ`,
    // read at the returned β itself. Its whitened coefficients on the certified
    // face give the Newton decrement the local model still promises there.
    // The score the stationarity system folds, and whose band its decrements carry.
    let folded_jeffreys_score = jeffreys_score
        .as_ref()
        .filter(|(score, _)| score.len() == total_p);
    let stationarity_rhs = match crate::joint_newton::load_joint_gradient_evaluation(
        family,
        specs,
        options,
        states,
        false,
        workspace.clone(),
    )?
    .1
    {
        Some(likelihood_gradient) if likelihood_gradient.len() == total_p => {
            let beta = flatten_state_betas(states, specs);
            let mut rhs = &likelihood_gradient
                - &crate::covariance::apply_joint_block_penalty(
                    ranges,
                    s_lambdas,
                    &beta,
                    0.0,
                    joint_bundle,
                );
            if let Some(score) = folded_jeffreys_score.map(|(score, _)| score) {
                rhs += score;
            }
            let gradient_inf = likelihood_gradient
                .iter()
                .fold(0.0_f64, |largest, value| largest.max(value.abs()));
            Some((rhs, gradient_inf))
        }
        _ => None,
    };
    let hessian = assemble_true_joint_objective_hessian(
        likelihood_hessian,
        ranges,
        s_lambdas,
        joint_bundle,
        jeffreys_curvature.as_ref().map(|(hphi, _)| hphi),
        jeffreys_curvature
            .as_ref()
            .map(|(_, completion)| completion),
        "fresh exact joint-mode curvature certificate",
    )?;
    // Constrained modes are certified on the active-face TANGENT null(A_act) —
    // the same geometry the terminal determinant integrates over
    // (`active_face_logdet`). Curvature normal to the face
    // is neither integrated by the Laplace approximation nor differentiated by
    // the constrained outer kernel, so full-space indefiniteness there is not
    // evidence against the mode; conversely a saddle WITHIN the face is
    // exactly the point a first-order KKT certificate cannot see (the #979
    // CTN cycle-97 witness: KKT-certified with tangent min_eig = -7.9, which
    // then killed the downstream SPD determinant). A fully pinned mode has no
    // free directions and is trivially certified.
    // Retain the active-face tangent `Z` so a resolved negative-curvature mode
    // (certified in the reduced tangent space) can be mapped back into the full
    // joint coefficient layout as a saddle-escape direction.
    //
    // gam#2695 item 4: the face is the tight rows that carry a POSITIVE KKT multiplier, not every
    // tight row. At a KKT point the critical cone is
    //
    //     C = { d : aᵢᵀd = 0 for μᵢ > 0,  aᵢᵀd ≥ 0 for μᵢ = 0 },
    //
    // and second-order sufficiency asks for positive curvature on `C`. Nulling EVERY tight row
    // tests `null(A_tight)`, a strict SUBSET of `C` as soon as one tight row carries a zero
    // multiplier, so a saddle whose descent direction merely leaves that row's half-space passes:
    // the measured #2695 branch B certified with whitened tangent λ_min 4.28e-8 while its full
    // space carried −2.08e-3, became the warm cache, and latched BFGS at a cost 3.6 below the
    // mode every nearby probe returned. Nulling only the positive-multiplier rows tests
    // `null(A_pos)`, a SUPERSET of `C`, so passing it is sufficient for the condition on `C`.
    //
    // It is also NECESSARY wherever at most one tight row carries a zero multiplier: a quadratic
    // form is even, so its sign on a half-space through the origin is its sign on the whole
    // subspace, and `C ∪ (−C)` is then `null(A_pos)` exactly. With two or more such rows the
    // escape supplies the missing faces of `C` — a negative direction pinned on BOTH signs moves
    // its blocking row onto the face through `forced_face_positions` and the curvature question is
    // asked again there.
    //
    // The widening this narrows is kept whole. A row the QP left out of its recorded active set
    // but which genuinely blocks carries part of `∇E`, so the projection gives it a positive
    // multiplier and it stays nulled; the phantom indefiniteness the widening exists to remove
    // does not return. What is dropped is exactly the rows the projection certifies as carrying
    // none of the gradient.
    let certified_face_positions = match (active_constraints, stationarity_rhs.as_ref()) {
        (None, _) => None,
        // Without a joint gradient there are no multipliers to read, so the face is the tight one
        // and the certificate publishes no decrements either: it is the same weaker evidence on
        // both channels rather than a face chosen by a different rule.
        (Some(active), None) => Some((0..active.a.nrows()).collect::<Vec<usize>>()),
        (Some(active), Some((rhs, _))) => {
            // `rhs` is the stationarity system `∇ℓ − Sβ + ∇Φ`, which is `−∇E` for the objective
            // `E = −ℓ + ½βᵀSλβ − Φ` the mode minimizes.
            let objective_gradient = rhs.mapv(|value| -value);
            let mut face =
                crate::blockwise_solve::positive_multiplier_face(&active.a, &objective_gradient)
                    .ok_or_else(|| {
                        CustomFamilyError::trial_point(
                            "fresh exact joint-mode curvature certificate: the tight face's KKT \
                             multipliers could not be projected, so which rows block this mode \
                             is unknown (gam#2695)"
                                .to_string(),
                        )
                    })?;
            face.extend(
                forced_face_positions
                    .iter()
                    .copied()
                    .filter(|&position| position < active.a.nrows()),
            );
            face.sort_unstable();
            face.dedup();
            Some(face)
        }
    };
    let certified_rows = match (active_constraints, certified_face_positions.as_ref()) {
        (Some(active), Some(face)) if !face.is_empty() => {
            let mut rows = Array2::<f64>::zeros((face.len(), active.a.ncols()));
            for (out, &row) in face.iter().enumerate() {
                rows.row_mut(out).assign(&active.a.row(row));
            }
            Some(rows)
        }
        _ => None,
    };
    let (certificate_matrix, certificate_metric, tangent) = match certified_rows.as_ref() {
        Some(rows) => match active_constraint_tangent_geometry(rows)? {
            ActiveConstraintTangentGeometry::FullyPinned => {
                return Ok(ExactJointModeCurvatureCertificate {
                    workspace,
                    minimum_whitened_eigenvalue: f64::INFINITY,
                    numerical_floor: 0.0,
                    jeffreys_completion_assembled,
                    negative_curvature_direction: None,
                    newton_decrement: 0.0,
                    weakly_identified_decrement: 0.0,
                    decrement_bands: DecrementResolution {
                        identified: 0.0,
                        weakly_identified: 0.0,
                    },
                    certified_face_positions,
                });
            }
            ActiveConstraintTangentGeometry::Tangent(z) => {
                let reduced = z.t().dot(&hessian).dot(&z);
                // Diagonal of Zᵀ·diag(metric)·Z: the exact positive scaling of
                // the whitening metric expressed on the tangent basis.
                let mut reduced_metric = Array1::<f64>::zeros(z.ncols());
                for j in 0..z.ncols() {
                    let mut projected = 0.0;
                    for k in 0..z.nrows() {
                        projected += metric[k] * z[[k, j]] * z[[k, j]];
                    }
                    reduced_metric[j] = projected;
                }
                (reduced, reduced_metric, Some(z))
            }
        },
        None => (hessian, metric, None),
    };
    let certificate_rhs = match (stationarity_rhs.as_ref(), tangent.as_ref()) {
        (Some((rhs, _)), Some(z)) => z.t().dot(rhs),
        (Some((rhs, _)), None) => rhs.clone(),
        (None, _) => Array1::<f64>::zeros(certificate_matrix.nrows()),
    };
    let spectrum = whitened_spectrum::WhitenedHessianSpectrum::decompose(
        &certificate_matrix,
        &certificate_rhs,
        &certificate_metric,
        KKT_REFUSAL_RANK_TOL,
    )?;
    let minimum_whitened_eigenvalue = spectrum.gamma.iter().copied().fold(f64::INFINITY, f64::min);
    let maximum_whitened_eigenvalue = spectrum
        .gamma
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    log::debug!(
        "[979-MODE-HESSIAN] eig(M_true_tangent_whitened)=[{minimum_whitened_eigenvalue:.6e},{maximum_whitened_eigenvalue:.6e}] numerical_floor={:.6e} tangent_dim={}",
        spectrum.numerical_floor,
        certificate_matrix.nrows(),
    );
    // A strict saddle exposes a resolvable negative-curvature eigenvector. Map
    // that whitened mode back to the raw coefficient direction `δ = D^{-1/2} v`
    // (curvature `δᵀ H_pen δ = γ_min` for the unit eigenvector `v`), then lift it
    // through the tangent `Z` when the mode was certified on a reduced face. The
    // resulting full-space direction is the one an inner saddle-escape steps
    // along; a PSD mode carries no such direction.
    let negative_curvature_direction = if minimum_whitened_eigenvalue < -spectrum.numerical_floor {
        let mut argmin = 0usize;
        let mut best = f64::INFINITY;
        for (index, &value) in spectrum.gamma.iter().enumerate() {
            if value < best {
                best = value;
                argmin = index;
            }
        }
        let eigenvector = spectrum.evecs.column(argmin);
        let reduced_direction = Array1::from_iter(
            spectrum
                .d_inv_sqrt
                .iter()
                .zip(eigenvector.iter())
                .map(|(scale, component)| scale * component),
        );
        let full_direction = match tangent.as_ref() {
            Some(z) => z.dot(&reduced_direction),
            None => reduced_direction,
        };
        if full_direction.iter().all(|value| value.is_finite()) {
            Some(full_direction)
        } else {
            None
        }
    } else {
        None
    };
    // The decrements' own rounding band on this face (#2977): the stationarity
    // system's band per coefficient, through `|Z|ᵀ` onto the face and into this
    // spectrum's whitened eigenbasis. Without a joint gradient there are no
    // decrements to band.
    let decrement_bands = match stationarity_rhs.as_ref() {
        Some((_, gradient_inf)) => exact_joint_fit::spectrum_decrement_resolution(
            &spectrum,
            tangent.as_ref(),
            workspace.as_ref(),
            *gradient_inf,
            joint_observation_count(states),
            s_lambdas,
            states,
            joint_bundle,
            folded_jeffreys_score.map(|(_, score_band)| score_band),
            0.0,
        )?,
        None => DecrementResolution {
            identified: f64::NAN,
            weakly_identified: f64::NAN,
        },
    };
    Ok(ExactJointModeCurvatureCertificate {
        workspace,
        minimum_whitened_eigenvalue,
        numerical_floor: spectrum.numerical_floor,
        jeffreys_completion_assembled,
        negative_curvature_direction,
        newton_decrement: if stationarity_rhs.is_some() {
            spectrum.newton_decrement()
        } else {
            f64::NAN
        },
        weakly_identified_decrement: if stationarity_rhs.is_some() {
            spectrum.weakly_identified_decrement()
        } else {
            f64::NAN
        },
        decrement_bands,
        certified_face_positions,
    })
}

/// Maximum number of times the constrained joint-Newton inner solve steps off a
/// first-order KKT point that certifies as a strict saddle on the active-face
/// tangent before it refuses the fit.
///
/// A first-order-stationary point with a resolvable negative face-tangent
/// eigenvalue is NOT a Laplace mode: the penalized objective strictly decreases
/// along that eigenvector, so the standard second-order response is to step
/// along it and continue the solve, not to refuse. Two escapes clear any
/// isolated saddle the fixed-penalty coefficient objective exposes on the way to
/// a mode; a point that still certifies as a saddle after two feasible escapes
/// is evidence of a genuinely non-modal ρ the outer optimizer must reject, so
/// the honest typed refusal is kept on the final attempt.
const MAX_SADDLE_ESCAPES: usize = 2;

/// How many times one saddle resolution may move a blocking row onto the
/// certified face before it gives the honest refusal instead.
///
/// Each exchange costs a full exact curvature certificate — the expensive
/// object in this function — and strictly grows the face, so this is an
/// operational budget rather than the termination proof (the face cannot grow
/// past the constraint count, which is the mathematical bound and far too large
/// to spend). A genuine constrained mode is expected to certify within one or
/// two exchanges; needing more says the face is degenerate in a way the refusal
/// should report rather than grind at.
const MAX_ESCAPE_FACE_EXCHANGES: usize = 3;

/// Verdict of second-order certification at a constrained first-order KKT point.
enum ConstrainedModeResolution {
    /// The active-face-tangent curvature is PSD: a genuine Laplace mode.
    Certified {
        workspace: Option<Arc<dyn ExactNewtonJointHessianWorkspace>>,
    },
    /// The point is a strict face-tangent saddle. Step `alpha · direction` (in
    /// the full joint layout, `alpha` carrying the feasible sign) strictly
    /// lowers the objective and stays feasible; the caller applies it and
    /// resumes the inner solve.
    Escape {
        direction: Array1<f64>,
        alpha: f64,
        lambda_min: f64,
        /// The certificate's numerical eigenvalue floor, so a caller with no
        /// cycle left to take the escape refuses on the evidence judged here.
        numerical_floor: f64,
    },
    /// The face-tangent curvature is PSD, but the returned mode's Newton
    /// decrement is above the objective's resolution (#2695): the local model
    /// still promises a correction that moves every criterion built on this
    /// mode. The caller keeps iterating from the same point.
    Unresolved {
        newton_decrement: f64,
        weakly_identified_decrement: f64,
        /// The resolution the decrements were judged against.
        decrement_resolution: DecrementResolution,
    },
}

/// Whether a returned point settles its tentative convergence (#2627, #2695).
///
/// One predicate for every settling site: the unconstrained head and the
/// constrained head. The stationarity residual
/// measured at the returned state must be within the target computed at that
/// same state, and the Newton decrement the local model still promises, over the
/// identified and the weakly identified modes, must be within its resolution.
/// Each site passes the decrements of its own spectrum and their resolution
/// ([`exact_joint_fit::spectrum_decrement_resolution`]).
///
/// Its two arms have one owner each, and the sites that mark a state tentative
/// ask the same ones (#2977): the residual arm is [`joint_inner_kkt_converged`],
/// which every mark asks of the residual and target it records, and the
/// decrement arm is [`joint_newton_decrements_at_resolution`], which both
/// decrement certificates ask.
fn returned_mode_settles(
    residual: f64,
    residual_target: f64,
    newton_decrement: f64,
    weakly_identified_decrement: f64,
    decrement_resolution: DecrementResolution,
) -> bool {
    joint_inner_kkt_converged(residual, residual_target)
        && joint_newton_decrements_at_resolution(
            newton_decrement,
            weakly_identified_decrement,
            decrement_resolution,
        )
}

/// The change one evaluation of the objective at `objective` resolves, with the
/// solve's own measurement `measured_resolution` when it has one (#2695): a
/// correction promising less than this is none the trust region can referee.
/// One owner for the two settling heads and the two decrement certificates
/// that mark states for them (#2977), which raise each decrement's own rounding
/// band to it.
fn returned_mode_objective_resolution(objective: f64, measured_resolution: f64) -> f64 {
    joint_objective_roundoff_slack(objective, objective, measured_resolution)
}

/// Second-order certification of a constrained first-order KKT point, with a
/// bounded feasible saddle-escape when the active-face tangent is indefinite.
///
/// `saddle_escapes_used` is the number of escapes already spent this solve; once
/// it reaches [`MAX_SADDLE_ESCAPES`] a still-indefinite point yields the honest
/// typed refusal instead of another escape.
fn resolve_constrained_converged_mode<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    states: &[ParameterBlockState],
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    ranges: &[(usize, usize)],
    s_lambdas: &[Array2<f64>],
    joint_bundle: Option<&gam_problem::JointPenaltyBundle>,
    total_p: usize,
    block_constraints: &[Option<ConstraintSet>],
    cached_active_sets: &[Option<Vec<usize>>],
    saddle_escapes_used: usize,
    previous_escape_lambda_min: Option<f64>,
    objective_tol: f64,
    objective_resolution: f64,
    tentative_residual: f64,
    tentative_residual_target: f64,
    retained_workspace: Option<&Arc<dyn ExactNewtonJointHessianWorkspace>>,
    jeffreys_completion_calls: &mut usize,
) -> Result<ConstrainedModeResolution, CustomFamilyError> {
    // Certify on the tangent of every NUMERICALLY-TIGHT constraint, not only the
    // QP's recorded active set. At a degenerate binding vertex the QP can leave a
    // row with slack below the primal-feasibility tolerance OUT of
    // `cached_active_sets` (a phantom-dual / zero-multiplier omission). Such a row
    // is on the active face all the same: the Laplace tangent must null it, or
    // the certificate over-counts free directions and manufactures a PHANTOM
    // saddle whose negative curvature lives almost entirely normal to that
    // near-tight row — the escape direction then points straight into it and the
    // feasible step collapses to ~1e-11 (the measured CTN witness: lambda_min=
    // -7.1e-1 with alpha=-1e-11, a no-op). Building the face from all tight rows
    // resolves that phantom to a genuine constrained mode, and any REAL saddle
    // keeps a feasible escape (its direction lies in the tight-face tangent, so
    // it has zero rate on every tight row and a meaningful feasible length).
    let tight_active_sets = crate::blockwise_solve::widen_active_sets_to_tight_face(
        block_constraints,
        states,
        cached_active_sets,
    )?;
    resolve_constrained_converged_mode_on_face(
        family,
        states,
        specs,
        options,
        ranges,
        s_lambdas,
        joint_bundle,
        total_p,
        block_constraints,
        tight_active_sets,
        // No escape has run yet, so no row is forced onto the certified face (gam#2695).
        &[],
        saddle_escapes_used,
        previous_escape_lambda_min,
        objective_tol,
        objective_resolution,
        tentative_residual,
        tentative_residual_target,
        retained_workspace,
        jeffreys_completion_calls,
        0,
    )
}

/// The body of [`resolve_constrained_converged_mode`] with the certified face
/// supplied rather than derived, so a blocked escape can retry on a wider one.
///
/// `face_exchanges` counts the rows this resolution has already moved onto the
/// face; it bounds the recursion at [`MAX_ESCAPE_FACE_EXCHANGES`].
fn resolve_constrained_converged_mode_on_face<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    states: &[ParameterBlockState],
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    ranges: &[(usize, usize)],
    s_lambdas: &[Array2<f64>],
    joint_bundle: Option<&gam_problem::JointPenaltyBundle>,
    total_p: usize,
    block_constraints: &[Option<ConstraintSet>],
    tight_active_sets: Vec<Option<Vec<usize>>>,
    forced_rows: &[usize],
    saddle_escapes_used: usize,
    previous_escape_lambda_min: Option<f64>,
    objective_tol: f64,
    objective_resolution: f64,
    tentative_residual: f64,
    tentative_residual_target: f64,
    retained_workspace: Option<&Arc<dyn ExactNewtonJointHessianWorkspace>>,
    jeffreys_completion_calls: &mut usize,
    face_exchanges: usize,
) -> Result<ConstrainedModeResolution, CustomFamilyError> {
    let mode_active_block =
        assemble_active_constraint_block(block_constraints, &tight_active_sets, ranges, total_p);
    // The joint row id of each row of the assembled face, in the assembly's own order, so the
    // certificate can answer in positions and this caller can name the rows it kept (gam#2695).
    let tight_joint_rows =
        flatten_joint_active_set(&tight_active_sets, block_constraints).unwrap_or_default();
    if let Some(block) = mode_active_block.as_ref()
        && block.a.nrows() != tight_joint_rows.len()
    {
        return Err(CustomFamilyError::trial_point(format!(
            "constrained mode certification: the assembled tight face has {} rows against {} \
             joint row ids, so a certified row cannot be named (gam#2695)",
            block.a.nrows(),
            tight_joint_rows.len(),
        )));
    }
    let forced_positions: Vec<usize> = forced_rows
        .iter()
        .filter_map(|row| tight_joint_rows.iter().position(|id| id == row))
        .collect();
    let certificate = exact_joint_mode_curvature_certificate(
        family,
        states,
        specs,
        options,
        ranges,
        s_lambdas,
        joint_bundle,
        total_p,
        mode_active_block.as_ref(),
        &forced_positions,
        retained_workspace,
    )?;
    // The face the certificate NULLED, in joint row ids. Every consumer below reads this rather
    // than the tight set: a tight row with a zero multiplier is not on the certified face, so the
    // escape must truncate its chord against that row instead of treating it as satisfied.
    let certified_joint_rows: Vec<usize> = certificate
        .certified_face_positions
        .as_ref()
        .map(|face| {
            face.iter()
                .filter_map(|&position| tight_joint_rows.get(position).copied())
                .collect()
        })
        .unwrap_or_default();
    if certificate.jeffreys_completion_assembled {
        *jeffreys_completion_calls += 1;
    }
    let lambda_min = certificate.minimum_whitened_eigenvalue;
    let numerical_floor = certificate.numerical_floor;
    if !certificate.has_resolvable_negative_curvature() {
        let newton_decrement = certificate.newton_decrement;
        let weakly_identified_decrement = certificate.weakly_identified_decrement;
        // One returned-mode rule on both branches (#2695, #2627). PSD face
        // curvature says this point can be a mode; it is one once its residual is
        // within the target at this state and the local model promises no
        // decrease the objective can resolve. Without the decrement here,
        // warm-started probes of the #2904 FD pin certified with a pending
        // correction and priced the rho 0 LAML slope at 6.954 against the analytic
        // 0.7520. The decrements settle within their own rounding band on this
        // face, or within the objective's resolution (#2977).
        let decrement_resolution = certificate
            .decrement_bands
            .with_objective_resolution(objective_resolution);
        if !returned_mode_settles(
            tentative_residual,
            tentative_residual_target,
            newton_decrement,
            weakly_identified_decrement,
            decrement_resolution,
        ) {
            log::debug!(
                "[PIRLS/joint-Newton mode certificate] constrained returned beta has PSD face curvature (lambda_min={lambda_min:.6e}, floor={numerical_floor:.6e}) but does not settle: residual={tentative_residual:.3e}/{tentative_residual_target:.3e}, decrement={newton_decrement:.3e}, weak={weakly_identified_decrement:.3e} against the resolution {:.3e}, weak resolution {:.3e}; iterating on",
                decrement_resolution.identified,
                decrement_resolution.weakly_identified,
            );
            return Ok(ConstrainedModeResolution::Unresolved {
                newton_decrement,
                weakly_identified_decrement,
                decrement_resolution,
            });
        }
        log::debug!(
            "[PIRLS/joint-Newton mode certificate] constrained returned beta certified from fresh exact curvature: lambda_min={lambda_min:.6e}, floor={numerical_floor:.6e}, decrement={newton_decrement:.3e}, weak={weakly_identified_decrement:.3e}",
        );
        return Ok(ConstrainedModeResolution::Certified {
            workspace: certificate.workspace,
        });
    }
    // ── did the last escape actually escape? ────────────────────────────────
    //
    // The escape takes a fixed-length step along a direction of negative
    // curvature and keeps it unconditionally. Nothing checked whether the step
    // improved the quantity the escape exists to improve, and #2587 measured
    // what that costs: with the budget raised to 12 the curvature WANDERS
    // rather than converging --
    //
    //     attempt 1  -1.894e0     attempt 5  -2.580e0
    //     attempt 2  -3.803e-1    attempt 6  -1.784e-1   <- best seen
    //     attempt 3  -1.912e0     attempt 7  -4.945e-1
    //     attempt 4  -2.239e0     attempt 8  -3.806e0    <- worse than the start
    //
    // -- ending twice as indefinite as it began, having walked away from two
    // perfectly good points on the way. Five of those eight steps made
    // `lambda_min` worse and every one was kept.
    //
    // A step taken because the model says it should help, with nothing checking
    // whether it did, is the same defect as the sizing bug this issue opened
    // with. `lambda_min` is negative, so improvement means CLOSER TO ZERO: a
    // fresh certificate no better than the one the escape left is proof that
    // this direction is not a way out of this saddle, and spending the rest of
    // the budget on it only travels further. Stop and refuse honestly, naming
    // both values so the refusal states what was tried.
    if let Some(previous) = previous_escape_lambda_min
        && lambda_min <= previous
    {
        return Err(CustomFamilyError::trial_point(format!(
            "joint Newton returned-mode curvature is still a strict saddle after a negative-curvature escape that did not improve it: lambda_min={lambda_min:.6e} is no closer to zero than the pre-escape {previous:.6e} (floor={numerical_floor:.6e}, escapes spent={saddle_escapes_used}); the escape direction is not a way out of this saddle, so the remaining budget would only travel further",
        )));
    }
    if saddle_escapes_used >= MAX_SADDLE_ESCAPES {
        return Err(CustomFamilyError::trial_point(format!(
            "joint Newton tentative convergence rejected by fresh exact returned-mode curvature: lambda_min={lambda_min:.6e} < -floor={numerical_floor:.6e}; an indefinite coefficient point cannot define a Laplace mode (after {saddle_escapes_used} negative-curvature escapes)",
        )));
    }
    let Some(direction) = certificate.negative_curvature_direction else {
        return Err(CustomFamilyError::trial_point(format!(
            "joint Newton returned-mode curvature is a strict saddle (lambda_min={lambda_min:.6e} < -floor={numerical_floor:.6e}) but the certificate exposed no finite escape direction",
        )));
    };
    // Along the raw coefficient direction `δ` the exact curvature is `γ_min`
    // (`δᵀ H_pen δ = γ_min`), so a step `s·δ` lowers the quadratic model by
    // `½ s² |γ_min|` — monotonically in `s` and WITHOUT BOUND. A direction of
    // negative curvature has no interior optimum to aim at, so nothing about
    // the model itself bounds `s`. The only legitimate ceilings are the two
    // that say where the model stops being usable: locality (the quadratic is
    // trusted only near β) and feasibility (the step must stay in the
    // polytope). Both are applied below.
    //
    // `decrease_floor` is the `s` at which the guaranteed decrease `½s²|γ_min|`
    // first clears solver noise. That is a FLOOR — a shorter escape cannot be
    // distinguished from not moving — and it was previously combined with the
    // locality cap by `min`, which made every escape exactly as short as noise
    // permitted. Newton is attracted to stationary points, so from that
    // distance it walked straight back down to the same saddle: #2587 measured
    // `lambda_min` unchanged to seven significant figures across both escapes.
    let gamma_min = lambda_min.abs();
    if !(gamma_min.is_finite() && gamma_min > 0.0) {
        return Err(CustomFamilyError::trial_point(format!(
            "saddle-escape could not size a step: non-finite curvature magnitude lambda_min={lambda_min:.6e}",
        )));
    }
    let direction_norm = direction.dot(&direction).sqrt();
    if !(direction_norm.is_finite() && direction_norm > 0.0) {
        return Err(CustomFamilyError::trial_point(
            "saddle-escape direction is degenerate (zero or non-finite norm)".to_string(),
        ));
    }
    let beta = flatten_state_betas(states, specs);
    let beta_norm = beta.dot(&beta).sqrt();
    // The noise this length has to clear is the solve's own "has not moved"
    // contract, `objective_tol`. An absolute floor under it would claim that an
    // objective carrying units can never resolve a change below `1e-8`.
    let decrease_floor = (2.0 * objective_tol / gamma_min).sqrt();
    // A failed escape carries exactly one piece of information: the length it
    // used was inside the basin the solve then fell back into. Recomputed from
    // the returned saddle with the same inputs, the next escape would be
    // bit-identical to the last, so the `MAX_SADDLE_ESCAPES` budget could never
    // do anything the first attempt did not — spending it was structurally a
    // repetition, not a retry. Widen the trusted neighbourhood once per spent
    // escape so the budget is a ladder. The bound is `MAX_SADDLE_ESCAPES`, so
    // the widest escape stays within `0.1·2^(MAX-1)` of the coefficient scale.
    let escape_widening = f64::from(1u32 << saddle_escapes_used.min(16) as u32);
    let locality_cap = escape_widening * 0.1 * (1.0 + beta_norm) / direction_norm;
    let base_magnitude = locality_cap.max(decrease_floor);
    // Feasibility. The tangent-projected direction satisfies the ACTIVE rows to
    // first order; truncate strictly inside the first INACTIVE blocker, in the
    // scaled-slack terms the active-set solvers use (row norm cancels in the
    // ratio). Both signs of `δ` give the same second-order decrease, so choose
    // the sign that admits the longer feasible step.
    let joint_active = certified_joint_rows;
    let mut feasible_positive = f64::INFINITY;
    let mut feasible_negative = f64::INFINITY;
    // WHICH row truncates the chord, per sign. A chord shorter than
    // `decrease_floor` is not a length problem to be solved by stepping
    // further: it says this row pins the direction, and the active-set response
    // to that is to put the row on the face (#2587).
    let mut blocker_positive: Option<usize> = None;
    let mut blocker_negative: Option<usize> = None;
    if let Some(joint_constraints) =
        assemble_joint_linear_constraints(block_constraints, ranges, total_p)?
    {
        let values_beta = joint_constraints.values(beta.view())?;
        let values_direction = joint_constraints.values(direction.view())?;
        let norms = joint_constraints.all_row_norms();
        let bounds = joint_constraints.all_bounds();
        let mut on_face = vec![false; joint_constraints.nrows()];
        for &row in &joint_active {
            if row < on_face.len() {
                on_face[row] = true;
            }
        }
        for row in 0..joint_constraints.nrows() {
            if on_face[row] {
                continue;
            }
            let norm = norms[row];
            if !(norm.is_finite() && norm > 0.0) {
                continue;
            }
            let bound = bounds[row];
            if bound == f64::NEG_INFINITY {
                continue;
            }
            let scaled_slack = (values_beta[row] - bound) / norm;
            let scaled_rate = values_direction[row] / norm;
            // Decide the row only if it CAN be decided (gam#2721). A `NaN`
            // fails `scaled_slack < 0.0`, `scaled_rate < 0.0` AND
            // `scaled_rate > 0.0`, so the row would drop out of BOTH sign
            // folds and leave the feasible cap at `+INFINITY` — the escape
            // chord would be truncated by nothing at all. Refuse instead; the
            // predicate is the constraint carrier's own.
            if !gam_problem::feasibility_quantities_are_finite(&[scaled_slack, scaled_rate]) {
                return Err(CustomFamilyError::trial_point(format!(
                    "saddle-escape feasibility row {row} cannot be decided: \
                     scaled slack={scaled_slack:.3e}, scaled rate={scaled_rate:.3e}; \
                     every comparison in the chord truncation is false for NaN, so \
                     skipping the row would leave the chord untruncated (gam#2721)"
                )));
            }
            if scaled_slack < 0.0 {
                continue;
            }
            if scaled_rate < 0.0 {
                let step = scaled_slack / -scaled_rate;
                if step < feasible_positive {
                    feasible_positive = step;
                    blocker_positive = Some(row);
                }
            } else if scaled_rate > 0.0 {
                let step = scaled_slack / scaled_rate;
                if step < feasible_negative {
                    feasible_negative = step;
                    blocker_negative = Some(row);
                }
            }
        }
    }
    let (sign, feasible_cap, blocking_row) = if feasible_positive >= feasible_negative {
        (1.0_f64, feasible_positive, blocker_positive)
    } else {
        (-1.0_f64, feasible_negative, blocker_negative)
    };
    let feasible_cap = if feasible_cap.is_finite() {
        // Land strictly inside the blocker (matching the reduced-face solver's
        // 1e-12 inward shave), never on or past it.
        feasible_cap * (1.0 - 1e-12)
    } else {
        feasible_cap
    };
    let magnitude = base_magnitude.min(feasible_cap);
    // ── an escape that cannot escape ────────────────────────────────────────
    //
    // `decrease_floor` is the length at which the guaranteed decrease
    // `½s²|γ_min|` first clears solver noise. When FEASIBILITY truncates the
    // chord below it, the step is — by this function's own definition —
    // indistinguishable from not moving, and taking it spends one of
    // `MAX_SADDLE_ESCAPES` on a provable no-op.
    //
    // Measured (#2587, instrumented transformation-normal arm): `binding=
    // feasible` on both escapes, `feasible_cap=3.706317e-4` against
    // `decrease_floor=6.671092e-3` (18x below) and `1.457053e-3` against
    // `8.098159e-3` (5.6x below). Neither the locality cap nor the floor ever
    // bound. So the DIRECTION fails, not the length: it lies almost entirely in
    // the normal cone of `blocking_row` — exactly the phantom-saddle geometry
    // this function's header describes.
    //
    // The active-set answer to "this direction is pinned by that row" is to put
    // the row ON the face and ask the curvature question again there. Either the
    // narrower tangent certifies — the point was a constrained mode all along
    // and the negative curvature was normal to a row the face omitted — or it
    // yields a direction with a feasible length to travel. An exchange, not a
    // retry: the face strictly grows each time.
    if let Some(row) = blocking_row
        && magnitude < decrease_floor
        && face_exchanges < MAX_ESCAPE_FACE_EXCHANGES
    {
        log::debug!(
            "[PIRLS/joint-Newton saddle-escape exchange] lambda_min={lambda_min:.6e} \
             feasible_cap={feasible_cap:.6e} < decrease_floor={decrease_floor:.6e}; \
             moving blocking row {row} onto the certified face (exchange {})",
            face_exchanges + 1,
        );
        // The candidate face grows by the blocking row, and the row is FORCED onto the certified
        // face as well: it blocks this direction, so its multiplier being zero at this point is
        // not a reason to leave it in the tangent a second time. Without that the narrowing would
        // drop it again on re-entry and the exchange would be a no-op (gam#2695).
        let mut widened = tight_joint_rows;
        widened.push(row);
        widened.sort_unstable();
        widened.dedup();
        let widened_face =
            crate::blockwise_solve::scatter_joint_active_set(&widened, block_constraints);
        let mut widened_forced = forced_rows.to_vec();
        widened_forced.push(row);
        widened_forced.sort_unstable();
        widened_forced.dedup();
        return resolve_constrained_converged_mode_on_face(
            family,
            states,
            specs,
            options,
            ranges,
            s_lambdas,
            joint_bundle,
            total_p,
            block_constraints,
            widened_face,
            &widened_forced,
            saddle_escapes_used,
            previous_escape_lambda_min,
            objective_tol,
            objective_resolution,
            tentative_residual,
            tentative_residual_target,
            certificate.workspace.as_ref(),
            jeffreys_completion_calls,
            face_exchanges + 1,
        );
    }
    if !(magnitude.is_finite() && magnitude > 0.0) {
        return Err(CustomFamilyError::trial_point(format!(
            "joint Newton returned-mode curvature is a strict saddle (lambda_min={lambda_min:.6e} < -floor={numerical_floor:.6e}) with no feasible escape length along the negative-curvature tangent (locality_cap={locality_cap:.6e}, decrease_floor={decrease_floor:.6e}, feasible_cap={feasible_cap:.6e})",
        )));
    }
    // Which of the three terms BINDS is the whole diagnosis when an escape
    // fails to escape, and it is not recoverable from `alpha` alone (#2587 cost
    // a measurement cycle to establish that `decrease_floor` was binding).
    log::debug!(
        "[PIRLS/joint-Newton saddle-escape sizing] lambda_min={lambda_min:.6e} \
         locality_cap={locality_cap:.6e} decrease_floor={decrease_floor:.6e} \
         feasible_cap={feasible_cap:.6e} widening={escape_widening:.1} \
         magnitude={magnitude:.6e} binding={}",
        if magnitude >= feasible_cap {
            "feasible"
        } else if base_magnitude <= decrease_floor {
            "decrease_floor"
        } else {
            "locality"
        },
    );
    Ok(ConstrainedModeResolution::Escape {
        direction,
        alpha: sign * magnitude,
        lambda_min,
        numerical_floor,
    })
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

pub(crate) fn inner_blockwise_fit<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    block_log_lambdas: &[Array1<f64>],
    options: &BlockwiseFitOptions,
    warm_start: Option<&ConstrainedWarmStart>,
) -> Result<BlockwiseInnerResult, CustomFamilyError> {
    inner_blockwise_fit_for_product(
        family,
        specs,
        block_log_lambdas,
        options,
        warm_start,
        InnerFitProduct::LaplaceReady,
    )
}

/// Correct a coefficient mode without constructing a Laplace product.
///
/// This is deliberately a distinct operation rather than an option bit: the
/// returned state is still required to pass the identical convergence, KKT,
/// active-face, and fresh returned-mode curvature certificates. Only the two
/// determinant artifacts are absent, because a continuation interior consumes
/// only the coefficient state as the next corrector's predictor.
pub(crate) fn inner_blockwise_coefficient_mode<
    F: CustomFamily + Clone + Send + Sync + 'static,
>(
    family: &F,
    specs: &[ParameterBlockSpec],
    block_log_lambdas: &[Array1<f64>],
    options: &BlockwiseFitOptions,
    warm_start: Option<&ConstrainedWarmStart>,
) -> Result<BlockwiseInnerResult, CustomFamilyError> {
    inner_blockwise_fit_for_product(
        family,
        specs,
        block_log_lambdas,
        options,
        warm_start,
        InnerFitProduct::CoefficientMode,
    )
}

/// The Newton correction and Deuflhard's simplified correction of a single-block coefficient
/// solve at a predictor (gam#2973).
pub(crate) struct SimplifiedNewtonCorrections {
    /// `‖Δ⁰‖`, the block's Newton correction at the predictor `x⁰`.
    pub(crate) first_correction: f64,
    /// `‖Δ̄¹‖`, the simplified correction at `x¹ = x⁰ + Δ⁰`: the gradient at `x¹`, the
    /// curvature frozen at `x⁰`.
    pub(crate) second_correction: f64,
    /// The arithmetic resolution of `‖Δ⁰‖` and of `‖Δ̄¹‖`
    /// ([`ExactNewtonBlockUpdater::update_step_with_resolution`]).
    pub(crate) first_resolution: f64,
    pub(crate) second_resolution: f64,
    /// The block coefficients at `x¹`.
    pub(crate) after_first: Vec<Array1<f64>>,
}

/// The rounding band of a single block's Newton right-hand side `g − S_λβ`, per coefficient
/// (gam#2973): the data gradient's `γ_n·|g_j|` over the `n` rows it sums, plus the penalty
/// product's band ([`exact_joint_fit::penalty_rounding_bands`]).
///
/// `|g_j|` is a lower bound on the absolute sum of the row terms coordinate `j` accumulates, so
/// the band can only be too narrow.
fn block_newton_rhs_rounding_band(
    spec: &ParameterBlockSpec,
    gradient: &Array1<f64>,
    s_lambda: &Array2<f64>,
    beta: &Array1<f64>,
) -> Array1<f64> {
    let data_growth =
        gam_linalg::roundoff::accumulation_growth(spec.solver_design().nrows().max(1));
    let (penalty_bands, _) =
        exact_joint_fit::penalty_rounding_bands(std::slice::from_ref(s_lambda), &[beta], None);
    Array1::from_shape_fn(gradient.len(), |j| {
        data_growth * gradient[j].abs() + penalty_bands[j]
    })
}

/// Whether [`single_block_simplified_newton_corrections`] covers a solve: one block, no joint
/// penalty, no Jeffreys term, and no Hessian-vector workspace. That is exactly the solve this
/// file runs block by block; a workspace or a second block sends a coupled family to the joint
/// Newton path, whose frozen-curvature re-solve is gam#2973's second slice.
pub(crate) fn single_block_newton_region_probe_applies<
    F: CustomFamily + Clone + Send + Sync + 'static,
>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
) -> bool {
    specs.len() == 1
        && !family.inner_coefficient_hessian_hvp_available(specs)
        && !family.joint_jeffreys_term_required()
        && options
            .joint_penalties
            .as_deref()
            .is_none_or(|bundle| bundle.is_empty())
}

/// The Newton-region probe of a single-block coefficient solve at `predictor` (gam#2973).
///
/// `Δ⁰` is the block's own update step at `x⁰` — the step this file's cycle takes before any
/// trust-region truncation or line search — and `Δ̄¹` is the same update step at `x¹ = x⁰ + Δ⁰`
/// with the exact-Newton curvature frozen at `x⁰`, which is Deuflhard's simplified correction.
/// Both go through [`ExactNewtonBlockUpdater`], so the penalty, the linear constraints and the
/// stabilized solve are the ones the solver uses. A block that does not publish exact-Newton
/// curvature has no frozen curvature to reuse and is refused.
pub(crate) fn single_block_simplified_newton_corrections<
    F: CustomFamily + Clone + Send + Sync + 'static,
>(
    family: &F,
    specs: &[ParameterBlockSpec],
    block_log_lambdas: &[Array1<f64>],
    options: &BlockwiseFitOptions,
    predictor: &[Array1<f64>],
) -> Result<SimplifiedNewtonCorrections, CustomFamilyError> {
    if !single_block_newton_region_probe_applies(family, specs, options) {
        return Err(CustomFamilyError::UnsupportedConfiguration {
            reason: "the Newton-region probe covers a single-block solve with no joint penalty, \
                     Jeffreys term or Hessian-vector workspace (gam#2973)"
                .to_string(),
        });
    }
    let (Some(spec), Some(block_log_lambda), Some(predictor_beta)) =
        (specs.first(), block_log_lambdas.first(), predictor.first())
    else {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: "the Newton-region probe needs one block's spec, smoothing and predictor"
                .to_string(),
        });
    };
    if block_log_lambda.len() != spec.penalties.len() {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: format!(
                "Newton-region probe: log-smoothing length {} does not match penalties {}",
                block_log_lambda.len(),
                spec.penalties.len()
            ),
        });
    }
    // The solver's own curvature: the penalty's structural roots (#2954).
    let s_lambda = crate::blockwise_solve::block_s_lambda(0, spec, block_log_lambda)?;
    let mut states = buildblock_states(family, specs)?;
    if predictor_beta.len() != states[0].beta.len() {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: format!(
                "Newton-region probe: predictor has {} coefficients, the block {}",
                predictor_beta.len(),
                states[0].beta.len()
            ),
        });
    }
    let seated = family.post_update_block_beta(&states, 0, spec, predictor_beta.clone())?;
    states[0].beta.assign(&seated);
    refresh_all_block_etas(family, specs, &mut states)?;
    seat_inner_start_inside_block_constraints(family, specs, &mut states)?;
    let at_predictor = family.evaluate(&states)?;
    let Some(BlockWorkingSet::ExactNewton {
        gradient: predictor_gradient,
        hessian: frozen_hessian,
        ..
    }) = at_predictor.blockworking_sets.first()
    else {
        return Err(CustomFamilyError::UnsupportedConfiguration {
            reason: "the Newton-region probe needs the block's exact-Newton curvature at the \
                     predictor"
                .to_string(),
        });
    };
    let predictor_constraints = family.block_linear_constraints(&states, 0, spec)?;
    let (first, first_resolution) = ExactNewtonBlockUpdater {
        gradient: predictor_gradient,
        hessian: frozen_hessian,
    }
    .update_step_with_resolution(
        &BlockUpdateContext {
            family,
            states: &states,
            spec,
            block_idx: 0,
            s_lambda: &s_lambda,
            options,
            linear_constraints: predictor_constraints.as_ref(),
            cached_active_set: None,
        },
        &block_newton_rhs_rounding_band(spec, predictor_gradient, &s_lambda, &states[0].beta),
    )?;
    let x0 = states[0].beta.clone();
    let x1 = family.post_update_block_beta(&states, 0, spec, first.beta_new_raw)?;
    let first_correction = (&x1 - &x0).mapv(|value| value * value).sum().sqrt();
    states[0].beta.assign(&x1);
    refresh_all_block_etas(family, specs, &mut states)?;
    let at_first = family.evaluate(&states)?;
    let Some(BlockWorkingSet::ExactNewton {
        gradient: first_gradient,
        ..
    }) = at_first.blockworking_sets.first()
    else {
        return Err(CustomFamilyError::UnsupportedConfiguration {
            reason: "the Newton-region probe needs the block's exact-Newton gradient after the \
                     first correction"
                .to_string(),
        });
    };
    let first_constraints = family.block_linear_constraints(&states, 0, spec)?;
    let (second, second_resolution) = ExactNewtonBlockUpdater {
        gradient: first_gradient,
        hessian: frozen_hessian,
    }
    .update_step_with_resolution(
        &BlockUpdateContext {
            family,
            states: &states,
            spec,
            block_idx: 0,
            s_lambda: &s_lambda,
            options,
            linear_constraints: first_constraints.as_ref(),
            cached_active_set: first.active_set.as_deref(),
        },
        &block_newton_rhs_rounding_band(spec, first_gradient, &s_lambda, &x1),
    )?;
    let x2 = family.post_update_block_beta(&states, 0, spec, second.beta_new_raw)?;
    let second_correction = (&x2 - &x1).mapv(|value| value * value).sum().sqrt();
    Ok(SimplifiedNewtonCorrections {
        first_correction,
        second_correction,
        first_resolution,
        second_resolution,
        after_first: vec![x1],
    })
}

/// The IFT predictor of a certified single-block coefficient mode (gam#2973): the mode `β̂` at the
/// log-smoothing `from` moved to `to` along its tangent, `β̂ + Σ_k Δρ_k dβ̂/dρ_k` with
/// `dβ̂/dρ_k = −(H + S_λ)⁻¹ λ_k S_k β̂`.
///
/// `curvature` is the exact-Newton working set the mode's own solve ended on, so `H` is the
/// curvature that solve certified at `β̂`, and `S_λ` is the penalty at `from`, formed from the
/// structural roots `S_k = R_kᵀR_k` the solve reads
/// ([`crate::blockwise_solve::block_penalty_roots`]). The step is the block's update step
/// ([`ExactNewtonBlockUpdater::step_for_rhs`]) with right-hand side
/// `−Σ_k Δρ_k λ_k R_kᵀ(R_k β̂)`: the stabilized solve and the linear constraints are the ones the
/// Newton-region test that judges the predictor uses, and on an active face the step is the
/// face's one-sided tangent. Forming it needs no evaluation of the family and no outer pricing.
pub(crate) fn single_block_ift_predictor<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    from: &[Array1<f64>],
    to: &[Array1<f64>],
    options: &BlockwiseFitOptions,
    mode_beta: &[Array1<f64>],
    curvature: &BlockWorkingSet,
    active_set: Option<&[usize]>,
) -> Result<Vec<Array1<f64>>, CustomFamilyError> {
    if !single_block_newton_region_probe_applies(family, specs, options) {
        return Err(CustomFamilyError::UnsupportedConfiguration {
            reason: "the IFT predictor covers a single-block solve with no joint penalty, \
                     Jeffreys term or Hessian-vector workspace (gam#2973)"
                .to_string(),
        });
    }
    let (Some(spec), Some(from), Some(to), Some(mode_beta)) =
        (specs.first(), from.first(), to.first(), mode_beta.first())
    else {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: "the IFT predictor needs one block's spec, smoothing pair and mode".to_string(),
        });
    };
    if from.len() != spec.penalties.len() || to.len() != spec.penalties.len() {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: format!(
                "IFT predictor: log-smoothing lengths {} and {} do not match penalties {}",
                from.len(),
                to.len(),
                spec.penalties.len()
            ),
        });
    }
    let BlockWorkingSet::ExactNewton { gradient, hessian } = curvature else {
        return Err(CustomFamilyError::UnsupportedConfiguration {
            reason: "the IFT predictor needs the mode's exact-Newton curvature".to_string(),
        });
    };
    // The solver's own penalty: the structural roots at `from` (#2954), so `S_λ` is the curvature
    // the mode's solve ended on and each `S_k β̂` is `R_kᵀ(R_k β̂)` of the same roots.
    let (s_lambda, terms) = crate::blockwise_solve::block_penalty_roots(0, spec, from)?;
    let mut states = buildblock_states(family, specs)?;
    if mode_beta.len() != states[0].beta.len() {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: format!(
                "IFT predictor: the mode has {} coefficients, the block {}",
                mode_beta.len(),
                states[0].beta.len()
            ),
        });
    }
    let mut tangent_rhs = Array1::<f64>::zeros(mode_beta.len());
    for (term, (&to_k, &from_k)) in terms.iter().zip(to.iter().zip(from.iter())) {
        let delta = to_k - from_k;
        if delta != 0.0 {
            let root = term.root.as_ref();
            let pulled = root
                .t()
                .dot(&root.dot(&mode_beta.slice(ndarray::s![term.columns.clone()])));
            tangent_rhs
                .slice_mut(ndarray::s![term.columns.clone()])
                .scaled_add(-delta * term.lambda, &pulled);
        }
    }
    states[0].beta.assign(mode_beta);
    refresh_all_block_etas(family, specs, &mut states)?;
    let constraints = family.block_linear_constraints(&states, 0, spec)?;
    let step = ExactNewtonBlockUpdater { gradient, hessian }.step_for_rhs(
        &BlockUpdateContext {
            family,
            states: &states,
            spec,
            block_idx: 0,
            s_lambda: &s_lambda,
            options,
            linear_constraints: constraints.as_ref(),
            cached_active_set: active_set,
        },
        tangent_rhs,
    )?;
    Ok(vec![family.post_update_block_beta(&states, 0, spec, step.beta_new_raw)?])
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

fn inner_blockwise_fit_for_product<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    block_log_lambdas: &[Array1<f64>],
    options: &BlockwiseFitOptions,
    warm_start: Option<&ConstrainedWarmStart>,
    product: InnerFitProduct,
) -> Result<BlockwiseInnerResult, CustomFamilyError> {
    // Inner-blockwise prelude waypoints. At large-scale n the cold-start
    // path between function entry and the first PIRLS/JN cycle-summary
    // log can run for many minutes (sometimes hours) silently while
    // row-kernel workspace builds run. Emit a `[STAGE] PIRLS/inner`
    // line at each transition so the next failed run pinpoints which
    // named step holds time. Gated on large-scale n so small-fit
    // tests stay quiet.
    let inner_started = std::time::Instant::now();
    let mut states = buildblock_states(family, specs)?;
    refresh_all_block_etas(family, specs, &mut states)?;
    let total_joint_p = specs.iter().map(|spec| spec.design.ncols()).sum::<usize>();
    let total_joint_n = joint_observation_count(&states);
    const INNER_PRELUDE_LOG_MIN_N: usize = 100_000;
    let prelude_log = total_joint_n >= INNER_PRELUDE_LOG_MIN_N;
    if prelude_log {
        log::debug!(
            "[STAGE] PIRLS/inner step=buildblock_states+refresh_etas elapsed={:.3}s n={} p={} blocks={}",
            inner_started.elapsed().as_secs_f64(),
            total_joint_n,
            total_joint_p,
            specs.len(),
        );
    }
    // An operator-served inner solve tries preconditioned CG within the dense
    // route's cost before it materializes the Hessian (gam#2900).
    let joint_pcg_attempt =
        JointHessianWork::row_pullback(total_joint_n as u64, total_joint_p as u64)
            .pcg_attempt(total_joint_p);
    let has_workspace_source = family.inner_coefficient_hessian_hvp_available(specs);
    // Probe the *spec-aware* joint Hessian: it is the canonical source of the
    // coupled joint curvature. A family may override only
    // `exact_newton_joint_hessian_with_specs` (the variant that has access to
    // the realized block designs needed to assemble the cross-block
    // `X_aᵀ diag(w_ab) X_b` blocks — e.g. the Dirichlet common-parameterization
    // family, whose `evaluate` emits diagonal working sets so the spec-less
    // default block assembler returns `None`). Routing the inner joint-Newton
    // availability gate through the spec-less `exact_newton_joint_hessian`
    // would then mis-classify such a family as "no joint Hessian" and drop it
    // onto pure block-diagonal backfitting, which fails to reach KKT on small,
    // concentrated coupled likelihoods. The `_with_specs` path subsumes the
    // spec-less one for every family (single-block / uncoupled delegate
    // identically), so it is the correct probe here.
    // The DECLARED dense joint curvature is examined where it is consumed (gam#1088).
    //
    // gam#1088's loud arm is a statement about the family's analytic second
    // derivative before the solve begins: a non-finite entry is a contract
    // violation and a typed failure, never a fit. Which state each examination
    // reads:
    //
    // - A family with no HVP workspace consumes the dense curvature it declares,
    //   so this solve examines it here, at the spec seed state `buildblock_states`
    //   built above from each spec's `initial_beta`. A warm-started solve starts
    //   from another β, which this probe does not read.
    // - A workspace-source family does not consume its declared dense matrix in
    //   this solve. A joint-Newton solve consumes the workspace's source, which
    //   the prevalidation below forms through
    //   `exact_newton_joint_hessian_source_from_workspace`, refusing a non-finite
    //   dense build or operator diagonal; a block-separable solve consumes, and
    //   that prevalidation checks, the block Hessians. An entry present only in
    //   the declaration is examined once per fit, at the spec seed of the fit's
    //   specs, by [`refuse_non_finite_declared_joint_curvature`], which every fit
    //   entry calls. Materializing the declaration here built one dense p×p per inner
    //   solve at one unchanging state, on every solve of a BMS flex search (#979).
    //
    // A non-finite entry that only emerges after the coupled loop has driven β to
    // an overflowing operating point is a genuine ρ-degeneracy and still exits
    // gracefully through the in-loop guard.
    let has_joint_exacthessian = has_workspace_source
        || match family.exact_newton_joint_hessian_with_specs(&states, specs)? {
            Some(joint_hessian) => {
                crate::joint_newton::joint_hessian_source_finite_check(
                    &crate::joint_newton::JointHessianSource::Dense(joint_hessian),
                )?;
                true
            }
            None => false,
        };
    // When the family declares its likelihood blocks UNCOUPLED
    // (`∂²L/∂β_a∂β_b = 0` for every a ≠ b) the joint penalized objective is
    // fully separable across blocks: the joint Hessian is exactly
    // block-diagonal and each block carries only its own penalty. On a
    // separable objective block-coordinate descent solves each block's
    // (possibly inequality-constrained) subproblem to its own exact optimum —
    // it IS the joint solve, and each block gets its OWN trust radius, its OWN
    // active-set QP, and its OWN KKT certificate.
    //
    // Forcing the coupled joint-Newton onto such a problem instead couples two
    // independent blocks under ONE shared trust radius and ONE concatenated
    // KKT residual. That is actively harmful when the blocks differ sharply in
    // conditioning — the competing-risks twin time-basis fit (#1025) is the
    // canonical case: two cause-specific baselines share the same I-spline
    // evaluated at the same event times, but one cause sits near its
    // monotonicity-constraint boundary with an O(1e5) hazard-derivative
    // gradient while the other is interior. The shared globalization cannot
    // satisfy both blocks' KKT conditions at once; the joint residual stalls
    // far above tolerance, the inner solve burns its whole cycle budget on
    // every outer ρ-eval, and the fit only survives by falling through to the
    // block-coordinate path anyway (which then converges in a handful of
    // cycles). Route uncoupled multi-block specs straight to that exact
    // separable path. Uncoupled families are routed to blockwise before a joint
    // solve starts, so this stops the engine from attempting — and grinding on
    // — a joint solve it was never required to run.
    //
    // Single-block families and genuinely coupled multi-block families are
    // unaffected: the former never had cross-block coupling to begin with, the
    // latter still take the joint path (their objective is NOT separable, so
    // block-coordinate descent would drop the cross-block ∂²L/∂β_a∂β_b
    // curvature).
    //
    // An armed joint Jeffreys term Φ = ½ log|I(β)| is a joint objective term
    // that only the joint path carries: its score ∇Φ enters the joint Newton
    // stationarity `∇L − Sβ + ∇Φ = 0`, while the block-coordinate cycle
    // below iterates the bare `∇L − Sβ`. The outer value prices −Φ at the
    // returned β, so a blockwise mode would be the unarmed stationary point
    // and the envelope ρ-gradient would not be the derivative of the value
    // (gam#3371). Whenever the family arms Φ and a joint Hessian exists, the
    // joint path owns the solve, single-block and separable alike.
    let blocks_separable = specs.len() >= 2 && family.likelihood_blocks_uncoupled();
    let jeffreys_armed = family.joint_jeffreys_term_required();
    let use_joint_newton = has_joint_exacthessian
        && (jeffreys_armed
            || ((specs.len() >= 2 || has_workspace_source) && !blocks_separable));
    let joint_workspace_requested = use_joint_newton && has_workspace_source;
    // Row-measure consistency for the outer-score subsample (gam#1135 HT path).
    //
    // `BlockwiseFitOptions::outer_score_subsample` carries a per-row
    // Horvitz–Thompson reweighting. The inner β-solve has several likelihood
    // evaluators that must all agree on ONE row measure for the trust-region
    // ratio `ρ = [F(β) − F(β+δ)] / [−g·δ − ½δᵀHδ]` to be valid:
    //
    //   * the coefficient line search, which ALWAYS evaluates
    //     `log_likelihood_only_with_options` and so applies the subsample
    //     whenever it is present in `options`;
    //   * the joint Hessian, built via
    //     `exact_newton_joint_hessian_workspace_with_options` (HT) when the
    //     workspace path is engaged;
    //   * the entry/reload base objective + gradient from
    //     `load_joint_gradient_evaluation`, which only honours the subsample
    //     through its workspace branch — guarded by
    //     `inner_joint_workspace_gradient_available`. A family that does NOT
    //     advertise that capability (e.g. GaussianLocationScale) falls through
    //     to `family.evaluate` / `exact_newton_joint_gradient_evaluation`, which
    //     ignore `options` and score the FULL data.
    //
    // When the base objective is full-data but the line search is HT, the
    // trust-region numerator compares `F_full(β)` against `F_HT(β+δ)`. The two
    // differ by a β-independent constant (the HT-vs-full log-likelihood gap), so
    // `actual_reduction` stays pinned at that constant even as the step shrinks
    // to machine ε — every attempt rejects, the radius collapses, and the inner
    // solve exits non-converged. That cascades to "no candidate seeds passed
    // outer startup validation" and the whole fit fails — the manifestation is a
    // GaussianLocationScale fit with an outer-score subsample installed (manual
    // or auto-installed at scale) that cannot complete its final inner refit.
    //
    // The subsample is an OUTER-score variance-reduction device, consumed by the
    // outer ψ/ρ derivative path (`psi_hyper`); β̂(ρ) itself must stay the
    // unbiased full-data optimum unless the family can run a FULLY HT-consistent
    // inner solve. It can do so exactly when its entry ll+gradient also honour
    // the subsample, i.e. `inner_joint_workspace_gradient_available` (BMS,
    // survival marginal-slope) — there the line search, Hessian, and base
    // objective are all HT and the contract is preserved. Otherwise (the
    // GaussianLocationScale contract: "inner PIRLS never installs the option, so
    // the inner solve continues to consume the exact full-data log-likelihood")
    // the inner solve must run on full data; strip the subsample so the entry
    // objective, gradient/Hessian, line search, and the trust-region
    // row-measure bookkeeping all agree on the full-data measure.
    let inner_consumes_subsample =
        joint_workspace_requested && family.inner_joint_workspace_gradient_available(specs);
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
    let inner_max_cycles_base = options.inner_max_cycles;
    // Per-outer-call inner-cycle cap. The earlier "adaptive inner cycle
    // cap" doubled this mid-loop on plateaus, but that turned out to be
    // the wrong response to stalled descent (descent ratios pinned at
    // ~0.999 paired with a sub-tolerance objective change is the
    // no-descent signal, not a "give Newton more cycles" signal). The
    // plateau-flat-objective convergence certificate in the inner-cycle
    // body now handles that case directly, so the cap stays fixed at the
    // baseline for the lifetime of this outer call.
    let inner_max_cycles = inner_max_cycles_base.max(1);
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
    // below reads these roots. Each block's roots depend only on that block's
    // penalties, so they are formed on rayon workers; the coordinate-descent and
    // line-search loops below stay strictly serial because each accepted block
    // update changes the state seen by later blocks.
    let s_lambdas_started = std::time::Instant::now();
    let penalty_roots = BlockPenaltyRoots::new(specs, block_log_lambdas, joint_bundle)?;
    let s_lambdas = penalty_roots.s_lambdas().to_vec();
    if prelude_log {
        log::debug!(
            "[STAGE] PIRLS/inner step=penalty roots elapsed={:.3}s blocks={} (since inner-start={:.3}s)",
            s_lambdas_started.elapsed().as_secs_f64(),
            specs.len(),
            inner_started.elapsed().as_secs_f64(),
        );
    }
    let objective_state =
        crate::assembly::InnerObjectiveState::new(family, block_log_lambdas, joint_bundle);
    // A cached mode that is refused ONLY because the augmentation strength moved
    // is the coefficient-objective homotopy doing exactly what it exists to do,
    // and it used to be the silent case that broke it (#2612): the ρ half is
    // constant along that path, so before the strength joined the state the
    // whole equality answered `true` at every waypoint and the corrector was
    // skipped whenever the incoming mode happened to still read PSD. Saying so
    // makes a homotopy that is tracking its branch distinguishable, in the run
    // record, from one that is not.
    if let Some(cached) = warm_start.and_then(|seed| seed.cached_inner.as_ref())
        && cached.objective_state.jeffreys_strength() != objective_state.jeffreys_strength()
    {
        log::debug!(
            "[PIRLS/joint-Newton warm-start] cached inner mode is not this objective's: Jeffreys \
             augmentation strength {:.17e} -> {:.17e} at an unchanged smoothing state; correcting \
             rather than reusing (#2612)",
            cached.objective_state.jeffreys_strength(),
            objective_state.jeffreys_strength(),
        );
    }
    let mut cached_active_sets: Vec<Option<Vec<usize>>> = vec![None; specs.len()];
    if let Some(seed) = warm_start
        && seed.block_beta.len() == states.len()
        && seed.active_sets.len() == states.len()
    {
        // The cached mode is reusable only when it was solved for THIS inner
        // coefficient objective — the per-block penalties, the joint bundle
        // (#2615), and the family's Jeffreys augmentation strength (#2612).
        if let Some(cached) = seed.cached_inner.as_ref()
            && cached.objective_state == objective_state
            && cached.converged
            && cached.solved_inner_tol <= inner_tol
            && (!product.requires_laplace_artifacts()
                || (cached.block_logdet_h.is_some_and(f64::is_finite)
                    && cached.block_logdet_s.is_some_and(f64::is_finite)))
            && seed
                .block_beta
                .iter()
                .zip(&states)
                .all(|(beta_seed, state)| beta_seed.len() == state.beta.len())
        {
            for (state, beta_seed) in states.iter_mut().zip(&seed.block_beta) {
                state.beta.assign(beta_seed);
            }
            cached_active_sets = seed.active_sets.clone();
            refresh_all_block_etas(family, specs, &mut states)?;
            let local_ranges = block_param_ranges(specs);
            let block_constraints = collect_block_linear_constraints(family, &states, specs)?;
            let joint_constraints = assemble_joint_linear_constraints(
                &block_constraints,
                &local_ranges,
                total_joint_p,
            )?;
            let mode_active_block = if joint_constraints.is_some() {
                let tight_sets = crate::blockwise_solve::widen_active_sets_to_tight_face(
                    &block_constraints,
                    &states,
                    &cached_active_sets,
                )?;
                assemble_active_constraint_block(
                    &block_constraints,
                    &tight_sets,
                    &local_ranges,
                    total_joint_p,
                )
            } else {
                None
            };
            let mut cached_mode_acceptable = true;
            let mut certified_workspace = None;
            if has_joint_exacthessian {
                match exact_joint_mode_curvature_certificate(
                    family,
                    &states,
                    specs,
                    options,
                    &local_ranges,
                    &s_lambdas,
                    joint_bundle,
                    total_joint_p,
                    mode_active_block.as_ref(),
                    // This site certifies a cached mode rather than resolving a saddle, so no
                    // escape has forced a row onto the face (gam#2695).
                    &[],
                    None,
                ) {
                    Ok(certificate) => {
                        cached_mode_acceptable = !certificate.has_resolvable_negative_curvature();
                        let minimum_whitened_eigenvalue = certificate.minimum_whitened_eigenvalue;
                        let numerical_floor = certificate.numerical_floor;
                        certified_workspace = certificate.workspace;
                        if !cached_mode_acceptable {
                            log::debug!(
                                "[PIRLS/joint-Newton warm-start] refused cached same-rho inner mode: fresh returned-mode curvature lambda_min={:.6e} < -floor={:.6e}; retaining beta only as an uncertified solver seed",
                                minimum_whitened_eigenvalue,
                                numerical_floor,
                            );
                        }
                    }
                    Err(error) => {
                        cached_mode_acceptable = false;
                        certified_workspace = None;
                        log::debug!(
                            "[PIRLS/joint-Newton warm-start] refused cached same-rho inner mode because fresh returned-mode curvature could not be certified ({error}); retaining beta only as an uncertified solver seed"
                        );
                    }
                }
            }
            if cached_mode_acceptable {
                log::debug!(
                    "[PIRLS/joint-Newton warm-start] reused cached same-rho inner mode | cycles={} product={product:?} logdet_h={:?} logdet_s={:?}",
                    cached.cycles,
                    cached.block_logdet_h,
                    cached.block_logdet_s,
                );
                return Ok(BlockwiseInnerResult {
                    cone_normalizer: None,
                    solved_inner_tol: cached.solved_inner_tol,
                    block_states: states,
                    terminal_working_sets: cached.terminal_working_sets.clone(),
                    terminal_likelihood_score: cached.terminal_likelihood_score.clone(),
                    active_sets: normalize_active_sets(cached_active_sets),
                    log_likelihood: cached.log_likelihood,
                    penalty_value: cached.penalty_value,
                    cycles: cached.cycles,
                    converged: cached.converged,
                    terminal_convergence_state: None,
                    terminal_carrying_block: None,
                    block_logdet_h: if product.requires_laplace_artifacts() {
                        cached.block_logdet_h
                    } else {
                        None
                    },
                    block_logdet_s: if product.requires_laplace_artifacts() {
                        cached.block_logdet_s
                    } else {
                        None
                    },
                    s_lambdas,
                    joint_workspace: certified_workspace,
                    kkt_residual: cached.kkt_residual.clone(),
                    active_constraints: cached.active_constraints.clone(),
                    // Equal to `cached.objective_state` by the guard above.
                    objective_state,
                });
            }
        }
        // Cold-start path: copy prior β where dimensions match
        // (best-effort; mismatched blocks keep the freshly-built
        // initial state).
        for (b, beta_seed) in seed.block_beta.iter().enumerate() {
            if beta_seed.len() == states[b].beta.len() {
                let beta_projected =
                    family.post_update_block_beta(&states, b, &specs[b], beta_seed.clone())?;
                states[b].beta.assign(&beta_projected);
            }
        }
        cached_active_sets = seed.active_sets.clone();
        refresh_all_block_etas(family, specs, &mut states)?;
    }
    seat_inner_start_inside_block_constraints(family, specs, &mut states)?;
    let load_joint_started = std::time::Instant::now();
    if prelude_log {
        log::debug!(
            "[STAGE] PIRLS/inner step=load_joint_gradient_evaluation begin use_joint_newton={} joint_workspace_requested={} (since inner-start={:.3}s)",
            use_joint_newton,
            joint_workspace_requested,
            inner_started.elapsed().as_secs_f64(),
        );
    }
    let (current_log_likelihood, mut cached_eval, cached_joint_gradient, cached_joint_workspace) =
        if use_joint_newton {
            let (log_likelihood, gradient, eval, workspace) = load_joint_gradient_evaluation(
                family,
                specs,
                options,
                &states,
                joint_workspace_requested,
                None,
            )?;
            (log_likelihood, eval, gradient, workspace)
        } else {
            let eval = family.evaluate(&states)?;
            let log_likelihood = eval.log_likelihood;
            (log_likelihood, Some(eval), None, None)
        };
    if prelude_log {
        log::debug!(
            "[STAGE] PIRLS/inner step=load_joint_gradient_evaluation end elapsed={:.3}s log_likelihood={:.6e} has_gradient={} has_workspace={}",
            load_joint_started.elapsed().as_secs_f64(),
            current_log_likelihood,
            cached_joint_gradient.is_some(),
            cached_joint_workspace.is_some(),
        );
    }
    // Validate the one authoritative curvature source at the inner-solve
    // boundary. Workspace families must use that exact source here and in
    // cycle 0; asking `family.evaluate` for block Hessians would assemble the
    // same CTN rowwise-Kronecker Gram a second time at the same beta. Families
    // without a workspace retain the generic block-Hessian guard.
    let validate_started = std::time::Instant::now();
    let cached_joint_hessian_source = if joint_workspace_requested {
        let workspace = cached_joint_workspace.as_ref().ok_or_else(|| {
            "joint Newton requested an exact Hessian workspace, but gradient loading retained none"
                .to_string()
        })?;
        Some(
            exact_newton_joint_hessian_source_from_workspace(
                workspace,
                total_joint_p,
                MaterializationIntent::InnerSolve,
                "joint Newton inner prevalidation Hessian source",
            )?
            .ok_or_else(|| {
                "joint Newton exact Hessian workspace supplied no inner-solve curvature source"
                    .to_string()
            })?,
        )
    } else {
        // Gradient-override families (e.g. Gaussian/Binomial location-scale,
        // whose `exact_newton_joint_gradient_evaluation` serves the exact joint
        // score) return no cached evaluation. Materialize it once so the
        // non-workspace block-Hessian guard cannot be skipped (#2108 / #1820).
        if cached_eval.is_none() {
            cached_eval = Some(family.evaluate(&states)?);
        }
        if let Some(eval) = cached_eval.as_ref() {
            validate_block_hessians_finite(eval)?;
        }
        None
    };
    if prelude_log {
        log::debug!(
            "[STAGE] PIRLS/inner step=validate_block_hessians_finite elapsed={:.3}s checked={}",
            validate_started.elapsed().as_secs_f64(),
            cached_eval.is_some() || cached_joint_hessian_source.is_some(),
        );
    }
    let penalty_started = std::time::Instant::now();
    let mut current_penalty = penalty_roots.value_of_states(&states).value;
    if prelude_log {
        log::debug!(
            "[STAGE] PIRLS/inner step=penalty value elapsed={:.3}s penalty={:.6e} (prelude_total={:.3}s)",
            penalty_started.elapsed().as_secs_f64(),
            current_penalty,
            inner_started.elapsed().as_secs_f64(),
        );
    }
    let mut lastobjective = -current_log_likelihood + current_penalty;
    let mut converged = false;
    let mut cycles_done = 0usize;
    // The decision variables of the most recent completed cycle. Whatever cycle
    // the loop exits on, this holds the numbers the convergence verdict was
    // taken against, so a non-convergence refusal can name them instead of
    // reporting only how many cycles ran.
    let mut terminal_convergence_state: Option<gam_problem::InnerConvergenceTerminalState> = None;
    // Pre-allocate per-block eta backup buffers to avoid O(n) allocation
    // per block per cycle in the backtracking line search.
    let mut eta_backups: Vec<Array1<f64>> =
        states.iter().map(|s| Array1::zeros(s.eta.len())).collect();

    // ── Joint Newton fast path ──
    //
    // When the family provides an exact joint Hessian (GAMLSS location-scale),
    // solve the full (p_mu + p_ls) × (p_mu + p_ls) system in one Newton step
    // per cycle instead of iterating between blocks. This converges quadratically
    // (5-10 steps) instead of linearly (20-100+ blockwise cycles).
    //
    // Generic block-diagonal surrogate families may still fall back to
    // blockwise iteration if the joint surrogate is unavailable. Families that
    // advertise a real coupled joint Hessian must not: the blockwise loop only
    // sees principal blocks, so it drops the cross-block curvature that makes
    // the joint problem well conditioned near saturated optima.

    // `last_residual_tol` mirrors the per-cycle KKT tolerance computed inside
    // the joint-Newton loop (`inner_tol · (1 + max(‖∇L‖∞, ‖Sβ‖∞))`). It must
    // live at function scope so both the post-converged exit block inside
    // `if use_joint_newton` AND the post-block-fit IFT residual builder
    // outside that branch can thread the same tolerance into the
    // `ProjectedKktResidual::with_metadata(...)` builder. Seed at `inner_tol`
    // so a path that skips the loop entirely (no joint-Newton, or zero
    // cycles) still records a finite, non-NaN tolerance on the residual
    // carrier rather than NaN.
    let last_residual_tol: f64 = inner_tol;

    if use_joint_newton {
        return fit_exact_joint(ExactJointFitContext {
            family,
            specs,
            block_log_lambdas,
            options,
            states,
            s_lambdas,
            penalty_roots,
            joint_bundle,
            lastobjective,
            converged,
            cycles_done,
            terminal_convergence_state,
            inner_tol,
            inner_max_cycles,
            cached_active_sets,
            current_log_likelihood,
            cached_eval,
            cached_joint_gradient,
            cached_joint_workspace,
            cached_joint_hessian_source,
            objective_state,
            joint_workspace_requested,
            joint_pcg_attempt,
            total_joint_n,
            prelude_log,
            inner_started: &inner_started,
            last_residual_tol,
            product,
        });
    }

    let mut cached_eval = match cached_eval {
        Some(eval) => eval,
        None => family.evaluate(&states)?,
    };
    lastobjective = -cached_eval.log_likelihood + current_penalty;

    // Divergence-detection state for the blockwise loop.
    //
    // Some family parameterizations (e.g. BernoulliMarginalSlopeFamily with
    // linkwiggle + scorewarp) carry a near-null direction in the joint
    // Hessian when the link-deviation basis's empirical anchor — fixed at
    // the rigid-pilot η₀ when the basis is constructed — drifts during
    // PIRLS as the location/spatial blocks update η₀. The Newton step
    // becomes dominated by that null direction and is clamped at
    // MAX_NEWTON_STEP every cycle while β grows linearly along it; the
    // log-likelihood stays frozen, only the penalty changes (slowly).
    // Without an early-exit the loop runs to inner_max_cycles producing
    // the same -loglik over and over, which at large scale (each cycle
    // ~0.5s) burns ~50s per ρ-cost call and stacks up to a 2400s timeout.
    //
    // Detect the pattern and bail with `converged = false` so the cost
    // call returns Err / +∞, BFGS κ-optim backs off the divergent ρ
    // region, and the outer loop progresses instead of grinding.

    // Per-block trust-region radius in the block's penalized-Hessian metric.
    // Updated each cycle by `update_joint_trust_region_radius` (the same
    // function the joint-Newton path uses) on a real model-vs-truth rho
    // computed from each block's penalized quadratic. Using the curvature
    // metric here avoids the same starvation mechanism fixed in the joint
    // path: one near-null coordinate in a block must not raw-rescale every
    // other coordinate in that block. The η-overflow safety half of the
    // previous static `MAX_NEWTON_STEP = 20.0` is owned by the family's
    // `max_feasible_step_size` barrier check, called by the line search below;
    // this variable handles only the algorithmic trust-region half. The
    // initial seed value is the family-declared safe step for a fresh fit; the
    // function then adapts it freely (clamped to [1e-12, 1e6] by the function
    // itself, same as the joint path).
    const BLOCK_NEWTON_STEP_INITIAL: f64 = 20.0;
    let mut block_max_step: Vec<f64> = vec![BLOCK_NEWTON_STEP_INITIAL; specs.len()];

    let mut prev_log_likelihood_for_divergence_check = cached_eval.log_likelihood;
    // Frozen-loglik streak rides the shared window discipline
    // (loop_guard::FlatStreak, #968); the frozen-loglik predicate and the
    // clamped-step side condition below stay local — they are policy about
    // what counts as flat, which this loop rightly owns.
    let mut frozen_loglik_streak =
        gam_solve::loop_guard::FlatStreak::new(DIVERGENCE_FROZEN_LOGLIK_CYCLES);
    // Coordinate descent visits each block in turn, so `max_proposed_step`
    // (the per-cycle max across blocks) only fires the cap on cycles where
    // the divergent block is the active one. On a near-null direction this
    // produces an alternation pattern (e.g. cap, cap, small, cap, small,
    // cap, …) and a strict "consecutive cycles where step is clamped"
    // requirement resets the counter every time another block's smaller
    // step dominates the per-cycle maximum. The frozen-loglik signal,
    // however, is a property of the joint state — it stays true across
    // every cycle of the alternation. Track frozen-loglik consecutively
    // and require that `step_clamped` was observed AT LEAST ONCE inside
    // the frozen run (rather than EVERY cycle).
    let mut clamped_step_in_frozen_run: bool = false;
    const DIVERGENCE_FROZEN_LOGLIK_CYCLES: usize = 8;

    let is_dynamic = family.block_geometry_is_dynamic();
    for cycle in 0..inner_max_cycles {
        // Fires at the top of each blockwise coordinate cycle so we can count
        // iterations from CI logs when a benchmark hangs inside the first
        // outer-eval. Emitted at info-level: same rationale as the joint-Newton
        // sibling above — silent-grind diagnosis without debug logs.
        log::debug!(
            "[PIRLS/blockwise coord] cycle {:>3}/{} | -loglik {:.6e} | penalty {:.6e} | objective {:.6e}",
            cycle,
            inner_max_cycles,
            -cached_eval.log_likelihood,
            current_penalty,
            lastobjective,
        );
        let mut max_proposed_beta_step = 0.0_f64;
        // The block update's own step BEFORE the trust-region truncation. It is
        // zero exactly at a fixed point of the block map (the penalized score
        // `rhs` vanishes under a positive-definite `H + S`), whereas the
        // truncated step also goes to zero when the radius collapses, so only
        // this one can stand in for stationarity when no residual is measured.
        let mut max_untruncated_beta_step = 0.0_f64;
        let mut max_accepted_beta_step = 0.0_f64;
        let mut trust_boundary_hit_in_cycle = false;

        let mut objective_cycle_prev = lastobjective;
        // Reuse cached evaluation from end of previous cycle (or initial eval).
        // For dynamic families, the end-of-cycle evaluation is also reused here
        // instead of re-evaluating redundantly — the state hasn't changed since
        // the last cycle's final evaluate.
        let mut cycle_eval = std::mem::replace(
            &mut cached_eval,
            FamilyEvaluation {
                log_likelihood: 0.0,
                blockworking_sets: Vec::new(),
            },
        );
        if cycle_eval.blockworking_sets.len() != specs.len() {
            return Err(CustomFamilyError::trial_point(format!(
                "family returned {} block working sets, expected {}",
                cycle_eval.blockworking_sets.len(),
                specs.len()
            )));
        }
        // Track whether any block was modified this cycle (for dynamic families,
        // we only need to re-evaluate before block b if a previous block changed).
        let mut any_block_modified = false;
        for b in 0..specs.len() {
            if is_dynamic && any_block_modified {
                // Only re-evaluate if a previous block in this cycle actually
                // modified coefficients. Skips the redundant evaluate for the
                // first block (b=0) since cached_eval is still valid.
                refresh_all_block_etas(family, specs, &mut states)?;
                cycle_eval = family.evaluate(&states)?;
                if cycle_eval.blockworking_sets.len() != specs.len() {
                    return Err(CustomFamilyError::trial_point(format!(
                        "family returned {} block working sets, expected {}",
                        cycle_eval.blockworking_sets.len(),
                        specs.len()
                    )));
                }
            }

            let spec = &specs[b];
            let work = &cycle_eval.blockworking_sets[b];
            let linear_constraints = family.block_linear_constraints(&states, b, spec)?;
            let s_lambda = &s_lambdas[b];
            let updater = work.updater();
            let update = updater.compute_update_step(&BlockUpdateContext {
                family,
                states: &states,
                spec,
                block_idx: b,
                s_lambda,
                options,
                linear_constraints: linear_constraints.as_ref(),
                cached_active_set: cached_active_sets[b].as_deref(),
            })?;
            if let Some(active_set) = update.active_set {
                cached_active_sets[b] = Some(active_set);
            }
            let beta_new_raw = update.beta_new_raw;
            let beta_new = family.post_update_block_beta(&states, b, spec, beta_new_raw.clone())?;
            reject_constrained_post_update_repair(
                b,
                spec,
                &beta_new_raw,
                &beta_new,
                linear_constraints.as_ref(),
            )?;
            let beta_old = states[b].beta.clone();
            let raw_delta = &beta_new - &beta_old;
            max_untruncated_beta_step = raw_delta
                .iter()
                .copied()
                .map(f64::abs)
                .fold(max_untruncated_beta_step, f64::max);
            // Per-block trust-region radius in the block's local
            // penalized-Hessian metric. The cap is the current value of
            // `block_max_step[b]`, updated below via
            // `update_joint_trust_region_radius` once we know rho.
            let block_cap = block_max_step[b];
            let (delta, step_metric_norm) = truncate_block_step_to_metric_radius(
                spec,
                work,
                s_lambda,
                raw_delta,
                block_cap,
            )?;
            let step_hit_trust_boundary =
                joint_block_step_hit_trust_boundary(step_metric_norm, block_cap);
            trust_boundary_hit_in_cycle |= step_hit_trust_boundary;
            // Capture the objective at the start of this block update so
            // we can compute the true `actual_reduction` once the line
            // search has finished. `objective_cycle_prev` is the running
            // total: it advances inside the line search whenever a trial
            // is accepted, so we must snapshot it here.
            let obj_before_block = objective_cycle_prev;
            let old_block_penalty = penalty_roots.block_value(b, &beta_old);
            let step_beta_inf = delta.iter().copied().map(f64::abs).fold(0.0, f64::max);
            max_proposed_beta_step = max_proposed_beta_step.max(step_beta_inf);
            log::trace!(
                "[PIRLS/blockwise step] block={b} |delta|inf={step_beta_inf:.6e} \
                 metric_norm={step_metric_norm:.6e} cap={block_cap:.6e} \
                 hit_boundary={step_hit_trust_boundary} \
                 block_s_lambda_frob={:.6e} joint_bundle={} obj_before={obj_before_block:.9e}",
                s_lambda.iter().map(|v| v * v).sum::<f64>().sqrt(),
                joint_bundle.map(|bundle| bundle.specs().len()).unwrap_or(0),
            );
            if step_beta_inf <= inner_tol {
                continue;
            }

            // Damped update: require non-increasing penalized objective under dynamic geometry.
            // Precompute X * delta once so line-search eta updates are O(n) not O(np).
            // Reuse pre-allocated eta backup to avoid O(n) allocation per block per cycle.
            let eta_checkpoint = BlockEtaCheckpoint::capture_reuse(&states[b], &mut eta_backups[b]);
            let x_delta = if !is_dynamic {
                Some(spec.solver_design().matrixvectormultiply(&delta))
            } else {
                None
            };
            let mut accepted = false;
            // Barrier-aware step ceiling: families with natural log-barrier
            // terms (e.g. log(h') in transformation-normal) report the maximum
            // feasible step fraction so the line search never evaluates the
            // likelihood outside its domain.
            let barrier_ceiling = family
                .max_feasible_step_size(&states, b, &delta)?
                .unwrap_or(1.0);
            // Reuse trial_beta_buf to avoid allocation per backtracking trial.
            let mut trial_beta_buf = beta_old.clone();
            let mut accepted_bt: usize = usize::MAX;
            for bt in 0..8 {
                let alpha = (0.5f64.powi(bt)).min(barrier_ceiling);
                trial_beta_buf.assign(&beta_old);
                trial_beta_buf.scaled_add(alpha, &delta);
                let trial_beta =
                    family.post_update_block_beta(&states, b, spec, trial_beta_buf.clone())?;
                reject_constrained_post_update_repair(
                    b,
                    spec,
                    &trial_beta_buf,
                    &trial_beta,
                    linear_constraints.as_ref(),
                )?;
                states[b].beta = trial_beta;
                // Use precomputed X*delta when geometry is static and beta wasn't modified.
                if let Some(ref xd) = x_delta {
                    if states[b].beta == trial_beta_buf {
                        eta_checkpoint.restore_eta_with_step(&mut states[b], alpha, xd);
                    } else {
                        refresh_single_block_eta(family, specs, &mut states, b)?;
                    }
                } else {
                    refresh_single_block_eta(family, specs, &mut states, b)?;
                }
                let trial_block_penalty = penalty_roots.block_value(b, &states[b].beta);
                let trial_penalty = current_penalty - old_block_penalty + trial_block_penalty;
                // The early exit certifies that the accept test below would
                // refuse the trial, so its slack is the accept test's own
                // round-off slack at the incumbent, not an absolute number
                // (the joint loop made the same change in `e2b49a23f`).
                let blockwise_slack =
                    joint_objective_roundoff_slack(objective_cycle_prev, objective_cycle_prev, 0.0);
                let line_search_options = coefficient_line_search_options(
                    options,
                    objective_cycle_prev - trial_penalty + blockwise_slack,
                );
                let trial_ll =
                    match family.log_likelihood_only_with_options(&states, &line_search_options) {
                        Ok(value) => value,
                        Err(reason) => {
                            log::trace!(
                                "[PIRLS/blockwise trial] block={b} bt={bt} alpha={alpha:.6e} \
                                 LIKELIHOOD REFUSED: {reason}"
                            );
                            states[b].beta.assign(&beta_old);
                            eta_checkpoint.restore_eta(&mut states[b]);
                            continue;
                        }
                    };
                let trialobjective = -trial_ll + trial_penalty;
                log::trace!(
                    "[PIRLS/blockwise trial] block={b} bt={bt} alpha={alpha:.6e} \
                     -trial_ll={:.9e} trial_penalty={:.9e} trialobjective={:.9e} \
                     prev={:.9e} margin={:.3e}",
                    -trial_ll,
                    trial_penalty,
                    trialobjective,
                    objective_cycle_prev,
                    objective_cycle_prev + blockwise_slack - trialobjective,
                );
                if trialobjective.is_finite()
                    && trialobjective
                        <= objective_cycle_prev
                            + joint_objective_roundoff_slack(
                                objective_cycle_prev,
                                trialobjective,
                                0.0,
                            )
                {
                    objective_cycle_prev = trialobjective;
                    current_penalty = trial_penalty;
                    accepted = true;
                    accepted_bt = bt as usize;
                    break;
                }
            }
            // Trust-region update for this block, using the same
            // `update_joint_trust_region_radius` strategy the
            // joint-Newton path uses. Predicted reduction is computed
            // from the per-block penalized quadratic model:
            //
            //   Q(β + αδ) ≈ Q(β) − α·rhs·δ + 0.5·α²·δ·H_pen·δ
            //   predicted_reduction(α) = α·(rhs·δ) − 0.5·α²·(δ·H_pen·δ)
            //
            // where `rhs = score − S·β` is the penalized gradient (in
            // maximize-direction) and `H_pen = H + S` is the penalized
            // observed information.
            // Actual reduction is the true penalized objective change
            // measured by the line search; rho = actual / predicted is
            // the standard model-vs-truth ratio that drives the same
            // 0.25 / 0.75 grow-shrink rules `update_joint_trust_region_radius`
            // already implements for the joint path.
            let alpha_accepted = if accepted {
                0.5_f64.powi(accepted_bt as i32)
            } else {
                0.0
            };
            let (rhs_block, hpen_delta_full): (Array1<f64>, Array1<f64>) = match work {
                BlockWorkingSet::ExactNewton { gradient, .. } => {
                    let rhs = gradient - &s_lambda.dot(&beta_old);
                    let hpen = block_penalized_hessian_vector(
                        spec,
                        work,
                        s_lambda,
                        &delta,
                    );
                    (rhs, hpen)
                }
                BlockWorkingSet::Diagonal {
                    working_response,
                    working_weights,
                } => {
                    // IRLS local-quadratic gradient and Hessian:
                    //   rhs = X^T W (z − Xβ) − Sβ
                    //   H_pen δ = X^T W X δ + Sδ
                    let solver_design = spec.solver_design();
                    let xb = solver_design.matrixvectormultiply(&beta_old);
                    let resid = working_response - &xb;
                    let w_resid = &resid * working_weights;
                    let mut rhs = solver_design.transpose_vector_multiply(&w_resid);
                    rhs -= &s_lambda.dot(&beta_old);
                    let hpen = block_penalized_hessian_vector(
                        spec,
                        work,
                        s_lambda,
                        &delta,
                    );
                    (rhs, hpen)
                }
                BlockWorkingSet::NaturalDiagonal { score, .. } => {
                    let mut rhs = spec.solver_design().transpose_vector_multiply(score);
                    rhs -= &s_lambda.dot(&beta_old);
                    let hpen = block_penalized_hessian_vector(
                        spec,
                        work,
                        s_lambda,
                        &delta,
                    );
                    (rhs, hpen)
                }
            };
            let rhs_dot_delta = rhs_block.dot(&delta);
            let delta_dot_hpen = delta.dot(&hpen_delta_full);
            let predicted_reduction = alpha_accepted * rhs_dot_delta
                - 0.5 * alpha_accepted * alpha_accepted * delta_dot_hpen;
            let actual_reduction = obj_before_block - objective_cycle_prev;
            // What comparing the two block objectives accumulates, so the
            // controller's ratio carries the rounding this evaluation can
            // carry in both its numerator and denominator (gam#2977 S2,
            // gam#3240). Only this block's
            // penalty moved; the other blocks' penalty values enter through
            // the objective magnitudes.
            let old_block_penalty_value = penalty_roots.block_penalty_value(b, &beta_old);
            let trial_block_penalty_value = penalty_roots.block_penalty_value(b, &states[b].beta);
            let block_accumulation = ObjectiveAccumulation::between_endpoints(
                spec.solver_design().nrows(),
                old_block_penalty_value.depth,
                [obj_before_block, objective_cycle_prev],
                [
                    old_block_penalty_value.magnitude,
                    trial_block_penalty_value.magnitude,
                ],
                [0.0, 0.0],
            );
            let trust_update = update_joint_trust_region_radius(
                block_max_step[b],
                alpha_accepted * step_metric_norm,
                actual_reduction,
                predicted_reduction,
                // Growth is judged on the step's own prediction, which leaves
                // this route byte-identical (gam#2714).
                predicted_reduction,
                inner_tol * (1.0 + obj_before_block.abs()),
                // The blockwise path takes ONE step per block per cycle rather
                // than a backtracking ladder, so it has no shrink sequence to
                // read a resolution off (gam#2612). `0.0` means "nothing
                // measured"; the band is then the accumulation ceiling alone,
                // and with nothing measured the residual flag cannot be
                // consulted.
                0.0,
                block_accumulation.roundoff_ceiling(),
                false,
            );
            // A KEPT STEP NEITHER SIDE OF THE RATIO CAN RESOLVE IS NEUTRAL, NOT
            // REJECTED (gam#3289). On this path the line search above decides
            // whether the step is kept; the controller only sizes the next
            // region. It reads a prediction inside the `|f|·1e-14` floor as
            // `rho = -inf`, and it calls a realized change neutral only while
            // that change sits inside the same floor. A realized decrease above
            // the floor but inside the evaluation's own rounding ceiling
            // satisfies neither the neutral test nor the gam#2637 override, so
            // the controller shrinks the region to half the kept step. Neither
            // reading of that change supports the shrink. If it is rounding,
            // the step is neutral and the region holds. If it is a genuine
            // decrease, the override accepts it and the region again holds.
            // Only a model that predicts ascent is evidence against the region,
            // and this one predicted a non-negative decrease.
            //
            // Measured on a railed `bounded()` slope, whose latent logit walks
            // toward the injective clamp at one unit per cycle while the
            // objective contracts by `e^-1` per cycle. At cycle 30 the realized
            // change was `5.400e-13` against a floor of `5.366e-13`. The radius
            // went from `40` to `5e-6`, the next step hit it, and the
            // frozen-likelihood divergence exit refused the fit three cycles
            // before the clamp would have produced the exactly-zero accepted
            // step that certifies it.
            let kept_step_is_numerically_neutral = accepted
                && !trust_update.accepted
                && trust_update.rho == f64::NEG_INFINITY
                && predicted_reduction.is_finite()
                && predicted_reduction >= 0.0
                && actual_reduction >= 0.0
                && actual_reduction <= block_accumulation.roundoff_ceiling();
            block_max_step[b] = if kept_step_is_numerically_neutral {
                block_max_step[b]
            } else {
                trust_update.radius
            };
            if !accepted {
                states[b].beta.assign(&beta_old);
                eta_checkpoint.restore_eta(&mut states[b]);
                if let BlockWorkingSet::ExactNewton { gradient, .. } = work {
                    let raw_descent = gradient - &s_lambda.dot(&beta_old);
                    let (descent_dir, descent_metric_norm) = truncate_block_step_to_metric_radius(
                        spec,
                        work,
                        s_lambda,
                        raw_descent,
                        block_cap,
                    )?;
                    trust_boundary_hit_in_cycle |=
                        joint_block_step_hit_trust_boundary(descent_metric_norm, block_cap);
                    let dir_norm = descent_dir.iter().fold(0.0_f64, |m, &v| m.max(v.abs()));
                    if dir_norm > inner_tol {
                        // Precompute X * descent_dir once for incremental eta updates.
                        let x_descent = if !is_dynamic {
                            Some(spec.solver_design().matrixvectormultiply(&descent_dir))
                        } else {
                            None
                        };
                        let descent_barrier_ceiling = family
                            .max_feasible_step_size(&states, b, &descent_dir)?
                            .unwrap_or(1.0);
                        for bt in 0..12 {
                            let alpha = (0.5f64.powi(bt)).min(descent_barrier_ceiling);
                            trial_beta_buf.assign(&beta_old);
                            trial_beta_buf.scaled_add(alpha, &descent_dir);
                            let trial_beta = family.post_update_block_beta(
                                &states,
                                b,
                                spec,
                                trial_beta_buf.clone(),
                            )?;
                            reject_constrained_post_update_repair(
                                b,
                                spec,
                                &trial_beta_buf,
                                &trial_beta,
                                linear_constraints.as_ref(),
                            )?;
                            states[b].beta = trial_beta;
                            if let Some(ref xd) = x_descent {
                                if states[b].beta == trial_beta_buf {
                                    eta_checkpoint.restore_eta_with_step(&mut states[b], alpha, xd);
                                } else {
                                    refresh_single_block_eta(family, specs, &mut states, b)?;
                                }
                            } else {
                                refresh_single_block_eta(family, specs, &mut states, b)?;
                            }
                            let trial_block_penalty = penalty_roots.block_value(b, &states[b].beta);
                            let trial_penalty =
                                current_penalty - old_block_penalty + trial_block_penalty;
                            let blockwise_slack = joint_objective_roundoff_slack(
                                objective_cycle_prev,
                                objective_cycle_prev,
                                0.0,
                            );
                            let line_search_options = coefficient_line_search_options(
                                options,
                                objective_cycle_prev - trial_penalty + blockwise_slack,
                            );
                            let trial_ll = match family
                                .log_likelihood_only_with_options(&states, &line_search_options)
                            {
                                Ok(value) => value,
                                Err(_) => {
                                    states[b].beta.assign(&beta_old);
                                    eta_checkpoint.restore_eta(&mut states[b]);
                                    continue;
                                }
                            };
                            let trialobjective = -trial_ll + trial_penalty;
                            if trialobjective.is_finite()
                                && trialobjective
                                    <= objective_cycle_prev
                                        + joint_objective_roundoff_slack(
                                            objective_cycle_prev,
                                            trialobjective,
                                            0.0,
                                        )
                            {
                                objective_cycle_prev = trialobjective;
                                current_penalty = trial_penalty;
                                accepted = true;
                                break;
                            }
                            states[b].beta.assign(&beta_old);
                            eta_checkpoint.restore_eta(&mut states[b]);
                        }
                    }
                }
            }
            if !accepted {
                states[b].beta.assign(&beta_old);
                eta_checkpoint.restore_eta(&mut states[b]);
            } else {
                let accepted_step = states[b]
                    .beta
                    .iter()
                    .zip(beta_old.iter())
                    .map(|(new, old)| (new - old).abs())
                    .fold(0.0_f64, f64::max);
                max_accepted_beta_step = max_accepted_beta_step.max(accepted_step);
                any_block_modified = true;
            }
            // Recycle the checkpoint's buffer back into the pre-allocated pool.
            eta_backups[b] = eta_checkpoint.into_buffer();
        }

        // For non-dynamic families, incremental eta updates within the block loop
        // maintain correct etas. Only refresh from scratch for dynamic-geometry families
        // where block interactions may require recomputation.
        if is_dynamic {
            refresh_all_block_etas(family, specs, &mut states)?;
        }
        cached_eval = family.evaluate(&states)?;
        current_penalty = penalty_roots.value_of_states(&states).value;
        let objective = -cached_eval.log_likelihood + current_penalty;
        let objective_change = (objective - lastobjective).abs();
        lastobjective = objective;
        cycles_done = cycle + 1;

        // Divergence guard (mirrors the joint-Newton sibling, gam#554): a
        // non-finite objective / log-likelihood means a near-unidentified
        // penalized block has propagated NaN mass through the coordinate
        // descent. Every convergence and divergence-frozen exit below is a
        // finite `<=` comparison that NaN silently defeats, so without this
        // the loop grinds the full `inner_max_cycles` on every outer ρ-eval
        // and startup seed. Break unconverged so the outer optimizer rejects
        // this point immediately instead of burning the budget.
        if !objective.is_finite() || !cached_eval.log_likelihood.is_finite() {
            log::debug!(
                "[PIRLS/blockwise convergence] cycle {:>3} | divergence guard: non-finite inner state (objective={:.3e}, -loglik={:.3e}); returning unconverged so the outer optimizer rejects this ρ evaluation instead of running to inner_max_cycles.",
                cycle,
                objective,
                -cached_eval.log_likelihood,
            );
            converged = false;
            break;
        }

        // Scale-aware tolerances — see the matching joint-Newton path
        // above for the rationale. At large scale absolute step/residual
        // tolerances against `inner_tol = 1e-6` keep this loop spinning
        // long after the objective has gone flat.
        let beta_inf = states
            .iter()
            .flat_map(|s| s.beta.iter().copied())
            .map(f64::abs)
            .fold(0.0_f64, f64::max);
        let step_tol = inner_tol * (1.0 + beta_inf);
        let objective_tol = inner_tol * (1.0 + objective.abs());
        // The caller's tolerance is a convergence choice; the residual's own rounding band is a
        // resolution, and the target is never below it, as on the joint path (#2812). Without
        // it a residual inside the band cannot certify, so a mode at its root to rounding is
        // reported unconverged: on the event-history slope surface at λ = 1.09e9 residuals of
        // 2e-8..1.6e-7 stood against a target of 1.4e-8 and a penalty band of 1e-6, and every
        // branch-continuation corrector there refused (gam#2973).
        let stationarity_band = if has_joint_exacthessian {
            let data_gradient_inf = cached_eval
                .blockworking_sets
                .iter()
                .filter_map(|set| match set {
                    BlockWorkingSet::ExactNewton { gradient, .. } => Some(
                        gradient
                            .iter()
                            .fold(0.0_f64, |largest, value| largest.max(value.abs())),
                    ),
                    _ => None,
                })
                .fold(0.0_f64, f64::max);
            let block_betas: Vec<&Array1<f64>> = states.iter().map(|state| &state.beta).collect();
            Some(exact_joint_fit::joint_stationarity_rounding_band(
                &s_lambdas,
                &block_betas,
                None,
                data_gradient_inf,
                total_joint_n,
            ))
        } else {
            None
        };
        let residual_tol = stationarity_band.map_or(objective_tol, |band| objective_tol.max(band));
        // The premise this used to skip the measurement on is true and the
        // conclusion drawn from it was not (gam#2612).
        //
        // TRUE: for a single-block model the blockwise iteration IS the joint
        // iteration, so block-conditional convergence implies joint
        // convergence. The stall this guard was written against — the
        // block-conditional and joint gradient formulations disagreeing by
        // ~10× the tolerance and burning cycles on an already-converged
        // solution — is a MULTI-block phenomenon: with one block the two
        // formulations are the same function and cannot disagree.
        //
        // FALSE: that "block-conditional convergence implies joint
        // convergence" licenses ASSUMING joint stationarity. `specs.len() >= 2`
        // made this `true` unconditionally for one block, and the surrounding
        // test is `max_accepted_step <= tol && objective_change <= tol` — both
        // of which are EXACTLY ZERO when the line search accepts nothing. A
        // solve that proposed a step of `1.038e1` against a step tolerance of
        // `1.0e-11` and accepted none of it was certified as converged at cycle
        // 0, and its zero iterate was published as the mode. "Nothing moved"
        // and "nothing needed to move" are the same two numbers; only the
        // residual tells them apart.
        //
        // So measure it for one block too. The premise says the answer must
        // agree with the block-conditional verdict when that verdict is real,
        // which is exactly why measuring costs nothing here.
        let stationarity_residual = if has_joint_exacthessian {
            exact_newton_joint_stationarity_inf_norm(
                family,
                specs,
                &cached_eval,
                &states,
                &s_lambdas,
            )?
        } else {
            None
        };
        // `true` only for a residual that was MEASURED and is within tolerance.
        // A family with no exact joint curvature has no residual to measure, and
        // an unmeasured residual is not a passed one.
        let exact_joint_stationarity_ok =
            stationarity_residual.is_some_and(|residual| residual <= residual_tol);
        // A residual inside its own rounding band drives a step that is rounding too: the
        // iterate is at its root to the arithmetic, so a step this cycle took from it is not a
        // step it needed (the Newton-region test's rule, gam#2973).
        let step_is_rounding = matches!(
            (stationarity_residual, stationarity_band),
            (Some(residual), Some(band)) if residual <= band
        );
        log::debug!(
            "[PIRLS/blockwise convergence] cycle {:>3} | max_proposed_step={:.3e} (untruncated={:.3e}, tol={:.3e}) | max_accepted_step={:.3e} | obj_change={:.3e} (tol={:.3e}) | beta_inf={:.3e} | joint_stationarity_ok={}",
            cycle,
            max_proposed_beta_step,
            max_untruncated_beta_step,
            step_tol,
            max_accepted_beta_step,
            objective_change,
            objective_tol,
            beta_inf,
            exact_joint_stationarity_ok,
        );
        // Record the verdict's inputs here, ahead of EVERY exit this cycle can
        // take — the divergence early-exits below, the certified break, and
        // running out of `inner_max_cycles` — so whatever survives the loop
        // describes the cycle the loop actually left on rather than the one
        // before it.
        terminal_convergence_state = Some(gam_problem::InnerConvergenceTerminalState::Blockwise {
            cycle,
            max_accepted_step: max_accepted_beta_step,
            max_proposed_step: max_untruncated_beta_step,
            step_tol,
            objective_change,
            objective_tol,
            joint_stationarity_ok: exact_joint_stationarity_ok,
        });

        // Divergence early-exit. See the rationale block at the top of
        // this loop. We treat "log-likelihood unchanged + Newton step
        // pinned at the trust-region cap" as a near-null direction
        // signature and break out unconverged once it persists for
        // DIVERGENCE_FROZEN_LOGLIK_CYCLES consecutive iterations. Tracking
        // log-likelihood (not objective) is essential: when the null mode
        // dominates, only the penalty drifts cycle-to-cycle, so
        // `objective_change` stays above tol while -loglik is genuinely
        // frozen.
        let loglik_change_for_divergence_check =
            (cached_eval.log_likelihood - prev_log_likelihood_for_divergence_check).abs();
        let loglik_frozen_tol_for_divergence_check =
            inner_tol * (1.0 + cached_eval.log_likelihood.abs());
        let step_clamped_for_divergence_check = trust_boundary_hit_in_cycle;
        let loglik_frozen =
            loglik_change_for_divergence_check <= loglik_frozen_tol_for_divergence_check;
        let frozen_verdict = frozen_loglik_streak.note(loglik_frozen);
        if loglik_frozen {
            if step_clamped_for_divergence_check {
                clamped_step_in_frozen_run = true;
            }
        } else {
            clamped_step_in_frozen_run = false;
        }
        prev_log_likelihood_for_divergence_check = cached_eval.log_likelihood;
        if frozen_verdict == gam_solve::loop_guard::LoopVerdict::Plateaued
            && clamped_step_in_frozen_run
        {
            log::debug!(
                "[PIRLS/blockwise convergence] divergence early-exit at cycle {} | -loglik={:.6e} frozen for {} consecutive cycles | max_proposed_step={:.3e} (trust-boundary hit observed in frozen run) | step_tol={:.3e}; near-null Hessian direction detected — returning unconverged so the outer optimizer backs off this region instead of running to inner_max_cycles.",
                cycle,
                -cached_eval.log_likelihood,
                frozen_loglik_streak.streak(),
                max_proposed_beta_step,
                step_tol,
            );
            converged = false;
            break;
        }

        // NOTE: there is deliberately NO wall-clock-driven "adaptive
        // early-exit" here — the same discipline the joint-Newton sibling loop
        // documents above. A verdict that fires when a cycle's wall-clock falls
        // below a fraction of a running EMA is non-deterministic: under CPU
        // contention (a parallel sweep) the same fit accepts at a different
        // iterate than it does run alone, and it accepts iterates up to 10×
        // outside the real KKT/objective tolerance, biasing the REML/LAML
        // criterion the inner residual feeds. Convergence is certified ONLY by
        // the exact stationarity gate below.
        if (max_accepted_beta_step <= step_tol || step_is_rounding)
            && objective_change <= objective_tol
        {
            // "Nothing moved" is not a certificate. When the line search accepts
            // no step, `max_accepted_beta_step` and `objective_change` are both
            // exactly zero, so the conjunction above holds at ANY iterate (the
            // gam#2612 finding). What certifies the iterate is either the joint
            // residual, when one can be measured, or the untruncated block step:
            // it vanishes exactly where the penalized score does. An UNMEASURED
            // residual (`stationarity_residual == None`, a family with no exact
            // joint curvature) certifies nothing by itself, and the truncated
            // step is not a stand-in either, because a collapsed trust radius
            // drives it to zero at a non-stationary point.
            if exact_joint_stationarity_ok || max_untruncated_beta_step <= step_tol {
                converged = true;
            }
            break;
        }
    }

    assemble_inner_blockwise_result(
        family,
        specs,
        states,
        block_log_lambdas,
        options,
        s_lambdas,
        &penalty_roots,
        joint_bundle,
        cached_active_sets,
        &cached_eval,
        converged,
        cycles_done,
        last_residual_tol,
        terminal_convergence_state,
        has_joint_exacthessian,
        product,
    )
}

/// Final result assembly for the blockwise fall-through path of
/// [`inner_blockwise_fit`]. Computes the penalty value, the (converged-only)
/// projected KKT residual for the IFT, the active-constraint block, and — only
/// for a Laplace-ready product — the block log-dets, then moves `states`,
/// `s_lambdas`, and `cached_active_sets` into the returned
/// [`BlockwiseInnerResult`]. Every unconstrained converged result with exact
/// joint curvature is re-certified at the coefficient vector being returned,
/// independently of which product was requested; this includes modes minted by
/// the blockwise fall-through path.
fn assemble_inner_blockwise_result<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    mut states: Vec<ParameterBlockState>,
    block_log_lambdas: &[Array1<f64>],
    options: &BlockwiseFitOptions,
    s_lambdas: Vec<Array2<f64>>,
    penalty_roots: &BlockPenaltyRoots,
    joint_bundle: Option<&gam_problem::JointPenaltyBundle>,
    cached_active_sets: Vec<Option<Vec<usize>>>,
    cached_eval: &FamilyEvaluation,
    converged: bool,
    cycles_done: usize,
    last_residual_tol: f64,
    terminal_convergence_state: Option<gam_problem::InnerConvergenceTerminalState>,
    exact_joint_curvature_available: bool,
    product: InnerFitProduct,
) -> Result<BlockwiseInnerResult, CustomFamilyError> {
    let local_ranges = block_param_ranges(specs);
    let local_total_p = local_ranges.last().map(|(_, end)| *end).unwrap_or(0);
    let block_constraints = collect_block_linear_constraints(family, &states, specs)?;
    let joint_constraints =
        assemble_joint_linear_constraints(&block_constraints, &local_ranges, local_total_p)?;
    let active_constraints = if joint_constraints.is_some() {
        // Full numerically-tight face, not only the QP-recorded rows — see
        // widen_active_sets_to_tight_face (gam#979).
        let tight_sets = crate::blockwise_solve::widen_active_sets_to_tight_face(
            &block_constraints,
            &states,
            &cached_active_sets,
        )?;
        assemble_active_constraint_block(
            &block_constraints,
            &tight_sets,
            &local_ranges,
            local_total_p,
        )
        .map(std::sync::Arc::new)
    } else {
        None
    };
    let mut certified_workspace = None;
    if converged && exact_joint_curvature_available {
        let certificate = exact_joint_mode_curvature_certificate(
            family,
            &states,
            specs,
            options,
            &local_ranges,
            &s_lambdas,
            joint_bundle,
            local_total_p,
            active_constraints.as_deref(),
            // The blockwise exit certifies once and refuses; it runs no escape, so it forces no
            // row onto the face (gam#2695).
            &[],
            None,
        )?;
        let has_negative_curvature = certificate.has_resolvable_negative_curvature();
        let minimum_whitened_eigenvalue = certificate.minimum_whitened_eigenvalue;
        let numerical_floor = certificate.numerical_floor;
        certified_workspace = certificate.workspace;
        if has_negative_curvature {
            return Err(CustomFamilyError::trial_point(format!(
                "blockwise tentative convergence rejected by fresh exact returned-mode curvature: lambda_min={:.6e} < -floor={:.6e}; an indefinite coefficient point cannot define a Laplace mode",
                minimum_whitened_eigenvalue, numerical_floor,
            )));
        }
        log::debug!(
            "[PIRLS/blockwise mode certificate] returned beta certified from fresh exact curvature: lambda_min={:.6e}, floor={:.6e}",
            minimum_whitened_eigenvalue,
            numerical_floor,
        );
    }

    // Reuse cached evaluation from the last cycle's end (or the initial eval if 0 cycles ran).
    let penalty_value = penalty_roots.value_of_states(&states).value;

    let (block_logdet_h, block_logdet_s) = if converged && product.requires_laplace_artifacts() {
        let (h, s) = blockwise_logdet_terms_with_workspace(
            family,
            specs,
            &mut states,
            block_log_lambdas,
            options,
            certified_workspace.clone(),
            None,
            active_constraints.as_deref(),
        )?;
        (Some(h), Some(s))
    } else {
        (None, None)
    };
    let kkt_residual = if converged {
        match exact_newton_joint_gradient_from_eval(cached_eval, specs, &states)? {
            Some(gradient) => {
                let active_set_rows_total: usize = cached_active_sets
                    .iter()
                    .map(|maybe| maybe.as_ref().map(|v| v.len()).unwrap_or(0))
                    .sum();
                let free_rank_at_cert = local_total_p.saturating_sub(active_set_rows_total);
                exact_newton_joint_projected_kkt_residual_for_ift_from_gradient(
                    &gradient,
                    specs,
                    &states,
                    &s_lambdas,
                    &block_constraints,
                    joint_penalty_stationarity_score(options, specs, &states).as_ref(),
                )?
                .map(|r| r.with_metadata(last_residual_tol, free_rank_at_cert))
            }
            None => None,
        }
    } else {
        // Inner did not converge; no caller should trust an IFT correction
        // at a non-KKT iterate.
        None
    };

    Ok(BlockwiseInnerResult {
        cone_normalizer: None,
        solved_inner_tol: options.inner_tol,
        block_states: states,
        terminal_working_sets: Some(cached_eval.blockworking_sets.clone()),
        terminal_likelihood_score: None,
        active_sets: normalize_active_sets(cached_active_sets),
        log_likelihood: cached_eval.log_likelihood,
        penalty_value,
        cycles: cycles_done,
        converged,
        terminal_convergence_state,
        // The blockwise route builds no KKT refusal report.
        terminal_carrying_block: None,
        block_logdet_h,
        block_logdet_s,
        s_lambdas,
        joint_workspace: certified_workspace,
        kkt_residual,
        active_constraints,
        objective_state: crate::assembly::InnerObjectiveState::new(
            family,
            block_log_lambdas,
            joint_bundle,
        ),
    })
}

/// Borrowed derivative provider for joint models that wraps closures with
/// non-`'static` lifetimes.
///
/// The closures borrow data from the calling stack frame (family, synced states,
/// specs), so we use borrowed closures with a non-`'static` lifetime.
/// Instead we borrow the closures and implement `HessianDerivativeProvider` directly.
///
/// # Sign convention
///
/// The unified evaluator passes `v_k = H⁻¹(A_k β̂)` to `hessian_derivative_correction`.
/// By the implicit function theorem, `dβ̂/dρ_k = −v_k`. The stored `compute_dh`
/// expects the actual perturbation direction `δβ`, so we negate `v_k` before calling it.
pub(crate) struct BorrowedJointDerivProvider<'a> {
    pub(crate) compute_dh: &'a DriftDerivFn<'a>,
    pub(crate) compute_dh_many: Option<&'a DriftDerivManyFn<'a>>,
    pub(crate) compute_d2h: &'a DriftSecondDerivFn<'a>,
    /// Optional batched second-derivative callback. The unified evaluator's
    /// outer-Hessian ρ-ρ pair loop precomputes all K(K+1)/2 (v_k, v_l, u_kl)
    /// triples and calls this once per outer Hessian assembly when set, so
    /// families that fuse the per-row D²H walk across pairs (e.g. survival
    /// marginal-slope which scans n rows once per outer eval) replace
    /// K(K+1)/2 separate row-walks with one. The default `None` falls back
    /// to the per-pair `compute_d2h` dispatch and preserves the historical
    /// dispatch cost.
    pub(crate) compute_d2h_many: Option<&'a DriftSecondDerivManyFn<'a>>,
    pub(crate) family_outer_hessian_operator: Option<Arc<dyn gam_problem::HessianOperator>>,
}
