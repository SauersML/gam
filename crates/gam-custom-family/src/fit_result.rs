//! Building the published fit from a converged coefficient mode.

use super::*;

/// Lift reduced-space `ParameterBlockState`s back to the raw block
/// dimensions described by `canonical.gauge`. Each block's
/// `beta` becomes `T_i · θ_i` (selection-T zeros dropped raw entries);
/// `eta = design · beta` is invariant under the transform, so the
/// reduced-space `eta` field carries through unchanged.
pub(crate) fn lift_block_states_to_raw(
    canonical: &crate::identifiability::canonical::CanonicalSpecs,
    reduced: Vec<ParameterBlockState>,
) -> Vec<ParameterBlockState> {
    let theta_blocks: Vec<Array1<f64>> = reduced.iter().map(|s| s.beta.clone()).collect();
    let raw_betas = canonical.gauge.lift_block_betas(&theta_blocks);
    reduced
        .into_iter()
        .zip(raw_betas.into_iter())
        .map(|(state, beta_raw)| ParameterBlockState {
            beta: beta_raw,
            eta: state.eta,
        })
        .collect()
}

/// Refuse a fit whose reduction no longer describes the model at its mode. Only a
/// family that exposes scalars has Jacobians that move with the coefficients.
fn audit_converged_identifiability<F: CustomFamily + ?Sized>(
    family: &F,
    raw_specs: &[ParameterBlockSpec],
    canonical: &crate::identifiability::canonical::CanonicalSpecs,
    reduced_states: &[ParameterBlockState],
) -> Result<(), CustomFamilyError> {
    let raw_states = lift_block_states_to_raw(canonical, reduced_states.to_vec());
    let Some(family_scalars) = family
        .current_identifiability_family_scalars(&raw_states)
        .map_err(|reason| CustomFamilyError::Optimization {
            context: "converged identifiability scalars",
            reason,
        })?
    else {
        return Ok(());
    };
    let beta = flatten_state_betas(&raw_states, raw_specs);
    crate::identifiability::canonical::check_converged_identifiability(
        raw_specs,
        canonical,
        &raw_joint_penalties(family)?,
        &gam_problem::FamilyLinearizationState {
            beta: &beta.to_vec(),
            family_scalars: Some(family_scalars),
            probit_frailty_scale: family.identifiability_probit_frailty_scale(),
        },
    )
}

/// A certified outer optimum with the meaning of its coordinates.
pub(crate) struct CertifiedOuter<'a> {
    pub(crate) result: &'a gam_solve::rho_optimizer::CertifiedOuterResult,
    pub(crate) rho: &'a Array1<f64>,
    /// See [`crate::covariance::strengths_with_penalties`].
    pub(crate) strength_of: &'a [Option<usize>],
    pub(crate) psi_dimension: usize,
    /// See [`OuterOptimum::psi_scores`]. `None` where the evaluation recorded none.
    pub(crate) psi_scores: Option<&'a Array2<f64>>,
    /// Why the search declared no analytic Hessian, where it declared none.
    pub(crate) hessian_absence: Option<gam_solve::model_types::OuterHessianAbsence>,
}

/// What a route knows of its fit beside the converged inner solve.
pub(crate) struct FitAtMode<'a> {
    pub(crate) route: &'static str,
    pub(crate) raw_specs: &'a [ParameterBlockSpec],
    pub(crate) canonical: &'a crate::identifiability::canonical::CanonicalSpecs,
    pub(crate) specs: &'a [ParameterBlockSpec],
    pub(crate) options: &'a BlockwiseFitOptions,
    /// One log strength per per-block penalty.
    pub(crate) log_lambdas: Array1<f64>,
    pub(crate) penalized_objective: f64,
    /// `None` where the smoothing parameters were given, not selected.
    pub(crate) outer: Option<CertifiedOuter<'a>>,
    pub(crate) coefficient_mode_selection: gam_solve::model_types::CoefficientModeSelection,
}

/// The covariance correction for the uncertainty of the selected hyperparameters, from the
/// outer Hessian the certificate judged (#2346, #2677), or why there is none.
fn certified_smoothing_correction(
    outer: CertifiedOuter<'_>,
    specs: &[ParameterBlockSpec],
    inner: &BlockwiseInnerResult,
    v_cond: &Array2<f64>,
    likelihood: LikelihoodQuadratic,
    geometry: &FitGeometry,
) -> Result<
    Result<SmoothingCorrected, gam_solve::model_types::SmoothingCorrectionAbsence>,
    CustomFamilyError,
> {
    let CertifiedOuter {
        result,
        rho,
        strength_of,
        psi_dimension,
        psi_scores,
        hessian_absence,
    } = outer;
    if psi_dimension > 0 && psi_scores.is_none() {
        return Ok(Err(
            gam_solve::model_types::SmoothingCorrectionAbsence::FamilyHyperScoresUnrecorded {
                psi_dimension,
            },
        ));
    }
    let Some(outer_hessian) = result.final_hessian() else {
        // The search refuses a declared analytic Hessian that publishes none, so the reason
        // it declared none is the absence's.
        let reason = hessian_absence.ok_or_else(|| CustomFamilyError::Optimization {
            context: "custom-family smoothing correction",
            reason: "the outer search declared an analytic Hessian but the certified outer \
                     published none"
                .to_string(),
        })?;
        return Ok(Err(
            gam_solve::model_types::SmoothingCorrectionAbsence::OuterHessianUndeclared { reason },
        ));
    };
    let certificate = result.criterion_certificate();
    if let gam_solve::model_types::CurvatureEvidence::Incomplete { missing } = certificate.curvature
    {
        return Ok(Err(
            gam_solve::model_types::SmoothingCorrectionAbsence::InteriorRhoHessianRefused {
                refusal: format!("the outer Hessian lacks {missing}"),
            },
        ));
    }
    // A coordinate on a rail has no finite variance (#2337).
    let mut excluded = certificate.lambdas_railed.clone();
    excluded.extend(certificate.stationarity.rails().iter().map(|rail| rail.index));
    let no_gradient = Array1::<f64>::zeros(0);
    let (strengths, penalties) =
        crate::covariance::strengths_with_penalties(specs, &inner.penalties, strength_of, rho)?;
    smoothing_corrected(
        geometry,
        v_cond,
        likelihood,
        &OuterOptimum {
            strengths,
            penalties,
            searched: rho.len(),
            psi_scores: psi_scores.filter(|_| psi_dimension > 0),
            hessian: outer_hessian,
            gradient: result.final_gradient().unwrap_or(&no_gradient),
            excluded: &excluded,
        },
    )
}

/// Build the fit at a converged coefficient mode. Every route ends here. The mode, its
/// curvature and its score come from the inner solve and are not evaluated again.
pub(crate) fn assemble_fit_at_mode<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    mut inner: BlockwiseInnerResult,
    fit: FitAtMode<'_>,
) -> Result<gam_solve::model_types::UnifiedFitResult, CustomFamilyError> {
    let FitAtMode {
        route,
        raw_specs,
        canonical,
        specs,
        options,
        log_lambdas,
        penalized_objective,
        outer,
        coefficient_mode_selection,
    } = fit;
    let lambdas =
        exact_lambdas_from_log_strengths(&log_lambdas, "custom-family fitted log strength")?;
    let refused = |stage: &str, reason: String| CustomFamilyError::Optimization {
        context: route,
        reason: format!("{stage}: {reason}; rho_checkpoint={log_lambdas:?}; no fit was assembled"),
    };
    // The penalized objective may fall below the mode on the way to infinity (gam#3003). Only the
    // published mode is asked: under heavy smoothing a search passes modes above such a limit on
    // its way to an optimum well below it. An average weighs the way to infinity by its volume, and
    // its mean is no mode.
    let not_identified = if inner.is_average {
        None
    } else {
        family.coefficient_mode_refusal(
            specs,
            &inner.block_states,
            inner.log_likelihood,
            inner.penalties.block_values(&inner.block_states).as_deref(),
            inner.penalties.s_lambdas(),
        )?
    };
    if let Some(CoefficientModeRefusal::NotIdentified { reason }) = not_identified {
        return Err(CustomFamilyError::ModeNotIdentified { reason });
    }
    let joint_penalties =
        options.joint_penalties.as_deref().filter(|joint| !joint.specs().is_empty());
    audit_converged_identifiability(family, raw_specs, canonical, &inner.block_states)?;
    let likelihood_curvature = inner.certified_curvature()?.likelihood.clone();
    let JointPosteriorAssembly {
        covariance_conditional,
        mut geometry,
        reported_beta,
        improper_penalty_null_posterior,
        likelihood,
        curvature_beside_penalties,
    } = compute_joint_posterior(family, specs, &inner, options)
    .map_err(|error| refused("terminal posterior", error.to_string()))?;
    // A family's own curvature may have a term with the sign of the residuals, which can take away
    // from what the penalties give. A penalty then spends more than its rank, also where no bound
    // is active. The curvature that the criterion reads instead has no such term (gam#2748), and
    // the corrected degrees of freedom read that one too.
    let counted = likelihood.criterion_gram.as_ref().map(|gram| {
        let mut precision = gram.clone();
        crate::covariance::add_joint_penalty_to_matrix(
            &mut precision,
            &block_param_ranges(specs),
            inner.penalties.s_lambdas(),
            joint_penalties,
        );
        precision
    });
    // The trace is invariant under the gauge, so it is taken in the reduced frame, where
    // the Hessian has full rank.
    let edf = custom_family_blockwise_edf(
        counted.as_ref().unwrap_or(geometry.penalized_hessian.as_array()),
        &canonical.reduced_specs,
        &lambdas.view(),
        joint_penalties,
        crate::assembly::free_directions(&inner)?.as_ref(),
    )
    .map_err(|error| refused("effective degrees of freedom", error.to_string()))?;
    let (outer_iterations, outer_gradient_norm, criterion_certificate) = match outer.as_ref() {
        Some(CertifiedOuter { result, .. }) => (
            result.iterations(),
            result.final_grad_norm(),
            Some(result.criterion_certificate().clone()),
        ),
        None => (0, None, None),
    };
    let (smoothing_corrected, smoothing_correction_absence) =
        match (covariance_conditional.as_ref(), outer) {
            (Some(v_cond), Some(outer))
                if outer.rho.len() + outer.psi_dimension > 0 =>
            {
                let lift = |form: &Array2<f64>| canonical.gauge.lift_covariance(form);
                match certified_smoothing_correction(
                    outer, specs, &inner, v_cond, likelihood, &geometry,
                )? {
                    Ok(corrected) => (
                        Some(SmoothingCorrected {
                            correction: lift(&corrected.correction),
                            first_order: corrected.first_order.as_ref().map(lift),
                            covariance: lift(&corrected.covariance),
                            ..corrected
                        }),
                        None,
                    ),
                    Err(absence) => (None, Some(absence)),
                }
            }
            _ => (None, None),
        };
    install_reported_posterior_mean(
        family,
        specs,
        &mut inner,
        &mut geometry,
        reported_beta.as_ref(),
    )
    .map_err(|error| refused("reported posterior mean", error.to_string()))?;
    let deviance = family
        .classical_deviance(&inner.block_states)
        .map_err(|reason| refused("classical deviance", reason))?;
    // A covariance pushes forward as `T Σ Tᵀ`. The precision is a form on the active tangent
    // space and has no full raw-frame inverse, so it stays in its own frame beside the gauge
    // `β_raw = T θ + a`.
    geometry.coefficient_gauge = geometry
        .coefficient_gauge
        .left_compose(&canonical.gauge)
        .map_err(|reason| CustomFamilyError::InvalidInput {
            context: route,
            reason,
        })?;
    let mut fit = blockwise_fit_from_parts(
        BlockwiseFitResultParts {
            block_states: lift_block_states_to_raw(canonical, inner.block_states),
            log_likelihood: inner.log_likelihood,
            deviance,
            log_lambdas,
            covariance_conditional: covariance_conditional
                .map(|covariance| canonical.gauge.lift_covariance(&covariance)),
            stable_penalty_term: 2.0 * inner.penalty_value,
            penalized_objective,
            outer_iterations,
            outer_gradient_norm,
            criterion_certificate,
            inner_cycles: inner.cycles,
            geometry,
            likelihood_curvature,
            edf,
            joint_log_lambdas: joint_penalties
                .map(|joint| Array1::from(joint.log_lambdas().to_vec())),
            smoothing_corrected,
            smoothing_correction_absence,
        },
        raw_specs,
    )?;
    fit.artifacts.coefficient_mode_selection = coefficient_mode_selection;
    fit.artifacts.improper_penalty_null_posterior = improper_penalty_null_posterior;
    fit.artifacts.curvature_beside_penalties = curvature_beside_penalties;
    if family.joint_jeffreys_term_required() {
        let width: usize = specs.iter().map(|spec| spec.design.ncols()).sum();
        let span = build_joint_jeffreys_subspace(family, specs)?;
        fit.artifacts.jeffreys_span = Some(span.unwrap_or_else(|| Array2::zeros((width, 0))));
    }
    Ok(fit)
}

/// The trace EDF of a blockwise fit ([`custom_family_blockwise_edf`]).
#[derive(Debug)]
pub struct BlockwiseEdf {
    pub total: f64,
    pub by_penalty: Vec<f64>,
    pub by_block: Vec<f64>,
    /// `λ_k·tr(H⁻¹S_k)` over all coefficients, also those that a bound holds. The per-term
    /// decomposition reads it (#1219).
    pub penalty_trace: Vec<f64>,
    /// Whether the rank of its penalty bounds each of `penalty_trace`.
    pub rank_bound: Vec<gam_solve::estimate::EdfRankBound>,
}

/// What [`blockwise_fit_from_parts`] assembles.
pub struct BlockwiseFitResultParts {
    pub block_states: Vec<ParameterBlockState>,
    pub log_likelihood: f64,
    /// The classical family deviance at the mode when the family declares one
    /// (`CustomFamily::classical_deviance`); `None` publishes
    /// `−2·log_likelihood`, the convention for a family whose saturated
    /// log-likelihood is zero or undefined (#2786).
    pub deviance: Option<f64>,
    pub log_lambdas: Array1<f64>,
    pub covariance_conditional: Option<Array2<f64>>,
    pub stable_penalty_term: f64,
    pub penalized_objective: f64,
    pub outer_iterations: usize,
    /// `None` = no gradient measured at termination (cache-hit, gradient-free,
    /// or trivial early-exit); `Some(g)` = measured norm. `outer_converged`
    /// is the authoritative convergence signal.
    pub outer_gradient_norm: Option<f64>,
    /// First-order optimality certificate from the outer smoothing solve
    /// (#934). `None` is valid only when no outer iteration ran (for example,
    /// a fixed-λ fit); an outer run that cannot produce a certificate is
    /// non-converged and is rejected before result assembly.
    pub criterion_certificate: Option<gam_solve::rho_optimizer::OuterCriterionCertificate>,
    pub inner_cycles: usize,
    pub geometry: FitGeometry,
    /// `−∇²ℓ` at the mode, or the expected information where the family's curvature is that, in
    /// the frame of the penalized Hessian. The smooth score test reads the score's covariance
    /// from it (gam#3346, gam#3568). It need not be positive semidefinite.
    pub likelihood_curvature: Array2<f64>,
    /// Taken in the frame where the penalized Hessian has full rank. The trace is
    /// invariant under the gauge, so it is also the raw fit's.
    pub edf: BlockwiseEdf,
    /// Selected per-component log-smoothing parameters of the full-width JOINT
    /// penalty at ρ* (gam#1587/#561). Surfaced on `FitArtifacts.joint_log_lambdas`
    /// so a joint-penalized family (the multinomial centered metric) can recover
    /// its converged smoothing — the per-block `lambdas` are empty for it. `None`
    /// for every per-block-only family.
    pub joint_log_lambdas: Option<Array1<f64>>,
    /// In the raw coefficient frame. `None` leaves its reason in `smoothing_correction_absence`.
    pub smoothing_corrected: Option<SmoothingCorrected>,
    /// Why no correction was minted on a fit that selected ρ (#2677).
    pub smoothing_correction_absence: Option<gam_solve::model_types::SmoothingCorrectionAbsence>,
}

/// The joint-layout columns a block penalty acts on. `PenaltyMatrix::to_dense`
/// returns the *local* block matrix for the `Dense` variant but the
/// already-embedded full-width matrix for `Blockwise`/`Kronecker`, so the
/// materialized dimension decides: a full-width penalty acts on every column, a
/// local one on its block's columns.
pub(crate) fn joint_penalty_columns(
    s_local: &Array2<f64>,
    p: usize,
    block_col_start: usize,
    block_cols: usize,
) -> Result<std::ops::Range<usize>, String> {
    if s_local.dim() == (p, p) {
        Ok(0..p)
    } else if s_local.dim() == (block_cols, block_cols) {
        Ok(block_col_start..block_col_start + block_cols)
    } else {
        Err(format!(
            "materialized to {}x{}, expected {p}x{p} or {block_cols}x{block_cols}",
            s_local.nrows(),
            s_local.ncols()
        ))
    }
}

/// A penalty with its strength, on the columns it acts on.
struct ChargedPenalty {
    columns: std::ops::Range<usize>,
    strength: f64,
    /// `R` with `S = RᵀR`. Its number of rows is the rank the criterion counts for the penalty; the
    /// block's width and `nullspace_dims` are not.
    root: Array2<f64>,
    /// `λS`.
    scaled: Array2<f64>,
}

/// What penalties spend under one curvature: the accounts per penalty, and the diagonal of what the
/// joint ones spend together, one entry for each coefficient.
struct PenaltySpending {
    accounts: gam_solve::estimate::EdfBundle,
    joint: Array1<f64>,
}

impl PenaltySpending {
    /// Penalty `k` spends `λ_k·tr(H⁻¹S_k)`. With `free`, orthonormal columns `Z` for the directions
    /// that bounds leave free, `Z(ZᵀHZ)⁻¹Zᵀ` takes the place of `H⁻¹`. `penalty_sum` is `Σ_k S_k`
    /// without the strengths: its nullity is a property of the penalties alone. The first `own`
    /// penalties belong to blocks, and one after them is the joint one.
    fn of(
        penalized_hessian: &Array2<f64>,
        free: Option<&Array2<f64>>,
        penalties: &[ChargedPenalty],
        own: usize,
        penalty_sum: &Array2<f64>,
    ) -> Result<Self, CustomFamilyError> {
        use gam_linalg::faer_ndarray::{FaerArrayView, factorize_signed_symmetric};
        use gam_solve::estimate::penalty_root_on_face;
        use gam_solve::estimate::reml::reml_outer_engine::penalty_matrix_root;

        let failed = |stage: &str, error: String| CustomFamilyError::NumericalFailure {
            reason: format!("custom-family edf: {stage}: {error}"),
        };
        let p = penalized_hessian.nrows();
        let on_face = free.map(|free| free.t().dot(penalized_hessian).dot(free));
        let hessian = on_face.as_ref().unwrap_or(penalized_hessian);
        let directions = hessian.nrows();

        // The Hessian of a mode held by bounds may be indefinite across them (#2635), so the factor
        // is not a Cholesky one. Every trace takes its band from the residual of its own solve.
        let symmetric_part = (hessian + &hessian.t()) * 0.5;
        let factor = (directions > 0)
            .then(|| factorize_signed_symmetric(&symmetric_part))
            .transpose()
            .map_err(|error| failed("the penalized Hessian does not factor", error.to_string()))?;
        let solve_columns = |rhs: &Array2<f64>| -> Result<Array2<f64>, String> {
            let Some(factor) = &factor else {
                return Ok(Array2::zeros(rhs.dim()));
            };
            let solved = factor.solve(FaerArrayView::new(rhs).as_ref());
            let solved = Array2::from_shape_fn(rhs.dim(), |(row, column)| solved[(row, column)]);
            if solved.iter().all(|value| value.is_finite()) {
                Ok(solved)
            } else {
                Err("the penalized Hessian is singular".to_string())
            }
        };
        let solve = |values: &mut [f64]| -> Result<(), String> {
            let rhs = Array2::from_shape_fn((values.len(), 1), |(row, _)| values[row]);
            for (slot, value) in values.iter_mut().zip(&solve_columns(&rhs)?) {
                *slot = *value;
            }
            Ok(())
        };
        let inverse_one_norm =
            gam_linalg::condition::estimate_inverse_one_norm(directions, solve, solve)
                .map_err(|error| failed("inverse norm", error))?;

        let (mut traces, mut bands) = (Vec::new(), Vec::new());
        let (mut ranks, mut rank_bounds) = (Vec::new(), Vec::new());
        let mut joint = Array1::<f64>::zeros(p);
        for (k, penalty) in penalties.iter().enumerate() {
            let refused = |error: String| failed(&format!("penalty {k}"), error);
            let ChargedPenalty { columns, strength, root, scaled } = penalty;
            // The root's rows as columns, and `λS` with the first coordinate it acts on.
            let (root_columns, start, scaled) = match free {
                Some(free) => {
                    let root =
                        penalty_root_on_face(root.view(), free.slice(s![columns.clone(), ..]))
                            .map_err(|error| refused(error.to_string()))?;
                    let scaled = root.t().dot(&root) * *strength;
                    (root.reversed_axes(), 0, std::borrow::Cow::Owned(scaled))
                }
                None => {
                    let mut embedded = Array2::<f64>::zeros((p, root.nrows()));
                    embedded.slice_mut(s![columns.clone(), ..]).assign(&root.t());
                    (embedded, columns.start, std::borrow::Cow::Borrowed(scaled))
                }
            };
            rank_bounds.push(
                gam_solve::estimate::numerical_rank_bound(
                    hessian.view(),
                    scaled.view(),
                    start,
                    gam_runtime::resource::MemoryGovernor::global(),
                )
                .map_err(|error| refused(error.to_string()))?,
            );
            let solution = solve_columns(&root_columns).map_err(refused)?;
            let (trace, band) = gam_linalg::roundoff::solved_penalty_trace(
                *strength,
                root_columns.view(),
                solution.view(),
                hessian.view(),
                inverse_one_norm,
            )
            .map_err(refused)?;
            traces.push(trace);
            bands.push(band);
            ranks.push(root_columns.ncols().min(directions));
            if k == own {
                let (root_columns, solution) = match free {
                    Some(free) => (free.dot(&root_columns), free.dot(&solution)),
                    None => (root_columns, solution),
                };
                joint = (root_columns * solution).sum_axis(ndarray::Axis(1)) * *strength;
            }
        }
        let root = penalty_matrix_root(penalty_sum).map_err(|error| failed("penalty sum", error))?;
        let rank = match free {
            Some(free) => penalty_root_on_face(root.view(), free.view())
                .map_err(|error| failed("penalty sum", error.to_string()))?
                .nrows(),
            None => root.nrows(),
        };
        let accounts = gam_solve::estimate::penalized_edf_bundle_within_bands(
            &traces,
            &bands,
            &rank_bounds,
            &ranks,
            directions,
            directions.saturating_sub(rank) as f64,
        )
        .map_err(|error| failed("accounting", error.to_string()))?;
        Ok(Self { accounts, joint })
    }
}

/// The trace EDF of a fit, by the standard lane's accounting. Penalty `k` spends
/// `λ_k·tr(H⁻¹S_k)`. The total is `p` less every penalty's spending, a block's is its width less
/// that of its own penalties, and a penalty's is `rank(S_k)` less its own.
///
/// `by_penalty` has one entry per penalty in block order. The entries do not add up where
/// penalties overlap.
///
/// The joint penalties belong to no block and have no entry per penalty. They spend together, as
/// the one penalty `Σ_j λ_j S_j`, and a block gives up the part of that trace on its own diagonal.
///
/// `free` holds, as orthonormal columns, the directions that the bounds active at the mode leave
/// free. While these bounds stay active the fit answers the data only along `free`, so the total,
/// the blocks and the penalties count on that face, and a block is as wide as the part of `free`
/// in it. Across the bounds the multipliers hold the mode. The curvature may be small or negative
/// there, and its trace is then no number of degrees of freedom. `penalty_trace` stays the trace
/// over all coefficients, since its readers take it from a term's full width.
///
/// A trace is bound to `[0, rank(S_k)]` only where `H ⪰ λ_k S_k`. The observed information of an
/// arbitrary likelihood need not satisfy that, and then the trace is published as it is (#2901):
/// the double well of #2366 spends 2.945 against a rank of 1.
pub fn custom_family_blockwise_edf(
    penalized_hessian: &Array2<f64>,
    specs: &[ParameterBlockSpec],
    lambdas: &ndarray::ArrayView1<'_, f64>,
    joint: Option<&gam_problem::JointPenaltyBundle>,
    free: Option<&Array2<f64>>,
) -> Result<BlockwiseEdf, CustomFamilyError> {
    use gam_solve::estimate::reml::reml_outer_engine::penalty_matrix_root;

    let p = penalized_hessian.nrows();
    let width = specs.iter().map(|spec| spec.design.ncols()).sum::<usize>();
    let own_penalties = specs.iter().map(|spec| spec.penalties.len()).sum::<usize>();
    let joint = joint.filter(|joint| !joint.is_empty());
    let joint_width = joint.map_or(p, |joint| joint.specs()[0].dim());
    let free_width = free.map_or(p, |free| free.nrows());
    if penalized_hessian.ncols() != p
        || width != p
        || joint_width != p
        || free_width != p
        || lambdas.len() != own_penalties
    {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: format!(
                "custom-family edf: a {:?} penalized Hessian and {} strengths for blocks of \
                 {width} coefficients and {own_penalties} penalties, with joint penalties of width \
                 {joint_width} and free directions of length {free_width}",
                penalized_hessian.dim(),
                lambdas.len()
            ),
        });
    }
    let failed = |stage: &str, error: String| CustomFamilyError::NumericalFailure {
        reason: format!("custom-family edf: {stage}: {error}"),
    };

    let mut penalties = Vec::with_capacity(own_penalties + 1);
    let mut penalty_sum = Array2::<f64>::zeros((p, p));
    let ranges = block_param_ranges(specs);
    let owned = specs.iter().zip(&ranges).flat_map(|(spec, range)| {
        spec.penalties.iter().map(move |penalty| (penalty, range))
    });
    for (k, (penalty, &(start, end))) in owned.enumerate() {
        let refused = |error: String| failed(&format!("penalty {k}"), error);
        let matrix = penalty.to_dense();
        let columns = joint_penalty_columns(&matrix, p, start, end - start).map_err(refused)?;
        penalty_sum.slice_mut(s![columns.clone(), columns.clone()]).scaled_add(1.0, &matrix);
        penalties.push(ChargedPenalty {
            columns,
            strength: lambdas[k],
            root: penalty_matrix_root(&matrix).map_err(refused)?,
            scaled: matrix * lambdas[k],
        });
    }
    if let Some(joint) = joint {
        let mut scaled = Array2::<f64>::zeros((p, p));
        joint.add_to_matrix(&mut scaled);
        for spec in joint.specs() {
            penalty_sum += &spec.matrix;
        }
        // The stacked roots keep the rank of a weak penalty beside a strong one.
        let roots: Vec<_> = joint
            .roots()
            .iter()
            .zip(joint.lambdas())
            .map(|(root, strength)| root * strength.sqrt())
            .collect();
        let views: Vec<_> = roots.iter().map(|root| root.view()).collect();
        let root = ndarray::concatenate(ndarray::Axis(0), &views)
            .map_err(|error| failed("joint penalties", error.to_string()))?;
        penalties.push(ChargedPenalty { columns: 0..p, strength: 1.0, root, scaled });
    }
    let spending = |free| {
        PenaltySpending::of(penalized_hessian, free, &penalties, own_penalties, &penalty_sum)
    };
    let everywhere = spending(None)?;
    let on_face = free.map(|free| spending(Some(free))).transpose()?;
    let counted = on_face.as_ref().unwrap_or(&everywhere);
    let mut first = 0;
    let by_block = specs
        .iter()
        .zip(&ranges)
        .map(|(spec, &(start, end))| {
            let own = first..first + spec.penalties.len();
            first = own.end;
            let block_width = match free {
                Some(free) => free.slice(s![start..end, ..]).iter().map(|v| v * v).sum::<f64>(),
                None => (end - start) as f64,
            };
            let edf = block_width
                - counted.accounts.penalty_block_trace[own.clone()].iter().sum::<f64>()
                - counted.joint.slice(s![start..end]).sum();
            let bounds = &counted.accounts.rank_bound[own];
            // A block's part of a joint trace has no bound of its own.
            if joint.is_none() && bounds.iter().all(gam_solve::estimate::EdfRankBound::is_certified)
            {
                edf.clamp(0.0, block_width)
            } else {
                edf
            }
        })
        .collect();
    Ok(BlockwiseEdf {
        total: counted.accounts.edf_total,
        by_penalty: counted.accounts.edf_by_block[..own_penalties].to_vec(),
        by_block,
        penalty_trace: everywhere.accounts.penalty_block_trace[..own_penalties].to_vec(),
        rank_bound: everywhere.accounts.rank_bound[..own_penalties].to_vec(),
    })
}

#[cfg(test)]
mod assembly_convergence_tests {
    use super::*;
    use ndarray::array;

    /// What the assembly says of a fit with one penalized coefficient after one outer iteration.
    fn refusal(
        criterion_certificate: Option<gam_solve::rho_optimizer::OuterCriterionCertificate>,
    ) -> String {
        let spec = ParameterBlockSpec {
            penalties: vec![PenaltyMatrix::Dense(array![[1.0]])],
            initial_log_lambdas: array![0.0],
            ..gam_problem::test_support::spec_from_dense("penalized", Array2::<f64>::ones((2, 1)))
        };
        let edf = custom_family_blockwise_edf(
            &array![[2.0]],
            std::slice::from_ref(&spec),
            &array![1.0].view(),
            None,
            None,
        )
        .expect("the trace of a scalar");
        let parts = BlockwiseFitResultParts {
            block_states: vec![ParameterBlockState { beta: array![0.0], eta: Array1::zeros(2) }],
            log_likelihood: 0.0,
            deviance: None,
            log_lambdas: array![0.0],
            covariance_conditional: None,
            stable_penalty_term: 0.0,
            penalized_objective: 0.0,
            outer_iterations: 1,
            outer_gradient_norm: None,
            criterion_certificate,
            inner_cycles: 0,
            geometry: FitGeometry {
                coefficient_gauge: gam_problem::gauge::Gauge::identity(&[1]),
                penalized_hessian: array![[2.0]].into(),
                constrained_posterior: None,
                working: None,
            },
            likelihood_curvature: array![[1.0]],
            edf,
            joint_log_lambdas: None,
            smoothing_corrected: None,
            smoothing_correction_absence: None,
        };
        blockwise_fit_from_parts(parts, &[spec])
            .expect_err("an outer search that did not certify makes no fit")
            .to_string()
    }

    #[test]
    fn an_uncertified_outer_search_makes_no_fit() {
        let missing = refusal(None);
        assert!(missing.contains("without an analytic stationarity certificate"), "{missing}");
        let failed = refusal(Some(gam_solve::rho_optimizer::OuterCriterionCertificate {
            stationarity:
                gam_solve::rho_optimizer::OuterStationarityCertificate::AnalyticGradient {
                    grad_norm: 1.0,
                    projected_grad_norm: 1.0,
                    bound: 0.1,
                    rung: gam_solve::rho_optimizer::CertifiedRung {
                        label: "solver-band".to_string(),
                        derived_standard: false,
                    },
                },
            curvature: gam_solve::rho_optimizer::CurvatureEvidence::Measured { psd: true },
            lambdas_railed: Vec::new(),
            railed_facts: Vec::new(),
            newton_polish: None,
            curvature_floor: None,
            criterion_error: None,
            value_band: None,
        }));
        assert!(failed.contains("analytic certificate failed"), "{failed}");
    }
}

/// Assemble the published fit. [`gam_solve::model_types::UnifiedFitResult`] checks what every
/// fit must satisfy, its convergence evidence first. Checked here is what only the block
/// specifications can say.
pub fn blockwise_fit_from_parts(
    parts: BlockwiseFitResultParts,
    specs: &[ParameterBlockSpec],
) -> Result<gam_solve::model_types::UnifiedFitResult, CustomFamilyError> {
    use gam_solve::model_types::{
        Dispersion, FitArtifacts, FitInference, FittedBlock, FittedLinkState, UnifiedFitResult,
        UnifiedFitResultParts,
    };
    let BlockwiseFitResultParts {
        block_states,
        log_likelihood,
        deviance,
        log_lambdas,
        covariance_conditional,
        stable_penalty_term,
        penalized_objective,
        outer_iterations,
        outer_gradient_norm,
        criterion_certificate,
        inner_cycles,
        geometry,
        likelihood_curvature,
        edf,
        joint_log_lambdas,
        smoothing_corrected,
        smoothing_correction_absence,
    } = parts;
    let mismatch = |reason: String| CustomFamilyError::DimensionMismatch {
        reason: format!("blockwise fit: {reason}"),
    };
    let lambdas = exact_lambdas_from_log_strengths(&log_lambdas, "blockwise fit log strength")?;
    let penalties = specs.iter().map(|spec| spec.penalties.len()).sum::<usize>();
    if block_states.len() != specs.len()
        || edf.by_block.len() != specs.len()
        || lambdas.len() != penalties
    {
        return Err(mismatch(format!(
            "{} block states, {} block degrees of freedom and {} strengths for {} blocks with \
             {penalties} penalties",
            block_states.len(),
            edf.by_block.len(),
            lambdas.len(),
            specs.len()
        )));
    }
    // `design` has one row per training observation. `solver_design()` may stack several.
    let training_sample_size = specs.first().map_or(0, |spec| spec.design.nrows());
    let mut blocks = Vec::with_capacity(specs.len());
    let mut first = 0;
    for (index, (spec, state)) in specs.iter().zip(&block_states).enumerate() {
        let predictor_rows = spec.solver_design().nrows();
        if spec.design.nrows() != training_sample_size || state.eta.len() != predictor_rows {
            return Err(mismatch(format!(
                "block `{}` has {} training rows where the first has {training_sample_size}, and \
                 {} predictor values for {predictor_rows} rows",
                spec.name,
                spec.design.nrows(),
                state.eta.len()
            )));
        }
        let own = first..first + spec.penalties.len();
        first = own.end;
        blocks.push(FittedBlock {
            beta: state.beta.clone(),
            role: custom_family_block_role(&spec.name, index, specs.len()),
            edf: edf.by_block[index],
            lambdas: lambdas.slice(s![own]).to_owned(),
        });
    }
    let criterion_correction_trace =
        smoothing_corrected.as_ref().and_then(|corrected| corrected.criterion_trace);
    let (correction, smoothing_correction_first_order, covariance_corrected) =
        match smoothing_corrected {
            Some(corrected) => (
                Some((corrected.correction, corrected.method)),
                corrected.first_order,
                Some(corrected.covariance),
            ),
            None => (None, None, None),
        };
    let (smoothing_correction, smoothing_correction_method) = correction.unzip();
    UnifiedFitResult::try_from_parts(UnifiedFitResultParts {
        blocks,
        training_sample_size,
        training_response_fingerprint: None,
        log_lambdas,
        lambdas,
        likelihood_family: None,
        likelihood_scale: gam_problem::LikelihoodScaleMetadata::Unspecified,
        log_likelihood_normalization: gam_problem::LogLikelihoodNormalization::UserProvided,
        log_likelihood,
        deviance: deviance.unwrap_or(-2.0 * log_likelihood),
        reml_score: Some(penalized_objective),
        stable_penalty_term,
        penalized_objective: Some(penalized_objective),
        outer_iterations,
        outer_converged: true,
        outer_gradient_norm,
        standard_deviation: 1.0,
        covariance_conditional,
        covariance_corrected,
        inference: Some(FitInference {
            edf_by_block: edf.by_penalty,
            penalty_block_trace: edf.penalty_trace,
            edf_rank_bound: edf.rank_bound,
            edf_total: edf.total,
            smoothing_correction,
            smoothing_correction_method,
            smoothing_correction_first_order,
            smoothing_correction_absence,
            penalized_hessian: geometry.penalized_hessian.clone(),
            // A custom family estimates its scale within its own likelihood.
            dispersion: Dispersion::UNIT,
            factorized_standard_errors: None,
            smoothing_correction_factorized: None,
            beta_covariance_frequentist: None,
            coefficient_influence: None,
            weighted_gram: Some(likelihood_curvature),
            identified_subspace: None,
        }),
        fitted_link: FittedLinkState::Standard(None),
        geometry: Some(geometry),
        block_states,
        pirls_status: gam_solve::pirls::PirlsStatus::Converged,
        max_abs_eta: 0.0,
        constraint_kkt: None,
        artifacts: FitArtifacts {
            pirls: None,
            criterion_certificate,
            joint_log_lambdas,
            criterion_correction_trace,
            ..Default::default()
        },
        inner_cycles,
    })
    .map_err(|error| CustomFamilyError::Optimization {
        context: "blockwise_fit_from_parts",
        reason: error.to_string(),
    })
}

pub(crate) fn checked_penalizedobjective(
    log_likelihood: f64,
    penalty_value: f64,
    reml_term: f64,
    context: &str,
) -> Result<f64, CustomFamilyError> {
    let objective = -log_likelihood + penalty_value + reml_term;
    if objective.is_finite() {
        Ok(objective)
    } else {
        Err(CustomFamilyError::NumericalFailure {
            reason: format!(
                "{context}: non-finite penalized objective \
             (log_likelihood={log_likelihood}, penalty_value={penalty_value}, \
             reml_term={reml_term}, objective={objective})"
            ),
        })
    }
}

#[cfg(test)]
mod edf_trace_admission_2901_tests {
    use super::*;
    use ndarray::array;

    /// #2901: `H ⪰ λS` bounds each penalty's trace by its rank, so a Hessian that
    /// is certified numerically on a custom family, whose Hessian is observed
    /// information. `H = 5I` against `λS = 4I` certifies and publishes `8/5`. `H = I`
    /// against the same penalty has no certified rank bound: its raw trace 8 publishes
    /// unclamped, where the old clamp published the rank 2. A non-positive-definite
    /// `H = −I` is not certified either, so its trace −8 below its band publishes raw,
    /// as the indefinite ambient precision of a cone-constrained mode does (#2635).
    #[test]
    fn the_custom_family_edf_certifies_numerically_and_publishes_an_uncertified_negative_trace_2901(
    ) {
        let specs = vec![ParameterBlockSpec {
            penalties: vec![PenaltyMatrix::Dense(array![[4.0, 0.0], [0.0, 4.0]])],
            initial_log_lambdas: array![0.0],
            ..gam_problem::test_support::spec_from_dense("rank_two_block", Array2::<f64>::zeros((2, 2)))
        }];
        let lambdas = array![1.0];
        let BlockwiseEdf {
            total: edf_total,
            penalty_trace,
            rank_bound,
            ..
        } = custom_family_blockwise_edf(
            &Array2::from_diag(&array![5.0, 5.0]),
            &specs,
            &lambdas.view(),
            None,
            None,
        )
        .expect("a dominated trace publishes");
        approx::assert_relative_eq!(penalty_trace[0], 1.6, epsilon = 1e-12);
        approx::assert_relative_eq!(edf_total, 0.4, epsilon = 1e-12);
        assert!(
            matches!(
                rank_bound[0],
                gam_solve::estimate::EdfRankBound::Certified(
                    gam_solve::estimate::EdfRankCertificate::Numerical { .. }
                )
            ),
            "{rank_bound:?}"
        );

        let BlockwiseEdf {
            total: unbounded_total,
            by_penalty: edf_by_penalty,
            by_block: block_edf,
            penalty_trace: unbounded_trace,
            rank_bound: unbounded_bound,
        } =
            custom_family_blockwise_edf(&Array2::eye(2), &specs, &lambdas.view(), None, None)
                .expect("an indefinite data curvature publishes its raw trace");
        assert!(
            matches!(
                unbounded_bound[0],
                gam_solve::estimate::EdfRankBound::Uncertified { smallest_pivot, band }
                    if smallest_pivot < -band
            ),
            "{unbounded_bound:?}"
        );
        approx::assert_relative_eq!(unbounded_trace[0], 8.0, epsilon = 1e-12);
        approx::assert_relative_eq!(edf_by_penalty[0], -6.0, epsilon = 1e-12);
        approx::assert_relative_eq!(block_edf[0], -6.0, epsilon = 1e-12);
        approx::assert_relative_eq!(unbounded_total, -6.0, epsilon = 1e-12);

        let BlockwiseEdf {
            total: negative_total,
            by_penalty: negative_by_penalty,
            by_block: negative_block,
            penalty_trace: negative_trace,
            rank_bound: negative_bound,
        } =
            custom_family_blockwise_edf(&(-Array2::<f64>::eye(2)), &specs, &lambdas.view(), None, None)
                .expect("an uncertified negative trace publishes raw");
        assert!(
            matches!(
                negative_bound[0],
                gam_solve::estimate::EdfRankBound::Uncertified { smallest_pivot, band }
                    if smallest_pivot < -band
            ),
            "{negative_bound:?}"
        );
        approx::assert_relative_eq!(negative_trace[0], -8.0, epsilon = 1e-12);
        approx::assert_relative_eq!(negative_by_penalty[0], 10.0, epsilon = 1e-12);
        approx::assert_relative_eq!(negative_block[0], 10.0, epsilon = 1e-12);
        approx::assert_relative_eq!(negative_total, 10.0, epsilon = 1e-12);
    }

    /// A family may put its whole smoothing on joint penalties, and its fit then has no strength
    /// per block. With `H = [[3, 1], [1, 3]]` the first block's own penalty spends `3/8`, and the
    /// joint one, `½·[[1, −1], [−1, 1]]`, spends `½` in equal parts. It is given as two halves,
    /// which spend what their sum does.
    #[test]
    fn joint_penalties_spend_degrees_of_freedom() {
        let block = |penalties: Vec<PenaltyMatrix>| ParameterBlockSpec {
            initial_log_lambdas: Array1::zeros(penalties.len()),
            penalties,
            ..gam_problem::test_support::spec_from_dense("block", Array2::<f64>::zeros((2, 1)))
        };
        let specs = [block(vec![PenaltyMatrix::Dense(array![[1.0]])]), block(Vec::new())];
        let half = gam_problem::JointPenaltySpec {
            label: None,
            matrix: array![[1.0, -1.0], [-1.0, 1.0]],
            initial_log_lambda: 0.25_f64.ln(),
            nullspace_dim: 1,
            group: None,
        };
        let strengths = vec![half.initial_log_lambda; 2];
        let joint = gam_problem::JointPenaltyBundle::new(vec![half.clone(), half].into(), strengths, 2)
            .expect("two joint penalties");
        let edf = custom_family_blockwise_edf(
            &array![[3.0, 1.0], [1.0, 3.0]],
            &specs,
            &array![1.0].view(),
            Some(&joint),
            None,
        )
        .expect("a dominated trace publishes");
        approx::assert_relative_eq!(edf.total, 1.125, epsilon = 1e-12);
        approx::assert_relative_eq!(edf.by_block[0], 0.375, epsilon = 1e-12);
        approx::assert_relative_eq!(edf.by_block[1], 0.75, epsilon = 1e-12);
        assert_eq!((edf.by_penalty.len(), edf.penalty_trace.len(), edf.rank_bound.len()), (1, 1, 1));
        approx::assert_relative_eq!(edf.by_penalty[0], 0.625, epsilon = 1e-12);
    }

    /// Bounds hold the mode in the second coordinate, where the curvature is −3. Over both
    /// coordinates the penalty `diag(4, 4)` then spends `4/5 − 4/3`, which is less than nothing. On
    /// the face it spends `4/5` of the one direction that is left. The trace over all coefficients is
    /// published as it was.
    #[test]
    fn a_direction_that_a_bound_holds_has_no_degree_of_freedom() {
        let block = |width: usize, penalties: Vec<PenaltyMatrix>| ParameterBlockSpec {
            initial_log_lambdas: Array1::zeros(penalties.len()),
            penalties,
            ..gam_problem::test_support::spec_from_dense("block", Array2::<f64>::zeros((2, width)))
        };
        let hessian = Array2::from_diag(&array![5.0, -3.0]);
        let specs = [block(2, vec![PenaltyMatrix::Dense(Array2::from_diag(&array![4.0, 4.0]))])];
        let held = array![[1.0], [0.0]];
        let edf = |free: Option<&Array2<f64>>| {
            custom_family_blockwise_edf(&hessian, &specs, &array![1.0].view(), None, free)
                .expect("the traces publish")
        };
        let (open, face) = (edf(None), edf(Some(&held)));
        approx::assert_relative_eq!(open.total, 2.0 - (0.8 - 4.0 / 3.0), epsilon = 1e-12);
        approx::assert_relative_eq!(face.total, 0.2, epsilon = 1e-12);
        approx::assert_relative_eq!(face.by_block[0], 0.2, epsilon = 1e-12);
        approx::assert_relative_eq!(face.by_penalty[0], 0.2, epsilon = 1e-12);
        assert_eq!(face.penalty_trace, open.penalty_trace);

        let pinned = edf(Some(&Array2::zeros((2, 0))));
        assert_eq!((pinned.total, pinned.by_block[0], pinned.by_penalty[0]), (0.0, 0.0, 0.0));

        // One bound ties a coefficient of each block to the other, and leaves `(1, 1)/√2` free with
        // the curvature `(5 + 1 + 1 − 3)/2 = 2`. The first block's penalty is `1/2` along it.
        let specs = [block(1, vec![PenaltyMatrix::Dense(array![[1.0]])]), block(1, Vec::new())];
        let tied = Array2::from_elem((2, 1), std::f64::consts::FRAC_1_SQRT_2);
        let edf = custom_family_blockwise_edf(
            &array![[5.0, 1.0], [1.0, -3.0]],
            &specs,
            &array![1.0].view(),
            None,
            Some(&tied),
        )
        .expect("the traces publish");
        approx::assert_relative_eq!(edf.total, 0.75, epsilon = 1e-12);
        approx::assert_relative_eq!(edf.by_block[0], 0.25, epsilon = 1e-12);
        approx::assert_relative_eq!(edf.by_block[1], 0.5, epsilon = 1e-12);
    }
}
