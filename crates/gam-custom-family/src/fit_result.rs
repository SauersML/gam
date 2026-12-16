//! Building the published fit from a converged coefficient mode.

use super::*;
use gam_problem::{ensure_finite_scalar_estimation, validate_all_finite_estimation};

/// Lift reduced-space `ParameterBlockState`s back to the raw block
/// dimensions described by `canonical.gauge`. Each block's
/// `beta` becomes `T_i · θ_i` (selection-T zeros dropped raw entries);
/// `eta = design · beta` is invariant under the transform, so the
/// reduced-space `eta` field carries through unchanged.
pub(crate) fn lift_block_states_to_raw(
    canonical: &gam_identifiability::canonical::CanonicalSpecs,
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
    canonical: &gam_identifiability::canonical::CanonicalSpecs,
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
    gam_identifiability::canonical::check_converged_identifiability(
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
    pub(crate) coordinates: OuterCoordinates<'a>,
    /// Why the search declared no analytic Hessian, where it declared none.
    pub(crate) hessian_absence: Option<gam_solve::model_types::OuterHessianAbsence>,
}

/// What a route knows of its fit beside the converged inner solve.
pub(crate) struct FitAtMode<'a> {
    pub(crate) route: &'static str,
    pub(crate) raw_specs: &'a [ParameterBlockSpec],
    pub(crate) canonical: &'a gam_identifiability::canonical::CanonicalSpecs,
    pub(crate) specs: &'a [ParameterBlockSpec],
    pub(crate) per_block: &'a [Array1<f64>],
    pub(crate) options: &'a BlockwiseFitOptions,
    /// One log strength per per-block penalty.
    pub(crate) log_lambdas: Array1<f64>,
    pub(crate) penalized_objective: f64,
    /// `None` where the smoothing parameters were given, not selected.
    pub(crate) outer: Option<CertifiedOuter<'a>>,
    /// The log strengths of the full-width joint penalties, which have no per-block
    /// slot (gam#1587, #561).
    pub(crate) joint_log_lambdas: Option<Array1<f64>>,
    pub(crate) coefficient_mode_selection: gam_solve::model_types::CoefficientModeSelection,
}

/// The covariance correction for the uncertainty of the selected hyperparameters, from the
/// outer Hessian the certificate judged (#2346, #2677), or why there is none.
fn certified_smoothing_correction(
    outer: CertifiedOuter<'_>,
    specs: &[ParameterBlockSpec],
    inner: &BlockwiseInnerResult,
    v_cond: &Array2<f64>,
    geometry: &mut FitGeometry,
) -> Result<
    Result<
        (Array2<f64>, gam_solve::model_types::SmoothingCorrectionMethod),
        gam_solve::model_types::SmoothingCorrectionAbsence,
    >,
    CustomFamilyError,
> {
    let CertifiedOuter {
        result,
        coordinates,
        hessian_absence,
    } = outer;
    let Some(outer_hessian) = result.final_hessian() else {
        // The search refuses a declared analytic Hessian that publishes none, so the reason
        // it declared none is the absence's.
        let reason = hessian_absence.ok_or_else(|| CustomFamilyError::Optimization {
            context: "custom-family smoothing correction",
            reason: "the outer search declared an analytic Hessian but the certified outer \
                     published none"
                .to_string(),
        })?;
        log::debug!("[smoothing-correction] branch=unavailable reason={reason}");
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
    let correction = smoothing_correction_at_mode(
        v_cond,
        specs,
        &inner.block_states,
        &coordinates,
        outer_hessian,
        result.final_gradient().unwrap_or(&no_gradient),
        &excluded,
        geometry,
    )?;
    Ok(correction.map(|(correction, active_rank)| {
        (
            correction,
            gam_solve::model_types::SmoothingCorrectionMethod::FirstOrderIdentifiedSubspace {
                active_rank,
                rho_dimension: coordinates.rho.len() + coordinates.psi_dimension,
            },
        )
    }))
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
        per_block,
        options,
        log_lambdas,
        penalized_objective,
        outer,
        joint_log_lambdas,
        coefficient_mode_selection,
    } = fit;
    let lambdas =
        exact_lambdas_from_log_strengths(&log_lambdas, "custom-family fitted log strength")?;
    let refused = |stage: &str, reason: String| CustomFamilyError::Optimization {
        context: route,
        reason: format!("{stage}: {reason}; rho_checkpoint={log_lambdas:?}; no fit was assembled"),
    };
    audit_converged_identifiability(family, raw_specs, canonical, &inner.block_states)?;
    let hessian = materialize_owned_terminal_unpenalized_hessian(
        family,
        specs,
        &inner.block_states,
        inner.joint_workspace.as_ref(),
        inner.terminal_working_sets.as_deref(),
        "custom-family terminal Hessian",
    )
    .map_err(|error| refused("terminal curvature", error.to_string()))?;
    let JointPosteriorAssembly {
        covariance_conditional,
        mut geometry,
        reported_beta,
        improper_penalty_null_posterior,
    } = compute_joint_posterior(
        family,
        specs,
        &inner.block_states,
        per_block,
        options,
        Some(&hessian),
        inner.terminal_working_sets.as_deref(),
        inner.joint_workspace.as_ref(),
        inner.terminal_likelihood_score.as_ref(),
    )
    .map_err(|error| refused("terminal posterior", error.to_string()))?;
    // The trace is invariant under the gauge, so it is taken in the reduced frame, where
    // the Hessian has full rank.
    let edf = custom_family_blockwise_edf(
        geometry.penalized_hessian.as_array(),
        &canonical.reduced_specs,
        &lambdas.view(),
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
                if outer.coordinates.rho.len() + outer.coordinates.psi_dimension > 0 =>
            {
                match certified_smoothing_correction(outer, specs, &inner, v_cond, &mut geometry)? {
                    Ok((correction, method)) => (
                        Some((canonical.gauge.lift_covariance(&correction), method)),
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
            lambdas,
            covariance_conditional: covariance_conditional
                .map(|covariance| canonical.gauge.lift_covariance(&covariance)),
            stable_penalty_term: 2.0 * inner.penalty_value,
            penalized_objective,
            outer_iterations,
            outer_gradient_norm,
            criterion_certificate,
            inner_cycles: inner.cycles,
            geometry,
            edf,
            joint_log_lambdas,
            smoothing_corrected,
            smoothing_correction_absence,
        },
        raw_specs,
    )?;
    fit.artifacts.coefficient_mode_selection = coefficient_mode_selection;
    fit.artifacts.improper_penalty_null_posterior = improper_penalty_null_posterior;
    Ok(fit)
}

/// The trace EDF of a blockwise fit ([`custom_family_blockwise_edf`]).
#[derive(Debug)]
pub struct BlockwiseEdf {
    pub total: f64,
    pub by_penalty: Vec<f64>,
    pub by_block: Vec<f64>,
    /// `λ_k·tr(H⁻¹S_k)`, which the per-term decomposition reads (#1219).
    pub penalty_trace: Vec<f64>,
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
    pub lambdas: Array1<f64>,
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
    /// Taken in the frame where the penalized Hessian has full rank. The trace is
    /// invariant under the gauge, so it is also the raw fit's.
    pub edf: BlockwiseEdf,
    /// Selected per-component log-smoothing parameters of the full-width JOINT
    /// penalty at ρ* (gam#1587/#561). Surfaced on `FitArtifacts.joint_log_lambdas`
    /// so a joint-penalized family (the multinomial centered metric) can recover
    /// its converged smoothing — the per-block `lambdas` are empty for it. `None`
    /// for every per-block-only family.
    pub joint_log_lambdas: Option<Array1<f64>>,
    /// First-order ρ-uncertainty smoothing correction `C` (raw/lifted frame)
    /// with its typed provenance (#2346): `V_c = V_cond + C` is published as
    /// `beta_covariance_corrected`; `None` = typed absence (no outer ρ
    /// curvature retained, or the interior V_ρ is not honestly finite).
    pub smoothing_corrected: Option<(
        Array2<f64>,
        gam_solve::model_types::SmoothingCorrectionMethod,
    )>,
    /// Why no correction was minted on a fit that selected ρ (#2677).
    pub smoothing_correction_absence: Option<gam_solve::model_types::SmoothingCorrectionAbsence>,
}

pub(crate) fn validate_parameter_block_state_finiteness(
    label: &str,
    state: &ParameterBlockState,
) -> Result<(), CustomFamilyError> {
    validate_all_finite_estimation(&format!("{label}.beta"), state.beta.iter().copied())
        .map_err(|e| e.to_string())?;
    validate_all_finite_estimation(&format!("{label}.eta"), state.eta.iter().copied())
        .map_err(|e| e.to_string())?;
    Ok(())
}

pub(crate) fn validate_lambda_pair_consistency(
    log_lambdas: &Array1<f64>,
    lambdas: &Array1<f64>,
    label: &str,
) -> Result<(), CustomFamilyError> {
    if log_lambdas.len() != lambdas.len() {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: format!(
                "{label} length mismatch: log_lambdas={}, lambdas={}",
                log_lambdas.len(),
                lambdas.len()
            ),
        });
    }
    for (idx, (&log_lambda, &lambda)) in log_lambdas.iter().zip(lambdas.iter()).enumerate() {
        let expected = gam_problem::checked_exp_log_strength(log_lambda)
            .map_err(|error| CustomFamilyError::DimensionMismatch { reason: format!("{label} log coordinate {idx}: {error}") })?;
        if lambda.to_bits() != expected.to_bits() {
            return Err(CustomFamilyError::DimensionMismatch { reason: format!(
                "{label}[{idx}] inconsistent with exp(log_lambda): got {lambda}, expected {expected}",
            ) });
        }
    }
    Ok(())
}

/// The joint-layout columns a block penalty acts on. `PenaltyMatrix::to_dense`
/// returns the *local* block matrix for the `Dense` variant but the
/// already-embedded full-width matrix for `Blockwise`/`Kronecker`, so the
/// materialized dimension decides: a full-width penalty acts on every column, a
/// local one on its block's columns.
fn joint_penalty_columns(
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

/// The likelihood curvature `H − S(λ)` of a blockwise custom-family fit in its
/// joint coefficient layout, with `S(λ) = Σ_k λ_k S_k` over every block's
/// penalties. At the penalized mode this is `−∇²ℓ(β̂)` (the observed
/// information), or the expected information when that is the curvature the
/// family's penalized Hessian carries: exactly `H` with the prior's curvature
/// taken back out. Unlike a GLM's `X'WX` it need not be positive semidefinite.
pub(crate) fn custom_family_likelihood_curvature(
    penalized_hessian: &Array2<f64>,
    specs: &[ParameterBlockSpec],
    lambdas: &ndarray::ArrayView1<'_, f64>,
) -> Result<Array2<f64>, CustomFamilyError> {
    let p = penalized_hessian.nrows();
    let total_cols: usize = specs.iter().map(|s| s.design.ncols()).sum();
    let expected_rho: usize = specs.iter().map(|s| s.penalties.len()).sum();
    if penalized_hessian.ncols() != p || total_cols != p || lambdas.len() != expected_rho {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: format!(
                "custom-family likelihood curvature: penalized Hessian {}x{}, total block width {total_cols}, \
                 {} lambdas for {expected_rho} penalties",
                penalized_hessian.nrows(),
                penalized_hessian.ncols(),
                lambdas.len()
            ),
        });
    }
    let mut curvature = penalized_hessian.clone();
    let mut global_k = 0usize;
    let mut block_col_start = 0usize;
    for spec in specs {
        let block_cols = spec.design.ncols();
        for penalty in &spec.penalties {
            let s_local = penalty.to_dense();
            let placed = joint_penalty_columns(&s_local, p, block_col_start, block_cols)
                .map_err(|reason| CustomFamilyError::DimensionMismatch {
                    reason: format!(
                        "custom-family likelihood curvature: penalty {global_k} {reason}"
                    ),
                })?;
            curvature
                .slice_mut(ndarray::s![placed.clone(), placed])
                .scaled_add(-lambdas[global_k], &s_local);
            global_k += 1;
        }
        block_col_start += block_cols;
    }
    Ok(curvature)
}

/// [`custom_family_likelihood_curvature`] in the frame of a gauged Hessian:
/// `H_θ − TᵀS(λ)T`, with `S(λ)` assembled in the raw joint layout and pulled
/// back through the gauge. On the identity gauge this is the raw form.
pub(crate) fn custom_family_likelihood_curvature_in_gauge(
    penalized_hessian: &Array2<f64>,
    specs: &[ParameterBlockSpec],
    lambdas: &ndarray::ArrayView1<'_, f64>,
    gauge: &gam_problem::gauge::Gauge,
) -> Result<Array2<f64>, CustomFamilyError> {
    if gauge.is_identity() {
        return custom_family_likelihood_curvature(penalized_hessian, specs, lambdas);
    }
    let raw_total = gauge.raw_total();
    let reduced_total = gauge.reduced_total();
    if penalized_hessian.dim() != (reduced_total, reduced_total) {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: format!(
                "custom-family likelihood curvature: a {:?} penalized Hessian under a gauge of \
                 {reduced_total} active coordinates",
                penalized_hessian.dim()
            ),
        });
    }
    // `S(λ)` in the raw layout: the raw curvature of a zero Hessian, negated.
    let raw_penalty =
        custom_family_likelihood_curvature(&Array2::zeros((raw_total, raw_total)), specs, lambdas)?
            .mapv(|value| -value);
    Ok(penalized_hessian - &gauge.restrict_penalty(&raw_penalty))
}

/// Effective degrees of freedom for a converged blockwise custom-family fit,
/// computed from the joint penalized Hessian `H = X'W_HX + S(λ)` and the
/// per-penalty matrices `S_k` exactly as the standard GAM path and mgcv do:
///
/// ```text
/// edf_total   = p − Σ_k λ_k · tr(H⁻¹ S_k)
/// edf_penalty = (rank_k − λ_k · tr(H⁻¹ S_k))   clamped to [0, rank_k]
/// ```
///
/// `S_k` here is the *unscaled* penalty (its `λ_k` factor is applied here), and
/// each `S_k.to_dense()` is already embedded in the joint `p × p` coefficient
/// layout (the Blockwise / Kronecker variants place their local block at the
/// correct column range), so the trace solve runs in the full joint space and
/// no per-block offset bookkeeping is required.
///
/// `by_penalty` is aligned 1:1 with the flattened `lambdas`
/// (one entry per penalty across all blocks), matching the
/// `FitInference::edf_by_block` ↔ `lambdas` length invariant. Per-penalty EDFs
/// are not additive when penalty ranges overlap: each starts from its own
/// `rank(S_k)`. The per-parameter-block aggregate is therefore computed
/// independently as `p_block - Σ_k λ_k tr(H⁻¹S_k)`; an unpenalized block
/// contributes its full column count.
pub fn custom_family_blockwise_edf(
    penalized_hessian: &Array2<f64>,
    specs: &[ParameterBlockSpec],
    lambdas: &ndarray::ArrayView1<'_, f64>,
) -> Result<BlockwiseEdf, CustomFamilyError> {
    use gam_solve::estimate::reml::reml_outer_engine::penalty_matrix_root;

    let p = penalized_hessian.nrows();
    let total_cols: usize = specs.iter().map(|s| s.design.ncols()).sum();
    if penalized_hessian.ncols() != p || total_cols != p {
        return Err(CustomFamilyError::trial_point(format!(
            "custom-family edf: penalized Hessian {}x{} inconsistent with total block width {}",
            penalized_hessian.nrows(),
            penalized_hessian.ncols(),
            total_cols
        )));
    }
    let expected_rho: usize = specs.iter().map(|s| s.penalties.len()).sum();
    if lambdas.len() != expected_rho {
        return Err(CustomFamilyError::trial_point(format!(
            "custom-family edf: lambdas length {} does not match total penalty count {}",
            lambdas.len(),
            expected_rho
        )));
    }

    // EDF and covariance are properties of the fitted Hessian, not of a
    // nearby matrix selected because it factors. Refuse invalid curvature
    // rather than silently reporting inference for a ridge-perturbed estimand.
    //
    // A custom family assembles its own OBSERVED information, which is not an
    // accumulation of PSD pieces: at a cone-constrained mode it is legitimately
    // indefinite (#2635), and its trace then publishes raw and uncertified
    // (#2901). Declaring it a penalized Gram (`PsdAccumulation`) asserted
    // non-negative diagonal summands, so the strict factorization refused that
    // mode by its diagonal before the trace was read; and the PSD symmetry band
    // `2γ·√(A_ii·A_jj)` rests on the pieces being PSD, which signed pieces are
    // not. With no per-entry magnitudes for a signed band, the matrix used is the
    // Hessian's symmetric part, formed once here.
    //
    // `SymmetricMatrix::factorize` is the strict SPD gate (#3696) and refuses that
    // indefinite mode too, so the trace solves go through the backward-stable
    // symmetric factor: Cholesky where the Hessian is positive definite,
    // Bunch–Kaufman otherwise. Each trace's band is measured from its own solve's
    // residual, so it prices either factor.
    let symmetric_part = (penalized_hessian + &penalized_hessian.t()) * 0.5;
    let factor = gam_linalg::faer_ndarray::factorize_symmetricwith_fallback(
        gam_linalg::faer_ndarray::FaerArrayView::new(&symmetric_part).as_ref(),
        faer::Side::Lower,
    )
    .map_err(|error| {
        format!("custom-family edf: exact penalized-Hessian factorization failed: {error:?}")
    })?;
    let solve_columns = |rhs: &Array2<f64>| -> Result<Array2<f64>, String> {
        let solved = factor.solve(gam_linalg::faer_ndarray::FaerArrayView::new(rhs).as_ref());
        let solved = Array2::from_shape_fn(rhs.dim(), |(row, column)| solved[(row, column)]);
        if solved.iter().all(|value| value.is_finite()) {
            Ok(solved)
        } else {
            Err("the symmetric factor's solve is not finite: the penalized Hessian is singular"
                .to_string())
        }
    };

    // Per-penalty traces, the rounding band of the solve behind each, each
    // penalty's rank-bound certificate and their block ranks, handed to the shared
    // accounting below (#2470, #2901). A custom family's penalized Hessian is the
    // observed information of an arbitrary likelihood, so `H ⪰ λ_k S_k` is
    // certified per penalty from the inertia of `H − λ_k S_k` shifted by its rounding
    // band. The tilted double well of
    // #2366 traces 2.945 against a rank of 1 at a certified mode and publishes that
    // trace unclamped. This route previously floored `edf_total` at 0, which permits
    // an effective dimension below the joint penalty null space.
    let solve = |values: &mut [f64]| -> Result<(), String> {
        let rhs = Array2::from_shape_vec((values.len(), 1), values.to_vec())
            .map_err(|error| error.to_string())?;
        let solved = solve_columns(&rhs)?;
        for (slot, value) in values.iter_mut().zip(solved.iter()) {
            *slot = *value;
        }
        Ok(())
    };
    let inverse_one_norm = gam_linalg::condition::estimate_inverse_one_norm(p, solve, solve)
        .map_err(|error| format!("custom-family edf: inverse-norm estimate failed: {error}"))?;
    let mut raw_traces = vec![0.0_f64; expected_rho];
    let mut trace_bands = vec![0.0_f64; expected_rho];
    let mut rank_bounds = Vec::with_capacity(expected_rho);
    let mut penalty_ranks = vec![0_usize; expected_rho];
    // `Σ_k S_k` in the joint layout, whose rank gives the null-space floor.
    // Unscaled on purpose: the floor is a structural property of the penalty
    // geometry, exactly as the canonical path reads it off the stacked
    // penalty root rather than off `λ`.
    let mut joint_penalty = Array2::<f64>::zeros((p, p));
    let mut block_spans: Vec<(usize, usize, usize)> = Vec::with_capacity(specs.len());
    let mut penalty_offset = 0usize;
    let mut block_col_start = 0usize;
    for spec in specs.iter() {
        let block_cols = spec.design.ncols();
        block_spans.push((penalty_offset, spec.penalties.len(), block_cols));
        for (local_k, penalty) in spec.penalties.iter().enumerate() {
            let global_k = penalty_offset + local_k;
            let lambda = lambdas[global_k];
            // Embed S_k into the full p×p joint layout. `PenaltyMatrix::to_dense`
            // returns the *local* block matrix for the `Dense` variant but the
            // already-embedded full-width matrix for `Blockwise`/`Kronecker`, so
            // dispatch on the materialized dimension: a local (block_cols-wide)
            // penalty is placed at this block's column range, a full-width
            // penalty is used as-is (mirrors `survival_transformation_edf`'s
            // explicit block placement).
            let s_local = penalty.to_dense();
            // Use the same realized penalty root as the REML assembly. Its row
            // count is the exact rank of the penalty coordinate that contributes
            // `rank(S_k)·rho_k` to the criterion. Reconstructing rank from the
            // containing block width overstates every component of a
            // multi-penalty block; consulting `nullspace_dims` here is also
            // incorrect after canonical pullback, which intentionally clears
            // stale pre-transform nullities.
            let root = penalty_matrix_root(&s_local).map_err(|error| {
                format!("custom-family edf: penalty {global_k} rank factorization failed: {error}")
            })?;
            let penalty_rank = root.nrows();
            let placed = joint_penalty_columns(&s_local, p, block_col_start, block_cols)
                .map_err(|reason| {
                    CustomFamilyError::trial_point(format!("custom-family edf: penalty {global_k} {reason}"))
                })?;
            let mut s_full = Array2::<f64>::zeros((p, p));
            s_full
                .slice_mut(ndarray::s![placed.clone(), placed.clone()])
                .assign(&s_local);
            // The root's rows are its modes (`S_k = RᵀR`); they become the columns
            // of the right-hand side in the joint layout.
            let mut root_columns = Array2::<f64>::zeros((p, penalty_rank));
            root_columns
                .slice_mut(ndarray::s![placed, ..])
                .assign(&root.t());
            // λ_k tr(H⁻¹S_k) = λ_k Σ_c r_cᵀ H⁻¹ r_c over the root columns, priced
            // against the Hessian the solve represents.
            if lambda > 0.0 {
                let solution = solve_columns(&root_columns).map_err(|e| {
                    format!("custom-family edf trace solve failed for penalty {global_k}: {e}")
                })?;
                let (trace, band) = gam_linalg::roundoff::solved_penalty_trace(
                    lambda,
                    root_columns.view(),
                    solution.view(),
                    penalized_hessian.view(),
                    inverse_one_norm,
                )
                .map_err(|error| {
                    format!("custom-family edf: penalty {global_k} trace band failed: {error}")
                })?;
                raw_traces[global_k] = trace;
                trace_bands[global_k] = band;
            }
            // `λ_k S_k` on the block it penalizes: a full-width penalty at the origin, a
            // local one at this block's columns.
            let block_start = if s_local.nrows() == p { 0 } else { block_col_start };
            rank_bounds.push(
                gam_solve::estimate::numerical_rank_bound(
                    penalized_hessian.view(),
                    (&s_local * lambda.max(0.0)).view(),
                    block_start,
                    gam_runtime::resource::MemoryGovernor::global(),
                )
                .map_err(|error| CustomFamilyError::NumericalFailure {
                    reason: format!(
                        "custom-family edf: penalty {global_k} rank certificate failed: {error}"
                    ),
                })?,
            );
            joint_penalty += &s_full;
            penalty_ranks[global_k] = penalty_rank;
        }
        penalty_offset += spec.penalties.len();
        block_col_start += block_cols;
    }

    let joint_penalty_rank = penalty_matrix_root(&joint_penalty)
        .map_err(|error| CustomFamilyError::trial_point(format!("custom-family edf: joint penalty rank failed: {error}")))?
        .nrows();
    let bundle = gam_solve::estimate::penalized_edf_bundle_within_bands(
        &raw_traces,
        &trace_bands,
        &rank_bounds,
        &penalty_ranks,
        p,
        (p - joint_penalty_rank.min(p)) as f64,
    )
    .map_err(|error| CustomFamilyError::NumericalFailure {
        reason: format!("custom-family edf: {error}"),
    })?;
    let edf_by_penalty = bundle.edf_by_block;
    let penalty_trace = bundle.penalty_block_trace;
    let rank_bound = bundle.rank_bound;
    // A block's edf is its column count minus the trace its penalties spend, so
    // multiple penalties on one block compose. It is built from the ADMITTED
    // traces above, not the raw products, so the block figure and the per-penalty
    // figures cannot disagree about how much each penalty absorbed. It is clamped
    // to the block's column count only when every penalty on the block is certified
    // (#2901).
    let block_edf: Vec<f64> = block_spans
        .iter()
        .map(|&(start, count, block_cols)| {
            let spent: f64 = penalty_trace[start..start + count].iter().sum();
            let raw = block_cols as f64 - spent;
            if rank_bound[start..start + count]
                .iter()
                .all(gam_solve::estimate::EdfRankBound::is_certified)
            {
                raw.clamp(0.0, block_cols as f64)
            } else {
                raw
            }
        })
        .collect();
    let edf_total = bundle.edf_total;
    if !edf_total.is_finite()
        || edf_by_penalty.iter().any(|v| !v.is_finite())
        || block_edf.iter().any(|v| !v.is_finite())
        || penalty_trace.iter().any(|v| !v.is_finite())
    {
        return Err(CustomFamilyError::trial_point("custom-family edf: non-finite effective degrees of freedom".to_string()));
    }
    Ok(BlockwiseEdf {
        total: edf_total,
        by_penalty: edf_by_penalty,
        by_block: block_edf,
        penalty_trace,
        rank_bound,
    })
}

/// Assemble the corrected covariance: `V_c = V_cond + C` (#2346), or, for a
/// constrained fit whose geometry carries its smoothing-corrected θ-mixture,
/// that mixture's covariance (gam#3229). At a constrained mode `V_cond + C` is
/// not the covariance of any law this fit defines — the predictor reads the
/// mixture — so the mixture's own covariance is what is published, and `C`
/// stays the first-order channel the corrected-EDF reads.
///
/// Its diagonal goes through `gam_problem::se_from_covariance`, the gate the
/// published standard errors are derived under (gam#2955), rather than a local
/// `max(0, ·)` clamp. `V_c` is a *sum*, not a factorization, so a large negative
/// correction on a weakly identified coefficient can drive a diagonal
/// materially negative. A clamp publishes that coefficient with `SE = 0`, i.e.
/// infinite precision and a Wald `p ≈ 0`; snapping a negative diagonal to zero
/// is legitimate only inside the dimension-scaled backward-error bound, which is
/// exactly the judgement `se_from_covariance` owns. Refusing here names the
/// custom-family lane in the error, before the fit is minted.
pub(crate) fn corrected_covariance(
    smoothing_corrected: Option<&(
        Array2<f64>,
        gam_solve::model_types::SmoothingCorrectionMethod,
    )>,
    covariance_conditional: Option<&Array2<f64>>,
    mixture_covariance: Option<Array2<f64>>,
) -> Result<
    (
        Option<Array2<f64>>,
        Option<gam_solve::model_types::SmoothingCorrectionMethod>,
        Option<Array2<f64>>,
    ),
    CustomFamilyError,
> {
    let (Some((correction, method)), Some(v_cond)) = (smoothing_corrected, covariance_conditional)
    else {
        return Ok((None, None, None));
    };
    if correction.dim() != v_cond.dim() {
        return Ok((None, None, None));
    }
    let corrected = match mixture_covariance {
        Some(mixture) if mixture.dim() == v_cond.dim() => mixture,
        Some(mixture) => {
            return Err(CustomFamilyError::NumericalFailure {
                reason: format!(
                    "the constrained smoothing mixture is {:?} against a {:?} conditional \
                     covariance",
                    mixture.dim(),
                    v_cond.dim()
                ),
            });
        }
        None => v_cond + correction,
    };
    gam_problem::se_from_covariance(&corrected).map_err(|reason| {
        CustomFamilyError::NumericalFailure {
            reason: format!(
                "corrected covariance V_c = V_cond + C has an invalid diagonal: {reason}"
            ),
        }
    })?;
    Ok((Some(correction.clone()), Some(*method), Some(corrected)))
}

#[cfg(test)]
mod corrected_covariance_tests {
    use super::*;
    use gam_solve::model_types::SmoothingCorrectionMethod;

    fn first_order_method() -> SmoothingCorrectionMethod {
        SmoothingCorrectionMethod::FirstOrderIdentifiedSubspace {
            active_rank: 1,
            rho_dimension: 1,
        }
    }

    #[test]
    fn corrected_standard_errors_are_the_covariance_diagonal_roots() {
        let v_cond = Array2::from_diag(&Array1::from_vec(vec![4.0, 9.0]));
        let correction = Array2::from_diag(&Array1::from_vec(vec![5.0, 7.0]));
        let (_, _, corrected) = corrected_covariance(
            Some(&(correction, first_order_method())),
            Some(&v_cond),
            None,
        )
        .expect("a positive-definite corrected covariance must be accepted");
        let corrected = corrected.expect("corrected covariance is published");
        assert_eq!(corrected[[0, 0]], 9.0);
        assert_eq!(corrected[[1, 1]], 16.0);
        // The published standard errors are derived from this one matrix (gam#2955).
        let se = gam_problem::se_from_covariance(&corrected)
            .expect("the corrected diagonal yields standard errors");
        assert_eq!(se[0], 3.0);
        assert_eq!(se[1], 4.0);
    }

    #[test]
    fn a_materially_negative_corrected_diagonal_is_refused_not_clamped_to_zero() {
        // `V_c = V_cond + C` with a correction that overwhelms the conditional
        // variance of coefficient 1. The clamp this seam replaced published
        // `SE = 0` here — an infinitely precise coefficient whose Wald p-value
        // is 0 — so the guard is that assembly now fails instead.
        let v_cond = Array2::from_diag(&Array1::from_vec(vec![4.0, 1.0]));
        let correction = Array2::from_diag(&Array1::from_vec(vec![0.0, -3.0]));
        let error = corrected_covariance(
            Some(&(correction, first_order_method())),
            Some(&v_cond),
            None,
        )
        .expect_err("a materially negative corrected diagonal must be refused");
        assert!(matches!(
            error,
            CustomFamilyError::NumericalFailure { reason }
                if reason.contains("V_c = V_cond + C has an invalid diagonal")
        ));
    }

    #[test]
    fn a_dimension_mismatched_correction_publishes_no_corrected_pair() {
        let v_cond = Array2::from_diag(&Array1::from_vec(vec![4.0, 9.0]));
        let correction = Array2::from_diag(&Array1::from_vec(vec![1.0]));
        let (correction_out, method, corrected) = corrected_covariance(
            Some(&(correction, first_order_method())),
            Some(&v_cond),
            None,
        )
        .expect("a mismatched correction is a typed absence, not a failure");
        assert!(correction_out.is_none());
        assert!(method.is_none());
        assert!(corrected.is_none());
    }
}

#[cfg(test)]
mod assembly_convergence_tests {
    use super::*;

    fn parts_with_outer_evidence(
        outer_iterations: usize,
        criterion_certificate: Option<gam_solve::rho_optimizer::OuterCriterionCertificate>,
    ) -> BlockwiseFitResultParts {
        BlockwiseFitResultParts {
            block_states: Vec::new(),
            log_likelihood: 0.0,
            deviance: None,
            log_lambdas: Array1::zeros(0),
            lambdas: Array1::zeros(0),
            covariance_conditional: None,
            stable_penalty_term: 0.0,
            penalized_objective: 0.0,
            outer_iterations,
            outer_gradient_norm: None,
            criterion_certificate,
            inner_cycles: 0,
            geometry: FitGeometry {
                coefficient_gauge: gam_problem::gauge::Gauge::identity(&[]),
                penalized_hessian: Array2::zeros((0, 0)).into(),
                constrained_posterior: None,
                working: None,
            },
            edf: BlockwiseEdf {
                total: 0.0,
                by_penalty: Vec::new(),
                by_block: Vec::new(),
                penalty_trace: Vec::new(),
                rank_bound: Vec::new(),
            },
            joint_log_lambdas: None,
            smoothing_corrected: None,
            smoothing_correction_absence: None,
        }
    }

    #[test]
    fn outer_run_without_certificate_cannot_reach_fit_assembly() {
        let error = blockwise_fit_from_parts(parts_with_outer_evidence(1, None), &[])
            .expect_err("an outer run without a certificate must be rejected");
        assert!(matches!(
            error,
            CustomFamilyError::Optimization { context, reason }
                if context == "blockwise_fit_from_parts"
                    && reason.contains("without its analytic convergence certificate")
        ));
    }

    #[test]
    fn failed_outer_certificate_cannot_reach_fit_assembly() {
        let certificate = gam_solve::rho_optimizer::OuterCriterionCertificate {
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
        };
        let error =
            blockwise_fit_from_parts(parts_with_outer_evidence(1, Some(certificate)), &[])
                .expect_err("a failed analytic certificate must be rejected");
        assert!(matches!(
            error,
            CustomFamilyError::Optimization { context, reason }
                if context == "blockwise_fit_from_parts"
                    && reason.contains("analytic outer certificate failed")
        ));
    }
}

/// Build a `UnifiedFitResult` from blockwise-specific fields.
pub fn blockwise_fit_from_parts(
    parts: BlockwiseFitResultParts,
    specs: &[ParameterBlockSpec],
) -> Result<gam_solve::model_types::UnifiedFitResult, CustomFamilyError> {
    let BlockwiseFitResultParts {
        block_states,
        log_likelihood,
        deviance,
        log_lambdas,
        lambdas,
        covariance_conditional,
        stable_penalty_term,
        penalized_objective,
        outer_iterations,
        outer_gradient_norm,
        criterion_certificate,
        inner_cycles,
        geometry: geom,
        edf,
        joint_log_lambdas,
        smoothing_corrected,
        smoothing_correction_absence,
    } = parts;

    // SPEC 20: a fit only ever comes from a converged optimization, so an outer search
    // brings the certificate that says so.
    match criterion_certificate.as_ref() {
        Some(certificate) => {
            if !certificate.certifies() {
                return Err(CustomFamilyError::Optimization {
                    context: "blockwise_fit_from_parts",
                    reason: format!(
                        "refusing to assemble a fit whose analytic outer certificate failed: {}; \
                         no fit was assembled",
                        certificate.summary()
                    ),
                });
            }
        }
        None => {
            if outer_iterations > 0 {
                return Err(CustomFamilyError::Optimization {
                    context: "blockwise_fit_from_parts",
                    reason: "refusing to assemble a fit after an outer optimization without its \
                             analytic convergence certificate"
                        .to_string(),
                });
            }
        }
    }
    if block_states.is_empty() {
        return Err(CustomFamilyError::UnsupportedConfiguration {
            reason: "blockwise fit requires at least one block state".to_string(),
        });
    }
    ensure_finite_scalar_estimation("blockwise_fit.log_likelihood", log_likelihood)
        .map_err(|e| e.to_string())?;
    validate_all_finite_estimation("blockwise_fit.log_lambdas", log_lambdas.iter().copied())
        .map_err(|e| e.to_string())?;
    validate_all_finite_estimation("blockwise_fit.lambdas", lambdas.iter().copied())
        .map_err(|e| e.to_string())?;
    validate_lambda_pair_consistency(&log_lambdas, &lambdas, "blockwise_fit.lambdas")?;
    ensure_finite_scalar_estimation("blockwise_fit.penalized_objective", penalized_objective)
        .map_err(|e| e.to_string())?;
    ensure_finite_scalar_estimation("blockwise_fit.stable_penalty_term", stable_penalty_term)
        .map_err(|e| e.to_string())?;
    if let Some(g) = outer_gradient_norm {
        ensure_finite_scalar_estimation("blockwise_fit.outer_gradient_norm", g)
            .map_err(|e| e.to_string())?;
    }

    if block_states.len() != specs.len() {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: format!(
                "blockwise_fit.block_states length ({}) does not match specs length ({})",
                block_states.len(),
                specs.len()
            ),
        });
    }
    // `design`, unlike `solver_design()`, has one row per original
    // experimental unit. Survival and multi-output blocks may expand their
    // solver design, but that expansion is not a larger training sample.
    let n = specs[0].design.nrows();
    if n == 0 {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: "blockwise_fit requires at least one original training row".to_string(),
        });
    }
    for (idx, spec) in specs.iter().enumerate().skip(1) {
        if spec.design.nrows() != n {
            return Err(CustomFamilyError::DimensionMismatch {
                reason: format!(
                    "blockwise_fit spec {idx} has {} original training rows, expected {n}",
                    spec.design.nrows()
                ),
            });
        }
    }
    let total_p = block_states
        .iter()
        .map(|state| state.beta.len())
        .sum::<usize>();
    for (idx, state) in block_states.iter().enumerate() {
        validate_parameter_block_state_finiteness(
            &format!("blockwise_fit.block_states[{idx}]"),
            state,
        )?;
        let expected_rows = specs[idx].solver_design().nrows();
        if state.eta.len() != expected_rows {
            return Err(CustomFamilyError::DimensionMismatch { reason: format!(
                "blockwise_fit.block_states[{idx}] eta length mismatch: got {}, expected {} (solver design rows)",
                state.eta.len(),
                expected_rows
            ) });
        }
    }

    if let Some(cov) = covariance_conditional.as_ref() {
        validate_all_finite_estimation("blockwise_fit.covariance_conditional", cov.iter().copied())
            .map_err(|e| e.to_string())?;
        let (rows, cols) = cov.dim();
        if rows != total_p || cols != total_p {
            return Err(CustomFamilyError::DimensionMismatch {
                reason: format!(
                    "blockwise_fit.covariance_conditional must be {}x{}, got {}x{}",
                    total_p, total_p, rows, cols
                ),
            });
        }
    }

    geom.validate_numeric_finiteness()
        .map_err(|e| e.to_string())?;
    {
        let mut end = 0;
        let mut raw_block_starts = vec![0];
        raw_block_starts.extend(block_states.iter().map(|state| {
            end += state.beta.len();
            end
        }));
        if geom.coefficient_gauge.block_starts_raw != raw_block_starts {
            return Err(CustomFamilyError::DimensionMismatch {
                reason: format!(
                    "blockwise_fit.geometry raw gauge partition {:?} does not match fitted block partition {:?}",
                    geom.coefficient_gauge.block_starts_raw, raw_block_starts
                ),
            });
        }
        let active_dimension = geom.coefficient_gauge.reduced_total();
        let (rows, cols) = geom.penalized_hessian.dim();
        if rows != active_dimension || cols != active_dimension {
            return Err(CustomFamilyError::DimensionMismatch {
                reason: format!(
                    "blockwise_fit.geometry active penalized_hessian must be {active_dimension}x{active_dimension}, got {rows}x{cols}"
                ),
            });
        }
        if let Some(working) = geom.working.as_ref()
            && working.weights.len() != n
        {
            return Err(CustomFamilyError::DimensionMismatch { reason: format!(
                "blockwise_fit.geometry single-diagonal working row count mismatch: got {}, expected {n}",
                working.weights.len(),
            ) });
        }
    }

    // Build unified blocks from the blockwise states.
    use gam_solve::model_types::{FittedBlock, FittedLinkState, UnifiedFitResultParts};
    let expected_rho: usize = specs.iter().map(|s| s.penalties.len()).sum();
    if lambdas.len() != expected_rho {
        return Err(CustomFamilyError::DimensionMismatch { reason: format!(
            "blockwise_fit.lambdas length ({}) does not match sum of per-block penalty counts ({})",
            lambdas.len(),
            expected_rho
        ) });
    }
    let mut lambda_offset = 0usize;
    let blocks: Vec<FittedBlock> = block_states
        .iter()
        .enumerate()
        .map(|(i, bs)| {
            let role = custom_family_block_role(&specs[i].name, i, block_states.len());
            let k = specs[i].penalties.len();
            let block_lambdas = lambdas
                .slice(s![lambda_offset..lambda_offset + k])
                .to_owned();
            lambda_offset += k;
            FittedBlock {
                beta: bs.beta.clone(),
                role,
                edf: edf.by_block[i],
                lambdas: block_lambdas,
            }
        })
        .collect();
    // A family that declares a classical deviance publishes it — the unscaled
    // `2·Σ w·d(y, μ̂)` every standard fit reports. The others publish
    // `−2·log_likelihood`, which is that deviance exactly when the saturated
    // log-likelihood is zero (categorical responses) and the family's own
    // convention when no finite saturated point exists (#2786).
    let deviance = deviance.unwrap_or(-2.0 * log_likelihood);

    // Assemble the inference block from the converged geometry. CTN and other
    // custom families estimate their own likelihood scale, so the penalized
    // Hessian is reported unscaled (dispersion = 1) — the EDF trace is
    // dispersion-free, and downstream covariance scaling pairs `H` with the
    // family's own dispersion where needed.
    // #2346: publish the first-order corrected covariance when the outer ρ
    // curvature supplied one — `V_c = V_cond + C`, with the correction matrix
    // and its typed method provenance carried exactly like the standard lane.
    let (smoothing_correction, smoothing_correction_method, corrected_cov) =
        corrected_covariance(
            smoothing_corrected.as_ref(),
            covariance_conditional.as_ref(),
            // The mixture lives in the geometry's active frame, and the covariances
            // this lane publishes are lifted to the raw frame by its gauge.
            geom.constrained_posterior
                .as_ref()
                .and_then(|posterior| posterior.smoothing_mixture())
                .map(|mixture| {
                    mixture
                        .covariance()
                        .map(|covariance| geom.coefficient_gauge.lift_covariance(covariance))
                        .ok_or_else(|| CustomFamilyError::NumericalFailure {
                            reason: "the constrained smoothing mixture of a dense lane carries \
                                     no dense covariance"
                                .to_string(),
                        })
                })
                .transpose()?,
        )?;
    // The published standard errors derive from the top-level covariance, the
    // one store (gam#2955), so `display_coefficient_uncertainty()` (#2296) sees
    // this lane's pairs whenever the matrices are published. The conditional
    // diagonal goes through the same gate the corrected pair goes through above,
    // so a refusal names this lane before the fit is minted (gam-2929).
    covariance_conditional
        .as_ref()
        .map(gam_problem::se_from_covariance)
        .transpose()
        .map_err(|reason| CustomFamilyError::NumericalFailure {
            reason: format!(
                "conditional covariance V_cond has an invalid diagonal: {reason}"
            ),
        })?;
    // The likelihood curvature `H − S(λ)` beside `H`, so the smooth score test
    // can read the score's covariance off the fit as it does on the standard
    // lane. It is stored in `H`'s own frame. Under a gauge `β = Tθ + a` that
    // frame is the active one, where the penalty's curvature is `TᵀS(λ)T`, the
    // same congruence that carried it into `H`. So the difference is the
    // likelihood curvature in θ, and `saved_frame_weighted_gram` pushes it
    // forward exactly as it pushes `H` (gam#3346, gam#3568).
    let weighted_gram = Some(custom_family_likelihood_curvature_in_gauge(
        geom.penalized_hessian.as_array(),
        specs,
        &lambdas.view(),
        &geom.coefficient_gauge,
    )?);
    let inference = Some(gam_solve::model_types::FitInference {
        edf_by_block: edf.by_penalty,
        penalty_block_trace: edf.penalty_trace,
        edf_rank_bound: edf.rank_bound,
        edf_total: edf.total,
        // This custom-family lane only ever computes the first-order IFT
        // correction (never a cubature upgrade — see `smoothing_corrected`'s
        // doc comment above), so its retained "first-order" pair is exactly
        // its primary pair; mirror it so the #946 exact corrected-EDF/AIC
        // channel keeps reading a populated value from this lane too.
        smoothing_correction_first_order: smoothing_correction.clone(),
        smoothing_correction_method_first_order: smoothing_correction_method,
        smoothing_correction,
        smoothing_correction_method,
        smoothing_correction_absence,
        penalized_hessian: geom.penalized_hessian.clone(),
        reparam_qs: None,
        dispersion: gam_solve::model_types::Dispersion::UNIT,
        factorized_standard_errors: None,
        smoothing_correction_factorized: None,
        beta_covariance_frequentist: None,
        coefficient_influence: None,
        weighted_gram,
        identified_subspace: None,
        working_residual: None,
    });

    gam_solve::model_types::UnifiedFitResult::try_from_parts(UnifiedFitResultParts {
        blocks,
        training_sample_size: n,
        training_response_fingerprint: None,
        log_lambdas: log_lambdas.clone(),
        lambdas: lambdas.clone(),
        likelihood_family: None,
        likelihood_scale: gam_problem::LikelihoodScaleMetadata::Unspecified,
        log_likelihood_normalization: gam_problem::LogLikelihoodNormalization::UserProvided,
        log_likelihood,
        deviance,
        reml_score: Some(penalized_objective),
        stable_penalty_term,
        penalized_objective: Some(penalized_objective),
        used_device: false,
        outer_iterations,
        outer_converged: true,
        outer_gradient_norm,
        standard_deviation: 1.0,
        covariance_conditional,
        // The result validation requires the inference-level corrected matrix to
        // be mirrored at the top level (bitwise-equal), exactly as the standard
        // lane publishes it.
        covariance_corrected: corrected_cov,
        inference,
        fitted_link: FittedLinkState::Standard(None),
        geometry: Some(geom),
        block_states,
        pirls_status: gam_solve::pirls::PirlsStatus::Converged,
        max_abs_eta: 0.0,
        constraint_kkt: None,
        artifacts: gam_solve::model_types::FitArtifacts {
            pirls: None,
            criterion_certificate,
            joint_log_lambdas,
            ..Default::default()
        },
        inner_cycles,
    })
    .map_err(|error| CustomFamilyError::Optimization {
        context: "blockwise_fit_from_parts result validation",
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
    use gam_linalg::matrix::DesignMatrix;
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
            name: "rank_two_block".to_string(),
            design: DesignMatrix::from(Array2::<f64>::zeros((2, 2))),
            offset: Array1::zeros(2),
            penalties: vec![PenaltyMatrix::Dense(array![[4.0, 0.0], [0.0, 4.0]])],
            nullspace_dims: vec![],
            initial_log_lambdas: array![0.0],
            initial_beta: None,
            gauge_priority: 100,
            jacobian_callback: None,
            stacked_design: None,
            stacked_offset: None,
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
            custom_family_blockwise_edf(&Array2::eye(2), &specs, &lambdas.view())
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
            custom_family_blockwise_edf(&(-Array2::<f64>::eye(2)), &specs, &lambdas.view())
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
}
