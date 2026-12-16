//! The public fit entry points (`fit_custom_family`,
//! `fit_custom_family_with_rho_prior`, fixed-lambda variants), result assembly +
//! output-channel wiring, the raw-coordinate lift, and the effective-df-floor
//! rho-bound machinery.

use super::*;

/// A descending ray's direction lifted from the inner solve's reduced coordinates
/// to raw joint order through the identifiability gauge: `d = T·δ`, with no affine
/// shift, because a direction is a difference of coefficients (#979).
pub(crate) fn lift_direction_to_raw(
    gauge: &gam_problem::gauge::Gauge,
    reduced: &[f64],
) -> std::sync::Arc<[f64]> {
    gauge
        .t_full
        .dot(&ndarray::ArrayView1::from(reduced))
        .iter()
        .copied()
        .collect()
}

pub fn fit_custom_family<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
) -> Result<gam_solve::model_types::UnifiedFitResult, CustomFamilyError> {
    fit_custom_family_with_rho_prior(family, specs, options, gam_problem::RhoPrior::Flat)
}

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

/// Operating-point `family_scalars` for the PRE-fit identifiability audit, built
/// from each block spec's warm-start `initial_beta` (the pilot β the family
/// seeded; zeros where it seeded none).
///
/// A family whose effective channel weights depend on β — survival marginal-slope,
/// `c_i = √(1+(s·g_i)²)` — collapses to its raw design when linearized at β = 0,
/// aliasing structurally-identical blocks that are only distinguished by that
/// weighting and producing a FALSE identifiability refusal before the fit even
/// starts. Linearizing the pre-fit audit at the pilot operating point (the same
/// geometry `audit_converged_identifiability` uses post-convergence) ranks the
/// design the fit actually sees. Static families return `None` (the trait
/// default) and the audit linearizes at the zero/init point exactly as before.
///
/// `eta` is unused by `current_identifiability_family_scalars` (it reads β only),
/// so a zero placeholder keeps each synthetic state well-formed.
fn pre_fit_operating_scalars<F: CustomFamily + ?Sized>(
    family: &F,
    specs: &[ParameterBlockSpec],
) -> Result<Option<Arc<dyn std::any::Any + Send + Sync>>, CustomFamilyError> {
    let states: Vec<ParameterBlockState> = specs
        .iter()
        .map(|spec| {
            let beta = spec
                .initial_beta
                .clone()
                .unwrap_or_else(|| Array1::zeros(spec.design.ncols()));
            let eta = Array1::zeros(spec.design.nrows());
            ParameterBlockState { beta, eta }
        })
        .collect();
    family
        .current_identifiability_family_scalars(&states)
        .map_err(|reason| CustomFamilyError::Optimization {
            context: "pre-fit identifiability operating scalars",
            reason,
        })
}

/// Ask the family, block by block, whether that block's COEFFICIENT COORDINATE
/// is model content or only its column space is (#2748).
///
/// The identifiability canonicaliser decides whether it may reparameterise a
/// block — `β ↦ Vᵀβ`, penalties pulled back as `VᵀSV` — and that is exact only
/// when any basis of the block's column space is the same model. It is not for a
/// monotone link-wiggle warp, whose family imposes `β_w ≥ 0` componentwise on
/// those very coefficients and rebuilds its design at that exact width. The
/// canonicaliser takes only specs, so the family has to be asked here, at the
/// one site that holds both.
///
/// The probe state mirrors [`pre_fit_operating_scalars`]: the warm start when
/// there is one, zeros otherwise, at RAW block width — which is what every
/// implementor of `block_linear_constraints` validates its index and width
/// against, so the derived default in
/// [`CustomFamily::block_coefficient_coordinate`] can answer for every family
/// instead of panicking on an empty state slice.
fn pre_fit_coefficient_coordinates<F: CustomFamily + ?Sized>(
    family: &F,
    specs: &[ParameterBlockSpec],
) -> Vec<CoefficientCoordinate> {
    let states: Vec<ParameterBlockState> = specs
        .iter()
        .map(|spec| {
            let beta = spec
                .initial_beta
                .clone()
                .unwrap_or_else(|| Array1::zeros(spec.design.ncols()));
            let eta = Array1::zeros(spec.design.nrows());
            ParameterBlockState { beta, eta }
        })
        .collect();
    let coordinates: Vec<CoefficientCoordinate> = specs
        .iter()
        .enumerate()
        .map(|(index, spec)| family.block_coefficient_coordinate(&states, index, spec))
        .collect();
    let structural: Vec<&str> = specs
        .iter()
        .zip(coordinates.iter())
        .filter(|(_, coordinate)| coordinate.is_structural())
        .map(|(spec, _)| spec.name.as_str())
        .collect();
    if !structural.is_empty() {
        log::debug!(
            "[CANON] structural coefficient coordinate(s) declared: [{}] — these blocks keep \
             their basis AND their width through canonicalisation (#2748)",
            structural.join(", "),
        );
    }
    coordinates
}

/// Does the family declare a linear inequality on any block (gam#2765)?
///
/// Such a family's criterion prices the constrained Laplace normalizer, which the EFS fixed point
/// does not model, so its outer search takes the gradient route. The probe state is
/// [`pre_fit_coefficient_coordinates`]'s. A family that cannot answer there is treated as
/// constrained: the gradient route is valid for every family, the fixed point is not.
fn pre_fit_declares_linear_constraints<F: CustomFamily + ?Sized>(
    family: &F,
    specs: &[ParameterBlockSpec],
) -> bool {
    let states: Vec<ParameterBlockState> = specs
        .iter()
        .map(|spec| {
            let beta = spec
                .initial_beta
                .clone()
                .unwrap_or_else(|| Array1::zeros(spec.design.ncols()));
            let eta = Array1::zeros(spec.design.nrows());
            ParameterBlockState { beta, eta }
        })
        .collect();
    specs.iter().enumerate().any(|(index, spec)| {
        !matches!(family.block_linear_constraints(&states, index, spec), Ok(None))
    })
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
        &gam_problem::FamilyLinearizationState {
            beta: &beta.to_vec(),
            family_scalars: Some(family_scalars),
            probit_frailty_scale: family.identifiability_probit_frailty_scale(),
        },
    )
}

fn fixed_lambda_warm_start_for_reduced_specs<'a>(
    warm_start: Option<&'a CustomFamilyWarmStart>,
    canonical: &gam_identifiability::canonical::CanonicalSpecs,
) -> Option<&'a ConstrainedWarmStart> {
    let warm = warm_start?;
    if !canonical.gauge.is_identity() {
        return None;
    }
    if warm.inner.block_beta.len() != canonical.reduced_specs.len()
        || warm.inner.active_sets.len() != canonical.reduced_specs.len()
    {
        return None;
    }
    let widths_match = warm
        .inner
        .block_beta
        .iter()
        .zip(canonical.reduced_specs.iter())
        .all(|(beta, spec)| beta.len() == spec.design.ncols());
    widths_match.then_some(&warm.inner)
}

/// A certified outer optimum with the meaning of its coordinates.
struct CertifiedOuter<'a> {
    result: &'a gam_solve::rho_optimizer::CertifiedOuterResult,
    coordinates: OuterCoordinates<'a>,
    /// Why the search declared no analytic Hessian, where it declared none.
    hessian_absence: Option<gam_solve::model_types::OuterHessianAbsence>,
}

/// What a route knows of its fit beside the converged inner solve.
struct FitAtMode<'a> {
    route: &'static str,
    raw_specs: &'a [ParameterBlockSpec],
    canonical: &'a gam_identifiability::canonical::CanonicalSpecs,
    specs: &'a [ParameterBlockSpec],
    per_block: &'a [Array1<f64>],
    options: &'a BlockwiseFitOptions,
    /// One log strength per per-block penalty.
    log_lambdas: Array1<f64>,
    penalized_objective: f64,
    /// `None` where the smoothing parameters were given, not selected.
    outer: Option<CertifiedOuter<'a>>,
    /// The log strengths of the full-width joint penalties, which have no per-block
    /// slot (gam#1587, #561).
    joint_log_lambdas: Option<Array1<f64>>,
    coefficient_mode_selection: gam_solve::model_types::CoefficientModeSelection,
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
    // A coordinate on a rail has no finite variance (#2337).
    let certificate = result.criterion_certificate();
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
        inner.active_constraints.is_none(),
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
fn assemble_fit_at_mode<F: CustomFamily + Clone + Send + Sync + 'static>(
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

/// Give every block the output channel its family declares in
/// [`CustomFamily::output_channel_assignment`], so the identifiability audit does
/// not read a covariate basis shared by two predictors as an alias (#558). A block
/// with its own `jacobian_callback` keeps it.
///
/// `None` means there is nothing to add.
pub(crate) fn wire_output_channels<F: CustomFamily + ?Sized>(
    family: &F,
    specs: &[ParameterBlockSpec],
) -> Result<Option<Vec<ParameterBlockSpec>>, CustomFamilyError> {
    validate_blockspecs(specs)?;
    let Some(channels) = family.output_channel_assignment(specs) else {
        return Ok(None);
    };
    if channels.len() != specs.len() {
        return Err(CustomFamilyError::DimensionMismatch {
            reason: format!(
                "output_channel_assignment returned {} channels for {} blocks",
                channels.len(),
                specs.len(),
            ),
        });
    }
    let n_family_outputs = channels.iter().copied().max().map(|m| m + 1).unwrap_or(1);
    if n_family_outputs <= 1 {
        return Ok(None);
    }
    if specs.iter().all(|s| s.jacobian_callback.is_some()) {
        return Ok(None);
    }
    let mut wired = specs.to_vec();
    for (idx, spec) in wired.iter_mut().enumerate() {
        if spec.jacobian_callback.is_some() {
            continue;
        }
        let own_output = channels[idx];
        let dense = spec.effective_design("wire_output_channels").map_err(|e| {
            CustomFamilyError::DimensionMismatch {
                reason: format!("block {idx} effective design for channel wiring: {e}"),
            }
        })?;
        spec.jacobian_callback = Some(Arc::new(AdditiveBlockJacobian {
            design: Arc::new(dense),
            own_output,
            n_family_outputs,
        }));
    }
    Ok(Some(wired))
}


/// Generalized eigenvalues `γ_j` of the design column Gram `G = XᵀX` against the
/// penalty `S` on `range(S)`, computed structurally (unit weights).
///
/// These are the eigenvalues of the pencil `(UᵀG U, D)` where `S = U D Uᵀ` and
/// the index runs over `range(S)` (the positive eigenvalues `d_j` of `S`),
/// QUOTIENTED by `ker(S)`: with `A = UᵀGU` partitioned into null (`0`) and
/// range (`r`) blocks they are the eigenvalues of the symmetric matrix
///
/// ```text
/// B = D_r^{-1/2} (A_rr − A_r0 A₀₀⁺ A₀r) D_r^{-1/2},
/// ```
///
/// with `D_r = diag(d_j)` over the range and `U` the penalty eigenvectors.
/// The Schur complement is essential whenever `G` couples the penalized range
/// to `ker(S)`: null directions are fitted unpenalized at every λ and absorb
/// the shared curvature, so `A_rr` alone overstates the λ-resistant df. With
/// these `γ_j` the structural effective df obeys the EXACT trace identity
///
/// ```text
/// rank(A₀₀) + Σ_j γ_j/(γ_j + λ) = tr{ G (G + λ S)⁻¹ }   for all λ > 0,
/// ```
///
/// whose λ-dependent part is the returned spectrum.
///
/// This is NOT a per-direction Rayleigh quotient `(u_jᵀ G u_j)/d_j`: that would
/// keep only the diagonal of `B` and is correct only when `G` and `S` commute
/// (are simultaneously diagonalizable). Smooth Gram/penalty pairs generally do
/// not commute, so the off-diagonal coupling of `B` must be retained — it is
/// what makes the eigenvalue sum match the trace identity above.
///
/// Returns `None` (caller falls back to the uniform ρ bound) whenever the
/// geometry cannot be materialized safely as a `p×p` block-local pair — Kronecker
/// penalties are expanded, but `Blockwise`/total-dim penalties whose dense form
/// is not `p×p` are skipped rather than risk a mis-projected curvature that could
/// bias the REML selection.
pub(crate) fn design_penalty_range_gammas(
    design: &DesignMatrix,
    penalty: &PenaltyMatrix,
) -> Option<Vec<f64>> {
    let p = design.ncols();
    if p == 0 {
        return None;
    }
    let s_dense = penalty.to_dense();
    if s_dense.nrows() != p || s_dense.ncols() != p {
        // Blockwise/total-dim layout or shape mismatch: not safely projectable
        // here. Fall back to the uniform bound.
        return None;
    }
    let x = design.to_dense();
    if x.ncols() != p {
        return None;
    }
    let gram = x.t().dot(&x);
    penalty_range_gammas_from_gram(&gram, &s_dense)
}

pub use gam_solve::estimate::rho_domain::{penalty_range_gammas_from_gram, resolvability_interval};

/// The ρ at which one penalized term is switched off to the gradient's resolution —
/// the upper edge of its resolvability interval — for a caller that seeds a
/// term at its null space (the constant-scale AFT time warp). `None` when the
/// term carries no data curvature against its penalty.
pub fn penalized_term_switch_off_rho(design: &DesignMatrix, penalty: &Array2<f64>) -> Option<f64> {
    let p = design.ncols();
    if p == 0 || penalty.nrows() != p || penalty.ncols() != p {
        return None;
    }
    let x = design.to_dense();
    let gram = x.t().dot(&x);
    let gammas = penalty_range_gammas_from_gram(&gram, penalty)?;
    resolvability_interval(&gammas).map(|(_, upper)| upper.min(gam_problem::LOG_STRENGTH_MAX))
}

fn include_interval(slot: &mut (f64, f64), seen: &mut bool, interval: (f64, f64)) {
    if *seen {
        slot.0 = slot.0.min(interval.0);
        slot.1 = slot.1.max(interval.1);
    } else {
        *slot = interval;
        *seen = true;
    }
}

/// Per outer coordinate, the ρ interval on which the terms it drives are
/// resolvable against their own design curvature — the λ-selection domain
/// (#2812). This replaces the hand box (`[rho_lower_bound, 12]` tightened to an
/// effective-df floor of one) whose walls the search used to hit: a search that
/// reaches an edge of THIS domain has found a term that is unpenalized, or one
/// that has collapsed to its penalty null space (`edf → nullspace_dim`), to
/// the gradient's resolution. That is a result, not a wall, and the certificate reads
/// it as one.
///
/// Each physical penalty contributes its own [`resolvability_interval`]. A
/// shared coordinate must remain free while ANY of its terms is resolvable,
/// so its domain spans their union. Joint penalties (one carrier
/// shared across blocks, #2579) are read off the stacked block Gram, and a
/// group of joint penalties sharing an outer coordinate spans the union
/// of its members' intervals. A coordinate no projectable geometry reaches
/// keeps the precision box `[ln ε, ln(1/ε)]` around unit strength. Everything
/// is intersected with the representable log-strength range, and a
/// family-declared floor (`options.rho_lower_bound`: the multinomial's derived
/// minimum strength) raises the lower edge; the engine adds no number of its
/// own.
pub(crate) fn resolvability_rho_domain(
    specs: &[ParameterBlockSpec],
    layout: &PenaltyLabelLayout,
    n_rho: usize,
    family_floor: Option<f64>,
) -> Result<(Array1<f64>, Array1<f64>), CustomFamilyError> {
    resolvability_rho_domain_and_limit_faces(specs, layout, n_rho, family_floor)
        .map(|domain| (domain.lower, domain.upper))
}

/// [`resolvability_rho_domain`] with the kind of each face (#2954), by the rule
/// `gam_solve::estimate::rho_domain` applies to a standard REML design: an edge
/// is its terms' limit model when it is their own resolvability edge. Past the
/// upper edge every term on the coordinate sits at its penalty null-space fit;
/// below the lower edge every term sits at its unpenalized fit, which is a limit
/// only where each term's data identify it
/// (`rho_domain::unpenalized_fit_is_identified`). The precision box of a
/// coordinate no geometry reaches, an edge the representable log-strength range
/// cut, and a family floor are literals, not limits.
pub(crate) struct ResolvabilityRhoDomain {
    pub(crate) lower: Array1<f64>,
    pub(crate) upper: Array1<f64>,
    pub(crate) lower_is_limit: Vec<bool>,
    pub(crate) upper_is_limit: Vec<bool>,
}

pub(crate) fn resolvability_rho_domain_and_limit_faces(
    specs: &[ParameterBlockSpec],
    layout: &PenaltyLabelLayout,
    n_rho: usize,
    family_floor: Option<f64>,
) -> Result<ResolvabilityRhoDomain, CustomFamilyError> {
    use gam_solve::estimate::rho_domain::unpenalized_fit_is_identified;
    let precision_box = gam_solve::estimate::rho_domain::precision_box();
    let mut intervals: Vec<(f64, f64)> = vec![precision_box; n_rho];
    let mut seen = vec![false; n_rho];
    let mut identified = vec![true; n_rho];
    let mut physical = 0usize;
    for spec in specs {
        if spec.penalties.is_empty() {
            continue;
        }
        let p = spec.design.ncols();
        let mut aggregate = Array2::<f64>::zeros((p, p));
        for penalty in &spec.penalties {
            let dense = penalty.to_dense();
            if dense.dim() == aggregate.dim() {
                aggregate += &dense;
            }
        }
        let x = spec.design.to_dense();
        let gram = x.t().dot(&x);
        for penalty in &spec.penalties {
            let outer = layout.physical_to_outer.get(physical).copied().flatten();
            physical += 1;
            let Some(outer) = outer else {
                continue; // fixed penalty: not an outer coordinate.
            };
            if outer >= n_rho {
                continue;
            }
            let gammas = if spec.penalties.len() == 1 {
                design_penalty_range_gammas(&spec.design, penalty)
            } else {
                gam_solve::estimate::rho_domain::penalty_range_gammas_with_shared_nullspace(
                    &gram, &penalty.to_dense(), &aggregate,
                )
            };
            let Some((gammas, interval)) = gammas.and_then(|gammas| {
                resolvability_interval(&gammas).map(|interval| (gammas, interval))
            }) else {
                continue; // un-projectable geometry: the precision box stands.
            };
            include_interval(&mut intervals[outer], &mut seen[outer], interval);
            identified[outer] &= unpenalized_fit_is_identified(&gammas, p);
        }
    }
    if !layout.joint_specs.is_empty()
        && let Some(joint_gram) = stacked_block_design_gram(specs)
    {
        let mut aggregate = Array2::<f64>::zeros(joint_gram.dim());
        for joint in layout.joint_specs.iter() {
            aggregate += &joint.matrix;
        }
        let mut offset = 0;
        for spec in specs {
            let p = spec.design.ncols();
            for penalty in &spec.penalties {
                let dense = penalty.to_dense();
                if dense.dim() == (p, p) {
                    let mut block = aggregate.slice_mut(ndarray::s![offset..offset+p, offset..offset+p]);
                    block += &dense;
                }
            }
            offset += p;
        }
        let columns = joint_gram.nrows();
        let mut group_intervals: Vec<(usize, (f64, f64), bool)> = Vec::new();
        for (joint_idx, joint) in layout.joint_specs.iter().enumerate() {
            let Some((gammas, interval)) =
                gam_solve::estimate::rho_domain::penalty_range_gammas_with_shared_nullspace(
                    &joint_gram,
                    &joint.matrix,
                    &aggregate,
                )
                .and_then(|gammas| {
                    resolvability_interval(&gammas).map(|interval| (gammas, interval))
                })
            else {
                continue;
            };
            let joint_identified = unpenalized_fit_is_identified(&gammas, columns);
            match joint.group {
                Some(group) => match group_intervals.iter_mut().find(|(g, _, _)| *g == group) {
                    Some((_, current, group_identified)) => {
                        current.0 = current.0.min(interval.0);
                        current.1 = current.1.max(interval.1);
                        *group_identified &= joint_identified;
                    }
                    None => group_intervals.push((group, interval, joint_identified)),
                },
                None => {
                    if let Some(&outer) = layout.joint_to_outer.get(joint_idx)
                        && outer < n_rho
                    {
                        include_interval(&mut intervals[outer], &mut seen[outer], interval);
                        identified[outer] &= joint_identified;
                    }
                }
            }
        }
        for (joint_idx, joint) in layout.joint_specs.iter().enumerate() {
            let Some(group) = joint.group else { continue };
            let Some(&(_, interval, group_identified)) =
                group_intervals.iter().find(|(g, _, _)| *g == group)
            else {
                continue;
            };
            let Some(&outer) = layout.joint_to_outer.get(joint_idx) else {
                continue;
            };
            if outer < n_rho {
                include_interval(&mut intervals[outer], &mut seen[outer], interval);
                identified[outer] &= group_identified;
            }
        }
    }
    let mut lower = Array1::<f64>::zeros(n_rho);
    let mut upper = Array1::<f64>::zeros(n_rho);
    let mut lower_is_limit = vec![false; n_rho];
    let mut upper_is_limit = vec![false; n_rho];
    for (outer, interval) in intervals.iter().enumerate() {
        let mut lo = interval.0.max(gam_problem::LOG_STRENGTH_MIN);
        let hi = interval.1.min(gam_problem::LOG_STRENGTH_MAX);
        if let Some(floor) = family_floor {
            lo = lo.max(floor);
        }
        if !(lo.is_finite() && hi.is_finite() && lo <= hi) {
            return Err(CustomFamilyError::InvalidInput {
                context: "resolvability rho domain",
                reason: format!(
                    "coordinate {outer}: the family floor {family_floor:?} lies above the \
                     term's resolvability ceiling {hi} (interval {interval:?}); the \
                     admissible domain is empty"
                ),
            });
        }
        lower[outer] = lo;
        upper[outer] = hi;
        lower_is_limit[outer] = seen[outer] && identified[outer] && lo == interval.0;
        upper_is_limit[outer] = seen[outer] && hi == interval.1;
    }
    log::trace!(
        "[RHO-DOMAIN] resolvability domain per coordinate: lower={:.3?} upper={:.3?} \
         lower_is_limit={lower_is_limit:?} upper_is_limit={upper_is_limit:?}",
        lower.to_vec(),
        upper.to_vec(),
    );
    Ok(ResolvabilityRhoDomain {
        lower,
        upper,
        lower_is_limit,
        upper_is_limit,
    })
}

/// The #2812 ρ domain of per-block penalties, by the same law
/// [`fit_custom_family`] applies to its outer search, for a driver that
/// searches these blocks' ρ jointly with other hyperparameters and would
/// otherwise keep the precision box (the spatial length-scale route, #2896).
/// Joint cross-block penalties are not part of `specs`, so none are folded in.
pub fn per_block_resolvability_rho_domain(
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
) -> Result<(Array1<f64>, Array1<f64>), CustomFamilyError> {
    let penalty_counts = validate_blockspecs(specs)?;
    let label_layout = penalty_label_layout_with_joint(specs, penalty_counts, Vec::new())?;
    let n_rho = label_layout.initial_rho.len();
    resolvability_rho_domain(specs, &label_layout, n_rho, options.rho_lower_bound)
}

/// Unit-weight Gram of the STACKED block parameter vector, `blkdiag(X_bᵀ X_b)`.
///
/// A joint penalty matrix is `(total_compiled, total_compiled)`: it acts on the
/// concatenation of every block's coefficients, in block order. The design that
/// matches that vector is the block-diagonal stacking of the per-block designs,
/// so its Gram is the block diagonal of the per-block Grams — the off-diagonal
/// blocks are structurally zero, because block `b`'s design columns multiply
/// only block `b`'s coefficients.
///
/// Returns `None` when a block's design cannot be densified to its declared
/// width, so the caller keeps the uniform bound rather than bounding ρ against a
/// mis-shaped curvature.
fn stacked_block_design_gram(specs: &[ParameterBlockSpec]) -> Option<Array2<f64>> {
    let total: usize = specs.iter().map(|spec| spec.design.ncols()).sum();
    if total == 0 {
        return None;
    }
    let mut gram = Array2::<f64>::zeros((total, total));
    let mut offset = 0usize;
    for spec in specs {
        let p = spec.design.ncols();
        if p == 0 {
            continue;
        }
        let x = spec.design.to_dense();
        if x.ncols() != p {
            return None;
        }
        let block = x.t().dot(&x);
        for i in 0..p {
            for j in 0..p {
                gram[(offset + i, offset + j)] = block[(i, j)];
            }
        }
        offset += p;
    }
    Some(gram)
}

/// Seed the outer search with the mode the *definition* of `θ̂(ρ)` names, rather
/// than with whatever mode the inner solver happens to reach from the caller's
/// coefficients (#2366).
///
/// # Why a definition is needed at all
///
/// The outer criterion is profiled: `V(ρ) = ℓ_p(θ̂(ρ), ρ)` with
/// `θ̂(ρ) ∈ argmin_θ ℓ_p(θ, ρ)`. `V` is a *function of ρ* only when that `argmin`
/// is single-valued, or when a selection rule fixes which element is meant. For
/// for a family whose complete coefficient objective is nonconvex — link-wiggle
/// (the warp basis is evaluated at the current index), transformation models
/// with an `I`-spline cone, constrained PIRLS, locscale with a nonlinear warp —
/// `argmin ℓ_p(·, ρ)` can be a set of disconnected modes. Without a selection rule,
/// `θ̂` is a functional of the solver's trajectory and of the persistent cache,
/// so `V` is not a function, and three things follow that this codebase has been
/// treating as separate defects:
///
/// * the same data and model fit differently depending on cache state (#2363);
/// * the envelope identity `dV/dρ = ∂ℓ_p/∂ρ|_θ̂` holds only along a branch that
///   is continuous in ρ, so evaluations that land on different branches produce
///   a gradient describing one branch and a value sequence walking another —
///   the objective↔gradient desync class (#2349, #1561, #2298);
/// * a gradient method cannot certify stationarity of an object that changes
///   under it, so `‖Pg‖` stalls at `O(branch gap / step)` instead of `→ 0`.
///
/// # The selection rule
///
/// `θ̂(ρ)` is defined as the endpoint of the continuation that starts at the
/// anchor `ρ_A` and follows the segment `ρ(t) = ρ_A + t·(ρ − ρ_A)`, `t: 0 → 1`.
/// The anchor is the MAXIMAL-smoothing ρ, the per-coordinate ceiling of the
/// derived [`resolvability_rho_domain`]: there every penalized term is
/// switched off to the gradient's resolution, collapsed onto its penalty nullspace,
/// the surviving low-dimensional problem is the parametric fit, and its mode
/// is unique — which is the one property the selection rule needs, since a
/// unique mode is what the caller's coefficients cannot influence.
///
/// Before #2812 the anchor was a hand ceiling tightened to an effective-df
/// floor, which answered a different question — how much df a term must
/// RETAIN — and #2608 made it a partial collapse for rank-deficient terms. A
/// partially collapsed term is still
/// nonconvex, so anchoring there would return branch selection to the seed.
///
/// The mathematical object is the limit of the exact continuation path, so the
/// discretization is refined — 1, 2, 4, … uniform steps — until the endpoint
/// stops moving. What "stops moving" means, and what it is measured against, is
/// derived in [`certify_refined_continuation`]: the endpoint sequence is
/// MODE-VALUED, not smoothly convergent, and both the yardstick and the stopping
/// rule follow from that.
///
/// # Typed termination
///
/// A corrector that does not converge, a ladder that exhausts its refinement
/// budget without the endpoint settling, or a path that reaches floating-point
/// resolution means the continuation does not name a mode. Those outcomes are
/// typed [`AnchoredContinuationRefusal`]s rather than an undifferentiated
/// `None`. Success carries an [`AnchoredContinuationCertificate`] that records
/// the refinement and the agreement which proved the endpoint invariant. The
/// production caller logs a refusal and keeps its existing seed, so declining a
/// continuation still never turns a fit that works today into a failure.

/// How many CONSECUTIVE refinements must name the same mode before the ladder
/// calls it the limit.
///
/// One agreement is provably not enough, and the counterexample is measured
/// rather than imagined. On the #2612 penguins stride-4 armed refit the ladder's
/// endpoint-criterion trail is
///
/// ```text
///   steps  2 -> 4    agree to 9.0e-7   <- and BOTH are on a mode the next
///   steps  4 -> 8    differ by 6.4e-2     refinement leaves
///   steps  8 -> 16   agree to 5.0e-7
/// ```
///
/// so a ladder that certified on the first agreement would have stopped at 4
/// steps and returned a mode the exact path does not reach. A dyadic sweep at
/// `2k` steps visits every waypoint of the `k`-step sweep and inserts one
/// midpoint between each pair, so an agreement says "inserting midpoints once
/// did not change the branch" and two consecutive agreements say it at two
/// levels.
///
/// There is no finite certificate that a mode-valued sequence has reached its
/// limit — this is an evidence standard, not a theorem, and it is set one level
/// above the measured failure. The count reached is recorded in the certificate
/// so that a future fixture which defeats it changes one number with its
/// evidence attached rather than a rule with none.
pub(crate) const REQUIRED_CONSECUTIVE_AGREEMENTS: usize = 2;

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct AnchoredContinuationCertificate {
    pub(crate) steps: usize,
    /// The state-space discrepancy (linear predictors, log-likelihood, penalty)
    /// at the certifying refinement. Reported as evidence; it is NOT the
    /// certifying quantity — see [`certify_refined_continuation`].
    pub(crate) endpoint_discrepancy: f64,
    pub(crate) inner_tolerance: f64,
    pub(crate) observed_contraction_factor: Option<f64>,
    /// Absolute agreement `|V_coarse − V_fine|` of the criterion the seed exists
    /// to make well defined, between this refinement's endpoint and the previous
    /// one's. This is what the certificate is taken on.
    pub(crate) criterion_agreement: f64,
    /// The resolution `criterion_agreement` was required to clear: the outer
    /// search's own criterion resolution `τ_stat = 1/(2n)`, in the criterion's
    /// own absolute units ([`continuation_criterion_resolution`]).
    pub(crate) criterion_resolution: f64,
    /// How many consecutive refinements agreed, at least
    /// [`REQUIRED_CONSECUTIVE_AGREEMENTS`].
    pub(crate) consecutive_agreements: usize,
}

pub(crate) struct CertifiedAnchoredContinuationSeed {
    pub(crate) warm_start: ConstrainedWarmStart,
    pub(crate) certificate: AnchoredContinuationCertificate,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum AnchoredContinuationRefusal {
    EndpointDimensionMismatch {
        anchor_dim: usize,
        target_dim: usize,
    },
    WaypointEvaluationFailed {
        steps: usize,
        waypoint_index: usize,
        reason: String,
    },
    WaypointNotCertified {
        steps: usize,
        waypoint_index: usize,
        inner_converged: bool,
        objective: f64,
    },
    EmptySweep {
        steps: usize,
    },
    EndpointBlockCountMismatch {
        steps: usize,
        coarser_blocks: usize,
        finer_blocks: usize,
    },
    EndpointBlockWidthMismatch {
        steps: usize,
        block_index: usize,
        coarser_width: usize,
        finer_width: usize,
    },
    EndpointCoordinateNotFinite {
        steps: usize,
        block_index: usize,
        coordinate_index: usize,
        coarser: f64,
        finer: f64,
    },
    InvalidInnerTolerance {
        tolerance: f64,
    },
    InvalidEndpointDiscrepancy {
        steps: usize,
        role: &'static str,
        discrepancy: f64,
    },
    /// The ladder spent its whole refinement budget without the endpoint
    /// settling on one mode. Carries the full trail, because the two shapes a
    /// non-settling ladder can have need different repairs and are opposites:
    /// a trail that alternates between `O(1)` and the corrector's floor is a
    /// path oscillating between branches, while one that sits just above the
    /// resolution throughout is a path whose criterion never resolves.
    RefinementBudgetExhausted {
        steps: usize,
        refinements: usize,
        max_refinements: usize,
        criterion_resolution: f64,
        /// `(steps, endpoint discrepancy, criterion agreement)` per refinement.
        trail: Vec<(usize, f64, f64)>,
    },
    StepCountOverflow {
        steps: usize,
    },
    PathResolutionExhausted {
        steps: usize,
        refined_steps: usize,
    },
    HomotopyMemberConstructionFailed {
        steps: usize,
        waypoint_index: usize,
        progress: f64,
        reason: String,
    },
    HomotopyMemberUnavailable {
        steps: usize,
        waypoint_index: usize,
        progress: f64,
    },
}

impl std::fmt::Display for AnchoredContinuationRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EndpointDimensionMismatch {
                anchor_dim,
                target_dim,
            } => write!(
                f,
                "anchor dimension {anchor_dim} differs from target dimension {target_dim}"
            ),
            Self::WaypointEvaluationFailed {
                steps,
                waypoint_index,
                reason,
            } => write!(
                f,
                "{steps}-step sweep failed at waypoint {waypoint_index}: {reason}"
            ),
            Self::WaypointNotCertified {
                steps,
                waypoint_index,
                inner_converged,
                objective,
            } => write!(
                f,
                "{steps}-step sweep waypoint {waypoint_index} was not a certified finite mode \
                 (inner_converged={inner_converged}, objective={objective})"
            ),
            Self::EmptySweep { steps } => {
                write!(f, "{steps}-step sweep produced no endpoint")
            }
            Self::EndpointBlockCountMismatch {
                steps,
                coarser_blocks,
                finer_blocks,
            } => write!(
                f,
                "{steps}-step endpoint has {finer_blocks} blocks but its coarser endpoint has \
                 {coarser_blocks}"
            ),
            Self::EndpointBlockWidthMismatch {
                steps,
                block_index,
                coarser_width,
                finer_width,
            } => write!(
                f,
                "{steps}-step endpoint block {block_index} has width {finer_width} but its \
                 coarser endpoint has width {coarser_width}"
            ),
            Self::EndpointCoordinateNotFinite {
                steps,
                block_index,
                coordinate_index,
                coarser,
                finer,
            } => write!(
                f,
                "{steps}-step endpoint comparison is non-finite at block {block_index}, \
                 coordinate {coordinate_index} (coarser={coarser}, finer={finer})"
            ),
            Self::InvalidInnerTolerance { tolerance } => {
                write!(f, "inner continuation tolerance is invalid ({tolerance})")
            }
            Self::InvalidEndpointDiscrepancy {
                steps,
                role,
                discrepancy,
            } => write!(
                f,
                "{steps}-step {role} endpoint discrepancy is invalid ({discrepancy})"
            ),
            Self::RefinementBudgetExhausted {
                steps,
                refinements,
                max_refinements,
                criterion_resolution,
                trail,
            } => write!(
                f,
                "the continuation endpoint had not settled on one mode after {refinements} of \
                 {max_refinements} refinement(s), the last at {steps} steps: no \
                 {REQUIRED_CONSECUTIVE_AGREEMENTS} consecutive refinements agreed on the \
                 criterion to within its resolution {criterion_resolution:.6e}. Trail \
                 (steps, endpoint discrepancy, criterion agreement): {}",
                trail
                    .iter()
                    .map(|(steps, discrepancy, agreement)| format!(
                        "({steps}, {discrepancy:.6e}, {agreement:.6e})"
                    ))
                    .collect::<Vec<_>>()
                    .join(" "),
            ),
            Self::StepCountOverflow { steps } => {
                write!(
                    f,
                    "doubling the {steps}-step refinement would overflow usize"
                )
            }
            Self::PathResolutionExhausted {
                steps,
                refined_steps,
            } => write!(
                f,
                "endpoint still moves at {steps} steps, but {refined_steps} steps are below the \
                 continuation path's floating-point resolution"
            ),
            Self::HomotopyMemberConstructionFailed {
                steps,
                waypoint_index,
                progress,
                reason,
            } => write!(
                f,
                "{steps}-step coefficient-objective homotopy failed to construct waypoint \
                 {waypoint_index} at progress {progress:.17}: {reason}"
            ),
            Self::HomotopyMemberUnavailable {
                steps,
                waypoint_index,
                progress,
            } => write!(
                f,
                "{steps}-step coefficient-objective homotopy omitted waypoint {waypoint_index} \
                 at progress {progress:.17} after declaring an anchor"
            ),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum ContinuationRefinement {
    Certified(AnchoredContinuationCertificate),
    Refine,
}

/// Everything one refinement of the ladder knows about itself.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ContinuationRefinementReading {
    pub(crate) steps: usize,
    /// State-space distance between this endpoint and the coarser one.
    pub(crate) discrepancy: f64,
    /// The same for the previous refinement, if there was one.
    pub(crate) previous_discrepancy: Option<f64>,
    /// Absolute distance between the two endpoints' criterion values.
    pub(crate) criterion_agreement: f64,
    /// How many consecutive refinements — INCLUDING this one — agreed.
    pub(crate) consecutive_agreements: usize,
}

/// The verdict on one refinement, given the resolutions it is judged against.
///
/// The certifying quantity is `criterion_agreement`, not `discrepancy`. Both are
/// carried, because the certificate reports both.
pub(crate) fn continuation_refinement_decision(
    reading: ContinuationRefinementReading,
    inner_tolerance: f64,
    criterion_resolution: f64,
) -> Result<ContinuationRefinement, AnchoredContinuationRefusal> {
    let ContinuationRefinementReading {
        steps,
        discrepancy,
        previous_discrepancy,
        criterion_agreement,
        consecutive_agreements,
    } = reading;
    if !inner_tolerance.is_finite() || inner_tolerance < 0.0 {
        return Err(AnchoredContinuationRefusal::InvalidInnerTolerance {
            tolerance: inner_tolerance,
        });
    }
    if !criterion_resolution.is_finite() || criterion_resolution < 0.0 {
        return Err(AnchoredContinuationRefusal::InvalidInnerTolerance {
            tolerance: criterion_resolution,
        });
    }
    if !discrepancy.is_finite() || discrepancy < 0.0 {
        return Err(AnchoredContinuationRefusal::InvalidEndpointDiscrepancy {
            steps,
            role: "current",
            discrepancy,
        });
    }
    if !criterion_agreement.is_finite() || criterion_agreement < 0.0 {
        return Err(AnchoredContinuationRefusal::InvalidEndpointDiscrepancy {
            steps,
            role: "criterion",
            discrepancy: criterion_agreement,
        });
    }
    let observed_contraction_factor = match previous_discrepancy {
        Some(previous) => {
            if !previous.is_finite() || previous < 0.0 {
                return Err(AnchoredContinuationRefusal::InvalidEndpointDiscrepancy {
                    steps,
                    role: "previous",
                    discrepancy: previous,
                });
            }
            Some(if previous == 0.0 {
                if discrepancy == 0.0 {
                    0.0
                } else {
                    f64::INFINITY
                }
            } else {
                discrepancy / previous
            })
        }
        None => None,
    };
    if consecutive_agreements >= REQUIRED_CONSECUTIVE_AGREEMENTS {
        return Ok(ContinuationRefinement::Certified(
            AnchoredContinuationCertificate {
                steps,
                endpoint_discrepancy: discrepancy,
                inner_tolerance,
                observed_contraction_factor,
                criterion_agreement,
                criterion_resolution,
                consecutive_agreements,
            },
        ));
    }
    Ok(ContinuationRefinement::Refine)
}

/// The record a declined #2661 continuation leaves on the fit: the mode is the
/// one the caller's seed reached, for the reason the continuation refused.
pub(crate) fn declined_continuation_selection(
    refusal: &AnchoredContinuationRefusal,
) -> gam_solve::model_types::CoefficientModeSelection {
    gam_solve::model_types::CoefficientModeSelection::SeedSelected {
        reason: refusal.to_string(),
    }
}

pub(crate) fn anchored_continuation_seed<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    layout: &PenaltyLabelLayout,
    rho_prior: &gam_problem::RhoPrior,
    rho_anchor: &Array1<f64>,
    rho_target: &Array1<f64>,
) -> Result<CertifiedAnchoredContinuationSeed, AnchoredContinuationRefusal> {
    if rho_anchor.len() != rho_target.len() {
        return Err(AnchoredContinuationRefusal::EndpointDimensionMismatch {
            anchor_dim: rho_anchor.len(),
            target_dim: rho_target.len(),
        });
    }
    let path = ContinuationPath {
        family,
        specs,
        options,
        layout,
        rho_prior,
        rho_anchor,
        rho_target,
        anchor_mode: std::cell::OnceCell::new(),
    };
    certify_refined_continuation(&path, options, false)
}

/// One sweep's endpoint, together with the value of the criterion the seed
/// exists to make well defined, evaluated at it.
///
/// The pair travels together because the ladder judges endpoints by the
/// criterion and reports them by their state; separating them is how one of them
/// gets compared at the wrong ρ.
pub(crate) struct SweptEndpoint {
    pub(crate) warm_start: ConstrainedWarmStart,
    pub(crate) criterion_value: f64,
}

pub(crate) trait RefinedContinuationPath {
    fn sweep(&self, steps: usize) -> Result<SweptEndpoint, AnchoredContinuationRefusal>;
    fn resolves_steps(&self, refined_steps: usize) -> bool;
    fn endpoint_discrepancy(
        &self,
        steps: usize,
        coarser: &ConstrainedWarmStart,
        finer: &ConstrainedWarmStart,
    ) -> Result<f64, AnchoredContinuationRefusal>;
    /// What this path is a continuation IN, for the refinement trail below.
    fn label(&self) -> &'static str;
    /// The number of observations the criterion `V(ρ)` sums over — the same
    /// count the outer search declares as its problem size
    /// ([`criterion_observation_count`]).
    fn observation_count(&self) -> usize;

    /// How many dyadic refinements THIS path may be spent on.
    ///
    /// The default is [`continuation_refinement_budget`], the corrector budget every real
    /// path is priced by, and every production path takes it. It is a property of the path
    /// rather than a constant read at the loop because what it bounds is the path's own
    /// correctors: a path that runs none is not priced by a corrector budget, and a
    /// scripted witness runs none (gam#2612).
    ///
    /// `ecfd2c33ee` gave the #2612 witness its depth by passing `outer_max_iter` to the
    /// then-parameterized budget; `c21ae3add1` made the budget parameterless and the
    /// witness lost the only knob it had. This is that knob, in the place the quantity
    /// belongs, and it leaves [`CONTINUATION_SEED_CORRECTOR_BUDGET`] alone.
    fn refinement_budget(&self) -> usize {
        continuation_refinement_budget()
    }
}

/// The number of observations the custom-family criterion sums over: the row
/// count of the first block's design, which every block shares. The outer search
/// declares this as its problem size and the continuation ladder reads its
/// resolution from it, so both take it from here.
pub(crate) fn criterion_observation_count(specs: &[ParameterBlockSpec]) -> usize {
    specs.first().map_or(0, |spec| spec.design.nrows())
}

/// The resolution two continuation endpoints' criterion values must agree to:
/// the outer search's own criterion resolution `τ_stat = 1/(2n)` in the
/// criterion's absolute units (#2954, #4053).
///
/// The seed exists so that `V(ρ) = ℓ_p(θ̂(ρ), ρ)` is a function of ρ; the search
/// that consumes it reads `V` to `τ_stat` and no finer — a decrease below
/// `τ_stat` moves no reported quantity by more than the `n^{-1/2}` sampling
/// error the inference built on the optimum already carries (the derivation is
/// on `OuterProblemSize::statistical_resolution` in the outer optimizer). Two
/// endpoints closer than that are therefore the same seed for every purpose the
/// caller has. It is absolute rather than relative for the same reason the
/// outer's is: it does not move with an additive constant in `V`.
///
/// `0.0` when the criterion declares no observations: nothing is then waived as
/// unresolvable, and only bitwise-equal criterion values agree.
pub(crate) fn continuation_criterion_resolution(observation_count: usize) -> f64 {
    if observation_count == 0 {
        0.0
    } else {
        0.5 / observation_count as f64
    }
}

/// Absolute distance between two criterion values, in the criterion's own units
/// — the units its resolution [`continuation_criterion_resolution`] is in.
fn criterion_agreement(coarser: f64, finer: f64) -> f64 {
    if !coarser.is_finite() || !finer.is_finite() {
        return f64::INFINITY;
    }
    (coarser - finer).abs()
}

/// How many dyadic refinements the ladder may spend: the default every real path takes,
/// through [`RefinedContinuationPath::refinement_budget`].
///
/// A path that runs no correctors is not priced by a corrector budget and declares its own
/// depth there instead; every production path runs them and takes this one (gam#2612).
///
/// #2661 established the requirement this answers: accepting arbitrarily slow
/// progress makes the loop operationally unbounded, and each refinement DOUBLES
/// the number of full corrector solves. That is a statement about a resource, so
/// it is bounded as one rather than smuggled into a convergence ratio (which is
/// what it was, and which #2612 measured cannot read this ladder — see
/// [`certify_refined_continuation`]).
///
/// The bound is derived, not chosen: **the seed may not cost more correctors
/// than the fit is willing to spend seeding itself.** A ladder through `D`
/// refinements runs `1 + 2 + 4 + … + 2^D = 2^{D+1} − 1` correctors, so
/// `2^{D+1} ≤ CONTINUATION_SEED_CORRECTOR_BUDGET`, i.e.
/// `D = ⌊log₂(CONTINUATION_SEED_CORRECTOR_BUDGET)⌋ − 1`.
///
/// # Why the budget is declared here and not read off the outer search
///
/// This used to read `outer_max_iter`, on the argument that the outer search is
/// allowed that many iterations each paying at least one corrector. That was
/// sound only while the outer search was bounded by a count. It no longer is:
/// #2817 replaced the count with progress certificates on every route, and
/// `DEFAULT_CUSTOM_FAMILY_OUTER_MAX_ITER` is now the engine's unbounded value.
/// Read through the old expression that yields `D = 62` — a ladder of `2^63`
/// correctors, which is the operationally unbounded loop #2661 closed, reopened
/// by a change to an unrelated stop.
///
/// The two bounds answer different questions and are now stated separately: the
/// outer search terminates on measured progress, and the seed ladder terminates
/// on a resource it declares. A resource cap is the right shape for this one
/// because the endpoint sequence is MODE-VALUED — refining does not shrink an
/// error, it changes which mode the path arrives at (see
/// [`certify_refined_continuation`]) — so there is no error law from which a
/// depth could be derived, and #2612 measured that no convergence ratio reads
/// this ladder.
pub(crate) fn continuation_refinement_budget() -> usize {
    let from_corrector_budget = usize::BITS
        .saturating_sub(CONTINUATION_SEED_CORRECTOR_BUDGET.leading_zeros())
        .saturating_sub(2) as usize;
    from_corrector_budget.max(REQUIRED_CONSECUTIVE_AGREEMENTS + 1)
}

/// The corrector solves the #2661 continuation seed may spend, as a resource.
///
/// `32` is what the retired coupling to `outer_max_iter` allowed at the shipped
/// default: `outer_max_iter = 60` gave `D = ⌊log₂60⌋ − 1 = 4`, a ladder of
/// `2^5 − 1 = 31` correctors. Declaring `32` holds the ladder's depth at that
/// same `D = 4`, so removing the outer count moves the outer search and nothing
/// else. Any change to the seed's depth is then a change to this number, argued
/// on the seed's own cost, rather than a side effect of the outer stop.
pub(crate) const CONTINUATION_SEED_CORRECTOR_BUDGET: usize = 32;

/// Refine the continuation's discretization until its endpoint settles on one
/// mode, and certify that it did.
///
/// # The endpoint sequence is MODE-VALUED, and everything here follows from it
///
/// Every sweep's LAST waypoint corrects at the target family and the target ρ,
/// to the inner solver's own KKT tolerance. So each endpoint is an *exact* mode
/// of the *same* function — not a discretization-perturbed approximation of one.
/// Refining the path does not shrink an error; it changes WHICH mode the path
/// arrives at. The measured trail on the #2612 penguins stride-4 armed refit
/// says exactly that:
///
/// ```text
///   steps  1 -> 2    endpoint discrepancy 1.521120e0
///   steps  2 -> 4                         3.328619e-5
///   steps  4 -> 8                         1.695145e0
///   steps  8 -> 16                        5.413481e-5
/// ```
///
/// Two values, four orders apart, alternating: `O(1)` when the two sweeps land
/// on different modes, `O(5e-5)` — the corrector's own reproducibility — when
/// they land on the same one. There is no `O(hᑫ)` decay to observe.
///
/// ## Consequence 1: the contraction premise cannot read this ladder
///
/// `d_k ≤ ½ d_{k−1}` is the signature of a smoothly convergent discretization.
/// On the trail above it fires at `steps = 8` — the FIRST refinement that
/// actually tracks the branch — using as its baseline the `3.328619e-5`
/// agreement of two coarse sweeps that had both jumped to the same wrong mode.
/// The premise is retained only as reported evidence
/// ([`AnchoredContinuationCertificate::observed_contraction_factor`]).
///
/// ## Consequence 2: one agreement is not evidence of a limit
///
/// The `2 → 4` agreement above is a full agreement on a mode the next refinement
/// leaves. [`REQUIRED_CONSECUTIVE_AGREEMENTS`] carries that reasoning.
///
/// ## Consequence 3: the yardstick has to be the criterion, not the coefficients
///
/// The old bar compared a relative sup-norm over linear predictors against
/// `options.inner_tol` — a KKT-RESIDUAL tolerance. Those are different
/// quantities, and on this fixture the mismatch is fatal rather than cosmetic:
/// two sweeps reaching the SAME mode differ by `3.3e-5` and `5.4e-5` in that
/// norm against a `1e-5` bar, so "the same mode, reached twice" could not be
/// certified at any refinement depth. The reason is physical: the armed mode is
/// nearly flat in one direction (`λ_min ≈ 4.7e-7` on this fixture), so `β̂` is
/// poorly determined by a KKT residual while the criterion built from it is
/// well determined — the same two endpoints agree to `5.0e-7` in the criterion.
///
/// And the criterion is what the seed exists for. `V(ρ) = ℓ_p(θ̂(ρ), ρ)` is a
/// function of ρ only once a selection rule fixes `θ̂`; the rule is this
/// continuation; so two endpoints that the criterion cannot tell apart are the
/// same seed for every purpose the caller has. The bar is therefore the outer
/// search's own criterion resolution `τ_stat = 1/(2n)`, in the criterion's own
/// units ([`continuation_criterion_resolution`]).
///
/// The state discrepancy is still computed and still reported — it is what makes
/// a branch change visible in the trail — it simply is not the verdict.
pub(crate) fn certify_refined_continuation<P: RefinedContinuationPath>(
    path: &P,
    options: &BlockwiseFitOptions,
    refine_uncertified_waypoints: bool,
) -> Result<CertifiedAnchoredContinuationSeed, AnchoredContinuationRefusal> {
    let inner_tolerance = options.inner_tol;
    // The outer search's own criterion resolution: two criterion values closer
    // than this are values the search that consumes them cannot separate.
    let criterion_resolution = continuation_criterion_resolution(path.observation_count());
    let max_refinements = path.refinement_budget();
    let mut coarser: Option<SweptEndpoint> = None;
    let mut previous_discrepancy: Option<f64> = None;
    let mut consecutive_agreements = 0usize;
    let mut refinements = 0usize;
    let mut trail: Vec<(usize, f64, f64)> = Vec::new();
    let mut steps = 1usize;
    loop {
        let endpoint = match path.sweep(steps) {
            Ok(endpoint) => endpoint,
            Err(
                refusal @ AnchoredContinuationRefusal::WaypointNotCertified {
                    waypoint_index, ..
                },
            ) if refine_uncertified_waypoints && waypoint_index > 0 => {
                let refined = steps
                    .checked_mul(2)
                    .ok_or(AnchoredContinuationRefusal::StepCountOverflow { steps })?;
                if !path.resolves_steps(refined) {
                    return Err(refusal);
                }
                // Charged against the same budget as a comparison refinement:
                // it doubles the same corrector count, so exempting it would
                // reopen the unbounded loop by another door.
                if refinements >= max_refinements {
                    return Err(AnchoredContinuationRefusal::RefinementBudgetExhausted {
                        steps,
                        refinements,
                        max_refinements,
                        criterion_resolution,
                        trail,
                    });
                }
                refinements += 1;
                log::debug!(
                    "[OUTER] {} continuation refining {steps}→{refined} steps after waypoint \
                     {waypoint_index} did not certify",
                    path.label(),
                );
                steps = refined;
                continue;
            }
            Err(refusal) => return Err(refusal),
        };
        if let Some(previous) = coarser.as_ref() {
            let discrepancy =
                path.endpoint_discrepancy(steps, &previous.warm_start, &endpoint.warm_start)?;
            let agreement =
                criterion_agreement(previous.criterion_value, endpoint.criterion_value);
            if agreement <= criterion_resolution {
                consecutive_agreements += 1;
            } else {
                consecutive_agreements = 0;
            }
            trail.push((steps, discrepancy, agreement));
            // The refinement TRAIL, not just the pair the verdict is taken on.
            // A mode-valued ladder's discrepancy sequence alternates between two
            // scales; printing one ratio out of it reads as a convergence rate
            // and is not one.
            log::debug!(
                "[OUTER] {} continuation refinement: steps={steps} discrepancy={discrepancy:.6e} \
                 previous={} criterion={:.9e} -> {:.9e} (agreement={agreement:.6e} vs resolution \
                 {criterion_resolution:.6e}, consecutive={consecutive_agreements}/{}) \
                 inner_tolerance={inner_tolerance:.6e}",
                path.label(),
                previous_discrepancy
                    .map(|value| format!("{value:.6e}"))
                    .unwrap_or_else(|| "none".to_string()),
                previous.criterion_value,
                endpoint.criterion_value,
                REQUIRED_CONSECUTIVE_AGREEMENTS,
            );
            match continuation_refinement_decision(
                ContinuationRefinementReading {
                    steps,
                    discrepancy,
                    previous_discrepancy,
                    criterion_agreement: agreement,
                    consecutive_agreements,
                },
                inner_tolerance,
                criterion_resolution,
            )? {
                ContinuationRefinement::Certified(certificate) => {
                    return Ok(CertifiedAnchoredContinuationSeed {
                        warm_start: endpoint.warm_start,
                        certificate,
                    });
                }
                ContinuationRefinement::Refine => {}
            }
            previous_discrepancy = Some(discrepancy);
        }
        let refined = steps
            .checked_mul(2)
            .ok_or(AnchoredContinuationRefusal::StepCountOverflow { steps })?;
        if !path.resolves_steps(refined) {
            return Err(AnchoredContinuationRefusal::PathResolutionExhausted {
                steps,
                refined_steps: refined,
            });
        }
        // `refinements` counts refinements PERFORMED, so the check comes before
        // the increment and the refusal reports what was actually spent.
        if refinements >= max_refinements {
            return Err(AnchoredContinuationRefusal::RefinementBudgetExhausted {
                steps,
                refinements,
                max_refinements,
                criterion_resolution,
                trail,
            });
        }
        refinements += 1;
        coarser = Some(endpoint);
        steps = refined;
    }
}

/// The segment in ρ that the continuation follows, together with everything
/// needed to solve at a point on it.
///
/// This exists so a sweep is `path.sweep(steps)` rather than an eight-argument
/// call: the seven parts are one object — a path — not seven independent knobs,
/// and naming it that way keeps the endpoints from being transposed.
struct ContinuationPath<'a, F> {
    family: &'a F,
    specs: &'a [ParameterBlockSpec],
    options: &'a BlockwiseFitOptions,
    layout: &'a PenaltyLabelLayout,
    rho_prior: &'a gam_problem::RhoPrior,
    rho_anchor: &'a Array1<f64>,
    rho_target: &'a Array1<f64>,
    /// The anchor waypoint's corrected mode, once a sweep has solved it.
    anchor_mode: std::cell::OnceCell<AnchorWaypointMode>,
}

/// The corrected mode at the continuation's anchor, kept for the ladder's
/// later sweeps (gam#2928).
///
/// Every sweep's first corrector solves the inner problem at `ρ_A` from the
/// caller's coefficients, and the mode there is unique by construction (see
/// [`ContinuationPath::sweep`]). Each refinement therefore repeated one
/// deterministic computation on the same inputs: 3 of a 4-step ladder's 13
/// inner solves, 21 s of a 125 s fit at n = 300,000. The ladder now solves it
/// once. Every later waypoint is still corrected afresh in each refinement, so
/// the refinements stay independent wherever a branch can be chosen.
///
/// The solve reads the family, the options, the layout, `ρ_A` and the specs,
/// whose `initial_beta` are the caller's coefficients it starts from (a cold
/// start, `buildblock_states`). Every one of them is a shared borrow of the
/// path and cannot change under it. The mode is still keyed by `ρ_A`'s bits,
/// so an anchor that does not match them is solved, never read.
pub(crate) struct AnchorWaypointMode {
    rho_bits: Vec<u64>,
    mode: ConstrainedWarmStart,
}

impl AnchorWaypointMode {
    pub(crate) fn new(rho: &Array1<f64>, mode: ConstrainedWarmStart) -> Self {
        Self {
            rho_bits: rho.iter().map(|value| value.to_bits()).collect(),
            mode,
        }
    }

    /// The kept mode, only for the anchor it was solved at.
    pub(crate) fn at(&self, rho: &Array1<f64>) -> Option<&ConstrainedWarmStart> {
        (self.rho_bits.len() == rho.len()
            && self
                .rho_bits
                .iter()
                .zip(rho.iter())
                .all(|(&bits, value)| bits == value.to_bits()))
        .then_some(&self.mode)
    }
}

impl<F: CustomFamily + Clone + Send + Sync + 'static> ContinuationPath<'_, F> {
    /// The corrected mode at `ρ_A` from the caller's coefficients: solved by
    /// the first sweep, read by the rest.
    fn anchor_waypoint_mode(
        &self,
        steps: usize,
    ) -> Result<ConstrainedWarmStart, AnchoredContinuationRefusal> {
        if let Some(mode) = self
            .anchor_mode
            .get()
            .and_then(|kept| kept.at(self.rho_anchor))
        {
            return Ok(mode.clone());
        }
        let (_, warm_start) = correct_labeled_coefficient_mode(
            self.family,
            self.specs,
            self.options,
            self.layout,
            self.rho_anchor,
            None,
        )
        .map_err(
            |error| AnchoredContinuationRefusal::WaypointEvaluationFailed {
                steps,
                waypoint_index: 0,
                reason: error.to_string(),
            },
        )?;
        self.anchor_mode
            .get_or_init(|| AnchorWaypointMode::new(self.rho_anchor, warm_start.clone()));
        Ok(warm_start)
    }
}

impl<F: CustomFamily + Clone + Send + Sync + 'static> RefinedContinuationPath
    for ContinuationPath<'_, F>
{
    /// One continuation sweep at a fixed discretization: solve the inner problem
    /// at each waypoint, carrying the previous mode forward as the predictor.
    ///
    /// The sweep starts AT the anchor (`step == 0`). That first solve is the one
    /// that makes the whole construction well defined: it is the only corrector
    /// that runs from the caller's coefficients, and at the anchor every
    /// penalized term sits on its penalty nullspace, so the surviving problem
    /// has a single mode and the caller's seed cannot select anything. Every
    /// later waypoint is warm-started from the previous one, so the branch is
    /// carried forward rather than rediscovered. Because that first solve is the
    /// same computation in every sweep, it runs once per ladder
    /// ([`AnchorWaypointMode`]).
    ///
    /// The final waypoint uses `rho_target` verbatim rather than the
    /// reconstructed `ρ_A + 1·(ρ − ρ_A)`: the endpoint must be the mode *at the
    /// requested ρ* bitwise, because everything downstream binds the mode and
    /// its ρ as one identity.
    fn sweep(&self, steps: usize) -> Result<SweptEndpoint, AnchoredContinuationRefusal> {
        let mut carried: Option<ConstrainedWarmStart> = None;
        for step in 0..=steps {
            if step == 0 && step < steps {
                carried = Some(self.anchor_waypoint_mode(steps)?);
                continue;
            }
            let waypoint = if step == steps {
                self.rho_target.clone()
            } else {
                let t = step as f64 / steps as f64;
                Array1::from_shape_fn(self.rho_target.len(), |j| {
                    self.rho_anchor[j] + t * (self.rho_target[j] - self.rho_anchor[j])
                })
            };
            let (inner, warm_start) = correct_labeled_coefficient_mode(
                self.family,
                self.specs,
                self.options,
                self.layout,
                &waypoint,
                carried.as_ref(),
            )
            .map_err(|error| {
                AnchoredContinuationRefusal::WaypointEvaluationFailed {
                    steps,
                    waypoint_index: step,
                    reason: error.to_string(),
                }
            })?;
            if step < steps {
                carried = Some(warm_start);
                continue;
            }
            let eval = outerobjective_from_coefficient_mode_labeled(
                self.family,
                self.specs,
                self.options,
                self.layout,
                &waypoint,
                self.rho_prior,
                inner,
                EvalMode::ValueOnly,
            )
            .map_err(|error| {
                AnchoredContinuationRefusal::WaypointEvaluationFailed {
                    steps,
                    waypoint_index: step,
                    reason: error.to_string(),
                }
            })?;
            if !eval.inner_converged || !eval.objective.is_finite() {
                return Err(AnchoredContinuationRefusal::WaypointNotCertified {
                    steps,
                    waypoint_index: step,
                    inner_converged: eval.inner_converged,
                    objective: eval.objective,
                });
            }
            return Ok(SweptEndpoint {
                warm_start: eval.warm_start,
                criterion_value: eval.objective,
            });
        }
        Err(AnchoredContinuationRefusal::EmptySweep { steps })
    }

    fn resolves_steps(&self, refined_steps: usize) -> bool {
        continuation_path_resolves_steps(self.rho_anchor, self.rho_target, refined_steps)
    }

    fn endpoint_discrepancy(
        &self,
        steps: usize,
        coarser: &ConstrainedWarmStart,
        finer: &ConstrainedWarmStart,
    ) -> Result<f64, AnchoredContinuationRefusal> {
        continuation_endpoint_discrepancy(steps, coarser, finer)
    }

    fn label(&self) -> &'static str {
        "#2661 anchored"
    }

    fn observation_count(&self) -> usize {
        criterion_observation_count(self.specs)
    }
}

/// Follow a family-declared coefficient-objective homotopy at one fixed `ρ`.
///
/// The zero member must have a uniquely selected coefficient mode; each
/// waypoint is then corrected exactly and carried into the next member. The
/// target waypoint always uses `family` itself, so the seed is bitwise attached
/// to the production objective rather than to a reconstructed approximation at
/// progress one.
pub(crate) fn coefficient_objective_homotopy_seed<
    F: CustomFamily + Clone + Send + Sync + 'static,
>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    layout: &PenaltyLabelLayout,
    rho_prior: &gam_problem::RhoPrior,
    rho: &Array1<f64>,
) -> Result<Option<CertifiedAnchoredContinuationSeed>, AnchoredContinuationRefusal> {
    match family.coefficient_mode_homotopy_member(0.0) {
        Ok(Some(_)) => {}
        Ok(None) => return Ok(None),
        Err(reason) => {
            return Err(
                AnchoredContinuationRefusal::HomotopyMemberConstructionFailed {
                    steps: 0,
                    waypoint_index: 0,
                    progress: 0.0,
                    reason,
                },
            );
        }
    }
    let path = CoefficientObjectiveHomotopyPath {
        family,
        specs,
        options,
        layout,
        rho_prior,
        rho,
        zero_member: std::cell::OnceCell::new(),
    };
    certify_refined_continuation(&path, options, true).map(Some)
}

struct CoefficientObjectiveHomotopyPath<'a, F> {
    family: &'a F,
    specs: &'a [ParameterBlockSpec],
    options: &'a BlockwiseFitOptions,
    layout: &'a PenaltyLabelLayout,
    rho_prior: &'a gam_problem::RhoPrior,
    rho: &'a Array1<f64>,
    /// The zero member's corrected mode, once a sweep has solved it.
    zero_member: std::cell::OnceCell<HomotopyZeroMemberWaypoint>,
}

/// The corrected mode at the homotopy's zero member, kept for the ladder's later
/// sweeps (gam#2661), with the values its trail line reports.
///
/// This is the sibling of [`AnchorWaypointMode`], for the sibling ladder, and it
/// exists for the identical reason. Every sweep's step 0 corrects the SAME family
/// member — [`CustomFamily::coefficient_mode_homotopy_member`] at progress `0.0` —
/// at the SAME `ρ`, from the SAME cold start, because step 0 carries no predecessor.
/// Those are all the inputs the solve reads, and every one of them is a shared borrow
/// of the path or a constant, so each refinement repeated one deterministic
/// computation. A ladder that spends its whole budget repeats it five times.
///
/// Uniqueness is not what makes this safe, although the contract supplies it
/// (`coefficient_mode_homotopy_member`'s zero member "must have a uniquely selected
/// coefficient mode"). Determinism on identical inputs is: the kept mode is the one
/// a re-solve would return, bit for bit. Every LATER waypoint is still corrected
/// afresh in each refinement, so the refinements stay independent wherever a branch
/// can be chosen — which is what the ladder's agreement test is about.
///
/// The mode is keyed by `ρ`'s bits through [`AnchorWaypointMode`], so a path at a `ρ`
/// that does not match them solves rather than reads.
struct HomotopyZeroMemberWaypoint {
    mode: AnchorWaypointMode,
    log_likelihood: f64,
    penalty_value: f64,
    cycles: usize,
    converged: bool,
}

impl<F: CustomFamily + Clone + Send + Sync + 'static> CoefficientObjectiveHomotopyPath<'_, F> {
    /// The zero member's corrected mode at `ρ`: solved by the first sweep, read by the
    /// rest, with the trail line reported either way so the per-waypoint trail reads the
    /// same on every sweep.
    fn zero_member_waypoint(
        &self,
        steps: usize,
    ) -> Result<ConstrainedWarmStart, AnchoredContinuationRefusal> {
        let kept = self.zero_member.get().and_then(|kept| {
            kept.mode.at(self.rho).map(|mode| HomotopyZeroMemberTrail {
                warm_start: mode.clone(),
                log_likelihood: kept.log_likelihood,
                penalty_value: kept.penalty_value,
                cycles: kept.cycles,
                converged: kept.converged,
            })
        });
        let solved = match kept {
            Some(kept) => kept,
            None => {
                let member = self
                    .family
                    .coefficient_mode_homotopy_member(0.0)
                    .map_err(|reason| {
                        AnchoredContinuationRefusal::HomotopyMemberConstructionFailed {
                            steps,
                            waypoint_index: 0,
                            progress: 0.0,
                            reason,
                        }
                    })?
                    .ok_or(AnchoredContinuationRefusal::HomotopyMemberUnavailable {
                        steps,
                        waypoint_index: 0,
                        progress: 0.0,
                    })?;
                let (inner, warm_start) = correct_labeled_coefficient_mode(
                    &member,
                    self.specs,
                    self.options,
                    self.layout,
                    self.rho,
                    None,
                )
                .map_err(|error| {
                    AnchoredContinuationRefusal::WaypointEvaluationFailed {
                        steps,
                        waypoint_index: 0,
                        reason: error.to_string(),
                    }
                })?;
                let solved = HomotopyZeroMemberTrail {
                    warm_start,
                    log_likelihood: inner.log_likelihood,
                    penalty_value: inner.penalty_value,
                    cycles: inner.cycles,
                    converged: inner.converged,
                };
                // The solve above is what this sweep returns, whether or not it is the
                // one that gets published: a cell already holding a mode keeps it, and
                // this path's `ρ` is one immutable borrow for the path's whole life, so
                // a filled cell that did not answer above cannot arise here.
                if self
                    .zero_member
                    .set(HomotopyZeroMemberWaypoint {
                        mode: AnchorWaypointMode::new(self.rho, solved.warm_start.clone()),
                        log_likelihood: solved.log_likelihood,
                        penalty_value: solved.penalty_value,
                        cycles: solved.cycles,
                        converged: solved.converged,
                    })
                    .is_err()
                {
                    log::trace!(
                        "[2661] the homotopy ladder's zero member was already published for \
                         another rho; this sweep uses the mode it solved"
                    );
                }
                solved
            }
        };
        log::debug!(
            "[OUTER] coefficient-objective homotopy: steps={steps} waypoint=0 \
             progress=0.000000 inner_merit={:.9e} |eta|inf={:.6e} \
             inner(loglik={} penalty={} cycles={} converged={}) \
             (zero member, solved once per ladder)",
            -solved.log_likelihood + solved.penalty_value,
            waypoint_eta_sup_norm(self.specs, &solved.warm_start),
            solved.log_likelihood,
            solved.penalty_value,
            solved.cycles,
            solved.converged,
        );
        Ok(solved.warm_start)
    }
}

/// One zero-member waypoint's mode and the values its trail line reports, as the sweep
/// returns them whether it solved them or read them.
struct HomotopyZeroMemberTrail {
    warm_start: ConstrainedWarmStart,
    log_likelihood: f64,
    penalty_value: f64,
    cycles: usize,
    converged: bool,
}

impl<F: CustomFamily + Clone + Send + Sync + 'static> RefinedContinuationPath
    for CoefficientObjectiveHomotopyPath<'_, F>
{
    fn sweep(&self, steps: usize) -> Result<SweptEndpoint, AnchoredContinuationRefusal> {
        let mut carried: Option<ConstrainedWarmStart> = None;
        for step in 0..=steps {
            let progress = step as f64 / steps as f64;
            // Step 0 corrects the zero member at `ρ` from a cold start, the same
            // computation in every sweep, so it runs once per ladder
            // ([`HomotopyZeroMemberWaypoint`]). It is always interior: the ladder starts
            // at `steps = 1` and doubles, so `0 < steps` on every sweep.
            if step == 0 && step < steps {
                carried = Some(self.zero_member_waypoint(steps)?);
                continue;
            }
            let member = if step == steps {
                self.family.clone()
            } else {
                self.family
                    .coefficient_mode_homotopy_member(progress)
                    .map_err(|reason| {
                        AnchoredContinuationRefusal::HomotopyMemberConstructionFailed {
                            steps,
                            waypoint_index: step,
                            progress,
                            reason,
                        }
                    })?
                    .ok_or(AnchoredContinuationRefusal::HomotopyMemberUnavailable {
                        steps,
                        waypoint_index: step,
                        progress,
                    })?
            };
            let (inner, warm_start) = correct_labeled_coefficient_mode(
                &member,
                self.specs,
                self.options,
                self.layout,
                self.rho,
                carried.as_ref(),
            )
            .map_err(|error| {
                AnchoredContinuationRefusal::WaypointEvaluationFailed {
                    steps,
                    waypoint_index: step,
                    reason: error.to_string(),
                }
            })?;
            // The per-waypoint trail. The endpoint discrepancy compares two
            // sweeps at their LAST waypoint only, so a path that changed branch
            // partway is indistinguishable from one that landed differently by
            // accumulation. `|eta|inf` is the coordinate the discrepancy is
            // taken in, so the two readings are the same instrument.
            log::debug!(
                "[OUTER] coefficient-objective homotopy: steps={steps} waypoint={step} \
                 progress={progress:.6} inner_merit={:.9e} |eta|inf={:.6e} \
                 inner(loglik={} penalty={} cycles={} converged={})",
                -inner.log_likelihood + inner.penalty_value,
                waypoint_eta_sup_norm(self.specs, &warm_start),
                inner.log_likelihood,
                inner.penalty_value,
                inner.cycles,
                inner.converged,
            );
            if step < steps {
                carried = Some(warm_start);
                continue;
            }
            let eval = outerobjective_from_coefficient_mode_labeled(
                &member,
                self.specs,
                self.options,
                self.layout,
                self.rho,
                self.rho_prior,
                inner,
                EvalMode::ValueOnly,
            )
            .map_err(|error| {
                AnchoredContinuationRefusal::WaypointEvaluationFailed {
                    steps,
                    waypoint_index: step,
                    reason: error.to_string(),
                }
            })?;
            if !eval.inner_converged || !eval.objective.is_finite() {
                return Err(AnchoredContinuationRefusal::WaypointNotCertified {
                    steps,
                    waypoint_index: step,
                    inner_converged: eval.inner_converged,
                    objective: eval.objective,
                });
            }
            return Ok(SweptEndpoint {
                warm_start: eval.warm_start,
                criterion_value: eval.objective,
            });
        }
        Err(AnchoredContinuationRefusal::EmptySweep { steps })
    }

    fn resolves_steps(&self, refined_steps: usize) -> bool {
        1.0 / refined_steps as f64 > f64::EPSILON
    }

    fn endpoint_discrepancy(
        &self,
        steps: usize,
        coarser: &ConstrainedWarmStart,
        finer: &ConstrainedWarmStart,
    ) -> Result<f64, AnchoredContinuationRefusal> {
        coefficient_objective_endpoint_discrepancy(steps, self.specs, coarser, finer)
    }

    fn label(&self) -> &'static str {
        "coefficient-objective"
    }

    fn observation_count(&self) -> usize {
        criterion_observation_count(self.specs)
    }
}

/// Compare two coefficient modes in the coordinates the model objective can
/// observe: fitted linear predictors plus the cached likelihood and penalty
/// values at the common target family/rho.
///
/// Raw coefficient distance is not invariant to basis scaling and treats drift
/// along a design-null or nearly-null direction as a different mode even when
/// the family and penalty see the same fitted function. That is exactly the
/// quasi-separated multinomial geometry for which the Jeffreys homotopy is
/// needed. The solver design (including stacked multi-channel designs) is the
/// authoritative map from coefficients to family state, while the cached
/// likelihood/penalty pair catches any objective-relevant penalty motion not
/// visible in eta.
/// `‖η‖∞` over every block of a waypoint, in the same linear-predictor
/// coordinates [`coefficient_objective_endpoint_discrepancy`] compares. Purely
/// diagnostic; a block whose design cannot be applied contributes nothing rather
/// than turning a log line into a failure.
fn waypoint_eta_sup_norm(specs: &[ParameterBlockSpec], warm: &ConstrainedWarmStart) -> f64 {
    let mut worst = 0.0_f64;
    for (beta, spec) in warm.block_beta.iter().zip(specs.iter()) {
        if beta.len() != spec.solver_design().ncols() {
            continue;
        }
        let eta = spec.solver_design().matrixvectormultiply(beta) + spec.solver_offset();
        for value in eta.iter() {
            worst = worst.max(value.abs());
        }
    }
    worst
}

fn coefficient_objective_endpoint_discrepancy(
    steps: usize,
    specs: &[ParameterBlockSpec],
    coarser: &ConstrainedWarmStart,
    finer: &ConstrainedWarmStart,
) -> Result<f64, AnchoredContinuationRefusal> {
    if coarser.block_beta.len() != finer.block_beta.len() {
        return Err(AnchoredContinuationRefusal::EndpointBlockCountMismatch {
            steps,
            coarser_blocks: coarser.block_beta.len(),
            finer_blocks: finer.block_beta.len(),
        });
    }
    if coarser.block_beta.len() != specs.len() {
        return Err(AnchoredContinuationRefusal::EndpointBlockCountMismatch {
            steps,
            coarser_blocks: coarser.block_beta.len(),
            finer_blocks: specs.len(),
        });
    }
    let mut worst = 0.0_f64;
    for (block_index, ((a, b), spec)) in coarser
        .block_beta
        .iter()
        .zip(finer.block_beta.iter())
        .zip(specs.iter())
        .enumerate()
    {
        if a.len() != b.len() {
            return Err(AnchoredContinuationRefusal::EndpointBlockWidthMismatch {
                steps,
                block_index,
                coarser_width: a.len(),
                finer_width: b.len(),
            });
        }
        let eta_a = spec.solver_design().matrixvectormultiply(a) + spec.solver_offset();
        let eta_b = spec.solver_design().matrixvectormultiply(b) + spec.solver_offset();
        for (coordinate_index, (x, y)) in eta_a.iter().zip(eta_b.iter()).enumerate() {
            if !x.is_finite() || !y.is_finite() {
                return Err(AnchoredContinuationRefusal::EndpointCoordinateNotFinite {
                    steps,
                    block_index,
                    coordinate_index,
                    coarser: *x,
                    finer: *y,
                });
            }
            worst = worst.max((x - y).abs() / (1.0 + x.abs().max(y.abs())));
        }
    }
    if let (Some(a), Some(b)) = (&coarser.cached_inner, &finer.cached_inner) {
        for (x, y) in [
            (a.log_likelihood, b.log_likelihood),
            (a.penalty_value, b.penalty_value),
        ] {
            if !x.is_finite() || !y.is_finite() {
                return Err(AnchoredContinuationRefusal::InvalidEndpointDiscrepancy {
                    steps,
                    role: "objective-state",
                    discrepancy: f64::NAN,
                });
            }
            worst = worst.max((x - y).abs() / (1.0 + x.abs().max(y.abs())));
        }
    }
    Ok(worst)
}

/// How far apart two continuation endpoints are, relative to each coefficient's
/// own magnitude.
///
/// The measure is scale-free so it is invariant to the units of a block, and it
/// is compared against the inner solve's own convergence tolerance rather than
/// against a separate constant: two endpoints closer than what the corrector
/// itself resolves are not evidence that the discretization still matters.
/// Endpoints with different structures or non-finite coordinates produce a
/// typed refusal, because they cannot furnish a meaningful discrepancy.
fn continuation_endpoint_discrepancy(
    steps: usize,
    coarser: &ConstrainedWarmStart,
    finer: &ConstrainedWarmStart,
) -> Result<f64, AnchoredContinuationRefusal> {
    if coarser.block_beta.len() != finer.block_beta.len() {
        return Err(AnchoredContinuationRefusal::EndpointBlockCountMismatch {
            steps,
            coarser_blocks: coarser.block_beta.len(),
            finer_blocks: finer.block_beta.len(),
        });
    }
    let mut worst = 0.0_f64;
    for (block_index, (a, b)) in coarser
        .block_beta
        .iter()
        .zip(finer.block_beta.iter())
        .enumerate()
    {
        if a.len() != b.len() {
            return Err(AnchoredContinuationRefusal::EndpointBlockWidthMismatch {
                steps,
                block_index,
                coarser_width: a.len(),
                finer_width: b.len(),
            });
        }
        for (coordinate_index, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            if !x.is_finite() || !y.is_finite() {
                return Err(AnchoredContinuationRefusal::EndpointCoordinateNotFinite {
                    steps,
                    block_index,
                    coordinate_index,
                    coarser: *x,
                    finer: *y,
                });
            }
            worst = worst.max((x - y).abs() / (1.0 + x.abs().max(y.abs())));
        }
    }
    Ok(worst)
}

/// Whether a `steps`-way uniform split of the continuation path is still
/// resolvable in floating point.
///
/// Once a step is smaller than the spacing of the ρ values it separates, the
/// waypoints collapse onto each other and refining further cannot change the
/// endpoint — the loop must stop rather than spin.
fn continuation_path_resolves_steps(
    rho_anchor: &Array1<f64>,
    rho_target: &Array1<f64>,
    steps: usize,
) -> bool {
    rho_anchor
        .iter()
        .zip(rho_target.iter())
        .any(|(anchor, target)| {
            let span = (target - anchor).abs();
            let scale = anchor.abs().max(target.abs()).max(1.0);
            span / steps as f64 > f64::EPSILON * scale
        })
}

/// Bind one evaluator-owned coefficient mode to the optimizer-owned terminal
/// certificate and consume the carrier on success.
///
/// Every comparison is bitwise. Numerically close state is not interchangeable
/// provenance for a nonconvex profiled objective, and there is deliberately no
/// warm-start/re-evaluation fallback when any part of the identity differs.
pub(crate) fn bind_certified_custom_family_terminal_mode(
    terminal: CustomFamilyTerminalMode,
    certified_outer: &gam_solve::rho_optimizer::CertifiedOuterResult,
) -> Result<CustomFamilyOwnedMode, CustomFamilyError> {
    let certified_gradient = certified_outer.final_gradient().ok_or_else(|| {
        CustomFamilyError::Optimization {
            context: "fit_custom_family terminal gradient ownership",
            reason: "certified outer result retained no exact analytic terminal gradient; no fit was assembled"
                .to_string(),
        }
    })?;
    if !same_bits(&terminal.theta, certified_outer.rho()) {
        return Err(CustomFamilyError::InvalidInput {
            context: "fit_custom_family terminal theta identity",
            reason: format!(
                "terminal coefficient mode does not bitwise match the certified outer \
                 hyperparameter vector: terminal.theta={:?} vs certified.rho={:?}",
                terminal.theta.as_slice().unwrap_or(&[]),
                certified_outer.rho().as_slice().unwrap_or(&[]),
            ),
        });
    }
    if terminal.objective.to_bits() != certified_outer.final_value().to_bits() {
        return Err(CustomFamilyError::Optimization {
            context: "fit_custom_family terminal objective identity",
            reason: format!(
                "terminal coefficient-mode objective does not bitwise match the certified outer objective: terminal={:.17e}, certified={:.17e}",
                terminal.objective,
                certified_outer.final_value(),
            ),
        });
    }
    if !same_bits(&terminal.gradient, certified_gradient) {
        return Err(CustomFamilyError::Optimization {
            context: "fit_custom_family terminal gradient identity",
            reason: "terminal coefficient-mode gradient does not bitwise match the optimizer-owned analytic certificate gradient"
                .to_string(),
        });
    }
    if terminal.mode.objective.to_bits() != terminal.objective.to_bits()
        || !same_bits(&terminal.mode.rho, &terminal.theta)
    {
        return Err(CustomFamilyError::Optimization {
            context: "fit_custom_family terminal carrier identity",
            reason: "terminal outer payload and its owned coefficient mode have different objective or hyperparameter bits"
                .to_string(),
        });
    }
    Ok(terminal.mode)
}

/// The coefficient mode the outer search starts from, and the rule that chose it (#2661).
///
/// A nonconvex inner objective can hold several modes at one ρ, and then the criterion is a
/// function of ρ only once a rule picks one (#2366). A family's own homotopy at the caller's
/// ρ is the strongest rule, the walk from the most smoothed point `rho_anchor` is the next,
/// and `caller`'s start is what remains. A continuation that cannot certify its choice
/// declines, and the fit records that its mode came from a seed (#2612).
fn starting_coefficient_mode<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    layout: &PenaltyLabelLayout,
    rho_prior: &gam_problem::RhoPrior,
    rho_anchor: &Array1<f64>,
    rho0: &Array1<f64>,
    caller: Option<ConstrainedWarmStart>,
) -> (
    Option<ConstrainedWarmStart>,
    gam_solve::model_types::CoefficientModeSelection,
) {
    use gam_solve::model_types::CoefficientModeSelection;
    match coefficient_objective_homotopy_seed(family, specs, options, layout, rho_prior, rho0) {
        Ok(Some(seed)) => {
            log::debug!("[OUTER] objective homotopy: {:?}", seed.certificate);
            return (
                Some(seed.warm_start),
                CoefficientModeSelection::ObjectiveHomotopy {
                    steps: seed.certificate.steps,
                },
            );
        }
        Ok(None) => {}
        Err(refusal) => log::debug!("[OUTER] objective homotopy declined: {refusal}"),
    }
    if !inner_objective_may_have_several_modes(family) {
        return (caller, CoefficientModeSelection::UniqueMode);
    }
    match anchored_continuation_seed(family, specs, options, layout, rho_prior, rho_anchor, rho0) {
        Ok(seed) => {
            log::debug!("[OUTER] anchored continuation: {:?}", seed.certificate);
            (
                Some(seed.warm_start),
                CoefficientModeSelection::AnchoredContinuation {
                    steps: seed.certificate.steps,
                    endpoint_discrepancy: seed.certificate.endpoint_discrepancy,
                },
            )
        }
        Err(refusal) => {
            log::debug!("[OUTER] anchored continuation declined: {refusal}");
            (caller, declined_continuation_selection(&refusal))
        }
    }
}

/// The outer criterion of one fit. The search's own history is in [`CustomOuterState`].
struct OuterCriterion<'a> {
    specs: &'a [ParameterBlockSpec],
    options: &'a BlockwiseFitOptions,
    layout: &'a PenaltyLabelLayout,
    rho_prior: &'a gam_problem::RhoPrior,
    /// Where a cold evaluation starts: the mode the fit's rule chose, so that dropping the
    /// history does not change the branch (#2349).
    canonical_start: Option<&'a ConstrainedWarmStart>,
    store: Option<&'a PersistentCustomFamilyCache>,
    hessian_declared: bool,
}

impl OuterCriterion<'_> {
    /// Price the criterion at `rho` with the derivatives `order` asks for.
    ///
    /// A failure is a statement about this `rho`: the search steps away from it, and a cause
    /// that does not depend on `rho` ends the run once every candidate has met it (#2590).
    fn evaluate<F: CustomFamily + Clone + Send + Sync + 'static>(
        &self,
        family: &F,
        outer: &mut CustomOuterState,
        rho: &Array1<f64>,
        order: gam_solve::rho_optimizer::OuterEvalOrder,
    ) -> Result<gam_problem::OuterEval, gam_solve::model_types::EstimationError> {
        use gam_problem::OuterEval;
        use gam_solve::rho_optimizer::OuterEvalOrder;
        let mode = match order {
            OuterEvalOrder::Value => EvalMode::ValueOnly,
            OuterEvalOrder::ValueGradientHessian if self.hessian_declared => {
                EvalMode::ValueGradientHessian
            }
            _ => EvalMode::ValueAndGradient,
        };
        let force_cold = outer.take_force_cold();
        outer.adopt_accepted_steps();
        // A failed evaluation prices no criterion, so it publishes no rank (#2765).
        outer.last_criterion_rank = None;
        outer.last_incumbent_mode_excess = None;
        if mode != EvalMode::ValueOnly {
            outer.begin_terminal_evaluation();
        }
        let starts = if force_cold {
            outer.cold_mode_starts_for(rho, self.canonical_start)
        } else {
            outer.mode_starts_for(rho)
        };
        let eval = match evaluate_on_branch(
            family,
            self.specs,
            self.options,
            self.layout,
            rho,
            starts,
            self.rho_prior,
            mode,
        ) {
            Ok(eval) => eval,
            Err(error) => {
                let refusal = error.into_trial_point();
                outer.record_refusal(refusal.clone());
                return Err(refusal.into());
            }
        };
        if let Some(refusal) = self.refusal(&eval, mode, rho.len()) {
            outer.record_refusal(refusal);
            return Ok(OuterEval::infeasible(rho.len()));
        }
        crate::warm_start::publish_outer_selected_evaluation(&eval);
        // The next evaluation at this very θ is served the mode found here (#979, #3322).
        if force_cold {
            outer.record_cold_mode(rho, self.canonical_start, eval.warm_start.clone());
        } else if mode == EvalMode::ValueOnly {
            let seed = crate::warm_start::SeedIdentity::of(outer.seed_for(rho));
            outer.record_value_probe(rho, seed, eval.warm_start.clone());
        }
        outer.last_criterion_rank = eval.criterion_rank;
        outer.last_incumbent_mode_excess = eval.incumbent_mode_excess;
        outer.last_error = None;
        let inner_beta_hint = Some(Array1::from_iter(
            eval.warm_start
                .block_beta
                .iter()
                .flat_map(|beta| beta.iter().copied()),
        ));
        if mode == EvalMode::ValueOnly {
            return Ok(OuterEval::value_only(eval.objective, rho.len(), inner_beta_hint));
        }
        store_persistent_custom_family_warm_start(self.store, self.specs, &eval.warm_start);
        outer.record_first_order_mode(eval.warm_start);
        outer.install_terminal_mode(
            rho,
            eval.objective,
            &eval.gradient,
            CustomFamilyOwnedMode {
                objective: eval.objective,
                rho: rho.clone(),
                hyper_values: Array1::zeros(0),
                inner: eval.inner,
                psi_scores: None,
            },
        );
        Ok(OuterEval {
            cost: eval.objective,
            gradient: eval.gradient,
            hessian: eval.outer_hessian,
            inner_beta_hint,
        })
    }

    /// Why an evaluation at `mode` cannot be used, naming the channel that failed.
    fn refusal(
        &self,
        eval: &OuterObjectiveEvalResult,
        mode: EvalMode,
        dimension: usize,
    ) -> Option<CustomFamilyError> {
        use gam_problem::HessianValue;
        if !eval.inner_converged {
            return Some(inner_solve_not_converged_error(
                &eval.inner,
                self.options,
                dimension,
                0,
            ));
        }
        let requested = mode == EvalMode::ValueGradientHessian;
        let channel = if !eval.objective.is_finite() {
            "the objective is non-finite"
        } else if eval.gradient.iter().any(|value| !value.is_finite()) {
            "the outer gradient is non-finite"
        } else {
            match &eval.outer_hessian {
                HessianValue::Unavailable if requested => {
                    "the outer Hessian was requested and is unavailable"
                }
                HessianValue::Dense(hessian) if hessian.iter().any(|value| !value.is_finite()) => {
                    "the outer Hessian is non-finite"
                }
                HessianValue::Operator(operator) if requested && operator.dim() != dimension => {
                    "the outer Hessian does not match the outer dimension"
                }
                _ => return None,
            }
        };
        Some(CustomFamilyError::trial_point(format!(
            "custom-family outer evaluation refused: {channel} (objective={})",
            eval.objective
        )))
    }

    /// The Fellner–Schall step at `rho`. It exists only at a converged mode.
    fn fixed_point_step<F: CustomFamily + Clone + Send + Sync + 'static>(
        &self,
        family: &F,
        outer: &mut CustomOuterState,
        rho: &Array1<f64>,
    ) -> Result<gam_problem::EfsEval, gam_solve::model_types::EstimationError> {
        let refusal = match outerobjectiveefs(
            family,
            self.specs,
            self.options,
            &self.layout.penalty_counts,
            rho,
            outer.warm_start_for(rho),
            self.rho_prior.clone(),
        ) {
            Ok((step, mode, true, _)) => {
                outer.warm_cache = Some(mode);
                outer.last_error = None;
                return Ok(step);
            }
            Ok((_, _, false, inner)) => {
                inner_solve_not_converged_error(&inner, self.options, rho.len(), 0)
            }
            Err(error) => error.into_trial_point(),
        };
        outer.record_refusal(refusal.clone());
        Err(refusal.into())
    }
}

pub fn fit_custom_family_with_rho_prior<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    rho_prior: gam_problem::RhoPrior,
) -> Result<gam_solve::model_types::UnifiedFitResult, CustomFamilyError> {
    let wired = wire_output_channels(family, specs)?;
    let raw_specs: &[ParameterBlockSpec] = wired.as_deref().unwrap_or(specs);
    validate_blockspecs(raw_specs)?;

    // Every blockwise fit passes here, so this is the one place where directions
    // that neither data nor penalty identify are removed. The solve runs in the
    // reduced coordinates, and the fit is lifted back when it is assembled.
    let canonical =
        gam_identifiability::canonical::canonicalize_for_identifiability_with_operating_scalars(
            raw_specs,
            &pre_fit_coefficient_coordinates(family, raw_specs),
            pre_fit_operating_scalars(family, raw_specs)?,
        )?;
    log::debug!("{}", canonical.audit.summary);
    let specs: &[ParameterBlockSpec] = &canonical.reduced_specs;
    let penalty_counts = validate_blockspecs(specs)?;
    crate::inner_blockwise_fit::refuse_non_finite_declared_joint_curvature(family, specs)?;

    // gam#1587: full-width cross-block joint penalties (the reference-symmetric
    // `M⊗S_t` multinomial smoothing penalty). Empty for every other family, so
    // the joint-penalty code paths below are skipped and behaviour is identical.
    let reduced_total: usize = specs.iter().map(|s| s.design.ncols()).sum();
    let joint_specs = pulled_back_joint_penalty_specs(family, &canonical, reduced_total)?;

    let label_layout = penalty_label_layout_with_joint(specs, penalty_counts.clone(), joint_specs)?;
    let mut rho0 = label_layout.initial_rho.clone();
    // One warm-start source per fit: a `warm_start_from` point (gam#3002) replaces
    // the persistent store's records and artifacts.
    let (persistent_warm_start_cache, mut persistent_warm_start) = if options.warm_start.is_some() {
        (None, None)
    } else {
        load_persistent_custom_family_warm_start::<F>(family, specs, options, rho0.len())?
    };
    // When no record of this very fit exists, a structurally matching earlier fit lends its
    // smoothing parameters and its coefficients, projected onto this fit's reduced space. The
    // descriptor that finds it leaves the response out, so only a family that fingerprints its
    // likelihood data has a store to read (gam#1607). A lent start changes where the solves
    // begin and not what certifies them.
    if persistent_warm_start.is_none() && !rho0.is_empty() {
        if let Some(cache) = persistent_warm_start_cache.as_ref() {
            if let Some(warm) = consume_fit_artifact::<F>(
                &cache.store,
                specs,
                &canonical.gauge,
                &label_layout.physical_to_outer,
                &rho0,
            ) {
                let beta_widths_ok = warm.block_beta.len() == specs.len()
                    && warm
                        .block_beta
                        .iter()
                        .zip(specs.iter())
                        .all(|(beta, spec)| beta.len() == spec.design.ncols());
                if warm.rho.len() == rho0.len()
                    && warm.rho.iter().all(|v| v.is_finite())
                    && beta_widths_ok
                {
                    rho0 = warm.rho.clone();
                    // Route the projected β through the same inner warm-start
                    // channel the exact-key path uses (`CustomOuterState::new`):
                    // the inner solve's cold-start path copies per-block β where
                    // the reduced width matches and ignores it otherwise.
                    persistent_warm_start = Some(warm);
                }
            }
        }
    }

    // A refusal names its descending ray in the coordinates of the caller's blocks (#979).
    let in_raw_frame = |mut refusal: CustomFamilyError| {
        refusal.map_descending_ray_direction(&|reduced| {
            lift_direction_to_raw(&canonical.gauge, reduced)
        });
        refusal
    };

    if rho0.is_empty() {
        let physical_rho0 = expand_labeled_log_lambdas(&rho0, &label_layout)?;
        let per_block = split_labeled_log_lambdas(&rho0, &label_layout)?;
        let mut inner = inner_blockwise_fit(
            family,
            specs,
            &per_block,
            options,
            persistent_warm_start.as_ref(),
        )
        .map_err(in_raw_frame)?;
        let warm_start = constrained_warm_start_from_inner(&rho0, &inner);
        // An unconverged solve never seeds a later fit (#2902).
        if inner.converged {
            store_persistent_custom_family_warm_start(
                persistent_warm_start_cache.as_ref(),
                specs,
                &warm_start,
            );
        }
        if !inner.converged {
            // The terminal verdict travels typed, as the fixed-log-lambda route
            // returns it (#1561): the Jeffreys arming lifecycle reads its terminal
            // reason as arming evidence, and text carries none (#979).
            return Err(in_raw_frame(inner_solve_not_converged_error(&inner, options, 0, 0)));
        }
        refresh_all_block_etas(family, specs, &mut inner.block_states)?;
        let penalized_objective = inner_penalized_objective(
            &inner,
            include_exact_newton_logdet_h(family, options),
            include_exact_newton_logdet_s(family, options),
            "custom-family fit without smoothing parameters",
        )?;
        let fit = assemble_fit_at_mode(
            family,
            inner,
            FitAtMode {
                route: "fit_custom_family without smoothing parameters",
                raw_specs,
                canonical: &canonical,
                specs,
                per_block: &per_block,
                options,
                log_lambdas: physical_rho0,
                penalized_objective,
                outer: None,
                joint_log_lambdas: None,
                coefficient_mode_selection: if family.exact_newton_joint_hessian_beta_dependent()
                    && !family.inner_coefficient_objective_is_globally_convex()
                {
                    gam_solve::model_types::CoefficientModeSelection::SeedSelected {
                        reason: "the fit has no smoothing parameter to anchor at".to_string(),
                    }
                } else {
                    gam_solve::model_types::CoefficientModeSelection::UniqueMode
                },
            },
        )?;
        // A later fold can warm-start from this fit. The store is opt-in, so other families
        // stay reproducible across repeated fits (gam#1607).
        if let Some(cache) = persistent_warm_start_cache.as_ref() {
            capture_fit_artifact::<F>(
                &cache.store,
                specs,
                &canonical.gauge,
                &warm_start.block_beta,
                &warm_start.rho,
                &label_layout.physical_to_outer,
                penalized_objective,
                true,
            );
        }
        return Ok(fit);
    }

    use gam_solve::rho_optimizer::{OuterEvalOrder, OuterProblem};

    let n_rho = rho0.len();
    let (gradient, hessian) = custom_family_outer_derivatives(family, specs, options);
    let outer_hessian_absence =
        crate::joint_newton::custom_family_outer_hessian_absence(family, specs, options);
    let hessian_declared = hessian.is_analytic();
    // The fixed-point step needs `H^{-1/2} B_k H^{-1/2} ≽ 0` and a parameter-independent null
    // space (Wood and Fasiolo). A coupled likelihood whose Hessian moves with β has neither, the
    // step does not model the cone normalizer that a constrained criterion prices (gam#2765),
    // and its evaluator reads one free ρ per per-block penalty.
    let fixed_point_applies = !(specs.len() > 1
        && family.exact_newton_joint_hessian_beta_dependent())
        && !pre_fit_declares_linear_constraints(family, raw_specs)
        && label_layout.supports_direct_physical_efs();
    let ResolvabilityRhoDomain {
        lower: rho_lower_bounds,
        upper: rho_upper_bounds,
        lower_is_limit: rho_lower_is_limit,
        upper_is_limit: rho_upper_is_limit,
    } = resolvability_rho_domain_and_limit_faces(
        specs,
        &label_layout,
        n_rho,
        options.rho_lower_bound,
    )?;
    // The upper bound is the most smoothed point of the domain: every penalized term sits on
    // its penalty null space there, so the mode the continuation starts from is unique.
    let (starting_mode, coefficient_mode_selection) = starting_coefficient_mode(
        family,
        specs,
        options,
        &label_layout,
        &rho_prior,
        &rho_upper_bounds,
        &rho0,
        persistent_warm_start.clone(),
    );
    // Every evaluation also solves a mode from each of these and publishes the certified one
    // with the lowest penalized objective (gam#3173).
    let fixed_starts = fixed_mode_starts(
        family,
        [starting_mode.clone(), persistent_warm_start.clone()],
    );
    let mut problem = OuterProblem::new(n_rho)
        .with_gradient(gradient)
        .with_hessian(hessian)
        // An armed Jeffreys term makes the outer Hessian an order-five computation, most of an
        // evaluation's cost, so the search then runs on the gradient and the certificate alone
        // prices the Hessian (#2898). Without the term the Hessian pays for itself (#3306).
        .with_prefer_gradient_only(family.joint_jeffreys_term_required())
        // The fit needs a local minimum and not only a stationary point. Where the family
        // declares no Hessian nothing can measure that, and the requirement would refuse
        // every fit for want of evidence.
        .with_require_measured_psd(hessian_declared)
        .with_disable_fixed_point(!fixed_point_applies)
        .with_tolerance(options.outer_tol)
        .with_max_iter(options.outer_max_iter)
        .with_initial_rho(rho0.clone())
        // The criterion is a sum over the observations, and so is the scale its gradient is
        // judged on (#1053).
        .with_problem_size(criterion_observation_count(specs), reduced_total.max(1))
        .with_bounds(rho_lower_bounds, rho_upper_bounds)
        // Which bounds are a term's limit model, where the certificate may rail (#2954).
        .with_limit_faces(rho_lower_is_limit, rho_upper_is_limit);
    // One source of starts per fit: a session the caller keyed, else one derived from the
    // store, and neither beside a warm start.
    let cache_session = match options.warm_start {
        Some(_) => None,
        None => options.cache_session.clone().or_else(|| {
            persistent_warm_start_cache.as_ref().and_then(|cache| {
                gam_solve::persistent_warm_start::open_outer_session(&cache.store, &cache.key)
            })
        }),
    };
    let start_is_named = persistent_warm_start.is_some() || cache_session.is_some();
    if let Some(session) = cache_session {
        problem = problem.with_cache_session(session);
        if !options.cache_mirror_sessions.is_empty() {
            problem = problem.with_cache_mirror_sessions(options.cache_mirror_sessions.clone());
        }
    }
    if let Some(warm_start) = options.warm_start.as_ref() {
        problem = problem.with_warm_start(warm_start);
    }

    let criterion = OuterCriterion {
        specs,
        options,
        layout: &label_layout,
        rho_prior: &rho_prior,
        canonical_start: starting_mode.as_ref(),
        store: persistent_warm_start_cache.as_ref(),
        hessian_declared,
    };
    // One complete search from `problem`'s seeds with its own state. The search raises
    // `force_cold` to leave a stall that its history of modes caused (#2349), and advances
    // `accepted_steps`, so that only an accepted step's mode seeds the next one (#2668).
    let run_search = |family: &F, problem: OuterProblem| {
        let force_cold = Arc::new(AtomicBool::new(false));
        let accepted_steps = Arc::new(AtomicUsize::new(0));
        let problem = problem.with_stuck_stall_cold_reeval_signal(
            Arc::clone(&force_cold),
            Arc::clone(&accepted_steps),
        );
        let mut objective = problem
            .build_objective_with_eval_order(
                CustomOuterState::new_with_cold_signal(
                    starting_mode.clone(),
                    force_cold,
                    accepted_steps,
                )
                .with_outer_derivative_pilot(family.outer_derivative_pilot_schedule())
                .with_fixed_starts(fixed_starts.clone()),
                |outer: &mut CustomOuterState, rho: &Array1<f64>| {
                    let eval = criterion.evaluate(family, outer, rho, OuterEvalOrder::Value)?;
                    Ok(eval.cost)
                },
                |outer: &mut CustomOuterState, rho: &Array1<f64>| {
                    criterion.evaluate(family, outer, rho, OuterEvalOrder::ValueGradientHessian)
                },
                |outer: &mut CustomOuterState, rho: &Array1<f64>, order: OuterEvalOrder| {
                    criterion.evaluate(family, outer, rho, order)
                },
                Some(|outer: &mut CustomOuterState| outer.reset()),
                Some(|outer: &mut CustomOuterState, rho: &Array1<f64>| {
                    criterion.fixed_point_step(family, outer, rho)
                }),
            )
            .with_seed_inner_state(|outer: &mut CustomOuterState, beta: &Array1<f64>| {
                outer.seed_cached_beta(n_rho, specs, beta)
            })
            .with_exact_polish(CustomOuterState::begin_exact_polish)
            // The projected criterion prices a determinant over a rank that moves with the
            // mode's face, so the search keeps each run on one rank (#2765).
            .with_criterion_rank(|outer: &CustomOuterState| {
                outer
                    .last_criterion_rank
                    .map(gam_solve::rho_optimizer::CriterionRank::single)
            })
            .with_incumbent_mode_excess(|outer: &CustomOuterState| {
                outer.last_incumbent_mode_excess
            })
            // The mode the fit is built from is installed by value and gradient. The
            // certificate asks for the Hessian at the same point itself (#2898).
            .with_terminal_eval_order(OuterEvalOrder::ValueAndGradient);
        let outcome = problem.run_certified(&mut objective, "custom family");
        (outcome, objective.state)
    };

    // A family may declare further starts, each searched on its own member in parallel, and
    // the best certified one is kept (gnomon#2359). A fit whose start is already named runs
    // the one search from it.
    let independent_search = family.independent_outer_search().filter(|search| {
        !search.additional_outer_start_levels().is_empty() && !start_is_named
    });
    let (outer_result, mut outer_state) = if let Some(search) = independent_search {
        let serial_available =
            gam_runtime::resource::resample_memory_availability().available_bytes();
        let working_set = search.outer_search_working_set_bytes(specs, serial_available);
        let multistart = problem.run_certified_multistart(
            &search.additional_outer_start_levels(),
            "custom family",
            serial_available,
            usize::try_from(working_set).unwrap_or(usize::MAX),
            |_, seed_problem, lane| run_search(&search.outer_search_member(lane), seed_problem),
        );
        match multistart {
            Ok(mut outcome) => match outcome.winner {
                Some(winner) => (outcome.outcomes.swap_remove(winner), outcome.payload),
                None => (Err(outcome.refusal("custom family")), outcome.payload),
            },
            Err(error) => (
                Err(error),
                CustomOuterState::new_with_cold_signal(
                    starting_mode.clone(),
                    Arc::default(),
                    Arc::default(),
                ),
            ),
        }
    } else {
        run_search(family, problem)
    };

    let last_error_detail = outer_state
        .last_error
        .as_ref()
        .map(|e| format!(" last objective error: {e}"))
        .unwrap_or_default();

    // SPEC 20: only the optimizer-owned certified carrier is fit authority.
    // Raw `OuterResult` status/certificate fields are intentionally
    // insufficient here; `run_certified` is the sole constructor that seals
    // the terminal analytic evidence after final-state installation.
    let certified_outer = match outer_result {
        Ok(outer) => outer,
        Err(e) => {
            // `{e}` carries the point to resume from. This is only where the search last stood,
            // so it does not go by the name `rho_checkpoint`.
            let last_evaluated_rho = outer_state
                .warm_cache
                .as_ref()
                .map(|warm| warm.rho.to_vec())
                .unwrap_or_else(|| rho0.to_vec());
            if let Some(warm) = outer_state.warm_cache.as_ref() {
                store_persistent_custom_family_warm_start(
                    persistent_warm_start_cache.as_ref(),
                    specs,
                    warm,
                );
            }
            return Err(CustomFamilyError::OuterSmoothingFailed {
                reason: format!(
                    "outer smoothing optimization failed certified-fit validation after exhausting strategy fallbacks: \
                     {e}; last_evaluated_rho={last_evaluated_rho:?}; no fit was assembled.\
                     {last_error_detail}"
                ),
                last_refusal: outer_state
                    .last_error
                    .take()
                    .map(|refusal| Box::new(in_raw_frame(refusal))),
                // A finite trial after an uncertified inner solve does not clear it (#2943).
                search_inner_refusal: outer_state
                    .last_inner_refusal
                    .take()
                    .map(|refusal| Box::new(in_raw_frame(refusal))),
                outer_error: std::sync::Arc::new(e),
            });
        }
    };
    // Consume the exact derivative-bearing evaluator state installed by the
    // runner's final full-fidelity synchronization. Objective, gradient,
    // smoothing coordinate, and coefficient mode form one sealed identity.
    // Warm starts are deliberately excluded: they are seeds, not evidence
    // about which nonconvex coefficient basin produced the certificate.
    let terminal = outer_state.terminal_mode.take().ok_or_else(|| {
        CustomFamilyError::Optimization {
            context: "fit_custom_family terminal mode ownership",
            reason: "outer optimization certified without retaining a derivative-bearing terminal coefficient mode; no fit was assembled"
                .to_string(),
        }
    })?;
    let rho_star = certified_outer.rho().clone();
    let mode = bind_certified_custom_family_terminal_mode(terminal, &certified_outer)?;
    let CustomFamilyOwnedMode {
        objective: penalized_objective,
        rho: mode_rho,
        hyper_values: mode_hyper_values,
        inner,
        psi_scores: _,
    } = mode;
    if !mode_hyper_values.is_empty() {
        return Err(CustomFamilyError::Optimization {
            context: "fit_custom_family terminal mode ownership",
            reason: "rho-only outer optimization retained unexpected non-rho coordinates"
                .to_string(),
        });
    }
    if !inner.converged {
        return Err(CustomFamilyError::Optimization {
            context: "fit_custom_family terminal mode ownership",
            reason:
                "the certified terminal coefficient mode was not converged; no fit was assembled"
                    .to_string(),
        });
    }
    let per_block = split_labeled_log_lambdas(&rho_star, &label_layout)?;
    let mut final_options = options.clone();
    // Reconstruct only the deterministic penalty geometry needed by covariance
    // and EDF assembly. The coefficient mode itself already came from this
    // exact rho-specific bundle and is never solved or evaluated again.
    if !label_layout.joint_specs.is_empty() {
        let total_compiled: usize = specs.iter().map(|s| s.design.ncols()).sum();
        let joint_log_lambdas = label_layout.joint_log_lambdas(&rho_star);
        let bundle = gam_problem::JointPenaltyBundle::from_validated_geometry(
            std::sync::Arc::clone(&label_layout.joint_specs),
            std::sync::Arc::clone(&label_layout.joint_roots),
            joint_log_lambdas,
            total_compiled,
        )
        .map_err(CustomFamilyError::from)?;
        final_options.joint_penalties = Some(std::sync::Arc::new(bundle));
    }

    let final_warm_start = constrained_warm_start_from_inner(&mode_rho, &inner);
    store_persistent_custom_family_warm_start(
        persistent_warm_start_cache.as_ref(),
        specs,
        &final_warm_start,
    );
    // The certified point in the outer objective's own coordinates, for a later fit that
    // resumes from this model. The fit entry adds the input fingerprint.
    let outer_warm_start = gam_solve::model_types::OuterWarmStartRecord {
        theta: rho_star.to_vec(),
        value: Some(certified_outer.final_value()),
        beta: flatten_state_betas(&inner.block_states, specs).to_vec(),
        input_fingerprint: None,
    };
    let mut fit = assemble_fit_at_mode(
        family,
        inner,
        FitAtMode {
            route: "fit_custom_family",
            raw_specs,
            canonical: &canonical,
            specs,
            per_block: &per_block,
            options: &final_options,
            log_lambdas: expand_labeled_log_lambdas(&rho_star, &label_layout)?,
            penalized_objective,
            outer: Some(CertifiedOuter {
                result: &certified_outer,
                coordinates: OuterCoordinates {
                    rho: &rho_star,
                    physical_to_outer: &label_layout.physical_to_outer,
                    joint_specs: &label_layout.joint_specs,
                    joint_to_outer: &label_layout.joint_to_outer,
                    psi_dimension: 0,
                    psi_scores: None,
                },
                hessian_absence: outer_hessian_absence,
            }),
            joint_log_lambdas: (!label_layout.joint_specs.is_empty())
                .then(|| Array1::from(label_layout.joint_log_lambdas(&rho_star))),
            coefficient_mode_selection,
        },
    )?;
    fit.artifacts.outer_warm_start = Some(outer_warm_start);
    if let Some(cache) = persistent_warm_start_cache.as_ref() {
        capture_fit_artifact::<F>(
            &cache.store,
            specs,
            &canonical.gauge,
            &final_warm_start.block_beta,
            &final_warm_start.rho,
            &label_layout.physical_to_outer,
            penalized_objective,
            true,
        );
    }
    Ok(fit)
}

/// Pull the family's raw-coordinate joint penalty specs back through the
/// identifiability gauge into the reduced coordinate space the inner solve and
/// outer evaluator run in (`S_red = T_fullᵀ S_raw T_full`), recomputing the
/// declared nullity on the pulled-back operator when the gauge is nontrivial.
///
/// The trait contract fixes the coordinates: joint penalties arrive in RAW
/// (pre-canonicalisation) stacked coordinates, so the pullback decision must
/// key on whether the gauge is the identity — NOT on a dimension comparison.
/// When no columns are dropped the raw and reduced totals coincide even though
/// `T_full` can still be a nontrivial rotation, and skipping `TᵀST` there
/// would smooth the wrong quadratic form (a coordinate swap with S = diag(1,2)
/// must become diag(2,1)).
///
/// Shared by the outer-optimizing entry AND the fixed-log-lambda entry
/// (#2349: the fixed path previously never consulted the joint specs, so a
/// joint-penalty family — the multinomial per-class centered carrier, whose
/// per-block penalties are EMPTY — fit completely unpenalized at fixed λ).
fn pulled_back_joint_penalty_specs<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    canonical: &gam_identifiability::canonical::CanonicalSpecs,
    reduced_total: usize,
) -> Result<Vec<gam_problem::JointPenaltySpec>, CustomFamilyError> {
    let raw_specs_joint =
        family
            .joint_penalty_specs()
            .map_err(|reason| CustomFamilyError::Optimization {
                context: "fit_custom_family joint penalty specs",
                reason,
            })?;
    let t_full = &canonical.gauge.t_full;
    let gauge_is_identity = t_full.nrows() == t_full.ncols()
        && t_full
            .indexed_iter()
            .all(|((i, j), &v)| v == if i == j { 1.0 } else { 0.0 });
    raw_specs_joint
        .into_iter()
        .map(|spec| {
            if spec.matrix.nrows() != t_full.nrows() {
                return Err(CustomFamilyError::DimensionMismatch {
                    reason: format!(
                        "joint penalty '{}' has dim {} but the trait contract requires the \
                         raw stacked total {} (pre-canonicalisation coordinates)",
                        spec.label.as_deref().unwrap_or("<unlabeled>"),
                        spec.matrix.nrows(),
                        t_full.nrows(),
                    ),
                });
            }
            let (pulled, nullspace_dim) = if gauge_is_identity {
                (spec.matrix, spec.nullspace_dim)
            } else {
                let pulled = t_full.t().dot(&spec.matrix).dot(t_full);
                // The gauge changes rank/nullity nontrivially — a dropped
                // or rotated column can absorb penalized directions or
                // fold null directions away (reducing diag(1,0) to its
                // first coordinate has nullity 0, not 1) — so the declared
                // raw nullity is recomputed on the pulled-back operator
                // instead of being capped at the reduced total.
                let (evals, _) =
                    pulled
                        .eigh(Side::Lower)
                        .map_err(|e| CustomFamilyError::Optimization {
                            context: "fit_custom_family joint penalty pullback rank",
                            reason: format!(
                                "eigendecomposition of pulled-back joint penalty '{}' failed: {e}",
                                spec.label.as_deref().unwrap_or("<unlabeled>"),
                            ),
                        })?;
                let evals_slice =
                    evals
                        .as_slice()
                        .ok_or_else(|| CustomFamilyError::Optimization {
                            context: "fit_custom_family joint penalty pullback rank",
                            reason: "non-contiguous eigenvalue buffer".to_string(),
                        })?;
                let thresh = positive_eigenvalue_threshold(evals_slice);
                let rank = evals.iter().filter(|&&ev| ev > thresh).count();
                (pulled, reduced_total - rank)
            };
            let out = gam_problem::JointPenaltySpec {
                label: spec.label,
                matrix: pulled,
                initial_log_lambda: spec.initial_log_lambda,
                nullspace_dim,
                // The grouping is a property of the term, not of the basis, so
                // it survives the pullback unchanged (#2579).
                group: spec.group,
            };
            out.validate()
                .map_err(|e| CustomFamilyError::ConstraintViolation {
                    reason: format!("joint penalty validation failed: {e}"),
                })?;
            Ok(out)
        })
        .collect::<Result<Vec<_>, CustomFamilyError>>()
}

/// Fit coefficients at user-fixed smoothing strengths. No outer coordinate is
/// optimized, so a converged inner mode is the complete fit provenance.
pub fn fit_custom_family_fixed_log_lambdas<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    raw_specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    warm_start: Option<&CustomFamilyWarmStart>,
) -> Result<gam_solve::model_types::UnifiedFitResult, CustomFamilyError> {
    // The same channel wiring the outer entry installs (#558): without it a
    // multi-output family's shared constant columns read as cross-block aliases.
    let wired = wire_output_channels(family, raw_specs)?;
    let raw_specs: &[ParameterBlockSpec] = wired.as_deref().unwrap_or(raw_specs);
    let canonical =
        gam_identifiability::canonical::canonicalize_for_identifiability_with_operating_scalars(
            raw_specs,
            &pre_fit_coefficient_coordinates(family, raw_specs),
            pre_fit_operating_scalars(family, raw_specs)?,
        )?;
    let specs: &[ParameterBlockSpec] = &canonical.reduced_specs;
    let penalty_counts = validate_blockspecs(specs)?;
    crate::inner_blockwise_fit::refuse_non_finite_declared_joint_curvature(family, specs)?;
    let rho = flatten_log_lambdas(specs);
    let per_block = split_log_lambdas(&rho, &penalty_counts)?;
    // #2349: carry the family's joint penalty specs exactly like the outer
    // entry does — the fixed path previously never consulted them, so a
    // joint-penalty family fit completely UNPENALIZED at user-fixed λ. Each
    // joint spec's user-fixed λ is its `initial_log_lambda` (per-spec settable
    // through the family's seed API — the same vector a refusal checkpoint
    // resume carries).
    let reduced_total: usize = specs.iter().map(|s| s.design.ncols()).sum();
    let joint_specs = pulled_back_joint_penalty_specs(family, &canonical, reduced_total)?;
    let mut fixed_options = options.clone();
    let joint_log_lambdas: Option<Array1<f64>> = if joint_specs.is_empty() {
        None
    } else {
        let lambdas: Vec<f64> = joint_specs.iter().map(|s| s.initial_log_lambda).collect();
        let bundle = gam_problem::JointPenaltyBundle::new(
            std::sync::Arc::new(joint_specs),
            lambdas.clone(),
            reduced_total,
        )
        .map_err(CustomFamilyError::from)?;
        fixed_options.joint_penalties = Some(std::sync::Arc::new(bundle));
        Some(Array1::from(lambdas))
    };
    let options = &fixed_options;
    let reduced_warm_start = fixed_lambda_warm_start_for_reduced_specs(warm_start, &canonical);
    let mut inner = inner_blockwise_fit(family, specs, &per_block, options, reduced_warm_start)
        .map_err(|error| CustomFamilyError::Optimization {
            context: "fit_custom_family_fixed_log_lambdas inner solve",
            reason: format!(
                "{error}; rho_checkpoint={:?}; no fit was assembled",
                rho.as_slice().unwrap_or(&[])
            ),
        })?;
    if !inner.converged {
        // The inner result holds the terminal verdict (which exit fired, the
        // KKT residual and its tolerance). Rendering only the cycle count
        // reported "did not converge after 0 cycles" for a joint-Newton solve
        // that refused inside its first cycle, and hid which guard refused it
        // (#1561). The producer used by every outer route keeps that verdict.
        return Err(inner_solve_not_converged_error(&inner, options, rho.len(), 0));
    }
    let penalized_objective = inner_penalized_objective(
        &inner,
        include_exact_newton_logdet_h(family, options),
        include_exact_newton_logdet_s(family, options),
        "custom-family fixed-log-lambda fit",
    )
    .map_err(|reason| CustomFamilyError::Optimization {
        context: "fit_custom_family_fixed_log_lambdas penalized objective",
        reason: reason.to_string(),
    })?;
    refresh_all_block_etas(family, specs, &mut inner.block_states)?;
    assemble_fit_at_mode(
        family,
        inner,
        FitAtMode {
            route: "fit_custom_family_fixed_log_lambdas",
            raw_specs,
            canonical: &canonical,
            specs,
            per_block: &per_block,
            options,
            log_lambdas: rho,
            penalized_objective,
            outer: None,
            joint_log_lambdas,
            // The mode comes from one start, and no rule chose it (#2661).
            coefficient_mode_selection:
                gam_solve::model_types::CoefficientModeSelection::NotRecorded,
        },
    )
}

fn same_bits<'a>(
    left: impl IntoIterator<Item = &'a f64>,
    right: impl IntoIterator<Item = &'a f64>,
) -> bool {
    let bits = |value: &f64| value.to_bits();
    left.into_iter().map(bits).eq(right.into_iter().map(bits))
}

/// Build the fit from the exact coefficient mode a terminal evaluation owns.
///
/// Nothing is reduced, evaluated or solved again: the mode, its objective, its smoothing
/// coordinates and its Hessian are one identity, and changing any one would switch the
/// Laplace branch after the outer search. `certified` is the outer optimum the mode must
/// belong to bit for bit; `None` where the hyperparameters were given.
fn fit_from_owned_mode<F: CustomFamily + Clone + Send + Sync + 'static>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    mode: CustomFamilyOwnedMode,
    certified: Option<(&Array1<f64>, &gam_solve::rho_optimizer::CertifiedOuterResult)>,
) -> Result<gam_solve::model_types::UnifiedFitResult, CustomFamilyError> {
    let context = "fit_custom_family_fixed_log_lambdas_from_owned_mode";
    let refused = |reason: String| CustomFamilyError::InvalidInput { context, reason };
    let CustomFamilyOwnedMode {
        objective,
        rho,
        hyper_values,
        inner,
        psi_scores,
    } = mode;
    if !inner.converged {
        return Err(refused("the selected coefficient branch was not converged".to_string()));
    }
    if let Some((selected_theta, outer)) = certified {
        if !same_bits(selected_theta, outer.rho()) {
            return Err(refused(
                "the selected full hyperparameter vector does not bitwise match the certified \
                 outer optimum"
                    .to_string(),
            ));
        }
        if objective.to_bits() != outer.final_value().to_bits() {
            return Err(refused(format!(
                "selected profile objective does not belong to the certified outer optimum: \
                 selected={objective:.17e}, certified={:.17e}",
                outer.final_value()
            )));
        }
        if !same_bits(rho.iter().chain(&hyper_values), outer.rho()) {
            return Err(refused(
                "the owned mode's [rho | manifest values] do not bitwise match the certified \
                 outer optimum"
                    .to_string(),
            ));
        }
    }
    if !same_bits(&rho, &flatten_log_lambdas(specs)) {
        return Err(refused(
            "selected smoothing coordinates do not bitwise match the supplied coefficient-mode \
             geometry"
                .to_string(),
        ));
    }
    let penalty_counts = validate_blockspecs(specs)?;
    crate::inner_blockwise_fit::refuse_non_finite_declared_joint_curvature(family, specs)?;
    let per_block = split_log_lambdas(&rho, &penalty_counts)?;
    // Audit the geometry the outer entry audits: a family's declared output
    // channels are installed first (#558). Without them the latent survival
    // family's constant log-σ column reads as an alias of the mean intercept and
    // a certified mode is refused as still needing reduction (#2714).
    let wired = wire_output_channels(family, specs)?;
    let raw_specs: &[ParameterBlockSpec] = wired.as_deref().unwrap_or(specs);
    let canonical =
        gam_identifiability::canonical::canonicalize_for_identifiability_with_operating_scalars(
            raw_specs,
            &pre_fit_coefficient_coordinates(family, raw_specs),
            pre_fit_operating_scalars(family, raw_specs)?,
        )?;
    if !canonical.gauge.is_identity() {
        return Err(refused(
            "the terminal outer evaluator returned a mode in a coefficient geometry that still \
             requires identifiability reduction"
                .to_string(),
        ));
    }
    let own_coordinates: Vec<Option<usize>> = (0..rho.len()).map(Some).collect();
    assemble_fit_at_mode(
        family,
        inner,
        FitAtMode {
            route: context,
            raw_specs,
            canonical: &canonical,
            specs,
            per_block: &per_block,
            options,
            log_lambdas: rho.clone(),
            penalized_objective: objective,
            outer: certified.map(|(_, result)| CertifiedOuter {
                result,
                coordinates: OuterCoordinates {
                    rho: &rho,
                    physical_to_outer: &own_coordinates,
                    joint_specs: &[],
                    joint_to_outer: &[],
                    psi_dimension: hyper_values.len(),
                    psi_scores: psi_scores.as_ref(),
                },
                hessian_absence: Some(gam_solve::model_types::OuterHessianAbsence::NotPublished),
            }),
            joint_log_lambdas: None,
            // The selection does not carry the rule it applied yet (#2661).
            coefficient_mode_selection:
                gam_solve::model_types::CoefficientModeSelection::NotRecorded,
        },
    )
}

fn owned_mode_from_selection(
    selection: CustomFamilyJointHyperModeSelection,
) -> Result<CustomFamilyOwnedMode, CustomFamilyError> {
    let CustomFamilyJointHyperModeSelection {
        result, mode, ..
    } = selection;
    if !result.inner_converged || !mode.inner.converged {
        return Err(CustomFamilyError::Optimization {
            context: "owned coefficient-mode selection",
            reason: "the selected coefficient branch was not converged".to_string(),
        });
    }
    if result.objective.to_bits() != mode.objective.to_bits() {
        return Err(CustomFamilyError::Optimization {
            context: "owned coefficient-mode selection objective identity",
            reason: format!(
                "selected profile objective changed between the result and its mode: result={:.17e}, mode={:.17e}",
                result.objective, mode.objective,
            ),
        });
    }
    let carried = &result.warm_start.inner;
    let rho_matches = same_bits(&carried.rho, &mode.rho);
    let beta_matches = carried.block_beta.len() == mode.inner.block_states.len()
        && carried
            .block_beta
            .iter()
            .zip(&mode.inner.block_states)
            .all(|(beta, state)| same_bits(beta, &state.beta));
    if !rho_matches || !beta_matches {
        return Err(CustomFamilyError::Optimization {
            context: "owned coefficient-mode selection state identity",
            reason: "the selected public result and owned inner mode have different rho or coefficient bits"
                .to_string(),
        });
    }
    Ok(mode)
}

/// Assemble a caller-fixed coefficient mode. No outer coordinate was
/// optimized, so the resulting fit deliberately carries no outer certificate.
pub fn fit_custom_family_user_fixed_log_lambdas_from_mode_selection<
    F: CustomFamily + Clone + Send + Sync + 'static,
>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    selection: CustomFamilyJointHyperModeSelection,
) -> Result<gam_solve::model_types::UnifiedFitResult, CustomFamilyError> {
    fit_from_owned_mode(family, specs, options, owned_mode_from_selection(selection)?, None)
}

/// Assemble the coefficient mode that belongs bit-for-bit to a certified
/// second-order outer optimum.
pub fn fit_custom_family_fixed_log_lambdas_from_mode_selection<
    F: CustomFamily + Clone + Send + Sync + 'static,
>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    selection: CustomFamilyJointHyperModeSelection,
    selected_theta: &Array1<f64>,
    outer: &gam_solve::rho_optimizer::CertifiedOuterResult,
) -> Result<gam_solve::model_types::UnifiedFitResult, CustomFamilyError> {
    let mode = owned_mode_from_selection(selection)?;
    // The certificate's verdict decides, not the raw definiteness flag: a negative direction
    // along which the criterion was probed and does not descend is a minimum as far as the
    // objective can tell (#2612, gam#2765). A saddle and unevaluated curvature are refused.
    let verdict = outer.criterion_certificate().curvature_verdict();
    if !matches!(
        verdict,
        gam_solve::model_types::CurvatureAdmissibility::Admissible
            | gam_solve::model_types::CurvatureAdmissibility::CriterionContradicted
    ) {
        return Err(CustomFamilyError::Optimization {
            context: "fit_custom_family_fixed_log_lambdas_from_mode_selection outer curvature",
            reason: format!(
                "a profiled nonconvex coefficient mode requires an outer curvature certificate \
                 that admits a local minimum; this one is {verdict}"
            ),
        });
    }
    fit_from_owned_mode(family, specs, options, mode, Some((selected_theta, outer)))
}

/// Assemble the exact coefficient mode installed by the outer optimizer's
/// terminal full-data evaluation. No optimizer, objective replay, or inner
/// coefficient solve is entered at this boundary.
pub fn fit_custom_family_fixed_log_lambdas_from_owned_mode<
    F: CustomFamily + Clone + Send + Sync + 'static,
>(
    family: &F,
    specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
    mode: CustomFamilyOwnedMode,
    selected_theta: &Array1<f64>,
    outer: &gam_solve::rho_optimizer::CertifiedOuterResult,
) -> Result<gam_solve::model_types::UnifiedFitResult, CustomFamilyError> {
    fit_from_owned_mode(family, specs, options, mode, Some((selected_theta, outer)))
}

pub fn fit_custom_family_fixed_log_lambda_warm_start<
    F: CustomFamily + Clone + Send + Sync + 'static,
>(
    family: &F,
    raw_specs: &[ParameterBlockSpec],
    options: &BlockwiseFitOptions,
) -> Result<(Vec<Array1<f64>>, bool, usize), CustomFamilyError> {
    // The same channel wiring the outer entry installs (#558).
    let wired = wire_output_channels(family, raw_specs)?;
    let raw_specs: &[ParameterBlockSpec] = wired.as_deref().unwrap_or(raw_specs);
    let canonical =
        gam_identifiability::canonical::canonicalize_for_identifiability_with_operating_scalars(
            raw_specs,
            &pre_fit_coefficient_coordinates(family, raw_specs),
            pre_fit_operating_scalars(family, raw_specs)?,
        )?;
    let specs: &[ParameterBlockSpec] = &canonical.reduced_specs;
    let penalty_counts = validate_blockspecs(specs)?;
    crate::inner_blockwise_fit::refuse_non_finite_declared_joint_curvature(family, specs)?;
    let rho = flatten_log_lambdas(specs);
    let per_block = split_log_lambdas(&rho, &penalty_counts)?;
    let inner = inner_blockwise_fit(family, specs, &per_block, options, None)?;
    let theta_blocks: Vec<Array1<f64>> = inner
        .block_states
        .iter()
        .map(|state| state.beta.clone())
        .collect();
    let block_beta = canonical.gauge.lift_block_betas(&theta_blocks);
    if !block_beta
        .iter()
        .flat_map(|beta| beta.iter())
        .all(|value| value.is_finite())
    {
        return Err(CustomFamilyError::Optimization {
            context: "fit_custom_family_fixed_log_lambda_warm_start",
            reason: "fixed-log-lambda warm start produced non-finite coefficients".to_string(),
        });
    }
    Ok((block_beta, inner.converged, inner.cycles))
}

