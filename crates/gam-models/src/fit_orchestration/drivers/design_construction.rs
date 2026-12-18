// #1521: `build_term_collection_design` and its term-design subgraph were
// relocated DOWN into `gam_terms::smooth` (see `gam_terms::smooth::term_design`).
// The joint-build variants below STAY here: they return a `gam_solve`
// `EstimationError` / call `freeze_term_collection_from_design`
// (`spatial_optimization.rs`), so they belong to the gam-models orchestration
// tier. They reach the relocated `build_term_collection_design_with_policy` /
// `build_term_collection_design` via the module's `use gam_terms::smooth::*`.
pub fn build_term_collection_designs_joint(
    data: ArrayView2<'_, f64>,
    specs: &[TermCollectionSpec],
) -> Result<Vec<TermCollectionDesign>, BasisError> {
    for spec in specs {
        validate_term_collection_finite_inputs(data, spec)?;
    }
    let smooth_blocks = specs
        .iter()
        .map(|spec| spec.smooth_terms.clone())
        .collect::<Vec<_>>();
    let planned_blocks = plan_joint_spatial_centers_for_term_blocks(data, &smooth_blocks)?;
    let policy = gam_runtime::resource::ResourcePolicy::default_library();
    let mut out = Vec::with_capacity(specs.len());
    for (spec, planned_terms) in specs.iter().zip(planned_blocks.into_iter()) {
        let mut planned_spec = spec.clone();
        planned_spec.smooth_terms = planned_terms;
        out.push(build_planned_term_collection_design(
            data,
            &planned_spec,
            &policy,
        )?);
    }
    Ok(out)
}

pub fn build_term_collection_designs_and_freeze_joint(
    data: ArrayView2<'_, f64>,
    specs: &[TermCollectionSpec],
) -> Result<(Vec<TermCollectionDesign>, Vec<TermCollectionSpec>), EstimationError> {
    let designs = build_term_collection_designs_joint(data, specs)?;
    let mut resolved_specs = Vec::with_capacity(specs.len());
    for (spec, design) in specs.iter().zip(designs.iter()) {
        resolved_specs.push(freeze_term_collection_from_design(spec, design)?);
    }
    Ok((designs, resolved_specs))
}

pub fn fit_term_collection_forspec(
    data: ArrayView2<'_, f64>,
    y: ArrayView1<'_, f64>,
    weights: ArrayView1<'_, f64>,
    offset: ArrayView1<'_, f64>,
    spec: &TermCollectionSpec,
    family: LikelihoodSpec,
    options: &FitOptions,
) -> Result<FittedTermCollection, EstimationError> {
    fit_term_collection_forspecwith_heuristic_log_lambdas(
        data, y, weights, offset, spec, None, family, options,
    )
}

fn fit_term_collection_forspecwith_heuristic_log_lambdas(
    data: ArrayView2<'_, f64>,
    y: ArrayView1<'_, f64>,
    weights: ArrayView1<'_, f64>,
    offset: ArrayView1<'_, f64>,
    spec: &TermCollectionSpec,
    heuristic_log_lambdas: Option<&[f64]>,
    family: LikelihoodSpec,
    options: &FitOptions,
) -> Result<FittedTermCollection, EstimationError> {
    let base_design =
        build_term_collection_design_with_policy(data, spec, &options.resource_policy)?;
    fit_term_collection_on_realized_design(
        y,
        weights,
        offset,
        spec,
        &base_design,
        heuristic_log_lambdas,
        family,
        options,
    )
}

/// Refit `spec` starting from a converged fit's own smoothing coordinates.
///
/// The seed is `fitted.log_lambdas`, the coordinate the outer search reads, and
/// never the physical `lambdas` derived from it (#2902 row 9). The returned spec is
/// frozen from the refitted design, because a saved model replays that spec: `spec`
/// itself may have moved since it was frozen, which leaves its charts stale.
fn refit_term_collection_at_fitted_strengths(
    data: ArrayView2<'_, f64>,
    y: ArrayView1<'_, f64>,
    weights: ArrayView1<'_, f64>,
    offset: ArrayView1<'_, f64>,
    spec: &TermCollectionSpec,
    fitted: &UnifiedFitResult,
    family: LikelihoodSpec,
    options: &FitOptions,
) -> Result<FittedTermCollectionWithSpec, EstimationError> {
    let FittedTermCollection { fit, design } =
        fit_term_collection_forspecwith_heuristic_log_lambdas(
            data,
            y,
            weights,
            offset,
            spec,
            fitted.log_lambdas.as_slice(),
            family,
            options,
        )?;
    let resolvedspec = freeze_term_collection_from_design(spec, &design)?;
    Ok(FittedTermCollectionWithSpec { fit, design, resolvedspec, kappa_timing: None })
}

fn fit_term_collection_on_realized_design(
    y: ArrayView1<'_, f64>,
    weights: ArrayView1<'_, f64>,
    offset: ArrayView1<'_, f64>,
    spec: &TermCollectionSpec,
    design: &TermCollectionDesign,
    heuristic_log_lambdas: Option<&[f64]>,
    family: LikelihoodSpec,
    options: &FitOptions,
) -> Result<FittedTermCollection, EstimationError> {
    let effective_offset = design
        .compose_offset(offset, "term-collection fit")
        .map_err(EstimationError::BasisError)?;
    let offset = effective_offset.view();
    let carried_start = options
        .start_log_strengths
        .as_ref()
        .filter(|start| start.len() == design.penaltyinfo.len())
        .map(|start| {
            start
                .iter()
                .zip(&design.penaltyinfo)
                .map(|(strength, block)| strength + block.penalty.normalization_scale.ln())
                .collect::<Vec<_>>()
        });
    let heuristic_log_lambdas = heuristic_log_lambdas.or(carried_start.as_deref());
    if spec.has_bounded_linear_terms() {
        return fit_bounded_term_collection_with_design(
            y,
            weights,
            offset,
            spec,
            design,
            heuristic_log_lambdas,
            family,
            options,
        );
    }
    let base_fit_opts = FitOptions {
        shaped_curves: shaped_curves(design)?,
        ..adaptive_fit_options_base(options, design)
    };
    let fitted = FittedTermCollection {
        fit: fit_gamwith_heuristic_log_lambdas(
            design.design.clone(),
            y,
            weights,
            offset,
            &design.penalties,
            heuristic_log_lambdas,
            family.clone(),
            &base_fit_opts,
        )?,
        design: design.clone(),
    };
    // The solver's tolerance is absolute in its own coefficient unit, which only the
    // posterior carries. A fit for the evidence alone has none and is never returned.
    if !base_fit_opts.evidence_only {
        enforce_term_constraint_feasibility(&fitted.design, &fitted.fit)?;
    }
    Ok(fitted)
}

fn adaptive_fit_options_base(options: &FitOptions, design: &TermCollectionDesign) -> FitOptions {
    FitOptions {
        nullspace_dims: design.nullspace_dims.clone(),
        linear_constraints: design.linear_constraints.clone(),
        ..options.clone()
    }
}

/// The curves of the smooths with a shape. `None` where another constraint is in the model, a shape
/// is not that of a curve of one covariate, or a part of a curve carries no penalty: a flat curve
/// would then have infinite weight against the others.
fn shaped_curves(design: &TermCollectionDesign) -> Result<Option<ShapedCurves>, EstimationError> {
    let Some(constraints) = &design.linear_constraints else {
        return Ok(None);
    };
    let width = design.design.ncols();
    let first = width - design.smooth.total_smooth_cols();
    let mut held = Vec::new();
    for term in &design.smooth.terms {
        let Some(rows) = &term.linear_constraints_local else {
            continue;
        };
        let mean_square = spline_mean_square(&term.metadata).map_err(EstimationError::BasisError)?;
        let Some(mean_square) = mean_square.filter(|_| term.wald_unpenalized_dim() == 0) else {
            return Ok(None);
        };
        held.push((first + term.coeff_range.start, &rows.a, mean_square));
    }
    if held.iter().map(|(_, rows, _)| rows.nrows()).sum::<usize>() != constraints.a.nrows() {
        return Ok(None);
    }
    let curves: Vec<ShapedCurve<'_>> = held
        .iter()
        .map(|(first, rows, mean_square)| ShapedCurve { first: *first, rows, mean_square })
        .collect();
    ShapedCurves::of(width, &curves).map_err(EstimationError::InvalidInput)
}

fn enforce_term_constraint_feasibility(
    design: &TermCollectionDesign,
    fit: &UnifiedFitResult,
) -> Result<(), EstimationError> {
    // Geometric (per-row-scaled) tolerance: the solver's own primal-feasibility
    // contract `ACTIVE_SET_PRIMAL_FEASIBILITY_TOL`, which the in-solver acceptance
    // gate and the `fit.constraint_kkt` diagnostic both read. Lower-bound rows are
    // unit-norm (a_i = e_i), so the scaled and raw violations coincide there, and
    // linear-inequality rows are divided by ‖a_i‖ below. A B-spline
    // endpoint-derivative clamp at k = 12 carries ‖a_i‖ ≈ 38, so a raw residual of
    // 1e-6 is 2.6e-8 in geometric units. Auditing a completed fit against a
    // different number than the one it was accepted at is the inconsistency that
    // made well-conditioned clamped fits get rejected after they completed cleanly.
    let tol = fit
        .geometry
        .as_ref()
        .and_then(|geometry| geometry.constrained_posterior.as_ref())
        .map_or(gam_solve::pirls::ACTIVE_SET_PRIMAL_FEASIBILITY_TOL, |posterior| {
            posterior.feasibility_tolerance()
        });
    let smooth_start = design
        .design
        .ncols()
        .saturating_sub(design.smooth.total_smooth_cols());
    let mut violations: Vec<String> = Vec::new();
    for term in &design.smooth.terms {
        let gr = (smooth_start + term.coeff_range.start)..(smooth_start + term.coeff_range.end);
        let beta_local = fit.beta.slice(s![gr.clone()]).to_owned();
        if let Some(lin) = term.linear_constraints_local.as_ref() {
            let mut worst = 0.0_f64;
            let mut worstrow = 0usize;
            for i in 0..lin.a.nrows() {
                let norm = lin.a.row(i).dot(&lin.a.row(i)).sqrt();
                let inv = if norm > 0.0 { 1.0 / norm } else { 0.0 };
                let s = (lin.a.row(i).dot(&beta_local) - lin.b[i]) * inv;
                let viol = (-s).max(0.0);
                if viol > worst {
                    worst = viol;
                    worstrow = i;
                }
            }
            if worst > tol {
                violations.push(format!(
                    "term='{}' kind=linear-inequality maxviolation={:.3e} row={}",
                    term.name, worst, worstrow
                ));
            }
        }
    }

    if !violations.is_empty() {
        let mut msg = format!(
            "constraint violation after fit ({} violating term constraints): {}",
            violations.len(),
            violations.join(" | ")
        );
        if let Some(kkt) = fit.constraint_kkt.as_ref() {
            msg.push_str(&format!(
                "; KKT[primal={:.3e}, dual={:.3e}, comp={:.3e}, stat={:.3e}]{}",
                kkt.primal_feasibility,
                kkt.dual_feasibility,
                kkt.complementarity,
                kkt.stationarity,
                // `stat` here is `‖grad − Aᵀλ‖∞`; on a refused cone projection
                // no λ was ever computed, so say so rather than letting the
                // number stand as a residual (#2601).
                kkt.cone_projection_note()
            ));
        }
        return Err(EstimationError::ParameterConstraintViolation(msg));
    }
    Ok(())
}

pub(crate) fn spatial_length_scale_term_indices(spec: &TermCollectionSpec) -> Vec<usize> {
    spec.smooth_terms
        .iter()
        .enumerate()
        .filter_map(|(idx, _)| spatial_term_supports_hyper_optimization(spec, idx).then_some(idx))
        .collect()
}

/// The scalar a multi-start / candidate comparison ranks one realized fit by.
///
/// The REML/LAML score is the criterion the outer search itself minimizes, so
/// it is what a comparison between two realized fits must use when it exists.
/// A route that produced no outer score (a fixed-ρ path, or a family whose
/// criterion is not assembled) still has a penalized deviance, and
/// `½·deviance + ½·stable_penalty_term` is the same objective up to the terms
/// those routes do not form. A non-finite score is `+∞`, i.e. never preferred,
/// which is what makes this usable as a plain `total_cmp` key.
fn fit_score(fit: &UnifiedFitResult) -> f64 {
    if let Some(score) = fit.reml_score().filter(|value| value.is_finite()) {
        return score;
    }
    let score = 0.5 * fit.deviance + 0.5 * fit.stable_penalty_term;
    if score.is_finite() {
        score
    } else {
        f64::INFINITY
    }
}

/// Classify an outer-evaluation error as a *recoverable trial-point
/// infeasibility* versus a genuine fatal failure.
///
/// The spatial-κ / anisotropy outer optimizer probes a sequence of trial
/// hyperparameters. At an extreme trial point the realized kernel design or
/// its ψ-derivatives may simply be non-constructible — e.g. a learned
/// per-axis log-scale stretches the anisotropic distance `r = |Λh|` until the
/// Duchon polyharmonic blocks `r^(2m−d)` overflow, or a degenerate metric
/// collapses two centers onto a non-C² collision. Those points lie outside
/// the model's feasible domain; the principled response is to treat them like
/// the cost-only path already does (objective `+∞`) so the line-search /
/// trust-region solver retreats, rather than aborting the entire REML fit.
///
/// A `BasisError` is exactly this class: it means "the basis/design cannot be
/// built at this hyperparameter". The same retreat semantics also apply when a
/// trial reaches the inner solve but produces a singular/unstable curvature:
/// those cases are reported by the shared inner-solve retreat classifier, or
/// by the final fit validator when an inference-only matrix derived from
/// `H⁻¹` (not the fitted mean coefficients themselves) becomes non-finite.
/// Everything else (layout/topology invariants, over-parameterization, and
/// arbitrary invalid inputs) stays fatal so genuine bugs are never masked.
fn is_recoverable_trial_point_error(err: &EstimationError) -> bool {
    // The producer's own verdict, and nothing else. The non-finite
    // inference-matrix case that used to be recovered here by matching
    // `"must be finite"` against three field names now arrives as
    // `TrialPointRefused` from `validate_all_finite_trial_point` (#2593). A
    // verdict carried in prose is one `format!` away from silently changing
    // meaning, and this driver was the third place in the workspace maintaining
    // its own answer to a question the producer had already answered
    // (#2531/#2590/#2553).
    matches!(err, EstimationError::BasisError(_)) || err.is_trial_point_infeasible()
}

#[cfg(test)]
mod spatial_trial_recovery_tests {
    use super::*;

    #[test]
    fn nonfinite_frequentist_covariance_is_recoverable_trial_point() {
        // Exactly what `validate_all_finite_trial_point` produces, including
        // the unchanged message text.
        let err = EstimationError::TrialPointRefused {
            reason: "fit_result.beta_covariance_frequentist[0] must be finite, got NaN".to_string(),
        };

        assert!(
            is_recoverable_trial_point_error(&err),
            "singular trial-point curvature should make spatial κ retreat, not abort"
        );
        // The same TEXT as an `InvalidInput` must NOT be recoverable: the
        // verdict now comes from the variant, so prose can no longer buy it.
        assert!(
            !is_recoverable_trial_point_error(&EstimationError::InvalidInput(
                "fit_result.beta_covariance_frequentist[0] must be finite, got NaN".to_string(),
            )),
            "recoverability must come from the producer's variant, not from the message"
        );
    }

    #[test]
    fn a_trial_inner_non_convergence_still_retreats_and_only_a_fit_ending_one_is_fatal_2943() {
        // A κ trial whose inner solve did not certify is valley escape: the
        // producer's refusal, now carrying its budget and carrying block, must
        // still make the spatial driver retreat to another κ.
        let refusal = gam_problem::CustomFamilyError::InnerSolveNotConverged {
            cycles: 8,
            terminal: None,
            kkt_residual: Some(1.081e3),
            kkt_tol: Some(5.352e-2),
            theta_dim: 2,
            rho_dim: 2,
            psi_dim: 0,
            cycle_budget: Some(8),
            carrying_block: Some("slope_surface".to_string()),
        };
        assert!(
            is_recoverable_trial_point_error(&EstimationError::CustomFamily(refusal.clone())),
            "an uncertified trial must let the spatial κ search retreat, not abort the fit"
        );
        // The fit-ending form is minted only where a fit is handed to its caller,
        // with no search left above it; the driver must not treat it as a trial.
        let ended = gam_problem::CustomFamilyError::fit_ended_without_certified_inner_mode(refusal);
        assert!(
            !is_recoverable_trial_point_error(&EstimationError::CustomFamily(ended)),
            "a fit that has ended is not a trial point"
        );
    }

    #[test]
    fn arbitrary_invalid_input_remains_fatal_trial_point_error() {
        let err = EstimationError::InvalidInput("outer rho bounds are invalid".to_string());

        assert!(
            !is_recoverable_trial_point_error(&err),
            "the spatial κ recovery gate must not mask unrelated invalid inputs"
        );
    }

    #[test]
    fn spatial_value_probe_classifier_matches_derivative_lane() {
        // The contract is an AGREEMENT: the value-probe lane must answer with a
        // typed refusal — a variant `is_trial_point_infeasible` recognizes, still
        // carrying its reason — on exactly the errors the derivative lane calls
        // recoverable, and propagate every other error unchanged. No +∞ cost: a
        // sentinel names no reason, so three walls read "non-finite cost" and
        // nothing else (#2735). Asserting the agreement over a table — rather
        // than pinning one hand-picked error per outcome — is what keeps this
        // gate honest when the producer's verdict moves.
        //
        // #2593 moved that verdict from the message text to the error VARIANT
        // (`TrialPointRefused`), which is what the sibling
        // `nonfinite_frequentist_covariance_is_recoverable_trial_point` pins.
        // This fixture still carried the pre-#2593 premise — it built the
        // non-finite-covariance refusal as an `InvalidInput` and demanded a
        // retreat — so it asserted the exact opposite of its own sibling on the
        // same input, and the two could not both hold. The table below carries
        // both variants with the SAME prose, so the "prose cannot buy
        // recoverability" rule is now part of this gate rather than only of the
        // sibling's.
        let nonfinite_covariance =
            "fit_result.beta_covariance_frequentist[0] must be finite, got NaN";
        let unrelated = "outer rho bounds are invalid";
        let cases = [
            EstimationError::TrialPointRefused {
                reason: nonfinite_covariance.to_string(),
            },
            // A design that cannot be built at this trial hyperparameter — the
            // other half of `is_recoverable_trial_point_error`'s verdict.
            EstimationError::BasisError(gam_problem::BasisError::DegenerateRange(8)),
            EstimationError::InvalidInput(nonfinite_covariance.to_string()),
            EstimationError::InvalidInput(unrelated.to_string()),
        ];

        for error in cases {
            let message = error.to_string();
            let derivative_lane_recovers = is_recoverable_trial_point_error(&error);
            let typed = classify_spatial_value_probe_failure(error);
            if derivative_lane_recovers {
                assert!(
                    typed.is_trial_point_infeasible(),
                    "the value probe must carry {message:?} as a typed refusal the outer \
                     consumers retreat from; got {typed}"
                );
                assert!(
                    typed.to_string().contains(&message),
                    "the refusal must keep its reason: {message:?} became {typed}"
                );
            } else {
                assert!(
                    !typed.is_trial_point_infeasible(),
                    "the value probe turned the fatal {message:?} into a refusal"
                );
                assert_eq!(
                    typed.to_string(),
                    message,
                    "a fatal failure must be propagated unchanged, not reworded"
                );
            }
        }
    }
}

fn external_opts_for_design(
    family: &LikelihoodSpec,
    design: &TermCollectionDesign,
    options: &FitOptions,
) -> ExternalOptimOptions {
    ExternalOptimOptions {
        family: family.clone(),
        fit: adaptive_fit_options_base(options, design),
    }
}

/// Evaluate the joint REML cost, gradient, and Hessian result at a given θ = [ρ, ψ]
/// for a single-block term collection with spatial hyperparameters.
///
/// This provides a direct evaluation of the profiled REML objective using the
/// external-caller interface, which exposes exact cost/gradient/Hessian without
/// running the full outer smoothing loop. The returned tuple is
/// `(cost, gradient, hessian)` in the joint [ρ, ψ] space.
fn evaluate_joint_reml_outer_eval_at_theta(
    evaluator: &mut gam_solve::estimate::ExternalJointHyperEvaluator<'_>,
    design: &TermCollectionDesign,
    theta: &Array1<f64>,
    rho_dim: usize,
    hyper_dirs: Vec<gam_solve::estimate::reml::DirectionalHyperParam>,
    warm_start_beta: Option<ArrayView1<'_, f64>>,
    order: gam_solve::rho_optimizer::OuterEvalOrder,
    design_revision: Option<u64>,
) -> Result<(f64, Array1<f64>, Option<Array2<f64>>), EstimationError> {
    evaluator.evaluate_with_order(
        &design.design,
        &design.penalties,
        &design.nullspace_dims,
        design.linear_constraints.as_ref(),
        theta,
        rho_dim,
        hyper_dirs,
        warm_start_beta,
        "evaluate_joint_reml_outer_eval_at_theta",
        order,
        design_revision,
    )
}

/// The error an incremental κ rebuild reports when the realizer cannot put a
/// term back into its collection's identifiability gauge (#2747).
///
/// A trial ψ at which the term's block lies numerically inside the constraint
/// span cannot be placed, so the model does not exist at that trial: the search
/// retreats, as for a penalty that is not PSD there, instead of aborting the fit
/// (gam#2959). Any other placement failure is a defect and stays fatal.
fn collection_gauge_placement_error(
    name: &str,
    trial_report: &str,
    error: gam_terms::basis::BasisError,
) -> EstimationError {
    if matches!(
        error,
        gam_terms::basis::BasisError::CollectionGaugeNotOrthogonal { .. }
    ) {
        EstimationError::TrialPointRefused {
            reason: format!(
                "term '{name}' cannot be placed in its collection's identifiability gauge at \
                 this psi ({trial_report}): {error}"
            ),
        }
    } else {
        EstimationError::InvalidInput(format!(
            "term '{name}' could not be returned to its collection's identifiability gauge \
             after an incremental rebuild: {error}"
        ))
    }
}

fn try_build_spatial_term_log_kappa_derivativeinfo(
    data: ArrayView2<'_, f64>,
    resolvedspec: &TermCollectionSpec,
    design: &TermCollectionDesign,
    term_idx: usize,
) -> Result<Option<SpatialPsiDerivative>, EstimationError> {
    let Some((
        global_range,
        total_p,
        x_psi_local,
        x_psi_psi_local,
        s_psi_components_local,
        s_psi_psi_components_local,
        implicit_operator,
    )) = try_build_spatial_term_log_kappa_derivative(data, resolvedspec, design, term_idx)?
    else {
        return Ok(None);
    };
    let Some(penalty_range) = design
        .smooth_term_penalty_range(term_idx)
        .map_err(EstimationError::InvalidInput)?
    else {
        return Ok(None);
    };
    let penalty_start = penalty_range.start;
    if s_psi_components_local.is_empty() || s_psi_psi_components_local.is_empty() {
        return Ok(None);
    }
    if s_psi_components_local.len() != s_psi_psi_components_local.len() {
        return Ok(None);
    }
    let penalty_indices = (0..s_psi_components_local.len())
        .map(|j| penalty_start + j)
        .collect::<Vec<_>>();
    Ok(Some(SpatialPsiDerivative {
        penalty_indices,
        global_range,
        total_p,
        x_psi_local,
        s_psi_components_local,
        x_psi_psi_local,
        s_psi_psi_components_local,
        aniso_group_id: None,
        aniso_cross_designs: None,
        aniso_cross_penalty_provider: None,
        implicit_operator,
        implicit_axis: 0,
    }))
}

pub(crate) fn try_build_spatial_log_kappa_derivativeinfo_list(
    data: ArrayView2<'_, f64>,
    resolvedspec: &TermCollectionSpec,
    design: &TermCollectionDesign,
    spatial_terms: &[usize],
) -> Result<Option<Vec<SpatialPsiDerivative>>, EstimationError> {
    let mut out = Vec::new();
    let mut aniso_gid = 0usize;
    for &term_idx in spatial_terms {
        if spatial_term_uses_per_axis_psi(resolvedspec, term_idx) {
            if let Some(entries) = try_build_spatial_term_log_kappa_aniso_derivativeinfos(
                data,
                resolvedspec,
                design,
                term_idx,
                aniso_gid,
            )? {
                aniso_gid += 1;
                out.extend(entries);
                continue;
            } else {
                // The enrollment predicate said `d` axes and the producer could
                // not supply them. Falling back to the isotropic builder here
                // would answer a `d`-coordinate question with one coordinate,
                // so the whole list declines — and says which term did it,
                // because the caller turns this into "spatial kappa
                // optimization is unavailable for one or more eligible spatial
                // terms", which names none of them.
                log::debug!(
                    "[spatial-kappa] term {term_idx}: enrolled for per-axis ψ but its per-axis \
                     derivative producer declined; the joint κ route is unavailable for this fit"
                );
                return Ok(None);
            }
        }
        let Some(info) =
            try_build_spatial_term_log_kappa_derivativeinfo(data, resolvedspec, design, term_idx)?
        else {
            log::debug!(
                "[spatial-kappa] term {term_idx}: isotropic ψ derivative producer declined; the \
                 joint κ route is unavailable for this fit"
            );
            return Ok(None);
        };
        out.push(info);
    }
    Ok(Some(out))
}

/// For an aniso term with d axes, produce d `SpatialPsiDerivative` entries.
fn try_build_spatial_term_log_kappa_aniso_derivativeinfos(
    data: ArrayView2<'_, f64>,
    resolvedspec: &TermCollectionSpec,
    design: &TermCollectionDesign,
    term_idx: usize,
    aniso_group_id: usize,
) -> Result<Option<Vec<SpatialPsiDerivative>>, EstimationError> {
    let Some(smooth_term) = design.smooth.terms.get(term_idx) else {
        return Ok(None);
    };
    let Some(termspec) = resolvedspec.smooth_terms.get(term_idx) else {
        return Ok(None);
    };
    let mut aniso_result = match &termspec.basis {
        SmoothBasisSpec::Sphere { .. } => return Ok(None),
        SmoothBasisSpec::Matern {
            feature_cols,
            spec,
            input_scale,
        } => {
            let mut x = select_columns(data, feature_cols).map_err(EstimationError::from)?;
            let mut spec_operator = spec.clone();
            if let Some(scale) = input_scale {
                scale.standardize(&mut x);
                let length_scale = spec.length_scale.resolved().ok_or_else(|| {
                    EstimationError::InvalidInput(
                        "anisotropic Matérn Auto length_scale reached derivative construction \
                         unresolved"
                            .to_string(),
                    )
                })?;
                spec_operator.length_scale.set_resolved(
                    scale
                        .to_standardized_units(gam_terms::OriginalUnits::new(length_scale))
                        .standardized_value(),
                );
            }
            // The jet is built in the FITTED coefficient chart. The incremental
            // realizer hands this builder a spec whose identifiability the freeze
            // wrote in the TERM-LOCAL chart `z_local` (gam#2760, #3001) so that a design
            // REBUILD can apply the collection gauge's fixed `T0` itself; the
            // design the criterion is built on lives in the composition
            // `z_local · T0` the realized term's metadata records. Built on
            // `z_local`, the jet has the fitted WIDTH whenever `T0` is square
            // (the Residualize arm), so nothing declines and the ψ-gradient is
            // silently wrong: measured on the #1379 seed-3 fixture, the same θ
            // and the same cost (−138.0325036) gave ∂V/∂ψ = −2.949e4 here
            // against +0.2253 from the composed chart (central differences
            // +0.2249), and the line search walked uphill for 50 attempts. The
            // Duchon arm below already replays its chart from metadata.
            if let BasisMetadata::Matern {
                identifiability_transform: Some(transform),
                ..
            } = &smooth_term.metadata
            {
                spec_operator.identifiability = MaternIdentifiability::FrozenTransform {
                    transform: transform.clone(),
                };
            }
            build_matern_basis_log_kappa_aniso_derivatives(x.view(), &spec_operator)
                .map_err(EstimationError::from)?
        }
        // gam#2735 — the hybrid Duchon's per-axis η, on the SAME frozen chart
        // the isotropic arm replays (`try_build_spatial_term_log_kappa_derivative`
        // does the identical `radial_reparam` restore for the same reason,
        // #1355): centers, identifiability transform and collocation points all
        // come from the realized design's metadata, so the ψ-jet differentiates
        // exactly the design and penalties the criterion is built on.
        SmoothBasisSpec::Duchon {
            feature_cols,
            spec,
            input_scale,
        } => {
            let mut x = select_columns(data, feature_cols).map_err(EstimationError::from)?;
            let mut spec_local = spec.clone();
            if let Some(scale) = input_scale {
                scale.standardize(&mut x);
                // The scale keeps its provenance (auto vs fixed); only its resolved
                // numeric value changes units.
                spec_local.length_scale = spec.length_scale.map(|mut length| {
                    if let Some(value) = length.resolved() {
                        length.set_resolved(
                            scale
                                .to_standardized_units(gam_terms::OriginalUnits::new(value))
                                .standardized_value(),
                        );
                    }
                    length
                });
            }
            let BasisMetadata::Duchon {
                centers,
                identifiability_transform,
                radial_reparam,
                aniso_log_scales,
                ..
            } = &smooth_term.metadata
            else {
                log::debug!(
                    "[spatial-kappa] term {term_idx}: per-axis ψ declined -- a Duchon spec whose \
                     realized design does not carry Duchon metadata"
                );
                return Ok(None);
            };
            if spec_local.radial_reparam.is_none() {
                spec_local.radial_reparam = radial_reparam.clone();
            }
            // The realized anisotropy: the forward build centres the requested η
            // (`centered_aniso_contrasts`) and records the centred vector in the
            // metadata, so the derivative is taken at the design that shipped
            // rather than at an uncentred request.
            if let Some(resolved) = aniso_log_scales.as_ref() {
                spec_local.aniso_log_scales = Some(resolved.clone());
            }
            gam_terms::basis::build_duchon_basis_log_kappa_aniso_derivatives(
                x.view(),
                &spec_local,
                centers.view(),
                identifiability_transform.as_ref(),
                &mut BasisWorkspace::default(),
            )
            .map_err(EstimationError::from)?
        }
        _ => return Ok(None),
    };
    // Get number of axes from the shared operator when available; otherwise
    // fall back to the dense design list.
    let d = if let Some(ref op) = aniso_result.implicit_operator {
        op.n_axes()
    } else if !aniso_result.design_first.is_empty() {
        aniso_result.design_first.len()
    } else {
        0
    };
    if d == 0 {
        log::debug!(
            "[spatial-kappa] term {term_idx}: per-axis ψ declined -- the producer reported zero \
             axes (no implicit operator and no dense design list)"
        );
        return Ok(None);
    }
    let Some(penalty_range) = design
        .smooth_term_penalty_range(term_idx)
        .map_err(EstimationError::InvalidInput)?
    else {
        log::debug!(
            "[spatial-kappa] term {term_idx}: per-axis ψ declined -- the realized design exposes \
             no penalty range for this term"
        );
        return Ok(None);
    };
    let penalty_start = penalty_range.start;
    let p_total = design.design.ncols();
    let smooth_start = p_total.saturating_sub(design.smooth.total_smooth_cols());
    let global_range = (smooth_start + smooth_term.coeff_range.start)
        ..(smooth_start + smooth_term.coeff_range.end);
    // CANDIDATE → FITTED alignment (#2750). The ψ producer emits one derivative
    // block per EMITTED penalty candidate, in the builder's original order; the
    // realized design keeps only the survivors of `filter_penalty_candidates`,
    // and `ActivePenaltyInfo::original_index` is the map between them. Zipping
    // the emitted blocks positionally against `penalty_start + j` was correct
    // only while nothing was ever dropped: once a term lost its null-component
    // candidate at a long range, the fit aborted with `penalty_index for dir 0 out of bounds: 1 >= 1`.
    // Selecting the survivors here, once, keeps every downstream zip positional.
    //
    // The Duchon producer is the exception, and deliberately: its penalty
    // ψ-derivative builders run `filter_penalty_candidates` themselves, on the
    // same candidates the design filtered, so they emit the ACTIVE list already
    // — the identical convention its isotropic sibling
    // (`try_build_spatial_term_log_kappa_derivativeinfo`) relies on when it zips
    // positionally against `penalty_start + j`. Re-selecting by
    // `original_index` there would index an active list with emitted indices.
    // The equal-length check below is what makes the two conventions
    // distinguishable rather than merely asserted (gam#2735).
    let emitted = aniso_result.penalties_first[0].len();
    let producer_emits_active_list = matches!(&termspec.basis, SmoothBasisSpec::Duchon { .. });
    let keep: Vec<usize> = if producer_emits_active_list {
        if emitted != smooth_term.active_penalties.len() {
            log::debug!(
                "[spatial-kappa] term {term_idx}: per-axis ψ declined -- the Duchon producer \
                 emitted {emitted} active penalty block(s) but the realized design carries {} \
                 ({:?}); the joint κ route is unavailable for this fit",
                smooth_term.active_penalties.len(),
                smooth_term
                    .active_penalties
                    .iter()
                    .map(|active| active.info.source.clone())
                    .collect::<Vec<_>>()
            );
            return Ok(None);
        }
        (0..emitted).collect()
    } else {
        smooth_term
            .active_penalties
            .iter()
            .map(|active| active.info.original_index)
            .collect()
    };
    if keep.is_empty() || keep.iter().any(|&index| index >= emitted) {
        log::debug!(
            "[spatial-kappa] term {term_idx}: per-axis ψ declined -- candidate→fitted map \
             {keep:?} does not index the {emitted} emitted block(s)"
        );
        return Ok(None);
    }
    let penalty_indices: Vec<usize> = (0..keep.len()).map(|j| penalty_start + j).collect();
    let penalties_cross_provider = aniso_result.penalties_cross_provider.clone();
    /// Take the emitted per-candidate blocks and keep only the fitted ones, in
    /// fitted order. Consumes the source so no `(n × p)` block is cloned.
    fn select_fitted<T>(blocks: Vec<T>, keep: &[usize]) -> Vec<T> {
        let mut slots: Vec<Option<T>> = blocks.into_iter().map(Some).collect();
        keep.iter()
            .filter_map(|&index| slots.get_mut(index).and_then(Option::take))
            .collect()
    }

    // The per-axis path has the same collection geometry as the isotropic
    // builder: keep the current coefficient chart fixed and left-project every
    // design jet into the collection's fixed row-space complement (gam#2760).
    // The shared implicit operator covers first, diagonal-second, and cross-
    // second axes; dense fallbacks are projected here by the identical object.
    if let Some(gauge) = smooth_term.collection_gauge.as_ref() {
        let projector =
            FixedRowSpaceProjector::from_constraint_block(gauge.constraint_block.view())
                .map_err(EstimationError::from)?;
        for matrix in aniso_result
            .design_first
            .iter_mut()
            .chain(aniso_result.design_second_diag.iter_mut())
        {
            if matrix.nrows() > 0 {
                projector
                    .project_matrix_in_place(matrix)
                    .map_err(EstimationError::from)?;
            }
        }
        if let Some(operator) = aniso_result.implicit_operator.take() {
            aniso_result.implicit_operator = Some(
                operator
                    .with_fixed_row_space_projection(projector)
                    .map_err(EstimationError::from)?,
            );
        }
    }

    // Dense first/diagonal-second matrices may be present even when the shared
    // operator is available. The operator remains the canonical source for
    // exact cross-axis second derivatives.
    let use_implicit_design = aniso_result.design_first.is_empty();
    let implicit_op_arc = aniso_result
        .implicit_operator
        .as_ref()
        .map(|op| std::sync::Arc::new(op.clone()));

    let mut entries = Vec::with_capacity(d);
    for a in 0..d {
        let (x_psi_local, x_psi_psi_local) = if use_implicit_design {
            // Implicit path: design-derivative matvecs will be dispatched through
            // the ImplicitDerivativeOp inside HyperDesignDerivative, so we do NOT
            // need to materialize the dense (n x p) matrices here.  Store empty
            // placeholders — they are never read when the implicit operator is
            // present (spatial_log_kappa_hyper_dirs_frominfo_list uses from_implicit).
            (Array2::<f64>::zeros((0, 0)), Array2::<f64>::zeros((0, 0)))
        } else {
            // Move the dense (n × p) matrices out of aniso_result instead of
            // cloning. Each axis index `a` is read exactly once across the
            // loop, and aniso_result is dropped at function exit, so leaving
            // empty placeholders behind in those vec slots is safe.
            let x_first = std::mem::take(&mut aniso_result.design_first[a]);
            let x_second = std::mem::take(&mut aniso_result.design_second_diag[a]);
            if x_first.ncols() != smooth_term.coeff_range.len() {
                return Ok(None);
            }
            (x_first, x_second)
        };
        let s_psi_components =
            select_fitted(std::mem::take(&mut aniso_result.penalties_first[a]), &keep);
        let s_psi_psi_components = select_fitted(
            std::mem::take(&mut aniso_result.penalties_second_diag[a]),
            &keep,
        );
        // Build cross-design entries for other axes b != a in this group.
        // These will be indexed by (b, cross_matrix) where b is the axis
        // offset within the d-entry block.
        // Cross-axis second derivatives are sourced from the shared operator,
        // so we only need placeholder entries to preserve the axis layout.
        let cross_designs = if implicit_op_arc.is_some() {
            let mut cd = Vec::with_capacity(d - 1);
            for b in 0..d {
                if b == a {
                    continue;
                }
                cd.push((b, Array2::<f64>::zeros((0, 0))));
            }
            cd
        } else {
            Vec::new()
        };
        let cross_penalty_provider = if d > 1 {
            let penalties_cross_provider = penalties_cross_provider.clone();
            let keep_cross = keep.clone();
            Some(std::sync::Arc::new(
                move |b_axis: usize| -> Result<
                    Vec<gam_terms::basis::PenaltyPsiDerivative>,
                    EstimationError,
                > {
                    if b_axis == a {
                        return Ok(Vec::new());
                    }
                    let (axis_lo, axis_hi) = if a < b_axis { (a, b_axis) } else { (b_axis, a) };
                    if let Some(provider) = penalties_cross_provider.as_ref() {
                        // Same candidate → fitted selection as the diagonal
                        // blocks above; the provider also answers in the
                        // builder's emitted order.
                        provider
                            .evaluate(axis_lo, axis_hi)
                            .map_err(EstimationError::from)
                            .map(|blocks| select_fitted(blocks, &keep_cross))
                    } else {
                        // No provider: either the pair is unregistered, or it
                        // was registered without data (early-return raw-operator
                        // paths). Both cases contribute no cross penalties.
                        Ok(Vec::new())
                    }
                },
            )
                as std::sync::Arc<
                    dyn Fn(
                            usize,
                        )
                            -> Result<Vec<gam_terms::basis::PenaltyPsiDerivative>, EstimationError>
                        + Send
                        + Sync
                        + 'static,
                >)
        } else {
            None
        };

        entries.push(SpatialPsiDerivative {
            penalty_indices: penalty_indices.clone(),
            global_range: global_range.clone(),
            total_p: p_total,
            x_psi_local,
            s_psi_components_local: s_psi_components,
            x_psi_psi_local,
            s_psi_psi_components_local: s_psi_psi_components,
            aniso_group_id: Some(aniso_group_id),
            aniso_cross_designs: if cross_designs.is_empty() {
                None
            } else {
                Some(cross_designs)
            },
            aniso_cross_penalty_provider: cross_penalty_provider,
            implicit_operator: implicit_op_arc.clone(),
            implicit_axis: a,
        });
    }
    Ok(Some(entries))
}

#[cfg(test)]
mod refit_seed_2902_tests {
    use super::*;
    use gam_solve::estimate::outer_eval_capture::{
        OuterSeedLayout, OuterSeedProbe, observe_next_outer_seed,
    };
    use gam_terms::basis::{
        BSplineBasisSpec, BSplineBoundaryConditions, BSplineIdentifiability, BSplineKnotSpec,
        OneDimensionalBoundary,
    };
    use std::sync::{Arc, Mutex};

    /// A refit returns the spec a saved model can replay: rebuilt on part of the
    /// training rows, it gives the rows of the fitted design. Moving a contrast
    /// marks the spec's chart stale, and a stale chart re-centres every column on
    /// the rows it is built from.
    #[test]
    fn a_refit_ships_the_spec_frozen_from_its_own_design() {
        let n = 160usize;
        let mut state = 0x5EED_0000_0017_u64;
        let mut unit = move || {
            ((gam_linalg::utils::splitmix64(&mut state) >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        };
        let rows = (0..n)
            .map(|_| {
                let (x1, x2) = (unit(), 3.0 * unit());
                let y = (5.0 * x1).sin() + 0.4 * x2 + 0.3 * (unit() - 0.5);
                csv::StringRecord::from([x1, x2, y].map(|value| format!("{value:.17e}")).to_vec())
            })
            .collect();
        let headers = ["x1", "x2", "y"].map(String::from).to_vec();
        let data = gam_data::encode_recordswith_inferred_schema(headers, rows)
            .expect("encode the surface");
        let config = crate::fit_orchestration::FitConfig {
            scale_dimensions: true,
            ..Default::default()
        };
        let materialized =
            crate::fit_orchestration::materialize("y ~ matern(x1, x2)", &data, &config)
                .expect("materialize the surface");
        let crate::fit_orchestration::FitRequest::Standard(request) = materialized.request else {
            panic!("expected a standard request");
        };
        let frame = request.data.view();
        let first = fit_term_collection_forspec(
            frame,
            request.y.view(),
            request.weights.view(),
            request.offset.view(),
            &request.spec,
            request.family.clone(),
            &request.options,
        )
        .expect("the first fit");
        let mut moved = freeze_term_collection_from_design(&request.spec, &first.design)
            .expect("freeze the first fit");
        set_spatial_aniso_log_scales(&mut moved, 0, vec![0.4, -0.4]).expect("move the contrast");
        let refit = refit_term_collection_at_fitted_strengths(
            frame,
            request.y.view(),
            request.weights.view(),
            request.offset.view(),
            &moved,
            &first.fit,
            request.family.clone(),
            &request.options,
        )
        .expect("the refit");
        let half = s![..n / 2, ..];
        let fitted_rows = refit.design.design.to_dense().slice(half).to_owned();
        let largest = |values: ndarray::ArrayD<f64>| {
            values.iter().fold(0.0_f64, |top, value| top.max(value.abs()))
        };
        // The largest gap in the design, and in the predictions against the fitted values.
        let replay_gaps = |spec: &TermCollectionSpec| {
            let rebuilt = build_term_collection_design(frame.slice(half), spec)
                .expect("rebuild on half of the rows")
                .design
                .to_dense();
            let gap = &rebuilt - &fitted_rows;
            let predicted = gap.dot(&refit.fit.beta);
            (largest(gap.into_dyn()), largest(predicted.into_dyn()))
        };
        let (design, predicted) = replay_gaps(&refit.resolvedspec);
        let (stale_design, stale_predicted) = replay_gaps(&moved);
        eprintln!(
            "[refit spec] largest gap in the design {design:.3e} (stale {stale_design:.3e}), \
             in the predictions {predicted:.3e} (stale {stale_predicted:.3e})"
        );
        assert!(design <= 1e-9, "the shipped spec replays another design: {design:.3e}");
        assert!(predicted <= 1e-9, "a training row is not predicted as fitted: {predicted:.3e}");
        assert!(stale_design > 1e-4, "the moved spec must be stale for this test to mean anything");
    }

    /// Far below the distance of its centers a Matérn smooth records the scales of its tension
    /// and its third-order penalty as zero, and no strength is known through them. A refit then
    /// starts these where a first fit does, and not at `NaN`.
    #[test]
    fn a_refit_carries_no_start_through_a_scale_recorded_as_zero() {
        let sites = ndarray::array![[0.0, 0.0], [1.0, 0.2], [0.3, 1.1], [1.4, 1.5], [2.2, 0.4]];
        let n = 60;
        let data = Array2::from_shape_fn((n, 2), |(row, axis)| sites[[row % 5, axis]]);
        let y = Array1::from_shape_fn(n, |row| (row % 5) as f64 + 0.1 * (row as f64).sin());
        let (weights, offset) = (Array1::<f64>::ones(n), Array1::<f64>::zeros(n));
        let spec = TermCollectionSpec {
            linear_terms: vec![],
            random_effect_terms: vec![],
            smooth_terms: vec![SmoothTermSpec {
                frozen_parametric_residualization: None,
                name: "matern".to_string(),
                basis: SmoothBasisSpec::Matern {
                    feature_cols: vec![0, 1],
                    spec: gam_terms::basis::MaternBasisSpec {
                        periodic: None,
                        center_strategy: gam_terms::basis::CenterStrategy::UserProvided(sites),
                        length_scale: gam_terms::basis::MaternLengthScale::fixed(1e-6),
                        nu: gam_terms::basis::MaternNu::FiveHalves,
                        include_intercept: false,
                        identifiability: gam_terms::basis::MaternIdentifiability::CenterSumToZero,
                        aniso_log_scales: None,
                    },
                    input_scale: None,
                },
                shape: ShapeConstraint::None.into(),
            }],
            level: Default::default(),
        };
        let design = build_term_collection_design(data.view(), &spec).expect("a Matérn design");
        // Every penalty has a start of its own, so none can take another's unnoticed.
        let own = |place: usize| 1.0 / (place + 1) as f64;
        let strengths: Vec<f64> = design
            .penaltyinfo
            .iter()
            .enumerate()
            .map(|(place, block)| own(place) - block.penalty.normalization_scale.ln())
            .collect();
        assert!(strengths.contains(&f64::INFINITY), "a scale must be zero here: {strengths:?}");
        assert!(strengths.iter().any(|value| value.is_finite()), "none is known: {strengths:?}");
        let start_of = |start_log_strengths: Option<Vec<f64>>| {
            let seen: Arc<Mutex<Option<OuterSeedLayout>>> = Arc::new(Mutex::new(None));
            let sink = Arc::clone(&seen);
            observe_next_outer_seed(
                0,
                Box::new(
                    move |probe: &mut dyn OuterSeedProbe| -> Result<(), EstimationError> {
                        *sink.lock().expect("the observer sink lock is not poisoned") = Some(probe.layout().clone());
                        Ok(())
                    },
                ),
            );
            let fitted = fit_term_collection_forspec(
                data.view(),
                y.view(),
                weights.view(),
                offset.view(),
                &spec,
                LikelihoodSpec::new(
                    ResponseFamily::Gaussian,
                    InverseLink::Standard(StandardLink::Identity),
                ),
                &FitOptions { start_log_strengths, ..FitOptions::default() },
            );
            let layout = seen
                .lock().expect("the observer sink lock is not poisoned")
                .take()
                .expect("the outer search entered a seed");
            (layout.native_seed.to_vec(), fitted.is_ok())
        };
        let ((cold, cold_ends), (carried, ends)) = (start_of(None), start_of(Some(strengths.clone())));
        assert_eq!((ends, carried.len()), (cold_ends, strengths.len()));
        for (place, strength) in strengths.iter().enumerate() {
            let expected = if strength.is_finite() { own(place) } else { cold[place] };
            let start = carried[place];
            assert!((start - expected).abs() < 1e-9, "{place}: {start} instead of {expected}");
        }
    }

    /// #2902 row 9: a refit seeded from a converged fit starts the outer search at
    /// that fit's own `ρ*`, bit for bit and strictly inside the declared domain.
    /// The spatial refits after κ selection passed the physical `lambdas`, which
    /// the outer search reads as log strengths, so the refit started at
    /// `clamp(e^{ρ*})` instead.
    #[test]
    fn a_refit_from_a_converged_fit_starts_at_its_log_strengths_2902() {
        let n = 120usize;
        let mut data = Array2::<f64>::zeros((n, 1));
        let mut y = Array1::<f64>::zeros(n);
        for i in 0..n {
            let x = i as f64 / (n as f64 - 1.0);
            data[[i, 0]] = x;
            y[i] = (0.4 + 1.2 * (2.0 * std::f64::consts::PI * x).sin())
                .exp()
                .round();
        }
        let weights = Array1::<f64>::ones(n);
        let offset = Array1::<f64>::zeros(n);
        let spec = TermCollectionSpec {
            linear_terms: vec![],
            random_effect_terms: vec![],
            smooth_terms: vec![SmoothTermSpec {
                frozen_parametric_residualization: None,
                name: "s".to_string(),
                basis: SmoothBasisSpec::BSpline1D {
                    feature_col: 0,
                    spec: BSplineBasisSpec {
                        degree: 3,
                        penalty_order: 2,
                        knotspec: BSplineKnotSpec::Generate {
                            data_range: (0.0, 1.0),
                            num_internal_knots: 8,
                        },
                        double_penalty: false,
                        identifiability: BSplineIdentifiability::WeightedSumToZero {
                            weights: None,
                        },
                        boundary: OneDimensionalBoundary::Open,
                        boundary_conditions: BSplineBoundaryConditions::default(),
                    },
                },
                shape: ShapeConstraint::None.into(),
            }],
            level: Default::default(),
        };
        let family = LikelihoodSpec::new(
            ResponseFamily::Poisson,
            InverseLink::Standard(StandardLink::Log),
        );
        let options = FitOptions::default();
        let converged = fit_term_collection_forspec(
            data.view(),
            y.view(),
            weights.view(),
            offset.view(),
            &spec,
            family.clone(),
            &options,
        )
        .expect("the Poisson s(x) fixture fits");
        let rho_star = converged.fit.log_lambdas.clone();

        let seen: Arc<Mutex<Option<OuterSeedLayout>>> = Arc::new(Mutex::new(None));
        let sink = Arc::clone(&seen);
        observe_next_outer_seed(
            0,
            Box::new(
                move |probe: &mut dyn OuterSeedProbe| -> Result<(), EstimationError> {
                    *sink.lock().expect("the observer sink lock is not poisoned") = Some(probe.layout().clone());
                    Ok(())
                },
            ),
        );
        let refit = refit_term_collection_at_fitted_strengths(
            data.view(),
            y.view(),
            weights.view(),
            offset.view(),
            &spec,
            &converged.fit,
            family,
            &options,
        );
        assert!(
            refit.is_ok(),
            "the refit at the converged strengths must fit: {:?}",
            refit.err()
        );
        let layout = seen
            .lock().expect("the observer sink lock is not poisoned")
            .take()
            .expect("the refit's outer search entered a seed");
        let bits = |values: &Array1<f64>| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(
            bits(&layout.seed),
            bits(&rho_star),
            "the refit's first seed {:?} is not the converged log strengths {:?}",
            layout.seed,
            rho_star
        );
        for index in 0..rho_star.len() {
            assert!(
                layout.lower[index] < rho_star[index] && rho_star[index] < layout.upper[index],
                "rho* {} must sit strictly inside the domain [{}, {}] on coordinate {index}",
                rho_star[index],
                layout.lower[index],
                layout.upper[index]
            );
        }
    }
}
