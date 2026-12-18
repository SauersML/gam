// #1521: `build_term_collection_design` and its term-design subgraph were
// relocated DOWN into `gam_terms::smooth` (see `gam_terms::smooth::term_design`).
// The joint-build variants below STAY here: they return a `gam_solve`
// `EstimationError` / call `freeze_term_collection_from_design`
// (`spatial_optimization.rs`), so they belong to the gam-models orchestration
// tier. They reach the relocated `build_term_collection_design` via the module's
// `use gam_terms::smooth::*`.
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
    let mut out = Vec::with_capacity(specs.len());
    for (spec, planned_terms) in specs.iter().zip(planned_blocks.into_iter()) {
        let mut planned_spec = spec.clone();
        planned_spec.smooth_terms = planned_terms;
        out.push(build_planned_term_collection_design(data, &planned_spec)?);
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
    let base_design = build_term_collection_design(data, spec)?;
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
    let fitted = if spec.has_bounded_linear_terms() {
        fit_bounded_term_collection_with_design(
            y,
            weights,
            offset,
            spec,
            design,
            heuristic_log_lambdas,
            family,
            options,
        )?
    } else {
        FittedTermCollection {
            fit: fit_gamwith_heuristic_log_lambdas(
                design.design.clone(),
                y,
                weights,
                offset,
                &design.penalties,
                heuristic_log_lambdas,
                family.clone(),
                &adaptive_fit_options_base(options, design),
            )?,
            design: design.clone(),
        }
    };
    // The solver's tolerance is absolute in its own coefficient unit, which only the
    // posterior carries. A fit for the evidence alone has none and is never returned.
    if !options.evidence_only {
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

fn enforce_term_constraint_feasibility(
    design: &TermCollectionDesign,
    fit: &UnifiedFitResult,
) -> Result<(), EstimationError> {
    // Geometric (per-row-scaled) tolerance: the solver's own primal-feasibility
    // contract `ACTIVE_SET_PRIMAL_FEASIBILITY_TOL`, which the in-solver acceptance
    // gate reads. Lower-bound rows are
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
        return Err(EstimationError::ParameterConstraintViolation(format!(
            "constraint violation after fit ({} violating term constraints): {}",
            violations.len(),
            violations.join(" | ")
        )));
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
    // The producer's own verdict, by its variant: text is one `format!` away from
    // changing its meaning (#2531/#2553/#2590/#2593).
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
        // The same text as an `InvalidInput` is not recoverable: the variant decides.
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
        // The two lanes agree: the value-probe lane answers with a typed refusal, a
        // variant `is_trial_point_infeasible` recognizes and that carries its reason, on
        // exactly the errors the derivative lane calls recoverable, and propagates every
        // other error unchanged. No +∞ cost: a sentinel names no reason (#2735). The
        // table has the same prose in both variants, since only the variant decides
        // (#2593).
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

/// The surface of a trial point whose length scales gave `design`.
fn trial_surface<'t>(
    design: &'t TermCollectionDesign,
    revision: Option<u64>,
    context: &'t str,
) -> gam_solve::estimate::TrialSurface<'t> {
    gam_solve::estimate::TrialSurface {
        x: &design.design,
        s_list: &design.penalties,
        linear_constraints: design.linear_constraints.as_ref(),
        revision,
        context,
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
    hyper_dirs: Vec<gam_solve::estimate::reml::DirectionalHyperParam>,
    warm_start_beta: Option<ArrayView1<'_, f64>>,
    order: gam_solve::rho_optimizer::OuterEvalOrder,
    design_revision: Option<u64>,
) -> Result<(f64, Array1<f64>, Option<Array2<f64>>), EstimationError> {
    let surface =
        trial_surface(design, design_revision, "evaluate_joint_reml_outer_eval_at_theta");
    evaluator.evaluate_with_order(surface, theta, hyper_dirs, warm_start_beta, order)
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

#[cfg(test)]
mod refit_seed_2902_tests {
    use super::*;
    use gam_solve::estimate::outer_eval_capture::{
        OuterSeedLayout, OuterSeedProbe, observe_next_outer_seed,
    };
    use gam_terms::basis::{
        BSplineBasisSpec, BSplineBoundaryConditions, BSplineIdentifiability, BSplineKnotSpec,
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
