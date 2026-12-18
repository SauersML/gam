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

/// Which failure at a trial point the search steps away from, and which ends the fit.
#[cfg(test)]
mod trial_point_failure_tests {
    use super::*;
    use gam_problem::{BasisError, CustomFamilyError};

    /// The producer decides by its choice of variant: the same text stands in both here (#2593). A
    /// failure to step away from keeps its reason, which an infinite value would not (#2735). Any
    /// other comes back unchanged.
    #[test]
    fn the_variant_of_a_failure_decides_whether_the_search_steps_away_2593_2943() {
        let text = || "beta_covariance_frequentist[0] must be finite, got NaN".to_string();
        let unsolved = CustomFamilyError::InnerSolveNotConverged {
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
        // Where a fit is handed to its caller, no search is left that could step away (#2943).
        let ended = CustomFamilyError::fit_ended_without_certified_inner_mode(unsolved.clone());
        let cases = [
            (EstimationError::TrialPointRefused { reason: text() }, true),
            (EstimationError::BasisError(BasisError::DegenerateRange(8)), true),
            (EstimationError::CustomFamily(unsolved), true),
            (EstimationError::CustomFamily(ended), false),
            (EstimationError::InvalidInput(text()), false),
        ];
        for (failure, steps_away) in cases {
            let message = failure.to_string();
            let answer = classify_spatial_value_probe_failure(failure);
            assert_eq!(answer.is_trial_point_infeasible(), steps_away, "{message}: {answer}");
            let answer = answer.to_string();
            let kept = if steps_away { answer.contains(&message) } else { answer == message };
            assert!(kept, "{message:?} became {answer:?}");
        }
    }
}

/// Where a refit starts, and the spec it returns.
#[cfg(test)]
mod refit_tests {
    use super::term_fixtures::{matern, model, smooth};
    use super::*;
    use gam_solve::estimate::outer_eval_capture::{
        OuterSeedLayout, OuterSeedProbe, observe_next_outer_seed,
    };
    use gam_terms::basis::{
        BSplineBasisSpec, BSplineBoundaryConditions, BSplineIdentifiability, BSplineKnotSpec,
        MaternLengthScale,
    };
    use gam_test_support::rng::TestRng;

    struct Sample {
        data: Array2<f64>,
        y: Array1<f64>,
        spec: TermCollectionSpec,
        family: LikelihoodSpec,
    }

    impl Sample {
        fn fit(&self, options: &FitOptions) -> Result<FittedTermCollection, EstimationError> {
            fit_term_collection_forspec(
                self.data.view(),
                self.y.view(),
                Array1::ones(self.y.len()).view(),
                Array1::zeros(self.y.len()).view(),
                &self.spec,
                self.family.clone(),
                options,
            )
        }

        fn refit(
            &self,
            spec: &TermCollectionSpec,
            fitted: &UnifiedFitResult,
        ) -> FittedTermCollectionWithSpec {
            refit_term_collection_at_fitted_strengths(
                self.data.view(),
                self.y.view(),
                Array1::ones(self.y.len()).view(),
                Array1::zeros(self.y.len()).view(),
                spec,
                fitted,
                self.family.clone(),
                &FitOptions::default(),
            )
            .expect("a refit")
        }
    }

    /// The first seed of the outer search in `fit`, and what `fit` returns.
    fn with_first_seed<T>(fit: impl FnOnce() -> T) -> (OuterSeedLayout, T) {
        let (sender, receiver) = std::sync::mpsc::channel();
        observe_next_outer_seed(
            0,
            Box::new(move |probe: &mut dyn OuterSeedProbe| -> Result<(), EstimationError> {
                sender.send(probe.layout().clone()).expect("the test waits for the seed");
                Ok(())
            }),
        );
        let fitted = fit();
        (receiver.try_recv().expect("the outer search entered a seed"), fitted)
    }

    fn largest<'a>(values: impl IntoIterator<Item = &'a f64>) -> f64 {
        values.into_iter().fold(0.0_f64, |top, value| top.max(value.abs()))
    }

    /// A saved model replays this spec: built on half of the training rows, it gives their rows of
    /// the fitted design. Another contrast makes the chart of a frozen spec stale, and a stale
    /// chart centres every column on the rows it is built from.
    #[test]
    fn a_refit_returns_the_spec_of_its_own_design() {
        let (n, mut rng) = (160, TestRng::new(0x5EED_0017));
        let data = Array2::from_shape_fn((n, 2), |(_, axis)| [1.0, 3.0][axis] * rng.unit());
        let y = Array1::from_shape_fn(n, |i| {
            (5.0 * data[[i, 0]]).sin() + 0.4 * data[[i, 1]] + 0.3 * (rng.unit() - 0.5)
        });
        let mut surface = matern(&[0, 1], 12, 1.0);
        if let SmoothBasisSpec::Matern { spec, .. } = &mut surface {
            spec.aniso_log_scales = Some(vec![0.0, 0.0]);
        }
        let spec = model(vec![], vec![smooth("surface", surface)]);
        let sample = Sample { data, y, spec, family: LikelihoodSpec::gaussian_identity() };
        let first = sample.fit(&FitOptions::default()).expect("a first fit");
        let mut moved = freeze_term_collection_from_design(&sample.spec, &first.design)
            .expect("the spec of the first fit");
        set_spatial_aniso_log_scales(&mut moved, 0, vec![0.4, -0.4]).expect("another contrast");
        let refit = sample.refit(&moved, &first.fit);

        let half = s![..n / 2, ..];
        let fitted = refit.design.design.to_dense().slice(half).to_owned();
        // The largest gap in the design, and in what it predicts.
        let replay = |spec: &TermCollectionSpec| {
            let rebuilt = build_term_collection_design(sample.data.slice(half), spec)
                .expect("a design of half of the rows");
            let gap = rebuilt.design.to_dense() - &fitted;
            [largest(&gap), largest(&gap.dot(&refit.fit.beta))]
        };
        let (returned, stale) = (replay(&refit.resolvedspec), replay(&moved));
        assert!(returned.iter().all(|&gap| gap <= 1e-9), "off by {returned:?}");
        assert!(stale[0] > 1e-4, "the moved spec is not stale, so this shows nothing: {stale:?}");
    }

    /// Far below the distance of its centers a Matérn smooth records the scales of its tension and
    /// its third-order penalty as zero, and no strength is known through them. A refit starts these
    /// where a first fit does, and not at `NaN`.
    #[test]
    fn a_refit_carries_no_start_through_a_scale_recorded_as_zero() {
        let sites = ndarray::array![[0.0, 0.0], [1.0, 0.2], [0.3, 1.1], [1.4, 1.5], [2.2, 0.4]];
        let data = Array2::from_shape_fn((60, 2), |(row, axis)| sites[[row % 5, axis]]);
        let y = Array1::from_shape_fn(60, |row| (row % 5) as f64 + 0.1 * (row as f64).sin());
        let mut surface = matern(&[0, 1], 5, 1.0);
        if let SmoothBasisSpec::Matern { spec, .. } = &mut surface {
            spec.center_strategy = CenterStrategy::UserProvided(sites);
            spec.length_scale = MaternLengthScale::fixed(1e-6);
        }
        let spec = model(vec![], vec![smooth("surface", surface)]);
        let sample = Sample { data, y, spec, family: LikelihoodSpec::gaussian_identity() };
        let design =
            build_term_collection_design(sample.data.view(), &sample.spec).expect("a design");
        // Every penalty has a start of its own, so none can take another's unnoticed.
        let own = |place: usize| 1.0 / (place + 1) as f64;
        let scales = design.penaltyinfo.iter().map(|block| block.penalty.normalization_scale);
        let strengths: Vec<f64> =
            scales.enumerate().map(|(place, scale)| own(place) - scale.ln()).collect();
        assert!(strengths.contains(&f64::INFINITY), "a scale must be zero here: {strengths:?}");
        assert!(strengths.iter().any(|value| value.is_finite()), "none is known: {strengths:?}");

        let start = |start_log_strengths: Option<Vec<f64>>| {
            let options = FitOptions { start_log_strengths, ..FitOptions::default() };
            let (seed, fitted) = with_first_seed(|| sample.fit(&options));
            (seed.native_seed, fitted.is_ok())
        };
        let ((cold, cold_ends), (carried, ends)) = (start(None), start(Some(strengths.clone())));
        assert_eq!((ends, carried.len()), (cold_ends, strengths.len()));
        for (place, strength) in strengths.iter().enumerate() {
            let expected = if strength.is_finite() { own(place) } else { cold[place] };
            let start = carried[place];
            assert!((start - expected).abs() < 1e-9, "{place}: {start} instead of {expected}");
        }
    }

    /// The search reads log strengths. The refits that follow a search over length scales once
    /// passed the strengths themselves, and started at `e^ρ` clamped to the box.
    #[test]
    fn a_refit_starts_at_the_log_strengths_of_the_fit_2902() {
        let n = 120;
        let data = Array2::from_shape_fn((n, 1), |(i, _)| i as f64 / (n as f64 - 1.0));
        let y = data.column(0).mapv(|x| {
            (0.4 + 1.2 * (std::f64::consts::TAU * x).sin()).exp().round()
        });
        let spline = SmoothBasisSpec::BSpline1D {
            feature_col: 0,
            spec: BSplineBasisSpec {
                degree: 3,
                penalty_order: 2,
                knotspec: BSplineKnotSpec::Generate {
                    data_range: (0.0, 1.0),
                    num_internal_knots: 8,
                },
                double_penalty: false,
                identifiability: BSplineIdentifiability::WeightedSumToZero { weights: None },
                boundary_conditions: BSplineBoundaryConditions::default(),
            },
        };
        let spec = model(vec![], vec![smooth("s", spline)]);
        let sample = Sample { data, y, spec, family: LikelihoodSpec::poisson_log() };
        let fitted = sample.fit(&FitOptions::default()).expect("a first fit").fit;
        let seed = with_first_seed(|| sample.refit(&sample.spec, &fitted)).0;
        assert_eq!(seed.seed, fitted.log_lambdas, "to the last bit");
        for (place, &strength) in fitted.log_lambdas.iter().enumerate() {
            let (low, high) = (seed.lower[place], seed.upper[place]);
            assert!(low < strength && strength < high, "{place}: {strength} in [{low}, {high}]");
        }
    }
}
