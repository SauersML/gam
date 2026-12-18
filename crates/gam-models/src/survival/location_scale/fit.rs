use super::*;
use crate::fit_orchestration::FitFailure;

/// Run the direct parametric-AFT MLE for a fully reduced constant-scale model
/// and assemble the same [`UnifiedFitResult`] the coupled path would produce.
///
/// Every block is unpenalized, so there is no ρ, the penalty term is zero, the
/// penalized objective is `−ℓ̂` and the EDF is the parameter count. The conditional
/// covariance is the inverse of the observed information `H`, the Hessian of the
/// joint negative log-likelihood at the MLE, and the geometry's penalized Hessian is
/// `H` itself. Exact-Newton curvature has no single diagonal row representation, so
/// `working` is `None`.
pub(crate) fn fit_reduced_parametric_aft(
    prepared: &PreparedSurvivalLocationScaleModel,
) -> Result<UnifiedFitResult, FitFailure> {
    use gam_linalg::faer_ndarray::FaerCholesky;

    let specs = &prepared.blockspecs;
    let (states, log_likelihood, h) = prepared
        .family
        .fit_parametric_aft_direct_mle(specs)?;

    // `Var(θ | λ) = H⁻¹` in the reduced coordinate system, which
    // `finalize_survival_location_scale_fit` lifts back to the raw block coordinates.
    let covariance_conditional = h
        .cholesky(faer::Side::Lower)
        .ok()
        .map(|factor| factor.solve_mat(&Array2::<f64>::eye(h.nrows())))
        .filter(|covariance| covariance.iter().all(|v| v.is_finite()))
        .map(|mut covariance| {
            gam_linalg::matrix::symmetrize_in_place(&mut covariance);
            covariance
        });

    let log_lambdas = Array1::<f64>::zeros(0);
    let edf = crate::custom_family::custom_family_blockwise_edf(
        &h,
        specs,
        &log_lambdas.view(),
        None,
        None,
    )?;
    let likelihood_curvature = h.clone();
    let geometry = FitGeometry {
        coefficient_gauge: gam_problem::gauge::Gauge::identity(
            &specs
                .iter()
                .map(|spec| spec.design.ncols())
                .collect::<Vec<_>>(),
        ),
        penalized_hessian: h.into(),
        constrained_posterior: None,
        working: None,
    };

    crate::custom_family::blockwise_fit_from_parts(
        crate::custom_family::BlockwiseFitResultParts {
            block_states: states,
            log_likelihood,
            // A censored continuous law has no finite saturated point, so the
            // survival location-scale fit keeps `−2·log_likelihood` as its
            // reported deviance (#2786).
            deviance: None,
            log_lambdas,
            covariance_conditional,
            stable_penalty_term: 0.0,
            // No penalties and no smoothing parameters: the reported objective
            // is the plain negative log-likelihood at the MLE.
            penalized_objective: -log_likelihood,
            outer_iterations: 0,
            outer_gradient_norm: Some(0.0),
            criterion_certificate: None,
            inner_cycles: 0,
            geometry,
            likelihood_curvature,
            edf,
            joint_log_lambdas: None,
            smoothing_corrected: None,
            smoothing_correction_absence: None,
        },
        specs,
    )
    .map_err(FitFailure::from)
}

/// Fit a spec that has no outer coordinates of its own.
///
/// A fully parametric model with one scale is fitted by a damped, line-searched
/// joint Newton iteration: with no smoothing to select, the coupled REML search
/// oscillates on its small unpenalized likelihood and certifies nothing (#736, #735,
/// #721).
pub(crate) fn fit_survival_location_scale_spec(
    spec: SurvivalLocationScaleSpec,
) -> Result<UnifiedFitResult, FitFailure> {
    let prepared = prepare_survival_location_scale_model(&spec)?;
    let fit = if prepared.is_reduced_parametric_aft() {
        fit_reduced_parametric_aft(&prepared)?
    } else {
        fit_custom_family_arming_on_evidence(
            &prepared.family,
            &prepared.blockspecs,
            &survival_blockwise_fit_options(),
        )?
    };
    finalized_survival_location_scale_fit(&prepared, &fit)
}

/// Fit a spec at the certified outer optimum `theta`, replaying the mode the
/// certificate was measured at.
///
/// A fully parametric model has no smoothing coordinate and gets here only through
/// the family-owned axes, the inverse-link shape (#2904) and the baseline θ (#3413),
/// which the certificate is then over.
fn fit_survival_location_scale_spec_from_outer(
    spec: SurvivalLocationScaleSpec,
    theta: &Array1<f64>,
    outer: &gam_solve::rho_optimizer::CertifiedOuterResult,
    mode: crate::custom_family::CustomFamilyOwnedMode,
) -> Result<UnifiedFitResult, FitFailure> {
    let prepared = prepare_survival_location_scale_model(&spec)?;
    let fit = fit_custom_family_fixed_log_lambdas_from_owned_mode(
        &prepared.family,
        &prepared.blockspecs,
        &crate::outer_subsample::exact_outer_options(&survival_blockwise_fit_options()),
        mode,
        theta,
        outer,
    )?;
    finalized_survival_location_scale_fit(&prepared, &fit)
}

/// The fit in the raw block coordinates. Finalization indexes the block states, so
/// a fit without any is refused here.
fn finalized_survival_location_scale_fit(
    prepared: &PreparedSurvivalLocationScaleModel,
    fit: &UnifiedFitResult,
) -> Result<UnifiedFitResult, FitFailure> {
    if fit.block_states.is_empty() {
        return Err(SurvivalLocationScaleError::InternalInvariant {
            reason: "fit_survival_location_scale_spec: fit_custom_family returned a fit \
                     with empty block_states"
                .to_string(),
        }
        .into());
    }
    finalize_survival_location_scale_fit(prepared, fit)
        .map_err(|reason| FitFailure::raised(gam_problem::FailureCategory::Invariant, reason))
}

/// The inverse link's free shape parameters, in the order its parameter partials
/// use: `(ε, log δ)` for SAS and BetaLogistic, the free ρ for a mixture, none for
/// any other link. They are family-owned outer coordinates that the LAML selects
/// together with ρ (#2904).
fn inverse_link_shape(link: &InverseLink) -> Array1<f64> {
    match link {
        InverseLink::Sas(state) | InverseLink::BetaLogistic(state) => {
            Array1::from_vec(vec![state.epsilon, state.log_delta])
        }
        InverseLink::Mixture(state) => state.rho.clone(),
        InverseLink::Standard(_) | InverseLink::LatentCLogLog(_) => Array1::zeros(0),
    }
}

/// `link` with its free shape parameters set to `shape` (see [`inverse_link_shape`]).
fn inverse_link_with_shape(
    link: &InverseLink,
    shape: ArrayView1<'_, f64>,
) -> Result<InverseLink, String> {
    let expected = inverse_link_shape(link).len();
    if shape.len() != expected {
        return Err(format!(
            "inverse-link shape has {} coordinates, expected {expected}",
            shape.len()
        ));
    }
    match link {
        InverseLink::Sas(_) => gam_solve::mixture_link::state_from_sasspec(gam_problem::SasLinkSpec {
            initial_epsilon: shape[0],
            initial_log_delta: shape[1],
        })
        .map(InverseLink::Sas),
        InverseLink::BetaLogistic(_) => {
            gam_solve::mixture_link::state_from_beta_logisticspec(gam_problem::SasLinkSpec {
                initial_epsilon: shape[0],
                initial_log_delta: shape[1],
            })
            .map(InverseLink::BetaLogistic)
        }
        InverseLink::Mixture(state) => {
            gam_solve::mixture_link::state_fromspec(&gam_problem::MixtureLinkSpec {
                components: state.components.clone(),
                initial_rho: shape.to_owned(),
            })
            .map(InverseLink::Mixture)
        }
        InverseLink::Standard(_) | InverseLink::LatentCLogLog(_) => Ok(link.clone()),
    }
}

pub(crate) fn select_survival_link_wiggle_basis_from_pilot(
    pilot: &SurvivalLocationScaleTermFitResult,
    age_exit: ArrayView1<'_, f64>,
    wiggle_cfg: &WiggleBlockConfig,
    wiggle_penalty_orders: &[usize],
) -> Result<SelectedWiggleBasis, FitFailure> {
    // The pilot's own designs applied to its own coefficients (#2937).
    let pilot_invariant =
        |error: String| FitFailure::raised(gam_problem::FailureCategory::Invariant, error);
    let eta_threshold = pilot
        .threshold_design
        .apply(pilot.fit.beta_threshold().view())
        .map_err(|error| pilot_invariant(error.to_string()))?;
    let eta_log_sigma = pilot
        .log_sigma_design
        .apply(pilot.fit.beta_log_sigma().view())
        .map_err(|error| pilot_invariant(error.to_string()))?;
    // The seed is the index the wiggle is composed on. In the reduced
    // parametric-AFT regime the `−log t` baseline rides the location before
    // `q₀` (`LocationLogTimeOffset`), so the wiggle sees `q₀(η_t − log t, η_ls)`;
    // seeding on `η_t` alone places the knots over the wrong range, and over a
    // single point once the location is constant (#3006).
    let reduced_parametric_aft = matches!(
        pilot.time_parameterization,
        SurvivalLocationScaleTimeParameterization::ReducedParametricAft
    );
    let q_seed = Array1::from_iter(
        eta_threshold
            .iter()
            .zip(eta_log_sigma.iter())
            .zip(age_exit.iter())
            .map(|((&threshold, &ls), &t)| {
                let location = if reduced_parametric_aft {
                    threshold - t.max(crate::survival::construction::SURVIVAL_TIME_FLOOR).ln()
                } else {
                    threshold
                };
                survival_q0_from_eta(location, ls)
            }),
    );
    crate::wiggle::select_wiggle_basis_from_seed(q_seed.view(), wiggle_cfg, wiggle_penalty_orders)
        .map_err(crate::gamlss::wiggle_basis_failure)
}

pub(crate) fn linkwiggle_block_input_from_selected_basis(
    selected_wiggle_basis: SelectedWiggleBasis,
) -> LinkWiggleBlockInput {
    let crate::wiggle::SelectedWiggleBasis {
        block,
        knots,
        degree,
        ..
    } = selected_wiggle_basis;
    let crate::parameter_block::ParameterBlockInput {
        design,
        penalties,
        nullspace_dims,
        initial_log_lambdas,
        initial_beta,
        ..
    } = block;
    LinkWiggleBlockInput {
        design,
        knots,
        degree,
        penalties,
        nullspace_dims,
        initial_log_lambdas,
        initial_beta,
    }
}

pub(crate) fn fit_survival_location_scale_terms_with_selected_wiggle(
    data: ndarray::ArrayView2<'_, f64>,
    mut spec: SurvivalLocationScaleTermSpec,
    selected_wiggle_basis: SelectedWiggleBasis,
    kappa_options: &SpatialLengthScaleOptimizationOptions,
) -> Result<SurvivalLocationScaleTermFitResult, FitFailure> {
    spec.linkwiggle_block = Some(linkwiggle_block_input_from_selected_basis(
        selected_wiggle_basis,
    ));
    fit_survival_location_scale_terms(data, spec, kappa_options)
}

/// Whether this term fit removes the I-spline time warp and carries `−log t` on
/// the location channel (#892).
///
/// A model without a warp reads none of the time block's offsets, so a baseline target's
/// parameters do not enter the fit.
pub(crate) fn survival_location_scale_terms_collapse_time_warp(
    data: ndarray::ArrayView2<'_, f64>,
    spec: &SurvivalLocationScaleTermSpec,
) -> Result<bool, FitFailure> {
    let constant_scale =
        build_term_collection_design(data, &spec.log_sigmaspec)?.penalties.is_empty();
    Ok(log_time_rides_the_location(
        constant_scale,
        spec.timewiggle_block.as_ref().map_or(0, |w| w.ncols),
        spec.time_block.design_exit.ncols(),
    ))
}

/// Copy a caller's starting log strengths into `rho0[range]`, refused when they are
/// not one per penalty.
fn seed_log_lambdas(
    rho0: &mut Array1<f64>,
    range: std::ops::Range<usize>,
    seed: Option<&Array1<f64>>,
    block: &str,
) -> Result<(), SurvivalLocationScaleError> {
    let Some(seed) = seed else {
        return Ok(());
    };
    if seed.len() != range.len() {
        return Err(SurvivalLocationScaleError::DimensionMismatch {
            reason: format!(
                "survival {block} initial_log_lambdas length mismatch: got {}, expected {}",
                seed.len(),
                range.len()
            ),
        });
    }
    rho0.slice_mut(s![range]).assign(seed);
    Ok(())
}

pub(crate) fn fit_survival_location_scale_terms(
    data: ndarray::ArrayView2<'_, f64>,
    mut spec: SurvivalLocationScaleTermSpec,
    kappa_options: &SpatialLengthScaleOptimizationOptions,
) -> Result<SurvivalLocationScaleTermFitResult, FitFailure> {
    let threshold_boot_design = build_term_collection_design(data, &spec.thresholdspec)?;
    let log_sigma_boot_design = build_term_collection_design(data, &spec.log_sigmaspec)?;
    let threshold_bootspec =
        freeze_term_collection_from_design(&spec.thresholdspec, &threshold_boot_design)?;
    let log_sigma_bootspec =
        freeze_term_collection_from_design(&spec.log_sigmaspec, &log_sigma_boot_design)?;

    // The psi derivatives differentiate the designs built above, and every spec below
    // is rebuilt from parts validated at entry, so failing to build either is an
    // engine defect (#2937).
    let invariant =
        |reason: String| FitFailure::raised(gam_problem::FailureCategory::Invariant, reason);
    let threshold_boot_derivs = build_survival_covariate_block_psi_derivatives(
        data,
        &threshold_bootspec,
        &threshold_boot_design,
        &spec.threshold_template,
    )
    .map_err(invariant)?;
    let log_sigma_boot_derivs = build_survival_covariate_block_psi_derivatives(
        data,
        &log_sigma_bootspec,
        &log_sigma_boot_design,
        &spec.log_sigma_template,
    )
    .map_err(invariant)?;
    let analytic_joint_gradient_available =
        threshold_boot_derivs.is_some() && log_sigma_boot_derivs.is_some();
    // The inverse-link shape parameters (#2904) and a nonlinear baseline's
    // shape θ (#3413) are family-owned outer coordinates. The family serves
    // their first-order terms and declines the second-order ones, so a fit
    // that carries either runs a gradient-only outer.
    let link_shape0 = inverse_link_shape(&spec.inverse_link);
    let baseline_theta0 = spec
        .baseline_chart
        .as_ref()
        .map_or_else(|| Array1::zeros(0), |chart| chart.initial_theta().clone());
    let analytic_joint_hessian_available = link_shape0.is_empty()
        && baseline_theta0.is_empty()
        && threshold_boot_derivs
            .as_ref()
            .is_some_and(|derivs| survival_psi_derivatives_support_exact_joint_hessian(derivs))
        && log_sigma_boot_derivs
            .as_ref()
            .is_some_and(|derivs| survival_psi_derivatives_support_exact_joint_hessian(derivs));

    // Without a warp the time block has no smoothing parameter, here as in
    // `prepare_survival_location_scale_model` (#736).
    let constant_scale = log_sigma_boot_design.penalties.is_empty();
    let protected_timewiggle_cols = spec.timewiggle_block.as_ref().map_or(0, |w| w.ncols);
    let k_time = if log_time_rides_the_location(
        constant_scale,
        protected_timewiggle_cols,
        spec.time_block.design_exit.ncols(),
    ) {
        0
    } else {
        spec.time_block.penalties.len()
    };
    // The fully parametric model drops its shrinkage ridges, here as in the
    // preparation, which reads the penalties of the same designs. The search then has
    // no coordinate, and the fit is one unpenalized maximum-likelihood fit.
    let drop_parametric_ridges = survival_reduced_parametric_aft_regime(
        k_time,
        protected_timewiggle_cols,
        &threshold_boot_design.nullspace_dims,
        threshold_boot_design.penalties.len(),
        &log_sigma_boot_design.nullspace_dims,
        log_sigma_boot_design.penalties.len(),
        spec.linkwiggle_block.is_some(),
    );
    let covariate_strengths = |design: &TermCollectionDesign| {
        if drop_parametric_ridges { 0 } else { design.penalties.len() }
    };
    let layout = SurvivalLambdaLayout::new(
        k_time,
        covariate_strengths(&threshold_boot_design),
        covariate_strengths(&log_sigma_boot_design),
        // Counted on the penalties, never on a seed: a basis selected from a pilot
        // brings none, and gets its start below.
        spec.linkwiggle_block.as_ref().map_or(0, |wiggle| wiggle.penalties.len()),
    );
    let mut rho0 = Array1::<f64>::zeros(layout.total());
    let wiggle_seed =
        spec.linkwiggle_block.as_ref().and_then(|wiggle| wiggle.initial_log_lambdas.as_ref());
    seed_log_lambdas(&mut rho0, layout.wiggle_range(), wiggle_seed, "link-wiggle")?;
    if layout.k_time > 0 {
        let time_seed = spec.time_block.initial_log_lambdas.as_ref();
        seed_log_lambdas(&mut rho0, layout.time_range(), time_seed, "time")?;
        // One σ for every row does not identify the shape of the clock beyond the
        // affine `1 + log t`, whatever the mean (#735), so the criterion is flat in the
        // warp's strengths, and a start inside that ridge crawls along it (#736, #721).
        // The warp therefore starts at its null space, the ρ at which its penalty
        // switches it off to working precision (#2812). A constant scale gets here only
        // beside a time wiggle.
        if constant_scale {
            for (start, penalty) in
                rho0.slice_mut(s![layout.time_range()]).iter_mut().zip(&spec.time_block.penalties)
            {
                *start = gam_custom_family::penalized_term_switch_off_rho(
                    &spec.time_block.design_exit,
                    penalty,
                )
                .unwrap_or(gam_solve::estimate::rho_domain::precision_box().1);
            }
        }
    }
    // A starting coefficient vector for another basis is no start.
    let time_cols = spec.time_block.design_exit.ncols();
    spec.time_block.initial_beta =
        spec.time_block.initial_beta.take().filter(|beta| beta.len() == time_cols);
    if let Some(wiggle) = spec.linkwiggle_block.as_mut() {
        let wiggle_cols = wiggle.design.ncols();
        wiggle.initial_beta = wiggle.initial_beta.take().filter(|beta| beta.len() == wiggle_cols);
    }
    // Every evaluation starts from the certified mode of the accepted outer iterate, never from
    // the last trial's: a trial the optimizer rejected would otherwise choose the inner mode of
    // the next one, and the criterion would depend on the order of the search.
    let walk_signals = crate::exact_mode_branch::OuterWalkSignals::default();
    let mut exact_mode_branch =
        crate::exact_mode_branch::ExactCoefficientModeBranch::new(walk_signals.clone());

    // The time offsets at baseline θ (#3413): the chart's realization and its
    // θ-tangents, or the spec's fixed offsets for a linear baseline.
    let realize_baseline = |baseline_theta: ArrayView1<'_, f64>| -> Result<
        Option<crate::survival::construction::SurvivalBaselineOffsetGeometry>,
        String,
    > {
        match spec.baseline_chart.as_ref() {
            None if baseline_theta.is_empty() => Ok(None),
            None => Err(format!(
                "survival location-scale fit has no baseline chart but received {} baseline θ \
                 coordinates",
                baseline_theta.len()
            )),
            Some(chart) => chart.evaluate(&baseline_theta.to_owned()).map(Some),
        }
    };
    let build_spec = |rho: &Array1<f64>,
                      inverse_link: InverseLink,
                      baseline: Option<&crate::survival::construction::SurvivalBaselineOffsetGeometry>,
                      threshold_design: &TermCollectionDesign,
                      log_sigma_design: &TermCollectionDesign|
     -> Result<SurvivalLocationScaleSpec, String> {
        layout.validate_rho(rho, "survival term fit")?;
        let mut time_block = spec.time_block.clone();
        if let Some(baseline) = baseline {
            time_block.offset_entry = baseline.offset_entry.clone();
            time_block.offset_exit = baseline.offset_exit.clone();
            time_block.derivative_offset_exit = baseline.derivative_offset_exit.clone();
        }
        // Without a warp the search has no time coordinate, while `penalties` is still
        // the raw list: the caller's own seed keeps the lengths equal, and the
        // preparation drops both.
        if layout.k_time > 0 {
            time_block.initial_log_lambdas = Some(layout.time_from(rho));
        }
        // The dropped ridges are still penalties of the designs, so their blocks take
        // no strengths rather than the layout's empty slice.
        Ok(SurvivalLocationScaleSpec {
            age_entry: spec.age_entry.clone(),
            age_exit: spec.age_exit.clone(),
            event_target: spec.event_target.clone(),
            weights: spec.weights.clone(),
            inverse_link,
            derivative_guard: spec.derivative_guard,
            time_block,
            threshold_block: build_survival_covariate_block_from_design(
                threshold_design,
                &spec.threshold_template,
                &spec.threshold_offset,
                (!drop_parametric_ridges).then(|| layout.threshold_from(rho)),
            )?,
            log_sigma_block: build_survival_covariate_block_from_design(
                log_sigma_design,
                &spec.log_sigma_template,
                &spec.log_sigma_offset,
                (!drop_parametric_ridges).then(|| layout.log_sigma_from(rho)),
            )?,
            timewiggle_block: spec.timewiggle_block.clone(),
            linkwiggle_block: spec.linkwiggle_block.clone().map(|wiggle| LinkWiggleBlockInput {
                initial_log_lambdas: layout.wiggle_from(rho),
                ..wiggle
            }),
            baseline_theta_tangents: baseline.map(|b| {
                Arc::new(SurvivalBaselineThetaTangents {
                    entry: b.offset_entry_theta_first.clone(),
                    exit: b.offset_exit_theta_first.clone(),
                    deriv: b.derivative_offset_exit_theta_first.clone(),
                })
            }),
        })
    };
    // The ρ domain of every block that owns a ρ coordinate (time, threshold,
    // log-sigma, link wiggle), realized at the seed by the same preparation every
    // evaluation runs, under the #2812 law `fit_custom_family` applies to those
    // blocks (#2902 item 15). The threshold and log-sigma term collections alone
    // do not carry the time and wiggle penalties.
    //
    // The same seed preparation fixes the time parameterization saved replay
    // dispatches on. It is fit topology (the time design, the log-σ penalty
    // count and the wiggles), identical at every ρ and κ, and is persisted here
    // because replay must never recover it from fitted coefficient values.
    let (rho_lower, rho_upper, time_parameterization) = {
        let seed_baseline = realize_baseline(baseline_theta0.view()).map_err(invariant)?;
        let seed_spec = build_spec(
            &rho0,
            spec.inverse_link.clone(),
            seed_baseline.as_ref(),
            &threshold_boot_design,
            &log_sigma_boot_design,
        )
        .map_err(invariant)?;
        let prepared = prepare_survival_location_scale_model(&seed_spec)?;
        // A warp whose basis was read off a pilot brings no strengths. From log strengths of zero
        // the search can settle in an optimum less likely than the one it reaches from where the
        // warp's penalties weigh as much as the data (#2695).
        if spec.linkwiggle_block.as_ref().is_some_and(|warp| warp.initial_log_lambdas.is_none()) {
            let balanced = gam_custom_family::balanced_block_start(
                &prepared.family,
                &prepared.blockspecs,
                SurvivalLocationScaleFamily::BLOCK_LINK_WIGGLE,
            )?;
            for (at, start) in layout.wiggle_range().zip(balanced) {
                rho0[at] = start.unwrap_or(rho0[at]);
            }
        }
        let (rho_lower, rho_upper) = crate::fit_orchestration::drivers::realized_blocks_rho_domain(
            &prepared.blockspecs,
            &survival_blockwise_fit_options(),
            layout.total(),
        )?;
        (rho_lower, rho_upper, prepared.time_parameterization())
    };
    let joint_setup = build_survival_two_block_exact_joint_setup(
        data.view(),
        &spec.thresholdspec,
        &spec.log_sigmaspec,
        rho0,
        rho_lower,
        rho_upper,
    )?;
    // θ = [ρ | log κ | inverse-link shape | baseline θ]. A link shape coordinate
    // may be any finite real, so the only bound it has is the one working
    // precision imposes; the baseline chart owns its θ domain.
    let link_dim = link_shape0.len();
    let baseline_dim = baseline_theta0.len();
    let family_dim = link_dim + baseline_dim;
    let joint_setup = if family_dim == 0 {
        joint_setup
    } else {
        let (precision_lower, precision_upper) = gam_solve::estimate::rho_domain::precision_box();
        let mut seed = Array1::<f64>::zeros(family_dim);
        let mut lower = Array1::<f64>::from_elem(family_dim, precision_lower);
        let mut upper = Array1::<f64>::from_elem(family_dim, precision_upper);
        seed.slice_mut(s![..link_dim]).assign(&link_shape0);
        seed.slice_mut(s![link_dim..]).assign(&baseline_theta0);
        if let Some(chart) = spec.baseline_chart.as_ref() {
            let (chart_lower, chart_upper) = chart.theta_bounds();
            lower.slice_mut(s![link_dim..]).assign(chart_lower);
            upper.slice_mut(s![link_dim..]).assign(chart_upper);
        }
        joint_setup.with_auxiliary(seed, lower, upper)
    };
    let link_shape_start = joint_setup.rho_dim() + joint_setup.log_kappa_dim();
    let baseline_start = link_shape_start + link_dim;
    let inverse_link_at = |theta: &Array1<f64>| -> Result<InverseLink, String> {
        inverse_link_with_shape(
            &spec.inverse_link,
            theta.slice(s![link_shape_start..baseline_start]),
        )
    };
    let baseline_at = |theta: &Array1<f64>| realize_baseline(theta.slice(s![baseline_start..]));

    let threshold_terms = spatial_length_scale_term_indices(&spec.thresholdspec);
    let log_sigma_terms = spatial_length_scale_term_indices(&spec.log_sigmaspec);
    let outer_policy = {
        let capability = if analytic_joint_hessian_available {
            crate::custom_family::ExactOuterDerivativeOrder::Second
        } else {
            crate::custom_family::ExactOuterDerivativeOrder::First
        };
        crate::custom_family::OuterDerivativePolicy { capability }
    };
    let solved = optimize_spatial_length_scale_exact_joint_typed(
        data,
        &[spec.thresholdspec.clone(), spec.log_sigmaspec.clone()],
        &[threshold_terms, log_sigma_terms],
        kappa_options,
        &joint_setup,
        analytic_joint_gradient_available,
        analytic_joint_hessian_available,
        Some(walk_signals),
        outer_policy,
        // The final fit, with the inverse link and baseline it was taken at: the fit's
        // own result does not carry these outer coordinates.
        |theta, _, designs: &[TermCollectionDesign], provenance| {
            let rho = theta.slice(s![..joint_setup.rho_dim()]).to_owned();
            let inverse_link = inverse_link_at(theta).map_err(invariant)?;
            let baseline = baseline_at(theta).map_err(invariant)?;
            let assembled = build_spec(
                &rho,
                inverse_link.clone(),
                baseline.as_ref(),
                &designs[0],
                &designs[1],
            )
            .map_err(invariant)?;
            let fit = match provenance {
                SpatialFitProvenance::NoOuterOptimization => {
                    fit_survival_location_scale_spec(assembled)?
                }
                SpatialFitProvenance::Certified { outer, mode } => {
                    fit_survival_location_scale_spec_from_outer(assembled, theta, outer, mode)?
                }
            };
            Ok((fit, inverse_link, baseline.map(|b| b.baseline_config)))
        },
        |theta,
         specs: &[TermCollectionSpec],
         designs: &[TermCollectionDesign],
         eval_mode,
         _| {
            use gam_problem::EvalMode;
            if !analytic_joint_gradient_available {
                return Err(SurvivalLocationScaleError::InvalidConfiguration { reason: "analytic spatial psi derivatives are unavailable for survival exact two-block path"
                        .to_string(), }.into());
            }
            let rho = theta.slice(s![..joint_setup.rho_dim()]).to_owned();
            let baseline = baseline_at(theta)?;
            let assembled = build_spec(
                &rho,
                inverse_link_at(theta)?,
                baseline.as_ref(),
                &designs[0],
                &designs[1],
            )?;
            let prepared = prepare_survival_location_scale_model(&assembled)?;
            let threshold_derivs = build_survival_covariate_block_psi_derivatives(
                data,
                &specs[0],
                &designs[0],
                &spec.threshold_template,
            )?
            .ok_or_else(|| "missing survival threshold spatial psi derivatives".to_string())?;
            let log_sigma_derivs = build_survival_covariate_block_psi_derivatives(
                data,
                &specs[1],
                &designs[1],
                &spec.log_sigma_template,
            )?
            .ok_or_else(|| "missing survival log-sigma spatial psi derivatives".to_string())?;
            let mut derivative_blocks = vec![Vec::new(), threshold_derivs, log_sigma_derivs];
            if prepared.family.x_link_wiggle.is_some() {
                derivative_blocks.push(Vec::new());
            }
            let hyper_layout = CustomFamilyHyperLayout::new(
                derivative_blocks,
                (0..family_dim).collect(),
                theta.slice(s![joint_setup.rho_dim()..]).to_owned(),
            )?;
            // If the caller asked for a Hessian but the family can't provide
            // an analytic one, downgrade the request to ValueAndGradient.
            // ValueOnly stays ValueOnly so cost-only line-search probes skip
            // gradient assembly entirely.
            let effective_mode = match eval_mode {
                EvalMode::ValueGradientHessian if !analytic_joint_hessian_available => {
                    EvalMode::ValueAndGradient
                }
                other => other,
            };
            let eval_options = crate::outer_subsample::exact_outer_options(
                &survival_blockwise_fit_options(),
            );
            let start = exact_mode_branch.candidates(eval_mode, theta, &rho).1;
            let owned = evaluate_custom_family_joint_hyper_owned(
                &prepared.family,
                &prepared.blockspecs,
                &eval_options,
                &rho,
                &hyper_layout,
                start[0].as_ref(),
                effective_mode,
            )?;
            exact_mode_branch.record_value(
                eval_mode,
                theta,
                owned.result.warm_start.clone(),
                owned.result.inner_converged,
            );
            // An unconverged inner state (a SlowGeometricRate or stall exit) is
            // neither a fit nor a seed (#2902).
            if !owned.result.inner_converged {
                return Err(
                    "survival location-scale exact joint inner solve did not converge".to_string().into(),
                );
            }
            Ok(ExactJointEvaluation {
                objective: owned.result.objective,
                gradient: owned.result.gradient,
                hessian: owned.result.outer_hessian,
                mode: owned.mode,
            })
        },
    )?;

    let mut resolved_specs = solved.resolved_specs;
    let mut designs = solved.designs;
    let (fit, inverse_link, baseline_config) = solved.fit;
    let threshold_design = designs.remove(0);
    Ok(SurvivalLocationScaleTermFitResult {
        fit,
        time_parameterization,
        threshold_time_basis: spec.threshold_template.resolved_time_basis().cloned(),
        log_sigma_time_basis: spec.log_sigma_template.resolved_time_basis().cloned(),
        resolved_thresholdspec: resolved_specs.remove(0),
        resolved_log_sigmaspec: resolved_specs.remove(0),
        threshold_design,
        log_sigma_design: designs.remove(0),
        baseline_config,
        inverse_link,
    })
}
