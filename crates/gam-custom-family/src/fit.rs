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
    let fixed_starts = if inner_objective_may_have_several_modes(family) {
        vec![starting_mode.clone(), persistent_warm_start.clone()]
    } else {
        Vec::new()
    };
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

pub(crate) fn same_bits<'a>(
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
