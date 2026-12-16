//! The outer search of one survival marginal-slope problem: the rigid pilot, the
//! exact-joint search over `[ρ | log κ | baseline chart | log σ]`, and the Jeffreys
//! arming lifecycle around them.

use super::fit_problem::SurvivalFitProblem;
use super::*;
use crate::exact_mode_branch::{ExactCoefficientModeBranch, OuterWalkSignals};
use crate::fit_orchestration::FitFailure;
use std::cell::Cell;

/// Installs the one-step pilot's `[time, marginal, slope]` coefficients into each
/// of those blocks `hints` does not already carry, and returns which it seeded.
///
/// At the default `g = 0` the slope block has no curvature, and the objective is
/// not concave in β (`c(g) = √(1 + s²g²)` couples slope and location), so a start at
/// zero can leave the inner solve stalled or in another basin (gam#808, gam#2627). A
/// re-solve carries its converged fit's mode, the nearby problem's operating point,
/// which is kept (gam#2926). A seed that is not finite is not installed.
pub(super) fn seed_uncarried_blocks(hints: &mut ThetaHints, pilot: [Array1<f64>; 3]) -> [bool; 3] {
    let slots = [
        &mut hints.time_beta,
        &mut hints.marginal_beta,
        &mut hints.slope_beta,
    ];
    let mut seeded = [false; 3];
    for ((slot, seed), seeded) in slots.into_iter().zip(pilot).zip(&mut seeded) {
        if slot.is_none() && seed.iter().all(|v| v.is_finite()) {
            *slot = Some(seed);
            *seeded = true;
        }
    }
    seeded
}

/// Which exact outer derivatives a member serves at the seed.
struct OuterDerivatives {
    gradient: bool,
    hessian: bool,
}

pub(super) struct SurvivalFitSearch<'a> {
    problem: &'a SurvivalFitProblem,
    data: ArrayView2<'a, f64>,
    options: &'a BlockwiseFitOptions,
    kappa_options: &'a SpatialLengthScaleOptimizationOptions,
    /// Where the next solve starts each block.
    hints: RefCell<ThetaHints>,
    /// Whether `hints` or the outer cache already hold a better start than the rigid
    /// pilot at ρ = 0: a re-solve, a usable cached ρ, or a converged solve.
    pilot_is_moot: Cell<bool>,
    /// What the last refused outer evaluation proves about arming.
    refusal_evidence: RefCell<Option<gam_problem::jeffreys_arming::JeffreysArmingEvidence>>,
}

impl<'a> SurvivalFitSearch<'a> {
    pub(super) fn new(
        problem: &'a SurvivalFitProblem,
        data: ArrayView2<'a, f64>,
        options: &'a BlockwiseFitOptions,
        kappa_options: &'a SpatialLengthScaleOptimizationOptions,
        re_solve_hints: Option<ThetaHints>,
        pilot: [Array1<f64>; 3],
    ) -> Self {
        // The outer optimizer's own validity rule: a cached entry it would refuse is
        // no seed, and skipping the pilot for it would leave the search without one.
        let cached = options
            .cache_session
            .as_ref()
            .and_then(|session| session.load())
            .is_some_and(|entry| {
                gam_solve::rho_optimizer::cache_entry_would_help_outer(
                    &entry,
                    problem.setup.rho_dim(),
                )
            });
        let pilot_is_moot = Cell::new(cached || re_solve_hints.is_some());
        let mut hints = re_solve_hints.unwrap_or_default();
        let seeded = seed_uncarried_blocks(&mut hints, pilot);
        log::debug!(
            "[survival-marginal-slope/pilot] the one-step pilot seeded [time, marginal, slope]={seeded:?}"
        );
        Self {
            problem,
            data,
            options,
            kappa_options,
            hints: RefCell::new(hints),
            pilot_is_moot,
            refusal_evidence: RefCell::new(None),
        }
    }

    /// Solves the unarmed member, and the armed one only on the unarmed member's own
    /// typed evidence: the final fit's refusal, else the last outer evaluation's, or a
    /// certified fit whose truncated posterior is improper (gam#979). Every family of
    /// one member evaluates one objective (gam#2994, gam#2995).
    pub(super) fn solve(
        &self,
    ) -> Result<SpatialLengthScaleOptimizationResult<UnifiedFitResult>, FitFailure> {
        crate::custom_family::arm_on_evidence(
            self.solve_member(false),
            |solved| &mut solved.fit,
            |refusal| {
                refusal
                    .jeffreys_arming_evidence()
                    .or_else(|| self.refusal_evidence.take())
            },
            |_, _| self.solve_member(true),
        )
    }

    fn blocks_and_family(
        &self,
        theta: &Array1<f64>,
        [marginal_design, slope_design]: [&TermCollectionDesign; 2],
        armed: bool,
    ) -> Result<(Vec<ParameterBlockSpec>, SurvivalMarginalSlopeFamily), String> {
        let problem = self.problem;
        let rho = theta.slice(s![..problem.setup.rho_dim()]).to_owned();
        let blocks = problem.blocks(
            &self.hints.borrow(),
            &rho,
            marginal_design,
            slope_design,
            FlexActivation::On,
        )?;
        let family =
            problem.family(marginal_design, slope_design, theta, FlexActivation::On, armed)?;
        Ok((blocks, family))
    }

    /// Fits the rigid model at ρ = 0 and starts the search from its coefficients. A
    /// pilot that does not converge, or is refused (an unpenalised design can be rank
    /// deficient where the penalised one is not), leaves the hints as they are.
    fn run_pilot(&self, armed: bool) -> Result<(), FitFailure> {
        let problem = self.problem;
        let started = std::time::Instant::now();
        let blocks = problem
            .blocks(
                &self.hints.borrow(),
                &Array1::zeros(problem.core_rho_dim),
                &problem.marginal_design,
                &problem.slope_design,
                FlexActivation::OffForRigidPilot,
            )
            .map_err(FitFailure::invariant)?;
        let family = problem
            .family(
                &problem.marginal_design,
                &problem.slope_design,
                &problem.setup.theta0(),
                FlexActivation::OffForRigidPilot,
                armed,
            )
            .map_err(FitFailure::invariant)?;
        let mut options = self.options.clone();
        options.compute_covariance = false;
        let outcome = fit_custom_family_fixed_log_lambda_warm_start(&family, &blocks, &options);
        let elapsed = started.elapsed().as_secs_f64();
        match outcome {
            Ok((betas, converged, cycles)) => {
                log::debug!(
                    "[survival-marginal-slope/pilot] converged={converged} cycles={cycles} elapsed={elapsed:.3}s"
                );
                if converged {
                    let mut betas = betas.into_iter();
                    let mut hints = self.hints.borrow_mut();
                    hints.time_beta = betas.next();
                    hints.marginal_beta = betas.next();
                    hints.slope_beta = betas.next();
                    self.pilot_is_moot.set(true);
                }
            }
            Err(error) => log::debug!(
                "[survival-marginal-slope/pilot] refused, elapsed={elapsed:.3}s: {error}"
            ),
        }
        Ok(())
    }

    fn outer_derivatives(
        &self,
        family: &SurvivalMarginalSlopeFamily,
        blocks: &[ParameterBlockSpec],
    ) -> Result<OuterDerivatives, FitFailure> {
        let setup = &self.problem.setup;
        // `gpu=required` for a frame the device row jet does not compute is refused
        // here, once, instead of at every trial point (gam#3000).
        if !(family.flex_active() || family.flex_timewiggle_active() || family.per_z_slope_active())
        {
            in_slope_frame!(family, P, Frame, {
                rigid_row_jet_decision::<P, Frame>(family.n).map_err(FitFailure::input)?;
            });
        }
        let (gradient, hessian) = custom_family_outer_derivatives(family, blocks, self.options);
        let completion_moves_with_psi = family.jeffreys_completion_outer_derivatives().is_some()
            && family.joint_jeffreys_information_depends_on_psi();
        // The armed completion's explicit σ derivative needs the σ-mixed third
        // information derivative, which has no closed form here. Whether the member
        // arms is known only after the unarmed search, so either member refuses the
        // configuration before its search (gam#2945).
        if completion_moves_with_psi && self.problem.sigma_is_learned {
            return Err(SurvivalMarginalSlopeError::UnsupportedConfiguration {
                reason: "a learned Gaussian frailty σ with the armed Jeffreys completion is refused: the \
                         fit refits armed on typed evidence (#979), and the armed completion's explicit \
                         σ derivative needs the σ-mixed third information derivative, which is not \
                         derived, so the armed fit would have neither an exact outer gradient nor a \
                         curvature certificate; it is refused before the unarmed fit as well (gam#2945)"
                    .to_string(),
            }
            .into());
        }
        // Exact curvature over ψ reads every ψ pair's second-order terms and, armed,
        // the ψ-mixed third information derivatives. Those are served on the rigid frame
        // and through the time wiggle's ζ composition; where ψ also moves the priced
        // completion, only on the time-constant rigid frame (gam#2765, gam#2893, gam#2930,
        // gam#3061). Declaring curvature elsewhere would refuse every trial point that
        // asks for it.
        let rigid_third = family.rigid_psi_jeffreys_third_served();
        let armed_curvature_served = if completion_moves_with_psi {
            rigid_third && !family.slope_is_follow_up_varying()
        } else {
            rigid_third || family.timewiggle_psi_jeffreys_third_served()
        };
        let psi_curvature_served = setup.theta0().len() == setup.rho_dim()
            || (family.psi_second_order_pairs_served(setup.log_kappa_dim())
                && (!family.joint_jeffreys_term_required() || armed_curvature_served));
        Ok(OuterDerivatives {
            gradient: matches!(gradient, gam_problem::Derivative::Analytic),
            hessian: hessian.is_analytic() && psi_curvature_served,
        })
    }

    fn solve_member(
        &self,
        armed: bool,
    ) -> Result<SpatialLengthScaleOptimizationResult<UnifiedFitResult>, FitFailure> {
        let problem = self.problem;
        let setup = &problem.setup;
        self.refusal_evidence.replace(None);
        // `warm_start_from` resumes the outer search `fit_custom_family` owns on the
        // driver's fast path; a saved model's point does not describe the driver's own.
        if self.options.warm_start.is_some()
            && !(setup.auxiliary_dim() == 0
                && (!self.kappa_options.enabled || setup.log_kappa_dim() == 0))
        {
            return Err(SurvivalMarginalSlopeError::UnsupportedConfiguration {
                reason: format!(
                    "warm_start_from resumes a fit whose only outer coordinates are smoothing \
                     parameters; this fit also searches {} length-scale and {} auxiliary coordinates",
                    setup.log_kappa_dim(),
                    setup.auxiliary_dim(),
                ),
            }
            .into());
        }
        if !self.pilot_is_moot.get() {
            self.run_pilot(armed)?;
        }
        let (seed_blocks, seed_family) = self
            .blocks_and_family(
                &setup.theta0(),
                [&problem.marginal_design, &problem.slope_design],
                armed,
            )
            .map_err(FitFailure::invariant)?;
        // A width mismatch is named here; the capability hooks below would assert on it.
        crate::custom_family::validate_blockspecs(&seed_blocks).map_err(|reason| {
            FitFailure::invariant(format!(
                "[survival-marginal-slope] assembled block specs invalid: {reason}"
            ))
        })?;
        let derivatives = self.outer_derivatives(&seed_family, &seed_blocks)?;
        log::debug!(
            "[survival-marginal-slope/outer] solve start armed={armed} rho_dim={} log_kappa_dim={} aux_dim={} exact gradient={} hessian={}",
            setup.rho_dim(),
            setup.log_kappa_dim(),
            setup.auxiliary_dim(),
            derivatives.gradient,
            derivatives.hessian,
        );
        let outer_policy = seed_family.outer_derivative_policy(&seed_blocks, self.options);
        let walk_signals = OuterWalkSignals::default();
        let mode_branch = RefCell::new(ExactCoefficientModeBranch::new(walk_signals.clone()));
        // The driver hands over a cached flat β before any evaluation; the block widths
        // that split it are known at the first one.
        let pending_beta_seed = RefCell::new(None::<Array1<f64>>);
        let last_layout =
            RefCell::new(None::<(Array1<f64>, crate::custom_family::SharedCustomFamilyHyperLayout)>);
        optimize_spatial_length_scale_exact_joint_typed(
            self.data,
            &[problem.marginal_spec.clone(), problem.slope_spec.clone()],
            &[
                spatial_length_scale_term_indices(&problem.marginal_spec),
                spatial_length_scale_term_indices(&problem.slope_spec),
            ],
            self.kappa_options,
            setup,
            derivatives.gradient,
            derivatives.hessian,
            true,
            Some(walk_signals.clone()),
            outer_policy,
            |theta, _: &[TermCollectionSpec], designs: &[TermCollectionDesign], provenance| {
                let (mut blocks, family) = self
                    .blocks_and_family(theta, [&designs[0], &designs[1]], armed)
                    .map_err(FitFailure::invariant)?;
                // A start carried across an outer step can sit outside the likelihood
                // domain of the new baseline chart (gam#2765).
                family
                    .retreat_seed_into_follow_up_domain(&mut blocks)
                    .map_err(FitFailure::numerical)?;
                let fit = match provenance {
                    SpatialFitProvenance::NoOuterOptimization => {
                        inner_fit(&family, &blocks, self.options)?
                    }
                    SpatialFitProvenance::Certified { outer, mode } => {
                        inner_fit_from_certified_outer(
                            &family,
                            &blocks,
                            self.options,
                            mode,
                            theta,
                            outer,
                        )?
                    }
                };
                self.pilot_is_moot.set(true);
                self.hints
                    .replace(problem.extra.converged_hints(&fit.block_states));
                Ok(fit)
            },
            |theta,
             specs: &[TermCollectionSpec],
             designs: &[TermCollectionDesign],
             requested_mode,
             owned_value_mode| {
                use gam_problem::EvalMode;
                let started = std::time::Instant::now();
                let rho = theta.slice(s![..setup.rho_dim()]).to_owned();
                let (mut blocks, family) = self.blocks_and_family(theta, [&designs[0], &designs[1]], armed)?;
                if let Some(beta_seed) = pending_beta_seed.borrow_mut().take() {
                    let widths: Vec<usize> = blocks.iter().map(|b| b.design.ncols()).collect();
                    match CustomFamilyWarmStart::from_cached_beta(&widths, &beta_seed) {
                        Ok(seed) => {
                            if !mode_branch.borrow_mut().install_seed(seed) {
                                log::trace!(
                                    "[survival-marginal-slope/outer] an accepted iterate already anchors the coefficient mode; the cached β is not used"
                                );
                            }
                        }
                        Err(e) => log::debug!(
                            "[survival-marginal-slope/outer] cached β rejected: {e}; starting cold"
                        ),
                    }
                }
                family.retreat_seed_into_follow_up_domain(&mut blocks)?;
                let mode = match requested_mode {
                    EvalMode::ValueGradientHessian if !derivatives.hessian => {
                        EvalMode::ValueAndGradient
                    }
                    other => other,
                };
                let same_point = |last: &Array1<f64>| {
                    last.iter().map(|v| v.to_bits()).eq(theta.iter().map(|v| v.to_bits()))
                };
                let cached = last_layout
                    .borrow()
                    .as_ref()
                    .filter(|(last, _)| same_point(last))
                    .map(|(_, layout)| Arc::clone(layout));
                let layout = match cached {
                    Some(layout) => layout,
                    None => {
                        let layout = problem.hyper_layout(self.data, theta, specs, designs)?;
                        last_layout.replace(Some((theta.clone(), Arc::clone(&layout))));
                        layout
                    }
                };
                let outer_options = crate::outer_subsample::exact_outer_options(
                    &joint_hyper_options_for_outer_tolerance(self.options, self.kappa_options.rel_tol),
                );
                // The refusal travels typed: the outer startup restores the seed from its
                // certificate and the arming lifecycle reads it (gam#2695, gam#3467).
                let refuse = |error: gam_problem::CustomFamilyError| {
                    log::debug!(
                        "[survival-marginal-slope/outer-eval] refused at inner cycle budget {}: {error}",
                        outer_options.inner_max_cycles,
                    );
                    self.refusal_evidence.replace(error.jeffreys_arming_evidence());
                    ExactJointRefusal::from(error)
                };
                let selection = match owned_value_mode {
                    Some(value_selection) => upgrade_custom_family_joint_hyper_mode_shared(
                        &family,
                        &blocks,
                        &outer_options,
                        &rho,
                        layout,
                        value_selection,
                        mode,
                    ),
                    None => {
                        let (_, candidates) =
                            mode_branch.borrow_mut().candidates(mode, theta, &rho);
                        evaluate_custom_family_joint_hyper_best_mode_shared(
                            &family,
                            &blocks,
                            &outer_options,
                            &rho,
                            layout,
                            &candidates,
                            mode,
                        )
                    }
                }
                .map_err(refuse)?;
                self.refusal_evidence.replace(None);
                mode_branch.borrow_mut().record_value(
                    requested_mode,
                    theta,
                    selection.result.warm_start.clone(),
                    selection.result.inner_converged,
                );
                if !selection.result.inner_converged {
                    return Err("exact survival marginal-slope inner solve did not converge"
                        .to_string()
                        .into());
                }
                // An inner mode with an indefinite constrained Hessian is no Laplace mode, so
                // no curvature exists there: the point is infeasible, and an infinite
                // objective makes the search step back instead of ending the fit (gam#979).
                let infeasible = matches!(mode, EvalMode::ValueGradientHessian)
                    && !selection.result.outer_hessian.is_analytic();
                log::debug!(
                    "[survival-marginal-slope/outer-eval] objective={:.6e} mode={requested_mode:?} infeasible={infeasible} elapsed={:.3}s",
                    selection.result.objective,
                    started.elapsed().as_secs_f64(),
                );
                Ok(ExactJointEvaluation {
                    objective: if infeasible {
                        f64::INFINITY
                    } else {
                        selection.result.objective
                    },
                    gradient: selection.result.gradient.clone(),
                    hessian: selection.result.outer_hessian.clone(),
                    mode: selection,
                })
            },
            |_, _, _| {
                Err::<ExactJointEfsEvaluation<CustomFamilyJointHyperModeSelection>, _>(
                    ExactJointRefusal::Reason(
                        "survival marginal-slope has no fixed-point outer step".to_string(),
                    ),
                )
            },
            crate::marginal_slope_shared::make_beta_seed_validator(&pending_beta_seed),
        )
    }
}
