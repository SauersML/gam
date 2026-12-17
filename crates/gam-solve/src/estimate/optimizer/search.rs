//! The outer searches of a standard fit: over ρ alone, or over ρ and the shape
//! parameters of a flexible link or of the likelihood.

use super::*;
use crate::estimate::evaluation::materialize_link_outer_hessian;
use crate::estimate::external_options::resolved_external_inverse_link;
use crate::estimate::reml::reml_outer_engine::EvalMode;
use crate::estimate::rho_domain::{PenaltyRangeGrams, ResolvabilityDomain, precision_box};
use crate::model_types::FaceProbe;
use crate::rho_optimizer::{
    InnerProgressFeedback, OuterEvalOrder, OuterProblem, OuterResult, SeedOutcome,
    probe_face_for_a_lower_basin,
};
use gam_problem::{DeclaredHessianForm, Derivative, HessianValue, OrderedRhoBounds, OuterEval};
use std::sync::atomic::{AtomicBool, AtomicUsize};

/// What every search of one fit reads.
pub(super) struct SearchProblem<'a> {
    pub(super) cfg: Arc<RemlConfig>,
    pub(super) weights: ArrayView1<'a, f64>,
    pub(super) columns: usize,
    pub(super) scale: gam_problem::ResolvedLikelihoodScale,
    /// The caller's ρ, when it has one coordinate per penalty.
    pub(super) heuristic: Option<ArrayView1<'a, f64>>,
    /// `XᵀWX` on each penalty's columns at the cold P-IRLS start.
    pub(super) start_curvature: Option<PenaltyRangeGrams>,
    /// The box ρ is searched in, which is also the box its certificate judges
    /// rails against (#2412, #2812).
    pub(super) domain: ResolvabilityDomain,
    /// Where every term has lost its penalty. The criterion only rises below it, except along
    /// a penalty whose energy still counts, so a second minimum is looked for here and not at
    /// the edge of `domain`.
    pub(super) least_penalized: Array1<f64>,
    /// The search only finds where another one starts (`FitOptions::preliminary`).
    pub(super) preliminary: bool,
}

/// The certified Laplace optimum a search continues from under the #784
/// correction admitted there (#1082).
pub(super) struct Restart {
    pub(super) rho: Array1<f64>,
    /// The exact outer Hessian there, for the corrected search's BFGS.
    pub(super) curvature: Option<Array2<f64>>,
}

impl SearchProblem<'_> {
    /// The search over ρ and, behind it, the coordinates of `shape`.
    fn outer_problem(&self, state: &RemlState<'_>, shape: Option<&ShapeSearch>) -> OuterProblem {
        let domain = &self.domain;
        let tail = shape.map_or(0, ShapeSearch::dim);
        let (lower, upper) = shape.map_or_else(Default::default, |shape| {
            shape.bounds(self.cfg.link_function())
        });
        let limits = |of_rho: &[bool]| [of_rho, &vec![false; tail]].concat();
        OuterProblem::new(domain.lower.len() + tail)
            .with_psi_dim(tail)
            .with_preliminary(self.preliminary)
            .with_gradient(Derivative::Analytic)
            .with_hessian(DeclaredHessianForm::Either)
            // The EFS step models the penalty traces of the gradient. The
            // constrained Laplace term adds a part that is no penalty trace, so
            // its fixed point belongs to another criterion (gam#2765).
            .with_disable_fixed_point(state.fit_prices_constrained_laplace())
            .with_tolerance(self.cfg.reml_convergence_tolerance)
            .with_inner_progress_feedback(InnerProgressFeedback {
                accepted_iter: Arc::new(AtomicUsize::new(0)),
                last_iters: Arc::clone(&state.last_inner_iters),
                last_converged: Arc::clone(&state.last_inner_converged),
                // The standard path has no reader of the cold re-evaluation
                // pulse (#2349).
                force_cold: Arc::new(AtomicBool::new(false)),
            })
            .with_problem_size(self.weights.len(), self.columns)
            .with_information_count(outer_information_count(self.scale, self.weights))
            .with_bounds(joint(&domain.lower, lower), joint(&domain.upper, upper))
            .with_limit_faces(limits(&domain.lower_is_limit), limits(&domain.upper_is_limit))
            // One coordinate layout for every order the terms and tensor margins
            // may be written in (#1538, #1539). The shape stays behind ρ.
            .with_rho_canonical_keys(state.canonical_rho_keys(domain.lower.len()).map(|keys| {
                keys.into_iter().chain(std::iter::repeat_n(u64::MAX, tail)).collect()
            }))
    }

    /// Search ρ from one start, then from the least-penalized face when the
    /// criterion there is below the certified optimum (#1561). A continued
    /// search starts at a certified optimum and is not probed.
    pub(super) fn over_rho(
        &self,
        state: &mut RemlState<'_>,
        restart: Option<&Restart>,
    ) -> Result<(OuterResult, Option<FaceProbe>), EstimationError> {
        let domain = &self.domain;
        let corrected = restart.is_some();
        let mut problem = self.outer_problem(state, None);
        if let Some(Restart {
            rho,
            curvature: Some(hessian),
        }) = restart
        {
            problem = problem.with_initial_curvature(rho.clone(), hessian.clone());
        }
        let first = problem
            .clone()
            .with_initial_rho(self.start_rho(state, restart)?);
        let certified = run_over_rho(state, &first, corrected)?;
        if corrected || domain.lower.is_empty() {
            return Ok((certified, None));
        }
        // The energy of a ridge that ended below that would hide every gain of the others.
        let mut face = self.least_penalized.clone();
        face.zip_mut_with(&certified.rho, |edge, &rho| *edge = edge.min(rho));
        probe_face_for_a_lower_basin(
            state,
            certified,
            face,
            |state, rho| state.compute_cost(rho),
            |state, start| {
                let from_face = problem.clone().with_initial_rho(start);
                run_over_rho(state, &from_face, corrected)
            },
        )
    }

    /// Whether the certified optimum `outer` of the Laplace criterion is also that of the
    /// criterion with the correction admitted there, whose gradient there is `gradient`.
    ///
    /// It is where a Newton step can no longer lower the corrected criterion by what the data
    /// resolve, the standard `outer` was certified by. The correction is a small term whose
    /// curvature is left out of that step, so the curvature is the one the certificate read.
    /// The bound on the decrease left is then that of the corrected criterion, whose value
    /// carries the error of the quadrature on top, at most one more band.
    pub(super) fn stays_optimal(&self, outer: &mut OuterResult, gradient: &Array1<f64>) -> bool {
        let k = self.domain.lower.len();
        let bounds = (self.domain.lower.clone(), self.domain.upper.clone());
        let gradient = crate::rho_optimizer::project_gradient_vector(
            &outer.rho.slice(s![..k]).to_owned(),
            gradient,
            Some(&crate::rho_optimizer::rail_relaxed_bounds(&bounds)),
        );
        let resolution = 0.5 / outer_information_count(self.scale, self.weights);
        let error = outer
            .criterion_certificate
            .as_mut()
            .and_then(|certificate| certificate.criterion_error.as_mut());
        let (Some(hessian), Some(error)) = (outer.final_hessian.as_ref(), error) else {
            return false;
        };
        let value_band = 2.0 * error.value_band;
        let left = newton_decrement(hessian, &gradient);
        let stays = left.is_some_and(|left| left <= resolution - value_band);
        log::debug!(
            "[#784] the corrected criterion can still fall by {left:?} at the Laplace optimum, \
             against a resolution of {resolution:.3e}: {}",
            if stays { "it stays the optimum" } else { "the search goes on" },
        );
        if let Some(left) = left.filter(|_| stays) {
            *error = crate::model_types::CriterionErrorBound {
                decrease_left: left,
                value_band,
            };
        }
        stays
    }

    /// Where a lower basin than that of the optimum `rho` is looked for. The energy of a ridge
    /// that ended below the least-penalized point would hide every gain of the others there.
    fn least_penalized_face(&self, rho: ArrayView1<'_, f64>) -> Array1<f64> {
        let mut face = self.least_penalized.clone();
        face.zip_mut_with(&rho, |edge, &rho| *edge = edge.min(rho));
        face
    }

    /// The one start of a ρ search: a restart's ρ, else the caller's, else the
    /// point `ln(tr(XᵀWX_j)/tr(S_j))` that balances each penalty against the
    /// data curvature it regularizes (#2069, #1575). A coordinate that point
    /// cannot place starts at the prior weights' own log scale (#877, #893). An
    /// entry of the caller's that is not finite is placed the same way.
    fn start_rho(
        &self,
        state: &RemlState<'_>,
        restart: Option<&Restart>,
    ) -> Result<Array1<f64>, EstimationError> {
        let domain = &self.domain;
        let window = OrderedRhoBounds::envelope(
            domain.lower.iter().copied(),
            domain.upper.iter().copied(),
        )?;
        let given = restart.map(|restart| restart.rho.view()).or(self.heuristic);
        if let Some(given) = given.filter(|given| given.iter().all(|value| value.is_finite())) {
            return Ok(given.mapv(|value| window.clamp(value)));
        }
        let anchor =
            Array1::from_elem(domain.lower.len(), window.clamp(state.rho_weight_anchor()));
        let mut start = self
            .start_curvature
            .as_ref()
            .and_then(|curvature| state.analytic_initial_sp_rho(&anchor, window, curvature))
            .unwrap_or(anchor);
        for (start, &given) in start.iter_mut().zip(given.iter().flatten()) {
            if given.is_finite() {
                *start = window.clamp(given);
            }
        }
        Ok(start)
    }

    /// Search `(ρ, shape)` jointly on the LAML, with no prior on the shape, and
    /// probe the least-penalized face as [`Self::over_rho`] does.
    pub(super) fn over_rho_and_shape(
        &self,
        state: &mut RemlState<'_>,
        shape: &ShapeSearch,
    ) -> Result<(OuterResult, Option<FaceProbe>), EstimationError> {
        let k = self.domain.lower.len();
        let problem = self.outer_problem(state, Some(shape));
        let first = problem
            .clone()
            .with_initial_rho(joint(&self.start_rho(state, None)?, shape.start()));
        let certified = self.run_over_rho_and_shape(state, &first, shape)?;
        if k == 0 {
            return Ok((certified, None));
        }
        let (rho, coordinates) = certified.rho.view().split_at(Axis(0), k);
        let face = joint(&self.least_penalized_face(rho), coordinates.to_vec());
        probe_face_for_a_lower_basin(
            state,
            certified,
            face,
            |state, theta| self.criterion_at_shape(state, shape, theta),
            |state, start| {
                self.run_over_rho_and_shape(state, &problem.clone().with_initial_rho(start), shape)
            },
        )
    }

    /// The joint criterion at `theta = (ρ, shape)`, from the evaluator that forms
    /// its gradient: both carry the inner-KKT envelope term `−½·rᵀH⁻¹r` (#1876).
    fn criterion_at_shape(
        &self,
        state: &mut RemlState<'_>,
        shape: &ShapeSearch,
        theta: &Array1<f64>,
    ) -> Result<f64, EstimationError> {
        let (rho, coordinates) = theta.view().split_at(Axis(0), self.domain.lower.len());
        install_shape(state, &shape.config_at(&self.cfg, coordinates)?);
        Ok(state
            .evaluate_unified_with_link_ext(&rho.to_owned(), EvalMode::ValueOnly)?
            .cost)
    }

    /// One certified search of the joint criterion from `search`'s start.
    fn run_over_rho_and_shape(
        &self,
        state: &mut RemlState<'_>,
        search: &OuterProblem,
        shape: &ShapeSearch,
    ) -> Result<OuterResult, EstimationError> {
        let k = self.domain.lower.len();
        let dim = k + shape.dim();
        let at = |state: &mut RemlState<'_>, theta: &Array1<f64>| {
            let (rho, coordinates) = theta.view().split_at(Axis(0), k);
            install_shape(state, &shape.config_at(&self.cfg, coordinates)?);
            Ok::<_, EstimationError>(rho.to_owned())
        };
        let mut objective = search
            .build_objective(
                state,
                |state: &mut &mut RemlState<'_>, theta: &Array1<f64>| {
                    self.criterion_at_shape(state, shape, theta)
                },
                |state: &mut &mut RemlState<'_>, theta: &Array1<f64>| {
                    let rho = at(state, theta)?;
                    let mode = EvalMode::ValueGradientHessian;
                    let mut result = state.evaluate_unified_with_link_ext(&rho, mode)?;
                    let gradient = result
                        .gradient_for_mode(mode, dim)
                        .map_err(|reason| EstimationError::TrialPointRefused { reason })?;
                    Ok(OuterEval {
                        cost: result.cost,
                        gradient,
                        hessian: HessianValue::Dense(materialize_link_outer_hessian(
                            result.hessian,
                            dim,
                        )?),
                        inner_beta_hint: state.current_original_basis_beta(),
                    })
                },
                Some(|state: &mut &mut RemlState<'_>| {
                    state.reset_outer_seed_state();
                    install_shape(state, &self.cfg);
                }),
                Some(|state: &mut &mut RemlState<'_>, theta: &Array1<f64>| {
                    let rho = at(state, theta)?;
                    state.compute_efs_steps_with_link_ext(&rho)
                }),
            )
            .with_criterion_invariance(|state: &mut &mut RemlState<'_>, rho: &Array1<f64>| {
                state.criterion_invariant_directions(rho)
            })
            .with_seed_inner_state(seed_inner_beta);
        search.run(&mut objective, shape.context())
    }
}

/// `(ρ, shape)` as one outer coordinate vector.
fn joint(rho: &Array1<f64>, shape: Vec<f64>) -> Array1<f64> {
    rho.iter().copied().chain(shape).collect()
}

/// One certified search of the standard criterion from `search`'s start.
fn run_over_rho(
    state: &mut RemlState<'_>,
    search: &OuterProblem,
    corrected: bool,
) -> Result<OuterResult, EstimationError> {
    let mut objective = search
        .build_objective_with_eval_order(
            state,
            |state: &mut &mut RemlState<'_>, rho: &Array1<f64>| state.compute_cost(rho),
            |state: &mut &mut RemlState<'_>, rho: &Array1<f64>| {
                state.compute_outer_eval_with_order(rho, OuterEvalOrder::ValueGradientHessian)
            },
            |state: &mut &mut RemlState<'_>, rho: &Array1<f64>, order: OuterEvalOrder| {
                state.compute_outer_eval_with_order(rho, order)
            },
            Some(|state: &mut &mut RemlState<'_>| state.reset_outer_seed_state()),
            // The EFS map is a fixed point of the Laplace trace identity alone,
            // and never sees the #784 correction's ρ-gradient.
            (!corrected).then_some(|state: &mut &mut RemlState<'_>, rho: &Array1<f64>| {
                state.compute_efs_steps(rho)
            }),
        )
        // Both ends of λ have exact limits, so a certificate can prove a rail
        // there instead of measuring a tail beside the box (#2348).
        .with_rail_face_limit(
            |state: &mut &mut RemlState<'_>, rho: &Array1<f64>, face: &[usize]| {
                state.rail_face_limit(rho, face)
            },
        )
        .with_zero_smoothing_face(
            |state: &mut &mut RemlState<'_>, rho: &Array1<f64>, face: &[usize]| {
                state.zero_smoothing_face(rho, face)
            },
        )
        // The directions of ρ along which the penalty map does not move (#2676).
        .with_criterion_invariance(|state: &mut &mut RemlState<'_>, rho: &Array1<f64>| {
            state.criterion_invariant_directions(rho)
        })
        .with_seed_inner_state(seed_inner_beta);
    search.run(&mut objective, "standard REML")
}

/// Start the next inner solve at `beta`. The state drops a vector of another
/// width, so a seed from another fold still resumes at its ρ.
fn seed_inner_beta(
    state: &mut &mut RemlState<'_>,
    beta: &Array1<f64>,
) -> Result<SeedOutcome, EstimationError> {
    state.setwarm_start_original_beta(Some(beta.view()));
    Ok(SeedOutcome::Installed)
}

/// The coordinates searched after ρ. They stay in the optimizer's own chart:
/// the link state stores them through its smooth bounds.
pub(super) enum ShapeSearch {
    Mixture(MixtureLinkSpec),
    /// `(ε, ln δ)` of a sinh-arcsinh or beta-logistic link.
    Sas(SasLinkSpec),
    /// `(ln(σ/s₀), ln ν)` at the response's own scale `s₀`
    /// ([`pirls::student_t_reference_scale`]). The shift leaves every
    /// derivative in `ln σ` alone and makes the coordinate, its box and its zero
    /// start equivariant under `y ↦ a·y`.
    StudentT(f64),
    /// `ln(θ/θ₀)` of an estimated negative binomial, from its start `θ₀`
    /// ([`pirls::negbin_start_theta`]).
    NegativeBinomial(f64),
}

impl ShapeSearch {
    /// The shape `opts` asks this fit to search, if any.
    pub(super) fn of(
        opts: &ExternalOptimOptions,
        sas_link: Option<SasLinkSpec>,
        cfg: &RemlConfig,
        y: ArrayView1<'_, f64>,
        offset: ArrayView1<'_, f64>,
        w: ArrayView1<'_, f64>,
    ) -> Result<Option<Self>, EstimationError> {
        let mixture = opts
            .fit
            .mixture_link
            .clone()
            .filter(|spec| opts.fit.optimize_mixture && !spec.initial_rho.is_empty());
        let sas = sas_link.filter(|_| opts.fit.optimize_sas);
        Ok(if let Some(spec) = mixture {
            Some(Self::Mixture(spec))
        } else if let Some(spec) = sas {
            Some(Self::Sas(spec))
        } else if cfg.likelihood.student_t_parameters().is_some() {
            Some(Self::StudentT(pirls::student_t_reference_scale(
                y, offset, w,
            )?))
        } else if let ResponseFamily::NegativeBinomial {
            theta_fixed: false, ..
        } = cfg.likelihood.spec.response
        {
            Some(Self::NegativeBinomial(pirls::negbin_start_theta(
                y, offset, w,
            )?))
        } else {
            None
        })
    }

    /// Whether the #784 correction is derived for this likelihood. It is admitted at
    /// the joint optimum, and the search under it moves `ρ` alone: `θ` stays where the
    /// uncorrected criterion put it.
    pub(super) fn takes_block_correction(&self) -> bool {
        matches!(self, Self::NegativeBinomial(_))
    }

    fn dim(&self) -> usize {
        match self {
            Self::Mixture(spec) => spec.initial_rho.len(),
            Self::Sas(_) | Self::StudentT(_) => 2,
            Self::NegativeBinomial(_) => 1,
        }
    }

    pub(super) fn start(&self) -> Vec<f64> {
        match self {
            Self::Mixture(spec) => spec.initial_rho.to_vec(),
            Self::Sas(spec) => vec![spec.initial_epsilon, spec.initial_log_delta],
            Self::StudentT(_) => vec![0.0, 0.0],
            Self::NegativeBinomial(_) => vec![0.0],
        }
    }

    /// Each is a log-scale or shape coordinate with no penalty spectrum, so it
    /// takes the precision box (#2902, #4482), except that sinh-arcsinh's
    /// `ln δ` passes a smooth bound and stops moving at the edge of its support.
    fn bounds(&self, link: LinkFunction) -> (Vec<f64>, Vec<f64>) {
        let (lower, upper) = precision_box();
        let mut bounds = (vec![lower; self.dim()], vec![upper; self.dim()]);
        if matches!(self, Self::Sas(_)) && !matches!(link, LinkFunction::BetaLogistic) {
            (bounds.0[1], bounds.1[1]) = crate::mixture_link::smooth_bound_support(
                crate::mixture_link::sas_log_delta_domain_bound(),
            );
        }
        bounds
    }

    fn context(&self) -> &'static str {
        match self {
            Self::StudentT(_) => "Student-t scale and degrees of freedom",
            Self::NegativeBinomial(_) => "negative-binomial overdispersion",
            Self::Mixture(_) | Self::Sas(_) => "mixture/SAS flexible link",
        }
    }

    /// `cfg` with its link or likelihood at these coordinates.
    pub(super) fn config_at(
        &self,
        cfg: &RemlConfig,
        at: ArrayView1<'_, f64>,
    ) -> Result<RemlConfig, EstimationError> {
        let mut cfg = cfg.clone();
        let family_link = cfg.link_function();
        let link = |mixture: Option<&MixtureLinkSpec>, sas: Option<SasLinkSpec>| {
            resolved_external_inverse_link(family_link, None, mixture, sas)
        };
        match self {
            Self::Mixture(spec) => {
                let spec = MixtureLinkSpec {
                    components: spec.components.clone(),
                    initial_rho: at.to_owned(),
                };
                cfg.link_kind = link(Some(&spec), None)?;
            }
            Self::Sas(_) => {
                cfg.link_kind = link(
                    None,
                    Some(SasLinkSpec {
                        initial_epsilon: at[0],
                        initial_log_delta: at[1],
                    }),
                )?;
            }
            Self::StudentT(reference) => {
                cfg.likelihood = cfg
                    .likelihood
                    .with_student_t(reference * at[0].exp(), at[1].exp());
            }
            Self::NegativeBinomial(start) => {
                cfg.likelihood = cfg.likelihood.with_estimated_scale(start * at[0].exp());
            }
        }
        Ok(cfg)
    }
}

/// Take every later evaluation at `cfg`'s link shape and likelihood parameters.
pub(super) fn install_shape(state: &mut RemlState<'_>, cfg: &RemlConfig) {
    state.set_link_states(
        cfg.link_kind.mixture_state().cloned(),
        cfg.link_kind.sas_state().copied(),
    );
    state.set_likelihood_parameters(&cfg.likelihood);
}

/// Pin the λ-search nuisance freeze to a canonical, cache-independent anchor
/// (#2363).
///
/// The λ-search optimizes `F(ρ) = REML(ρ, ψ)` with the estimated nuisance ψ
/// (Gamma shape, Tweedie φ, Beta precision) held FIXED across ρ. Without that
/// freeze ψ is re-profiled from every trial's warm-start η, the analytic outer
/// gradient — which holds ψ fixed — can never match the cost's ψ(ρ) motion, the
/// projected gradient floors above tolerance and the search stalls or rails
/// (#1074 / #1477 / #2369). The freeze is therefore load-bearing; what was not
/// load-bearing, and was wrong, is WHERE ψ got captured.
///
/// Capturing ψ at the first inner solve that happened to converge made the
/// criterion a function of the search path: a donated start decides which
/// solve that is, and one Beta fit reported REML −6.382e2 cold and −7.408e2 warm.
///
/// So ψ is defined by a computation that depends on nothing but
/// `(data, model spec)`: solve P-IRLS at the symmetric reference ρ = 0 (every
/// λ = 1 — the same order-invariant reference point `canonical_rho_keys` uses to
/// label ρ-coordinates) on a state that has no warm start attached, and let the
/// ordinary capture path freeze ψ at THAT
/// solve's converged η. If the reference point's inner solve does not converge,
/// the caller's full-length heuristic ρ (clamped into the design's
/// resolvability envelope) is the one other anchor tried, so the anchor stays a
/// pure function of the problem in every branch.
///
/// The warm-start slots are emptied on the way IN, so the anchor solve cannot
/// inherit a caller-supplied β. They are deliberately NOT emptied on the way out:
/// the β the anchor leaves behind is itself a function of (data, model spec), so
/// letting the search start from it keeps both a cold and a warm run entering the
/// search from the same predictor — and it is the same β the ρ = 0 reference solve
/// used to leave there before this function existed, so the cold path is
/// unchanged.
///
/// The ρ-keyed eval/P-IRLS memos are kept: they cache a deterministic
/// computation at a ρ the caller is about to evaluate again.
///
/// Negative-Binomial θ is not handled here: it is searched with ρ
/// ([`ShapeSearch::NegativeBinomial`]).
///
/// `external_hyper_count` is the number of design-moving coordinates the caller
/// searches with ρ, so that the anchor memoizes no value under another
/// correction policy than the search will read it under.
pub(crate) fn freeze_lambda_search_nuisance_at_canonical_anchor(
    reml_state: &RemlState<'_>,
    resolved_likelihood_scale: &gam_problem::ResolvedLikelihoodScale,
    k: usize,
    heuristic_log_lambdas: Option<&[f64]>,
    external_hyper_count: usize,
) -> Result<(), EstimationError> {
    let (frozen, family) = match resolved_likelihood_scale {
        gam_problem::ResolvedLikelihoodScale::Gamma {
            estimated: true, ..
        } => (&reml_state.frozen_gamma_shape, "gamma shape"),
        gam_problem::ResolvedLikelihoodScale::Tweedie {
            estimated: true, ..
        } => (&reml_state.frozen_tweedie_phi, "tweedie dispersion"),
        gam_problem::ResolvedLikelihoodScale::BetaPrecision {
            estimated: true, ..
        } => (&reml_state.frozen_beta_phi, "beta precision"),
        gam_problem::ResolvedLikelihoodScale::Dispersion {
            estimated: true, ..
        } => (&reml_state.frozen_dispersion_phi, "dispersion"),
        _ => return Ok(()),
    };
    if k == 0 || frozen.load(Ordering::Relaxed) != 0 {
        return Ok(());
    }
    // The anchor must see the same starting predictor on every machine, so an
    // externally supplied seed is not admissible input to it.
    reml_state.clear_warm_start_mode();
    reml_state.clear_warm_start_adaptive_signals();

    // The anchors are clamped into the envelope of the design's own #2812
    // resolvability domain, the domain the λ search then runs on (#2902 row 9).
    // Past the ρ = 0 anchor they are tried only when its inner solve refused.
    // They are read at the prior weights: the start working weight carries the
    // nuisance this freeze is about to fix, so it is not yet defined here.
    let (domain_lower, domain_upper) =
        crate::estimate::rho_domain::resolvability_domain_from_design(
            reml_state.weights,
            &reml_state.x,
            &reml_state.canonical_penalties,
        )
        .map_err(EstimationError::LayoutError)?;
    let envelope = gam_problem::OrderedRhoBounds::envelope(
        domain_lower.iter().copied(),
        domain_upper.iter().copied(),
    )?;
    let mut anchors = vec![Array1::<f64>::zeros(k)];
    let known = |given: &&[f64]| given.len() == k && given.iter().all(|value| value.is_finite());
    if let Some(heuristic) = heuristic_log_lambdas.filter(known) {
        let clamped = Array1::from_iter(heuristic.iter().map(|&value| envelope.clamp(value)));
        if clamped.iter().any(|value| *value != 0.0) {
            anchors.push(clamped);
        }
    }
    for anchor in &anchors {
        if let Err(error) = reml_state.compute_cost_with_ext_count(anchor, external_hyper_count) {
            log::trace!("[OUTER] nuisance anchor candidate rejected: {error:?}");
            continue;
        }
        let bits = frozen.load(Ordering::Relaxed);
        if bits != 0 {
            log::debug!(
                "[OUTER] {family} λ-search freeze anchored at ρ=[{}] before any warm start (#2363): \
                 value {:.6e}; the outer criterion is now a function of the data and the model spec alone",
                anchor
                    .iter()
                    .take(4)
                    .map(|value| format!("{value:.3}"))
                    .collect::<Vec<_>>()
                    .join(","),
                f64::from_bits(bits),
            );
            break;
        }
    }
    if frozen.load(Ordering::Relaxed) == 0 {
        // No deterministic anchor produced a converged inner solve. The search
        // is about to try the same points and will report its own refusal;
        // leaving the freeze unset keeps the pre-existing capture path rather
        // than converting an outer-search failure into a different error here.
        log::debug!(
            "[OUTER] no deterministic anchor converged for the {family} λ-search freeze; \
             the outer criterion cannot be pinned before the outer search"
        );
    }
    Ok(())
}

/// `gᵀH⁻¹g` over the coordinates with a gradient, twice what a Newton step gains. A
/// coordinate at a bound its gradient points out of has none. `None` where the curvature is
/// not positive, so that no step bounds the gain.
fn newton_decrement(hessian: &Array2<f64>, gradient: &Array1<f64>) -> Option<f64> {
    let free: Vec<usize> = (0..gradient.len()).filter(|&i| gradient[i] != 0.0).collect();
    if free.is_empty() {
        return Some(0.0);
    }
    let gradient = gradient.select(Axis(0), &free);
    let hessian = hessian.select(Axis(0), &free).select(Axis(1), &free);
    let factor = hessian.cholesky(faer::Side::Lower).ok()?;
    let decrement = gradient.dot(&factor.solvevec(&gradient));
    decrement.is_finite().then_some(decrement)
}

#[cfg(test)]
mod newton_decrement_4595_tests {
    use super::newton_decrement;
    use ndarray::array;

    /// A Newton step gains `½gᵀH⁻¹g` over the coordinates that can move, and nothing bounds
    /// the gain where the criterion curves down.
    #[test]
    fn the_decrement_is_what_the_coordinates_that_can_move_leave() {
        let hessian = array![[2.0, 1.0, 0.0], [1.0, 3.0, 0.0], [0.0, 0.0, -1.0]];
        let left = newton_decrement(&hessian, &array![1e-2, 0.0, 0.0]);
        assert!(left.is_some_and(|left| (left - 5e-5).abs() < 1e-15), "{left:?}");
        let both = newton_decrement(&hessian, &array![1e-2, 1e-2, 0.0]);
        assert!(both.is_some_and(|both| (both - 6e-5).abs() < 1e-15), "{both:?}");
        assert_eq!(newton_decrement(&hessian, &array![0.0, 0.0, 0.0]), Some(0.0));
        assert_eq!(newton_decrement(&hessian, &array![0.0, 0.0, 1e-9]), None);
    }
}

/// The Fisher-information count `n_eff` the outer criterion is summed over.
/// It sets the criterion's statistical resolution `τ_stat = 1/(2·n_eff)` (#3192).
///
/// Take a likelihood whose prior weights enter as `Σ wᵢ ℓᵢ` with no scale
/// absorbing them. A row of weight `c` is then exactly `c` rows of weight one:
/// the inner mode, `H = XᵀWX + S_λ` and the LAML criterion `V` are the same
/// under both encodings (#893). The resolution must be the same too, and that
/// forces `n_eff = Σ wᵢ`. The rows are the wrong count: a binomial with trials
/// as weights would certify at a `τ_stat` `mean(w)` times looser than the same
/// data in Bernoulli rows.
///
/// The count holds with an estimated nuisance too. The Gamma shape, the
/// Tweedie, Beta and generic dispersions and the NB `θ` are each normalized by
/// `Σ wᵢ`, so each one is itself unchanged by replication.
///
/// Only the profiled Gaussian scale `φ̂ = D_p/(n − M_p)` absorbs a global
/// rescale `w → c·w`, leaving `V` fixed up to a constant (#877). There the count
/// must be invariant under that rescale, and `Σ wᵢ` is not, so it is the rows.
///
/// The match is exhaustive on purpose: a new scale variant has to decide
/// whether it absorbs the weights.
fn outer_information_count(
    scale: gam_problem::ResolvedLikelihoodScale,
    prior_weights: ndarray::ArrayView1<'_, f64>,
) -> f64 {
    use gam_problem::ResolvedLikelihoodScale as Scale;
    match scale {
        Scale::ProfiledGaussian => prior_weights.len() as f64,
        Scale::FixedGaussian { .. }
        | Scale::Unit
        | Scale::Gamma { .. }
        | Scale::Tweedie { .. }
        | Scale::BetaPrecision { .. }
        | Scale::NegativeBinomial { .. }
        | Scale::Dispersion { .. }
        | Scale::Unspecified => prior_weights.sum(),
    }
}

#[cfg(test)]
mod outer_information_count_3192_tests {
    use super::outer_information_count;
    use gam_problem::ResolvedLikelihoodScale as Scale;
    use ndarray::array;

    /// #3192: a binomial with trials as prior weights is the same data as its
    /// Bernoulli rows, and its criterion is identical under both encodings
    /// (#893), so it declares the information count `Σ trials`: exactly the
    /// row count of the replicated encoding. The profiled Gaussian scale
    /// absorbs a global weight rescale, so it declares its rows, unchanged
    /// by `w → c·w`.
    #[test]
    fn replication_weights_count_their_sum_and_a_profiled_scale_counts_rows() {
        let trials = array![3.0, 1.0, 5.0, 2.0];
        let replicated_rows = ndarray::Array1::<f64>::from_elem(11, 1.0);
        assert_eq!(outer_information_count(Scale::Unit, trials.view()), 11.0);
        assert_eq!(
            outer_information_count(Scale::Unit, trials.view()),
            outer_information_count(Scale::Unit, replicated_rows.view()),
        );
        assert_eq!(
            outer_information_count(Scale::ProfiledGaussian, trials.view()),
            4.0
        );
        let rescaled = trials.mapv(|w| 10.0 * w);
        assert_eq!(
            outer_information_count(Scale::ProfiledGaussian, rescaled.view()),
            outer_information_count(Scale::ProfiledGaussian, trials.view()),
        );
    }
}

#[cfg(test)]
mod certified_shape_tests {
    use super::*;
    use ndarray::array;

    /// A shape search can end on a refused trial, whose link the state then still
    /// holds. The fit's criterion is the one at the shape it reports.
    #[test]
    fn a_shape_search_reports_the_criterion_at_its_certified_shape() {
        let n = 240;
        let trials = 200.0;
        let x = Array2::from_shape_fn((n, 3), |(i, j)| {
            let t = 2.0 * (i as f64 + 0.5) / n as f64 - 1.0;
            [1.0, 2.0 * t, (5.0 * t).sin()][j]
        });
        let link = |epsilon: f64, log_delta: f64| SasLinkSpec {
            initial_epsilon: epsilon,
            initial_log_delta: log_delta,
        };
        let truth = state_from_sasspec(link(0.3, -0.25)).expect("a valid shape");
        let y = x.dot(&array![-0.2, 1.1, 0.5]).mapv(|eta| {
            let mean = crate::mixture_link::sas_inverse_link_jet(eta, truth.epsilon, truth.log_delta)
                .expect("a finite predictor")
                .mu;
            (trials * mean).round() / trials
        });
        let w = Array1::from_elem(n, trials);
        let offset = Array1::zeros(n);
        let penalties = || vec![BlockwisePenalty::new(1..3, Array2::eye(2))];
        let options = |start: SasLinkSpec, optimize_sas: bool| ExternalOptimOptions {
            family: LikelihoodSpec::new(
                ResponseFamily::Binomial,
                InverseLink::Sas(state_from_sasspec(start).expect("a valid start")),
            ),
            fit: FitOptions {
                sas_link: Some(start),
                optimize_sas,
                compute_inference: false,
                max_iter: 200,
                tol: 1e-8,
                nullspace_dims: vec![0],
                ..FitOptions::default()
            },
        };
        let fit = optimize_external_designwith_heuristic_log_lambdas(
            y.view(),
            w.view(),
            x.clone(),
            offset.view(),
            penalties(),
            None,
            &options(link(0.0, 0.0), true),
        )
        .expect("a certified fit");
        let FittedLinkState::Sas { state, .. } = fit.fitted_link else {
            panic!("a sinh-arcsinh fit reports its link");
        };
        let at_reported_shape = crate::estimate::evaluate_externalcost(
            y.view(),
            w.view(),
            x,
            offset.view(),
            &penalties(),
            &options(link(state.epsilon, state.log_delta), false),
            &fit.log_lambdas,
        )
        .expect("the criterion at the reported point");
        let reported = fit.reml_score.expect("a binomial fit has a criterion");
        assert!(
            (reported - at_reported_shape).abs() <= 1e-7 * at_reported_shape.abs().max(1.0),
            "reported {reported}, at the reported shape {at_reported_shape}"
        );
    }
}
