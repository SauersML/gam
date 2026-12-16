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
            .with_gradient(Derivative::Analytic)
            .with_hessian(if shape.is_some() || state.declares_analytic_outer_hessian() {
                DeclaredHessianForm::Either
            } else {
                DeclaredHessianForm::Unavailable
            })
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
        let analytic_hessian = state.declares_analytic_outer_hessian();
        let corrected = restart.is_some();
        let mut problem = self.outer_problem(state, None);
        if let Some(Restart {
            rho,
            curvature: Some(hessian),
        }) = restart
        {
            problem = problem.with_initial_curvature(rho.clone(), hessian.clone());
        }
        let mut first = problem
            .clone()
            .with_initial_rho(self.start_rho(state, restart)?);
        // The on-disk iterate belongs to this search, not to the face's.
        if let Some(session) = state.outer_cache_session() {
            first = first.with_cache_session(session);
        }
        let certified = run_over_rho(state, &first, analytic_hessian, corrected)?;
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
                run_over_rho(state, &from_face, analytic_hessian, corrected)
            },
        )
    }

    /// The one start of a ρ search: a restart's ρ, else the caller's, else the
    /// point `ln(tr(XᵀWX_j)/tr(S_j))` that balances each penalty against the
    /// data curvature it regularizes (#2069, #1575). A coordinate that point
    /// cannot place starts at the prior weights' own log scale (#877, #893).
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
        if let Some(given) = restart.map(|restart| restart.rho.view()).or(self.heuristic) {
            return Ok(given.mapv(|value| window.clamp(value)));
        }
        let anchor =
            Array1::from_elem(domain.lower.len(), window.clamp(state.rho_weight_anchor()));
        Ok(self
            .start_curvature
            .as_ref()
            .and_then(|curvature| state.analytic_initial_sp_rho(&anchor, window, curvature))
            .unwrap_or(anchor))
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
        let mut first = problem
            .clone()
            .with_initial_rho(joint(&self.start_rho(state, None)?, shape.start()));
        if let Some(session) = state.outer_cache_session() {
            first = first.with_cache_session(session);
        }
        let certified = self.run_over_rho_and_shape(state, &first, shape)?;
        if k == 0 {
            return Ok((certified, None));
        }
        let face = joint(&self.domain.lower, certified.rho.slice(s![k..]).to_vec());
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
    analytic_hessian: bool,
    corrected: bool,
) -> Result<OuterResult, EstimationError> {
    let order = if analytic_hessian {
        OuterEvalOrder::ValueGradientHessian
    } else {
        OuterEvalOrder::ValueAndGradient
    };
    let mut objective = search
        .build_objective_with_eval_order(
            state,
            |state: &mut &mut RemlState<'_>, rho: &Array1<f64>| state.compute_cost(rho),
            |state: &mut &mut RemlState<'_>, rho: &Array1<f64>| {
                state.compute_outer_eval_with_order(rho, order)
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
            .mixture_link
            .clone()
            .filter(|spec| opts.optimize_mixture && !spec.initial_rho.is_empty());
        let sas = sas_link.filter(|_| opts.optimize_sas);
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
/// criterion a function of the search path: a warm-start cache chooses which
/// solve that is, and one Beta fit reported REML −6.382e2 cold and −7.408e2 warm.
///
/// So ψ is defined by a computation that depends on nothing but
/// `(data, model spec)`: solve P-IRLS at the symmetric reference ρ = 0 (every
/// λ = 1 — the same order-invariant reference point `canonical_rho_keys` uses to
/// label ρ-coordinates) on a state that has no warm start attached and no
/// persistent session open, and let the ordinary capture path freeze ψ at THAT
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
/// unchanged. It does mean `load_persistent_warm_start_once` finds an occupied
/// slot and skips its restore, which is the point: that restore would hand the
/// warm run a different starting β and a different set of adaptive LM/tolerance
/// signals. Nothing is lost — the cached β still reaches the inner solve at the
/// cached ρ through `OuterConfig::initial_inner_seed`, which installs it at
/// exactly the outer coordinate that owns it.
///
/// The on-disk session must not be active while this computation runs (the inner
/// solve would reload the cached β mid-anchor), so a direct call on an attached
/// state is refused. The design-moving evaluator satisfies this precondition
/// with `RemlState::without_persistent_warm_start_store`; the standard evaluator
/// calls before attaching persistence. The ρ-keyed eval/P-IRLS memos are kept:
/// they cache a deterministic computation at a ρ the caller is about to evaluate
/// again.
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
    if reml_state.persistent_warm_start_store().is_some() {
        crate::bail_invalid_estim!(
            "the {family} λ-search freeze must be anchored before the persistent warm-start \
             layer is attached, or while it is scoped off (#2363/#2426); with the on-disk \
             session open the anchor solve would reload the cached β and the outer criterion \
             would again depend on cache state"
        );
    }
    // The anchor must see the same starting predictor on every machine, so an
    // externally supplied seed is not admissible input to it.
    reml_state.clear_warm_start_predictor_state();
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
    if let Some(heuristic) = heuristic_log_lambdas.filter(|h| h.len() == k) {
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
            latent_cloglog: None,
            mixture_link: None,
            optimize_mixture: false,
            sas_link: Some(start),
            optimize_sas,
            compute_inference: false,
            max_iter: 200,
            tol: 1e-8,
            nullspace_dims: vec![0],
            linear_constraints: None,
            firth_bias_reduction: None,
            rho_prior: Default::default(),
            persistent_warm_start_store: None,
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
