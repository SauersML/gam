use super::*;
use gam_problem::OrderedRhoBounds;
use std::sync::RwLock;

impl<'a> RemlState<'a> {
    pub(crate) const POLISH_NORM_RATIO: f64 = 0.25;

    pub(crate) fn apply_inner_polish_step_to_warm_start(
        &self,
        bundle: &EvalShared,
        solution_beta: &Array1<f64>,
        polish_step: &Array1<f64>,
    ) {
        if !self.warm_start_enabled.load(Ordering::Relaxed)
            || solution_beta.len() != polish_step.len()
        {
            return;
        }
        let polish_norm_squared = polish_step.dot(polish_step);
        let beta_norm_squared = solution_beta.dot(solution_beta);
        if !polish_norm_squared.is_finite()
            || !beta_norm_squared.is_finite()
            || polish_norm_squared > Self::POLISH_NORM_RATIO * beta_norm_squared
        {
            log::debug!(
                "[POLISH-SKIP] reason=large_step polish_norm²={} beta_norm²={}",
                polish_norm_squared,
                beta_norm_squared
            );
            return;
        }
        let polished_solution_beta = solution_beta - polish_step;
        let pirls_result = bundle.pirls_result.as_ref();
        // A constrained mode is no free stationary point, so a full-space Newton
        // step from it is not a better start.
        if self.prices_constrained_laplace(pirls_result) {
            return;
        }
        let beta_original = polished_solution_beta;
        if beta_original.len() != self.p || beta_original.iter().any(|v| !v.is_finite()) {
            return;
        }
        // The unified evaluator already paid for w = H^{-1}r, so β - w is a free
        // one-step inner polish. Store it as the next warm start.
        self.warm_start_beta
            .write()
            .expect("warm-start beta lock poisoned")
            .replace(Coefficients::new(beta_original));
    }

    pub(crate) fn analytic_outer_hessian_enabled(&self) -> bool {
        // A latched #784 block correction splices `Δ_b` with its exact
        // gradient and ρ-Hessian, unless `Δ_b` has no closed-form Hessian on
        // this fit, when the criterion it defines has none.
        self.block_correction_hessian_refusal().is_none()
    }

    pub(crate) fn sparse_exact_beta_original(&self, pirls_result: &PirlsResult) -> Array1<f64> {
        Self::vector_in_original_basis(pirls_result, pirls_result.beta_transformed.as_ref())
    }

    /// A coefficient or score vector of the P-IRLS frame in the original basis.
    /// `Qs` is orthogonal, so both rotate as `v ↦ Qs v`.
    pub(crate) fn vector_in_original_basis(
        pirls_result: &PirlsResult,
        vector: &Array1<f64>,
    ) -> Array1<f64> {
        match pirls_result.coordinate_frame {
            pirls::PirlsCoordinateFrame::OriginalSparseNative => vector.clone(),
            pirls::PirlsCoordinateFrame::TransformedQs => {
                pirls_result.reparam_result.qs.dot(vector)
            }
        }
    }

    /// Constraint rows of the P-IRLS frame as rows over the original
    /// coefficients: `A ↦ A Qsᵀ`.
    pub(crate) fn rows_in_original_basis(
        pirls_result: &PirlsResult,
        rows: &Array2<f64>,
    ) -> Array2<f64> {
        match pirls_result.coordinate_frame {
            pirls::PirlsCoordinateFrame::OriginalSparseNative => rows.clone(),
            pirls::PirlsCoordinateFrame::TransformedQs => {
                gam_linalg::faer_ndarray::fast_abt(rows, &pirls_result.reparam_result.qs)
            }
        }
    }

    pub(crate) fn bundle_matrix_in_original_basis(
        &self,
        pirls_result: &PirlsResult,
        matrix: &Array2<f64>,
    ) -> Array2<f64> {
        match pirls_result.coordinate_frame {
            pirls::PirlsCoordinateFrame::OriginalSparseNative => matrix.clone(),
            pirls::PirlsCoordinateFrame::TransformedQs => {
                let qs = &pirls_result.reparam_result.qs;
                let tmp = gam_linalg::faer_ndarray::fast_ab(qs, matrix);
                gam_linalg::faer_ndarray::fast_abt(&tmp, qs)
            }
        }
    }

    pub(crate) fn dense_penalty_logdet_derivs(
        &self,
        rho: &Array1<f64>,
        e_for_logdet: &Array2<f64>,
        bundle: &EvalShared,
        mode: super::reml_outer_engine::EvalMode,
    ) -> Result<(usize, super::reml_outer_engine::PenaltyLogdetDerivs), EstimationError> {
        let logdet_s_start = std::time::Instant::now();
        let lambdas =
            Array1::from_vec(gam_problem::checked_exp_log_strengths(rho.iter().copied())?);

        // Value, rank, and ρ-derivatives of `log|Σ λ_k S_k|₊` ALL come from one
        // [`PenaltyPseudologdet`] (one eigendecomposition, one positive
        // eigenspace) so the analytic gradient differentiates exactly the value
        // the cost reports. A previous split — value from the structural-rank
        // `fixed_subspace_penalty_rank_and_logdet_from_subspace` (top-`rank`
        // eigenvalues) but derivatives from the eigenvalue-thresholded
        // `PenaltyPseudologdet` — let the two range over different eigenspaces
        // whenever a penalty eigenvalue sat near the noise band, which
        // sign-/scale-corrupted the GLM ρ-gradient against FD while the cost
        // stayed FD-consistent (#901: the canonical-empty Gaussian path was
        // immune because there BOTH value and derivative use the same
        // threshold). The penalty logdet is orthogonal-invariant, so the
        // original-basis canonical penalties give the same result as
        // transformed-basis roots.
        let (penalty_rank, log_det_s, det1, det2_full) = if !self.canonical_penalties.is_empty()
            && self.canonical_penalties.len() == rho.len()
        {
            let (value, rank, det1, det2) =
                self.structural_penalty_logdet_value_and_derivatives_block_local(&lambdas, bundle)?;
            (rank, value, det1, det2)
        } else {
            // No canonical penalties (or a length mismatch). This branch carries
            // the combined penalty `log|Σ λ_k S_k|₊` value+rank from the subspace eigensystem of the
            // assembled `E` (the eigenvalues of `EᵀE = Σ λ_k S_k`), but the
            // per-component matrices `S_k` are NOT available here, so the exact
            // ρ-derivatives `∂/∂ρ_k log|ΣλS|₊ = λ_k·tr((ΣλS)⁺ S_k)` (and the
            // second derivative) cannot be formed component-wise from this
            // object.
            //
            // REACHABILITY: the cost path keeps `rho.len()` in lockstep with
            // `canonical_penalties.len()` (the smoothing-parameter coordinate is
            // one λ per canonical penalty), so any penalized fit (`rho.len() > 0`)
            // routes through the `canonical_penalties` branch above, where the
            // exact derivatives ARE formed. `canonical_penalties` is empty ONLY
            // when there are no smoothing parameters at all, i.e. `rho.len() == 0`
            // — and then the derivative arrays are genuinely empty (`(0,)`/`(0,0)`),
            // which is exact, not a desync. Returning identically-zero
            // `rho.len()`-sized derivatives for a ρ-dependent cost term would be
            // the #901 objective↔gradient desync bug class, so this branch must
            // NEVER reach the outer optimizer with `rho.len() > 0` while reporting
            // a zero gradient. Fail loud instead of silently mis-optimizing ρ if a
            // future penalty configuration ever lands a penalized fit here without
            // a per-component representation.
            //
            // This branch is the only consumer of the `EᵀE` eigensystem, so it
            // is formed here rather than by the callers on every evaluation.
            let subspace = self.compute_penalty_subspace(e_for_logdet)?;
            let (rank, value) = self.fixed_subspace_penalty_rank_and_logdet_from_subspace(&subspace);
            if !rho.is_empty() {
                crate::bail_invalid_estim!(
                    "penalty log|Σλ S|₊ ρ-derivatives unavailable: rho_dim={} but no canonical \
                     penalties provide a per-component S_k representation. The combined EᵀE subspace eigensystem yields the value \
                     and rank but cannot form the exact ρ-gradient λ_k·tr((ΣλS)⁺ S_k) — refusing \
                     to feed the outer REML optimizer an identically-zero gradient for a \
                     ρ-dependent cost term (#901 objective↔gradient desync). penalty_rank={}",
                    rho.len(),
                    rank
                );
            }
            (
                rank,
                value,
                Array1::zeros(rho.len()),
                Array2::zeros((rho.len(), rho.len())),
            )
        };
        log::debug!(
            "[STAGE] logdet S rho_dim={} penalty_rank={} elapsed={:.3}s",
            rho.len(),
            penalty_rank,
            logdet_s_start.elapsed().as_secs_f64(),
        );

        let det2 = if mode == super::reml_outer_engine::EvalMode::ValueGradientHessian {
            Some(det2_full)
        } else {
            None
        };
        Ok((
            penalty_rank,
            super::reml_outer_engine::PenaltyLogdetDerivs {
                value: log_det_s,
                first: det1,
                second: det2,
            },
        ))
    }

    /// Add a correction over the evaluator's own (ρ, ext) coordinates to `result`.
    pub(crate) fn add_correction(
        &self,
        mut result: super::reml_outer_engine::RemlLamlResult,
        name: &'static str,
        correction: &CriterionCorrection,
    ) -> Result<super::reml_outer_engine::RemlLamlResult, EstimationError> {
        result.cost += correction.value;
        result.criterion_components.fixed_beta += correction.value;
        if let Some(correction_hess) = correction.hessian.as_ref() {
            crate::objective_base::add_rho_block_dense_to_hessian(
                &mut result.hessian,
                correction_hess,
            )
            .map_err(EstimationError::InvalidInput)?;
        }
        if let (Some(ref mut grad), Some(correction_grad)) =
            (result.gradient.as_mut(), correction.gradient.as_ref())
        {
            if correction_grad.len() == grad.len() {
                **grad += correction_grad;
            } else {
                // The unified evaluator returns one gradient entry per
                // (ρ, ext_coord) coordinate; theta-only correction atoms must
                // emit exactly the same coordinate layout. An arity mismatch
                // means the correction and evaluator were assembled against
                // different coordinate sets, which would yield a structurally
                // inconsistent total gradient and is therefore rejected
                // outright instead of silently zero-padding or truncating.
                crate::bail_invalid_estim!(
                    "{name} gradient has {1} entries for the evaluator's {0} coordinates",
                    grad.len(),
                    correction_grad.len()
                );
            }
        }
        Ok(result)
    }

    /// Build the inverse link from the runtime link state, mirroring the
    /// dispatch in `hessian_cde_arrays`. Used by the #784 block-local sampled
    /// marginalization to evaluate μ at displaced η.
    pub(crate) fn runtime_inverse_link(&self) -> InverseLink {
        let link_function = self.config.link_function();
        if let Some(state) = self.runtime_mixture_link_state.clone() {
            InverseLink::Mixture(state)
        } else if let Some(state) = self.runtime_sas_link_state {
            if matches!(link_function, LinkFunction::BetaLogistic) {
                InverseLink::BetaLogistic(state)
            } else {
                InverseLink::Sas(state)
            }
        } else {
            self.config.link_kind.clone()
        }
    }


    pub(super) fn should_compute_hot_diagnostics(&self, eval_idx: u64) -> bool {
        // Keep expensive diagnostics out of the hot path unless they can
        // be surfaced. This has zero effect on optimization math.
        // Emit on the first eval and then once every this-many evals so a long
        // outer optimization leaves a periodic trace without flooding the log.
        const HOT_DIAGNOSTIC_EVAL_INTERVAL: u64 = 200;
        log::log_enabled!(log::Level::Debug)
            && (eval_idx == 1 || eval_idx.is_multiple_of(HOT_DIAGNOSTIC_EVAL_INTERVAL))
    }

    pub(crate) fn invalidate_link_dependent_state(&self) {
        self.cache_manager.clear_eval_and_factor_caches();
        self.cache_manager
            .pirls_cache
            .write()
            .expect("PIRLS result cache lock poisoned")
            .clear();
        // Under a link change the previous link's working-weight
        // curvature differs from the new link's, so the previous
        // solve's β, damping and iteration count are all calibrated to the
        // wrong geometry. Wipe in lockstep.
        self.clear_warm_start_mode();
        self.clear_warm_start_adaptive_signals();
    }

    /// Drop the stored mode. Called on link change, on surface reset, on
    /// outer-seed restart, on a failed PIRLS solve, and on any other event after
    /// which it no longer belongs to the problem the next solve will see.
    pub(crate) fn clear_warm_start_mode(&self) {
        self.warm_start_beta
            .write()
            .expect("warm-start beta lock poisoned")
            .take();
        self.warm_start_rho
            .write()
            .expect("warm-start rho lock poisoned")
            .take();
    }

    /// The mode-response columns, unless the mode is constrained: its response
    /// holds only while its active face does.
    pub(crate) fn unconstrained_mode_response_cols(
        &self,
        bundle: &EvalShared,
        cols: &Array2<f64>,
    ) -> Option<Array2<f64>> {
        if cols.ncols() == 0 || cols.nrows() != self.p {
            return None;
        }
        (!self.prices_constrained_laplace(bundle.pirls_result.as_ref())).then(|| cols.clone())
    }

    /// Forget what the previous inner solve reported: its iteration count, its
    /// convergence, and the damping it ended on.
    pub(crate) fn clear_warm_start_adaptive_signals(&self) {
        self.last_inner_iters.store(0, Ordering::Relaxed);
        self.last_inner_converged.store(false, Ordering::Relaxed);
        self.last_pirls_lm_lambda.store(0, Ordering::Relaxed);
    }

    pub(crate) fn set_link_states(
        &mut self,
        mixture_link_state: Option<gam_problem::MixtureLinkState>,
        sas_link_state: Option<SasLinkState>,
    ) {
        let changed = self.runtime_mixture_link_state != mixture_link_state
            || self.runtime_sas_link_state != sas_link_state;
        if !changed {
            return;
        }
        self.runtime_mixture_link_state = mixture_link_state;
        self.runtime_sas_link_state = sas_link_state;
        *self
            .persistent_warm_start_key
            .write()
            .expect("persistent warm-start key lock poisoned") = None;
        self.persistent_warm_start_loaded
            .store(false, Ordering::Relaxed);
        self.invalidate_link_dependent_state();
    }

    /// Install the Student-t `(σ, ν)` the next evaluation is taken at. They are
    /// outer hyperparameters on the same footing as a flexible link's shape, so
    /// a change invalidates exactly what [`Self::set_link_states`] does.
    pub(crate) fn set_student_t_state(
        &mut self,
        sigma: f64,
        nu: f64,
    ) -> Result<(), EstimationError> {
        if self.config.likelihood.student_t_parameters().is_none() {
            crate::bail_invalid_estim!(
                "Student-t (sigma, nu) installed on a {} fit",
                self.config.likelihood.spec.response.name()
            );
        }
        self.install_student_t_state(sigma, nu);
        Ok(())
    }

    /// Restore the Student-t `(σ, ν)` carried by `likelihood` — the outer
    /// seed-reset hook's counterpart of [`Self::set_student_t_state`]. A no-op
    /// for every other family.
    pub(crate) fn restore_student_t_state(&mut self, likelihood: &GlmLikelihoodSpec) {
        if self.config.likelihood.student_t_parameters().is_some()
            && let Some(Ok((sigma, nu))) = likelihood.student_t_parameters()
        {
            self.install_student_t_state(sigma, nu);
        }
    }

    fn install_student_t_state(&mut self, sigma: f64, nu: f64) {
        if let Some(Ok(current)) = self.config.likelihood.student_t_parameters()
            && current == (sigma, nu)
        {
            return;
        }
        let mut config = self.config.as_ref().clone();
        config.likelihood = config.likelihood.clone().with_student_t(sigma, nu);
        self.config = Arc::new(config);
        *self
            .persistent_warm_start_key
            .write()
            .expect("persistent warm-start key lock poisoned") = None;
        self.persistent_warm_start_loaded
            .store(false, Ordering::Relaxed);
        self.invalidate_link_dependent_state();
    }

    /// Returns the eta-derivative carriers (c = dW/deta, d = d^2W/deta^2) for
    /// the exact Hessian surface that PIRLS accepted at the mode.
    ///
    /// For canonical links these coincide with the Fisher arrays; for
    /// non-canonical links they carry the clamped **observed-information**
    /// curvature used on the PIRLS left-hand side, including the residual-
    /// dependent corrections:
    ///   c_obs = c_Fisher + h'*B - (y-mu)*B_eta
    ///   d_obs = d_Fisher + h''*B + 2*h'*B_eta - (y-mu)*B_etaeta
    ///
    /// These flow into the outer REML gradient's C[v] correction term and
    /// the outer Hessian's Q[v_k, v_l] correction term. Using the observed
    /// versions is required for the exact Laplace approximation; Fisher
    /// versions would yield a PQL-type surrogate. See response.md Section 3.
    pub(crate) fn hessian_cd_arrays(
        &self,
        pirls_result: &PirlsResult,
    ) -> Result<(Array1<f64>, Array1<f64>), EstimationError> {
        Ok((
            pirls_result.solve_c_array.to_owned(),
            pirls_result.solve_d_array.to_owned(),
        ))
    }

    pub(crate) fn hessian_surface_arrays(
        &self,
        pirls_result: &PirlsResult,
    ) -> Result<(Array1<f64>, Array1<f64>, Array1<f64>), EstimationError> {
        let (c_array, d_array) = self.hessian_cd_arrays(pirls_result)?;
        crate::pirls::exact_hessian_surface_arrays(
            pirls_result.final_weights_signed(),
            &c_array,
            &d_array,
            &pirls_result.final_eta.to_owned(),
        )
    }

    /// Returns the (c, d, e) per-row mode-curvature carriers required for
    /// the derivatives of the Firth Laplace remainder.
    ///
    /// `c` and `d` are the same observed-information arrays returned by
    /// [`hessian_cd_arrays`] (cᵢ = ∂Wᵢ/∂ηᵢ, dᵢ = ∂²Wᵢ/∂ηᵢ²); `e` is the
    /// next term in the η-Taylor expansion, eᵢ = ∂³Wᵢ/∂ηᵢ³, so that
    /// ∂c/∂θ |_β = d ⊙ ∂η/∂θ and ∂d/∂θ |_β = e ⊙ ∂η/∂θ along any chain
    /// rule that flows through η.
    ///
    /// For canonical Logit on a binomial likelihood, W = h'(η)²/V(μ)
    /// reduces to W = h'(η) (because V(μ) = h'(η) for the canonical
    /// pairing μ(1−μ)), so ∂³W/∂η³ = h''''(η) and the closed-form 5-jet
    /// (`mixture_link::logit_inverse_link_jet5`) gives that exactly. We
    /// clamp to zero in saturated tails where the jet is dominated by
    /// floating-point noise (matching the existing `c_array`/`d_array`
    /// saturation handling).
    ///
    /// For non-canonical Bernoulli links (Probit, CLogLog, SAS,
    /// BetaLogistic, Mixture) eᵢ is the third η-derivative of the row's
    /// observed information from `pirls::bernoulli_observed_information_jet`,
    /// linear in the derivatives of log μ and log(1−μ), so no division by
    /// V = μ(1−μ) occurs where μ' and 1−μ underflow together (#3317).
    ///
    /// Every other exact-curvature family uses the analytic
    /// `pirls::e_obs_from_jets` formula. It expresses
    ///   ∂³W_obs/∂η³ = W_F''' + h₃ T₁ + 3 h₂ T₂ + 3 h₁ T₃ − (y−μ) T₄
    /// where T = h₁/(φV), T_k = ∂^k T/∂η^k, and W_F = h₁ T. Everything
    /// is closed-form in h₁..h₅ (inverse-link jet plus
    /// `inverse_link_pdf{third,fourth}_derivative_for_inverse_link`)
    /// and the variance jet V, V₁..V₄. The production path is fully
    /// analytic.
    pub(crate) fn hessian_cde_arrays(
        &self,
        pirls_result: &PirlsResult,
    ) -> Result<(Array1<f64>, Array1<f64>, Array1<f64>), EstimationError> {
        let c_array = pirls_result.solve_c_array.to_owned();
        let d_array = pirls_result.solve_d_array.to_owned();
        let n = d_array.len();
        let mut e_array = Array1::<f64>::zeros(n);

        let inverse_link = self.runtime_inverse_link();

        // Canonical-Logit fast path: W = h'(η), so ∂³W/∂η³ = h''''(η)
        // taken from the dedicated 5-jet (no variance-jet machinery).
        // Mixture links advertise `link_function() == Logit` but are
        // non-canonical; route them through the general path below.
        let canonical_logit =
            matches!(
                reml_spec(&pirls_result.likelihood).response,
                ResponseFamily::Binomial
            ) && matches!(&inverse_link, InverseLink::Standard(StandardLink::Logit));

        if canonical_logit {
            // Canonical Logit fast path: per-row 5-jet evaluation, no
            // cross-row dependency. At large-scale n the 5-jet exp/log work
            // is the dominant cost.
            use rayon::prelude::*;
            let final_eta = &pirls_result.final_eta;
            let weights = &self.weights;
            let e_s = e_array.as_slice_mut().expect("e_array must be contiguous");
            e_s.par_iter_mut().enumerate().for_each(|(i, e_o)| {
                let jet = crate::mixture_link::logit_inverse_link_jet5(final_eta[i]);
                *e_o = weights[i] * jet.d4;
            });
            if let Some((i, &value)) = e_array.iter().enumerate().find(|(_, v)| !v.is_finite()) {
                return Err(EstimationError::PirlsRowGeometryUnrepresentable {
                    row: i,
                    quantity: "observed Hessian d3W/deta3",
                    eta: final_eta[i],
                    value,
                });
            }
            return Ok((c_array, d_array, e_array));
        }

        // General observed-information path for the non-canonical Bernoulli
        // links (Probit, CLogLog, SAS, BetaLogistic, Mixture), armed by the
        // Tierney-Kadane correction for Firth-penalized binomial fits
        // (`reml_jeffreys_supported_link`). The EDM formula is the family's own,
        // so it also serves the #784 mixed-axis term on every exact-curvature
        // family, Poisson-log included.
        let likelihood = &pirls_result.likelihood;
        let weight_family = pirls::weight_family_for_glm_likelihood(likelihood)?;
        let phi = reml_fixed_glm_dispersion(likelihood)?;
        let dmu_deta = &pirls_result.solve_dmu_deta;
        let d2mu_deta2 = &pirls_result.solve_d2mu_deta2;
        let d3mu_deta3 = &pirls_result.solve_d3mu_deta3;
        if dmu_deta.len() != n || d2mu_deta2.len() != n || d3mu_deta3.len() != n {
            crate::bail_invalid_estim!(
                "Tierney-Kadane e_obs requires populated solve_*mu_deta arrays (n={}, dmu={}, d2mu={}, d3mu={}); ensure PIRLS rehydration ran",
                n,
                dmu_deta.len(),
                d2mu_deta2.len(),
                d3mu_deta3.len(),
            );
        }
        let mu = &pirls_result.solvemu;
        if mu.len() != n {
            crate::bail_invalid_estim!(
                "Tierney-Kadane e_obs requires solvemu populated (n={}, len={})",
                n,
                mu.len(),
            );
        }
        // Noncanonical observed-information path: each row's
        // e_i depends only on (eta[i], mu[i], priorweights[i], y[i], dmu/d2/d3
        // jets at row i, and the inverse-link's higher-order pdf derivatives
        // evaluated at the exact eta). No carrier crosses rows. Compute into an
        // indexed certificate vector, then scan in row order for deterministic
        // failure selection before publishing the array.
        use rayon::prelude::*;
        let final_eta = &pirls_result.final_eta;
        let weights = &self.weights;
        let y_view = &self.y;
        let inverse_link_ref = &inverse_link;
        let certified: Vec<Result<f64, EstimationError>> = (0..n)
            .into_par_iter()
            .map(|i| -> Result<f64, EstimationError> {
                let eta_raw = final_eta[i];
                let e_i = if matches!(weight_family, pirls::WeightFamily::Binomial) {
                    // #3317 — a Bernoulli row's jet is linear in the two sides'
                    // log-probability jets, which never divide by μ(1−μ).
                    pirls::bernoulli_observed_information_jet(
                        inverse_link_ref,
                        eta_raw,
                        y_view[i],
                        phi,
                        weights[i],
                    )?[3]
                } else {
                    let h1 = dmu_deta[i];
                    let h2 = d2mu_deta2[i];
                    let h3 = d3mu_deta3[i];
                    let h4 = crate::mixture_link::inverse_link_pdfthird_derivative_for_inverse_link(
                        inverse_link_ref,
                        eta_raw,
                    )?;
                    let h5 = crate::mixture_link::inverse_link_pdffourth_derivative_for_inverse_link(
                        inverse_link_ref,
                        eta_raw,
                    )?;
                    if !h1.is_finite()
                        || !h2.is_finite()
                        || !h3.is_finite()
                        || !h4.is_finite()
                        || !h5.is_finite()
                    {
                        return Err(EstimationError::PirlsRowGeometryUnrepresentable {
                            row: i,
                            quantity: "observed Hessian inverse-link five-jet",
                            eta: eta_raw,
                            value: h5,
                        });
                    }
                    let mu_i = mu[i];
                    // #2273 — the complement comes from the LINK, not from `1.0 -
                    // mu`: a saturated cloglog/probit row has `mu == 1.0` exactly,
                    // and `V = mu*(1-mu)` would be a hard zero the whole
                    // observed-information jet then divides by.
                    let one_minus_mu = crate::mixture_link::inverse_link_complement_for_inverse_link(
                        inverse_link_ref,
                        eta_raw,
                        mu_i,
                    );
                    let vj = pirls::variance_jet_for_weight_family(weight_family, mu_i, one_minus_mu);
                    if !(vj.v.is_finite() && vj.v > 0.0) {
                        return Err(EstimationError::PirlsRowGeometryUnrepresentable {
                            row: i,
                            quantity: "observed Hessian variance",
                            eta: eta_raw,
                            value: vj.v,
                        });
                    }
                    let pw = weights[i];
                    let y_i = y_view[i];
                    let resid_i = pirls::bernoulli_pair_residual(weight_family, y_i, mu_i, one_minus_mu);
                    pirls::e_obs_from_jets(resid_i, h1, h2, h3, h4, h5, vj, phi, pw)
                };
                if e_i.is_finite() {
                    Ok(e_i)
                } else {
                    Err(EstimationError::PirlsRowGeometryUnrepresentable {
                        row: i,
                        quantity: "observed Hessian d3W/deta3",
                        eta: eta_raw,
                        value: e_i,
                    })
                }
            })
            .collect();
        e_array = Array1::from_vec(certified.into_iter().collect::<Result<_, _>>()?);

        Ok((c_array, d_array, e_array))
    }

    /// `fᵢ = ∂⁴W_obs/∂η⁴` per row, the carrier the analytic Tierney-Kadane
    /// outer ρ-Hessian adds to c/d/e. Canonical Logit reads it from the
    /// closed-form 5-jet (`W = h'(η)`, so `f = h⁽⁵⁾`). Every other Bernoulli
    /// link takes it from `pirls::bernoulli_observed_information_jet`, linear
    /// in the sixth η-derivatives of log μ and log(1−μ), so no division by
    /// V = μ(1−μ) occurs where μ' and 1−μ underflow together (#3317, #3203).
    pub(crate) fn hessian_f_array(
        &self,
        pirls_result: &PirlsResult,
    ) -> Result<Array1<f64>, EstimationError> {
        use rayon::prelude::*;
        if !matches!(
            reml_spec(&pirls_result.likelihood).response,
            ResponseFamily::Binomial
        ) {
            crate::bail_invalid_estim!(
                "d4W/deta4 is defined only for the Bernoulli Firth likelihood"
            );
        }
        let inverse_link = self.runtime_inverse_link();
        let final_eta = &pirls_result.final_eta;
        let weights = &self.weights;
        let n = final_eta.len();
        if matches!(&inverse_link, InverseLink::Standard(StandardLink::Logit)) {
            let mut f_array = Array1::<f64>::zeros(n);
            let f_s = f_array.as_slice_mut().expect("f_array must be contiguous");
            f_s.par_iter_mut().enumerate().for_each(|(i, f_o)| {
                let jet = crate::mixture_link::logit_inverse_link_jet5(final_eta[i]);
                *f_o = weights[i] * jet.d5;
            });
            if let Some((i, &value)) = f_array.iter().enumerate().find(|(_, v)| !v.is_finite()) {
                return Err(EstimationError::PirlsRowGeometryUnrepresentable {
                    row: i,
                    quantity: "observed Hessian d4W/deta4",
                    eta: final_eta[i],
                    value,
                });
            }
            return Ok(f_array);
        }
        let phi = reml_fixed_glm_dispersion(&pirls_result.likelihood)?;
        let y_view = &self.y;
        let inverse_link_ref = &inverse_link;
        // Per-row certificates, scanned in row order so the reported failing
        // row is deterministic.
        let certified: Vec<Result<f64, EstimationError>> = (0..n)
            .into_par_iter()
            .map(|i| -> Result<f64, EstimationError> {
                let eta_raw = final_eta[i];
                let f_i = pirls::bernoulli_observed_information_jet(
                    inverse_link_ref,
                    eta_raw,
                    y_view[i],
                    phi,
                    weights[i],
                )?[4];
                if f_i.is_finite() {
                    Ok(f_i)
                } else {
                    Err(EstimationError::PirlsRowGeometryUnrepresentable {
                        row: i,
                        quantity: "observed Hessian d4W/deta4",
                        eta: eta_raw,
                        value: f_i,
                    })
                }
            })
            .collect();
        Ok(Array1::from_vec(
            certified.into_iter().collect::<Result<_, _>>()?,
        ))
    }

    /// The directions of `rho` along which this criterion is EXACTLY constant
    /// by construction of its penalty map, at `rho` (#2676).
    ///
    /// Orthonormal columns, `k x d`, or `None` when the penalty map carries no
    /// redundancy — which is every ordinary model, and which leaves the outer
    /// certificate on its pre-#2676 path bit for bit.
    ///
    /// The invariance itself is a property of the `S_i` alone and is cached;
    /// only the lift `t = diag(lambda)^{-1} w` depends on where the optimizer
    /// currently is. See [`crate::penalty_invariance`] for why the certificate
    /// must not judge these directions.
    pub(crate) fn criterion_invariant_directions(
        &self,
        rho: &Array1<f64>,
    ) -> Option<ndarray::Array2<f64>> {
        let k = self.canonical_penalties.len();
        if k == 0 || rho.len() != k {
            // Loud enough to find, quiet enough to leave on: a silent decline
            // here looks exactly like "this penalty map has no redundancy", and
            // the two have opposite meanings for the certificate.
            if k > 0 {
                log::trace!(
                    "[#2676] invariance declined: the caller passed {} rho coordinate(s) for a \
                     penalty map of {k}",
                    rho.len(),
                );
            }
            return None;
        }
        // Deliberately NOT cached on the state. On a spatial route the penalty
        // map is rebuilt at every psi (`reset_surface`), and the invariance is a
        // property of the CURRENT `S_i`: the redundancy's coefficient
        // (`S_2 = c(psi) S_0`) moves with psi, so a once-per-fit cache would
        // deflate a direction the criterion is no longer flat along. The Gram is
        // `O(k^2 * block^2)` and this hook runs only at certification, a handful
        // of times per outer run.
        let invariance =
            match crate::penalty_invariance::PenaltyMapInvariance::from_canonical_penalties(
                self.canonical_penalties.as_slice(),
                self.p,
            ) {
                Ok(invariance) => invariance,
                Err(error) => {
                    // Not a refusal: an unformable Gram means the certificate
                    // simply has no invariance to excuse, which is exactly where
                    // it stood before this hook existed.
                    log::trace!("[#2676] penalty-map invariance unavailable: {error}");
                    return None;
                }
            };
        if invariance.dimension() == 0 {
            return None;
        }
        log::debug!(
            "[#2676] the penalty map carries an exact {}-dimensional invariance (k={k}, \
             resolution={:.3e}); the outer curvature certificate deflates it instead of judging \
             a chain-rule term against its own absolute value",
            invariance.dimension(),
            invariance.resolution(),
        );
        let lambdas = rho.mapv(f64::exp);
        invariance.theta_directions(&lambdas, k, 0)
    }

    // Gamma(a, b) precision hyperprior identity.
    //
    // For one penalty block, lambda = exp(rho) and
    // p(lambda) proportional to lambda^(a-1) exp(-b lambda). REML/LAML
    // smoothing-parameter optimization targets the mode in lambda, expressed
    // on the rho coordinate for numerical stability. Therefore no
    // change-of-variables Jacobian is added here; the hyperprior contributes
    //
    //     -log p(exp(rho)) = b exp(rho) - (a - 1) rho + constant.
    //
    // The likelihood/penalty part already contributes the usual
    // nu_p/2 log(lambda) - lambda (beta-mu_p)' S_p (beta-mu_p)/2
    // terms through the assembled
    // penalty coordinates. Adding the term below gives the conditional MAP
    // score
    //
    //     d/dlambda: (a - 1 + nu_p/2)/lambda
    //         - (b + (beta-mu_p)' S_p (beta-mu_p)/2) = 0,
    //
    // hence lambda* = (a - 1 + nu_p/2)
    //     / (b + (beta-mu_p)' S_p (beta-mu_p)/2), reducing to the existing
    // MacKay/Tipping fixed point when (a, b) = (1, 0).
    /// Evaluate the configured ρ prior through the shared
    /// [`rho_prior_eval`](crate::rho_prior_eval) engine under the REML/LAML
    /// invalid-prior policy
    /// ([`Saturate`](crate::rho_prior_eval::InvalidPriorPolicy::Saturate)): a
    /// malformed prior folds into the objective as `+inf` cost (and `NaN`
    /// gradient/Hessian) so the outer optimizer steps away from it. The math
    /// itself is shared with custom-family handling.
    pub(crate) fn evaluate_configured_rho_prior(
        &self,
        rho: &Array1<f64>,
    ) -> crate::rho_prior_eval::RhoPriorEval {
        // Evaluate the prior at the weight-anchored coordinate `ρ̃ = ρ − log g(w)`
        // (see [`rho_weight_anchor`](Self::rho_weight_anchor)) so the selected λ̂
        // is exactly invariant to a global weight rescale `w → c·w` (issue #877).
        // The anchor is a ρ-independent constant, so d/dρ̃ = d/dρ: the returned
        // gradient and Hessian are already correct w.r.t. ρ. For unweighted fits
        // the anchor is 0 and `rho_eff` aliases `rho` (byte-identical behaviour).
        let anchor = self.rho_weight_anchor();
        let rho_anchored = (anchor != 0.0).then(|| rho.mapv(|r| r - anchor));
        let rho_eff: &Array1<f64> = rho_anchored.as_ref().unwrap_or(rho);
        crate::rho_prior_eval::evaluate(
            &self.rho_prior,
            rho_eff,
            crate::rho_prior_eval::InvalidPriorPolicy::Saturate,
        )
        .expect("Saturate policy never errors")
    }

    /// The amount by which a consumer needing a ρ *distribution* must correct
    /// the criterion's ρ-prior contribution (#2450).
    ///
    /// [`evaluate_configured_rho_prior`](Self::evaluate_configured_rho_prior)
    /// evaluates an unset coordinate as exactly flat. That is right for the
    /// deterministic REML/LAML criterion and wrong for anything that has to be
    /// a density: a flat ρ posterior is improper on a finite λ=∞ face.
    ///
    /// `RHO_DISTRIBUTION_PC_UPPER` and `RHO_DISTRIBUTION_PC_TAIL_PROB` calibrate
    /// the weak PC default for exactly this purpose. Explicit Gamma precision
    /// priors also need the log-precision Jacobian. Every distribution consumer
    /// adds the same correction to the fitting criterion.
    ///
    /// The samplers consume the cost and gradient; the curvature (diagonal,
    /// since every term is per-coordinate) is what places them on the sampled
    /// density's own Laplace geometry (#3293).
    pub(crate) fn rho_prior_distribution_correction(
        &self,
        rho: &Array1<f64>,
    ) -> Result<crate::rho_prior_eval::DistributionCorrection, EstimationError> {
        // The SAME weight anchoring the criterion's own prior evaluation uses
        // (#877), so the correction is taken at the coordinate the terms it
        // corrects were evaluated at.
        let anchor = self.rho_weight_anchor();
        let theta = crate::rho_prior_eval::pc_prior_rate(
            RHO_DISTRIBUTION_PC_UPPER,
            RHO_DISTRIBUTION_PC_TAIL_PROB,
        );
        let anchored = rho.mapv(|r| r - anchor);
        crate::rho_prior_eval::distribution_correction(&self.rho_prior, &anchored, theta)
            .map_err(|error| EstimationError::TrialPointRefused {
                reason: format!("invalid smoothing posterior prior: {error:?}"),
            })
    }

    /// ½·Σᵢ log(wᵢ) over the positive-weight rows — the per-observation
    /// Gaussian normalization constant that the log-likelihood drops.
    ///
    /// `Var(yᵢ) = φ/wᵢ` under inverse-variance prior weights, so the full
    /// weighted-Gaussian normalization is `½ Σ log(2π φ/wᵢ) =
    /// (n/2) log(2πφ) − ½ Σ log wᵢ`; the `calculate_loglikelihood_omitting_constants_from_eta`
    /// helper omits the `−½ Σ log wᵢ` piece. The `ProfiledGaussian` REML cost
    /// adds it back (`InnerSolution::gaussian_weight_log_sum_half`) so the
    /// objective VALUE is exactly invariant to a global prior-weight rescale
    /// `w → c·w`: the invariance-preserving `λ → c·λ` otherwise inflates the cost
    /// value by `(n/2) log c`. This term only restores the *value*; it is a
    /// ρ-independent constant and so cannot move the argmin. The *argmin*
    /// invariance of the selected λ̂ — the substance of issue #877 — is restored
    /// separately by [`rho_weight_anchor`](Self::rho_weight_anchor), which
    /// evaluates the configured ρ-prior at the weight-anchored coordinate.
    /// With all weights 1 this is exactly 0. Summed over the SAME positive-weight rows
    /// counted in `n_observations` (zero-weight rows are dropped; `log(0)` is
    /// undefined).
    pub(crate) fn gaussian_weight_log_sum_half(&self) -> f64 {
        // #1033: `½·Σ log wᵢ` is a pure function of the fit-invariant `weights`
        // view (never reassigned by `reset_surface`), so memoize the O(n)
        // reduction once per fit. Every subsequent in-window κ-trial eval reads
        // the cached scalar instead of re-scanning n rows — the per-trial eval
        // then touches only k-dim objects.
        *self
            .gaussian_weight_log_sum_half_cache
            .get_or_init(|| self.gaussian_weight_log_sum_half_uncached())
    }

    fn gaussian_weight_log_sum_half_uncached(&self) -> f64 {
        0.5 * self
            .weights
            .iter()
            .filter(|&&wi| wi > 0.0)
            .map(|&wi| wi.ln())
            .sum::<f64>()
    }

    /// Number of observations that participate in the likelihood after
    /// zero-weight rows are dropped.
    ///
    /// This is a fit-invariant sufficient statistic of `weights`. Carry it
    /// across outer evaluations instead of re-deriving it from all rows while
    /// assembling every trial objective.
    pub(crate) fn positive_weight_observation_count(&self) -> usize {
        *self
            .positive_weight_observation_count_cache
            .get_or_init(|| self.weights.iter().filter(|&&weight| weight > 0.0).count())
    }

    /// The magnitude the profiled Gaussian deviance is accumulated from
    /// ([`crate::estimate::smooth_floor_dp`]): `Σ wᵢ(zᵢ − z̄_w)²` with `z = y − offset`.
    ///
    /// It carries no factor for the number of rows. One unit roundoff of it keeps `log D_p` finite;
    /// more would flatten a residual that both ways of forming `D_p` still resolve.
    ///
    /// It reads `z` because the variation an offset explains is not in the deviance. It is fixed
    /// by the data, so one pass serves the whole fit (#1033). A constant `z` has no magnitude of
    /// its own and takes 1.
    pub(crate) fn gaussian_dp_floor_scale(&self) -> f64 {
        *self.gaussian_dp_floor_scale_cache.get_or_init(|| {
            let rows = || {
                self.y
                    .iter()
                    .zip(self.offset.iter())
                    .zip(self.weights.iter())
                    .map(|((&y, &offset), &weight)| (weight, y - offset))
                    .filter(|&(weight, z)| weight > 0.0 && z.is_finite())
            };
            let (weight, total) = rows().fold((0.0, 0.0), |(weight, total), (w, z)| {
                (weight + w, total + w * z)
            });
            let center: f64 = total / weight;
            let scale: f64 = rows().map(|(w, z)| w * (z - center) * (z - center)).sum();
            if scale.is_finite() && scale > 0.0 { scale } else { 1.0 }
        })
    }

    /// Geometric-mean log-weight anchor `log g(w) = (1/n₊)·Σ log wᵢ` over the
    /// positive-weight rows — **but only for a profiled-dispersion family**
    /// (Gaussian-identity). Fixed-dispersion families return exactly `0`.
    ///
    /// The configured outer ρ-prior is evaluated at the weight-anchored
    /// coordinate `ρ̃ = ρ − log g(w)` so that the selected λ̂ is *exactly*
    /// invariant to a global prior-weight rescale `w → c·w` (issue #877). Under
    /// inverse-variance weights the penalized Hessian is `XᵀWX + λS`, so the
    /// pure-REML optimum drifts by `ρ̂ → ρ̂ + log c` while the fit (β̂, EDF,
    /// predictions) is unchanged. A prior on *raw* ρ (e.g. the default
    /// `Normal{0, sd}`) would then pull the optimum back by `log(c)/sd²`,
    /// breaking the invariance — the exact defect #877 reports (λ̂ ratio 810×
    /// not 1000×). Anchoring removes it: `log g(c·w) = log c + log g(w)` drifts
    /// identically to ρ̂, so the prior's view `ρ̃` — hence its cost, gradient and
    /// curvature — is identical at the rescaled optimum. The
    /// [`gaussian_weight_log_sum_half`](Self::gaussian_weight_log_sum_half) cost
    /// term keeps the objective *value* invariant; this keeps its *argmin*
    /// invariant. With all weights 1 the anchor is exactly 0, so unweighted fits
    /// (the overwhelming majority) stay byte-identical.
    ///
    /// # Why this is gated on profiled dispersion (issue #893)
    ///
    /// The drift `ρ̂ → ρ̂ + log c` and the fit-invariance it compensates are a
    /// *profiled*-dispersion phenomenon: only when the scale φ̂ absorbs the
    /// weight magnitude (`Var = φ/w`, φ profiled) does a global rescale leave
    /// β̂/EDF fixed, so that the only correct response is to slide λ̂ — and the
    /// prior must slide with it. For a **fixed-dispersion** family (φ ≡ 1:
    /// Poisson, binomial, …) the weight has a *different* meaning entirely: a
    /// uniform prior weight `w = c` is exact `c`-fold row replication, and
    /// genuinely more data. Two encodings of the same data — one row with
    /// weight `c` vs `c` literal copies — share an identical penalized deviance
    /// `D_p` and identical `XᵀWX`, hence an identical fixed-dispersion LAML
    /// objective `V(ρ)` and an identical pure-LAML optimum `ρ̂₀` (there is no
    /// `log c` drift; the data and Occam terms are weighted differently, but
    /// *identically* between the two encodings). They differ only in their
    /// per-row log-weight mean — `log c` for the weighted row, `0` for the
    /// replicated copies. Applying the geometric-mean anchor would therefore
    /// evaluate the regularizing prior at *different* `ρ̃` for the two encodings
    /// (`ρ − log c` vs `ρ`), pulling λ̂ apart and making the weighted encoding
    /// systematically over-smooth (issue #893). The encoding-invariant choice
    /// is anchor `0`: the prior then acts identically on both encodings (it does
    /// not need to track the optimum — being O(1) against the O(Σwᵢ) data
    /// curvature, it is negligible either way; what matters is that it is the
    /// *same* for the two encodings). Concretely the only weight summary that is
    /// invariant under `w=c ↔ c-fold replication` is the total weight `Σwᵢ`, not
    /// the per-row geometric mean `log g(w)` or the row count `n₊`.
    pub(crate) fn rho_weight_anchor(&self) -> f64 {
        // Fixed-dispersion families: no profiled scale to absorb the weight
        // magnitude, so there is no `log c` optimum drift to compensate and a
        // nonzero anchor would break the `w=c ⇔ c-fold replication` equivalence
        // in λ-selection (issue #893). Only Gaussian-identity is profiled here
        // (see the `ProfiledGaussian` vs `Fixed` split in `build_*_context`).
        if !reml_is_gaussian_identity(&self.config.likelihood) {
            return 0.0;
        }
        // The anchor is a sufficient statistic of immutable prior weights, not
        // a property of rho. Carry it across outer evaluations instead of
        // re-scanning every observation each time the rho prior is evaluated.
        *self.rho_weight_anchor_cache.get_or_init(|| {
            let mut sum = 0.0;
            let mut count = 0usize;
            for &wi in self.weights.iter() {
                if wi > 0.0 {
                    sum += wi.ln();
                    count += 1;
                }
            }
            if count == 0 { 0.0 } else { sum / count as f64 }
        })
    }

    /// Pin every λ-search-frozen likelihood nuisance (NB θ, Tweedie φ, Gamma
    /// shape, Beta precision, GLM dispersion) that the outer loop has already
    /// captured into `likelihood`, so each inner solve of the λ search, and
    /// every quantity read off the search's likelihood, sees the same
    /// stationary criterion `F(ρ) = REML(ρ, ψ_frozen)`.
    pub(crate) fn apply_lambda_search_freezes(
        &self,
        likelihood: &mut GlmLikelihoodSpec,
    ) -> Result<(), EstimationError> {
        let resolved_likelihood_scale = likelihood
            .resolved_scale()
            .map_err(|error| EstimationError::InvalidInput(error.to_string()))?;
        // Negative-Binomial λ-search θ freeze (#1082). With θ estimated,
        // the inner solver re-derives θ from each outer iterate's warm-start
        // η, so the NB working response / deviance / penalty-logdet — and
        // thus the REML criterion — drift every outer evaluation, defeating
        // the projected-gradient convergence test and grinding the loop to
        // max_iter. Once the first non-screening solve has fixed a
        // data-driven θ (captured into `frozen_negbin_theta` by
        // `execute_pirls_if_needed`), pin every subsequent λ-search inner
        // solve to that value so
        // `F(ρ) = REML(ρ, θ_frozen)` is a stationary function of ρ. θ is
        // still ML-refreshed at the single final reported fit (the
        // `refine_dispersion_at_converged_eta = true` accept-fit in
        // `optimizer.rs`), exactly as the dispersion-at-converged-η contract
        // requires. No effect on non-NB or user-fixed-θ specs.
        apply_frozen_search_scale(
            likelihood,
            matches!(
                resolved_likelihood_scale,
                gam_problem::ResolvedLikelihoodScale::NegativeBinomial {
                    estimated: true,
                    ..
                }
            ),
            self.frozen_negbin_theta.load(Ordering::Relaxed),
            "frozen negative-binomial theta",
            |likelihood, value| likelihood.with_negbin_theta_frozen_for_search(value),
        )?;
        // Tweedie λ-search φ freeze (#1477). The same drift mechanism as the
        // NB θ freeze above, with a sharper failure mode: the Tweedie LAML
        // `−ℓ(β̂)` omits the φ-dependent saddlepoint normalizer, so a φ
        // re-estimated from each outer iterate's warm-start η does not merely
        // make `F(ρ)` drift — it makes the criterion REWARD dispersion
        // inflation, railing a double-penalty null-space `λ` to the box bound
        // and shipping a boundary blow-up (#1477). Pin every λ-search inner
        // solve to the first converged solve's Pearson φ so
        // `F(ρ) = REML(ρ, φ_frozen)` is stationary in ρ; φ is still refreshed
        // at the single final reported fit. No effect on non-Tweedie or
        // user-fixed-φ specs.
        apply_frozen_search_scale(
            likelihood,
            matches!(
                resolved_likelihood_scale,
                gam_problem::ResolvedLikelihoodScale::Tweedie {
                    estimated: true,
                    ..
                }
            ),
            self.frozen_tweedie_phi.load(Ordering::Relaxed),
            "frozen Tweedie dispersion",
            |likelihood, value| likelihood.with_tweedie_phi_frozen_for_search(value),
        )?;
        // Gamma λ-search shape freeze (#1074). Same drift mechanism as the NB
        // θ and Tweedie φ freezes above: with the shape `k` estimated, the
        // inner solver re-derives it from each outer iterate's warm-start η,
        // so `k` — and through it BOTH the Gamma curvature `H = k·XᵀX + λS`
        // and the data-fit `−ℓ = k·½D` (the `k`-saturated normalizer is
        // dropped, #359) — jumps with ρ. The realized REML cost then develops
        // deterministic spikes (a flat warm-start η at a just-rejected
        // over-smoothed trial gives a small `k`, the fitted-surface η at the
        // neighbor a ~2× larger one), the analytic outer gradient (which
        // holds `k` fixed) can never match the cost's `k(ρ)` motion, the
        // projected gradient floors well above tolerance, and the ARC descent
        // stalls and rails λ to the over-smoothed corner (the #1074 te/Gamma
        // tensor under-recovery). Pin every λ-search inner solve to the first
        // converged solve's MLE `k` so `F(ρ) = REML(ρ, k_frozen)` is
        // stationary in ρ; `k` is still refreshed at the single final
        // reported fit. No effect on non-Gamma or user-fixed-shape specs.
        apply_frozen_search_scale(
            likelihood,
            matches!(
                resolved_likelihood_scale,
                gam_problem::ResolvedLikelihoodScale::Gamma {
                    estimated: true,
                    ..
                }
            ),
            self.frozen_gamma_shape.load(Ordering::Relaxed),
            "frozen Gamma shape",
            |likelihood, value| likelihood.with_gamma_shape_frozen_for_search(value),
        )?;
        // Beta λ-search precision freeze (#2369). Same drift mechanism as the
        // NB θ / Tweedie φ / Gamma shape freezes above, and the same
        // stalled-outer symptom: with φ estimated, the inner solver
        // re-derives it by the Pearson moment estimator from each outer
        // iterate's warm-start η. The Beta precision does not factor out of
        // the digamma mean score (`∂ℓ/∂β = φ·Σ xᵢ(y*ᵢ − μ*ᵢ)`), so a φ that
        // swings with η moves BOTH the mean fit β̂(ρ) and the REML data-fit /
        // log-det terms with ρ; the analytic outer gradient holds φ fixed and
        // can never match that motion, the projected gradient floors above
        // tolerance, and the optimizer refuses ("NOT STATIONARY") for EVERY
        // fit — the family-unusable #2369 signature. Pin every λ-search inner
        // solve to the first converged solve's Pearson φ so
        // `F(ρ) = REML(ρ, φ_frozen)` is stationary in ρ; φ is still refreshed
        // at the single final reported fit. No effect on non-Beta or
        // user-fixed-φ specs.
        apply_frozen_search_scale(
            likelihood,
            matches!(
                resolved_likelihood_scale,
                gam_problem::ResolvedLikelihoodScale::BetaPrecision {
                    estimated: true,
                    ..
                }
            ),
            self.frozen_beta_phi.load(Ordering::Relaxed),
            "frozen Beta precision",
            |likelihood, value| likelihood.with_beta_phi_frozen_for_search(value),
        )?;
        // Gaussian (non-identity link) / inverse Gaussian dispersion φ: the
        // same λ-search freeze as the Tweedie φ.
        apply_frozen_search_scale(
            likelihood,
            matches!(
                resolved_likelihood_scale,
                gam_problem::ResolvedLikelihoodScale::Dispersion {
                    estimated: true,
                    ..
                }
            ),
            self.frozen_dispersion_phi.load(Ordering::Relaxed),
            "frozen dispersion",
            |likelihood, value| likelihood.with_dispersion_phi_frozen_for_search(value),
        )?;
        Ok(())
    }

    /// The row weights `W` of the data curvature `XᵀWX` that the λ search's
    /// penalized Hessian `XᵀWX + S_λ` starts from: the Fisher working weight
    /// `w·(dμ/dη)²/V(μ)` at the cold P-IRLS start, under the search's likelihood
    /// with every captured λ-search nuisance pinned
    /// ([`pirls::start_working_weights`]). No inner solve runs, so the weights
    /// exist at every ρ, including where the solve refuses; they refuse only when
    /// the start itself is outside the family's domain (a non-positive mean
    /// under a reciprocal link), where no fit exists either.
    pub(crate) fn start_curvature_weights(&self) -> Result<Array1<f64>, EstimationError> {
        let mut pirls_config = self.config.as_pirls_config();
        pirls_config.link_kind = self.runtime_inverse_link();
        self.apply_lambda_search_freezes(&mut pirls_config.likelihood)?;
        pirls::start_working_weights(
            self.x(),
            self.y,
            self.weights,
            self.offset.view(),
            &pirls_config,
        )
    }

    /// mgcv-style analytic initial smoothing-parameter seed (`initial.sp`).
    ///
    /// For each penalty block `j` this sets
    /// `ρ_j = ln( tr(XᵀWX over block j's columns) / tr(S_j) )` — the
    /// *commensurate-curvature* start that balances the Fisher-information block
    /// against the penalty block, so `λ_j S_j` and the data curvature enter the
    /// penalized Hessian `XᵀWX + λ_j S_j` at the same scale. Because `tr(XᵀWX)`
    /// carries the working-weight magnitude, `exp(ρ_j)` is already the correctly
    /// scaled `λ_j` (no separate weight anchoring needed).
    ///
    /// `W` is the Fisher working weight `w·(dμ/dη)²/V(μ)` at the cold P-IRLS
    /// start ([`Self::start_curvature_weights`]), not the prior weight: only a
    /// working weight makes the seed equivariant under a change of units of
    /// `y`. Rescaling `y → c·y` scales the working weight of a non-log link by a
    /// power of `c` (`μ³/4` for the inverse-Gaussian `1/μ²` link, `μ²` for the
    /// Gamma inverse link) and the optimal `λ` with it; a prior-weight seed
    /// stays put, so in small units it sits on the over-smoothing plateau
    /// `λ → ∞`, where the REML gradient vanishes and the outer solve certifies
    /// the intercept-only fit. The start weight needs no pilot solve, so the
    /// seed exists even where the inner solve at `base` refuses, which is where
    /// a second start matters most.
    ///
    /// This replaces the banned log-λ **grid** prepass (#2069 / #1575): a single
    /// data-derived estimate, no lattice search. A smooth whose penalized
    /// subspace carries little data support has a small `tr(XᵀWX)` there and so
    /// receives a *large* `λ_j` by construction — landing the high-λ
    /// (over-smoothing) basin of a double-penalty null-space smooth (#1266) or a
    /// collapsing-kernel spatial smooth (#1464) analytically, which is exactly
    /// what the grid was bolted on to reach.
    ///
    /// `ρ[j] ↔ canonical_penalties[j]` for the leading smoothing coordinates (the
    /// same 1:1 layout the λ-assembly uses); any trailing ext/ψ coordinates in
    /// `base` are not smoothing parameters and are passed through unchanged.
    /// Returns `Ok(None)` only when there is no smoothing coordinate to seed.
    /// Every failure is an `Err` with its own type: a start outside the
    /// family's domain (no inner solve could start from that data either), the
    /// design Gram diagonal, and a Gram whose length disagrees with the
    /// problem's.
    pub(crate) fn analytic_initial_sp_rho(
        &self,
        base: &Array1<f64>,
        bounds: OrderedRhoBounds,
    ) -> Result<Option<Array1<f64>>, EstimationError> {
        let n_pen = self.canonical_penalties.len();
        let n_rho = base.len().min(n_pen);
        if n_rho == 0 {
            return Ok(None);
        }
        let weights = self.start_curvature_weights()?;
        let gram_diag = self.x.diag_gram(&weights).map_err(|reason| {
            EstimationError::RemlOptimizationFailed(format!(
                "analytic initial-sp seed: design Gram diagonal unavailable: {reason}"
            ))
        })?;
        if gram_diag.len() != self.p {
            return Err(EstimationError::LayoutError(format!(
                "analytic initial-sp seed: design Gram diagonal has {} entries, expected {}",
                gram_diag.len(),
                self.p
            )));
        }
        // `bounds` is ordered by construction (`OrderedRhoBounds`); no defensive
        // swap — an inverted box was refused where the start bounds are built (#2379).
        let mut rho = base.clone();
        for j in 0..n_rho {
            let pen = &self.canonical_penalties[j];
            // tr(S_j): the penalty is PSD, so its trace is the sum of its
            // positive eigenvalues (cached at construction).
            let tr_s: f64 = pen.positive_eigenvalues.iter().sum();
            if let Some(rho_j) = crate::seeding::commensurate_curvature_rho(
                gram_diag.view(),
                pen.col_range.clone(),
                tr_s,
            ) {
                rho[j] = bounds.clamp(rho_j);
            }
        }
        Ok(Some(rho))
    }

    /// Returns the effective Hessian and the ridge value used (if any).
    /// Uses the same Hessian matrix in both cost and gradient calculations.
    ///
    /// PIRLS folds any stabilization ridge directly into the penalized objective:
    ///   l_p(beta; rho) = l(beta) - 0.5 * beta^T (S_lambda + ridge I) beta.
    /// Therefore the curvature used in LAML is
    ///   H_eff = X' W_H X + S_lambda + ridge I,
    /// and adding another ridge here places the Laplace expansion on a different surface.
    ///
    /// IMPORTANT: W_H here is the **final observed-information** weight for
    /// non-canonical links (or Fisher weight for canonical links, where the two
    /// coincide). PIRLS may rehydrate final Laplace curvature arrays after compacting
    /// the accepted state; reusing `stabilizedhessian_transformed` would then evaluate
    /// log|H_eff| on the accepted-step weights while the hyper-gradient differentiates
    /// the final curvature arrays. Rebuilding from `finalweights` keeps the REML value
    /// and hyper-derivative on the same Hessian surface.
    ///
    pub(super) fn effectivehessian(
        &self,
        pr: &PirlsResult,
    ) -> Result<Array2<f64>, EstimationError> {
        // Use the same H = X' W X + S that PIRLS built. W is the exact signed
        // statistical curvature, and no stabilization ridge is added
        // (#2901 V22).
        //
        // No factorization gates it here. H at a converged mode may be singular
        // along directions neither the design nor the penalty identifies (an
        // intercept beside unconstrained B-spline blocks, #1575), and the
        // criterion is built for that: its operator factors H by Cholesky and
        // otherwise scores it on its identified subspace (#2901 V22), refusing
        // there what it cannot score. A strict SPD factor here, whose factor was
        // thrown away, refused exactly those fits before the criterion could
        // decide (#3696 made it strict; it had been a vacuous LBLᵀ).
        let h = pr.stabilizedhessian_transformed.to_dense();
        if h.iter().any(|value| !value.is_finite()) {
            return Err(EstimationError::InnerSolveUnresolvedAtRho {
                context: "penalized Hessian has non-finite entries",
            });
        }
        Ok(h)
    }

    pub(crate) fn newwith_offset<X>(
        y: ArrayView1<'a, f64>,
        x: X,
        weights: ArrayView1<'a, f64>,
        offset: ArrayView1<'_, f64>,
        canonical_penalties: Vec<gam_terms::construction::CanonicalPenalty>,
        p: usize,
        config: &'a RemlConfig,
        nullspace_dims: Option<Vec<usize>>,
        coefficient_lower_bounds: Option<Array1<f64>>,
        linear_constraints: Option<crate::pirls::LinearInequalityConstraints>,
    ) -> Result<Self, EstimationError>
    where
        X: Into<DesignMatrix>,
    {
        Self::newwith_offset_shared(
            y,
            x,
            weights,
            offset,
            Arc::new(canonical_penalties),
            p,
            Arc::new(config.clone()),
            nullspace_dims,
            coefficient_lower_bounds,
            linear_constraints,
        )
    }

    pub(crate) fn newwith_offset_shared<X>(
        y: ArrayView1<'a, f64>,
        x: X,
        weights: ArrayView1<'a, f64>,
        offset: ArrayView1<'_, f64>,
        canonical_penalties: Arc<Vec<gam_terms::construction::CanonicalPenalty>>,
        p: usize,
        config: Arc<RemlConfig>,
        nullspace_dims: Option<Vec<usize>>,
        coefficient_lower_bounds: Option<Array1<f64>>,
        linear_constraints: Option<crate::pirls::LinearInequalityConstraints>,
    ) -> Result<Self, EstimationError>
    where
        X: Into<DesignMatrix>,
    {
        let x = x.into();

        // Single-shot structural redundancy diagnostic. Fires exactly once
        // per RemlState construction — see
        // `gam_terms::construction::report_penalty_pair_redundancy` for the
        // logging policy. O(k² · block_dim²); negligible at fit-prep.
        gam_terms::construction::report_penalty_pair_redundancy(canonical_penalties.as_ref());

        let expected_len = canonical_penalties.len();
        let nullspace_dims = match nullspace_dims {
            Some(dims) => {
                if dims.len() != expected_len {
                    crate::bail_invalid_estim!(
                        "nullspace_dims length {} does not match penalties {}",
                        dims.len(),
                        expected_len
                    );
                }
                dims
            }
            None => vec![0; expected_len],
        };

        let reparam_invariant =
            precompute_reparam_invariant_from_canonical(&canonical_penalties, p)?;

        let sparse_penalty_block_count =
            sparse_penalty_block_count_from_canonical(canonical_penalties.as_ref(), p)?;

        let runtime_mixture_link_state = config.link_kind.mixture_state().cloned();
        let runtime_sas_link_state = config.link_kind.sas_state().copied();
        let pirls_cache_budget = pirls_cache_byte_budget(&x);

        Ok(Self {
            y,
            x,
            weights,
            offset: offset.to_owned(),
            canonical_penalties,
            reparam_invariant,
            sparse_penalty_block_count,
            p,
            config,
            runtime_mixture_link_state,
            runtime_sas_link_state,
            nullspace_dims,
            coefficient_lower_bounds,
            linear_constraints,
            rho_prior: RhoPrior::Flat,
            cache_manager: EvalCacheManager::new(pirls_cache_budget),
            arena: RemlArena::new(),
            warm_start_beta: RwLock::new(None),
            warm_start_rho: RwLock::new(None),
            block_correction_admission: AtomicUsize::new(0),
            block_correction_value_band: std::sync::Mutex::new(None),
            block_correction_decision: std::sync::Mutex::new(
                BlockCorrectionDecision::AtFirstEngagedEvaluation,
            ),
            block_correction_axis_orders: std::sync::Mutex::new(None),
            warm_start_enabled: AtomicBool::new(true),
            last_inner_iters: Arc::new(AtomicUsize::new(0)),
            last_inner_converged: Arc::new(AtomicBool::new(false)),
            last_pirls_lm_lambda: Arc::new(AtomicU64::new(0)),
            frozen_negbin_theta: Arc::new(AtomicU64::new(0)),
            frozen_tweedie_phi: Arc::new(AtomicU64::new(0)),
            frozen_gamma_shape: Arc::new(AtomicU64::new(0)),
            frozen_beta_phi: Arc::new(AtomicU64::new(0)),
            frozen_dispersion_phi: Arc::new(AtomicU64::new(0)),
            gaussian_fixed_cache: RwLock::new(None),
            gaussian_cost_only_frozen_rows: RwLock::new(None),
            gaussian_psi_gram_deriv: RwLock::new(None),
            glm_psi_gram_deriv: RwLock::new(None),
            glm_first_step_gram: RwLock::new(None),
            flat_glm_first_step_gram: RwLock::new(None),
            persistent_warm_start_key: RwLock::new(None),
            persistent_latent_values_fingerprint: None,
            persistent_latent_values_cache: RwLock::new(PersistentLatentValuesCache::default()),
            analytic_penalty_registry_fingerprint: 0,
            persistent_warm_start_loaded: AtomicBool::new(false),
            persistent_warm_start_store_suppression: AtomicUsize::new(0),
            persistent_warm_start_store: std::sync::OnceLock::new(),
            gaussian_weight_log_sum_half_cache: std::sync::OnceLock::new(),
            gaussian_dp_floor_scale_cache: std::sync::OnceLock::new(),
            positive_weight_observation_count_cache: std::sync::OnceLock::new(),
            rho_weight_anchor_cache: std::sync::OnceLock::new(),
            data_root_cache: Default::default(),
            penalty_unit_spectra: RwLock::new(None),
        })
    }

    /// The λ-free spectra of `canonical_penalties`, built on first use and
    /// shared by every evaluation of that list.
    ///
    /// The spectra hold the list they were built from, so a list installed
    /// later by [`Self::reset_surface`] or
    /// [`Self::refresh_canonical_penalty_surface`] is a different allocation
    /// and gets fresh spectra here; stale ones can never be read against it.
    pub(crate) fn penalty_unit_spectra(&self) -> Arc<super::penalty_logdet::PenaltyUnitSpectra> {
        if let Some(spectra) = self
            .penalty_unit_spectra
            .read()
            .expect("penalty spectra lock poisoned")
            .as_ref()
            .filter(|spectra| spectra.serves(&self.canonical_penalties))
        {
            return Arc::clone(spectra);
        }
        let mut slot = self
            .penalty_unit_spectra
            .write()
            .expect("penalty spectra lock poisoned");
        match slot.as_ref() {
            Some(spectra) if spectra.serves(&self.canonical_penalties) => Arc::clone(spectra),
            _ => {
                let spectra = Arc::new(super::penalty_logdet::PenaltyUnitSpectra::new(Arc::clone(
                    &self.canonical_penalties,
                )));
                *slot = Some(Arc::clone(&spectra));
                spectra
            }
        }
    }

    pub(in crate::estimate) fn reset_surface<X>(
        &mut self,
        x: X,
        canonical_penalties: Arc<Vec<gam_terms::construction::CanonicalPenalty>>,
        p: usize,
        nullspace_dims: Vec<usize>,
        coefficient_lower_bounds: Option<Array1<f64>>,
        linear_constraints: Option<crate::pirls::LinearInequalityConstraints>,
    ) -> Result<(), EstimationError>
    where
        X: Into<DesignMatrix>,
    {
        let expected_len = canonical_penalties.len();
        if nullspace_dims.len() != expected_len {
            crate::bail_invalid_estim!(
                "nullspace_dims length {} does not match penalties {}",
                nullspace_dims.len(),
                expected_len
            );
        }

        let reparam_invariant =
            precompute_reparam_invariant_from_canonical(&canonical_penalties, p)?;
        let sparse_penalty_block_count =
            sparse_penalty_block_count_from_canonical(canonical_penalties.as_ref(), p)?;

        self.x = x.into();
        self.canonical_penalties = canonical_penalties;
        self.reparam_invariant = reparam_invariant;
        self.sparse_penalty_block_count = sparse_penalty_block_count;
        self.p = p;
        self.nullspace_dims = nullspace_dims;
        self.coefficient_lower_bounds = coefficient_lower_bounds;
        self.linear_constraints = linear_constraints;
        // The Gaussian-fixed cache is keyed to (X, y, w, offset); replacing the
        // design invalidates it. The new surface will repopulate it on demand.
        *self
            .gaussian_fixed_cache
            .write()
            .expect("Gaussian fixed-design cache lock poisoned") = None;
        // The conditioned-frame ψ-gram derivative is keyed to the same design;
        // a new design invalidates it. The installing trial repopulates it.
        *self
            .gaussian_psi_gram_deriv
            .write()
            .expect("Gaussian psi-Gram derivative cache lock poisoned") = None;
        // The GLM frozen-W conditioned-frame ψ-gram derivative is keyed to the
        // same design + ψ; a new design invalidates it. The installing trial
        // repopulates it.
        *self
            .glm_psi_gram_deriv
            .write()
            .expect("GLM psi-Gram derivative cache lock poisoned") = None;
        // The frozen-W GLM first-step Gram is keyed to the same design + ψ; a
        // new design invalidates it. The installing trial repopulates it.
        *self
            .glm_first_step_gram
            .write()
            .expect("GLM first-step Gram cache lock poisoned") = None;
        // The flat-warm-start GLM first-step Gram is keyed to the previous
        // surface's design and warm β; a surface reset invalidates both.
        *self
            .flat_glm_first_step_gram
            .write()
            .expect("flat-GLM first-step Gram cache lock poisoned") = None;
        // The root-scale operator's data root is keyed to the same design.
        self.data_root_cache.clear();
        *self
            .persistent_warm_start_key
            .write()
            .expect("persistent warm-start key lock poisoned") = None;
        self.persistent_warm_start_loaded
            .store(false, Ordering::Relaxed);
        self.persistent_warm_start_store_suppression
            .store(0, Ordering::Relaxed);
        self.cache_manager.clear_eval_and_factor_caches();
        self.cache_manager
            .pirls_cache
            .write()
            .expect("PIRLS result cache lock poisoned")
            .clear();
        // The new surface has a different design / penalty system /
        // working-weight curvature, so every warm-start signal calibrated
        // to the previous surface is now stale. Wipe in lockstep — see
        // the helpers' doc-comments for the per-slot staleness arguments.
        self.clear_warm_start_mode();
        self.clear_warm_start_adaptive_signals();
        // The frozen nuisances (NB θ #1082, Tweedie φ #1477, Gamma shape #1074,
        // Beta φ #2369) survive the reset. Each defines the criterion for the
        // whole search, design-moving coordinates included, and the joint
        // evaluator anchors it once on its construction surface
        // (`ExternalJointHyperEvaluator::anchor_fit_nuisance`). Re-freezing on
        // every new surface made `V(ρ, ψ)` read `ν(ψ)` while the analytic
        // ψ-gradient holds `ν` fixed, the #1074 `k(ρ)` defect one coordinate
        // over. On #2817's gamma-log `matern(x, z)` fit the ρ = 0 anchor
        // alternated between shapes 4.4642 and 4.2889 on adjacent κ trials at
        // ψ ≈ −0.5953, and the κ search spent 1133 evaluations with 23 failed
        // line searches.
        Ok(())
    }

    /// #1033: refresh ONLY the canonical-penalty surface in k-space, keeping the
    /// realized n×k design `self.x` (and the externally-installed Gaussian Gram
    /// cache) untouched.
    ///
    /// On the certified κ-loop fast path the design coordinate ψ does NOT move
    /// the rows we re-stream — the n-free `PsiGramTensor` serves `XᵀWX(ψ)/XᵀWz(ψ)`
    /// — but for a spatial smooth ψ ALSO moves the penalty matrix `S(ψ)` (the
    /// Duchon/Matérn Hilbert scale is built as a function of the length scale).
    /// `reset_surface` is the only place the canonical penalty surface
    /// (`reparam_invariant` / `sparse_penalty_block_count`)
    /// is rebuilt, and the fast path skips it — so without this the inner solve
    /// would pair `XᵀWX(ψ_new)` with the STALE `S(ψ_old)` and converge to the
    /// wrong β̂ / κ-optimum. This re-keys `S(ψ_new)` from the supplied canonical
    /// penalties (a k×k object built from the basis centers, not the data rows,
    /// so the refresh stays n-free) and re-runs exactly the two k-space penalty
    /// derivations `reset_surface` runs — nothing design- or n-shaped.
    ///
    /// It does NOT touch `self.x`, the Gaussian-fixed Gram cache, or the
    /// conditioned-frame ψ-gram derivative: those are re-keyed to ψ_new by the
    /// tensor lane independently. It DOES invalidate the eval/factor/PIRLS caches
    /// (the penalized Hessian `H_λ = QsᵀXᵀWXQs + S(ψ)` changed), so the next inner
    /// solve refactors against the correct penalty.
    pub(crate) fn refresh_canonical_penalty_surface(
        &mut self,
        canonical_penalties: Arc<Vec<gam_terms::construction::CanonicalPenalty>>,
        nullspace_dims: Vec<usize>,
    ) -> Result<(), EstimationError> {
        if canonical_penalties.len() != self.canonical_penalties.len() {
            crate::bail_invalid_estim!(
                "refresh_canonical_penalty_surface: penalty count changed ({} → {}) — the \
                 fast path requires a fixed penalty topology",
                self.canonical_penalties.len(),
                canonical_penalties.len()
            );
        }
        if nullspace_dims.len() != canonical_penalties.len() {
            crate::bail_invalid_estim!(
                "refresh_canonical_penalty_surface: nullspace_dims length {} does not match \
                 penalties {}",
                nullspace_dims.len(),
                canonical_penalties.len()
            );
        }
        let p = self.p;
        let reparam_invariant =
            precompute_reparam_invariant_from_canonical(&canonical_penalties, p)?;
        let sparse_penalty_block_count =
            sparse_penalty_block_count_from_canonical(canonical_penalties.as_ref(), p)?;

        self.canonical_penalties = canonical_penalties;
        self.reparam_invariant = reparam_invariant;
        self.sparse_penalty_block_count = sparse_penalty_block_count;
        self.nullspace_dims = nullspace_dims;
        // The penalized Hessian / logdet depend on S(ψ); a new penalty
        // invalidates every memoized factorization and eval. The design-keyed
        // Gaussian Gram cache and its ψ-derivative are NOT cleared here: those
        // are re-keyed to ψ_new by the tensor lane (`install_psi_gram_statistics`).
        self.cache_manager.clear_eval_and_factor_caches();
        self.cache_manager
            .pirls_cache
            .write()
            .expect("PIRLS result cache lock poisoned")
            .clear();
        Ok(())
    }

    pub(crate) fn set_rho_prior(&mut self, prior: RhoPrior) {
        self.rho_prior = prior;
        *self
            .persistent_warm_start_key
            .write()
            .expect("persistent warm-start key lock poisoned") = None;
        self.persistent_warm_start_loaded
            .store(false, Ordering::Relaxed);
    }

    pub(in crate::estimate) fn set_analytic_penalty_registry_fingerprint(
        &mut self,
        fingerprint: u64,
    ) {
        if self.analytic_penalty_registry_fingerprint == fingerprint {
            return;
        }
        self.analytic_penalty_registry_fingerprint = fingerprint;
        *self
            .persistent_warm_start_key
            .write()
            .expect("persistent warm-start key lock poisoned") = None;
        self.persistent_warm_start_loaded
            .store(false, Ordering::Relaxed);
    }

    pub(crate) fn set_persistent_latent_values_fingerprint(&mut self, fingerprint: u64) {
        self.persistent_latent_values_fingerprint = Some(fingerprint);
    }

    /// Creates a sanitized cache key from rho values.
    /// Returns None if any component is NaN, in which case caching is skipped.
    /// Maps -0.0 to 0.0 to ensure consistency in caching.
    pub(crate) fn rhokey_sanitized(&self, rho: &Array1<f64>) -> Option<Vec<u64>> {
        super::rho_key::sanitized_rhokey(rho)
    }

    pub(super) fn prepare_eval_bundlewithkey(
        &self,
        rho: &Array1<f64>,
        key: Option<Vec<u64>>,
    ) -> Result<EvalShared, EstimationError> {
        self.prepare_eval_bundlewithkey_and_row_policy(rho, key, BundleRows::Observed)
    }

    /// Build the bundle at `rho`. `rows` is the row policy the caller admits:
    /// `SufficientStatistics` takes the coefficient-space Gaussian solve when
    /// the surface is eligible, and the returned bundle's `rows` records what
    /// the solve actually produced.
    fn prepare_eval_bundlewithkey_and_row_policy(
        &self,
        rho: &Array1<f64>,
        key: Option<Vec<u64>>,
        rows: BundleRows,
    ) -> Result<EvalShared, EstimationError> {
        // #1575 observability: count every genuine (cache-missing) full-n inner
        // P-IRLS solve. Callers funnel cache hits through `obtain_eval_bundle*`,
        // which only reaches here on a miss, so this counts exactly the
        // expensive solves the #1575 slowdown is measured in. Relaxed ordering
        // is sufficient — this is a monotone diagnostic counter, never read on
        // the math path.
        self.arena
            .inner_pirls_solve_count
            .fetch_add(1, Ordering::Relaxed);
        let decision = self.select_reml_geometry(rho)?;
        // #2569: since #2413 replaced the small-problem size heuristic, the
        // MEASURED penalized-Hessian density is the routing authority — but the
        // decision was observable on only one of its two outcomes. A fit that
        // routed dense logged nothing, so `penalized_hessian_too_dense` (a
        // density genuinely measured above the threshold) could not be told from
        // `design_not_sparse`, `constraints_present`,
        // `firth_bias_reduction_active` — none of
        // which measures a density at all.
        // "Which side of SPARSE_HESSIAN_MAX_DENSITY does this design land on"
        // was therefore unanswerable from a log for exactly the shapes where it
        // decides the cost. Report the decision itself, with the threshold it
        // was compared against, on BOTH branches.
        log::debug!(
            "[reml-geometry] {} {}",
            match decision.geometry {
                RemlGeometry::SparseExactSpd => "sparse_exact_spd",
                RemlGeometry::DenseSpectral => "dense_spectral",
            },
            decision.basis(),
        );
        match decision.geometry {
            RemlGeometry::SparseExactSpd => {
                match self.prepare_sparse_eval_bundlewithkey(
                    rho,
                    key.clone(),
                    rows,
                    decision.clone(),
                )? {
                    Some(bundle) => Ok(bundle),
                    None => {
                        // P-IRLS routes its own linear solve and returned its
                        // mode outside the sparse-native frame, so the sparse
                        // exact system has no coordinates to be assembled in.
                        // This is the only way the sparse builder declines. Every
                        // error it raises (an inner-solve retreat, a non-SPD
                        // factorization) propagates, so the outer loop sees it
                        // instead of a second solve on another surface (#3636).
                        //
                        // The bundle records the geometry it was BUILT with,
                        // and here that is not the routing verdict: the
                        // structural quantities still say sparse was the right
                        // route, so the label must carry the reason it was not
                        // taken (#2465).
                        let rerouted = SparseRemlDecision {
                            geometry: RemlGeometry::DenseSpectral,
                            reason: "pirls_frame_not_sparse_native",
                            ..decision
                        };
                        log::debug!("[reml-geometry] dense_spectral {}", rerouted.basis());
                        self.prepare_dense_eval_bundlewithkey(rho, key, rows, rerouted)
                    }
                }
            }
            RemlGeometry::DenseSpectral => {
                self.prepare_dense_eval_bundlewithkey(rho, key, rows, decision)
            }
        }
    }

    /// The bundle at `rho`, stored under `key`. Every request at one point gets
    /// the same bundle, so what one evaluation puts into its cells serves the
    /// next.
    fn eval_bundle(
        &self,
        rho: &Array1<f64>,
        key: Option<Vec<u64>>,
        rows: BundleRows,
    ) -> Result<Arc<EvalShared>, EstimationError> {
        if let Some(existing) = self.cache_manager.cached_eval_bundle(&key).filter(|bundle| {
            rows == BundleRows::SufficientStatistics || bundle.rows == BundleRows::Observed
        }) {
            return Ok(existing);
        }
        let bundle = Arc::new(self.prepare_eval_bundlewithkey_and_row_policy(rho, key, rows)?);
        self.cache_manager.store_eval_bundle(Arc::clone(&bundle));
        Ok(bundle)
    }

    /// The bundle at `rho` with fitted observation rows, for consumers that
    /// read them (post-fit inference, ext-coordinate builders, EFS).
    pub(crate) fn obtain_eval_bundle(
        &self,
        rho: &Array1<f64>,
    ) -> Result<Arc<EvalShared>, EstimationError> {
        self.eval_bundle(rho, self.rhokey_sanitized(rho), BundleRows::Observed)
    }

    /// The bundle at `rho` for the pure-ρ outer criterion: its value, gradient
    /// and Hessian.
    ///
    /// On an eligible fixed-design Gaussian identity surface every one of those
    /// is a function of `XᵀWX`, `XᵀW(y−offset)`, `(y−offset)ᵀW(y−offset)` and
    /// the penalties (the dispersion is profiled from the deviance, the
    /// log-likelihood is `−½·deviance`, and `∂H/∂ρ_k = λ_k S_k` because the
    /// working weights do not move), so a cache miss solves in coefficient
    /// space and an outer iteration costs no pass over the `n` rows. Any cached
    /// bundle at `rho` serves, whichever rows it carries; one built here is
    /// cached marked `SufficientStatistics`, so `obtain_eval_bundle` still
    /// realises fitted rows for the consumers that read them.
    pub(crate) fn obtain_outer_eval_bundle(
        &self,
        rho: &Array1<f64>,
    ) -> Result<Arc<EvalShared>, EstimationError> {
        let rows = if self.gaussian_fixed_cache_eligible() {
            BundleRows::SufficientStatistics
        } else {
            BundleRows::Observed
        };
        self.eval_bundle(rho, self.rhokey_sanitized(rho), rows)
    }

    /// Fixes audit answer C for design-moving ext-coords: when the realized
    /// design has been rebuilt from a full outer vector `(rho, psi/z)`, the
    /// PIRLS bundle cache key must include those ext-coords rather than rho
    /// alone.
    pub(crate) fn obtain_eval_bundle_for_outer_theta(
        &self,
        rho: &Array1<f64>,
        theta: &Array1<f64>,
    ) -> Result<Arc<EvalShared>, EstimationError> {
        self.eval_bundle(rho, self.rhokey_sanitized(theta), BundleRows::Observed)
    }

    pub(crate) fn objective_innerhessian(
        &self,
        rho: &Array1<f64>,
    ) -> Result<Array2<f64>, EstimationError> {
        let bundle = self.obtain_eval_bundle(rho)?;
        if let Some(sparse) = bundle.sparse_exact.as_ref() {
            let h = gam_linalg::sparse_exact::assemble_sparse_factor_h_dense(&sparse.factor)?;
            if h.nrows() != self.p || h.ncols() != self.p {
                crate::bail_invalid_estim!(
                    "sparse exact objective inner Hessian shape {}x{} != {}x{}",
                    h.nrows(),
                    h.ncols(),
                    self.p,
                    self.p
                );
            }
            return Ok(h);
        }
        Ok(bundle.h_total.as_ref().clone())
    }

    /// Whether this FIT's criterion prices the constrained Laplace term `L = ½ln|M| + C` over the
    /// feasible cone (gam#2765) instead of a determinant over the active face's free subspace.
    ///
    /// It prices the term whenever the model declares inequality rows — active or not, at
    /// profiled or fixed dispersion. Which rows are active is exactly what the criterion must
    /// stop depending on, and a term switched on at the moment a row activates would trade one
    /// jump for another; the rows' own declaration is the only thing that decides it.
    ///
    /// Coefficient lower bounds are such rows. P-IRLS merges them into the one transformed system
    /// the criterion reads (`build_transformed_lower_bound_constraints` then
    /// `merge_linear_constraints`, `crates/gam-solve/src/pirls/loop_driver.rs`), so a box-bounded
    /// fit has an active face, a face determinant and the same O(1) fall at every face change as
    /// a shape-constrained one. Reading only `linear_constraints` here left those fits on the
    /// determinant this term replaces; the predicate reads both declarations, which is the same
    /// pair `select_reml_geometry` reads when it routes a constrained fit to the dense backend.
    ///
    /// Firth bias reduction is NOT an exception, and the earlier claim that it was is retracted
    /// here. The inner objective under Firth is `E = −ℓ + ½βᵀS_λβ − Φ`, and both halves of the
    /// pair the term reads describe exactly that objective:
    /// * P-IRLS folds the Jeffreys linear-predictor score into its working response before
    ///   forming `XᵀW(η − z)`, so `PirlsResult::penalized_gradient_transformed` is
    ///   `Sβ̂ − ∇ℓ(β̂) − ∇Φ(β̂) = ∇E(β̂)`, not `Sβ̂ − ∇ℓ(β̂)` as its own doc comment reads
    ///   (`crates/gam-solve/src/pirls/gam_working_model.rs`, the `firth_bias_reduction` block);
    ///   and
    /// * the evaluation bundle subtracts the Jeffreys curvature, `h_total -= H_φ`, so the
    ///   precision is `∇²E` too ([`Self::prepare_dense_eval_bundlewithkey`]).
    /// The one Firth object that is NOT the Firth objective's is the inner-KKT envelope kernel,
    /// which is why `inner_kkt_residual_original_basis` declines there (gam#1821), as it does at
    /// a constrained mode.
    ///
    /// This is the fit-level answer, decided before any inner solve, because the outer plan needs
    /// it: a criterion carrying the term is not an EFS fixed point, and at profiled dispersion it
    /// declares no outer Hessian (see [`Self::declares_analytic_outer_hessian`]). It agrees with
    /// the per-evaluation answer on every reachable fit: `select_reml_geometry` routes a declared
    /// constraint set to the dense backend by name (`constraints_present`) and nothing reroutes
    /// back, so a constrained mode is never assembled where no term is priced.
    pub(crate) fn fit_prices_constrained_laplace(&self) -> bool {
        let declares_rows = self
            .linear_constraints
            .as_ref()
            .is_some_and(|lin| lin.a.nrows() > 0);
        // A bound is a row only where it is finite, which is the same test the transformed
        // system is built under.
        let declares_bounds = self
            .coefficient_lower_bounds
            .as_ref()
            .is_some_and(|bounds| bounds.iter().any(|bound| bound.is_finite()));
        declares_rows || declares_bounds
    }

    /// [`Self::fit_prices_constrained_laplace`] at one inner mode, which additionally carries the
    /// transformed rows the term reads.
    pub(crate) fn prices_constrained_laplace(&self, pr: &PirlsResult) -> bool {
        self.fit_prices_constrained_laplace()
            && pr
                .linear_constraints_transformed
                .as_ref()
                .is_some_and(|lin| lin.a.nrows() > 0)
    }

    /// Whether this fit publishes an analytic outer Hessian to the outer plan. The plan reads
    /// this before the search starts, so a fit without one searches gradient-only rather than on
    /// an ARC route that would be handed a refusal at its first second-order request.
    ///
    /// A criterion carrying the constrained Laplace term at PROFILED dispersion publishes one too
    /// (gam#3234): `d²L` there carries the profiled scale's second-order channel,
    /// `ℓ_{i,j} = φ̂̈_ij/φ̂ − ℓ_iℓ_j` read off `d²D_p`, which the evaluator assembles beside the
    /// fixed-scale pair motions (`ProfiledConeHessianScale`).
    pub(crate) fn declares_analytic_outer_hessian(&self) -> bool {
        self.analytic_outer_hessian_enabled()
    }

    pub(crate) fn active_constraint_free_basis(&self, pr: &PirlsResult) -> Option<Array2<f64>> {
        let lin = pr.linear_constraints_transformed.as_ref()?;
        // The active face the constrained solver and the outer KKT gate certify:
        // scaled slack `(aᵢᵀβ − bᵢ)/‖aᵢ‖` within the primal feasibility contract, on
        // unit-scaled rows (#2469).
        let face = crate::active_set::active_face(pr.beta_transformed.as_ref(), lin)?;
        if face.active_idx.is_empty() {
            return None;
        }
        // Orthonormal basis for null(A_active): the SVD's own rank band, completed by
        // pivoted Gram-Schmidt with no cutoff on an accepted residual.
        let (rank, null_basis) = crate::active_set::null_space_of_rows(&face.a_active)?;
        if rank == 0 {
            return None;
        }
        Some(null_basis)
    }

    pub(super) fn enforce_constraint_kkt(&self, pr: &PirlsResult) -> Result<(), EstimationError> {
        let Some(kkt) = pr.constraint_kkt.as_ref() else {
            return Ok(());
        };
        // On a genuinely degenerate boundary face (linearly-dependent active
        // rows), the active-row multipliers are non-unique and a strict 5e-6
        // stationarity check is unreachable by construction. The inner
        // active-set solver already certifies such iterates via its
        // `degenerate_boundary_ok` clause at the relaxed
        // `ACTIVE_SET_KKT_DEGENERATE_STATIONARITY_TOL` tolerance — without
        // matching that here, the outer startup gate would refuse a
        // legitimately converged constrained optimum. This relaxation is gated
        // strictly on `working_set_rank_deficient`; it does NOT fire for
        // `shape=concave`/`shape=convex`, whose active rows are independent
        // coordinate lower bounds `γ_j ≥ 0` (full rank). Those converge from a
        // strictly-interior cold seed (`project_point_strictly_into_feasible_cone`)
        // and are held to the strict tolerance — their cold-vs-warm cache
        // divergence (#873) was a seed problem, not a degeneracy. Primal / dual
        // / complementarity stay on their strict tolerances; only the
        // stationarity channel — the one mathematically unreachable on a
        // rank-deficient face — gets the matching relaxation.
        let stationarity_tol = if kkt.working_set_rank_deficient {
            crate::active_set::ACTIVE_SET_KKT_DEGENERATE_STATIONARITY_TOL
        } else {
            KKT_TOL_STAT
        };
        // Scale-invariant stationarity, matching the inner active-set solver's
        // own acceptance contract: the stationarity residual `‖grad − Aᵀλ‖∞` is
        // certified relative to the gradient's natural scale — the magnitude of
        // the operands whose cancellation formed it, stored on the diagnostics
        // by the solve that formed `grad` — and only relative to it. The
        // profiled-REML / least-squares gradient is O(n) in magnitude even at a
        // genuine constrained optimum (issue #879), so the residual bottoms out
        // at an absolute value (≈5.8e-5 on the n=400 #989 repro) that a fixed
        // `5e-6` bar can never meet — even though the inner solver already
        // converged on the relative ratio. Judging the ratio alone, the outer
        // gate stops on the same point the solver does instead of spuriously
        // aborting a reachable constrained optimum (issue #989), and rescaling
        // the objective by any factor leaves the verdict unchanged. `bounded()`,
        // which solves via the exact-interval path rather than this active-set
        // gate, was unaffected — hence the two documented ways to bound a
        // coefficient disagreed.
        //
        // The dual-feasibility and complementarity channels carry the same
        // gradient units (`λ` solves `g = Aᵀλ` on unit rows) and are judged in
        // the same frame. Held to a bare absolute bar they made convergence
        // depend on the response's units: `y → 1e6·y` on a monotone smooth
        // scales `g` and `λ` by 1e6 and was refused at `comp = 9.65e-5` under
        // `‖g‖∞ = 1.5e6` — a relative complementarity of 6e-11.
        let gradient_scale = kkt.gradient_scale;
        let exceeds = |residual: f64, tolerance: f64| {
            crate::active_set::exceeds_at_gradient_scale(residual, tolerance, gradient_scale)
        };
        if kkt.primal_feasibility > KKT_TOL_PRIMAL
            || exceeds(kkt.dual_feasibility, KKT_TOL_DUAL)
            || exceeds(kkt.complementarity, KKT_TOL_COMP)
            || exceeds(kkt.stationarity, stationarity_tol)
        {
            let mut worstrow_msg = String::new();
            if let Some(lin) = pr.linear_constraints_transformed.as_ref() {
                let mut worst = 0.0_f64;
                let mut worstrow = 0usize;
                for i in 0..lin.a.nrows() {
                    let slack = lin.a.row(i).dot(&pr.beta_transformed.0) - lin.b[i];
                    let viol = (-slack).max(0.0);
                    if viol > worst {
                        worst = viol;
                        worstrow = i;
                    }
                }
                if worst > 0.0 {
                    worstrow_msg = format!("; worstrow={} worstviolation={:.3e}", worstrow, worst);
                }
            }
            // A bare `stat` cannot distinguish the two ways stationarity fails,
            // and they call for opposite responses. Split the refused residual
            // by whether ANY multiplier could have closed it (#2601):
            //
            //   unreachable — orthogonal to span(A_activeᵀ). No λ removes it;
            //                 the inner solve has not converged in a FREE
            //                 direction the constraints never touch.
            //   blocked     — inside the active row space but not expressible
            //                 with λ ≥ 0; the iterate is on the wrong side of
            //                 the cone, i.e. the working face is wrong.
            //
            // Without this, `stat_rel = 1.000e0` reads as "the projector found
            // nothing" when in fact it found multipliers that were simply
            // dwarfed by a free-direction residual.
            let reachability_msg = pr
                .linear_constraints_transformed
                .as_ref()
                .and_then(|lin| {
                    crate::active_set::stationarity_residual_reachability(
                        pr.beta_transformed.as_ref(),
                        &pr.penalized_gradient_transformed,
                        lin,
                    )
                })
                .map(|(unreachable, blocked)| {
                    format!("; unreachable={unreachable:.3e} blocked={blocked:.3e}")
                })
                .unwrap_or_default();
            return Err(EstimationError::ParameterConstraintViolation(format!(
                "KKT residuals exceed tolerance: primal={:.3e}, dual={:.3e}, comp={:.3e}, stat={:.3e} (stat_rel={:.3e} vs tol={:.3e}{}; gradient_scale={:.3e}); active={}/{}{}{}{}",
                kkt.primal_feasibility,
                kkt.dual_feasibility,
                kkt.complementarity,
                kkt.stationarity,
                kkt.stationarity / gradient_scale,
                stationarity_tol,
                if kkt.working_set_rank_deficient {
                    ", degenerate face"
                } else {
                    ""
                },
                kkt.gradient_scale,
                kkt.n_active,
                kkt.n_constraints,
                worstrow_msg,
                reachability_msg,
                // A refusal is not a measurement: without this the reader cannot
                // tell `stat` from an unprojected gradient (#2601).
                kkt.cone_projection_note()
            )));
        }
        Ok(())
    }

    pub(super) fn compute_penalty_subspace(
        &self,
        e_transformed: &Array2<f64>,
    ) -> Result<PenaltySubspace, EstimationError> {
        let p = e_transformed.ncols();
        if e_transformed.nrows() == 0 || p == 0 {
            return Ok(PenaltySubspace {
                evals: Array1::zeros(p),
                rank: 0,
            });
        }
        let cached =
            self.cache_manager
                .cached_penalty_subspace(e_transformed, || {
                    let s_lambda = e_transformed.t().dot(e_transformed);
                    let (evals, _) = s_lambda
                        .eigh(Side::Lower)
                        .map_err(EstimationError::EigendecompositionFailed)?;
                    let rank = if self.canonical_penalties.is_empty() {
                        positive_penalty_rank_and_logdet(
                            evals
                                .as_slice()
                                .expect("eigh returns an owned contiguous eigenvalue Array1"),
                        )
                        .0
                    } else {
                        self.canonical_penalties
                            .iter()
                            .map(gam_terms::construction::CanonicalPenalty::rank)
                            .sum::<usize>()
                            .min(p)
                    };
                    Ok(PenaltySubspace { evals, rank })
                })?;
        Ok(PenaltySubspace {
            evals: cached.evals.clone(),
            rank: cached.rank,
        })
    }

    pub(crate) fn fixed_subspace_penalty_rank_and_logdet_from_subspace(
        &self,
        penalty_subspace: &PenaltySubspace,
    ) -> (usize, f64) {
        if penalty_subspace.rank == 0 || penalty_subspace.evals.is_empty() {
            return (0, 0.0);
        }

        if self.canonical_penalties.is_empty() {
            return positive_penalty_rank_and_logdet(
                penalty_subspace
                    .evals
                    .as_slice()
                    .expect("penalty-subspace eigenvalues are an owned contiguous Array1"),
            );
        }

        // eigh returns eigenvalues sorted ascending; the structural null
        // directions live at the bottom of the spectrum. Sum the top
        // `structural_rank` log-eigenvalues for log|S|+.
        let p = penalty_subspace.evals.len();
        let evals_slice = penalty_subspace
            .evals
            .as_slice()
            .expect("penalty-subspace eigenvalues are an owned contiguous Array1");
        let log_det: f64 = evals_slice
            .iter()
            .skip(p.saturating_sub(penalty_subspace.rank))
            .filter_map(|&ev| if ev > 0.0 { Some(ev.ln()) } else { None })
            .sum();

        (penalty_subspace.rank, log_det)
    }

    /// Intrinsic pseudo-logdet of the penalized Hessian `H_pen = X'WX + Sλ
    /// (− H_φ)` over its own identified subspace `range(H_pen)`, together with
    /// the matching trace kernel `H_pen⁺` in spectral form: `u_s` holds the
    /// kept eigenvectors `U_H` (σ above the pseudo-determinant threshold) and
    /// `h_proj_inverse = diag(1/σ_a)`, so the [`PenaltySubspaceTrace`]
    /// identities reproduce exactly `tr(H_pen⁺ · A)` for ANY drift `A`.
    ///
    /// ## Why the identified quotient, not range(Sλ) (#901)
    ///
    /// The previous realization projected onto `range(Sλ)`: value
    /// `log|U_Sᵀ H U_S|₊` with kernel `(U_Sᵀ H U_S)⁻¹`. That is the wrong
    /// object. Split `H` over `range(S) ⊕ ker(S)` as `[[A, B], [Bᵀ, C]]`:
    /// the projected logdet is `log det A`, while the determinant on the
    /// identified quotient is `log det A + log det(C − BᵀA⁻¹B)`. The dropped
    /// Schur term is the curvature of likelihood-identified but penalty-null
    /// directions (the unpenalized trend/intercept block), and for non-Gaussian
    /// families it is θ-dependent through the GLM weights `W(β̂(θ))` — so both
    /// the projected VALUE and every ρ/ψ trace built on the projected kernel
    /// were genuinely wrong, not numerically noisy (sign-flipped ρ-gradients
    /// and ~1e5 κ-gradient blow-ups in the iso-κ Duchon FD drivers). Gaussian
    /// identity passes only because `c ≡ 0` keeps this path uninstalled.
    ///
    /// The correct LAML determinant term (mgcv's generalized determinant, and
    /// the dual of the #752 fix which moved the BMS joint path to
    /// `range(H+Sλ)`) is the intrinsic pseudo-logdet
    ///
    /// ```text
    ///   ½ log|H_pen|₊ = ½ Σ_{σ_a > thr} log σ_a ,
    /// ```
    ///
    /// dropping only the truly unidentified directions `ker(H_pen) =
    /// ker(X'WX) ∩ ker(Sλ)` — exactly the directions `½ log|Sλ|₊` also omits,
    /// keeping the LAML ratio consistent.
    ///
    /// ## Why one spectral kernel serves ρ AND ψ (moving subspaces included)
    ///
    /// On a constant-rank stratum the first derivative of a pseudo-logdet
    /// along ANY symmetric drift `Ḣ` is
    ///
    /// ```text
    ///   d log|H|₊ [Ḣ] = tr(H⁺ · Ḣ)
    /// ```
    ///
    /// — first-order eigenvector motion cancels (`u̇_aᵀ H u_a + u_aᵀ H u̇_a =
    /// 2 σ_a u_aᵀ u̇_a = 0` by normalization), so there is NO moving-subspace
    /// correction term to track. This is what kills the ψ = log κ bug class:
    /// `range(Sλ(ψ))` rotates with ψ and the old fixed-`U_S` kernel dropped
    /// the `dU_S/dψ` term that finite differences capture; `range(H_pen)` as
    /// the intrinsic spectral object needs no external basis bookkeeping at
    /// all. Likewise the GLM IFT correction `D_β H[v] = X' diag(c ⊙ X v) X`,
    /// which leaks onto `null(Sλ)` (intercept column), is now traced against
    /// the SAME object whose logdet the cost reports — value and gradient are
    /// one spectral decomposition and cannot drift apart (the structural cure
    /// for the objective↔gradient desync class, #752/#748/#808).
    ///
    /// Rank-change points (an eigenvalue crossing the threshold) are genuine
    /// non-differentiability points of the criterion; the domain is a union
    /// of constant-rank strata and FD probes are only meaningful within one.
    /// `penalty_rank` is `rank(S_λ)` in the same basis as `h_total`, and it is
    /// what stops this pseudo-logdet from being a discontinuous function of ρ
    /// (#2748).
    ///
    /// `H_pen = XᵀWX + S_λ` with both terms PSD, so `vᵀH v ≥ vᵀS_λ v` and
    /// therefore `null(H_pen) ⊆ null(S_λ)`: the Hessian can have AT MOST the
    /// penalty's nullity, whatever any magnitude threshold on its spectrum
    /// says. Dropping more directions than that is provably wrong, and it is a
    /// jump of `ln σ` in the criterion the outer search descends.
    ///
    /// It was firing. On `haberman_5yr` fold 4 the model is FULL rank
    /// (`penalty_rank = p = 34`, `nullspace_dim = 0`), the outer search railed
    /// two penalties (`λ = 1.5e12` and `1.06e13`) so `max|σ| = 7.48e12`, and
    /// the relative threshold `100·p·ε·max|σ|` became `5.64` — landing on a
    /// GENUINE curvature direction at `σ ≈ 5.6`, three thousand times the
    /// eigensolver's own noise. Crossing it moved the criterion by
    /// `½·ln 5.6 = 0.86` for a `Δρ` of `3e-4`, against `|g| = 3.3`: the base
    /// point sat on the low side of the jump and no trial point could beat it,
    /// so the fit died with `StepSizeTooSmall after 50 attempt(s)`.
    ///
    /// The band still identifies the null space where one exists — the bound
    /// only refuses to let it claim MORE nullity than the penalty structurally
    /// has, which for a full-rank model means the pseudo-logdet is the full
    /// logdet at every ρ, and `C∞` again. The band is now H's own rounding band
    /// `p·ε·‖H‖₂` ([`DenseSpectralOperator::identified_rank`], #2901 V22), the
    /// one the PIRLS minimum-norm solve and the criterion's operator use.
    ///
    /// It reads an eigensystem the caller already holds, so post-fit inference
    /// summarizes the fit on the subspace the criterion scored it on.
    ///
    /// [`DenseSpectralOperator::identified_rank`]: super::reml_outer_engine::DenseSpectralOperator::identified_rank
    pub(crate) fn intrinsic_hessian_pseudo_logdet_parts_from_eigensystem(
        h_evals: &[f64],
        h_evecs: &Array2<f64>,
        penalty_rank: usize,
    ) -> Result<(f64, Option<super::reml_outer_engine::PenaltySubspaceTrace>), EstimationError>
    {
        let p = h_evals.len();
        if p == 0 {
            return Ok((0.0, None));
        }
        if h_evecs.dim() != (p, p) {
            crate::bail_invalid_estim!(
                "intrinsic_hessian_pseudo_logdet_parts: {p} eigenvalues against a {}x{} eigenvector matrix",
                h_evecs.nrows(),
                h_evecs.ncols()
            );
        }
        // The kept set is the top `identified_rank` eigenvalues: those above H's
        // rounding band, and never fewer than the penalty's own rank, because
        // `null(H_pen) ⊆ null(S_λ)` (#2748). The rank rule has one definition,
        // shared with the criterion's operator.
        let rank = super::reml_outer_engine::DenseSpectralOperator::identified_rank(
            h_evals,
            penalty_rank,
        );
        let mut order: Vec<usize> = (0..p).collect();
        order.sort_by(|&a, &b| h_evals[b].total_cmp(&h_evals[a]));
        let mut kept: Vec<usize> = order.into_iter().take(rank).collect();
        kept.sort_unstable();
        if kept.is_empty() {
            // No positive curvature anywhere: nothing identified, nothing to
            // correct — mirrors the structurally-null-penalty contract.
            return Ok((0.0, None));
        }
        // Rank-guarded full log|H| (#1426 part A). When EVERY eigenvalue clears
        // the rounding band, H is full rank: there is no genuinely-null
        // direction, so the pseudo-logdet is *identically* the full logdet
        // `Σ_j ln μ_j`, and the LAML determinant pair `½(log|H| − log|S|₊)`
        // never orphans a small-but-real H direction that the penalty side
        // keeps — the #1426 Occam-pair-inversion hazard. Only in the genuinely
        // rank-deficient case, `kept.len() < p`, is the sum restricted to the
        // kept set, which drops the (p − rank)·ln ε divergence over true-null
        // directions (#901).
        let log_det = if kept.len() == p {
            h_evals.iter().map(|&s| s.ln()).sum()
        } else {
            kept.iter().map(|&j| h_evals[j].ln()).sum()
        };

        // Spectral form of H_pen⁺: U_H (p × r) and diag(1/σ). In this basis
        // `h_proj_inverse = (U_Hᵀ H U_H)⁻¹ = diag(1/σ)` EXACTLY, so the two
        // historical readings of the kernel ("projected inverse" vs "range
        // block of the full pseudo-inverse") coincide and every
        // `PenaltySubspaceTrace` consumer — drift traces, the IFT
        // `bilinear_pseudo_inverse` cost correction, KKT-residual reduction,
        // projected leverages — operates on the one true `H_pen⁺`.
        let r = kept.len();
        let mut u_s = Array2::<f64>::zeros((p, r));
        let mut h_proj_inverse = Array2::<f64>::zeros((r, r));
        for (out_col, &src_col) in kept.iter().enumerate() {
            for row in 0..p {
                u_s[[row, out_col]] = h_evecs[[row, src_col]];
            }
            h_proj_inverse[[out_col, out_col]] = 1.0 / h_evals[src_col];
        }
        // The eigenpairs the kernel drops, from the same decomposition: its derivative couples
        // them to the kept ones (`PenaltySubspaceTrace::pseudo_inverse_rotation`).
        let dropped: Vec<usize> = (0..p).filter(|index| !kept.contains(index)).collect();
        let mut dropped_basis = Array2::<f64>::zeros((p, dropped.len()));
        let mut dropped_eigenvalues = Array1::<f64>::zeros(dropped.len());
        for (out_col, &src_col) in dropped.iter().enumerate() {
            for row in 0..p {
                dropped_basis[[row, out_col]] = h_evecs[[row, src_col]];
            }
            dropped_eigenvalues[out_col] = h_evals[src_col];
        }

        Ok((
            log_det,
            Some(super::reml_outer_engine::PenaltySubspaceTrace {
                u_s,
                h_proj_inverse,
                dropped_basis,
                dropped_eigenvalues,
                // Filled by the caller: only it holds the operator's own
                // `logdet()` that this pseudo-determinant replaces (#2765).
                logdet_correction: 0.0,
            }),
        ))
    }

    pub(super) fn updatewarm_start_from(&self, pr: &PirlsResult) {
        if !self.warm_start_enabled.load(Ordering::Relaxed) {
            return;
        }
        match pr.status {
            pirls::PirlsStatus::Converged | pirls::PirlsStatus::StalledAtValidMinimum => {
                self.update_flat_glm_first_step_gram_from(pr);
                let beta_original = match pr.coordinate_frame {
                    pirls::PirlsCoordinateFrame::OriginalSparseNative => {
                        pr.beta_transformed.as_ref().clone()
                    }
                    pirls::PirlsCoordinateFrame::TransformedQs => {
                        pr.reparam_result.qs.dot(pr.beta_transformed.as_ref())
                    }
                };
                self.warm_start_beta
                    .write()
                    .expect("warm-start beta lock poisoned")
                    .replace(Coefficients::new(beta_original));
                // `record_warm_start_rho` stamps the ρ; until then there is none.
                self.warm_start_rho
                    .write()
                    .expect("warm-start rho lock poisoned")
                    .take();
            }
            _ => {
                // The iteration feedback is recorded by `execute_pirls_if_needed`'s
                // failure branch, where the count is known.
                self.clear_warm_start_mode();
            }
        }
    }

    fn update_flat_glm_first_step_gram_from(&self, pr: &PirlsResult) {
        if self.config.firth_bias_reduction
            || matches!(
                reml_spec(&self.config.likelihood).response,
                ResponseFamily::Gaussian
            )
            || pr.cache_compacted
            || pr.reparam_result.s_transformed.nrows() != pr.penalized_hessian_transformed.nrows()
            || pr.reparam_result.s_transformed.ncols() != pr.penalized_hessian_transformed.ncols()
        {
            *self
                .flat_glm_first_step_gram
                .write()
                .expect("flat-GLM first-step Gram cache lock poisoned") = None;
            return;
        }

        let mut gram_transformed = pr.penalized_hessian_transformed.to_dense();
        gram_transformed -= &pr.reparam_result.s_transformed;
        gam_linalg::matrix::symmetrize_in_place(&mut gram_transformed);

        let mut gram_original = match pr.coordinate_frame {
            pirls::PirlsCoordinateFrame::OriginalSparseNative => gram_transformed,
            pirls::PirlsCoordinateFrame::TransformedQs => {
                let left =
                    gam_linalg::faer_ndarray::fast_ab(&pr.reparam_result.qs, &gram_transformed);
                gam_linalg::faer_ndarray::fast_ab(&left, &pr.reparam_result.qs.t().to_owned())
            }
        };
        gam_linalg::matrix::symmetrize_in_place(&mut gram_original);
        if gram_original.nrows() == self.p
            && gram_original.ncols() == self.p
            && gram_original.iter().all(|value| value.is_finite())
        {
            // The cache entry can outlive the current outer trial, so its
            // dense bytes must be charged on the joint ledger for exactly the
            // entry's lifetime. A refusal under joint memory pressure skips
            // caching — the warm-started trial then restreams the Gram, which
            // is the memory-safe fallback this cache only accelerates.
            let governor = gam_runtime::resource::MemoryGovernor::global();
            *self
                .flat_glm_first_step_gram
                .write()
                .expect("flat-GLM first-step Gram cache lock poisoned") = governor
                .try_reserve_dense_f64(self.p, self.p, "reml::flat_glm_first_step_gram")
                .ok()
                .map(|reservation| reservation.bind(Arc::new(gram_original)));
        } else {
            *self
                .flat_glm_first_step_gram
                .write()
                .expect("flat-GLM first-step Gram cache lock poisoned") = None;
        }
    }

    /// Record the ρ at which the most recent successful warm-start β was
    /// obtained. Called immediately after `updatewarm_start_from` succeeds
    /// (the caller knows the ρ that produced the inner solve).
    pub(super) fn record_warm_start_rho(&self, rho: &Array1<f64>) {
        if !self.warm_start_enabled.load(Ordering::Relaxed) {
            return;
        }
        self.warm_start_rho
            .write()
            .expect("warm-start rho lock poisoned")
            .replace(rho.to_owned());
    }

    /// Outer-loop [`gam_runtime::warm_start::Session`] for this fit, derived from the
    /// same realized-fit-context key as the inner beta record. Disjoint
    /// keyspace, so inner and outer payloads don't collide.
    ///
    /// Returns `None` unless the caller supplied an explicit store root.
    pub(crate) fn outer_cache_session(
        &self,
    ) -> Option<std::sync::Arc<gam_runtime::warm_start::Session>> {
        let store = self.persistent_warm_start_store()?;
        let key = self.persistent_warm_start_cache_key()?;
        crate::persistent_warm_start::open_outer_session(store, &key)
    }

    pub(crate) fn attach_persistent_warm_start_store(
        &self,
        store: gam_runtime::warm_start::ConfiguredWarmStartStore,
    ) {
        self.persistent_warm_start_store
            .set(store)
            .expect("persistent warm-start store may be attached only once");
    }

    pub(crate) fn persistent_warm_start_store(
        &self,
    ) -> Option<&gam_runtime::warm_start::ConfiguredWarmStartStore> {
        if !self.warm_start_enabled.load(Ordering::Relaxed)
            || self
                .persistent_warm_start_store_suppression
                .load(Ordering::Relaxed)
                > 0
        {
            return None;
        }
        self.persistent_warm_start_store.get()
    }

    pub(crate) fn persistent_warm_start_cache_key(&self) -> Option<String> {
        if let Some(key) = self
            .persistent_warm_start_key
            .read()
            .expect("persistent warm-start key lock poisoned")
            .clone()
        {
            return Some(key);
        }
        let mut hasher = Fingerprinter::new();
        hasher.write_str("gamfit-persistent-warm-start-v2");
        // Use the cache schema tag (NOT CARGO_PKG_VERSION) so routine
        // library version bumps don't invalidate users' on-disk
        // warm-start caches.
        hasher.write_str(&crate::persistent_warm_start::cache_schema_tag());
        hasher.write_usize(self.y.len());
        hasher.write_usize(self.p);
        hasher.write_str(&format!("{:?}", self.config.likelihood));
        hasher.write_str(&format!("{:?}", self.config.link_kind));
        hasher.write_f64(self.config.pirls_convergence_tolerance);
        hasher.write_f64(self.config.reml_convergence_tolerance);
        hasher.write_usize(self.config.max_iterations);
        hasher.write_bool(self.config.firth_bias_reduction);
        hasher.write_str(&format!("{:?}", self.runtime_mixture_link_state));
        hasher.write_str(&format!("{:?}", self.runtime_sas_link_state));
        hasher.write_str(&format!("{:?}", self.rho_prior));

        hash_array_view(&mut hasher, self.y);
        hash_array_view(&mut hasher, self.weights);
        hash_array_view(&mut hasher, self.offset.view());
        if hash_design_matrix(&mut hasher, &self.x).is_err() {
            return None;
        }
        hash_canonical_penalties(&mut hasher, self.canonical_penalties.as_ref());
        // Analytic penalties alter the realized fit even when X and canonical S match.
        hasher.write_u64(self.analytic_penalty_registry_fingerprint);
        hasher.write_usize(self.nullspace_dims.len());
        for &dim in &self.nullspace_dims {
            hasher.write_usize(dim);
        }
        match self.coefficient_lower_bounds.as_ref() {
            Some(bounds) => {
                hasher.write_bool(true);
                hash_array_view(&mut hasher, bounds.view());
            }
            None => hasher.write_bool(false),
        }
        match self.linear_constraints.as_ref() {
            Some(constraints) => {
                hasher.write_bool(true);
                hash_array2(&mut hasher, &constraints.a);
                hash_array_view(&mut hasher, constraints.b.view());
            }
            None => hasher.write_bool(false),
        }
        let key = hasher.finish_hex();
        self.persistent_warm_start_key
            .write()
            .expect("persistent warm-start key lock poisoned")
            .replace(key.clone());
        Some(key)
    }

    pub(crate) fn persistent_latent_values_cache_key(&self) -> Option<String> {
        let latent_fingerprint = self.persistent_latent_values_fingerprint?;
        self.persistent_warm_start_cache_key()
            .map(|key| format!("persistent-latent-values-v2:{key}:{latent_fingerprint:016x}"))
    }

    pub(crate) fn load_persistent_latent_values(
        &self,
        n_obs: usize,
        latent_dim: usize,
    ) -> Option<Array2<f64>> {
        if !self.warm_start_enabled.load(Ordering::Relaxed) {
            return None;
        }
        let key = self.persistent_latent_values_cache_key()?;
        self.persistent_latent_values_cache
            .write()
            .expect("persistent latent-values cache lock poisoned")
            .lookup(&key, n_obs, latent_dim)
    }

    pub(crate) fn store_persistent_latent_values(&self, values: &Array2<f64>) {
        if !self.warm_start_enabled.load(Ordering::Relaxed) {
            return;
        }
        let Some(key) = self.persistent_latent_values_cache_key() else {
            return;
        };
        self.persistent_latent_values_cache
            .write()
            .expect("persistent latent-values cache lock poisoned")
            .insert(key, values.clone());
    }

    pub(crate) fn load_persistent_warm_start_once(&self) {
        if !self.warm_start_enabled.load(Ordering::Relaxed) {
            return;
        }
        let Some(store) = self.persistent_warm_start_store() else {
            return;
        };
        if self
            .persistent_warm_start_loaded
            .swap(true, Ordering::Relaxed)
        {
            return;
        }
        if self
            .warm_start_beta
            .read()
            .expect("warm-start beta lock poisoned")
            .is_some()
        {
            return;
        }
        let Some(key) = self.persistent_warm_start_cache_key() else {
            return;
        };
        let Some(record) = load_record(store, &key) else {
            return;
        };
        if !record.is_compatible(&key, self.y.len(), self.p) {
            return;
        }
        let rho_len = record.rho.len();
        if rho_len != self.canonical_penalties.len() {
            return;
        }
        {
            self.warm_start_beta
                .write()
                .expect("warm-start beta lock poisoned")
                .replace(Coefficients::new(Array1::from_vec(record.beta)));
            self.warm_start_rho
                .write()
                .expect("warm-start rho lock poisoned")
                .replace(Array1::from_vec(record.rho));
        }
        self.last_inner_iters
            .store(record.last_inner_iters, Ordering::Relaxed);
        self.last_inner_converged
            .store(record.last_inner_converged, Ordering::Relaxed);
        self.last_pirls_lm_lambda.store(
            record
                .last_pirls_lm_lambda
                .filter(|v| v.is_finite() && *v > 0.0)
                .map(f64::to_bits)
                .unwrap_or(0),
            Ordering::Relaxed,
        );
        log::debug!("[warm-start-cache] restored persistent warm start key={key}");
    }

    pub(crate) fn store_persistent_warm_start(&self) {
        if !self.warm_start_enabled.load(Ordering::Relaxed) {
            return;
        }
        let Some(store) = self.persistent_warm_start_store() else {
            return;
        };
        // Disk persistence is a process-recovery checkpoint, not part of the
        // REML objective. The in-memory warm start is updated on every
        // successful PIRLS solve above; writing JSON/bin records here on every
        // outer trial puts filesystem eviction scans directly in the optimizer
        // hot loop. Checkpoint sparsely so long fits remain recoverable while
        // ordinary fits and posterior probes stay CPU-bound.
        let eval_count = *self
            .arena
            .cost_eval_count
            .read()
            .expect("arena cost-eval counter lock poisoned");
        if eval_count % 1024 != 0 {
            return;
        }
        let Some(key) = self.persistent_warm_start_cache_key() else {
            return;
        };
        let Some(beta) = self
            .warm_start_beta
            .read()
            .expect("warm-start beta lock poisoned")
            .as_ref()
            .cloned()
        else {
            return;
        };
        let rho_opt: Option<Array1<f64>> = self
            .warm_start_rho
            .read()
            .expect("warm-start rho lock poisoned")
            .clone();
        let Some(rho) = rho_opt else {
            return;
        };
        if beta.0.len() != self.p || rho.len() != self.canonical_penalties.len() {
            return;
        }
        let mut record = PersistentWarmStartRecord::new(key, self.y.len(), self.p);
        record.updated_unix_secs = record.created_unix_secs;
        record.rho = rho.to_vec();
        record.beta = beta.0.to_vec();
        record.last_inner_iters = self.last_inner_iters.load(Ordering::Relaxed);
        record.last_inner_converged = self.last_inner_converged.load(Ordering::Relaxed);
        record.last_pirls_lm_lambda =
            finite_positive_from_bits(self.last_pirls_lm_lambda.load(Ordering::Relaxed));
        store_record(store, &record);
    }

    /// Run one canonical computation without consulting or mutating the
    /// configured cross-process store, then restore the caller's capability.
    ///
    /// This scopes both reads and writes. It is used by posterior probes and by
    /// design-moving nuisance anchors whose result must be independent of cache
    /// history.
    pub(crate) fn without_persistent_warm_start_store<T>(&self, f: impl FnOnce() -> T) -> T {
        struct StoreSuppressionGuard<'a>(&'a AtomicUsize);
        impl Drop for StoreSuppressionGuard<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::Relaxed);
            }
        }

        self.persistent_warm_start_store_suppression
            .fetch_add(1, Ordering::Relaxed);
        let guard = StoreSuppressionGuard(&self.persistent_warm_start_store_suppression);
        let out = f();
        drop(guard);
        out
    }

    pub(crate) fn setwarm_start_original_beta(&self, beta_original: Option<ArrayView1<'_, f64>>) {
        if !self.warm_start_enabled.load(Ordering::Relaxed) {
            return;
        }
        // An external caller's β replaces the stored mode. The ρ it was solved at
        // and the damping and iteration feedback of the old solve go with it.
        //
        // Wipe everything EXCEPT `warm_start_beta` only when an external
        // caller actually supplies a replacement β. Passing `None` means the
        // caller has no new seed; preserve the current warm-start state.
        if let Some(beta) = beta_original {
            self.clear_warm_start_mode();
            self.clear_warm_start_adaptive_signals();
            if beta.len() == self.p {
                if !beta.iter().all(|v: &f64| v.is_finite()) {
                    // Caller supplied a β with NaN / Inf entries — would
                    // poison the next PIRLS solve immediately. Refuse
                    // (slot remains cleared) and log so the source of
                    // the bad seed is debuggable.
                    log::debug!(
                        "[warm-start] external β setter rejected non-finite seed (len={}); slot left empty",
                        beta.len(),
                    );
                    return;
                }
                self.warm_start_beta
                    .write()
                    .expect("warm-start beta lock poisoned")
                    .replace(Coefficients::new(beta.to_owned()));
            } else {
                // Length mismatch — common bug when a caller forgets to
                // re-derive β under a basis transformation. Surface it
                // rather than silently dropping; the slot is already
                // cleared.
                log::debug!(
                    "[warm-start] external β setter rejected length mismatch: got {}, expected {}",
                    beta.len(),
                    self.p,
                );
            }
        }
    }

    pub(crate) fn current_original_basis_beta(&self) -> Option<Array1<f64>> {
        let beta_guard = self.warm_start_beta.read().ok()?;
        let beta = beta_guard.as_ref()?;
        if beta.0.len() == self.p && beta.0.iter().all(|v: &f64| v.is_finite()) {
            Some(beta.0.clone())
        } else {
            None
        }
    }

    /// The inner problem an evaluation at ρ solves and prices, besides ρ itself
    /// (#4595); see [`InnerProblemIdentity`].
    pub(crate) fn inner_problem_identity(&self) -> InnerProblemIdentity {
        let bits = |cell: &AtomicU64| cell.load(Ordering::Relaxed);
        // Each lock is taken and released on its own, never two at once.
        let decision = *self
            .block_correction_decision
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let latch = self
            .block_correction_axis_orders
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        let value_band = self
            .block_correction_value_band
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .map(f64::to_bits);
        InnerProblemIdentity {
            frozen_scales: [
                bits(&self.frozen_negbin_theta),
                bits(&self.frozen_tweedie_phi),
                bits(&self.frozen_gamma_shape),
                bits(&self.frozen_beta_phi),
                bits(&self.frozen_dispersion_phi),
            ],
            mixture_link: self.runtime_mixture_link_state.clone(),
            sas_link: self.runtime_sas_link_state,
            student_t: match self.config.likelihood.student_t_parameters() {
                Some(Ok((sigma, nu))) => Some((sigma.to_bits(), nu.to_bits())),
                _ => None,
            },
            rho_prior: self.rho_prior.clone(),
            block_correction: (
                self.block_correction_admission.load(Ordering::Relaxed),
                decision,
                latch,
                value_band,
            ),
            penalties: ArcIdentity(Arc::clone(&self.canonical_penalties)),
            first_step_gram: self.glm_first_step_gram().map(ArcIdentity),
        }
    }

    pub(crate) fn reset_outer_seed_state(&self) {
        // When the inner mode is seed-independent, every inner solve, and every
        // outer evaluation built on one, is a function of its key alone, so what
        // the state already holds is what a cold restart would rebuild, bit for
        // bit: the bundle, the PIRLS LRU, the outer-eval LRU and the warm start
        // that publishes each evaluation's `inner_beta_hint` all survive.
        if !self.inner_mode_is_seed_independent() {
            // Drop what depends on the previous trajectory: a warm-started β
            // came from it, so reusing one on a restart would bit-replay the
            // prior attempt instead of solving from the new seed. A cold solve
            // of the current problem did not, and is exactly what the restart
            // would compute again at its key, so it stays (#4595).
            self.cache_manager
                .retain_seed_independent(&self.inner_problem_identity());
            // The outer is restarting from a fresh seed — the previous
            // trajectory's warm-start signals are calibrated to a different
            // ρ-path and would mislead the predictors. Wipe them so the first
            // solve at the new seed starts fully cold.
            self.clear_warm_start_mode();
        }
        // The previous trajectory's adaptive signals would mislead the adaptive
        // warm-start policies of the next one.
        self.clear_warm_start_adaptive_signals();
    }

    /// Take a cached seed-independent solve at `rho` as the cold solve this
    /// state would otherwise run there (#4595), with the same effect on the
    /// state: the warm start, the ρ it was solved at, the inner-progress
    /// feedback and the damping hint are what a converged solve leaves behind,
    /// so the evaluations after it proceed exactly as after the solve itself.
    fn adopt_seed_independent_solve(&self, rho: &Array1<f64>, solved: &PirlsResult) {
        self.updatewarm_start_from(solved);
        self.record_warm_start_rho(rho);
        self.last_inner_iters
            .store(solved.iteration, Ordering::Relaxed);
        self.last_inner_converged.store(true, Ordering::Relaxed);
        if solved.final_lm_lambda.is_finite() && solved.final_lm_lambda > 0.0 {
            self.last_pirls_lm_lambda
                .store(solved.final_lm_lambda.to_bits(), Ordering::Relaxed);
        }
    }

    /// The cached outer evaluation at `rho`, if any. With no warm start held,
    /// a hit replays the cold solve this state would run at `rho` (#4595), so
    /// the solve it was built on is adopted as that solve's effect on the state
    /// ([`Self::adopt_seed_independent_solve`]).
    pub(crate) fn cached_outer_eval_at(
        &self,
        rho: &Array1<f64>,
        rho_key: &Option<Vec<u64>>,
    ) -> Result<Option<OuterEval>, EstimationError> {
        let Some(eval) = self.cache_manager.cached_outer_eval(rho_key) else {
            return Ok(None);
        };
        let no_warm_start = self
            .warm_start_beta
            .read()
            .expect("warm-start beta lock poisoned")
            .is_none();
        if no_warm_start && let Some(key) = rho_key {
            let problem = self.inner_problem_identity();
            let solved = {
                let mut cache = self
                    .cache_manager
                    .pirls_cache
                    .write()
                    .expect("PIRLS result cache lock poisoned");
                if cache.is_seed_independent_solve_of(key, &problem) {
                    cache.get(key)
                } else {
                    None
                }
            };
            if let Some(solved) = solved {
                let solved = if solved.cache_compacted {
                    let mut pirls_config = self.config.as_pirls_config();
                    pirls_config.link_kind = self.runtime_inverse_link();
                    Arc::new(solved.rehydrate_after_reml_cache(
                        self.x(),
                        self.y,
                        self.weights,
                        self.offset.view(),
                        &pirls_config.link_kind,
                    )?)
                } else {
                    solved
                };
                self.adopt_seed_independent_solve(rho, solved.as_ref());
            }
        }
        Ok(Some(eval))
    }

    /// Whether the inner mode at a key is a function of that key and the frozen
    /// state alone. An eligible Gaussian-identity fit has no inner iteration: its
    /// mode is one direct penalized least-squares solve, which no warm start or
    /// adaptive signal reaches.
    fn inner_mode_is_seed_independent(&self) -> bool {
        self.gaussian_fixed_cache_eligible()
    }

    // Accessor methods for private fields
    pub(crate) fn x(&self) -> &DesignMatrix {
        &self.x
    }

    /// Return a Gaussian-Identity `XᵀWX` / `XᵀW(y−offset)` cache when the
    /// outer-loop preconditions for the Identity short-circuit hold, building
    /// it lazily on the first call.  Returns `None` otherwise — callers must
    /// then route through the non-cached path.
    ///
    /// Preconditions: family `GaussianIdentity` + standard `Identity` link
    /// + no Firth bias reduction + no coefficient lower bounds + no linear
    /// inequality constraints.  These exactly match the gate in
    /// `solve_penalized_least_squares_implicit` so the cache is only ever
    /// consulted where it is mathematically equivalent to streaming the
    /// dense `XᵀWX` from scratch.
    /// True iff this state satisfies the static Gaussian-identity
    /// sufficient-statistic eligibility (the gate `gaussian_fixed_cache_if_eligible`
    /// applies before building or returning a cache).
    pub(crate) fn gaussian_fixed_cache_eligible(&self) -> bool {
        let spec = reml_spec(&self.config.likelihood);
        let family_ok = matches!(spec.response, ResponseFamily::Gaussian);
        let link_ok = matches!(
            self.config.link_kind,
            gam_problem::InverseLink::Standard(StandardLink::Identity)
        );
        family_ok
            && link_ok
            && !self.config.firth_bias_reduction
            && self.coefficient_lower_bounds.is_none()
            && self.linear_constraints.is_none()
    }

    /// Install an externally assembled Gaussian sufficient-statistic cache
    /// (#1033b): the certified ψ-Gram tensor assembles `XᵀWX(ψ)/XᵀWy(ψ)/yᵀWy`
    /// n-free per design-moving trial, and this hands it to the same slot the
    /// streamed builder fills, so every consumer (dense PLS fast path, sparse
    /// scatter, final accept-fit) picks it up via the read fast path.
    /// Refuses (returns false) when the state is statically ineligible or the
    /// shape disagrees with the current design — the caller then leaves the
    /// streamed path to do its usual work.
    pub(crate) fn install_gaussian_fixed_cache(
        &self,
        cache: Arc<crate::pirls::GaussianFixedCache>,
    ) -> bool {
        if !self.gaussian_fixed_cache_eligible()
            || cache.xtwx_orig.nrows() != self.p
            || cache.xtwx_orig.ncols() != self.p
            || cache.xtwy_orig.len() != self.p
        {
            return false;
        }
        *self
            .gaussian_fixed_cache
            .write()
            .expect("Gaussian fixed-design cache lock poisoned") = Some(cache);
        true
    }

    /// Install the frozen-weight first-Fisher-step data-fit Gram `XᵀWX` for the
    /// GLM design-moving ψ-sweep (#1111 / #1033 mechanism (c)). The Gram is in
    /// the conditioned (original / `x_fit`) column frame and must match the
    /// current `p`. Returns whether it was installed; a shape mismatch refuses
    /// (the GLM inner then restreams the first-iteration Gram as usual).
    ///
    /// NOT family-gated: this is the GLM lane's own slot. The caller
    /// ([`SpatialJointContext::eval_full`]) only installs it after certifying
    /// that the trial's converged working weight has not drifted past tolerance
    /// from the frozen snapshot, so the frozen-W Gram is a faithful stand-in for
    /// the trial's first-iteration `XᵀWX`.
    pub(crate) fn install_glm_first_step_gram(&self, gram: Arc<ndarray::Array2<f64>>) -> bool {
        if gram.nrows() != self.p || gram.ncols() != self.p {
            return false;
        }
        *self
            .glm_first_step_gram
            .write()
            .expect("GLM first-step Gram cache lock poisoned") = Some(gram);
        true
    }

    /// Clear any installed frozen-W GLM first-step Gram. Called per-trial before
    /// (re)installing for the current ψ, so a stale previous-ψ Gram is never
    /// consumed when the current trial is out-of-window or has drifted.
    pub(crate) fn clear_glm_first_step_gram(&self) {
        *self
            .glm_first_step_gram
            .write()
            .expect("GLM first-step Gram cache lock poisoned") = None;
    }

    /// The frozen-W GLM first-step Gram for the current in-window drift-OK trial,
    /// if installed. Consumed exactly once by the GLM inner P-IRLS first
    /// iteration; `None` keeps the streamed first-iteration Gram.
    pub(crate) fn glm_first_step_gram(&self) -> Option<Arc<ndarray::Array2<f64>>> {
        self.glm_first_step_gram
            .read()
            .expect("GLM first-step Gram cache lock poisoned")
            .as_ref()
            .map(Arc::clone)
    }

    pub(crate) fn flat_glm_first_step_gram(&self) -> Option<Arc<ndarray::Array2<f64>>> {
        self.flat_glm_first_step_gram
            .read()
            .expect("flat-GLM first-step Gram cache lock poisoned")
            .as_ref()
            .map(|governed| Arc::clone(governed.as_ref()))
    }

    /// Install the conditioned-frame exact ψ-derivative pair
    /// `(∂XᵀWX/∂ψ, ∂XᵀW(y−offset)/∂ψ)` for the single design-moving spatial
    /// hyperparameter (#1033b). Shapes must match the current `p` (k×k Gram
    /// derivative, k-vector rhs derivative) and the Gaussian-fixed cache must
    /// be eligible — the gradient lane that consumes this only fires for
    /// Gaussian-identity. Returns whether the pair was installed.
    pub(crate) fn install_gaussian_psi_gram_deriv(
        &self,
        deriv: Arc<(ndarray::Array2<f64>, ndarray::Array1<f64>)>,
    ) -> bool {
        if !self.gaussian_fixed_cache_eligible()
            || deriv.0.nrows() != self.p
            || deriv.0.ncols() != self.p
            || deriv.1.len() != self.p
        {
            return false;
        }
        *self
            .gaussian_psi_gram_deriv
            .write()
            .expect("Gaussian psi-Gram derivative cache lock poisoned") = Some(deriv);
        true
    }

    /// Clear the ψ-keyed Gaussian sufficient-statistics cache (`XᵀWX(ψ)`,
    /// `XᵀW(y−offset)(ψ)`) and its conditioned-frame ψ-derivative pair (#1033).
    ///
    /// Both slots are keyed to a SPECIFIC trial ψ from the certified ψ-Gram
    /// tensor. The slow path nulls them inside [`Self::reset_surface`], but the
    /// design-revision fast path skips `reset_surface`, so a trial that lands
    /// OFF the certified ψ-window (or otherwise cannot re-install) must clear
    /// the previous in-window ψ's Gram explicitly — otherwise the inner
    /// Gaussian PLS would read a STALE Gram keyed to the wrong ψ. With the slot
    /// cleared the inner solver restreams the exact Gram for this trial's
    /// design, as it does whenever no tensor is installed.
    pub(crate) fn clear_gaussian_fixed_cache(&self) {
        *self
            .gaussian_fixed_cache
            .write()
            .expect("Gaussian fixed-design cache lock poisoned") = None;
        *self
            .gaussian_psi_gram_deriv
            .write()
            .expect("Gaussian psi-Gram derivative cache lock poisoned") = None;
    }

    /// Clear ONLY the conditioned-frame Gaussian ψ-derivative pair (#1033),
    /// keeping the value-lane `gaussian_fixed_cache` intact. Used when a trial's
    /// ψ lies inside the certified VALUE window (so the n-free Gram is sound)
    /// but OUTSIDE the narrower certified GRADIENT sub-window: the value cache
    /// stays, but a derivative pair keyed to a prior in-sub-window ψ must be
    /// dropped so the gradient lane falls back to the exact ∂X/∂ψ slab for this
    /// trial instead of reading a stale derivative on the fast path.
    pub(crate) fn clear_gaussian_psi_gram_deriv(&self) {
        *self
            .gaussian_psi_gram_deriv
            .write()
            .expect("Gaussian psi-Gram derivative cache lock poisoned") = None;
    }

    /// Conditioned-frame exact ψ-derivative pair, when installed for the
    /// current in-window Gaussian trial (#1033b). `None` keeps the slab path.
    pub(crate) fn gaussian_psi_gram_deriv(
        &self,
    ) -> Option<Arc<(ndarray::Array2<f64>, ndarray::Array1<f64>)>> {
        self.gaussian_psi_gram_deriv
            .read()
            .expect("Gaussian psi-Gram derivative cache lock poisoned")
            .as_ref()
            .map(Arc::clone)
    }

    /// Install the conditioned-frame exact ψ-derivative pair
    /// `(∂XᵀWX/∂ψ, ∂XᵀW(y−offset)/∂ψ)` for the single design-moving spatial
    /// hyperparameter in the GLM frozen-W lane (#1033 / #1111). Shapes must
    /// match the current `p` (k×k Gram derivative, k-vector rhs derivative).
    /// NOT family-gated (the GLM lane's own slot, like `glm_first_step_gram`):
    /// the caller only installs it after `gradient_pair_if_sound` certified the
    /// trial's working weight is within `GRADIENT_WEIGHT_DRIFT_RTOL` of the
    /// frozen snapshot. Returns whether the pair was installed; a shape
    /// mismatch refuses (the gradient then keeps the exact ∂X/∂ψ slab path).
    pub(crate) fn install_glm_psi_gram_deriv(
        &self,
        deriv: Arc<(ndarray::Array2<f64>, ndarray::Array1<f64>)>,
    ) -> bool {
        if deriv.0.nrows() != self.p || deriv.0.ncols() != self.p || deriv.1.len() != self.p {
            return false;
        }
        *self
            .glm_psi_gram_deriv
            .write()
            .expect("GLM psi-Gram derivative cache lock poisoned") = Some(deriv);
        true
    }

    /// Clear any installed GLM frozen-W conditioned-frame ψ-gram derivative.
    /// Called per-trial before (re)installing for the current ψ, so a stale
    /// previous-ψ derivative is never consumed when the current trial is
    /// out-of-window or has drifted.
    pub(crate) fn clear_glm_psi_gram_deriv(&self) {
        *self
            .glm_psi_gram_deriv
            .write()
            .expect("GLM psi-Gram derivative cache lock poisoned") = None;
    }

    /// Conditioned-frame exact ψ-derivative pair for the current in-window
    /// drift-OK GLM trial, when installed (#1033 / #1111). Consumed by the GLM
    /// ψ-gradient HyperCoord to serve `a_j` / `g_j` n-free (`B_j` stays the
    /// exact slab). `None` keeps the slab path.
    pub(crate) fn glm_psi_gram_deriv(
        &self,
    ) -> Option<Arc<(ndarray::Array2<f64>, ndarray::Array1<f64>)>> {
        self.glm_psi_gram_deriv
            .read()
            .expect("GLM psi-Gram derivative cache lock poisoned")
            .as_ref()
            .map(Arc::clone)
    }

    /// Return the currently installed Gaussian sufficient-statistic cache
    /// without constructing one from `self.x`. The ψ fast path uses this to
    /// capture the exact slow-reset anchor cache, if the slow Gaussian solve
    /// already built it, while preserving the no-new-row-pass contract.
    pub(crate) fn installed_gaussian_fixed_cache(
        &self,
    ) -> Option<Arc<crate::pirls::GaussianFixedCache>> {
        self.gaussian_fixed_cache
            .read()
            .expect("Gaussian fixed-design cache lock poisoned")
            .as_ref()
            .map(Arc::clone)
    }

    pub(crate) fn gaussian_fixed_cache_if_eligible(
        &self,
    ) -> Option<Arc<crate::pirls::GaussianFixedCache>> {
        // Static eligibility — these only depend on data the outer loop
        // never mutates, so the gate is correct once and stays correct.
        if !self.gaussian_fixed_cache_eligible() {
            return None;
        }
        // Fast path — already populated.
        {
            let guard = self
                .gaussian_fixed_cache
                .read()
                .expect("Gaussian fixed-design cache lock poisoned");
            if let Some(cache) = guard.as_ref() {
                return Some(Arc::clone(cache));
            }
        }
        // First-call construction. Re-check under the write lock so two
        // concurrent callers cannot both pay the O(N·p²) bill.
        let mut guard = self
            .gaussian_fixed_cache
            .write()
            .expect("Gaussian fixed-design cache lock poisoned");
        if let Some(cache) = guard.as_ref() {
            return Some(Arc::clone(cache));
        }
        let build_start = std::time::Instant::now();
        let weights_owned = self.weights.to_owned();
        // wz_minus_offset = (y - offset) elementwise; cache stores XᵀW(y−offset).
        let mut wz = self.y.to_owned();
        wz -= &self.offset;
        wz *= &weights_owned;
        let centered_weighted_y_sq = self
            .y
            .iter()
            .zip(self.offset.iter())
            .zip(weights_owned.iter())
            .map(|((&y, &offset), &w)| {
                let centered = y - offset;
                w * centered * centered
            })
            .sum::<f64>();
        let finite_weights =
            match gam_linalg::matrix::FiniteSignedWeightsView::try_from_array(&weights_owned) {
                Ok(weights) => weights,
                Err(_) => return None,
            };
        let xtwx = match gam_linalg::matrix::LinearOperator::xt_diag_x_signed_op(
            &self.x,
            finite_weights,
        ) {
            Ok(m) => m,
            Err(e) => {
                log::debug!("[gaussian-fixed-cache] disabling cache: failed to build XᵀWX: {e}");
                return None;
            }
        };
        let xtwy = self.x.transpose_vector_multiply(&wz);
        // Build the matching sparse-path XᵀWX as well, when the design
        // exposes a sparse form. The sparse REML path rebuilds
        // H = XᵀWX + Sλ + δI per outer eval, so caching the constant
        // XᵀWX contribution lets the inner assemble skip the SpGEMM.
        let xtwx_sparse_orig = if let Some(sparse_design) = self.x.as_sparse() {
            let sparse_start = std::time::Instant::now();
            match crate::pirls::SparseXtwxPrecomputed::build(sparse_design.as_ref(), &weights_owned)
            {
                Ok(precomp) => {
                    log::debug!(
                        "[gaussian-fixed-cache] sparse XᵀWX nnz={} built in {:.3} ms",
                        precomp.xtwxvalues.len(),
                        sparse_start.elapsed().as_secs_f64() * 1e3
                    );
                    Some(Arc::new(precomp))
                }
                Err(e) => {
                    log::debug!(
                        "[gaussian-fixed-cache] sparse XᵀWX build failed; falling back: {e}"
                    );
                    None
                }
            }
        } else {
            None
        };
        let cache = Arc::new(crate::pirls::GaussianFixedCache {
            xtwx_orig: xtwx,
            xtwy_orig: xtwy,
            centered_weighted_y_sq,
            row_prediction_is_stale: false,
            xtwx_sparse_orig,
            // Exact (non-stale) path: rows are freshly realised from the design,
            // so there is no shared frozen-row bundle to attach (#1868).
            frozen_rows: None,
        });
        log::debug!(
            "[gaussian-fixed-cache] built p={} n={} in {:.3} ms",
            self.p,
            self.y.len(),
            build_start.elapsed().as_secs_f64() * 1e3
        );
        *guard = Some(Arc::clone(&cache));
        Some(cache)
    }

    /// Return the shared fixed-design Gaussian row placeholders used only by
    /// pure-ρ outer criterion evaluations (value, gradient and Hessian).
    ///
    /// The exact coefficient solve, score, deviance, Hessian, and REML value
    /// and its ρ-derivatives still come from `GaussianFixedCache` sufficient
    /// statistics. The row carrier exists solely because `PirlsResult` also
    /// transports observation-scale diagnostics that the criterion never
    /// reads. Building these invariant arrays once keeps distinct rho trials in
    /// coefficient space; bundles built on them are marked
    /// `BundleRows::SufficientStatistics`, so row consumers and the final fit
    /// still receive fitted rows (#2435).
    fn gaussian_cost_only_frozen_rows_if_eligible(
        &self,
    ) -> Result<Option<Arc<crate::pirls::GaussianFrozenRows>>, EstimationError> {
        if !self.gaussian_fixed_cache_eligible() {
            return Ok(None);
        }
        {
            let guard = self
                .gaussian_cost_only_frozen_rows
                .read()
                .expect("Gaussian cost-only frozen-row cache lock poisoned");
            if let Some(rows) = guard.as_ref() {
                return Ok(Some(Arc::clone(rows)));
            }
        }
        let mut guard = self
            .gaussian_cost_only_frozen_rows
            .write()
            .expect("Gaussian cost-only frozen-row cache lock poisoned");
        if let Some(rows) = guard.as_ref() {
            return Ok(Some(Arc::clone(rows)));
        }
        let rows = Arc::new(crate::pirls::GaussianFrozenRows::build(
            self.offset.view(),
            self.y,
            self.weights,
            &self.config.likelihood,
            &self.runtime_inverse_link(),
        )?);
        *guard = Some(Arc::clone(&rows));
        Ok(Some(rows))
    }

    pub(crate) fn canonical_penalties(&self) -> &[gam_terms::construction::CanonicalPenalty] {
        &self.canonical_penalties
    }

    /// The Jeffreys operator at `pirls_result`'s mode on the original design, or
    /// `None` for a fit without the Jeffreys term. Each evaluation bundle builds
    /// it once and every consumer shares it. It reads the link state P-IRLS
    /// solved with, which a flexible link moves away from the configured one.
    fn jeffreys_operator_at_mode(
        &self,
        pirls_result: &PirlsResult,
    ) -> Result<Option<Arc<FirthDenseOperator>>, EstimationError> {
        if reml_robust_jeffreys_link(&self.config).is_none() {
            return Ok(None);
        }
        let x_dense = self
            .x()
            .try_to_dense_arc("the Jeffreys operator requires a dense design")
            .map_err(EstimationError::InvalidInput)?;
        FirthDenseOperator::build_with_observation_weights_for_link(
            &self.runtime_inverse_link(),
            x_dense.as_ref(),
            &pirls_result.final_eta.to_owned(),
            self.weights,
        )
        .map(|operator| Some(Arc::new(operator)))
    }

    pub(super) fn prepare_dense_eval_bundlewithkey(
        &self,
        rho: &Array1<f64>,
        key: Option<Vec<u64>>,
        rows: BundleRows,
        decision: SparseRemlDecision,
    ) -> Result<EvalShared, EstimationError> {
        let (pirls_result, rows) = self.execute_pirls_if_needed(rho, rows)?;
        let mut h_total = self.effectivehessian(pirls_result.as_ref())?;
        // The inner P-IRLS arms the Jeffreys penalty whenever Firth is requested
        // (`firth_active` in `loop_driver`), so the outer criterion carries `Φ` at
        // every problem scale too (#825, #2900). The implicit solves use the same
        // surface, `H_total = XᵀWX + S − H_φ`.
        let firth_dense_operator = self.jeffreys_operator_at_mode(pirls_result.as_ref())?;
        if let Some(firth_op) = firth_dense_operator.as_ref() {
            let hphi = firth_op.hphi_at_mode()?;
            h_total -= &match pirls_result.coordinate_frame {
                pirls::PirlsCoordinateFrame::OriginalSparseNative => hphi,
                pirls::PirlsCoordinateFrame::TransformedQs => {
                    let qs = &pirls_result.reparam_result.qs;
                    gam_linalg::faer_ndarray::fast_atb(
                        qs,
                        &gam_linalg::faer_ndarray::fast_ab(&hphi, qs),
                    )
                }
            };
        }

        Ok(EvalShared {
            key,
            pirls_result,
            rows,
            geometry: decision,
            h_total: Arc::new(h_total),
            sparse_exact: None,
            firth_dense_operator,
            penalty_pseudologdet: std::sync::OnceLock::new(),
            criterion_rank_decision: std::sync::OnceLock::new(),
            applied_canonical_penalties: std::sync::OnceLock::new(),
            penalty_scores_at_mode: std::sync::OnceLock::new(),
            block_local_correction: Default::default(),
        })
    }

    /// The sparse exact-SPD bundle at `rho`, or `None` when the inner solve
    /// returned its mode outside the sparse-native frame. P-IRLS routes its own
    /// linear solve, so such a mode has no sparse exact system to assemble.
    /// Every other failure is an error of this evaluation and is returned as one
    /// (#3636).
    pub(super) fn prepare_sparse_eval_bundlewithkey(
        &self,
        rho: &Array1<f64>,
        key: Option<Vec<u64>>,
        rows: BundleRows,
        decision: SparseRemlDecision,
    ) -> Result<Option<EvalShared>, EstimationError> {
        // Routing excludes constraints before choosing this backend. Refuse
        // misuse here too: its Hessian contains no constraint curvature.
        if self.linear_constraints.is_some() || self.coefficient_lower_bounds.is_some() {
            crate::bail_invalid_estim!("sparse exact geometry does not support coefficient constraints");
        }
        let (pirls_result, rows) = self.execute_pirls_if_needed(rho, rows)?;
        if !matches!(
            pirls_result.coordinate_frame,
            pirls::PirlsCoordinateFrame::OriginalSparseNative
        ) {
            return Ok(None);
        }
        let x_sparse = self.x().as_sparse().ok_or_else(|| {
            EstimationError::InvalidInput(
                "sparse exact geometry requires sparse original design".to_string(),
            )
        })?;

        let lambdas =
            Array1::from_vec(gam_problem::checked_exp_log_strengths(rho.iter().copied())?);
        // The sparse-native inner solve takes its penalty from
        // `sparse_native_reparam.s_transformed` -- the split-projected `S~` in
        // identity coordinates -- so the outer system it is graded against, and
        // the `log|S|_+` that normalizes it, have to be built from the same
        // components (#2454). `Pi` is lambda-invariant, so this is computed once
        // here and seeded into the bundle's cache below rather than rebuilt.
        let applied_penalties = super::applied_canonical_penalties_for(
            &pirls_result.reparam_result,
            &self.canonical_penalties,
        )?;
        let mut s_lambda = Array2::<f64>::zeros((self.p, self.p));
        for (k, cp) in applied_penalties.iter().enumerate() {
            if k < lambdas.len() && lambdas[k] != 0.0 {
                cp.accumulate_weighted(&mut s_lambda, lambdas[k]);
            }
        }
        let mut workspace = PirlsWorkspace::new(self.y.len(), self.p);
        // Gaussian-Identity fast path: reuse the per-RemlState `XᵀWX` cache
        // built once from constant weights. The outer REML loop never
        // mutates W for Gaussian, so the inner sparse assemble can scatter
        // these values directly instead of re-running the SpGEMM.
        let gaussian_cache = self.gaussian_fixed_cache_if_eligible();
        let precomputed_xtwx = gaussian_cache
            .as_ref()
            .and_then(|c| c.xtwx_sparse_orig.as_ref().map(|arc| arc.as_ref()));
        let (hessian_weights, _, _) = self.hessian_surface_arrays(pirls_result.as_ref())?;
        let sparse_system = assemble_and_factor_sparse_penalized_system(
            &mut workspace,
            x_sparse,
            &hessian_weights,
            &s_lambda,
            precomputed_xtwx,
        )?;
        let lambdas_slice = lambdas.as_slice().ok_or_else(|| {
            EstimationError::InvalidInput(
                "non-contiguous lambda storage in sparse penalty logdet".to_string(),
            )
        })?;
        let spectra = self.penalty_unit_spectra();
        let penalty_logdet = if spectra.serves(&applied_penalties) {
            super::penalty_logdet::PenaltyPseudologdet::from_penalty_spectra(
                &spectra,
                lambdas_slice,
                self.p,
            )
        } else {
            super::penalty_logdet::PenaltyPseudologdet::from_penalties(
                &applied_penalties,
                lambdas_slice,
                self.p,
            )
        }
        .map_err(EstimationError::InvalidInput)?;
        let penalty_rank = penalty_logdet.rank();
        let logdet_s_pos = penalty_logdet.value();
        let (det1_values, _) =
            penalty_logdet.rho_derivatives_from_penalties(&applied_penalties, lambdas_slice);
        let firth_dense_operator = self.jeffreys_operator_at_mode(pirls_result.as_ref())?;

        Ok(Some(EvalShared {
            key,
            pirls_result,
            rows,
            geometry: decision,
            h_total: Arc::new(Array2::zeros((0, 0))),
            sparse_exact: Some(Arc::new({
                let factor = Arc::new(sparse_system.factor);
                // Takahashi selected inverse on the filled pattern of the factor
                // already computed for log|H| (#3634): H^{-1} entries there make
                // trace computations O(nnz) instead of O(p) column solves, and
                // refactoring the same H to get them would double the dominant
                // per-evaluation cost.
                let takahashi = Some(Arc::new(factor.selected_inverse()?));
                SparseExactEvalData {
                    factor,
                    takahashi,
                    hessian: Arc::new(sparse_system.h_sparse),
                    logdet_h: sparse_system.logdet_h,
                    logdet_s_pos,
                    penalty_rank,
                    det1_values: Arc::new(det1_values),
                }
            })),
            firth_dense_operator,
            penalty_pseudologdet: std::sync::OnceLock::new(),
            criterion_rank_decision: std::sync::OnceLock::new(),
            // Seeded, not left empty: this bundle's sparse system and its
            // `logdet_s_pos` / `det1_values` were already built from THESE
            // components, and a later consumer re-deriving them would be free
            // to land on a different set (#2454).
            applied_canonical_penalties: {
                let cell = std::sync::OnceLock::new();
                // A freshly constructed cell cannot already be occupied, so
                // seeding it is infallible. `get_or_init` says that directly
                // instead of producing a `Result` that has to be discarded
                // (`let _ =` is banned — the scanner aborted the root build).
                cell.get_or_init(|| applied_penalties);
                cell
            },
            penalty_scores_at_mode: std::sync::OnceLock::new(),
            block_local_correction: Default::default(),
        }))
    }

    /// Runs the inner P-IRLS loop, caching the result. `rows` is the row kind
    /// the caller can consume; the returned kind is what the result carries
    /// (`SufficientStatistics` is only honoured when the frozen Gaussian
    /// carrier exists).
    fn execute_pirls_if_needed(
        &self,
        rho: &Array1<f64>,
        rows: BundleRows,
    ) -> Result<(Arc<PirlsResult>, BundleRows), EstimationError> {
        let use_cache = self
            .cache_manager
            .pirls_cache_enabled
            .load(Ordering::Relaxed);
        // Use sanitized key to handle NaN and -0.0 vs 0.0 issues
        let key_opt = self.rhokey_sanitized(rho);
        // With no warm start held, the solve this call would run is a cold one
        // (#4595), so a cached seed-independent solve of the current problem IS
        // that solve; see `adopt_seed_independent_solve`.
        let cold_problem = self
            .warm_start_beta
            .read()
            .expect("warm-start beta lock poisoned")
            .is_none()
            .then(|| self.inner_problem_identity());
        if use_cache
            && let Some(key) = &key_opt
            && let Some((cached, replays_cold_solve)) = {
                let mut cache = self
                    .cache_manager
                    .pirls_cache
                    .write()
                    .expect("PIRLS result cache lock poisoned");
                let replays_cold_solve = cold_problem
                    .as_ref()
                    .is_some_and(|problem| cache.is_seed_independent_solve_of(key, problem));
                cache.get(key).map(|cached| (cached, replays_cold_solve))
            }
        {
            // Do not overwrite the current warm start from cache hits.
            // Line search / multi-eval outer loops revisit older rho keys and
            // replacing a recent nearby beta with an older cached mode can
            // materially slow subsequent PIRLS convergence.
            let cached = if cached.cache_compacted {
                let mut pirls_config = self.config.as_pirls_config();
                pirls_config.link_kind = self.runtime_inverse_link();
                Arc::new(cached.rehydrate_after_reml_cache(
                    self.x(),
                    self.y,
                    self.weights,
                    self.offset.view(),
                    &pirls_config.link_kind,
                )?)
            } else {
                cached
            };
            if replays_cold_solve {
                self.adopt_seed_independent_solve(rho, cached.as_ref());
            }
            return Ok((cached, BundleRows::Observed));
        }

        // Run P-IRLS with original matrices to perform fresh reparameterization
        // The returned result will include the transformation matrix qs.
        //
        // The seed is the last converged mode. A first-order step from it towards
        // the new ρ saves part of one Newton iteration, but it moves the working
        // weights, so the first X'WX could no longer be the stored one.
        self.load_persistent_warm_start_once();
        let cost_only_gaussian_rows = if rows == BundleRows::SufficientStatistics {
            self.gaussian_cost_only_frozen_rows_if_eligible()?
        } else {
            None
        };
        // A request for sufficient-statistic rows is only honoured when the
        // frozen carrier exists; otherwise the solve realises real rows and
        // the bundle must say so, or row readers would refuse a valid one.
        let realised_rows = if cost_only_gaussian_rows.is_some() {
            BundleRows::SufficientStatistics
        } else {
            BundleRows::Observed
        };
        let mut seed_independent_problem: Option<InnerProblemIdentity> = None;
        let pirls_result = {
            let warm_start_holder = self
                .warm_start_beta
                .read()
                .expect("warm-start beta lock poisoned");
            let warm_start_ref = if self.warm_start_enabled.load(Ordering::Relaxed) {
                warm_start_holder.as_ref()
            } else {
                None
            };
            let mut pirls_config = self.config.as_pirls_config();
            // Every inner solve — value or gradient, mid-search or terminal —
            // resolves the mode at the accuracy the outer derivative budget
            // permits, under the full configured iteration budget (#3536). The
            // outer gradient is the envelope derivative at the inner mode; an
            // inner mode resolved looser than the outer tolerance puts an
            // O(‖r‖) error into that gradient, and a value and a gradient taken
            // at different inner fidelities at one rho describe two different
            // functions (#2309, #2668). The derivative-budget floor honours a
            // tighter caller tolerance.
            pirls_config.convergence_tolerance = pirls_config
                .convergence_tolerance
                .min(self.config.reml_convergence_tolerance / INNER_KKT_REML_DIVISOR);
            pirls_config.link_kind = self.runtime_inverse_link();
            self.apply_lambda_search_freezes(&mut pirls_config.likelihood)?;
            // Levenberg-Marquardt damping warm-start: the λ the previous
            // successful PIRLS solve at this surface ended on (0 = no hint).
            // It encodes the curvature regime that solve settled into; PIRLS
            // clamps it into the damping window its arithmetic resolves, and
            // the Madsen rejection trajectory absorbs a start that is too small.
            let cached_lambda_bits = self.last_pirls_lm_lambda.load(Ordering::Relaxed);
            if cached_lambda_bits != 0 {
                let cached_lambda = f64::from_bits(cached_lambda_bits);
                let last_iters = self.last_inner_iters.load(Ordering::Relaxed);
                let last_converged = self.last_inner_converged.load(Ordering::Relaxed);
                pirls_config.initial_lm_lambda =
                    lm_lambda_warm_start_hint(cached_lambda, last_iters, last_converged);
            }
            // Gaussian + Identity outer REML reuses a precomputed XᵀWX and
            // XᵀW(y − offset) across every inner solve; for other families /
            // links this returns None and the inner solver falls back to the
            // streaming GEMM.
            let cache_handle = self.gaussian_fixed_cache_if_eligible();
            // #1111 / #1033 mechanism (c): the frozen-W first-Fisher-step Gram
            // (installed by the spatial GLM ψ-trial when it covers ψ and the
            // working weight has not drifted) serves the GLM inner P-IRLS first
            // iteration's XᵀWX n-free.
            let staged_glm_first_step_handle = self.glm_first_step_gram();
            let flat_glm_first_step_handle = if staged_glm_first_step_handle.is_none()
                && !self.config.firth_bias_reduction
                && warm_start_ref.is_some()
            {
                self.flat_glm_first_step_gram()
            } else {
                None
            };
            let glm_first_step_handle = staged_glm_first_step_handle.or(flat_glm_first_step_handle);
            // A solve that starts from no warm start, no damping hint and no
            // first-step Gram reads nothing the search path left behind: it is
            // a function of ρ and the problem alone (#4595). The problem is
            // read here, before the solve can freeze a λ-search scale.
            if warm_start_ref.is_none() && cached_lambda_bits == 0 && glm_first_step_handle.is_none()
            {
                seed_independent_problem = Some(self.inner_problem_identity());
            }
            let problem = pirls::PirlsProblem {
                x: &self.x,
                offset: self.offset.view(),
                y: self.y,
                priorweights: self.weights,
                gaussian_fixed_cache: cache_handle.as_deref(),
                glm_first_step_gram: glm_first_step_handle.as_deref(),
            };
            let penalty = pirls::PenaltyConfig {
                canonical_penalties: &self.canonical_penalties,
                reparam_invariant: Some(&self.reparam_invariant),
                p: self.p,
                coefficient_lower_bounds: self.coefficient_lower_bounds.as_ref(),
                linear_constraints_original: self.linear_constraints.as_ref(),
            };
            let pirls_start = std::time::Instant::now();
            let result = pirls::fit_model_for_fixed_rho_configured(
                LogSmoothingParamsView::new(rho.view())?,
                problem,
                penalty,
                &pirls_config,
                warm_start_ref,
                // REML cost eval: never re-profile the family dispersion (Gamma
                // shape / Beta precision) against the trial λ's residuals — that
                // would couple the scale to λ and bias selection (#678, #769).
                false,
                cost_only_gaussian_rows.as_ref(),
            );
            let pirls_elapsed = pirls_start.elapsed();
            if let Ok((ref res, ref wm)) = result {
                // Surface every PIRLS call at INFO so CI logs
                // reveal exactly which inner solves dominate wall-clock at
                // large scale — the main signal for "what's the slow path"
                // when an outer BFGS / line-search step blows past the
                // 2400 s job budget.
                // #2465 instance 4: this line's `elapsed=` moved 11.4x at
                // n=320k when the frozen-row bundle began reaching the
                // Gaussian PLS dispatch (#2544, `156e17ac9`), and it read
                // IDENTICALLY on both sides of that change -- same
                // `iters=1 status=Converged` -- because the row source the
                // cost swings on was not on it. Recovering it cost two
                // thread-local censuses and a purpose-built counter. The
                // source is a value already in hand here, so name it, and
                // separate the two ways a solve can carry real rows: a
                // derivative request needs them by contract, while a
                // value-only request that has them found no frozen bundle to
                // synthesize from.
                let row_source = match (rows, cost_only_gaussian_rows.is_some()) {
                    (_, true) => "frozen",
                    (BundleRows::SufficientStatistics, false) => "full(no-frozen-bundle)",
                    (BundleRows::Observed, false) => "full(derivative-request)",
                };
                log::debug!(
                    "[STAGE] inner pirls solve iters={} status={:?} max_eta={:.1} jeffreys_logdet={} rows={} elapsed={:.3}s",
                    wm.iterations,
                    res.status,
                    res.max_abs_eta,
                    res.jeffreys_logdet()
                        .map(|v| format!("{v:.3e}"))
                        .unwrap_or_else(|| "none".to_string()),
                    row_source,
                    pirls_elapsed.as_secs_f64(),
                );
            }
            // #2519/#2614: a warm-started inner solve that does not reach a
            // valid minimum is retried ONCE from a cold start before its
            // verdict is allowed to stand.
            //
            // Measured on the #1575 binomial/logit fixture (runs 30455350636
            // and 30456083017): at rho displacements of 1e-7, 1e-9 and 1e-12
            // from a mode certified to an inner gradient of 3.3e-14, the
            // warm-started solve stops at ~6e-4 and the outer evaluation
            // reports the infeasible +inf, while the identical rho solves in
            // five iterations from a cold start. Counted over one ladder: 3/5
            // refusals with the warm start, 0/5 with it disabled, and clearing
            // the Levenberg-Marquardt damping hint instead changes nothing
            // (3/5) -- so the initializer is the datum, not the damping.
            //
            // The consequence is not a slower search, it is a wrong criterion.
            // The outer cost at ONE rho took three values 0.5*ln(1e8) = 9.21
            // apart, so no step can achieve the O(1e-4) Armijo decrease the
            // line search asks for, the first outer line search fails, and the
            // fit is refused outright.
            //
            // This relaxes nothing. The retry solves the SAME inner problem
            // with the SAME configuration and the SAME convergence tolerance;
            // only the initializer changes, and a point that fails both ways
            // keeps its original verdict. It costs one extra inner solve on
            // exactly the path that today returns a wrong +inf. The
            // first-Fisher-step Gram is deliberately not carried into the retry: the flat variant
            // is admissible only when a warm start supplied its frozen working
            // weight.
            let warm_started_non_minimum = warm_start_ref.is_some()
                && match &result {
                    Ok((res, _)) => {
                        !matches!(
                            res.status,
                            pirls::PirlsStatus::Converged
                                | pirls::PirlsStatus::StalledAtValidMinimum
                        )
                    }
                    Err(_) => false,
                };
            if warm_started_non_minimum {
                let problem_cold = pirls::PirlsProblem {
                    x: &self.x,
                    offset: self.offset.view(),
                    y: self.y,
                    priorweights: self.weights,
                    gaussian_fixed_cache: cache_handle.as_deref(),
                    glm_first_step_gram: None,
                };
                let penalty_cold = pirls::PenaltyConfig {
                    canonical_penalties: &self.canonical_penalties,
                    reparam_invariant: Some(&self.reparam_invariant),
                    p: self.p,
                    coefficient_lower_bounds: self.coefficient_lower_bounds.as_ref(),
                    linear_constraints_original: self.linear_constraints.as_ref(),
                };
                let cold = pirls::fit_model_for_fixed_rho_configured(
                    LogSmoothingParamsView::new(rho.view())?,
                    problem_cold,
                    penalty_cold,
                    &pirls_config,
                    None,
                    false,
                    cost_only_gaussian_rows.as_ref(),
                );
                let cold_reached_minimum = matches!(
                    &cold,
                    Ok((res, _)) if matches!(
                        res.status,
                        pirls::PirlsStatus::Converged
                            | pirls::PirlsStatus::StalledAtValidMinimum
                    )
                );
                if cold_reached_minimum {
                    log::debug!(
                        "[PIRLS] the warm-started inner solve did not reach a valid minimum \
                         and the cold retry did; taking the cold solve (#2519)"
                    );
                    cold
                } else {
                    result
                }
            } else {
                result
            }
        };

        if let Err(e) = &pirls_result {
            log::debug!("[GAM COST]   -> P-IRLS INNER LOOP FAILED. Error: {e:?}");
            // Keep the previous successful warm start even when a trial point
            // fails. Outer line search commonly probes unstable candidates and
            // then returns to nearby feasible rho values where the prior warm
            // beta remains the best initializer.
        }

        let (pirls_result, _) = pirls_result?; // Propagate error if it occurred
        let pirls_result = Arc::new(pirls_result);
        let resolved_likelihood_scale = pirls_result
            .likelihood
            .resolved_scale()
            .map_err(|error| EstimationError::InvalidInput(error.to_string()))?;
        // Capture the data-driven NB θ from the first converged λ-search solve
        // and freeze it for the rest of the search (#1082).
        if matches!(
            resolved_likelihood_scale,
            gam_problem::ResolvedLikelihoodScale::NegativeBinomial {
                estimated: true,
                ..
            }
        ) && self.frozen_negbin_theta.load(Ordering::Relaxed) == 0
            && matches!(
                pirls_result.status,
                pirls::PirlsStatus::Converged | pirls::PirlsStatus::StalledAtValidMinimum
            )
        {
            // #2363 (the #2361 class, negative-binomial instance): estimate θ
            // at this solve's CONVERGED η. The resolved scale was profiled from
            // the seed η before P-IRLS, so copying it here made the supposedly
            // fixed outer surface depend on whether the seed came from a cold
            // start or the persistent cache. This is one O(n) profile at an η
            // the accepted solve already produced, performed once per search;
            // θ remains frozen across every subsequent ρ evaluation.
            let theta = pirls::estimate_negbin_theta_from_eta(
                self.y,
                &pirls_result.final_eta.to_owned(),
                self.weights,
            )?;
            if !(theta.is_finite() && theta > 0.0) {
                return Err(EstimationError::InvalidInput(format!(
                    "converged-η negative-binomial freeze produced an invalid θ: {theta:?}"
                )));
            }
            self.frozen_negbin_theta
                .store(theta.to_bits(), Ordering::Relaxed);
            log::debug!(
                "[OUTER] negative-binomial λ-search θ frozen at {theta:.6e} (#1082/#2363, \
                 measured at the converged η); outer REML criterion now stationary in ρ"
            );
        }
        // Capture the data-driven Tweedie φ from the first converged
        // λ-search solve and freeze it for the rest of the search (#1477),
        // exactly as for the NB θ above.
        //
        // In the standard fit that first solve is the canonical anchor
        // `freeze_lambda_search_nuisance_at_canonical_anchor` (estimate/optimizer.rs)
        // runs at ρ = 0 before any warm start is attached, so the value captured
        // here is a function of (data, model spec) and not of whichever seed the
        // persistent cache donated (#2363). This branch remains the general
        // capture path for any caller that reaches the λ-search without it.
        if matches!(
            resolved_likelihood_scale,
            gam_problem::ResolvedLikelihoodScale::Tweedie {
                estimated: true,
                ..
            }
        ) && self.frozen_tweedie_phi.load(Ordering::Relaxed) == 0
            && matches!(
                pirls_result.status,
                pirls::PirlsStatus::Converged | pirls::PirlsStatus::StalledAtValidMinimum
            )
        {
            // #2363 (the #2361 class, Tweedie instance): estimate φ at this
            // solve's CONVERGED η, not at whatever value the inner solve
            // happened to leave on the resolved scale. The resolved value was
            // measured at the warm-start seed η, so it is warm-cache
            // path-dependent: a cold machine freezes the φ of a half-converged
            // mean (measured on the #2363 fixture: cold froze φ≈2.26 vs the
            // converged-η value) and the entire outer criterion inherits the
            // mis-specified dispersion. One O(n) Pearson evaluation at an η
            // the solve already produced — still captured once and held fixed
            // for every subsequent ρ, exactly as #1477 requires.
            let p = match reml_spec(&self.config.likelihood).response {
                ResponseFamily::Tweedie { p } => p,
                other => {
                    return Err(EstimationError::InvalidInput(format!(
                        "tweedie λ-search freeze reached with non-Tweedie response {other:?}"
                    )));
                }
            };
            // The frozen λ-search scale is the plug-in (edf-free) estimate:
            // charging the edf of the first solve's λ would tie the frozen
            // scale to one trial ρ. The reported fit re-estimates it on the
            // residual degrees of freedom n₊ − edf at the converged λ (#4075).
            let phi = pirls::estimate_tweedie_phi_from_eta(
                self.y,
                &pirls_result.final_eta.to_owned(),
                self.weights,
                p,
                0.0,
            )?;
            self.frozen_tweedie_phi
                .store(phi.to_bits(), Ordering::Relaxed);
            log::debug!(
                "[OUTER] tweedie λ-search φ frozen at {phi:.6e} (#1477/#2363, \
                 measured at the converged η); outer LAML criterion now stationary in ρ"
            );
        }
        // Capture the data-driven Gamma shape `k = 1/φ` from the first converged
        // λ-search solve and freeze it for the rest of the search
        // (#1074), exactly as for the NB θ and Tweedie φ above. The first solve
        // estimated `k` from the seed η via the converged-η Gamma-shape MLE (this
        // branch only runs when no frozen value exists yet), so the captured
        // value is the seed-fit `k` the estimated path would have used — we
        // simply stop letting it drift with each warm-start η (which makes both
        // the curvature `H = k·XᵀX + λS` and the data-fit `k·½D` jump with ρ and
        // rails λ to the over-smoothed corner) on subsequent outer evaluations.
        // Which solve is "first" is itself pinned by the canonical anchor at
        // ρ = 0 (#2363, see the Tweedie block above).
        if matches!(
            resolved_likelihood_scale,
            gam_problem::ResolvedLikelihoodScale::Gamma {
                estimated: true,
                ..
            }
        ) && self.frozen_gamma_shape.load(Ordering::Relaxed) == 0
            && matches!(
                pirls_result.status,
                pirls::PirlsStatus::Converged | pirls::PirlsStatus::StalledAtValidMinimum
            )
        {
            // Estimate the shape at this solve's CONVERGED η, not at whatever
            // value the inner solve happened to leave on `likelihood`. The
            // λ-search runs with `refine_dispersion_at_converged_eta = false`
            // (deliberately — re-profiling ν against each trial λ's residuals
            // would couple the scale to λ and reward over-smoothing), so on a
            // COLD start the resolved value is the shape measured at the
            // half-converged warm-start η, whose leftover spread in μ inflates
            // the Gamma deviance and biases ν DOWN by >2× (the same cold-start
            // contamination `loop_driver`'s converged-η refresh loop documents).
            // Freezing THAT value pins the entire outer criterion to a
            // mis-specified dispersion: measured on `y ~ s(x)`, n=800, true
            // ν=4, a warm cache froze ν=3.96 and converged while a cold one
            // froze ν=1.22 and ground to max_iter at |Pg|=16.5 (#2361).
            //
            // This is one O(n) shape evaluation at an η the solve has already
            // produced — no re-solve, and NOT a per-λ re-profile: the value is
            // still captured once and held fixed for every subsequent ρ, so
            // `F(ρ) = REML(ρ, ν_frozen)` stays stationary in ρ exactly as #1074
            // requires. It only makes the captured ν the ML shape at a
            // converged mean instead of at a half-converged one.
            // Plug-in (edf-free) frozen value, as for the Tweedie φ above.
            let shape = pirls::estimate_gamma_shape_from_eta(
                &pirls_result.likelihood.spec.link,
                self.y,
                &pirls_result.final_eta.to_owned(),
                self.weights,
                0.0,
            )?;
            self.frozen_gamma_shape
                .store(shape.to_bits(), Ordering::Relaxed);
            log::debug!(
                "[OUTER] gamma λ-search shape frozen at {shape:.6e} (#1074/#2361, \
                 measured at the converged η); outer REML criterion now stationary in ρ"
            );
        }
        // Capture the data-driven Beta precision `phi` from the first converged
        // λ-search solve and freeze it for the rest of the search
        // (#2369), exactly as for the NB θ / Tweedie φ / Gamma shape above.
        // Measure `phi` at this solve's CONVERGED η, not at whatever value the
        // per-solve moment lock left on `likelihood`: the λ-search runs with
        // `refine_dispersion_at_converged_eta = false`, so on a COLD start the
        // resolved value is the Pearson φ measured at the half-converged
        // warm-start η — at the null predictor (μ ≈ 0.5) the residuals capture
        // the full MARGINAL spread of y instead of its conditional spread, so
        // that φ is far too small (the #2369 sibling "frozen at the null
        // predictor" mean-attenuation bug). Freezing THAT value would pin the
        // whole outer criterion to a mis-specified dispersion. This is one O(n)
        // Pearson evaluation at an η the solve has already produced — no
        // re-solve, and NOT a per-λ re-profile: the value is captured once and
        // held fixed for every subsequent ρ, so `F(ρ) = REML(ρ, φ_frozen)` stays
        // stationary in ρ exactly as #2369 requires. The single final reported
        // fit still Pearson-refreshes φ at its own converged η. Which solve is
        // "first" is pinned by the canonical anchor at ρ = 0 (#2363, see the
        // Tweedie block above) — Beta is the family where letting the cache pick
        // it moved the reported criterion by 16%.
        if matches!(
            resolved_likelihood_scale,
            gam_problem::ResolvedLikelihoodScale::BetaPrecision {
                estimated: true,
                ..
            }
        ) && self.frozen_beta_phi.load(Ordering::Relaxed) == 0
            && matches!(
                pirls_result.status,
                pirls::PirlsStatus::Converged | pirls::PirlsStatus::StalledAtValidMinimum
            )
        {
            let phi = pirls::estimate_beta_phi_from_eta(
                self.y,
                &pirls_result.final_eta.to_owned(),
                self.weights,
            )?;
            if !(phi.is_finite() && phi > 0.0) {
                return Err(EstimationError::InvalidInput(format!(
                    "converged-η Beta precision freeze produced an invalid φ: {phi:?}"
                )));
            }
            self.frozen_beta_phi.store(phi.to_bits(), Ordering::Relaxed);
            log::debug!(
                "[OUTER] beta λ-search precision frozen at {phi:.6e} (#2369, \
                 measured at the converged η); outer REML criterion now stationary in ρ"
            );
        }
        // Capture the Gaussian (non-identity link) / inverse Gaussian dispersion
        // MLE at the first converged solve's η and hold it for the rest of the
        // search, exactly as the Tweedie φ above.
        if matches!(
            resolved_likelihood_scale,
            gam_problem::ResolvedLikelihoodScale::Dispersion {
                estimated: true,
                ..
            }
        ) && self.frozen_dispersion_phi.load(Ordering::Relaxed) == 0
            && matches!(
                pirls_result.status,
                pirls::PirlsStatus::Converged | pirls::PirlsStatus::StalledAtValidMinimum
            )
        {
            let spec = reml_spec(&self.config.likelihood);
            // Plug-in (edf-free) frozen value, as for the Tweedie φ above.
            let phi = pirls::estimate_dispersion_phi_from_eta(
                &spec.response,
                &spec.link,
                self.y,
                &pirls_result.final_eta.to_owned(),
                self.weights,
                0.0,
            )?;
            self.frozen_dispersion_phi
                .store(phi.to_bits(), Ordering::Relaxed);
            log::debug!(
                "[OUTER] dispersion λ-search φ frozen at {phi:.6e} (measured at the \
                 converged η); outer REML criterion now stationary in ρ"
            );
        }
        // Check the status returned by the P-IRLS routine.
        match pirls_result.status {
            pirls::PirlsStatus::Converged | pirls::PirlsStatus::StalledAtValidMinimum => {
                // Audit a claimed minimum before caching or evaluating it.
                // An unfinished solve belongs to the non-convergence arm
                // below: that arm records cap feedback and refuses this
                // trial. Checking its KKT residual first instead turns
                // ordinary trial non-convergence into a fatal constraint
                // error and prevents the outer search from recovering.
                self.enforce_constraint_kkt(pirls_result.as_ref())?;
                self.updatewarm_start_from(pirls_result.as_ref());
                self.record_warm_start_rho(rho);
                // Inner-PIRLS feedback signal for the adaptive cap
                // schedule: record actual iteration count and
                // converged flag.
                self.last_inner_iters
                    .store(pirls_result.iteration, Ordering::Relaxed);
                self.last_inner_converged.store(true, Ordering::Relaxed);
                // Persist the converged λ_LM so the next PIRLS call
                // at this surface can seed near the right damping.
                // Only stash finite-positive values; failure modes
                // (NaN, ≤0) fall through to the cold default.
                if pirls_result.final_lm_lambda.is_finite() && pirls_result.final_lm_lambda > 0.0 {
                    self.last_pirls_lm_lambda
                        .store(pirls_result.final_lm_lambda.to_bits(), Ordering::Relaxed);
                }
                self.store_persistent_warm_start();
                // Cache only if key is valid (not NaN).
                if use_cache
                    && cost_only_gaussian_rows.is_none()
                    && let Some(key) = key_opt
                {
                    self.cache_manager
                        .pirls_cache
                        .write()
                        .expect("PIRLS result cache lock poisoned")
                        .insert_with_provenance(
                            key,
                            Arc::new(pirls_result.compact_for_reml_cache()),
                            seed_independent_problem,
                        );
                }
                Ok((pirls_result, realised_rows))
            }
            pirls::PirlsStatus::Unstable => {
                // The fit was unstable. This is where we throw our specific, user-friendly error.
                // Pass the diagnostic info into the error
                Err(EstimationError::PerfectSeparationDetected {
                    iteration: pirls_result.iteration,
                    max_abs_eta: pirls_result.max_abs_eta,
                })
            }
            pirls::PirlsStatus::MaxIterationsReached
            | pirls::PirlsStatus::LmStepSearchExhausted => {
                let kind = match pirls_result.status {
                    pirls::PirlsStatus::LmStepSearchExhausted => "LM step search exhausted",
                    _ => "max iterations reached",
                };
                let configured_cap = self.config.max_iterations;
                log::debug!(
                    "P-IRLS could not certify a valid minimum: {kind} (gradient norm \
                     {:.3e}, iter {} of configured budget {})",
                    pirls_result.lastgradient_norm,
                    pirls_result.iteration,
                    configured_cap,
                );
                self.last_inner_iters
                    .store(pirls_result.iteration, Ordering::Relaxed);
                self.last_inner_converged.store(false, Ordering::Relaxed);
                // A failed solve says nothing useful about the
                // right damping for the next call; reset the LM
                // hint to "no signal" so the next solve cold-starts.
                self.last_pirls_lm_lambda.store(0, Ordering::Relaxed);
                Err(EstimationError::PirlsDidNotConverge {
                    iterations: pirls_result.iteration,
                    budget: configured_cap,
                    stop: kind.to_string(),
                    last_change: pirls_result.lastgradient_norm,
                })
            }
        }
    }
}

#[cfg(test)]
mod stateless_pirls_tests {
    use super::*;

    impl<'a> RemlState<'a> {
        /// Stateless inner P-IRLS fit at `rho`, for tests that need the
        /// converged mode at a fixed ρ without touching any cross-call state.
        ///
        /// This is [`execute_pirls_if_needed`] with every form of cross-call state
        /// removed: no PIRLS-cache lookup or insert, no warm-start I/O, no
        /// adaptive LM-lambda hint, no outer-cap reads and no feedback writes.
        /// The KKT certificate is still enforced on the converged mode. The
        /// math is bit-identical to the non-EFS branch of
        /// `execute_pirls_if_needed`.
        pub(crate) fn execute_pirls_stateless_for_test(
            &self,
            rho: &Array1<f64>,
        ) -> Result<Arc<PirlsResult>, EstimationError> {
            let mut pirls_config = self.config.as_pirls_config();
            pirls_config.link_kind = self.runtime_inverse_link();
            self.apply_lambda_search_freezes(&mut pirls_config.likelihood)?;

            // Gaussian + Identity outer REML reuses a precomputed XᵀWX and
            // XᵀW(y − offset) across every inner solve; for other families /
            // links this returns None and the inner solver falls back to the
            // streaming GEMM. Reading this cache is non-mutating (the cache
            // belongs to the surface, not to a particular outer iteration), so
            // it is safe to reuse here for parity with `execute_pirls_if_needed`.
            let cache_handle = self.gaussian_fixed_cache_if_eligible();
            let glm_first_step_handle = self.glm_first_step_gram();
            let problem = pirls::PirlsProblem {
                x: &self.x,
                offset: self.offset.view(),
                y: self.y,
                priorweights: self.weights,
                gaussian_fixed_cache: cache_handle.as_deref(),
                glm_first_step_gram: glm_first_step_handle.as_deref(),
            };
            let penalty = pirls::PenaltyConfig {
                canonical_penalties: &self.canonical_penalties,
                reparam_invariant: Some(&self.reparam_invariant),
                p: self.p,
                coefficient_lower_bounds: self.coefficient_lower_bounds.as_ref(),
                linear_constraints_original: self.linear_constraints.as_ref(),
            };

            let pirls_start = std::time::Instant::now();
            let result = pirls::fit_model_for_fixed_rho_configured(
                LogSmoothingParamsView::new(rho.view())?,
                problem,
                penalty,
                &pirls_config,
                // Cold start: no warm-start state is read.
                None,
                // Gamma scale refinement stays OFF (only the final reported fit
                // refines — see #678).
                false,
                None,
            );
            let pirls_elapsed = pirls_start.elapsed();
            let rho_text = rho
                .iter()
                .map(|v| format!("{v:.3}"))
                .collect::<Vec<_>>()
                .join(",");
            match result {
                Ok((ref res, ref wm)) => log::debug!(
                    "[STAGE] stateless pirls solve rho=[{rho_text}] iters={} status={:?} max_eta={:.1} elapsed={:.3}s",
                    wm.iterations,
                    res.status,
                    res.max_abs_eta,
                    pirls_elapsed.as_secs_f64(),
                ),
                Err(ref error) => log::debug!(
                    "[STAGE] stateless pirls solve rho=[{rho_text}] FAILED in {:.3}s: {error}",
                    pirls_elapsed.as_secs_f64(),
                ),
            }
            let (pirls_result, _) = result?;
            let pirls_result = Arc::new(pirls_result);

            // Enforce KKT on the converged mode.
            self.enforce_constraint_kkt(pirls_result.as_ref())?;

            match pirls_result.status {
                pirls::PirlsStatus::Converged | pirls::PirlsStatus::StalledAtValidMinimum => {
                    Ok(pirls_result)
                }
                pirls::PirlsStatus::Unstable => Err(EstimationError::PerfectSeparationDetected {
                    iteration: pirls_result.iteration,
                    max_abs_eta: pirls_result.max_abs_eta,
                }),
                pirls::PirlsStatus::MaxIterationsReached
                | pirls::PirlsStatus::LmStepSearchExhausted => {
                    // The stateless solve runs under the configured budget
                    // (no scheduled cap), so that is the budget reported.
                    Err(EstimationError::PirlsDidNotConverge {
                        iterations: pirls_result.iteration,
                        budget: self.config.max_iterations,
                        stop: format!("{:?}", pirls_result.status),
                        last_change: pirls_result.lastgradient_norm,
                    })
                }
            }
        }
    }
}

/// Pin an estimated likelihood-scale nuisance parameter to the value frozen for
/// the lambda search, then re-resolve the scale so an invalid freeze fails here
/// rather than inside PIRLS.
///
/// The negative-binomial theta, Tweedie phi, Gamma shape and Beta precision
/// freezes are one procedure over four fields, and both PIRLS entry points run
/// it. Seven copies of the body is what let them drift; this is the single one.
fn apply_frozen_search_scale(
    likelihood: &mut GlmLikelihoodSpec,
    estimated: bool,
    frozen_bits: u64,
    label: &str,
    freeze: impl FnOnce(GlmLikelihoodSpec, f64) -> GlmLikelihoodSpec,
) -> Result<(), EstimationError> {
    if !estimated || frozen_bits == 0 {
        return Ok(());
    }
    let value = f64::from_bits(frozen_bits);
    if !(value.is_finite() && value > 0.0) {
        return Err(EstimationError::InvalidInput(format!(
            "{label} is invalid: {value:?}"
        )));
    }
    *likelihood = freeze(likelihood.clone(), value);
    likelihood
        .resolved_scale()
        .map_err(|error| EstimationError::InvalidInput(error.to_string()))?;
    Ok(())
}

/// The LM damping the previous successful PIRLS solve at this surface ended
/// on, as the `initial_lm_lambda` warm start for the next one.
///
/// Returns `None` for a non-finite or non-positive `cached_lambda`, and when
/// the caller has not recorded feedback yet (`last_iters == 0` AND
/// `!last_converged`, the sentinel `clear_warm_start_adaptive_signals`
/// writes): PIRLS then starts undamped. Otherwise the value passes through
/// unchanged; PIRLS clamps it into the damping window the arithmetic resolves
/// (`loop_guard::MADSEN_DAMPING_FLOOR ..= MADSEN_DAMPING_CAP`).
pub(crate) fn lm_lambda_warm_start_hint(
    cached_lambda: f64,
    last_iters: usize,
    last_converged: bool,
) -> Option<f64> {
    if !cached_lambda.is_finite() || cached_lambda <= 0.0 {
        return None;
    }
    if last_iters == 0 && !last_converged {
        return None;
    }
    Some(cached_lambda)
}

#[cfg(test)]
mod tests_single_fidelity_inner_solve_3536 {
    use super::super::super::RemlConfig;
    use super::super::super::tests::{binomial_logit_glm_spec, build_logit_state};
    use super::BundleRows;
    use super::INNER_KKT_REML_DIVISOR;
    use ndarray::{Array1, array};
    use std::sync::atomic::Ordering;

    /// #3536: a value probe and a gradient request at one rho are answered by
    /// ONE inner mode, solved once, at the outer-derivative tolerance
    /// `min(pirls_tol, reml_tol / INNER_KKT_REML_DIVISOR)`. There is no
    /// outer-driven iteration cap or looser mid-search tolerance that could
    /// make the gradient describe a different inner mode than the value.
    #[test]
    fn value_and_gradient_share_one_inner_mode_at_the_outer_derivative_tolerance() {
        let y = array![0.0, 1.0, 1.0, 0.0, 0.0, 1.0];
        let w = Array1::<f64>::ones(y.len());
        let x = array![
            [1.0, -1.0, 0.2],
            [1.0, -0.5, -0.4],
            [1.0, 0.0, 0.7],
            [1.0, 0.4, -0.3],
            [1.0, 0.9, 0.1],
            [1.0, 1.3, -0.6],
        ];
        let s0 = array![[0.0, 0.0, 0.0], [0.0, 1.1, 0.15], [0.0, 0.15, 0.8],];
        let rho = array![0.0];
        // A loose outer tolerance, so the derivative-budget tightening is the
        // binding term rather than the inner floor.
        let cfg = RemlConfig::external(binomial_logit_glm_spec(), 1e-4, false);
        let state = build_logit_state(&y, &w, &x, &s0, &cfg);

        state
            .compute_outer_eval_with_order(&rho, crate::rho_optimizer::OuterEvalOrder::Value)
            .expect("value probe should succeed");
        let value_mode = state
            .execute_pirls_if_needed(&rho, BundleRows::Observed)
            .expect("value mode is cached")
            .0;

        let expected_tol = cfg
            .pirls_convergence_tolerance
            .min(cfg.reml_convergence_tolerance / INNER_KKT_REML_DIVISOR);
        assert_eq!(
            value_mode.final_kkt_tolerance,
            Some(expected_tol),
            "the value probe's inner solve must be certified at the outer-derivative tolerance"
        );

        // A fresh solve records its iteration count; a cache answer does not.
        let untouched = usize::MAX;
        state.last_inner_iters.store(untouched, Ordering::Relaxed);
        state
            .compute_outer_eval_with_order(
                &rho,
                crate::rho_optimizer::OuterEvalOrder::ValueAndGradient,
            )
            .expect("gradient request should succeed");
        let gradient_mode = state
            .execute_pirls_if_needed(&rho, BundleRows::Observed)
            .expect("gradient mode is cached")
            .0;
        assert_eq!(
            state.last_inner_iters.load(Ordering::Relaxed),
            untouched,
            "the gradient request re-ran P-IRLS instead of reusing the value probe's mode"
        );
        assert_eq!(
            gradient_mode.beta_transformed.as_ref(),
            value_mode.beta_transformed.as_ref()
        );
    }
}

#[cfg(test)]
#[path = "sparse_refusal_tests.rs"]
mod sparse_refusal_tests;
