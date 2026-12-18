use super::*;

use gam_terms::construction::PenaltyFrame;

impl<'a> RemlState<'a> {
    /// The criterion `V(ρ)` that the outer search minimizes over `ρ = log λ`, at the mode `β̂(ρ)`:
    ///
    /// ```text
    /// Gaussian   V = (ν/2) log D_p     + ½ log|H| − ½ log|S|₊ + const
    /// any other  V = −ℓ(β̂) + ½ β̂ᵀSβ̂ + ½ log|H| − ½ log|S|₊ + const
    /// ```
    ///
    /// with `S = Σ_k λ_k S_k`, `H = −∇²ℓ(β̂) + S` and the penalized deviance `D_p`. The Gaussian
    /// one is the restricted likelihood (Wood 2011, eq. 4) with its dispersion `φ̂ = D_p/ν` put in.
    ///
    /// With `A_k = λ_k S_k`, the working weight `w(η)` and `u_k = X ∂_kβ̂`, the derivatives are
    ///
    /// ```text
    /// ∂_kβ̂   = −H⁻¹ A_k β̂
    /// H ∂_kℓβ̂ = −(H_ℓ ∂_kβ̂ + A_k ∂_ℓβ̂ + δ_kℓ A_k β̂)
    /// H_k    = A_k + Xᵀ diag(w′ ⊙ u_k) X
    /// H_kℓ   = δ_kℓ A_k + Xᵀ diag(w″ ⊙ u_k ⊙ u_ℓ + w′ ⊙ u_kℓ) X
    /// ∂_kV   = ½ β̂ᵀA_kβ̂ + ½ tr(H⁻¹H_k) − ½ ∂_k log|S|₊
    /// ∂_kℓV  = ½ δ_kℓ β̂ᵀA_kβ̂ − ∂_ℓβ̂ᵀ H ∂_kβ̂
    ///          + ½ tr(H⁻¹H_kℓ) − ½ tr(H⁻¹H_k H⁻¹H_ℓ) − ½ ∂_kℓ log|S|₊
    /// ```
    ///
    /// The motion of the mode drops out of the penalized likelihood, which is stationary there, but
    /// not out of `H`, whose weights move with `β̂`. In a Gaussian fit they do not, and
    /// `H_k = A_k`; its first terms are divided by `φ̂`.
    ///
    /// Value and derivatives read the same `H` and `S`, or the search would follow the slope of
    /// another function.
    pub(crate) fn compute_cost(&self, p: &Array1<f64>) -> Result<f64, EstimationError> {
        self.compute_cost_with_ext_count(p, 0)
    }

    /// A key for each ρ-coordinate, listed in the formula's order but not depending on it. The
    /// search sorts its coordinates by these, so that a fit does not depend on the order in which
    /// the terms or the margins of a tensor were written (#1538, #1539).
    ///
    /// A key joins the structure of the penalty
    /// ([`super::reml_outer_engine::PenaltyCoordinate::canonical_structural_key`]), which tells the
    /// range of a smooth from its null space, and the gradient's entry at `ρ = 0`, which tells two
    /// smooths on the same basis apart.
    ///
    /// `None` where the counts disagree or that gradient cannot be computed. The coordinates then
    /// keep their order.
    pub(crate) fn canonical_rho_keys(&self, expected_rho_dim: usize) -> Option<Vec<u64>> {
        use std::hash::{Hash, Hasher};
        let coords = self.build_penalty_coords();
        if coords.len() != expected_rho_dim || expected_rho_dim == 0 {
            return None;
        }
        // `ρ = 0` is the same point in every order of the terms.
        let reference = ndarray::Array1::<f64>::zeros(expected_rho_dim);
        let grad = self.compute_gradient(&reference).ok()?;
        if grad.len() != expected_rho_dim || !grad.iter().all(|v| v.is_finite()) {
            return None;
        }
        // Quantize the data signature to a coarse relative grid so floating
        // round-off cannot split two coordinates that are genuinely identical.
        let quant = |v: f64| -> i64 {
            if v.is_finite() {
                (v * 1.0e6).round() as i64
            } else {
                0
            }
        };
        Some(
            coords
                .iter()
                .enumerate()
                .map(|(i, c)| {
                    let mut hasher = std::collections::hash_map::DefaultHasher::new();
                    c.canonical_structural_key().hash(&mut hasher);
                    quant(grad[i]).hash(&mut hasher);
                    hasher.finish()
                })
                .collect(),
        )
    }

    pub(crate) fn compute_cost_with_ext_count(
        &self,
        p: &Array1<f64>,
        synthetic_ext_count: usize,
    ) -> Result<f64, EstimationError> {
        self.compute_cost_charging(p, synthetic_ext_count)
    }

    fn compute_cost_charging(
        &self,
        p: &Array1<f64>,
        synthetic_ext_count: usize,
    ) -> Result<f64, EstimationError> {
        let cost_call_idx = {
            let mut calls = self
                .arena
                .cost_eval_count
                .write()
                .expect("cost-eval counter lock is never held across a panic");
            *calls += 1;
            *calls
        };
        let t_eval_start = std::time::Instant::now();
        {
            let prefix: Vec<String> = p.iter().take(4).map(|v| format!("{:.3}", v)).collect();
            log::trace!(
                "[REML] eval#{} begin cost-only | rho[..4]=[{}] | k={}",
                cost_call_idx,
                prefix.join(","),
                p.len()
            );
        }
        let rho_key = self.rhokey_sanitized(p);
        if let Some(eval) = self.cached_outer_eval_at(p, &rho_key)? {
            log::trace!(
                "[REML] eval#{} cache hit | cost {:.6e} | elapsed {:.1}ms",
                cost_call_idx,
                eval.cost,
                t_eval_start.elapsed().as_secs_f64() * 1000.0
            );
            return Ok(eval.cost);
        }
        // The prior costs `O(K)` and needs no solve. Outside its support it is `+∞`, and so is the
        // sum, whatever the rest is: the solve is saved (#778).
        let prior_cost = self.evaluate_configured_rho_prior(p).cost;
        if !prior_cost.is_finite() {
            log::trace!(
                "[REML] eval#{} prior short-circuit | prior_cost {:.6e} | rejecting step \
                 without inner solve | elapsed {:.1}ms",
                cost_call_idx,
                prior_cost,
                t_eval_start.elapsed().as_secs_f64() * 1000.0
            );
            // Out-of-support ρ saturates the prior to `+∞` (never `−∞`/`NaN`,
            // since the configured prior's Saturate policy folds to `+∞`).
            return Ok(f64::INFINITY);
        }
        let t_pirls = std::time::Instant::now();
        // A point whose inner solve is refused leaves as that refusal: the search reads
        // from its variant whether another rho can do better, and the reason gets out.
        let bundle = self
            .obtain_outer_eval_bundle(p)
            .inspect_err(|_| self.cache_manager.invalidate_eval_bundle())?;
        let pirls_ms = t_pirls.elapsed().as_secs_f64() * 1000.0;
        // The backend's name does not say which route led to it nor whether a density was measured,
        // so its basis is logged beside it (#2465).
        log::trace!(
            "[REML] eval#{} pirls done | elapsed {:.1}ms | backend {:?} | {}",
            cost_call_idx,
            pirls_ms,
            bundle.backend_kind(),
            bundle.geometry.basis()
        );
        if bundle.backend_kind() != GeometryBackendKind::SparseExactSpd {
            // Validation and diagnostics (before delegating to unified evaluator).
            let pirls_result = bundle.pirls_result.as_ref();

            if !p.is_empty() {
                let k_lambda = p.len();
                let k_r = pirls_result.reparam_result.canonical_transformed.len();
                let k_d = pirls_result.reparam_result.det1.len();
                if !(k_lambda == k_r && k_r == k_d) {
                    return Err(EstimationError::LayoutError(format!(
                        "Penalty dimension mismatch: lambdas={}, R={}, det1={}",
                        k_lambda, k_r, k_d
                    )));
                }
                if self.nullspace_dims.len() != k_lambda {
                    return Err(EstimationError::LayoutError(format!(
                        "Nullspace dimension mismatch: expected {} entries, got {}",
                        k_lambda,
                        self.nullspace_dims.len()
                    )));
                }
            }

            // At converged modes only: an unfinished one often has an indefinite Hessian, which
            // says nothing.
            let want_hot_diag = !pirls_result.status.is_failed_max_iterations()
                && self.should_compute_hot_diagnostics(cost_call_idx);
            if want_hot_diag {
                // Eigenvalue diagnostics require dense; only pay the cost when
                // hot diagnostics are requested.
                let pht_dense = pirls_result.penalized_hessian_transformed.to_dense();
                if let Ok((eigs, _)) = pht_dense.eigh(Side::Lower)
                    && let Some(min_eig) = eigs.iter().cloned().reduce(f64::min)
                {
                    if gam_problem::diagnostics::should_emit_h_min_eig_diag(min_eig) {
                        log::trace!(
                            "[Diag] H min_eig={:.3e}",
                            min_eig
                        );
                    }
                    if min_eig <= 0.0 {
                        log::debug!(
                            "Penalized Hessian not PD (min eig <= 0)."
                        );
                    }
                    // An eigenvalue inside the eigensolver's own rounding band
                    // `p·ε·‖H‖₂` cannot be told apart from zero.
                    let spectral_scale = eigs.iter().fold(0.0_f64, |acc, e| acc.max(e.abs()));
                    let resolvable_floor = eigs.len() as f64 * f64::EPSILON * spectral_scale;
                    if !min_eig.is_finite() || min_eig <= resolvable_floor {
                        let condition_number = symmetric_spectrum_condition_number(&pht_dense);
                        log::debug!(
                            "Penalized Hessian extremely ill-conditioned (cond={:.3e}); continuing.",
                            condition_number
                        );
                    }
                }
            }
        }
        // Delegate to the unified evaluator for the actual formula computation.
        // This ensures cost and gradient share the exact same formula.
        let t_assemble = std::time::Instant::now();
        let result = if synthetic_ext_count == 0 {
            self.evaluate_unified(p, &bundle, super::reml_outer_engine::EvalMode::ValueOnly)?
        } else {
            self.evaluate_unified_value_only_with_synthetic_ext_count(
                p,
                &bundle,
                synthetic_ext_count,
            )?
        };
        let cost = result.cost;
        log::trace!(
            "[REML] eval#{} cost {:.6e} | assemble {:.1}ms | total {:.1}ms",
            cost_call_idx,
            cost,
            t_assemble.elapsed().as_secs_f64() * 1000.0,
            t_eval_start.elapsed().as_secs_f64() * 1000.0
        );
        Ok(cost)
    }

    /// Build the dispersion handling, derivative provider and log-likelihood every
    /// assembly shares.
    pub(crate) fn build_derivative_context(
        &self,
        pirls_result: &PirlsResult,
        laplace: Option<&Arc<super::firth_laplace::FirthLaplace>>,
    ) -> Result<DerivativeContext, EstimationError> {
        use super::reml_outer_engine::{
            DispersionHandling, GaussianDerivatives, ModeResponseRhsCorrectionFn,
            SinglePredictorGlmDerivatives,
        };

        let is_gaussian_identity = reml_is_gaussian_identity(&pirls_result.likelihood);

        // Dispersion and derivative provider depend on family.
        let (dispersion, deriv_provider): (
            _,
            Arc<dyn super::reml_outer_engine::HessianDerivativeProvider>,
        ) = if is_gaussian_identity {
            (
                DispersionHandling::ProfiledGaussian,
                Arc::new(GaussianDerivatives),
            )
        } else {
            let (_, c_array, d_array) = self.hessian_surface_arrays(pirls_result)?;
            (
                DispersionHandling::Fixed {
                    phi: reml_fixed_glm_dispersion(&pirls_result.likelihood)?,
                    include_logdet_h: true,
                    include_logdet_s: true,
                },
                Arc::new(SinglePredictorGlmDerivatives {
                    c_array,
                    d_array: Some(d_array),
                    x_transformed: self.x().clone(),
                    mode_response_rhs: laplace.cloned().map(|laplace| -> ModeResponseRhsCorrectionFn {
                        Arc::new(move |ext_i, ext_j, v_i, v_j| {
                            laplace.mode_response_rhs(ext_i, ext_j, v_i, v_j)
                        })
                    }),
                }),
            )
        };

        // Without its constants the log-likelihood is `−½·deviance`. `finalmu` can't be used here:
        // it is a placeholder in a fit solved from its products.
        let log_likelihood = if is_gaussian_identity {
            -0.5 * pirls_result.deviance
        } else {
            crate::pirls::calculate_loglikelihood_omitting_constants_from_eta(
                self.y,
                &pirls_result.final_eta.to_owned(),
                &pirls_result.likelihood,
                &self.runtime_inverse_link(),
                self.weights,
            )? + self.scale_log_normalizer(&pirls_result.likelihood)?
        };

        Ok(DerivativeContext {
            deriv_provider,
            dispersion,
            log_likelihood,
        })
    }

    /// `W` and its first four `η`-derivatives at the mode of a Bernoulli fit.
    fn observed_weight_jets(
        &self,
        pirls_result: &PirlsResult,
    ) -> Result<super::firth_laplace::ObservedWeightJets, EstimationError> {
        let likelihood = &pirls_result.likelihood;
        if !matches!(reml_spec(likelihood).response, ResponseFamily::Binomial) {
            crate::bail_invalid_estim!("the Jeffreys term is defined for Bernoulli responses only");
        }
        let (w, c, d) = self.hessian_surface_arrays(pirls_result)?;
        let link = self.runtime_inverse_link();
        let phi = reml_fixed_glm_dispersion(likelihood)?;
        let eta = &pirls_result.final_eta;
        let rows = crate::pirls::par_certified_rows(eta.len(), |row| {
            let [_, _, _, e, f] = crate::pirls::bernoulli_observed_information_jet(
                &link,
                eta[row],
                self.y[row],
                phi,
                self.weights[row],
            )?;
            for (quantity, value) in [("d3W/deta3", e), ("d4W/deta4", f)] {
                if !value.is_finite() {
                    return Err(EstimationError::PirlsRowGeometryUnrepresentable {
                        row,
                        quantity,
                        eta: eta[row],
                        value,
                    });
                }
            }
            Ok((e, f))
        })?;
        let (e, f): (Vec<f64>, Vec<f64>) = rows.into_iter().unzip();
        Ok(super::firth_laplace::ObservedWeightJets { w, c, d, e: e.into(), f: f.into() })
    }

    // ═══════════════════════════════════════════════════════════════════════════
    //  Unified inner-solution assembly
    // ═══════════════════════════════════════════════════════════════════════════

    /// Build penalty coordinates from canonical penalties.
    pub(crate) fn build_penalty_coords(&self) -> Vec<super::reml_outer_engine::PenaltyCoordinate> {
        self.canonical_penalties
            .iter()
            .map(|cp| cp.to_penalty_coordinate())
            .collect()
    }

    /// The constraints and the gradient that the constrained Laplace term reads (gam#2765), in the
    /// original basis.
    ///
    /// At a constrained mode `∇F(β̂) = A_actᵀμ` up to the certified residual, and
    /// [`PirlsResult::penalized_gradient_transformed`] is that vector, `Sβ̂ − ∇ℓ(β̂)`. Under Firth
    /// bias reduction it contains the Jeffreys score, and is still the gradient of the inner
    /// objective.
    ///
    /// All rows are read and not the active ones. The face's determinant `½log|ZᵀMZ|` is taken over
    /// a space whose dimension changes with the active set, so the criterion would jump at every
    /// change of face, while `L = ½ln|M| + C` names no active set (gam#3234).
    ///
    /// With a profiled dispersion the term describes the posterior at `φ̂`, which it reads through
    /// the same [`profiled_gaussian_scale`] as the criterion's own `½ν·log(2πφ̂)` (gam#3234).
    ///
    /// `None` exactly where [`Self::prices_constrained_laplace`] says that the term does not belong
    /// here. A gradient that is not finite or has the wrong length is an error: a term that is
    /// silently missing is such a jump.
    fn standard_cone_normalizer_input(
        &self,
        pirls_result: &PirlsResult,
        ctx: &DerivativeContext,
        nullspace_dim: f64,
    ) -> Result<
        Option<std::sync::Arc<super::reml_outer_engine::ConeNormalizerInput>>,
        EstimationError,
    > {
        if !self.prices_constrained_laplace(pirls_result) {
            return Ok(None);
        }
        let lin = pirls_result
            .linear_constraints_transformed
            .as_ref()
            .ok_or_else(|| {
                EstimationError::InvalidInput(
                    "the constrained Laplace term was selected for a fit that declares no linear \
                     inequality rows (gam#2765)"
                        .to_string(),
                )
            })?;
        let gradient = &pirls_result.penalized_gradient_transformed;
        if gradient.len() != lin.a.ncols() || gradient.iter().any(|value| !value.is_finite()) {
            crate::bail_invalid_estim!(
                "the constrained Laplace term reads the inner KKT gradient over {} coefficients; \
                 the converged penalized gradient has {} entries and {} of them are non-finite \
                 (gam#2765)",
                lin.a.ncols(),
                gradient.len(),
                gradient.iter().filter(|value| !value.is_finite()).count()
            );
        }
        let profiled_scale = match ctx.dispersion {
            super::reml_outer_engine::DispersionHandling::ProfiledGaussian => Some(
                super::reml_outer_engine::profiled_gaussian_scale(
                    ctx.log_likelihood,
                    pirls_result.stable_penalty_term,
                    self.positive_weight_observation_count(),
                    nullspace_dim,
                    self.gaussian_dp_floor_scale(),
                )
                .map_err(EstimationError::InvalidInput)?
                .scale,
            ),
            super::reml_outer_engine::DispersionHandling::Fixed { .. } => None,
        };
        Ok(Some(std::sync::Arc::new(
            super::reml_outer_engine::ConeNormalizerInput {
                rows: Self::rows_in_original_basis(pirls_result, &lin.a),
                bounds: lin.b.clone(),
                gradient: Self::vector_in_original_basis(pirls_result, gradient),
                // On the standard route `A` and `b` are the fit's own
                // `PirlsResult::linear_constraints_transformed`, fixed for the fit, so no outer
                // coordinate moves them (gam#3171).
                constraint_motion: None,
                profiled_scale,
            },
        )))
    }

    /// The residual `r = ∇_β L_pen(β̂)` of the accepted mode, for the correction `Ṽ = V − ½·rᵀH⁻¹r`
    /// on paths where the design moves (ψ, anisotropy, flexible links).
    ///
    /// The correction is the exact second-order value and gradient at the refined mode `β̂ − H⁻¹r`,
    /// and vanishes with `r`. No tolerance switches it off: that would present a point that is not
    /// stationary as one that is (gam#2062).
    ///
    /// `None`, which claims an exact mode:
    /// - under Firth, whose penalized Hessian has reduced rank (gam#1821);
    /// - at a constrained mode, whose vector is `A_actᵀμ + r`, so that the multiplier would be
    ///   charged as a residual (gam#2765);
    /// - where the stored residual is empty or not finite.
    fn inner_kkt_residual_original_basis(
        &self,
        pirls_result: &PirlsResult,
    ) -> Option<crate::model_types::ProjectedKktResidual> {
        let residual = &pirls_result.penalized_gradient_transformed;
        if reml_robust_jeffreys_link(&self.config).is_some()
            || self.prices_constrained_laplace(pirls_result)
            || residual.is_empty()
            || residual.iter().any(|value| !value.is_finite())
        {
            return None;
        }
        // No direction was removed, so the free subspace is the whole space.
        let free_rank = residual.len();
        Some(
            crate::model_types::ProjectedKktResidual::from_active_projected(
                Self::vector_in_original_basis(pirls_result, residual),
            )
            .with_free_rank(free_rank),
        )
    }

    /// The inner residual an assembly hands to the evaluator (#2954). With `populate` the evaluator
    /// corrects for it. Without, the assembly claims an exact mode, and the value is the criterion
    /// at `β̂`. An armed certificate gets the residual in both cases, so that its band can charge
    /// the error the mode leaves in `V`.
    fn presented_inner_kkt_residual(
        &self,
        residual: Option<crate::model_types::ProjectedKktResidual>,
        populate: bool,
    ) -> Option<crate::model_types::ProjectedKktResidual> {
        if let Some(residual) = residual.as_ref() {
            let source = if self.gaussian_fixed_cache_eligible() {
                crate::estimate::outer_eval_capture::InnerResidualSource::NormalEquations
            } else {
                crate::estimate::outer_eval_capture::InnerResidualSource::InnerGradient
            };
            crate::estimate::outer_eval_capture::stash_certificate_band_residual(
                residual.clone(),
                source,
            );
        }
        residual.filter(|_| populate)
    }

    pub(crate) fn finish_assembly(
        &self,
        pirls_result: &PirlsResult,
        ctx: DerivativeContext,
        hessian_op: std::sync::Arc<dyn super::reml_outer_engine::HessianFactorization>,
        beta: Array1<f64>,
        penalty_logdet: super::reml_outer_engine::PenaltyLogdetDerivs,
        penalty_rank: usize,
        nullspace_dim: f64,
        inner_kkt_residual: Option<crate::model_types::ProjectedKktResidual>,
        cone_normalizer: Option<std::sync::Arc<super::reml_outer_engine::ConeNormalizerInput>>,
    ) -> Result<super::assembly::InnerAssembly<'static>, EstimationError> {
        // Null-split consistency (#2454). The reparameterization splits the
        // coefficient space into a λ-invariant penalized subspace and its
        // complement, and rebuilds the penalty the criterion applies as
        // `S̃(λ) = E(λ)ᵀE(λ)` on the penalized subspace alone. The inner solve,
        // `H`, `log|S|₊` and the value all use `S̃`, so each coordinate is
        // projected onto that subspace: then `Σ_k λ_k S̃_k = S̃` and, the
        // projection being λ-invariant, `∂S̃/∂ρ_k = λ_k S̃_k` exactly.
        let null_split = pirls_result.reparam_result.null_split();
        let penalty_coords = self
            .build_penalty_coords()
            .iter()
            .map(|coord| null_split.project_coordinate(coord, PenaltyFrame::Original))
            .collect();
        if crate::estimate::outer_eval_capture::rho_outer_audit_enabled() {
            let reparam = &pirls_result.reparam_result;
            // The sparse-native solve has no `Qs`: its two frames coincide.
            let rotated = if reparam.qs.dim() == (beta.len(), beta.len()) {
                reparam.qs.t().dot(&beta)
            } else {
                beta.clone()
            };
            let declared_null = &reparam.u_truncated;
            crate::estimate::outer_eval_capture::record_rho_penalty_frame(
                crate::estimate::outer_eval_capture::PenaltyFrameAudit {
                    e_rows: reparam.e_transformed.nrows(),
                    null_dim: declared_null.ncols(),
                    beta_null_energy: if declared_null.nrows() == rotated.len() {
                        declared_null.t().dot(&rotated).mapv(|part| part * part).sum()
                    } else {
                        f64::NAN
                    },
                    // The rank of `log|S(λ)|₊` itself. `beta.len() − nullspace_dim` would mix a
                    // null space measured on `H` with a length from another frame: it once said 10
                    // where the criterion charged 9 (gam#2454).
                    penalty_logdet_rank: penalty_rank,
                    penalty_logdet_value: penalty_logdet.value,
                },
            );
        }
        Ok(super::assembly::InnerAssembly {
            // The dense builder sets it for a Firth fit and for one with a learned link, which
            // price their log-determinant on another curvature than their inner solve's.
            mode_response_op: None,
            log_likelihood: ctx.log_likelihood,
            penalty_quadratic: pirls_result.stable_penalty_term,
            beta,
            // The rows with positive weight. A row of weight 0 adds nothing to any product or to
            // the deviance. If it counted in the denominator `n − M_p`, φ̂ would come out too
            // small, λ would move and every interval would be too narrow (#584). mgcv leaves such
            // rows out as well.
            n_observations: self.positive_weight_observation_count(),
            hessian_op,
            penalty_coords,
            penalty_logdet,
            dispersion: ctx.dispersion,
            rho_curvature_scale: 1.0,
            // `log|H|₊`, its traces and the `H⁺` solves are projections of the one
            // operator above, exact on H's identified subspace (#901, #2901 V22).
            hessian_logdet_correction: 0.0,
            penalty_subspace_trace: None,
            free_curvature: None,
            deriv_provider: Some(ctx.deriv_provider),
            firth: None,
            nullspace_dim: Some(nullspace_dim),
            ext_coords: Vec::new(),
            ext_coord_pair_fn: None,
            rho_ext_pair_fn: None,
            fixed_drift_deriv: None,
            contracted_psi_second_order: None,
            kkt_residual: inner_kkt_residual,
            // The mode response of a constrained mode lives in the tangent of the active face.
            // The unified evaluator builds that response from this block and reads the same
            // geometry for the motion `ġ = M_true β̂̇ + ∂_θ∇F` of the gradient the constrained
            // Laplace term prices (gam#2765).
            active_constraints: cone_normalizer.as_ref().and_then(|_| {
                let lin = pirls_result.linear_constraints_transformed.as_ref()?;
                let face =
                    crate::active_set::active_face(pirls_result.beta_transformed.as_ref(), lin)?;
                if face.active_idx.is_empty() {
                    return None;
                }
                Some(std::sync::Arc::new(
                    crate::model_types::ActiveLinearConstraintBlock {
                        a: Self::rows_in_original_basis(pirls_result, &face.a_active),
                        sources: None,
                    },
                ))
            }),
            cone_normalizer,
        })
    }

    /// Build an `InnerAssembly` using the sparse-exact backend.
    ///
    /// Shared ingredient builder for all sparse Cholesky evaluation paths.
    pub(crate) fn build_sparse_assembly(
        &self,
        rho: &Array1<f64>,
        bundle: &EvalShared,
        mode: super::reml_outer_engine::EvalMode,
        populate_inner_kkt: bool,
    ) -> Result<super::assembly::InnerAssembly<'static>, EstimationError> {
        use super::reml_outer_engine::{
            HessianFactorization, PenaltyLogdetDerivs, SparseCholeskyOperator,
        };
        let sparse = bundle.sparse_exact.as_ref().ok_or_else(|| {
            EstimationError::InvalidInput("missing sparse exact evaluation payload".to_string())
        })?;
        let pirls_result = bundle.pirls_result.as_ref();

        let beta = self.sparse_exact_beta_original(pirls_result);
        let p_dim = beta.len();
        let hessian_op: std::sync::Arc<dyn HessianFactorization> = {
            let mut op = SparseCholeskyOperator::new(sparse.factor.clone(), sparse.logdet_h, p_dim);
            if let Some(ref taka) = sparse.takahashi {
                op = op.with_takahashi(taka.clone());
            }
            op = op.with_hessian(sparse.hessian.clone());
            std::sync::Arc::new(op)
        };

        log::trace!(
            "SparseCholeskyOperator: dim={}, active_rank={}",
            hessian_op.dim(),
            hessian_op.active_rank()
        );

        let nullspace_dim = p_dim.saturating_sub(sparse.penalty_rank) as f64;
        let det2 = if mode == super::reml_outer_engine::EvalMode::ValueGradientHessian {
            let lambdas =
                Array1::from_vec(gam_problem::checked_exp_log_strengths(rho.iter().copied())?);
            let (_, det2) =
                self.structural_penalty_logdet_derivatives_block_local(&lambdas, bundle)?;
            Some(det2)
        } else {
            None
        };
        let penalty_logdet = PenaltyLogdetDerivs {
            value: sparse.logdet_s_pos,
            value_error: sparse.logdet_s_error,
            first: sparse.det1_values.as_ref().clone(),
            second: det2,
        };

        // Firth fits take the dense builder.
        let ctx = self.build_derivative_context(pirls_result, None)?;
        // `log|H|` of the sparse `H = XᵀWX + S_λ` comes from its Cholesky factor, without a ridge
        // (#2901) and without a floor for small eigenvalues. An `H` without a factor is refused
        // with `HessianNotPositiveDefinite`, and the Gershgorin bound only describes it (#2657).
        //
        // β, `H` and the residual are in the original basis here. Sparse fits have no constraints.
        let presented = populate_inner_kkt
            || crate::estimate::outer_eval_capture::certificate_parts_capture_enabled();
        let inner_kkt_residual = if presented {
            self.inner_kkt_residual_original_basis(pirls_result)
        } else {
            None
        };
        let inner_kkt_residual =
            self.presented_inner_kkt_residual(inner_kkt_residual, populate_inner_kkt);
        self.finish_assembly(
            pirls_result,
            ctx,
            hessian_op,
            beta,
            penalty_logdet,
            sparse.penalty_rank,
            nullspace_dim,
            inner_kkt_residual,
            // A constrained mode is routed to the dense builder.
            None,
        )
    }

    /// Build an `InnerAssembly` using the dense spectral backend.
    ///
    /// The mode, Hessian, constraint rows and KKT gradient are rotated from the
    /// P-IRLS frame to the original basis, where the penalty, ψ and link
    /// coordinates live. The criterion is invariant under that orthogonal
    /// change; the products of its parts are not.
    pub(crate) fn build_dense_assembly(
        &self,
        rho: &Array1<f64>,
        bundle: &EvalShared,
        mode: super::reml_outer_engine::EvalMode,
        populate_inner_kkt: bool,
    ) -> Result<super::assembly::InnerAssembly<'static>, EstimationError> {
        use super::reml_outer_engine::DenseSpectralOperator;

        let pirls_result = bundle.pirls_result.as_ref();

        let beta = self.sparse_exact_beta_original(pirls_result);

        let e_for_logdet = &pirls_result.reparam_result.e_transformed;
        // The Hessian-side kernel is intrinsic to H_pen (#901) and does not
        // consume `range(S_+)`.
        let (penalty_rank, penalty_logdet) = self.dense_penalty_logdet_derivs(
            rho,
            e_for_logdet,
            bundle,
            mode,
        )?;

        let root = self.penalized_root(rho, bundle)?;
        // The Jeffreys remainder reads single directions, so with it the criterion takes the
        // eigenpairs of that factorization.
        let spectral = match bundle.firth_dense_operator {
            Some(_) => {
                Some(Arc::clone(&self.dense_rank_decision(rho, bundle, penalty_rank)?.operator))
            }
            None => None,
        };
        let nullspace_dim = pirls_result.seen_dim().saturating_sub(penalty_rank) as f64;
        let hessian_op: Arc<dyn super::reml_outer_engine::HessianFactorization> = match &spectral {
            Some(spectral) => spectral.clone(),
            None => root,
        };

        // #1271 diagnostic: the REML log-determinant internals of each dense
        // evaluation, read by a test-installed logger.
        if log::log_enabled!(log::Level::Debug) {
            use faer::Side;
            use gam_linalg::faer_ndarray::FaerEigh;
            let h_logdet = hessian_op.logdet();
            let decision = self.dense_rank_decision(rho, bundle, penalty_rank)?;
            let mut h_eigs = decision.operator.raw_spectrum().to_vec();
            h_eigs.sort_by(|a, b| b.total_cmp(a));
            let h_above_one = h_eigs.iter().filter(|&&s| s > 1.0).count();
            let h_max = h_eigs.first().copied().unwrap_or(f64::NEG_INFINITY);
            let h_min = h_eigs.last().copied().unwrap_or(f64::INFINITY);
            let h_eig_str = h_eigs
                .iter()
                .map(|v| format!("{v:.3e}"))
                .collect::<Vec<_>>()
                .join(",");
            // Penalty Sλ = EᵀE eigenvalues (the SAME e_for_logdet that feeds
            // log|S|+). Sorted spectrum is basis-invariant; compare per-mode λ·d_i
            // against the sorted H spectrum to see which modes are data-dominated
            // (high EDF: λ·d ≪ H eig) vs penalty-crushed (λ·d ≈ H eig).
            let s_eig_str = {
                let s_lambda = e_for_logdet.t().dot(e_for_logdet);
                match s_lambda.eigh(Side::Lower) {
                    Ok((mut evals, _)) => {
                        let v = evals
                            .as_slice_mut()
                            .expect("eigh returns an owned standard-layout eigenvalue vector");
                        v.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
                        v.iter()
                            .map(|x| format!("{x:.3e}"))
                            .collect::<Vec<_>>()
                            .join(",")
                    }
                    Err(_) => String::from("err"),
                }
            };
            let rho_str = rho
                .iter()
                .map(|r| format!("{r:.4}"))
                .collect::<Vec<_>>()
                .join(",");
            let lam_str = rho
                .iter()
                .map(|r| format!("{:.3e}", r.exp()))
                .collect::<Vec<_>>()
                .join(",");
            let rss = pirls_result.deviance;
            let pen = pirls_result.stable_penalty_term;
            let dp = rss + pen;
            let pedf = pirls_result.edf;
            log::debug!(
                "[#1271-diag] path=orig p={p} penalty_rank={pr} nullspace_dim={nd} \
                 rss={rss:.6} pen={pen:.6} Dp={dp:.6} pirls_edf={pedf:.4} \
                 logS={ls:.6} logH={lh:.6} half_diff={hd:.6} \
                 h_above1={ha} h_min={hmin:.3e} h_max={hmax:.3e} \
                 rho=[{rho_str}] lambda=[{lam_str}]\n  H_eig=[{h_eig_str}]\n  Slam_eig=[{s_eig_str}]",
                p = beta.len(),
                pr = penalty_rank,
                nd = nullspace_dim,
                ls = penalty_logdet.value,
                lh = h_logdet,
                hd = 0.5 * (h_logdet - penalty_logdet.value),
                ha = h_above_one,
                hmin = h_min,
                hmax = h_max,
            );
        }

        let firth = bundle
            .firth_dense_operator
            .as_ref()
            .zip(spectral.as_ref())
            .map(|(jeffreys, spectral)| -> Result<_, EstimationError> {
                let laplace = super::firth_laplace::FirthLaplace::new(
                    Arc::clone(jeffreys),
                    spectral,
                    self.observed_weight_jets(pirls_result)?,
                )?;
                let inner_curvature = DenseSpectralOperator::from_symmetric_with_structural_rank(
                    &self.bundle_matrix_in_original_basis(pirls_result, bundle.h_total.as_ref()),
                    hessian_op.active_rank(),
                )
                .map_err(|error| {
                    EstimationError::InvalidInput(format!("the Firth inner curvature: {error}"))
                })?;
                Ok((Arc::new(laplace), inner_curvature))
            })
            .transpose()?;
        let ctx =
            self.build_derivative_context(pirls_result, firth.as_ref().map(|(laplace, _)| laplace))?;
        let cone_normalizer =
            self.standard_cone_normalizer_input(pirls_result, &ctx, nullspace_dim)?;
        let presented = populate_inner_kkt
            || crate::estimate::outer_eval_capture::certificate_parts_capture_enabled();
        let inner_kkt_residual = if presented {
            self.inner_kkt_residual_original_basis(pirls_result)
        } else {
            None
        };
        let inner_kkt_residual =
            self.presented_inner_kkt_residual(inner_kkt_residual, populate_inner_kkt);
        let mut assembly = self.finish_assembly(
            pirls_result,
            ctx,
            hessian_op,
            beta,
            penalty_logdet,
            penalty_rank,
            nullspace_dim,
            inner_kkt_residual,
            cone_normalizer,
        )?;
        if let Some((laplace, inner_curvature)) = firth {
            assembly.mode_response_op = Some(Arc::new(inner_curvature));
            assembly.firth = Some(super::reml_outer_engine::ExactJeffreysTerm::new(laplace));
        }
        if let Some(expected) = &bundle.expected_curvature {
            self.price_expected_curvature(rho, bundle, expected, penalty_rank, &mut assembly)?;
        }
        Ok(assembly)
    }

    /// The factorization of the `XᵀWX + S_λ` that the dense criterion is priced on at `bundle`'s
    /// point. Every order of evaluation reads this one, or the search would rank one surface and
    /// differentiate another (#2834).
    ///
    /// A least-squares fit has it from its solve. Any other one is iterated, so its rows are
    /// factored once at the mode, with the weights of the observed curvature there. A learned link
    /// has the expected ones (`super::expected_curvature`).
    pub(crate) fn penalized_root(
        &self,
        rho: &Array1<f64>,
        bundle: &EvalShared,
    ) -> Result<Arc<super::penalized_root::PenalizedRoot>, EstimationError> {
        if let Some(root) = bundle.penalized_root.get() {
            return Ok(Arc::clone(root));
        }
        let pirls_result = bundle.pirls_result.as_ref();
        let root = match (&bundle.expected_curvature, &pirls_result.penalized_root) {
            (Some(expected), _) => self.factored_rows(rho, bundle, expected.weight.view())?,
            (None, Some(solved)) => Arc::clone(solved),
            (None, None) => self.factored_rows(rho, bundle, pirls_result.finalweights.view())?,
        };
        Ok(Arc::clone(bundle.penalized_root.get_or_init(|| root)))
    }

    /// The factorization of `Xᵀdiag(weights)X + S_λ`, with the penalties that the solve applied.
    pub(crate) fn factored_rows(
        &self,
        rho: &Array1<f64>,
        bundle: &EvalShared,
        weights: ArrayView1<'_, f64>,
    ) -> Result<Arc<super::penalized_root::PenalizedRoot>, EstimationError> {
        use super::penalized_root::{PenalizedRoot, PenaltyComponents, RowTriangle};
        let lambdas = gam_problem::checked_exp_log_strengths(rho.iter().copied())?;
        let applied = bundle.applied_canonical_penalties(&self.canonical_penalties)?;
        PenalizedRoot::of_curvature(
            &RowTriangle::of_curvature(self.x(), weights)?,
            &PenaltyComponents { canonical: &applied, projected: None, lambdas: &lambdas },
        )
        .map(Arc::new)
    }

    /// The eigenpairs of [`Self::penalized_root`], taken once per point.
    fn dense_rank_decision(
        &self,
        rho: &Array1<f64>,
        bundle: &EvalShared,
        penalty_rank: usize,
    ) -> Result<Arc<super::CriterionRankDecision>, EstimationError> {
        if let Some(decision) = bundle.criterion_rank_decision.get() {
            return Ok(Arc::clone(decision));
        }
        let pirls_result = bundle.pirls_result.as_ref();
        let hessian = match &bundle.expected_curvature {
            Some(expected) => {
                let lambdas = gam_problem::checked_exp_log_strengths(rho.iter().copied())?;
                let penalties = bundle.applied_canonical_penalties(&self.canonical_penalties)?;
                self.expected_hessian(expected, penalties.as_slice(), &lambdas)?
            }
            // A Firth fit's inner curvature `h_total` subtracts the Jeffreys part from this one
            // (`super::firth_laplace`).
            None => self.bundle_matrix_in_original_basis(
                pirls_result,
                &self.effectivehessian(pirls_result)?,
            ),
        };
        let operator = self
            .penalized_root(rho, bundle)?
            .spectral(&hessian)
            .map_err(EstimationError::InvalidInput)?;
        let decision = Arc::new(super::CriterionRankDecision {
            penalty_rank,
            hessian: Arc::new(hessian),
            operator: Arc::new(operator),
        });
        Ok(Arc::clone(bundle.criterion_rank_decision.get_or_init(|| decision)))
    }

    /// The rank the criterion's `½log|H|₊` charges at `bundle`'s point (#2959 D1).
    ///
    /// The sparse route prices a strict factorization and has no such decision.
    /// Under the constrained Laplace term the dense operator is `M`, which the
    /// assembly replaces by `Λ` in the criterion's log-determinant, so its rank is
    /// not the rank the criterion charges (gam#2765).
    pub(crate) fn criterion_rank_decision(
        &self,
        rho: &Array1<f64>,
        bundle: &EvalShared,
    ) -> Result<Option<Arc<super::CriterionRankDecision>>, EstimationError> {
        let pirls_result = bundle.pirls_result.as_ref();
        if bundle.backend_kind() == GeometryBackendKind::SparseExactSpd
            || self.prices_constrained_laplace(pirls_result)
        {
            return Ok(None);
        }
        let (penalty_rank, _) = self.dense_penalty_logdet_derivs(
            rho,
            &pirls_result.reparam_result.e_transformed,
            bundle,
            super::reml_outer_engine::EvalMode::ValueOnly,
        )?;
        self.dense_rank_decision(rho, bundle, penalty_rank).map(Some)
    }

    /// Build an `InnerAssembly` with the backend `bundle` was prepared for. Both
    /// builders work in the original coefficient basis.
    ///
    /// `populate_inner_kkt` engages the inner-KKT envelope correction. Every
    /// design-moving objective (ψ, anisotropy, flexible link) sets it, for values
    /// as for derivatives, because its inner iterate may be capped (#2305).
    pub(crate) fn build_auto_assembly(
        &self,
        rho: &Array1<f64>,
        bundle: &EvalShared,
        mode: super::reml_outer_engine::EvalMode,
        populate_inner_kkt: bool,
    ) -> Result<super::assembly::InnerAssembly<'static>, EstimationError> {
        if bundle.backend_kind() == GeometryBackendKind::SparseExactSpd {
            self.build_sparse_assembly(rho, bundle, mode, populate_inner_kkt)
        } else {
            self.build_dense_assembly(rho, bundle, mode, populate_inner_kkt)
        }
    }

    /// Build the soft prior tuple for the given mode.
    pub(crate) fn build_prior(
        &self,
        rho: &Array1<f64>,
        mode: super::reml_outer_engine::EvalMode,
    ) -> Option<(f64, Array1<f64>, Option<Array2<f64>>)> {
        let crate::rho_prior_eval::RhoPriorEval {
            cost,
            gradient,
            hessian,
        } = self.evaluate_configured_rho_prior(rho);
        if mode == super::reml_outer_engine::EvalMode::ValueOnly {
            return (cost.abs() > 0.0).then(|| (cost, Array1::zeros(rho.len()), None));
        }

        let hessian = hessian.filter(|hess| {
            mode == super::reml_outer_engine::EvalMode::ValueGradientHessian
                && hess.iter().any(|&v| v != 0.0)
        });

        (cost.abs() > 0.0 || gradient.iter().any(|&v| v != 0.0))
            .then_some((cost, gradient, hessian))
    }

    /// One rendering of the unified evaluator's typed verdicts (gam#2765).
    ///
    /// A fold at the inner mode and a constrained Laplace term that cannot be formed are both
    /// refusals OF THIS TRIAL POINT, with no value or derivative standing in for one, so the
    /// outer search must see `TrialPointRefused` and not a fit-level failure. `stage` names where
    /// the refusal was raised, since the term is priced when the solution is assembled and the
    /// rest of the criterion when it is evaluated.
    fn refused_trial_point(
        error: super::reml_outer_engine::RemlLamlError,
        mode: super::reml_outer_engine::EvalMode,
        stage: &str,
    ) -> EstimationError {
        match error {
            super::reml_outer_engine::RemlLamlError::InnerModeFold(fold) => {
                EstimationError::TrialPointRefused {
                    reason: format!("the {mode:?} {stage} refused this trial point: {fold}"),
                }
            }
            super::reml_outer_engine::RemlLamlError::ConeNormalizer(refusal) => {
                EstimationError::TrialPointRefused {
                    reason: format!("the {mode:?} {stage} refused this trial point: {refusal}"),
                }
            }
            super::reml_outer_engine::RemlLamlError::Failed(reason) => {
                EstimationError::InvalidInput(reason)
            }
        }
    }

    /// Evaluate `assembly` with the ρ-prior and the adaptive block-local
    /// quadrature of issue #784, which replaces the Laplace summary in the
    /// curvature directions it does not fit. Every evaluation passes through
    /// here, so every search optimizes one criterion.
    fn evaluate_corrected(
        &self,
        rho: &Array1<f64>,
        bundle: &EvalShared,
        mode: super::reml_outer_engine::EvalMode,
        assembly: super::assembly::InnerAssembly<'static>,
    ) -> Result<
        (
            super::reml_outer_engine::InnerSolution<'static>,
            super::reml_outer_engine::RemlLamlResult,
        ),
        EstimationError,
    > {
        let ext_len = assembly.ext_coords.len();
        // gam#2765: assembling prices the constrained Laplace term, which can refuse this trial
        // point by its typed verdict exactly as evaluating it can.
        let mut solution = assembly
            .build()
            .map_err(|error| Self::refused_trial_point(error, mode, "assembly"))?;
        solution.gaussian_weight_log_sum_half = self.gaussian_weight_log_sum_half();
        solution.dp_floor_scale = self.gaussian_dp_floor_scale();
        let result = super::assembly::evaluate_solution(
            &solution,
            rho.as_slice()
                .expect("rho is an owned standard-layout 1-D array"),
            mode,
            self.build_prior(rho, mode),
        )
        .map_err(|error| Self::refused_trial_point(error, mode, "evaluation"))?;
        let laplace = LaplaceValue::of(&result, self.y.len(), solution.beta.len());
        let block = self.block_local_quadrature_correction(
            rho,
            bundle,
            ext_len,
            mode == super::reml_outer_engine::EvalMode::ValueGradientHessian,
            laplace,
        )?;
        let result = self.add_correction(result, "block quadrature", &block)?;
        crate::estimate::outer_eval_capture::record_outer_criterion_components(
            result.cost,
            [
                result.criterion_components.fixed_beta,
                result.criterion_components.logdet_h,
                result.criterion_components.logdet_s,
                result.criterion_components.kkt,
            ],
        );
        Ok((solution, result))
    }

    /// The criterion at the converged inner mode, with the probes and the
    /// warm-start polish an outer evaluation publishes.
    pub(crate) fn assemble_and_evaluate(
        &self,
        rho: &Array1<f64>,
        bundle: &EvalShared,
        mode: super::reml_outer_engine::EvalMode,
        assembly: super::assembly::InnerAssembly<'static>,
    ) -> Result<super::reml_outer_engine::RemlLamlResult, EstimationError> {
        crate::estimate::outer_eval_capture::begin_rho_outer_audit_eval();
        let (solution, result) = self.evaluate_corrected(rho, bundle, mode, assembly)?;
        let components = &result.criterion_components;
        // The mode and its response, for whoever armed the capture (#2460). An ordinary fit pays
        // one thread-local read and copies nothing.
        if crate::estimate::outer_eval_capture::outer_seed_capture_armed() {
            let ext_cols = result
                .ext_mode_response_cols
                .as_ref()
                .and_then(|cols| self.unconstrained_mode_response_cols(bundle, cols));
            crate::estimate::outer_eval_capture::record_outer_selected_mode(
                solution.beta.clone(),
                ext_cols,
            );
        }
        crate::estimate::outer_eval_capture::record_rho_outer_criterion(
            result.cost,
            [
                components.fixed_beta,
                components.logdet_h,
                components.logdet_s,
                components.kkt,
            ],
        );
        crate::estimate::outer_eval_capture::record_certificate_criterion(
            crate::estimate::outer_eval_capture::CertificateCriterion {
                cost: result.cost,
                fixed_beta: components.fixed_beta,
                logdet_h: components.logdet_h,
                logdet_s: components.logdet_s,
                kkt: components.kkt,
                inner_residual_energy: result.ift_residual_energy,
            },
        );
        // This is the criterion, and nothing may be added to it for an optimizer's sake. A term
        // that came in above a leverage threshold made it jump there, and no optimum existed
        // (#1867).
        if let Some(polish_step) = result.inner_polish_step.as_ref() {
            self.apply_inner_polish_step_to_warm_start(bundle, &solution.beta, polish_step);
        }
        Ok(result)
    }

    /// The criterion at `rho` from a prepared bundle, with the derivatives that `mode` asks for.
    /// `compute_cost` and `compute_gradient` both come through here, so they share one formula.
    pub(crate) fn evaluate_unified(
        &self,
        rho: &Array1<f64>,
        bundle: &EvalShared,
        mode: super::reml_outer_engine::EvalMode,
    ) -> Result<super::reml_outer_engine::RemlLamlResult, EstimationError> {
        let assembly = self.build_auto_assembly(rho, bundle, mode, false)?;
        self.assemble_and_evaluate(rho, bundle, mode, assembly)
    }

    pub(crate) fn evaluate_unified_value_only_with_synthetic_ext_count(
        &self,
        rho: &Array1<f64>,
        bundle: &EvalShared,
        synthetic_ext_count: usize,
    ) -> Result<super::reml_outer_engine::RemlLamlResult, EstimationError> {
        assert!(synthetic_ext_count > 0);
        let mode = super::reml_outer_engine::EvalMode::ValueOnly;
        let mut assembly = self.build_auto_assembly(rho, bundle, mode, true)?;
        let p_dim = assembly.beta.len();
        assembly.ext_coords = (0..synthetic_ext_count)
            .map(|_| super::reml_outer_engine::HyperCoord {
                a: 0.0,
                g: Array1::zeros(p_dim),
                drift: super::reml_outer_engine::HyperCoordDrift::none(),
                ld_s: 0.0,
                b_depends_on_beta: false,
            })
            .collect();
        self.assemble_and_evaluate(rho, bundle, mode, assembly)
    }

    /// The criterion over `[ρ, ψ]`, where `ψ` moves the design and the penalties of a spatial
    /// smooth along `hyper_dirs`. The caller has rebuilt this state with `X(ψ)` and `S(ψ)` at the
    /// present `ψ`. A sparse bundle stays sparse and a dense one dense.
    pub(crate) fn evaluate_unified_with_psi_ext(
        &self,
        rho: &Array1<f64>,
        cache_theta: Option<&Array1<f64>>,
        mode: super::reml_outer_engine::EvalMode,
        hyper_dirs: &[crate::estimate::reml::DirectionalHyperParam],
    ) -> Result<super::reml_outer_engine::RemlLamlResult, EstimationError> {
        let t0 = std::time::Instant::now();
        let bundle = if let Some(theta) = cache_theta {
            self.obtain_eval_bundle_for_outer_theta(rho, theta)?
        } else {
            self.obtain_eval_bundle(rho)?
        };
        let pirls_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = std::time::Instant::now();
        let tau = self.build_tau_objects(
            rho,
            &bundle,
            hyper_dirs,
            mode == super::reml_outer_engine::EvalMode::ValueGradientHessian,
        )?;
        // gam#2987: θ carries one ψ coordinate per direction, so a builder that
        // returned a different number would give the outer plan a gradient of
        // the wrong length.
        if tau.coords.len() != hyper_dirs.len() {
            return Err(EstimationError::LayoutError(format!(
                "the τ-coordinate builder returned {} coordinates for {} ψ directions \
                 ({mode:?} evaluation)",
                tau.coords.len(),
                hyper_dirs.len()
            )));
        }
        let tau_build_ms = t1.elapsed().as_secs_f64() * 1000.0;
        let t2 = std::time::Instant::now();
        let mut assembly = self.build_auto_assembly(rho, &bundle, mode, true)?;
        tau.install(&mut assembly)?;
        let result = self.assemble_and_evaluate(rho, &bundle, mode, assembly)?;
        let reml_eval_ms = t2.elapsed().as_secs_f64() * 1000.0;

        log::debug!(
            "[outer-timing] evaluate_unified_with_psi_ext: PIRLS={:.1}ms  tau_build={:.1}ms  reml_eval={:.1}ms  total={:.1}ms",
            pirls_ms,
            tau_build_ms,
            reml_eval_ms,
            t0.elapsed().as_secs_f64() * 1000.0,
        );
        Ok(result)
    }

    pub(crate) fn compute_gradient(&self, p: &Array1<f64>) -> Result<Array1<f64>, EstimationError> {
        let t_eval_start = std::time::Instant::now();
        {
            let prefix: Vec<String> = p.iter().take(4).map(|v| format!("{:.3}", v)).collect();
            log::trace!(
                "[REML] grad-only begin | rho[..4]=[{}] | k={}",
                prefix.join(","),
                p.len()
            );
        }
        let rho_key = self.rhokey_sanitized(p);
        if let Some(eval) = self.cached_outer_eval_at(p, &rho_key)? {
            let gnorm = eval.gradient.iter().map(|g| g * g).sum::<f64>().sqrt();
            log::trace!(
                "[REML] grad-only cache hit | |g| {:.3e} | elapsed {:.1}ms",
                gnorm,
                t_eval_start.elapsed().as_secs_f64() * 1000.0
            );
            return Ok(eval.gradient);
        }
        let t_pirls = std::time::Instant::now();
        let bundle = match self.obtain_outer_eval_bundle(p) {
            Ok(bundle) => bundle,
            Err(e) => {
                self.cache_manager.invalidate_eval_bundle();
                return Err(e);
            }
        };
        let pirls_ms = t_pirls.elapsed().as_secs_f64() * 1000.0;
        log::trace!(
            "[REML] grad-only pirls done | elapsed {:.1}ms | backend {:?} | {}",
            pirls_ms,
            bundle.backend_kind(),
            bundle.geometry.basis()
        );
        let t_assemble = std::time::Instant::now();
        let result = self.evaluate_unified(
            p,
            &bundle,
            super::reml_outer_engine::EvalMode::ValueAndGradient,
        )?;
        let grad = result
            .gradient
            .ok_or(EstimationError::GradientUnavailable {
                context: "REML dense gradient evaluation requires gradient",
                mode: "ValueAndGradient",
            })?;
        let gnorm = grad.iter().map(|g| g * g).sum::<f64>().sqrt();
        log::trace!(
            "[REML] grad-only dense done | |g| {:.3e} | assemble {:.1}ms | total {:.1}ms",
            gnorm,
            t_assemble.elapsed().as_secs_f64() * 1000.0,
            t_eval_start.elapsed().as_secs_f64() * 1000.0
        );
        Ok(grad)
    }

    pub(crate) fn compute_cost_and_gradient(
        &self,
        p: &Array1<f64>,
    ) -> Result<(f64, Array1<f64>), EstimationError> {
        let eval = self.compute_outer_eval_with_order(
            p,
            crate::rho_optimizer::OuterEvalOrder::ValueAndGradient,
        )?;
        Ok((eval.cost, eval.gradient))
    }

    pub(crate) fn compute_outer_eval_with_order(
        &self,
        p: &Array1<f64>,
        order: crate::rho_optimizer::OuterEvalOrder,
    ) -> Result<OuterEval, EstimationError> {
        let allow_second_order = matches!(
            order,
            crate::rho_optimizer::OuterEvalOrder::ValueGradientHessian
        );
        let t_eval_start = std::time::Instant::now();
        {
            let prefix: Vec<String> = p.iter().take(4).map(|v| format!("{:.3}", v)).collect();
            log::trace!(
                "[REML] outer-eval begin {:?} | rho[..4]=[{}] | k={} | 2nd-order={}",
                order,
                prefix.join(","),
                p.len(),
                allow_second_order
            );
        }
        let rho_key = self.rhokey_sanitized(p);
        if let Some(eval) = self.cached_outer_eval_at(p, &rho_key)? {
            let cache_satisfies_request = !allow_second_order || eval.hessian.is_some();
            if cache_satisfies_request {
                let gnorm = eval.gradient.iter().map(|g| g * g).sum::<f64>().sqrt();
                log::trace!(
                    "[REML] outer-eval cache hit | cost {:.6e} | |g| {:.3e} | elapsed {:.1}ms",
                    eval.cost,
                    gnorm,
                    t_eval_start.elapsed().as_secs_f64() * 1000.0
                );
                return Ok(eval);
            }
        }

        let t_pirls = std::time::Instant::now();
        let bundle = self
            .obtain_outer_eval_bundle(p)
            .inspect_err(|_| self.cache_manager.invalidate_eval_bundle())?;

        // A value needs no gradient: only the cost is assembled, and the mode goes along as a hint
        // (#979).
        if matches!(order, crate::rho_optimizer::OuterEvalOrder::Value) {
            let t_assemble = std::time::Instant::now();
            let result =
                self.evaluate_unified(p, &bundle, super::reml_outer_engine::EvalMode::ValueOnly)?;
            let cost = result.cost;
            log::trace!(
                // The four parts and not their sum alone, which cannot say what moved (#2748).
                "[REML] outer-eval value-only done | cost {:.12e} | \
                 fixed_beta {:.12e} logdet_h {:.12e} logdet_s {:.12e} kkt {:.12e} | \
                 assemble {:.1}ms | total {:.1}ms",
                cost,
                result.criterion_components.fixed_beta,
                result.criterion_components.logdet_h,
                result.criterion_components.logdet_s,
                result.criterion_components.kkt,
                t_assemble.elapsed().as_secs_f64() * 1000.0,
                t_eval_start.elapsed().as_secs_f64() * 1000.0
            );
            // Not stored: that cache answers requests for derivatives, which an entry without them
            // can't.
            return Ok(OuterEval::value_only(
                cost,
                p.len(),
                self.current_original_basis_beta(),
            ));
        }

        // `Value` returned above. A ValueGradientHessian order whose analytic
        // outer Hessian is disabled is fulfilled as value+gradient with the
        // Hessian reported Unavailable.
        let eval_mode = if allow_second_order {
            super::reml_outer_engine::EvalMode::ValueGradientHessian
        } else {
            super::reml_outer_engine::EvalMode::ValueAndGradient
        };

        let pirls_ms = t_pirls.elapsed().as_secs_f64() * 1000.0;
        log::trace!(
            "[REML] outer-eval pirls done | elapsed {:.1}ms | backend {:?} | mode {:?} | {}",
            pirls_ms,
            bundle.backend_kind(),
            eval_mode,
            bundle.geometry.basis()
        );

        let t_assemble = std::time::Instant::now();
        let mut result = self.evaluate_unified(p, &bundle, eval_mode)?;
        let assemble_ms = t_assemble.elapsed().as_secs_f64() * 1000.0;

        let gradient = result
            .gradient_for_mode(eval_mode, p.len())
            .map_err(|reason| EstimationError::TrialPointRefused { reason })?;

        let hessian = if allow_second_order {
            result.hessian
        } else {
            None
        };

        // Cost, gradient, and optional Hessian are projections of the same
        // certified-mode evaluator result.
        let cost = result.cost;
        let components = result.criterion_components;
        let eval = OuterEval {
            cost,
            gradient,
            hessian,
            inner_beta_hint: self.current_original_basis_beta(),
        };
        {
            let gnorm = eval.gradient.iter().map(|g| g * g).sum::<f64>().sqrt();
            log::trace!(
                "[REML] outer-eval done | cost {:.12e} | |g| {:.3e} | \
                 fixed_beta {:.12e} logdet_h {:.12e} logdet_s {:.12e} kkt {:.12e} | \
                 assemble {:.1}ms | total {:.1}ms",
                eval.cost,
                gnorm,
                components.fixed_beta,
                components.logdet_h,
                components.logdet_s,
                components.kkt,
                assemble_ms,
                t_eval_start.elapsed().as_secs_f64() * 1000.0
            );
        }
        self.cache_manager.store_outer_eval_with_provenance(
            &rho_key,
            &eval,
            Some(&self.inner_problem_identity()),
        );
        Ok(eval)
    }

    // ═══════════════════════════════════════════════════════════════════════════
    //  Unified REML evaluation with link-parameter ext_coords
    // ═══════════════════════════════════════════════════════════════════════════

    /// Check that Firth/Jeffreys is not active (incompatible with link ext_coords).
    pub(crate) fn reject_firth_link_ext(&self) -> Result<(), EstimationError> {
        if reml_robust_jeffreys_link(&self.config).is_some() {
            crate::bail_invalid_estim!(
                "link-parameter ext_coord optimization is incompatible with \
                 Firth-adjusted outer gradients"
                    .to_string(),
            );
        }
        Ok(())
    }

    pub(crate) fn evaluate_unified_with_link_ext(
        &self,
        rho: &Array1<f64>,
        mode: super::reml_outer_engine::EvalMode,
    ) -> Result<super::reml_outer_engine::RemlLamlResult, EstimationError> {
        self.reject_firth_link_ext()?;
        let bundle = self.obtain_eval_bundle(rho)?;
        let Some(columns) = self.likelihood_parameter_columns(&bundle)? else {
            return self.evaluate_unified(rho, &bundle, mode);
        };
        let ext_coords = self.build_link_ext_coords(&columns)?;

        // With the envelope correction `Ṽ = V − ½·rᵀH⁻¹r`, for values and derivatives alike. The
        // gradient along a link's shape is so steep (1e4 and more) that the residual a converged
        // mode may keep, about 1e-4 in `β̂`, hid it, and the search stopped at the wrong skewness
        // (#1876).
        let mut assembly = self.build_auto_assembly(rho, &bundle, mode, true)?;
        let p_dim = ext_coords.first().map(|coord| coord.g.len()).unwrap_or(0);
        assembly.ext_coords = ext_coords;
        if let Some(expected) = &bundle.expected_curvature {
            let motion = super::expected_curvature::BendMotion::Shape(columns.bend.clone());
            assembly.deriv_provider = Some(Arc::new(expected.derivatives(self.x(), motion)));
        }
        if mode == super::reml_outer_engine::EvalMode::ValueGradientHessian {
            // ── rho–link block ──
            //
            // The link's parameters are not in the penalties, so `∂²(½βᵀS(λ)β)/∂ρ_k∂θ_i`,
            // `∂(λ_k S_k β)/∂θ_i` and `∂(λ_k S_k)/∂θ_i` really are zero. The callback has to be
            // there all the same: with it the evaluator forms the cross terms, which are not zero,
            // from the first-order drifts. This does not carry over to the next block, whose second
            // partials are those of the likelihood (#2665).
            assembly.rho_ext_pair_fn = Some(Box::new(move |_, _| {
                Ok(super::reml_outer_engine::HyperCoordPair {
                    a: 0.0,
                    g: Array1::zeros(p_dim),
                    b_mat: Array2::zeros((p_dim, p_dim)),
                    b_operator: None,
                    ld_s: 0.0,
                })
            }));

            // ── link–link block ──
            //
            // Its second partials are those of the likelihood, so they are not zero (#2665). The
            // drift is the cross term between the explicit movement of a parameter and that of the
            // mode, and the Hessian needs both.
            let objects = self.build_link_ext_pair_objects(columns)?;
            assembly.fixed_drift_deriv = Some(objects.drift_fn);
            assembly.ext_coord_pair_fn = Some(objects.pair_fn);
        }
        self.assemble_and_evaluate(rho, &bundle, mode, assembly)
    }
}

pub(crate) fn positive_penalty_rank_and_logdet(eigenvalues: &[f64]) -> (usize, f64) {
    let threshold = super::reml_outer_engine::positive_eigenvalue_threshold(eigenvalues);
    let rank = eigenvalues.iter().filter(|&&ev| ev > threshold).count();
    let log_det = super::reml_outer_engine::exact_pseudo_logdet(eigenvalues, threshold);
    (rank, log_det)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::Side;
    use ndarray::array;

    #[test]
    pub(crate) fn flat_deterministic_criterion_is_zero_for_every_rho_2623() {
        use crate::rho_prior_eval::{InvalidPriorPolicy, evaluate};
        let rho = array![-30.0, -20.0, -4.7, 0.0, 30.0];
        let eval = evaluate(&RhoPrior::Flat, &rho, InvalidPriorPolicy::HardError)
            .expect("Flat is valid at every finite rho");
        assert_eq!(eval.cost, 0.0);
        assert_eq!(eval.gradient, Array1::<f64>::zeros(rho.len()));
        assert_eq!(eval.hessian, None);
    }

    #[test]
    pub(crate) fn reml_state_does_not_rewrite_flat_before_prior_evaluation_2623() {
        let y = array![0.0, 1.0, 0.0];
        let x = array![[1.0, -1.0], [1.0, 0.0], [1.0, 1.0]];
        let weights = Array1::ones(y.len());
        let offset = Array1::zeros(y.len());
        let penalty = array![[0.0, 0.0], [0.0, 1.0]];
        let canonical = gam_terms::construction::canonicalize_penalty_specs(
            &[PenaltySpec::Dense(penalty)],
            &[1],
            x.ncols(),
            "flat-prior regression",
        )
        .map(|(canonical, _)| canonical)
        .expect("canonicalize penalty");
        let config = RemlConfig::external(
            GlmLikelihoodSpec::canonical(LikelihoodSpec::new(
                ResponseFamily::Binomial,
                InverseLink::Standard(StandardLink::Logit),
            )),
            1e-12,
            false,
        );
        let mut state = RemlState::newwith_offset(
            y.view(),
            x,
            weights.view(),
            offset.view(),
            canonical,
            2,
            &config,
            Some(vec![1]),
            None,
            None,
        )
        .expect("build RemlState");
        state.set_rho_prior(RhoPrior::Flat);

        // −4.7 lies below the former hidden barrier gate
        // `−2 ln(10) ≈ −4.605`. The configured criterion must still be exactly
        // flat here: no response-dependent threshold is part of REML/LAML.
        let eval = state.evaluate_configured_rho_prior(&array![-4.7]);
        assert_eq!(eval.cost, 0.0);
        assert_eq!(eval.gradient, array![0.0]);
        assert_eq!(eval.hessian, None);
    }

    #[test]
    pub(crate) fn penalty_rank_uses_actual_positive_eigenspace_not_root_rows() {
        let e = array![[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0],];
        let s = e.t().dot(&e);
        let (evals, _) = s.eigh(Side::Lower).expect("penalty eigensystem");
        let (rank, log_det) = positive_penalty_rank_and_logdet(evals.as_slice().unwrap());

        assert_eq!(rank, 1);
        assert!(
            (log_det - 2.0_f64.ln()).abs() < 1e-12,
            "logdet should use the single positive eigenvalue, got {log_det}"
        );
    }

}
