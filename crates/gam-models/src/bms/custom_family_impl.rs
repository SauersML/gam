use super::cell_moment_assembly::{fill_link_basis_cell_coeff_jet, fill_score_basis_cell_coeff_jet};
use super::calibration_cells::CalibrationCell;
use super::exact_eval_cache::*;
use super::family::*;
use super::residual_repair_kernel::{
    ResidualDriveKernel, residual_hessian_dense, residual_hessian_directional_derivative,
    residual_hessian_directional_derivative_all_axes,
    residual_hessian_second_directional_derivative,
    residual_hessian_second_directional_derivative_all_axes,
};
use super::gradient_paths::*;
use super::hessian_paths::*;
use super::row_kernel::*;
use super::*;
use gam_problem::ConstraintSet;

impl BernoulliMarginalSlopeFamily {
}

impl crate::custom_family::JeffreysThirdInformationDerivative for BernoulliMarginalSlopeFamily {
    /// `{D³I[u, v, e_a]}` of the expected Fisher information the Jeffreys term reads
    /// (gam#2922), from one contracted row fourth per row.
    fn third_directional_all_axes(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        d_beta_u_flat: &Array1<f64>,
        d_beta_v_flat: &Array1<f64>,
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        if !self.outer_default_trustworthy_for_joint_hessian(specs)
            && !self.joint_hessian_is_structurally_coupled(block_states)?
        {
            return Ok(None);
        }
        if self.residual_active() {
            // The residual row kernel derives its channels from the canonical
            // jet lowering, which stops at the fourth order; the order-five
            // contraction this term needs has no generic lowering. `None` keeps
            // the released value-only Jeffreys semantics for an armed fit.
            return Ok(None);
        }
        self.expected_jeffreys_information_third_all_axes(block_states, d_beta_u_flat, d_beta_v_flat)
            .map(Some)
    }
}

impl gam_problem::custom_family::IndependentOuterSearch<BernoulliMarginalSlopeFamily>
    for BernoulliMarginalSlopeFamily
{
    fn outer_search_working_set_bytes(
        &self,
        specs: &[ParameterBlockSpec],
        serial_available_bytes: u64,
    ) -> u64 {
        outer_search_working_set_bytes(self, specs, serial_available_bytes)
    }

    fn outer_search_member(&self, lane: Arc<gam_runtime::resource::SearchLaneBudget>) -> Self {
        Self {
            // Each search keeps its own row-intercept warm starts and runs its own
            // auto-subsample schedule from zero, as a freshly built family does at
            // the start of a fit: shared, a concurrent search's store evicts this
            // one's slot between a value and a gradient evaluation at the same β,
            // and the searches spend one Phase-1 budget between them.
            intercept_warm_starts: self
                .intercept_warm_starts
                .as_ref()
                .map(|cache| cache.empty_like()),
            // Its same-β exact-cache and rigid-tensor stores are its own too.
            search: Some(Arc::new(BmsSearchMember::new(lane))),
            ..self.clone()
        }
    }

    /// A start value is an upper bound on its basin's minimum, never a lower
    /// bound, so no start comparison can skip a basin. On gnomon#2359's 200-row
    /// calibration the fit's own start publishes a certified basin 1.49 nats above
    /// the one ρ = −2 reaches. Two positive-definite certified minima are not
    /// joined by any negative-curvature direction, so the saddle escape cannot
    /// reach the second from the first; each of these starts gets its own full,
    /// certified search and the lowest certified value wins.
    fn additional_outer_start_levels(&self) -> Vec<f64> {
        self.outer_start_levels
            .clone()
            .unwrap_or_else(|| super::family::DEFAULT_OUTER_START_LEVELS.to_vec())
    }
}

/// Absorb a score-warp or link-deviation basis into a warm-start fingerprint:
/// its presence, the span tables the row kernel evaluates, the monotonicity
/// rows, and the installed cross-block anchor correction (gam#3002).
fn fingerprint_bms_deviation(
    hasher: &mut gam_runtime::warm_start::Fingerprinter,
    deviation: Option<&super::deviation_runtime::DeviationRuntime>,
) {
    use super::deviation_runtime::{AnchorComponentTag, ParametricAnchorBlock};
    let Some(deviation) = deviation else {
        hasher.write_bool(false);
        return;
    };
    hasher.write_bool(true);
    hasher.write_usize(deviation.degree);
    hasher.write_usize(deviation.value_span_degree);
    hasher.write_usize(deviation.basis_dim);
    hasher.write_f64(deviation.monotonicity_eps);
    hasher.write_f64_array1(&deviation.endpoint_points);
    hasher.write_f64_array2(&deviation.span_c0);
    hasher.write_f64_array2(&deviation.span_c1);
    hasher.write_f64_array2(&deviation.span_c2);
    hasher.write_f64_array2(&deviation.span_c3);
    hasher.write_f64_array2(&deviation.monotonicity_constraint_rows);
    hasher.write_f64_array1(&deviation.right_boundary_value_row);
    match deviation.anchor_rows_at_training.as_ref() {
        Some(rows) => {
            hasher.write_bool(true);
            hasher.write_f64_array2(rows);
        }
        None => hasher.write_bool(false),
    }
    match deviation.installed_flex_block.as_ref() {
        Some(installed) => {
            hasher.write_bool(true);
            hasher.write_f64_array2(&installed.anchor_correction);
            hasher.write_usize(installed.anchor_components.len());
            for component in &installed.anchor_components {
                match component {
                    AnchorComponentTag::Parametric { block, ncols } => {
                        hasher.write_str(match block {
                            ParametricAnchorBlock::Marginal => "parametric-marginal",
                            ParametricAnchorBlock::Slope => "parametric-slope",
                        });
                        hasher.write_usize(*ncols);
                    }
                    AnchorComponentTag::FlexEvaluation { ncols } => {
                        hasher.write_str("flex-evaluation");
                        hasher.write_usize(*ncols);
                    }
                }
            }
        }
        None => hasher.write_bool(false),
    }
}

/// Absorb a latent-score covariance into a warm-start fingerprint as its
/// representation tag and the array that representation stores (gam#3002).
fn fingerprint_bms_covariance(
    hasher: &mut gam_runtime::warm_start::Fingerprinter,
    covariance: &MarginalSlopeCovariance,
) {
    match covariance.representation() {
        MarginalSlopeCovarianceRef::Diagonal(values) => {
            hasher.write_str("diagonal");
            hasher.write_f64_array1(values);
        }
        MarginalSlopeCovarianceRef::Full(values) => {
            hasher.write_str("full");
            hasher.write_f64_array2(values);
        }
        MarginalSlopeCovarianceRef::LowRank(values) => {
            hasher.write_str("low-rank");
            hasher.write_f64_array2(values);
        }
    }
}

impl CustomFamily for BernoulliMarginalSlopeFamily {
    fn independent_outer_search(
        &self,
    ) -> Option<
        &(dyn gam_problem::custom_family::IndependentOuterSearch<Self> + Sync),
    > {
        Some(self)
    }

    // Bernoulli marginal-slope fits have a genuine separation regime
    // (near-perfectly-classified rows). The self-limiting Jeffreys/Firth
    // curvature bounds the coefficient there, but it is armed only when the
    // unarmed fit proves it is needed (#979).
    fn joint_jeffreys_term_required(&self) -> bool {
        self.jeffreys_armed
    }

    // gam#3002: a persisted mode minimises `−ℓ(β) + ½βᵀS_λβ − τΦ(β)`, so its
    // record may be reused only on the same `ℓ`. The generic key already
    // carries the block specs (designs, offsets, penalties), the options and
    // `τ`; this fingerprint carries every other input of the Bernoulli
    // marginal-slope likelihood held on the family: the response, prior
    // weights and score, the latent law the row intercept is calibrated
    // against (with its training-row mixtures, which serde skips), the frailty
    // scale, the base link, the marginal and slope designs the row kernel
    // reads, the score-warp and link-deviation bases, the residual repair
    // block, and whether the Jeffreys prior is armed. Caches, the resource
    // policy and multistart state are numerics-only and stay out.
    fn persistent_warm_start_fingerprint(
        &self,
        specs: &[ParameterBlockSpec],
        options: &BlockwiseFitOptions,
    ) -> Option<String> {
        if !crate::marginal_slope_shared::parameter_block_specs_match_rows(specs, self.y.len())
            || !options.inner_tol.is_finite()
            || options.inner_tol <= 0.0
        {
            return None;
        }
        let mut hasher = gam_runtime::warm_start::Fingerprinter::new();
        hasher.write_str("bernoulli-marginal-slope-family");
        hasher.write_f64_array1(&self.y);
        hasher.write_f64_array1(&self.weights);
        hasher.write_f64_array1(&self.z);
        hasher.write_str(&serde_json::to_string(&self.latent_measure).ok()?);
        if let LatentMeasureKind::LocalEmpirical {
            train_row_mixtures, ..
        } = &self.latent_measure
        {
            hasher.write_usize(train_row_mixtures.len());
            for row in train_row_mixtures.iter() {
                hasher.write_usize(row.len());
                for &(component, weight) in row {
                    hasher.write_usize(component);
                    hasher.write_f64(weight);
                }
            }
        }
        match self.gaussian_frailty_sd {
            Some(value) => {
                hasher.write_bool(true);
                hasher.write_f64(value);
            }
            None => hasher.write_bool(false),
        }
        hasher.write_str(&serde_json::to_string(&self.base_link).ok()?);
        gam_custom_family::hash_cf_design_matrix(&mut hasher, &self.marginal_design).ok()?;
        gam_custom_family::hash_cf_design_matrix(&mut hasher, &self.slope_design).ok()?;
        fingerprint_bms_deviation(&mut hasher, self.score_warp.as_ref());
        fingerprint_bms_deviation(&mut hasher, self.link_dev.as_ref());
        match self.residual.as_deref() {
            Some(residual) => {
                hasher.write_bool(true);
                hasher.write_f64_array2(&residual.features);
                hasher.write_str(&serde_json::to_string(&residual.geometry).ok()?);
                // The field the row kernel reads: its pooled covariance and,
                // when conditional, the covariance materialised at each row.
                fingerprint_bms_covariance(&mut hasher, residual.field.pooled_covariance());
                let rows = residual.field.materialised_rows();
                hasher.write_bool(rows.is_some());
                if let Some(rows) = rows {
                    hasher.write_usize(rows);
                    for row in 0..rows {
                        fingerprint_bms_covariance(&mut hasher, residual.field.at_row(row));
                    }
                }
            }
            None => hasher.write_bool(false),
        }
        hasher.write_bool(self.jeffreys_armed);
        Some(hasher.finish_hex())
    }

    fn exact_newton_joint_hessian_beta_dependent(&self) -> bool {
        true
    }

    // Historically the link-deviation basis used a β-dependent moment anchor
    // (empirical at the rigid-pilot η₀); as PIRLS drifted η away from η₀,
    // `Σᵢ wᵢ b(η_currentᵢ)` re-acquired a constant component aliased with
    // the location intercept, collapsing σ_min(joint H+S) to ridge_floor and
    // leaking spurious terms into d log|H|/dρ. The basis is now constructed
    // with a β-INDEPENDENT smoothness-penalty null-space drop (see
    // `DeviationRuntime::try_new` and
    // `smoothness_nullspace_orthogonal_complement` in `deviation_runtime.rs`):
    // the basis structurally cannot represent polynomials of degree
    // `< max_penalty_derivative_order`, so the location block's intercept and
    // any unpenalized location-linear absorb constants/linears in η at every
    // PIRLS iteration. With `S` full-rank on the transformed basis,
    // `σ_min(H+S) ≥ smallest positive eigenvalue of S` — orders of magnitude
    // above ridge_floor — so the original "near-null direction" no longer
    // appears. We retain `HardPseudo` for the exact-newton outer hessian
    // path because numerical rounding can still leave eigenvalues that are
    // very small (though no longer at the floor); excluding σ ≤ ε from both
    // log|H| and its gradient consistently is harmless when there is no
    // genuine null space and remains correct if a residual one ever
    // re-appears (defense in depth, mirroring
    // BinomialLocationScaleWiggleFamily).
    fn pseudo_logdet_mode(&self) -> crate::custom_family::PseudoLogdetMode {
        crate::custom_family::PseudoLogdetMode::HardPseudo
    }

    /// #979/#1040 (binary twin of the survival-MS hang): engage the inner
    /// self-vanishing Levenberg–Marquardt μ on a FULL-RANK-but-ILL-CONDITIONED
    /// penalized Hessian, not only on a rank-deficient one.
    ///
    /// When a flex deviation block is active (`score_warp` / `link_dev`) the
    /// joint inner solve takes the CONSTRAINED active-set QP path
    /// (`block_linear_constraints` emits the structural monotonicity rows). The
    /// marginal and slope surfaces share one matern PC basis, so even with
    /// the β-independent null-space drop that lifts `σ_min(H+S)` off `ridge_floor`
    /// (see `pseudo_logdet_mode` above), `H_pen` stays full-rank yet severely
    /// ill-conditioned (cond ≫ 1e4) for the probit-over-2–3-PCs fits. With the
    /// constrained Levenberg floor gated on `nullity > 0` ALONE, the near-null
    /// mode is undamped: the active-set minimiser is unique only to round-off
    /// along it, the proposal slides an O(1) step every cycle, `step_inf` never
    /// exhausts, the KKT / constrained-fixed-point certificate never fires, and
    /// the inner joint-Newton grinds its full cycle budget on EVERY literal-seed
    /// and solver ρ evaluation — the repeated inner-solve cost behind #979.
    /// The self-vanishing μ
    /// (∝ projected KKT residual → 0 at the fixed point) gives the near-null
    /// mode a tiny positive curvature so the minimiser is unique and `step_inf`
    /// exhausts, WITHOUT moving the converged β (the link-deviation / slope
    /// target is preserved exactly). Applied only when genuinely ill-conditioned
    /// (`cond > LEVENBERG_ILL_CONDITIONING_THRESHOLD`); the rigid
    /// (no-flex / unconstrained) fit keeps the EXACT undamped Newton/KKT solve
    /// and its quadratic convergence.
    fn levenberg_on_ill_conditioning(&self) -> bool {
        true
    }

    fn exact_outer_derivative_order(
        &self,
        specs: &[ParameterBlockSpec],
        options: &BlockwiseFitOptions,
    ) -> crate::custom_family::ExactOuterDerivativeOrder {
        use crate::custom_family::ExactOuterDerivativeOrder;

        // This reports CAPABILITY, so the caller's `use_outer_hessian` /
        // subsample choices must not change the answer. The options are still
        // a precondition of the reported order being usable: the declared
        // order is consumed against the outer convergence test, and a
        // non-finite or negative outer tolerance would make that test
        // meaningless. Reject it here rather than downstream — the same check
        // `assert_valid_options` bottoms out in on the trait's own
        // options-carrying entry points.
        assert!(
            options.outer_tol.is_finite() && options.outer_tol >= 0.0,
            "BernoulliMarginalSlopeFamily exact outer derivative order: \
             outer_tol must be finite and non-negative"
        );

        let flex_active = self.score_warp.is_some() || self.link_dev.is_some();
        let dense_available = self.outer_hyper_hessian_dense_available(specs);
        let hvp_available = self.outer_hyper_hessian_hvp_available(specs);
        // FLEX (`score_warp` / `link_dev`) advertises the EXACT matrix-free
        // profiled outer θ-HVP just like the rigid path: the operator is
        // assembled from the family's directional-derivative kernels and
        // reuses the flex row stream once per Hv (near-gradient cost), so the
        // outer Newton/ARC loop converges in a couple of iterations rather
        // than the several full-inner-resolve BFGS line searches a first-order
        // demotion would pay. The REML/LAML optimum is unchanged; only the
        // outer optimizer geometry improves. When the HVP operator is not
        // available we still fall through to the gradient-only route below.
        if !dense_available && !hvp_available {
            if log_exact_work(self.y.len()) {
                log::debug!(
                    "[BMS outer-derivative-policy] n={} p={} flex={} order=First reason=no-outer-hessian dense_available={} outer_hvp_available={}",
                    self.y.len(),
                    specs.iter().map(|spec| spec.design.ncols()).sum::<usize>(),
                    flex_active,
                    dense_available,
                    hvp_available,
                );
            }
            return ExactOuterDerivativeOrder::First;
        }

        assert!(
            crate::custom_family::validate_blockspec_consistency(specs).is_ok(),
            "BernoulliMarginalSlopeFamily exact outer derivative order: \
             inconsistent parameter block specs"
        );
        let order = ExactOuterDerivativeOrder::Second;
        if log_exact_work(self.y.len()) {
            let p_total = specs.iter().map(|spec| spec.design.ncols()).sum::<usize>();
            let inner_pcg_attempt =
                crate::custom_family::JointHessianWork::row_pullback(self.y.len() as u64, p_total as u64)
                    .pcg_attempt(p_total);
            let workspace_available = self.inner_coefficient_hessian_hvp_available(specs);
            let inner_route = if workspace_available {
                "workspace"
            } else {
                "direct-dense"
            };
            log::debug!(
                "[BMS outer-derivative-policy] n={} p={} flex={} order={:?} declared_hessian=analytic outer_hessian_requested={} outer_subsample={} inner_route={} inner_pcg_attempt={:?} dense_available={} outer_hvp_available={}",
                self.y.len(),
                p_total,
                flex_active,
                order,
                options.use_outer_hessian,
                options.outer_score_subsample.is_some(),
                inner_route,
                inner_pcg_attempt,
                dense_available,
                hvp_available,
            );
        }
        order
    }

    fn exact_newton_joint_psi_workspace_for_first_order_terms(&self) -> bool {
        true
    }

    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String> {
        self.validate_exact_monotonicity(block_states)?;
        self.evaluate_blockwise_exact_newton(block_states)
    }

    fn log_likelihood_only(&self, block_states: &[ParameterBlockState]) -> Result<f64, String> {
        Self::log_likelihood_only_with_options(self, block_states, &BlockwiseFitOptions::default())
    }

    /// Options-aware override: outer hyper-derivative callers may pass a row
    /// subsample via `outer_score_subsample`. Coefficient inner line searches
    /// inherit that caller-supplied row measure unchanged (preserving trust-region
    /// ratio consistency) and disable auto-install so no fresh mask can fire
    /// mid-iteration; the early-exit monotone lower-bound proof holds for any
    /// row set with non-negative weights, so the partial-NLL threshold is sound
    /// regardless of whether the inherited measure is full-data or subsampled.
    fn log_likelihood_only_with_options(
        &self,
        block_states: &[ParameterBlockState],
        options: &BlockwiseFitOptions,
    ) -> Result<f64, String> {
        Self::log_likelihood_only_with_options(self, block_states, options)
    }

    fn has_explicit_joint_hessian(&self) -> bool {
        true
    }

    /// The dense joint Hessian at every coefficient width, built in one row pass.
    /// No width favours reconstructing it from canonical Hessian-vector products;
    /// see `hessian_dense_forced` on the exact-Newton workspace.
    fn exact_newton_joint_hessian(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<Option<Array2<f64>>, String> {
        if self.residual_active() {
            let kern = ResidualDriveKernel::new(self.clone(), block_states.to_vec())?;
            let cache = build_row_kernel_cache(&kern, &crate::row_kernel::RowSet::All)?;
            return residual_hessian_dense(&kern, &cache).map(Some);
        }
        if !self.effective_flex_active(block_states)? {
            let kern = BernoulliRigidRowKernel::new(self.clone(), block_states.to_vec());
            let cache = build_row_kernel_cache(&kern, &crate::row_kernel::RowSet::All)?;
            return Ok(Some(row_kernel_hessian_dense(
                &kern,
                &cache,
                &crate::row_kernel::RowSet::All,
            )?));
        }

        // Build the dense joint Hessian by accumulating per-row primary
        // Hessians once per row and pulling each one back through the design
        // matrices via `BernoulliBlockHessianAccumulator::add_pullback`. The
        // earlier implementation materialized the dense matrix column-by-column
        // by calling `exact_newton_joint_hessian_matvec_from_cache` once per
        // unit basis vector, and each matvec re-ran
        // `lower_bms_flex_row_order2` (cell partition + cell-moment
        // evaluation + basis evaluation) for every row. That made the dense
        // build cost `slices.total * n * per_row_cell_work`. The flex
        // per-row work is direction-independent, so the column loop was
        // recomputing the same primary-space Hessian `slices.total` times.
        // For the bern_scorewarp / bern_sw_frailty integration cases the
        // outer factor of `slices.total ≈ 35` blew the optimizer past the
        // 240s timeout even on a 300-row dataset.
        //
        // The single-pass form below evaluates the per-row primary Hessian
        // exactly once per row and lets the existing accumulator distribute
        // every (a, b) entry into the marginal/slope/h/w block targets.
        let cache = self.build_exact_eval_cache_with_order(block_states)?;
        self.exact_newton_joint_hessian_dense_from_cache(block_states, &cache)
            .map(Some)
    }

    fn exact_newton_joint_gradient_evaluation(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
    ) -> Result<Option<ExactNewtonJointGradientEvaluation>, String> {
        crate::custom_family::validate_blockspec_consistency(specs).map_err(|err| {
            format!("BernoulliMarginalSlopeFamily exact Newton joint gradient evaluation: {err}")
        })?;
        self.validate_exact_monotonicity(block_states)?;
        if self.residual_active() {
            // The tangent Jacobian's `v` row is `2Σ_rrβ`, so the generic
            // gradient pullback is exact; only the Hessian channels carry the
            // curvature of `v`.
            let kern = ResidualDriveKernel::new(self.clone(), block_states.to_vec())?;
            let cache = build_row_kernel_cache(&kern, &crate::row_kernel::RowSet::All)?;
            return Ok(Some(ExactNewtonJointGradientEvaluation {
                log_likelihood: row_kernel_log_likelihood(&cache, &crate::row_kernel::RowSet::All),
                gradient: Self::exact_newton_score_from_objective_gradient(row_kernel_gradient(
                    &kern,
                    &cache,
                    &crate::row_kernel::RowSet::All,
                )),
            }));
        }
        if !self.effective_flex_active(block_states)? {
            let kern = BernoulliRigidRowKernel::new(self.clone(), block_states.to_vec());
            let cache = build_row_kernel_cache(&kern, &crate::row_kernel::RowSet::All)?;
            return Ok(Some(ExactNewtonJointGradientEvaluation {
                log_likelihood: row_kernel_log_likelihood(&cache, &crate::row_kernel::RowSet::All),
                gradient: Self::exact_newton_score_from_objective_gradient(row_kernel_gradient(
                    &kern,
                    &cache,
                    &crate::row_kernel::RowSet::All,
                )),
            }));
        }

        let cache = self.build_exact_eval_cache_with_order(block_states)?;
        self.exact_newton_joint_gradient_evaluation_from_cache(block_states, &cache)
            .map(Some)
    }

    fn requires_joint_outer_hyper_path(&self) -> bool {
        true
    }

    fn exact_newton_joint_hessian_workspace(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
    ) -> Result<Option<Arc<dyn ExactNewtonJointHessianWorkspace>>, String> {
        crate::custom_family::validate_blockspec_consistency(specs).map_err(|err| {
            format!("BernoulliMarginalSlopeFamily exact Newton joint Hessian workspace: {err}")
        })?;
        if self.residual_active() {
            // The residual kernel's Hessian carries the curvature of its
            // quadratic primary, which the generic matrix-free workspace does
            // not see; the exact dense channels serve the solver instead.
            return Ok(None);
        }
        if !self.effective_flex_active(block_states)? {
            // Rigid path: use generic RowKernel<2> operator
            let kern = BernoulliRigidRowKernel::new(self.clone(), block_states.to_vec());
            Ok(Some(Arc::new(RowKernelHessianWorkspace::new(kern)?)))
        } else {
            // Flex path: keep existing workspace for variable-K primary space
            Ok(Some(Arc::new(
                BernoulliMarginalSlopeExactNewtonJointHessianWorkspace::new(
                    self.clone(),
                    block_states.to_vec(),
                    BlockwiseFitOptions::default(),
                )?,
            )))
        }
    }

    fn exact_newton_joint_hessian_workspace_with_options(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        options: &BlockwiseFitOptions,
    ) -> Result<Option<Arc<dyn ExactNewtonJointHessianWorkspace>>, String> {
        crate::custom_family::validate_blockspec_consistency(specs).map_err(|err| {
            format!(
                "BernoulliMarginalSlopeFamily exact Newton joint Hessian workspace with options: {err}"
            )
        })?;
        if self.residual_active() {
            // See `exact_newton_joint_hessian_workspace`: the residual block is
            // served by the exact dense channels, full data only.
            return Ok(None);
        }
        if !self.effective_flex_active(block_states)? {
            // Rigid path: RowKernel<2> operator wired through the supplied
            // `RowSet`. With no outer subsample this is `RowSet::All`
            // (full-data, bit-identical to the pre-threading behaviour);
            // with an outer subsample installed, the cache and every
            // assembly function honour it uniformly via the Horvitz–Thompson
            // weights carried on each `WeightedOuterRow`.
            let kern = BernoulliRigidRowKernel::new(self.clone(), block_states.to_vec());
            let rows = crate::row_kernel::row_set_from_options(options, self.y.len());
            Ok(Some(Arc::new(RowKernelHessianWorkspace::with_rows(
                kern, rows,
            )?)))
        } else {
            // Flex path: store the options on the workspace so the
            // directional-derivative methods route through the
            // `_with_options` helpers and pick up the outer-row subsample.
            Ok(Some(Arc::new(
                BernoulliMarginalSlopeExactNewtonJointHessianWorkspace::new(
                    self.clone(),
                    block_states.to_vec(),
                    options.clone(),
                )?,
            )))
        }
    }

    fn inner_coefficient_hessian_hvp_available(&self, specs: &[ParameterBlockSpec]) -> bool {
        // The workspace impl above returns `Some(workspace)` on the rigid path
        // (a `RowKernelHessianWorkspace`) and the flex path (a
        // `BernoulliMarginalSlopeExactNewtonJointHessianWorkspace`), and both
        // route the joint Hessian through Hv operators rather than dense
        // assembly. With the residual block it returns `None` and the dense
        // channels serve the solve, so no Hv workspace is advertised then.
        // This advertises β-space representation support only; it does not
        // imply a profiled outer θ-HVP.
        !self.residual_active() && parameter_block_specs_match_rows(specs, self.y.len())
    }

    fn outer_hyper_hessian_hvp_available(&self, specs: &[ParameterBlockSpec]) -> bool {
        // Binary twin of `SurvivalMarginalSlopeFamily`: the exact profiled
        // outer Hessian over θ=(ρ,ψ[,log σ]) is applied matrix-free, without
        // pairwise θθ materialization. The coefficient-Hessian drift terms
        // (D_β H[u_k]) come from `exact_newton_joint_hessian_directional_derivative`
        // and `...second_directional_derivative`; the ψ-drift terms come from
        // `exact_newton_joint_psi_terms`; the joint mode response H u_k = −g_k
        // is solved through the inner Hv workspace. The generic exact
        // joint-hyper assembler in `custom_family::outer_objective` consumes
        // these directional kernels to produce an
        // `HessianOperator`, so advertising this capability lifts the
        // outer-derivative order to `Second` and routes the planner to ARC /
        // exact outer Newton instead of BFGS — converging the outer ρ-loop in
        // ≤ a couple of iterations rather than several BFGS line searches, each
        // of which costs a full inner re-solve. The operator is the EXACT
        // analytic θ-HVP (no finite differences, no quasi-Newton surrogate),
        // so the REML/LAML optimum is bit-identical to the first-order path.
        parameter_block_specs_match_rows(specs, self.y.len())
    }

    // The residual block builds no workspace: its gradient and log-likelihood
    // come from `exact_newton_joint_gradient_evaluation` and `evaluate`.
    fn inner_joint_workspace_gradient_available(&self, specs: &[ParameterBlockSpec]) -> bool {
        !self.residual_active() && parameter_block_specs_match_rows(specs, self.y.len())
    }

    fn inner_joint_workspace_log_likelihood_available(&self, specs: &[ParameterBlockSpec]) -> bool {
        !self.residual_active() && parameter_block_specs_match_rows(specs, self.y.len())
    }

    fn exact_newton_joint_hessian_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        if self.residual_active() {
            let sl = d_beta_flat.as_slice().ok_or("non-contiguous d_beta")?;
            let kern = ResidualDriveKernel::new(self.clone(), block_states.to_vec())?;
            return residual_hessian_directional_derivative(&kern, sl).map(Some);
        }
        if !self.effective_flex_active(block_states)? {
            let kern = BernoulliRigidRowKernel::new(self.clone(), block_states.to_vec());
            let sl = d_beta_flat.as_slice().ok_or("non-contiguous d_beta")?;
            crate::row_kernel::row_kernel_directional_derivative(
                &kern,
                &crate::row_kernel::RowSet::All,
                sl,
            )
            .map(Some)
        } else {
            let cache = self.build_exact_eval_cache(block_states)?;
            self.exact_newton_joint_hessian_directional_derivative_from_cache(
                block_states,
                d_beta_flat,
                &cache,
            )
        }
    }

    fn exact_newton_joint_hessiansecond_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        d_beta_u_flat: &Array1<f64>,
        d_beta_v_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        if self.residual_active() {
            let su = d_beta_u_flat.as_slice().ok_or("non-contiguous d_beta_u")?;
            let sv = d_beta_v_flat.as_slice().ok_or("non-contiguous d_beta_v")?;
            let kern = ResidualDriveKernel::new(self.clone(), block_states.to_vec())?;
            return residual_hessian_second_directional_derivative(&kern, su, sv).map(Some);
        }
        if !self.effective_flex_active(block_states)? {
            let kern = BernoulliRigidRowKernel::new(self.clone(), block_states.to_vec());
            let su = d_beta_u_flat.as_slice().ok_or("non-contiguous d_beta_u")?;
            let sv = d_beta_v_flat.as_slice().ok_or("non-contiguous d_beta_v")?;
            crate::row_kernel::row_kernel_second_directional_derivative(
                &kern,
                &crate::row_kernel::RowSet::All,
                su,
                sv,
            )
            .map(Some)
        } else {
            let cache = self.build_exact_eval_cache(block_states)?;
            self.exact_newton_joint_hessiansecond_directional_derivative_from_cache(
                block_states,
                d_beta_u_flat,
                d_beta_v_flat,
                &cache,
            )
        }
    }

    /// gam#2922: Jeffreys' prior is defined from the expected Fisher information, and
    /// `family_trait.rs` requires a non-canonical Bernoulli likelihood to override the
    /// observed joint Hessian the trait defaults to. The value, every coefficient
    /// derivative, the contracted trace Hessian, the third derivative and the explicit
    /// ψ motion are derivatives of the ONE expected information of
    /// `bms/expected_information.rs`. A fit with the residual repair block keeps the
    /// observed joint Hessian: its row kernel supplies only the observed derivatives.
    fn joint_jeffreys_information_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
    ) -> Result<Option<Array2<f64>>, String> {
        if self.residual_active() {
            return self.exact_newton_joint_hessian_with_specs(block_states, specs);
        }
        self.expected_information_specs_match(specs, "expected Jeffreys information")?;
        self.expected_jeffreys_information(block_states).map(Some)
    }

    fn joint_jeffreys_information_directional_derivative_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        if self.residual_active() {
            return self.exact_newton_joint_hessian_directional_derivative_with_specs(
                block_states,
                specs,
                d_beta_flat,
            );
        }
        // An untrusted, structurally-decoupled spec returns `None`, so the inner
        // Jeffreys term keeps its value-only contribution, as the observed drift did.
        if !self.outer_default_trustworthy_for_joint_hessian(specs)
            && !self.joint_hessian_is_structurally_coupled(block_states)?
        {
            return Ok(None);
        }
        self.expected_jeffreys_information_directional(block_states, d_beta_flat)
            .map(Some)
    }

    fn joint_jeffreys_information_second_directional_derivative_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        d_beta_u_flat: &Array1<f64>,
        d_beta_v_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        if self.residual_active() {
            return self.exact_newton_joint_hessian_second_directional_derivative_with_specs(
                block_states,
                specs,
                d_beta_u_flat,
                d_beta_v_flat,
            );
        }
        if !self.outer_default_trustworthy_for_joint_hessian(specs)
            && !self.joint_hessian_is_structurally_coupled(block_states)?
        {
            return Ok(None);
        }
        self.expected_jeffreys_information_second_directional(
            block_states,
            d_beta_u_flat,
            d_beta_v_flat,
        )
        .map(Some)
    }

    /// Every coefficient axis of the expected information's drift from one exact cache, where
    /// the trait default would rebuild it per axis (gam#2892).
    fn joint_jeffreys_information_directional_derivative_all_axes_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        if !self.outer_default_trustworthy_for_joint_hessian(specs)
            && !self.joint_hessian_is_structurally_coupled(block_states)?
        {
            return Ok(None);
        }
        if self.residual_active() {
            let kern = ResidualDriveKernel::new(self.clone(), block_states.to_vec())?;
            return residual_hessian_directional_derivative_all_axes(&kern).map(Some);
        }
        self.expected_jeffreys_information_all_axes(block_states, None)
            .map(Some)
    }

    /// `{D²_β I[d_beta_u, e_a]}` on every coefficient axis from one exact cache.
    fn joint_jeffreys_information_second_directional_all_axes_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        d_beta_u_flat: &Array1<f64>,
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        if !self.outer_default_trustworthy_for_joint_hessian(specs)
            && !self.joint_hessian_is_structurally_coupled(block_states)?
        {
            return Ok(None);
        }
        if self.residual_active() {
            let su = d_beta_u_flat
                .as_slice()
                .ok_or("non-contiguous d_beta_u for batched all-axes second directional")?;
            let kern = ResidualDriveKernel::new(self.clone(), block_states.to_vec())?;
            return residual_hessian_second_directional_derivative_all_axes(&kern, su).map(Some);
        }
        self.expected_jeffreys_information_all_axes(block_states, Some(d_beta_u_flat))
            .map(Some)
    }

    /// The expected information is not the observed joint Hessian, so no observed-source
    /// conditioning pre-check or observed-Hessian symmetry shortcut applies to it. The residual
    /// repair block's fit keeps the observed Hessian.
    fn joint_jeffreys_information_matches_observed_hessian(&self) -> bool {
        self.residual_active()
    }

    /// A design hyperparameter reshapes a marginal or slope design row and the log Gaussian
    /// frailty scale rescales the row index, and the expected information moves with either:
    /// `∂_ψ I|_β`. A flexible fit publishes no frailty-scale motion, as it publishes no observed one.
    fn joint_jeffreys_information_psi_derivative(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &crate::custom_family::CustomFamilyHyperLayout,
        psi_index: usize,
    ) -> Result<crate::custom_family::JeffreysInformationMotion<Array2<f64>>, String> {
        if let Some(declined) = self.residual_jeffreys_motion_declined() {
            return Ok(declined);
        }
        self.expected_information_specs_match(specs, "expected Jeffreys information psi derivative")?;
        let motion =
            self.expected_jeffreys_information_hyper_derivative(block_states, hyper_layout, psi_index)?;
        self.expected_information_motion(hyper_layout, &[psi_index], motion)
    }

    /// `{∂_ψ D_β I[e_a]|_β}` of the expected information on every coefficient axis.
    fn joint_jeffreys_information_psi_derivative_all_axes(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &crate::custom_family::CustomFamilyHyperLayout,
        psi_index: usize,
    ) -> Result<crate::custom_family::JeffreysInformationMotion<Vec<Array2<f64>>>, String> {
        if let Some(declined) = self.residual_jeffreys_motion_declined() {
            return Ok(declined);
        }
        self.expected_information_specs_match(specs, "expected Jeffreys information psi drift")?;
        let motion = self.expected_jeffreys_information_hyper_derivative_all_axes(
            block_states,
            hyper_layout,
            psi_index,
        )?;
        self.expected_information_motion(hyper_layout, &[psi_index], motion)
    }

    /// `∂_{ψ_i}∂_{ψ_j} I|_β` of the expected information along two hyperparameters.
    fn joint_jeffreys_information_psi_second_derivative(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &crate::custom_family::CustomFamilyHyperLayout,
        psi_i: usize,
        psi_j: usize,
    ) -> Result<crate::custom_family::JeffreysInformationMotion<Array2<f64>>, String> {
        if let Some(declined) = self.residual_jeffreys_motion_declined() {
            return Ok(declined);
        }
        self.expected_information_specs_match(specs, "expected Jeffreys information psi second derivative")?;
        let motion = self.expected_jeffreys_information_hyper_second_derivative(
            block_states,
            hyper_layout,
            psi_i,
            psi_j,
        )?;
        self.expected_information_motion(hyper_layout, &[psi_i, psi_j], motion)
    }

    /// `{∂_{ψ_i}∂_{ψ_j} D_β I[e_a]|_β}` of the expected information on every coefficient axis.
    fn joint_jeffreys_information_psi_second_derivative_all_axes(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &crate::custom_family::CustomFamilyHyperLayout,
        psi_i: usize,
        psi_j: usize,
    ) -> Result<crate::custom_family::JeffreysInformationMotion<Vec<Array2<f64>>>, String> {
        if let Some(declined) = self.residual_jeffreys_motion_declined() {
            return Ok(declined);
        }
        self.expected_information_specs_match(specs, "expected Jeffreys information psi pair drift")?;
        let motion = self.expected_jeffreys_information_hyper_second_derivative_all_axes(
            block_states,
            hyper_layout,
            psi_i,
            psi_j,
        )?;
        self.expected_information_motion(hyper_layout, &[psi_i, psi_j], motion)
    }

    /// `{∂_ψ D²_β I[direction, e_a]|_β}` of the expected information on every coefficient axis.
    fn joint_jeffreys_information_psi_directional_second_all_axes(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &crate::custom_family::CustomFamilyHyperLayout,
        psi_index: usize,
        direction: &Array1<f64>,
    ) -> Result<crate::custom_family::JeffreysInformationMotion<Vec<Array2<f64>>>, String> {
        if let Some(declined) = self.residual_jeffreys_motion_declined() {
            return Ok(declined);
        }
        self.expected_information_specs_match(specs, "expected Jeffreys information psi second drift")?;
        let motion = self.expected_jeffreys_information_hyper_directional_second_all_axes(
            block_states,
            hyper_layout,
            psi_index,
            direction,
        )?;
        self.expected_information_motion(hyper_layout, &[psi_index], motion)
    }

    /// The expected information's third coefficient derivative on every row: one
    /// contracted row fourth per row, rigid or flexible.
    fn jeffreys_third_information_derivative(
        &self,
    ) -> Option<&dyn crate::custom_family::JeffreysThirdInformationDerivative> {
        Some(self)
    }

    /// `∇²_β tr(W·I(β))` of the expected information for a caller-supplied full-joint
    /// trace weight `W`. The expected information's second derivative is not symmetric
    /// in all four slots, so the observed-Hessian shortcut `Σ_k s_k·H''[v_k, v_k]`
    /// does not apply; each row contributes `J_iᵀQ_iJ_i` from one contracted row third
    /// along `W_i·s` (`bms/expected_information.rs`).
    fn joint_jeffreys_information_contracted_trace_hessian_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        weight: &Array2<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        if !self.outer_default_trustworthy_for_joint_hessian(specs)
            && !self.joint_hessian_is_structurally_coupled(block_states)?
        {
            return Ok(None);
        }
        if self.residual_active() {
            // The residual fit keeps the observed information: contract the residual
            // kernel's generic second directional derivative along the weight's
            // eigendirections.
            let total = block_slices(self).total;
            if weight.dim() != (total, total) {
                return Err(format!(
                    "BMS joint_jeffreys_information_contracted_trace_hessian_with_specs: residual weight shape {:?} != ({total}, {total})",
                    weight.dim()
                ));
            }
            let mut symmetric = weight + &weight.t();
            symmetric.mapv_inplace(|value| 0.5 * value);
            let (scales, directions) =
                gam_linalg::faer_ndarray::FaerEigh::eigh(&symmetric, faer::Side::Lower).map_err(
                    |error| {
                        format!(
                            "BMS residual jeffreys contracted-trace: weight eigendecomposition failed: {error}"
                        )
                    },
                )?;
            let kern = ResidualDriveKernel::new(self.clone(), block_states.to_vec())?;
            let mut out = Array2::<f64>::zeros((total, total));
            for (index, &scale) in scales.iter().enumerate() {
                if scale == 0.0 {
                    continue;
                }
                let direction = directions.column(index).to_owned();
                let direction = direction.as_slice().ok_or("non-contiguous eigendirection")?;
                let second =
                    residual_hessian_second_directional_derivative(&kern, direction, direction)?;
                out.scaled_add(scale, &second);
            }
            return Ok(Some(out));
        }
        self.expected_jeffreys_information_contracted_trace_hessian(block_states, weight)
            .map(Some)
    }

    /// See [`Self::joint_jeffreys_information_contracted_trace_hessian_with_specs`]:
    /// available on the rigid and flexible paths alike.
    fn joint_jeffreys_information_contracted_trace_hessian_available(&self) -> bool {
        true
    }

    fn exact_newton_joint_psi_terms(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &crate::custom_family::CustomFamilyHyperLayout,
        psi_index: usize,
    ) -> Result<Option<ExactNewtonJointPsiTerms>, String> {
        match hyper_layout.axis(psi_index) {
            Some(crate::custom_family::CustomFamilyHyperAxis::Family { family_axis: 0 }) => {
                return self.sigma_exact_joint_psi_terms(block_states, specs);
            }
            Some(crate::custom_family::CustomFamilyHyperAxis::Family { family_axis }) => {
                return Err(format!(
                    "BernoulliMarginalSlopeFamily does not declare family hyper axis {family_axis}"
                ));
            }
            Some(crate::custom_family::CustomFamilyHyperAxis::DesignPenalty { .. }) => {}
            None => {
                return Err(format!(
                    "BernoulliMarginalSlopeFamily hyper axis {psi_index} is out of range for {} axes",
                    hyper_layout.len()
                ));
            }
        }
        let cache = self.build_exact_eval_cache(block_states)?;
        self.exact_newton_joint_psi_terms_from_cache(
            block_states,
            hyper_layout.design_derivative_blocks(),
            psi_index,
            &cache,
        )
    }

    fn exact_newton_joint_psisecond_order_terms(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &crate::custom_family::CustomFamilyHyperLayout,
        psi_i: usize,
        psi_j: usize,
    ) -> Result<Option<ExactNewtonJointPsiSecondOrderTerms>, String> {
        crate::custom_family::validate_blockspec_consistency(specs).map_err(|err| {
            format!("BernoulliMarginalSlopeFamily exact Newton joint psi second-order terms: {err}")
        })?;
        let axis_i = hyper_layout.axis(psi_i).ok_or_else(|| {
            format!(
                "BernoulliMarginalSlopeFamily hyper axis {psi_i} is out of range for {} axes",
                hyper_layout.len()
            )
        })?;
        let axis_j = hyper_layout.axis(psi_j).ok_or_else(|| {
            format!(
                "BernoulliMarginalSlopeFamily hyper axis {psi_j} is out of range for {} axes",
                hyper_layout.len()
            )
        })?;
        match (axis_i, axis_j) {
            (
                crate::custom_family::CustomFamilyHyperAxis::Family { family_axis: 0 },
                crate::custom_family::CustomFamilyHyperAxis::Family { family_axis: 0 },
            ) => {
                return self.sigma_exact_joint_psisecond_order_terms(block_states);
            }
            (
                crate::custom_family::CustomFamilyHyperAxis::Family { family_axis: 0 },
                crate::custom_family::CustomFamilyHyperAxis::DesignPenalty { .. },
            )
            | (
                crate::custom_family::CustomFamilyHyperAxis::DesignPenalty { .. },
                crate::custom_family::CustomFamilyHyperAxis::Family { family_axis: 0 },
            ) => {
                return Err("bernoulli marginal-slope mixed log-sigma/spatial hyper second derivatives require analytic cross-family terms"
                    .to_string());
            }
            (crate::custom_family::CustomFamilyHyperAxis::Family { family_axis }, _)
            | (_, crate::custom_family::CustomFamilyHyperAxis::Family { family_axis }) => {
                return Err(format!(
                    "BernoulliMarginalSlopeFamily does not declare family hyper axis {family_axis}"
                ));
            }
            (
                crate::custom_family::CustomFamilyHyperAxis::DesignPenalty { .. },
                crate::custom_family::CustomFamilyHyperAxis::DesignPenalty { .. },
            ) => {}
        }
        let cache = self.build_exact_eval_cache(block_states)?;
        self.exact_newton_joint_psisecond_order_terms_from_cache(
            block_states,
            hyper_layout.design_derivative_blocks(),
            psi_i,
            psi_j,
            &cache,
        )
    }

    fn exact_newton_joint_psihessian_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &crate::custom_family::CustomFamilyHyperLayout,
        psi_index: usize,
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        crate::custom_family::validate_blockspec_consistency(specs).map_err(|err| {
            format!(
                "BernoulliMarginalSlopeFamily exact Newton joint psi-Hessian directional derivative: {err}"
            )
        })?;
        match hyper_layout.axis(psi_index) {
            Some(crate::custom_family::CustomFamilyHyperAxis::Family { family_axis: 0 }) => {
                return self.sigma_exact_joint_psihessian_directional_derivative(
                    block_states,
                    d_beta_flat,
                );
            }
            Some(crate::custom_family::CustomFamilyHyperAxis::Family { family_axis }) => {
                return Err(format!(
                    "BernoulliMarginalSlopeFamily does not declare family hyper axis {family_axis}"
                ));
            }
            Some(crate::custom_family::CustomFamilyHyperAxis::DesignPenalty { .. }) => {}
            None => {
                return Err(format!(
                    "BernoulliMarginalSlopeFamily hyper axis {psi_index} is out of range for {} axes",
                    hyper_layout.len()
                ));
            }
        }
        let cache = self.build_exact_eval_cache(block_states)?;
        self.exact_newton_joint_psihessian_directional_derivative_from_cache(
            block_states,
            hyper_layout.design_derivative_blocks(),
            psi_index,
            d_beta_flat,
            &cache,
        )
    }

    fn exact_newton_joint_psihessian_second_directional_derivative_all_beta_axes(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &crate::custom_family::CustomFamilyHyperLayout,
        psi_index: usize,
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        if specs.len() != block_states.len()
            || specs.iter().zip(block_states).any(|(spec, state)| spec.design.ncols() != state.beta.len())
        {
            return Err("BMS third information derivative: coefficient blocks disagree with their specifications".to_string());
        }
        self.rigid_hyper_information_third_axes(
            block_states,
            hyper_layout,
            psi_index,
            None,
            Some(d_beta_flat),
            &BlockwiseFitOptions::default(),
        )
    }

    fn exact_newton_joint_psisecond_order_hessian_directional_derivative_all_beta_axes(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &crate::custom_family::CustomFamilyHyperLayout,
        psi_i: usize,
        psi_j: usize,
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        if specs.len() != block_states.len()
            || specs.iter().zip(block_states).any(|(spec, state)| spec.design.ncols() != state.beta.len())
        {
            return Err("BMS third information derivative: coefficient blocks disagree with their specifications".to_string());
        }
        self.rigid_hyper_information_third_axes(
            block_states,
            hyper_layout,
            psi_i,
            Some(psi_j),
            None,
            &BlockwiseFitOptions::default(),
        )
    }

    fn exact_newton_joint_psi_workspace(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &crate::custom_family::CustomFamilyHyperLayout,
    ) -> Result<Option<Arc<dyn ExactNewtonJointPsiWorkspace>>, String> {
        Ok(Some(Arc::new(
            crate::marginal_slope_shared::MarginalSlopeExactNewtonPsiWorkspace::new(
                BernoulliMarginalSlopeExactNewtonJointPsiWorkspace::new(
                    self.clone(),
                    block_states.to_vec(),
                    specs.to_vec(),
                    hyper_layout.clone(),
                    BlockwiseFitOptions::default(),
                )?,
            ),
        )))
    }

    fn exact_newton_joint_psi_workspace_with_options(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &crate::custom_family::CustomFamilyHyperLayout,
        options: &BlockwiseFitOptions,
    ) -> Result<Option<Arc<dyn ExactNewtonJointPsiWorkspace>>, String> {
        Ok(Some(Arc::new(
            crate::marginal_slope_shared::MarginalSlopeExactNewtonPsiWorkspace::new(
                BernoulliMarginalSlopeExactNewtonJointPsiWorkspace::new(
                    self.clone(),
                    block_states.to_vec(),
                    specs.to_vec(),
                    hyper_layout.clone(),
                    options.clone(),
                )?,
            ),
        )))
    }

    /// The residual repair block's coefficients are read directly by its row
    /// kernel against the training feature matrix and the joint covariance, so
    /// the coordinate is model content: no change of basis or width preserves
    /// the kernel's rebuild (gam#2924).
    fn block_coefficient_coordinate(
        &self,
        block_states: &[ParameterBlockState],
        block_index: usize,
        block_spec: &ParameterBlockSpec,
    ) -> crate::custom_family::CoefficientCoordinate {
        if self.residual_block_index() == Some(block_index) {
            return crate::custom_family::CoefficientCoordinate::Structural;
        }
        match self.block_linear_constraints(block_states, block_index, block_spec) {
            Ok(Some(_)) => crate::custom_family::CoefficientCoordinate::Structural,
            Ok(None) => crate::custom_family::CoefficientCoordinate::Spanning,
            Err(_) => crate::custom_family::CoefficientCoordinate::Structural,
        }
    }

    /// The structural monotonicity rows of the score-warp or link-deviation
    /// block; no other block is constrained. The rows come from the block's
    /// deviation runtime, so they constrain the block only if `spec` describes
    /// the block the solver carries and the rows have that block's width.
    fn block_linear_constraints(
        &self,
        block_states: &[ParameterBlockState],
        block_idx: usize,
        spec: &ParameterBlockSpec,
    ) -> Result<Option<ConstraintSet>, String> {
        let state = block_states.get(block_idx).ok_or_else(|| {
            format!(
                "bernoulli marginal-slope block constraints: block {block_idx} is out of range \
                 for {} blocks",
                block_states.len()
            )
        })?;
        let width = spec.design.ncols();
        if state.beta.len() != width {
            return Err(format!(
                "bernoulli marginal-slope block constraints: block {block_idx} carries {} \
                 coefficients but its design has {width} columns",
                state.beta.len()
            ));
        }
        let runtime = if self.score_block_index() == Some(block_idx) {
            self.score_warp.as_ref()
        } else if self.link_block_index() == Some(block_idx) {
            self.link_dev.as_ref()
        } else {
            None
        };
        let Some(runtime) = runtime else {
            return Ok(None);
        };
        let constraints = runtime.structural_monotonicity_constraints();
        if constraints.a.ncols() != width {
            return Err(format!(
                "bernoulli marginal-slope block constraints: block {block_idx}'s monotonicity \
                 rows have {} columns but its design has {width}",
                constraints.a.ncols()
            ));
        }
        Ok(Some(ConstraintSet::Dense(constraints)))
    }

    fn post_update_block_beta(
        &self,
        block_states: &[ParameterBlockState],
        block_idx: usize,
        block_spec: &ParameterBlockSpec,
        beta: Array1<f64>,
    ) -> Result<Array1<f64>, String> {
        assert!(!block_spec.name.is_empty());
        self.validate_exact_block_state_shapes(block_states)?;
        if block_idx >= block_states.len() {
            return Err(format!(
                "post-update block index {} out of range for {} blocks",
                block_idx,
                block_states.len()
            ));
        }
        if self.score_block_index().is_some_and(|idx| block_idx == idx)
            && let (Some(runtime), Some(score)) =
                (&self.score_warp, self.score_block_state(block_states)?)
        {
            let current = &score.beta;
            if current.len() != beta.len() {
                return Err(format!(
                    "score-warp post-update beta length mismatch: current={}, proposed={}",
                    current.len(),
                    beta.len()
                ));
            }
            // The constrained Newton/QP step enforces the structural monotone
            // rows, but the active-set solve and the subsequent line-search
            // arithmetic can land a few ulps outside the cone.  Keep the
            // accepted update on the feasible segment from the last certified
            // state instead of surfacing a spurious custom-family domain error.
            return project_monotone_feasible_beta(
                runtime,
                current,
                &beta,
                "score_warp_dev post-update",
            );
        }
        if self.link_block_index().is_some_and(|idx| block_idx == idx)
            && let (Some(runtime), Some(link)) =
                (&self.link_dev, self.link_block_state(block_states)?)
        {
            let current = &link.beta;
            if current.len() != beta.len() {
                return Err(format!(
                    "link-deviation post-update beta length mismatch: current={}, proposed={}",
                    current.len(),
                    beta.len()
                ));
            }
            // Same feasibility-preserving segment clamp as the score-warp
            // block: this is a globalization guard for the analytic linear
            // constraints, not an unconstrained post-hoc fit alteration.
            return project_monotone_feasible_beta(runtime, current, &beta, "link_dev post-update");
        }
        Ok(beta)
    }
}

impl BernoulliMarginalSlopeExactNewtonJointHessianWorkspace {
    pub(super) fn new(
        family: BernoulliMarginalSlopeFamily,
        block_states: Vec<ParameterBlockState>,
        options: BlockwiseFitOptions,
    ) -> Result<Self, String> {
        let started = std::time::Instant::now();
        let process_monitor_guard = gam_runtime::process_monitor::track_scope(format!(
            "BMS Hessian-workspace build n={} p={} subsample_rows={}",
            family.y.len(),
            block_slices(&family).total,
            options
                .outer_score_subsample
                .as_ref()
                .map_or(family.y.len(), |subsample| subsample.len())
        ));
        if log_exact_work(family.y.len()) {
            log::debug!(
                "[BMS Hessian-workspace] build start n={} p={} subsample_rows={}",
                family.y.len(),
                block_slices(&family).total,
                options
                    .outer_score_subsample
                    .as_ref()
                    .map_or(family.y.len(), |subsample| subsample.len())
            );
        }
        // Build (or reuse, at a bit-identical β) the exact-cache with per-row
        // primary Hessians materialized at construction time. The matrix-free
        // CG / inner-Newton loops contract these against many trial directions
        // at the same β, so caching the `r×r` blocks once amortizes the
        // cell-moment + flex-jet rebuild over every Hv product. The same-β
        // reuse store additionally elides the whole O(n·cells) build when the
        // outer loop revisits an already-evaluated β̂ (Value→ValueAndGradient at
        // one ρ, or a line-search ρ that maps back to a seen β̂).
        let cache = family.build_or_reuse_shared_exact_cache(&block_states, &options, true)?;
        if log_exact_work(family.y.len()) {
            log::debug!(
                "[BMS Hessian-workspace] build done n={} p={} primary_hessian_cache={} elapsed={:.3}s",
                family.y.len(),
                cache.slices.total,
                cache.row_primary_hessians.is_some(),
                started.elapsed().as_secs_f64()
            );
        }
        let workspace = Self::from_arc_cache(family, block_states, cache, options);
        drop(process_monitor_guard);
        workspace
    }

    pub(super) fn from_arc_cache(
        family: BernoulliMarginalSlopeFamily,
        block_states: Vec<ParameterBlockState>,
        cache: Arc<BernoulliMarginalSlopeExactEvalCache>,
        options: BlockwiseFitOptions,
    ) -> Result<Self, String> {
        Ok(Self {
            family,
            block_states,
            cache,
            matvec_calls: AtomicUsize::new(0),
            fused_gradient_dense: OnceLock::new(),
            #[cfg(target_os = "linux")]
            device_joint_gradient: OnceLock::new(),
            options,
        })
    }

    pub(super) fn fused_gradient_dense(
        &self,
    ) -> Result<Arc<ExactNewtonJointFusedDenseEvaluation>, String> {
        self.fused_gradient_dense
            .get_or_init(|| {
                #[cfg(target_os = "linux")]
                if let Some(gradient) = self.selected_device_joint_gradient()? {
                    let hessian = self
                        .selected_device_dense_hessian("fused_gradient_dense")?
                        .ok_or_else(|| {
                            "BMS fused_gradient_dense: selected device cache disappeared"
                                .to_string()
                        })?;
                    return Ok(Arc::new(ExactNewtonJointFusedDenseEvaluation {
                        gradient: ExactNewtonJointGradientEvaluation {
                            log_likelihood: gradient.log_likelihood,
                            gradient: gradient.gradient.clone(),
                        },
                        hessian,
                    }));
                }
                self.family
                    .exact_newton_joint_fused_gradient_dense_from_cache(
                        &self.block_states,
                        &self.cache,
                    )
                    .map(Arc::new)
            })
            .clone()
    }

    /// Pull back and reduce the canonical device-resident row value/gradient
    /// buffers exactly once. A selected CUDA path is fail-closed: launch,
    /// reduction, download, and shape errors are cached and propagated.
    #[cfg(target_os = "linux")]
    fn selected_device_joint_gradient(
        &self,
    ) -> Result<Option<Arc<ExactNewtonJointGradientEvaluation>>, String> {
        if self.cache.row_primary_hessians.device().is_none() {
            return Ok(None);
        }
        let expected = self.cache.slices.total;
        self.device_joint_gradient
            .get_or_init(|| {
                let reduced = self
                    .family
                    .selected_device_joint_gradient_from_cache(
                        &self.cache,
                        "joint_gradient_evaluation",
                    )?
                    .ok_or_else(|| {
                        "BMS joint_gradient_evaluation: selected device cache disappeared"
                            .to_string()
                    })?;
                if reduced.gradient.len() != expected {
                    return Err(format!(
                        "BMS joint_gradient_evaluation: device gradient len={} != p_total={expected}",
                        reduced.gradient.len()
                    ));
                }
                Ok(Arc::new(reduced))
            })
            .clone()
            .map(Some)
    }

    /// Materialize the joint Hessian from an already-selected device cache.
    /// Width selects between the direct dense CUDA kernel and bounded
    /// multi-RHS `H * I` inside `launch_bms_flex_row_dense`; every CUDA error
    /// propagates and therefore cannot reach the CPU fused evaluator.
    #[cfg(target_os = "linux")]
    fn selected_device_dense_hessian(
        &self,
        operation: &str,
    ) -> Result<Option<Array2<f64>>, String> {
        if self.cache.row_primary_hessians.device().is_none() {
            return Ok(None);
        }
        self.family
            .selected_device_dense_hessian_from_cache(&self.cache, operation)
    }

    /// Matrix-free inner-Newton/CG route for BMS flex.
    ///
    /// Auto-selected when the workspace's per-row primary Hessian cache is
    /// tiled or could not be materialized (`decide_row_primary_hessian_cache`
    /// declined it against the RAM budget). In that regime the dense joint-H
    /// build streams all `n` rows and pays the full flex row-kernel cost per
    /// chunk plus a BLAS-3 design-matrix gram on top; at large-scale shape
    /// (n≈195k, p≈44) that pushes one dense build past 60s while each HVP
    /// reuses the same row stream at ~gradient-pass cost (~3s). Serving an
    /// operator lets the inner solve try PCG within the dense build's cost and
    /// materialize only if CG has not converged by then
    /// (`JointHessianWork::pcg_attempt`). Both costs scale with `n`, so the
    /// cache plan, not a row count, chooses the representation (gam#2900).
    pub(super) fn matrix_free_inner_route(&self) -> bool {
        if self.cache.row_primary_hessians.is_tiled() {
            return true;
        }
        if self.cache.row_primary_hessians.is_some() {
            return false;
        }
        matches!(
            self.family.effective_flex_active(&self.block_states),
            Ok(true)
        )
    }
}

impl ExactNewtonJointHessianWorkspace for BernoulliMarginalSlopeExactNewtonJointHessianWorkspace {
    fn warm_up_outer_caches_for_mode(
        &self,
        eval_mode: gam_problem::EvalMode,
    ) -> Result<(), String> {
        match eval_mode {
            gam_problem::EvalMode::ValueOnly
            | gam_problem::EvalMode::ValueAndGradient
            | gam_problem::EvalMode::ValueGradientHessian => Ok(()),
        }
    }

    fn hessian_dense(&self) -> Result<Option<Array2<f64>>, String> {
        if self.matrix_free_inner_route() {
            // Route the inner-Newton solve through `hessian_matvec` /
            // `hessian_diagonal`. Callers that strictly need a dense matrix
            // (outer-Hessian assembly, logdet factor) reach the fused dense
            // build through `hessian_dense_forced`.
            if log_exact_work(self.family.y.len()) {
                log::debug!(
                    "[BMS inner] route=matrix-free-CG n={} p={} primary_hessian_cache_tiled={} reason=flex+row-primary-cache-not-pinned",
                    self.family.y.len(),
                    self.cache.slices.total,
                    self.cache.row_primary_hessians.is_tiled()
                );
            }
            return Ok(None);
        }
        // Device-resident state is a committed algorithm choice. The CUDA
        // implementation selects direct dense vs bounded multi-RHS H*I by
        // width and propagates every failure.
        #[cfg(target_os = "linux")]
        if self.cache.row_primary_hessians.device().is_some() {
            return self
                .fused_gradient_dense()
                .map(|fused| Some(fused.hessian.clone()));
        }
        if log_exact_work(self.family.y.len()) {
            log::debug!(
                "[BMS inner] route=dense n={} p={} primary_hessian_cache={}",
                self.family.y.len(),
                self.cache.slices.total,
                self.cache.row_primary_hessians.is_some()
            );
        }
        self.fused_gradient_dense()
            .map(|fused| Some(fused.hessian.clone()))
    }

    fn hessian_source_preference(&self) -> crate::custom_family::JointHessianSourcePreference {
        if self.matrix_free_inner_route() {
            crate::custom_family::JointHessianSourcePreference::Operator
        } else {
            crate::custom_family::JointHessianSourcePreference::Dense
        }
    }

    fn hessian_dense_forced(&self) -> Result<Option<Array2<f64>>, String> {
        // Callers that genuinely require a dense joint Hessian (e.g. outer
        // batched-gradient assembly that pulls back the dense `H_β`, or the LAML
        // logdet factorization in `materialize_joint_hessian_source`) bypass the
        // matrix-free route gate above. The fused row pass
        // is the structural direct-dense path here: it streams every row exactly
        // ONCE and uses BLAS-3 for the `XᵀWX` pullback — O(n·p²) total. The only
        // alternative for a consumer that needs the full dense matrix is
        // canonical-basis reconstruction `H·I`, which re-walks all `n` rows once
        // per column = `total` full-n passes = O(total·n·p). One pass beats
        // `total` passes at every scale, so there is NO size at which the matvec
        // reconstruction wins; the previous `total >= 512` early-return forced
        // exactly that losing path for the large-p outer logdet (the biobank BMS
        // rigid/flex fit at p in the hundreds). The matrix-free INNER solve never
        // calls `hessian_dense_forced` (it pulls HVPs through `hessian_matvec`),
        // so serving the structural one-pass build here does not regress the
        // inner solve it was designed to keep matrix-free.
        // Device-resident state stays on the selected CUDA algorithm. Wide
        // matrices use multi-RHS H*I rather than crossing to CPU.
        #[cfg(target_os = "linux")]
        if self.cache.row_primary_hessians.device().is_some() {
            return self
                .fused_gradient_dense()
                .map(|fused| Some(fused.hessian.clone()));
        }
        self.fused_gradient_dense()
            .map(|fused| Some(fused.hessian.clone()))
    }

    fn joint_log_likelihood_evaluation(&self) -> Result<Option<f64>, String> {
        #[cfg(target_os = "linux")]
        if let Some(gradient) = self.selected_device_joint_gradient()? {
            return Ok(Some(gradient.log_likelihood));
        }
        self.family
            .log_likelihood_from_exact_cache(&self.block_states, &self.cache)
            .map(Some)
    }

    fn joint_gradient_evaluation(
        &self,
    ) -> Result<Option<ExactNewtonJointGradientEvaluation>, String> {
        #[cfg(target_os = "linux")]
        if let Some(gradient) = self.selected_device_joint_gradient()? {
            return Ok(Some(ExactNewtonJointGradientEvaluation {
                log_likelihood: gradient.log_likelihood,
                gradient: gradient.gradient.clone(),
            }));
        }
        if !self.matrix_free_inner_route() {
            // The only current consumer of workspace-side joint gradients is
            // the exact joint-Newton path. On the dense inner route it will
            // request the dense Hessian in the same cycle, so build the fused
            // row pass once and let `hessian_dense` reuse it. When the
            // matrix-free inner route is active, the inner solver will pull
            // the Hessian through HVPs instead, so the gradient pass must
            // stay gradient-only and not force a dense build.
            return self.fused_gradient_dense().map(|fused| {
                Some(ExactNewtonJointGradientEvaluation {
                    log_likelihood: fused.gradient.log_likelihood,
                    gradient: fused.gradient.gradient.clone(),
                })
            });
        }
        self.family
            .exact_newton_joint_gradient_evaluation_from_cache(&self.block_states, &self.cache)
            .map(Some)
    }

    fn hessian_matvec_available(&self) -> bool {
        true
    }

    fn hessian_matvec(&self, beta_flat: &Array1<f64>) -> Result<Option<Array1<f64>>, String> {
        // Hv-action against the full coefficient Hessian is consumed by inner
        // PCG / inner-Newton paths (not outer-only score), so the row mask
        // does not apply here — keep full-data semantics.
        let call = self.matvec_calls.fetch_add(1, Ordering::Relaxed) + 1;
        let started = std::time::Instant::now();
        let process_monitor_guard = gam_runtime::process_monitor::track_scope(format!(
            "BMS Hessian-Hv call={call} n={} p={}",
            self.family.y.len(),
            self.cache.slices.total
        ));
        let result = self
            .family
            .exact_newton_joint_hessian_matvec_from_cache(
                beta_flat,
                &self.block_states,
                &self.cache,
            )
            .map(Some);
        if log_exact_work(self.family.y.len()) && (call <= 3 || call.is_power_of_two()) {
            log::debug!(
                "[BMS Hessian-Hv] call={} n={} p={} primary_hessian_cache={} elapsed={:.3}s",
                call,
                self.family.y.len(),
                self.cache.slices.total,
                self.cache.row_primary_hessians.is_some(),
                started.elapsed().as_secs_f64()
            );
        }
        drop(process_monitor_guard);
        result
    }

    fn hessian_matvec_into(&self, v: &Array1<f64>, out: &mut Array1<f64>) -> Result<bool, String> {
        let call = self.matvec_calls.fetch_add(1, Ordering::Relaxed) + 1;
        let started = std::time::Instant::now();
        let process_monitor_guard = gam_runtime::process_monitor::track_scope(format!(
            "BMS Hessian-Hv (into) call={call} n={} p={}",
            self.family.y.len(),
            self.cache.slices.total
        ));
        self.family
            .exact_newton_joint_hessian_matvec_from_cache_into(
                v,
                &self.block_states,
                &self.cache,
                out,
            )?;
        if log_exact_work(self.family.y.len()) && (call <= 3 || call.is_power_of_two()) {
            log::debug!(
                "[BMS Hessian-Hv] call={} n={} p={} primary_hessian_cache={} elapsed={:.3}s (into)",
                call,
                self.family.y.len(),
                self.cache.slices.total,
                self.cache.row_primary_hessians.is_some(),
                started.elapsed().as_secs_f64()
            );
        }
        drop(process_monitor_guard);
        Ok(true)
    }

    fn hessian_apply_mat(
        &self,
        v_cols: &Array2<f64>,
        out: &mut Array2<f64>,
    ) -> Result<bool, String> {
        let total = self.cache.slices.total;
        if v_cols.nrows() != total || out.nrows() != total {
            return Err(format!(
                "BMS hessian_apply_mat: row mismatch v_cols={}x{} out={}x{} expected rows={total}",
                v_cols.nrows(),
                v_cols.ncols(),
                out.nrows(),
                out.ncols()
            ));
        }
        if v_cols.ncols() != out.ncols() {
            return Err(format!(
                "BMS hessian_apply_mat: column mismatch v_cols has {} columns, out has {}",
                v_cols.ncols(),
                out.ncols()
            ));
        }
        let call = self.matvec_calls.fetch_add(1, Ordering::Relaxed) + 1;
        let started = std::time::Instant::now();
        let process_monitor_guard = gam_runtime::process_monitor::track_scope(format!(
            "BMS Hessian-Hv (mat) call={call} n={} p={} n_rhs={}",
            self.family.y.len(),
            total,
            v_cols.ncols()
        ));
        self.family
            .exact_newton_joint_hessian_matvec_mat_from_cache_into(
                v_cols,
                &self.block_states,
                &self.cache,
                out,
            )?;
        if log_exact_work(self.family.y.len()) && (call <= 3 || call.is_power_of_two()) {
            log::debug!(
                "[BMS Hessian-Hv] call={} n={} p={} n_rhs={} primary_hessian_cache={} elapsed={:.3}s (mat)",
                call,
                self.family.y.len(),
                total,
                v_cols.ncols(),
                self.cache.row_primary_hessians.is_some(),
                started.elapsed().as_secs_f64()
            );
        }
        drop(process_monitor_guard);
        Ok(true)
    }

    fn hessian_diagonal(&self) -> Result<Option<Array1<f64>>, String> {
        // Diagonal is consumed by inner preconditioners; full-data semantics
        // preserved (see `hessian_matvec`).
        self.family
            .exact_newton_joint_hessian_diagonal_from_cache(&self.block_states, &self.cache)
            .map(Some)
    }

    fn projected_second_correction_traces(
        &self,
        factor: &Array2<f64>,
        second_modes: &Array2<f64>,
        directions: &Array2<f64>,
        pairs: &[(usize, usize)],
    ) -> Result<Option<Array1<f64>>, String> {
        self.family
            .batched_second_correction_logdet_traces(
                &self.block_states,
                &self.cache,
                &self.options,
                factor,
                second_modes,
                directions,
                pairs,
            )
            .map(Some)
    }

    fn directional_derivative_operator(
        &self,
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Arc<dyn HyperOperator>>, String> {
        self.family
            .exact_newton_joint_hessian_directional_derivative_operator_from_cache_with_options(
                &self.block_states,
                d_beta_flat,
                &self.cache,
                &self.options,
            )
    }

    fn directional_derivative_operators(
        &self,
        d_beta_flats: &[Array1<f64>],
    ) -> Result<Vec<Option<Arc<dyn HyperOperator>>>, String> {
        self.family
            .exact_newton_joint_hessian_directional_derivative_operators_from_cache_with_options(
                &self.block_states,
                d_beta_flats,
                &self.cache,
                &self.options,
            )
    }

    fn directional_derivative(
        &self,
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        self.family
            .exact_newton_joint_hessian_directional_derivative_from_cache_with_options(
                &self.block_states,
                d_beta_flat,
                &self.cache,
                &self.options,
            )
    }

    /// Every canonical axis's Hessian derivative, served from this workspace's own exact cache.
    ///
    /// Without it, `custom_family_joint_jeffreys_term_from_workspace` declines. Each Jeffreys
    /// term then re-forms the information and its axes through the family, which for a flex
    /// fit rebuilds the exact cache at a β this workspace already holds (#979). The rigid path
    /// declines: its family route is one batched row-kernel pass and builds no flex cache. The
    /// family hook's trust gate refuses only an untrusted layout whose joint Hessian is
    /// block-diagonal. A flex layout never is, because its score-warp and link-deviation blocks
    /// enter every row's likelihood jointly with the marginal and slope blocks. Testing coupling
    /// here would re-form that Hessian through the family, which is the rebuild this hook exists
    /// to avoid.
    fn directional_derivative_all_axes(&self) -> Result<Option<Vec<Array2<f64>>>, String> {
        if !self.family.effective_flex_active(&self.block_states)? {
            return Ok(None);
        }
        let total = self.cache.slices.total;
        let mut axes = Vec::with_capacity(total);
        for index in 0..total {
            let mut axis = Array1::<f64>::zeros(total);
            axis[index] = 1.0;
            match self.directional_derivative(&axis)? {
                Some(derivative) => axes.push(derivative),
                None => return Ok(None),
            }
        }
        Ok(Some(axes))
    }

    fn second_directional_derivative_operator(
        &self,
        d_beta_u_flat: &Array1<f64>,
        d_beta_v_flat: &Array1<f64>,
    ) -> Result<Option<Arc<dyn HyperOperator>>, String> {
        self.family
            .exact_newton_joint_hessiansecond_directional_derivative_operator_from_cache_with_options(
                &self.block_states,
                d_beta_u_flat,
                d_beta_v_flat,
                &self.cache,
                &self.options,
            )
    }

    fn second_directional_derivative_operators(
        &self,
        d_beta_pairs: &[(Array1<f64>, Array1<f64>)],
    ) -> Result<Vec<Option<Arc<dyn HyperOperator>>>, String> {
        self.family
            .exact_newton_joint_hessiansecond_directional_derivative_operators_from_cache_with_options(
                &self.block_states,
                d_beta_pairs,
                &self.cache,
                &self.options,
            )
    }

    fn second_directional_derivative(
        &self,
        d_beta_u_flat: &Array1<f64>,
        d_beta_v_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        self.family
            .exact_newton_joint_hessiansecond_directional_derivative_from_cache_with_options(
                &self.block_states,
                d_beta_u_flat,
                d_beta_v_flat,
                &self.cache,
                &self.options,
            )
    }
}

impl BernoulliMarginalSlopeFamily {
    pub(super) fn row_factor_primary_projection(
        &self,
        row: usize,
        slices: &BlockSlices,
        primary: &PrimarySlices,
        factor: &Array2<f64>,
        out: &mut [f64],
    ) -> Result<(), String> {
        let rank = factor.ncols();
        if out.len() != primary.total * rank {
            return Err(format!(
                "primary projection scratch length {} != {}",
                out.len(),
                primary.total * rank
            ));
        }
        out.fill(0.0);
        for col in 0..rank {
            out[primary.q * rank + col] = self
                .marginal_design
                .dot_row_view(row, factor.slice(s![slices.marginal.clone(), col]));
            out[primary.slope * rank + col] = self
                .slope_design
                .dot_row_view(row, factor.slice(s![slices.slope.clone(), col]));
        }
        if let (Some(block_range), Some(primary_range)) = (slices.h.as_ref(), primary.h.as_ref()) {
            for (local, block_idx) in block_range.clone().enumerate() {
                let primary_idx = primary_range.start + local;
                for col in 0..rank {
                    out[primary_idx * rank + col] = factor[[block_idx, col]];
                }
            }
        }
        if let (Some(block_range), Some(primary_range)) = (slices.w.as_ref(), primary.w.as_ref()) {
            for (local, block_idx) in block_range.clone().enumerate() {
                let primary_idx = primary_range.start + local;
                for col in 0..rank {
                    out[primary_idx * rank + col] = factor[[block_idx, col]];
                }
            }
        }
        Ok(())
    }

    pub(super) fn row_primary_gram_from_projection(
        primary_total: usize,
        rank: usize,
        projection: &[f64],
    ) -> Vec<f64> {
        let mut gram = vec![0.0; primary_total * primary_total];
        for a in 0..primary_total {
            for b in 0..=a {
                let mut sum = 0.0;
                let a_base = a * rank;
                let b_base = b * rank;
                for col in 0..rank {
                    sum += projection[a_base + col] * projection[b_base + col];
                }
                gram[a * primary_total + b] = sum;
                gram[b * primary_total + a] = sum;
            }
        }
        gram
    }

    pub(super) fn row_primary_third_contracted_many_with_moments(
        &self,
        row: usize,
        block_states: &[ParameterBlockState],
        cache: &BernoulliMarginalSlopeExactEvalCache,
        row_ctx: &BernoulliMarginalSlopeRowExactContext,
        row_dirs: &[Array1<f64>],
    ) -> Result<Vec<Array2<f64>>, String> {
        let primary = &cache.primary;
        let r = primary.total;
        if row_dirs.is_empty() {
            return Ok(Vec::new());
        }
        if let Some((idx, dir)) = row_dirs.iter().enumerate().find(|(_, dir)| dir.len() != r) {
            return Err(format!(
                "bernoulli marginal-slope row third direction {idx} length {} != {r}",
                dir.len()
            ));
        }
        if row_dirs.len() == 1 {
            return Ok(vec![self.row_primary_third_contracted(
                row,
                block_states,
                cache,
                row_ctx,
                &row_dirs[0],
            )?]);
        }
        if row_dirs.iter().all(|dir| {
            Self::primary_direction_is_zero(dir, primary)
                || Self::single_primary_axis(dir, primary).is_some()
        }) {
            let zero = || Array2::<f64>::zeros((r, r));
            if row_dirs
                .iter()
                .all(|dir| Self::primary_direction_is_zero(dir, primary))
            {
                return Ok(row_dirs.iter().map(|_| zero()).collect());
            }
            if let Some(tensors) = self.flex_axis_third_tensors_for_row(block_states, cache, row)? {
                return Ok(row_dirs
                    .iter()
                    .map(|dir| {
                        if Self::primary_direction_is_zero(dir, primary) {
                            zero()
                        } else {
                            let (axis, scalar) = Self::single_primary_axis(dir, primary)
                                .expect("all directions checked as zero or single-axis");
                            let mut out = tensors.third[axis].clone();
                            out.mapv_inplace(|value| value * scalar);
                            out
                        }
                    })
                    .collect());
            }
        }
        if !self.effective_flex_active(block_states)? {
            let t = self.rigid_third_full_cached(block_states, cache, row)?;
            return row_dirs
                .iter()
                .map(|dir| {
                    let m = contract_third_full(t, dir[0], dir[1]);
                    let mut out = Array2::<f64>::zeros((2, 2));
                    out[[0, 0]] = m[0][0];
                    out[[0, 1]] = m[0][1];
                    out[[1, 0]] = m[1][0];
                    out[[1, 1]] = m[1][1];
                    Ok(out)
                })
                .collect();
        }
        if let Some(thirds) = self.with_empirical_flex_row(row, block_states, row_ctx, |lowered| {
            lowered.third(&row_dirs.iter().collect::<Vec<_>>())
        })? {
            return Ok(thirds);
        }
        // The contraction is linear in its direction. Past the row's `r` axes,
        // contract those once and read every direction off them, `T3[d] =
        // Σ_a d_a·T3[e_a]`, the way the rigid path reads its directions off
        // `rigid_third_full` (gam#2922).
        if row_dirs.len() > r {
            let axes = (0..r)
                .map(|axis| {
                    let mut unit = Array1::<f64>::zeros(r);
                    unit[axis] = 1.0;
                    unit
                })
                .collect::<Vec<_>>();
            let axis_thirds = self.row_primary_third_contracted_many_with_moments(
                row,
                block_states,
                cache,
                row_ctx,
                &axes,
            )?;
            return Ok(row_dirs
                .iter()
                .map(|dir| {
                    let mut out = Array2::<f64>::zeros((r, r));
                    for (&weight, third) in dir.iter().zip(&axis_thirds) {
                        if weight != 0.0 {
                            out.scaled_add(weight, third);
                        }
                    }
                    out
                })
                .collect());
        }
        if !row_ctx.intercept.is_finite() || !row_ctx.m_a.is_finite() || row_ctx.m_a <= 0.0 {
            return Err(
                "non-finite flexible row context in batched third-order contraction".to_string(),
            );
        }

        let point = self.primary_point_from_block_states(row, block_states, primary)?;
        let (q, b, beta_h_owned, beta_w_owned) = self.primary_point_components(&point, primary);
        let beta_h = beta_h_owned.as_ref();
        let beta_w = beta_w_owned.as_ref();
        let a = row_ctx.intercept;
        // Both latent laws sum the same cell contractions (gam#3290).
        let route = self.row_calibration_route(row, q, a, b, beta_h, beta_w)?;
        let marginal = route.marginal;
        let h_range = primary.h.as_ref();
        let w_range = primary.w.as_ref();
        let score_runtime = self.score_warp.as_ref();
        let link_runtime = self.link_dev.as_ref();
        let scale = self.probit_frailty_scale();
        let zero_family = vec![[0.0; 4]; r];
        let n_dirs = row_dirs.len();

        let mut f_a = 0.0;
        let mut f_aa = 0.0;
        let mut f_u = Array1::<f64>::zeros(r);
        let mut f_au = Array1::<f64>::zeros(r);
        let mut f_uv = Array2::<f64>::zeros((r, r));
        let mut f_a_dir = vec![0.0; n_dirs];
        let mut f_aa_dir = vec![0.0; n_dirs];
        let mut f_au_dir = vec![0.0; n_dirs * r];
        let mut f_uv_dir = vec![0.0; n_dirs * r * r];
        // Intercept a-chain of the second-order calibration moments; these are
        // direction-independent and promote the explicit directional moments to
        // TOTAL derivatives through the moving intercept root (#2347).
        let mut f_aaa = 0.0;
        let mut f_aau = Array1::<f64>::zeros(r);
        let mut f_auv = Array2::<f64>::zeros((r, r));

        let owned_cells;
        let standard_normal_cells: &[CachedDenestedCellMoments] = if route
            .empirical_cells
            .is_some()
        {
            &[]
        } else if let Some(cached) = self.row_cell_moments_for_third_degree15(cache, row)? {
            cached
        } else {
            let partitions = self.denested_partition_cells(a, b, beta_h, beta_w)?;
            owned_cells = partitions
                .into_iter()
                .map(|partition_cell| {
                    exact_kernel::evaluate_cell_derivative_moments_uncached(partition_cell.cell, 15)
                        .map(|state| CachedDenestedCellMoments {
                            partition_cell,
                            state,
                        })
                })
                .collect::<Result<Vec<_>, String>>()?;
            &owned_cells
        };
        let cells: Vec<CalibrationCell<'_>> = match route.empirical_cells.as_deref() {
            Some(empirical) => empirical.iter().map(CalibrationCell::Nodes).collect(),
            None => standard_normal_cells
                .iter()
                .map(CalibrationCell::Moments)
                .collect(),
        };

        Self::accumulate_primary_third_cell_moments(
            &cells,
            a,
            b,
            scale,
            r,
            h_range,
            w_range,
            score_runtime,
            link_runtime,
            &zero_family,
            row_dirs,
            "score-warp batched third direction",
            "link-wiggle batched third direction",
            &mut f_a,
            &mut f_aa,
            &mut f_u,
            &mut f_au,
            &mut f_uv,
            &mut f_a_dir,
            &mut f_aa_dir,
            &mut f_au_dir,
            &mut f_uv_dir,
            &mut f_aaa,
            &mut f_aau,
            &mut f_auv,
        )?;
        // A point-mass law has no moving boundary (see the fourth contraction).
        if route.empirical_cells.is_none() {
            self.add_standard_normal_flex_third_calibration_crossings(
                primary,
                a,
                b,
                standard_normal_cells,
                row_dirs,
                &mut f_aa,
                &mut f_au,
                &mut f_uv,
                &mut f_a_dir,
                &mut f_aa_dir,
                &mut f_au_dir,
                &mut f_uv_dir,
                &mut f_aaa,
                &mut f_aau,
                &mut f_auv,
            )?;
        }

        f_u[0] = -marginal.mu1;
        f_uv[[0, 0]] = -marginal.mu2;

        let inv_f_a = 1.0 / f_a;
        let mut a_u = Array1::<f64>::zeros(r);
        for u in 0..r {
            a_u[u] = -f_u[u] * inv_f_a;
        }
        let mut a_uv = Array2::<f64>::zeros((r, r));
        for u in 0..r {
            for v in u..r {
                let val =
                    -(f_uv[[u, v]] + f_au[u] * a_u[v] + f_au[v] * a_u[u] + f_aa * a_u[u] * a_u[v])
                        * inv_f_a;
                a_uv[[u, v]] = val;
                a_uv[[v, u]] = val;
            }
        }

        let z_obs = self.z[row];
        let u_obs = a + b * z_obs;
        let obs = self.observed_denested_cell_partials(row, a, b, beta_h, beta_w)?;
        let eta_val = eval_coeff4_at(&obs.coeff, z_obs);

        let mut g_u_fixed = vec![[0.0; 4]; r];
        let mut g_au_fixed = vec![[0.0; 4]; r];
        let mut g_bu_fixed = vec![[0.0; 4]; r];
        let mut g_aau_fixed = vec![[0.0; 4]; r];
        let mut g_abu_fixed = vec![[0.0; 4]; r];
        let mut g_bbu_fixed = vec![[0.0; 4]; r];

        g_u_fixed[1] = obs.dc_db;
        g_au_fixed[1] = obs.dc_dab;
        g_bu_fixed[1] = obs.dc_dbb;
        g_aau_fixed[1] = obs.dc_daab;
        g_abu_fixed[1] = obs.dc_dabb;
        g_bbu_fixed[1] = obs.dc_dbbb;

        if let (Some(h_range), Some(runtime)) = (h_range, score_runtime) {
            Self::for_each_deviation_basis_cubic_at(
                runtime,
                h_range,
                z_obs,
                "score-warp batched third observed",
                |_, idx, basis_span| {
                    fill_score_basis_cell_coeff_jet(
                        idx,
                        basis_span,
                        b,
                        scale,
                        &mut g_u_fixed,
                        &mut g_bu_fixed,
                    );
                    Ok(())
                },
            )?;
        }

        if let (Some(w_range), Some(runtime)) = (w_range, link_runtime) {
            Self::for_each_deviation_basis_cubic_at(
                runtime,
                w_range,
                u_obs,
                "link-wiggle batched third observed",
                |_, idx, basis_span| {
                    fill_link_basis_cell_coeff_jet(
                        idx,
                        basis_span,
                        a,
                        b,
                        scale,
                        &mut g_u_fixed,
                        &mut g_au_fixed,
                        &mut g_bu_fixed,
                        &mut g_aau_fixed,
                        &mut g_abu_fixed,
                        &mut g_bbu_fixed,
                    );
                    Ok(())
                },
            )?;
        }

        let g_jet = SparsePrimaryCoeffJetView::new(
            1,
            h_range,
            w_range,
            &g_u_fixed,
            &g_au_fixed,
            &g_bu_fixed,
            &g_aau_fixed,
            &g_abu_fixed,
            &g_bbu_fixed,
            &zero_family,
            &zero_family,
            &zero_family,
            &zero_family,
        );

        let g_a = eval_coeff4_at(&obs.dc_da, z_obs);
        let g_aa = eval_coeff4_at(&obs.dc_daa, z_obs);
        let g_aaa = eval_coeff4_at(&obs.dc_daaa, z_obs);
        let mut g_u = Array1::<f64>::zeros(r);
        let mut g_au = Array1::<f64>::zeros(r);
        let mut g_aau = Array1::<f64>::zeros(r);
        let mut g_uv = Array2::<f64>::zeros((r, r));
        let mut g_auv = Array2::<f64>::zeros((r, r));
        for u in 1..r {
            g_u[u] = eval_coeff4_at(&g_jet.first[u], z_obs);
            g_au[u] = eval_coeff4_at(&g_jet.a_first[u], z_obs);
            g_aau[u] = eval_coeff4_at(&g_jet.aa_first[u], z_obs);
        }
        for u in 1..r {
            for v in u..r {
                let second_coeff = g_jet.pair_from_b_family(g_jet.b_first, u, v, COEFF_SUPPORT_BHW);
                let val = eval_coeff4_at(&second_coeff, z_obs);
                g_uv[[u, v]] = val;
                g_uv[[v, u]] = val;

                let third_coeff = g_jet.pair_from_b_family(g_jet.ab_first, u, v, COEFF_SUPPORT_BW);
                let third_val = eval_coeff4_at(&third_coeff, z_obs);
                g_auv[[u, v]] = third_val;
                g_auv[[v, u]] = third_val;
            }
        }

        let eta_u = g_a * &a_u + &g_u;
        let mut eta_uv = Array2::<f64>::zeros((r, r));
        for u in 0..r {
            for v in u..r {
                let val = g_a * a_uv[[u, v]]
                    + g_aa * a_u[u] * a_u[v]
                    + g_au[u] * a_u[v]
                    + g_au[v] * a_u[u]
                    + g_uv[[u, v]];
                eta_uv[[u, v]] = val;
                eta_uv[[v, u]] = val;
            }
        }

        let y_i = self.y[row];
        let w_i = self.weights[row];
        let s_y = 2.0 * y_i - 1.0;
        let m = s_y * eta_val;
        let (k1, k2, k3, _) = signed_probit_neglog_derivatives_up_to_fourth(m, w_i)?;
        let u1 = s_y * k1;
        let u3 = s_y * k3;
        let mut out = (0..n_dirs)
            .map(|_| Array2::<f64>::zeros((r, r)))
            .collect::<Vec<_>>();

        for (dir_idx, dir) in row_dirs.iter().enumerate() {
            let dir_base = dir_idx * r * r;
            f_uv_dir[dir_base] = -dir[0] * marginal.mu3;

            let a_dir = a_u.dot(dir);
            let a_u_dir = a_uv.dot(dir);
            let g_dir_fixed = g_jet.directional_family(g_jet.first, dir, COEFF_SUPPORT_BHW);
            let g_a_dir_fixed = g_jet.directional_family(g_jet.a_first, dir, COEFF_SUPPORT_BW);
            let g_aa_dir_fixed = g_jet.directional_family(g_jet.aa_first, dir, COEFF_SUPPORT_BW);
            let g_dir = eval_coeff4_at(&g_dir_fixed, z_obs);
            let g_a_dir = eval_coeff4_at(&g_a_dir_fixed, z_obs);
            let g_aa_dir = eval_coeff4_at(&g_aa_dir_fixed, z_obs);
            let eta_dir = g_a * a_dir + g_dir;
            let eta_u_dir = eta_uv.dot(dir);
            let dg_a_dir = g_aa * a_dir + g_a_dir;
            let dg_aa_dir = g_aaa * a_dir + g_aa_dir;
            let mut dg_au_dir = Array1::<f64>::zeros(r);
            for u in 0..r {
                let coeff =
                    g_jet.param_directional_from_b_family(g_jet.ab_first, u, dir, COEFF_SUPPORT_BW);
                dg_au_dir[u] = g_aau[u] * a_dir + eval_coeff4_at(&coeff, z_obs);
            }

            for u in 0..r {
                for v in u..r {
                    // Promote the explicit (a-fixed) directional calibration
                    // moments to TOTAL directional derivatives through the
                    // moving intercept root: `d/d_dir f = f_dir_explicit +
                    // (∂f/∂a)·a_dir` with `∂f_a/∂a = f_aa`, `∂f_aa/∂a = f_aaa`,
                    // `∂f_au[p]/∂a = f_aau[p]`, `∂f_uv[l,r]/∂a = f_auv[l,r]`
                    // (#2347).
                    let fuvd = f_uv_dir[dir_base + u * r + v] + f_auv[[u, v]] * a_dir;
                    let f_au_dir_u = f_au_dir[dir_idx * r + u] + f_aau[u] * a_dir;
                    let f_au_dir_v = f_au_dir[dir_idx * r + v] + f_aau[v] * a_dir;
                    let f_aa_dir_total = f_aa_dir[dir_idx] + f_aaa * a_dir;
                    let f_a_dir_total = f_a_dir[dir_idx] + f_aa * a_dir;
                    let n_dir = fuvd
                        + f_au_dir_u * a_u[v]
                        + f_au[u] * a_u_dir[v]
                        + f_au_dir_v * a_u[u]
                        + f_au[v] * a_u_dir[u]
                        + f_aa_dir_total * a_u[u] * a_u[v]
                        + f_aa * (a_u_dir[u] * a_u[v] + a_u[u] * a_u_dir[v]);
                    let a_uv_dir = -(n_dir + f_a_dir_total * a_uv[[u, v]]) * inv_f_a;
                    let third_coeff = g_jet.pair_directional_from_bb_family(
                        g_jet.bb_first,
                        u,
                        v,
                        dir,
                        COEFF_SUPPORT_BW,
                    );
                    let dg_uv_dir = g_auv[[u, v]] * a_dir + eval_coeff4_at(&third_coeff, z_obs);
                    let eta_uv_dir = dg_a_dir * a_uv[[u, v]]
                        + g_a * a_uv_dir
                        + dg_aa_dir * a_u[u] * a_u[v]
                        + g_aa * (a_u_dir[u] * a_u[v] + a_u[u] * a_u_dir[v])
                        + dg_au_dir[u] * a_u[v]
                        + g_au[u] * a_u_dir[v]
                        + dg_au_dir[v] * a_u[u]
                        + g_au[v] * a_u_dir[u]
                        + dg_uv_dir;
                    let val = u3 * eta_u[u] * eta_u[v] * eta_dir
                        + k2 * (eta_uv[[u, v]] * eta_dir
                            + eta_u[u] * eta_u_dir[v]
                            + eta_u[v] * eta_u_dir[u])
                        + u1 * eta_uv_dir;
                    out[dir_idx][[u, v]] = val;
                    out[dir_idx][[v, u]] = val;
                }
            }
        }

        Ok(out)
    }

}

impl BernoulliMarginalSlopeExactNewtonJointPsiWorkspace {
    pub(super) fn new(
        family: BernoulliMarginalSlopeFamily,
        block_states: Vec<ParameterBlockState>,
        specs: Vec<ParameterBlockSpec>,
        hyper_layout: crate::custom_family::CustomFamilyHyperLayout,
        options: BlockwiseFitOptions,
    ) -> Result<Self, String> {
        if hyper_layout.family_axis_count() > 1 {
            return Err(format!(
                "BernoulliMarginalSlopeFamily declares one family hyper axis, got {}",
                hyper_layout.family_axis_count()
            ));
        }
        if hyper_layout.family_axis_count() == 1 && family.gaussian_frailty_sd.is_none() {
            return Err(
                "BernoulliMarginalSlopeFamily log-sigma axis requires Gaussian frailty".to_string(),
            );
        }
        if family.residual_active() && hyper_layout.len() > 0 {
            return Err(format!(
                "residual_columns (gam#2924) cannot be fitted with {} outer hyper axis(es): the \
                 residual row kernel differentiates only the smoothing coordinates; freeze spatial \
                 length scales and use a fixed frailty_sd",
                hyper_layout.len()
            ));
        }
        // Build (or reuse, at a bit-identical β) the exact-cache. This workspace
        // does not materialize per-row primary Hessians, so it keys a separate
        // store slot from the Hessian-workspace build.
        let cache = family.build_or_reuse_shared_exact_cache(&block_states, &options, false)?;
        // Prime the per-row uncontracted third-derivative tensor at workspace
        // construction (rigid path only). The build runs at top-level rayon
        // here, so the parallel row pass uses all cores. If we instead let
        // it run lazily inside `build_psi_hyper_coords` axis calls, those
        // calls are themselves at top level — so leaving lazy would also be
        // parallel — but priming here lifts the first-axis cost out of the
        // workspace's `first_order_terms` measurement. The warm-up writes the
        // `RayonSafeOnce` interior fields of the (possibly shared) cache; that
        // is idempotent and yields the same values across a shared `Arc`.
        if !family.effective_flex_active(&block_states)? {
            let warmed_third = family.rigid_third_full_cached(&block_states, cache.as_ref(), 0)?;
            ensure_finite_third_full_cache_row(
                warmed_third,
                "BernoulliMarginalSlopeExactNewtonJointPsiWorkspace third-cache warm-up",
            )?;
            // Outer-Hessian path consumes per-row fourth-tensor over every
            // (ψ-axis-i, ψ-axis-j) pair — prime here too so the 528-pair
            // sweep reads a populated cache instead of triggering the
            // 8-direction empirical jet on its first per-pair call.
            let warmed_fourth =
                family.rigid_fourth_full_cached(&block_states, cache.as_ref(), 0)?;
            ensure_finite_fourth_full_cache_row(
                warmed_fourth,
                "BernoulliMarginalSlopeExactNewtonJointPsiWorkspace fourth-cache warm-up",
            )?;
        }
        Ok(Self {
            family,
            block_states,
            specs,
            hyper_layout,
            cache,
            options,
        })
    }
}

impl gam_problem::ExactNewtonJointPsiAxisContractions
    for BernoulliMarginalSlopeExactNewtonJointPsiWorkspace
{
    fn hessian_all_beta_axes_contractions(
        &self,
        kernels: &dyn Fn() -> Vec<Array2<f64>>,
        mixed_weights: &[Array2<f64>],
    ) -> Result<Option<Vec<(Array2<f64>, Array1<f64>)>>, String> {
        // The same domain as the rigid all-beta-axes sweep: every axis a design
        // derivative, on a rigid link.
        let total = self.hyper_layout.len();
        if total == 0
            || self.hyper_layout.family_axis_count() != 0
            || self.family.effective_flex_active(&self.block_states)?
        {
            return Ok(None);
        }
        let mut axes: Vec<PsiAxisSpec> = Vec::with_capacity(total);
        for psi_index in 0..total {
            let Some((block_idx, local_idx)) =
                psi_derivative_location(self.hyper_layout.design_derivative_blocks(), psi_index)
            else {
                return Ok(None);
            };
            axes.push(self.family.resolve_psi_axis_spec(
                self.hyper_layout.design_derivative_blocks(),
                block_idx,
                local_idx,
            )?);
        }
        self.family
            .rigid_psi_hessian_all_beta_axes_contractions(
                &self.block_states,
                &axes,
                &self.cache,
                &self.options,
                &kernels(),
                mixed_weights,
            )
            .map(Some)
    }
}

impl crate::marginal_slope_shared::MarginalSlopePsiFamily
    for BernoulliMarginalSlopeExactNewtonJointPsiWorkspace
{
    fn hessian_second_directional_derivative_all_beta_axes(
        &self,
        psi_index: usize,
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        self.family.rigid_hyper_information_third_axes(
            &self.block_states,
            &self.hyper_layout,
            psi_index,
            None,
            Some(d_beta_flat),
            &self.options,
        )
    }

    fn second_order_hessian_directional_derivative_all_beta_axes(
        &self,
        psi_i: usize,
        psi_j: usize,
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        self.family.rigid_hyper_information_third_axes(
            &self.block_states,
            &self.hyper_layout,
            psi_i,
            Some(psi_j),
            None,
            &self.options,
        )
    }

    fn is_sigma_aux(&self, psi_index: usize) -> bool {
        self.hyper_layout.family_axis(psi_index) == Some(0)
    }

    fn sigma_first_order_terms(&self) -> Result<Option<ExactNewtonJointPsiTerms>, String> {
        self.family.sigma_exact_joint_psi_terms_with_options(
            &self.block_states,
            &self.specs,
            &self.options,
        )
    }

    fn psi_first_order_terms(
        &self,
        psi_index: usize,
    ) -> Result<Option<ExactNewtonJointPsiTerms>, String> {
        self.family
            .exact_newton_joint_psi_terms_from_cache_with_options(
                &self.block_states,
                self.hyper_layout.design_derivative_blocks(),
                psi_index,
                &self.cache,
                &self.options,
            )
    }

    fn psi_first_order_terms_all(&self) -> Result<Option<Vec<ExactNewtonJointPsiTerms>>, String> {
        let total = self.hyper_layout.len();
        if total == 0 {
            return Ok(Some(Vec::new()));
        }
        if self.hyper_layout.family_axis_count() != 0 {
            return Ok(None);
        }
        let mut axes: Vec<PsiAxisSpec> = Vec::with_capacity(total);
        for psi_index in 0..total {
            let Some((block_idx, local_idx)) =
                psi_derivative_location(self.hyper_layout.design_derivative_blocks(), psi_index)
            else {
                return Ok(None);
            };
            axes.push(self.family.resolve_psi_axis_spec(
                self.hyper_layout.design_derivative_blocks(),
                block_idx,
                local_idx,
            )?);
        }
        let results = self.family.run_psi_row_pass_for_axes(
            &self.block_states,
            &self.cache,
            &self.options,
            &axes,
        )?;
        Ok(Some(results))
    }

    fn psi_all_beta_axes_contractions(
        &self,
    ) -> Option<&dyn gam_problem::ExactNewtonJointPsiAxisContractions> {
        Some(self)
    }

    fn both_sigma_aux_second_order(&self, psi_i: usize, psi_j: usize) -> bool {
        self.hyper_layout.family_axis(psi_i) == Some(0)
            && self.hyper_layout.family_axis(psi_j) == Some(0)
    }

    fn sigma_second_order_terms(
        &self,
    ) -> Result<Option<ExactNewtonJointPsiSecondOrderTerms>, String> {
        self.family
            .sigma_exact_joint_psisecond_order_terms_with_options(&self.block_states, &self.options)
    }

    fn mixed_sigma_aux_second_order(
        &self,
    ) -> Result<Option<ExactNewtonJointPsiSecondOrderTerms>, String> {
        Err("bernoulli marginal-slope mixed log-sigma/spatial psi second derivatives require cross auxiliary terms; only pure log-sigma second derivatives are supported"
            .to_string())
    }

    fn psi_second_order_terms(
        &self,
        psi_i: usize,
        psi_j: usize,
    ) -> Result<Option<ExactNewtonJointPsiSecondOrderTerms>, String> {
        self.family
            .exact_newton_joint_psisecond_order_terms_from_cache_with_options(
                &self.block_states,
                self.hyper_layout.design_derivative_blocks(),
                psi_i,
                psi_j,
                &self.cache,
                &self.options,
            )
    }

    fn psi_second_order_terms_contracted(
        &self,
        alpha_psi: &[f64],
    ) -> Result<Option<gam_problem::ExactNewtonJointPsiSecondOrderContracted>, String> {
        self.family
            .exact_newton_joint_psisecond_order_terms_contracted_from_cache_with_options(
                &self.block_states,
                self.hyper_layout.design_derivative_blocks(),
                alpha_psi,
                &self.cache,
                &self.options,
            )
    }

    fn sigma_hessian_directional_derivative(
        &self,
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        self.family
            .sigma_exact_joint_psihessian_directional_derivative_with_options(
                &self.block_states,
                d_beta_flat,
                &self.options,
            )
    }

    fn hessian_directional_derivatives_all_beta_axes(
        &self,
        psi_index: usize,
        total: usize,
    ) -> Result<Option<Vec<gam_problem::DriftDerivResult>>, String> {
        use gam_problem::DriftDerivResult;
        if total != self.cache.slices.total {
            return Err(format!(
                "BMS psi derivative tensor: requested {total} coefficients, expected {}",
                self.cache.slices.total
            ));
        }
        let sigma = self.is_sigma_aux(psi_index);
        if !sigma && !self.family.effective_flex_active(&self.block_states)? {
            return self
                .family
                .rigid_psi_hessian_all_beta_axes(
                    &self.block_states,
                    self.hyper_layout.design_derivative_blocks(),
                    psi_index,
                    &self.cache,
                    &self.options,
                )
                .map(|axes| {
                    axes.map(|axes| axes.into_iter().map(DriftDerivResult::Dense).collect())
                });
        }
        // Auxiliary-scale and flexible-link models have additional primary
        // directions. Their exact directional operators retain that calculus.
        let mut axes = Vec::with_capacity(total);
        let mut direction = Array1::zeros(total);
        for axis in 0..total {
            direction[axis] = 1.0;
            let derivative = if sigma {
                self.sigma_hessian_directional_derivative(&direction)?
                    .map(DriftDerivResult::Dense)
            } else {
                self.psi_hessian_directional_derivative(psi_index, &direction)?
                    .map(DriftDerivResult::Operator)
            };
            let Some(derivative) = derivative else {
                return Ok(None);
            };
            axes.push(derivative);
            direction[axis] = 0.0;
        }
        Ok(Some(axes))
    }

    fn psi_hessian_directional_derivative(
        &self,
        psi_index: usize,
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Arc<dyn HyperOperator>>, String> {
        self.family
            .exact_newton_joint_psihessian_directional_derivative_operator_from_cache_with_options(
                &self.block_states,
                self.hyper_layout.design_derivative_blocks(),
                psi_index,
                d_beta_flat,
                &self.cache,
                &self.options,
            )
    }
}
