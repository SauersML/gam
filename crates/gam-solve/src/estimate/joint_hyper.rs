use super::*;

pub(crate) fn validate_joint_hyper_direction_shapes(
    x: &DesignMatrix,
    canonical_len: usize,
    theta: &Array1<f64>,
    rho_dim: usize,
    hyper_dirs: &[DirectionalHyperParam],
) -> Result<(), EstimationError> {
    if rho_dim > theta.len() {
        crate::bail_invalid_estim!(
            "rho_dim {} exceeds theta dimension {}",
            rho_dim,
            theta.len()
        );
    }

    let p = x.ncols();
    let psi_dim = theta.len() - rho_dim;
    if hyper_dirs.len() != psi_dim {
        crate::bail_invalid_estim!(
            "joint hyper-gradient derivative count mismatch: psi_dim={}, hyper_dirs={}",
            psi_dim,
            hyper_dirs.len()
        );
    }

    for (idx, hyper_dir) in hyper_dirs.iter().enumerate() {
        for component in hyper_dir.penalty_first_components() {
            if component.penalty_index >= canonical_len {
                crate::bail_invalid_estim!(
                    "penalty_index for dir {idx} out of bounds: {} >= {}",
                    component.penalty_index,
                    canonical_len
                );
            }
        }
        if hyper_dir.x_tau_original.nrows() != x.nrows() || hyper_dir.x_tau_original.ncols() != p {
            crate::bail_invalid_estim!(
                "X_tau[{idx}] must be {}x{}, got {}x{}",
                x.nrows(),
                p,
                hyper_dir.x_tau_original.nrows(),
                hyper_dir.x_tau_original.ncols()
            );
        }
        RemlState::validate_penalty_component_shapes(
            hyper_dir.penalty_first_components(),
            p,
            &format!("S_tau[{idx}]"),
        )?;
        if let Some(x2) = hyper_dir.x_tau_tau_original.as_ref() {
            if x2.len() != psi_dim {
                crate::bail_invalid_estim!(
                    "X_tau_tau[{idx}] length mismatch: expected {}, got {}",
                    psi_dim,
                    x2.len()
                );
            }
            for (j, x_ij) in x2.iter().enumerate() {
                let Some(x_ij) = x_ij.as_ref() else {
                    continue;
                };
                if x_ij.nrows() != x.nrows() || x_ij.ncols() != p {
                    crate::bail_invalid_estim!(
                        "X_tau_tau[{idx}][{j}] must be {}x{}, got {}x{}",
                        x.nrows(),
                        p,
                        x_ij.nrows(),
                        x_ij.ncols()
                    );
                }
            }
        }
        if let Some(s2) = hyper_dir.penaltysecond_componentrows() {
            if s2.len() != psi_dim {
                crate::bail_invalid_estim!(
                    "S_tau_tau[{idx}] length mismatch: expected {}, got {}",
                    psi_dim,
                    s2.len()
                );
            }
            for (j, components) in s2.iter().enumerate() {
                let Some(components) = components.as_ref() else {
                    continue;
                };
                RemlState::validate_penalty_component_shapes(
                    components,
                    p,
                    &format!("S_tau_tau[{idx}][{j}]"),
                )?;
            }
        }
    }

    Ok(())
}

/// The outer-λ-search conditioned response `(y − c)/s` for a caller that drives
/// [`ExternalJointHyperEvaluator`] directly, or `None` when this fit is off the
/// identity-link Gaussian conditioning path (borrow `y` verbatim).
///
/// # Why this is public (#2671)
///
/// `optimize_external_designwith_heuristic_log_lambdas_andwarm_start` — the
/// scalar-ρ route — conditions its response before building its `RemlState`
/// (#1000 centering, #1127 scaling) and reports `reml_score` as the outer value
/// OF THE CONDITIONED PROBLEM. The joint `[ρ, ψ]` spatial route builds its
/// `RemlState` here, from `y` verbatim, and its criterion is graded against the
/// scalar route's, so the two criteria agree only when both are formed on the
/// SAME conditioned response. While PIRLS charged a fixed stabilization ridge
/// `delta*||beta||^2` against a target of zero (removed in #2901 V22), the two
/// problems differed by `delta*(2*c*beta0 + c^2)` on the intercept axis and the
/// criteria disagreed by `(n/2)/D_p * delta*((beta0+c)^2 − beta0^2)` — MEASURED
/// `3.674e-8` at `c = mean(y) = 0.213` and `5.047e-5` after adding 10 to the
/// same response, against an agreement tolerance of `2.787e-8`. The joint route
/// must therefore condition through the SAME gate and the SAME arithmetic, which
/// is what this function exposes; re-deriving either at the call site is how
/// the two routes drifted apart in the first place.
///
/// The conditioning is exactly invertible and is applied for the hyperparameter
/// SEARCH only: the accept-fit re-fits the original response at the selected
/// `(λ̂, ψ̂)`, so every reported coefficient, fitted value and dispersion stays
/// on the user's scale.
pub fn gaussian_identity_outer_response_conditioning(
    x: &DesignMatrix,
    s_list: &[BlockwisePenalty],
    opts: &ExternalOptimOptions,
    y: ArrayView1<'_, f64>,
    w: ArrayView1<'_, f64>,
    offset: ArrayView1<'_, f64>,
) -> Result<Option<Array1<f64>>, EstimationError> {
    if let Some(message) = row_mismatch_message(y.len(), w.len(), x.nrows(), offset.len()) {
        crate::bail_invalid_estim!("{}", message);
    }
    let specs: Vec<PenaltySpec> = s_list.iter().map(PenaltySpec::from_blockwise_ref).collect();
    let conditioning = ParametricColumnConditioning::infer_from_penalty_specs(x, &specs);
    let (cfg, _) = resolved_external_config(opts)?;
    let has_linear_constraints = opts.linear_constraints.is_some();
    let center = crate::estimate::optimizer::gaussian_identity_response_center(
        &cfg,
        &conditioning,
        has_linear_constraints,
        y,
        w,
        offset,
    );
    let scale = crate::estimate::optimizer::gaussian_identity_response_scale(
        &cfg,
        &conditioning,
        has_linear_constraints,
        center.unwrap_or(0.0),
        y,
        w,
        offset,
    );
    Ok(crate::estimate::optimizer::conditioned_outer_response(
        center, scale, y,
    ))
}

pub struct ExternalJointHyperEvaluator<'a> {
    pub(crate) conditioning: ParametricColumnConditioning,
    pub(crate) reml_state: RemlState<'a>,
    /// Cached design revision counter from the upstream
    /// `SingleBlockExactJointDesignCache` (or n-block analogue). When the
    /// caller threads a revision through `evaluate_with_order` /
    /// `evaluate_efs` / `evaluate_cost_only`, the evaluator can detect ψ-
    /// invariant repeat calls (cost-only line-search probes, fall-through
    /// memoization) and short-circuit `reset_surface`'s O(Σ pₖ³) canonical
    /// rebuild plus the bundle/PIRLS cache wipes. `None` means "no
    /// revision yet recorded" — every subsequent call is treated as a
    /// fresh-canonical case and the slow path runs.
    pub(crate) last_canonical_revision: Option<u64>,
    /// Each penalty block's structural rank, frozen at the build ψ from the
    /// block's own rounding band
    /// (`gam_terms::construction::penalty_structural_ranks_at_rounding_band`).
    /// Every later canonicalization in this fit roots the blocks at these ranks
    /// (`canonicalize_penalty_specs_at_frozen_ranks`), so a moving ψ cannot
    /// change the priced penalty's rank between two trials.
    pub(crate) frozen_penalty_ranks: Vec<usize>,
}

impl<'a> ExternalJointHyperEvaluator<'a> {
    pub fn new(
        y: ArrayView1<'a, f64>,
        w: ArrayView1<'a, f64>,
        x: &DesignMatrix,
        offset: ArrayView1<'_, f64>,
        s_list: &[BlockwisePenalty],
        opts: &ExternalOptimOptions,
        context: &str,
    ) -> Result<Self, EstimationError> {
        if let Some(message) = row_mismatch_message(y.len(), w.len(), x.nrows(), offset.len()) {
            crate::bail_invalid_estim!("{}", message);
        }

        let p = x.ncols();
        let specs: Vec<PenaltySpec> = s_list.iter().map(PenaltySpec::from_blockwise_ref).collect();
        validate_penalty_specs(&specs, p, context)?;
        let mut frozen_penalty_ranks =
            gam_terms::construction::penalty_structural_ranks_at_rounding_band(&specs, p, context)?;
        // A builder's declared nullity is a theorem about its seminorm and outranks a rank read
        // off a spectrum it deliberately conditioned (gam#1561): the cyclic harmonic roughness
        // declares `{sin, cos}` null although their aliased representers sit above every rank
        // cutoff, so the spectrum resolves the whole block. The declaration only ever REMOVES
        // directions, the rule `filter_penalty_candidates` and `canonicalize_penalty_specs`
        // already apply; a block that resolves MORE null space than it declares keeps the
        // spectrum's answer. Freezing the spectral rank instead priced the declared null
        // directions' `ln λ` in `log|S|₊` of every joint ρ+ψ fit carrying such a block, while
        // identifiability absorbed them as null: two partitions of one block (gam#2469).
        for (idx, (spec, rank)) in specs.iter().zip(frozen_penalty_ranks.iter_mut()).enumerate() {
            let block_dim = match spec {
                PenaltySpec::Block { local, .. } => local.nrows(),
                PenaltySpec::Dense(matrix) => matrix.nrows(),
            };
            if let Some(&declared_nullity) = opts.nullspace_dims.get(idx) {
                let declared_rank = block_dim.saturating_sub(declared_nullity);
                if declared_rank < *rank {
                    log::debug!(
                        "[FROZEN-RANK] {context}: penalty {idx} resolves rank {rank} from its \
                         rounding band; the design declares nullity {declared_nullity} of \
                         {block_dim}, so it is frozen at the declared rank {declared_rank}"
                    );
                    *rank = declared_rank;
                }
            }
        }
        let (canonical, active_nullspace_dims) =
            gam_terms::construction::canonicalize_penalty_specs_at_frozen_ranks(
                &specs,
                &opts.nullspace_dims,
                &frozen_penalty_ranks,
                p,
                context,
            )?;
        let conditioning = ParametricColumnConditioning::infer_from_penalty_specs(x, &specs);
        let x_fit = conditioning.apply_to_design(x);
        let fit_linear_constraints =
            conditioning.transform_linear_constraints_to_internal(opts.linear_constraints.clone());
        let (mut config, _) = resolved_external_config(opts)?;
        // Every entry that builds a REML state certifies binomial separation up
        // front, as the scalar-rho route does: a separated unpenalized design has
        // no finite flat-prior mode (#2469), so the certificate arms the Jeffreys
        // prior before the first solve (#3129). The evaluator is built once, at
        // the baseline design, so the whole joint search prices one objective.
        crate::estimate::prefit::arm_jeffreys_on_prefit_binomial_separation(
            &mut config, opts, y, w, &x_fit, &canonical,
        )?;
        let config = Arc::new(config);

        let mut reml_state = RemlState::newwith_offset_shared(
            y,
            x_fit,
            w,
            offset,
            Arc::new(canonical),
            p,
            Arc::clone(&config),
            Some(active_nullspace_dims.clone()),
            None,
            fit_linear_constraints.clone(),
        )?;
        reml_state.set_rho_prior(opts.rho_prior.clone());
        reml_state.set_link_states(
            config.link_kind.mixture_state().cloned(),
            config.link_kind.sas_state().copied(),
        );
        if let Some(store) = opts.persistent_warm_start_store.clone() {
            reml_state.attach_persistent_warm_start_store(store);
        }

        Ok(Self {
            conditioning,
            reml_state,
            last_canonical_revision: None,
            frozen_penalty_ranks,
        })
    }

    /// Establish an estimated Gamma/Tweedie/Beta nuisance once for this
    /// evaluator, canonically, on the surface it was built on.
    ///
    /// The frozen nuisance defines the criterion (#2363), so the joint search
    /// needs one value, not one per realized design. Re-anchoring after every
    /// `reset_surface` made the value read `ν(ψ)`, a channel the analytic
    /// ψ-gradient does not carry (#2817). Every evaluation calls this BEFORE
    /// `prepare_eval_state`, so the first call solves `rho = 0` on the
    /// construction design, before any trial point has moved the surface.
    /// `reset_surface` keeps the freeze, and later calls return without solving.
    ///
    /// The joint evaluator attaches persistent warm-start storage at
    /// construction time, so the fixed-design precondition ("anchor before the
    /// disk layer exists") is no longer available here. Suspend that layer for
    /// the canonical `rho = 0` solve instead. The shared anchor clears every
    /// in-memory predictor and adaptive signal before solving, which makes the
    /// resulting nuisance a function of the data, the model spec and the
    /// construction design alone.
    fn anchor_fit_nuisance(
        &self,
        external_hyper_count: usize,
    ) -> Result<(), EstimationError> {
        let resolved_likelihood_scale = self
            .reml_state
            .config
            .likelihood
            .resolved_scale()
            .map_err(|error| EstimationError::InvalidInput(error.to_string()))?;
        let k = self.reml_state.canonical_penalties.len();

        self.reml_state.without_persistent_warm_start_store(|| {
            super::optimizer::freeze_lambda_search_nuisance_at_canonical_anchor_with_ext_count(
                &self.reml_state,
                &resolved_likelihood_scale,
                k,
                None,
                external_hyper_count,
            )
        })
    }

    pub fn set_analytic_penalty_registry(
        &mut self,
        registry: Option<&gam_terms::AnalyticPenaltyRegistry>,
    ) {
        let fingerprint = registry
            .map(crate::estimate::reml::outer_eval::analytic_penalty_registry_fingerprint)
            .unwrap_or(0);
        crate::estimate::reml::RemlState::set_analytic_penalty_registry_fingerprint(
            &mut self.reml_state,
            fingerprint,
        );
    }

    pub fn set_persistent_latent_values_fingerprint(
        &mut self,
        id_mode: &gam_terms::latent::LatentIdMode,
    ) {
        let fingerprint =
            crate::estimate::reml::outer_eval::latent_id_mode_cache_fingerprint(id_mode);
        crate::estimate::reml::RemlState::set_persistent_latent_values_fingerprint(
            &mut self.reml_state,
            fingerprint,
        );
    }

    pub fn load_persistent_latent_values(
        &self,
        n_obs: usize,
        latent_dim: usize,
    ) -> Option<Array2<f64>> {
        crate::estimate::reml::RemlState::load_persistent_latent_values(
            &self.reml_state,
            n_obs,
            latent_dim,
        )
    }

    pub fn store_persistent_latent_values(&self, values: &Array2<f64>) {
        crate::estimate::reml::RemlState::store_persistent_latent_values(&self.reml_state, values);
    }

    /// The criterion's exact invariance directions at this `rho` (#2676).
    ///
    /// Forwards to the wrapped `RemlState`, which owns the canonical penalty
    /// map the invariance is a property of. Published so a spatial joint driver
    /// can install the outer certificate's deflation hook without reaching into
    /// the evaluator's internals — and, importantly, so the answer is taken
    /// from the penalty map as it stands at the CURRENT psi rather than from a
    /// once-per-fit snapshot.
    pub fn criterion_invariant_directions(&self, rho: &Array1<f64>) -> Option<Array2<f64>> {
        self.reml_state.criterion_invariant_directions(rho)
    }

    /// The most recently converged inner β from the last PIRLS solve, if it is
    /// finite and has the right dimension. `SpatialJointContext` warm-starts
    /// successive outer evaluations from it instead of solving from zero.
    pub fn current_beta(&self) -> Option<Array1<f64>> {
        self.reml_state.current_original_basis_beta()
    }

    fn prepare_eval_state(
        &mut self,
        x: &DesignMatrix,
        s_list: &[BlockwisePenalty],
        nullspace_dims: &[usize],
        linear_constraints: Option<crate::pirls::LinearInequalityConstraints>,
        theta: &Array1<f64>,
        rho_dim: usize,
        mut hyper_dirs: Vec<DirectionalHyperParam>,
        warm_start_beta: Option<ArrayView1<'_, f64>>,
        context: &str,
        design_revision: Option<u64>,
    ) -> Result<Vec<DirectionalHyperParam>, EstimationError> {
        let p = x.ncols();
        // Design-revision fast path: when the caller asserts that the
        // realizer-side design (X + s_list) has not changed since the last
        // `reset_surface`, we skip the canonical-penalty rebuild and the
        // `reset_surface` work entirely. Hyper-direction conditioning still
        // runs (hyper_dirs are freshly constructed per call) and the
        // warm-start beta still needs refreshing.
        let fast_path =
            design_revision.is_some() && design_revision == self.last_canonical_revision;

        if fast_path {
            validate_joint_hyper_direction_shapes(x, s_list.len(), theta, rho_dim, &hyper_dirs)?;

            self.reml_state.setwarm_start_original_beta(warm_start_beta);
            let t_condition = std::time::Instant::now();
            self.condition_hyper_dirs(&mut hyper_dirs);
            log::debug!(
                "[STAGE] joint hyper conditioning (design-revision fast path, {} directions): {:.3}s",
                hyper_dirs.len(),
                t_condition.elapsed().as_secs_f64(),
            );
            return Ok(hyper_dirs);
        }

        let specs: Vec<PenaltySpec> = s_list.iter().map(PenaltySpec::from_blockwise_ref).collect();
        validate_penalty_specs(&specs, p, context)?;
        let (canonical, active_nullspace_dims) =
            gam_terms::construction::canonicalize_penalty_specs_at_frozen_ranks(
                &specs,
                nullspace_dims,
                &self.frozen_penalty_ranks,
                p,
                context,
            )?;
        validate_joint_hyper_direction_shapes(x, canonical.len(), theta, rho_dim, &hyper_dirs)?;

        let x_fit = self.conditioning.apply_to_design(x);
        let fit_linear_constraints = self
            .conditioning
            .transform_linear_constraints_to_internal(linear_constraints);

        self.condition_hyper_dirs(&mut hyper_dirs);

        crate::estimate::reml::RemlState::reset_surface(
            &mut self.reml_state,
            x_fit,
            Arc::new(canonical),
            p,
            active_nullspace_dims,
            None,
            fit_linear_constraints,
        )?;
        self.reml_state.setwarm_start_original_beta(warm_start_beta);
        self.last_canonical_revision = design_revision;
        Ok(hyper_dirs)
    }

    /// Carry each direction's design derivatives into the conditioned frame the
    /// inner solve works in.
    ///
    /// A derivative whose support excludes every column the conditioning
    /// rewrites is already in that frame. A second derivative then keeps its
    /// storage: the ψ-ψ entries are read only by the outer-Hessian pair
    /// builders, which multiply implicit storage in place, and densifying them
    /// cost one `n × p` materialization per ψ pair on every evaluation,
    /// gradient-only ones included (#2735). A first derivative keeps its storage
    /// only when dense copies of the directions would not fit the resource
    /// policy, the test `build_tau_hyper_coords` applies before it builds
    /// implicit drift operators; below that, dense rows are the cheaper product.
    fn condition_hyper_dirs(&self, hyper_dirs: &mut [DirectionalHyperParam]) {
        let keep_implicit_first = hyper_dirs.iter().find_map(|dir| {
            dir.implicit_axis_count_hint().map(|axes| {
                gam_terms::basis::should_use_implicit_operators_with_policy(
                    dir.x_tau_original.nrows(),
                    dir.x_tau_original.ncols(),
                    axes,
                    &gam_runtime::resource::ResourcePolicy::default_library(),
                )
            })
        }) == Some(true);
        for dir in hyper_dirs.iter_mut() {
            let first_in_frame = keep_implicit_first
                && dir.x_tau_original.column_support().is_some_and(|support| {
                    self.conditioning.leaves_matrix_supported_on(&support)
                });
            if !first_in_frame {
                let mut x_tau = dir.x_tau_dense();
                self.conditioning
                    .transform_matrix_columnswith_a_inplace(&mut x_tau);
                dir.x_tau_original = crate::estimate::reml::HyperDesignDerivative::from(x_tau);
            }
            if let Some(rows) = dir.x_tau_tau_original.as_mut() {
                for mat in rows.iter_mut().flatten() {
                    if mat.column_support().is_some_and(|support| {
                        self.conditioning.leaves_matrix_supported_on(&support)
                    }) {
                        continue;
                    }
                    let mut dense = mat.materialize();
                    self.conditioning
                        .transform_matrix_columnswith_a_inplace(&mut dense);
                    *mat = crate::estimate::reml::HyperDesignDerivative::from(dense);
                }
            }
        }
    }

    pub fn evaluate_with_order(
        &mut self,
        x: &DesignMatrix,
        s_list: &[BlockwisePenalty],
        nullspace_dims: &[usize],
        linear_constraints: Option<crate::pirls::LinearInequalityConstraints>,
        theta: &Array1<f64>,
        rho_dim: usize,
        hyper_dirs: Vec<DirectionalHyperParam>,
        warm_start_beta: Option<ArrayView1<'_, f64>>,
        context: &str,
        order: crate::rho_optimizer::OuterEvalOrder,
        design_revision: Option<u64>,
    ) -> Result<(f64, Array1<f64>, gam_problem::HessianValue), EstimationError> {
        self.anchor_fit_nuisance(theta.len() - rho_dim)?;
        let hyper_dirs = self.prepare_eval_state(
            x,
            s_list,
            nullspace_dims,
            linear_constraints,
            theta,
            rho_dim,
            hyper_dirs,
            warm_start_beta,
            context,
            design_revision,
        )?;
        crate::estimate::reml::RemlState::compute_joint_hyper_eval_with_order(
            &self.reml_state,
            theta,
            rho_dim,
            &hyper_dirs,
            order,
        )
    }

    pub fn evaluate_efs(
        &mut self,
        x: &DesignMatrix,
        s_list: &[BlockwisePenalty],
        nullspace_dims: &[usize],
        linear_constraints: Option<crate::pirls::LinearInequalityConstraints>,
        theta: &Array1<f64>,
        rho_dim: usize,
        hyper_dirs: Vec<DirectionalHyperParam>,
        warm_start_beta: Option<ArrayView1<'_, f64>>,
        context: &str,
        design_revision: Option<u64>,
    ) -> Result<gam_problem::EfsEval, EstimationError> {
        self.anchor_fit_nuisance(theta.len() - rho_dim)?;
        let hyper_dirs = self.prepare_eval_state(
            x,
            s_list,
            nullspace_dims,
            linear_constraints,
            theta,
            rho_dim,
            hyper_dirs,
            warm_start_beta,
            context,
            design_revision,
        )?;
        let rho = theta.slice(s![..rho_dim]).to_owned();
        self.reml_state
            .compute_efs_steps_with_psi_ext(&rho, &hyper_dirs)
    }

    /// Reset the inner surface for a value-only evaluation. This is the
    /// hyper-dir-free counterpart of [`prepare_eval_state`]: it accepts the
    /// fact that the spatial design has been re-realized at the current κ
    /// (the caller guarantees this via the realizer cache), so no directional
    /// hyper-derivatives are required to produce a correct cost. Skipping
    /// the hyper_dir validation and the per-direction conditioning loop is
    /// what makes line-search probes cheap in the iso/aniso joint paths.
    pub(crate) fn prepare_eval_state_cost_only(
        &mut self,
        x: &DesignMatrix,
        s_list: &[BlockwisePenalty],
        nullspace_dims: &[usize],
        linear_constraints: Option<crate::pirls::LinearInequalityConstraints>,
        theta: &Array1<f64>,
        rho_dim: usize,
        warm_start_beta: Option<ArrayView1<'_, f64>>,
        context: &str,
        design_revision: Option<u64>,
    ) -> Result<(), EstimationError> {
        // Design-revision fast path: when ψ hasn't moved since the last
        // full `reset_surface`, the cached surface's X, canonical penalties,
        // gaussian-fixed cache, and PIRLS cache are all still keyed to the
        // exact same (X, y, w, offset) — skip the eigendecomp + cache wipe.
        if design_revision.is_some() && design_revision == self.last_canonical_revision {
            self.reml_state.setwarm_start_original_beta(warm_start_beta);
            return Ok(());
        }

        let p = x.ncols();
        let specs: Vec<PenaltySpec> = s_list.iter().map(PenaltySpec::from_blockwise_ref).collect();
        validate_penalty_specs(&specs, p, context)?;
        let (canonical, active_nullspace_dims) =
            gam_terms::construction::canonicalize_penalty_specs_at_frozen_ranks(
                &specs,
                nullspace_dims,
                &self.frozen_penalty_ranks,
                p,
                context,
            )?;

        let x_fit = self.conditioning.apply_to_design(x);
        let fit_linear_constraints = self
            .conditioning
            .transform_linear_constraints_to_internal(linear_constraints);

        // Cost-only paths do not introduce design drift via hyper_dirs, so
        // the directional-hyper-support check is unnecessary here.
        crate::estimate::reml::RemlState::reset_surface(
            &mut self.reml_state,
            x_fit,
            Arc::new(canonical),
            p,
            active_nullspace_dims,
            None,
            fit_linear_constraints,
        )?;
        self.reml_state.setwarm_start_original_beta(warm_start_beta);
        self.last_canonical_revision = design_revision;
        Ok(())
    }

    /// Cost-only evaluation at the current κ-realized design. Used by the
    /// joint [ρ, ψ] BFGS line-search cost callback so probes pay neither the
    /// `try_build_spatial_log_kappa_hyper_dirs` cost nor the gradient assembly
    /// cost. The gradient callback continues to use `evaluate_with_order`.
    ///
    /// Contract: the caller MUST have already realized the design at the κ
    /// implied by `theta`'s ψ tail (typically via the
    /// `SingleBlockExactJointDesignCache::ensure_theta` path). The penalty
    /// gradients w.r.t. ρ are independent of κ for the spatial single-block
    /// path, but correction gates still need to know that the objective lives
    /// on a joint `[ρ, ψ]` surface. Pass the ψ-tail count into the shared cost
    /// bridge so value-only probes decline the same ext-coordinate-incomplete
    /// corrections as the analytic joint path.
    pub fn evaluate_cost_only(
        &mut self,
        x: &DesignMatrix,
        s_list: &[BlockwisePenalty],
        nullspace_dims: &[usize],
        linear_constraints: Option<crate::pirls::LinearInequalityConstraints>,
        theta: &Array1<f64>,
        rho_dim: usize,
        warm_start_beta: Option<ArrayView1<'_, f64>>,
        context: &str,
        design_revision: Option<u64>,
    ) -> Result<f64, EstimationError> {
        if rho_dim > theta.len() {
            crate::bail_invalid_estim!(
                "rho_dim {} exceeds theta dimension {}",
                rho_dim,
                theta.len()
            );
        }
        self.anchor_fit_nuisance(theta.len() - rho_dim)?;
        self.prepare_eval_state_cost_only(
            x,
            s_list,
            nullspace_dims,
            linear_constraints,
            theta,
            rho_dim,
            warm_start_beta,
            context,
            design_revision,
        )?;
        let rho = theta.slice(s![..rho_dim]).to_owned();
        self.reml_state
            .compute_cost_with_ext_count(&rho, theta.len() - rho_dim)
    }
}

// canonicalize_active_penalties removed — replaced by
// gam_terms::construction::canonicalize_penalty_specs.
