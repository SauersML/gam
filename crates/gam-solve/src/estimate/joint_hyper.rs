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

/// The response in the units a Gaussian identity fit is solved in
/// ([`super::optimizer::ResponseUnits`]), with `offset` and the bounds of `opts` put in
/// the same units, for a caller that drives [`ExternalJointHyperEvaluator`] directly.
/// `None` where the fit reads all three as given.
///
/// The joint `[ρ, ψ]` route's criterion starts from the scalar route's optimum, so
/// both have to form it on one response (#2671). It is for the search only: the
/// accept fit takes `y` itself at the selected point.
pub fn gaussian_identity_outer_response_conditioning(
    x: &DesignMatrix,
    s_list: &[BlockwisePenalty],
    opts: &mut ExternalOptimOptions,
    y: ArrayView1<'_, f64>,
    w: ArrayView1<'_, f64>,
    offset: &mut Array1<f64>,
) -> Result<Option<Array1<f64>>, EstimationError> {
    if let Some(message) = row_mismatch_message(y.len(), w.len(), x.nrows(), offset.len()) {
        crate::bail_invalid_estim!("{}", message);
    }
    let mut specs: Vec<PenaltySpec> = s_list.iter().map(PenaltySpec::from_blockwise_ref).collect();
    let conditioning = ParametricColumnConditioning::for_fit(x, &mut specs);
    let (cfg, _) = resolved_external_config(opts)?;
    let constraints =
        conditioning.transform_linear_constraints_to_internal(opts.fit.linear_constraints.clone());
    let units = super::optimizer::ResponseUnits::of(
        &cfg,
        &conditioning,
        constraints.as_ref(),
        y,
        w,
        offset.view(),
    );
    Ok(units.map(|units| {
        let (y, conditioned) =
            units.condition(y, offset.view(), opts.fit.linear_constraints.as_mut());
        *offset = conditioned;
        y
    }))
}

pub struct ExternalJointHyperEvaluator<'a> {
    pub(crate) conditioning: ParametricColumnConditioning,
    pub(crate) reml_state: RemlState<'a>,
    /// The bounds of the inequality constraints, in the units of the response. The rows move
    /// with the design, the bounds do not.
    bounds: Option<Array1<f64>>,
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
        let mut specs: Vec<PenaltySpec> =
            s_list.iter().map(PenaltySpec::from_blockwise_ref).collect();
        validate_penalty_specs(&specs, p, context)?;
        let conditioning = ParametricColumnConditioning::for_fit(x, &mut specs);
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
            if let Some(&declared_nullity) = opts.fit.nullspace_dims.get(idx) {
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
                &opts.fit.nullspace_dims,
                &frozen_penalty_ranks,
                p,
                context,
            )?;
        let x_fit = conditioning.apply_to_design(x);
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
            conditioning.transform_linear_constraints_to_internal(
                opts.fit.linear_constraints.clone(),
            ),
        )?;
        reml_state.set_rho_prior(opts.fit.rho_prior.clone());
        reml_state.set_link_states(
            config.link_kind.mixture_state().cloned(),
            config.link_kind.sas_state().copied(),
        );

        Ok(Self {
            conditioning,
            reml_state,
            bounds: opts.fit.linear_constraints.as_ref().map(|rows| rows.b.clone()),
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
    /// The shared anchor clears every in-memory predictor and adaptive signal
    /// before solving, which makes the resulting nuisance a function of the data,
    /// the model spec and the construction design alone.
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

        super::optimizer::freeze_lambda_search_nuisance_at_canonical_anchor(
            &self.reml_state,
            &resolved_likelihood_scale,
            k,
            None,
            external_hyper_count,
        )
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
        linear_constraints: Option<&crate::pirls::LinearInequalityConstraints>,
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
            Self::condition_hyper_dirs(&self.conditioning, &mut hyper_dirs);
            log::debug!(
                "[STAGE] joint hyper conditioning (design-revision fast path, {} directions): {:.3}s",
                hyper_dirs.len(),
                t_condition.elapsed().as_secs_f64(),
            );
            return Ok(hyper_dirs);
        }

        let mut specs: Vec<PenaltySpec> =
            s_list.iter().map(PenaltySpec::from_blockwise_ref).collect();
        validate_penalty_specs(&specs, p, context)?;
        let conditioning = self.conditioning.at_design(x, &mut specs);
        let (canonical, active_nullspace_dims) =
            gam_terms::construction::canonicalize_penalty_specs_at_frozen_ranks(
                &specs,
                nullspace_dims,
                &self.frozen_penalty_ranks,
                p,
                context,
            )?;
        validate_joint_hyper_direction_shapes(x, canonical.len(), theta, rho_dim, &hyper_dirs)?;

        let x_fit = conditioning.apply_to_design(x);
        let constraints = self.search_constraints(&conditioning, linear_constraints)?;

        Self::condition_hyper_dirs(&conditioning, &mut hyper_dirs);

        crate::estimate::reml::RemlState::reset_surface(
            &mut self.reml_state,
            x_fit,
            Arc::new(canonical),
            p,
            active_nullspace_dims,
            None,
            constraints,
        )?;
        self.reml_state.setwarm_start_original_beta(
            warm_start_beta.filter(|_| conditioning.has_blocks_of(&self.conditioning)),
        );
        self.conditioning = conditioning;
        self.last_canonical_revision = design_revision;
        Ok(hyper_dirs)
    }

    /// The constraints of a design at a trial point, in the coordinates and the units the
    /// search solves in.
    fn search_constraints(
        &self,
        conditioning: &ParametricColumnConditioning,
        rows: Option<&crate::pirls::LinearInequalityConstraints>,
    ) -> Result<Option<crate::pirls::LinearInequalityConstraints>, EstimationError> {
        let (Some(rows), Some(bounds)) = (rows, &self.bounds) else {
            return match (rows, &self.bounds) {
                (None, None) => Ok(None),
                _ => Err(EstimationError::InvalidInput(
                    "a trial design and the design of the search disagree about inequality \
                     constraints"
                        .to_string(),
                )),
            };
        };
        let rows = crate::pirls::LinearInequalityConstraints::new(rows.a.clone(), bounds.clone())
            .map_err(EstimationError::InvalidInput)?;
        Ok(conditioning.transform_linear_constraints_to_internal(Some(rows)))
    }

    /// Put the derivatives of the penalties the conditioning rewrote in the same coordinates.
    fn condition_penalty_derivatives(
        conditioning: &ParametricColumnConditioning,
        dir: &mut DirectionalHyperParam,
    ) {
        let scales: Vec<(usize, f64)> = conditioning
            .penalized
            .iter()
            .map(|&column| (column, conditioning.scale_of(column)))
            .collect();
        if scales.is_empty() && conditioning.charts.is_empty() {
            return;
        }
        let charts = conditioning.charts.clone();
        let condition = move |components: &mut [crate::estimate::reml::PenaltyDerivativeComponent]| {
            for component in components {
                let in_chart = |chart: &super::penalty::BlockChart| {
                    chart.penalty_derivative(&component.matrix)
                };
                if let Some(matrix) = charts.iter().find_map(in_chart) {
                    component.matrix = matrix;
                    continue;
                }
                let mut matrix = component.matrix.scaled_materialize(1.0);
                if scales.iter().all(|&(column, _)| matrix[[column, column]] == 0.0) {
                    continue;
                }
                for &(column, scale) in &scales {
                    matrix[[column, column]] /= scale * scale;
                }
                component.matrix = matrix.into();
            }
        };
        condition(&mut dir.penalty_first_components);
        for row in dir.penaltysecond_components.iter_mut().flatten().flatten() {
            condition(row);
        }
        if let Some(given) = dir.penaltysecond_component_provider.take() {
            dir.penaltysecond_component_provider = Some(Arc::new(move |other| {
                let mut components = given(other)?;
                if let Some(components) = components.as_mut() {
                    condition(components);
                }
                Ok(components)
            }));
        }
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
    /// policy; below that, dense rows are the cheaper product.
    fn condition_hyper_dirs(
        conditioning: &ParametricColumnConditioning,
        hyper_dirs: &mut [DirectionalHyperParam],
    ) {
        use crate::estimate::reml::HyperDesignDerivative;
        // In the conditioned frame with its storage kept, or dense.
        let conditioned = |derivative: &HyperDesignDerivative, keeps_storage: bool| {
            let support = derivative.column_support().filter(|_| keeps_storage);
            if let Some(support) = support {
                if conditioning.leaves_matrix_supported_on(&support) {
                    return None;
                }
                if let Some(chart) = conditioning.charts.iter().find(|c| c.columns == support) {
                    return Some(chart.design_derivative(derivative.clone()));
                }
            }
            let mut dense = derivative.materialize();
            conditioning.transform_matrix_columnswith_a_inplace(&mut dense);
            Some(HyperDesignDerivative::from(dense))
        };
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
            Self::condition_penalty_derivatives(conditioning, dir);
            if let Some(first) = conditioned(&dir.x_tau_original, keep_implicit_first) {
                dir.x_tau_original = first;
            }
            for second in dir.x_tau_tau_original.iter_mut().flatten().flatten() {
                if let Some(second_in_frame) = conditioned(second, true) {
                    *second = second_in_frame;
                }
            }
        }
    }

    pub fn evaluate_with_order(
        &mut self,
        x: &DesignMatrix,
        s_list: &[BlockwisePenalty],
        nullspace_dims: &[usize],
        linear_constraints: Option<&crate::pirls::LinearInequalityConstraints>,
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
        linear_constraints: Option<&crate::pirls::LinearInequalityConstraints>,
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
    fn prepare_eval_state_cost_only(
        &mut self,
        x: &DesignMatrix,
        s_list: &[BlockwisePenalty],
        nullspace_dims: &[usize],
        linear_constraints: Option<&crate::pirls::LinearInequalityConstraints>,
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
        let mut specs: Vec<PenaltySpec> =
            s_list.iter().map(PenaltySpec::from_blockwise_ref).collect();
        validate_penalty_specs(&specs, p, context)?;
        let conditioning = self.conditioning.at_design(x, &mut specs);
        let (canonical, active_nullspace_dims) =
            gam_terms::construction::canonicalize_penalty_specs_at_frozen_ranks(
                &specs,
                nullspace_dims,
                &self.frozen_penalty_ranks,
                p,
                context,
            )?;

        let x_fit = conditioning.apply_to_design(x);
        let constraints = self.search_constraints(&conditioning, linear_constraints)?;

        // Cost-only paths do not introduce design drift via hyper_dirs, so
        // the directional-hyper-support check is unnecessary here.
        crate::estimate::reml::RemlState::reset_surface(
            &mut self.reml_state,
            x_fit,
            Arc::new(canonical),
            p,
            active_nullspace_dims,
            None,
            constraints,
        )?;
        self.reml_state.setwarm_start_original_beta(
            warm_start_beta.filter(|_| conditioning.has_blocks_of(&self.conditioning)),
        );
        self.conditioning = conditioning;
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
        linear_constraints: Option<&crate::pirls::LinearInequalityConstraints>,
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
