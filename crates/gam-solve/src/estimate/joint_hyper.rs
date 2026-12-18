use super::*;

pub(crate) fn validate_joint_hyper_direction_shapes(
    x: &DesignMatrix,
    canonical_len: usize,
    psi_dim: usize,
    hyper_dirs: &[DirectionalHyperParam],
) -> Result<(), EstimationError> {
    let p = x.ncols();
    if hyper_dirs.len() != psi_dim {
        crate::bail_invalid_estim!(
            "joint hyper-gradient derivative count mismatch: psi_dim={}, hyper_dirs={}",
            psi_dim,
            hyper_dirs.len()
        );
    }

    for (idx, hyper_dir) in hyper_dirs.iter().enumerate() {
        for component in &hyper_dir.penalty_first_components {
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
            &hyper_dir.penalty_first_components,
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

/// What the design coordinates of a trial point make of the model.
#[derive(Clone, Copy)]
pub struct TrialSurface<'t> {
    pub x: &'t DesignMatrix,
    /// One penalty for each strength, in the order the evaluator was built with.
    pub s_list: &'t [BlockwisePenalty],
    pub linear_constraints: Option<&'t crate::pirls::LinearInequalityConstraints>,
    /// Counts the changes of design and penalties. The surface of an equal count is not built
    /// again; `None` builds it always.
    pub revision: Option<u64>,
    /// Names the search in an error.
    pub context: &'t str,
}

pub struct ExternalJointHyperEvaluator<'a> {
    pub(crate) conditioning: ParametricColumnConditioning,
    pub(crate) reml_state: RemlState<'a>,
    /// The bounds of the inequality constraints, in the units of the response. The rows move
    /// with the design, the bounds do not.
    bounds: Option<Array1<f64>>,
    /// The [`TrialSurface::revision`] the state stands on. At an equal one the `O(Σ pₖ³)`
    /// canonical forms, the bundles and the inner solves stay.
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
        let conditioning = ParametricColumnConditioning::for_fit(x, &mut specs);
        let canonical = gam_terms::construction::canonicalize_penalty_specs_at_frozen_ranks(
            &specs,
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
        let mut reml_state = RemlState::new(
            y,
            x_fit,
            w,
            offset,
            canonical,
            config,
            conditioning.transform_linear_constraints_to_internal(
                opts.fit.linear_constraints.clone(),
            ),
        )?;
        reml_state.set_rho_prior(opts.fit.rho_prior.clone());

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

    /// The number of design coordinates in `theta`, which follow one strength for each penalty.
    fn psi_dim(&self, theta: &Array1<f64>) -> Result<usize, EstimationError> {
        let rho_dim = self.frozen_penalty_ranks.len();
        theta.len().checked_sub(rho_dim).ok_or_else(|| {
            EstimationError::InvalidInput(format!(
                "a trial point of length {} for {rho_dim} penalties",
                theta.len()
            ))
        })
    }

    /// Put the state on the surface of a trial point.
    ///
    /// `hyper_dirs` are carried into the conditioned frame. A value has none, which is what makes
    /// the probes of a line search cheap.
    fn prepare_eval_state(
        &mut self,
        surface: TrialSurface<'_>,
        psi_dim: usize,
        hyper_dirs: Option<&mut [DirectionalHyperParam]>,
        warm_start_beta: Option<ArrayView1<'_, f64>>,
    ) -> Result<(), EstimationError> {
        let TrialSurface { x, s_list, linear_constraints, revision, context } = surface;
        if revision.is_some() && revision == self.last_canonical_revision {
            if let Some(dirs) = hyper_dirs {
                validate_joint_hyper_direction_shapes(x, s_list.len(), psi_dim, dirs)?;
                self.condition_hyper_dirs(dirs);
            }
            self.reml_state.setwarm_start_original_beta(warm_start_beta);
            return Ok(());
        }

        let p = x.ncols();
        let mut specs: Vec<PenaltySpec> =
            s_list.iter().map(PenaltySpec::from_blockwise_ref).collect();
        validate_penalty_specs(&specs, p, context)?;
        self.conditioning.scale_penalties(&mut specs);
        let canonical = gam_terms::construction::canonicalize_penalty_specs_at_frozen_ranks(
            &specs,
            &self.frozen_penalty_ranks,
            p,
            context,
        )?;
        if let Some(dirs) = hyper_dirs {
            validate_joint_hyper_direction_shapes(x, canonical.len(), psi_dim, dirs)?;
            self.condition_hyper_dirs(dirs);
        }

        let x_fit = self.conditioning.apply_to_design(x);
        let constraints = self.search_constraints(linear_constraints)?;

        self.reml_state.reset_surface(x_fit, canonical, constraints)?;
        self.reml_state.setwarm_start_original_beta(warm_start_beta);
        self.last_canonical_revision = revision;
        Ok(())
    }

    /// The constraints of a design at a trial point, in the coordinates and the units the
    /// search solves in.
    fn search_constraints(
        &self,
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
        Ok(self.conditioning.transform_linear_constraints_to_internal(Some(rows)))
    }

    /// Put the derivatives of the penalties the conditioning scaled in the same scale.
    fn condition_penalty_derivatives(&self, dir: &mut DirectionalHyperParam) {
        let scales: Vec<(usize, f64)> = self
            .conditioning
            .penalized
            .iter()
            .map(|&column| (column, self.conditioning.scale_of(column)))
            .collect();
        if scales.is_empty() {
            return;
        }
        let condition = move |components: &mut [crate::estimate::reml::PenaltyDerivativeComponent]| {
            for component in components {
                let mut matrix = component.matrix.materialize();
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
    /// only when dense copies of the directions would not fit the memory
    /// budget; below that, dense rows are the cheaper product.
    fn condition_hyper_dirs(&self, hyper_dirs: &mut [DirectionalHyperParam]) {
        let keep_implicit_first = hyper_dirs.iter().find_map(|dir| {
            dir.x_tau_original.implicit_axis_count_hint().map(|axes| {
                gam_terms::basis::should_use_implicit_operators(
                    dir.x_tau_original.nrows(),
                    dir.x_tau_original.ncols(),
                    axes,
                )
            })
        }) == Some(true);
        for dir in hyper_dirs.iter_mut() {
            self.condition_penalty_derivatives(dir);
            let first_in_frame = keep_implicit_first
                && dir.x_tau_original.column_support().is_some_and(|support| {
                    self.conditioning.leaves_matrix_supported_on(&support)
                });
            if !first_in_frame {
                let mut x_tau = dir.x_tau_original.materialize();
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

    /// The value at `theta` with the derivatives `order` asks for. `hyper_dirs` has one direction
    /// for each design coordinate.
    pub fn evaluate_with_order(
        &mut self,
        surface: TrialSurface<'_>,
        theta: &Array1<f64>,
        mut hyper_dirs: Vec<DirectionalHyperParam>,
        warm_start_beta: Option<ArrayView1<'_, f64>>,
        order: crate::rho_optimizer::OuterEvalOrder,
    ) -> Result<(f64, Array1<f64>, Option<Array2<f64>>), EstimationError> {
        let psi_dim = self.psi_dim(theta)?;
        self.anchor_fit_nuisance(psi_dim)?;
        self.prepare_eval_state(surface, psi_dim, Some(&mut hyper_dirs), warm_start_beta)?;
        let rho_dim = theta.len() - psi_dim;
        self.reml_state
            .compute_joint_hyper_eval_with_order(theta, rho_dim, &hyper_dirs, order)
    }

    /// The value alone, for the probes of a line search: they pay for no derivative of the design
    /// and for no gradient.
    ///
    /// The criterion is told how many design coordinates there are, because a correction that has
    /// no derivative along them is left out of the value too.
    pub fn evaluate_cost_only(
        &mut self,
        surface: TrialSurface<'_>,
        theta: &Array1<f64>,
        warm_start_beta: Option<ArrayView1<'_, f64>>,
    ) -> Result<f64, EstimationError> {
        let psi_dim = self.psi_dim(theta)?;
        self.anchor_fit_nuisance(psi_dim)?;
        self.prepare_eval_state(surface, psi_dim, None, warm_start_beta)?;
        let rho = theta.slice(s![..theta.len() - psi_dim]).to_owned();
        self.reml_state.compute_cost_with_ext_count(&rho, psi_dim)
    }
}
