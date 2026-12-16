/// The last criterion evaluation of a joint smoothing search, keyed by its θ.
///
/// A value trial records no derivatives, so it never answers a request for one.
/// A cache empties its memo when it realizes another θ: an answer is only given
/// while the realized design is the one it was computed on.
#[derive(Default)]
struct EvalMemo {
    theta: Option<Array1<f64>>,
    cost: f64,
    derivatives: Option<(Array1<f64>, gam_problem::HessianValue)>,
}

impl EvalMemo {
    fn cost(&self, theta: &Array1<f64>) -> Option<f64> {
        self.theta
            .as_ref()
            .is_some_and(|held| theta_values_match(held, theta))
            .then_some(self.cost)
    }

    /// The evaluation at `theta`, if it holds the derivatives `order` asks for.
    ///
    /// An armed certificate capture is answered by evaluating again: a memo
    /// publishes none of the evidence its evaluation did (gam#3331).
    fn eval(
        &self,
        theta: &Array1<f64>,
        order: gam_solve::rho_optimizer::OuterEvalOrder,
    ) -> Option<(f64, Array1<f64>, gam_problem::HessianValue)> {
        if gam_solve::estimate::outer_eval_capture::certificate_parts_capture_enabled() {
            return None;
        }
        let cost = self.cost(theta)?;
        let (gradient, hessian) = self.derivatives.as_ref()?;
        let answers = hessian.is_analytic()
            || !matches!(order, gam_solve::rho_optimizer::OuterEvalOrder::ValueGradientHessian);
        answers.then(|| (cost, gradient.clone(), hessian.clone()))
    }

    fn store_cost(&mut self, theta: &Array1<f64>, cost: f64) {
        *self = Self { theta: Some(theta.clone()), cost, derivatives: None };
    }

    fn store_eval(
        &mut self,
        theta: &Array1<f64>,
        (cost, gradient, hessian): (f64, Array1<f64>, gam_problem::HessianValue),
    ) {
        *self = Self { theta: Some(theta.clone()), cost, derivatives: Some((gradient, hessian)) };
    }
}

struct SingleBlockExactJointDesignCache<'d> {
    realizer: FrozenTermCollectionIncrementalRealizer<'d>,
    current_theta: Option<Array1<f64>>,
    memo: EvalMemo,
    // The κ hyper-directions (the n×k ∂X/∂ψ slabs and their penalty derivatives)
    // of the realized design, keyed by the realizer's `design_revision`: a second
    // request at one θ reuses the O(n·k²) build.
    cached_hyper_dirs: Option<(u64, Vec<DirectionalHyperParam>)>,
    spatial_terms: Vec<usize>,
    rho_dim: usize,
    dims_per_term: Vec<usize>,
}

impl<'d> SingleBlockExactJointDesignCache<'d> {
    fn new_with_policy(
        data: ArrayView2<'d, f64>,
        spec: TermCollectionSpec,
        design: TermCollectionDesign,
        spatial_terms: Vec<usize>,
        rho_dim: usize,
        dims_per_term: Vec<usize>,
        policy: &gam_runtime::resource::ResourcePolicy,
    ) -> Result<Self, String> {
        Ok(Self {
            realizer: FrozenTermCollectionIncrementalRealizer::new_with_policy(
                data, spec, design, policy,
            )?,
            current_theta: None,
            memo: EvalMemo::default(),
            cached_hyper_dirs: None,
            spatial_terms,
            rho_dim,
            dims_per_term,
        })
    }

    fn design_revision(&self) -> u64 {
        self.realizer.design_revision()
    }

    /// Build the κ hyper-directions for the current realized design, reusing the
    /// `cached_hyper_dirs` slab when the realizer revision has not advanced since
    /// the last build: at one θ a value, a gradient and a Hessian request share it.
    fn hyper_dirs_for_current_design(
        &mut self,
        data: ArrayView2<'_, f64>,
        kind: SpatialHyperKind,
    ) -> Result<Vec<DirectionalHyperParam>, EstimationError> {
        let revision = self.realizer.design_revision();
        if let Some((cached_rev, dirs)) = self.cached_hyper_dirs.as_ref()
            && *cached_rev == revision
        {
            return Ok(dirs.clone());
        }
        let t_build = std::time::Instant::now();
        let dirs = try_build_spatial_log_kappa_hyper_dirs(
            data,
            self.realizer.spec(),
            self.realizer.design(),
            &self.spatial_terms,
        )?
        .ok_or_else(|| {
            EstimationError::InvalidInput(format!(
                "failed to build {} hyper_dirs at current {}",
                kind.adjective(),
                kind.coord_name(),
            ))
        })?;
        // Every accepted step realizes a new design revision, so this rebuild
        // runs once per step inside the gradient call, where nothing clocked it
        // (#2735).
        log::debug!(
            "[STAGE] {} psi derivative rebuild (design revision {revision}, {} directions): {:.3}s",
            kind.label(),
            dirs.len(),
            t_build.elapsed().as_secs_f64(),
        );
        self.cached_hyper_dirs = Some((revision, dirs.clone()));
        Ok(dirs)
    }

    /// Realize `theta`'s ψ tail on the cached design.
    ///
    /// Typed (gam#2760): see `apply_log_kappa` — a trial ψ the collection's model
    /// cannot be realized at is a domain wall, not a fatal error, and only the
    /// error VARIANT can carry that.
    fn ensure_theta(&mut self, theta: &Array1<f64>) -> Result<(), EstimationError> {
        if self
            .current_theta
            .as_ref()
            .is_some_and(|cached| theta_values_match(cached, theta))
        {
            return Ok(());
        }
        let t_ensure = std::time::Instant::now();
        let log_kappa = SpatialLogKappaCoords::from_theta_tail_with_dims(
            theta,
            self.rho_dim,
            self.dims_per_term.clone(),
        );
        self.realizer
            .apply_log_kappa(&log_kappa, &self.spatial_terms)?;
        // The ψ this realization is FOR. `ensure_theta` is memoized on θ, so
        // every line here is a distinct point, and the cost of a spatial fit is
        // the number of them: 518 realizations against 189 reported outer
        // evaluations on the 6-D k=100 fit. Which points those are — a line
        // search, a probe ladder, or one evaluation re-entered — cannot be read
        // from a line that prints only how long it took (#2735).
        log::debug!(
            "[STAGE] ensure_theta (apply_log_kappa, {} terms) psi={:?}: {:.3}s",
            self.spatial_terms.len(),
            theta
                .iter()
                .skip(self.rho_dim)
                .map(|value| format!("{value:.6}"))
                .collect::<Vec<_>>(),
            t_ensure.elapsed().as_secs_f64(),
        );
        self.current_theta = Some(theta.clone());
        self.memo = EvalMemo::default();
        Ok(())
    }

    fn spec(&self) -> &TermCollectionSpec {
        self.realizer.spec()
    }

    fn design(&self) -> &TermCollectionDesign {
        self.realizer.design()
    }
}

struct SingleBlockLatentCoordDesignCache {
    data: Array2<f64>,
    spec: TermCollectionSpec,
    design: TermCollectionDesign,
    config: StandardLatentCoordConfig,
    current_theta: Option<Array1<f64>>,
    current_latent: Option<std::sync::Arc<gam_terms::latent::LatentCoordValues>>,
    current_hyper_dirs: Option<Vec<gam_solve::estimate::reml::DirectionalHyperParam>>,
    memo: EvalMemo,
    rho_dim: usize,
    design_revision: u64,
}

impl SingleBlockLatentCoordDesignCache {
    fn new(
        data: Array2<f64>,
        spec: TermCollectionSpec,
        design: TermCollectionDesign,
        latent: &StandardLatentCoordConfig,
        rho_dim: usize,
    ) -> Result<Self, String> {
        if latent.term_index.get() >= spec.smooth_terms.len() {
            return Err(SmoothError::dimension_mismatch(format!(
                "latent-coordinate term index {} out of bounds for {} smooth terms",
                latent.term_index,
                spec.smooth_terms.len()
            ))
            .into());
        }
        if latent.feature_cols.len() != latent.values.latent_dim() {
            return Err(SmoothError::dimension_mismatch(format!(
                "latent-coordinate feature width mismatch: feature_cols={}, latent_dim={}",
                latent.feature_cols.len(),
                latent.values.latent_dim()
            ))
            .into());
        }
        if latent.values.n_obs() != data.nrows() {
            return Err(SmoothError::dimension_mismatch(format!(
                "latent-coordinate row mismatch: latent n={}, data n={}",
                latent.values.n_obs(),
                data.nrows()
            ))
            .into());
        }
        Ok(Self {
            data,
            spec,
            design,
            config: latent.clone(),
            current_theta: None,
            current_latent: None,
            current_hyper_dirs: None,
            memo: EvalMemo::default(),
            rho_dim,
            design_revision: 0,
        })
    }

    fn design_revision(&self) -> u64 {
        self.design_revision
    }

    fn design(&self) -> &TermCollectionDesign {
        &self.design
    }

    fn latent(&self) -> Result<std::sync::Arc<gam_terms::latent::LatentCoordValues>, String> {
        self.current_latent
            .as_ref()
            .cloned()
            .ok_or_else(|| "latent-coordinate cache has not been realized".to_string())
    }

    fn analytic_penalties(&self) -> Option<std::sync::Arc<gam_terms::AnalyticPenaltyRegistry>> {
        self.config.analytic_penalties.clone()
    }

    fn analytic_penalty_rho_count(&self) -> usize {
        self.config
            .analytic_penalties
            .as_ref()
            .map_or(0, |registry| registry.total_rho_count())
    }

    fn hyper_dirs(&self) -> Result<Vec<gam_solve::estimate::reml::DirectionalHyperParam>, String> {
        self.current_hyper_dirs
            .as_ref()
            .cloned()
            .ok_or_else(|| "latent-coordinate hyper_dirs cache has not been realized".to_string())
    }

    fn ensure_theta(&mut self, theta: &Array1<f64>) -> Result<(), EstimationError> {
        if self
            .current_theta
            .as_ref()
            .is_some_and(|cached| theta_values_match(cached, theta))
        {
            return Ok(());
        }
        let seed = &self.config.values;
        let analytic_rho_count = self.analytic_penalty_rho_count();
        let direct_hyper_count = latent_coord_direct_hyper_count(seed.id_mode(), seed.latent_dim());
        let expected = self.rho_dim + seed.len() + analytic_rho_count + direct_hyper_count;
        if theta.len() != expected {
            crate::bail_invalid_estim!(
                "latent-coordinate theta length mismatch: got {}, expected {expected} (rho_dim={}, n={}, d={}, analytic_rhos={analytic_rho_count}, direct_hypers={direct_hyper_count})",
                theta.len(),
                self.rho_dim,
                seed.n_obs(),
                seed.latent_dim(),
            );
        }
        let flat = theta.slice(s![self.rho_dim..self.rho_dim + seed.len()]).to_owned();
        let at_these_points = self
            .current_latent
            .as_ref()
            .is_some_and(|current| theta_values_match(current.as_flat(), &flat));
        if !at_these_points {
            let latent = std::sync::Arc::new(seed.moved_to(flat));
            self.config.write_points(&latent, &self.spec, &mut self.data);
            let rebuilt = build_term_collection_design(self.data.view(), &self.spec)?;
            if rebuilt.design.ncols() != self.design.design.ncols() {
                crate::bail_invalid_estim!(
                    "latent-coordinate design topology changed: rebuilt p={}, cached p={}",
                    rebuilt.design.ncols(),
                    self.design.design.ncols()
                );
            }
            let hyper_dirs = latent_coord_hyper_dirs(
                &latent,
                &self.spec,
                &rebuilt,
                self.config.term_index,
                analytic_rho_count,
            )?;
            self.design = rebuilt;
            self.current_hyper_dirs = Some(hyper_dirs);
            self.current_latent = Some(latent);
            self.design_revision = self.design_revision.wrapping_add(1);
        }
        self.current_theta = Some(theta.clone());
        self.memo = EvalMemo::default();
        Ok(())
    }

    fn reset(&mut self) {
        self.current_theta = None;
        self.current_latent = None;
        self.current_hyper_dirs = None;
        self.memo = EvalMemo::default();
    }
}

