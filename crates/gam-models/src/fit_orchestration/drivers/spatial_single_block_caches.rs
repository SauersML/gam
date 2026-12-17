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
                "{}: a spatial term has no length-scale derivatives at this trial point",
                kind.label(),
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

    #[cfg(test)]
    fn spec(&self) -> &TermCollectionSpec {
        self.realizer.spec()
    }

    fn design(&self) -> &TermCollectionDesign {
        self.realizer.design()
    }
}
