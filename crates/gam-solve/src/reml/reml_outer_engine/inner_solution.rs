use super::*;

/// Specifies whether the model uses profiled scale (Gaussian REML) or
/// fixed dispersion (non-Gaussian LAML).
#[derive(Clone, Debug)]
pub enum DispersionHandling {
    /// Gaussian REML: φ̂ = D_p / (n − M_p), profiled out of the objective.
    /// The cost includes (n−M_p)/2 · log(2πφ̂) and the gradient includes
    /// the profiled scale derivative. Always includes both logdet terms.
    ProfiledGaussian,
    /// Non-Gaussian LAML, or maximum penalized likelihood without its two determinants `½ log|H|`
    /// and `−½ log|S|₊`.
    Fixed {
        phi: f64,
        include_logdet_h: bool,
        include_logdet_s: bool,
    },
}

/// What the constrained Laplace normalizer reads at an inner mode (gam#2765).
#[derive(Clone, Debug)]
pub struct ConeNormalizerInput {
    /// Every linear inequality row of the inner problem over the joint coefficients,
    /// `rows · β ≥ bounds`, at any row scale.
    pub rows: Array2<f64>,
    pub bounds: Array1<f64>,
    /// `∇F(β̂)`, the penalized inner objective's unprojected gradient at the mode (the KKT
    /// gradient `A_actᵀμ` plus the certified residual), in the objective's own (unscaled) units.
    pub gradient: Array1<f64>,
    /// How the CONSTRAINT SYSTEM moves with the ψ coordinates, for a family whose rows are a
    /// function of one (gam#3171). `None` where the rows are fixed along every coordinate,
    /// which is every family whose cone is a statement about coefficients alone and the whole
    /// standard route, where `A` and `b` are the fit's own
    /// `PirlsResult::linear_constraints_transformed`.
    pub constraint_motion: Option<Arc<dyn ConeRowMotionSource>>,
    /// `Some(φ̂)` where the criterion profiles a Gaussian scale out, `None` at fixed dispersion.
    ///
    /// The term normalizes `∫_{Aβ ≥ b} exp(−E(β)/φ̂) dβ`, a posterior with precision `M/φ̂` and
    /// gradient `g/φ̂`. `φ̂` is that of `profiled_gaussian_scale`, so the term and the criterion
    /// price one posterior (gam#2765).
    pub profiled_scale: Option<f64>,
}

/// The constraint system's motion along the ψ coordinates (gam#3171).
///
/// A family whose inequality rows are built on a design serves `Ȧ` and `ḃ` here, as the monotone
/// transformation does, whose rows `α_k(x_i) = ψ_iᵀA[k,:] ≥ 0` move with a length scale.
///
/// The index is that of the ψ coordinate, `0..ext_dim`. The rates are those of
/// [`ConeNormalizerInput::rows`] at the scale of those rows: `P(u ≥ 0)` doesn't change when a row
/// is multiplied by a positive number, so the term's own scaling adds nothing.
///
/// Both methods answer on demand. The rows of such a cone are the largest object the term reads,
/// and one block for each pair of coordinates would square them.
pub trait ConeRowMotionSource: std::fmt::Debug + Send + Sync {
    /// `(Ȧ_e, ḃ_e)` along ψ coordinate `e`, or `None` where it does not move the system.
    fn first(
        &self,
        psi_index: usize,
    ) -> Result<Option<crate::constrained_posterior::ConeRowMotion>, String>;

    /// `(Ä_ef, b̈_ef)` along the ψ pair, or `None` where the pair does not move it.
    fn second(
        &self,
        psi_index_e: usize,
        psi_index_f: usize,
    ) -> Result<Option<crate::constrained_posterior::ConeRowMotion>, String>;
}

/// The constrained Laplace term `L = ½ln|M| + C` priced at one inner mode (gam#2765), with the
/// face the mode sits on.
///
/// [`crate::constrained_posterior::ConeLaplace`] prices `L` in the natural parameters of its
/// constraint sites, so it never forms `M⁻¹`, `W` or `ln|M|` and its precision
/// `Λ = M + AᵀT̃A` is positive definite wherever the mode is a strict minimum on the cone.
/// The assembly that prices the term installs `Λ` as the criterion's log-determinant operator
/// ([`crate::estimate::reml::assembly::InnerAssembly::build`]), which leaves the evaluator exactly
/// the three pieces [`ConeLaplace`](crate::constrained_posterior::ConeLaplace) does not return:
/// `½ln|Λ|` in the value, `½tr(Λ⁻¹Ṁ)` in the gradient, and
/// `½tr(Λ⁻¹M̈) − ½tr(Λ⁻¹Ṁ_lΛ⁻¹Ṁ_k)` in the Hessian.
#[derive(Clone, Debug)]
pub struct ConeNormalizerTerm {
    /// `L` at this mode, with the state its outer derivatives contract.
    pub laplace: crate::constrained_posterior::ConeLaplace,
    /// What the term was priced from: its gradient gives the face's multipliers, and its row
    /// motion moves the term and the mode (gam#3171).
    pub input: Arc<ConeNormalizerInput>,
    /// The face of the active rows, on which `∇F(β̂)` moves by `Mβ̂̇ + ∂_θ∇F`. `None` where no row
    /// is active: the mode is then stationary, and the gradient stays zero.
    pub face: Option<Arc<ActiveFace>>,
    /// The state a profiled scale's own motion moves, `None` at fixed dispersion where `φ̂` is
    /// not a function of the outer coordinates.
    pub profiled: Option<ProfiledConeScale>,
}

/// What a profiled Gaussian scale contributes to the constrained Laplace term's derivatives
/// (gam#2765, gam#3234).
///
/// At profiled dispersion the posterior the term truncates is `N(·, (M/φ̂)⁻¹)`, and `φ̂ = D_p/ν`
/// moves with every outer coordinate. So the precision and the KKT gradient the term reads move
/// through TWO channels: the family's own drift `Ṁ`, and the scale, which rescales both. Writing
/// `ℓ_k = φ̂̇_k/φ̂`,
///
/// ```text
/// d(M/φ̂)/dθ_k = Ṁ_k/φ̂ − ℓ_k·(M/φ̂),    d(g/φ̂)/dθ_k = ġ_k/φ̂ − ℓ_k·(g/φ̂),
/// ```
///
/// which is why the second term of each is held here, already applied to the two vectors
/// [`ConeLaplaceMotion`](crate::constrained_posterior::ConeLaplaceMotion) contracts them with.
#[derive(Clone, Debug)]
pub struct ProfiledConeScale {
    /// `g/φ̂`, the KKT gradient the term was priced on.
    pub gradient: Array1<f64>,
    /// `M/φ̂` on the vectors a pair's second drift is read on, `δ̄` first, and on `R = Λ⁻¹Aᵀ`.
    pub precision_on_loads: Array2<f64>,
    pub precision_on_normals: Array2<f64>,
    /// `p − tr(Λ⁻¹M/φ̂)`.
    ///
    /// The criterion's log-determinant is taken on `Λ̃ = M + φ̂AᵀT̃A`, so its own gradient trace
    /// prices `½tr(Λ̃⁻¹Ṁ_k)` and misses the scale channel of the determinant entirely. The
    /// difference is exactly `½ℓ_k` times this trace: `½ℓ_k[p − tr(Λ̃⁻¹M)]`, with the `p` coming
    /// from `(p/2)ln φ̂`, the part of `½ln|Λ̃|` that is pure scale.
    pub trace_deficit: f64,
    /// `B = Λ̃⁻¹M = Λ⁻¹(M/φ̂)`, the share of the Laplace precision the likelihood carries. The
    /// scale channel of `½ln|Λ̃|` at second order reads it through `tr(Λ̃⁻¹Ṁ_k(I − B))` and
    /// `tr(B(I − B))` (gam#3234).
    pub precision_fraction: Array2<f64>,
    /// `Λ⁻¹ = (M/φ̂ + AᵀT̃A)⁻¹`, the inverse Laplace precision in the scaled units `B` is taken in.
    pub laplace_precision_inverse: Array2<f64>,
}

impl ConeNormalizerTerm {
    /// Price `L` at a mode. The criterion's log-determinant is then taken on `Λ = M + AᵀT̃A`, whose
    /// second part is [`Self::added_rows`].
    ///
    /// `precision` is `M` in the objective's units. It may be indefinite along an active row's
    /// normal, and `Λ` is positive definite all the same wherever the mode is a strict minimum on
    /// the cone, so its determinant needs no rank floor.
    /// [`crate::estimate::reml::assembly::InnerAssembly`] installs `Λ` as the solution's
    /// `hessian_op`, the only one there is.
    pub fn price(
        input: &Arc<ConeNormalizerInput>,
        beta: &Array1<f64>,
        precision: &Array2<f64>,
    ) -> Result<Self, crate::constrained_posterior::ConeLaplaceRefusal> {
        // The integral is `∫_{Aβ ≥ b} exp(−E(β)/φ̂)`, so the posterior it truncates has precision
        // `M/φ̂` and gradient `g/φ̂`. At fixed dispersion `φ̂` is 1 and both are the objective's
        // own; a profiled scale divides them, and `Λ̃ = φ̂Λ = M + φ̂AᵀT̃A` multiplies back, so the
        // criterion's log-determinant stays on a precision in the objective's units.
        let phi = input.profiled_scale.unwrap_or(1.0);
        let scaled_precision = if phi == 1.0 {
            precision.clone()
        } else {
            precision.mapv(|value| value / phi)
        };
        let scaled_gradient = if phi == 1.0 {
            input.gradient.clone()
        } else {
            input.gradient.mapv(|value| value / phi)
        };
        let laplace = crate::constrained_posterior::ConeLaplace::evaluate(
            &input.rows,
            &input.bounds,
            beta,
            &scaled_gradient,
            &scaled_precision,
        )?;
        let profiled = input.profiled_scale.map(|_| {
            let inverse = laplace.laplace_precision_inverse();
            // Both factors are symmetric, so the trace is their entrywise product.
            let kept: f64 = inverse
                .iter()
                .zip(scaled_precision.iter())
                .map(|(left, right)| left * right)
                .sum();
            ProfiledConeScale {
                precision_on_loads: scaled_precision.dot(&laplace.pair_loads()),
                precision_on_normals: gam_linalg::faer_ndarray::fast_ab(
                    &scaled_precision,
                    laplace.normal_solves(),
                ),
                trace_deficit: beta.len() as f64 - kept,
                gradient: scaled_gradient,
                precision_fraction: inverse.dot(&scaled_precision),
                laplace_precision_inverse: inverse.clone(),
            }
        });
        Ok(Self { laplace, input: Arc::clone(input), face: None, profiled })
    }

    /// The rows of `Λ − M` in the objective's own units.
    pub(crate) fn added_rows(&self) -> SignedRows {
        self.laplace.added_rows().times(self.input.profiled_scale.unwrap_or(1.0))
    }
}

/// A pair callback that evaluates each fixed-β pair object once per solution: every object is a
/// function of the one mode the solution carries, so a second request returns the first result.
pub(crate) fn memoized_pair_fn(pair_fn: HyperCoordPairFn) -> HyperCoordPairFn {
    let memo: Arc<std::sync::Mutex<std::collections::HashMap<(usize, usize), gam_problem::HyperCoordPair>>> =
        Arc::default();
    Arc::new(move |i: usize, j: usize| {
        if let Some(pair) = memo.lock().expect("pair memo lock poisoned").get(&(i, j)) {
            return Ok(pair.clone());
        }
        let pair = pair_fn(i, j)?;
        memo.lock()
            .expect("pair memo lock poisoned")
            .insert((i, j), pair.clone());
        Ok(pair)
    })
}

/// What the outer evaluator needs of an inner solve, whichever solver did it.
pub struct InnerSolution<'dp> {
    // === Objective ingredients ===
    /// ℓ(β̂) — log-likelihood at the converged mode.
    /// For Gaussian: −0.5 × deviance (RSS). For GLMs: actual log-likelihood.
    pub log_likelihood: f64,

    /// β̂ᵀS(ρ)β̂ — penalty quadratic form at the mode.
    pub penalty_quadratic: f64,

    // === The factorization (single source of truth for all linear algebra) ===
    /// The factorization of the Hessian: value, gradient and Hessian of the criterion read this one
    /// object.
    ///
    /// It is that of the observed Hessian `X'W_obs X + S` at the mode. With Fisher weights the
    /// criterion would be a PQL surrogate for a link that isn't canonical, and no Laplace
    /// approximation.
    ///
    /// The exception is a family with a `CustomFamily::criterion_curvature_family` (gam#2748),
    /// whose Hessian has a term that can cancel the curvature at the mode without widening the
    /// likelihood. This operator leaves that term out and [`Self::mode_response_op`] has it. A fit
    /// with a learned link of one predictor is priced on the expected weight for the same reason.
    pub hessian_op: Arc<dyn HessianFactorization>,

    /// The operator of the mode's response `v_k = ∂β̂/∂θ_k`, where it isn't [`Self::hessian_op`].
    ///
    /// `v_k` is solved against the exact Hessian of the objective the inner solve converged on. The
    /// criterion's log-determinant can be taken on another curvature on purpose: for a
    /// `CustomFamily::criterion_curvature_family` (gam#2748); under Firth, where value and trace
    /// share `M_DD = H + S_λ + H_Φ` while the mode solves `M_DD` plus a completion whose own
    /// derivative no family has (#2612); and for a Firth fit of one predictor, priced on
    /// `XᵀWX + S_λ` while the mode solves `XᵀWX + S_λ − H_φ`. With `hessian_op` in its place the
    /// gradient, which reads `v_k` through `½ tr(M_DD⁻¹ D_β M_DD[v_k])`, would be that of another
    /// function.
    pub mode_response_op: Option<Arc<dyn HessianFactorization>>,

    // === Coefficients and penalty structure ===
    /// β̂ — coefficients at the converged mode (in the operator's native basis).
    pub beta: Array1<f64>,

    /// The penalty `λ_k S_k` of each ρ, by a full root or a root of its block.
    pub penalty_coords: Vec<PenaltyCoordinate>,

    /// Derivatives of log|S(ρ)|₊ — precomputed from penalty structure.
    pub penalty_logdet: PenaltyLogdetDerivs,

    // === Family-specific derivative info ===
    /// The third and fourth derivatives of a family that isn't Gaussian. They are those of the
    /// observed weights, with the terms of the residual that a link has when it isn't canonical:
    ///   c_obs = c_Fisher + h'*B - (y-mu)*B_eta
    ///   d_obs = d_Fisher + h''*B + 2*h'*B_eta - (y-mu)*B_etaeta
    pub deriv_provider: Arc<dyn HessianDerivativeProvider + 'dp>,

    // === Corrections ===
    /// Optional exact Jeffreys/Firth term in the active coefficient basis.
    pub firth: Option<ExactJeffreysTerm>,

    /// Additive correction for the Hessian logdet when `hessian_op` encodes a
    /// uniformly rescaled exact curvature matrix.
    pub hessian_logdet_correction: f64,

    /// When the cost uses `log|U_Sᵀ H U_S|_+` (rank-deficient LAML fix),
    /// this carries the matching projected kernel so the gradient trace
    /// `tr(K · Ḣ)` agrees with the cost's derivative.  See
    /// [`PenaltySubspaceTrace`] for the full derivation.
    pub penalty_subspace_trace: Option<Arc<PenaltySubspaceTrace>>,

    /// The determinant of the coefficients no penalty reaches, which the criterion takes away from
    /// `log|H|`. `None` takes nothing away.
    pub free_curvature: Option<Arc<FreeCurvature>>,

    /// The scale `s` of a `hessian_op` that is `s` times the curvature,
    /// `H_op = s · (∇²(-ℓ) + Σ_k e^{ρ_k} S_k)`. A survival family uses it to keep the
    /// eigendecomposition in range.
    ///
    /// `∂H_op/∂ρ_k = s · λ_k S_k`, so the trace with `H_op⁻¹` is the derivative of the unscaled
    /// `log|H|`. The value `log|H_op|` has `p · log(s)` too much, which the caller takes out
    /// through `hessian_logdet_correction = −p · log(s)`. One who sets `s ≠ 1` has to do both, or
    /// gradient and value disagree by the factor `s`.
    /// `survival::location_scale::exact_newton_outer_curvature` is the example. Positive and
    /// finite, `1.0` without a scale.
    pub rho_curvature_scale: f64,

    // === Model dimensions ===
    /// Number of observations.
    pub n_observations: usize,

    /// M_p: dimension of the penalty null space (unpenalized coefficients).
    pub nullspace_dim: f64,

    /// `½·Σᵢ log(wᵢ)` over the prior weights: the part of the Gaussian normalization
    /// `½·Σᵢ log(2π·φ/wᵢ) = (n/2)·log(2πφ) − ½·Σᵢ log(wᵢ)` that `log_likelihood` leaves out.
    ///
    /// It is constant in ρ. But without it a common factor `c` of all weights adds `(n/2)·log c` to
    /// the value of the profiled criterion, and the selected λ̂ then depended on the unit of the
    /// weights (#877). A criterion at fixed dispersion has no such normalization and doesn't read
    /// it.
    pub gaussian_weight_log_sum_half: f64,

    /// The magnitude the profiled deviance is accumulated from, whose unit roundoff floors it
    /// (`smooth_floor_dp`). Only the `ProfiledGaussian` arm reads it.
    pub dp_floor_scale: f64,

    /// How the dispersion parameter is handled.
    pub dispersion: DispersionHandling,

    // === Extended hyperparameter coordinates (ψ / τ) ===
    /// External (non-ρ) hyperparameter coordinates with their fixed-β objects.
    /// These are appended after the ρ coordinates in the gradient/Hessian output.
    pub ext_coords: Vec<HyperCoord>,

    /// The second-order terms at fixed β of a pair of extended coordinates, or of one with a ρ.
    /// `None` gives no outer Hessian for them. Shared, so that a derived solution such as that of
    /// an active face can pass it on.
    pub ext_coord_pair_fn: Option<HyperCoordPairFn>,

    /// Callback for ρ × ext cross pairs:
    /// (rho_index, ext_index) → Result<HyperCoordPair, String>.
    pub rho_ext_pair_fn: Option<HyperCoordPairFn>,

    /// `M_i[u] = D_β B_i[u]` for an extended coordinate and a direction, shared as above.
    pub fixed_drift_deriv: Option<FixedDriftDerivFn>,

    /// Direction-contracted second-order ψ hook (#740). The outer Hessian applies
    /// it once per ψ axis, which answers a column of ψψ pairs in one family row
    /// pass, in place of `ext_coord_pair_fn`'s pass per pair. See
    /// [`ContractedPsiSecondOrderFn`].
    pub contracted_psi_second_order: Option<ContractedPsiSecondOrderFn>,

    /// The residual `r = ∇_β L_pen(β̂)` on the free subspace (see [`ProjectedKktResidual`]). `Some`
    /// corrects the value by `−½ rᵀ H⁻¹ r` and the derivatives by those of that term. `None` is for
    /// a caller whose mode is exact.
    pub kkt_residual: Option<ProjectedKktResidual>,

    /// Optional active linear-inequality constraints at the converged inner
    /// iterate. The evaluator restricts every mode response `v_k = ∂β/∂ρ_k` to
    /// their tangent ([`FaceModeResponse`]); the value and trace geometry is
    /// the solution's own. `None` prices an unconstrained mode.
    pub active_constraints: Option<Arc<ActiveLinearConstraintBlock>>,

    /// The constrained Laplace term `L = ½ln|M| + C` priced at this mode (gam#2765). `Some`
    /// replaces the criterion's full-space `½ log|M|` by the log-normalizer of the Laplace
    /// integral over the feasible cone, which names no active set, so the criterion stays
    /// continuous where the active set changes. `None` prices no truncation.
    pub cone_normalizer: Option<Arc<ConeNormalizerTerm>>,
}

impl InnerSolution<'_> {
    /// The operator every response `v_k = ∂β̂/∂θ_k` is solved against: [`Self::mode_response_op`]
    /// where there is one, else [`Self::hessian_op`].
    pub(crate) fn mode_response_operator(&self) -> &dyn HessianFactorization {
        match self.mode_response_op.as_deref() {
            Some(op) => op,
            None => &*self.hessian_op,
        }
    }

    /// The profiled Gaussian scale at this mode, `None` where the dispersion is fixed.
    pub(crate) fn profiled_scale(&self) -> Result<Option<ProfiledGaussianScale>, String> {
        match self.dispersion {
            DispersionHandling::Fixed { .. } => Ok(None),
            DispersionHandling::ProfiledGaussian => profiled_gaussian_scale(
                self.log_likelihood,
                self.penalty_quadratic,
                self.n_observations,
                self.nullspace_dim,
                self.dp_floor_scale,
            )
            .map(Some),
        }
    }

    /// Whether the criterion prices `log|H|` and whether it prices `log|S|₊`.
    pub(crate) fn priced_determinants(&self) -> (bool, bool) {
        match self.dispersion {
            DispersionHandling::ProfiledGaussian => (true, true),
            DispersionHandling::Fixed { include_logdet_h, include_logdet_s, .. } => {
                (include_logdet_h, include_logdet_s)
            }
        }
    }
}

impl<'dp> InnerSolution<'dp> {
    /// A solution with the parts every fit has and nothing optional: a Gaussian mode with one
    /// curvature, no Jeffreys term, no constraint and no coordinate beyond ρ. The nullspace is
    /// what the penalties leave free.
    pub fn new(
        log_likelihood: f64,
        penalty_quadratic: f64,
        beta: Array1<f64>,
        n_observations: usize,
        hessian_op: Arc<dyn HessianFactorization>,
        penalty_coords: Vec<PenaltyCoordinate>,
        penalty_logdet: PenaltyLogdetDerivs,
        dispersion: DispersionHandling,
    ) -> Self {
        let penalty_rank: usize = penalty_coords.iter().map(PenaltyCoordinate::rank).sum();
        Self {
            log_likelihood,
            penalty_quadratic,
            hessian_op,
            mode_response_op: None,
            nullspace_dim: beta.len().saturating_sub(penalty_rank) as f64,
            beta,
            penalty_coords,
            penalty_logdet,
            deriv_provider: Arc::new(GaussianDerivatives),
            firth: None,
            hessian_logdet_correction: 0.0,
            penalty_subspace_trace: None,
            free_curvature: None,
            rho_curvature_scale: 1.0,
            n_observations,
            gaussian_weight_log_sum_half: 0.0,
            dp_floor_scale: 1.0,
            dispersion,
            ext_coords: Vec::new(),
            ext_coord_pair_fn: None,
            rho_ext_pair_fn: None,
            fixed_drift_deriv: None,
            contracted_psi_second_order: None,
            kkt_residual: None,
            active_constraints: None,
            cone_normalizer: None,
        }
    }
}
