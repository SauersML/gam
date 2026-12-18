use super::*;

/// Specifies whether the model uses profiled scale (Gaussian REML) or
/// fixed dispersion (non-Gaussian LAML).
#[derive(Clone, Debug)]
pub enum DispersionHandling {
    /// Gaussian REML: φ̂ = D_p / (n − M_p), profiled out of the objective.
    /// The cost includes (n−M_p)/2 · log(2πφ̂) and the gradient includes
    /// the profiled scale derivative. Always includes both logdet terms.
    ProfiledGaussian,
    /// Non-Gaussian LAML or maximum penalized likelihood.
    ///
    /// `include_logdet_h` controls whether ½ log|H| is included (true for full
    /// LAML, false for MPL/PQL).
    /// `include_logdet_s` controls whether −½ log|S|₊ is included.
    ///
    /// Standard LAML: `Fixed { phi: 1.0, include_logdet_h: true, include_logdet_s: true }`
    /// MaxPenalizedLikelihood: `Fixed { phi: 1.0, include_logdet_h: false, include_logdet_s: false }`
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
    /// The Laplace integral the term normalizes is `∫_{Aβ ≥ b} exp(−E(β)/φ̂) dβ`, so the
    /// posterior it truncates has precision `M/φ̂` and KKT gradient `g/φ̂`. At fixed dispersion
    /// `φ̂` is 1 and the two are the objective's own. Read through
    /// `profiled_gaussian_scale`, the one rule for `φ̂`, so
    /// the term and the criterion cannot price two posteriors for one mode (gam#2765).
    pub profiled_scale: Option<f64>,
}

/// The constraint system's motion along the ψ coordinates (gam#3171).
///
/// A family whose inequality rows are built on a design serves `Ȧ` and `ḃ` here; the
/// transformation-normal monotonicity cone is the case the issue names, whose rows
/// `α_k(x_i) = ψ_iᵀA[k,:] ≥ 0` are the covariate design rows and therefore move with the Duchon
/// length scale.
///
/// The index is the ψ coordinate's own, `0..ext_dim` — the engine's coordinate `c` minus its
/// `ρ` count `k`, which is the same index the hyper layout addresses its design axes by. The
/// rates are over the rows exactly as [`ConeNormalizerInput::rows`] carries them, at that row
/// scale: `P(u ≥ 0)` is invariant to a positive rescaling of any row, so the term's internal
/// unit-scaling contributes nothing and a producer hands over `d(rows)/dψ` unnormalized.
///
/// Both methods answer on demand rather than by materializing `ext_dim` (and `ext_dim²`) dense
/// row blocks: a cone with `n·(p_resp − 1)` rows is already the largest object the term reads,
/// and the pair grid would square it.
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
    /// Price `L` at a mode, and return it with `Λ = M + AᵀT̃A`, the precision the criterion's
    /// log-determinant is then taken on.
    ///
    /// `precision` is `M`, the precision the criterion prices, in the objective's own (unscaled)
    /// units; it may be indefinite along an active row's normal, which is the regime the
    /// covariance form cannot represent. `Λ` is positive definite wherever the mode is a strict
    /// minimum on the cone, so the criterion's log-determinant on it is an ordinary determinant
    /// with no rank floor and no eigenvalue regularization.
    ///
    /// This is the ONE place `Λ` is derived. [`crate::estimate::reml::assembly::InnerAssembly`]
    /// calls it as it builds a solution and installs the returned precision as that solution's
    /// `hessian_op`; nothing else may form a second one.
    pub fn price(
        input: &Arc<ConeNormalizerInput>,
        beta: &Array1<f64>,
        precision: &Array2<f64>,
    ) -> Result<(Self, Array2<f64>), crate::constrained_posterior::ConeLaplaceRefusal> {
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
        let mut lambda = laplace.laplace_precision().clone();
        if phi != 1.0 {
            lambda.mapv_inplace(|value| value * phi);
        }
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
                precision_on_normals: scaled_precision.dot(laplace.normal_solves()),
                trace_deficit: beta.len() as f64 - kept,
                gradient: scaled_gradient,
                precision_fraction: inverse.dot(&scaled_precision),
                laplace_precision_inverse: inverse.clone(),
            }
        });
        Ok((
            Self {
                laplace,
                input: Arc::clone(input),
                face: None,
                profiled,
            },
            lambda,
        ))
    }

    /// `Λ − M` in the objective's own units.
    pub(crate) fn added_precision(&self) -> Array2<f64> {
        self.laplace.added_precision() * self.input.profiled_scale.unwrap_or(1.0)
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

/// The unified inner solution produced by any inner solver.
///
/// Contains everything the outer REML/LAML evaluator needs. Produced by:
/// - Single-block PIRLS (via `PirlsResult::into_inner_solution()`)
/// - Blockwise coupled Newton (via `BlockwiseInnerResult::into_inner_solution()`)
/// - Sparse Cholesky (via `SparsePenalizedSystem::into_inner_solution()`)
pub struct InnerSolution<'dp> {
    // === Objective ingredients ===
    /// ℓ(β̂) — log-likelihood at the converged mode.
    /// For Gaussian: −0.5 × deviance (RSS). For GLMs: actual log-likelihood.
    pub log_likelihood: f64,

    /// β̂ᵀS(ρ)β̂ — penalty quadratic form at the mode.
    pub penalty_quadratic: f64,

    // === The factorization (single source of truth for all linear algebra) ===
    /// The Hessian operator providing logdet, trace, and solve.
    /// Both cost and gradient use this same object.
    ///
    /// IMPORTANT: This MUST encode the **observed** Hessian H_obs = X'W_obs X + S
    /// at the converged mode, where W_obs includes the residual-dependent correction
    /// for non-canonical links. Using expected Fisher H_Fisher = X'W_Fisher X + S
    /// would make this a PQL surrogate rather than the exact Laplace approximation.
    /// See response.md Section 3 for the mathematical justification.
    ///
    /// The exception is a family with a `CustomFamily::criterion_curvature_family` (gam#2748),
    /// whose Hessian has a term that can cancel the curvature at the mode without widening the
    /// likelihood. This operator leaves that term out and [`Self::mode_response_op`] has it. A fit
    /// with a learned link of one predictor is priced on the expected weight for the same reason.
    pub hessian_op: Arc<dyn HessianFactorization>,

    /// OPTIONAL distinct operator for the IFT mode response `v_k = ∂β̂/∂θ_k`.
    ///
    /// `v_k` is a property of the INNER STATIONARITY SYSTEM, so it must be
    /// solved against the exact Hessian of the objective the inner solve
    /// converged on. That is normally [`Self::hessian_op`], and `None` — the
    /// default — says exactly that.
    ///
    /// The two part company when the criterion's `log|·|` is deliberately taken
    /// on a curvature surrogate rather than on the inner objective's true
    /// Hessian. A `CustomFamily::criterion_curvature_family` is one case (gam#2748). The
    /// Jeffreys/Firth path is the other (#2612): the LAML
    /// logdet and its trace kernel share the divided-difference
    /// `M_DD = H + S_λ + H_Φ`, because folding the second-order completion into
    /// the scalar would need the completion's own β-drift (third directional
    /// derivatives no family exposes) to keep the trace consistent with it —
    /// while the inner mode genuinely solves `M_true = M_DD + completion`.
    /// Borrowing `hessian_op` for `v_k` there makes the analytic outer gradient
    /// the derivative of a different function than the criterion's value,
    /// because `v_k` enters the gradient through the drift trace
    /// `½ tr(M_DD⁻¹ D_β M_DD[v_k])`.
    ///
    /// A Firth fit of one linear predictor is another: its remainder completes
    /// `½log|H|` on `XᵀWX + S_λ`, while the inner mode solves `XᵀWX + S_λ − H_φ`.
    ///
    /// Set this ONLY to a genuinely different operator; leaving it `None` keeps
    /// every existing lane byte-identical.
    pub mode_response_op: Option<Arc<dyn HessianFactorization>>,

    // === Coefficients and penalty structure ===
    /// β̂ — coefficients at the converged mode (in the operator's native basis).
    pub beta: Array1<f64>,

    /// Penalty coordinates for the rho block.
    ///
    /// Each coordinate represents one smoothing-parameter direction
    ///   A_k = λ_k S_k
    /// through either a full-root or a block-local root.
    pub penalty_coords: Vec<PenaltyCoordinate>,

    /// Derivatives of log|S(ρ)|₊ — precomputed from penalty structure.
    pub penalty_logdet: PenaltyLogdetDerivs,

    // === Family-specific derivative info ===
    /// Provider of third-derivative corrections for non-Gaussian families.
    ///
    /// The c and d arrays (dW/deta, d^2W/deta^2) carried by this provider MUST
    /// be the **observed** derivatives, not the Fisher derivatives. For non-canonical
    /// links the observed c/d include residual-dependent corrections:
    ///   c_obs = c_Fisher + h'*B - (y-mu)*B_eta
    ///   d_obs = d_Fisher + h''*B + 2*h'*B_eta - (y-mu)*B_etaeta
    /// These corrections matter for the outer gradient (C\[v\] correction) and
    /// outer Hessian (Q[v_k, v_l] correction). See response.md Section 3.
    pub deriv_provider: Box<dyn HessianDerivativeProvider + 'dp>,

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

    /// Uniform scale `s` applied to rho-coordinate penalty derivatives in the
    /// H-dependent trace / solve parts of the outer calculus.
    ///
    /// ## Contract (CRITICAL — gradient/cost consistency)
    ///
    /// `rho_curvature_scale` is NOT a free knob.  It encodes the convention
    /// that the supplied `hessian_op` represents the **rescaled** curvature
    /// `H_op = s · (∇²(-ℓ) + Σ_k e^{ρ_k} S_k)`, i.e. every contribution to
    /// the curvature (likelihood Hessian AND penalty `λ_k S_k`) has been
    /// uniformly multiplied by `s` before reaching the evaluator.  Under this
    /// convention:
    ///
    /// * `∂H_op/∂ρ_k = s · λ_k S_k` (matches the `curvature_lambdas = s · λ`
    ///   drift used inside the gradient's trace term),
    /// * `K = H_op⁻¹ = (1/s) · (∇²(-ℓ) + λS)⁻¹`,
    /// * `tr(K · ∂H_op/∂ρ_k) = tr((∇²(-ℓ) + λS)⁻¹ · λ_k S_k)` (the analytic
    ///   gradient of the **unscaled** `log|H|`),
    /// * `log|H_op| = log|∇²(-ℓ) + λS| + p · log(s)`, which the caller MUST
    ///   un-scale by supplying `hessian_logdet_correction += −p · log(s)` so
    ///   that `hop.logdet() + hessian_logdet_correction` evaluates the same
    ///   unscaled `log|H|` whose derivative the gradient trace computes.
    ///
    /// Callers that set `rho_curvature_scale ≠ 1` without ALSO pre-scaling
    /// `hessian_op` AND adding the matching `−p·log(s)` term to
    /// `hessian_logdet_correction` will get a gradient that is off by the
    /// factor `s` from `dV/dρ_k`.  The unified evaluator does **not** scale
    /// `hop` for the caller — that would defeat the purpose of the
    /// curvature-conditioning trick survival families use to keep the
    /// outer eigendecomposition numerically stable.
    ///
    /// See `survival::location_scale::exact_newton_outer_curvature` for the
    /// canonical example: `rho_curvature_scale = exp(-log_scale)` paired with
    /// `hessian_logdet_correction = p · log_scale = −p · log(scale)`.
    ///
    /// The evaluator enforces `rho_curvature_scale > 0` and finite; pass
    /// `1.0` (the documented default) when no curvature conditioning is in
    /// play.
    pub rho_curvature_scale: f64,

    /// Configured prior over rho coordinates. The evaluator receives the
    /// realized cost/gradient tuple separately; this copy lets EFS use the
    /// conjugate Gamma rate in its multiplicative denominator.
    pub rho_prior: gam_problem::RhoPrior,

    // === Model dimensions ===
    /// Number of observations.
    pub n_observations: usize,

    /// M_p: dimension of the penalty null space (unpenalized coefficients).
    pub nullspace_dim: f64,

    /// ½·Σᵢ log(wᵢ) — half the sum of log prior weights.
    ///
    /// This is the per-observation Gaussian normalization constant that the
    /// `log_likelihood` (computed by
    /// `crate::pirls::pirls_data_log_kernel_from_eta`) deliberately drops. The
    /// full weighted-Gaussian negative log-likelihood normalization is
    ///   ½·Σᵢ log(2π·φ/wᵢ) = (n/2)·log(2πφ) − ½·Σᵢ log(wᵢ),
    /// because `Var(yᵢ) = φ/wᵢ` under inverse-variance prior weights.
    ///
    /// Dropping `−½·Σ log(wᵢ)` does not move the ρ-argmin in exact arithmetic
    /// (it is constant in ρ), but it makes the ProfiledGaussian objective VALUE
    /// scale-dependent: under a global rescale `w → c·w` the invariance-
    /// preserving smoothing `λ → c·λ` leaves the cost SHAPE fixed but inflates
    /// its absolute value by `(n/2)·log c`. That inflation breaks the exact
    /// weight-scale invariance of the selected λ̂ / EDF / fit (issue #877).
    /// Restoring this term makes the ProfiledGaussian cost value exactly
    /// invariant to `w → c·w` (with σ̂² absorbing the c factor), matching mgcv.
    ///
    /// Only consumed by the `ProfiledGaussian` arm; the `Fixed`-dispersion arm
    /// already omits the Gaussian normalization constant by design and is not
    /// affected.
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

    /// Callback to compute second-order fixed-β objects for a pair (i, j)
    /// of external coordinates (or external × ρ cross pairs).
    /// Arguments: (ext_index_i, ext_index_j) → Result<HyperCoordPair, String>.
    /// When None, the outer Hessian is not computed for extended coordinates.
    ///
    /// `Arc`-backed ([`HyperCoordPairFn`]) so a derived solution — notably the
    /// tangent-projected solution built under active inequality constraints —
    /// can clone the same callback through to `ValueGradientHessian` assembly.
    pub ext_coord_pair_fn: Option<HyperCoordPairFn>,

    /// Callback for ρ × ext cross pairs:
    /// (rho_index, ext_index) → Result<HyperCoordPair, String>.
    pub rho_ext_pair_fn: Option<HyperCoordPairFn>,

    /// M_i\[u\] = D_β B_i\[u\] callback for extended coordinates.
    /// Arguments: (ext_index, direction) → correction matrix.
    ///
    /// `Arc`-backed ([`SharedFixedDriftDerivFn`]) so the tangent-projected
    /// solution can clone it through — the drift `M` is a p-space matrix the
    /// wrapper projects via `ZᵀMZ` in `trace_logdet_*`.
    pub fixed_drift_deriv: Option<SharedFixedDriftDerivFn>,

    /// Direction-contracted second-order ψ hook (#740). The outer Hessian applies
    /// it once per ψ axis, which answers a column of ψψ pairs in one family row
    /// pass, in place of `ext_coord_pair_fn`'s pass per pair. See
    /// [`ContractedPsiSecondOrderFn`].
    pub contracted_psi_second_order: Option<ContractedPsiSecondOrderFn>,

    /// Optional inner KKT residual `r = ∇_β L_pen(β̂)` at the converged β̂,
    /// already projected onto the free subspace (see [`ProjectedKktResidual`]
    /// for the invariant and why the type wraps this). `Some` activates the
    /// implicit-function-theorem corrections in `reml_laml_evaluate` (cost
    /// gets `−½ rᵀ H⁻¹ r`, ρ-gradient and ρρ Hessian get the matching first
    /// and second derivatives of that same scalar correction). `None` keeps
    /// the envelope-only behaviour for callers that genuinely guarantee
    /// exact KKT.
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
    /// The operator the IFT mode response `v_k = ∂β̂/∂θ_k` must be solved
    /// against: [`Self::mode_response_op`] when a lane installed a distinct one,
    /// otherwise [`Self::hessian_op`]. Every mode-response site reads this
    /// rather than `hessian_op` directly, so the two can never disagree about
    /// which system `β̂(θ)` is differentiated through.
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
            deriv_provider: Box::new(GaussianDerivatives),
            firth: None,
            hessian_logdet_correction: 0.0,
            penalty_subspace_trace: None,
            free_curvature: None,
            rho_curvature_scale: 1.0,
            rho_prior: gam_problem::RhoPrior::Flat,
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
