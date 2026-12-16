//! The `CustomFamily` trait itself plus the evaluation result structs it returns
//! (`FamilyEvaluation`, joint-gradient/batched-term carriers) and the eval-scope /
//! outer-eval-context enums that parameterize trait calls.

use crate::families::custom_family::joint_newton_defaults::{
    exact_newton_joint_hessian_directional_derivative_from_blocks,
    exact_newton_joint_hessian_directional_derivative_from_working_sets,
    exact_newton_joint_hessian_from_exact_blocks, exact_newton_joint_hessian_from_working_sets,
    exact_newton_joint_hessiansecond_directional_derivative_from_blocks,
    joint_hessian_has_cross_block_coupling,
};
use crate::families::custom_family::options::{
    BlockwiseFitOptions, OuterDerivativePolicy, assert_block_index_matches_spec,
    assert_block_local_beta_direction, assert_block_local_eta_direction,
    assert_blockstates_are_a_point, assert_hyper_layout_matches_specs, assert_psi_index_in_layout,
    assert_rho_matches_specs, assert_states_match_specs, assert_valid_blockspecs,
    assert_valid_options, validate_hessian_workspace_ready,
};
use crate::families::custom_family::psi_design::{
    CustomFamilyHyperLayout, ExactNewtonJointHessianWorkspace,
};
use gam_linalg::matrix::DesignMatrix;
use gam_problem::{
    BlockGeometryDirectionalDerivative, BlockWorkingSet, DriftDerivResult,
    ExactNewtonJointPsiSecondOrderTerms, ExactNewtonJointPsiTerms, ExactNewtonJointPsiWorkspace,
    ExactNewtonOuterObjective, ExactOuterDerivativeOrder, ParameterBlockSpec, ParameterBlockState,
    PseudoLogdetMode,
};
// The coordinate declaration `block_coefficient_coordinate` returns, re-exported
// beside the constraint types it is derived from (#2748).
pub use gam_problem::CoefficientCoordinate;
use ndarray::{Array1, Array2};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// `sym(Uᵀ A U)` for an information derivative `A` and a Jeffreys drift basis `U`:
/// the congruence every drift contraction reads. Both triangles are replaced by
/// their arithmetic mean, so the result is exactly symmetric.
pub fn jeffreys_symmetric_basis_contraction(
    matrix: ndarray::ArrayView2<'_, f64>,
    basis: ndarray::ArrayView2<'_, f64>,
) -> Array2<f64> {
    let mut reduced = basis.t().dot(&matrix.dot(&basis));
    let (rows, columns) = reduced.dim();
    let values = reduced
        .as_slice_mut()
        .expect("owned dense congruence product is contiguous");
    for row in 0..rows {
        for column in (row + 1)..columns {
            let upper = row * columns + column;
            let lower = column * columns + row;
            let average = 0.5 * (values[upper] + values[lower]);
            values[upper] = average;
            values[lower] = average;
        }
    }
    reduced
}

/// Coefficient-axis information derivatives `{A_a}` rotated into a Jeffreys drift
/// basis `U` (`p × r`): row `a` is `vec(sym(Uᵀ A_a U))` in row-major order.
pub fn jeffreys_rotated_axis_rows(
    axes: &[Array2<f64>],
    basis: ndarray::ArrayView2<'_, f64>,
) -> Result<Array2<f64>, String> {
    let (p, r) = basis.dim();
    if axes.len() != p || axes.iter().any(|axis| axis.dim() != (p, p)) {
        return Err(
            "Jeffreys drift rotation requires one full information derivative per coefficient axis"
                .into(),
        );
    }
    let mut rows = Array2::zeros((p, r * r));
    for (a, matrix) in axes.iter().enumerate() {
        let rotated = jeffreys_symmetric_basis_contraction(matrix.view(), basis);
        for i in 0..r {
            for j in 0..r {
                rows[[a, i * r + j]] = rotated[[i, j]];
            }
        }
    }
    Ok(rows)
}

/// Family evaluation over all parameter blocks.
#[derive(Clone, Debug)]
pub struct FamilyEvaluation {
    /// Sum of the family log likelihood over all observations.
    pub log_likelihood: f64,
    /// IRLS working response and weight information, one entry per block.
    pub blockworking_sets: Vec<BlockWorkingSet>,
}

/// Exact log likelihood and coefficient gradient returned by a joint workspace.
pub struct ExactNewtonJointGradientEvaluation {
    /// Sum of the family log likelihood over all observations.
    pub log_likelihood: f64,
    /// Gradient in flattened coefficient-block order.
    pub gradient: Array1<f64>,
}

/// The absolute row summands behind a workspace's joint gradient (#2976), in flattened
/// coefficient-block order. The type is the roundoff owner's, so a gradient assembled
/// outside a custom family carries the same record (#2822).
pub use gam_linalg::roundoff::GradientAccumulation;

/// Batched per-θ_j contributions to the analytic outer gradient.
///
/// Used by [`CustomFamily::batched_outer_gradient_terms`] to amortize the
/// joint-Hessian factorization across all K hyperparameters: instead of
/// computing each `tr(H⁻¹ · Ḣ_j)` independently (K independent solves), the
/// family factors `H` once, computes per-row leverages `L_i = Z_i H⁻¹ Z_iᵀ`,
/// and accumulates all K traces in a single streaming pass.
///
/// All three vectors have length equal to the total number of outer
/// hyperparameters (K = `rho.len() + hyper_layout.len()`), in the
/// same coordinate order as the unified evaluator's gradient: ρ-coords first,
/// ψ-coords appended.
///
/// # Assembly formula
///
/// The caller assembles the outer gradient as
///
/// ```text
///   grad[j] = objective_theta[j]
///           + 0.5 * trace_h_inv_hdot[j]
///           - 0.5 * trace_s_pinv_sdot[j]
/// ```
///
/// matching the three-term convention in `outer_gradient_entry` (penalty +
/// trace − det).
pub struct BatchedOuterHessianTerms {
    /// Exact profiled outer Hessian over θ = (ρ, ψ), assembled or exposed in
    /// operator form by the family in one amortized evaluation.
    pub outer_hessian: gam_problem::HessianValue,
}

/// Batched contributions used to assemble the profiled REML/LAML gradient.
///
/// Each vector uses the unified outer-coordinate order (smoothing coordinates
/// followed by family hyperparameters) and must therefore have the same length.
pub struct BatchedOuterGradientTerms {
    /// Explicit ∂J/∂θ_j contributions evaluated at the converged β̂ holding
    /// β fixed (i.e. the part that does NOT flow through H or S):
    ///
    /// * For ρ-coords: `½ β̂ᵀ A_k β̂` (penalty quadratic).
    /// * For ψ-coords: `V_i^explicit + g_i^explicit · β̂` style contributions.
    pub objective_theta: Array1<f64>,
    /// `tr(H⁻¹ · ∂H/∂θ_j)` for each j, with H = -∇²log L + S the full
    /// penalized Hessian at the mode.
    pub trace_h_inv_hdot: Array1<f64>,
    /// `tr(S⁺ · ∂S/∂θ_j)` for each j (penalty pseudo-logdet first derivative).
    pub trace_s_pinv_sdot: Array1<f64>,
}

/// Scale-aware exact joint curvature payload for the outer REML evaluator.
/// The neutral definition lives in `gam-problem`; re-exported here so the
/// `custom_family::ExactNewtonOuterCurvature` path keeps resolving without a
/// duplicate definition.
pub use gam_problem::ExactNewtonOuterCurvature;
pub use gam_problem::{ConstraintSet, KhatriRaoConeConstraints, PlacedConstraintBlock};

/// Shared lifecycle for an unbiased sampled outer-derivative pilot.
///
/// Large marginal-slope objectives may use a deterministic
/// Horvitz--Thompson row sample while the outer iterate is moving rapidly, but
/// a fit may only be certified after optimizing the exact full-data measure.
/// The family owns the evaluation counter; the generic outer runner owns the
/// stage transition.  Keeping that transition explicit prevents a solver that
/// converges before the nominal pilot budget from attempting to certify the
/// sampled objective as though it were the exact REML/LAML criterion (#979).
#[derive(Clone, Debug)]
pub struct OuterDerivativePilotSchedule {
    phase_counter: Arc<AtomicUsize>,
    sampled_phase_budget: usize,
}

impl OuterDerivativePilotSchedule {
    /// Create a pilot/exact-phase schedule around a shared evaluation counter.
    ///
    /// `sampled_phase_budget` is the largest counter value belonging to the
    /// sampled phase. The constructor is infallible; callers must share this
    /// same counter with the family evaluation that increments it.
    pub fn new(phase_counter: Arc<AtomicUsize>, sampled_phase_budget: usize) -> Self {
        Self {
            phase_counter,
            sampled_phase_budget,
        }
    }

    /// Enter the exact full-data phase iff at least one sampled derivative
    /// evaluation actually ran and the family has not already transitioned.
    ///
    /// A compare/exchange loop makes the stage boundary single-shot even if a
    /// future evaluator invokes the hook concurrently.  A zero counter is left
    /// untouched: it means the problem was too small to install a sample (or a
    /// caller supplied its own explicit measure), so no second optimization is
    /// needed.
    pub fn enter_exact_phase(&self) -> bool {
        let mut observed = self.phase_counter.load(Ordering::SeqCst);
        // `0..=budget` records how many sampled derivative points have run.
        // `budget + 1` is the unambiguous exact-phase sentinel. In particular,
        // `observed == budget` still means the solver may have stopped exactly
        // after its last sampled point, before any full-data evaluation.
        let exact_phase_sentinel = self.sampled_phase_budget.saturating_add(1);
        loop {
            if observed == 0 || observed >= exact_phase_sentinel {
                return false;
            }
            match self.phase_counter.compare_exchange(
                observed,
                exact_phase_sentinel,
                Ordering::SeqCst,
                Ordering::SeqCst,
            ) {
                Ok(_) => return true,
                Err(current) => observed = current,
            }
        }
    }
}

/// A one-pass contraction of a family's all-axes second information derivative against the
/// Jeffreys drift base's ambient kernels, without forming any `p × p` axis matrix. A family
/// exposes it through [`CustomFamily::jeffreys_axis_contractions`].
pub trait JeffreysAxisContractions {
    /// `consume(index, contractions)` receives `contractions[[a, b]] = ⟨H²[δ_index, e_a], K_b⟩`
    /// for every direction `δ_index`, with the symmetric kernels `K_b` returned by `kernels`,
    /// which only a pass that runs calls. The Jeffreys drift closes from these `p × p`
    /// contractions exactly as it does from the rotated axis rows.
    fn second_directional_axis_contractions_each(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        directions: &[Array1<f64>],
        kernels: &dyn Fn() -> Vec<Array2<f64>>,
        consume: &mut dyn FnMut(usize, Array2<f64>) -> Result<(), String>,
    ) -> Result<(), String>;
}

/// A family's first information derivative along every coefficient axis, formed directly in a
/// Jeffreys basis without any `p × p` axis matrix. A family exposes it through
/// [`CustomFamily::jeffreys_rotated_first_derivative`].
pub trait JeffreysRotatedFirstDerivative {
    /// Row `a` is `vec(sym(Uᵀ Hdot[e_a] U))` in row-major order for the Jeffreys basis `U`
    /// (`p × r`), with `Hdot[e_a]` the derivative
    /// [`CustomFamily::joint_jeffreys_information_directional_derivative_with_specs`] along axis
    /// `e_a`. The Jeffreys term, its gate and floor motion, and its drift base read the axes
    /// only in this form (#1082).
    fn first_directional_rotated_all_axes(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        basis: ndarray::ArrayView2<'_, f64>,
    ) -> Result<Array2<f64>, String>;
}

/// A family's answer to a request for the hyperparameter motion of its Jeffreys information
/// (gam#2922).
#[derive(Clone, Debug)]
pub enum JeffreysInformationMotion<T> {
    /// The motion the family supplies.
    Published(T),
    /// The family supplies no such motion.
    Unpublished {
        /// The axis the family declines and the cause.
        reason: String,
    },
}

impl<T> JeffreysInformationMotion<T> {
    /// The published motion, or the family's reason it supplies none.
    pub fn published(self) -> Result<T, String> {
        match self {
            Self::Published(motion) => Ok(motion),
            Self::Unpublished { reason } => Err(reason),
        }
    }
}

/// A family's third β-directional Jeffreys information derivative, the fifth likelihood
/// derivative. An armed Jeffreys objective's exact outer Hessian consumes it twice: in the ρ-ρ
/// mode-response completion and in the mixed `D²H_Φ` drift. A family exposes it through
/// [`CustomFamily::jeffreys_third_information_derivative`].
pub trait JeffreysThirdInformationDerivative {
    /// `{D³H[u, v, e_a]}`: two fixed directions and every coefficient axis as the third. `None`
    /// declares that the exact derivative is unavailable at this point.
    fn third_directional_all_axes(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        d_beta_u_flat: &Array1<f64>,
        d_beta_v_flat: &Array1<f64>,
    ) -> Result<Option<Vec<Array2<f64>>>, String>;

    /// [`Self::third_directional_all_axes`] in a Jeffreys drift basis `U` (`p × r`): row `a` is
    /// `vec(sym(Uᵀ D³H[u, v, e_a] U))`, the only form the outer-Hessian drift reads (#1082). The
    /// default rotates the `p` dense axis derivatives with [`jeffreys_rotated_axis_rows`]. A
    /// family whose information is a per-row kernel contracted with design rows can form the rows
    /// without the `p × p` axis matrices and overrides this.
    fn third_directional_rotated_all_axes(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        d_beta_u_flat: &Array1<f64>,
        d_beta_v_flat: &Array1<f64>,
        basis: ndarray::ArrayView2<'_, f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        match self.third_directional_all_axes(block_states, specs, d_beta_u_flat, d_beta_v_flat)? {
            Some(axes) => jeffreys_rotated_axis_rows(&axes, basis).map(Some),
            None => Ok(None),
        }
    }
}

/// The β-derivatives of a family's contracted trace Hessian `⟨W, D²I_J[e_a, e_b]⟩`. A criterion
/// priced on the complete Jeffreys curvature (`H_Φ` plus its second-order completion) reads the
/// completion's first β-drift in its outer gradient and its second in its outer Hessian, and both
/// contract these derivatives (gam#2894). A family exposes them through
/// [`CustomFamily::jeffreys_completion_outer_derivatives`].
pub trait JeffreysCompletionOuterDerivatives {
    /// `⟨W, D³I_J[u, e_a, e_b]⟩` for every axis pair: the contracted trace Hessian of
    /// [`CustomFamily::joint_jeffreys_information_contracted_trace_hessian_with_specs`]
    /// differentiated along one coefficient direction. Linear in the symmetric weight `W`, which
    /// need not be PSD. `None` declares the exact contraction unavailable at this point.
    fn contracted_trace_hessian_directional(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        weight: &Array2<f64>,
        d_beta_u_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String>;

    /// `⟨W, D⁴I_J[u, w, e_a, e_b]⟩` for every axis pair: the contracted trace Hessian
    /// differentiated along two coefficient directions, which for an observed-information family
    /// reads the sixth likelihood derivative. `None` declares the exact contraction unavailable
    /// at this point.
    fn contracted_trace_hessian_second_directional(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        weight: &Array2<f64>,
        d_beta_u_flat: &Array1<f64>,
        d_beta_w_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String>;
}

/// A family's contracted trace Hessian
/// ([`CustomFamily::joint_jeffreys_information_contracted_trace_hessian_with_specs`]) prepared at
/// ONE coefficient snapshot, so a batch of trace weights taken at that snapshot shares whatever
/// the contraction builds out of `β` alone (gam#2979).
///
/// `⟨W, D²I_J[e_a, e_b]⟩` is linear in `W`, and for a row-kernel family the per-row derivative
/// tensor it contracts is a function of the coefficient snapshot alone: the weight is contracted
/// against that tensor after it is built. A criterion priced on the complete Jeffreys curvature
/// asks for the contraction once per outer coordinate in its gradient and once per coordinate
/// PAIR in its Hessian, every one of them at the same `β` (gam#2894), and the per-weight entry
/// point rebuilds the tensor for each.
///
/// A handle OWNS the snapshot it was prepared at, so it cannot answer for a `β` it was not built
/// at. That is the difference between this and a memo: a memo is only as good as its key, and
/// gam#2515 records what a fingerprint over an allocation is worth as an identity. Here the
/// caller cannot even express the question that would return the wrong derivative.
///
/// [`Self::contract`] returns exactly what the per-weight entry point returns for the same weight
/// at the same snapshot, `None` included.
pub trait ContractedTraceHessianAtSnapshot: Send + Sync {
    /// `∇²_β tr(W · I_J(β))` at the prepared snapshot, for a symmetric weight `W` that need not
    /// be PSD. `None` declares the contraction unavailable there, exactly as the per-weight entry
    /// point does.
    fn contract(&self, weight: &Array2<f64>) -> Result<Option<Array2<f64>>, String>;
}

/// A family whose outer searches run as independent members of a parallel
/// multistart (gnomon#2359): each seed searches on its own member, and the
/// multistart starts a search only once the memory governor has granted its
/// predicted working set (SPEC 10).
pub trait IndependentOuterSearch<F> {
    /// One outer search's predicted working set on `specs`, derived from what it
    /// allocates, with its caches at the size they take when the search runs
    /// alone on `serial_available_bytes`.
    fn outer_search_working_set_bytes(
        &self,
        specs: &[ParameterBlockSpec],
        serial_available_bytes: u64,
    ) -> u64;

    /// A member for one search: its per-fit state fresh, as a newly built family
    /// has it, and its memory choices read from `lane`.
    fn outer_search_member(&self, lane: Arc<gam_runtime::resource::SearchLaneBudget>) -> F;

    /// The starts searched beside the fit's own derived start, each a common
    /// log-smoothing level `ℓ` for every coordinate (`+∞` names the upper face of
    /// the search box). The runner projects each into the search box and drops
    /// duplicates. Empty means the family's surface has no second certified basin
    /// on record, and the fit runs one search.
    fn additional_outer_start_levels(&self) -> Vec<f64>;
}


/// Why a converged coefficient mode is refused as a mode of its trial point's
/// posterior ([`CustomFamily::coefficient_mode_refusal`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CoefficientModeRefusal {
    /// The objective falls below the mode along a boundary the coefficient
    /// space approaches without reaching, so the posterior's infimum is not a
    /// mode and these data do not identify the fitted point at this trial
    /// point (gam#3003).
    NotIdentified {
        /// The family's certificate, rendered for the error message.
        reason: String,
    },
}

/// User-defined family contract for multi-block generalized models.
pub trait CustomFamily {
    /// Optional sampled-derivative pilot owned by this family.
    ///
    /// Returning a schedule opts the family into the generic two-stage outer
    /// solve: a cheap unbiased pilot followed unconditionally by an exact
    /// full-data polish whenever the pilot actually installed a sample.
    fn outer_derivative_pilot_schedule(&self) -> Option<OuterDerivativePilotSchedule> {
        None
    }

    /// Family-owned fingerprint for persistent coefficient warm-starts.
    ///
    /// The generic block specs contain design matrices, offsets, penalties,
    /// and dimensions, but they deliberately do not know the family response
    /// vector or likelihood-side data stored on `Self`. Reusing β across
    /// different responses is mathematically unsafe, so persistent block-level
    /// warm-starts are honoured only for families that provide a fingerprint of
    /// the data that defines their likelihood. Returning `None` (the default)
    /// means the family cannot key a record: a fit given a configured
    /// `BlockwiseFitOptions::persistent_warm_start_store` then REFUSES it with
    /// `CustomFamilyError::UnsupportedConfiguration` naming the family
    /// (gam#3002), never a silent cold fit. Outer ρ cache remains available
    /// independently through `BlockwiseFitOptions::cache_session`.
    fn persistent_warm_start_fingerprint(
        &self,
        specs: &[ParameterBlockSpec],
        options: &BlockwiseFitOptions,
    ) -> Option<String> {
        assert_valid_blockspecs(specs, "persistent warm-start fingerprint");
        assert_valid_options(options, "persistent warm-start fingerprint");
        None
    }

    /// Evaluate log-likelihood and per-block working quantities at current block predictors.
    fn evaluate(&self, block_states: &[ParameterBlockState]) -> Result<FamilyEvaluation, String>;

    /// Build family-owned current-state scalars for a post-fit
    /// identifiability audit.
    ///
    /// Dynamic Jacobian callbacks must not reconstruct cross-block primary
    /// geometry from one block's coefficient slice. A family that returns
    /// `Some` here supplies the exact per-row state shared by all callbacks;
    /// the fit engine then re-audits the converged raw-coordinate model with
    /// those scalars. Static families return `None` and skip that audit.
    fn current_identifiability_family_scalars(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<Option<Arc<dyn std::any::Any + Send + Sync>>, String> {
        assert_blockstates_are_a_point(block_states, "current identifiability family scalars");
        Ok(None)
    }

    /// Scale stored on the converged identifiability linearization state.
    /// Families returning dynamic scalars override this when their callbacks
    /// use a non-unit probit/frailty scale.
    fn identifiability_probit_frailty_scale(&self) -> f64 {
        1.0
    }

    /// Compute only the log-likelihood without building working sets.
    ///
    /// This is used in backtracking line searches where only the objective value
    /// is needed, avoiding the O(n × blocks) cost of assembling IRLS working
    /// weights and responses that will be immediately discarded.
    ///
    /// The default implementation falls back to `evaluate()` and discards the
    /// working sets.  Families with expensive working-set assembly should
    /// override this for a significant speedup.
    fn log_likelihood_only(&self, block_states: &[ParameterBlockState]) -> Result<f64, String> {
        self.evaluate(block_states).map(|e| e.log_likelihood)
    }

    /// The classical family deviance `D = 2·Σ wᵢ·d(yᵢ, μ̂ᵢ)` at these block
    /// predictors, in the UNSCALED convention every standard fit reports
    /// (#2126, #2131, #2786): no dispersion factor, no normalizing constants,
    /// so a location-scale fit and the identical standard fit publish the same
    /// number and every deviance-based comparison across that boundary is one
    /// functional.
    ///
    /// `Ok(None)` declares that this family has no classical deviance to
    /// report: a categorical response, whose saturated log-likelihood is zero
    /// (`D ≡ −2·log L`), or a likelihood with no finite saturated point (a
    /// continuous transformation law, a censored survival law). The result
    /// assembler then reports `−2·log_likelihood`, which the fit's
    /// `log_likelihood_normalization` names as the family's own convention.
    fn classical_deviance(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<Option<f64>, String> {
        assert_blockstates_are_a_point(block_states, "classical deviance");
        Ok(None)
    }

    /// Options-aware log-likelihood evaluation for line search.
    ///
    /// Default forwards to `log_likelihood_only` and ignores `_options`.
    /// Families that consult `options.outer_score_subsample` (or other
    /// per-call options that affect the LL value) must override this so the
    /// joint-Newton line search and the post-accept gradient reload agree
    /// on which row subset is being evaluated. Large-scale outer-only
    /// callers (including the joint-Newton line-search screening path) can
    /// override this to evaluate a deterministic paired Horvitz-Thompson
    /// estimate without constructing a full exact-Newton workspace.
    fn log_likelihood_only_with_options(
        &self,
        block_states: &[ParameterBlockState],
        options: &BlockwiseFitOptions,
    ) -> Result<f64, String> {
        assert_valid_options(options, "log_likelihood_only_with_options");
        self.log_likelihood_only(block_states)
    }

    /// Selects the outer objective semantics for exact-Newton families.
    ///
    /// `RidgedQuadraticReml` is the explicit ridged surrogate REML surface:
    ///
    ///   -loglik + penalty + 0.5 (log|H| - log|S|_+)
    ///
    /// The determinant terms in this mode are evaluated on the penalized
    /// curvature `H + S(λ)`; solver damping never enters them.
    ///
    /// `StrictPseudoLaplace` is the exact-mode pseudo-Laplace surface used by the
    /// Charbonnier spatial family:
    ///
    ///   -loglik + penalty + 0.5 log|H|
    ///
    /// The latter deliberately omits the quadratic-only `-0.5 log|S|_+`
    /// normalization term because there is no tractable exact analogue for the
    /// nonquadratic prior without introducing the intractable prior normalizer.
    fn exact_newton_outerobjective(&self) -> ExactNewtonOuterObjective {
        ExactNewtonOuterObjective::RidgedQuadraticReml
    }

    /// Whether the joint likelihood Hessian H_L depends on β.
    ///
    /// When `true`, the unified evaluator includes M_j\[u\] = D_β B_j\[u\]
    /// moving-design drift correction for ψ coordinates and marks
    /// `HyperCoord::b_depends_on_beta = true`.
    ///
    /// Default: `true` for StrictPseudoLaplace, `false` for RidgedQuadraticReml.
    /// Gaussian location-scale must override to `true` because their
    /// joint Hessian depends on β even though outer objective is RidgedQuadraticReml.
    fn exact_newton_joint_hessian_beta_dependent(&self) -> bool {
        self.exact_newton_outerobjective() != ExactNewtonOuterObjective::RidgedQuadraticReml
    }

    /// Whether the complete inner coefficient objective is globally convex on
    /// its feasible set for every admissible smoothing parameter.
    ///
    /// This capability is deliberately independent of
    /// [`Self::exact_newton_joint_hessian_beta_dependent`]. A Hessian may vary
    /// with β while remaining positive semidefinite everywhere: canonical
    /// multinomial logit is the load-bearing example,
    /// `H(β) = Xᵀ(diag(p(β)) - p(β)p(β)ᵀ)X ≽ 0`. β-dependence controls
    /// derivative drift terms; convexity controls whether a profiled mode needs
    /// a branch-selection continuation. Conflating them forces an exponentially
    /// refined basin-tracking homotopy on an objective that has no competing
    /// basins.
    ///
    /// Returning `true` certifies only convexity, not existence of a finite
    /// minimizer. Separation and other failures to attain a mode remain typed
    /// solver outcomes. The conservative default is `false`; a family must
    /// prove the property for its complete objective, including any enabled
    /// likelihood corrections.
    fn inner_coefficient_objective_is_globally_convex(&self) -> bool {
        false
    }

    /// Why a converged coefficient mode is not a mode of its trial point's
    /// posterior, when the family can prove it is not (gam#3003), typed so a
    /// caller acting on the verdict reads it and not its text (gam#4577).
    ///
    /// Convergence certifies stationarity. It cannot see a boundary the
    /// coefficient space approaches without reaching, along which the objective
    /// `−ℓ + ½βᵀS_λβ` falls below the mode's value: the posterior's infimum then
    /// lies at infinity, and the mode's Laplace criterion describes nothing. A
    /// family that has derived such a limit in closed form states it here, and
    /// the joint criterion refuses the trial point exactly as it refuses an
    /// unconverged one.
    ///
    /// `states` are the mode's coefficient states, `log_likelihood` and
    /// `penalty_value` the two terms of the objective it minimised, and
    /// `s_lambdas` each block's `S_λ` at the trial point. The default refuses
    /// nothing.
    fn coefficient_mode_refusal(
        &self,
        specs: &[ParameterBlockSpec],
        states: &[ParameterBlockState],
        log_likelihood: f64,
        penalty_value: f64,
        s_lambdas: &[Array2<f64>],
    ) -> Result<Option<CoefficientModeRefusal>, String> {
        // "Nothing refutes this mode" is a statement about one coefficient point
        // of one objective, so its parts must describe the same blocks.
        assert_states_match_specs(states, specs, "coefficient mode refusal");
        assert_eq!(
            s_lambdas.len(),
            specs.len(),
            "coefficient mode refusal: one S_λ per block"
        );
        assert!(
            log_likelihood.is_finite() && penalty_value.is_finite(),
            "coefficient mode refusal: a converged mode has a finite objective"
        );
        Ok(None)
    }

    /// Whether the outer REML/LAML logdet term `½ log|H + Sλ|` and its analytic
    /// trace gradient `½ tr((H+Sλ)⁺ ∂Sλ)` are evaluated over the FULL
    /// identifiable subspace `range(H + Sλ)` (mgcv's generalized determinant,
    /// gam#752) rather than the penalty-range subspace `range(Sλ)`.
    ///
    /// This is a value/gradient SUBSPACE-CONSISTENCY concern, orthogonal to
    /// whether the Hessian depends on β (`exact_newton_joint_hessian_beta_dependent`,
    /// which gates the *drift* corrections). The previous code conflated the two
    /// by gating the projected logdet on β-dependence, so `RidgedQuadraticReml`
    /// families (survival/bernoulli marginal-slope) silently used the
    /// `range(Sλ)`-only determinant: on a near-collinear penalty-null trend (the
    /// clustered-PC matern marginal-slope geometry) that DROPS the penalty-null
    /// likelihood determinant `log|U_kᵀ H U_k|` from the value while
    /// `½ log|Sλ|₊` is correctly over `range(Sλ)`, making the ρ-derivative of the
    /// REML criterion inconsistent. The outer optimizer then drives that block's
    /// λ → ∞ and the envelope gradient (valid only at a stationary β̂) freezes —
    /// the constant-‖g‖ outer stall in gam#808/#787.
    ///
    /// The generalized determinant is the correct objective in ALL cases: when
    /// `H + Sλ` is full rank it equals the ordinary logdet (the projection is a
    /// no-op, so the correction is ≈0), and when it is rank-deficient it drops
    /// only the truly unidentified `ker(H) ∩ ker(Sλ)` directions — exactly the
    /// directions `½ log|Sλ|₊` also omits, keeping value and gradient over one
    /// subspace. Always enabled by default.
    fn use_projected_penalty_logdet(&self) -> bool {
        true
    }

    /// Declares how much exact outer calculus this family wants to expose for
    /// the current realized problem size.
    ///
    /// The default exposes exact second-order calculus whenever the family
    /// advertises either dense outer Hessian blocks or profiled outer-Hessian
    /// HVPs. Large problems must stay exact and select an operator
    /// representation; they are not demoted to first-order optimizers.
    ///
    /// **Capability vs representation.** This method reports the highest
    /// analytic order this family implements. Dense versus operator
    /// representation is chosen below this declaration and never downgrades a
    /// second-order family to a first-order optimizer.
    fn exact_outer_derivative_order(
        &self,
        specs: &[ParameterBlockSpec],
        options: &BlockwiseFitOptions,
    ) -> ExactOuterDerivativeOrder {
        assert_valid_options(options, "exact outer derivative order");
        if !self.outer_hyper_hessian_dense_available(specs)
            && !self.outer_hyper_hessian_hvp_available(specs)
        {
            return ExactOuterDerivativeOrder::First;
        }
        assert_valid_blockspecs(specs, "exact outer derivative order");
        ExactOuterDerivativeOrder::Second
    }

    /// Realized outer-derivative policy: the capability query
    /// [`Self::exact_outer_derivative_order`], wrapped for the outer planner.
    fn outer_derivative_policy(
        &self,
        specs: &[ParameterBlockSpec],
        options: &BlockwiseFitOptions,
    ) -> OuterDerivativePolicy {
        OuterDerivativePolicy {
            capability: self.exact_outer_derivative_order(specs, options),
        }
    }

    /// The family's members for a parallel multistart, when it has them
    /// ([`IndependentOuterSearch`]). Without them every seed would share this
    /// family's per-fit state, so a multistart runs only for a family that has.
    fn independent_outer_search(&self) -> Option<&(dyn IndependentOuterSearch<Self> + Sync)>
    where
        Self: Sized,
    {
        None
    }

    /// Whether outer hyper-derivative evaluation must use a joint exact path.
    ///
    /// Default `false` allows the generic blockwise diagonal fallback when a
    /// family does not provide joint exact curvature.
    ///
    /// Families with coupled multi-block likelihoods can override this to
    /// prevent the outer code from silently evaluating a mathematically
    /// invalid block-local surrogate. The failure mode is:
    ///
    /// 1. the outer derivative still has block-local forcing
    ///      g_k = A_k beta
    ///    because `rho_k` enters only through the penalty;
    /// 2. but the fitted mode response is not block-local,
    ///      H u_k = -g_k,
    ///    because the likelihood Hessian has off-diagonal block coupling;
    /// 3. therefore a blockwise solve
    ///      H_b u_{k,b} = -(A_k beta)_b
    ///    is not the derivative of the profiled objective the code claims to
    ///    be optimizing.
    ///
    /// When this flag is `true`, the family is asserting that any outer
    /// hyper-derivative path must first obtain the full joint exact curvature
    /// before it can return a mathematically valid result.
    fn requires_joint_outer_hyper_path(&self) -> bool {
        false
    }

    /// Per-block output-channel assignment for the identifiability audit.
    ///
    /// Multi-parameter families (Dirichlet, beta, Gaussian/binomial
    /// location-scale, multinomial, …) drive several *independent* linear
    /// predictors `η_r = X_r β_r`, one per distributional parameter / class.
    /// Each [`ParameterBlockSpec`] feeds exactly one of those output channels.
    /// When two blocks share the same covariate basis (e.g. every Dirichlet
    /// component uses the same `[1 | B]`), their columns are *not* gauge
    /// aliases — they are block-diagonal entries of the true joint Jacobian
    /// `blkdiag(X_0, …, X_{m-1})`, full rank `Σ p_b`.
    ///
    /// The pre-fit identifiability audit can only see this block-diagonal
    /// structure through the **channel-aware** route, which requires each
    /// block to carry a multi-output `jacobian_callback` (n_outputs > 1).
    /// Families built via the canonical helpers (`build_location_scale_block`,
    /// `MultinomialFamily::build_block_specs`) wire that callback themselves;
    /// families fit through the low-level `fit_custom_family` API with
    /// hand-built specs do not, and the flat audit then mistakes the repeated
    /// shared basis for cross-block aliases and refuses a well-posed fit
    /// (issues #319 / #363 / #558).
    ///
    /// Returning `Some(channels)` — a vector of length `specs.len()` giving the
    /// zero-based output channel each block drives — lets `fit_custom_family`
    /// install the appropriate `AdditiveBlockJacobian` on any block that
    /// lacks an explicit callback, so the audit routes channel-aware
    /// automatically. The total channel count is `channels.iter().max() + 1`.
    ///
    /// Default: every block drives output channel 0. `wire_output_channels`
    /// recognizes this as the single-output flat route and leaves specs unchanged.
    ///
    /// When `Some`, the returned vector MUST have length equal to the number
    /// of blocks; `fit_custom_family` surfaces a structured error otherwise.
    fn output_channel_assignment(&self, specs: &[ParameterBlockSpec]) -> Option<Vec<usize>> {
        Some(vec![0; specs.len()])
    }

    /// Optional dynamic geometry hook for blocks whose design/offset depend on
    /// current values of other blocks.
    fn block_geometry(
        &self,
        block_states: &[ParameterBlockState],
        spec: &ParameterBlockSpec,
    ) -> Result<(DesignMatrix, Array1<f64>), String> {
        // The default geometry is static, but returning `spec`'s own design is
        // only an answer about *these* states if the spec is one of the blocks
        // they describe - a spec borrowed from another model would otherwise be
        // echoed back as this fit's geometry.
        assert!(
            block_states
                .iter()
                .any(|state| state.beta.len() == spec.design.ncols()),
            "block geometry: spec '{}' describes no block of the {} supplied states",
            spec.name,
            block_states.len()
        );
        Ok((spec.design.clone(), spec.offset.clone()))
    }

    /// Whether `block_geometry(...)` can change with the current block state.
    ///
    /// The default implementation is static: the effective geometry is just the
    /// stored `spec.design/spec.offset`, so the fit engine can use those
    /// references directly without repeatedly cloning dense matrices.
    ///
    /// Families that override `block_geometry(...)` with state-dependent
    /// behavior must override this to return `true`.
    fn block_geometry_is_dynamic(&self) -> bool {
        false
    }

    /// Optional directional derivative of the effective block geometry wrt the
    /// current block coefficients.
    ///
    /// For a block with effective predictor
    ///
    ///   eta(beta) = X(beta) beta + o(beta),
    ///
    /// the directional derivative along `d_beta` is
    ///
    ///   D eta\[d_beta\] = X d_beta + (D X\[d_beta\]) beta + D o\[d_beta\].
    ///
    /// For diagonal working-set REML derivatives this contributes to both:
    ///
    ///   D H\[d_beta\]
    ///   = (D X\[d_beta\])^T W X
    ///   + X^T W (D X\[d_beta\])
    ///   + X^T diag(D w[D eta\[d_beta\]]) X,
    ///
    /// and to the predictor drift fed into the weight directional derivative.
    ///
    /// Default `None` means the family is declaring that the current block's
    /// geometry has no coefficient-dependent drift beyond the base `X d_beta`
    /// term. Families with dynamic `block_geometry` must implement this hook
    /// when that declaration is false.
    fn block_geometry_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        block_index: usize,
        block_spec: &ParameterBlockSpec,
        d_beta: &Array1<f64>,
    ) -> Result<Option<BlockGeometryDirectionalDerivative>, String> {
        // The default declares "no drift", which is only a truthful answer for
        // a well-formed query: the index, the spec and the direction must all
        // name the same block.
        assert!(!block_spec.name.is_empty());
        assert_block_index_matches_spec(
            block_states,
            block_index,
            block_spec,
            "block geometry directional derivative",
        );
        assert_block_local_beta_direction(
            block_states,
            block_index,
            d_beta,
            "block geometry directional derivative",
        );
        Ok(None)
    }

    /// Optional per-block coefficient projection applied after each block update.
    fn post_update_block_beta(
        &self,
        block_states: &[ParameterBlockState],
        block_index: usize,
        block_spec: &ParameterBlockSpec,
        beta: Array1<f64>,
    ) -> Result<Array1<f64>, String> {
        // The identity projection is only correct if the coefficients handed in
        // really are block `block_index`'s, under that block's own spec.
        assert!(!block_spec.name.is_empty());
        assert_block_index_matches_spec(
            block_states,
            block_index,
            block_spec,
            "post-update block beta",
        );
        assert_eq!(
            beta.len(),
            block_spec.design.ncols(),
            "post-update block beta: proposed beta does not match block {block_index}"
        );
        Ok(beta)
    }

    /// Optional barrier-aware maximum feasible step size for a block update.
    ///
    /// Given the current block state and a proposed step direction `delta`,
    /// returns `Some(alpha_max)` where `alpha_max` is the largest step size
    /// in `(0, 1]` such that `beta + alpha_max * delta` remains strictly
    /// feasible with respect to any implicit barrier in the likelihood.
    ///
    /// Families whose log-likelihood contains natural log-barrier terms
    /// (e.g. `log(h')` in transformation-normal) should implement this to
    /// prevent the line search from evaluating the likelihood at infeasible
    /// points.  A fraction-to-boundary safety factor (e.g. 0.995) should be
    /// applied internally.
    ///
    /// Returns `None` if no barrier constraint applies (the default).
    fn max_feasible_step_size(
        &self,
        block_states: &[ParameterBlockState],
        block_index: usize,
        delta: &Array1<f64>,
    ) -> Result<Option<f64>, String> {
        // "No barrier applies" is a claim about `beta + alpha * delta`, so the
        // step has to be addable to that block's coefficients in the first place.
        assert_block_local_beta_direction(
            block_states,
            block_index,
            delta,
            "max feasible step size",
        );
        Ok(None)
    }

    /// Optional barrier-aware maximum feasible step size for the JOINT update.
    ///
    /// [`max_feasible_step_size`](Self::max_feasible_step_size) asks one block
    /// at a time, which can only express a barrier whose argument is a function
    /// of that block's coefficients alone. A family whose likelihood domain
    /// couples blocks has no way to state its constraint there: the per-block
    /// answers are each `None` — every block is individually free — while the
    /// joint step walks straight out of the domain.
    ///
    /// The survival marginal-slope family with a follow-up-varying slope is
    /// exactly that shape (gam#2765 / gam#2767). Its row log-density carries
    /// `log η′(t)`, and
    ///
    /// ```text
    ///     η′(t) = q′(t)·c(t) + q(t)·c′(t) + b′(t)ᵀz,   c = √(1 + bᵀΣb)
    /// ```
    ///
    /// reads the time block (`q′`, `q`), the marginal block (`q`) and the
    /// slope block (`b`, `b′`) at once. With a time-CONSTANT slope the last
    /// two terms vanish and `η′ = q′·c ≥ q′`, so the time block's own linear
    /// guard `q′ ≥ guard > 0` implies the domain — which is why a per-block
    /// hook sufficed until the slope was allowed to move.
    ///
    /// `delta` is the full joint step, laid out in the same flattened
    /// coefficient order as the block states. Return `Some(alpha_max)` with
    /// `alpha_max ∈ [0, 1]` the largest fraction for which `beta + alpha·delta`
    /// is strictly inside the domain (apply the fraction-to-boundary safety
    /// factor internally), or `None` when no joint barrier applies — the
    /// default, so every existing family is unchanged.
    fn max_feasible_joint_step_size(
        &self,
        block_states: &[ParameterBlockState],
        delta: &Array1<f64>,
    ) -> Result<Option<f64>, String> {
        let total: usize = block_states.iter().map(|state| state.beta.len()).sum();
        assert_eq!(
            delta.len(),
            total,
            "max feasible joint step size: direction is not in the joint coefficient space"
        );
        assert!(
            delta.iter().all(|v| !v.is_nan()),
            "max feasible joint step size: NaN entry in the joint coefficient direction"
        );
        Ok(None)
    }

    /// Optional inequality constraints for a block update: `A * beta_block
    /// >= b`, carried either as explicit rows or as a factored cone
    /// ([`ConstraintSet`]). Small blocks return
    /// `ConstraintSet::Dense(...)`; a Khatri-Rao tensor block returns the
    /// factored monotonicity cone so the row set never materializes.
    fn block_linear_constraints(
        &self,
        block_states: &[ParameterBlockState],
        block_index: usize,
        block_spec: &ParameterBlockSpec,
    ) -> Result<Option<ConstraintSet>, String> {
        // "Unconstrained" is a statement about one specific block; the index
        // and the spec must therefore agree on which block that is.
        assert!(!block_spec.name.is_empty());
        assert_block_index_matches_spec(
            block_states,
            block_index,
            block_spec,
            "block linear constraints",
        );
        Ok(None)
    }

    /// How [`Self::block_linear_constraints`]'s system moves along one design-ψ axis (gam#3171).
    ///
    /// A cone that is a statement about COEFFICIENTS alone — a monotone warp's `β_w ≥ 0` — does
    /// not move with any outer coordinate, and the default `Ok(None)` says exactly that. A cone
    /// built on a DESIGN does: the transformation-normal monotonicity rows are
    /// `α_k(x_i) = ψ_iᵀA[k,:] ≥ 0` over the covariate design rows, so they move with that design's
    /// length scale, and a criterion that holds them fixed reports a ψ-gradient short by
    /// `−γᵀṁ₀ − tr(ΓẆ)`.
    ///
    /// Return the rate IN THE SAME CARRIER the value hook returned, so the caller materializes
    /// the two the same way and a factored cone's rate stays factored: the rate of a Khatri-Rao
    /// cone is the same cone on the derivative factor `∂Ψ/∂ψ_e`, with the same coupled rows and
    /// the same `p_left`. `to_dense()` of the rate is then exactly `(Ȧ, ḃ)` at the value's own
    /// row scale, which is the scale the consumer asks for — `P(u ≥ 0)` is invariant to a
    /// positive rescaling of any row, so the term's internal unit-scaling contributes nothing.
    /// A carrier's row-norm bookkeeping is not a rate and is never read from one.
    ///
    /// `psi_index` is the layout's GLOBAL axis index, the same one
    /// [`Self::exact_newton_joint_psi_terms`] takes.
    fn block_linear_constraint_psi_derivative(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &CustomFamilyHyperLayout,
        block_index: usize,
        psi_index: usize,
    ) -> Result<Option<ConstraintSet>, String> {
        assert_valid_blockspecs(specs, "block linear constraint psi derivative");
        assert_states_match_specs(block_states, specs, "block linear constraint psi derivative");
        assert_hyper_layout_matches_specs(
            hyper_layout,
            specs,
            "block linear constraint psi derivative",
        );
        assert_psi_index_in_layout(
            hyper_layout,
            psi_index,
            "block linear constraint psi derivative",
        );
        assert!(block_index < specs.len());
        Ok(None)
    }

    /// The second derivative of the same system along a ψ PAIR (gam#3171), in the same carrier.
    ///
    /// The constrained Laplace term's outer HESSIAN contracts `Ä_ef` exactly as its gradient
    /// contracts `Ȧ_e`, so a family that publishes the first and not the second gets a Hessian
    /// that is wrong in a way a moving search does not announce. The default `Ok(None)` is
    /// correct for every family whose rows are affine in ψ as well as for one whose rows do not
    /// move at all; a family whose rows have curvature in ψ must say so here.
    fn block_linear_constraint_psi_second_derivative(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &CustomFamilyHyperLayout,
        block_index: usize,
        psi_index_i: usize,
        psi_index_j: usize,
    ) -> Result<Option<ConstraintSet>, String> {
        assert_valid_blockspecs(specs, "block linear constraint psi second derivative");
        assert_states_match_specs(
            block_states,
            specs,
            "block linear constraint psi second derivative",
        );
        assert_hyper_layout_matches_specs(
            hyper_layout,
            specs,
            "block linear constraint psi second derivative",
        );
        assert_psi_index_in_layout(
            hyper_layout,
            psi_index_i,
            "block linear constraint psi second derivative",
        );
        assert_psi_index_in_layout(
            hyper_layout,
            psi_index_j,
            "block linear constraint psi second derivative",
        );
        assert!(block_index < specs.len());
        Ok(None)
    }

    /// Is block `block_index`'s COEFFICIENT COORDINATE model content, or is only
    /// its column space? (#2748)
    ///
    /// The identifiability canonicaliser may reparameterise a block whose
    /// coordinate is [`CoefficientCoordinate::Spanning`] — `β ↦ Vᵀβ` with the
    /// penalties pulled back as `VᵀSV` — which is how it removes a cross-block
    /// structural confound exactly rather than ridging it away. It may NOT do
    /// that to a coordinate this family has attached meaning to. See
    /// [`CoefficientCoordinate`] for the full argument; the short form is that a
    /// monotone warp's `β_w ≥ 0` is a cone on THOSE coefficients, and the hook
    /// that produces it is a function of the block's width, so it cannot express
    /// the rotated cone `A V`.
    ///
    /// # The default DERIVES the answer rather than assuming it
    ///
    /// Any family that states a coordinate-local feasible set through
    /// [`Self::block_linear_constraints`] is answering this question already, so
    /// the default reads that answer instead of asking for it twice — a
    /// declaration that can drift from the constraint it is about is worse than
    /// no declaration. A family that cannot answer at the supplied state is
    /// treated as `Structural`, because declining a reparameterisation always
    /// preserves the model while performing one may not.
    ///
    /// # When to override
    ///
    /// Only for a coordinate whose structure this family imposes through some
    /// OTHER hook, which the derivation above cannot see:
    ///
    /// * [`Self::post_update_block_beta`] projecting or clamping coordinates
    ///   (the bounded-linear latent chart);
    /// * [`Self::block_geometry`] rebuilding this block's design at its raw
    ///   width, which a narrower spec desynchronises.
    ///
    /// Never override to widen the freedom: `Spanning` on a constrained
    /// coordinate is not a performance choice, it is a wrong model.
    fn block_coefficient_coordinate(
        &self,
        block_states: &[ParameterBlockState],
        block_index: usize,
        block_spec: &ParameterBlockSpec,
    ) -> CoefficientCoordinate {
        match self.block_linear_constraints(block_states, block_index, block_spec) {
            Ok(Some(_)) => CoefficientCoordinate::Structural,
            Ok(None) => CoefficientCoordinate::Spanning,
            Err(_) => CoefficientCoordinate::Structural,
        }
    }

    /// Optional exact directional derivative of a block's ExactNewton Hessian.
    ///
    /// Returns `Some(dH)` where:
    /// - `dH` is the directional derivative of the block Hessian with respect to
    ///   the provided coefficient-space direction `d_beta` at current state.
    /// - shape is `(p_block, p_block)`.
    ///
    /// Default `None` means no exact directional Hessian drift is available.
    /// Exact REML/LAML derivative paths that require this term should treat
    /// `None` as unavailable rather than silently substituting zero.
    fn exact_newton_hessian_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        block_index: usize,
        d_beta: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        assert_block_local_beta_direction(
            block_states,
            block_index,
            d_beta,
            "exact Newton Hessian directional derivative",
        );
        Ok(None)
    }

    /// Optional exact second directional derivative of a block's ExactNewton Hessian.
    ///
    /// Returns `Some(d2H)` where:
    /// - `d2H` is `D²_beta H_L[u, v]` for the provided block-local
    ///   coefficient-space directions.
    /// - shape is `(p_block, p_block)`.
    ///
    /// Generic single-block REML/LAML Hessian evaluation requires this term for
    /// `BlockWorkingSet::ExactNewton` blocks; `None` means the exact second
    /// Hessian drift is unavailable.
    fn exact_newton_hessian_second_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        block_index: usize,
        d_beta_u: &Array1<f64>,
        d_beta_v: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        assert_block_local_beta_direction(
            block_states,
            block_index,
            d_beta_u,
            "exact Newton Hessian second directional derivative (u)",
        );
        assert_block_local_beta_direction(
            block_states,
            block_index,
            d_beta_v,
            "exact Newton Hessian second directional derivative (v)",
        );
        Ok(None)
    }

    /// Optional exact joint coefficient-space Hessian across all blocks.
    ///
    /// Returns the unpenalized matrix `H_L = -nabla^2 log L` in the flattened block order.
    ///
    /// This is the **observed** (actual) Hessian of the log-likelihood at the mode,
    /// NOT the expected Fisher information. The outer REML/LAML evaluator requires
    /// the observed Hessian for the exact Laplace approximation (see response.md
    /// Section 3). Since this method returns the actual second derivative of log L,
    /// it is correct by construction.
    ///
    /// For families using `BlockWorkingSet::Diagonal` (IRLS-style updates), the
    /// per-block Hessian is X'WX where W is the working weight. For canonical links
    /// W_obs = W_Fisher, but for non-canonical links the working weight should include
    /// the observed-information correction W_obs = W_Fisher - (y-mu)*B.
    fn exact_newton_joint_hessian(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<Option<Array2<f64>>, String> {
        // Default block-diagonal assembly from per-block ExactNewton hessians.
        // This is the inner-fit-side default and is *intentionally* not gated
        // by `likelihood_blocks_uncoupled()`: the inner joint-Newton loop only
        // uses this Hessian as a Newton-direction surrogate that is
        // immediately validated by the line-search + objective decrease, so
        // even if the family is coupled, an under-resolved block-diagonal
        // direction will simply backtrack instead of corrupting the outer
        // REML score.  The strict coupling gate lives one layer up, on
        // `exact_newton_joint_hessian_with_specs`, where outer REML trace
        // algebra would silently produce wrong answers from a missing
        // cross-block term.
        exact_newton_joint_hessian_from_exact_blocks(self, block_states)
    }

    /// Optional exact joint log-likelihood / score evaluation in flattened
    /// coefficient space without building per-block Hessian working sets.
    fn exact_newton_joint_gradient_evaluation(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
    ) -> Result<Option<ExactNewtonJointGradientEvaluation>, String> {
        assert_valid_blockspecs(specs, "exact Newton joint gradient evaluation");
        assert_states_match_specs(
            block_states,
            specs,
            "exact Newton joint gradient evaluation",
        );
        assert!(
            specs.len() == block_states.len(),
            "a family hook received {} block specs for {} block states",
            specs.len(),
            block_states.len()
        );
        Ok(None)
    }

    /// Optional block-concatenated log-likelihood gradient `g = nabla l(theta)`
    /// assembled from the SAME single source of truth as
    /// [`Self::exact_newton_joint_hessian`] (e.g. a per-row jet-tower kernel), so
    /// the damped Newton `H delta = g` is solved on a consistent (objective,
    /// gradient, Hessian) triple. The default returns `None`, leaving the caller
    /// on its legacy hand-assembled gradient.
    fn exact_newton_joint_loglik_gradient(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<Option<Array1<f64>>, String> {
        assert_blockstates_are_a_point(block_states, "exact Newton joint log-likelihood gradient");
        Ok(None)
    }

    /// Optional exact directional derivative of the joint coefficient-space Hessian.
    ///
    /// Returns `Some(dH)` where `dH` is the directional derivative of the
    /// unpenalized joint Hessian `H = -∇² log L` along the flattened
    /// coefficient-space direction `d_beta_flat`.
    fn exact_newton_joint_hessian_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        exact_newton_joint_hessian_directional_derivative_from_blocks(
            self,
            block_states,
            d_beta_flat,
        )
    }

    /// Optional exact second directional derivative of the joint Hessian.
    ///
    /// Returns `Some(d2H)` where `d2H` is:
    ///   D²H[u, v] = d/dε d/dδ H(beta + εu + δv) |_{ε=δ=0}
    /// for flattened coefficient-space directions `u = d_beta_u_flat`,
    /// `v = d_betav_flat`.
    fn exact_newton_joint_hessiansecond_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        d_beta_u_flat: &Array1<f64>,
        d_betav_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        exact_newton_joint_hessiansecond_directional_derivative_from_blocks(
            self,
            block_states,
            d_beta_u_flat,
            d_betav_flat,
        )
    }

    /// Optional per-evaluation workspace for exact joint Hessian operators and
    /// directional derivatives.
    ///
    /// Families with expensive cache construction can override this to build
    /// shared state once and reuse it across the repeated `dH[v]` / `d²H[u,v]`
    /// calls made by the unified outer evaluator.
    fn exact_newton_joint_hessian_workspace(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
    ) -> Result<Option<Arc<dyn ExactNewtonJointHessianWorkspace>>, String> {
        assert_valid_blockspecs(specs, "exact Newton joint Hessian workspace");
        assert_states_match_specs(block_states, specs, "exact Newton joint Hessian workspace");
        Ok(None)
    }

    /// Outer-aware variant of `exact_newton_joint_hessian_workspace`.
    ///
    /// Families that consume the optional outer-only stratified row subsample
    /// (`options.outer_score_subsample`) override this method so the joint
    /// Hessian workspace can be constructed with the subsample mask attached.
    /// Generic families can stick with the default implementation, which
    /// simply forwards to the legacy no-options method and ignores the
    /// options. This keeps full backward compatibility with existing
    /// implementors while letting the marginal-slope families thread the
    /// subsample down into the cached per-evaluation joint-Hessian directional
    /// derivative paths.
    fn exact_newton_joint_hessian_workspace_with_options(
        &self,
        states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        options: &BlockwiseFitOptions,
    ) -> Result<Option<Arc<dyn ExactNewtonJointHessianWorkspace>>, String> {
        assert_valid_options(options, "exact Newton joint Hessian workspace");
        self.exact_newton_joint_hessian_workspace(states, specs)
    }

    /// Optional batched analytic-gradient hook.
    ///
    /// Returns the K per-θ_j gradient contributions ([`BatchedOuterGradientTerms`])
    /// in one amortized pass when the family can factor its joint Hessian
    /// once and stream row-block leverages instead of computing each
    /// `tr(H⁻¹ · ∂H/∂θ_j)` independently.
    ///
    /// # Cost amortization
    ///
    /// Generic per-θ_j path: `O(K · n · p²)` (K independent dense traces).
    /// Batched path: `O(n · p²)` (single factor + leverage stream)
    ///                 + `O(K · n · m²)` (per-row block-diagonal accumulators
    ///                   with `m` = per-row predictor dimension; m = 2 for
    ///                   GAMLSS location-scale, 1 for scalar GLMs).
    ///
    /// At large scale with K ≈ 15, p ≈ 64, m = 2 the batched path is
    /// ≈ K·p²/(p² + K·m²) ≈ 15× cheaper.
    ///
    /// # Default
    ///
    /// Returns `Ok(None)`. The unified outer gradient evaluator falls back
    /// to its generic per-coordinate path. Families with row-coupled
    /// likelihoods (GAMLSS location-scale, marginal-slope) should override.
    ///
    /// Implementations may return `Ok(None)` for ψ-coordinates whose
    /// design-drift is too involved for a batched leverage form, letting
    /// the generic path handle those cases.
    fn batched_outer_gradient_terms(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &CustomFamilyHyperLayout,
        rho: &Array1<f64>,
        options: &BlockwiseFitOptions,
        hessian_workspace: Option<Arc<dyn ExactNewtonJointHessianWorkspace>>,
    ) -> Result<Option<BatchedOuterGradientTerms>, String> {
        assert_valid_blockspecs(specs, "batched outer gradient terms");
        assert_states_match_specs(block_states, specs, "batched outer gradient terms");
        assert_hyper_layout_matches_specs(hyper_layout, specs, "batched outer gradient terms");
        assert_rho_matches_specs(rho, specs, "batched outer gradient terms");
        assert_valid_options(options, "batched outer gradient terms");
        validate_hessian_workspace_ready(
            &hessian_workspace,
            "batched outer gradient terms",
            gam_problem::EvalMode::ValueAndGradient,
        )?;
        Ok(None)
    }

    /// Optional batched analytic-Hessian / HVP hook.
    ///
    /// This is the Hessian-side analogue of
    /// [`Self::batched_outer_gradient_terms`]: families that can share a
    /// single factorization, row-leverage stream, or directional θθ kernel
    /// across all explicit outer-Hessian terms return the exact profiled
    /// Hessian here.  The evaluator uses this hook only for Hessian-capable
    /// families and only after the inner mode has been fitted; default
    /// `None` leaves unsupported families on their existing exact path.
    fn batched_outer_hessian_terms(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &CustomFamilyHyperLayout,
        rho: &Array1<f64>,
        hessian_workspace: Option<Arc<dyn ExactNewtonJointHessianWorkspace>>,
    ) -> Result<Option<BatchedOuterHessianTerms>, String> {
        assert_valid_blockspecs(specs, "batched outer Hessian terms");
        assert_states_match_specs(block_states, specs, "batched outer Hessian terms");
        assert_hyper_layout_matches_specs(hyper_layout, specs, "batched outer Hessian terms");
        assert_rho_matches_specs(rho, specs, "batched outer Hessian terms");
        validate_hessian_workspace_ready(
            &hessian_workspace,
            "batched outer Hessian terms",
            gam_problem::EvalMode::ValueGradientHessian,
        )?;
        Ok(self
            .outer_hyper_hessian_operator(specs)
            .map(|operator| BatchedOuterHessianTerms {
                outer_hessian: gam_problem::HessianValue::Operator(operator),
            }))
    }

    /// Explicit name for the inner coefficient-space Hessian HVP capability.
    ///
    /// Kept separate from outer hyper-Hessian capabilities so CTN/GAMLSS row
    /// operators do not accidentally advertise pairwise θθ calculus as cheap.
    fn inner_coefficient_hessian_hvp_available(&self, specs: &[ParameterBlockSpec]) -> bool {
        assert_valid_blockspecs(specs, "inner coefficient Hessian HVP availability");
        false
    }

    /// Whether the joint workspace returns the exact flattened coefficient gradient.
    ///
    /// `specs` must be a valid block layout. The default validates it and
    /// returns `false`; implementations returning `true` must also return
    /// `Some` from the workspace gradient evaluation.
    fn inner_joint_workspace_gradient_available(&self, specs: &[ParameterBlockSpec]) -> bool {
        assert_valid_blockspecs(specs, "inner joint workspace gradient availability");
        false
    }

    /// Whether the joint workspace returns the exact current log likelihood.
    ///
    /// `specs` must be a valid block layout. The default validates it and
    /// returns `false`; implementations returning `true` must also return
    /// `Some` from the workspace log-likelihood evaluation.
    fn inner_joint_workspace_log_likelihood_available(&self, specs: &[ParameterBlockSpec]) -> bool {
        assert_valid_blockspecs(specs, "inner joint workspace log-likelihood availability");
        false
    }

    /// True only when the family has a real profiled outer Hessian-vector
    /// product over θ = (ρ, ψ), without enumerating all θ_i θ_j pairs.
    fn outer_hyper_hessian_hvp_available(&self, specs: &[ParameterBlockSpec]) -> bool {
        assert_valid_blockspecs(specs, "outer hyper-Hessian HVP availability");
        false
    }

    /// True when the family can expose the dense profiled outer Hessian.
    /// Generic custom-family pairwise derivative paths default to dense
    /// availability; families with only inner HVP support should override this
    /// if dense θθ assembly is not a valid capability for their path.
    fn outer_hyper_hessian_dense_available(&self, specs: &[ParameterBlockSpec]) -> bool {
        assert_valid_blockspecs(specs, "outer hyper-Hessian dense availability");
        true
    }

    /// Family-supplied exact outer Hessian operator over θ = (ρ, ψ).
    ///
    /// When a family can produce the full profiled outer Hessian as a
    /// matrix-free Hv operator — using its own directional θθ kernels and
    /// trace algebra rather than the generic per-pair enumeration — it
    /// overrides this method and returns `Some(op)`.  The unified REML/LAML
    /// evaluator wires the operator into `HessianValue::Operator` via
    /// the `HessianDerivativeProvider::family_outer_hessian_operator` hook
    /// the family installs on its provider; consumers see a generic
    /// `Arc<dyn HessianOperator>` (`apply_into`, `apply_mat`, `dim`, and the
    /// explicit materialization work model).
    ///
    /// Default returns `None`, leaving the family on the existing pairwise
    /// assembly path.  This is the architectural contract for CTN, survival
    /// (Gompertz-Makeham + timewiggle), GAMLSS location-scale, and
    /// Bernoulli marginal-slope families to plug their directional
    /// outer-HVP operators into the same surface.
    fn outer_hyper_hessian_operator(
        &self,
        specs: &[ParameterBlockSpec],
    ) -> Option<Arc<dyn gam_problem::HessianOperator>> {
        assert_valid_blockspecs(specs, "outer hyper-Hessian operator");
        None
    }

    /// Optional spec-aware exact joint Hessian.
    ///
    /// This hook exists because the outer hyper-derivative code works from the
    /// realized block specs, while some family instances may or may not cache
    /// those realized designs internally.
    ///
    /// The profiled/Laplace outer objective used here is
    ///
    ///   J(theta)
    ///   = V(beta(theta), theta)
    ///     + 0.5 log|H(beta(theta), theta)|
    ///     - 0.5 log|S(theta)|_+,
    ///
    /// evaluated at the fitted inner mode defined by
    ///
    ///   F(beta, theta) := D_beta V(beta, theta) = 0,
    ///   H(beta, theta) := F_beta(beta, theta) = H_L(beta, theta) + S(theta).
    ///
    /// For pure rho directions on families whose likelihood has no explicit
    /// rho-dependence, the fixed-beta forcing is
    ///
    ///   g_k := F_{rho_k} = A_k beta,
    ///   A_k := dS/drho_k.
    ///
    /// Differentiating stationarity gives the exact joint mode response
    ///
    ///   H u_k = -g_k,
    ///   u_k = d beta / d rho_k.
    ///
    /// Even if `A_k` is supported in only one penalty block, the solve for
    /// `u_k` must use the full joint Hessian `H`, because the likelihood can
    /// couple blocks through off-diagonal curvature. The first outer
    /// derivative is then
    ///
    ///   dJ/dtheta_i
    ///   = 0.5 beta^T A_k beta
    ///     + 0.5 tr(H^{-1}(A_k + D_beta H_L\[u_k\]))
    ///     - 0.5 tr(S^+ A_k),
    ///
    /// and when psi moves realized penalties the same spec-aware hook must be
    /// able to reconstruct H(beta, theta), D_beta H\[u\], and D_beta^2 H[u, v]
    /// from the current realized specs so the generic joint assembler can form
    ///
    ///   dot H_i  = H_i + D_beta H\[beta_i\],
    ///   ddot H_ij
    ///   = H_ij + T_i\[beta_j\] + T_j\[beta_i\]
    ///     + D_beta H\[beta_ij\] + D_beta^2 H[beta_i, beta_j].
    ///
    /// Families such as binomial location-scale with
    ///
    ///   q = -eta_t exp(-eta_ls)
    ///
    /// have exactly that coupled structure: the penalty forcing is block-local
    /// but the fitted mode response and the resulting `D_beta H_L[u_k]` drift
    /// are joint objects. If the realized `specs` already contain the designs
    /// needed to build those objects, the outer code should use them directly
    /// rather than falling back to a weaker blockwise surrogate just because
    /// the family instance itself did not cache the same designs.
    ///
    /// The default implementation delegates to `exact_newton_joint_hessian`.
    ///
    /// For multi-block families, the working-set fallback only fires when the
    /// family has explicitly declared its blocks are uncoupled in the
    /// likelihood Hessian via `likelihood_blocks_uncoupled() = true`.  This
    /// is critical: `exact_newton_joint_hessian_from_working_sets` produces a
    /// strictly block-diagonal joint Hessian, which silently drops cross-block
    /// `∂²L/∂β_a∂β_b` terms for coupled likelihoods (GAMLSS μ-σ, marginal
    /// slope, survival location-scale, etc.).  Default `false` ⇒ multi-block
    /// custom families must override `exact_newton_joint_hessian` (or
    /// `exact_newton_outer_curvature`) and the higher layer surfaces a loud
    /// "joint outer path required" error rather than silently using
    /// block-diagonal curvature.
    fn exact_newton_joint_hessian_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
    ) -> Result<Option<Array2<f64>>, String> {
        // Multi-axis dispatch over the joint Hessian source:
        //
        // * Single-block, or family declared `likelihood_blocks_uncoupled` —
        //   the working-sets block-diagonal IS exact (no cross-block coupling
        //   exists), so it's a valid fallback when the family override
        //   returns None.
        //
        // * Multi-block coupled with `has_explicit_joint_hessian = true` —
        //   the family override IS the only trusted joint Hessian.  If it
        //   returns None (e.g. dense form too large for memory at large-scale
        //   scale), propagate None.  Substituting the working-sets
        //   block-diagonal would silently drop the cross-block
        //   ∂²L/∂β_a∂β_b curvature the family is the only source of —
        //   exactly the corruption this gate exists to prevent.
        //
        // * Multi-block coupled, no explicit override — refuse entirely so
        //   the multi-block error surfaces upstream.
        if specs.len() <= 1 || self.likelihood_blocks_uncoupled() {
            match self.exact_newton_joint_hessian(block_states)? {
                Some(hessian) => Ok(Some(hessian)),
                None => exact_newton_joint_hessian_from_working_sets(self, block_states, specs),
            }
        } else if self.has_explicit_joint_hessian() {
            self.exact_newton_joint_hessian(block_states)
        } else {
            // Multi-block coupled family that did NOT set the explicit marker.
            // The marker exists because the trait cannot reflect on whether
            // `exact_newton_joint_hessian` was overridden — its *default* impl
            // assembles a strictly block-diagonal matrix from per-block exact
            // blocks, which would silently drop cross-block ∂²L/∂β_a∂β_b
            // curvature for a coupled likelihood. But the marker is not the
            // only available signal: a family that genuinely overrides the
            // joint Hessian with true coupled curvature produces a matrix with
            // *nonzero off-diagonal blocks*, which the block-diagonal default
            // can never produce. Detect that structurally and trust it. A
            // returned matrix that is block-diagonal is indistinguishable from
            // the default for a coupled family, so it stays gated to None.
            // This arm is a DETECTION, and its negative answer is `Ok(None)`.
            // It consults `exact_newton_joint_hessian` only to find out whether
            // the family overrode it with genuinely coupled curvature, and
            // discards anything block-diagonal — which is exactly what the
            // trait's own default returns. So for a family that did NOT
            // override it, the probe pays a full assembly (and, through
            // `exact_newton_joint_hessian_from_exact_blocks`, a full
            // `evaluate`) to produce something it is guaranteed to reject.
            //
            // A family that cannot answer has, by the same token, not overridden
            // it: that is a negative detection, not a failure. Propagating the
            // error made a best-effort probe fatal and charged the caller a
            // replay it never asked for — measured by
            // `owned_uncoupled_terminal_working_sets_materialize_exact_joint_hessian`,
            // whose family errors on `evaluate` precisely to assert that the
            // terminal path does not re-evaluate it, and which received that
            // tripwire instead of the coupled-likelihood refusal it pins.
            //
            // The error text is not silently dropped: it is the reason the probe
            // came back negative, and the caller's own refusal (which names
            // every route it consulted) is what surfaces.
            match self.exact_newton_joint_hessian(block_states) {
                Ok(Some(hessian))
                    if joint_hessian_has_cross_block_coupling(&hessian, block_states) =>
                {
                    Ok(Some(hessian))
                }
                Ok(_) | Err(_) => Ok(None),
            }
        }
    }

    /// Structural-coupling probe shared by the `_with_specs` joint dispatch
    /// gates: is the family's `exact_newton_joint_hessian` a genuinely coupled
    /// matrix (nonzero off-diagonal blocks), as opposed to the trait's
    /// block-diagonal default? This is the marker-free signal that lets the
    /// engine trust a coupled multi-block family that overrode the joint
    /// Hessian without hand-setting `has_explicit_joint_hessian()`. Returns
    /// `false` when no joint Hessian is available or it is block-diagonal.
    fn joint_hessian_is_structurally_coupled(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<bool, String> {
        Ok(match self.exact_newton_joint_hessian(block_states)? {
            Some(hessian) => joint_hessian_has_cross_block_coupling(&hessian, block_states),
            None => false,
        })
    }

    /// Whether the family's log-likelihood Hessian is block-diagonal in the
    /// joint coefficient vector — i.e. `∂²L/∂β_a∂β_b = 0` for every pair of
    /// distinct blocks `a ≠ b`.  Default `false` (assume coupling, the safe
    /// answer); families whose blocks share no η/W coupling override to
    /// `true` to opt into the default working-set joint-Hessian assembly for
    /// multi-block specs.
    fn likelihood_blocks_uncoupled(&self) -> bool {
        false
    }

    /// Whether the family has an explicit override of `exact_newton_joint_hessian`
    /// (or its `_with_specs` variant) that returns the *true* coupled joint
    /// Hessian rather than the trait's block-diagonal default.
    ///
    /// Default `false`.  Production families that override
    /// `exact_newton_joint_hessian` with their analytic coupled curvature must
    /// set this to `true` so the outer-REML path can trust the override
    /// downstream of `exact_newton_joint_hessian_with_specs`.  The trait can't
    /// detect override status by reflection, so this marker is the contract
    /// signal.
    fn has_explicit_joint_hessian(&self) -> bool {
        false
    }

    /// Whether the family's inner/outer solves need the full-span Jeffreys
    /// curvature `H_Φ` and score `∇Φ`.
    ///
    /// Default `false`: the documented exact-Newton outer objectives
    /// (`RidgedQuadraticReml`: `−ℓ + penalty + ½(log|H| − log|S|)`,
    /// `StrictPseudoLaplace`: `−ℓ + penalty + ½log|H|`) carry NO Jeffreys/Firth
    /// prior term, so the analytic objective must NOT fold `−Φ(β̂)` (the Jeffreys
    /// prior value) nor augment the inner mode with `−Φ`. Arming the term by
    /// default made the analytic objective `−ℓ + penalty + ½log|H| − Φ` —
    /// subtracting a spurious `Φ` and, when `H` depends on `β`, shifting the inner
    /// mode `β̂` away from the un-augmented stationary point — so the exact-Newton
    /// fixtures disagreed with their num-dual / closed-form references by exactly
    /// that prior contribution (gam#1395). The reference objective is the
    /// flat-prior LAML/REML the contracts above define, so the term is OFF unless
    /// a family explicitly opts in.
    ///
    /// A family overrides this to `true` when it has a genuine
    /// separation / under-identification regime and wants the self-limiting
    /// Jeffreys/Firth curvature to bound the coefficient there (probit/binomial,
    /// GAMLSS binomial/location-scale, BMS, survival marginal-slope). In the
    /// well-identified regime the conditioning gate smooth-steps the term to zero
    /// anyway (`λ_min = O(n) ≫ 1`), so opting in costs nothing on clean fits and
    /// only activates near separation — exactly where the robustness is needed.
    fn joint_jeffreys_term_required(&self) -> bool {
        false
    }

    /// Multiplicative strength of the Jeffreys/Firth contribution.
    ///
    /// Production families normally use the default binary contract: zero when
    /// [`Self::joint_jeffreys_term_required`] is false and one when it is true.
    /// A family whose armed objective is reached by a canonical coefficient-mode
    /// homotopy may override this with the homotopy coordinate in `[0, 1]`.
    /// Every Jeffreys value, score, divided-difference curvature, exact
    /// second-order completion, and moving-curvature derivative is multiplied by
    /// this same number, so intermediate members remain derivatives of one
    /// objective rather than a solver-only damping device.
    fn joint_jeffreys_term_strength(&self) -> f64 {
        if self.joint_jeffreys_term_required() {
            1.0
        } else {
            0.0
        }
    }

    /// Return the family member at `progress` on a canonical homotopy from a
    /// uniquely selected coefficient objective (`progress = 0`) to `self`
    /// (`progress = 1`).
    ///
    /// This is an internal mode-definition contract, not a user option. The
    /// generic custom-family driver evaluates increasingly refined fixed-ρ
    /// sweeps and accepts the resulting seed only after their endpoints agree
    /// within the inner solver's own resolution. Families without a natural
    /// objective homotopy return `None` and retain the canonical maximal-
    /// smoothing continuation.
    fn coefficient_mode_homotopy_member(&self, progress: f64) -> Result<Option<Self>, String>
    where
        Self: Clone + Sized,
    {
        if !progress.is_finite() || !(0.0..=1.0).contains(&progress) {
            return Err(format!(
                "coefficient-mode homotopy progress must lie in [0, 1], got {progress}"
            ));
        }
        Ok(None)
    }

    /// Full-span cross-block smoothing penalties, in **raw** (pre-canonicalisation)
    /// coordinates over the entire stacked parameter vector `Σ_b p_b_raw`.
    ///
    /// The per-block [`ParameterBlockSpec::penalties`] model can only express a
    /// penalty whose support is confined to one block's column range. Some
    /// families need a penalty that genuinely couples blocks — most notably the
    /// reference-symmetric (CLR / "centered") softmax penalty
    /// `λ_t · ((I − J/K) ⊗ S_t)` whose cross-class `−(λ_t/K)·S_t` off-diagonal
    /// blocks make the multinomial fit invariant to the arbitrary reference class
    /// (gam#1587; the multinomial analogue of the ALR-reference sibling #1549).
    ///
    /// A family returns one `JointPenaltySpec` per smoothing coordinate it wants
    /// selected jointly. Each spec carries a dense PSD `raw_total × raw_total`
    /// quadratic form, an `initial_log_lambda`, a structural `nullspace_dim`, and
    /// an optional precision `label` (specs sharing a label tie to one outer ρ).
    /// The custom-family driver pulls each matrix back through the
    /// identifiability gauge `T_full` (`S_red = T_fullᵀ S_raw T_full`), assigns
    /// the (tied) outer ρ coordinate, threads the current λ through the inner
    /// solve as a [`gam_problem::JointPenaltyBundle`], and adds the full-width
    /// `DenseRoot` penalty coordinate to the outer REML objective / analytic
    /// gradient / pseudo-logdet so the **same** centered penalty drives the inner
    /// β̂, the LAML logdet, and the smoothing-parameter selection.
    ///
    /// A family that supplies joint penalties for a smooth term must NOT also
    /// attach that term's per-block penalty (it would double-count); the joint
    /// penalty is the sole carrier of that term's smoothing.
    ///
    /// Default: none — every existing family keeps its purely per-block penalty
    /// model and all joint-penalty code paths are skipped.
    fn joint_penalty_specs(&self) -> Result<Vec<gam_problem::JointPenaltySpec>, String> {
        Ok(Vec::new())
    }

    /// The aggregate penalty whose KERNEL is the Jeffreys/Firth term's span
    /// `Z_J` — the directions no smoothing parameter reaches (gam#2612).
    ///
    /// # Why a family has to say this
    ///
    /// The Jeffreys term exists to bound directions nothing else bounds. Its
    /// span is built by `build_joint_jeffreys_subspace`, which reads the
    /// per-block `ParameterBlockSpec::penalties`; a family whose smoothing rides
    /// on a JOINT penalty bundle (gam#1587) leaves those lists empty, so that
    /// builder sees no penalty at all and returns the FULL identifiable span.
    /// The term then acts on every direction of the basis — including every
    /// direction the joint penalty already bounds.
    ///
    /// That is not a small over-application. `jeffreys_antiderivative` acts
    /// wherever a reduced eigenvalue is under `CONDITIONING_GATE_ABSOLUTE_CLEAR
    /// = 16` observation-equivalents, and the full-span choice is justified by
    /// "the Jeffreys score is `O(1)` against the data's `O(n)` Fisher
    /// information, so on a data-identified direction its only effect is the
    /// `O(1/n)` Firth bias correction". On a quasi-separated softmax the data's
    /// information is not `O(n)` in ANY direction — the Fisher weight
    /// `W = diag(p) − p pᵀ` collapses to `≈0.005` per row on a confident fit —
    /// so the premise fails and the term acts at full strength everywhere.
    /// Measured on the penguins multinomial witness at its certified unbiased
    /// mode: the reduced likelihood information has `λ_max = 1.44` over a
    /// 74-dimensional span at `n = 228`, while `H + S_λ` reaches `2298`; the
    /// armed fit then published mean argmax probability `0.828` against held-out
    /// accuracy `0.965`.
    ///
    /// # The contract
    ///
    /// SUPERSEDED, for a family that can measure its span, by
    /// [`Self::jeffreys_span_basis`] — which answers the question this route only
    /// approximates. Read that method's doc before adding a caller here: a
    /// kernel says which directions no `λ` could EVER reach, and the term needs
    /// the directions the model does not bound at the `λ` it actually selected.
    /// This route remains correct and remains the default for a family that has
    /// no certified mode to measure at.
    ///
    /// Return the `Σ_t M_t` of the family's own joint penalty specs (any
    /// POSITIVE combination has the same kernel, so the returned matrix is
    /// λ-free and therefore constant in both `β` and `ρ` — which is what keeps
    /// the whole `Φ` derivative tower valid unchanged: every formula
    /// differentiates through `H` with `Z_J` held fixed). Shape must be the raw
    /// joint coefficient width. Default `None` keeps the historical full-span
    /// behaviour exactly, so a family with per-block penalties is byte-unchanged
    /// (in particular the BMS-probit near-separation on a penalized spline
    /// direction, which is why the span was widened in the first place, is left
    /// on the full span).
    fn jeffreys_span_aggregate_penalty(&self) -> Result<Option<Array2<f64>>, String> {
        Ok(None)
    }

    /// The directions the Jeffreys/Firth term is allowed to act on, stated
    /// DIRECTLY as an orthonormal `total_p × m` basis, when the family has
    /// measured them rather than derived them from a penalty's kernel (gam#2612).
    ///
    /// Takes precedence over [`Self::jeffreys_span_aggregate_penalty`]. Default
    /// `None` leaves that route, and therefore every existing family, unchanged.
    ///
    /// # Why a kernel is the wrong object to derive it from
    ///
    /// `ker(S_λ)` answers *"which directions could no smoothing parameter ever
    /// reach"*, and the full identifiable span answers *"all of them"*. The
    /// question the term needs answered is neither: it is **which directions does
    /// the model, at the smoothing it actually selected, fail to bound**. Those
    /// three sets differ, and this lane has now measured both of the derived ones
    /// being wrong on the same fixture:
    ///
    /// * the FULL span over-arms — on the penguins witness `H + S_λ` reaches
    ///   `2298` on directions the penalty bounds perfectly well, and arming them
    ///   published mean argmax probability `0.828` against accuracy `0.965`;
    /// * `ker(S_λ)` under-arms — on the same witness the whole identifiable span
    ///   has `λ_min(H + S_λ) = 5.1e-5`, five orders below one observation-
    ///   equivalent, on a direction that is NOT in `ker(S_λ)`. It is a `range(S)`
    ///   direction whose selected `λ` railed at the floor, so the claim that
    ///   backs the kernel — "on `range(S)` the model already carries a proper
    ///   prior" — is true in name and false in magnitude: `8e-4`
    ///   pseudo-observations is not a prior. The coefficient then runs to
    ///   `|η|∞ ≈ 45`, and the posterior-mean predictive refuses to publish
    ///   because the posterior at that width is not describable.
    ///
    /// The measured set is `{v : vᵀ(H + S_λ)v < 1 observation-equivalent}`, the
    /// same criterion `CONDITIONING_GATE_ABSOLUTE` already uses to decide the
    /// term's WEIGHT, now also deciding its SUPPORT. It contains the separating
    /// members of `ker(S_λ)` and excludes its well-determined members (an
    /// unpenalized intercept the data pins does not need a prior), so it is
    /// strictly better on both sides.
    ///
    /// # The constancy contract, and how it is met
    ///
    /// Every `Φ` derivative formula differentiates through `H` with `Z_J` held
    /// FIXED, so the returned basis must not move during a fit. `H + S_λ` moves
    /// with both `β` and `ρ`, which is exactly why reading its deficient subspace
    /// live was rejected. This route does not read it live: the basis is measured
    /// ONCE, at the certified mode of the unbiased probe and at the `λ` that
    /// probe selected, and handed to the armed refit as a constant — the same
    /// construction, at the same point, that the arming DECISION already uses.
    /// A family that returns `Some` here is promising the basis is fixed for the
    /// lifetime of the fit; one that cannot promise that must return `None`.
    fn jeffreys_span_basis(&self) -> Result<Option<Array2<f64>>, String> {
        Ok(None)
    }

    /// Optional Tier-B Jeffreys information matrix.
    ///
    /// Defaults to the exact joint Newton Hessian for existing families.
    /// Non-canonical Bernoulli/binomial families should override this with the
    /// expected Fisher information: Jeffreys' prior is defined from expected
    /// information, while observed information can grow in saturated
    /// misclassified tails and create an artificial prior-reward valley.
    fn joint_jeffreys_information_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
    ) -> Result<Option<Array2<f64>>, String> {
        self.exact_newton_joint_hessian_with_specs(block_states, specs)
    }

    /// Entrywise bound on the rounding [`Self::joint_jeffreys_information_with_specs`]
    /// carries at the same point: `|fl(H) − H|_ab ≤ B_ab`, counting every operation
    /// from the coefficients to the returned matrix (the predictors, the per-row
    /// weights, and the row sums).
    ///
    /// The Jeffreys value and score are priced against this band on top of the
    /// rounding of their own spectral work. `None` means the family does not measure
    /// it, and those bands then start from the matrix as handed over.
    fn joint_jeffreys_information_assembly_band_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
    ) -> Result<Option<Array2<f64>>, String> {
        if block_states.len() != specs.len() {
            return Err(format!(
                "Jeffreys information assembly band: {} block states for {} block specs",
                block_states.len(),
                specs.len()
            ));
        }
        Ok(None)
    }

    /// First beta-directional derivative of
    /// [`Self::joint_jeffreys_information_with_specs`].
    fn joint_jeffreys_information_directional_derivative_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        self.exact_newton_joint_hessian_directional_derivative_with_specs(
            block_states,
            specs,
            d_beta_flat,
        )
    }

    /// BATCHED all-axes FIRST beta-directional derivative of
    /// [`Self::joint_jeffreys_information_with_specs`]: with the direction
    /// sweeping every canonical axis `e_a`, return the `p` dense matrices
    /// `{Hdot[e_a]}_{a=0..p}`.
    ///
    /// This is the per-cycle hotspot of the inner-Newton Jeffreys/Firth term
    /// (`joint_jeffreys_term`'s `grad[k]/H_Φ` loop): the generic per-axis path
    /// asks the family for `Hdot[e_a]` `p` separate times, and a coupled family
    /// whose per-axis derivative reconstructs a fresh row kernel each call
    /// (rigid Bernoulli marginal-slope) then rebuilds its `O(n)` per-row tensor
    /// cache `p` times — the dominant cost of every cycle on which the
    /// conditioning gate arms (gam#979). A family whose joint information is a
    /// pure design-row Gram can build the per-row tensor ONCE and close all `p`
    /// axes from it. `None` ⇒ the family does not expose the exact derivative on
    /// some axis (zero drift), matching the per-axis hook's first-`None`
    /// collapse.
    ///
    /// The default builds the object by calling the per-axis
    /// [`Self::joint_jeffreys_information_directional_derivative_with_specs`]
    /// for each unit axis `e_a` — bit-for-bit the prior per-axis path. Families
    /// with a batched fast path override this.
    fn joint_jeffreys_information_directional_derivative_all_axes_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
    ) -> Result<Option<Vec<Array2<f64>>>, String>
    where
        Self: Sync,
    {
        let p = specs.iter().map(|spec| spec.design.ncols()).sum::<usize>();
        // PARALLEL canonical-axis sweep. Each axis `e_a` is an independent pure
        // evaluation of `(family, β̂, e_a)`; fan them across the Rayon pool with the
        // nested-BLAS guard pinning each pass's faer GEMM to `Par::Seq` so the axes
        // fan across cores without rayon×BLAS oversubscription (the same scheme the
        // value-path `joint_jeffreys_term` and the prior `JeffreysHphiDriftBase`
        // closure used). First-anomaly semantics preserved: any `Err` propagates
        // and the first `None` (in index order) collapses the whole batch to `None`.
        use rayon::iter::{IntoParallelIterator, ParallelIterator};
        let results: Vec<Result<Option<Array2<f64>>, String>> = (0..p)
            .into_par_iter()
            .map(|a| {
                let mut axis = Array1::<f64>::zeros(p);
                axis[a] = 1.0;
                gam_problem::with_nested_parallel(|| {
                    self.joint_jeffreys_information_directional_derivative_with_specs(
                        block_states,
                        specs,
                        &axis,
                    )
                })
            })
            .collect();
        let mut axes = Vec::with_capacity(p);
        for result in results {
            match result? {
                Some(m) => axes.push(m),
                None => return Ok(None),
            }
        }
        Ok(Some(axes))
    }

    /// The first information derivatives this family forms directly in a Jeffreys basis, if
    /// any (see [`JeffreysRotatedFirstDerivative`]). `None` means the Jeffreys term, its gate
    /// and floor motion, and its drift base reduce the dense axes of
    /// [`Self::joint_jeffreys_information_directional_derivative_all_axes_with_specs`].
    fn jeffreys_rotated_first_derivative(&self) -> Option<&dyn JeffreysRotatedFirstDerivative> {
        None
    }

    /// Second beta-directional derivative of
    /// [`Self::joint_jeffreys_information_with_specs`].
    fn joint_jeffreys_information_second_directional_derivative_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        d_beta_u_flat: &Array1<f64>,
        d_betav_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        self.exact_newton_joint_hessian_second_directional_derivative_with_specs(
            block_states,
            specs,
            d_beta_u_flat,
            d_betav_flat,
        )
    }

    /// BATCHED all-axes second beta-directional derivative of
    /// [`Self::joint_jeffreys_information_with_specs`]: with `d_beta_u` fixed and
    /// the second direction sweeping every canonical axis `e_a`, return the `p`
    /// dense matrices `{H²dot[d_beta_u, e_a]}_{a=0..p}`.
    ///
    /// This is the dominant cost of the outer-REML Jeffreys `H_Φ` drift; a family
    /// whose joint information is a pure design-row Gram (rigid Bernoulli
    /// marginal-slope) can produce the whole object in one chunked BLAS-3 pass
    /// instead of `p` independent per-axis sweeps. `None` means that the family
    /// does not expose an exact second derivative on some axis. An active
    /// Jeffreys curvature must reject that incomplete derivative contract.
    ///
    /// The default builds the object by calling the per-axis
    /// [`Self::joint_jeffreys_information_second_directional_derivative_with_specs`]
    /// for each unit axis `e_a` — bit-for-bit the prior per-axis path. Families
    /// with a batched fast path override this.
    fn joint_jeffreys_information_second_directional_all_axes_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        d_beta_u_flat: &Array1<f64>,
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        let p = specs.iter().map(|spec| spec.design.ncols()).sum::<usize>();
        let mut axes = Vec::with_capacity(p);
        for a in 0..p {
            let mut axis = Array1::<f64>::zeros(p);
            axis[a] = 1.0;
            match self.joint_jeffreys_information_second_directional_derivative_with_specs(
                block_states,
                specs,
                d_beta_u_flat,
                &axis,
            )? {
                Some(m) => axes.push(m),
                None => return Ok(None),
            }
        }
        Ok(Some(axes))
    }

    /// [`Self::joint_jeffreys_information_second_directional_all_axes_with_specs`]
    /// for every direction of a batch, handed to `consume(index, axes)` one
    /// direction at a time so at most one all-axes object is alive. `Ok(false)`
    /// means the family does not expose an exact second derivative on some axis.
    ///
    /// The Jeffreys drift asks for this object along many mode responses of one
    /// coefficient snapshot. The default runs the single-direction hook for each;
    /// a family whose all-axes object contracts a per-snapshot row object with
    /// each direction (the rigid survival marginal-slope row towers) overrides it
    /// to build that object once per batch (#979).
    fn joint_jeffreys_information_second_directional_all_axes_each_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        directions: &[Array1<f64>],
        consume: &mut dyn FnMut(usize, Vec<Array2<f64>>) -> Result<(), String>,
    ) -> Result<bool, String> {
        for (index, direction) in directions.iter().enumerate() {
            match self.joint_jeffreys_information_second_directional_all_axes_with_specs(
                block_states,
                specs,
                direction,
            )? {
                Some(axes) => consume(index, axes)?,
                None => return Ok(false),
            }
        }
        Ok(true)
    }

    /// [`Self::joint_jeffreys_information_second_directional_all_axes_each_with_specs`] in a
    /// Jeffreys drift basis `U` (`p × r`): `consume(index, rows)` receives row `a` =
    /// `vec(sym(Uᵀ H²[δ_index, e_a] U))`, the only form the outer Jeffreys drift reads
    /// (#1082). The default rotates each direction's `p` dense axis derivatives with
    /// [`jeffreys_rotated_axis_rows`], so a family that does not override it keeps its
    /// arithmetic. A family whose information is a per-row kernel contracted with design
    /// rows can form the rows without the `p × p` axis matrices and overrides this.
    /// `Ok(false)` means the family does not expose an exact second derivative on some
    /// axis.
    fn joint_jeffreys_information_second_directional_rotated_all_axes_each_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        directions: &[Array1<f64>],
        basis: ndarray::ArrayView2<'_, f64>,
        consume: &mut dyn FnMut(usize, Array2<f64>) -> Result<(), String>,
    ) -> Result<bool, String> {
        self.joint_jeffreys_information_second_directional_all_axes_each_with_specs(
            block_states,
            specs,
            directions,
            &mut |index, axes| consume(index, jeffreys_rotated_axis_rows(&axes, basis)?),
        )
    }

    /// The one-pass Jeffreys axis contraction this family provides, if any (see
    /// [`JeffreysAxisContractions`]). `None` means the Jeffreys drift forms the rotated axis
    /// rows instead.
    fn jeffreys_axis_contractions(&self) -> Option<&dyn JeffreysAxisContractions> {
        None
    }

    /// The third information derivative this family provides, if any (see
    /// [`JeffreysThirdInformationDerivative`]). A family without it cannot claim exact outer
    /// curvature for an armed Jeffreys objective, so the outer planner must not declare an
    /// analytic Hessian for it (the evaluator would refuse every trial point that asks for one).
    fn jeffreys_third_information_derivative(
        &self,
    ) -> Option<&dyn JeffreysThirdInformationDerivative> {
        None
    }

    /// The contracted trace Hessian derivatives this family provides, if any (see
    /// [`JeffreysCompletionOuterDerivatives`]). `None` keeps the criterion on `H + S_λ + H_Φ`,
    /// whose drift the wrapper supplies.
    fn jeffreys_completion_outer_derivatives(
        &self,
    ) -> Option<&dyn JeffreysCompletionOuterDerivatives> {
        None
    }

    /// Optional contracted second beta-derivative of the observed joint
    /// Newton information:
    ///
    ///   ∇²_β tr(W H(β))
    ///
    /// for a fixed full-joint trace weight `W`.
    ///
    /// This is the wide-p route for Jeffreys' omitted second-directional
    /// completion. The default returns `None`, so callers fall back to the
    /// existing p(p+1)/2 pairwise `H''[e_a,e_b]` path.
    fn exact_newton_joint_contracted_trace_hessian(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        weight: &Array2<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        if block_states.len() != specs.len() {
            return Err(format!(
                "exact_newton_joint_contracted_trace_hessian default: block state count {} != spec count {}",
                block_states.len(),
                specs.len()
            ));
        }
        let total = specs.iter().map(|spec| spec.design.ncols()).sum::<usize>();
        if weight.dim() != (total, total) {
            return Err(format!(
                "exact_newton_joint_contracted_trace_hessian default: weight shape {:?} != ({total}, {total})",
                weight.dim()
            ));
        }
        for (block_idx, (state, spec)) in block_states.iter().zip(specs.iter()).enumerate() {
            let p_block = spec.design.ncols();
            if state.beta.len() != p_block {
                return Err(format!(
                    "exact_newton_joint_contracted_trace_hessian default: block {block_idx} beta length {} != design cols {p_block}",
                    state.beta.len()
                ));
            }
        }
        Ok(None)
    }

    /// Contracted second beta-derivative matching
    /// [`Self::joint_jeffreys_information_with_specs`]:
    ///
    ///   ∇²_β tr(W I_J(β)).
    ///
    /// Defaults to the observed-information contract above. Families that
    /// override the Jeffreys information with expected/Fisher information
    /// should override this too when they can compute the contraction in one
    /// pass; otherwise the default `None` preserves the pairwise `H''`
    /// fallback through
    /// [`Self::joint_jeffreys_information_second_directional_derivative_with_specs`].
    ///
    /// `W` is any symmetric weight, not necessarily PSD: callers fold signed
    /// gate and floor motion into it, so implementations must stay linear in
    /// `W` and must not factorize it.
    fn joint_jeffreys_information_contracted_trace_hessian_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        weight: &Array2<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        self.exact_newton_joint_contracted_trace_hessian(block_states, specs, weight)
    }

    /// Whether
    /// [`Self::joint_jeffreys_information_contracted_trace_hessian_with_specs`]
    /// can supply the wide-p Jeffreys completion without the pairwise `H''`
    /// fallback. Default `false` preserves the historical width cap exactly.
    fn joint_jeffreys_information_contracted_trace_hessian_available(&self) -> bool {
        false
    }

    /// [`Self::joint_jeffreys_information_contracted_trace_hessian_with_specs`] prepared for a
    /// BATCH of trace weights at one coefficient snapshot: see
    /// [`ContractedTraceHessianAtSnapshot`] (gam#2979).
    ///
    /// The default returns `None`, which declares that this family has nothing to share between
    /// the weights of a snapshot, and every caller stays on the per-weight entry point. A family
    /// whose contraction builds a per-row object out of `block_states` alone returns a handle
    /// that builds it at most once and contracts every weight of the batch against it.
    ///
    /// A `None` here says nothing about AVAILABILITY. It means only that there is no batched
    /// form, so the caller takes the per-weight entry point and whatever that returns — a matrix
    /// or a refusal — is unchanged. A family that hands out a handle must make it agree with the
    /// per-weight entry point weight by weight, since a criterion reads the two routes' output
    /// as one object.
    fn joint_jeffreys_information_contracted_trace_hessian_at_snapshot(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
    ) -> Result<Option<Arc<dyn ContractedTraceHessianAtSnapshot>>, String> {
        // No batched form by default; the arguments still have to describe one snapshot, since
        // the per-weight entry point the caller falls back to will read them as one.
        assert_valid_blockspecs(specs, "contracted trace Hessian at snapshot");
        assert_states_match_specs(block_states, specs, "contracted trace Hessian at snapshot");
        Ok(None)
    }

    /// Whether [`Self::joint_jeffreys_information_with_specs`] is the SAME
    /// object as the observed joint Newton Hessian
    /// (`exact_newton_joint_hessian_with_specs`).
    ///
    /// Default `true`: the trait defaults delegate the Jeffreys information
    /// to the observed quantities, so conditioning certificates obtained from
    /// observed-Hessian matvecs transfer to the Jeffreys gate exactly.
    ///
    /// Families that override the Jeffreys information with the EXPECTED
    /// Fisher information must override this to `false`. Every matrix-free
    /// "Jeffreys provably skippable" pre-check
    /// (`jeffreys_term_skippable_via_matvec`) certifies conditioning from
    /// OBSERVED Hessian matvecs; that certificate does NOT transfer when the
    /// two informations diverge. For probit-class likelihoods the observed
    /// information GROWS (~η²) on saturated misclassified rows while the
    /// expected information DECAYS, so an observed-conditioning skip would
    /// zero the Jeffreys term exactly in the saturation regime it must police
    /// (gam#1020). When this returns `false` the pre-checks are bypassed and
    /// the exact expected-information gate always runs.
    fn joint_jeffreys_information_matches_observed_hessian(&self) -> bool {
        true
    }

    /// Whether [`Self::joint_jeffreys_information_with_specs`] depends EXPLICITLY
    /// on the ψ hyperparameters — i.e. whether `∂_ψ H_info|_β ≠ 0`.
    ///
    /// The outer-REML hypergradient folds three Firth/Jeffreys terms keyed off
    /// the EXPLICIT ψ-derivative of the Jeffreys information `H_info` (gam#1607):
    /// the value motion `−∂_ψ Φ`, its β-coupling `−∂_β∂_ψ Φ`, and the curvature
    /// drift `∂_ψ H_Φ`. The engine forms `∂_ψ H_info|_β` from the family's
    /// `exact_newton_joint_psi_terms` (`hessian_psi`), which is `∂_ψ H_joint|_β`
    /// — correct ONLY when `H_info ≡ H_joint`.
    ///
    /// Default `true`: matches the historical contract where the Jeffreys
    /// information IS the joint Newton Hessian and a length-scale ψ reshapes the
    /// design, so `∂_ψ H_info = ∂_ψ H_joint = hessian_psi ≠ 0`.
    ///
    /// A family returns `false` when its Jeffreys information is the pure
    /// LIKELIHOOD Fisher information AND its ψ are penalty/prior hyperparameters
    /// that leave the design (hence the data information) fixed — then
    /// `∂_ψ H_info|_β ≡ 0`, the three explicit-ψ terms vanish identically, and
    /// the `hessian_psi = ∂_ψ(penalty)` the engine would otherwise substitute is
    /// the WRONG perturbation (it is the penalty's, not the information's,
    /// ψ-derivative). The implicit β-mode-response of `Φ` (the operator `H_Φ`
    /// and its `D_β H_Φ[β̇]` drift, which depend on ψ only THROUGH β̂) is
    /// unaffected by this flag and still folded. Spatial-adaptive Charbonnier
    /// (Gaussian-identity, λ/ε penalty hyperparameters) returns `false`.
    fn joint_jeffreys_information_depends_on_psi(&self) -> bool {
        true
    }

    /// `∂_ψ H_info|_β` for a family whose Jeffreys information is NOT the observed joint
    /// Hessian (gam#2922).
    ///
    /// The engine substitutes `hessian_psi`, the ψ-derivative of the observed joint Hessian,
    /// only while [`Self::joint_jeffreys_information_matches_observed_hessian`] holds. A family
    /// whose information is another matrix — the expected Fisher information of a
    /// non-canonical Bernoulli likelihood — and depends on ψ supplies its motion here and in
    /// the companions below, which the explicit-ψ Jeffreys value, β-coupling and curvature
    /// terms read. `Unpublished` refuses those terms for such a family instead of substituting
    /// the observed Hessian's motion.
    fn joint_jeffreys_information_psi_derivative(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &CustomFamilyHyperLayout,
        psi_index: usize,
    ) -> Result<JeffreysInformationMotion<Array2<f64>>, String> {
        assert_states_match_specs(block_states, specs, "Jeffreys information psi derivative");
        assert_hyper_layout_matches_specs(hyper_layout, specs, "Jeffreys information psi derivative");
        assert_psi_index_in_layout(hyper_layout, psi_index, "Jeffreys information psi derivative");
        Ok(JeffreysInformationMotion::Unpublished {
            reason: format!(
                "the family supplies no derivative of its Jeffreys information along hyper axis {psi_index}"
            ),
        })
    }

    /// `{∂_ψ D_β H_info[e_a]|_β}` over every coefficient axis `a`, in axis order: the companion
    /// of [`Self::joint_jeffreys_information_psi_derivative`] in place of
    /// [`Self::exact_newton_joint_psihessian_directional_derivatives_all_beta_axes`].
    /// `Unpublished` refuses the explicit-ψ Jeffreys terms for such a family.
    fn joint_jeffreys_information_psi_derivative_all_axes(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &CustomFamilyHyperLayout,
        psi_index: usize,
    ) -> Result<JeffreysInformationMotion<Vec<Array2<f64>>>, String> {
        assert_states_match_specs(block_states, specs, "Jeffreys information psi drift");
        assert_hyper_layout_matches_specs(hyper_layout, specs, "Jeffreys information psi drift");
        assert_psi_index_in_layout(hyper_layout, psi_index, "Jeffreys information psi drift");
        Ok(JeffreysInformationMotion::Unpublished {
            reason: format!(
                "the family supplies no coefficient-axis derivatives of its Jeffreys information along hyper axis {psi_index}"
            ),
        })
    }

    /// `∂_{ψ_i}∂_{ψ_j} H_info|_β` for a family whose information is NOT the observed joint
    /// Hessian (gam#2922): the explicit ψψ motion the Jeffreys value's second derivative
    /// reads. The engine substitutes `hessian_psi_psi` only while
    /// [`Self::joint_jeffreys_information_matches_observed_hessian`] holds. `Unpublished` refuses
    /// the explicit ψψ Jeffreys terms for such a family.
    fn joint_jeffreys_information_psi_second_derivative(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &CustomFamilyHyperLayout,
        psi_i: usize,
        psi_j: usize,
    ) -> Result<JeffreysInformationMotion<Array2<f64>>, String> {
        assert_states_match_specs(block_states, specs, "Jeffreys information psi second derivative");
        assert_hyper_layout_matches_specs(hyper_layout, specs, "Jeffreys information psi second derivative");
        assert_psi_index_in_layout(hyper_layout, psi_i, "Jeffreys information psi second derivative");
        assert_psi_index_in_layout(hyper_layout, psi_j, "Jeffreys information psi second derivative");
        Ok(JeffreysInformationMotion::Unpublished {
            reason: format!(
                "the family supplies no second derivative of its Jeffreys information along hyper axes {psi_i} and {psi_j}"
            ),
        })
    }

    /// `{∂_{ψ_i}∂_{ψ_j} D_β H_info[e_a]|_β}` over every coefficient axis `a`, for a family whose
    /// information is NOT the observed joint Hessian (gam#2922): what the explicit Jeffreys
    /// curvature's ψ pair reads in place of
    /// [`Self::exact_newton_joint_psisecond_order_hessian_directional_derivative_all_beta_axes`].
    /// `Unpublished` refuses that curvature for such a family.
    fn joint_jeffreys_information_psi_second_derivative_all_axes(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &CustomFamilyHyperLayout,
        psi_i: usize,
        psi_j: usize,
    ) -> Result<JeffreysInformationMotion<Vec<Array2<f64>>>, String> {
        assert_states_match_specs(block_states, specs, "Jeffreys information psi pair drift");
        assert_hyper_layout_matches_specs(hyper_layout, specs, "Jeffreys information psi pair drift");
        assert_psi_index_in_layout(hyper_layout, psi_i, "Jeffreys information psi pair drift");
        assert_psi_index_in_layout(hyper_layout, psi_j, "Jeffreys information psi pair drift");
        Ok(JeffreysInformationMotion::Unpublished {
            reason: format!(
                "the family supplies no coefficient-axis second derivatives of its Jeffreys information along hyper axes {psi_i} and {psi_j}"
            ),
        })
    }

    /// `{∂_ψ D²_β H_info[direction, e_a]|_β}` over every coefficient axis `a`, for a family whose
    /// information is NOT the observed joint Hessian (gam#2922): what the explicit Jeffreys
    /// curvature's ψ completion and β-ψ drift read in place of
    /// [`Self::exact_newton_joint_psihessian_second_directional_derivative_all_beta_axes`].
    /// `Unpublished` refuses that curvature for such a family.
    fn joint_jeffreys_information_psi_directional_second_all_axes(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &CustomFamilyHyperLayout,
        psi_index: usize,
        direction: &Array1<f64>,
    ) -> Result<JeffreysInformationMotion<Vec<Array2<f64>>>, String> {
        assert_states_match_specs(block_states, specs, "Jeffreys information psi second drift");
        assert_hyper_layout_matches_specs(hyper_layout, specs, "Jeffreys information psi second drift");
        assert_psi_index_in_layout(hyper_layout, psi_index, "Jeffreys information psi second drift");
        Ok(JeffreysInformationMotion::Unpublished {
            reason: format!(
                "the family supplies no second coefficient derivatives of its Jeffreys information along hyper axis {psi_index} and a direction of length {}",
                direction.len()
            ),
        })
    }

    /// Whether the coupled-joint inner Newton should engage its self-vanishing
    /// Levenberg–Marquardt damping `μ` on a FULL-RANK-but-ILL-CONDITIONED
    /// penalized Hessian (cond > `COND_NEWTON_SAFETY`), not only on a
    /// rank-deficient one (`nullity > 0`). Default `false` (binary / AFT /
    /// others byte-identical). Survival marginal-slope overrides to `true`
    /// (#808: full-rank but cond ≈ 5.8e6; the self-vanishing μ shapes only the
    /// trajectory, so the converged β is unbiased and the slope target is
    /// preserved). Survival-local by trait override so the shared spectral-range
    /// solver stays byte-identical for every other family — in particular AFT
    /// (`survival_location_scale`), whose intercept-only-scale fits can be
    /// high-cond and which a shared (unconditional) gate would regress (#735/#736).
    fn levenberg_on_ill_conditioning(&self) -> bool {
        false
    }

    /// Whether this family's penalized inner objective `−ℓ(β) + ½βᵀS(λ)β` is
    /// SELF-CONCORDANT in the coefficients, so the coupled-joint inner Newton
    /// may globalize with a self-concordant DAMPED step (`α = 1/(1+λ_N)`,
    /// `λ_N` the Newton decrement) instead of the trust-region ratio search.
    ///
    /// Default `false`: every family keeps the existing trust-region
    /// globalization byte-for-byte. The conditional transformation model
    /// (`transformation_normal`, direct-α chart) overrides to `true`: its
    /// log-density carries the change-of-variables Jacobian `+log h'(y)` with
    /// `h'` AFFINE in β (the direct-α payoff), so `−log h'` is a canonical
    /// self-concordant barrier; the Gaussian log-kernel `−½h²` and the quadratic
    /// penalty are trivially self-concordant. The self-concordant damped step has
    /// the textbook bounded-decrease-then-quadratic guarantee, which the
    /// trust-region metric lacks on the barrier's `1/h'²` curvature — where it
    /// otherwise collapses to a ~1e-6 linear-rate crawl toward the tiny-positive
    /// `h'` interior optimum (gam#979). The endpoint normalizer `−log Z` is
    /// convex but not reliably self-concordant, so it is left to the retained
    /// trust-ratio acceptance gate; the damping keys only on the barrier's
    /// Newton decrement. This flag changes STEP POLICY only — the KKT/curvature
    /// certificates still gate acceptance unchanged.
    fn inner_objective_is_self_concordant(&self) -> bool {
        false
    }

    /// Internal helper: do the outer-REML `_with_specs` defaults trust the
    /// inner-fit's block-diagonal-from-blocks output for this family?
    ///
    /// Trustworthy iff:
    /// - single-block (no cross-block coupling possible), or
    /// - the family has declared its blocks uncoupled in the likelihood
    ///   Hessian (`likelihood_blocks_uncoupled` ⇒ block-diagonal IS exact),
    ///   or
    /// - the family has an explicit joint-Hessian override
    ///   (`has_explicit_joint_hessian` ⇒ what we receive from
    ///   `exact_newton_joint_hessian` is the true coupled Hessian, not the
    ///   block-diagonal default).
    fn outer_default_trustworthy_for_joint_hessian(&self, specs: &[ParameterBlockSpec]) -> bool {
        specs.len() <= 1 || self.likelihood_blocks_uncoupled() || self.has_explicit_joint_hessian()
    }

    /// Optional scale-aware exact joint curvature for the outer REML calculus.
    ///
    /// Families whose exact derivatives can overflow may return a uniformly
    /// rescaled Hessian together with the metadata needed to keep every outer
    /// path consistent:
    ///
    /// - `hessian`: the scale-stabilized unpenalized joint Hessian
    /// - `rho_curvature_scale`: the uniform factor applied to every ρ-driven
    ///   penalty Hessian derivative in H-dependent trace / solve terms
    /// - `hessian_logdet_correction`: the additive correction needed to recover
    ///   `log|H_exact|` from `log|H_scaled|`
    ///
    /// The scale is evaluation-local metadata: callers must use the same
    /// factor for `H`, `dH`, `d²H`, and penalized trace operators within that
    /// evaluation, but they do not differentiate the scale itself.
    ///
    /// Families overriding this must also make
    /// `exact_newton_outer_curvature_directional_derivative[_with_specs]` and
    /// `exact_newton_outer_curvature_second_directional_derivative[_with_specs]`
    /// return derivatives in that same scaled curvature space.
    fn exact_newton_outer_curvature(
        &self,
        block_states: &[ParameterBlockState],
    ) -> Result<Option<ExactNewtonOuterCurvature>, String> {
        assert_blockstates_are_a_point(block_states, "exact Newton outer curvature");
        Ok(None)
    }

    /// Optional first directional derivative matching
    /// `exact_newton_outer_curvature`.
    fn exact_newton_outer_curvature_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        self.exact_newton_joint_hessian_directional_derivative(block_states, d_beta_flat)
    }

    /// Spec-aware variant of `exact_newton_outer_curvature_directional_derivative`.
    fn exact_newton_outer_curvature_directional_derivative_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        // Dropping the specs on the way to the spec-free variant is only sound
        // when they describe the very states being differentiated.
        assert_valid_blockspecs(specs, "exact Newton outer curvature directional derivative");
        assert_states_match_specs(
            block_states,
            specs,
            "exact Newton outer curvature directional derivative",
        );
        self.exact_newton_outer_curvature_directional_derivative(block_states, d_beta_flat)
    }

    /// Optional second directional derivative matching
    /// `exact_newton_outer_curvature`.
    fn exact_newton_outer_curvature_second_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        d_beta_u_flat: &Array1<f64>,
        d_beta_v_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        self.exact_newton_joint_hessiansecond_directional_derivative(
            block_states,
            d_beta_u_flat,
            d_beta_v_flat,
        )
    }

    /// Spec-aware variant of `exact_newton_outer_curvature_second_directional_derivative`.
    fn exact_newton_outer_curvature_second_directional_derivative_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        d_beta_u_flat: &Array1<f64>,
        d_beta_v_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        // Same contract as the first-order sibling: the specs may only be
        // dropped once they are known to describe these states.
        assert_valid_blockspecs(
            specs,
            "exact Newton outer curvature second directional derivative",
        );
        assert_states_match_specs(
            block_states,
            specs,
            "exact Newton outer curvature second directional derivative",
        );
        self.exact_newton_outer_curvature_second_directional_derivative(
            block_states,
            d_beta_u_flat,
            d_beta_v_flat,
        )
    }

    /// Optional spec-aware exact first directional derivative of the joint Hessian.
    ///
    /// This is the spec-aware analogue of
    /// `exact_newton_joint_hessian_directional_derivative`. It returns the
    /// exact joint likelihood-curvature drift
    ///
    ///   D_beta H_L\[u\],
    ///
    /// for a flattened coefficient-space direction `u`. In the profiled
    /// Laplace gradient this appears after solving the exact joint mode
    /// response
    ///
    ///   H u_k = -A_k beta,
    ///   dot H_k = A_k + D_beta H_L\[u_k\].
    ///
    /// Families that can reconstruct the exact joint geometry from `specs`
    /// should override this alongside
    /// `exact_newton_joint_hessian_with_specs`.
    fn exact_newton_joint_hessian_directional_derivative_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        // Same trust dispatch as `exact_newton_joint_hessian_with_specs` —
        // the default `_directional_derivative` and `_from_working_sets`
        // both build a block-diagonal `D_β H[u]`, which silently drops the
        // cross-block `∂²L_ab/∂β_a∂β_b · u_b` rows that drive the outer
        // mode-response correction for coupled families.
        if specs.len() <= 1 || self.likelihood_blocks_uncoupled() {
            match self
                .exact_newton_joint_hessian_directional_derivative(block_states, d_beta_flat)?
            {
                Some(dh) => Ok(Some(dh)),
                None => exact_newton_joint_hessian_directional_derivative_from_working_sets(
                    self,
                    block_states,
                    specs,
                    d_beta_flat,
                ),
            }
        } else if self.has_explicit_joint_hessian()
            || self.joint_hessian_is_structurally_coupled(block_states)?
        {
            // Marked, or structurally detected coupled (see
            // `exact_newton_joint_hessian_with_specs`): the family's own
            // directional derivative is the trusted cross-block `D_β H[u]`.
            self.exact_newton_joint_hessian_directional_derivative(block_states, d_beta_flat)
        } else {
            Ok(None)
        }
    }

    /// Optional spec-aware exact second directional derivative of the joint Hessian.
    ///
    /// This is the spec-aware analogue of
    /// `exact_newton_joint_hessiansecond_directional_derivative`. For
    /// rho/rho outer Hessian entries it supplies the exact joint second-order
    /// likelihood-curvature drift
    ///
    ///   D_beta^2 H_L[u_l, u_k],
    ///
    /// which combines with
    ///
    ///   dot H_k = A_k + D_beta H_L\[u_k\]
    ///
    /// and the second mode response
    ///
    ///   H u_{k,l}
    ///   = -(A_k u_l + A_l u_k + B_{k,l} beta + D_beta H_L\[u_l\] u_k)
    ///
    /// to form
    ///
    ///   ddot H_{k,l}
    ///   = B_{k,l} + D_beta H_L[u_{k,l}] + D_beta^2 H_L[u_l, u_k].
    fn exact_newton_joint_hessian_second_directional_derivative_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        d_beta_u_flat: &Array1<f64>,
        d_betav_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        // Same trust dispatch as the Hessian / first-derivative paths.  The
        // delegated `exact_newton_joint_hessiansecond_directional_derivative`
        // default is block-diagonal-from-blocks, which is silently wrong for
        // outer trace assembly on coupled families.  Unlike the lower-order
        // paths, there is no working-sets fallback — both trusted branches
        // call the same delegate, so a single helper predicate suffices.
        // The marker predicate is supplemented by the marker-free structural
        // probe so an auto-routed coupled family (one that returns a genuinely
        // off-diagonal joint Hessian without setting the explicit marker) is
        // trusted consistently across all three derivative orders.
        if !self.outer_default_trustworthy_for_joint_hessian(specs)
            && !self.joint_hessian_is_structurally_coupled(block_states)?
        {
            return Ok(None);
        }
        self.exact_newton_joint_hessiansecond_directional_derivative(
            block_states,
            d_beta_u_flat,
            d_betav_flat,
        )
    }

    /// Optional joint multi-block outer-hyper surrogate Hessian over the
    /// flattened coefficient vector.
    ///
    /// This hook exists for families whose inner working representation is
    /// block-diagonal/diagonal in `evaluate(...)`, but whose outer profiled
    /// smoothing derivatives are still joint because the fitted mode response
    /// couples blocks. The generic blockwise outer-hyper surrogate only sees
    /// per-block working sets, so it cannot recover missing cross-block
    /// curvature on its own.
    ///
    /// Families that can construct a mathematically valid joint surrogate
    /// `H_L(beta)` for the current realized `specs` may override this and the
    /// two directional derivative hooks below. Generic code then reuses the
    /// same joint rho-calculus as the exact path, but on the family-supplied
    /// surrogate curvature instead of the exact Newton Hessian.
    ///
    /// Default behavior is to reuse the spec-aware exact joint curvature when
    /// the family already provides it. That is the mathematically correct
    /// repair for the old broken multi-block blockwise surrogate path: if the
    /// family knows the full coupled Hessian and its beta-drifts, generic code
    /// should use that joint information instead of pretending per-block
    /// working sets are enough.
    fn joint_outer_hyper_surrogate_hessian_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
    ) -> Result<Option<Array2<f64>>, String> {
        self.exact_newton_joint_hessian_with_specs(block_states, specs)
    }

    /// Optional first beta-directional derivative of the joint surrogate
    /// outer-hyper Hessian.
    fn joint_outer_hyper_surrogate_hessian_directional_derivative_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        self.exact_newton_joint_hessian_directional_derivative_with_specs(
            block_states,
            specs,
            d_beta_flat,
        )
    }

    /// Optional second beta-directional derivative of the joint surrogate
    /// outer-hyper Hessian.
    fn joint_outer_hyper_surrogate_hessian_second_directional_derivative_with_specs(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        d_beta_u_flat: &Array1<f64>,
        d_betav_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        self.exact_newton_joint_hessian_second_directional_derivative_with_specs(
            block_states,
            specs,
            d_beta_u_flat,
            d_betav_flat,
        )
    }

    /// Optional exact directional derivative of diagonal working weights along
    /// a predictor-space direction `d_eta` for `BlockWorkingSet::Diagonal`.
    ///
    /// This callback supplies the `dw` term in
    ///
    ///   D_beta J\[u\] = X^T diag(dw) X
    ///
    /// for diagonal working-set blocks with
    ///
    ///   J = X^T W X + S.
    ///
    /// Default `None` means no exact working-weight directional derivative is
    /// available. Exact REML/LAML derivative paths should not silently replace
    /// this with zero unless the family truly has constant working weights.
    fn diagonalworking_weights_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        block_index: usize,
        d_eta: &Array1<f64>,
    ) -> Result<Option<Array1<f64>>, String> {
        assert_block_local_eta_direction(
            block_states,
            block_index,
            d_eta,
            "diagonal working-weight directional derivative",
        );
        Ok(None)
    }

    /// Optional exact second directional derivative of diagonal working weights.
    ///
    /// This callback supplies the `d²w` term for static-design single-block
    /// generic fallback Hessian drift:
    ///
    ///   D²_beta H_L[u, v] = X^T diag(D²w[D eta_u, D eta_v]) X.
    ///
    /// Families with coefficient-dependent block geometry must use an exact
    /// Newton Hessian path or a joint outer path until second-order geometry
    /// hooks are available; the generic diagonal fallback will reject nonzero
    /// first-order geometry while building `d²H`.
    fn diagonalworking_weights_second_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        block_index: usize,
        d_eta_u: &Array1<f64>,
        d_eta_v: &Array1<f64>,
    ) -> Result<Option<Array1<f64>>, String> {
        assert_block_local_eta_direction(
            block_states,
            block_index,
            d_eta_u,
            "diagonal working-weight second directional derivative (u)",
        );
        assert_block_local_eta_direction(
            block_states,
            block_index,
            d_eta_v,
            "diagonal working-weight second directional derivative (v)",
        );
        Ok(None)
    }

    /// Optional exact first-order joint psi terms over the flattened
    /// coefficient vector.
    ///
    /// Families with coupled exact-joint curvature must provide psi objects in
    /// the same flattened coefficient space used by the existing joint Hessian
    /// hooks:
    ///
    ///   objective_psi = V_psi^explicit,
    ///   score_psi     = g_psi^explicit,
    ///   hessian_psi   = H_psi^explicit.
    ///
    /// Generic code then adds the realized penalty surface, solves
    ///
    ///   beta_i = -H^{-1} g_i,
    ///
    /// forms
    ///
    ///   dot H_i = H_i + D_beta H\[beta_i\],
    ///
    /// and plugs those objects into the unified profiled/Laplace gradient
    ///
    ///   J_i = V_i + 0.5 tr(H^{-1} dot H_i) - 0.5 partial_i log|S(theta)|_+.
    ///
    /// The current block-local exact-Newton psi hooks are not sufficient for a
    /// full joint hyper Hessian on coupled families; joint exact-joint hyper
    /// evaluation must use this flattened-coefficient hook instead.
    ///
    /// This hook and the two below default to what the family's ψ workspace
    /// answers, so a family with a workspace need not write them.
    fn exact_newton_joint_psi_terms(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &CustomFamilyHyperLayout,
        psi_index: usize,
    ) -> Result<Option<ExactNewtonJointPsiTerms>, String> {
        assert_valid_blockspecs(specs, "exact Newton joint psi terms");
        assert_states_match_specs(block_states, specs, "exact Newton joint psi terms");
        assert_hyper_layout_matches_specs(hyper_layout, specs, "exact Newton joint psi terms");
        assert_psi_index_in_layout(hyper_layout, psi_index, "exact Newton joint psi terms");
        match self.exact_newton_joint_psi_workspace(block_states, specs, hyper_layout)? {
            Some(workspace) => workspace.first_order_terms(psi_index),
            None => Ok(None),
        }
    }

    /// Optional exact second-order joint psi terms over the flattened
    /// coefficient vector.
    ///
    /// For two outer coordinates theta_i, theta_j the exact profiled/Laplace
    /// Hessian uses fixed-beta second partials
    ///
    ///   V_{ij}^explicit, g_{ij}^explicit, H_{ij}^explicit.
    ///
    /// For psi/psi blocks this callback returns those explicit family terms in
    /// flattened coefficient coordinates. Generic code adds penalty
    /// contributions and profile/Laplace corrections.
    fn exact_newton_joint_psisecond_order_terms(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &CustomFamilyHyperLayout,
        psi_index_i: usize,
        psi_index_j: usize,
    ) -> Result<Option<ExactNewtonJointPsiSecondOrderTerms>, String> {
        assert_valid_blockspecs(specs, "exact Newton joint psi second-order terms");
        assert_states_match_specs(
            block_states,
            specs,
            "exact Newton joint psi second-order terms",
        );
        assert_hyper_layout_matches_specs(
            hyper_layout,
            specs,
            "exact Newton joint psi second-order terms",
        );
        assert_psi_index_in_layout(
            hyper_layout,
            psi_index_i,
            "exact Newton joint psi second-order terms (i)",
        );
        assert_psi_index_in_layout(
            hyper_layout,
            psi_index_j,
            "exact Newton joint psi second-order terms (j)",
        );
        match self.exact_newton_joint_psi_workspace(block_states, specs, hyper_layout)? {
            Some(workspace) => workspace.second_order_terms(psi_index_i, psi_index_j),
            None => Ok(None),
        }
    }

    /// Optional per-evaluation workspace for exact joint ψ derivatives.
    ///
    /// Families with expensive exact ψ calculus can override this hook to
    /// precompute shared state once per outer evaluation and serve:
    ///
    /// - exact fixed-β ψψ second-order terms, and
    /// - exact mixed β/ψ Hessian drifts `D_β H_ψ[u]`
    ///
    /// from one cached workspace. Generic code falls back to the direct hooks
    /// above when no workspace is provided.
    fn exact_newton_joint_psi_workspace(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &CustomFamilyHyperLayout,
    ) -> Result<Option<Arc<dyn ExactNewtonJointPsiWorkspace>>, String> {
        assert_valid_blockspecs(specs, "exact Newton joint psi workspace");
        assert_states_match_specs(block_states, specs, "exact Newton joint psi workspace");
        assert_hyper_layout_matches_specs(hyper_layout, specs, "exact Newton joint psi workspace");
        Ok(None)
    }

    /// Outer-aware variant of `exact_newton_joint_psi_workspace`.
    ///
    /// Families that consume the optional outer-only stratified row subsample
    /// (`options.outer_score_subsample`) override this method so the workspace
    /// can be constructed with the subsample mask attached. Generic families
    /// can stick with the default implementation, which simply forwards to
    /// the legacy no-options method and ignores the options. This keeps full
    /// backward compatibility with existing implementors while letting the
    /// marginal-slope families thread the subsample down into the cached
    /// per-evaluation ψ calculus.
    fn exact_newton_joint_psi_workspace_with_options(
        &self,
        states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &CustomFamilyHyperLayout,
        options: &BlockwiseFitOptions,
    ) -> Result<Option<Arc<dyn ExactNewtonJointPsiWorkspace>>, String> {
        assert_valid_options(options, "exact Newton joint psi workspace");
        self.exact_newton_joint_psi_workspace(states, specs, hyper_layout)
    }

    /// Whether the family's exact joint ψ workspace should also be built for
    /// first-order ψ terms during outer gradient evaluation.
    ///
    /// Default `false` avoids forcing every family to pay workspace setup cost
    /// on gradient-only outer evaluations. Families with expensive shared state
    /// that is reused by both first- and second-order ψ calculus can opt in.
    fn exact_newton_joint_psi_workspace_for_first_order_terms(&self) -> bool {
        false
    }

    /// Optional mixed beta/psi Hessian drift D_beta H_psi\[u\].
    ///
    /// This is the missing T_i\[u\] object in the full exact joint profiled
    /// Hessian:
    ///
    ///   ddot H_{ij}
    ///   = H_{ij}
    ///     + D_beta H_i\[beta_j\]
    ///     + D_beta H_j\[beta_i\]
    ///     + D_beta H[beta_{ij}]
    ///     + D_beta^2 H[beta_i, beta_j].
    ///
    /// For i = psi_a this hook supplies D_beta H_{psi_a}\[u\].
    ///
    /// This direct hook is dense-only. Families that can keep the drift in an
    /// operator-backed or block-local form should expose it through
    /// `exact_newton_joint_psi_workspace()` instead.
    fn exact_newton_joint_psihessian_directional_derivative(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &CustomFamilyHyperLayout,
        psi_index: usize,
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        let context = "exact Newton joint psi Hessian directional derivative";
        assert_valid_blockspecs(specs, context);
        assert_states_match_specs(block_states, specs, context);
        assert_hyper_layout_matches_specs(hyper_layout, specs, context);
        assert_psi_index_in_layout(hyper_layout, psi_index, context);
        // `u` is flattened over every block, not block-local.
        assert_eq!(
            d_beta_flat.len(),
            block_states.iter().map(|s| s.beta.len()).sum::<usize>(),
            "{context}: direction is not in the joint coefficient space"
        );
        assert!(
            d_beta_flat.iter().all(|v| !v.is_nan()),
            "{context}: NaN entry in the joint coefficient direction"
        );
        let Some(workspace) =
            self.exact_newton_joint_psi_workspace(block_states, specs, hyper_layout)?
        else {
            return Ok(None);
        };
        let drift = workspace.hessian_directional_derivative(psi_index, d_beta_flat)?;
        Ok(drift.map(|drift| match drift {
            DriftDerivResult::Dense(matrix) => matrix,
            DriftDerivResult::Operator(operator) => operator.to_dense(),
        }))
    }

    /// [`Self::exact_newton_joint_psihessian_directional_derivative`] along
    /// EVERY joint coefficient axis at one ψ axis, `p` matrices in axis order.
    ///
    /// The ψ-hyper build's Firth branch needs all of them, and materializing
    /// each with its own row sweep cost `3p` sweeps per ψ axis (gam#979: 58 s
    /// per gradient on the rigid marginal-slope arm at n=4800, p=89). A family
    /// whose row kernels are linear in the direction can build the whole set
    /// from one sweep; this default is the per-axis loop, so a family without
    /// that sweep answers exactly what it answered before, and `None` on any
    /// axis is `None` for the set.
    fn exact_newton_joint_psihessian_directional_derivatives_all_beta_axes(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &CustomFamilyHyperLayout,
        psi_index: usize,
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        let total: usize = block_states.iter().map(|state| state.beta.len()).sum();
        let mut axes = Vec::with_capacity(total);
        for axis in 0..total {
            let mut direction = Array1::<f64>::zeros(total);
            direction[axis] = 1.0;
            match self.exact_newton_joint_psihessian_directional_derivative(
                block_states,
                specs,
                hyper_layout,
                psi_index,
                &direction,
            )? {
                Some(matrix) => axes.push(matrix),
                None => return Ok(None),
            }
        }
        Ok(Some(axes))
    }

    /// Third information derivatives {D_beta_axis D_beta_direction D_psi H}.
    /// Required for the mixed coefficient/design derivative of Jeffreys curvature.
    fn exact_newton_joint_psihessian_second_directional_derivative_all_beta_axes(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &CustomFamilyHyperLayout,
        psi_index: usize,
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        let context = "second beta derivative of joint psi information";
        assert_valid_blockspecs(specs, context);
        assert_states_match_specs(block_states, specs, context);
        assert_hyper_layout_matches_specs(hyper_layout, specs, context);
        assert_psi_index_in_layout(hyper_layout, psi_index, context);
        assert_eq!(d_beta_flat.len(), block_states.iter().map(|state| state.beta.len()).sum::<usize>(), "{context}: joint direction width");
        assert!(d_beta_flat.iter().all(|value| value.is_finite()), "{context}: non-finite direction");
        Ok(None)
    }

    /// Third information derivatives {D_beta_axis D_psi_i D_psi_j H}.
    /// None declares unavailable curvature; it does not declare zero.
    fn exact_newton_joint_psisecond_order_hessian_directional_derivative_all_beta_axes(
        &self,
        block_states: &[ParameterBlockState],
        specs: &[ParameterBlockSpec],
        hyper_layout: &CustomFamilyHyperLayout,
        psi_i: usize,
        psi_j: usize,
    ) -> Result<Option<Vec<Array2<f64>>>, String> {
        let context = "beta derivative of joint psi-pair information";
        assert_valid_blockspecs(specs, context);
        assert_states_match_specs(block_states, specs, context);
        assert_hyper_layout_matches_specs(hyper_layout, specs, context);
        assert_psi_index_in_layout(hyper_layout, psi_i, context);
        assert_psi_index_in_layout(hyper_layout, psi_j, context);
        Ok(None)
    }

    /// How the penalized Hessian's log-determinant and its derivatives
    /// should handle eigenvalues below the numerical-stability floor.
    ///
    /// See [`PseudoLogdetMode`].  Default: `Smooth`, the stable choice for
    /// full-rank Hessians.  Families whose model structure carries a
    /// numerical null-space direction — e.g. multi-block GAMLSS wiggle
    /// models where `q = q_0 + B(q_0)^⊤ β_w` is not identified from a
    /// threshold shift — should override to `HardPseudo` so the null
    /// direction drops out of both the REML cost and its gradient
    /// consistently, rather than leaking a spurious first-order
    /// contribution through the eigensolver's arbitrary choice of basis
    /// inside the null space.
    fn pseudo_logdet_mode(&self) -> PseudoLogdetMode {
        PseudoLogdetMode::Smooth
    }
}
