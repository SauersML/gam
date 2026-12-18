use super::*;

/// Result of the unified REML/LAML evaluation.
#[derive(Debug)]
pub struct RemlLamlResult {
    /// The REML/LAML objective value (to be minimized).
    pub cost: f64,
    /// The parts of `cost`, so that each part of the gradient can be compared with the derivative
    /// of its own scalar.
    pub criterion_components: RemlCriterionComponents,
    /// `½ rᵀH⁻¹r` of the inner residual `r = ∇_β L(β̂, ρ)` at this `ρ`: to first order what the
    /// criterion can still lose to the inner solve. The outer search shrinks its trust radius when
    /// this exceeds `TRUST_ENERGY_FACTOR × |predicted_decrease|`.
    ///
    /// `None` where no solve against the full `H` gave it, as on the projected paths.
    pub ift_residual_energy: Option<f64>,
    /// The Newton step `w = H⁻¹ r` of the inner solve. The next outer iteration starts at `β̂ + w`,
    /// one step nearer, with the factorization already paid for. `None` as above and for a
    /// value-only evaluation.
    pub inner_polish_step: Option<Array1<f64>>,
    /// Gradient ∂V/∂ρ (present if mode ≥ ValueAndGradient).
    pub gradient: Option<Array1<f64>>,
    /// Outer Hessian ∂²V/∂ρ² (present if mode = ValueGradientHessian).
    pub hessian: Option<Array2<f64>>,
    /// Extended-coordinate mode responses, one `K · g_j` vector per column,
    /// when extended derivative coordinates required them.
    pub ext_mode_response_cols: Option<Array2<f64>>,
    /// The inner mode's fold record along its softest direction ([`InnerModeFold`], gam#2765,
    /// gam#3173) of an evaluation that validated. A refused one carries the same record through
    /// [`RemlLamlError::InnerModeFold`]. It is needed here too: a mode is admitted because its
    /// curvature is resolved, and may still sit so close to the saddle bounding its basin that
    /// another basin is within one solve. `None` when the mode response names no span to grade.
    pub inner_mode_fold: Option<InnerModeFold>,
    /// Why there is no outer Hessian: `Some` exactly when `hessian` is `None`.
    pub hessian_absence: Option<OuterHessianAbsence>,
}

/// Why a [`RemlLamlResult`] carries no outer Hessian.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OuterHessianAbsence {
    /// The evaluation mode did not ask for one. Nothing is wrong and nothing
    /// was attempted.
    NotRequested,
    /// The envelope check suppressed this evaluation's derivatives, so no Hessian was assembled at
    /// a point whose gradient is no descent direction. An event of this trial, not a property of
    /// the model.
    EnvelopeSuppressed,
}

impl RemlLamlResult {
    /// The outer gradient an evaluation in `mode` hands its caller.
    ///
    /// `gradient` is `None` for a value-only evaluation, whose caller never reads the slot and gets
    /// zeros of length `dim`, and where the envelope check suppressed an invalid descent direction.
    /// There zeros would say that the point is stationary, and once did (#979). That evaluation is
    /// refused, so the outer search retreats from the trial or rejects the seed.
    pub fn gradient_for_mode(&mut self, mode: EvalMode, dim: usize) -> Result<Array1<f64>, String> {
        match (self.gradient.take(), mode) {
            (Some(gradient), _) => Ok(gradient),
            (None, EvalMode::ValueOnly) => Ok(Array1::zeros(dim)),
            (None, mode) => Err(format!(
                "the {mode:?} evaluation has no outer gradient: the envelope-gradient tripwire \
                 suppressed it at this point, so the trial is refused instead of being handed to \
                 the outer optimizer as a zero gradient"
            )),
        }
    }
}

/// The Laplace record of an inner mode along its softest direction (gam#2765, gam#979).
///
/// The criterion's normalizer is the Gaussian integral of the quadratic model of the inner
/// objective `f` about its mode. Along the softest eigenpair `(σ, v)` of the operator the mode
/// response inverts, `f(β̂ + s·v) = f̂ + ½σs² + (t₃/6)s³ + (t₄/24)s⁴ + …`, and the one-dimensional
/// Laplace series is `log ∫ e^{−f} ds = −f̂ + ½log(2π/σ) + c + O(c²)` with leading correction
/// `c = 5t₃²/(24σ³) − t₄/(8σ²)`.
///
/// The one refusal is the rounding band: at or below the span spectrum's band `σ` is not resolved
/// from zero, the normalizer has no curvature to integrate, and the trial point is refused before
/// anything is priced. The cubic share `5t₃²/(24σ³)` is a record and never a refusal: it can't tell
/// a mode that folds along the search path (`σ → 0`) from a well-conditioned mode with a large
/// third derivative.
///
/// `t₃ = vᵀ D_β M[v] v` prices the complete operator the mode response inverts: the drift of the
/// log-determinant operator ([`HessianDerivativeProvider::first`]) plus the
/// motion of the stationarity operator's difference from it
/// ([`ModeResponseMotion`]). Where the difference moves without its derivatives the record says
/// so ([`CompletionShare::NotSupplied`]). The quartic share is not priced.
///
/// The softest eigenpair alone describes one direction: a stiffer one with a much larger `t₃`, and
/// mixed third derivatives, also enter the multivariate correction. Every quantity is un-scaled by
/// the operator's uniform curvature scale, and the share doesn't change when `v` is rescaled, so
/// the record describes the objective.
#[derive(Clone, Debug)]
pub struct InnerModeFold {
    /// The softest eigenvalue `σ` on the span the mode response inverts, un-scaled.
    pub sigma: f64,
    /// The span spectrum's rounding band, un-scaled.
    pub rounding_band: f64,
    /// The unit softest eigenvector `v` of that span, in the coefficient frame the operator acts
    /// on. It is the direction every other field is measured ALONG, and the direction a start past
    /// the saddle is displaced in ([`InnerModeFold::saddle_crossing_displacement`]).
    pub softest_direction: Array1<f64>,
    /// `t₃ = vᵀ D_β M[v] v` along the softest eigenvector, un-scaled; `None` when the rounding band
    /// refused before it was priced, or when the grading priced no record (the unified evaluator's
    /// verdict reads `σ` alone, #979).
    pub third_derivative: Option<f64>,
    /// The cubic share `5t₃²/(24σ³)` of the Laplace series' leading correction, priced with `t₃`.
    pub cubic_correction: Option<f64>,
    /// Whether `t₃` carries the stationarity difference's motion, priced with `t₃`.
    pub completion: Option<CompletionShare>,
}

/// Whether a fold record's `t₃` carries the motion of the stationarity operator's difference from
/// the log-determinant operator (gam#2765).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompletionShare {
    /// `t₃` prices the complete operator: the difference is constant, or its motion was priced.
    Priced,
    /// The difference moves but the provider supplies no derivative of it, so `t₃` is the
    /// log-determinant operator's share alone.
    NotSupplied,
}

impl InnerModeFold {
    /// Whether the Laplace series' leading correction along the softest direction is below the
    /// term it corrects.
    pub fn is_valid(&self) -> bool {
        self.sigma > self.rounding_band
    }

    /// Whether the Laplace series' leading correction along `v` is not below the term it corrects:
    /// the cubic share `5t₃²/(24σ³)` at or above one (gam#3173).
    ///
    /// The share equals `5/(36·ΔF)` for the barrier `ΔF = (2/3)σ³/t₃²` the cubic model puts between
    /// this minimum and the saddle beyond it, so the condition reads "the barrier is below `5/36`
    /// in log-likelihood units". It says where looking for another basin is worth one solve and is
    /// never a refusal, see [`InnerModeFold`]. `false` where `t₃` was not priced.
    pub fn barrier_is_below_its_own_correction(&self) -> bool {
        self.cubic_correction.is_some_and(|share| share >= 1.0)
    }

    /// The displacement from this mode that lands past the saddle bounding its basin along `v`,
    /// `2s*·v` with `s* = −2σ/t₃` (gam#3173).
    ///
    /// The cubic model along `v` is `f(β̂ + s·v) ≈ f̂ + ½σs² + t₃s³/6`, whose other stationary
    /// point is the saddle at `s* = −2σ/t₃`. Twice that overshoots it, so an inner solve started
    /// there descends into the neighbouring basin where one exists and returns to this mode where
    /// it does not: at a saddle-node fold the vanishing minimum and the saddle coincide, and the
    /// mountain-pass inequality then puts the rival basin below this one. `σ` and `t₃` are both
    /// un-scaled by the operator's curvature scale, so their ratio is scale-free and the
    /// displacement is in coefficient units.
    ///
    /// `None` when `t₃` was not priced, or is zero or not finite: a vanishing cubic term puts the
    /// saddle at infinity, which names no crossing.
    pub fn saddle_crossing_displacement(&self) -> Option<Array1<f64>> {
        let third = self.third_derivative?;
        if !third.is_finite() || third == 0.0 || !self.sigma.is_finite() {
            return None;
        }
        let step = -4.0 * self.sigma / third;
        step.is_finite().then(|| &self.softest_direction * step)
    }
}

impl std::fmt::Display for InnerModeFold {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match (self.third_derivative, self.cubic_correction, self.completion) {
            (Some(third), Some(correction), Some(completion)) => write!(
                f,
                "the inner mode's softest curvature is {:.3e} (rounding band {:.3e}) with third \
                 directional derivative {third:.3e} (completion {completion:?}), recording a \
                 cubic share of {correction:.3e} of the Laplace series' leading correction; the \
                 quartic share is not priced (gam#2765, gam#979)",
                self.sigma, self.rounding_band,
            ),
            _ if self.is_valid() => write!(
                f,
                "the inner mode's softest curvature is {:.3e}, resolved above its rounding band \
                 {:.3e}; its Laplace series' third-order share was not priced (gam#2765, gam#979)",
                self.sigma, self.rounding_band,
            ),
            _ => write!(
                f,
                "the inner mode's softest curvature {:.3e} is at or below its rounding band \
                 {:.3e}, so the Laplace normalizer has no resolved curvature to integrate \
                 (gam#2765, gam#979)",
                self.sigma, self.rounding_band,
            ),
        }
    }
}

/// Why the unified evaluator published no evaluation (gam#2765).
#[derive(Clone, Debug)]
pub enum RemlLamlError {
    /// The inner mode is at a fold: its Laplace normalizer approximates no integral, so the trial
    /// point is refused, with no value or derivative standing in for one.
    InnerModeFold(InnerModeFold),
    /// The constrained Laplace term could not be formed at this trial point (gam#2765), so it
    /// is refused with no value or derivative standing in for one.
    ConeNormalizer(crate::constrained_posterior::ConeLaplaceRefusal),
    /// Any other failure, with its diagnostic.
    Failed(String),
}

impl std::fmt::Display for RemlLamlError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InnerModeFold(fold) => write!(f, "{fold}"),
            Self::ConeNormalizer(refusal) => write!(f, "{refusal}"),
            Self::Failed(reason) => f.write_str(reason),
        }
    }
}

impl From<String> for RemlLamlError {
    fn from(reason: String) -> Self {
        Self::Failed(reason)
    }
}

impl From<RemlError> for RemlLamlError {
    fn from(error: RemlError) -> Self {
        Self::Failed(error.into())
    }
}

/// Four parts of the criterion, which add up to [`RemlLamlResult::cost`]. `fixed_beta` holds all
/// but the two determinants and the correction for the accepted inner mode: also priors, Firth,
/// Tierney–Kadane and sampled blocks.
#[derive(Clone, Copy, Debug)]
pub struct RemlCriterionComponents {
    pub fixed_beta: f64,
    pub logdet_h: f64,
    pub logdet_s: f64,
    pub kkt: f64,
}

impl RemlCriterionComponents {
    pub fn parts(&self) -> [f64; 4] {
        [self.fixed_beta, self.logdet_h, self.logdet_s, self.kkt]
    }
}

// ═══════════════════════════════════════════════════════════════════════════
//  Soft floor for penalized deviance (Gaussian profiled scale)
// ═══════════════════════════════════════════════════════════════════════════

// Canonical definitions live in estimate.rs; re-use them here.

/// Residual degrees of freedom `ν = n − M_p` of the profiled Gaussian scale: `n` observations of
/// positive weight less the `M_p = p − rank(S_λ)` unpenalized coefficient directions.
///
/// The scale `φ̂ = D_p/ν` and the term `(ν/2)·log(2πφ̂)` do not exist at `ν ≤ 0`, where those
/// directions use up the observations, so this refuses. `ν` is a whole number: a clamp to a small
/// positive one would put a criterion without data where there is none (#2669).
pub(crate) fn profiled_gaussian_residual_dof(
    n_observations: usize,
    nullspace_dim: f64,
) -> Result<f64, String> {
    let dof = n_observations as f64 - nullspace_dim;
    if dof > 0.0 {
        Ok(dof)
    } else {
        Err(format!(
            "profiled Gaussian residual degrees of freedom must be positive; got \
             n({n_observations}) − M_p({nullspace_dim}) = {dof}. Every unpenalized \
             coefficient direction consumes one observation, so this design leaves \
             nothing to estimate the Gaussian scale from: penalize the offending \
             directions or drop them."
        ))
    }
}

/// The profiled Gaussian scale `φ̂ = D_p/ν` at an inner mode, with the pieces the criterion's
/// value and derivatives read.
///
/// `D_p = −2ℓ(β̂) + β̂ᵀS_λβ̂` is the penalized deviance, floored smoothly at
/// its own rounding ([`crate::estimate::smooth_floor_dp`]), and `ν = n − M_p` is the
/// residual degrees of freedom the scale is estimated from.
pub(crate) struct ProfiledGaussianScale {
    /// The floored `D_p` and the floor's first and second derivatives in the raw deviance.
    pub(crate) deviance: f64,
    pub(crate) deviance_gradient: f64,
    pub(crate) deviance_curvature: f64,
    /// `ν = n − M_p`.
    pub(crate) residual_dof: f64,
    /// `φ̂ = D_p/ν`.
    pub(crate) scale: f64,
}

/// The criterion reads the scale through `D_p/(2φ̂) + ½ν log φ̂`.
impl ProfiledGaussianScale {
    /// Its rate along a coordinate whose fixed-β cost rate is `cost_rate = ½Ḋ_raw`.
    pub(crate) fn data_fit_rate(&self, cost_rate: f64) -> f64 {
        self.deviance_gradient * cost_rate / self.scale
    }

    /// Its second derivative along two such coordinates, with `second_cost_rate = ½D̈_raw` along
    /// the moving mode. It is also `½ν·∂(φ̂̇_i/φ̂)/∂θ_j`, which the constrained Laplace term reads
    /// (gam#3234).
    pub(crate) fn data_fit_second_rate(
        &self,
        rate_i: f64,
        rate_j: f64,
        second_cost_rate: f64,
    ) -> f64 {
        let (phi, nu, slope) = (self.scale, self.residual_dof, self.deviance_gradient);
        slope * second_cost_rate / phi
            + 2.0 * (self.deviance_curvature * nu * phi - slope * slope) * rate_i * rate_j
                / (nu * phi * phi)
    }
}

/// The profiled Gaussian scale at an inner mode, from the four quantities it is a function of.
///
/// The criterion reads it in [`reml_laml_evaluate`], and the constrained Laplace term prices its
/// integral with it on the posterior precision `H/φ̂` (gam#2765). With two rules the term's
/// gradient would not be the derivative of the criterion's value.
pub(crate) fn profiled_gaussian_scale(
    log_likelihood: f64,
    penalty_quadratic: f64,
    n_observations: usize,
    nullspace_dim: f64,
    deviance_floor_scale: f64,
) -> Result<ProfiledGaussianScale, String> {
    // `penalty_quadratic` is the FULL `β̂ᵀSλβ̂`; the criterion halves it itself.
    let raw_deviance = -2.0 * log_likelihood + penalty_quadratic;
    let (deviance, deviance_gradient, deviance_curvature) =
        crate::estimate::smooth_floor_dp(raw_deviance, deviance_floor_scale);
    let residual_dof = profiled_gaussian_residual_dof(n_observations, nullspace_dim)?;
    Ok(ProfiledGaussianScale {
        deviance,
        deviance_gradient,
        deviance_curvature,
        residual_dof,
        scale: deviance / residual_dof,
    })
}

/// `s · λ_k`, the coefficient of the drift `∂H_op/∂ρ_k = s · λ_k · S_k` under the curvature scale
/// `s` of [`InnerSolution::rho_curvature_scale`].
///
/// Whoever sets `s ≠ 1` also sets `hessian_logdet_correction = −p · log(s)`. It takes the
/// `p · log(s)` out of `log|H_op|`, so the cost is that of the unscaled `log|H|`, whose derivative
/// is the trace `tr(H_op⁻¹ · s·λ_k·S_k) = tr(H⁻¹ · λ_k S_k)`. Without it cost and gradient disagree
/// by the factor `s` (#200).
#[inline]
pub(crate) fn rho_curvature_lambda(solution: &InnerSolution<'_>, lambda: f64) -> f64 {
    solution.rho_curvature_scale * lambda
}

pub(crate) fn penalty_coord_to_operator(
    coord: PenaltyCoordinate,
    scale: f64,
) -> Arc<dyn HyperOperator> {
    use gam_linalg::faer_ndarray::{fast_ab, fast_ata, fast_atb};
    use ndarray::s;

    struct OwnedPenaltyHyperOperator {
        pub(crate) coord: PenaltyCoordinate,
        pub(crate) scale: f64,
    }

    impl HyperOperator for OwnedPenaltyHyperOperator {
        fn dim(&self) -> usize {
            self.coord.dim()
        }

        fn mul_vec(&self, v: &Array1<f64>) -> Array1<f64> {
            let mut out = Array1::<f64>::zeros(v.len());
            self.mul_vec_into(v.view(), out.view_mut());
            out
        }

        fn as_any(&self) -> &(dyn std::any::Any + 'static) {
            self
        }

        fn mul_vec_view(&self, v: ArrayView1<'_, f64>) -> Array1<f64> {
            let mut out = Array1::<f64>::zeros(v.len());
            self.mul_vec_into(v, out.view_mut());
            out
        }

        fn mul_vec_into(&self, v: ArrayView1<'_, f64>, out: ArrayViewMut1<'_, f64>) {
            self.coord.apply_penalty_view_into(v, self.scale, out);
        }

        fn scaled_add_mul_vec(
            &self,
            v: ArrayView1<'_, f64>,
            scale: f64,
            out: ArrayViewMut1<'_, f64>,
        ) {
            if scale == 0.0 {
                return;
            }
            self.coord
                .scaled_add_penalty_view(v, scale * self.scale, out);
        }

        // Two products with the root instead of two per column of the factor.
        fn mul_mat(&self, factor: &Array2<f64>) -> Array2<f64> {
            let (root, start, end) = self.root_block();
            let root_factor = fast_ab(root, &factor.slice(s![start..end, ..]));
            let mut out = Array2::<f64>::zeros(factor.dim());
            let mut block = out.slice_mut(s![start..end, ..]);
            block.assign(&fast_atb(root, &root_factor));
            block *= self.scale;
            out
        }

        fn trace_projected_factor(&self, factor: &Array2<f64>) -> f64 {
            let (root, start, end) = self.root_block();
            let root_factor = fast_ab(root, &factor.slice(s![start..end, ..]));
            self.scale * root_factor.iter().map(|&value| value * value).sum::<f64>()
        }

        fn projected_matrix(&self, factor: &Array2<f64>) -> Array2<f64> {
            let (root, start, end) = self.root_block();
            let root_factor = fast_ab(root, &factor.slice(s![start..end, ..]));
            let mut projected = fast_ata(&root_factor);
            projected *= self.scale;
            projected
        }

        fn to_dense(&self) -> Array2<f64> {
            self.coord.scaled_dense_matrix(self.scale)
        }

        fn is_implicit(&self) -> bool {
            false
        }
    }

    impl OwnedPenaltyHyperOperator {
        fn root_block(&self) -> (&Array2<f64>, usize, usize) {
            self.coord
                .block_local_root()
                .expect("every penalty coordinate carries its root in a block chart")
        }
    }

    Arc::new(OwnedPenaltyHyperOperator { coord, scale })
}

pub(crate) fn penalty_total_drift_result(
    coord: &PenaltyCoordinate,
    scale: f64,
    correction: Option<&DriftDerivResult>,
) -> DriftDerivResult {
    match correction {
        Some(DriftDerivResult::Dense(corr)) => {
            if coord.uses_operator_fast_path() {
                DriftDerivResult::Operator(Arc::new(CompositeHyperOperator {
                    dense: Some(corr.clone()),
                    operators: vec![penalty_coord_to_operator(coord.clone(), scale)],
                    dim_hint: coord.dim(),
                }))
            } else {
                let mut dense = coord.scaled_dense_matrix(scale);
                dense += corr;
                DriftDerivResult::Dense(dense)
            }
        }
        Some(DriftDerivResult::Operator(corr_op)) => {
            DriftDerivResult::Operator(Arc::new(CompositeHyperOperator {
                dense: if coord.uses_operator_fast_path() {
                    None
                } else {
                    Some(coord.scaled_dense_matrix(scale))
                },
                operators: {
                    let mut ops = vec![Arc::clone(corr_op)];
                    if coord.uses_operator_fast_path() {
                        ops.push(penalty_coord_to_operator(coord.clone(), scale));
                    }
                    ops
                },
                dim_hint: coord.dim(),
            }))
        }
        None => {
            if coord.uses_operator_fast_path() {
                DriftDerivResult::Operator(Arc::new(CompositeHyperOperator {
                    dense: None,
                    operators: vec![penalty_coord_to_operator(coord.clone(), scale)],
                    dim_hint: coord.dim(),
                }))
            } else {
                DriftDerivResult::Dense(coord.scaled_dense_matrix(scale))
            }
        }
    }
}

pub(crate) fn hyper_coord_drift_operators(drift: &HyperCoordDrift) -> Vec<Arc<dyn HyperOperator>> {
    let mut operators: Vec<Arc<dyn HyperOperator>> = Vec::new();
    if let Some(block_local) = drift.block_local.as_ref() {
        operators.push(Arc::new(block_local.clone()));
    }
    if let Some(operator) = drift.operator.as_ref() {
        operators.push(Arc::clone(operator));
    }
    operators
}

/// `∂H/∂θ|_β` of an extended coordinate plus its β̂-motion `correction`.
pub(crate) fn hyper_coord_total_drift_result(
    drift: &HyperCoordDrift,
    correction: Option<&DriftDerivResult>,
    dim_hint: usize,
) -> DriftDerivResult {
    let mut dense = drift.dense.clone();
    let mut operators = hyper_coord_drift_operators(drift);
    match correction {
        Some(DriftDerivResult::Dense(matrix)) => match dense.as_mut() {
            Some(existing) => *existing += matrix,
            None => dense = Some(matrix.clone()),
        },
        Some(DriftDerivResult::Operator(operator)) => operators.push(Arc::clone(operator)),
        None => {}
    }
    match (dense, operators.len()) {
        (dense, 0) => DriftDerivResult::Dense(
            dense.unwrap_or_else(|| Array2::<f64>::zeros((dim_hint, dim_hint))),
        ),
        (None, 1) => DriftDerivResult::Operator(operators.remove(0)),
        (dense, _) => DriftDerivResult::Operator(Arc::new(CompositeHyperOperator {
            dense,
            operators,
            dim_hint,
        })),
    }
}

// ════ The tangent space of an active constraint face

/// Authoritative coefficient geometry of a non-empty active constraint face.
#[derive(Debug)]
pub enum ActiveConstraintTangentGeometry {
    /// The active rows span coefficient space, so the mode is fully pinned.
    FullyPinned,
    /// Orthonormal basis `Z` for the non-empty tangent `null(A_act)`.
    Tangent(Array2<f64>),
}

/// The rows of a non-empty active block at unit length, and the lengths divided out.
///
/// Feasibility, the working face and every KKT gate are stated in the scaled slack
/// `(a·beta-b)/‖a‖`, so rank and tangent may not depend on the length of a row either: long rows
/// would hide short independent ones, and the direction would leave the solver's face. A zero or
/// non-finite row keeps a unit norm, and the caller's own check reports it.
fn normalize_active_face_rows(a_act: &Array2<f64>) -> (Array2<f64>, Array1<f64>) {
    let mut normalized = a_act.clone();
    let mut row_norms = Array1::<f64>::ones(a_act.nrows());
    for (index, mut row) in normalized.rows_mut().into_iter().enumerate() {
        let norm = row.dot(&row).sqrt();
        if norm.is_finite() && norm > 0.0 {
            row /= norm;
            row_norms[index] = norm;
        }
    }
    (normalized, row_norms)
}

/// Rank and tangent of a normalized active block, from a factorization the caller has already. The
/// rank, the tangent and the particular solution of a face must come from one factorization, or
/// they can disagree (gam#2600).
fn tangent_from_row_factorization(
    normalized: &Array2<f64>,
    singular: &Array1<f64>,
    vt: &Array2<f64>,
) -> Result<(usize, ActiveConstraintTangentGeometry), String> {
    let p = normalized.ncols();
    // The row rank is read at the SVD's own rounding band `max(rows, p)·ε·σ_max`
    // (`resolved_singular_band`), with no extra factor: a singular value above it is
    // resolved by the factorization that produced it (#2469).
    let rank = gam_linalg::roundoff::resolved_singular_count(singular, normalized.nrows(), p, 0.0);
    if rank == 0 {
        return Err("non-empty active constraint block has zero numerical row rank".to_string());
    }
    if rank == p {
        return Ok((rank, ActiveConstraintTangentGeometry::FullyPinned));
    }

    // The orthonormal complement of the leading `rank` right singular vectors.
    // Pivoted Gram–Schmidt on the coordinate axes always takes the longest
    // remaining residual, whose squared norm is at least `(p − rank − j)/p`
    // after `j` columns, so no cutoff on residual length is needed (#2469).
    let null_count = p - rank;
    let z = crate::active_set::null_space_complement(vt, rank).ok_or_else(|| {
        format!(
            "active constraint tangent complement construction produced no {null_count}-column basis \
             for row rank {rank} over {} right singular vectors",
            vt.nrows()
        )
    })?;

    // Optimizer and criterion both use this tangent: refuse one that does not stay on the face.
    for row in normalized.rows() {
        let row_norm = row.dot(&row).sqrt();
        if row_norm == 0.0 {
            continue;
        }
        for tangent in z.columns() {
            let relative_leakage = row.dot(&tangent).abs() / row_norm;
            if relative_leakage > crate::active_set::ACTIVE_SET_WORKING_FACE_TOL {
                return Err(format!(
                    "active constraint tangent leaks through its working face: relative leakage {relative_leakage:.3e}"
                ));
            }
        }
    }
    Ok((rank, ActiveConstraintTangentGeometry::Tangent(z)))
}

/// The tangent of a non-empty active face.
///
/// The inner determinant and the outer evaluator share it, so that value and derivatives live in
/// one coefficient space. A non-empty block of rank zero is invalid evidence of an active set and
/// does not mean "unconstrained".
pub fn active_constraint_tangent_geometry(
    a_act: &Array2<f64>,
) -> Result<ActiveConstraintTangentGeometry, String> {
    if a_act.nrows() == 0 {
        return Err("active constraint tangent geometry requires at least one row".to_string());
    }
    let p = a_act.ncols();
    if p == 0 {
        return Ok(ActiveConstraintTangentGeometry::FullyPinned);
    }
    let (normalized, _row_norms) = normalize_active_face_rows(a_act);

    // Factor the rows themselves: `A_actᵀ A_act` squares their condition number and can lose an
    // independent row near machine precision. The tangent then leaks along a constraint's normal,
    // the next point falls off the face, and the whole active set is lost.
    //
    // The left singular vectors are only needed for a particular solution, see
    // `active_constraint_face_geometry`.
    let (_u, singular, vt) = normalized
        .svd(false, true)
        .map_err(|error| format!("active constraint tangent SVD failed: {error}"))?;
    let vt = vt.ok_or_else(|| "active constraint tangent SVD omitted Vᵀ".to_string())?;
    tangent_from_row_factorization(&normalized, &singular, &vt).map(|(_rank, geometry)| geometry)
}

/// Minimum-norm particular solution of an active face's affine system,
/// together with the residual the numerically null directions leave behind.
pub struct ParticularFaceSolution {
    /// The step `δ` of least Euclidean norm over the numerically identified
    /// row space, satisfying `A δ = rhs` up to `residual_inf`.
    pub delta: Array1<f64>,
    /// `‖A δ − rhs‖∞`, in scaled-slack units — the same units feasibility,
    /// working-face membership and every active-set gate are stated in.
    pub residual_inf: f64,
    /// The largest residual that rounding leaves on a consistent face. Above it the equalities
    /// contradict each other.
    pub residual_tolerance: f64,
}

/// Rank-revealing affine geometry of a non-empty active constraint face.
///
/// A solve on the face needs its numerical row rank, an orthonormal basis of `null(A)` and a
/// particular solution of `A δ = rhs`. All three come from one factorization of the row-normalized
/// block, because three factorizations let one face be full rank and singular at once (gam#2600).
/// The trust metric takes no part: it selects which solution of an underdetermined face is the
/// smallest, a projection the caller applies afterwards, and must not decide whether the face has a
/// solution.
#[derive(Debug)]
pub struct ActiveConstraintFaceGeometry {
    rank: usize,
    tangent: ActiveConstraintTangentGeometry,
    normalized: Array2<f64>,
    row_norms: Array1<f64>,
    left: Array2<f64>,
    singular: Array1<f64>,
    right_transposed: Array2<f64>,
}

impl ActiveConstraintFaceGeometry {
    /// Numerical row rank of the row-normalized face.
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// Smallest singular value retained by the rank decision. `0.0` for an
    /// empty rank, which `active_constraint_face_geometry` already refuses.
    pub fn smallest_retained_singular_value(&self) -> f64 {
        if self.rank == 0 {
            0.0
        } else {
            self.singular[self.rank - 1]
        }
    }

    /// Tangent geometry of the face, decided by the same rank rule.
    pub fn tangent(&self) -> &ActiveConstraintTangentGeometry {
        &self.tangent
    }

    /// The shortest solution of `A δ = rhs` over the resolved row space.
    ///
    /// `rhs` belongs to the original rows and is scaled here as they were, so rescaled rows give
    /// the same `δ`. No step of bounded length resolves a direction below the rank band: the
    /// solution leaves it out and reports the residual.
    pub fn minimum_norm_particular(
        &self,
        rhs: &Array1<f64>,
    ) -> Result<ParticularFaceSolution, String> {
        let rows = self.normalized.nrows();
        let cols = self.normalized.ncols();
        if rhs.len() != rows {
            return Err(format!(
                "active constraint face affine system needs one right-hand side per face row \
                 (rows={rows}, rhs={})",
                rhs.len()
            ));
        }
        let scaled_rhs: Array1<f64> = rhs
            .iter()
            .zip(self.row_norms.iter())
            .map(|(value, norm)| value / norm)
            .collect();
        if scaled_rhs.iter().any(|value| !value.is_finite()) {
            return Err(
                "active constraint face right-hand side is non-finite in scaled-slack units"
                    .to_string(),
            );
        }
        let mut delta = Array1::<f64>::zeros(cols);
        for mode in 0..self.rank {
            let coefficient = self.left.column(mode).dot(&scaled_rhs) / self.singular[mode];
            delta.scaled_add(coefficient, &self.right_transposed.row(mode));
        }
        if delta.iter().any(|value| !value.is_finite()) {
            return Err("active constraint face particular solution is non-finite".to_string());
        }
        let residual = self.normalized.dot(&delta) - &scaled_rhs;
        let residual_inf = residual
            .iter()
            .map(|value| value.abs())
            .fold(0.0_f64, f64::max);
        let delta_norm = delta.dot(&delta).sqrt();
        let rhs_norm = scaled_rhs.dot(&scaled_rhs).sqrt();
        // Backward error of a least-squares solve by a truncated SVD: the rows have unit length, so
        // `‖A‖₂ ≤ √rows`, and a consistent face leaves at most `O(eps)·(‖A‖‖δ‖ + ‖rhs‖)`. No
        // absolute floor, so a face in tiny units is not called inconsistent for being small.
        let residual_tolerance =
            self.rounding() * ((rows as f64).sqrt() * delta_norm + rhs_norm);
        Ok(ParticularFaceSolution {
            delta,
            residual_inf,
            residual_tolerance,
        })
    }

    /// The rounding of a solve on this face, relative to what enters it.
    pub fn rounding(&self) -> f64 {
        100.0 * f64::EPSILON * (self.normalized.nrows().max(self.normalized.ncols()) as f64)
    }

    /// The Euclidean length of one slack per ORIGINAL row, in scaled-slack units.
    pub fn scaled_norm(&self, slack: &Array1<f64>) -> f64 {
        let scaled = slack / &self.row_norms;
        scaled.dot(&scaled).sqrt()
    }

    /// The multipliers `μ` of the ORIGINAL rows with `Aᵀμ = gradient`, up to the part of
    /// `gradient` outside the row space. Dependent rows share it with the least norm in
    /// scaled-slack units.
    pub fn multipliers(&self, gradient: &Array1<f64>) -> Array1<f64> {
        let mut multipliers = Array1::<f64>::zeros(self.normalized.nrows());
        for mode in 0..self.rank {
            let coefficient = self.right_transposed.row(mode).dot(gradient) / self.singular[mode];
            multipliers.scaled_add(coefficient, &self.left.column(mode));
        }
        multipliers / &self.row_norms
    }
}

/// Factor a non-empty active constraint face once, for every affine question
/// a reduced-face solve asks of it. See [`ActiveConstraintFaceGeometry`].
pub fn active_constraint_face_geometry(
    a_act: &Array2<f64>,
) -> Result<ActiveConstraintFaceGeometry, String> {
    if a_act.nrows() == 0 {
        return Err("active constraint face geometry requires at least one row".to_string());
    }
    let p = a_act.ncols();
    if p == 0 {
        return Err("active constraint face geometry requires at least one coefficient".to_string());
    }
    let (normalized, row_norms) = normalize_active_face_rows(a_act);
    let (u, singular, vt) = normalized
        .svd(true, true)
        .map_err(|error| format!("active constraint face SVD failed: {error}"))?;
    let left = u.ok_or_else(|| "active constraint face SVD omitted U".to_string())?;
    let right_transposed = vt.ok_or_else(|| "active constraint face SVD omitted Vᵀ".to_string())?;
    let (rank, tangent) = tangent_from_row_factorization(&normalized, &singular, &right_transposed)?;
    Ok(ActiveConstraintFaceGeometry {
        rank,
        tangent,
        normalized,
        row_norms,
        left,
        singular,
        right_transposed,
    })
}

#[cfg(test)]
mod active_constraint_tangent_geometry_tests {
    use super::*;

    #[test]
    fn direct_rectangular_factorization_preserves_ill_conditioned_row_rank() {
        // The rows have condition number O(1e8), and that of AᵀA is at machine precision. The true
        // tangent is the third coordinate.
        let a = ndarray::array![[1.0, 1.0, 0.0], [1.0, 1.0 + 1e-7, 0.0]];
        let ActiveConstraintTangentGeometry::Tangent(z) =
            active_constraint_tangent_geometry(&a).expect("direct SVD geometry")
        else {
            panic!("ill-conditioned rank-two face must have a tangent");
        };
        assert_eq!(z.dim(), (3, 1));
        assert!((z.column(0).dot(&z.column(0)) - 1.0).abs() < 1e-12);
        for row in a.rows() {
            assert!(row.dot(&z.column(0)).abs() / row.dot(&row).sqrt() < 1e-12);
        }
    }

    #[test]
    fn dependent_rows_produce_the_full_exact_null_space() {
        let a = ndarray::array![[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]];
        let ActiveConstraintTangentGeometry::Tangent(z) =
            active_constraint_tangent_geometry(&a).expect("rank-one geometry")
        else {
            panic!("rank-one face in three dimensions must have a tangent");
        };
        assert_eq!(z.dim(), (3, 2));
        let gram = z.t().dot(&z);
        for i in 0..2 {
            for j in 0..2 {
                let target = if i == j { 1.0 } else { 0.0 };
                assert!((gram[[i, j]] - target).abs() < 1e-12);
            }
        }
        assert!(a.dot(&z).iter().all(|value| value.abs() < 1e-12));
    }

    #[test]
    fn tangent_geometry_is_invariant_to_constraint_row_scaling() {
        let a = ndarray::array![[1e12, 1e12, 0.0], [1e-12, 1e-12 + 1e-19, 0.0]];
        let ActiveConstraintTangentGeometry::Tangent(z) =
            active_constraint_tangent_geometry(&a).expect("row-scaled geometry")
        else {
            panic!("two independent normalized rows must leave one tangent dimension");
        };
        assert_eq!(z.dim(), (3, 1));
        for row in a.rows() {
            assert!(row.dot(&z.column(0)).abs() / row.dot(&row).sqrt() < 1e-12);
        }
    }

    /// The row rank is read at the SVD's own band (#2469). Two unit rows at the angle
    /// `θ ≈ 1.33e-14` have `σ₂ ≈ θ/√2 ≈ 9.4e-15`, ten times the band `3·ε·√2 ≈ 9.4e-16`: the face
    /// has rank two, and its tangent is the untouched axis.
    #[test]
    fn row_rank_is_read_at_the_svd_rounding_band_2469() {
        let theta = 1.33e-14_f64;
        let a = ndarray::array![[1.0, 0.0, 0.0], [1.0, theta, 0.0]];
        let geometry = active_constraint_face_geometry(&a).expect("face geometry");
        let smax = geometry.singular.iter().fold(0.0_f64, |acc, &s| acc.max(s));
        let band = 3.0 * f64::EPSILON * smax;
        let smallest = geometry.singular.iter().fold(f64::INFINITY, |acc, &s| acc.min(s));
        assert!(
            smallest > band && smallest < 100.0 * band,
            "fixture premise: the second singular value {smallest:.3e} sits between the band \
             {band:.3e} and the replaced cutoff {:.3e}",
            100.0 * band
        );
        assert_eq!(geometry.rank(), 2);
        let ActiveConstraintTangentGeometry::Tangent(z) =
            active_constraint_tangent_geometry(&a).expect("tangent geometry")
        else {
            panic!("a rank-two face in three dimensions has a tangent");
        };
        assert_eq!(z.dim(), (3, 1));
        assert!((z[[2, 0]].abs() - 1.0).abs() <= 4.0 * f64::EPSILON);
    }

    #[test]
    fn face_geometry_and_tangent_geometry_cannot_disagree_about_rank_2600() {
        // Two rows, independent to O(1e-8), and a coordinate nobody touches: both entry points
        // report the same rank and tangent.
        let a = ndarray::array![[1.0, 1.0, 0.0], [1.0, 1.0 + 1e-8, 0.0]];
        let geometry = active_constraint_face_geometry(&a).expect("face geometry");
        assert_eq!(geometry.rank(), 2);
        let ActiveConstraintTangentGeometry::Tangent(direct) =
            active_constraint_tangent_geometry(&a).expect("tangent geometry")
        else {
            panic!("rank-two face in three dimensions must have a tangent");
        };
        let ActiveConstraintTangentGeometry::Tangent(shared) = geometry.tangent() else {
            panic!("face geometry must agree that the face has a tangent");
        };
        assert_eq!(direct.dim(), shared.dim());
        // The two SVD calls may differ in the last digits, since only one asks for `U`: compare the
        // lines the bases span.
        for row in a.rows() {
            for column in shared.columns() {
                assert!(row.dot(&column).abs() / row.dot(&row).sqrt() < 1e-12);
            }
        }
    }

    #[test]
    fn minimum_norm_particular_solves_a_consistent_face_and_reports_its_residual_2600() {
        // `x = 2`, stated twice, once at ten times the scale. The shortest solution is the axis
        // point and depends on neither.
        let a = ndarray::array![[1.0, 0.0, 0.0], [10.0, 0.0, 0.0]];
        let rhs = ndarray::array![2.0, 20.0];
        let geometry = active_constraint_face_geometry(&a).expect("face geometry");
        assert_eq!(geometry.rank(), 1);
        let particular = geometry
            .minimum_norm_particular(&rhs)
            .expect("consistent rank-one face");
        assert!((particular.delta[0] - 2.0).abs() < 1e-12);
        assert!(particular.delta[1].abs() < 1e-12);
        assert!(particular.delta[2].abs() < 1e-12);
        assert!(
            particular.residual_inf <= particular.residual_tolerance,
            "a consistent face must not be reported inconsistent \
             (residual={:.6e}, tolerance={:.6e})",
            particular.residual_inf,
            particular.residual_tolerance
        );
    }

    #[test]
    fn minimum_norm_particular_names_an_inconsistent_face_instead_of_solving_it_2600() {
        // The two parallel rows contradict each other: the residual must exceed the rounding bound.
        let a = ndarray::array![[1.0, 0.0, 0.0], [10.0, 0.0, 0.0]];
        let rhs = ndarray::array![2.0, 30.0];
        let geometry = active_constraint_face_geometry(&a).expect("face geometry");
        let particular = geometry
            .minimum_norm_particular(&rhs)
            .expect("least-squares answer still exists");
        assert!(
            particular.residual_inf > particular.residual_tolerance,
            "a contradictory face must exceed its own consistency bound \
             (residual={:.6e}, tolerance={:.6e})",
            particular.residual_inf,
            particular.residual_tolerance
        );
    }

    #[test]
    fn minimum_norm_particular_is_invariant_to_positive_row_rescaling_2600() {
        let a = ndarray::array![[1.0, 1.0, 0.0], [0.0, 1.0, 1.0]];
        let rhs = ndarray::array![3.0, 5.0];
        let scale = ndarray::array![[1e9, 1e9, 0.0], [0.0, 1e-9, 1e-9]];
        let scaled_rhs = ndarray::array![3.0e9, 5.0e-9];
        let plain = active_constraint_face_geometry(&a)
            .expect("plain geometry")
            .minimum_norm_particular(&rhs)
            .expect("plain particular");
        let rescaled = active_constraint_face_geometry(&scale)
            .expect("rescaled geometry")
            .minimum_norm_particular(&scaled_rhs)
            .expect("rescaled particular");
        for (left, right) in plain.delta.iter().zip(rescaled.delta.iter()) {
            assert!(
                (left - right).abs() <= 1e-9 * left.abs().max(1.0),
                "row rescaling moved the particular solution: {left:.17e} vs {right:.17e}"
            );
        }
    }
}

/// The response of a mode held on an active face, `K = Z·(Zᵀ M_true Z)⁻¹·Zᵀ` with `Z` the face's
/// orthonormal tangent basis, over the tangent directions whose curvature is resolved. A fully
/// pinned mode has an empty span and never moves.
///
/// Installed only as [`InnerSolution::mode_response_op`]: the full-space Hessian remains the sole
/// owner of the LAML value and traces.
pub(crate) struct FaceModeResponse {
    /// `R` with `K = R·Rᵀ`.
    root: Array2<f64>,
    span: InvertedSpan,
    unresolved: Option<UnresolvedTangent>,
}

/// The tangent directions whose curvature is not resolved from zero, which a mode response leaves
/// out. That is exact while no right-hand side reaches along them: the direction is then flat for
/// the whole objective. Otherwise the mode moves there at a rate nothing resolves.
pub struct UnresolvedTangent {
    basis: Array2<f64>,
    /// The norm of the rounding error `E` in `ZᵀMZ`.
    band: f64,
    fold: InnerModeFold,
}

impl UnresolvedTangent {
    /// The fold `rhs` exposes by reaching along an unresolved direction further than rounding
    /// puts it there, given the resolved `response = K·rhs`.
    ///
    /// A resolved eigenpair `(σ, b)` of the rounded matrix and an exact null direction `d` satisfy
    /// `bᵀd = bᵀEd/σ`. A right-hand side with `dᵀrhs = 0` therefore reads at most `‖E‖·‖K·rhs‖`
    /// along the computed direction, besides the rounding of the products. A stiff component
    /// normal to the face enters only the latter.
    pub(crate) fn exposed_by(
        &self,
        rhs: &Array1<f64>,
        response: &Array1<f64>,
    ) -> Option<InnerModeFold> {
        let norm = |v: &Array1<f64>| v.dot(v).sqrt();
        let rounding = self.band * norm(response) + rhs.len() as f64 * f64::EPSILON * norm(rhs);
        (norm(&self.basis.t().dot(rhs)) > rounding).then(|| self.fold.clone())
    }
}

impl FaceModeResponse {
    fn pinned(dimension: usize) -> Self {
        Self {
            root: Array2::zeros((dimension, 0)),
            span: InvertedSpan {
                basis: Array2::zeros((dimension, 0)),
                eigenvalues: Vec::new(),
                rounding_band: 0.0,
            },
            unresolved: None,
        }
    }

    /// The exact inverse of `m_true` on the tangent `z`.
    ///
    /// Where no Cholesky factor resolves the whole tangent, an eigenvalue inside the rounding band
    /// of `ZᵀMZ` prices no response; the evaluator refuses a right-hand side that reaches along it
    /// ([`UnresolvedTangent`]). One resolved below zero says the mode is a saddle of the face, so
    /// the trial point is refused as a fold. Reading either through a smoothing floor
    /// `r_ε(σ) > 0` would report it as a resolved soft curvature instead.
    pub(crate) fn on_tangent(
        z: &Array2<f64>,
        m_true: &Array2<f64>,
        curvature_scale: f64,
    ) -> Result<Self, RemlLamlError> {
        let formed = z.t().dot(m_true).dot(z);
        let tangent = (&formed + &formed.t()) * 0.5;
        if let Some(resolved) = Self::from_tangent_factor(z, m_true, &tangent) {
            return Ok(resolved);
        }
        let (values, vectors) = tangent
            .eigh(faer::Side::Lower)
            .map_err(|error| format!("constrained mode-response eigendecomposition failed: {error}"))?;
        let eigenvalues = values.to_vec();
        if eigenvalues.iter().any(|value| !value.is_finite()) {
            return Err(RemlLamlError::Failed(
                "the constrained mode response has a non-finite tangent spectrum".to_string(),
            ));
        }
        // The products that form `ZᵀMZ` round relative to `‖M‖`, which a stiff penalty normal to
        // the face can hold far above anything left on the face.
        let norm = m_true.iter().fold(0.0_f64, |norm, &entry| norm.hypot(entry));
        let band = z.nrows() as f64 * f64::EPSILON * norm;
        let basis = z.dot(&vectors);
        let select = |indices: &[usize]| InvertedSpan {
            basis: basis.select(ndarray::Axis(1), indices),
            eigenvalues: indices.iter().map(|&j| eigenvalues[j]).collect(),
            rounding_band: band,
        };
        let (kept, dropped): (Vec<usize>, Vec<usize>) =
            (0..eigenvalues.len()).partition(|&j| eigenvalues[j] > band);
        let unresolved = if dropped.is_empty() {
            None
        } else {
            let dropped = select(&dropped);
            let fold = grade_inner_mode_fold(&dropped, curvature_scale, None)?;
            if dropped.eigenvalues.iter().any(|&sigma| sigma < -band) {
                return Err(RemlLamlError::InnerModeFold(fold));
            }
            Some(UnresolvedTangent {
                basis: dropped.basis,
                band,
                fold,
            })
        };
        let span = select(&kept);
        let mut root = span.basis.clone();
        for (mut column, sigma) in root.columns_mut().into_iter().zip(&span.eigenvalues) {
            column /= sigma.sqrt();
        }
        Ok(Self {
            root,
            span,
            unresolved,
        })
    }

    /// `K` through the Cholesky factor of `T = ZᵀMZ`, or `None` where that does not resolve every
    /// tangent direction.
    ///
    /// An eigensolver resolves `T` to `p·ε·‖T‖`, so one heavily smoothed direction of the face hides
    /// a soft one. The factor's error is relative to `T`'s diagonal instead. With
    /// `D = diag(T)^(1/2)` and `|δT|` the rounding of the products that form `T` and of its
    /// factorization, `xᵀδTx ≤ ‖D⁻¹δTD⁻¹‖·‖(D⁻¹TD⁻¹)⁻¹‖·xᵀTx`, which bounds the relative error of
    /// every eigenvalue (Demmel & Veselić 1992). Below one, `T` is positive definite.
    /// `|Z|ᵀ|M||Z|` bounds the products, so stiffness normal to the face still counts in full.
    fn from_tangent_factor(
        z: &Array2<f64>,
        m_true: &Array2<f64>,
        tangent: &Array2<f64>,
    ) -> Option<Self> {
        let factor = DenseCholeskyOperator::from_positive_definite(tangent).ok()?;
        let magnitude = z.mapv(f64::abs);
        let products = magnitude.t().dot(&m_true.mapv(f64::abs)).dot(&magnitude);
        let diagonal = tangent.diag();
        let products = products
            .indexed_iter()
            .map(|((i, j), entry)| entry * entry / (diagonal[i] * diagonal[j]))
            .sum::<f64>()
            .sqrt();
        let scaled_inverse_trace: f64 = factor
            .inverse_root
            .factor
            .indexed_iter()
            .map(|((i, _), entry)| diagonal[i] * entry * entry)
            .sum();
        let relative_error = factor.logdet_forward_error()?
            + gam_linalg::roundoff::accumulation_growth(2 * z.nrows())
                * products
                * scaled_inverse_trace;
        if !(relative_error < 1.0) {
            return None;
        }
        let mut span = factor.inverted_span()?;
        let softest = span.eigenvalues.iter().copied().fold(f64::INFINITY, f64::min);
        span.basis = z.dot(&span.basis);
        span.rounding_band = softest * relative_error;
        Some(Self {
            root: z.dot(&factor.inverse_root.factor),
            span,
            unresolved: None,
        })
    }
}

impl HessianFactorization for FaceModeResponse {
    fn inverted_span(&self) -> Option<InvertedSpan> {
        (!self.span.eigenvalues.is_empty()).then(|| self.span.clone())
    }

    fn unresolved_tangent(&self) -> Option<&UnresolvedTangent> {
        self.unresolved.as_ref()
    }

    fn logdet(&self) -> f64 {
        self.span.eigenvalues.iter().map(|sigma| sigma.ln()).sum()
    }

    fn trace_hinv_product(&self, a: &Array2<f64>) -> f64 {
        (a.dot(&self.root) * &self.root).sum()
    }

    fn solve(&self, rhs: &Array1<f64>) -> Array1<f64> {
        self.root.dot(&self.root.t().dot(rhs))
    }

    fn solve_multi(&self, rhs: &Array2<f64>) -> Array2<f64> {
        self.root.dot(&self.root.t().dot(rhs))
    }

    fn dim(&self) -> usize {
        self.root.nrows()
    }

    fn active_rank(&self) -> usize {
        self.span.eigenvalues.len()
    }
}

/// Evaluates a solution with active inequality constraints with the response of its mode held on
/// the face; `Ok(None)` without such constraints.
///
/// With `Z` an orthonormal basis of `null(A_act)` and `M_true` the inner stationarity system, which
/// may differ from the operator of the log-determinant (#2612),
///
///   d beta_hat / d theta = -Z (Z' M_true Z)^-1 Z' d g / d theta
///
/// while the active rows stay in place. Rows that move with theta take the mode with them
/// ([`FaceMotion`]), for which the cone term gets the face. The value and the traces keep the
/// geometry of the solution's kernel: with a `penalty_subspace_trace` the determinant on the face,
/// `1/2 log|Z' M_true Z|+` (gam#2894), because a full-space pseudo-determinant drops an eigenvalue
/// that crosses zero off the face and its gradient never vanishes there. Without one it is the
/// determinant of the full-space operator.
///
/// The evaluated copy has no active constraints, which ends the recursion. A backend that can't
/// state the true response curvature gives an error and is not differentiated through the
/// log-determinant's.
pub(crate) fn try_tangent_projected_evaluate(
    solution: &InnerSolution<'_>,
    rho: &[f64],
    mode: EvalMode,
    prior_cost_gradient: Option<(f64, Array1<f64>, Option<Array2<f64>>)>,
) -> Result<Option<RemlLamlResult>, RemlLamlError> {
    let block = match solution.active_constraints.as_ref() {
        Some(block) if block.a.nrows() > 0 => block,
        _ => return Ok(None),
    };
    let p = solution.beta.len();
    if block.a.ncols() != p {
        return Err(RemlLamlError::Failed(format!(
            "active_constraints.a has {} columns but beta is {}-dim",
            block.a.ncols(),
            p
        )));
    }

    // Differentiate the stationarity system the inner solve actually used, not the operator that
    // owns the Laplace log-determinant. The two differ under a Jeffreys completion (#2612).
    let stationarity = solution
        .mode_response_operator()
        .assemble_h_dense_for_tangent_projection()
        .map_err(|error| {
            format!(
                "active-constraint mode response needs a dense stationarity curvature: {error}"
            )
        })?;
    let geometry = active_constraint_face_geometry(&block.a)?;
    let constrained_mode_response: Arc<dyn HessianFactorization> = match geometry.tangent() {
        ActiveConstraintTangentGeometry::FullyPinned => Arc::new(FaceModeResponse::pinned(p)),
        ActiveConstraintTangentGeometry::Tangent(z) => Arc::new(FaceModeResponse::on_tangent(
            z,
            &stationarity,
            solution.rho_curvature_scale,
        )?),
    };
    let face = Arc::new(ActiveFace { geometry, sources: block.sources.clone(), stationarity });

    let constrained = InnerSolution {
        log_likelihood: solution.log_likelihood,
        penalty_quadratic: solution.penalty_quadratic,
        // Only the response of the constrained mode is installed here; value and traces keep the
        // kernel's geometry.
        hessian_op: Arc::clone(&solution.hessian_op),
        mode_response_op: Some(constrained_mode_response),
        beta: solution.beta.clone(),
        penalty_coords: solution.penalty_coords.clone(),
        penalty_logdet: solution.penalty_logdet.clone(),
        deriv_provider: Arc::clone(&solution.deriv_provider),
        firth: solution.firth.clone(),
        hessian_logdet_correction: solution.hessian_logdet_correction,
        penalty_subspace_trace: solution.penalty_subspace_trace.clone(),
        free_curvature: solution.free_curvature.clone(),
        rho_curvature_scale: solution.rho_curvature_scale,
        n_observations: solution.n_observations,
        nullspace_dim: solution.nullspace_dim,
        gaussian_weight_log_sum_half: solution.gaussian_weight_log_sum_half,
        dp_floor_scale: solution.dp_floor_scale,
        dispersion: solution.dispersion.clone(),
        ext_coords: solution.ext_coords.clone(),
        ext_coord_pair_fn: solution.ext_coord_pair_fn.clone(),
        rho_ext_pair_fn: solution.rho_ext_pair_fn.clone(),
        contracted_psi_second_order: solution.contracted_psi_second_order.clone(),
        fixed_drift_deriv: solution.fixed_drift_deriv.clone(),
        kkt_residual: solution.kkt_residual.clone(),
        // Prevent recursive constrained-response installation. The operator
        // above already carries the active geometry.
        active_constraints: None,
        // The term is already priced; its derivatives read the face resolved here (gam#2765).
        cone_normalizer: solution.cone_normalizer.as_ref().map(|term| {
            Arc::new(ConeNormalizerTerm { face: Some(face), ..(**term).clone() })
        }),
    };
    reml_laml_evaluate(&constrained, rho, mode, prior_cost_gradient).map(Some)
}

#[cfg(test)]
mod profiled_gaussian_residual_dof_tests {
    use super::profiled_gaussian_residual_dof;

    /// One residual degree of freedom is enough for a scale and none is not (#2669).
    #[test]
    fn refuses_at_and_below_zero_residual_dof_and_accepts_one() {
        for (n, unpenalized) in [(8, 7.0), (3, 2.0)] {
            let dof = profiled_gaussian_residual_dof(n, unpenalized);
            assert_eq!(dof.expect("one degree of freedom is left"), 1.0);
        }
        for (n, unpenalized) in [(8, 8.0), (8, 9.0), (8, 23.0), (0, 0.0), (3, 3.0)] {
            let refusal = profiled_gaussian_residual_dof(n, unpenalized).expect_err("nothing left");
            assert!(refusal.contains("residual degrees of freedom must be positive"), "{refusal}");
        }
    }
}

#[cfg(test)]
mod penalty_hyper_operator_factor_tests {
    use super::penalty_coord_to_operator;
    use gam_problem::PenaltyCoordinate;
    use ndarray::{Array2, s};

    /// The penalty drift operator contracts a factor through its root. Each contraction equals the
    /// dense `scale · S`, for a block root inside a wider coefficient vector, zero outside the
    /// block, and for a full-width root.
    #[test]
    fn root_factor_contractions_match_the_dense_penalty() {
        let (p, start, end, k) = (9usize, 2usize, 7usize, 4usize);
        let root = Array2::from_shape_fn((3, end - start), |(i, j)| {
            ((i * 7 + j * 3) % 5) as f64 - 1.5 + 0.1 * j as f64
        });
        let factor =
            Array2::from_shape_fn((p, k), |(i, j)| ((i * 5 + j * 11) % 7) as f64 * 0.3 - 0.8);
        let scale = 2.75;
        let block = PenaltyCoordinate::from_block_root(root.clone(), start, end, p);
        let mut full_root = Array2::<f64>::zeros((3, p));
        full_root.slice_mut(s![.., start..end]).assign(&root);
        let dense_coord = PenaltyCoordinate::from_dense_root(full_root);
        for coord in [block, dense_coord] {
            let dense = coord.scaled_dense_matrix(scale);
            let op = penalty_coord_to_operator(coord, scale);
            let expected_mul = dense.dot(&factor);
            let expected_projected = factor.t().dot(&expected_mul);
            let expected_trace: f64 = (0..k).map(|c| expected_projected[[c, c]]).sum();
            let tol = 1e-12 * dense.iter().fold(1.0_f64, |m, &v| m.max(v.abs()));
            let mul = op.mul_mat(&factor);
            for (got, want) in mul.iter().zip(expected_mul.iter()) {
                assert!((got - want).abs() <= tol * 10.0, "mul_mat {got} vs {want}");
            }
            for row in (0..start).chain(end..p) {
                assert!(mul.row(row).iter().all(|&v| v == 0.0));
            }
            let projected = op.projected_matrix(&factor);
            for (got, want) in projected.iter().zip(expected_projected.iter()) {
                assert!((got - want).abs() <= tol * 100.0, "projected {got} vs {want}");
            }
            let trace = op.trace_projected_factor(&factor);
            assert!(
                (trace - expected_trace).abs() <= tol * 100.0,
                "trace {trace} vs {expected_trace}"
            );
        }
    }
}
