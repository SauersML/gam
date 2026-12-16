use super::*;

/// Extra stationarity-Jacobian motion when its matrix differs from the
/// logdet matrix. Inputs are extended-coordinate indices (None for rho)
/// and positive-convention first responses v_i = -beta_i.
/// The output adds D_j(C) v_i + partial_i(C) v_j to the second-response RHS,
/// where C = M_stationarity - M_logdet and D_j includes beta motion.
pub type ModeResponseRhsCorrectionFn = Arc<
    dyn Fn(Option<usize>, Option<usize>, &Array1<f64>, &Array1<f64>)
        -> Result<Array1<f64>, String> + Send + Sync,
>;

/// [`HessianDerivativeProvider::hessian_second_derivative_corrections_applied`]
/// by forming each correction: batched when the provider batches them, else
/// per triple across the pool, each then applied to `x`.
pub fn formed_second_derivative_corrections_applied<P: HessianDerivativeProvider + ?Sized>(
    provider: &P,
    triples: &[(Array1<f64>, Array1<f64>, Array1<f64>)],
    x: &Array1<f64>,
) -> Result<Vec<Option<Array1<f64>>>, String> {
    let corrections: Vec<Option<DriftDerivResult>> =
        if provider.has_batched_hessian_second_derivative_corrections() {
            provider.hessian_second_derivative_corrections_result(triples)?
        } else {
            use rayon::iter::{IntoParallelRefIterator, ParallelIterator};
            triples
                .par_iter()
                .map(|(v_k, v_l, u_kl)| {
                    gam_problem::with_nested_parallel(|| {
                        provider.hessian_second_derivative_correction_result(v_k, v_l, u_kl)
                    })
                })
                .collect::<Result<_, String>>()?
        };
    Ok(corrections
        .into_iter()
        .map(|correction| correction.map(|drift| drift.apply(x)))
        .collect())
}

/// Provider of family-specific Hessian derivative information.
///
/// The REML/LAML gradient requires ∂H/∂ρₖ. For Gaussian, this is just Aₖ = λₖSₖ.
/// For non-Gaussian GLMs, the working curvature W(η) depends on β̂, so
/// ∂H/∂ρₖ = Aₖ − Xᵀ diag(c ⊙ Xvₖ) X where vₖ = −dβ̂/dρₖ.
/// For block-coupled families (GAMLSS, survival), the correction is
/// D_β H_L[−vₖ] using the joint likelihood Hessian.
///
/// This trait abstracts over all three cases.
pub trait HessianDerivativeProvider: Send + Sync {
    /// None means the difference of the two matrices is constant.
    fn mode_response_rhs_correction(&self) -> Option<ModeResponseRhsCorrectionFn> {
        None
    }

    /// Whether [`Self::mode_response_rhs_correction`] can price the motion it names (gam#2765). A
    /// provider whose stationarity operator carries a moving term without that term's derivatives
    /// declares `false`, so a consumer that only records the motion says it is not supplied instead
    /// of asking for derivatives that do not exist.
    fn mode_response_rhs_correction_supplied(&self) -> bool {
        true
    }

    /// Compute the third-derivative correction to Hₖ.
    ///
    /// Given the mode response vₖ = H⁻¹(Aₖβ̂), returns the correction matrix
    /// such that Hₖ = Aₖ + correction.
    ///
    /// Returns `None` for Gaussian (c=d=0, no correction needed).
    fn hessian_derivative_correction(
        &self,
        v_k: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String>;

    /// Operator-capable version of `hessian_derivative_correction`.
    ///
    /// Implementations may override this to return matrix-free or composite
    /// drifts without forcing dense materialization.
    fn hessian_derivative_correction_result(
        &self,
        v_k: &Array1<f64>,
    ) -> Result<Option<DriftDerivResult>, String> {
        Ok(self
            .hessian_derivative_correction(v_k)?
            .map(DriftDerivResult::Dense))
    }

    /// Batched first-order correction hook for families whose
    /// `D_beta H[u_k]` operators share row-local state across all smoothing
    /// coordinates. The default preserves the single-direction semantics.
    fn hessian_derivative_corrections_result(
        &self,
        v_ks: &[Array1<f64>],
    ) -> Result<Vec<Option<DriftDerivResult>>, String> {
        v_ks.iter()
            .map(|v_k| self.hessian_derivative_correction_result(v_k))
            .collect()
    }

    fn has_batched_hessian_derivative_corrections(&self) -> bool {
        false
    }

    /// Compute the second-order correction to H_{k,l} for the outer Hessian.
    ///
    /// Returns `None` if not needed or not implemented.
    fn hessian_second_derivative_correction(
        &self,
        arr: &Array1<f64>,
        arr2: &Array1<f64>,
        arr3: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        assert!(arr.iter().all(|v| !v.is_nan()));
        assert!(arr2.iter().all(|v| !v.is_nan()));
        assert!(arr3.iter().all(|v| !v.is_nan()));
        if self.has_corrections() {
            Err(
                "HessianDerivativeProvider reports first-order corrections but does not implement second-order correction"
                    .to_string(),
            )
        } else {
            Ok(None)
        }
    }

    /// Operator-capable version of `hessian_second_derivative_correction`.
    fn hessian_second_derivative_correction_result(
        &self,
        v_k: &Array1<f64>,
        v_l: &Array1<f64>,
        u_kl: &Array1<f64>,
    ) -> Result<Option<DriftDerivResult>, String> {
        Ok(self
            .hessian_second_derivative_correction(v_k, v_l, u_kl)?
            .map(DriftDerivResult::Dense))
    }

    /// Batched second-order correction hook, for families whose
    /// `D²H[v_k, v_l]` drifts share row-local state across pairs. The outer
    /// Hessian uses it only where
    /// `has_batched_hessian_second_derivative_corrections` says a family fuses
    /// the per-row work.
    fn hessian_second_derivative_corrections_result(
        &self,
        triples: &[(Array1<f64>, Array1<f64>, Array1<f64>)],
    ) -> Result<Vec<Option<DriftDerivResult>>, String> {
        triples
            .iter()
            .map(|(v_k, v_l, u_kl)| {
                self.hessian_second_derivative_correction_result(v_k, v_l, u_kl)
            })
            .collect()
    }

    fn has_batched_hessian_second_derivative_corrections(&self) -> bool {
        false
    }

    /// The second-order corrections of
    /// [`Self::hessian_second_derivative_corrections_result`], each applied to
    /// the one vector `x`; `None` where that hook returns `None`.
    ///
    /// The constrained Laplace term's outer Hessian reads every pair's
    /// correction only as `C_kl·x` against its mean offset, so a provider that
    /// can form the products without the `K(K+1)/2` drifts overrides this. The
    /// default is [`formed_second_derivative_corrections_applied`].
    fn hessian_second_derivative_corrections_applied(
        &self,
        triples: &[(Array1<f64>, Array1<f64>, Array1<f64>)],
        x: &Array1<f64>,
    ) -> Result<Vec<Option<Array1<f64>>>, String> {
        formed_second_derivative_corrections_applied(self, triples, x)
    }

    /// The second-order corrections' logdet traces, contracted in the family's
    /// own row space (gam#2922).
    ///
    /// Entry `i` is `tr(Fᵀ·C_i·F)`, where `C_i` is the drift
    /// [`Self::hessian_second_derivative_correction_result`] returns for
    /// `triples[i]` and `F` is a factor with `tr(G·A) = tr(Fᵀ·A·F)` for the
    /// logdet kernel `G`. The outer Hessian reads each correction only through
    /// that trace, so a family whose row kernel contracts `F` itself never forms
    /// the K(K+1)/2 drifts: per row it contracts the fourth derivative with
    /// `F·Fᵀ` once and reads every pair off that one matrix. `None` means the
    /// provider has no such kernel, and the caller forms and traces the drifts.
    fn hessian_second_derivative_correction_traces(
        &self,
        factor: &Array2<f64>,
        triples: &[(Array1<f64>, Array1<f64>, Array1<f64>)],
    ) -> Result<Option<Vec<f64>>, String> {
        assert_eq!(
            factor.nrows(),
            triples
                .first()
                .map_or(factor.nrows(), |(v_k, _, _)| v_k.len()),
            "correction traces need the factor in coefficient space"
        );
        Ok(None)
    }

    /// Whether [`Self::hessian_second_derivative_correction_traces`] has a row
    /// kernel, so the caller solves the pair stack for it only when it answers.
    fn has_hessian_second_derivative_correction_traces(&self) -> bool {
        false
    }

    /// Whether this provider has non-trivial corrections.
    /// False for Gaussian, true for GLMs and coupled families.
    fn has_corrections(&self) -> bool;

    /// Raw ingredients for the adjoint trace optimization.
    ///
    /// When available, the evaluator can use these to compute
    /// tr(H⁻¹ C\[u\]) = uᵀ z_c  (O(p) dot product instead of O(p²) solve)
    /// and fourth-derivative traces directly, without the trait having to
    /// implement the optimization algorithm.
    ///
    /// Returns `None` for Gaussian (no corrections), multi-predictor,
    /// and coupled families where the optimization doesn't apply.
    fn scalar_glm_ingredients(&self) -> Option<ScalarGlmIngredients<'_>> {
        None
    }

    /// Family-supplied exact outer Hessian operator over θ = (ρ, ψ).
    ///
    /// A family that can apply the full profiled outer Hessian without
    /// enumerating θ_iθ_j pairs returns `Some(op)`, and `reml_laml_evaluate`
    /// publishes it in place of [`compute_outer_hessian`].
    fn family_outer_hessian_operator(&self) -> Option<Arc<dyn gam_problem::HessianOperator>> {
        None
    }
}

/// Raw ingredients for the adjoint trace optimization in scalar GLMs.
///
/// For single-predictor GLMs, the third-derivative correction is
///   C\[u\] = Xᵀ diag(c ⊙ Xu) X
/// and the fourth-derivative correction is
///   Q[vₖ, vₗ] = Xᵀ diag(d ⊙ (Xvₖ)(Xvₗ)) X
///
/// The evaluator uses these arrays to implement the adjoint trace trick
/// and compute fourth-derivative traces without materializing p×p matrices.
pub struct ScalarGlmIngredients<'a> {
    /// c = dW/dη, the third-derivative weight array.
    pub c_array: &'a Array1<f64>,
    /// d = d²W/dη², the fourth-derivative weight array (`None` if zero).
    pub d_array: Option<&'a Array1<f64>>,
    /// Design matrix X in the transformed basis.
    pub x: &'a DesignMatrix,
}

/// Null implementation for Gaussian families (c=d=0).
pub(crate) struct GaussianDerivatives;

impl HessianDerivativeProvider for GaussianDerivatives {
    fn hessian_derivative_correction(
        &self,
        arr: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        assert!(arr.iter().all(|v| !v.is_nan()));
        Ok(None)
    }
    fn has_corrections(&self) -> bool {
        false
    }
}

/// Single-predictor GLM derivative provider.
///
/// For non-Gaussian single-predictor models, the third-derivative correction is:
///   Cₖ = Xᵀ diag(c ⊙ X vₖ) X
/// where c is the first eta-derivative of the working curvature W(η),
/// and vₖ = H⁻¹(Aₖβ̂) is the mode response.
///
/// When the link is not canonical — probit, cloglog, SAS, mixture, or
/// beta-logistic — `c_array` and `d_array` store the **observed-information**
/// weight derivatives (c_obs, d_obs) that include residual-dependent
/// corrections:
///
///   c_obs = c_F + h'·B − (y−μ)·B_η
///   d_obs = d_F + h''·B + 2h'·B_η − (y−μ)·B_ηη
///
/// where B = (h''V − h'²V') / (φV²).  For canonical links (logit for
/// binomial, log for Poisson), B = 0 so observed = Fisher and the arrays
/// are populated with the Fisher values unchanged. These arrays are carried
/// out of PIRLS as the accepted Hessian-side curvature surface and passed
/// through `RemlState::hessian_cd_arrays` at the construction sites in
/// `runtime.rs`.
///
/// The link-parameter ext_coord path (build_sas_link_ext_coords /
/// build_mixture_link_ext_coords) independently uses observed weight
/// derivatives computed inline.
pub(crate) struct SinglePredictorGlmDerivatives {
    /// c_array: dW_obs/dη, the first eta-derivative of the observed
    /// working curvature.  For canonical links this equals c_F.
    pub c_array: Array1<f64>,
    /// d_array: d²W_obs/dη², the second eta-derivative of the observed
    /// working curvature.  For canonical links this equals d_F.
    pub d_array: Option<Array1<f64>>,
    /// Design matrix X in the transformed basis.
    pub x_transformed: DesignMatrix,
    /// The share of the second mode response's right-hand side that the inner curvature adds to
    /// the priced one, where the two differ.
    pub mode_response_rhs: Option<ModeResponseRhsCorrectionFn>,
}

impl HessianDerivativeProvider for SinglePredictorGlmDerivatives {
    fn mode_response_rhs_correction(&self) -> Option<ModeResponseRhsCorrectionFn> {
        self.mode_response_rhs.clone()
    }

    fn hessian_derivative_correction(
        &self,
        v_k: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        // The Hessian derivative is dH/dρₖ = Aₖ + D_β(X'W_HX)[−vₖ].
        // Since vₖ = H⁻¹(Aₖβ̂) = −dβ̂/dρₖ, the β-direction is −vₖ, giving:
        //   D_β(X'W_HX)[−vₖ] = X' diag(c · X(−vₖ)) X
        //                     = −X' diag(c ⊙ Xvₖ) X
        // where c = dW_H/dη (the Hessian-side third-derivative weight array).
        //
        // This method returns the correction (dH/dρₖ − Aₖ), which is NEGATIVE.
        // Stays matrix-free: `matrixvectormultiply` and `xt_diag_x_signed_op`
        // route through the operator-backed design's chunked kernels at large-scale
        // scale, so we never materialize the full (n×p) dense block.
        let x_v = self.x_transformed.matrixvectormultiply(v_k); // X vₖ: n-vector

        let crate::pirls::DirectionalWorkingCurvature::Diagonal(mut neg_c_xv) =
            crate::pirls::directionalworking_curvature_from_c_array(&self.c_array, &x_v);
        neg_c_xv.mapv_inplace(|value| -value);

        // −Xᵀ diag(c ⊙ Xvₖ) X via the design's matrix-free weighted gram.
        let result = self
            .x_transformed
            .xt_diag_x_signed_op(FiniteSignedWeightsView::try_from_array(&neg_c_xv)?)
            .map_err(|e| format!("hessian_derivative_correction xtwx: {e}"))?;

        Ok(Some(result))
    }

    /// #901 layer-2 fix: the first-order correction stays in OPERATOR form.
    ///
    /// `coord_corrections` (the ρ AND ψ logdet-gradient drifts) are built
    /// through this method; returning `DriftDerivResult::Operator` routes
    /// every downstream spectral-kernel trace through
    /// `reduce_operator`/`trace_operator`, whose `C·u_a` probes evaluate the
    /// near-null quadratic forms stably (see
    /// [`GlmCurvatureCorrectionOperator`]).
    fn hessian_derivative_correction_result(
        &self,
        v_k: &Array1<f64>,
    ) -> Result<Option<DriftDerivResult>, String> {
        let x_v = self.x_transformed.matrixvectormultiply(v_k);
        let crate::pirls::DirectionalWorkingCurvature::Diagonal(mut neg_c_xv) =
            crate::pirls::directionalworking_curvature_from_c_array(&self.c_array, &x_v);
        neg_c_xv.mapv_inplace(|value| -value);
        FiniteSignedWeightsView::try_from_array(&neg_c_xv)?;
        Ok(Some(DriftDerivResult::Operator(Arc::new(
            GlmCurvatureCorrectionOperator {
                x_design: self.x_transformed.clone(),
                neg_c_xv,
                p: self.x_transformed.ncols(),
            },
        ))))
    }

    fn hessian_second_derivative_correction(
        &self,
        v_k: &Array1<f64>,
        v_l: &Array1<f64>,
        u_kl: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        // Second-order correction for the outer Hessian.
        // H_{kl} includes contributions from both c (third) and d (fourth) derivatives:
        //   Xᵀ diag(c ⊙ X u_{kl} + d ⊙ (X vₖ) ⊙ (X vₗ)) X
        // Stays matrix-free via the design's `matrixvectormultiply` and
        // `xt_diag_x_signed_op` so large-scale designs never densify the (n×p)
        // block.
        let x_vk = self.x_transformed.matrixvectormultiply(v_k);
        let x_vl = self.x_transformed.matrixvectormultiply(v_l);
        let x_ukl = self.x_transformed.matrixvectormultiply(u_kl);

        let n = self.x_transformed.nrows();
        let mut weights = Array1::zeros(n);

        // Exact c ⊙ X u_{kl} on the represented Hessian curvature surface.
        let crate::pirls::DirectionalWorkingCurvature::Diagonal(first_weights) =
            crate::pirls::directionalworking_curvature_from_c_array(&self.c_array, &x_ukl);
        weights.assign(&first_weights);

        // + d ⊙ (X vₖ) ⊙ (X vₗ), on every row: an observed weight is legitimately
        // non-positive under a non-canonical link, and its row still curves.
        if let Some(ref d_array) = self.d_array {
            Zip::from(&mut weights)
                .and(d_array)
                .and(&x_vk)
                .and(&x_vl)
                .par_for_each(|w, &d, &xvk, &xvl| *w += d * xvk * xvl);
        }

        // Xᵀ diag(weights) X via the design's matrix-free weighted gram.
        let result = self
            .x_transformed
            .xt_diag_x_signed_op(FiniteSignedWeightsView::try_from_array(&weights)?)
            .map_err(|e| format!("hessian_second_derivative_correction xtwx: {e}"))?;

        Ok(Some(result))
    }

    fn has_corrections(&self) -> bool {
        true
    }

    fn scalar_glm_ingredients(&self) -> Option<ScalarGlmIngredients<'_>> {
        Some(ScalarGlmIngredients {
            c_array: &self.c_array,
            d_array: self.d_array.as_ref(),
            x: &self.x_transformed,
        })
    }
}

/// What a Jeffreys-penalized fit adds to the criterion beside `½log|H|`: the `−Φ` of its inner
/// objective and, where the family's Laplace expansion carries one, the remainder
/// [`FirthLaplace`](super::super::firth_laplace::FirthLaplace) differentiates.
#[derive(Clone)]
pub struct ExactJeffreysTerm {
    phi: f64,
    pub(crate) laplace: Option<Arc<super::super::firth_laplace::FirthLaplace>>,
}

impl ExactJeffreysTerm {
    pub(crate) fn new(laplace: Arc<super::super::firth_laplace::FirthLaplace>) -> Self {
        Self {
            phi: laplace.jeffreys_logdet(),
            laplace: Some(laplace),
        }
    }

    /// Tier-B value-only carrier: the coupled joint custom-family path folds
    /// the gated Jeffreys value `Φ(β̂) = ½ log|H_id|` into the LAML cost
    /// (`cost −= Φ`) so the outer criterion is the Laplace approximation of
    /// the SAME Firth-augmented objective `−ℓ + ½βᵀSβ − Φ` the inner Newton
    /// converged on. Without this fold the envelope identity breaks at every
    /// Firth-active mode: `∇_β(−ℓ + ½βᵀSβ)(β̂) = +∇Φ ≠ 0`, so the analytic
    /// outer gradient (which differentiates the Φ-folded criterion via the
    /// envelope) disagrees with the finite difference of the Φ-less value
    /// by `(∇Φ)ᵀ ∂β̂/∂ρ` (gam#979). The β-gradient/curvature machinery for
    /// Tier-B lives in the `H_Φ`-aware joint derivative provider, not here.
    pub fn value_only(phi: f64) -> Self {
        Self { phi, laplace: None }
    }

    /// The term's share of the criterion.
    pub(crate) fn cost(&self) -> f64 {
        self.laplace.as_ref().map_or(0.0, |laplace| laplace.value()) - self.phi
    }
}

// ═══════════════════════════════════════════════════════════════════════════
//  Simple coordinate bounds, as the outer plan's fixed-point gate reads them
// ═══════════════════════════════════════════════════════════════════════════

/// The coordinate bounds `s_j β_j ≥ b_j` of a fit (`s_j = 1` lower, `s_j = -1` upper) with the
/// strength `τ` at which the outer plan's fixed-point gate weighs their slacks.
///
/// The criterion carries no barrier term: declared rows are priced by the constrained Laplace
/// term (`ConeNormalizerTerm`, gam#2765).
#[derive(Clone, Debug)]
pub struct BarrierConfig {
    /// Barrier strength parameter (continuation schedule drives this → 0).
    pub tau: f64,
    /// Indices of constrained coefficients in the β vector.
    pub constrained_indices: Vec<usize>,
    /// Right-hand-side `b_j` for each directional coordinate constraint.
    pub lower_bounds: Vec<f64>,
    /// Direction `s_j` for each coordinate constraint `s_j β_j >= b_j`.
    pub bound_signs: Vec<f64>,
}

impl BarrierConfig {
    /// Construct a `BarrierConfig` from linear inequality constraints `A β ≥ b`
    /// by extracting rows that represent simple coordinate bounds
    /// (`β_j ≥ b_i` or `β_j ≤ -b_i`).
    ///
    /// A row is a simple bound iff it has exactly one non-negligible entry. The
    /// entry does NOT have to be `±1`: `v·β_j ≥ b` and `sign(v)·β_j ≥ b/|v|` are
    /// the same half-space, exactly, for every `v != 0`, so the row is stored in
    /// the normalized form and `|v| == 1` is carried through bit-for-bit.
    ///
    /// Requiring `v == ±1` was a live defect (#2705). The matrix that actually
    /// reaches here is the INTERNAL one — `optimizer.rs` passes
    /// `ParametricColumnConditioning::transform_linear_constraints_to_internal`'s
    /// output (`estimate/optimizer.rs`, `fit_linear_constraints`) — and that
    /// transform divides column `j` by the column's conditioning scale, so a
    /// `linear(x, min, max)` / `nonnegative()` box row assembled
    /// exactly as `±e_j` (`gam-terms/src/smooth/term_design.rs`) arrives as
    /// `±1/scale_j`. For any predictor that is not already unit-scaled that is
    /// not within `1e-14` of `±1`, so EVERY such box row was silently dropped and
    /// `from_constraints` returned `None` — the outer REML search ran with no
    /// barrier at all on a box-constrained coefficient, with no diagnostic. The
    /// row was transformed; the predicate that recognizes it was not.
    ///
    /// Returns `None` if the constraints are `None` or no simple-bound rows are found.
    pub(crate) fn from_constraints(
        constraints: Option<&crate::pirls::LinearInequalityConstraints>,
    ) -> Option<Self> {
        // Default log-barrier strength τ used when a simple-bound BarrierConfig
        // is synthesized from constraints (a weak barrier that keeps β strictly
        // feasible without materially perturbing an interior optimum).
        const DEFAULT_BARRIER_TAU: f64 = 1e-6;
        let constraints = constraints?;
        let p = constraints.a.ncols().max(1);
        let mut indices = Vec::new();
        let mut lower_bounds = Vec::new();
        let mut bound_signs = Vec::new();
        for i in 0..constraints.a.nrows() {
            let row = constraints.a.row(i);
            // Negligibility is measured against the ROW's own largest entry and
            // the backward error of a length-p inner product (`p·eps`) — the
            // resolution at which this row can be evaluated at all. A fixed
            // absolute floor is not invariant under the column conditioning this
            // matrix has already been through, which is the defect above.
            let row_max = row.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
            if !row_max.is_finite() || row_max == 0.0 {
                continue;
            }
            let negligible = row_max * f64::EPSILON * (p as f64);
            let mut single: Option<(usize, f64)> = None;
            let mut is_simple = true;
            for (j, &val) in row.iter().enumerate() {
                if val.abs() <= negligible {
                    continue;
                }
                if single.is_none() {
                    single = Some((j, val));
                } else {
                    is_simple = false;
                    break;
                }
            }
            if is_simple && let Some((col, val)) = single {
                // Same half-space, normalized: `val·β_col ≥ b` <=>
                // `sign(val)·β_col ≥ b/|val|`. `|val| == 1` leaves `b` and the
                // sign bit-identical, so the pre-conditioning path is unchanged.
                indices.push(col);
                lower_bounds.push(constraints.b[i] / val.abs());
                bound_signs.push(if val > 0.0 { 1.0 } else { -1.0 });
            }
        }
        if indices.is_empty() {
            return None;
        }
        Some(BarrierConfig {
            tau: DEFAULT_BARRIER_TAU,
            constrained_indices: indices,
            lower_bounds,
            bound_signs,
        })
    }

    /// Compute slack values Δ_j = s_j β_j − b_j. Returns `None` if infeasible.
    pub(crate) fn slacks(&self, beta: &Array1<f64>) -> Option<Vec<f64>> {
        let mut slacks = Vec::with_capacity(self.constrained_indices.len());
        for (ci, &idx) in self.constrained_indices.iter().enumerate() {
            let sign = self.bound_signs[ci];
            let delta = sign * beta[idx] - self.lower_bounds[ci];
            if delta <= 0.0 {
                return None;
            }
            slacks.push(delta);
        }
        Some(slacks)
    }

    /// Detection of barrier-dominated geometry, where EFS — which assumes
    /// inner Hessian ≈ X'WX + S and ignores the log-barrier drift
    /// `τ / (β_j − l_j)²` on its diagonal — becomes unreliable. Returns
    /// `true` whenever at least one of the following holds (each captures a
    /// distinct failure mode of the EFS precondition):
    ///
    /// (a) **Asymmetric concentration.** With slacks Δ_j = β_j − l_j,
    /// `min_j Δ_j < ratio · median_j Δ_j`. This is a *scale-free* check
    /// using only slack ratios, so it is independent of the absolute scale
    /// of β. It catches the common pathology where one constrained
    /// coefficient runs to its bound while the rest stay healthy — that
    /// one coord's `τ/Δ²` then dominates the inner Hessian diagonal at
    /// that coord, and EFS's multiplicative update is no longer
    /// guaranteed-ascent there.
    ///
    /// (b) **Absolute saturation.** `τ / min_j Δ_j² ≥ saturation_threshold`.
    /// This is a *dimensional* check that catches the case (a) misses:
    /// when ALL slacks shrink together near the optimum, slack ratios stay
    /// near 1 but the per-coord barrier curvature still saturates. With
    /// the default `τ = 1e-6` and a `saturation_threshold` of 1.0 (the
    /// natural unit penalty scale), this fires at `Δ_min ≲ 1e-3`.
    ///
    /// Returns `true` on infeasible β (Δ_j ≤ 0).
    ///
    /// Replaces the older `barrier_curvature_is_significant(_, ref_diag, _)`,
    /// whose `ref_diag` was a representative diagonal of `X'W_HX + S` that
    /// no call site could compute correctly without surfacing the inner
    /// Hessian out to the EFS bridge.
    pub(crate) fn barrier_curvature_locally_concentrated(
        &self,
        beta: &Array1<f64>,
        ratio: f64,
        saturation_threshold: f64,
    ) -> bool {
        let Some(mut slacks) = self.slacks(beta) else {
            return true; // infeasible → conservatively unreliable
        };
        if slacks.is_empty() {
            return false;
        }
        let min_slack = slacks.iter().copied().fold(f64::INFINITY, f64::min);

        // (b) Absolute saturation: τ / Δ_min² ≥ threshold. Catches the
        // symmetric near-boundary regime that ratio-only checks miss.
        if min_slack > 0.0 && min_slack.is_finite() && saturation_threshold.is_finite() {
            let max_barrier_curv = self.tau / (min_slack * min_slack);
            if max_barrier_curv >= saturation_threshold {
                return true;
            }
        }

        // (a) Asymmetric concentration: min Δ ≪ median Δ.
        slacks.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let median = if slacks.len() % 2 == 1 {
            slacks[slacks.len() / 2]
        } else {
            let mid = slacks.len() / 2;
            0.5 * (slacks[mid - 1] + slacks[mid])
        };
        if !median.is_finite() || median <= 0.0 {
            return true;
        }
        min_slack < ratio * median
    }

    /// Check whether the barrier curvature is non-negligible relative to a
    /// reference Hessian diagonal scale.
    ///
    /// Returns `true` when `max_j τ / (β_j − l_j)² > threshold * ref_diag`,
    /// indicating that EFS (which ignores the barrier Hessian drift) would be
    /// unreliable. If β is infeasible, conservatively returns `true`.
    ///
    /// `ref_diag` should be a representative diagonal of X'W_HX + S (e.g. the
    /// median or mean). A typical `threshold` is 0.01–0.1.
    pub(crate) fn barrier_curvature_is_significant(
        &self,
        beta: &Array1<f64>,
        ref_diag: f64,
        threshold: f64,
    ) -> bool {
        let Some(slacks) = self.slacks(beta) else {
            return true; // infeasible → conservatively active
        };
        let max_barrier_curv = slacks
            .iter()
            .map(|&d| self.tau / (d * d))
            .fold(0.0_f64, f64::max);
        max_barrier_curv > threshold * ref_diag
    }
}

// ═══════════════════════════════════════════════════════════════════════════
//  Link-wiggle derivative provider (exact second-order Hessian corrections)
// ═══════════════════════════════════════════════════════════════════════════
