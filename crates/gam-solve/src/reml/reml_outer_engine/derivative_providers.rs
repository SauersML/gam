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
/// by forming each correction once, however many loads it meets: batched when the
/// provider batches them, else per triple across the pool.
pub fn formed_second_derivative_corrections_applied<P: HessianDerivativeProvider + ?Sized>(
    provider: &P,
    triples: &[(Array1<f64>, Array1<f64>, Array1<f64>)],
    loads: &Array2<f64>,
) -> Result<Vec<Option<Array2<f64>>>, String> {
    use rayon::iter::{IntoParallelRefIterator, ParallelIterator};
    let applied = |correction: Option<DriftDerivResult>| {
        correction.map(|drift| drift.apply_to_columns(loads))
    };
    if provider.has_batched_hessian_second_derivative_corrections() {
        let corrections = provider.hessian_second_derivative_corrections_result(triples)?;
        return Ok(corrections.into_iter().map(applied).collect());
    }
    triples
        .par_iter()
        .map(|(v_k, v_l, u_kl)| {
            gam_problem::with_nested_parallel(|| {
                provider
                    .hessian_second_derivative_correction_result(v_k, v_l, u_kl)
                    .map(applied)
            })
        })
        .collect()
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
    /// every column of `loads`; `None` where that hook returns `None`.
    ///
    /// The constrained Laplace term's outer Hessian reads every pair's
    /// correction only as `C_kl·x` against its few loads, so a provider that
    /// can form the products without the `K(K+1)/2` drifts overrides this. The
    /// default is [`formed_second_derivative_corrections_applied`].
    fn hessian_second_derivative_corrections_applied(
        &self,
        triples: &[(Array1<f64>, Array1<f64>, Array1<f64>)],
        loads: &Array2<f64>,
    ) -> Result<Vec<Option<Array2<f64>>>, String> {
        formed_second_derivative_corrections_applied(self, triples, loads)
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
/// through `RemlState::hessian_surface_arrays`.
///
/// The criterion of a link with a shape parameter is priced on the expected weight, and both arrays
/// are the derivatives of that one (`super::super::expected_curvature`).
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
        let drift = self.hessian_derivative_correction_result(v_k)?;
        Ok(drift.map(|drift| drift.into_operator().to_dense()))
    }

    /// `D_β(XᵀWX)[−vₖ] = −Xᵀ diag(c ⊙ Xvₖ) X`, since `vₖ = H⁻¹(Aₖβ̂) = −dβ̂/dρₖ`. It stays an
    /// operator because the log-determinant's traces must not read it from a dense matrix: see
    /// [`DesignDriftOperator`].
    fn hessian_derivative_correction_result(
        &self,
        v_k: &Array1<f64>,
    ) -> Result<Option<DriftDerivResult>, String> {
        let x_v = self.x_transformed.matrixvectormultiply(v_k);
        let crate::pirls::DirectionalWorkingCurvature::Diagonal(mut neg_c_xv) =
            crate::pirls::directionalworking_curvature_from_c_array(&self.c_array, &x_v);
        neg_c_xv.mapv_inplace(|value| -value);
        FiniteSignedWeightsView::try_from_array(&neg_c_xv)?;
        Ok(Some(DriftDerivResult::Operator(Arc::new(DesignDriftOperator {
            x: Arc::new(self.x_transformed.clone()),
            moved: Vec::new(),
            cross: None,
            curvature: Some(gam_linalg::matrix::SignedWeightsArc::from_array(neg_c_xv)),
            penalty: None,
        }))))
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
//  Link-wiggle derivative provider (exact second-order Hessian corrections)
// ═══════════════════════════════════════════════════════════════════════════
