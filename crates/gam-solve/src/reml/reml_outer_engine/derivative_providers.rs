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

/// How `C = M_stationarity − M_logdet` moves with the outer coordinates and the mode.
pub enum ModeResponseMotion {
    /// `C` is constant.
    Constant,
    /// What the motion adds to the second mode response's right-hand side.
    Supplied(ModeResponseRhsCorrectionFn),
    /// `C` moves and the family has no derivatives of it (gam#2765).
    NotSupplied,
}

impl ModeResponseMotion {
    /// The motion, for a reader whose result is wrong without it.
    pub(crate) fn required(self) -> Result<Option<ModeResponseRhsCorrectionFn>, String> {
        match self {
            Self::Constant => Ok(None),
            Self::Supplied(motion) => Ok(Some(motion)),
            Self::NotSupplied => Err("the second mode response needs the motion of a curvature \
                                      whose derivatives the family does not supply"
                .to_string()),
        }
    }
}

/// `(v_k, v_l, u_kl)`: the mode responses `v = H⁻¹(A β̂) = −dβ̂/dθ` of two outer coordinates and
/// the second response `u_kl = d²β̂/dθ_k dθ_l`.
pub type PairResponse = (Array1<f64>, Array1<f64>, Array1<f64>);

/// What a volume `T^m` with `T = vᵀβ` adds to the criterion at the mode, and how its curvature moves.
///
/// The inner objective `G = F − m·ln T` has the mode and the curvature `H` that the solution states.
/// The integral of `e^{−F}` is that of `T^{−m}·e^{−G}`, so Laplace's rule at that mode gives
/// `G + m·ln T + ½log|H|`. In the coordinates `ln T` and what keeps its size as `T` shrinks, whose
/// Jacobian is `T^m`, this is Laplace's rule for `e^{−F}` itself.
#[derive(Clone, Debug)]
pub struct VolumeAtMode {
    power: f64,
    /// `m·ln T`.
    value: f64,
    /// `a = m·v/T`, the slope of `m·ln T` in `β`. The curvature of `−m·ln T` is `aaᵀ/m`.
    slope: Array1<f64>,
}

impl VolumeAtMode {
    /// The volume of power `m` along `v` where `T` is `size`.
    pub fn new(power: f64, direction: &Array1<f64>, size: f64) -> Self {
        Self { power, value: power * size.ln(), slope: direction * (power / size) }
    }

    pub(crate) fn value(&self) -> f64 {
        self.value
    }

    pub(crate) fn slope(&self) -> &Array1<f64> {
        &self.slope
    }

    /// The derivatives of `m·ln T(β̂(θ))` where the mode responds by `−v`: the first, and the second
    /// without the share of `β̈`.
    pub(crate) fn derivatives(&self, responses: &[Array1<f64>]) -> (Array1<f64>, Array2<f64>) {
        let rates = Array1::from_iter(responses.iter().map(|v| -self.slope.dot(v)));
        let pairs = Array2::from_shape_fn((rates.len(), rates.len()), |(i, j)| {
            -rates[i] * rates[j] / self.power
        });
        (rates, pairs)
    }

    fn first_rate(&self, delta: &Array1<f64>) -> f64 {
        -2.0 * self.slope.dot(delta) / self.power.powi(2)
    }

    fn second_rate(&self, u: &Array1<f64>, w: &Array1<f64>) -> f64 {
        6.0 * self.slope.dot(u) * self.slope.dot(w) / self.power.powi(3)
    }

    fn along_the_slope(&self, rate: f64) -> Array2<f64> {
        let column = self.slope.view().insert_axis(ndarray::Axis(1));
        rate * column.dot(&column.t())
    }

    /// `D_β(aaᵀ/m)[δ] = −2m(vᵀδ)·vvᵀ/T³`.
    pub fn first(&self, delta: &Array1<f64>) -> Array2<f64> {
        self.along_the_slope(self.first_rate(delta))
    }

    /// `D²_β(aaᵀ/m)[u, w] = 6m(vᵀu)(vᵀw)·vvᵀ/T⁴`.
    pub fn second(&self, u: &Array1<f64>, w: &Array1<f64>) -> Array2<f64> {
        self.along_the_slope(self.second_rate(u, w))
    }

    /// This curvature's share in [`HessianDerivativeProvider::second_traces`].
    pub fn second_traces(&self, factor: &Array2<f64>, pairs: &[PairResponse]) -> Vec<f64> {
        let through = factor.t().dot(&self.slope);
        let size = through.dot(&through);
        pairs
            .iter()
            .map(|(v_k, v_l, u_kl)| size * (self.first_rate(u_kl) + self.second_rate(v_k, v_l)))
            .collect()
    }
}

/// The `β`-derivatives of the curvature `H` a criterion prices, contracted with the motion of the
/// mode.
///
/// A Gaussian `H` does not move with `β`. A single-predictor GLM's moves through its working
/// weights, and a multi-predictor family's is the joint likelihood Hessian. `None` in an answer
/// means that direction moves nothing.
pub trait HessianDerivativeProvider: Send + Sync {
    /// Whether `H` moves with `β` at all.
    fn has_corrections(&self) -> bool;

    /// Whether many directions cost one pass over the rows, so a caller that can hold every
    /// answer asks for all of them in one call. Otherwise it may ask from many threads.
    fn batches(&self) -> bool {
        false
    }

    /// `D_βH[−v]` for each mode response `v`.
    fn first(&self, responses: &[Array1<f64>]) -> Result<Vec<Option<DriftDerivResult>>, String>;

    /// `D_βH[u_kl] + D²_βH[v_k, v_l]` for each pair.
    fn second(&self, pairs: &[PairResponse]) -> Result<Vec<Option<DriftDerivResult>>, String>;

    /// [`Self::second`], each applied to every column of `loads`.
    ///
    /// The constrained Laplace term reads every pair only against its few loads, so a provider
    /// that has the products without the `K(K+1)/2` drifts overrides this.
    fn second_applied(
        &self,
        pairs: &[PairResponse],
        loads: &Array2<f64>,
    ) -> Result<Vec<Option<Array2<f64>>>, String> {
        second_formed_and_applied(self, pairs, loads)
    }

    /// `tr(Fᵀ·C·F)` of each drift `C` of [`Self::second`], where `tr(G·A) = tr(Fᵀ·A·F)` for the
    /// log-determinant's kernel `G` (gam#2922). A row kernel contracts the fourth derivative with
    /// `F·Fᵀ` once per row and reads every pair off it. `None` without such a kernel.
    fn second_traces(
        &self,
        factor: &Array2<f64>,
        pairs: &[PairResponse],
    ) -> Result<Option<Vec<f64>>, String> {
        assert!(
            pairs.iter().all(|(v_k, _, _)| v_k.len() == factor.nrows()),
            "correction traces need the factor in coefficient space"
        );
        Ok(None)
    }

    /// How the mode response's operator moves beyond the criterion's.
    fn mode_response_motion(&self) -> ModeResponseMotion {
        ModeResponseMotion::Constant
    }

    /// The row weights of a single-predictor GLM, whose traces need no drift.
    fn scalar_glm_ingredients(&self) -> Option<ScalarGlmIngredients<'_>> {
        None
    }

    /// The volume beside the penalties, where the inner objective has one.
    fn volume(&self) -> Option<&VolumeAtMode> {
        None
    }
}

impl dyn HessianDerivativeProvider + '_ {
    /// [`HessianDerivativeProvider::first`] of one mode response.
    pub(crate) fn first_along(
        &self,
        response: &Array1<f64>,
    ) -> Result<Option<DriftDerivResult>, String> {
        Ok(self.first(std::slice::from_ref(response))?.pop().flatten())
    }
}

/// [`HessianDerivativeProvider::second_applied`] by forming each drift once, however many loads it
/// meets.
pub fn second_formed_and_applied<P: HessianDerivativeProvider + ?Sized>(
    provider: &P,
    pairs: &[PairResponse],
    loads: &Array2<f64>,
) -> Result<Vec<Option<Array2<f64>>>, String> {
    use rayon::iter::{IntoParallelRefIterator, ParallelIterator};
    let applied = |drift: Option<DriftDerivResult>| drift.map(|drift| drift.apply_to_columns(loads));
    if provider.batches() {
        return Ok(provider.second(pairs)?.into_iter().map(applied).collect());
    }
    pairs
        .par_iter()
        .map(|pair| {
            gam_problem::with_nested_parallel(|| {
                Ok(applied(provider.second(std::slice::from_ref(pair))?.pop().flatten()))
            })
        })
        .collect()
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
    fn has_corrections(&self) -> bool {
        false
    }

    fn first(&self, responses: &[Array1<f64>]) -> Result<Vec<Option<DriftDerivResult>>, String> {
        Ok(vec![None; responses.len()])
    }

    fn second(&self, pairs: &[PairResponse]) -> Result<Vec<Option<DriftDerivResult>>, String> {
        Ok(vec![None; pairs.len()])
    }
}

/// Single-predictor GLM derivative provider.
///
/// For non-Gaussian single-predictor models, the third-derivative correction is:
///   Cₖ = Xᵀ diag(c ⊙ X vₖ) X
/// where c is the first eta-derivative of the working curvature W(η),
/// and vₖ = H⁻¹(Aₖβ̂) is the mode response.
///
/// When the link is not canonical — probit, cloglog, mixture, or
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

impl SinglePredictorGlmDerivatives {
    /// `D_β(XᵀWX)[−v] = −Xᵀ diag(c ⊙ Xv) X`. It stays an operator because the log-determinant's
    /// traces must not read it from a dense matrix: see [`DesignDriftOperator`].
    fn first_along(&self, response: &Array1<f64>) -> Result<Option<DriftDerivResult>, String> {
        let x_v = self.x_transformed.matrixvectormultiply(response);
        let mut neg_c_xv = &self.c_array * &x_v;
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

    /// `Xᵀ diag(c ⊙ X u_kl + d ⊙ (X v_k) ⊙ (X v_l)) X` through the design's own products, so a
    /// large design is never densified.
    fn second_along(
        &self,
        (v_k, v_l, u_kl): &PairResponse,
    ) -> Result<Option<DriftDerivResult>, String> {
        let x_vk = self.x_transformed.matrixvectormultiply(v_k);
        let x_vl = self.x_transformed.matrixvectormultiply(v_l);
        let x_ukl = self.x_transformed.matrixvectormultiply(u_kl);

        let mut weights = &self.c_array * &x_ukl;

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
            .diag_xtw_x(&weights)
            .map_err(|e| format!("second-order curvature drift XᵀWX: {e}"))?;

        Ok(Some(DriftDerivResult::Dense(result)))
    }
}

impl HessianDerivativeProvider for SinglePredictorGlmDerivatives {
    fn has_corrections(&self) -> bool {
        true
    }

    fn first(&self, responses: &[Array1<f64>]) -> Result<Vec<Option<DriftDerivResult>>, String> {
        responses.iter().map(|response| self.first_along(response)).collect()
    }

    fn second(&self, pairs: &[PairResponse]) -> Result<Vec<Option<DriftDerivResult>>, String> {
        pairs.iter().map(|pair| self.second_along(pair)).collect()
    }

    fn mode_response_motion(&self) -> ModeResponseMotion {
        self.mode_response_rhs
            .clone()
            .map_or(ModeResponseMotion::Constant, ModeResponseMotion::Supplied)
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
