//! The location and scale of a score given the marginal-index span, `ζ = (z − m(C))/√v(C)`, and what
//! their estimation adds to the covariance of the fit (gam#905, gam#2484).

use super::*;

/// Relative ridge added to the weighted normal equations when regressing the
/// latent score on the marginal-index span for the conditional correction.
/// Stabilizes the solve when `a(C)` is rank-deficient or collinear (penalized
/// spline marginal indices routinely are) without materially biasing the
/// conditional mean/variance fit.
pub(crate) const AUTO_Z_CONDITIONAL_RIDGE_REL: f64 = 1.0e-8;

/// The map a fit applies to the latent score before the kernel runs. Only the
/// declared conditional location-scale law has one (gam#2926); every other law
/// is anchored on the score as given.
#[derive(Clone, Debug)]
pub enum LatentMeasureCalibration {
    None,
    ConditionalLocationScale(LatentZConditionalCalibration),
}

/// Conditional location-scale calibration of the latent score (#905):
/// `ζ = (z − m(C))/√v(C)` on the marginal-index span `a(C)`.
///
/// A conditional shift `E[z | C] = m(C) ≠ 0`, such as a mean that differs between
/// groups, passes every test of the pooled law of `z` and still puts `b(C)·m(C)`
/// into the influence channel `q`. No map of `z` alone fixes this: no transform
/// `T` depending only on the marginal `F_Z` can enforce `E[T(Z) | C] ≡ const` for
/// all joint laws.
///
/// `m` is the weighted ridge regression of `z` on `[1 | a(C)]`, and `log v` the
/// Gaussian maximum-likelihood log-linear fit of its residual on the same span
/// (gam#4019). The log link keeps `v` positive at every `C`; a linear `v` goes
/// non-positive at the low end of a span along which the variance grows convexly.
///
/// Two matched conditional moments do **not** make `ζ` standard normal (a two-point
/// residual law survives the correction unchanged in shape), so `ζ` is anchored on
/// its empirical law and never on the closed form (gam#2926). Persisted, so that
/// prediction rebuilds `a(C)` from the marginal design and applies the same map.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LatentZConditionalCalibration {
    /// Coefficients for the conditional mean `m(C) = β_m·[1 | a(C)]` over the
    /// basis `[1 | marginal-design row]`. Length `1 + basis_ncols` (leading
    /// entry is the intercept).
    pub mean_coeffs: Vec<f64>,
    /// Coefficients for the conditional log-variance
    /// `log v(C) = γ·[1 | a(C)]`. Length `1 + basis_ncols`, or empty when the
    /// conditional-variance block of the Rao gate was not significant
    /// (mean-only correction); then `v(C) ≡ homoskedastic_var`.
    pub log_var_coeffs: Vec<f64>,
    /// Number of marginal-design columns in the basis (excludes the leading
    /// intercept). The predict-time marginal design must present exactly this
    /// many columns.
    pub basis_ncols: usize,
    /// The constant conditional variance `v(C) ≡ Var(z | C)`, used when the
    /// conditional-variance block of the Rao gate was not significant.
    ///
    /// This is the *residual* variance of the conditional-mean regression,
    /// `Σ w (z − m̂(C))² / Σ w`, not the marginal variance of z (gam#2768). The
    /// identity that makes `q` the MARGINAL index,
    /// `E_ζ[Φ(q√(1+b²) + bζ)] = Φ(q)`, holds only at `Var(ζ|C) = 1`; at
    /// `Var(ζ|C) = v` it becomes `Φ(q√(1+b²)/√(1+b²v))`, a multiplicative
    /// distortion of every marginal coefficient. The marginal variance exceeds the
    /// residual one by `Var(m(C))`, exactly the structure the gate has just found.
    ///
    /// Its on-disk name is `global_var`.
    #[serde(rename = "global_var")]
    pub homoskedastic_var: f64,
    /// Weighted mean of the calibrated training sample (sanity-check, ≈ 0).
    pub post_mean: f64,
    /// Weighted SD of the calibrated training sample (sanity-check, ≈ 1).
    pub post_sd: f64,
    /// Joint first-stage (generated-regressor) sandwich covariance of
    /// `θ₁ = (mean_coeffs, variance stage)`, `dim θ₁ =` [`Self::theta1_dim`]. The
    /// variance stage is `log_var_coeffs`, or the estimated constant
    /// `log homoskedastic_var` when those are empty (gam#3030, gam#4019): both in
    /// log units, so the two are one parameterisation.
    ///
    /// The stages are not independent: the second fits the variance of the first's
    /// residual on the same basis, so the stacked bread is block lower-triangular
    /// and the meat has a cross-block proportional to the residual's third moment
    /// (gam#2484). Built as `ΨᵀΨ` from `stacked_first_stage_row_influence`.
    ///
    /// Fit-time only: prediction applies the map and never reads its uncertainty.
    pub theta1_cov: Array2<f64>,
}

impl LatentZConditionalCalibration {
    #[inline]
    pub(crate) fn affine(coeffs: &[f64], a_row: ArrayView1<'_, f64>) -> f64 {
        let mut acc = coeffs[0];
        for (c, &x) in coeffs[1..].iter().zip(a_row.iter()) {
            acc += c * x;
        }
        acc
    }

    pub(crate) fn conditional_mean(&self, a_row: ArrayView1<'_, f64>) -> f64 {
        Self::affine(&self.mean_coeffs, a_row)
    }

    pub(crate) fn conditional_var(&self, a_row: ArrayView1<'_, f64>) -> f64 {
        if self.log_var_coeffs.is_empty() {
            self.homoskedastic_var
        } else {
            Self::affine(&self.log_var_coeffs, a_row).exp()
        }
    }

    /// Apply `ζ = (z − m(C))/√v(C)` to a batch. `a_block` is the marginal
    /// design (`n × basis_ncols`); `z` is the (normalized) latent score. Used
    /// at both training and predict time, so the map is identical. Crate-private:
    /// every reader goes through the fitted latent score map
    /// (`FittedLatentScoreMap`, gam#3016), outside the crate through
    /// `FittedModel::fitted_latent_score`.
    pub(crate) fn apply(
        &self,
        z: ArrayView1<'_, f64>,
        a_block: ArrayView2<'_, f64>,
    ) -> Result<Array1<f64>, String> {
        if a_block.ncols() != self.basis_ncols {
            return Err(format!(
                "conditional latent calibration expects {} basis columns, got {}",
                self.basis_ncols,
                a_block.ncols()
            ));
        }
        if a_block.nrows() != z.len() {
            return Err(format!(
                "conditional latent calibration row mismatch: z={}, basis rows={}",
                z.len(),
                a_block.nrows()
            ));
        }
        if self.mean_coeffs.len() != self.basis_ncols + 1 {
            return Err(format!(
                "conditional latent calibration mean coefficient length {} != basis_ncols+1 ({})",
                self.mean_coeffs.len(),
                self.basis_ncols + 1
            ));
        }
        let mut out = Array1::<f64>::zeros(z.len());
        for i in 0..z.len() {
            let a_row = a_block.row(i);
            if !z[i].is_finite() {
                return Err(format!(
                    "conditional latent calibration: z[{i}] = {} not finite",
                    z[i]
                ));
            }
            let m = self.conditional_mean(a_row);
            let v = self.conditional_var(a_row);
            if !(v.is_finite() && v > 0.0) {
                return Err(format!(
                    "conditional latent calibration produced non-positive variance {v} at row {i}"
                ));
            }
            let zeta = (z[i] - m) / v.sqrt();
            if !zeta.is_finite() {
                return Err(format!(
                    "conditional latent calibration produced non-finite zeta at row {i}"
                ));
            }
            out[i] = zeta;
        }
        Ok(out)
    }

    /// Dimension of the first-stage parameter vector `θ₁ = (mean_coeffs,
    /// variance stage)` whose estimation uncertainty the generated-regressor
    /// correction propagates: `len(mean_coeffs) + len(log_var_coeffs)` when the
    /// Breusch-Pagan stage fired, otherwise `len(mean_coeffs) + 1` -- the
    /// constant `log homoskedastic_var` is estimated too (gam#3030).
    pub fn theta1_dim(&self) -> usize {
        self.mean_coeffs.len() + self.variance_stage_dim()
    }

    /// Width of the variance stage in `θ₁`: `len(log_var_coeffs)`, or 1 for the
    /// estimated constant `log homoskedastic_var`.
    fn variance_stage_dim(&self) -> usize {
        if self.log_var_coeffs.is_empty() {
            1
        } else {
            self.log_var_coeffs.len()
        }
    }

    /// Per-row sensitivity `∂ζ_i/∂θ₁` of the calibrated score to the first-stage
    /// calibration parameters, stacked as `[∂ζ/∂mean_coeffs | ∂ζ/∂variance]`
    /// (length [`Self::theta1_dim`]). With `ζ = (z − m(C))/√v(C)`,
    /// `A_i = [1 | a(C_i)]`, `m = A_iᵀ·mean_coeffs`:
    ///
    ///   `∂ζ/∂m = −1/√v`,  `∂ζ/∂log v = −(z − m)/(2√v) = −ζ/2`,
    ///
    /// and by the chain rule `∂ζ/∂mean_coeffs = (∂ζ/∂m)·A_i`. The variance
    /// block is `(∂ζ/∂log v)·A_i` for the fitted `log v = A_iᵀ·log_var_coeffs`,
    /// and the single entry `∂ζ/∂log v` for the constant
    /// `log v = log homoskedastic_var` (gam#3030, gam#4019). The applied map is
    /// smooth in every parameter at every row, so no row is exempt. `z` is the
    /// (normalized) raw latent score at this row.
    pub fn zeta_theta1_jacobian_row(&self, z: f64, a_row: ArrayView1<'_, f64>) -> Vec<f64> {
        let m = self.conditional_mean(a_row);
        let v = self.conditional_var(a_row);
        let inv_sqrt_v = 1.0 / v.sqrt();
        // Intercept-augmented basis row A_i = [1 | a(C_i)].
        let mut out = Vec::with_capacity(self.theta1_dim());
        let dzeta_dm = -inv_sqrt_v;
        out.push(dzeta_dm); // intercept column of A
        for &x in a_row.iter() {
            out.push(dzeta_dm * x);
        }
        let dzeta_dlog_v = -0.5 * (z - m) * inv_sqrt_v;
        out.push(dzeta_dlog_v);
        if !self.log_var_coeffs.is_empty() {
            for &x in a_row.iter() {
                out.push(dzeta_dlog_v * x);
            }
        }
        out
    }

    /// Joint first-stage covariance `V₁` of `θ₁`, ordered to match
    /// [`Self::zeta_theta1_jacobian_row`]: the stacked sandwich `ΨᵀΨ` of
    /// `stacked_first_stage_row_influence`, which is NOT block-diagonal off a
    /// Gaussian residual (gam#2484).
    pub fn theta1_covariance(&self) -> Array2<f64> {
        self.theta1_cov.clone()
    }

    /// Murphy–Topel generated-regressor correction term for the second-stage
    /// slope covariance. Given the second-stage information `H_β` (the penalized
    /// joint Hessian of the slope fit, whose inverse is the naive `V_β`) and the
    /// cross-derivative `G = ∂(score_β)/∂θ₁` (`p_β × dim θ₁`), the corrected
    /// covariance is
    ///
    ///   `V_β = V_β^naive + (H_β⁻¹ G) V₁ (H_β⁻¹ G)ᵀ`.
    ///
    /// This returns the additive rank-`dim θ₁` term `(H_β⁻¹ G) V₁ (H_β⁻¹ G)ᵀ`
    /// given the already-formed `hbeta_inv_g = H_β⁻¹ G` (`p_β × dim θ₁`). The
    /// caller forms `G` by accumulating the per-row slope-score sensitivity to
    /// `ζ_i` times [`Self::zeta_theta1_jacobian_row`] (chain rule
    /// `∂score_β/∂θ₁ = Σ_i (∂score_β/∂ζ_i) (∂ζ_i/∂θ₁)`).
    pub fn generated_regressor_term(&self, hbeta_inv_g: ArrayView2<'_, f64>) -> Array2<f64> {
        let v1 = self.theta1_covariance();
        hbeta_inv_g.dot(&v1).dot(&hbeta_inv_g.t())
    }

    /// The full Murphy–Topel generated-regressor correction `(Vb·G)·V₁·(Vb·G)ᵀ`
    /// for the second-stage slope covariance.
    ///
    /// `score_zeta_sensitivity` (`n × p_β`) has row `i` = `s_i = ∂score_β,i/∂ζ_i`,
    /// the mixed `(β, ζ)` second derivative of the warped row kernel contracted
    /// through the slope design, at the converged `β̂` and in the same reduced frame
    /// as `vb`. `G = Σ_i s_i·(∂ζ_i/∂θ₁)ᵀ` with `∂ζ_i/∂θ₁ =`
    /// [`Self::zeta_theta1_jacobian_row`]`(z_i, a_row_i)`, and the naive covariance
    /// `vb` (`p_β × p_β`) IS `H_β⁻¹`, so `H_β⁻¹G = Vb·G`. `z` is the normalized
    /// latent score and `a_block` the marginal design (`n × basis_ncols`).
    ///
    /// The term is PSD (a congruence of the PSD `V₁`): the corrected slope SE is
    /// never below the naive one, and equals it when no row's slope score responds
    /// to `ζ` (`G = 0`).
    pub fn generated_regressor_correction(
        &self,
        score_zeta_sensitivity: ArrayView2<'_, f64>,
        z: ArrayView1<'_, f64>,
        a_block: ArrayView2<'_, f64>,
        vb: ArrayView2<'_, f64>,
    ) -> Result<Array2<f64>, String> {
        self.check_generated_regressor_inputs(score_zeta_sensitivity, z, a_block, vb)?;
        // `G = Σ_i s_i ⊗ (∂ζ_i/∂θ₁) = Sᵀ·J`: `J` is formed row by row in
        // O(n·dim θ₁), and one matrix product replaces the O(n·p_β·dim θ₁) loop,
        // which dominated the correction at n ≈ 2e5.
        let j_mat = self.build_zeta_theta1_jacobian(z, a_block);
        let vb_g = self.beta_theta1_sensitivity(score_zeta_sensitivity, j_mat.view(), vb)?;
        Ok(self.generated_regressor_term(vb_g.view()))
    }

    /// The generated-regressor correction when the second-stage latent measure
    /// is ITSELF estimated from the calibrated score, as the global-empirical
    /// grid is (gam#3452).
    ///
    /// [`Self::generated_regressor_correction`] propagates `δθ₁` alone: the rows
    /// move with `θ₁`, and the grid moves with them through `D` (which
    /// `score_zeta_sensitivity` already carries). The grid has a sampling error
    /// of its own, though. At the true `θ₁` it is the equal-mass compression of
    /// the EMPIRICAL law of `ζ`, not of its population law, and the second-stage
    /// estimand is defined at the population grid. That error is a function of
    /// the same rows as `δθ₁`, so the two cannot be added as independent
    /// covariances; they are summed row by row and the Gram is taken once:
    ///
    /// ```text
    /// φ_i = G·ψ_i + g_i ,   Cov(β̂) ⊇ Vb·(Σ_i φ_i φ_iᵀ)·Vb
    /// ```
    ///
    /// with `ψ_i` the stacked first-stage row influence
    /// ([`Self::theta1_row_influence`]), `G = Sᵀ·J` as in the closed form, and
    /// `g_i` (`measure_influence`, `n × p_β`) the score's response to row `i`'s
    /// influence on the grid, from
    /// [`empirical_measure_sensitivity::EmpiricalZGridBuild::node_sampling_influence`].
    /// With `g = 0` this is exactly `(Vb·G)·V₁·(Vb·G)ᵀ`. The cross term with
    /// the second-stage score is zero: that score has conditional mean zero
    /// given the rows' covariates and scores at the true parameters.
    ///
    /// `weights` are the prior weights the calibration was fitted with.
    pub(crate) fn generated_regressor_correction_with_measure_influence(
        &self,
        score_zeta_sensitivity: ArrayView2<'_, f64>,
        z: ArrayView1<'_, f64>,
        a_block: ArrayView2<'_, f64>,
        weights: ArrayView1<'_, f64>,
        vb: ArrayView2<'_, f64>,
        measure_influence: ArrayView2<'_, f64>,
    ) -> Result<Array2<f64>, String> {
        self.check_generated_regressor_inputs(score_zeta_sensitivity, z, a_block, vb)?;
        if measure_influence.dim() != score_zeta_sensitivity.dim() {
            return Err(format!(
                "generated_regressor_correction: the measure influence is {:?}, the score \
                 sensitivity {:?}",
                measure_influence.dim(),
                score_zeta_sensitivity.dim()
            ));
        }
        let j_mat = self.build_zeta_theta1_jacobian(z, a_block);
        let g = gam_linalg::faer_ndarray::fast_atb(&score_zeta_sensitivity, &j_mat);
        let psi = self.theta1_row_influence(z, a_block, weights)?;
        let mut phi = psi.dot(&g.t());
        phi += &measure_influence;
        let meat = gam_linalg::faer_ndarray::fast_ata(&phi);
        let mut correction = vb.dot(&meat).dot(&vb.t());
        gam_linalg::matrix::symmetrize_in_place(&mut correction);
        if correction.iter().any(|value| !value.is_finite()) {
            return Err("generated_regressor_correction is non-finite".to_string());
        }
        Ok(correction)
    }

    /// Per-row first-stage influence `Ψ` (`n × dim θ₁`) of this calibration on
    /// the rows it was fitted to: [`stacked_first_stage_row_influence`] at the
    /// stored coefficients, so `ΨᵀΨ` is `theta1_cov`. Recomputed rather than
    /// stored because it is `O(n)` and fit-time only.
    ///
    /// The residuals are those of the stored map: `û = z − Aᵀβ_m`, and
    /// `r = û² − Bᵀβ_v` fired or `û² − Σwû²/Σw` (the raw, unfloored constant
    /// stage) not.
    pub(crate) fn theta1_row_influence(
        &self,
        z: ArrayView1<'_, f64>,
        a_block: ArrayView2<'_, f64>,
        weights: ArrayView1<'_, f64>,
    ) -> Result<Array2<f64>, String> {
        let n = z.len();
        if a_block.nrows() != n || weights.len() != n || a_block.ncols() != self.basis_ncols {
            return Err(format!(
                "first-stage row influence shape mismatch: z={n}, weights={}, basis {}x{} \
                 (expected {} columns)",
                weights.len(),
                a_block.nrows(),
                a_block.ncols(),
                self.basis_ncols
            ));
        }
        let basis = build_intercept_basis(a_block);
        let (_, normal) = conditional_calibration_ridge_system(basis.view(), weights.view());
        let mean_residuals: Vec<f64> = (0..n)
            .map(|i| z[i] - self.conditional_mean(a_block.row(i)))
            .collect();
        // The `v_i` are read off this calibration's own applied map
        // (`conditional_var`), so the influence and the map it describes cannot
        // be built from different variances. The branch below chooses only the
        // basis the variance stage was fitted on; the variance score itself,
        // `r_i = û_i²/v_i − 1`, is formed inside
        // [`stacked_first_stage_row_influence`] from these `v_i` (gam#4019).
        let var_fitted: Vec<f64> = (0..n)
            .map(|i| self.conditional_var(a_block.row(i)))
            .collect();
        let constant_var_basis;
        let var_basis = if self.log_var_coeffs.is_empty() {
            // gam#3030: the constant `log v̂` is the same Gaussian likelihood on
            // the column of ones, and it is no less estimated:
            // `∂ζ/∂log v̂ = −ζ/2` is O(1), so dropping it would understate the
            // slope variance by a term of the SAME order as the mean stage's.
            constant_var_basis = Array2::<f64>::ones((n, 1));
            constant_var_basis.view()
        } else {
            // The Breusch-Pagan stage on the mean basis.
            basis.view()
        };
        stacked_first_stage_row_influence(
            basis.view(),
            var_basis,
            weights,
            &mean_residuals,
            &var_fitted,
            &normal,
        )
    }

    /// Shape checks shared by both generated-regressor corrections, including
    /// the refusal of an absent or pre-gam#3030 first-stage covariance.
    fn check_generated_regressor_inputs(
        &self,
        score_zeta_sensitivity: ArrayView2<'_, f64>,
        z: ArrayView1<'_, f64>,
        a_block: ArrayView2<'_, f64>,
        vb: ArrayView2<'_, f64>,
    ) -> Result<(), String> {
        let n = score_zeta_sensitivity.nrows();
        let p_beta = score_zeta_sensitivity.ncols();
        if z.len() != n || a_block.nrows() != n {
            return Err(format!(
                "generated_regressor_correction row mismatch: score_zeta_sensitivity rows={n}, \
                 z={}, a_block rows={}",
                z.len(),
                a_block.nrows()
            ));
        }
        if a_block.ncols() != self.basis_ncols {
            return Err(format!(
                "generated_regressor_correction expects {} basis columns, got {}",
                self.basis_ncols,
                a_block.ncols()
            ));
        }
        if vb.nrows() != p_beta || vb.ncols() != p_beta {
            return Err(format!(
                "generated_regressor_correction: vb must be {p_beta}×{p_beta}, got {}×{}",
                vb.nrows(),
                vb.ncols()
            ));
        }
        // gam#2484: an ill-shaped first-stage covariance is refused, because leaving
        // the term out would understate the interval by exactly the amount the
        // correction exists to add.
        let dim_theta1 = self.theta1_dim();
        if self.theta1_cov.nrows() != dim_theta1 || self.theta1_cov.ncols() != dim_theta1 {
            return Err(format!(
                "generated_regressor_correction: the first-stage covariance is {}×{} but \
                 theta1 has dimension {dim_theta1}",
                self.theta1_cov.nrows(),
                self.theta1_cov.ncols()
            ));
        }
        Ok(())
    }

    /// Per-row ζ-Jacobian matrix `J` (`n × dim θ₁`, row `i` = `∂ζ_i/∂θ₁`) built
    /// row-by-row from [`Self::zeta_theta1_jacobian_row`].
    pub(super) fn build_zeta_theta1_jacobian(
        &self,
        z: ArrayView1<'_, f64>,
        a_block: ArrayView2<'_, f64>,
    ) -> Array2<f64> {
        let n = a_block.nrows();
        let dim_theta1 = self.theta1_dim();
        let mut j_mat = Array2::<f64>::zeros((n, dim_theta1));
        for i in 0..n {
            let j_zeta_row = self.zeta_theta1_jacobian_row(z[i], a_block.row(i));
            assert_eq!(
                j_zeta_row.len(),
                dim_theta1,
                "J_zeta row width must match the first-stage hyperparameter dimension"
            );
            let mut dst = j_mat.row_mut(i);
            for (slot, jz) in dst.iter_mut().zip(j_zeta_row.into_iter()) {
                *slot = jz;
            }
        }
        j_mat
    }

    /// Signed first-order sensitivity `∂β̂/∂θ₁ = Vb·G` (`p_β × dim θ₁`) of the
    /// converged second-stage slope to the first-stage calibration parameters,
    /// the SIGNED quantity the Murphy–Topel correction is built from.
    ///
    /// `G = Sᵀ·J = Σ_i s_i ⊗ (∂ζ_i/∂θ₁)` with `s_i = ∂score_β,i/∂ζ_i` the
    /// LOG-LIKELIHOOD-score sensitivity (the sign convention #1131 fixes at the
    /// source in [`gradient_paths::rigid_standard_normal_mixed_z_sensitivity`]),
    /// and `Vb = H_β⁻¹` the NLL-Hessian inverse. Under this convention the
    /// implicit-function theorem on `∂(log L)/∂β = 0` gives
    /// `∂β̂/∂θ₁ = +H_β⁻¹·G = +Vb·G`, so the returned matrix matches the finite
    /// difference of the refit slope in θ₁ in BOTH sign and magnitude — unlike
    /// the PSD correction term [`Self::generated_regressor_correction`], which is
    /// invariant to this sign. `j_zeta` is the per-row ζ-Jacobian matrix
    /// (`n × dim θ₁`, row `i` = `∂ζ_i/∂θ₁`).
    pub(super) fn beta_theta1_sensitivity(
        &self,
        score_zeta_sensitivity: ArrayView2<'_, f64>,
        j_zeta: ArrayView2<'_, f64>,
        vb: ArrayView2<'_, f64>,
    ) -> Result<Array2<f64>, String> {
        // G = Sᵀ·J (p_β × dim θ₁) via the SIMD/GPU-routed cross product.
        let g = gam_linalg::faer_ndarray::fast_atb(&score_zeta_sensitivity, &j_zeta);
        // Vb·G = H_β⁻¹·G (vb is the naive reduced-frame covariance the fit
        // already produced — reused, never recomputed).
        Ok(vb.dot(&g))
    }
}

/// `M⁺` for a weighted-ridge normal matrix `M = AᵀWA + λR`, in RAW coordinates,
/// computed on the Jacobi-preconditioned matrix.
///
/// Pseudo-inverse rather than inverse: identifiable directions get the usual
/// `(λ_eff)⁻¹` weight, and directions `A` does not identify are zeroed -- they
/// carry no asymptotic distribution, so `V₁` is zero there and the Murphy-Topel
/// propagation through identifiable functionals of β stays finite. The ordinary
/// inverse let an unregularized direction's `1/ε` blow the sandwich through the
/// f64 range whenever a wide marginal-index span had a near-null direction (the
/// bug behind "conditional latent calibration sandwich covariance is
/// non-finite" on wide rank-deficient duchon/spline conditioning).
///
/// Jacobi preconditioning. When the conditioning basis spans many orders of
/// magnitude -- a power-9 Duchon RBF over 16 standardized PCs produces columns
/// differing by ~30 decades -- the relative truncation tolerance is set by
/// `λ_max(M)`, so an identified small-scale direction can be dropped while a
/// near-null one is kept. Precondition by `S = diag(1/√M_jj)`: because the
/// ridge penalty diagonal is the weighted Gram diagonal itself
/// (`R_jj = (AᵀWA)_jj`), `M̃ = S·M·S` has exact unit diagonal and
/// `M̃ = C + (λ/(1+λ))·I` with `C` the basis correlation matrix, so
/// `λ_min(M̃) ≥ λ/(1+λ)` even for a fully collinear basis. That clears the
/// formation band `jacobi_scaled_normal_relative_cutoff` whenever `n·p` stays
/// below about `λ/u`, so no direction is spuriously dropped and
/// `M⁺ = S·M̃⁻¹·S = M⁻¹`. The same holds for the constant variance stage's
/// `1 × 1` normal matrix `Σ w`, where `M̃ = 1`.
///
/// Returning `M⁺` in raw coordinates loses nothing to the scaling: in a raw
/// product `(M⁺ X)_ij = Σ_k M⁺_ik X_kj` against a matrix `X` carried in the
/// dual scale, every term carries the same factor `S_ii/S_jj`, so no sum mixes
/// scales. `rows` is the number of observation rows `M` was accumulated over.
pub(crate) fn preconditioned_normal_pseudoinverse(
    normal_matrix: &Array2<f64>,
    rows: usize,
) -> Result<Array2<f64>, String> {
    let p = normal_matrix.nrows();
    if normal_matrix.ncols() != p {
        return Err(format!(
            "stacked first-stage sandwich needs a square normal matrix, got {}x{}",
            normal_matrix.nrows(),
            normal_matrix.ncols()
        ));
    }
    let mut m_sym = normal_matrix.clone();
    gam_linalg::matrix::symmetrize_in_place(&mut m_sym);
    // A column that is zero on every row is no direction: its diagonal holds at
    // most the ridge on its floored penalty, below the normal range, and `1/M_jj`
    // is infinite.
    let scale: Vec<f64> = (0..p)
        .map(|j| match m_sym[[j, j]] {
            mass if mass > f64::MIN_POSITIVE => 1.0 / mass.sqrt(),
            _ => 0.0,
        })
        .collect();
    let mut m_scaled = m_sym;
    for i in 0..p {
        for j in 0..p {
            m_scaled[[i, j]] *= scale[i] * scale[j];
        }
    }
    // Symmetrized, then scaled by the commutative `scale[i]·scale[j]`: mirrored.
    let (_, mut pinv) = gam_linalg::utils::rank_certified_psd_pseudoinverse(
        &m_scaled,
        gam_linalg::roundoff::SymmetricAssembly::Mirrored,
        jacobi_scaled_normal_relative_cutoff(rows, p),
    )
    .map_err(|e| format!("stacked first-stage sandwich pseudo-inverse failed: {e}"))?;
    for i in 0..p {
        for j in 0..p {
            pinv[[i, j]] *= scale[i] * scale[j];
        }
    }
    Ok(pinv)
}

/// Relative eigenvalue cutoff for the Jacobi-scaled weighted-ridge normal matrix
/// `M̃ = S·(AᵀWA + λR)·S`, `S = diag(1/√M_jj)`: its formation band against
/// `λ_max(M̃)`.
///
/// Each entry of `M` sums `rows` products `a_ij·(w_i·a_ik)`, two roundings each,
/// and the scaling adds four more. With non-negative weights that gives
/// `|E_jk| ≤ γ_{rows+6}·√(M̃_jj·M̃_kk) ≤ γ_{rows+6}` and
/// `‖E‖₂ ≤ ‖E‖_F ≤ p·γ_{rows+6}`, while `λ_max(M̃) ≥ max_j M̃_jj = 1`. The
/// `p·ε` term is the eigensolver's backward error. An eigenvalue at or below
/// the cutoff is not resolved from rounding, so its direction is not identified.
fn jacobi_scaled_normal_relative_cutoff(rows: usize, p: usize) -> f64 {
    gam_linalg::roundoff::accumulation_growth(rows + 6) * p as f64 + p as f64 * f64::EPSILON
}

/// Inverse bread `J⁻¹` of the STACKED first-stage estimating system of
/// `θ₁ = (β_m, γ)`, the conditional mean then the conditional log-variance
/// (gam#2484, gam#3047, gam#3030, gam#4019).
///
/// With `A` the mean basis `[1 | a(C)]`, `B` the variance basis, `W = diag(w)`,
/// `û_i = z_i − A_iᵀβ_m` and `v_i = exp(B_iᵀγ)`, the stages solve
///
/// ```text
/// ψ^m = Σ_i w_i A_i û_i − λR_m β_m = 0      ψ^v = Σ_i w_i B_i (û_i²/v_i − 1) = 0
/// ```
///
/// the ridge-stabilised mean regression and the Gaussian log-linear variance
/// score, whose root
/// [`conditional_score_covariance::fisher_score_log_linear_variance`] returns (the ridge of
/// its scoring step damps the step and never moves the root, so `ψ^v` carries
/// no penalty). With `M = AᵀWA + λR_m`, the observed variance information
/// `N = −∂ψ^v/∂γ = Σ_i w_i (û_i²/v_i) B_i B_iᵀ` and
/// `M_vm = ∂ψ^v/∂β_m = −2·Σ_i w_i (û_i/v_i) B_i A_iᵀ`, the bread is
///
/// ```text
/// J = −∂ψ/∂θ₁ = [  M      0 ]        J⁻¹ = [ M⁻¹   0   ]   K = N⁻¹·M_vm·M⁻¹
///               [ −M_vm   N ]              [ K     N⁻¹ ]
/// ```
///
/// (the lower-left block of `J·J⁻¹` is `−M_vm·M⁻¹ + N·K = 0`). The sign of `K`
/// is the whole of gam#3047: the variance stage's response to a mean-stage
/// error is `dγ̂ = N⁻¹·M_vm·dβ̂_m`, and `M_vm` is already the NEGATIVE of the
/// weighted `û/v`-Gram, so a second minus reverses the direction in which a
/// mean-stage error moves `γ̂`. A reversed `K` leaves the covariance PSD and
/// the diagonal blocks plausible, which is why only a refit of the system
/// itself pins it.
///
/// Two variance stages share this system:
///
///   - the Breusch-Pagan stage fired: `B = A` and `v_i` is the fitted
///     `exp(A_iᵀγ̂)`;
///   - it did not: `log v̂ = log(Σwû²/Σw)` is still ESTIMATED (gam#3030), and is
///     the same score on `B = 1` with `v_i ≡ v̂`, where `N = Σwû²/v̂ = Σw`.
///
/// `M⁺` and `N⁺` are [`preconditioned_normal_pseudoinverse`]; the pseudo-inverse
/// solves `J` exactly on the identified span, which is the only span on which
/// the Murphy-Topel propagation is defined. `var_fitted` are the `v_i`.
pub(crate) fn stacked_first_stage_inverse_bread(
    mean_basis: ArrayView2<'_, f64>,
    var_basis: ArrayView2<'_, f64>,
    weights: ArrayView1<'_, f64>,
    mean_residuals: &[f64],
    var_fitted: &[f64],
    mean_normal: &Array2<f64>,
) -> Result<Array2<f64>, String> {
    let n = mean_basis.nrows();
    let p = mean_basis.ncols();
    let q = var_basis.ncols();
    if var_basis.nrows() != n
        || mean_residuals.len() != n
        || var_fitted.len() != n
        || weights.len() != n
    {
        return Err(format!(
            "stacked first-stage bread length mismatch: mean basis rows={n}, variance basis \
             rows={}, mean_residuals={}, var_fitted={}, weights={}",
            var_basis.nrows(),
            mean_residuals.len(),
            var_fitted.len(),
            weights.len()
        ));
    }
    if mean_normal.dim() != (p, p) {
        return Err(format!(
            "stacked first-stage bread normal-matrix shape mismatch: mean basis cols={p}, mean \
             normal {:?}",
            mean_normal.dim()
        ));
    }
    if let Some((row, &v)) = var_fitted
        .iter()
        .enumerate()
        .find(|&(_, &v)| !(v.is_finite() && v > 0.0))
    {
        return Err(format!(
            "stacked first-stage bread: fitted conditional variance {v} at row {row} is not a \
             positive finite variance"
        ));
    }
    let m_pinv = preconditioned_normal_pseudoinverse(mean_normal, n)?;

    // N = Bᵀ diag(w û²/v) B  (q × q) and M_vm = −2·Bᵀ diag(w û/v) A  (q × p).
    let mut info_scaled_var_basis = var_basis.to_owned();
    let mut cross_scaled_mean_basis = mean_basis.to_owned();
    for i in 0..n {
        let standardized = mean_residuals[i] / var_fitted[i];
        let info_scale = weights[i] * mean_residuals[i] * standardized;
        let cross_scale = -2.0 * weights[i] * standardized;
        info_scaled_var_basis
            .row_mut(i)
            .iter_mut()
            .for_each(|entry| *entry *= info_scale);
        cross_scaled_mean_basis
            .row_mut(i)
            .iter_mut()
            .for_each(|entry| *entry *= cross_scale);
    }
    let var_normal = var_basis.t().dot(&info_scaled_var_basis);
    let n_pinv = preconditioned_normal_pseudoinverse(&var_normal, n)?;
    let m_vm = var_basis.t().dot(&cross_scaled_mean_basis);
    let k = n_pinv.dot(&m_vm).dot(&m_pinv);

    let mut j_inv = Array2::<f64>::zeros((p + q, p + q));
    j_inv.slice_mut(s![..p, ..p]).assign(&m_pinv);
    j_inv.slice_mut(s![p.., ..p]).assign(&k);
    j_inv.slice_mut(s![p.., p..]).assign(&n_pinv);
    Ok(j_inv)
}

/// `V₁ = ΨᵀΨ` for a first-stage row influence `Ψ`, refused when non-finite.
fn first_stage_covariance_from_row_influence(psi: &Array2<f64>) -> Result<Array2<f64>, String> {
    let mut v1 = gam_linalg::faer_ndarray::fast_ata(psi);
    gam_linalg::matrix::symmetrize_in_place(&mut v1);
    if v1.iter().any(|value| !value.is_finite()) {
        return Err("stacked first-stage sandwich covariance is non-finite".to_string());
    }
    Ok(v1)
}

/// Per-row influence `Ψ` (`n × (p+q)`) of the stacked first stage
/// [`stacked_first_stage_inverse_bread`] documents: row `i` is
/// `ψ_i = J⁻¹ S_i` with `S_i = [w_i û_i A_iᵀ | w_i r_i B_iᵀ]` and
/// `r_i = û_i²/v_i − 1`, the Gaussian log-linear variance score (gam#4019), so
/// that `θ̂₁ − θ₁ = Σ_i ψ_i + o_p(n^{-1/2})` and `V₁ = ΨᵀΨ = J⁻¹ Ω J⁻ᵀ` with the
/// robust (HC0) meat `Ω = SᵀS`. `var_fitted` are the `v_i`; `r_i` is formed here
/// rather than supplied, so the meat and the bread
/// [`stacked_first_stage_inverse_bread`] builds cannot read different variances.
///
/// Both off-diagonal channels, `M_vm` in the bread and `Ω_mv ∝ E[û³]` in the
/// meat, vanish for a Gaussian residual and neither vanishes on the branch this
/// serves (gam#2484). The mean block is the standalone HC0 sandwich `M⁺ Ω_mm M⁺`
/// exactly, because `J⁻¹` is block lower-triangular.
///
/// The covariance alone cannot combine the first stage with a second
/// influence that is a function of the same rows -- the sampling error of the
/// global-empirical latent measure built from `ζ` (gam#3452). The row influence
/// can: the total per-row influence is summed before the Gram is taken, so
/// every cross-covariance between the two channels is carried exactly.
pub(crate) fn stacked_first_stage_row_influence(
    mean_basis: ArrayView2<'_, f64>,
    var_basis: ArrayView2<'_, f64>,
    weights: ArrayView1<'_, f64>,
    mean_residuals: &[f64],
    var_fitted: &[f64],
    mean_normal: &Array2<f64>,
) -> Result<Array2<f64>, String> {
    let n = mean_basis.nrows();
    let p = mean_basis.ncols();
    let q = var_basis.ncols();
    let j_inv = stacked_first_stage_inverse_bread(
        mean_basis,
        var_basis,
        weights,
        mean_residuals,
        var_fitted,
        mean_normal,
    )?;
    let mut scores = Array2::<f64>::zeros((n, p + q));
    for i in 0..n {
        let mean_scale = weights[i] * mean_residuals[i];
        let var_scale =
            weights[i] * (mean_residuals[i] * mean_residuals[i] / var_fitted[i] - 1.0);
        for j in 0..p {
            scores[[i, j]] = mean_scale * mean_basis[[i, j]];
        }
        for j in 0..q {
            scores[[i, p + j]] = var_scale * var_basis[[i, j]];
        }
    }
    let psi = scores.dot(&j_inv.t());
    if psi.iter().any(|value| !value.is_finite()) {
        return Err("stacked first-stage row influence is non-finite".to_string());
    }
    Ok(psi)
}

/// The weighted-ridge system of the conditional calibration's mean stage on the
/// basis `A = [1 | a(C)]`: the per-column penalty `R = diag(Σ_i w_i A_ij²)` and
/// the normal matrix `M = AᵀWA + λR`, `λ = AUTO_Z_CONDITIONAL_RIDGE_REL`.
///
/// One definition, read by the fit and by the row influence the correction
/// recomputes at the seam, so the two cannot drift apart.
fn conditional_calibration_ridge_system(
    basis: ArrayView2<'_, f64>,
    weights: ArrayView1<'_, f64>,
) -> (Array2<f64>, Array2<f64>) {
    // Per-column Tikhonov penalty scaled by the weighted Gram diagonal, so the
    // ridge is *relative* to each column's scale (a 1e-8 absolute ridge would
    // be negligible against an O(n) Gram and would not stabilize a
    // rank-deficient penalized-spline marginal index). `diag_jj = Σ_i w_i a_ij²`;
    // floored positive so the all-zero (already-dropped) directions still
    // receive a finite ridge and the factorization cannot fail.
    let mut penalty = Array2::<f64>::zeros((basis.ncols(), basis.ncols()));
    for j in 0..basis.ncols() {
        let diag_jj = basis
            .column(j)
            .iter()
            .zip(weights.iter())
            .map(|(&x, &w)| w * x * x)
            .sum::<f64>()
            .max(f64::MIN_POSITIVE);
        penalty[[j, j]] = diag_jj;
    }
    // First-stage (generated-regressor) normal matrix `M = AᵀWA + λR`, the same
    // weighted-ridge system `gaussian_weighted_ridge` factorizes internally;
    // rebuilt here so its inverse can form the closed-form coefficient sandwich
    // `V₁` that the second-stage Murphy–Topel correction consumes. `p` is the
    // marginal-index width (small), so this is a cheap dense `(p+1)²` form.
    let mut wa = basis.to_owned();
    for i in 0..wa.nrows() {
        let wi = weights[i];
        wa.row_mut(i).iter_mut().for_each(|value| *value *= wi);
    }
    let mut normal = basis.t().dot(&wa);
    normal += &(penalty.to_owned() * AUTO_Z_CONDITIONAL_RIDGE_REL);
    (penalty, normal)
}

/// Fit the conditional location-scale calibration (#905) if the conditional
/// `E[z|C]`/`Var(z|C)` Rao gate fires on the marginal-index basis `a_block`.
///
/// Returns `None` when there is no conditional structure to correct (the gate
/// does not fire, or the basis is degenerate) — in that case the caller falls
/// back to the pooled-marginal gate.
pub(crate) fn fit_conditional_latent_calibration_if_needed(
    z: &Array1<f64>,
    weights: &Array1<f64>,
    a_block: ArrayView2<'_, f64>,
) -> Result<Option<LatentZConditionalCalibration>, String> {
    let n = z.len();
    let p = a_block.ncols();
    if n != weights.len() {
        return Err(format!(
            "conditional latent gate length mismatch: z={n}, weights={}",
            weights.len()
        ));
    }
    if a_block.nrows() != n {
        return Err(format!(
            "conditional latent gate row mismatch: z={n}, basis rows={}",
            a_block.nrows()
        ));
    }
    if p == 0 {
        return Ok(None);
    }
    let total_weight = weights.iter().copied().sum::<f64>();
    if !(total_weight.is_finite() && total_weight > 0.0) {
        return Ok(None);
    }
    if z.iter().any(|v| !v.is_finite()) || a_block.iter().any(|v| !v.is_finite()) {
        return Ok(None);
    }

    // The conditional mean is tested on `z − z̄`, and the conditional variance
    // on the residual of the conditional mean, `û² − Σwû²/Σw` with
    // `û = z − m̂(C)`, as a Breusch-Pagan test is on OLS residuals. Testing
    // `(z − z̄)²` instead has score expectation `Cov(a, (m(a) − m̄)²) +
    // Cov(a, Var(z|a))`: a moving mean masks or fakes heteroskedasticity
    // (gam#3335). The estimated mean's first-order effect on that score is
    // propagated into its meat, so the χ² law holds under a curved mean too.
    let evidence = estimated_latent_law::conditional_law_evidence(z, weights, Some(a_block))?;
    let mean_fires = ConditionalLawEvidence::fires(evidence.mean_p_value, evidence.alpha);
    let var_fires = ConditionalLawEvidence::fires(evidence.variance_p_value, evidence.alpha);
    if !mean_fires && !var_fires {
        return Ok(None);
    }
    fit_conditional_latent_calibration(z, weights, a_block, var_fires).map(Some)
}

/// The conditional-mean stage `m(C)` of the location-scale calibration.
pub(crate) struct ConditionalMeanStage {
    /// `[1 | a(C)]`.
    pub(crate) basis: Array2<f64>,
    /// `M = AᵀWA + λR`, the normal matrix the ridge factorizes.
    pub(crate) normal: Array2<f64>,
    pub(crate) coeffs: Vec<f64>,
    /// `û = z − m̂(C)`.
    pub(crate) residuals: Vec<f64>,
}

/// Fit the conditional mean over the full basis `[1 | a(C)]` via a weighted
/// ridge (the ridge stabilizes a rank-deficient marginal-index span; it does
/// not meaningfully shrink the few directions that trigger the gate). Shared
/// by the Rao gates, whose variance tests run on this residual, and the fit.
pub(crate) fn fit_conditional_mean_stage(
    z: &Array1<f64>,
    weights: &Array1<f64>,
    a_block: ArrayView2<'_, f64>,
) -> Result<ConditionalMeanStage, String> {
    let basis = build_intercept_basis(a_block);
    // The ridge penalty and the dense `(p+1)²` normal matrix it factorizes,
    // whose inverse propagates the mean stage into the Rao gates and the
    // Murphy–Topel `V₁` -- the one system the first-stage row influence
    // (gam#3452) rebuilds too.
    let (penalty, normal) = conditional_calibration_ridge_system(basis.view(), weights.view());
    let z_col = z.view().insert_axis(ndarray::Axis(1));
    let (coeffs_mat, fitted) = gam_linalg::utils::gaussian_weighted_ridge(
        basis.view(),
        z_col,
        penalty.view(),
        weights.view(),
        AUTO_Z_CONDITIONAL_RIDGE_REL,
    )?;
    let residuals = z
        .iter()
        .zip(fitted.column(0).iter())
        .map(|(&zi, &mi)| zi - mi)
        .collect();
    Ok(ConditionalMeanStage {
        basis,
        normal,
        coeffs: coeffs_mat.column(0).to_vec(),
        residuals,
    })
}

/// Fit the conditional location-scale calibration at a given structure, with no
/// gate: the mean `m(a)` always, and the variance `v(a)` when `fit_variance`.
/// [`fit_conditional_latent_calibration_if_needed`] fits it at the structure its
/// Rao gate chose; the moving-law certificate refits every fold at the full-data
/// fit's structure (gam#2926). Inputs that admit no fit are refused.
pub(crate) fn fit_conditional_latent_calibration(
    z: &Array1<f64>,
    weights: &Array1<f64>,
    a_block: ArrayView2<'_, f64>,
    fit_variance: bool,
) -> Result<LatentZConditionalCalibration, String> {
    let n = z.len();
    let p = a_block.ncols();
    if n != weights.len() || a_block.nrows() != n {
        return Err(format!(
            "conditional latent calibration length mismatch: z={n}, weights={}, basis rows={}",
            weights.len(),
            a_block.nrows()
        ));
    }
    if p == 0 {
        return Err("conditional latent calibration needs a non-empty span".to_string());
    }
    let total_weight = weights.iter().copied().sum::<f64>();
    if !(total_weight.is_finite() && total_weight > 0.0) {
        return Err(format!(
            "conditional latent calibration needs positive finite total weight, got {total_weight}"
        ));
    }
    if z.iter().any(|v| !v.is_finite()) || a_block.iter().any(|v| !v.is_finite()) {
        return Err("conditional latent calibration needs a finite score and span".to_string());
    }
    let (_, global_var) = weighted_mean_and_variance(z.view(), weights.view(), total_weight);
    if !(global_var.is_finite() && global_var > 0.0) {
        return Err(format!(
            "conditional latent calibration needs a score with positive variance, got {global_var}"
        ));
    }

    // The mean is fitted whichever moment moved: where only the variance does,
    // the slopes of m(C) are ≈ 0 and this is a harmless global centering.
    let ConditionalMeanStage {
        basis,
        normal: _,
        coeffs: mean_coeffs,
        residuals: mean_residuals,
    } = fit_conditional_mean_stage(z, weights, a_block)?;

    // The constant variance `v̂ = Σ w û² / Σ w`: the variance stage when the
    // Breusch-Pagan stage does not fire, and the seed `log v̂` of the fired fit.
    let raw_homoskedastic_var = mean_residuals
        .iter()
        .zip(weights.iter())
        .map(|(&e, &w)| w * e * e)
        .sum::<f64>()
        / total_weight;
    if !(raw_homoskedastic_var.is_finite() && raw_homoskedastic_var > 0.0) {
        // `û ≡ 0` on every weighted row: the mean stage interpolates `z`, and no
        // conditional variance -- constant or not -- is identified.
        return Err(format!(
            "conditional latent calibration: the mean-stage residual variance is \
             {raw_homoskedastic_var}, so no conditional variance is identified"
        ));
    }
    // gam#4019: the variance stage is the Gaussian maximum-likelihood fit of
    // `log v(C) = γ·[1 | a(C)]` to the mean residuals, the same log-linear
    // Fisher-scoring fit the score-covariance innovation uses.
    let log_var_coeffs: Vec<f64> = if fit_variance {
        crate::bms::conditional_score_covariance::fisher_score_log_linear_variance(
            &mean_residuals,
            basis.view(),
            weights.view(),
            raw_homoskedastic_var.ln(),
        )?
    } else {
        Vec::new()
    };

    let mut calibration = LatentZConditionalCalibration {
        mean_coeffs,
        log_var_coeffs,
        basis_ncols: p,
        homoskedastic_var: raw_homoskedastic_var,
        post_mean: 0.0,
        post_sd: 1.0,
        theta1_cov: Array2::<f64>::zeros((0, 0)),
    };
    // The joint first-stage covariance is the Gram of the SAME row influence
    // the seam recomputes when the second-stage measure is estimated too
    // (gam#3452), so the two cannot come from different formulas.
    let psi = calibration.theta1_row_influence(z.view(), a_block, weights.view())?;
    calibration.theta1_cov = first_stage_covariance_from_row_influence(&psi)?;

    // Sanity-check post-correction moments on the training sample, whose
    // calibrated score is the fitted score map's (gam#3016).
    let calibrated = FittedLatentScoreMap::conditional_only(&calibration)
        .calibrate(z.view(), Some(a_block))?;
    let (post_mean, post_var) =
        weighted_mean_and_variance(calibrated.view(), weights.view(), total_weight);
    calibration.post_mean = post_mean;
    calibration.post_sd = post_var.max(0.0).sqrt();

    Ok(calibration)
}

/// Prepend a column of ones to `a_block`, producing the `[1 | a(C)]` regression
/// basis used by the conditional location-scale fit.
pub(crate) fn build_intercept_basis(a_block: ArrayView2<'_, f64>) -> Array2<f64> {
    let n = a_block.nrows();
    let p = a_block.ncols();
    let mut basis = Array2::<f64>::ones((n, p + 1));
    basis.slice_mut(s![.., 1..]).assign(&a_block);
    basis
}

#[cfg(test)]
mod stacked_first_stage_sandwich_2484_tests {
    use super::{
        first_stage_covariance_from_row_influence, preconditioned_normal_pseudoinverse,
        stacked_first_stage_row_influence,
    };
    use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};

    /// Compare the live row-influence covariance with an independently assembled
    /// stacked score meat and block inverse bread. The oracle deliberately does
    /// not call the production inverse-bread to build what it compares against:
    /// it rebuilds the variance stage's observed information
    /// `N = Σ w (û²/v) B Bᵀ`, its score `r = û²/v − 1` and the bread's cross
    /// block `M_vm = −2 Σ w (û/v) B Aᵀ` from `var_fitted` alone, which is what
    /// the log-linear variance stage makes them (gam#4019).
    fn assert_row_influence_matches_sandwich(
        mean_basis: ArrayView2<'_, f64>,
        var_basis: ArrayView2<'_, f64>,
        weights: ArrayView1<'_, f64>,
        mean_residuals: &[f64],
        var_fitted: &[f64],
        mean_normal: &Array2<f64>,
    ) -> Result<Array2<f64>, String> {
        let psi = stacked_first_stage_row_influence(
            mean_basis,
            var_basis,
            weights,
            mean_residuals,
            var_fitted,
            mean_normal,
        )?;
        let actual = first_stage_covariance_from_row_influence(&psi)?;
        let n = mean_basis.nrows();
        let p = mean_basis.ncols();
        let q = var_basis.ncols();
        let m_inv = preconditioned_normal_pseudoinverse(mean_normal, n)?;
        let mut var_normal = Array2::<f64>::zeros((q, q));
        for i in 0..n {
            let info_scale = weights[i] * mean_residuals[i] * mean_residuals[i] / var_fitted[i];
            for j in 0..q {
                for k in 0..q {
                    var_normal[[j, k]] += info_scale * var_basis[[i, j]] * var_basis[[i, k]];
                }
            }
        }
        let v_inv = preconditioned_normal_pseudoinverse(&var_normal, n)?;
        let mut cross = Array2::<f64>::zeros((q, p));
        let mut meat = Array2::<f64>::zeros((p + q, p + q));
        for i in 0..n {
            let standardized = mean_residuals[i] / var_fitted[i];
            let var_residual = mean_residuals[i] * standardized - 1.0;
            let mut score = vec![0.0; p + q];
            for j in 0..p {
                score[j] = weights[i] * mean_residuals[i] * mean_basis[[i, j]];
            }
            for j in 0..q {
                score[p + j] = weights[i] * var_residual * var_basis[[i, j]];
                for k in 0..p {
                    cross[[j, k]] -=
                        2.0 * weights[i] * standardized * var_basis[[i, j]] * mean_basis[[i, k]];
                }
            }
            for j in 0..p + q {
                for k in 0..p + q {
                    meat[[j, k]] += score[j] * score[k];
                }
            }
        }
        let lower = v_inv.dot(&cross).dot(&m_inv);
        let mut inverse_bread = Array2::<f64>::zeros((p + q, p + q));
        for j in 0..p {
            for k in 0..p { inverse_bread[[j, k]] = m_inv[[j, k]]; }
        }
        for j in 0..q {
            for k in 0..p { inverse_bread[[p + j, k]] = lower[[j, k]]; }
            for k in 0..q { inverse_bread[[p + j, p + k]] = v_inv[[j, k]]; }
        }
        let expected = inverse_bread.dot(&meat).dot(&inverse_bread.t());
        let scale = expected.iter().fold(0.0_f64, |v, x| v.max(x.abs()));
        let allowance = 64.0 * (n + p + q) as f64 * f64::EPSILON * scale;
        for (a, e) in actual.iter().zip(expected.iter()) {
            assert!((a - e).abs() <= allowance,
                "row influence covariance {a:e} differs from independent sandwich {e:e}");
        }
        Ok(actual)
    }

    /// The standalone HC0 sandwich `M⁺ (Σ w² e² A Aᵀ) M⁺` of one stage with
    /// score `Σ w e A` and information `M` -- the block-diagonal form the joint
    /// sandwich replaced.
    fn standalone_sandwich(
        basis: &Array2<f64>,
        residuals: &[f64],
        weights: &Array1<f64>,
        m: &Array2<f64>,
    ) -> Array2<f64> {
        let mut scores = basis.clone();
        for (i, mut row) in scores.rows_mut().into_iter().enumerate() {
            let scale = weights[i] * residuals[i];
            row.iter_mut().for_each(|value| *value *= scale);
        }
        let m_pinv = preconditioned_normal_pseudoinverse(m, basis.nrows()).expect("M⁺");
        m_pinv.dot(&scores.t().dot(&scores)).dot(&m_pinv)
    }

    /// `A`, weights, and a normal matrix `M = AᵀWA + λR` built exactly the way
    /// the calibration builds it, so the sandwich is exercised on a realistic
    /// bread rather than on an identity.
    fn system(basis: &Array2<f64>, weights: &Array1<f64>) -> Array2<f64> {
        let mut wa = basis.clone();
        for (mut row, &w) in wa.rows_mut().into_iter().zip(weights.iter()) {
            row.iter_mut().for_each(|value| *value *= w);
        }
        let mut m = basis.t().dot(&wa);
        let diag: Vec<f64> = (0..m.nrows()).map(|j| m[[j, j]]).collect();
        for (j, value) in diag.iter().enumerate() {
            m[[j, j]] += value * 1.0e-8;
        }
        m
    }

    /// A log-linear fitted variance `v = exp(0.1 + 0.2·a)` that depends on the
    /// row only through its basis row, so it is equal within a pair.
    fn var_fitted(basis: &Array2<f64>) -> Vec<f64> {
        basis
            .rows()
            .into_iter()
            .map(|row| (0.1 * row[0] + 0.2 * row[1]).exp())
            .collect()
    }

    /// The variance stage's own quantities: the observed information
    /// `N = Σ w (û²/v) B Bᵀ` and the score residual `r = û²/v − 1`.
    fn variance_stage(
        basis: &Array2<f64>,
        weights: &Array1<f64>,
        mean_residuals: &[f64],
        var_fitted: &[f64],
    ) -> (Array2<f64>, Vec<f64>) {
        let mut scaled = basis.clone();
        for (i, mut row) in scaled.rows_mut().into_iter().enumerate() {
            let scale = weights[i] * mean_residuals[i] * mean_residuals[i] / var_fitted[i];
            row.iter_mut().for_each(|value| *value *= scale);
        }
        let residuals = mean_residuals
            .iter()
            .zip(var_fitted.iter())
            .map(|(&u, &v)| u * u / v - 1.0)
            .collect();
        (basis.t().dot(&scaled), residuals)
    }

    /// PAIRED fixture: every conditioning row appears twice with equal weight
    /// and mean residuals `+c` / `−c`.
    ///
    /// That makes both cross-terms cancel EXACTLY rather than approximately —
    /// the bread's `M_vm = −2Σ w·(û/v)·A Aᵀ` cancels because `û` flips sign
    /// while `v` and `A Aᵀ` do not, and the meat's `Σ w²·û·r·A Aᵀ` cancels
    /// because `r = û²/v − 1` is equal across the pair. So this arm asserts an
    /// identity, not a tolerance: with no third moment, the joint sandwich must
    /// reproduce the block-diagonal form the code used to assume.
    #[test]
    fn symmetric_residuals_reproduce_the_block_diagonal_form_2484() {
        let basis = array![
            [1.0, 0.4],
            [1.0, 0.4],
            [1.0, -0.7],
            [1.0, -0.7],
            [1.0, 1.3],
            [1.0, 1.3],
        ];
        let weights = Array1::from(vec![1.0, 1.0, 0.5, 0.5, 2.0, 2.0]);
        let mean_residuals = vec![0.6, -0.6, 0.9, -0.9, 0.3, -0.3];
        let var_fitted = var_fitted(&basis);
        let (n_info, var_residuals) =
            variance_stage(&basis, &weights, &mean_residuals, &var_fitted);
        let m = system(&basis, &weights);

        let joint = assert_row_influence_matches_sandwich(
            basis.view(),
            basis.view(),
            weights.view(),
            &mean_residuals,
            &var_fitted,
            &m,
        )
        .expect("joint sandwich");
        let mean_block = standalone_sandwich(&basis, &mean_residuals, &weights, &m);
        let var_block = standalone_sandwich(&basis, &var_residuals, &weights, &n_info);

        let p = basis.ncols();
        for i in 0..p {
            for j in 0..p {
                let tol = 1.0e-9 * (1.0 + mean_block[[i, j]].abs());
                assert!(
                    (joint[[i, j]] - mean_block[[i, j]]).abs() <= tol,
                    "gam#2484: with no third moment the (mean,mean) block must reproduce the \
                     standalone sandwich; got {} vs {}",
                    joint[[i, j]],
                    mean_block[[i, j]]
                );
                let tol_v = 1.0e-9 * (1.0 + var_block[[i, j]].abs());
                assert!(
                    (joint[[p + i, p + j]] - var_block[[i, j]]).abs() <= tol_v,
                    "gam#2484: with no third moment the (var,var) block must reproduce the \
                     standalone sandwich; got {} vs {}",
                    joint[[p + i, p + j]],
                    var_block[[i, j]]
                );
                assert!(
                    joint[[i, p + j]].abs() <= 1.0e-9,
                    "gam#2484: the cross-block must vanish when the residual third moment does; \
                     got {}",
                    joint[[i, p + j]]
                );
            }
        }
    }

    /// The arm that asserts the change DOES something. Break the pairing so the
    /// residual carries a third moment, and the cross-block must be measurably
    /// non-zero — otherwise an implementation that quietly returns the old
    /// block-diagonal form passes the test above and ships.
    #[test]
    fn skewed_residuals_make_the_cross_block_nonzero_2484() {
        let basis = array![
            [1.0, 0.4],
            [1.0, 0.9],
            [1.0, -0.7],
            [1.0, 0.2],
            [1.0, 1.3],
            [1.0, -1.1],
        ];
        let weights = Array1::from(vec![1.0, 1.0, 0.5, 0.5, 2.0, 2.0]);
        // Strongly right-skewed mean residuals: one large positive, the rest
        // small negative. This is the shape the adequacy gate rejects.
        let mean_residuals = vec![-0.2, -0.3, -0.25, -0.15, 2.4, -0.35];
        let var_fitted = var_fitted(&basis);
        let (n_info, var_residuals) =
            variance_stage(&basis, &weights, &mean_residuals, &var_fitted);
        let m = system(&basis, &weights);

        let joint = assert_row_influence_matches_sandwich(
            basis.view(),
            basis.view(),
            weights.view(),
            &mean_residuals,
            &var_fitted,
            &m,
        )
        .expect("joint sandwich");
        let var_block = standalone_sandwich(&basis, &var_residuals, &weights, &n_info);

        let p = basis.ncols();
        let cross = (0..p)
            .flat_map(|i| (0..p).map(move |j| (i, j)))
            .map(|(i, j)| joint[[i, p + j]].abs())
            .fold(0.0_f64, f64::max);
        let scale = (0..p)
            .map(|i| joint[[i, i]].abs().max(joint[[p + i, p + i]].abs()))
            .fold(0.0_f64, f64::max);
        assert!(
            cross > 1.0e-6 * scale.max(1.0e-12),
            "gam#2484: a skewed residual must produce a NON-ZERO first-stage cross-block. \
             max|cross|={cross:e} against block scale {scale:e}. If this fails, the \
             implementation is still returning a block-diagonal V1 and the whole change is \
             inert."
        );

        // And the (var,var) block must differ from the standalone sandwich: the
        // triangular bread feeds the mean-stage uncertainty into it.
        let var_shift = (0..p)
            .flat_map(|i| (0..p).map(move |j| (i, j)))
            .map(|(i, j)| (joint[[p + i, p + j]] - var_block[[i, j]]).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            var_shift > 1.0e-6 * scale.max(1.0e-12),
            "gam#2484: the (var,var) block must absorb the mean-stage uncertainty through the \
             lower-triangular bread; max shift {var_shift:e} is indistinguishable from the old \
             standalone block"
        );
    }
}
