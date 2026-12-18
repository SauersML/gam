//! The location and scale of a score given the marginal-index span, `ζ = (z − m(C))/√v(C)`, and what
//! their estimation adds to the covariance of the fit (gam#905, gam#2484).

use super::*;

/// Relative ridge of the regression of the score on the marginal-index span. That span is often
/// rank-deficient (penalized splines); the ridge makes the solve stable and hardly moves the fit.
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
/// A conditional mean `m(C) ≠ 0`, such as one that differs between groups, passes every test of the
/// pooled law of `z` and still puts `b(C)·m(C)` into the marginal index. No map of `z` alone can
/// remove it.
///
/// `m` is the weighted ridge regression of `z` on `[1 | a(C)]`, and `log v` the Gaussian
/// maximum-likelihood log-linear fit of its residual on the same span (gam#4019). The log keeps `v`
/// positive at every `C`; a linear `v` goes below zero where the variance grows convexly.
///
/// Two matched moments do **not** make `ζ` standard normal, so `ζ` is anchored on its empirical law
/// and never on the closed form (gam#2926). Persisted: prediction applies the same map.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LatentZConditionalCalibration {
    /// `m(C) = [1 | a(C)]·mean_coeffs`, the intercept first.
    pub mean_coeffs: Vec<f64>,
    /// `log v(C) = [1 | a(C)]·log_var_coeffs`, or empty where the Rao gate found no moving variance;
    /// then `v(C) ≡ homoskedastic_var`.
    pub log_var_coeffs: Vec<f64>,
    /// The number of columns of `a(C)`, without the intercept.
    pub basis_ncols: usize,
    /// The constant conditional variance, used when the Rao gate found no moving one.
    ///
    /// This is the *residual* variance `Σ w (z − m̂(C))² / Σ w`, not the marginal one, which is larger
    /// by `Var(m(C))` (gam#2768). `q` is the MARGINAL index, `E[Φ(q√(1+b²) + bζ)] = Φ(q)`, only at
    /// `Var(ζ|C) = 1`; at `v` it becomes `Φ(q√(1+b²)/√(1+b²v))`, which distorts every marginal
    /// coefficient.
    ///
    /// Its on-disk name is `global_var`.
    #[serde(rename = "global_var")]
    pub homoskedastic_var: f64,
    /// Weighted mean of the calibrated training sample (sanity-check, ≈ 0).
    pub post_mean: f64,
    /// Weighted SD of the calibrated training sample (sanity-check, ≈ 1).
    pub post_sd: f64,
    /// Joint sandwich covariance of the first stage `θ₁ = (mean_coeffs, variance stage)`. The
    /// variance stage is `log_var_coeffs`, or `log homoskedastic_var` when those are empty (gam#3030,
    /// gam#4019).
    ///
    /// The stages are not independent: the second fits the variance of the first's residual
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

    /// `ζ = (z − m(C))/√v(C)` for the rows of `a_block`, in the fit and in prediction. Every reader
    /// goes through `FittedLatentScoreMap` (gam#3016), outside the crate through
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

    /// The length of `θ₁`. A constant variance is estimated too and counts as one (gam#3030).
    pub fn theta1_dim(&self) -> usize {
        self.mean_coeffs.len() + self.log_var_coeffs.len().max(1)
    }

    /// `∂ζ_i/∂θ₁` of one row, mean stage first. With `A_i = [1 | a(C_i)]`,
    ///
    ///   `∂ζ/∂mean_coeffs = −A_i/√v`,  `∂ζ/∂log v = −(z − m)/(2√v) = −ζ/2`,
    ///
    /// the latter times `A_i` for a fitted `log v` and alone for a constant one (gam#3030, gam#4019).
    /// `z` is the normalized score of the row before this map.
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

    /// The Murphy–Topel correction `(Vb·G)·V₁·(Vb·G)ᵀ`, which adds the uncertainty of `θ₁`
    /// (`V₁ =` `theta1_cov`) to the covariance of the second-stage slope.
    ///
    /// `G = Σ_i s_i·(∂ζ_i/∂θ₁)ᵀ`, where row `i` of `score_zeta_sensitivity` is
    /// `s_i = ∂score_β,i/∂ζ_i` at `β̂`, in the reduced frame of `vb`. The naive covariance `vb` IS
    /// `H_β⁻¹`. The term is positive semidefinite, and zero when no row's score responds to `ζ`.
    pub fn generated_regressor_correction(
        &self,
        score_zeta_sensitivity: ArrayView2<'_, f64>,
        z: ArrayView1<'_, f64>,
        a_block: ArrayView2<'_, f64>,
        vb: ArrayView2<'_, f64>,
    ) -> Result<Array2<f64>, String> {
        self.check_generated_regressor_inputs(score_zeta_sensitivity, z, a_block, vb)?;
        // One matrix product: a loop over rows, coefficients and `θ₁` dominated at n ≈ 2e5.
        let j_mat = self.build_zeta_theta1_jacobian(z, a_block);
        let vb_g = self.beta_theta1_sensitivity(score_zeta_sensitivity, j_mat.view(), vb)?;
        Ok(vb_g.dot(&self.theta1_cov).dot(&vb_g.t()))
    }

    /// The same correction when the second stage's latent measure is ITSELF estimated from the
    /// calibrated score, as the global-empirical grid is (gam#3452).
    ///
    /// The grid moves with `θ₁`, which `score_zeta_sensitivity` already carries, and has a sampling
    /// error of its own: it compresses the EMPIRICAL law of `ζ`, while the estimand is defined at the
    /// population's. Both errors are functions of the same rows, so they are summed row by row before
    /// the Gram is taken, and not added as independent covariances:
    ///
    /// ```text
    /// φ_i = G·ψ_i + g_i ,   Cov(β̂) ⊇ Vb·(Σ_i φ_i φ_iᵀ)·Vb
    /// ```
    ///
    /// with `ψ_i` from [`Self::theta1_row_influence`] and `g_i` (`measure_influence`, `n × p_β`) the
    /// score's response to row `i`'s influence on the grid
    /// ([`empirical_measure_sensitivity::EmpiricalZGridBuild::node_sampling_influence`]). The cross
    /// term with the second-stage score is zero: that score has mean zero given the rows' covariates
    /// and scores.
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

    /// The rows' influence `Ψ` (`n × dim θ₁`) on this calibration, with `ΨᵀΨ = theta1_cov`
    /// ([`stacked_first_stage_row_influence`]). Computed again and not stored: it is `O(n)` and only
    /// the fit reads it.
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
        // The `v_i` are those of the applied map, so the influence and the map it describes have one
        // variance. The branch chooses only the basis of the variance stage (gam#4019).
        let var_fitted: Vec<f64> = (0..n)
            .map(|i| self.conditional_var(a_block.row(i)))
            .collect();
        let constant_var_basis;
        let var_basis = if self.log_var_coeffs.is_empty() {
            // A constant `log v̂` is the same likelihood on a column of ones, and as much estimated:
            // `∂ζ/∂log v̂ = −ζ/2` is of the order of the mean stage's term (gam#3030).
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

    /// The shape checks of both corrections.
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
        // Refused, because without the term the interval is too narrow (gam#2484).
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

    /// `J` (`n × dim θ₁`), whose row `i` is [`Self::zeta_theta1_jacobian_row`].
    pub(super) fn build_zeta_theta1_jacobian(
        &self,
        z: ArrayView1<'_, f64>,
        a_block: ArrayView2<'_, f64>,
    ) -> Array2<f64> {
        let mut j_mat = Array2::<f64>::zeros((a_block.nrows(), self.theta1_dim()));
        for (i, mut row) in j_mat.rows_mut().into_iter().enumerate() {
            row.assign(&Array1::from(self.zeta_theta1_jacobian_row(z[i], a_block.row(i))));
        }
        j_mat
    }

    /// `∂β̂/∂θ₁ = +Vb·G` (`p_β × dim θ₁`), the SIGNED response of the converged slope to the first
    /// stage.
    ///
    /// `G = Sᵀ·J`, with `S` the sensitivity of the LOG-LIKELIHOOD score (the convention of #1131, set in
    /// [`gradient_paths::rigid_standard_normal_mixed_z_sensitivity`]) and `Vb` the inverse Hessian of
    /// its negative; the implicit-function theorem then gives the plus. The correction
    /// [`Self::generated_regressor_correction`] cannot see this sign.
    pub(super) fn beta_theta1_sensitivity(
        &self,
        score_zeta_sensitivity: ArrayView2<'_, f64>,
        j_zeta: ArrayView2<'_, f64>,
        vb: ArrayView2<'_, f64>,
    ) -> Result<Array2<f64>, String> {
        let g = gam_linalg::faer_ndarray::fast_atb(&score_zeta_sensitivity, &j_zeta);
        Ok(vb.dot(&g))
    }
}

/// `M⁺` for a weighted-ridge normal matrix `M = AᵀWA + λR` summed over `rows` rows, in raw
/// coordinates.
///
/// A pseudo-inverse: a direction `A` does not identify has no asymptotic distribution, so `V₁` is
/// zero there. Its inverse, `1/ε`, would carry the sandwich out of the range of `f64`.
///
/// It is taken of `M̃ = S·M·S` with `S = diag(1/√M_jj)`. The columns of a basis can differ by 30
/// decades (a power-9 Duchon spline over 16 components), and a cutoff relative to `λ_max(M)` would
/// drop an identified direction of small scale and keep a near-null one. `R` is the diagonal of the
/// Gram matrix itself, so `M̃ = C + (λ/(1+λ))·I` with `C` the correlation matrix of the basis and
/// `λ_min(M̃) ≥ λ/(1+λ)` even for a collinear basis. That is above
/// [`jacobi_scaled_normal_relative_cutoff`] while `n·p` stays below about `λ/u`; then no direction is
/// dropped and `M⁺ = M⁻¹`.
///
/// Scaling back loses nothing: in a product `(M⁺ X)_ij = Σ_k M⁺_ik X_kj` with an `X` of the dual
/// scale, every term carries the same factor `S_ii/S_jj`.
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
    // A column that is zero on every row is no direction: `1/M_jj` is infinite.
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

/// The formation band of `M̃ = S·(AᵀWA + λR)·S`, `S = diag(1/√M_jj)`, relative to `λ_max(M̃)`. An
/// eigenvalue at or below it is not resolved from rounding.
///
/// Each entry of `M` sums `rows` products of two roundings each, and the scaling adds four more. With
/// non-negative weights that gives `|E_jk| ≤ γ_{rows+6}·√(M̃_jj·M̃_kk) ≤ γ_{rows+6}` and
/// `‖E‖₂ ≤ p·γ_{rows+6}`, while `λ_max(M̃) ≥ max_j M̃_jj = 1`. `p·ε` is the eigensolver's backward
/// error.
fn jacobi_scaled_normal_relative_cutoff(rows: usize, p: usize) -> f64 {
    gam_linalg::roundoff::accumulation_growth(rows + 6) * p as f64 + p as f64 * f64::EPSILON
}

/// The rows' influence `Ψ` (`n × (p+q)`) on the STACKED first stage `θ₁ = (β_m, γ)`, the conditional
/// mean and then the conditional log-variance (gam#2484, gam#3047, gam#3030, gam#4019).
///
/// With `A` the mean basis `[1 | a(C)]`, `B` the variance basis, `û_i = z_i − A_iᵀβ_m` and
/// `v_i = exp(B_iᵀγ)`, the stages solve
///
/// ```text
/// ψ^m = Σ_i w_i A_i û_i − λR_m β_m = 0      ψ^v = Σ_i w_i B_i (û_i²/v_i − 1) = 0
/// ```
///
/// The second is what [`conditional_score_covariance::fisher_score_log_linear_variance`] solves; the
/// ridge there damps its step and does not move the root. With `M = AᵀWA + λR_m`,
/// `N = −∂ψ^v/∂γ = Σ_i w_i (û_i²/v_i) B_i B_iᵀ` and
/// `M_vm = ∂ψ^v/∂β_m = −2·Σ_i w_i (û_i/v_i) B_i A_iᵀ`,
///
/// ```text
/// J = −∂ψ/∂θ₁ = [  M      0 ]        J⁻¹ = [ M⁻¹   0   ]   K = N⁻¹·M_vm·M⁻¹
///               [ −M_vm   N ]              [ K     N⁻¹ ]
/// ```
///
/// The sign of `K` is all of gam#3047: `dγ̂ = N⁻¹·M_vm·dβ̂_m`, and `M_vm` is already NEGATIVE. With a
/// second minus the covariance stays positive semidefinite and its diagonal blocks plausible, so only
/// a refit of the system shows it.
///
/// Row `i` is `ψ_i = J⁻¹ S_i` with `S_i = [w_i û_i A_iᵀ | w_i (û_i²/v_i − 1) B_iᵀ]`, so that
/// `θ̂₁ − θ₁ = Σ_i ψ_i + o_p(n^{-1/2})` and `V₁ = ΨᵀΨ` is the robust (HC0) sandwich. The coupling of
/// the stages, `M_vm` and the third moment of `û` in `SᵀS`, vanishes for a Gaussian residual, but not here.
///
/// The rows and not only the covariance, because the sampling error of a global-empirical latent
/// measure is a function of the same rows and is summed with them before the Gram is taken (gam#3452).
///
/// Where the variance moves, `B = A`. Where it does not, its constant is still ESTIMATED (gam#3030):
/// the same score on `B = 1` with `v_i ≡ v̂`, where `N = Σw`.
///
/// `var_fitted` are the `v_i` and `mean_normal` is `M`; both inverses are
/// [`preconditioned_normal_pseudoinverse`].
fn stacked_first_stage_row_influence(
    mean_basis: ArrayView2<'_, f64>,
    var_basis: ArrayView2<'_, f64>,
    weights: ArrayView1<'_, f64>,
    mean_residuals: &[f64],
    var_fitted: &[f64],
    mean_normal: &Array2<f64>,
) -> Result<Array2<f64>, String> {
    let (n, p, q) = (mean_basis.nrows(), mean_basis.ncols(), var_basis.ncols());
    // The rows of `diag(w û²/v)·B`, of `−2·diag(w û/v)·A` and of `S`.
    let mut information_rows = var_basis.to_owned();
    let mut cross_rows = mean_basis.to_owned();
    let mut scores = Array2::<f64>::zeros((n, p + q));
    for i in 0..n {
        let (w, u, v) = (weights[i], mean_residuals[i], var_fitted[i]);
        if !(v.is_finite() && v > 0.0) {
            return Err(format!(
                "stacked first-stage influence: fitted conditional variance {v} at row {i} is not \
                 a positive finite variance"
            ));
        }
        let standardized = u / v;
        information_rows.row_mut(i).mapv_inplace(|b| b * (w * u * standardized));
        cross_rows.row_mut(i).mapv_inplace(|a| a * (-2.0 * w * standardized));
        let (mean_scale, var_scale) = (w * u, w * (u * u / v - 1.0));
        scores.slice_mut(s![i, ..p]).assign(&(&mean_basis.row(i) * mean_scale));
        scores.slice_mut(s![i, p..]).assign(&(&var_basis.row(i) * var_scale));
    }
    let m_pinv = preconditioned_normal_pseudoinverse(mean_normal, n)?;
    let n_pinv = preconditioned_normal_pseudoinverse(&var_basis.t().dot(&information_rows), n)?;
    let k = n_pinv.dot(&var_basis.t().dot(&cross_rows)).dot(&m_pinv);
    let mut j_inv = Array2::<f64>::zeros((p + q, p + q));
    j_inv.slice_mut(s![..p, ..p]).assign(&m_pinv);
    j_inv.slice_mut(s![p.., ..p]).assign(&k);
    j_inv.slice_mut(s![p.., p..]).assign(&n_pinv);
    let psi = scores.dot(&j_inv.t());
    if psi.iter().any(|value| !value.is_finite()) {
        return Err("stacked first-stage row influence is non-finite".to_string());
    }
    Ok(psi)
}

/// The system of the mean stage on `A = [1 | a(C)]`: the penalty `R = diag(Σ_i w_i A_ij²)` and the
/// normal matrix `M = AᵀWA + λR`, `λ = AUTO_Z_CONDITIONAL_RIDGE_REL`. The fit and the row influence
/// both read it here.
fn conditional_calibration_ridge_system(
    basis: ArrayView2<'_, f64>,
    weights: ArrayView1<'_, f64>,
) -> (Array2<f64>, Array2<f64>) {
    // Relative to each column's own scale: an absolute ridge would vanish beside a Gram matrix of
    // order `n`. Floored above zero, so that a column of zeros still factorizes.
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

    // The conditional variance is tested on the residual of the conditional mean, as a Breusch-Pagan
    // test is. On `(z − z̄)²` the score has expectation `Cov(a, (m(a) − m̄)²) + Cov(a, Var(z|a))`: a
    // moving mean would hide or feign a moving variance (gam#3335). The effect of the estimated mean
    // is propagated into the score's meat, so the χ² law holds under a curved mean too.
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

/// The weighted ridge regression of the score on `[1 | a(C)]`, for the fit and for the Rao gates, whose
/// variance tests run on its residual.
pub(crate) fn fit_conditional_mean_stage(
    z: &Array1<f64>,
    weights: &Array1<f64>,
    a_block: ArrayView2<'_, f64>,
) -> Result<ConditionalMeanStage, String> {
    let basis = build_intercept_basis(a_block);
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

/// Fits the calibration at a given structure: the mean `m(a)` always, the variance `v(a)` when
/// `fit_variance`. [`fit_conditional_latent_calibration_if_needed`] takes the structure of its Rao
/// gate; the moving-law certificate refits every fold at the structure of the full fit (gam#2926).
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
    let mut covariance = gam_linalg::faer_ndarray::fast_ata(&psi);
    gam_linalg::matrix::symmetrize_in_place(&mut covariance);
    if covariance.iter().any(|value| !value.is_finite()) {
        return Err("stacked first-stage sandwich covariance is non-finite".to_string());
    }
    calibration.theta1_cov = covariance;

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
mod tests;
