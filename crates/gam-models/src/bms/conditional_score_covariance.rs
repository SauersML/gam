//! The CONDITIONAL score covariance `Σ(a) = Var(z | a)` on the marginal-index span (gam#2766).
//!
//! The marginal-slope identity needs it:
//!
//! ```text
//!   z | a ~ N(0, Σ(a)),   η = c(a)·q(t, a) + r(a)ᵀ z
//!   E_z[Φ(−η) | a] = Φ(−q(t, a))    ⟺    c(a) = √(1 + r(a)ᵀ Σ(a) r(a))
//! ```
//!
//! With one covariance `Σ̄` pooled over the rows the marginal index becomes `q · c̄/c(a)`, a distortion
//! of the estimand that depends on the covariates. The per-coordinate calibration of gam#2768 gives
//! every score a conditional mean of zero and a conditional variance of one; what it can't reach is
//! `Cov(ζ_j, ζ_k | a)`.
//!
//! # The parameters
//!
//! `Σ(a)` has to be positive definite at every `a`, also at rows the fit never saw. Nothing would keep
//! a fitted entry `ρ(a)` inside `|ρ| < 1`. Pourahmadi's modified Cholesky decomposition has parameters
//! without constraints:
//!
//! ```text
//!   T(a) Σ(a) T(a)ᵀ = D(a),
//!   T(a) unit lower triangular with  T[j][k] = −φ_{jk}(a)  (k < j),
//!   D(a) = diag(d_0(a), …, d_{K−1}(a)),   log d_j(a) = γ_jᵀ A(a).
//! ```
//!
//! It is a triangular system of regressions, each fitted as the calibration of gam#2768 fits its own:
//!
//! ```text
//!   ζ_j = Σ_{k<j} φ_{jk}(a)·ζ_k + ε_j,     Var(ε_j | a) = d_j(a)
//! ```
//!
//! `L(a) = T(a)⁻¹ D(a)^{1/2}` is the exact Cholesky factor, the `Σ = L Lᵀ` that
//! [`MarginalSlopeCovariance::low_rank`] admits, so the row program's quadratic forms stay sums of
//! squares and need no eigendecomposition. `log d` and not `d` with a floor: a floor is a clamp that
//! binds and has no derivative there.
//!
//! # When it is fitted
//!
//! One robust Rao test per PAIR of scores, `ζ_ij·ζ_ik − mean` against the centred span, asks whether
//! their covariance varies. If none does, the caller keeps the pooled `Σ̄` it has. Once one does, each
//! `φ_{jk}` and each `log d_j` becomes `a`-varying by its own test.
//!
//! # Extrapolation
//!
//! Each `φ_{jk}(a)` and `log d_j(a)` is held to the range it took over the TRAINING rows: beyond it the
//! sample has no evidence, and a row far outside could get an arbitrarily large `Σ(a)`.
//!
//! # After the calibration of the scores, never before
//!
//! What is estimated is `E[(z − z̄)(z − z̄)ᵀ | a]` about the weighted GLOBAL mean, so that a model in
//! which nothing varies is exactly the pooled `marginal_slope_covariance_from_scores`. It equals
//! `Var(z | a)` when `E[z | a]` is constant, and that is what the gate of gam#2768 has seen to. In the
//! other order the covariance would absorb the mean's structure, and the mean would then be corrected
//! on an axis whose scale had moved.
//!
//! # Edge cases
//!
//! * **Collinear scores** are an expected input ([`MarginalSlopeCovariance::full`] admits them). Their
//!   innovation variance is zero, which `log d` can't represent; it is held at the band inside which
//!   that admission takes an eigenvalue for zero.
//! * **Extreme magnitudes**: every stage refuses a value that is not finite, and names it.
//! * **A rank-deficient span**: every regression here uses the relative ridge of the calibration of
//!   gam#2768, so the two degrade alike.
//! * **Derivatives**: `Σ(a_i)` is a constant of the row and does not depend on `β`.
//!
//! At `K = 1` there is no covariance between scores, and `Var(z|a)` belongs to the calibration of the
//! score; [`ConditionalScoreCovariance::fit`] returns `None`.

use super::{
    AUTO_Z_CONDITIONAL_RAO_ALPHA, AUTO_Z_CONDITIONAL_RIDGE_REL, MarginalSlopeCovariance,
    build_intercept_basis, preconditioned_normal_pseudoinverse, robust_conditional_score_pvalue,
    ScoreReference, robust_score_contributions_pvalue,
};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use serde::{Deserialize, Serialize};

/// One coordinate of the modified Cholesky decomposition.
///
/// The coefficients of each stage stand over `A = [1 | a]`. A vector of length `1` is a CONSTANT, whose
/// own test did not fire; one of length `1 + basis_ncols` varies with `a`. Nothing else says which.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConditionalScoreCoordinate {
    /// `φ_{jk}(a)` for `k = 0 … j−1`, in `k` order. Empty for `j = 0`.
    pub autoregression: Vec<Vec<f64>>,
    /// `log d_j(a)`.
    pub log_innovation: Vec<f64>,
    /// The range `[min, max]` of each `φ_{jk}(a)` over the training rows, also of a constant one.
    pub autoregression_range: Vec<[f64; 2]>,
    /// Training range `[min, max]` of the `log d_j(a)` linear predictor.
    pub log_innovation_range: [f64; 2],
}

/// The fitted conditional score covariance `Σ(a) = Var(z | a)`.
///
/// Evaluation is [`Self::factor_into`], which writes the exact lower-triangular
/// Cholesky factor `L(a)` with `Σ(a) = L(a)·L(a)ᵀ`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConditionalScoreCovariance {
    /// Number of latent-score coordinates `K`. Always `≥ 2`.
    pub score_dim: usize,
    /// The number of columns of `a`, without the intercept.
    pub basis_ncols: usize,
    /// Per-coordinate MCD blocks, in coordinate order. Length `score_dim`.
    pub coordinates: Vec<ConditionalScoreCoordinate>,
    /// Weighted mean of each score at the fit, about which `Σ(a)` is the second moment.
    pub score_mean: Vec<f64>,
    /// The Rao p-values `(j, k, p)`, `j < k`, that say WHY the fit has this model.
    pub pair_pvalues: Vec<(usize, usize, f64)>,
}

/// The covariance of the scores ROW BY ROW: one pooled `Σ̄` for all of them, or a `Σ(a_i)` for each
/// ([`ConditionalScoreCovariance::row_covariances`]), as the fit's own test decided.
///
/// The pooled one is kept beside the conditional ones: it is the fit's summary, which is saved and
/// reported.
#[derive(Clone)]
pub struct ScoreCovarianceField {
    pooled: MarginalSlopeCovariance,
    per_row: Option<std::sync::Arc<Vec<MarginalSlopeCovariance>>>,
    model: Option<std::sync::Arc<ConditionalScoreCovariance>>,
}

impl std::fmt::Debug for ScoreCovarianceField {
    /// A summary: the derived one would print a `K × K` matrix PER ROW.
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ScoreCovarianceField")
            .field("pooled", &self.pooled)
            .field("materialised_rows", &self.materialised_rows())
            .field("conditional_model", &self.model)
            .finish()
    }
}

impl PartialEq for ScoreCovarianceField {
    /// The matrices of the rows are a function of the pooled covariance and the model, which are
    /// compared.
    fn eq(&self, other: &Self) -> bool {
        self.pooled == other.pooled && self.model == other.model
    }
}

impl From<MarginalSlopeCovariance> for ScoreCovarianceField {
    fn from(pooled: MarginalSlopeCovariance) -> Self {
        Self {
            pooled,
            per_row: None,
            model: None,
        }
    }
}

impl ScoreCovarianceField {
    /// The same covariance at every row.
    pub fn pooled(pooled: MarginalSlopeCovariance) -> Self {
        Self::from(pooled)
    }

    /// `Σ(a_i)` for every row of `a_block`, with `pooled` as the fit's summary. A model with another
    /// number of scores belongs to another fit and is refused.
    pub fn conditional(
        pooled: MarginalSlopeCovariance,
        model: ConditionalScoreCovariance,
        a_block: ArrayView2<'_, f64>,
    ) -> Result<Self, String> {
        if model.score_dim != pooled.dim() {
            return Err(format!(
                "conditional score covariance is K={} but the pooled covariance is K={}",
                model.score_dim,
                pooled.dim()
            ));
        }
        let per_row = model.row_covariances(a_block)?;
        Ok(Self {
            pooled,
            per_row: Some(std::sync::Arc::new(per_row)),
            model: Some(std::sync::Arc::new(model)),
        })
    }

    /// The covariance at `row`.
    #[inline(always)]
    pub(crate) fn at_row(&self, row: usize) -> &MarginalSlopeCovariance {
        match &self.per_row {
            None => &self.pooled,
            Some(stack) => &stack[row],
        }
    }

    /// The fit's pooled summary covariance, whatever the field's state.
    #[inline]
    pub fn pooled_covariance(&self) -> &MarginalSlopeCovariance {
        &self.pooled
    }

    /// `K`.
    #[inline]
    pub fn dim(&self) -> usize {
        self.pooled.dim()
    }

    /// Whether the covariance varies by row.
    #[inline]
    pub(crate) fn is_conditional(&self) -> bool {
        self.per_row.is_some()
    }

    /// The fitted model, which is saved and which prediction needs; the matrices of the training rows
    /// never are.
    #[inline]
    pub fn model(&self) -> Option<&ConditionalScoreCovariance> {
        self.model.as_deref()
    }

    /// The number of rows of a conditional field.
    #[inline]
    pub(crate) fn materialised_rows(&self) -> Option<usize> {
        self.per_row.as_ref().map(|stack| stack.len())
    }
}

/// `coeffs·[1 | a]`, held to the training range of that linear predictor.
#[inline]
fn clamped_affine(coeffs: &[f64], range: &[f64; 2], a_row: ArrayView1<'_, f64>) -> f64 {
    let mut acc = coeffs[0];
    for (coefficient, &value) in coeffs[1..].iter().zip(a_row.iter()) {
        acc += coefficient * value;
    }
    acc.clamp(range[0], range[1])
}

impl ConditionalScoreCovariance {
    /// Overwrites `factor` (`K × K`) with the lower-triangular Cholesky factor `L(a)` of `Σ(a)`.
    ///
    /// `U = T(a)⁻¹` is unit lower triangular and comes from one forward substitution,
    ///
    /// ```text
    ///   U[j][j] = 1,   U[j][k] = φ_{jk}(a) + Σ_{m=k+1}^{j−1} φ_{jm}(a)·U[m][k]
    /// ```
    ///
    /// and `L[j][k] = U[j][k]·√d_k(a)`.
    pub fn factor_into(
        &self,
        a_row: ArrayView1<'_, f64>,
        factor: &mut Array2<f64>,
    ) -> Result<(), String> {
        let k = self.score_dim;
        if a_row.len() != self.basis_ncols {
            return Err(format!(
                "conditional score covariance expects {} basis columns, got {}",
                self.basis_ncols,
                a_row.len()
            ));
        }
        if factor.dim() != (k, k) {
            return Err(format!(
                "conditional score covariance factor must be {k}x{k}, got {}x{}",
                factor.nrows(),
                factor.ncols()
            ));
        }
        factor.fill(0.0);
        for j in 0..k {
            let block = &self.coordinates[j];
            // U[j][*] by forward substitution, written in place into row j.
            factor[[j, j]] = 1.0;
            for k_index in 0..j {
                let phi = clamped_affine(
                    &block.autoregression[k_index],
                    &block.autoregression_range[k_index],
                    a_row,
                );
                if !phi.is_finite() {
                    return Err(format!(
                        "conditional score covariance autoregression ({j},{k_index}) is not finite"
                    ));
                }
                let mut value = phi;
                for m in (k_index + 1)..j {
                    let phi_jm = clamped_affine(
                        &block.autoregression[m],
                        &block.autoregression_range[m],
                        a_row,
                    );
                    value += phi_jm * factor[[m, k_index]];
                }
                factor[[j, k_index]] = value;
            }
        }
        // Scale column `k` by √d_k(a).
        for column in 0..k {
            let block = &self.coordinates[column];
            let log_d = clamped_affine(
                &block.log_innovation,
                &block.log_innovation_range,
                a_row,
            );
            let scale = (0.5 * log_d).exp();
            if !(scale.is_finite() && scale > 0.0) {
                return Err(format!(
                    "conditional score covariance innovation {column} evaluated to log d = {log_d}"
                ));
            }
            for row in column..k {
                factor[[row, column]] *= scale;
            }
        }
        Ok(())
    }

    /// One [`MarginalSlopeCovariance`] per row of `a_block`, as `Σ = L Lᵀ`.
    ///
    /// All of them at once, because the row program reads `rᵀΣ(a_i)r` many times per row in the inner
    /// Newton loop, and an `O(K³)` substitution there would save only `K²` doubles a row.
    pub fn row_covariances(
        &self,
        a_block: ArrayView2<'_, f64>,
    ) -> Result<Vec<MarginalSlopeCovariance>, String> {
        if a_block.ncols() != self.basis_ncols {
            return Err(format!(
                "conditional score covariance expects {} basis columns, got {}",
                self.basis_ncols,
                a_block.ncols()
            ));
        }
        let mut factor = Array2::<f64>::zeros((self.score_dim, self.score_dim));
        let mut out = Vec::with_capacity(a_block.nrows());
        for row in 0..a_block.nrows() {
            self.factor_into(a_block.row(row), &mut factor)?;
            out.push(MarginalSlopeCovariance::low_rank(factor.clone())?);
        }
        Ok(out)
    }

    /// Fits the conditional covariance of `scores`, as the row kernel sees them: AFTER their own
    /// calibration (gam#2768). `None` when `K < 2`, when the basis is degenerate, or when no pair's
    /// covariance varies on `a_block`; the caller then keeps the pooled one.
    pub fn fit(
        scores: ArrayView2<'_, f64>,
        weights: ArrayView1<'_, f64>,
        a_block: ArrayView2<'_, f64>,
    ) -> Result<Option<Self>, String> {
        let (n, k) = scores.dim();
        let p = a_block.ncols();
        if k < 2 || p == 0 || n == 0 {
            return Ok(None);
        }
        if weights.len() != n || a_block.nrows() != n {
            return Err(format!(
                "conditional score covariance length mismatch: rows={n}, weights={}, basis rows={}",
                weights.len(),
                a_block.nrows()
            ));
        }
        let total_weight = weights.iter().copied().sum::<f64>();
        if !(total_weight.is_finite() && total_weight > 0.0) {
            return Ok(None);
        }
        if scores.iter().chain(a_block.iter()).any(|v| !v.is_finite()) {
            return Ok(None);
        }

        // About the weighted mean, as `marginal_slope_covariance_from_scores` is.
        let mut score_mean = vec![0.0_f64; k];
        for coordinate in 0..k {
            score_mean[coordinate] = scores
                .column(coordinate)
                .iter()
                .zip(weights.iter())
                .map(|(&value, &weight)| weight * value)
                .sum::<f64>()
                / total_weight;
        }
        let mut centered = Array2::<f64>::zeros((n, k));
        for row in 0..n {
            for coordinate in 0..k {
                centered[[row, coordinate]] = scores[[row, coordinate]] - score_mean[coordinate];
            }
        }

        // The tests ask for structure BEYOND the global level; the statistic drops a column that is
        // constant.
        let mut a_centered = a_block.to_owned();
        for column in 0..p {
            let column_mean = a_block
                .column(column)
                .iter()
                .zip(weights.iter())
                .map(|(&value, &weight)| weight * value)
                .sum::<f64>()
                / total_weight;
            a_centered
                .column_mut(column)
                .mapv_inplace(|value| value - column_mean);
        }

        // One robust Rao score test per PAIR.
        let mut pair_pvalues = Vec::new();
        let mut any_pair_fires = false;
        for left in 0..k {
            for right in (left + 1)..k {
                let products: Vec<f64> = (0..n)
                    .map(|row| centered[[row, left]] * centered[[row, right]])
                    .collect();
                let mean = products
                    .iter()
                    .zip(weights.iter())
                    .map(|(&value, &weight)| weight * value)
                    .sum::<f64>()
                    / total_weight;
                let residual: Vec<f64> = products.iter().map(|&value| value - mean).collect();
                let p_value = robust_conditional_score_pvalue(
                    a_centered.view(),
                    &residual,
                    weights,
                    ScoreReference::LargeSample,
                )?;
                if let Some(p_value) = p_value {
                    pair_pvalues.push((left, right, p_value));
                    any_pair_fires |= p_value < AUTO_Z_CONDITIONAL_RAO_ALPHA;
                }
            }
        }
        if !any_pair_fires {
            return Ok(None);
        }

        let basis = build_intercept_basis(a_block);
        // The band inside which an innovation variance can't be told from zero, `128·k·ε` of the
        // largest weighted second moment: the one in which `MarginalSlopeCovariance::full` takes an
        // eigenvalue for zero.
        let score_scale = (0..k)
            .map(|coordinate| {
                (0..n)
                    .map(|row| {
                        weights[row] * centered[[row, coordinate]] * centered[[row, coordinate]]
                    })
                    .sum::<f64>()
                    / total_weight
            })
            .fold(0.0_f64, f64::max);
        let innovation_floor =
            (128.0 * k as f64 * f64::EPSILON * score_scale).max(f64::MIN_POSITIVE);
        // Coordinate `j` regresses on the centred SCORES below it and not on their innovations, so
        // nothing carries over between them.
        let mut coordinates = Vec::with_capacity(k);
        for j in 0..k {
            let (autoregression, autoregression_range, residual) =
                fit_autoregression(&centered, j, basis.view(), a_centered.view(), weights)?;
            let (log_innovation, log_innovation_range) = fit_log_innovation(
                &residual,
                basis.view(),
                a_centered.view(),
                weights,
                total_weight,
                innovation_floor,
            )?;
            coordinates.push(ConditionalScoreCoordinate {
                autoregression,
                log_innovation,
                autoregression_range,
                log_innovation_range,
            });
        }

        Ok(Some(Self {
            score_dim: k,
            basis_ncols: p,
            coordinates,
            score_mean,
            pair_pvalues,
        }))
    }
}

/// Fits `ζ_j = Σ_{k<j} φ_{jk}(a)·ζ_k + ε_j` and returns the coefficients, their training ranges and
/// `ε_j`.
///
/// Each `φ_{jk}` starts constant. A robust Rao test of that fit's residual against `ã ⊙ ζ_k`, the
/// score statistic for "the coefficient of `ζ_k` depends on `a`", decides whether this one gets the
/// full basis.
fn fit_autoregression(
    centered: &Array2<f64>,
    j: usize,
    basis: ArrayView2<'_, f64>,
    a_centered: ArrayView2<'_, f64>,
    weights: ArrayView1<'_, f64>,
) -> Result<(Vec<Vec<f64>>, Vec<[f64; 2]>, Vec<f64>), String> {
    let n = centered.nrows();
    let response: Vec<f64> = (0..n).map(|row| centered[[row, j]]).collect();
    if j == 0 {
        return Ok((Vec::new(), Vec::new(), response));
    }

    // Stage 1 — constant couplings.
    let mut constant_design = Array2::<f64>::zeros((n, j));
    for row in 0..n {
        for k_index in 0..j {
            constant_design[[row, k_index]] = centered[[row, k_index]];
        }
    }
    let (constant_coeffs, constant_fitted) =
        weighted_ridge_columns(constant_design.view(), &response, weights)?;
    let constant_residual: Vec<f64> = (0..n)
        .map(|row| response[row] - constant_fitted[row])
        .collect();

    // Stage 2 — per-coupling interaction tests on that residual.
    let varying: Vec<bool> = coupling_interaction_pvalues(
        constant_design.view(),
        &constant_residual,
        a_centered,
        weights,
    )?
    .into_iter()
    .map(|p_value| p_value.is_some_and(|p_value| p_value < AUTO_Z_CONDITIONAL_RAO_ALPHA))
    .collect();
    if varying.iter().all(|fires| !fires) {
        let coeffs: Vec<Vec<f64>> = (0..j).map(|k| vec![constant_coeffs[k]]).collect();
        let ranges: Vec<[f64; 2]> = (0..j)
            .map(|k| [constant_coeffs[k], constant_coeffs[k]])
            .collect();
        return Ok((coeffs, ranges, constant_residual));
    }

    // Stage 3 — refit with the promoted couplings expanded over `[1 | a]`.
    let basis_width = basis.ncols();
    let mut widths = Vec::with_capacity(j);
    let mut total_columns = 0usize;
    for &fires in varying.iter() {
        let width = if fires { basis_width } else { 1 };
        widths.push(width);
        total_columns += width;
    }
    let mut design = Array2::<f64>::zeros((n, total_columns));
    let mut offset = 0usize;
    for (k_index, &width) in widths.iter().enumerate() {
        for row in 0..n {
            let score = centered[[row, k_index]];
            if width == 1 {
                design[[row, offset]] = score;
            } else {
                for column in 0..basis_width {
                    design[[row, offset + column]] = score * basis[[row, column]];
                }
            }
        }
        offset += width;
    }
    let (coeffs, fitted) = weighted_ridge_columns(design.view(), &response, weights)?;
    let residual: Vec<f64> = (0..n).map(|row| response[row] - fitted[row]).collect();

    // Unpack into per-coupling blocks and record each one's realised range.
    let mut blocks = Vec::with_capacity(j);
    let mut ranges = Vec::with_capacity(j);
    let mut offset = 0usize;
    for &width in widths.iter() {
        let block: Vec<f64> = coeffs[offset..offset + width].to_vec();
        let range = linear_predictor_range(&block, basis, weights);
        blocks.push(block);
        ranges.push(range);
        offset += width;
    }
    Ok((blocks, ranges, residual))
}

/// The robust Rao p-value of "coupling `φ_k` is constant" for every column `k` of the design
/// `X = ζ_{<j}`, with the constant couplings `φ̂` ESTIMATED (gam#3448).
///
/// The score `S_k(φ̂) = Σ_i w_i r_i ζ_ik ã_i` of the residual `r = ζ_j − Xφ̂` moves with `φ̂` at first
/// order: `∂S_k/∂φ = −G_k` with `G_k = Σ_i w_i ζ_ik ã_i X_iᵀ`, and
/// `φ̂ − φ = M⁻¹ Σ_i w_i r_i X_i` for `M = XᵀWX + λR`. `E[G_k]/n = Cov(a, Σ_{<j,k}(a))` is not zero
/// here: this stage runs because some `Σ(a)` moves. The contributions therefore are
///
/// ```text
/// ψ_i = w_i r_i ζ_ik ã_i − G_k M⁺ (w_i r_i X_i).
/// ```
///
/// The estimated means of the scores and the centring of `ã` need no term: their derivatives
/// `Σ w ζ_k ã`, `Σ w r ã` and `Σ w r ζ_k` have mean zero under the null.
fn coupling_interaction_pvalues(
    design: ArrayView2<'_, f64>,
    residual: &[f64],
    a_centered: ArrayView2<'_, f64>,
    weights: ArrayView1<'_, f64>,
) -> Result<Vec<Option<f64>>, String> {
    let n = design.nrows();
    let j = design.ncols();
    let mut weighted_design = design.to_owned();
    let mut stage_influence = design.to_owned();
    for i in 0..n {
        let wi = weights[i].max(0.0);
        let influence_scale = wi * residual[i];
        weighted_design
            .row_mut(i)
            .iter_mut()
            .for_each(|value| *value *= wi);
        stage_influence
            .row_mut(i)
            .iter_mut()
            .for_each(|value| *value *= influence_scale);
    }
    // The matrix that `weighted_ridge_columns` solved with.
    let mut normal = design.t().dot(&weighted_design);
    normal += &(ridge_penalty(design, weights) * AUTO_Z_CONDITIONAL_RIDGE_REL);
    let m_pinv = preconditioned_normal_pseudoinverse(&normal, n)?;
    let mut p_values = Vec::with_capacity(j);
    for k_index in 0..j {
        // `diag(w ζ_k) X` for `G_k = ãᵀ diag(w ζ_k) X` (r × j), and the naive
        // contributions `w_i r_i ζ_ik ã_i` (n × r).
        let mut coupling_design = weighted_design.clone();
        let mut contributions = a_centered.to_owned();
        for i in 0..n {
            let score = design[[i, k_index]];
            coupling_design
                .row_mut(i)
                .iter_mut()
                .for_each(|value| *value *= score);
            let naive_scale = weights[i].max(0.0) * residual[i] * score;
            contributions
                .row_mut(i)
                .iter_mut()
                .for_each(|value| *value *= naive_scale);
        }
        let g = a_centered.t().dot(&coupling_design);
        // Row `i` of `stage_influence · (G_k M⁺)ᵀ` is `G_k M⁺ (w_i r_i X_i)`.
        let propagation = g.dot(&m_pinv).reversed_axes();
        contributions -= &stage_influence.dot(&propagation);
        // `w_i·r_i·ζ_ik·ã_ij` takes three roundings, the length-`j` correction
        // `j + 2`, and the subtraction one.
        p_values.push(robust_score_contributions_pvalue(
            &contributions,
            j + 6,
            ScoreReference::LargeSample,
        )?);
    }
    Ok(p_values)
}

/// Fits `log d(a) = γᵀ[1 | a]` for the innovation `ε`: a constant, or
/// [`fisher_score_log_linear_variance`] when a Breusch-Pagan test finds that it varies.
fn fit_log_innovation(
    residual: &[f64],
    basis: ArrayView2<'_, f64>,
    a_centered: ArrayView2<'_, f64>,
    weights: ArrayView1<'_, f64>,
    total_weight: f64,
    innovation_floor: f64,
) -> Result<(Vec<f64>, [f64; 2]), String> {
    let raw = residual
        .iter()
        .zip(weights.iter())
        .map(|(&value, &weight)| weight * value * value)
        .sum::<f64>()
        / total_weight;
    if !raw.is_finite() {
        return Err(format!(
            "conditional score covariance innovation variance is {raw}, which no log-linear \
             variance model can represent"
        ));
    }
    let homoskedastic = raw.max(innovation_floor);
    let constant = vec![homoskedastic.ln()];
    let constant_range = [constant[0], constant[0]];

    // Collinear scores are an expected input and not refused. `log 0` is no number, so the innovation
    // is held at the band inside which `MarginalSlopeCovariance::full` takes an eigenvalue for zero: it
    // adds no spread at the working precision. Below it there is nothing to model.
    if raw <= innovation_floor {
        return Ok((constant, constant_range));
    }

    // Breusch-Pagan: does the innovation variance depend on `a` at all?
    let bp_residual: Vec<f64> = residual
        .iter()
        .map(|&value| value * value - homoskedastic)
        .collect();
    let fires =
        robust_conditional_score_pvalue(a_centered, &bp_residual, weights, ScoreReference::LargeSample)?
        .is_some_and(|p_value| p_value < AUTO_Z_CONDITIONAL_RAO_ALPHA);
    if !fires {
        return Ok((constant, constant_range));
    }

    let gamma = fisher_score_log_linear_variance(residual, basis, weights, homoskedastic.ln())?;
    let range = linear_predictor_range(&gamma, basis, weights);
    Ok((gamma, range))
}

/// The Gaussian maximum-likelihood fit of `ε_i ~ N(0, exp(A_iᵀγ))` by Fisher scoring with a line
/// search, from the constant model `γ = (seed_log_variance, 0, …)`.
///
/// With `d_i = exp(A_iᵀγ)` the score is `s(γ) = ½ Σ_i w_i A_i (ε_i²/d_i − 1)` and the information
/// `I(γ) = ½ Σ_i w_i A_i A_iᵀ`, so the step is the weighted least-squares fit of `ε²/d − 1` on `A`. The
/// `γ` returned solves `s(γ) = 0`: the ridge of that fit damps the step and does not move the root.
///
/// A regression of `log ε²` (Harvey) would take one step, but its intercept is biased by
/// `E[log χ²₁] = −1.2704` and its slopes are inefficient.
///
/// The one estimator of a moving variance, here and in the calibration of a single score (gam#4019).
pub(crate) fn fisher_score_log_linear_variance(
    residual: &[f64],
    basis: ArrayView2<'_, f64>,
    weights: ArrayView1<'_, f64>,
    seed_log_variance: f64,
) -> Result<Vec<f64>, String> {
    let n = residual.len();
    let width = basis.ncols();
    let mut gamma = vec![0.0_f64; width];
    gamma[0] = seed_log_variance;

    // `ℓ(γ) = −½ Σ w (A_iᵀγ + ε_i²·exp(−A_iᵀγ))` up to a constant, with its rounding band. `A_iᵀγ` is an
    // inner product of `width` terms, five more operations form the term of the row, and `n − 1`
    // additions sum them: `γ_{n+width+4}` of the absolute sum. An iterate past the range of `exp` is no
    // step up, and the line search halves it.
    let log_likelihood = |coefficients: &[f64]| -> Option<(f64, f64)> {
        let mut total = 0.0_f64;
        let mut magnitude = 0.0_f64;
        for row in 0..n {
            let weight = weights[row];
            if !(weight > 0.0) {
                continue;
            }
            let mut linear = 0.0;
            for column in 0..width {
                linear += coefficients[column] * basis[[row, column]];
            }
            let term = 0.5 * weight * (linear + residual[row] * residual[row] * (-linear).exp());
            total -= term;
            magnitude += term.abs();
        }
        total.is_finite().then(|| {
            (
                total,
                gam_linalg::roundoff::accumulation_growth(n + width + 4) * magnitude,
            )
        })
    };

    // The line search is needed. `Σ w A Aᵀ` is the EXPECTED information and the observed one carries a
    // weight `ε²/d`, so the full step overshoots: on a cubic span `max|A·Δγ|` went 3.21, 1.04, 1.66, and
    // a rule that stopped when the step no longer shrank ended 4.5 nats of `log d` short of the optimum.
    // Damped, the likelihood rises with every step, and it is strictly concave.
    let (mut current, mut current_band) = log_likelihood(&gamma).ok_or_else(|| {
        format!("log-linear variance seed log v = {} is not evaluable", gamma[0])
    })?;
    // Every step that continues gains more than the bands of its two evaluations, and a concave
    // likelihood bounded above has only finitely many such gains: no cap on the steps is needed.
    loop {
        let mut deviation = Array1::<f64>::zeros(n);
        for row in 0..n {
            let mut linear = 0.0;
            for column in 0..width {
                linear += gamma[column] * basis[[row, column]];
            }
            deviation[row] = residual[row] * residual[row] * (-linear).exp() - 1.0;
        }
        if !deviation.iter().all(|value| value.is_finite()) {
            return Err("log-linear variance iterate left the representable range".to_string());
        }
        let (step, _) = weighted_ridge_columns(
            basis,
            deviation.as_slice().expect("deviation is standard layout"),
            weights,
        )?;
        // Halve until the step ascends, by more than the rounding bands. A trial that no longer moves
        // `γ` can't.
        let mut trial = 1.0_f64;
        let mut accepted: Option<(Vec<f64>, f64, f64)> = None;
        while trial > 0.0 {
            let candidate: Vec<f64> = gamma
                .iter()
                .zip(step.iter())
                .map(|(value, direction)| value + trial * direction)
                .collect();
            if candidate
                .iter()
                .zip(gamma.iter())
                .all(|(new, old)| new.to_bits() == old.to_bits())
            {
                break;
            }
            if let Some((value, band)) = log_likelihood(&candidate)
                && value > current
            {
                accepted = Some((candidate, value, band));
                break;
            }
            trial *= 0.5;
        }
        let Some((candidate, value, band)) = accepted else {
            // No representable step ascends: this IS the optimum to round-off.
            break;
        };
        let gain = value - current;
        let gain_band = band + current_band;
        gamma = candidate;
        current = value;
        current_band = band;
        if gain <= gain_band {
            break;
        }
    }
    Ok(gamma)
}

/// `[min, max]` of `coeffs·[1 | a]` over the training rows that carry weight.
fn linear_predictor_range(
    coeffs: &[f64],
    basis: ArrayView2<'_, f64>,
    weights: ArrayView1<'_, f64>,
) -> [f64; 2] {
    if coeffs.len() == 1 {
        return [coeffs[0], coeffs[0]];
    }
    let mut low = f64::INFINITY;
    let mut high = f64::NEG_INFINITY;
    for row in 0..basis.nrows() {
        if !(weights[row] > 0.0) {
            continue;
        }
        let mut linear = 0.0;
        for column in 0..coeffs.len() {
            linear += coeffs[column] * basis[[row, column]];
        }
        low = low.min(linear);
        high = high.max(linear);
    }
    if !(low.is_finite() && high.is_finite() && low <= high) {
        return [coeffs[0], coeffs[0]];
    }
    [low, high]
}

/// Weighted ridge of `response` on `design`, with the penalty of the calibration of the scores. Returns
/// the coefficients and the fitted values.
fn weighted_ridge_columns(
    design: ArrayView2<'_, f64>,
    response: &[f64],
    weights: ArrayView1<'_, f64>,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let penalty = ridge_penalty(design, weights);
    let response_array = Array1::from_vec(response.to_vec());
    let response_column = response_array.view().insert_axis(ndarray::Axis(1));
    let (coeffs, fitted) = gam_linalg::utils::gaussian_weighted_ridge(
        design,
        response_column,
        penalty.view(),
        weights,
        AUTO_Z_CONDITIONAL_RIDGE_REL,
    )?;
    Ok((
        coeffs.column(0).to_vec(),
        fitted.column(0).to_vec(),
    ))
}

/// The penalty `R = diag(Σ_i w_i x_ij²)` of [`weighted_ridge_columns`], floored above zero for a column
/// of zeros.
fn ridge_penalty(design: ArrayView2<'_, f64>, weights: ArrayView1<'_, f64>) -> Array2<f64> {
    let width = design.ncols();
    let mut penalty = Array2::<f64>::zeros((width, width));
    for column in 0..width {
        let diagonal = design
            .column(column)
            .iter()
            .zip(weights.iter())
            .map(|(&value, &weight)| weight * value * value)
            .sum::<f64>()
            .max(f64::MIN_POSITIVE);
        penalty[[column, column]] = diagonal;
    }
    penalty
}

#[cfg(test)]
mod tests;
