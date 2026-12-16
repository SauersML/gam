//! The Jeffreys term `Φ = ½log|I|` of a single-predictor fit on its design's identifiable
//! subspace, with its derivatives in the coefficients and along a moving design.
//!
//! With `X̃ = diag(√a)X` for the fixed case weights `a`, and `μ`, `Q` the nonzero eigenvalues and
//! eigenvectors of `X̃ᵀX̃`, the columns of `N = X̃Qμ^{-1/2}` are orthonormal and
//!
//! ```text
//!   Φ = ½log|NᵀWN|,   W = diag(w(η)),
//! ```
//!
//! whatever the scale and rotation of the coefficients. `Q` and `μ` are held at the design they
//! were read from, so a moving design enters through `N` alone and `Φ` keeps the term
//! `−½log|NᵀN|`.

use super::*;
use crate::mixture_link::fisher_weight_jet5_for_inverse_link;
use gam_linalg::faer_ndarray::{
    FaerCholeskyFactor, fast_ab, fast_abt, fast_atb, fast_atv, fast_xt_diag_x, fast_xt_diag_y,
};
use gam_linalg::matrix::symmetrize_in_place;
use gam_problem::InverseLink;
use std::sync::OnceLock;

/// `diag(scale)·rows`.
pub(super) fn scaled_rows(rows: &Array2<f64>, scale: &Array1<f64>) -> Array2<f64> {
    rows * &scale.view().insert_axis(Axis(1))
}

/// `diag(scale)·X·F`.
fn weighted_rows(
    x: &Array2<f64>,
    factor: &Array2<f64>,
    scale: Option<&Array1<f64>>,
) -> Array2<f64> {
    let rows = fast_ab(x, factor);
    match scale {
        Some(scale) => scaled_rows(&rows, scale),
        None => rows,
    }
}

/// `diag(A Bᵀ)`.
pub(super) fn row_dot(a: &Array2<f64>, b: &Array2<f64>) -> Array1<f64> {
    (a * b).sum_axis(Axis(1))
}

/// `((AAᵀ)∘(BBᵀ))M`, or its derivative along `motion = [Ȧ, Ḃ, Ṁ]`.
///
/// Two exact routes, taken by predicted work: one weighted cross-product `Aᵀdiag(m)B` per column
/// of `M`, or the `n×n` product formed one row block at a time.
pub(super) fn hadamard_gram_apply(
    a: &Array2<f64>,
    b: &Array2<f64>,
    m: &Array2<f64>,
    motion: Option<[&Array2<f64>; 3]>,
) -> Array2<f64> {
    let (n, columns) = m.dim();
    if n * (a.ncols() + b.ncols() + columns) < 2 * columns * a.ncols() * b.ncols() {
        hadamard_gram_by_row_blocks(a, b, m, motion)
    } else {
        hadamard_gram_by_columns(a, b, m, motion)
    }
}

fn hadamard_gram_by_columns(
    a: &Array2<f64>,
    b: &Array2<f64>,
    m: &Array2<f64>,
    motion: Option<[&Array2<f64>; 3]>,
) -> Array2<f64> {
    let mut out = Array2::<f64>::zeros(m.raw_dim());
    for (index, mut column) in out.columns_mut().into_iter().enumerate() {
        let weight = m.column(index);
        let cross = fast_xt_diag_y(a, &weight, b);
        let image = fast_ab(a, &cross);
        column.assign(&match motion {
            None => row_dot(&image, b),
            Some([a_dot, b_dot, m_dot]) => {
                let cross_dot = fast_xt_diag_y(a_dot, &weight, b)
                    + fast_xt_diag_y(a, &weight, b_dot)
                    + fast_xt_diag_y(a, &m_dot.column(index), b);
                let image_dot = fast_ab(a_dot, &cross) + fast_ab(a, &cross_dot);
                row_dot(&image_dot, b) + row_dot(&image, b_dot)
            }
        });
    }
    out
}

fn hadamard_gram_by_row_blocks(
    a: &Array2<f64>,
    b: &Array2<f64>,
    m: &Array2<f64>,
    motion: Option<[&Array2<f64>; 3]>,
) -> Array2<f64> {
    let blocks = gam_linalg::pairwise_reduce::par_deterministic_block_fold(
        m.nrows(),
        |range: core::ops::Range<usize>| {
            gam_problem::with_nested_parallel(|| {
                let start = range.start;
                let rows = s![range, ..];
                let gram = |x: &Array2<f64>, y: &Array2<f64>| fast_abt(&x.slice(rows), y);
                let (gram_a, gram_b) = (gram(a, a), gram(b, b));
                let mut block = match motion {
                    None => Array2::zeros((gram_a.nrows(), m.ncols())),
                    Some([a_dot, b_dot, _]) => {
                        let gram_a_dot = gram(a_dot, a) + gram(a, a_dot);
                        let gram_b_dot = gram(b_dot, b) + gram(b, b_dot);
                        fast_ab(&(gram_a_dot * &gram_b + &gram_a * &gram_b_dot), m)
                    }
                };
                block += &fast_ab(&(gram_a * &gram_b), motion.map_or(m, |[_, _, m_dot]| m_dot));
                vec![(start, block)]
            })
        },
        |mut left, right| {
            left.extend(right);
            left
        },
    );
    let mut out = Array2::<f64>::zeros(m.raw_dim());
    for (start, block) in blocks.into_iter().flatten() {
        out.slice_mut(s![start..start + block.nrows(), ..]).assign(&block);
    }
    out
}

/// The rows `yᵢ = rᵢFᵀxᵢ` of a design in the coordinates where its curvature
/// `G = Σᵢ rᵢ²wᵢxᵢxᵢᵀ + S` is the identity, `FᵀGF = I`.
pub(super) struct WhitenedRows {
    pub(super) rows: Array2<f64>,
    pub(super) factor: Array2<f64>,
    /// `r`; absent where every entry is one.
    pub(super) scale: Option<Array1<f64>>,
    /// `w`, `∂w/∂η` and `∂²w/∂η²`.
    pub(super) weight: [Array1<f64>; 3],
}

/// The derivative of [`WhitenedRows`] along one direction `(Ẋ, η̇, Ṡ)`, with `F` moving as
/// `G^{-1/2}` does.
pub(super) struct RowMotion {
    pub(super) eta: Array1<f64>,
    /// `rᵢFᵀẋᵢ`; absent for a fixed design.
    pub(super) design: Option<Array2<f64>>,
    /// `FᵀĠF`.
    pub(super) gram: Array2<f64>,
    pub(super) rows: Array2<f64>,
}

impl WhitenedRows {
    pub(super) fn whiten(&self, x: &Array2<f64>) -> Array2<f64> {
        weighted_rows(x, &self.factor, self.scale.as_ref())
    }

    pub(super) fn motion(
        &self,
        x: Option<&Array2<f64>>,
        eta: Array1<f64>,
        penalty: Option<&Array2<f64>>,
    ) -> RowMotion {
        let [w, w1, _] = &self.weight;
        let mut gram = fast_xt_diag_x(&self.rows, &(w1 * &eta));
        if let Some(penalty) = penalty {
            gram += &fast_atb(&self.factor, &fast_ab(penalty, &self.factor));
        }
        let design = x.map(|x| self.whiten(x));
        if let Some(design) = &design {
            let half = fast_xt_diag_y(design, w, &self.rows);
            gram += &half;
            gram += &half.t();
        }
        let mut rows = fast_ab(&self.rows, &gram) * -0.5;
        if let Some(design) = &design {
            rows += design;
        }
        RowMotion { eta, design, gram, rows }
    }

    /// `(FᵀG̈F, ÿ)` along `a` and `b`, where the design and the predictor also move by their own
    /// second derivatives `x` and `eta`.
    fn second_motion(
        &self,
        a: &RowMotion,
        b: &RowMotion,
        x: Option<&Array2<f64>>,
        eta: Option<&Array1<f64>>,
    ) -> (Array2<f64>, Array2<f64>) {
        let [w, w1, w2] = &self.weight;
        let mut curvature = w2 * &a.eta * &b.eta;
        if let Some(eta) = eta {
            curvature += &(w1 * eta);
        }
        let mut gram = fast_xt_diag_x(&self.rows, &curvature);
        let mut add = |left: &Array2<f64>, weight: &Array1<f64>, right: &Array2<f64>| {
            let half = fast_xt_diag_y(left, weight, right);
            gram += &half;
            gram += &half.t();
        };
        let mut rows = Array2::<f64>::zeros(self.rows.raw_dim());
        for (moving, other) in [(a, b), (b, a)] {
            if let Some(design) = &moving.design {
                add(&self.rows, &(w1 * &other.eta), design);
                rows.scaled_add(-0.5, &fast_ab(design, &other.gram));
            }
        }
        if let (Some(design_a), Some(design_b)) = (&a.design, &b.design) {
            add(design_a, w, design_b);
        }
        if let Some(x) = x {
            let design = self.whiten(x);
            add(&self.rows, w, &design);
            rows += &design;
        }
        let product = fast_ab(&a.gram, &b.gram);
        let factor_motion = (&product + &product.t()) * 0.375 - &gram * 0.5;
        rows += &fast_ab(&self.rows, &factor_motion);
        (gram, rows)
    }
}

/// `(F, ½log|G|₊)` with `FFᵀ = G⁺`, over the eigenvalues the eigensolver resolves from zero.
fn spectral_inverse_root(gram: &Array2<f64>) -> Result<(Array2<f64>, f64), EstimationError> {
    if gram.is_empty() {
        return Ok((Array2::zeros((0, 0)), 0.0));
    }
    let (values, vectors) = gram
        .eigh(Side::Lower)
        .map_err(EstimationError::EigendecompositionFailed)?;
    let largest = values.iter().copied().fold(0.0_f64, f64::max);
    let resolution = values.len() as f64 * f64::EPSILON * largest;
    let kept: Vec<usize> = (0..values.len()).filter(|&i| values[i] > resolution).collect();
    if kept.is_empty() {
        return Err(EstimationError::InnerSolveUnresolvedAtRho {
            context: "the Jeffreys information has no positive direction",
        });
    }
    let mut root = vectors.select(Axis(1), &kept);
    let mut half_log_det = 0.0;
    for (mut column, &index) in root.columns_mut().into_iter().zip(&kept) {
        column /= values[index].sqrt();
        half_log_det += 0.5 * values[index].ln();
    }
    Ok((root, half_log_det))
}

/// The Cholesky factor of the reduced Fisher information and its `½log|·|`, where every pivot
/// stands above rounding.
fn resolved_cholesky(fisher: &Array2<f64>) -> Option<(FaerCholeskyFactor, f64)> {
    let factor = fisher.cholesky(Side::Lower).ok()?;
    let pivots = factor.diag();
    let (smallest, largest) = pivots
        .iter()
        .fold((f64::INFINITY, 0.0_f64), |(low, high), &pivot| (low.min(pivot), high.max(pivot)));
    let resolution = pivots.len() as f64 * f64::EPSILON * largest * largest;
    let half_log_det = pivots.iter().map(|pivot| pivot.ln()).sum::<f64>();
    (smallest * smallest > resolution && half_log_det.is_finite()).then_some((factor, half_log_det))
}

/// `F` with `FFᵀ = I⁺` and `½log|I|₊` of the reduced Fisher information.
fn fisher_inverse_root(fisher: &Array2<f64>) -> Result<(Array2<f64>, f64), EstimationError> {
    match resolved_cholesky(fisher) {
        // `I⁻¹L = L⁻ᵀ`.
        Some((factor, half_log_det)) => {
            Ok((factor.solve_mat(&factor.lower_triangular()), half_log_det))
        }
        None => spectral_inverse_root(fisher),
    }
}

/// `w` and its first four `η`-derivatives, row by row.
fn fisher_weight_jets(
    link: &InverseLink,
    eta: &Array1<f64>,
) -> Result<[Array1<f64>; 5], EstimationError> {
    let mut jets: [Array1<f64>; 5] = std::array::from_fn(|_| Array1::zeros(eta.len()));
    for (row, &eta) in eta.iter().enumerate() {
        let jet = fisher_weight_jet5_for_inverse_link(link, eta)?;
        for (order, value) in [jet.0, jet.1, jet.2, jet.3, jet.4].into_iter().enumerate() {
            jets[order][row] = value;
        }
    }
    Ok(jets)
}

/// What the Jeffreys term reads of a design and its case weights alone. One inner solve builds it
/// once and evaluates every Newton iterate on it (#1575).
pub(crate) struct FirthDesignFactor {
    x: Array2<f64>,
    /// `√a`; absent without case weights.
    scale: Option<Array1<f64>>,
    /// `Qμ^{-1/2}`.
    basis: Array2<f64>,
    /// `N`.
    orthonormal: Array2<f64>,
}

impl FirthDesignFactor {
    pub(crate) fn x(&self) -> &Array2<f64> {
        &self.x
    }

    /// `NᵀWN`.
    fn fisher(&self, w: &Array1<f64>) -> Array2<f64> {
        fast_xt_diag_x(&self.orthonormal, w)
    }

    fn check_rows(&self, eta: &Array1<f64>) -> Result<(), EstimationError> {
        if eta.len() != self.x.nrows() {
            crate::bail_invalid_estim!(
                "the Jeffreys term has {} design rows and {} linear predictors",
                self.x.nrows(),
                eta.len()
            );
        }
        Ok(())
    }
}

/// The Jeffreys log-density `½log|I(η)|` of one unit-weight design under one inverse link.
///
/// It evaluates the value [`FirthDenseOperator`] carries without what only the derivatives need:
/// a Metropolis ratio reads nothing more.
pub struct JeffreysHalfLogDet {
    design: Arc<FirthDesignFactor>,
    link: InverseLink,
}

impl JeffreysHalfLogDet {
    pub fn new(link: &InverseLink, x_dense: &Array2<f64>) -> Result<Self, EstimationError> {
        Ok(Self {
            design: FirthDenseOperator::build_design_factor_with_observation_weights(x_dense, None)?,
            link: link.clone(),
        })
    }

    pub fn at(&self, eta: &Array1<f64>) -> Result<f64, EstimationError> {
        self.design.check_rows(eta)?;
        let mut w = Array1::<f64>::zeros(eta.len());
        for (weight, &eta) in w.iter_mut().zip(eta) {
            *weight = fisher_weight_jet5_for_inverse_link(&self.link, eta)?.0;
        }
        let fisher = self.design.fisher(&w);
        match resolved_cholesky(&fisher) {
            Some((_, half_log_det)) => Ok(half_log_det),
            None => spectral_inverse_root(&fisher).map(|(_, half_log_det)| half_log_det),
        }
    }
}

/// The Jeffreys term at one linear predictor. Its case-weighted hat diagonal is
/// `mᵢ = |uᵢ|²` for the rows `uᵢ` that whiten the Fisher information.
pub struct FirthDenseOperator {
    design: Arc<FirthDesignFactor>,
    pub(super) fisher: WhitenedRows,
    /// `∂³w/∂η³` and `∂⁴w/∂η⁴`.
    pub(super) w3: Array1<f64>,
    pub(super) w4: Array1<f64>,
    half_log_det: f64,
    /// `m`.
    pub(super) leverage: Array1<f64>,
    /// `((UUᵀ)∘(UUᵀ))diag(w')X`, which the curvature `H_φ` and the Laplace correction read and
    /// the value and the score do not.
    score_design: OnceLock<Array2<f64>>,
}

/// The derivative of the Jeffreys term's rows along one direction `(Ẋ, η̇)`.
pub(super) struct JeffreysMotion {
    x: Option<Arc<Array2<f64>>>,
    pub(super) fisher: RowMotion,
    /// `ṁ`.
    leverage: Array1<f64>,
    /// `Ṅ` and `NᵀṄ`; absent for a fixed design.
    orthonormal: Option<[Array2<f64>; 2]>,
}

/// `Σᵢⱼ AᵢⱼBᵢⱼ`.
pub(super) fn inner(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    ndarray::Zip::from(a).and(b).fold(0.0, |sum, &a, &b| sum + a * b)
}

impl FirthDenseOperator {
    pub fn build_for_link(
        link: &InverseLink,
        x_dense: &Array2<f64>,
        eta: &Array1<f64>,
    ) -> Result<Self, EstimationError> {
        let design = Self::build_design_factor_with_observation_weights(x_dense, None)?;
        Self::build_from_design_factor(&design, link, eta)
    }

    pub fn build_with_observation_weights_for_link(
        link: &InverseLink,
        x_dense: &Array2<f64>,
        eta: &Array1<f64>,
        observation_weights: ndarray::ArrayView1<'_, f64>,
    ) -> Result<Self, EstimationError> {
        let design = Self::build_design_factor_with_observation_weights(
            x_dense,
            Some(observation_weights),
        )?;
        Self::build_from_design_factor(&design, link, eta)
    }

    pub(crate) fn build_design_factor_with_observation_weights(
        x_dense: &Array2<f64>,
        observation_weights: Option<ndarray::ArrayView1<'_, f64>>,
    ) -> Result<Arc<FirthDesignFactor>, EstimationError> {
        if let Some(weights) = observation_weights {
            if weights.len() != x_dense.nrows() {
                crate::bail_invalid_estim!(
                    "the Jeffreys term has {} design rows and {} case weights",
                    x_dense.nrows(),
                    weights.len()
                );
            }
            if let Some((row, weight)) = weights
                .iter()
                .enumerate()
                .find(|(_, weight)| !(weight.is_finite() && **weight >= 0.0))
            {
                crate::bail_invalid_estim!(
                    "the Jeffreys term needs finite nonnegative case weights, got {weight} at row \
                     {row}"
                );
            }
        }
        let scale = observation_weights.map(|weights| weights.mapv(f64::sqrt));
        let weighted = scale.as_ref().map(|scale| scaled_rows(x_dense, scale));
        let weighted = weighted.as_ref().unwrap_or(x_dense);
        let (basis, _) = spectral_inverse_root(&fast_atb(weighted, weighted))?;
        Ok(Arc::new(FirthDesignFactor {
            orthonormal: fast_ab(weighted, &basis),
            x: x_dense.clone(),
            scale,
            basis,
        }))
    }

    pub(crate) fn build_from_design_factor(
        design: &Arc<FirthDesignFactor>,
        link: &InverseLink,
        eta: &Array1<f64>,
    ) -> Result<Self, EstimationError> {
        design.check_rows(eta)?;
        let [w, w1, w2, w3, w4] = fisher_weight_jets(link, eta)?;
        let (root, half_log_det) = fisher_inverse_root(&design.fisher(&w))?;
        let rows = fast_ab(&design.orthonormal, &root);
        Ok(Self {
            leverage: row_dot(&rows, &rows),
            fisher: WhitenedRows {
                rows,
                factor: fast_ab(&design.basis, &root),
                scale: design.scale.clone(),
                weight: [w, w1, w2],
            },
            design: Arc::clone(design),
            w3,
            w4,
            half_log_det,
            score_design: OnceLock::new(),
        })
    }

    pub(super) fn x(&self) -> &Array2<f64> {
        &self.design.x
    }

    pub(super) fn score_design(&self) -> &Array2<f64> {
        self.score_design.get_or_init(|| {
            let rows = &self.fisher.rows;
            hadamard_gram_apply(rows, rows, &scaled_rows(self.x(), &self.fisher.weight[1]), None)
        })
    }

    #[inline]
    pub(crate) fn jeffreys_logdet(&self) -> f64 {
        self.half_log_det
    }

    /// `∂Φ/∂η = ½w'∘m`.
    pub(crate) fn pirls_jeffreys_eta_score(&self) -> Array1<f64> {
        &self.fisher.weight[1] * &self.leverage * 0.5
    }

    /// `g_φ = ∂Φ/∂β = Xᵀ∂Φ/∂η`.
    pub(crate) fn jeffreys_beta_gradient(&self) -> Array1<f64> {
        fast_atv(self.x(), &self.pirls_jeffreys_eta_score())
    }

    pub fn jeffreys_logdet_and_beta_gradient(&self) -> (f64, Array1<f64>) {
        (self.jeffreys_logdet(), self.jeffreys_beta_gradient())
    }

    /// `H_φ = ∂²Φ/∂β² = ½Xᵀ[diag(w''∘m) − diag(w')((UUᵀ)∘(UUᵀ))diag(w')]X`.
    pub(crate) fn hphi_at_mode(&self) -> Result<Array2<f64>, EstimationError> {
        let [_, w1, w2] = &self.fisher.weight;
        let mut hphi = fast_xt_diag_x(self.x(), &(w2 * &self.leverage));
        hphi -= &fast_xt_diag_y(self.x(), w1, self.score_design());
        hphi *= 0.5;
        symmetrize_in_place(&mut hphi);
        if let Some(bad) = hphi.iter().find(|value| !value.is_finite()) {
            crate::bail_invalid_estim!("the Jeffreys curvature has a non-finite entry ({bad})");
        }
        Ok(hphi)
    }

    pub(super) fn motion(&self, x: Option<&Arc<Array2<f64>>>, eta: Array1<f64>) -> JeffreysMotion {
        let fisher = self.fisher.motion(x.map(|x| &**x), eta, None);
        JeffreysMotion {
            leverage: row_dot(&self.fisher.rows, &fisher.rows) * 2.0,
            fisher,
            orthonormal: x.map(|x| {
                let moved = self.orthonormal_rows(x);
                let gram = fast_atb(&self.design.orthonormal, &moved);
                [moved, gram]
            }),
            x: x.cloned(),
        }
    }

    /// `diag(√a)·x·Qμ^{-1/2}`.
    fn orthonormal_rows(&self, x: &Array2<f64>) -> Array2<f64> {
        weighted_rows(x, &self.design.basis, self.design.scale.as_ref())
    }

    /// `Φ̇`.
    pub(super) fn value_slope(&self, along: &JeffreysMotion) -> f64 {
        let metric = along.orthonormal.as_ref().map_or(0.0, |[_, gram]| gram.diag().sum());
        0.5 * along.fisher.gram.diag().sum() - metric
    }

    /// `ġ_φ`.
    pub(super) fn score_slope(&self, along: &JeffreysMotion) -> Array1<f64> {
        let mut slope = fast_atv(self.x(), &self.row_score_slope(along));
        if let Some(x) = &along.x {
            slope += &fast_atv(&**x, &(&self.fisher.weight[1] * &self.leverage));
        }
        slope * 0.5
    }

    /// The derivative of `w'∘m`.
    fn row_score_slope(&self, along: &JeffreysMotion) -> Array1<f64> {
        let [_, w1, w2] = &self.fisher.weight;
        w2 * &along.fisher.eta * &self.leverage + w1 * &along.leverage
    }

    /// `(Φ̈, g̈_φ)` along `a` and `b`, where the design and the predictor also move by their own
    /// second derivatives `x` and `eta`.
    pub(super) fn curvature(
        &self,
        a: &JeffreysMotion,
        b: &JeffreysMotion,
        x: Option<&Array2<f64>>,
        eta: Option<&Array1<f64>>,
    ) -> (f64, Array1<f64>) {
        let [_, w1, w2] = &self.fisher.weight;
        let (eta_a, eta_b) = (&a.fisher.eta, &b.fisher.eta);
        let (gram, rows) = self.fisher.second_motion(&a.fisher, &b.fisher, x, eta);
        let mut value = 0.5 * (gram.diag().sum() - inner(&a.fisher.gram, &b.fisher.gram));
        if let (Some([moved_a, gram_a]), Some([moved_b, gram_b])) = (&a.orthonormal, &b.orthonormal)
        {
            value += inner(gram_a, gram_b) + inner(gram_a, &gram_b.t().to_owned())
                - inner(moved_a, moved_b);
        }

        let leverage =
            (row_dot(&a.fisher.rows, &b.fisher.rows) + row_dot(&self.fisher.rows, &rows)) * 2.0;
        let mut row_score = &self.w3 * eta_a * eta_b * &self.leverage
            + w2 * &(eta_a * &b.leverage + eta_b * &a.leverage)
            + w1 * &leverage;
        if let Some(eta) = eta {
            row_score += &(w2 * eta * &self.leverage);
        }
        let mut score = fast_atv(self.x(), &row_score);
        for (moving, other) in [(a, b), (b, a)] {
            if let Some(x) = &moving.x {
                score += &fast_atv(&**x, &self.row_score_slope(other));
            }
        }
        if let Some(x) = x {
            value -= inner(&self.design.orthonormal, &self.orthonormal_rows(x));
            score += &fast_atv(x, &(w1 * &self.leverage));
        }
        (value, score * 0.5)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mixture_link::logit_inverse_link_jet5;
    use gam_problem::StandardLink;
    use ndarray::array;

    impl FirthDenseOperator {
        /// `w∘m`, the diagonal of the Jeffreys hat matrix.
        pub(crate) fn pirls_hat_diag(&self) -> Array1<f64> {
            &self.fisher.weight[0] * &self.leverage
        }
    }

    fn build_logit_firth_dense_operator(
        x_dense: &Array2<f64>,
        eta: &Array1<f64>,
    ) -> Result<FirthDenseOperator, EstimationError> {
        FirthDenseOperator::build_for_link(
            &InverseLink::Standard(StandardLink::Logit),
            x_dense,
            eta,
        )
    }

    fn build_weighted_logit_firth_dense_operator(
        x_dense: &Array2<f64>,
        eta: &Array1<f64>,
        observation_weights: ndarray::ArrayView1<'_, f64>,
    ) -> Result<FirthDenseOperator, EstimationError> {
        FirthDenseOperator::build_with_observation_weights_for_link(
            &InverseLink::Standard(StandardLink::Logit),
            x_dense,
            eta,
            observation_weights,
        )
    }

    pub(crate) fn logisticweight(eta: f64) -> f64 {
        logit_inverse_link_jet5(eta).d1
    }

    pub(crate) fn weighted_firthphivalue(
        x: &Array2<f64>,
        beta: &Array1<f64>,
        observation_weights: &Array1<f64>,
    ) -> f64 {
        let eta = x.dot(beta);
        let op = build_weighted_logit_firth_dense_operator(x, &eta, observation_weights.view())
            .expect("weighted firth operator");
        op.jeffreys_logdet()
    }

    #[test]
    pub(crate) fn firth_reduced_fisher_logdet_is_finite_for_barely_pd_matrix() {
        let fisher = array![[16.0, 0.0], [0.0, 1e-15]];
        let (root, half_log_det) =
            fisher_inverse_root(&fisher).expect("barely positive-definite reduced fisher");
        let k_reduced = root.dot(&root.t());
        let expected = 0.5 * 16.0_f64.ln();

        assert!(
            half_log_det.is_finite(),
            "barely positive-definite reduced fisher produced non-finite half logdet: {half_log_det}"
        );
        assert!(
            (half_log_det - expected).abs() < 1e-12,
            "near-null Fisher direction should be excluded from pseudo-logdet: got {half_log_det}, expected {expected}"
        );
        assert!(
            k_reduced.iter().all(|value| value.is_finite()),
            "barely positive-definite reduced fisher produced non-finite inverse entries: {k_reduced:?}"
        );
        assert!(
            k_reduced[[1, 1]].abs() < f64::EPSILON,
            "near-null Fisher direction should be excluded from pseudo-inverse: {k_reduced:?}"
        );
    }

    #[test]
    pub(crate) fn firth_logisticweight_derivatives_match_finite_difference() {
        // Validates op.fisher.weight[0][i] (= jet.d1) and op.w1..w4[i] (= jet.d2..jet.d5)
        // against direct central finite differences of the logistic inverse
        // link pdf w(η) = μ(η)(1−μ(η)).
        //
        // Nested central differences amplify roundoff by 1/h per nesting
        // level, so a d1fd-of-d1fd-of-d2fd cannot deliver the tolerances
        // that 4th-order agreement requires. The principled replacement is
        // a direct higher-order stencil whose truncation and roundoff are
        // both controlled by a single step h:
        //
        //   d1  (2-pt):  (f(z+h) − f(z−h)) / (2h)                       O(h²) trunc
        //   d2  (3-pt):  (f(z+h) − 2f(z) + f(z−h)) / h²                 O(h²) trunc
        //   d3  (4-pt):  (−f(z−2h)+2f(z−h)−2f(z+h)+f(z+2h)) / (2h³)     O(h²) trunc
        //   d4  (5-pt):  (f(z−2h)−4f(z−h)+6f(z)−4f(z+h)+f(z+2h)) / h⁴   O(h²) trunc
        //
        // At h = 1e-2 the logistic pdf and its higher derivatives stay of
        // order ≤ 1, so truncation O(h²·M) ≲ 1e-4 and roundoff O(ε/h^n)
        // is well below any asserted tolerance through the 4th order.
        let x = array![
            [1.0, -1.1, 0.2],
            [1.0, -0.5, -0.6],
            [1.0, 0.0, 0.3],
            [1.0, 0.8, -0.4],
            [1.0, 1.2, 0.7],
        ];
        let beta = array![0.15, -0.6, 0.35];
        let eta = x.dot(&beta);
        let op = build_logit_firth_dense_operator(&x, &eta).expect("firth operator");

        let h = 1e-2_f64;
        let w = |z: f64| logisticweight(z);
        let d1direct = |z: f64| (w(z + h) - w(z - h)) / (2.0 * h);
        let d2direct = |z: f64| (w(z + h) - 2.0 * w(z) + w(z - h)) / (h * h);
        let d3direct = |z: f64| {
            (-w(z - 2.0 * h) + 2.0 * w(z - h) - 2.0 * w(z + h) + w(z + 2.0 * h)) / (2.0 * h.powi(3))
        };
        let d4direct = |z: f64| {
            (w(z - 2.0 * h) - 4.0 * w(z - h) + 6.0 * w(z) - 4.0 * w(z + h) + w(z + 2.0 * h))
                / h.powi(4)
        };
        for i in 0..eta.len() {
            let z = eta[i];
            let wfd = w(z);
            let w1fd = d1direct(z);
            let w2fd = d2direct(z);
            let w3fd = d3direct(z);
            let w4fd = d4direct(z);

            assert!((op.fisher.weight[0][i] - wfd).abs() < 1e-12);
            assert_eq!(op.fisher.weight[1][i].signum(), w1fd.signum());
            assert_eq!(op.fisher.weight[2][i].signum(), w2fd.signum());
            assert_eq!(op.w3[i].signum(), w3fd.signum());
            assert_eq!(op.w4[i].signum(), w4fd.signum());
            assert!((op.fisher.weight[1][i] - w1fd).abs() < 1e-5);
            assert!((op.fisher.weight[2][i] - w2fd).abs() < 1e-4);
            assert!((op.w3[i] - w3fd).abs() < 1e-4);
            assert!((op.w4[i] - w4fd).abs() < 1e-3);
        }
    }

    #[test]
    pub(crate) fn weighted_firth_jeffreys_gradient_matches_finite_difference() {
        let x = array![
            [1.0, -0.7, 0.3],
            [1.0, -0.2, -0.4],
            [1.0, 0.5, 0.1],
            [1.0, 1.1, -0.6],
            [1.0, 1.6, 0.8],
        ];
        let beta = array![0.2, -0.45, 0.25];
        let observation_weights = array![1.0, 0.5, 2.0, 1.5, 0.75];
        let eta = x.dot(&beta);
        let op = build_weighted_logit_firth_dense_operator(&x, &eta, observation_weights.view())
            .expect("weighted firth operator");
        let grad = op.jeffreys_beta_gradient();
        let h = 1e-6;

        for j in 0..beta.len() {
            let mut beta_plus = beta.clone();
            beta_plus[j] += h;
            let mut beta_minus = beta.clone();
            beta_minus[j] -= h;
            let fd = (weighted_firthphivalue(&x, &beta_plus, &observation_weights)
                - weighted_firthphivalue(&x, &beta_minus, &observation_weights))
                / (2.0 * h);
            assert!(
                (grad[j] - fd).abs() < 1e-5,
                "weighted Firth gradient mismatch at {}: analytic={}, fd={}",
                j,
                grad[j],
                fd
            );
        }
    }

    pub(crate) fn build_link_firth_op(
        link: StandardLink,
        x: &Array2<f64>,
        beta: &Array1<f64>,
    ) -> FirthDenseOperator {
        let eta = x.dot(beta);
        FirthDenseOperator::build_for_link(&InverseLink::Standard(link), x, &eta)
        .expect("link-general firth operator")
    }

    pub(crate) fn link_firth_phi(link: StandardLink, x: &Array2<f64>, beta: &Array1<f64>) -> f64 {
        build_link_firth_op(link, x, beta).jeffreys_logdet()
    }

    pub(crate) fn link_firth_grad(
        link: StandardLink,
        x: &Array2<f64>,
        beta: &Array1<f64>,
    ) -> Array1<f64> {
        build_link_firth_op(link, x, beta).jeffreys_beta_gradient()
    }

    /// Central-difference Jacobian of the *analytic* Firth gradient, i.e. a
    /// numerical realization of the β-Hessian H_φ = ∂g/∂β. The Newton/REML
    /// path consumes H_φ (and its directional derivative) so this is the
    /// matrix the analytic curvature must reproduce.
    pub(crate) fn numeric_firth_hessian(
        link: StandardLink,
        x: &Array2<f64>,
        beta: &Array1<f64>,
        h: f64,
    ) -> Array2<f64> {
        let p = beta.len();
        let mut hess = Array2::<f64>::zeros((p, p));
        for j in 0..p {
            let mut bp = beta.clone();
            bp[j] += h;
            let mut bm = beta.clone();
            bm[j] -= h;
            let gp = link_firth_grad(link, x, &bp);
            let gm = link_firth_grad(link, x, &bm);
            let col = (&gp - &gm) / (2.0 * h);
            hess.column_mut(j).assign(&col);
        }
        hess
    }

    /// `hphi_at_mode` is `∇²_β Φ`: it matches central differences of the
    /// analytic Jeffreys gradient for a canonical and a non-canonical link.
    #[test]
    fn hphi_at_mode_matches_finite_difference_jeffreys_hessian() {
        let x = fixed_design_5x3();
        let beta = array![0.25, -0.40, 0.30];
        for link in [StandardLink::Logit, StandardLink::Probit] {
            let op = build_link_firth_op(link, &x, &beta);
            let analytic = op.hphi_at_mode().expect("finite H_phi");
            let fd = numeric_firth_hessian(link, &x, &beta, 1e-5);
            let scale = analytic
                .iter()
                .chain(fd.iter())
                .fold(1e-8_f64, |acc, v| acc.max(v.abs()));
            for r in 0..beta.len() {
                for c in 0..beta.len() {
                    let rel = (analytic[[r, c]] - fd[[r, c]]).abs() / scale;
                    assert!(
                        rel < 1e-5,
                        "H_phi[{r},{c}] analytic={} fd={} rel={rel:e}",
                        analytic[[r, c]],
                        fd[[r, c]]
                    );
                }
            }
        }
    }

    fn fixed_design_5x3() -> Array2<f64> {
        array![
            [1.0, -1.10, 0.35],
            [1.0, -0.40, -0.65],
            [1.0, 0.15, 0.20],
            [1.0, 0.80, -0.45],
            [1.0, 1.25, 0.70],
        ]
    }

    #[test]
    pub(crate) fn link_general_probit_jeffreys_gradient_matches_finite_difference() {
        // PROBIT correctness: ∂Φ/∂β from `jeffreys_beta_gradient` must match a
        // central finite difference of Φ(β) on a well-conditioned design.
        let x = fixed_design_5x3();
        let beta = array![0.10, -0.40, 0.25];
        let grad = link_firth_grad(StandardLink::Probit, &x, &beta);
        let h = 1e-6_f64;
        let mut max_rel = 0.0_f64;
        for j in 0..beta.len() {
            let mut bp = beta.clone();
            bp[j] += h;
            let mut bm = beta.clone();
            bm[j] -= h;
            let fd = (link_firth_phi(StandardLink::Probit, &x, &bp)
                - link_firth_phi(StandardLink::Probit, &x, &bm))
                / (2.0 * h);
            let denom = grad[j].abs().max(fd.abs()).max(1e-8);
            let rel = (grad[j] - fd).abs() / denom;
            max_rel = max_rel.max(rel);
            assert!(
                rel < 1e-6,
                "probit Firth gradient mismatch at {j}: analytic={}, fd={}, rel={:e}",
                grad[j],
                fd,
                rel
            );
        }
        assert!(
            max_rel < 1e-6,
            "probit gradient worst relative error {max_rel:e} exceeds 1e-6"
        );
    }

    #[test]
    pub(crate) fn link_general_probit_jeffreys_finite_on_rank_deficient_design() {
        // Identifiable-subspace behavior: a rank-deficient design (column 3 =
        // column 1 + column 2) must yield a finite Φ = ½ log|Uᵀ W U|, a finite
        // gradient, and agree with the explicit reduced two-column design.
        let x_full = array![
            [1.0, -1.20, -0.20],
            [1.0, -0.40, 0.60],
            [1.0, 0.10, 1.10],
            [1.0, 0.70, 1.70],
            [1.0, 1.30, 2.30],
        ];
        let x_reduced = array![
            [1.0, -1.20],
            [1.0, -0.40],
            [1.0, 0.10],
            [1.0, 0.70],
            [1.0, 1.30],
        ];
        let beta_full = array![0.25, -0.50, 0.15];
        let beta_reduced = array![beta_full[0] + beta_full[2], beta_full[1] + beta_full[2]];

        let phi_full = link_firth_phi(StandardLink::Probit, &x_full, &beta_full);
        let phi_reduced = link_firth_phi(StandardLink::Probit, &x_reduced, &beta_reduced);
        assert!(
            phi_full.is_finite(),
            "probit Φ on rank-deficient design must be finite, got {phi_full}"
        );
        assert!(
            (phi_full - phi_reduced).abs() < 1e-12,
            "probit reduced |Uᵀ W U| form mismatch: full={phi_full}, reduced={phi_reduced}"
        );

        let op_full = build_link_firth_op(StandardLink::Probit, &x_full, &beta_full);
        let grad_full = op_full.jeffreys_beta_gradient();
        assert!(
            grad_full.iter().all(|v| v.is_finite()),
            "probit gradient on rank-deficient design must be finite: {grad_full:?}"
        );
        let hat_full = op_full.pirls_hat_diag();
        let hat_reduced =
            build_link_firth_op(StandardLink::Probit, &x_reduced, &beta_reduced).pirls_hat_diag();
        for i in 0..hat_full.len() {
            assert!(
                (hat_full[i] - hat_reduced[i]).abs() < 1e-12,
                "probit hat diagonal {i} mismatch on rank-deficient design: full={}, reduced={}",
                hat_full[i],
                hat_reduced[i]
            );
        }
    }

    #[test]
    fn value_only_jeffreys_log_density_matches_the_operator() {
        // Full rank, and rank deficient (column 3 = column 1 + column 2), where
        // the identifiable-subspace reduction decides the value.
        let designs = [
            array![
                [1.0, -1.20, 0.30],
                [1.0, -0.40, -0.80],
                [1.0, 0.10, 0.45],
                [1.0, 0.70, 1.10],
                [1.0, 1.30, -0.25],
            ],
            array![
                [1.0, -1.20, -0.20],
                [1.0, -0.40, 0.60],
                [1.0, 0.10, 1.10],
                [1.0, 0.70, 1.70],
                [1.0, 1.30, 2.30],
            ],
        ];
        for x in &designs {
            for link in [StandardLink::Logit, StandardLink::Probit] {
                let link = InverseLink::Standard(link);
                let density = JeffreysHalfLogDet::new(&link, x).expect("design factor");
                for beta in [array![0.25, -0.50, 0.15], array![-2.0, 3.5, -1.25]] {
                    let eta = x.dot(&beta);
                    let expected = FirthDenseOperator::build_for_link(&link, x, &eta)
                        .expect("operator")
                        .jeffreys_logdet();
                    let value = density.at(&eta).expect("value");
                    assert_eq!(value.to_bits(), expected.to_bits(), "{link:?} β={beta}");
                }
            }
        }
    }

    #[test]
    pub(crate) fn rank_deficient_and_explicit_reduced_designs_share_same_jeffreys_objective() {
        // Column 3 is exactly column 1 + column 2, so the original design is
        // rank-deficient but its identifiable subspace is represented exactly by
        // the explicit two-column reduced design below.
        let x_full = array![
            [1.0, -1.2, -0.2],
            [1.0, -0.4, 0.6],
            [1.0, 0.1, 1.1],
            [1.0, 0.7, 1.7],
            [1.0, 1.3, 2.3],
        ];
        let x_reduced = array![[1.0, -1.2], [1.0, -0.4], [1.0, 0.1], [1.0, 0.7], [1.0, 1.3],];
        let beta_full: ndarray::Array1<f64> = array![0.25, -0.5, 0.15];
        let beta_reduced = array![beta_full[0] + beta_full[2], beta_full[1] + beta_full[2]];
        let eta_full = x_full.dot(&beta_full);
        let eta_reduced = x_reduced.dot(&beta_reduced);
        let observation_weights = array![1.0, 0.5, 1.75, 0.9, 1.2];

        for i in 0..eta_full.len() {
            assert!(
                (eta_full[i] - eta_reduced[i]).abs() < 1e-12,
                "eta mismatch at row {i}: full={} reduced={}",
                eta_full[i],
                eta_reduced[i]
            );
        }

        let op_full = build_weighted_logit_firth_dense_operator(
            &x_full,
            &eta_full,
            observation_weights.view(),
        )
        .expect("full firth operator");
        let op_reduced = build_weighted_logit_firth_dense_operator(
            &x_reduced,
            &eta_reduced,
            observation_weights.view(),
        )
        .expect("reduced firth operator");

        assert!(
            (op_full.jeffreys_logdet() - op_reduced.jeffreys_logdet()).abs() < 1e-12,
            "Jeffreys logdet mismatch between rank-deficient full design and its explicit reduced identifiable basis: full={} reduced={}",
            op_full.jeffreys_logdet(),
            op_reduced.jeffreys_logdet()
        );

        let hat_full = op_full.pirls_hat_diag();
        let hat_reduced = op_reduced.pirls_hat_diag();
        for i in 0..hat_full.len() {
            assert!(
                (hat_full[i] - hat_reduced[i]).abs() < 1e-12,
                "PIRLS hat-diagonal mismatch at row {i}: full={} reduced={}",
                hat_full[i],
                hat_reduced[i]
            );
        }
    }

    #[test]
    pub(crate) fn full_rank_reparameterizations_share_same_jeffreys_objective() {
        let x = array![[1.0, -1.2], [1.0, -0.4], [1.0, 0.1], [1.0, 0.7], [1.0, 1.3],];
        let basis = array![[1.4, -0.3], [0.6, 1.1]];
        let x_reparameterized = x.dot(&basis);
        let beta = array![0.25, -0.5];
        let basis_det: f64 = basis[[0, 0]] * basis[[1, 1]] - basis[[0, 1]] * basis[[1, 0]];
        assert!(
            basis_det.abs() > 1e-12,
            "basis transform must be invertible"
        );
        let basis_inv = array![
            [basis[[1, 1]] / basis_det, -basis[[0, 1]] / basis_det],
            [-basis[[1, 0]] / basis_det, basis[[0, 0]] / basis_det],
        ];
        let beta_reparameterized = basis_inv.dot(&beta);
        let eta = x.dot(&beta);
        let eta_reparameterized = x_reparameterized.dot(&beta_reparameterized);
        let observation_weights = array![1.0, 0.5, 1.75, 0.9, 1.2];

        for i in 0..eta.len() {
            assert!(
                (eta[i] - eta_reparameterized[i]).abs() < 1e-12,
                "eta mismatch at row {i}: original={} reparameterized={}",
                eta[i],
                eta_reparameterized[i]
            );
        }

        let op = build_weighted_logit_firth_dense_operator(&x, &eta, observation_weights.view())
            .expect("original firth operator");
        let op_reparameterized = build_weighted_logit_firth_dense_operator(
            &x_reparameterized,
            &eta_reparameterized,
            observation_weights.view(),
        )
        .expect("reparameterized firth operator");

        assert!(
            (op.jeffreys_logdet() - op_reparameterized.jeffreys_logdet()).abs() < 1e-12,
            "Jeffreys logdet mismatch under invertible reparameterization: original={} reparameterized={}",
            op.jeffreys_logdet(),
            op_reparameterized.jeffreys_logdet()
        );

        let hat = op.pirls_hat_diag();
        let hat_reparameterized = op_reparameterized.pirls_hat_diag();
        for i in 0..hat.len() {
            assert!(
                (hat[i] - hat_reparameterized[i]).abs() < 1e-12,
                "PIRLS hat-diagonal mismatch at row {i}: original={} reparameterized={}",
                hat[i],
                hat_reparameterized[i]
            );
        }
    }

    #[test]
    pub(crate) fn the_reduced_design_is_orthonormal() {
        let x = array![[1.0, -1.2], [1.0, -0.4], [1.0, 0.1], [1.0, 0.7], [1.0, 1.3],];
        let beta = array![0.25, -0.5];
        let eta = x.dot(&beta);
        let observation_weights = array![1.0, 0.5, 1.75, 0.9, 1.2];
        let op = build_weighted_logit_firth_dense_operator(&x, &eta, observation_weights.view())
            .expect("firth operator");

        let gram = fast_atb(&op.design.orthonormal, &op.design.orthonormal);
        let worst = (&gram - &Array2::<f64>::eye(gram.nrows()))
            .iter()
            .fold(0.0_f64, |worst, gap| worst.max(gap.abs()));
        assert!(worst < 1e-12, "the reduced design is orthonormal to {worst:e}");
    }

    #[test]
    fn hadamard_gram_routes_match_the_dense_product_and_its_derivative() {
        // n spans two leaves of the row-block fold.
        let n = 150;
        let wave = |columns: usize, a: f64, b: f64| {
            Array2::from_shape_fn((n, columns), |(i, j)| {
                (i as f64 * a + j as f64 * b).sin() + 0.1 * (j as f64 + 1.0).ln()
            })
        };
        let (a, a_dot) = (wave(12, 1.43, 0.77), wave(12, 0.31, 1.9));
        let (b, b_dot) = (wave(20, 0.35, 1.21), wave(20, 2.3, 0.4));
        for (columns, by_rows) in [(1, false), (40, true)] {
            let (m, m_dot) = (wave(columns, 0.05, 0.1), wave(columns, 0.9, 0.2));
            assert_eq!(n * (12 + 20 + columns) < 2 * columns * 12 * 20, by_rows);
            let (gram_a, gram_b) = (a.dot(&a.t()), b.dot(&b.t()));
            let (gram_a_dot, gram_b_dot) = (
                a_dot.dot(&a.t()) + a.dot(&a_dot.t()),
                b_dot.dot(&b.t()) + b.dot(&b_dot.t()),
            );
            let product = &gram_a * &gram_b;
            let product_dot = &gram_a_dot * &gram_b + &gram_a * &gram_b_dot;
            let motion = [&a_dot, &b_dot, &m_dot];
            for (motion, dense) in [
                (None, product.dot(&m)),
                (Some(motion), product_dot.dot(&m) + product.dot(&m_dot)),
            ] {
                let scale = dense.iter().fold(0.0_f64, |scale, value| scale.max(value.abs()));
                for got in [
                    hadamard_gram_by_rows_or_columns(&a, &b, &m, motion, true),
                    hadamard_gram_by_rows_or_columns(&a, &b, &m, motion, false),
                    hadamard_gram_apply(&a, &b, &m, motion),
                ] {
                    for (got, dense) in got.iter().zip(&dense) {
                        assert!((got - dense).abs() <= 1e-11 * scale, "{got} against {dense}");
                    }
                }
            }
        }
    }

    fn hadamard_gram_by_rows_or_columns(
        a: &Array2<f64>,
        b: &Array2<f64>,
        m: &Array2<f64>,
        motion: Option<[&Array2<f64>; 3]>,
        rows: bool,
    ) -> Array2<f64> {
        if rows {
            hadamard_gram_by_row_blocks(a, b, m, motion)
        } else {
            hadamard_gram_by_columns(a, b, m, motion)
        }
    }

    /// `Φ` and `g_φ` along a design, a coefficient vector and their joint motion, against central
    /// differences of operators rebuilt at each displaced design.
    #[test]
    fn jeffreys_derivatives_along_a_moving_design_match_central_differences() {
        let x = array![
            [1.0, -1.0, 0.2],
            [1.0, -0.6, -0.3],
            [1.0, -0.1, 0.5],
            [1.0, 0.3, -0.7],
            [1.0, 0.8, 0.1],
            [1.0, 1.2, -0.4],
        ];
        let still = Array2::<f64>::zeros(x.raw_dim());
        let x_s = array![
            [0.0, 0.15, -0.05],
            [0.0, -0.10, 0.02],
            [0.0, 0.08, 0.04],
            [0.0, -0.06, -0.03],
            [0.0, 0.05, 0.01],
            [0.0, -0.12, 0.06],
        ];
        let x_t = array![
            [0.0, -0.04, 0.11],
            [0.0, 0.09, -0.02],
            [0.0, -0.06, 0.07],
            [0.0, 0.10, -0.05],
            [0.0, -0.03, 0.08],
            [0.0, 0.07, -0.09],
        ];
        let x_st = &x_s * &x_t * 3.0;
        let beta = array![0.1, -0.25, 0.2];
        let beta_t = array![0.3, 0.2, -0.4];
        let weights = array![1.0, 0.5, 1.75, 0.9, 1.2, 0.7];
        for link in [StandardLink::Logit, StandardLink::Probit, StandardLink::CLogLog] {
            for (x_s, x_t, x_st) in [(&x_s, &x_t, &x_st), (&x_s, &still, &still)] {
                let at = |s: f64, t: f64| {
                    let design = &x + &(x_s * s) + &(x_t * t) + &(x_st * (s * t));
                    let eta = design.dot(&(&beta + &(&beta_t * t)));
                    let op = FirthDenseOperator::build_with_observation_weights_for_link(
                        &InverseLink::Standard(link),
                        &design,
                        &eta,
                        weights.view(),
                    )
                    .expect("operator");
                    (op.jeffreys_logdet(), op.jeffreys_beta_gradient())
                };
                let op = FirthDenseOperator::build_with_observation_weights_for_link(
                    &InverseLink::Standard(link),
                    &x,
                    &x.dot(&beta),
                    weights.view(),
                )
                .expect("operator");
                let along_s = op.motion(Some(&Arc::new(x_s.clone())), x_s.dot(&beta));
                let moves = x_t.iter().any(|value| *value != 0.0);
                let along_t = op.motion(
                    moves.then(|| Arc::new(x_t.clone())).as_ref(),
                    x_t.dot(&beta) + x.dot(&beta_t),
                );
                let eta_st = x_st.dot(&beta) + x_s.dot(&beta_t);
                let (value_st, score_st) =
                    op.curvature(&along_s, &along_t, moves.then_some(x_st), Some(&eta_st));

                let h = 2e-3;
                let first = |plus: (f64, Array1<f64>), minus: (f64, Array1<f64>)| {
                    ((plus.0 - minus.0) / (2.0 * h), (plus.1 - minus.1) / (2.0 * h))
                };
                let differences = [
                    first(at(h, 0.0), at(-h, 0.0)),
                    first(at(0.0, h), at(0.0, -h)),
                    first(first(at(h, h), at(h, -h)), first(at(-h, h), at(-h, -h))),
                ];
                let analytic = [
                    (op.value_slope(&along_s), op.score_slope(&along_s)),
                    (op.value_slope(&along_t), op.score_slope(&along_t)),
                    (value_st, score_st),
                ];
                for (order, (analytic, difference)) in analytic.iter().zip(&differences).enumerate()
                {
                    let gap = (&analytic.1 - &difference.1)
                        .iter()
                        .fold((analytic.0 - difference.0).abs(), |gap, value| gap.max(value.abs()));
                    assert!(
                        gap < 1e-6,
                        "{link:?}, derivative {order}: {analytic:?} against {difference:?}"
                    );
                }
            }
        }
    }

    #[test]
    pub(crate) fn logisticweight_loses_positive_tail_mass() {
        let eta = 50.0_f64;
        let z = (-eta).exp();
        let stable = z / (1.0_f64 + z).powi(2);
        assert!(stable > 0.0);
        let got = logisticweight(eta);
        assert!(
            (got - stable).abs() < 1e-30,
            "Firth logisticweight should equal the stable tail formula z/(1+z)^2 at eta={eta}; got {} vs {}",
            got,
            stable
        );
    }

    #[test]
    pub(crate) fn fisher_weight_jet5_logit_is_byte_identical_to_inverse_link_jet() {
        // The generalized Firth weight jet for the canonical logit link must
        // reproduce the historical `logit_inverse_link_jet5().d1..d5` path
        // exactly so the released logit Firth fits stay numerically unchanged.
        for &eta in &[
            -40.0, -8.0, -3.0, -1.0, -0.25, 0.0, 0.25, 1.0, 3.0, 8.0, 40.0,
        ] {
            let jet = logit_inverse_link_jet5(eta);
            let (w, w1, w2, w3, w4) =
                crate::mixture_link::fisher_weight_jet5(StandardLink::Logit, eta);
            assert!(
                w == jet.d1 && w1 == jet.d2 && w2 == jet.d3 && w3 == jet.d4 && w4 == jet.d5,
                "logit Fisher-weight jet must equal inverse-link jet derivatives at eta={eta}: \
                 got ({w}, {w1}, {w2}, {w3}, {w4}) vs ({}, {}, {}, {}, {})",
                jet.d1,
                jet.d2,
                jet.d3,
                jet.d4,
                jet.d5
            );
        }
    }

    #[test]
    pub(crate) fn fisher_weight_jet5_probit_matches_finite_difference() {
        // Probit Bernoulli Fisher weight W(eta) = phi^2 / (Phi (1 - Phi)).
        // Validate the closed-form jet against central finite differences of
        // the reference scalar weight.
        fn reference_probit_weight(eta: f64) -> f64 {
            let p = gam_math::probability::normal_cdf(eta);
            let q = 1.0 - p;
            let phi = gam_math::probability::normal_pdf(eta);
            if p <= 0.0 || q <= 0.0 {
                return 0.0;
            }
            phi * phi / (p * q)
        }
        let h = 1e-4_f64;
        for &eta in &[-3.0, -1.5, -0.5, 0.0, 0.3, 1.5, 3.0] {
            let (w, w1, w2, _w3, _w4) =
                crate::mixture_link::fisher_weight_jet5(StandardLink::Probit, eta);
            let ref_w = reference_probit_weight(eta);
            let fd1 =
                (reference_probit_weight(eta + h) - reference_probit_weight(eta - h)) / (2.0 * h);
            let fd2 = (reference_probit_weight(eta + h) - 2.0 * reference_probit_weight(eta)
                + reference_probit_weight(eta - h))
                / (h * h);
            assert!(
                (w - ref_w).abs() < 1e-10,
                "probit W mismatch at eta={eta}: jet {w} vs ref {ref_w}"
            );
            assert!(
                (w1 - fd1).abs() < 1e-5,
                "probit W' mismatch at eta={eta}: jet {w1} vs fd {fd1}"
            );
            assert!(
                (w2 - fd2).abs() < 1e-3,
                "probit W'' mismatch at eta={eta}: jet {w2} vs fd {fd2}"
            );
        }
    }

    #[test]
    pub(crate) fn fisher_weight_jet5_probit_saturates_to_zero_in_tails() {
        // Past the point where the denominator Phi(1-Phi) underflows to zero,
        // the weight and all derivatives are exactly zero (the saturated-tail
        // convention shared with the inverse-link jet).
        for &eta in &[40.0_f64, -40.0, 80.0, -80.0] {
            let (w, w1, w2, w3, w4) =
                crate::mixture_link::fisher_weight_jet5(StandardLink::Probit, eta);
            assert!(
                w == 0.0 && w1 == 0.0 && w2 == 0.0 && w3 == 0.0 && w4 == 0.0,
                "probit Fisher weight jet must saturate to zero at eta={eta}; got \
                 ({w}, {w1}, {w2}, {w3}, {w4})"
            );
        }
        // In the moderate tail the denominator is still representable (the
        // complement is taken as Phi(-eta), not the cancellation-prone
        // `1 - Phi(eta)`), so the weight is a tiny strictly-positive finite
        // number with finite derivatives. It must NOT prematurely round to zero.
        for &eta in &[12.0_f64, -12.0] {
            let (w, w1, w2, w3, w4) =
                crate::mixture_link::fisher_weight_jet5(StandardLink::Probit, eta);
            assert!(
                w > 0.0
                    && w.is_finite()
                    && w1.is_finite()
                    && w2.is_finite()
                    && w3.is_finite()
                    && w4.is_finite(),
                "probit Fisher weight jet must be tiny-positive and finite at eta={eta}; got \
                 ({w}, {w1}, {w2}, {w3}, {w4})"
            );
        }
    }
}
