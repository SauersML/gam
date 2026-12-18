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

/// The Jeffreys log-density `½log|I(η)|` of one design under one inverse link, at any linear
/// predictor.
pub struct JeffreysHalfLogDet {
    design: Arc<FirthDesignFactor>,
    link: InverseLink,
}

impl JeffreysHalfLogDet {
    pub fn new(
        link: &InverseLink,
        x_dense: &Array2<f64>,
        observation_weights: Option<ndarray::ArrayView1<'_, f64>>,
    ) -> Result<Self, EstimationError> {
        let design = FirthDenseOperator::build_design_factor_with_observation_weights(
            x_dense,
            observation_weights,
        )?;
        Ok(Self { design, link: link.clone() })
    }

    /// The value and its slopes in the coefficients, for a density of them. `None` where the
    /// weights leave a direction of the design without information. The term of a fit leaves such a
    /// direction out, but Jeffreys' density goes to zero with its information. Without that, the
    /// posterior of separated data would be level out there and have no finite mass.
    pub fn with_slopes(
        &self,
        eta: &Array1<f64>,
    ) -> Result<Option<(f64, Array1<f64>)>, EstimationError> {
        let term = match FirthDenseOperator::build_from_design_factor(&self.design, &self.link, eta)
        {
            Err(EstimationError::InnerSolveUnresolvedAtRho { .. }) => return Ok(None),
            term => term?,
        };
        let informed = term.fisher.rows.ncols() == self.design.basis.ncols();
        Ok(informed.then(|| term.jeffreys_logdet_and_beta_gradient()))
    }

    /// The value without what only the slopes need.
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
pub(crate) struct FirthDenseOperator {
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
    pub(crate) fn build_with_observation_weights_for_link(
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

    pub(crate) fn jeffreys_logdet_and_beta_gradient(&self) -> (f64, Array1<f64>) {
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
    use gam_problem::StandardLink;
    use ndarray::array;

    fn operator(
        link: StandardLink,
        x: &Array2<f64>,
        eta: &Array1<f64>,
        weights: &Array1<f64>,
    ) -> FirthDenseOperator {
        let link = InverseLink::Standard(link);
        FirthDenseOperator::build_with_observation_weights_for_link(&link, x, eta, weights.view())
            .expect("a Jeffreys term")
    }

    /// A direction whose information is within the rounding of the others is not priced.
    #[test]
    fn a_direction_without_information_is_left_out() {
        let (root, half_log_det) =
            fisher_inverse_root(&array![[16.0, 0.0], [0.0, 1e-15]]).expect("one direction");
        assert!((half_log_det - 4.0_f64.ln()).abs() < 1e-12, "{half_log_det}");
        let inverse = root.dot(&root.t());
        assert!((inverse[[0, 0]] - 1.0 / 16.0).abs() < 1e-12, "{inverse}");
        assert!(inverse[[1, 1]].abs() < f64::EPSILON, "{inverse}");
    }

    #[test]
    fn the_score_and_the_curvature_are_derivatives_of_the_jeffreys_term() {
        let x = array![
            [1.0, -1.10, 0.35],
            [1.0, -0.40, -0.65],
            [1.0, 0.15, 0.20],
            [1.0, 0.80, -0.45],
            [1.0, 1.25, 0.70],
        ];
        let beta = array![0.25, -0.40, 0.30];
        let weights = array![1.0, 0.5, 2.0, 1.5, 0.75];
        let h = 1e-5;
        for link in [StandardLink::Logit, StandardLink::Probit, StandardLink::CLogLog] {
            let here = operator(link, &x, &x.dot(&beta), &weights);
            let score = here.jeffreys_beta_gradient();
            let curvature = here.hphi_at_mode().expect("a finite curvature");
            for j in 0..3 {
                let [below, above] = [-h, h].map(|by| {
                    let mut moved = beta.clone();
                    moved[j] += by;
                    operator(link, &x, &x.dot(&moved), &weights).jeffreys_logdet_and_beta_gradient()
                });
                let slope = (above.0 - below.0) / (2.0 * h);
                assert!((score[j] - slope).abs() < 1e-8, "{link:?} {j}: {} and {slope}", score[j]);
                let bend = (above.1 - below.1) / (2.0 * h);
                for (exact, bend) in curvature.column(j).iter().zip(&bend) {
                    assert!((exact - bend).abs() < 1e-8, "{link:?} {j}: {exact} and {bend}");
                }
            }
        }
    }

    /// The term belongs to the column space: neither another basis nor a column that adds up two
    /// others changes its value or the leverages. The value alone is the operator's to the bit.
    #[test]
    fn designs_of_one_column_space_share_the_jeffreys_term() {
        let x = array![[1.0, -1.2], [1.0, -0.4], [1.0, 0.1], [1.0, 0.7], [1.0, 1.3]];
        let eta = x.dot(&array![0.25, -0.5]);
        let designs = [
            x.dot(&array![[1.4, -0.3], [0.6, 1.1]]),
            x.dot(&array![[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]]),
            x,
        ];
        for link in [StandardLink::Logit, StandardLink::Probit] {
            for weights in [Array1::ones(5), array![1.0, 0.5, 1.75, 0.9, 1.2]] {
                let terms = designs.each_ref().map(|x| operator(link, x, &eta, &weights));
                for term in &terms {
                    let apart = term.jeffreys_logdet() - terms[2].jeffreys_logdet();
                    assert!(apart.abs() < 1e-12, "{link:?}: {apart:e}");
                    let apart = &term.leverage - &terms[2].leverage;
                    assert!(apart.iter().all(|gap| gap.abs() < 1e-12), "{link:?}: {apart}");
                    assert!(term.jeffreys_beta_gradient().iter().all(|slope| slope.is_finite()));
                }
            }
            let link = InverseLink::Standard(link);
            for x in &designs {
                let prior = JeffreysHalfLogDet::new(&link, x, None).expect("a design");
                let (value, _) = prior.with_slopes(&eta).expect("a term").expect("a density");
                assert_eq!(prior.at(&eta).expect("its value"), value);
            }
        }
    }

    /// Along a slope that separates the rows, the weights fall like `e^{−|η|}` at different rates.
    #[test]
    fn the_density_falls_until_a_direction_has_no_information() {
        let x = array![[1.0, -1.0], [1.0, -0.4], [1.0, 0.5], [1.0, 1.1]];
        let prior = JeffreysHalfLogDet::new(&InverseLink::Standard(StandardLink::Logit), &x, None)
            .expect("a design");
        let at = |slope: f64| prior.with_slopes(&(slope * &x.column(1))).expect("a term");
        let values: Vec<f64> = [5.0, 10.0, 20.0, 40.0]
            .map(|slope| at(slope).expect("a density").0)
            .to_vec();
        assert!(values.windows(2).all(|pair| pair[1] < pair[0] - 1.0), "{values:?}");
        assert!(at(400.0).is_none());
        assert!(at(4000.0).is_none());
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
                    let op = operator(link, &design, &eta, &weights);
                    (op.jeffreys_logdet(), op.jeffreys_beta_gradient())
                };
                let op = operator(link, &x, &x.dot(&beta), &weights);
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
}
