//! Post-fit inference on the penalized Hessian's identified subspace (#2901 V22).
//!
//! `H = XᵀWX + S_λ` with both terms PSD is singular exactly on
//! `null(X) ∩ null(S_λ)`: coefficient directions no observation and no penalty
//! pins down, such as an intercept column that every partition-of-unity spline
//! block reproduces. PIRLS solves such an `H` min-norm, and the criterion scores
//! `½log|H|₊` over the eigenvectors that
//! `RemlState::intrinsic_hessian_pseudo_logdet_parts_from_eigensystem` keeps.
//! When the strict Cholesky of `H` refuses, post-fit inference takes its traces,
//! covariances, influence and IFT solves against `H⁺ = U·M⁻¹·Uᵀ` over that same
//! kept set, so a fit is summarized on the subspace it was scored on.
//!
//! That kept set is a step function of ρ: `½log|H|₊` jumps by `½ln σ` where a
//! direction crosses the rounding band. [`certify_fitted_identified_rank`]
//! certifies at finalization that the rank is the same over the outer
//! certificate's own Newton step, so the derivative certificate at ρ̂ describes
//! a criterion that is smooth where the certificate applies.

use gam_linalg::utils::frobenius_norm;
use super::EstimationError;
use super::reml::RemlState;
use super::reml::reml_outer_engine::DenseSpectralOperator;
use faer::Side;
use gam_linalg::faer_ndarray::FaerEigh;
use gam_linalg::utils::{CertifiedSymmetricSolveError, certify_linear_system_residual};
use ndarray::{Array1, Array2, ArrayView1, s};

/// `H⁺` in spectral form over the identified subspace of a dense penalized Hessian.
pub(crate) struct IdentifiedHessianInverse {
    /// The kept eigenvectors `U`, one column per identified direction.
    basis: Array2<f64>,
    /// `M⁻¹ = diag(1/σ_a)` over the kept eigenvalues `σ_a`.
    reduced_inverse: Array2<f64>,
}

impl IdentifiedHessianInverse {
    /// Decompose `hessian` and keep exactly the directions the criterion keeps
    /// for a penalty of rank `penalty_rank`. An eigenvalue below `−p·ε·‖H‖₂`,
    /// PIRLS's own rounding band, is material indefiniteness that `XᵀWX + S_λ`
    /// cannot have, so it is refused rather than dropped.
    pub(crate) fn from_dense(
        hessian: &Array2<f64>,
        penalty_rank: usize,
    ) -> Result<Self, EstimationError> {
        let mut symmetric = hessian.clone();
        gam_linalg::matrix::symmetrize_in_place(&mut symmetric);
        let (eigenvalues, eigenvectors) = symmetric
            .eigh(Side::Lower)
            .map_err(EstimationError::EigendecompositionFailed)?;
        let eigenvalues = eigenvalues.to_vec();
        let rounding_band = gam_linalg::roundoff::symmetric_spectrum_rounding_band(&eigenvalues);
        let min_eigenvalue = eigenvalues.iter().copied().fold(f64::INFINITY, f64::min);
        if !(min_eigenvalue >= -rounding_band) {
            return Err(EstimationError::HessianNotPositiveDefinite { min_eigenvalue });
        }
        let kept = RemlState::intrinsic_hessian_pseudo_logdet_parts_from_eigensystem(
            &eigenvalues,
            &eigenvectors,
            penalty_rank,
        )?
        .1
        .ok_or_else(|| {
            EstimationError::RemlOptimizationFailed(
                "the penalized Hessian has no positive curvature, so no coefficient direction \
                 is identified"
                    .to_string(),
            )
        })?;
        Ok(Self {
            basis: kept.u_s,
            reduced_inverse: kept.h_proj_inverse,
        })
    }

    /// The number of identified directions.
    pub(crate) fn rank(&self) -> usize {
        self.reduced_inverse.nrows()
    }

    /// The same inverse for `Qs·H·Qsᵀ` with orthogonal `Qs`: the eigenvalues are
    /// unchanged and every kept eigenvector maps through `Qs`.
    pub(crate) fn rotated(&self, qs: &Array2<f64>) -> Self {
        Self {
            basis: qs.dot(&self.basis),
            reduced_inverse: self.reduced_inverse.clone(),
        }
    }

    /// `Z`, one column a direction, with `Z·Zᵀ = H⁺`.
    pub(crate) fn root(&self) -> Array2<f64> {
        &self.basis * &self.reduced_inverse.diag().mapv(f64::sqrt)
    }

    /// The IFT sensitivity operator `U·M⁻¹·Uᵀ`.
    pub(crate) fn sensitivity(&self) -> crate::sensitivity::FitSensitivity<'_> {
        crate::sensitivity::FitSensitivity::from_projected(&self.basis, &self.reduced_inverse)
    }

    /// `H⁺·B`.
    pub(crate) fn apply(&self, rhs: &Array2<f64>) -> Array2<f64> {
        self.apply_and_project(rhs).0
    }

    /// `U·Uᵀ·B`, the part of `B` that lies in the identified subspace.
    pub(crate) fn project(&self, rhs: &Array2<f64>) -> Array2<f64> {
        self.basis.dot(&self.basis.t().dot(rhs))
    }

    /// `(H⁺·B, U·Uᵀ·B)` from one set of coordinates `C = Uᵀ·B`: the solve is
    /// `U·(S·C)` and the right-hand side it is certified against is `U·C`.
    fn apply_and_project(&self, rhs: &Array2<f64>) -> (Array2<f64>, Array2<f64>) {
        let coordinates = self.basis.t().dot(rhs);
        let projected = self.basis.dot(&coordinates);
        let mut scaled = coordinates;
        for (mut row, &inverse) in scaled
            .rows_mut()
            .into_iter()
            .zip(self.reduced_inverse.diag().iter())
        {
            row *= inverse;
        }
        (self.basis.dot(&scaled), projected)
    }

    /// The η band of [`Self::apply`] against `hessian` (#4038): the spectral
    /// solve band at this basis's own measured orthonormality defect
    /// `‖UᵀU − I‖₂` and eigen-residual `‖H·U − U·Σ̃‖₂`, `Σ̃ = diag(1/s_a)` for
    /// the stored reciprocals `s_a`. Both are measured against the `hessian`
    /// the residual is formed with, so a rotated basis and an asymmetric
    /// assembly are charged exactly what they cost.
    fn solve_band(&self, hessian: &Array2<f64>, matrix_max_abs: f64) -> f64 {
        let dimension = hessian.nrows();
        let rank = self.rank();
        let orthonormality_defect =
            gam_linalg::roundoff::basis_orthonormality_defect(self.basis.view());
        let mut eigen_residual = hessian.dot(&self.basis);
        let mut max_abs_eigenvalue = 0.0_f64;
        for (index, &reciprocal) in self.reduced_inverse.diag().iter().enumerate() {
            max_abs_eigenvalue = max_abs_eigenvalue.max((1.0 / reciprocal).abs());
            for row in 0..dimension {
                eigen_residual[[row, index]] -= self.basis[[row, index]] / reciprocal;
            }
        }
        let eigen_residual_two_norm = gam_linalg::roundoff::eigen_residual_two_norm_bound(
            frobenius_norm(&eigen_residual),
            dimension,
            rank,
            orthonormality_defect,
            matrix_max_abs,
            gam_math::roundoff::inflated(max_abs_eigenvalue, 1),
        );
        gam_linalg::roundoff::spectral_solve_backward_band(
            dimension,
            rank,
            matrix_max_abs,
            eigen_residual_two_norm,
            orthonormality_defect,
        )
    }

    /// Solve `H·X = U·Uᵀ·B` min-norm and certify the residual against `U·Uᵀ·B`,
    /// the right-hand side a solve on the identified subspace can represent.
    pub(crate) fn certified_solve(
        &self,
        hessian: &Array2<f64>,
        rhs: &Array2<f64>,
        label: &str,
    ) -> Result<Array2<f64>, CertifiedSymmetricSolveError> {
        let (solution, projected) = self.apply_and_project(rhs);
        let matrix_max_abs = max_abs_entry(hessian);
        let residual = hessian.dot(&solution) - &projected;
        certify_linear_system_residual(
            hessian.nrows(),
            matrix_max_abs,
            &projected,
            &solution,
            &residual,
            self.solve_band(hessian, matrix_max_abs),
            label,
        )?;
        Ok(solution)
    }

    /// `H⁺` itself, certified by `H·H⁺ = U·Uᵀ`.
    ///
    /// The certificate is taken on the solved identity columns, then they are
    /// projected onto the symmetric matrices. `H⁺` is symmetric, so the
    /// projected error `(E + Eᵀ)/2` is no larger than `E` in the max norm: the
    /// returned inverse is at least as accurate as the certified columns.
    pub(crate) fn certified_inverse(
        &self,
        hessian: &Array2<f64>,
        label: &str,
    ) -> Result<Array2<f64>, CertifiedSymmetricSolveError> {
        let identity = Array2::<f64>::eye(hessian.nrows());
        let (mut inverse, projector) = self.apply_and_project(&identity);
        let matrix_max_abs = max_abs_entry(hessian);
        let residual = hessian.dot(&inverse) - &projector;
        certify_linear_system_residual(
            hessian.nrows(),
            matrix_max_abs,
            &projector,
            &inverse,
            &residual,
            self.solve_band(hessian, matrix_max_abs),
            label,
        )?;
        gam_linalg::matrix::symmetrize_in_place(&mut inverse);
        Ok(inverse)
    }
}

fn max_abs_entry(matrix: &Array2<f64>) -> f64 {
    matrix
        .iter()
        .fold(0.0_f64, |acc, value| acc.max(value.abs()))
}

/// How far the curvature weights can move over a smoothing-parameter step
/// (#2901 V22).
///
/// The weights move through `β̂` by at most `ΔW_i` per row, so a row with
/// `W_i > 0` moves by at most `m·W_i`, `m = max_{W_i > 0} ΔW_i/W_i`. The rows
/// are split by sign. With `G = XᵀWX` and
/// `V = Σ_{W_i ≤ 0} (m·|W_i| + ΔW_i)·x_i x_iᵀ`, in Loewner order
///
/// ```text
///   (1 − m)·G − V ⪯ XᵀW'X ⪯ (1 + m)·G + V,
/// ```
///
/// row by row and exactly, whatever the weights' signs: a positive row is
/// scaled by `1 ∓ m`, and on a row whose weight is not positive, scaling `G` by
/// `1 ∓ m` moves `W_i` by `m·|W_i|` the wrong way and the row's own motion adds
/// `ΔW_i`, both of which `V` returns, so that row is bounded by `W_i ∓ ΔW_i`. A
/// non-canonical link or observed information can make `G` indefinite, and the
/// bound does not ask it to be semidefinite.
///
/// An expected-information weight is positive whatever `β` is, so it moves in its
/// logarithm: `ΔW_i/W_i` bounds the motion of `ln W_i` ([`row_weight_motion`]), and
/// the factors are `e^{∓m}` in place of `1 ∓ m`. The linear ones give a logit row a
/// negative weight as soon as `m > 1`, which no step can (#3113).
#[derive(Clone, Debug)]
pub(crate) struct HessianSpectrumMotion {
    /// The factors `1 ∓ m`, or `e^{∓m}`, that bound the positive rows' motion.
    weight_factors: (f64, f64),
    /// `V` in the Hessian's basis, when some row whose weight is not positive
    /// carries mass.
    nonpositive_rows: Option<Array2<f64>>,
    /// Whether every weight is positive or still at zero, and none can pass zero:
    /// then `XᵀW'X ⪰ 0` everywhere the step reaches, so `H' ⪰ S'_λ`.
    weights_stay_nonnegative: bool,
}

impl HessianSpectrumMotion {
    /// The motion of curvature `weights` that move over the step by at most
    /// `weight_motion` ([`row_weight_motion`]), row by row. `nonpositive_row_gram(v)` is
    /// `Xᵀdiag(v)X` in the Hessian's basis, for a nonnegative `v` that vanishes on
    /// every row with a positive weight; it is asked only when some other row
    /// carries mass. `expected_information` says that the weights' law is positive.
    pub(crate) fn over_weights(
        weights: ArrayView1<'_, f64>,
        weight_motion: ArrayView1<'_, f64>,
        expected_information: bool,
        nonpositive_row_gram: impl FnOnce(&Array1<f64>) -> Result<Array2<f64>, EstimationError>,
    ) -> Result<Self, EstimationError> {
        if weights.len() != weight_motion.len() {
            return Err(EstimationError::InvalidInput(format!(
                "Hessian spectrum motion needs one weight motion per row: {} weights, {} motions",
                weights.len(),
                weight_motion.len()
            )));
        }
        let mut relative_motion = 0.0_f64;
        let mut still_or_positive = true;
        for (&weight, &motion) in weights.iter().zip(weight_motion.iter()) {
            if !(weight.is_finite() && motion.is_finite() && motion >= 0.0) {
                return Err(EstimationError::InvalidInput(format!(
                    "Hessian spectrum motion needs finite weights and finite nonnegative weight \
                     motions: weight {weight:.4e}, motion {motion:.4e}"
                )));
            }
            if weight > 0.0 {
                relative_motion = relative_motion.max(motion / weight);
            } else {
                still_or_positive &= weight == 0.0 && motion == 0.0;
            }
        }
        let mass: Array1<f64> = weights
            .iter()
            .zip(weight_motion.iter())
            .map(|(&weight, &motion)| {
                if weight > 0.0 {
                    0.0
                } else {
                    relative_motion * weight.abs() + motion
                }
            })
            .collect();
        let nonpositive_rows = if mass.iter().any(|&value| value > 0.0) {
            let gram = nonpositive_row_gram(&mass)?;
            if !gram.iter().all(|value| value.is_finite()) {
                return Err(EstimationError::InvalidInput(
                    "Hessian spectrum motion: the nonpositive-weight rows' Gram is not finite"
                        .to_string(),
                ));
            }
            Some(gram)
        } else {
            None
        };
        let weight_factors = if expected_information && still_or_positive {
            ((-relative_motion).exp(), relative_motion.exp())
        } else {
            (1.0 - relative_motion, 1.0 + relative_motion)
        };
        Ok(Self {
            weight_factors,
            nonpositive_rows,
            weights_stay_nonnegative: still_or_positive && weight_factors.0 >= 0.0,
        })
    }
}

/// How far a row's curvature weight moves with a linear predictor that moves by at
/// most `eta_motion`, where `derivative` is `dW/dη`.
///
/// To first order that is `|dW/dη|·|Δη|`. The expected-information weights that depend
/// on `η` are the logit's and the Poisson log link's, and both have `|d ln W/dη| ≤ 1`.
/// So `W·|Δη|` bounds the motion of `W` in its logarithm for a step of any length. The
/// first-order amount does not: a logit weight at `μ = 1/2` has `dW/dη = 0` and still
/// falls to 0.42 of its value for `Δη = 2`.
fn row_weight_motion(weight: f64, derivative: f64, eta_motion: f64, expected_information: bool) -> f64 {
    let slope = derivative.abs();
    eta_motion * if expected_information { slope.max(weight) } else { slope }
}

/// Loewner bounds on the penalized Hessian's spectrum over a smoothing-parameter
/// step (#2901 V22).
///
/// Along `ρ ↦ ρ + δρ` with `|δρ_k| ≤ t_k` the criterion's Hessian is
/// `H' = XᵀW'X + Σ_k e^{δρ_k}·λ_k S̃_k`. Every `λ_k S̃_k ⪰ 0` is scaled by a factor
/// in `[e^{−t_k}, e^{t_k}]`, exactly, for any finite step, and the curvature
/// weights move as [`HessianSpectrumMotion`] bounds them. With `G = XᵀWX`,
///
/// ```text
///   H₋ ⪯ H' ⪯ H₊,
///   H₋ = (1 − m)·G − V + Σ_k e^{−t_k}·λ_k S̃_k,   H₊ = (1 + m)·G + V + Σ_k e^{t_k}·λ_k S̃_k,
/// ```
///
/// with `e^{∓m}` in place of `1 ∓ m`, here and below, for expected-information weights,
///
/// so by Weyl's monotonicity theorem `σ_i(H₋) ≤ σ_i(H') ≤ σ_i(H₊)` for every
/// `i`. Each coordinate's step is charged to its own penalty, and each row's
/// motion to its own row, so only to the directions they reach. The premise is
/// that every `λ_k S̃_k` is positive semidefinite and that the step moves only the
/// `λ_k`: every penalty registered here is a root product `λ_k·RᵀR`.
///
/// The penalty PIRLS put in `H` is the engine's `S̃ = EᵀE`, built on the
/// λ-invariant penalized block, so it is exactly zero on the structural null
/// space the engine declares. The blocks are the engine's own projections
/// `S̃_k = Π S_k Π` onto that block
/// ([`gam_terms::construction::ReparamResult::applied_penalties`]): then `Σ_k λ_k S̃_k = S̃` in
/// exact arithmetic, and `Π` does not move with ρ. A root rotated into the
/// transformed frame keeps a relative leakage onto the null coordinates, which
/// the raw `S_k` carry. On `y ~ s(x) + s(x, g, bs='fs')` (n=120, seed 0) that
/// leakage reached 8.9e4 at λ = 1.98e12, H's smallest eigenvalue was 0.996, and
/// the raw blocks let it "fall to −99".
///
/// `G` is taken as `Ĝ = H − B` with `B = Σ_k λ_k S̃_k`, and whatever the
/// arithmetic leaves of that identity is charged rather than assumed. With
/// `R = S̃ − B`, `Ĝ = G + R`, so `(1 − m)·G ⪰ (1 − m)·Ĝ − |1 − m|·‖R‖₂·I` and
/// `(1 + m)·G ⪯ (1 + m)·Ĝ + (1 + m)·‖R‖₂·I`. The charge is `‖R‖_F ≥ ‖R‖₂`, and a
/// shift by a multiple of `I` moves every eigenvalue by exactly that multiple. On
/// the fs fit `R`'s largest entry was 9.8e-4, rounding at ‖S̃‖ = 1.9e12. An engine
/// penalty the blocks do not reproduce, such as a floored range eigenvalue or a
/// reordered split, is charged its whole residual, so the certificate refuses
/// rather than vouching for a spectrum it did not bound.
///
/// Scaling all of `H` by `e^{±max_k t_k}` bounds the same motion, but it charges
/// one coordinate's step to every eigenvalue and to the band together. On a
/// gamma-log Matérn fit whose largest step, 5.48, fell on a penalty the smallest
/// identified direction does not see (Rayleigh quotient 9.4e-7 against
/// σ_r = 132.36), that uniform scale let σ_r fall to 0.552 and the band rise to
/// 3.15 and refused the fit. The Hessian re-solved at the Newton point, at both
/// ends of every axis and at every corner of the step kept its rank, its
/// smallest eigenvalue (133.57) and its band (1.32e-2) to five digits.
pub(crate) struct HessianSpectrumBounds {
    /// `σ_i(H₋)`, descending.
    lower: Vec<f64>,
    /// `σ_i(H₊)`, descending.
    upper: Vec<f64>,
    /// See [`HessianSpectrumMotion`].
    weights_stay_nonnegative: bool,
    /// What [`certify_identified_rank_locally_constant`]'s co-motion bound reads.
    co_motion: CoMotion,
}

/// The step as the co-motion bound on the dropped set reads it (#4578): `H`'s
/// eigenvectors in descending order, each coordinate's scaled root
/// `√λ_k·R_k` with its reach `[e^{−down_k}, e^{up_k}]`, the weights' factors `1 ∓ m`,
/// the nonpositive rows' Gram `V`, and the residual `R = S̃ − Σ_k B_k` the
/// blocks leave of the engine's penalty.
struct CoMotion {
    eigenvectors: Array2<f64>,
    roots: Vec<(std::ops::Range<usize>, Array2<f64>, f64, f64)>,
    weight_factors: (f64, f64),
    nonpositive_rows: Option<Array2<f64>>,
    residual: Array2<f64>,
}

impl HessianSpectrumBounds {
    /// The bounds for the penalized `hessian`, which carries the engine's
    /// `penalty` `S̃`, over a step that moves coordinate `k` down by at most
    /// `down[k]` and up by at most `up[k]`, so `λ_k S̃_k` ranges over
    /// `[e^{−down_k}, e^{up_k}]·λ_k S̃_k`, for the curvature weights' `motion`
    /// over that step. `penalties` yields one `(range, block)` per coordinate,
    /// in coordinate order: `block` is `λ_k S̃_k` on `hessian`'s rows and
    /// columns `range`, zero elsewhere, given by its root `√λ_k·R_k` so that
    /// `block = rootᵀ·root`.
    pub(crate) fn over_reach(
        hessian: &Array2<f64>,
        penalty: &Array2<f64>,
        penalties: impl IntoIterator<Item = (std::ops::Range<usize>, Array2<f64>)>,
        down: ArrayView1<'_, f64>,
        up: ArrayView1<'_, f64>,
        motion: HessianSpectrumMotion,
    ) -> Result<Self, EstimationError> {
        let dimension = hessian.nrows();
        let nonnegative = |reach: &ArrayView1<'_, f64>| {
            reach
                .iter()
                .all(|&radius| radius.is_finite() && radius >= 0.0)
        };
        if hessian.ncols() != dimension
            || penalty.dim() != (dimension, dimension)
            || down.len() != up.len()
            || !nonnegative(&down)
            || !nonnegative(&up)
        {
            return Err(EstimationError::InvalidInput(format!(
                "Hessian spectrum bounds need a square Hessian, a penalty of its shape and \
                 finite nonnegative reaches of one length: {}x{} Hessian, {}x{} penalty, \
                 reach down {down}, reach up {up}",
                hessian.nrows(),
                hessian.ncols(),
                penalty.nrows(),
                penalty.ncols()
            )));
        }
        let (weight_fall, weight_rise) = motion.weight_factors;
        let mut total = Array2::<f64>::zeros((dimension, dimension));
        let mut shrunk = Array2::<f64>::zeros((dimension, dimension));
        let mut grown = Array2::<f64>::zeros((dimension, dimension));
        let mut upper_unbounded = false;
        let mut coordinates = 0usize;
        let mut roots = Vec::new();
        for (range, root) in penalties {
            let block = root.t().dot(&root);
            let (Some(&fall), Some(&rise)) = (down.get(coordinates), up.get(coordinates)) else {
                return Err(EstimationError::InvalidInput(format!(
                    "Hessian spectrum bounds: more penalties than the {} step coordinates",
                    down.len()
                )));
            };
            if range.end > dimension || block.dim() != (range.len(), range.len()) {
                return Err(EstimationError::InvalidInput(format!(
                    "Hessian spectrum bounds: penalty {coordinates} is a {}x{} block on columns \
                     {}..{} of a {dimension}x{dimension} Hessian",
                    block.nrows(),
                    block.ncols(),
                    range.start,
                    range.end
                )));
            }
            total
                .slice_mut(s![range.clone(), range.clone()])
                .scaled_add(1.0, &block);
            shrunk
                .slice_mut(s![range.clone(), range.clone()])
                .scaled_add((-fall).exp(), &block);
            let growth = rise.exp();
            if growth.is_finite() {
                grown
                    .slice_mut(s![range.clone(), range.clone()])
                    .scaled_add(growth, &block);
            } else {
                upper_unbounded = true;
            }
            roots.push((range, root, fall, rise));
            coordinates += 1;
        }
        if coordinates != down.len() {
            return Err(EstimationError::InvalidInput(format!(
                "Hessian spectrum bounds: {coordinates} penalties for {} step coordinates",
                down.len()
            )));
        }
        let difference = penalty - &total;
        let scale = difference
            .iter()
            .fold(0.0_f64, |acc, value| acc.max(value.abs()));
        let residual = if scale > 0.0 {
            scale
                * difference
                    .iter()
                    .fold(0.0_f64, |acc, value| acc + (value / scale).powi(2))
                    .sqrt()
        } else {
            0.0
        };
        if !residual.is_finite() {
            return Err(EstimationError::InvalidInput(format!(
                "Hessian spectrum bounds: the engine penalty's residual against the per-coordinate \
                 blocks is not finite: {residual:.4e}"
            )));
        }
        let data = hessian - &total;
        let mut lower = &data * weight_fall + &shrunk;
        let mut upper = &data * weight_rise + &grown;
        if let Some(rows) = motion.nonpositive_rows.as_ref() {
            if rows.dim() != (dimension, dimension) {
                return Err(EstimationError::InvalidInput(format!(
                    "Hessian spectrum bounds: a {}x{} nonpositive-row Gram for a \
                     {dimension}x{dimension} Hessian",
                    rows.nrows(),
                    rows.ncols()
                )));
            }
            lower -= rows;
            upper += rows;
        }
        // `e^m` overflows, or its product with an entry does.
        upper_unbounded |= upper.iter().any(|entry| !entry.is_finite());
        let lower_charge = weight_fall.abs() * residual;
        let upper_charge = weight_rise * residual;
        let mut symmetric = hessian.clone();
        gam_linalg::matrix::symmetrize_in_place(&mut symmetric);
        let (values, vectors) = symmetric
            .eigh(Side::Lower)
            .map_err(EstimationError::EigendecompositionFailed)?;
        let mut order: Vec<usize> = (0..dimension).collect();
        order.sort_by(|&left, &right| values[right].total_cmp(&values[left]));
        let co_motion = CoMotion {
            eigenvectors: Array2::from_shape_fn((dimension, dimension), |(row, column)| {
                vectors[[row, order[column]]]
            }),
            roots,
            weight_factors: motion.weight_factors,
            nonpositive_rows: motion.nonpositive_rows.clone(),
            residual: difference,
        };
        Ok(Self {
            lower: descending_spectrum(lower)?
                .into_iter()
                .map(|value| value - lower_charge)
                .collect(),
            upper: if upper_unbounded {
                vec![f64::INFINITY; dimension]
            } else {
                descending_spectrum(upper)?
                    .into_iter()
                    .map(|value| value + upper_charge)
                    .collect()
            },
            weights_stay_nonnegative: motion.weights_stay_nonnegative,
            co_motion,
        })
    }
}

impl CoMotion {
    /// Whether every dropped eigenvalue stays under the band everywhere the step
    /// reaches, judged jointly (#4578). `descending` is `H`'s spectrum, `rank`
    /// the kept count.
    ///
    /// With `D` the dropped eigenvectors and `x` the top one, Courant–Fischer
    /// gives `σ_{r+1}(H') ≤ λ_max(DᵀH'D)` and the band at `H'` is at least
    /// `p·ε·xᵀH'x`. With `u_k = e^{δρ_k}`, the data part `G = H − S̃ = H − Σ_k B_k − R`
    /// for the residual `R` the blocks leave of `S̃` ([`HessianSpectrumBounds`]),
    /// and the weights' Loewner bounds (`HessianSpectrumMotion`),
    ///
    /// ```text
    ///   DᵀH'D ⪯ (1+m)·(Λ_D − DᵀRD) + DᵀVD + Σ_k (u_k − (1+m))·DᵀB_kD,
    ///   xᵀH'x ≥ (1−m)·(σ_1 − xᵀRx) − xᵀVx + Σ_k (u_k − (1−m))·xᵀB_kx,
    /// ```
    ///
    /// `R` enters only through `DᵀRD` and the scalar `xᵀRx`, both read exactly: a
    /// uniform `‖R‖·I` would charge the dropped directions the rounding of the
    /// dominating penalty's own entries, which is of the band's size.
    ///
    /// with `B_k = λ_kS̃_k`. `λ_max` is subadditive, and `λ_max(c·M) = c·λ_max(M)`
    /// for `c ≥ 0`, `c·λ_min(M)` otherwise, so `λ_max(DᵀH'D) − p·ε·xᵀH'x` is at
    /// most a constant plus one piecewise-linear term per coordinate, with
    /// breaks at `u_k = 1 ± m`. Each term's maximum over `[e^{−down_k}, e^{up_k}]`
    /// is at an end or a break, and the dropped set holds when the sum of those
    /// maxima is not positive.
    ///
    /// The co-moving case is exactly where `DᵀB_kD` is a small difference of
    /// large numbers: formed from the dense block it carries rounding of order
    /// `ε·|D|ᵀ|B_k||D|`, the size of the band itself. It is taken from the root
    /// instead, `DᵀB_kD = (√λ_kR_kD)ᵀ(√λ_kR_kD)`, whose computed product is off by
    /// at most `γ_n·‖|√λ_kR_k|·|D|‖_F` (`n` the block's columns, `γ_n =
    /// nε/(1 − nε)`). That moves each singular value by at most as much (Weyl),
    /// and the Gram's own eigenvalues are charged `γ_{rows+2c}` of its largest.
    fn dropped_set_stays_under_band(
        &self,
        descending: &[f64],
        rank: usize,
    ) -> Result<bool, EstimationError> {
        let dimension = descending.len();
        if rank == 0 || rank >= dimension || self.eigenvectors.dim() != (dimension, dimension) {
            return Ok(false);
        }
        let gamma = |count: usize| {
            let unit = count as f64 * f64::EPSILON;
            unit / (1.0 - unit)
        };
        let resolution = dimension as f64 * f64::EPSILON;
        let (weight_fall, weight_rise) = self.weight_factors;
        let dropped = self.eigenvectors.slice(s![.., rank..]);
        let top = self.eigenvectors.column(0);
        let (dropped_rows, top_rows) = match self.nonpositive_rows.as_ref() {
            Some(rows) => (
                descending_spectrum(dropped.t().dot(rows).dot(&dropped))?[0],
                top.dot(&rows.dot(&top)),
            ),
            None => (0.0, 0.0),
        };
        let dropped_residual = descending_spectrum(-dropped.t().dot(&self.residual).dot(&dropped))?[0];
        let top_residual = top.dot(&self.residual.dot(&top));
        let mut excess = weight_rise * (descending[rank] + dropped_residual)
            + dropped_rows
            - resolution * (weight_fall * (descending[0] - top_residual) - top_rows);
        for (range, root, fall, rise) in &self.roots {
            let columns = range.len();
            let block_dropped = dropped.slice(s![range.clone(), ..]);
            let product = root.dot(&block_dropped);
            let charge = gamma(columns)
                * root
                    .mapv(f64::abs)
                    .dot(&block_dropped.mapv(f64::abs))
                    .iter()
                    .map(|value| value * value)
                    .sum::<f64>()
                    .sqrt();
            let gram = descending_spectrum(product.t().dot(&product))?;
            let gram_charge = gamma(root.nrows() + 2 * gram.len()) * gram[0].max(0.0);
            let singular_max = (gram[0] + gram_charge).max(0.0).sqrt() + charge;
            let singular_min = if root.nrows() < gram.len() {
                0.0
            } else {
                ((gram[gram.len() - 1] - gram_charge).max(0.0).sqrt() - charge).max(0.0)
            };
            let (dropped_high, dropped_low) = (singular_max.powi(2), singular_min.powi(2));
            let top_block = top.slice(s![range.clone()]);
            let top_product = root.dot(&top_block);
            let top_norm = top_product.dot(&top_product).sqrt();
            let top_charge = gamma(columns)
                * root
                    .mapv(f64::abs)
                    .dot(&top_block.mapv(f64::abs))
                    .iter()
                    .map(|value| value * value)
                    .sum::<f64>()
                    .sqrt()
                + gamma(root.nrows()) * top_norm;
            let top_high = (top_norm + top_charge).powi(2);
            let top_low = (top_norm - top_charge).max(0.0).powi(2);
            let term = |u: f64| {
                let dropped_scale = u - weight_rise;
                let top_scale = u - weight_fall;
                dropped_scale * if dropped_scale >= 0.0 { dropped_high } else { dropped_low }
                    - resolution * top_scale * if top_scale >= 0.0 { top_low } else { top_high }
            };
            let low = (-fall).exp();
            let high = rise.exp();
            if !high.is_finite() && dropped_high - resolution * top_low > 0.0 {
                return Ok(false);
            }
            let worst = [low, high, weight_rise, weight_fall]
                .into_iter()
                .filter(|&u| u.is_finite() && low <= u && u <= high)
                .map(term)
                .fold(f64::NEG_INFINITY, f64::max);
            excess += worst;
        }
        Ok(excess.is_finite() && excess <= 0.0)
    }
}

fn descending_spectrum(mut matrix: Array2<f64>) -> Result<Vec<f64>, EstimationError> {
    gam_linalg::matrix::symmetrize_in_place(&mut matrix);
    let mut values = matrix
        .eigh(Side::Lower)
        .map_err(EstimationError::EigendecompositionFailed)?
        .0
        .to_vec();
    values.sort_by(|left, right| right.total_cmp(left));
    Ok(values)
}

/// The outer certificate's own Newton displacement `|H_ρ⁺·g|` at ρ̂, coordinate
/// by coordinate (#2901 V22): how far from ρ̂ the stationary point it vouches for
/// can lie. A coordinate certified on a rail is certified by its tail law, not
/// by a derivative at ρ̂, so it moves nothing here. The inverse is taken over the
/// interior block's eigenvalues outside that block's own rounding band: a
/// direction whose curvature the arithmetic does not resolve localizes nothing.
pub(crate) fn certificate_newton_displacement(
    hessian_rho: &Array2<f64>,
    gradient: &Array1<f64>,
    railed: &[usize],
) -> Result<Array1<f64>, EstimationError> {
    let dimension = gradient.len();
    if hessian_rho.dim() != (dimension, dimension) {
        return Err(EstimationError::InvalidInput(format!(
            "certificate Newton displacement: a {}x{} outer Hessian against {dimension} gradient \
             coordinates",
            hessian_rho.nrows(),
            hessian_rho.ncols()
        )));
    }
    let interior: Vec<usize> = (0..dimension)
        .filter(|index| !railed.contains(index))
        .collect();
    let mut displacement = Array1::<f64>::zeros(dimension);
    if interior.is_empty() {
        return Ok(displacement);
    }
    let mut block = Array2::from_shape_fn((interior.len(), interior.len()), |(row, column)| {
        hessian_rho[[interior[row], interior[column]]]
    });
    gam_linalg::matrix::symmetrize_in_place(&mut block);
    let (eigenvalues, eigenvectors) = block
        .eigh(Side::Lower)
        .map_err(EstimationError::EigendecompositionFailed)?;
    let rounding_band = gam_linalg::roundoff::symmetric_spectrum_rounding_band(&eigenvalues.to_vec());
    let interior_gradient: Array1<f64> = interior.iter().map(|&index| gradient[index]).collect();
    let coordinates = eigenvectors.t().dot(&interior_gradient);
    let mut interior_step = Array1::<f64>::zeros(interior.len());
    for (column, (&sigma, &coordinate)) in eigenvalues.iter().zip(coordinates.iter()).enumerate() {
        if sigma.abs() > rounding_band {
            interior_step.scaled_add(coordinate / sigma, &eigenvectors.column(column));
        }
    }
    for (&index, &step) in interior.iter().zip(interior_step.iter()) {
        displacement[index] = step.abs();
    }
    if displacement.iter().all(|value| value.is_finite()) {
        Ok(displacement)
    } else {
        Err(EstimationError::InvalidInput(format!(
            "certificate Newton displacement is not finite: {displacement}"
        )))
    }
}

/// The spectrum numbers at which the identified rank of a penalized Hessian was
/// certified constant over a step.
#[derive(Clone, Copy, Debug)]
pub(crate) struct IdentifiedRankCertificate {
    /// The smallest identified eigenvalue `σ_r`.
    pub(crate) smallest_identified: f64,
    /// The largest unidentified eigenvalue `σ_{r+1}`; `None` at full rank.
    pub(crate) largest_unidentified: Option<f64>,
    /// `H`'s rounding band `p·ε·‖H‖₂`.
    pub(crate) band: f64,
}

/// Certify that the identified rank of a penalized Hessian with `eigenvalues`,
/// for a penalty of rank `penalty_rank`, is the same at every point `bounds`
/// reaches (#2901 V22).
///
/// The criterion prices `½log|H|₊` over the top
/// [`DenseSpectralOperator::identified_rank`] eigenvalues: those above
/// `p·ε·‖H‖₂`, and never fewer than `rank(S_λ)`. Anywhere the step reaches, the
/// smallest kept eigenvalue is at least `σ_r(H₋)` and the largest dropped one at
/// most `σ_{r+1}(H₊)`, while the spectral radius lies between
/// `max(σ_1(H₋), −σ_p(H₊), 0)` and `max(σ_1(H₊), −σ_p(H₋))`, so the band lies
/// between `p·ε` times those. The rank is constant when each stays
/// on its own side of the band. At the floor `rank = rank(S_λ)` the kept set
/// cannot shrink while the curvature weights stay nonnegative: `H' ⪰ S'_λ` gives
/// `σ_{rank(S_λ)}(H') ≥ σ_{rank(S_λ)}(S'_λ) > 0`, and `rank(S_λ)` does not depend
/// on ρ.
///
/// Those decoupled bounds take the dropped set's largest reach and the band's
/// smallest at different points of the step. When the dropped directions' only
/// curvature is the rounding of the penalty that also sets `‖H‖₂`, both move
/// with that one `λ_k`, their ratio stays put, and the decoupled bounds refuse
/// a rank that cannot change (#4578). [`CoMotion::dropped_set_stays_under_band`]
/// bounds the ratio itself, and the dropped set holds if either bound does.
///
/// `root_rows` is the number of rows of the root `B`, `H' = BᵀB`, where every `H'` the step
/// reaches has one. The criterion prices `H'` from `B` wherever the assembled spectrum leaves a
/// mode out, and `B` resolves a singular value above `root_rows·ε·σ_max(B)`
/// (`reml::laml_logdet`). So a full rank holds as long as `σ_p(H₋)` stays above the square of
/// that, however far one flat `λ_k` lifts `p·ε·‖H'‖₂`. What the assembled arithmetic owes
/// `σ_p(H₋)` is charged: the band of `H`, which `H₋` is formed from, and its own.
pub(crate) fn certify_identified_rank_locally_constant(
    eigenvalues: &[f64],
    rank: usize,
    penalty_rank: usize,
    root_rows: Option<usize>,
    bounds: &HessianSpectrumBounds,
) -> Result<IdentifiedRankCertificate, EstimationError> {
    let coefficients = eigenvalues.len();
    if bounds.lower.len() != coefficients || bounds.upper.len() != coefficients {
        return Err(EstimationError::InvalidInput(format!(
            "identified-rank certificate: {coefficients} eigenvalues against bounds of {} and {}",
            bounds.lower.len(),
            bounds.upper.len()
        )));
    }
    let band = gam_linalg::roundoff::symmetric_spectrum_rounding_band(eigenvalues);
    let mut descending = eigenvalues.to_vec();
    descending.sort_by(|left, right| right.total_cmp(left));
    let Some(&smallest_identified) = rank.checked_sub(1).and_then(|index| descending.get(index))
    else {
        return Err(EstimationError::RemlOptimizationFailed(
            "the penalized Hessian has no positive curvature, so no coefficient direction is \
             identified"
                .to_string(),
        ));
    };
    let largest_unidentified = descending.get(rank).copied();
    let resolution = coefficients as f64 * f64::EPSILON;
    let reachable_band = (
        resolution
            * bounds.lower[0]
                .max(-bounds.upper[coefficients - 1])
                .max(0.0),
        resolution * bounds.upper[0].max(-bounds.lower[coefficients - 1]),
    );
    let reachable_smallest_identified = bounds.lower[rank - 1];
    let reachable_largest_unidentified = largest_unidentified.map(|_| bounds.upper[rank]);
    let root_resolves = root_rows.is_some_and(|rows| {
        let singular_band = rows.max(coefficients) as f64 * f64::EPSILON;
        let charge = band + resolution * bounds.lower[0].max(-bounds.lower[coefficients - 1]);
        rank == coefficients
            && reachable_smallest_identified - charge > singular_band.powi(2) * bounds.upper[0]
    });
    let kept_set_holds = (rank == penalty_rank && bounds.weights_stay_nonnegative)
        || reachable_smallest_identified > reachable_band.1
        || root_resolves;
    let dropped_set_holds = match reachable_largest_unidentified {
        Some(sigma) => {
            sigma <= reachable_band.0
                || bounds
                    .co_motion
                    .dropped_set_stays_under_band(&descending, rank)?
        }
        None => true,
    };
    if kept_set_holds && dropped_set_holds {
        Ok(IdentifiedRankCertificate {
            smallest_identified,
            largest_unidentified,
            band,
        })
    } else {
        Err(EstimationError::IdentifiedRankNotLocallyConstant {
            rank,
            coefficients,
            smallest_identified,
            largest_unidentified,
            band,
            reachable_smallest_identified,
            reachable_largest_unidentified,
            reachable_band,
        })
    }
}

/// The fitted penalized Hessian's spectrum and the identified rank the criterion
/// priced it at (#2901 V22).
pub(crate) struct FittedHessianSpectrum {
    /// `H` itself, symmetrized.
    hessian: Array2<f64>,
    /// Every eigenvalue of `H`, in the eigensolver's order.
    eigenvalues: Vec<f64>,
    /// The matching eigenvectors, one column each, in `H`'s basis.
    eigenvectors: Array2<f64>,
    /// `rank(S_λ)` in the same basis.
    penalty_rank: usize,
    /// [`DenseSpectralOperator::identified_rank`] of `eigenvalues`.
    rank: usize,
}

impl FittedHessianSpectrum {
    /// Decompose PIRLS's dense penalized `hessian`, for a penalty of rank
    /// `penalty_rank`.
    pub(crate) fn of(hessian: &Array2<f64>, penalty_rank: usize) -> Result<Self, EstimationError> {
        let mut symmetric = hessian.clone();
        gam_linalg::matrix::symmetrize_in_place(&mut symmetric);
        let (eigenvalues, eigenvectors) = symmetric
            .eigh(Side::Lower)
            .map_err(EstimationError::EigendecompositionFailed)?;
        let eigenvalues = eigenvalues.to_vec();
        let rank = DenseSpectralOperator::identified_rank(&eigenvalues, penalty_rank);
        Ok(Self::from_eigensystem(
            symmetric,
            eigenvalues,
            eigenvectors,
            penalty_rank,
            rank,
        ))
    }

    /// The spectrum a criterion builder already decomposed `hessian` into and
    /// priced at `rank`, for a penalty of rank `penalty_rank` (#2959 D1). The
    /// certificate then judges the eigenpairs and the rank the criterion priced,
    /// not a second decomposition and a second call to the predicate.
    pub(crate) fn from_eigensystem(
        hessian: Array2<f64>,
        eigenvalues: Vec<f64>,
        eigenvectors: Array2<f64>,
        penalty_rank: usize,
        rank: usize,
    ) -> Self {
        Self {
            hessian,
            eigenvalues,
            eigenvectors,
            penalty_rank,
            rank,
        }
    }

    /// The number of identified coefficient directions.
    pub(crate) fn rank(&self) -> usize {
        self.rank
    }

    /// An orthonormal basis, `p × (p − rank)`, of the directions the criterion
    /// dropped: the eigenvectors of the `p − rank` smallest eigenvalues, the
    /// complement of the kept set
    /// `RemlState::intrinsic_hessian_pseudo_logdet_parts_from_eigensystem` scores.
    pub(crate) fn unidentified_basis(&self) -> Array2<f64> {
        let mut order: Vec<usize> = (0..self.eigenvalues.len()).collect();
        order.sort_by(|&left, &right| self.eigenvalues[right].total_cmp(&self.eigenvalues[left]));
        let dropped = &order[self.rank..];
        Array2::from_shape_fn((self.eigenvectors.nrows(), dropped.len()), |(row, column)| {
            self.eigenvectors[[row, dropped[column]]]
        })
    }
}

/// The outer certificate at ρ̂, as the identified-rank certificate reads it:
/// its curvature `hessian_rho` and `gradient`, the coordinates it certified on
/// a rail, ρ̂ itself, and the resolvability domain `[lower, upper]` the outer
/// search ran in.
pub(crate) struct OuterCertificatePoint<'a> {
    pub(crate) hessian_rho: &'a Array2<f64>,
    pub(crate) gradient: &'a Array1<f64>,
    pub(crate) railed: &'a [usize],
    pub(crate) rho: &'a Array1<f64>,
    pub(crate) lower: &'a Array1<f64>,
    pub(crate) upper: &'a Array1<f64>,
}

/// Certify at finalization that the fitted Hessian's identified rank is constant
/// over the outer certificate's own Newton step (#2901 V22), and return that
/// certificate with the step's largest coordinate.
///
/// `spectrum` is PIRLS's dense penalized Hessian's, in its transformed basis;
/// `outer` carries the outer certificate's curvature and gradient at ρ̂ and the
/// coordinates it certified on a rail. The
/// curvature weights move through `β̂`: `ΔW_i = c_i·x_iᵀΔβ` with
/// `Δβ = Σ_k δρ_k·∂β̂/∂ρ_k` and `∂β̂/∂ρ_k = −H⁺λ_kS_kβ̂` over the identified
/// subspace the criterion priced, so row `i` moves by at most
/// `|c_i|·Σ_k |δρ_k|·|x_iᵀ∂β̂/∂ρ_k|`, with `max(|c_i|, W_i)` for `|c_i|` under
/// expected information ([`row_weight_motion`]). Rows whose weight is not positive are
/// charged by their own weighted rank-one sum, in PIRLS's transformed basis. The
/// bounds are taken at this certified state, the one the criterion priced. Both
/// channels read the same penalties: the engine's projections `S̃_k = Π S_k Π`
/// that sum to the `S̃` in `H` ([`HessianSpectrumBounds`]).
///
/// The stationary point the certificate vouches for is the outer search's, and
/// that search runs inside its resolvability domain `[lo, hi]`. So coordinate
/// `k` reaches down by `min(t_k, ρ̂_k − lo_k)` and up by `min(t_k, hi_k − ρ̂_k)`
/// for the Newton displacement `t_k`: a flat coordinate just inside the λ→∞
/// face has a long Newton step toward that face, and the step ends on the face,
/// not beyond it.
pub(crate) fn certify_fitted_identified_rank(
    pirls: &crate::pirls::PirlsResult,
    spectrum: &FittedHessianSpectrum,
    lambdas: &Array1<f64>,
    design: &gam_linalg::matrix::DesignMatrix,
    outer: OuterCertificatePoint<'_>,
) -> Result<(IdentifiedRankCertificate, f64), EstimationError> {
    let OuterCertificatePoint {
        hessian_rho,
        gradient,
        railed,
        rho,
        lower,
        upper,
    } = outer;
    if rho.len() != gradient.len() || lower.len() != rho.len() || upper.len() != rho.len() {
        return Err(EstimationError::InvalidInput(format!(
            "identified-rank certificate: {} gradient coordinates at a {}-coordinate rho in a \
             [{}, {}]-coordinate domain",
            gradient.len(),
            rho.len(),
            lower.len(),
            upper.len()
        )));
    }
    let displacement = certificate_newton_displacement(hessian_rho, gradient, railed)?;
    let down: Array1<f64> = ndarray::Zip::from(&displacement)
        .and(rho)
        .and(lower)
        .map_collect(|&step, &at, &floor| step.min((at - floor).max(0.0)));
    let up: Array1<f64> = ndarray::Zip::from(&displacement)
        .and(rho)
        .and(upper)
        .map_collect(|&step, &at, &ceiling| step.min((ceiling - at).max(0.0)));
    let reach: Array1<f64> = ndarray::Zip::from(&down)
        .and(&up)
        .map_collect(|&fall, &rise| fall.max(rise));
    let step_radius = reach.iter().fold(0.0_f64, |acc, value| acc.max(*value));
    let penalties = pirls.reparam_result.applied_penalties().map_err(|error| {
        EstimationError::LayoutError(format!(
            "projecting the rank certificate's penalty blocks onto the reparameterization's \
             penalized subspace failed: {error}"
        ))
    })?;
    let eigenvalues = &spectrum.eigenvalues;
    let eigenvectors = &spectrum.eigenvectors;
    let penalty_rank = spectrum.penalty_rank;
    let rank = spectrum.rank;
    let rows = design.nrows();
    let expected_information =
        pirls.hessian_curvature == crate::pirls::HessianCurvatureKind::Fisher;
    let weight_motion = if pirls.solve_c_nontrivial && step_radius > 0.0 {
        let mut order: Vec<usize> = (0..eigenvalues.len()).collect();
        order.sort_by(|&left, &right| eigenvalues[right].total_cmp(&eigenvalues[left]));
        let beta: &Array1<f64> = pirls.beta_transformed.as_ref();
        let qs = &pirls.reparam_result.qs;
        let mut eta_motion = Array1::<f64>::zeros(rows);
        for ((penalty, &lambda), &step) in penalties
            .iter()
            .zip(lambdas.iter())
            .zip(reach.iter())
        {
            if step == 0.0 {
                continue;
            }
            let range = penalty.col_range.clone();
            let root_beta = penalty.root.dot(&beta.slice(s![range.clone()]));
            let mut penalty_gradient = Array1::<f64>::zeros(beta.len());
            penalty_gradient
                .slice_mut(s![range])
                .assign(&penalty.root.t().dot(&root_beta));
            let mut response = Array1::<f64>::zeros(beta.len());
            for &column in order.iter().take(rank) {
                let direction = eigenvectors.column(column);
                response.scaled_add(
                    -lambda * direction.dot(&penalty_gradient) / eigenvalues[column],
                    &direction,
                );
            }
            let row_response = design.apply_view(qs.dot(&response).view());
            eta_motion.zip_mut_with(&row_response, |motion, value| {
                *motion += step * value.abs();
            });
        }
        ndarray::Zip::from(&pirls.finalweights)
            .and(&pirls.solve_c_array)
            .and(&eta_motion)
            .map_collect(|&weight, &derivative, &motion| {
                row_weight_motion(weight, derivative, motion, expected_information)
            })
    } else {
        Array1::<f64>::zeros(rows)
    };
    let motion = HessianSpectrumMotion::over_weights(
        pirls.finalweights.view(),
        weight_motion.view(),
        expected_information,
        |mass| {
            let columns = design.ncols();
            let mut gram = Array2::<f64>::zeros((columns, columns));
            for (row, &value) in mass.iter().enumerate() {
                if value > 0.0 {
                    design
                        .syr_row_into_view(row, value, gram.view_mut())
                        .map_err(EstimationError::InvalidInput)?;
                }
            }
            gam_linalg::matrix::symmetrize_in_place(&mut gram);
            let qs = &pirls.reparam_result.qs;
            Ok(qs.t().dot(&gram).dot(qs))
        },
    )?;
    let bounds = HessianSpectrumBounds::over_reach(
        &spectrum.hessian,
        &pirls.reparam_result.s_transformed,
        penalties.iter().zip(lambdas.iter()).map(|(penalty, &lambda)| {
            (penalty.col_range.clone(), &penalty.root * lambda.sqrt())
        }),
        down.view(),
        up.view(),
        motion,
    )?;
    // `B` stacks the triangular factor of `√W·X` and the penalties' roots.
    let root_rows = bounds.weights_stay_nonnegative.then(|| {
        eigenvalues.len() + penalties.iter().map(|penalty| penalty.root.nrows()).sum::<usize>()
    });
    certify_identified_rank_locally_constant(eigenvalues, rank, penalty_rank, root_rows, &bounds)
        .map(|certificate| (certificate, step_radius))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    /// The rank the identified-subspace predicate prices, and its certificate, for a Hessian
    /// without a root.
    fn certify_at_identified_rank(
        eigenvalues: &[f64],
        penalty_rank: usize,
        bounds: &HessianSpectrumBounds,
    ) -> Result<(usize, IdentifiedRankCertificate), EstimationError> {
        let rank = DenseSpectralOperator::identified_rank(eigenvalues, penalty_rank);
        certify_identified_rank_locally_constant(eigenvalues, rank, penalty_rank, None, bounds)
            .map(|certificate| (rank, certificate))
    }

    /// A rank-2 PSD Hessian in three dimensions, rotated off the axes: the
    /// identified inverse is its Moore–Penrose pseudo-inverse, and a right-hand
    /// side with a null-space component solves to the min-norm answer.
    #[test]
    fn identified_inverse_is_the_pseudo_inverse_of_a_singular_hessian() {
        let s = 0.5_f64.sqrt();
        let q = array![[s, s, 0.0], [-s, s, 0.0], [0.0, 0.0, 1.0]];
        let spectrum = array![[3.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]];
        let pseudo_spectrum = array![[1.0 / 3.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]];
        let hessian = q.dot(&spectrum).dot(&q.t());
        let pseudo_inverse = q.dot(&pseudo_spectrum).dot(&q.t());

        let inverse = IdentifiedHessianInverse::from_dense(&hessian, 2).unwrap();
        assert_eq!(inverse.rank(), 2);
        let computed = inverse
            .certified_inverse(&hessian, "identified inverse test")
            .unwrap();
        for (value, expected) in computed.iter().zip(pseudo_inverse.iter()) {
            assert!((value - expected).abs() < 1e-12, "{computed:?} vs {pseudo_inverse:?}");
        }

        let rhs = array![[1.0], [2.0], [5.0]];
        let solution = inverse
            .certified_solve(&hessian, &rhs, "identified solve test")
            .unwrap();
        let expected = pseudo_inverse.dot(&rhs);
        for (value, reference) in solution.iter().zip(expected.iter()) {
            assert!((value - reference).abs() < 1e-12, "{solution:?} vs {expected:?}");
        }
    }

    /// Positive curvature weights that do not move.
    fn still_weights() -> HessianSpectrumMotion {
        let weights = Array1::from_elem(4, 1.0);
        let weight_motion = Array1::<f64>::zeros(4);
        HessianSpectrumMotion::over_weights(weights.view(), weight_motion.view(), false, |mass| {
            Ok(Array2::from_diag(mass))
        })
        .unwrap()
    }

    fn diagonal(values: &[f64]) -> Array2<f64> {
        Array2::from_diag(&Array1::from(values.to_vec()))
    }

    /// The root of `diag(values)`.
    fn diagonal_root(values: &[f64]) -> Array2<f64> {
        diagonal(&values.iter().map(|value| value.sqrt()).collect::<Vec<_>>())
    }

    /// A root `diag(√σ)·Qᵀ` of a PSD `block = Q·diag(σ)·Qᵀ`.
    fn root_of(block: &Array2<f64>) -> Array2<f64> {
        let (values, vectors) = block.clone().eigh(Side::Lower).unwrap();
        let scale = values.mapv(|value| value.max(0.0).sqrt());
        Array2::from_diag(&scale).dot(&vectors.t())
    }

    /// The bounds for `diag(hessian)` carrying the penalties `diag(penalty)`,
    /// each over its own step, with still weights.
    fn diagonal_bounds(hessian: &[f64], penalties: &[(&[f64], f64)]) -> HessianSpectrumBounds {
        let steps = Array1::from_iter(penalties.iter().map(|entry| entry.1));
        let engine = penalties.iter().fold(
            Array2::<f64>::zeros((hessian.len(), hessian.len())),
            |sum, entry| sum + diagonal(entry.0),
        );
        HessianSpectrumBounds::over_reach(
            &diagonal(hessian),
            &engine,
            penalties
                .iter()
                .map(|entry| (0..hessian.len(), diagonal_root(entry.0))),
            steps.view(),
            steps.view(),
            still_weights(),
        )
        .unwrap()
    }

    /// A structural null beside well-resolved directions: the rank is the same
    /// everywhere a tenth of a log-unit reaches.
    #[test]
    fn a_resolved_spectrum_certifies_its_rank_over_the_step() {
        let spectrum = [3.0, 1.0, 0.5, 0.0];
        let bounds = diagonal_bounds(&spectrum, &[(&[0.0, 1.0, 0.5, 0.0], 0.1)]);
        let (rank, certificate) = certify_at_identified_rank(&spectrum, 2, &bounds).unwrap();
        assert_eq!(rank, 3);
        assert_eq!(certificate.largest_unidentified, Some(0.0));
    }

    /// A penalized direction just under the band is certified at a zero step,
    /// and refused once its penalty's step can lift it over the band.
    #[test]
    fn an_unidentified_direction_straddling_the_band_refuses() {
        let band = 3.0 * f64::EPSILON;
        let spectrum = [1.0, 0.3, 0.6 * band];
        let penalty: &[f64] = &[0.0, 0.3, 0.6 * band];
        let (rank, _) = certify_at_identified_rank(
            &spectrum,
            2,
            &diagonal_bounds(&spectrum, &[(penalty, 0.0)]),
        )
        .unwrap();
        assert_eq!(rank, 2);
        let refusal = certify_at_identified_rank(
            &spectrum,
            2,
            &diagonal_bounds(&spectrum, &[(penalty, 1.0)]),
        )
        .unwrap_err();
        assert!(
            matches!(
                refusal,
                EstimationError::IdentifiedRankNotLocallyConstant { rank: 2, .. }
            ),
            "{refusal}"
        );
    }

    /// #4578: a dropped direction whose only curvature is the rounding leakage
    /// of the penalty that sets `‖H‖₂` moves with that penalty, and so does the
    /// band. The hypertension probit refusal had this shape: `σ_{r+1} = 0.268`
    /// under a band set by `‖H‖₂ ≥ 1.3e13`, and a certificate step of 3.5 on the
    /// dominating penalty. Taken apart, the dropped eigenvalue rises by `e^{3.5}`
    /// while the band falls by `e^{−3.5}` and the rank is refused; taken
    /// together the ratio never moves and the rank is certified. Every
    /// re-assembled `H'` across the step keeps that rank. The control: the same
    /// spectrum with the dropped curvature on a second, non-dominating penalty
    /// really does cross the band, and still refuses.
    #[test]
    fn a_dropped_direction_co_moving_with_the_band_certifies_4578() {
        let norm = 1.3e13;
        let band = 3.0 * f64::EPSILON * norm;
        let leak = 0.8 * band;
        let spectrum = [norm, 33.4, leak];
        let dominating: (&[f64], f64) = (&[norm, 0.0, leak], 3.5);
        let data: (&[f64], f64) = (&[0.0, 33.4, 0.0], 0.0);
        let co_moving = diagonal_bounds(&spectrum, &[dominating, data]);
        assert!(
            co_moving.upper[2] > 3.0 * f64::EPSILON * co_moving.lower[0],
            "the decoupled bounds alone must refuse this step"
        );
        let (rank, _) = certify_at_identified_rank(&spectrum, 1, &co_moving).unwrap();
        assert_eq!(rank, 2);
        for step in [-3.5, -1.0, 0.0, 2.0, 3.5] {
            let scale = f64::exp(step);
            let displaced = [norm * scale, 33.4, leak * scale];
            assert_eq!(DenseSpectralOperator::identified_rank(&displaced, 1), 2);
        }
        let reaching: (&[f64], f64) = (&[0.0, 0.0, leak], 3.5);
        let independent = diagonal_bounds(&spectrum, &[(&[norm, 0.0, 0.0], 0.0), data, reaching]);
        let displaced = [norm, 33.4, leak * f64::exp(3.5)];
        assert_eq!(DenseSpectralOperator::identified_rank(&displaced, 1), 3);
        let refusal = certify_at_identified_rank(&spectrum, 1, &independent).unwrap_err();
        assert!(
            matches!(
                refusal,
                EstimationError::IdentifiedRankNotLocallyConstant { rank: 2, .. }
            ),
            "{refusal}"
        );
    }

    /// #4578: off the axes, the co-motion bound reads the dropped curvature
    /// `DᵀB_kD` through the penalty's root. The dominating penalty's leak and a
    /// data direction share a rotated plane, so neither the dropped eigenvector
    /// nor the root is aligned with a coordinate, and the co-moving rank still
    /// certifies.
    #[test]
    fn the_co_motion_bound_reads_a_rotated_root_4578() {
        let angle = 0.3_f64;
        let (c, s) = (angle.cos(), angle.sin());
        let rotation = array![[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]];
        let norm = 1.3e13;
        let leak = 0.5 * 3.0 * f64::EPSILON * norm;
        let root = diagonal_root(&[norm, 0.0, leak]).dot(&rotation.t());
        let data = rotation.dot(&diagonal(&[0.0, 33.4, 0.0])).dot(&rotation.t());
        let block = root.t().dot(&root);
        let hessian = &data + &block;
        let spectrum = descending_spectrum(hessian.clone()).unwrap();
        let bounds = HessianSpectrumBounds::over_reach(
            &hessian,
            &block,
            [(0..3, root)],
            array![3.5].view(),
            array![3.5].view(),
            still_weights(),
        )
        .unwrap();
        let (rank, _) = certify_at_identified_rank(&spectrum, 1, &bounds).unwrap();
        assert_eq!(rank, 2);
    }

    /// The certificate judges the rank it is handed, the one the criterion priced,
    /// not the identified-subspace predicate's (#2959 D1). The predicate drops a
    /// direction under the band, and the dropped set is certified. The same
    /// spectrum priced at full rank, as the root prices it, keeps that direction,
    /// and bounds judged at the assembled band cannot hold it above that band.
    #[test]
    fn the_certificate_judges_the_rank_the_criterion_priced_2959() {
        let band = 3.0 * f64::EPSILON;
        let spectrum = [1.0, 0.3, 0.6 * band];
        let penalty: &[f64] = &[0.0, 0.3, 0.6 * band];
        let bounds = diagonal_bounds(&spectrum, &[(penalty, 0.0)]);
        assert_eq!(DenseSpectralOperator::identified_rank(&spectrum, 2), 2);
        let dropped = certify_identified_rank_locally_constant(&spectrum, 2, 2, None, &bounds).unwrap();
        assert_eq!(dropped.largest_unidentified, Some(0.6 * band));
        let priced_in_full =
            certify_identified_rank_locally_constant(&spectrum, 3, 2, None, &bounds).unwrap_err();
        assert!(
            matches!(
                priced_in_full,
                EstimationError::IdentifiedRankNotLocallyConstant { rank: 3, .. }
            ),
            "{priced_in_full}"
        );
    }

    /// A penalized direction just over the band, above the penalty-rank floor,
    /// is certified at a zero step and refused once its penalty's step can push
    /// it under the band.
    #[test]
    fn an_identified_direction_straddling_the_band_refuses() {
        let band = 3.0 * f64::EPSILON;
        let spectrum = [1.0, 1.5 * band, 0.0];
        let penalty: &[f64] = &[0.0, 1.5 * band, 0.0];
        let (rank, _) = certify_at_identified_rank(
            &spectrum,
            1,
            &diagonal_bounds(&spectrum, &[(penalty, 0.0)]),
        )
        .unwrap();
        assert_eq!(rank, 2);
        let refusal = certify_at_identified_rank(
            &spectrum,
            1,
            &diagonal_bounds(&spectrum, &[(penalty, 1.0)]),
        )
        .unwrap_err();
        assert!(
            matches!(
                refusal,
                EstimationError::IdentifiedRankNotLocallyConstant { rank: 2, .. }
            ),
            "{refusal}"
        );
    }

    /// A penalty railed near λ = 10¹⁵ dominates the spectrum and the band, but a
    /// data direction it does not reach stays far above that band and a
    /// structural null stays at zero, so the rank is certified.
    #[test]
    fn a_railed_penalty_does_not_charge_the_directions_it_does_not_reach() {
        let spectrum = [1.0e15, 5.0e14, 1.0e3, 0.0];
        let bounds = diagonal_bounds(&spectrum, &[(&[1.0e15, 5.0e14, 0.0, 0.0], 0.05)]);
        let (rank, _) = certify_at_identified_rank(&spectrum, 2, &bounds).unwrap();
        assert_eq!(rank, 3);
    }

    /// #2901 V22: a coordinate's step is charged to its own penalty, so a large
    /// step on a penalty the smallest identified direction does not see moves
    /// that direction by nothing. This is the gamma-log Matérn refusal's shape: a
    /// data direction sets `‖H‖₂ = 4.9713e12`, the smallest identified direction
    /// (132.36) is data too, and the step of 5.48 falls on a penalty of a third
    /// direction. Scaling all of `H` by `e^{±5.48}` let σ_r fall to 0.552 under a
    /// band of 0.79 and refused. The control: a penalty that does carry the
    /// smallest identified direction, over a step that takes it under the band,
    /// still refuses.
    #[test]
    fn a_step_is_charged_only_to_the_directions_its_penalty_reaches_2901() {
        let spectrum = [4.9713e12, 1.0e5, 132.36];
        let flat: (&[f64], f64) = (&[0.0, 4.68e3, 0.0], 5.48);
        let (rank, _) =
            certify_at_identified_rank(&spectrum, 1, &diagonal_bounds(&spectrum, &[flat]))
                .unwrap();
        assert_eq!(rank, 3);
        let reaching: (&[f64], f64) = (&[0.0, 0.0, 132.36], 14.66);
        let refusal = certify_at_identified_rank(
            &spectrum,
            2,
            &diagonal_bounds(&spectrum, &[flat, reaching]),
        )
        .unwrap_err();
        assert!(
            matches!(
                refusal,
                EstimationError::IdentifiedRankNotLocallyConstant { rank: 3, .. }
            ),
            "{refusal}"
        );
    }

    /// A flat coordinate's long step lifts `p·ε·‖H‖₂` over a data direction it does not reach.
    /// The assembled spectrum loses that direction there, and the criterion takes the root, which
    /// keeps it. So the full rank holds over the step. Without a root it does not, and neither does
    /// it with one once a step takes the direction itself below what the root resolves.
    #[test]
    fn a_full_rank_is_judged_at_the_band_of_the_root_that_prices_it() {
        use crate::estimate::reml::laml_logdet::{HessianRootInputs, root_scale_hessian_operator};
        let (stiff, flat, soft) = (1.0e10_f64, 1.0e9_f64, 131.0_f64);
        let spectrum = [stiff, flat, soft];
        let reach = 20.0;
        let lifted = [stiff, flat * f64::exp(reach), soft];
        assert_eq!(DenseSpectralOperator::identified_rank(&lifted, 1), 2);
        let design = gam_linalg::matrix::DesignMatrix::from(diagonal_root(&[stiff, 0.0, soft]));
        let weights = Array1::from_elem(3, 1.0);
        let penalty = gam_terms::construction::CanonicalPenalty::from_dense_root(
            array![[0.0, flat.sqrt(), 0.0]],
            3,
        );
        let inputs = HessianRootInputs {
            design: &design,
            weights: weights.view(),
            penalties: &[penalty],
            lambdas: &[f64::exp(reach)],
            data_root: None,
        };
        let root = root_scale_hessian_operator(&inputs, &diagonal(&lifted), None)
            .expect("the root resolves every mode at the far end of the step");
        assert!(root.active_mask.iter().all(|&active| active));

        let step: (&[f64], f64) = (&[0.0, flat, 0.0], reach);
        let bounds = diagonal_bounds(&spectrum, &[step]);
        certify_identified_rank_locally_constant(&spectrum, 3, 1, Some(6), &bounds).unwrap();
        let sinking: (&[f64], f64) = (&[0.0, 0.0, soft], 60.0);
        for (root_rows, bounds) in [
            (None, bounds),
            (Some(6), diagonal_bounds(&spectrum, &[step, sinking])),
        ] {
            let refusal =
                certify_identified_rank_locally_constant(&spectrum, 3, 1, root_rows, &bounds)
                    .unwrap_err();
            assert!(
                matches!(
                    refusal,
                    EstimationError::IdentifiedRankNotLocallyConstant { rank: 3, .. }
                ),
                "{refusal}"
            );
        }
    }

    /// A flat coordinate just inside the λ→∞ face of its
    /// resolvability domain carries a long Newton step toward that face, and the
    /// step ends on the face. On `y ~ s(x0) + … + s(x19)` (binomial, n = 10000) the
    /// displacement was 11 at ρ = 23.5 with the face at 25.4; its penalty sets
    /// `‖H‖₂`, so growing it by `e^{11}` lifted the band past the data direction's
    /// σ_r = 63.6 and refused a rank that cannot move inside the domain. Growing it
    /// by the `e^{1.9}` that reaches the face certifies; the same step shrinking the
    /// penalty by `e^{−11}` leaves the data direction where it is.
    #[test]
    fn a_step_toward_the_domain_face_is_clipped_at_the_face() {
        let spectrum = [2.0e15 + 1.0, 63.6];
        let hessian = diagonal(&spectrum);
        let engine = diagonal(&[2.0e15, 0.0]);
        let bounds_for = |down: f64, up: f64| {
            HessianSpectrumBounds::over_reach(
                &hessian,
                &engine,
                [(0..2, diagonal_root(&[2.0e15, 0.0]))],
                array![down].view(),
                array![up].view(),
                still_weights(),
            )
            .unwrap()
        };
        let refusal = certify_at_identified_rank(&spectrum, 1, &bounds_for(11.0, 11.0)).unwrap_err();
        assert!(
            matches!(
                refusal,
                EstimationError::IdentifiedRankNotLocallyConstant { rank: 2, .. }
            ),
            "{refusal}"
        );
        let (rank, _) = certify_at_identified_rank(&spectrum, 1, &bounds_for(11.0, 1.9)).unwrap();
        assert_eq!(rank, 2);
    }

    /// #2901 V22: a rotated penalty root can leak onto the structural null
    /// coordinates, where the engine's penalty is exactly zero. With null
    /// coordinate 1, root `r = (1, 1e-4)` and `λ = 1e8`, the raw block `λ·rᵀr`
    /// carries 1e4 onto the null coordinate. Projected through the engine's
    /// primitive, the block is the engine's penalty `diag(1e8, 0)` and a unit step
    /// certifies. The raw block over the same step refuses a Hessian whose rank
    /// cannot change: it sends the data part indefinite and leaves a residual of
    /// 1.4e4 against the engine's penalty.
    #[test]
    fn a_leaking_penalty_root_is_restricted_to_the_penalized_block_2901() {
        let spectrum = [1.0e8 + 1.0, 1.0];
        let hessian = diagonal(&spectrum);
        let engine = diagonal(&[1.0e8, 0.0]);
        let leaking =
            gam_terms::construction::CanonicalPenalty::from_dense_root(array![[1.0, 1.0e-4]], 2);
        let projected = leaking
            .project_out_null_directions(array![[0.0], [1.0]].view())
            .unwrap();
        let bounds_for = |penalty: &gam_terms::construction::CanonicalPenalty| {
            HessianSpectrumBounds::over_reach(
                &hessian,
                &engine,
                [(
                    penalty.col_range.clone(),
                    &penalty.root * 1.0e4,
                )],
                array![1.0].view(),
                array![1.0].view(),
                still_weights(),
            )
            .unwrap()
        };
        let (rank, _) =
            certify_at_identified_rank(&spectrum, 1, &bounds_for(&projected)).unwrap();
        assert_eq!(rank, 2);
        let refusal =
            certify_at_identified_rank(&spectrum, 1, &bounds_for(&leaking)).unwrap_err();
        assert!(
            matches!(
                refusal,
                EstimationError::IdentifiedRankNotLocallyConstant { rank: 2, .. }
            ),
            "{refusal}"
        );
    }

    /// #2901 V22: what the per-coordinate blocks do not reproduce of the engine's
    /// penalty is charged to every eigenvalue. With `H = diag(1, 0.3)`, blocks
    /// `diag(0, 0.2)` and an engine penalty `diag(0, 0.6)`, `R = diag(0, 0.4)`, so a
    /// still step bounds the spectrum by `σ_i ∓ 0.4` and the identified direction
    /// at 0.3 can reach −0.1. The same blocks against the engine penalty they
    /// reproduce certify: the charge, not the spectrum, is what refuses.
    #[test]
    fn an_engine_penalty_the_blocks_do_not_reproduce_is_charged_its_residual_2901() {
        let spectrum = [1.0, 0.3];
        let bounds_for = |engine: &[f64]| {
            HessianSpectrumBounds::over_reach(
                &diagonal(&spectrum),
                &diagonal(engine),
                [(0..2, diagonal_root(&[0.0, 0.2]))],
                array![0.0].view(),
                array![0.0].view(),
                still_weights(),
            )
            .unwrap()
        };
        let (rank, _) = certify_at_identified_rank(&spectrum, 1, &bounds_for(&[0.0, 0.2]))
            .unwrap();
        assert_eq!(rank, 2);
        let charged = bounds_for(&[0.0, 0.6]);
        let charge = 0.6 - 0.2;
        let band = gam_linalg::roundoff::symmetric_spectrum_rounding_band(&charged.upper);
        for (index, &value) in spectrum.iter().enumerate() {
            assert!(
                (charged.lower[index] - (value - charge)).abs() <= band
                    && (charged.upper[index] - (value + charge)).abs() <= band,
                "eigenvalue {index} ({value}) is bounded by [{:.6e}, {:.6e}], not by ±{charge}",
                charged.lower[index],
                charged.upper[index]
            );
        }
        let refusal =
            certify_at_identified_rank(&spectrum, 1, &charged).unwrap_err();
        assert!(
            matches!(
                refusal,
                EstimationError::IdentifiedRankNotLocallyConstant { rank: 2, .. }
            ),
            "{refusal}"
        );
    }

    /// #2901 V22: the certificate charges a step against the engine's own split.
    /// On a fixture with a structural null (first differences on coefficients
    /// 0..12 and second differences on 8..20 leave only the constant), the
    /// engine's `S̃` is exactly zero on the coordinate its null basis spans, and
    /// the blocks projected through its split reproduce `S̃` to rounding. The two
    /// sides are two formations of one exact matrix. The engine takes `S̃ = EᵀE`
    /// from a backward-stable decomposition of the stacked roots, and a Gram of a
    /// factor perturbed by `η` relative is perturbed by `2η + η²`, so `S̃` carries
    /// twice the band `p·ε·‖·‖₂` of a `p`-dimensional decomposition. The block sum
    /// carries its own band. The control is a basis that is not the engine's, the
    /// same basis with its coordinates reversed: `S̃` does not vanish there, and
    /// blocks projected through it miss `S̃` far outside that rounding. An engine
    /// that reorders its split fails here, where the certificate would only charge
    /// the residual and refuse.
    #[test]
    fn the_engines_split_is_where_its_penalty_vanishes_2901() {
        use gam_terms::construction::{
            CanonicalPenalty, PenaltyFrame, stable_reparameterization,
        };
        let p = 20;
        let difference_root = |start: usize, end: usize, stencil: &[f64]| {
            let rows = end - start + 1 - stencil.len();
            let mut root = Array2::<f64>::zeros((rows, p));
            for row in 0..rows {
                for (offset, &weight) in stencil.iter().enumerate() {
                    root[[row, start + row + offset]] = weight;
                }
            }
            CanonicalPenalty::from_dense_root(root, p)
        };
        let canonical = vec![
            difference_root(0, 12, &[-1.0, 1.0]),
            difference_root(8, 20, &[1.0, -2.0, 1.0]),
        ];
        let lambdas = [1.0e6, 3.0];
        let reparam =
            stable_reparameterization(&canonical, &lambdas, p, None, PenaltyFrame::Transformed)
                .unwrap();
        assert_eq!(reparam.null_split().declared_null_dim(), 1);
        let engine = &reparam.s_transformed;
        let engine_band = gam_linalg::roundoff::symmetric_spectrum_rounding_band(
            &descending_spectrum(engine.clone()).unwrap(),
        );
        // The residual's spectral norm, against the rounding both formations carry.
        let residual_for = |penalties: &[CanonicalPenalty]| {
            let mut sum = Array2::<f64>::zeros(engine.dim());
            for (penalty, &lambda) in penalties.iter().zip(lambdas.iter()) {
                sum.slice_mut(s![penalty.col_range.clone(), penalty.col_range.clone()])
                    .scaled_add(lambda, &penalty.root.t().dot(&penalty.root));
            }
            let sum_band = gam_linalg::roundoff::symmetric_spectrum_rounding_band(
                &descending_spectrum(sum.clone()).unwrap(),
            );
            let residual = descending_spectrum(engine - &sum)
                .unwrap()
                .iter()
                .fold(0.0_f64, |acc, value| acc.max(value.abs()));
            (residual, 2.0 * engine_band + sum_band)
        };
        // An orthonormal basis of m columns carries total mass m over its rows; a
        // basis aligned with coordinates puts one unit on each of m rows and only
        // rounding elsewhere, so the rows holding more than half a unit are its
        // coordinates.
        let spanned_coordinates = |basis: &Array2<f64>| -> Vec<usize> {
            (0..basis.nrows())
                .filter(|&row| basis.row(row).dot(&basis.row(row)) > 0.5)
                .collect()
        };
        let null_coordinates = spanned_coordinates(&reparam.u_truncated);
        assert_eq!(null_coordinates.len(), 1, "{}", reparam.u_truncated);
        for &coordinate in &null_coordinates {
            assert!(
                engine
                    .row(coordinate)
                    .iter()
                    .chain(engine.column(coordinate).iter())
                    .all(|&value| value == 0.0),
                "the engine's penalty does not vanish on its null coordinate {coordinate}"
            );
        }
        let applied = reparam.applied_penalties().unwrap();
        let (residual, band) = residual_for(&applied);
        assert!(
            residual <= band,
            "the engine's split: blocks miss S̃ by {residual:.4e}, rounding {band:.4e}"
        );

        let reversed = reparam.u_truncated.slice(s![..;-1, ..]).to_owned();
        let reversed_coordinates = spanned_coordinates(&reversed);
        assert!(
            reversed_coordinates
                .iter()
                .any(|&coordinate| engine.row(coordinate).iter().any(|&value| value != 0.0)),
            "the reversed basis must name a penalized coordinate"
        );
        let misprojected = reparam
            .canonical_transformed
            .iter()
            .map(|penalty| penalty.project_out_null_directions(reversed.view()))
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        let (misprojected_residual, misprojected_band) = residual_for(&misprojected);
        assert!(
            misprojected_residual > misprojected_band,
            "a basis that is not the engine's: blocks miss S̃ by {misprojected_residual:.4e}, \
             rounding {misprojected_band:.4e}"
        );
    }

    /// The bounds hold the spectrum wherever the step reaches: a rotated data
    /// block and two overlapping penalties, re-assembled at every corner of the
    /// step and at interior points, keep each eigenvalue inside
    /// `[σ_i(H₋), σ_i(H₊)]`.
    #[test]
    fn the_bounds_hold_the_spectrum_everywhere_the_step_reaches() {
        let s = 0.5_f64.sqrt();
        let rotation = array![[s, s, 0.0], [-s, s, 0.0], [0.0, 0.0, 1.0]];
        let data = rotation.dot(&diagonal(&[2.0, 0.5, 0.25])).dot(&rotation.t());
        let first = array![[1.0, 0.5, 0.0], [0.5, 1.0, 0.2], [0.0, 0.2, 0.3]];
        let second = rotation.dot(&diagonal(&[0.0, 3.0, 1.0])).dot(&rotation.t());
        let hessian = &data + &first + &second;
        let steps = array![1.3, 0.4];
        let bounds = HessianSpectrumBounds::over_reach(
            &hessian,
            &(&first + &second),
            [(0..3, root_of(&first)), (0..3, root_of(&second))],
            steps.view(),
            steps.view(),
            still_weights(),
        )
        .unwrap();
        let tolerance = 16.0 * f64::EPSILON * bounds.upper[0];
        for (first_step, second_step) in [
            (1.3, 0.4),
            (-1.3, 0.4),
            (1.3, -0.4),
            (-1.3, -0.4),
            (0.7, -0.1),
            (-0.2, 0.3),
        ] {
            let displaced = &data + &(&first * f64::exp(first_step)) + &(&second * f64::exp(second_step));
            let values = descending_spectrum(displaced).unwrap();
            for (index, &value) in values.iter().enumerate() {
                assert!(
                    bounds.lower[index] - tolerance <= value && value <= bounds.upper[index] + tolerance,
                    "eigenvalue {index} at steps ({first_step}, {second_step}) is {value:.6e}, outside \
                     [{:.6e}, {:.6e}]",
                    bounds.lower[index],
                    bounds.upper[index]
                );
            }
        }
    }

    /// A coordinate certified on a rail is certified by its tail, so only the
    /// interior Newton displacement enters the step.
    #[test]
    fn a_railed_coordinate_moves_nothing_in_the_certificate_step() {
        let hessian_rho = array![[2.0, 0.0], [0.0, 1.0e-3]];
        let gradient = array![1.0e-4, 5.0e-2];
        let railed = certificate_newton_displacement(&hessian_rho, &gradient, &[1]).unwrap();
        assert!((railed[0] - 5.0e-5).abs() < 1e-18, "{railed}");
        assert_eq!(railed[1], 0.0);
        let interior = certificate_newton_displacement(&hessian_rho, &gradient, &[]).unwrap();
        assert!((interior[1] - 50.0).abs() < 1e-10, "{interior}");
    }

    /// A row whose curvature weight is negative is charged by its own row mass
    /// `m·|W_i| + ΔW_i`, and voids the penalty-rank floor.
    #[test]
    fn a_negative_weight_row_is_charged_its_own_mass() {
        let weights = array![1.0, -0.5];
        let weight_motion = array![0.1, 0.2];
        let motion =
            HessianSpectrumMotion::over_weights(weights.view(), weight_motion.view(), false, |mass| {
                Ok(Array2::from_diag(mass))
            })
            .unwrap();
        assert_eq!(motion.weight_factors, (0.9, 1.1));
        let rows = motion.nonpositive_rows.as_ref().expect("the negative row carries mass");
        assert_eq!(rows[[0, 0]], 0.0);
        assert!((rows[[1, 1]] - 0.25).abs() < 1e-15);
        assert!(!motion.weights_stay_nonnegative);
    }

    /// The charge of a logit or Poisson row bounds the change of `ln W` at any step
    /// length. At `μ = 1/2` the first-order one is zero, and so it would bound nothing.
    #[test]
    fn an_expected_information_row_is_bounded_at_any_step_length() {
        let logit = |eta: f64| {
            let mu = 1.0 / (1.0 + (-eta).exp());
            (mu * (1.0 - mu), mu * (1.0 - mu) * (1.0 - 2.0 * mu))
        };
        let poisson = |eta: f64| (eta.exp(), eta.exp());
        for eta in [-6.0, -1.0, 0.0, 0.5, 4.0] {
            for step in [-5.0, -2.0, -0.1, 0.1, 2.0, 5.0] {
                for law in [&logit as &dyn Fn(f64) -> (f64, f64), &poisson] {
                    let (weight, derivative) = law(eta);
                    let bound = row_weight_motion(weight, derivative, f64::abs(step), true) / weight;
                    let moved = (law(eta + step).0 / weight).ln().abs();
                    assert!(moved <= bound + 1e-12, "eta {eta}, step {step}: {moved} > {bound}");
                }
            }
        }
        assert_eq!(row_weight_motion(0.25, 0.0, 2.0, false), 0.0);
        assert_eq!(row_weight_motion(0.25, 0.0, 2.0, true), 0.5);
    }

    /// #3113: a logit weight `μ(1 − μ)` can shrink but not pass zero. A step whose
    /// first-order motion is twice the weight leaves the second direction with
    /// `e^{−2}` of its curvature, so the rank stays 2. An observed weight can move that
    /// far, and the same numbers refuse. So does a motion whose `e^m` is finite and
    /// overflows in the product with the weight.
    #[test]
    fn an_expected_information_weight_does_not_pass_zero_3113() {
        let certify = |spectrum: [f64; 2], weight_motion: [f64; 2], expected_information: bool| {
            let motion = HessianSpectrumMotion::over_weights(
                array![spectrum[0], spectrum[1]].view(),
                array![weight_motion[0], weight_motion[1]].view(),
                expected_information,
                |mass| Ok(Array2::from_diag(mass)),
            )
            .unwrap();
            let bounds = HessianSpectrumBounds::over_reach(
                &diagonal(&spectrum),
                &diagonal(&[0.0, 0.0]),
                [(0..2, diagonal_root(&[0.0, 0.0]))],
                array![0.0].view(),
                array![0.0].view(),
                motion,
            )
            .unwrap();
            certify_at_identified_rank(&spectrum, 0, &bounds)
        };
        assert_eq!(certify([1.0, 0.1], [0.5, 0.2], true).unwrap().0, 2);
        for refused in [
            certify([1.0, 0.1], [0.5, 0.2], false),
            certify([1e3, 1e2], [705e3, 705e2], true),
        ] {
            assert!(matches!(
                refused,
                Err(EstimationError::IdentifiedRankNotLocallyConstant { rank: 2, .. })
            ));
        }
    }

    /// #2901 V22: split by sign, a row whose weight is negative is bounded by
    /// `W_i ∓ ΔW_i`, not scaled with the positive rows. With `X = I`,
    /// `W = [1, −0.4]` and a penalty of 0.5 on the second direction, `H =
    /// diag(1, 0.1)` has rank 2. Moving the negative row by 0.1 takes `H'` to
    /// `diag(1, 0)`, rank 1, so the rank is not constant and the certificate must
    /// refuse. The same spectrum with that row still certifies: the charge, not
    /// the spectrum, is what refuses.
    #[test]
    fn a_negative_weight_rows_motion_refuses_the_direction_it_can_empty_2901() {
        let spectrum = [1.0, 0.1];
        let penalty = (0..2, diagonal_root(&[0.0, 0.5]));
        let weights = array![1.0, -0.4];
        let bounds_for = |weight_motion: Array1<f64>| {
            let motion =
                HessianSpectrumMotion::over_weights(weights.view(), weight_motion.view(), false, |mass| {
                    Ok(Array2::from_diag(mass))
                })
                .unwrap();
            HessianSpectrumBounds::over_reach(
                &diagonal(&spectrum),
                &diagonal(&[0.0, 0.5]),
                [penalty.clone()],
                array![0.0].view(),
                array![0.0].view(),
                motion,
            )
            .unwrap()
        };
        let (rank, _) = certify_at_identified_rank(&spectrum, 1, &bounds_for(array![0.0, 0.0]))
            .unwrap();
        assert_eq!(rank, 2);
        let displaced = [1.0, -0.4 - 0.1 + 0.5];
        assert_eq!(DenseSpectralOperator::identified_rank(&displaced, 1), 1);
        let refusal =
            certify_at_identified_rank(&spectrum, 1, &bounds_for(array![0.0, 0.1]))
                .unwrap_err();
        assert!(
            matches!(
                refusal,
                EstimationError::IdentifiedRankNotLocallyConstant { rank: 2, .. }
            ),
            "{refusal}"
        );
    }
}
