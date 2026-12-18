//! The exact invariance a penalized criterion has in its own smoothing parameters, and the subspace
//! a curvature certificate must therefore refuse to judge (#2676).
//!
//! # The invariance
//!
//! Every criterion in this crate depends on the smoothing parameters only through the assembled
//! penalty
//!
//! ```text
//!     P_lambda(beta) = sum_i lambda_i beta' S_i beta.
//! ```
//!
//! If `sum_i w_i S_i = 0`, then `P_{lambda + s w} = P_lambda` for every `s`, and the criterion is
//! exactly constant along that line. It is a property of the penalty map alone, not of the data or
//! the family.
//!
//! Such a `w` is a null vector of the Gram matrix `G_ij = <S_i, S_j>_F`, because
//! `w' G w = ||sum_i w_i S_i||_F^2`. That is the definition and not the algorithm: it carries the
//! defect squared, so an `f64` eigensolver would call every map within `sqrt(eps)` of dependent
//! exactly dependent. `DoubleDouble` is the arithmetic that removes this.
//!
//! # Why the certificate has to know
//!
//! `rho = log lambda` is a nonlinear reparameterisation, so for any smooth `V`
//!
//! ```text
//!     H_rho = diag(lambda) H_lambda diag(lambda) + diag(g_rho),
//! ```
//!
//! where the second term is pure chain rule. With `t = diag(lambda)^{-1} w`, `H_lambda w = 0` gives
//!
//! ```text
//!     t' H_rho t = sum_k (g_rho)_k t_k^2        exactly, at every point.
//! ```
//!
//! Its size is bounded by `sum_k |(g_rho)_k| t_k^2`, the very floor that
//! `crate::estimate::smoothing_correction::invert_identified_rho_hessian` and the `H + diag(|g|)`
//! test in `crate::rho_optimizer::run` compare against. So a direction of this subspace sits on the
//! decision boundary of those tests by identity, and the disagreement between the gradient and the
//! Hessian evaluation would decide its side. A wider floor doesn't help. The subspace is deflated,
//! and the unchanged rule is applied to its complement.
//!
//! # A near-invariance is not one
//!
//! Where `||sum_i w_i S_i||_F = delta` is only small, the criterion carries real curvature of order
//! `delta^2` along the lift, and deflating the direction would hide a measurement. The redundancy
//! of the `geo_disease_*_matern` penalties is of this kind: it vanishes with the length scale and
//! is large at the geometry the fit settles on, so there is nothing to deflate there.
//!
//! # What deflating can't hide
//!
//! - Genuine curvature. On the deflated subspace the curvature is `sum_k g_k t_k^2`, a function of
//!   the gradient, which the outer loop has certified against its own bound.
//! - The curvature of a prior on `rho`. Every prior this crate offers is convex in `rho`, so it
//!   adds something nonnegative, and a refusal there could only come from the rounding.
//!
//! The deflated directions are not claimed to be minima. They are not measurements (#2614).

use gam_terms::construction::CanonicalPenalty;
use ndarray::{Array1, Array2, Axis};

/// The unevaluated sum `hi + lo` with `|lo| <= ulp(hi)/2`: about 32 decimal digits.
///
/// The rank of the penalty map is decided by the defect `delta = min_w ||sum_i w_i A_i||_F / ||w||`,
/// and the Gram matrix has its square: `delta = 1.5e-8` is an eigenvalue of `2.2e-16`. In `f64` every
/// map within that distance of a dependency would read as exactly dependent. It did at a Matérn
/// smooth with a pair defect of `1.238e-8`: the direction was deflated, and the criterion's own
/// curvature along it, `1.170e-8`, was then taken for the error of the assembly (#2676).
///
/// A factorization of the stacked operators has the defects as singular values, but the stack takes
/// `k * block^2` numbers, hundreds of megabytes at a block of a few thousand columns. Twice the
/// precision takes only time: with the Gram matrix and its Cholesky factor good to `eps^2`, a pivot
/// `sqrt(d_j)` is the defect to a relative `eps`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct DoubleDouble {
    hi: f64,
    lo: f64,
}

impl DoubleDouble {
    const ZERO: Self = Self { hi: 0.0, lo: 0.0 };

    fn new(value: f64) -> Self {
        Self {
            hi: value,
            lo: 0.0,
        }
    }

    /// The nearest `f64`. Correct to a rounding of the double-double value.
    fn to_f64(self) -> f64 {
        self.hi + self.lo
    }

    /// Knuth's TwoSum: exact for any two finite `f64`, no ordering assumption.
    fn two_sum(a: f64, b: f64) -> (f64, f64) {
        let sum = a + b;
        let b_virtual = sum - a;
        let a_virtual = sum - b_virtual;
        ((sum), ((a - a_virtual) + (b - b_virtual)))
    }

    /// Dekker's QuickTwoSum: exact when `|a| >= |b|`, which the renormalisation
    /// step below guarantees.
    fn quick_two_sum(a: f64, b: f64) -> (f64, f64) {
        let sum = a + b;
        (sum, b - (sum - a))
    }

    /// Exact product, via one fused multiply-add. `mul_add` rounds ONCE, so
    /// `a*b - p` is representable and is the product's exact residual.
    fn two_product(a: f64, b: f64) -> (f64, f64) {
        let product = a * b;
        (product, a.mul_add(b, -product))
    }

    fn add(self, other: Self) -> Self {
        let (sum, mut error) = Self::two_sum(self.hi, other.hi);
        error += self.lo + other.lo;
        let (hi, lo) = Self::quick_two_sum(sum, error);
        Self { hi, lo }
    }

    fn sub(self, other: Self) -> Self {
        self.add(Self {
            hi: -other.hi,
            lo: -other.lo,
        })
    }

    fn mul(self, other: Self) -> Self {
        let (product, mut error) = Self::two_product(self.hi, other.hi);
        error += self.hi * other.lo + self.lo * other.hi;
        let (hi, lo) = Self::quick_two_sum(product, error);
        Self { hi, lo }
    }

    /// Exact product of two `f64`: rounded first, a term of the Gram matrix would be off by `eps`,
    /// and the decision reads it at `eps^2`.
    fn from_product(a: f64, b: f64) -> Self {
        let (hi, lo) = Self::two_product(a, b);
        Self { hi, lo }
    }

    /// One Newton correction on the `f64` quotient, which doubles its digits.
    fn div(self, other: Self) -> Self {
        let approximate = self.hi / other.hi;
        if !approximate.is_finite() {
            return Self::new(approximate);
        }
        let remainder = self.sub(other.mul(Self::new(approximate)));
        let correction = remainder.hi / other.hi;
        let (hi, lo) = Self::quick_two_sum(approximate, correction);
        Self { hi, lo }
    }

    /// One Newton correction on the `f64` square root, same doubling.
    fn sqrt(self) -> Self {
        if self.hi <= 0.0 {
            return Self::ZERO;
        }
        let approximate = self.hi.sqrt();
        let remainder = self.sub(Self::new(approximate).mul(Self::new(approximate)));
        let correction = remainder.to_f64() / (2.0 * approximate);
        let (hi, lo) = Self::quick_two_sum(approximate, correction);
        Self { hi, lo }
    }

    fn is_finite(self) -> bool {
        self.hi.is_finite() && self.lo.is_finite()
    }
}

/// The exact null space of the penalty map, in `lambda` coordinates, from the penalties alone.
///
/// A penalty counts as dependent where what is left of it, projected off the ones accepted before,
/// is no larger than the rounding of operators of that size.
#[derive(Debug, Clone)]
pub struct PenaltyMapInvariance {
    /// Orthonormal columns spanning `null({A_i})`, shape `k x d`.
    basis: Array2<f64>,
    /// The defect floor the rank boundary was decided at.
    resolution: f64,
}

impl PenaltyMapInvariance {
    /// How many directions leave the criterion constant, whatever the data.
    pub fn dimension(&self) -> usize {
        self.basis.ncols()
    }

    /// The largest defect `min_c ||A_j - sum c_i A_i||_F` that counts as zero, in the operators' own
    /// norm.
    pub fn resolution(&self) -> f64 {
        self.resolution
    }

    /// Build from the canonical penalty bundle.
    ///
    /// The Gram is `G_ij = tr(S_i S_j)`, so `sum_i w_i S_i = 0` is exactly the
    /// quadratic `sum_i lambda_i beta' S_i beta` being invariant along `w`.
    pub fn from_canonical_penalties(
        canonical: &[CanonicalPenalty],
        coefficient_dimension: usize,
    ) -> Result<Self, String> {
        let k = canonical.len();
        if k == 0 {
            return Ok(Self {
                basis: Array2::zeros((0, 0)),
                resolution: 0.0,
            });
        }
        for (index, penalty) in canonical.iter().enumerate() {
            let block_dimension = penalty.col_range.end.saturating_sub(penalty.col_range.start);
            if penalty.col_range.end > coefficient_dimension
                || penalty.local.dim() != (block_dimension, block_dimension)
            {
                return Err(format!(
                    "canonical penalty {index} has range {:?}, local shape {:?}, coefficient \
                     dimension {coefficient_dimension}",
                    penalty.col_range,
                    penalty.local.dim(),
                ));
            }
        }

        // Penalties on disjoint columns have `tr(S_i S_j) = 0`, so the Gram matrix is a positive
        // diagonal and has no null space. That is nearly every fit, and this runs at every
        // certification: `O(k^2)` comparisons here and `O(k^2 * block^2)` products below. A penalty
        // of rank zero would make the diagonal singular, so it takes the long way.
        let norms: Vec<f64> = canonical
            .iter()
            .map(|penalty| penalty.local.iter().map(|value| value * value).sum::<f64>())
            .collect();
        let shares_support = (0..k).any(|i| {
            ((i + 1)..k).any(|j| {
                canonical[i].col_range.start < canonical[j].col_range.end
                    && canonical[j].col_range.start < canonical[i].col_range.end
            })
        });
        if !shares_support && norms.iter().all(|value| *value > 0.0) {
            return Ok(Self {
                basis: Array2::zeros((k, 0)),
                resolution: 0.0,
            });
        }

        // Of the unscaled penalties: positive strengths only scale the columns of the map and leave
        // its rank alone.
        let mut gram = vec![DoubleDouble::ZERO; k * k];
        for i in 0..k {
            for j in i..k {
                let start = canonical[i].col_range.start.max(canonical[j].col_range.start);
                let end = canonical[i].col_range.end.min(canonical[j].col_range.end);
                let mut accumulator = DoubleDouble::ZERO;
                for global_row in start..end {
                    for global_col in start..end {
                        accumulator = accumulator.add(DoubleDouble::from_product(
                            canonical[i].local[[
                                global_row - canonical[i].col_range.start,
                                global_col - canonical[i].col_range.start,
                            ]],
                            canonical[j].local[[
                                global_row - canonical[j].col_range.start,
                                global_col - canonical[j].col_range.start,
                            ]],
                        ));
                    }
                }
                if !accumulator.is_finite() {
                    return Err(format!(
                        "penalty-map Gram entry ({i},{j}) is not finite"
                    ));
                }
                gram[i * k + j] = accumulator;
                gram[j * k + i] = accumulator;
            }
        }

        // The rank boundary, in the units of the defect. `floor(r)` is the size of a residual that
        // `r + 1` operators of this size can produce from the rounding of their own construction.
        // Each is an accumulation over its `m = block^2` entries with error
        // `sqrt(m) * eps * ||A||_F`, and a residual against `r` accepted columns combines `r + 1`
        // independent ones, which add in quadrature.
        let entries = canonical
            .iter()
            .map(|penalty| penalty.local.len())
            .max()
            .unwrap_or(0) as f64;
        // Not at least one: the residual is in the operators' own units, and a floor on the scale
        // would loosen the decision for small ones. A map of zeros has scale zero, no pivot exceeds
        // it, and every direction is null, as it should be.
        let scale = norms
            .iter()
            .fold(0.0_f64, |worst, value| worst.max(value.sqrt()));
        let operator_error = entries.sqrt() * f64::EPSILON * scale;
        let defect_floor = |accepted: usize| operator_error * ((accepted + 1) as f64).sqrt();

        // `G = L L'` with pivoting. The pivot `d[j]` is the squared norm of what is left of `A_j` beside
        // the columns accepted before, so its root is the defect itself.
        let mut lower = vec![DoubleDouble::ZERO; k * k];
        let mut diagonal: Vec<DoubleDouble> = (0..k).map(|i| gram[i * k + i]).collect();
        let mut order: Vec<usize> = (0..k).collect();
        let mut rank = k;
        for step in 0..k {
            let pivot = (step..k).fold(step, |best, index| {
                if diagonal[index].to_f64() > diagonal[best].to_f64() {
                    index
                } else {
                    best
                }
            });
            let residual = diagonal[pivot];
            // A Gram matrix has no negative pivot beyond its rounding: this is a malformed input and
            // says nothing about the rank.
            let floor = defect_floor(step);
            if residual.to_f64() < -(floor * floor) {
                return Err(format!(
                    "penalty-map Gram is not positive semidefinite: pivot {:.3e} at step {step} \
                     is below the negated squared defect floor {:.3e}",
                    residual.to_f64(),
                    -(floor * floor),
                ));
            }
            if !(residual.sqrt().to_f64() > floor) {
                rank = step;
                break;
            }
            order.swap(step, pivot);
            diagonal.swap(step, pivot);
            for column in 0..step {
                lower.swap(step * k + column, pivot * k + column);
            }
            let pivot_root = diagonal[step].sqrt();
            lower[step * k + step] = pivot_root;
            for row in (step + 1)..k {
                let mut accumulated = gram[order[row] * k + order[step]];
                for column in 0..step {
                    accumulated =
                        accumulated.sub(lower[row * k + column].mul(lower[step * k + column]));
                }
                let entry = accumulated.div(pivot_root);
                lower[row * k + step] = entry;
                diagonal[row] = diagonal[row].sub(entry.mul(entry));
            }
        }

        // Column `j` of the permuted stack is `sum_t L[j][t] q_t` in an orthonormal frame, so
        // `sum_j w_j A_j = 0` reads `L[:, 0..rank]' w = 0`. With the leading triangle `L1`, regular by
        // the test above, and the rows `L2` below it, `w1 = -(L1')^{-1} L2' w2` for every `w2`.
        let mut basis = Array2::<f64>::zeros((k, k - rank));
        for (column, free) in (rank..k).enumerate() {
            let mut w = Array1::<f64>::zeros(k);
            w[free] = 1.0;
            // Back-substitute `L1' w1 = -L2' w2` from the bottom row up.
            for row in (0..rank).rev() {
                let mut accumulated = 0.0_f64;
                for index in (row + 1)..k {
                    accumulated += lower[index * k + row].to_f64() * w[index];
                }
                let pivot_root = lower[row * k + row].to_f64();
                w[row] = if pivot_root != 0.0 {
                    -accumulated / pivot_root
                } else {
                    0.0
                };
            }
            for (position, &source) in order.iter().enumerate() {
                basis[[source, column]] = w[position];
            }
        }
        let basis = if basis.ncols() == 0 {
            basis
        } else {
            match orthonormalize_columns(&basis) {
                Some(orthonormal) => orthonormal,
                // The columns are independent by construction. If none is left, the substitution
                // failed, and nothing is certified.
                None => Array2::<f64>::zeros((k, 0)),
            }
        };

        log::trace!(
            "[PENALTY-INVARIANCE] {} of {k} directions leave the penalty unchanged: defects {:?} \
             against {operator_error:.6e}",
            basis.ncols(),
            (0..k).map(|i| diagonal[i].sqrt().to_f64()).collect::<Vec<_>>(),
        );
        Ok(Self {
            basis,
            resolution: operator_error,
        })
    }

    /// The invariance at `lambda` in the coordinates `rho`, or `None` where there is none:
    /// `t = diag(lambda)^{-1} w` is the tangent of the curve in `rho` that the line `lambda + s w`
    /// traces.
    pub(crate) fn directions_at(&self, lambdas: &Array1<f64>) -> Option<Array2<f64>> {
        let positive = lambdas.iter().all(|value| value.is_finite() && *value > 0.0);
        if self.basis.ncols() == 0 || lambdas.len() != self.basis.nrows() || !positive {
            return None;
        }
        let mut lifted = self.basis.clone();
        for (mut row, &lambda) in lifted.rows_mut().into_iter().zip(lambdas) {
            row /= lambda;
        }
        orthonormalize_columns(&lifted)
    }
}

/// Modified Gram-Schmidt with a relative drop tolerance, returning `None` when
/// nothing survives.
///
/// A column is dropped when its residual against the accepted basis is no
/// larger than what the projection arithmetic alone can leave behind. For a
/// column `x` in the span of `k` accepted unit columns of length `n`, one
/// projection forms the `n`-term inner product `qᵀx`, then one product and one
/// subtraction per entry, so by Higham's model (`gam_linalg::roundoff`) it leaves
/// at most `γ_{n+3}·‖x‖₂` behind. Two passes over the `k` columns, and the
/// `n + 1` operations of each of the residual and incoming norms, give the drop
/// tolerance `γ_{2k(n+3)+2(n+1)}` relative to the incoming norm. A residual at
/// or below it is determined entirely by round-off, and keeping it would admit
/// a direction nothing but round-off determined.
pub fn orthonormalize_columns(columns: &Array2<f64>) -> Option<Array2<f64>> {
    let rows = columns.nrows();
    let mut accepted: Vec<Array1<f64>> = Vec::with_capacity(columns.ncols());
    for index in 0..columns.ncols() {
        let mut vector = columns.column(index).to_owned();
        let incoming = vector.dot(&vector).sqrt();
        if !(incoming > 0.0) || !incoming.is_finite() {
            continue;
        }
        // Twice is enough (Kahan-Parlett): one pass can lose orthogonality on a
        // nearly dependent column, two passes recover it or reveal dependence.
        for _ in 0..2 {
            for basis_vector in &accepted {
                let projection = vector.dot(basis_vector);
                vector.scaled_add(-projection, basis_vector);
            }
        }
        let residual = vector.dot(&vector).sqrt();
        let drop_relative = gam_linalg::roundoff::accumulation_growth(
            2 * accepted.len() * (rows + 3) + 2 * (rows + 1),
        );
        if !residual.is_finite() || residual <= drop_relative * incoming {
            continue;
        }
        vector.mapv_inplace(|value| value / residual);
        accepted.push(vector);
    }
    if accepted.is_empty() {
        return None;
    }
    let mut basis = Array2::<f64>::zeros((rows, accepted.len()));
    for (column, vector) in accepted.iter().enumerate() {
        basis.column_mut(column).assign(vector);
    }
    Some(basis)
}

/// Orthonormal basis of the complement of `basis`, whose columns are orthonormal; `None` where nothing
/// is left. `I - Z Z'` has the eigenvalues 0 and 1, and no rounding crosses the cut at one half.
fn complement(basis: &Array2<f64>) -> Option<Array2<f64>> {
    use gam_linalg::faer_ndarray::FaerEigh;
    let mut projector = Array2::<f64>::eye(basis.nrows());
    projector -= &basis.dot(&basis.t());
    gam_linalg::matrix::symmetrize_in_place(&mut projector);
    let (eigenvalues, eigenvectors) = projector.eigh(faer::Side::Lower).ok()?;
    let kept: Vec<usize> = (0..basis.nrows()).filter(|&index| eigenvalues[index] > 0.5).collect();
    let mut rest = Array2::<f64>::zeros((basis.nrows(), kept.len()));
    for (mut column, &source) in rest.columns_mut().into_iter().zip(&kept) {
        column.assign(&eigenvectors.column(source));
    }
    (!kept.is_empty()).then_some(rest)
}

/// Orthonormal basis `Z` of what a curvature certificate may judge: the complement of the axes
/// `excluded` and of the orthonormal columns of `deflate`. `None` where nothing is left. Without a
/// `deflate` it is the axes that are not excluded, and `Z' H Z` is their block of `H` to the bit.
pub(crate) fn judged_subspace_basis(
    dimension: usize,
    excluded: &[usize],
    deflate: Option<&Array2<f64>>,
) -> Option<Array2<f64>> {
    use gam_linalg::faer_ndarray::FaerEigh;
    let (excluded, interior): (Vec<usize>, Vec<usize>) =
        (0..dimension).partition(|index| excluded.contains(index));
    if interior.is_empty() {
        return None;
    }
    let embed = |inner: Array2<f64>| {
        let mut basis = Array2::<f64>::zeros((dimension, inner.ncols()));
        for (row, &target) in inner.rows().into_iter().zip(&interior) {
            basis.row_mut(target).assign(&row);
        }
        basis
    };
    let axes = || embed(Array2::eye(interior.len()));
    let Some(deflate) = deflate.filter(|own| own.nrows() == dimension && own.ncols() > 0) else {
        return Some(axes());
    };
    // The identity `t' H_rho t = sum_k g_k t_k^2` holds for the whole direction `t`. Without its
    // excluded components it is off by `O(||t_excluded|| * ||H||)`, and a direction that lies mostly
    // on an excluded axis would hide real curvature. So only the directions of `span(deflate)`
    // without excluded components go, to the rounding of orthonormal columns, which the Gram matrix
    // of their excluded rows has squared.
    let within = if excluded.is_empty() {
        deflate.clone()
    } else {
        let rows = deflate.select(Axis(0), &excluded);
        let mut gram = rows.t().dot(&rows);
        gam_linalg::matrix::symmetrize_in_place(&mut gram);
        let (eigenvalues, eigenvectors) = gram.eigh(faer::Side::Lower).ok()?;
        let round_off = 64.0 * (dimension as f64) * f64::EPSILON;
        let free: Vec<usize> = (0..deflate.ncols())
            .filter(|&index| eigenvalues[index] <= round_off * round_off)
            .collect();
        deflate.dot(&eigenvectors.select(Axis(1), &free))
    };
    match orthonormalize_columns(&within.select(Axis(0), &interior)) {
        Some(removed) => complement(&removed).map(embed),
        None => Some(axes()),
    }
}

/// Orthonormal basis of the directions that [`judged_subspace_basis`] left out of `basis`. What it was
/// asked to deflate can be more: the excluded axes and a dependence both shrink that.
pub(crate) fn deflated_directions(dimension: usize, basis: &Array2<f64>) -> Option<Array2<f64>> {
    if basis.nrows() != dimension || basis.ncols() >= dimension {
        return None;
    }
    complement(basis)
}

/// A measured lower bound on `‖δH_ρ‖₂`, read off the one identity the penalty map guarantees to be
/// exactly zero (#2748).
///
/// Let `T` have orthonormal columns inside the criterion's certified invariance, lifted to `ρ`.
/// Along any `t` in it the criterion is constant in `λ`, so with `w = diag(λ)t` and
/// `ρ(s) = log(λ + sw)`
///
/// ```text
///     0 = d²/ds² V(ρ(s)) = t' H_ρ t + g_ρ · ρ''(0),   ρ''(0)_k = -t_k²
/// ```
///
/// and with a mixed second difference
///
/// ```text
///     T' H_ρ T  -  T' diag(g_ρ) T  =  0      exactly, at every ρ.
/// ```
///
/// Whatever comes back is error of the (Hessian, gradient) pair as evaluated here. The curvature
/// gate compares a Hessian eigenvalue with a floor built from the gradient, so this inconsistency
/// is its resolution limit. It can be many orders above the eigensolver's backward error.
///
/// Refused when the shapes don't fit or the residual is not finite: a missing measurement must not
/// become a zero, which would claim that the assembly is exact.
pub(crate) fn invariance_residual_2norm(
    hessian_rho: &Array2<f64>,
    outer_gradient: &Array1<f64>,
    directions: &Array2<f64>,
) -> Result<f64, String> {
    use gam_linalg::faer_ndarray::FaerEigh;

    let (n, d) = directions.dim();
    if hessian_rho.dim() != (n, n) || outer_gradient.len() != n {
        return Err(format!(
            "flat directions of {n} coordinates for a rho Hessian {:?} and {} slopes",
            hessian_rho.dim(),
            outer_gradient.len()
        ));
    }
    let mut residual = directions.t().dot(hessian_rho).dot(directions);
    for row in 0..d {
        for col in 0..d {
            let mut chain_rule = 0.0_f64;
            for k in 0..n {
                chain_rule += outer_gradient[k] * directions[[k, row]] * directions[[k, col]];
            }
            residual[[row, col]] -= chain_rule;
        }
    }
    gam_linalg::matrix::symmetrize_in_place(&mut residual);
    let (eigenvalues, _) = residual
        .eigh(faer::Side::Lower)
        .map_err(|error| format!("the residual along the flat directions: {error}"))?;
    Ok(eigenvalues.iter().fold(0.0_f64, |norm, value| norm.max(value.abs())))
}

/// Compress a symmetric matrix onto the judged subspace: `Z' H Z`.
pub(crate) fn compress_to_judged_subspace(matrix: &Array2<f64>, basis: &Array2<f64>) -> Array2<f64> {
    let mut compressed = basis.t().dot(matrix).dot(basis);
    gam_linalg::matrix::symmetrize_in_place(&mut compressed);
    compressed
}

#[cfg(test)]
#[path = "penalty_invariance_tests.rs"]
mod penalty_invariance_tests;
