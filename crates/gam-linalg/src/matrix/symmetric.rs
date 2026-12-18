//! Symmetric-matrix container and `XᵀWX` Gram assembly.

use crate::faer_ndarray::{FaerCholesky, fast_ab, fast_av};
use super::design::DesignMatrix;
use super::gram::filled_sparse_gram;
use super::operator::{FactorizedSystem, LinearOperator};
use super::weights::FiniteSignedWeightsView;
use crate::sparse_exact::{add_symmetric_upper, dense_to_sparse_symmetric_upper};
use ndarray::{Array1, Array2, ArrayBase, Data, Ix2};

/// A unified representation of a symmetric matrix, typically an assembled Hessian.
#[derive(Clone, Debug)]
pub enum SymmetricMatrix {
    Dense(Array2<f64>),
    /// The upper triangle in CSC, rows ascending in every column.
    Sparse(faer::sparse::SparseColMat<usize, f64>),
}

impl SymmetricMatrix {
    pub fn as_dense(&self) -> Option<&Array2<f64>> {
        match self {
            Self::Dense(mat) => Some(mat),
            Self::Sparse(_) => None,
        }
    }

    pub fn as_sparse(&self) -> Option<&faer::sparse::SparseColMat<usize, f64>> {
        match self {
            Self::Sparse(mat) => Some(mat),
            Self::Dense(_) => None,
        }
    }

    pub fn to_dense(&self) -> Array2<f64> {
        match self {
            Self::Dense(mat) => mat.clone(),
            Self::Sparse(mat) => {
                let mut out = Array2::<f64>::zeros((mat.nrows(), mat.ncols()));
                let (symbolic, values) = mat.parts();
                let col_ptr = symbolic.col_ptr();
                let row_idx = symbolic.row_idx();
                for col in 0..mat.ncols() {
                    let start = col_ptr[col];
                    let end = col_ptr[col + 1];
                    for idx in start..end {
                        let row = row_idx[idx];
                        let value = values[idx];
                        out[[row, col]] += value;
                        if row != col {
                            out[[col, row]] += value;
                        }
                    }
                }
                out
            }
        }
    }

    /// Materialize this exact symmetric matrix as a dense `Array2` and validate
    /// that it is suitable for dense linear solves.
    ///
    /// This does not approximate or synthesize missing entries: sparse matrices
    /// are expanded from their stored exact upper-triangular representation, and
    /// dense matrices are cloned as-is. Callers that require explicit Hessians
    /// (for example ALO solve setup) should use this instead of a blind
    /// `to_dense()` so shape and derivative-validity failures are reported at
    /// the export boundary.
    pub fn try_to_dense_exact(&self, context: &str) -> Result<Array2<f64>, String> {
        if self.nrows() != self.ncols() {
            return Err(format!(
                "{context}: exact symmetric matrix must be square, got {}x{}",
                self.nrows(),
                self.ncols()
            ));
        }

        let dense = self.to_dense();
        if dense.iter().any(|v| !v.is_finite()) {
            return Err(format!(
                "{context}: exact dense materialization contains non-finite entries"
            ));
        }
        Ok(dense)
    }

    /// SPD factorization, with one contract for both storages (gam#3696).
    ///
    /// No LDLT/LBLT route and no diagonal jitter is admitted: the matrix must
    /// pass an unperturbed Cholesky factorization whose every pivot clears its
    /// derived roundoff band, whether it is stored dense or sparse. An
    /// indefinite or numerically singular matrix is an error on either
    /// storage, never a silently accepted indefinite factor.
    ///
    /// `assembly` declares how a dense matrix was built, which fixes the
    /// symmetry band [`crate::utils::validate_finite_symmetric_matrix`]
    /// enforces; a sparse matrix stores one triangle and needs no band.
    pub fn factorize(
        &self,
        assembly: crate::roundoff::SymmetricAssembly,
    ) -> Result<Box<dyn FactorizedSystem>, String> {
        match self {
            Self::Dense(matrix) => {
                crate::utils::validate_finite_symmetric_matrix(
                    matrix,
                    assembly,
                    "Dense SymmetricMatrix strict SPD factorization",
                )
                .map_err(|error| error.to_string())?;
                let factor = matrix.cholesky(faer::Side::Lower).map_err(|error| {
                    format!("Dense SymmetricMatrix strict SPD factorization failed: {error}")
                })?;
                // A Cholesky pivot is a dot product followed by a subtraction:
                // at most 2n rounded operations, hence Wilkinson's gamma_(2n).
                // The computed factor's backward error is componentwise,
                // |ΔA| ≤ gamma_(2n)·|L̂||L̂ᵀ| (Higham, Accuracy and Stability of
                // Numerical Algorithms, Thm 10.6), and the j-th diagonal of
                // |L̂||L̂ᵀ| is row j's own A_jj. Pivot j is therefore
                // indistinguishable from zero exactly when L̂_jj² ≤ gamma·A_jj.
                // Grading every pivot against the LARGEST diagonal instead
                // refuses well-posed matrices whose rows differ in scale: one
                // heavily penalized row makes the O(1) pivot of an unpenalized
                // row look like roundoff.
                let gamma = crate::roundoff::accumulation_growth(2 * matrix.nrows());
                if let Some(row) = factor
                    .diag()
                    .iter()
                    .copied()
                    .zip(matrix.diag().iter().copied())
                    .position(|(pivot, own_diagonal)| pivot * pivot <= gamma * own_diagonal)
                {
                    return Err(format!(
                        "Dense SymmetricMatrix strict SPD factorization found Cholesky pivot \
                         {row} inside its derived roundoff band {:e}",
                        gamma * matrix[[row, row]]
                    ));
                }
                Ok(Box::new(factor) as Box<dyn FactorizedSystem>)
            }
            Self::Sparse(matrix) => crate::sparse_exact::factorize_sparse_spd_certified(matrix)
                .map(|factor| Box::new(factor) as Box<dyn FactorizedSystem>)
                .map_err(|error| {
                    format!("Sparse SymmetricMatrix strict SPD factorization failed: {error:?}")
                }),
        }
    }

    pub fn add_dense(&self, other: &Array2<f64>) -> Result<Self, String> {
        if self.nrows() != other.nrows() || self.ncols() != other.ncols() {
            return Err(format!(
                "SymmetricMatrix::add_dense shape mismatch: lhs {}x{}, rhs {}x{}",
                self.nrows(),
                self.ncols(),
                other.nrows(),
                other.ncols()
            ));
        }
        match self {
            Self::Dense(mat) => {
                let mut out = mat.clone();
                out += other;
                Ok(Self::Dense(out))
            }
            Self::Sparse(mat) => {
                let other = dense_to_sparse_symmetric_upper(other);
                Ok(Self::Sparse(add_symmetric_upper(mat, &other)))
            }
        }
    }

    pub fn nrows(&self) -> usize {
        match self {
            Self::Dense(m) => m.nrows(),
            Self::Sparse(m) => m.nrows(),
        }
    }

    pub fn ncols(&self) -> usize {
        match self {
            Self::Dense(m) => m.ncols(),
            Self::Sparse(m) => m.ncols(),
        }
    }

    pub fn dot(&self, rhs: &Array1<f64>) -> Array1<f64> {
        match self {
            Self::Dense(mat) => fast_av(mat, rhs),
            Self::Sparse(mat) => {
                let mut out = Array1::<f64>::zeros(mat.nrows());
                let (symbolic, values) = mat.parts();
                let col_ptr = symbolic.col_ptr();
                let row_idx = symbolic.row_idx();
                for col in 0..mat.ncols() {
                    let rhs_j = rhs[col];
                    let start = col_ptr[col];
                    let end = col_ptr[col + 1];
                    for idx in start..end {
                        let row = row_idx[idx];
                        let value = values[idx];
                        out[row] += value * rhs_j;
                        if row != col {
                            out[col] += value * rhs[row];
                        }
                    }
                }
                out
            }
        }
    }

    /// Exact maximum absolute stored matrix entry.
    ///
    /// Sparse matrices store one triangle of a symmetric matrix, so scanning
    /// their stored values is also the max-entry norm of the full matrix.
    pub fn max_abs_entry(&self) -> f64 {
        match self {
            Self::Dense(matrix) => matrix.iter().copied().map(f64::abs).fold(0.0_f64, f64::max),
            Self::Sparse(matrix) => {
                let (_, values) = matrix.parts();
                values.iter().copied().map(f64::abs).fold(0.0_f64, f64::max)
            }
        }
    }

    /// Multiply on the right by a dense matrix: self * rhs.
    /// Returns a dense Array2.
    pub fn dot_matrix(&self, rhs: &Array2<f64>) -> Array2<f64> {
        match self {
            Self::Dense(mat) => fast_ab(mat, rhs),
            Self::Sparse(mat) => {
                let n = mat.nrows();
                let k = rhs.ncols();
                let mut out = Array2::<f64>::zeros((n, k));
                let (symbolic, values) = mat.parts();
                let col_ptr = symbolic.col_ptr();
                let row_idx = symbolic.row_idx();
                for col in 0..mat.ncols() {
                    let start = col_ptr[col];
                    let end = col_ptr[col + 1];
                    for idx in start..end {
                        let row = row_idx[idx];
                        let value = values[idx];
                        for c in 0..k {
                            out[[row, c]] += value * rhs[[col, c]];
                            if row != col {
                                out[[col, c]] += value * rhs[[row, c]];
                            }
                        }
                    }
                }
                out
            }
        }
    }

    /// Left-multiply by a dense matrix: lhs * self.
    /// Returns a dense Array2.
    pub fn left_dot_matrix(&self, lhs: &Array2<f64>) -> Array2<f64> {
        // (lhs * S)^T = S^T * lhs^T = S * lhs^T  (S is symmetric)
        // So lhs * S = (S * lhs^T)^T
        let lhs_t = lhs.t().to_owned();
        let result_t = self.dot_matrix(&lhs_t);
        result_t.t().to_owned()
    }
}

/// Build `XᵀWX` from a design + signed weights, returning a symmetric matrix.
///
/// This is the observed-Hessian / non-canonical-link route: the input `diag`
/// may contain negative entries when the working curvature is not guaranteed
/// PSD (e.g. binomial + cloglog, Gamma + identity, any IRLS step that uses
/// the true Hessian rather than the Fisher information). Every kernel keeps the
/// sign of the weights.
pub fn xt_diag_x_signed(
    design: &DesignMatrix,
    diag: FiniteSignedWeightsView<'_>,
) -> Result<SymmetricMatrix, String> {
    if design.nrows() != diag.len() {
        return Err(format!(
            "xt_diag_x_signed row mismatch: design has {} rows but diag has {} entries",
            design.nrows(),
            diag.len()
        ));
    }
    let diag = &diag.view().to_owned();
    match design {
        DesignMatrix::Dense(x) => Ok(SymmetricMatrix::Dense(x.diag_xtw_x(diag)?)),
        DesignMatrix::Sparse(xs) => Ok(match filled_sparse_gram(xs, diag) {
            Some(gram) => SymmetricMatrix::Dense(gram),
            None => SymmetricMatrix::Sparse(xs.xt_diag_x_upper(diag)?),
        }),
    }
}

/// Replaces a square matrix by `(M + Mᵀ)/2`, which rounding in the order of its sums left a little
/// asymmetric.
///
/// The result is symmetric to the bit, because the sum of two numbers does not depend on their
/// order, and that is what the strict eigensolvers ask for.
pub fn symmetrize_in_place(matrix: &mut Array2<f64>) {
    let p = matrix.nrows();
    assert_eq!(matrix.ncols(), p, "only a square matrix has a symmetric part");
    for i in 0..p {
        for j in 0..i {
            let v = 0.5 * (matrix[[i, j]] + matrix[[j, i]]);
            matrix[[i, j]] = v;
            matrix[[j, i]] = v;
        }
    }
}

/// `(M + Mᵀ)/2` as a new matrix, see [`symmetrize_in_place`].
pub fn symmetrize<S: Data<Elem = f64>>(matrix: &ArrayBase<S, Ix2>) -> Array2<f64> {
    (matrix + &matrix.t()) * 0.5
}

/// The 2-norm of the skew part `K = (M − Mᵀ)/2` that
/// [`symmetrize_in_place`] is about to throw away.
///
/// # Why this is worth returning rather than discarding (#2748)
///
/// A Hessian is symmetric — Clairaut, for any twice-continuously-differentiable
/// criterion. So for an assembled Hessian the skew part is **exactly zero in
/// exact arithmetic**, whatever the data, the family or the point: whatever
/// survives is assembly error and nothing else. And because `M[i,j]` and
/// `M[j,i]` are separate accumulations of the same mixed partial — different
/// summation orders, different intermediate cancellations, and in an implicit
/// -function assembly different contraction routes through the same inner
/// solve — their difference samples the whole assembly error, not just its
/// last-bit rounding.
///
/// By Weyl, an error `δM` moves every eigenvalue by at most `‖δM‖₂`; the skew
/// part IS the skew part of `δM` (a symmetric matrix has none), so `‖K‖₂` is a
/// **certified lower bound on `‖δM‖₂`** — a measured curvature resolution in
/// the sense of [`crate::curvature_resolution`], obtained for free at a site
/// that was already computing `(M + Mᵀ)/2`.
///
/// `‖K‖₂` is `√(λ_max(KᵀK))`; for a real skew-symmetric `K` that is the largest
/// singular value. Computed here through the symmetric `KᵀK` rather than an
/// SVD because these matrices are the ρ-Hessian's size (the smoothing-parameter
/// count), where the cube is free. `K` is measured in units of its largest entry,
/// whose square may not be representable.
///
/// A matrix that is not square or not finite has no such norm and is refused: a
/// zero would claim that the assembly is exact.
pub fn symmetrization_defect_2norm(
    matrix: &Array2<f64>,
) -> Result<f64, crate::faer_ndarray::FaerLinalgError> {
    use crate::faer_ndarray::{FaerEigh, FaerLinalgError};

    let n = matrix.nrows();
    if matrix.ncols() != n || matrix.iter().any(|value| !value.is_finite()) {
        return Err(FaerLinalgError::FactorizationFailed {
            context: "symmetrization defect of a matrix that is not square or not finite",
        });
    }
    let mut skew = Array2::<f64>::zeros((n, n));
    for i in 0..n {
        for j in 0..i {
            let half_difference = 0.5 * (matrix[[i, j]] - matrix[[j, i]]);
            skew[[i, j]] = half_difference;
            skew[[j, i]] = -half_difference;
        }
    }
    let largest = skew.iter().fold(0.0_f64, |largest, value| largest.max(value.abs()));
    if largest == 0.0 {
        return Ok(0.0);
    }
    skew.mapv_inplace(|value| value / largest);
    // `KᵀK = −K²` is symmetric PSD; its largest eigenvalue is `‖K‖₂²`.
    let (eigenvalues, _) = skew.t().dot(&skew).eigh(faer::Side::Lower)?;
    Ok(largest * eigenvalues.iter().fold(0.0_f64, |norm, &value| norm.max(value)).sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::SparseDesignMatrix;
    use crate::roundoff::{SymmetricAssembly, accumulation_growth};
    use faer::sparse::{SparseColMat, Triplet};
    use ndarray::array;

    fn sparse(x: &Array2<f64>, keep: impl Fn(usize, usize) -> bool) -> SparseColMat<usize, f64> {
        let entries: Vec<_> = x
            .indexed_iter()
            .filter(|&((i, j), &value)| value != 0.0 && keep(i, j))
            .map(|((i, j), &value)| Triplet::new(i, j, value))
            .collect();
        SparseColMat::try_new_from_triplets(x.nrows(), x.ncols(), &entries).expect("entries")
    }

    /// The matrix in full, and sparse as its upper triangle.
    fn stored(matrix: &Array2<f64>) -> [SymmetricMatrix; 2] {
        [
            SymmetricMatrix::Dense(matrix.clone()),
            SymmetricMatrix::Sparse(sparse(matrix, |row, column| row <= column)),
        ]
    }

    /// Both storages factor the definite matrices and no other (#3696).
    #[test]
    fn a_factor_belongs_to_a_definite_matrix() {
        let definite = array![[3.0, 1.0], [1.0, 2.0]];
        // The infinity norms of the matrix and of its inverse are 4 and 4/5.
        let bound = 4.0 * 0.8 * accumulation_growth(8) * 0.4;
        for matrix in stored(&definite) {
            let factor = matrix.factorize(SymmetricAssembly::Mirrored).expect("definite");
            let gap = factor.solve(&array![1.0, 1.0]).expect("solution") - array![0.2, 0.4];
            assert!(gap.iter().all(|gap| gap.abs() <= bound), "{gap}");
        }
        for indefinite in [array![[1.0, 2.0], [2.0, 1.0]], array![[-1.0, 0.0], [0.0, -1.0]]] {
            for matrix in stored(&indefinite) {
                assert!(matrix.factorize(SymmetricAssembly::Mirrored).is_err(), "{indefinite}");
            }
        }
        // A pivot is judged by its own row: beside 1e16, a 1 is not rounding. The second matrix
        // has the null vector (2, −1).
        let scaled = SymmetricMatrix::Dense(array![[1.0e16, 0.0], [0.0, 1.0]]);
        assert!(scaled.factorize(SymmetricAssembly::Mirrored).is_ok());
        let singular = SymmetricMatrix::Dense(array![[1.0, 2.0], [2.0, 4.0]]);
        assert!(singular.factorize(SymmetricAssembly::Mirrored).is_err());
    }

    #[test]
    fn both_storages_hold_the_same_matrix() {
        let full = array![[4.0, 1.0, 0.0], [1.0, 3.0, 0.25], [0.0, 0.25, 2.0]];
        let beside = array![[1.0, -2.0], [0.5, 4.0], [3.0, 0.0]];
        for matrix in stored(&full) {
            assert_eq!((matrix.nrows(), matrix.ncols()), (3, 3));
            assert_eq!(matrix.to_dense(), full);
            assert_eq!(matrix.dot(&array![1.0, 2.0, 3.0]), full.dot(&array![1.0, 2.0, 3.0]));
            assert_eq!(matrix.dot_matrix(&beside), full.dot(&beside));
            assert_eq!(matrix.left_dot_matrix(&beside.t().to_owned()), beside.t().dot(&full));
            assert_eq!(matrix.try_to_dense_exact("test").expect("finite"), full);
        }
        let broken = SymmetricMatrix::Dense(array![[f64::NAN, 0.0], [0.0, 1.0]]);
        assert!(broken.try_to_dense_exact("some matrix").unwrap_err().contains("some matrix"));
    }

    /// `XᵀWX` with weights of both signs, over a dense design and over sparse ones whose Gram
    /// matrix is full and banded. The available memory decides whether a design with a full Gram
    /// matrix is written out first, so the two ways must not differ (#2486). The pattern of a
    /// banded one is kept with the design: an assembly starts from zero all the same.
    #[test]
    fn a_gram_matrix_is_that_of_the_written_out_design() {
        let value = |i: usize, k: usize| ((i % 13) as f64 - 6.0) * 0.5 + k as f64 * 1.7 + 0.25;
        let (n, p) = (900, 40);
        let banded = Array2::from_shape_fn((n, p), |(i, j)| {
            let lane = (j + p - i % p) % p;
            if lane < 3 { value(i, lane) } else { 0.0 }
        });
        let filled = Array2::from_shape_fn((n, 24), |(i, j)| {
            if (i * 7 + j * 5) % 24 < 9 { value(i, j) } else { 0.0 }
        });
        let first = Array1::from_shape_fn(n, |i| ((i % 11) as f64 - 5.0) * 0.37 + 0.05);
        let second = Array1::from_shape_fn(n, |i| 1.5 + (i % 3) as f64 * 0.75);
        for x in [banded, filled] {
            let gram = |weights: &Array1<f64>| {
                x.t().dot(&(&x * &weights.view().insert_axis(ndarray::Axis(1))))
            };
            let all = sparse(&x, |_, _| true);
            let near = |got: &Array2<f64>, want: &Array2<f64>| {
                let largest = want.iter().fold(0.0_f64, |largest, value| largest.max(value.abs()));
                assert!((got - want).iter().all(|gap| gap.abs() <= 1e-12 * largest));
            };
            near(&crate::matrix::gram::streamed_sparse_gram(&all, &first), &gram(&first));
            for design in
                [DesignMatrix::from(x.clone()), DesignMatrix::Sparse(SparseDesignMatrix::new(all))]
            {
                let of = |weights: &Array1<f64>| {
                    let weights = FiniteSignedWeightsView::try_from_array(weights).expect("finite");
                    xt_diag_x_signed(&design, weights).expect("Gram").to_dense()
                };
                let once = of(&first);
                near(&once, &gram(&first));
                assert_eq!(once, once.t());
                near(&of(&second), &gram(&second));
                assert_eq!(of(&first), once);
                let short = array![1.0];
                let short = FiniteSignedWeightsView::try_from_array(&short).expect("finite");
                assert!(xt_diag_x_signed(&design, short).is_err());
            }
        }
    }

    /// The defect is the 2-norm of what the symmetric part leaves out: nothing of a symmetric
    /// matrix, however large, and `d` where one pair of entries differs by `2d`.
    #[test]
    fn the_defect_is_what_the_symmetric_part_leaves_out() {
        let d = 1.25e-9;
        let near = |got: f64, want: f64, scale: f64| {
            assert!((got - want).abs() <= f64::EPSILON * scale, "{got:e} against {want:e}");
        };
        for size in [1.0_f64, 1.0e6] {
            let symmetric = array![[4.0_f64, 1.0, -0.5], [1.0, 3.0, 0.25], [-0.5, 0.25, 2.0]] * size;
            assert_eq!(symmetrization_defect_2norm(&symmetric).unwrap(), 0.0);
            let mut skewed = symmetric.clone();
            skewed[[0, 1]] += d;
            skewed[[1, 0]] -= d;
            near(symmetrization_defect_2norm(&skewed).unwrap(), d, size);
            let left_out = &skewed - &symmetrize(&skewed);
            near(symmetrization_defect_2norm(&left_out).unwrap(), d, size);
        }
        // The square of the first entry overflows and that of the second underflows.
        for size in [1.0e200_f64, 1.0e-200] {
            let skewed = array![[1.0_f64, size], [-size, 1.0]];
            near(symmetrization_defect_2norm(&skewed).unwrap() / size, 1.0, 8.0);
        }
        assert!(symmetrization_defect_2norm(&array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]).is_err());
        assert!(symmetrization_defect_2norm(&array![[1.0, f64::NAN], [0.0, 1.0]]).is_err());
    }
}
