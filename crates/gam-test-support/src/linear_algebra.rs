//! Designs, penalties and sparse matrices with a known property.

use faer::sparse::{SparseColMat, Triplet};
use gam_linalg::matrix::{DenseDesignMatrix, DenseDesignOperator, DesignMatrix, LinearOperator};
use gam_runtime::resource::MatrixMaterializationError;
use ndarray::{Array1, Array2, Axis, s};
use std::ops::Range;
use std::sync::Arc;

/// A dense-backed [`LinearOperator`] that refuses to materialize itself.
///
/// It services every operator-aware code path (`apply`, `apply_transpose`,
/// `row_chunk_into`, `diag_xtw_x`) but panics from [`to_dense`](DenseDesignOperator::to_dense).
/// Wrapping a design in this fixture turns "a code path densified when it should
/// have stayed lazy" — the regression we guard against — into a hard test
/// failure instead of a silent, slow correctness-preserving fallback.
#[derive(Clone)]
struct NoDensifyOperator {
    dense: Array2<f64>,
}

impl LinearOperator for NoDensifyOperator {
    fn nrows(&self) -> usize {
        self.dense.nrows()
    }

    fn ncols(&self) -> usize {
        self.dense.ncols()
    }

    fn apply(&self, vector: &Array1<f64>) -> Array1<f64> {
        self.dense.dot(vector)
    }

    fn apply_transpose(&self, vector: &Array1<f64>) -> Array1<f64> {
        self.dense.t().dot(vector)
    }

    fn diag_xtw_x(&self, weights: &Array1<f64>) -> Result<Array2<f64>, String> {
        if weights.len() != self.nrows() {
            return Err(format!(
                "NoDensifyOperator weight length mismatch: weights={}, nrows={}",
                weights.len(),
                self.nrows()
            ));
        }
        let weighted = &self.dense * &weights.view().insert_axis(Axis(1));
        Ok(self.dense.t().dot(&weighted))
    }
}

impl DenseDesignOperator for NoDensifyOperator {
    fn row_chunk_into(
        &self,
        rows: Range<usize>,
        mut out: ndarray::ArrayViewMut2<'_, f64>,
    ) -> Result<(), MatrixMaterializationError> {
        out.assign(&self.dense.slice(s![rows, ..]));
        Ok(())
    }

    fn to_dense(&self) -> Array2<f64> {
        // `NoDensifyOperator` is a test fixture asserting that
        // operator-aware code paths never densify.
        // SAFETY: a call here means a code path under test bypassed
        // `row_chunk_into` and tried to materialize — the regression
        // this fixture is designed to catch.
        panic!("NoDensifyOperator must stay lazy")
    }
}

/// Build an operator-backed [`DesignMatrix`] from a dense array that will panic
/// if any consumer tries to densify it. See `NoDensifyOperator`.
pub fn no_densify_design(dense: Array2<f64>) -> DesignMatrix {
    DesignMatrix::from(DenseDesignMatrix::from(Arc::new(NoDensifyOperator {
        dense,
    })))
}

/// The upper triangle of a symmetric matrix without its zeros, as the factorizations of
/// `gam_linalg::sparse_exact` read it.
pub fn dense_to_upper_csc(matrix: &Array2<f64>) -> SparseColMat<usize, f64> {
    let entries: Vec<_> = matrix
        .indexed_iter()
        .filter(|&((row, column), &value)| row <= column && value != 0.0)
        .map(|((row, column), &value)| Triplet::new(row, column, value))
        .collect();
    SparseColMat::try_new_from_triplets(matrix.nrows(), matrix.ncols(), &entries)
        .expect("a sparse matrix")
}

/// Integer-grid coefficient-difference Gram `DᵀD`, with `D` the `order`-th
/// forward difference of a length-`num_coefficients` sequence.
///
/// A synthetic positive-semidefinite fixture with a known `order`-dimensional
/// null space (the polynomials of degree `< order` in the index). It penalizes
/// the coefficient sequence, not a represented function, so production builds
/// no penalty this way (SPEC: penalties go on the function); tests use it as a
/// stand-in penalty block or as the discriminator a function-space Gram must
/// differ from.
pub fn coefficient_difference_penalty(num_coefficients: usize, order: usize) -> Array2<f64> {
    assert!(
        0 < order && order < num_coefficients,
        "difference order {order} must lie in 1..{num_coefficients}"
    );
    let mut d = Array2::<f64>::eye(num_coefficients);
    for _ in 0..order {
        d = &d.slice(s![1.., ..]) - &d.slice(s![..-1, ..]);
    }
    d.t().dot(&d)
}

#[cfg(test)]
mod tests {
    use super::coefficient_difference_penalty;
    use ndarray::array;

    #[test]
    fn coefficient_difference_penalty_matches_closed_form_second_difference_gram() {
        // D₂ for n = 5 is the 3×5 band [1, -2, 1]; DᵀD is the pentadiagonal below.
        let expected = array![
            [1., -2., 1., 0., 0.],
            [-2., 5., -4., 1., 0.],
            [1., -4., 6., -4., 1.],
            [0., 1., -4., 5., -2.],
            [0., 0., 1., -2., 1.]
        ];
        assert_eq!(coefficient_difference_penalty(5, 2), expected);
    }
}
