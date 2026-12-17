//! Numerical test fixtures shared across the workspace.
//!
//! Only tests use anything here, so none of it belongs in a production build.
//! This crate sits directly over `gam-linalg` and is pulled in as a
//! dev-dependency (or through `gam-test-support`), which keeps these helpers
//! out of every production artifact while a crate cross-checking a derivative
//! still avoids dragging the whole model layer into its test build.
//!
//! `gam-linalg`'s own unit tests cannot use this crate: a crate's unit tests
//! compile the crate itself separately, and a fixture built against the normal
//! `gam-linalg` returns types that are not the unit-test build's. The one lock
//! those tests share (`with_global_parallelism_serialized`) therefore stays in
//! `gam-linalg` under `cfg(test)`.
//!
//! [`fd_checker`] carries the central-difference derivative checks: `ndarray`
//! in, `ndarray` out, no model-layer type.
//!
//! [`numeric_derivative`] is the scalar self-certifying oracle `fd_checker`
//! builds on. It lived in the production tree while the outer optimizer ran a
//! finite-difference audit of its own criterion; production now differences
//! nothing (SPEC rule 2, #2901), so its only callers are tests.
//!
//! [`no_densify_design`] wraps a dense array in an operator that panics if any
//! consumer densifies it, turning a lazy-path regression into a test failure.
//!
//! [`dense_to_upper_csc`] builds the upper-triangle CSC storage the
//! `sparse_exact` SPD routines read, for tests that feed them a dense matrix.

pub mod fd_checker;
pub mod numeric_derivative;

/// Assert that a central difference of an array-producing function matches the
/// analytical derivative.
///
/// Expands `approx::assert_abs_diff_eq!` at the call site, so the caller needs
/// `approx` in scope; it deliberately does not force that dependency on this
/// crate's non-test build.
///
/// `#[macro_export]` puts this at the crate root, so the call path is
/// `gam_linalg_test_support::assert_central_difference_array!`. Its only
/// callers are `#[cfg(test)]` code, which is why it lives in this dev-only
/// crate: the #1440 production-FD ban reads a central-difference macro in a
/// production crate as production finite differencing.
#[macro_export]
macro_rules! assert_central_difference_array {
    ($x:expr, $h:expr, |$var:ident| $eval:expr, $analytical:expr, $tol:expr) => {
        let f_plus = {
            let $var = $x + $h;
            $eval
        };
        let f_minus = {
            let $var = $x - $h;
            $eval
        };
        assert_eq!(f_plus.len(), $analytical.len());
        for j in 0..$analytical.len() {
            let fd = (f_plus[j] - f_minus[j]) / (2.0 * $h);
            approx::assert_abs_diff_eq!(fd, $analytical[j], epsilon = $tol);
        }
    };
}

use faer::sparse::{SparseColMat, SymbolicSparseColMat};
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

/// Upper-triangle CSC storage of a dense symmetric matrix, the input shape the
/// `gam_linalg::sparse_exact` SPD routines read. Every entry `a[r, c]` with
/// `r ≤ c` and `|a[r, c]| > 0` is kept, rows ascending within each column: the
/// same storage gam-linalg's crate-private dense→sparse conversion builds at a
/// zero tolerance.
pub fn dense_to_upper_csc(matrix: &Array2<f64>) -> SparseColMat<usize, f64> {
    let (nrows, ncols) = matrix.dim();
    let row_limit = nrows.min(ncols);
    let mut col_ptr = Vec::with_capacity(ncols + 1);
    let mut row_idx = Vec::new();
    let mut values = Vec::new();
    col_ptr.push(0);
    for col in 0..ncols {
        for row in 0..(col + 1).min(row_limit) {
            let value = matrix[[row, col]];
            if value.abs() > 0.0 {
                row_idx.push(row);
                values.push(value);
            }
        }
        col_ptr.push(row_idx.len());
    }
    let symbolic = SymbolicSparseColMat::<usize>::new_checked(nrows, ncols, col_ptr, None, row_idx);
    SparseColMat::<usize, f64>::new(symbolic, values)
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
