//! The per-row precision metric `W` of a response-geometry fit, which weights the tangent residuals
//! as `rᵀ W r`.
//!
//! Only the symmetric part of `W` enters `rᵀ W r`, and the value is non-negative for every `r`
//! exactly when that part is positive semidefinite. A non-negative diagonal is not enough:
//! `[[1, 2], [2, 1]]` gives `−2` at `(1, −1)`.

use faer::Side;
use gam_linalg::faer_ndarray::FaerEigh;
use ndarray::{Array3, ArrayViewD, IxDyn};

/// One `(dim, dim)` block per row, shape `(n_rows, dim, dim)`, symmetrised and checked.
///
/// `arr` is 1-D `(n_rows,)`, an isotropic scale per row; 2-D `(dim, dim)`, one matrix for all rows;
/// or 3-D `(n_rows, dim, dim)`. A singular semidefinite block is accepted, an indefinite one
/// refused.
pub fn normalize_fisher_rao_blocks(
    arr: ArrayViewD<'_, f64>,
    n_rows: usize,
    dim: usize,
) -> Result<Array3<f64>, String> {
    if !arr.iter().all(|v| v.is_finite()) {
        return Err("fisher_rao_w must contain only finite values".to_string());
    }
    let shape = arr.shape().to_vec();
    let out: Array3<f64> = match arr.ndim() {
        1 => {
            if shape[0] != n_rows {
                return Err(format!(
                    "fisher_rao_w vector must have length {n_rows}; got {}",
                    shape[0]
                ));
            }
            let mut block = Array3::<f64>::zeros((n_rows, dim, dim));
            for row in 0..n_rows {
                let value = arr[IxDyn(&[row])];
                for d in 0..dim {
                    block[[row, d, d]] = value;
                }
            }
            block
        }
        2 => {
            if shape[0] != dim || shape[1] != dim {
                return Err(format!(
                    "fisher_rao_w matrix must have shape ({dim}, {dim}); got ({}, {})",
                    shape[0], shape[1]
                ));
            }
            let mut block = Array3::<f64>::zeros((n_rows, dim, dim));
            for row in 0..n_rows {
                for r in 0..dim {
                    for c in 0..dim {
                        block[[row, r, c]] = arr[IxDyn(&[r, c])];
                    }
                }
            }
            block
        }
        3 => {
            if shape[0] != n_rows || shape[1] != dim || shape[2] != dim {
                return Err(format!(
                    "fisher_rao_w must have shape ({n_rows}, {dim}, {dim}); got ({}, {}, {})",
                    shape[0], shape[1], shape[2]
                ));
            }
            let mut block = Array3::<f64>::zeros((n_rows, dim, dim));
            for row in 0..n_rows {
                for r in 0..dim {
                    for c in 0..dim {
                        block[[row, r, c]] = arr[IxDyn(&[row, r, c])];
                    }
                }
            }
            block
        }
        _ => return Err("fisher_rao_w must be a 1-D, 2-D, or 3-D numeric array".to_string()),
    };
    // `rᵀ W r` sees only `½(W + Wᵀ)`, so that is the metric.
    let mut out = out;
    for row in 0..n_rows {
        for r in 0..dim {
            for c in (r + 1)..dim {
                let average = 0.5 * (out[[row, r, c]] + out[[row, c, r]]);
                out[[row, r, c]] = average;
                out[[row, c, r]] = average;
            }
            if out[[row, r, r]] < 0.0 {
                return Err("fisher_rao_w diagonal entries must be non-negative".to_string());
            }
        }
        validate_block_psd(out.index_axis(ndarray::Axis(0), row), row)?;
    }
    Ok(out)
}

/// Refuse a symmetric block with a negative eigenvalue. One inside the eigensolver's error band
/// `dim·ε·max|λ|` counts as zero.
fn validate_block_psd(block: ndarray::ArrayView2<'_, f64>, row: usize) -> Result<(), String> {
    if block.nrows() == 0 {
        return Ok(());
    }
    let (eigenvalues, _) = block.to_owned().eigh(Side::Lower).map_err(|err| {
        format!("fisher_rao_w row {row} eigendecomposition for definiteness check failed: {err}")
    })?;
    let spectral_scale = eigenvalues
        .iter()
        .fold(0.0_f64, |acc, &value| acc.max(value.abs()));
    let min_eigenvalue = eigenvalues.iter().copied().fold(f64::INFINITY, f64::min);
    let tol = block.nrows() as f64 * f64::EPSILON * spectral_scale;
    if min_eigenvalue < -tol {
        return Err(format!(
            "fisher_rao_w row {row} must be positive semidefinite (a precision metric \
             induces the squared residual rᵀ W r ≥ 0); smallest eigenvalue {min_eigenvalue} \
             is negative"
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    fn block_2x2(values: [[f64; 2]; 2]) -> Array2<f64> {
        let mut block = Array2::<f64>::zeros((2, 2));
        for r in 0..2 {
            for c in 0..2 {
                block[[r, c]] = values[r][c];
            }
        }
        block
    }

    #[test]
    fn psd_singular_block_passes_metric_api() {
        // [[1, 1], [1, 1]] has eigenvalues {0, 2}: PSD but singular. The metric
        // API must accept it (rᵀ W r ≥ 0).
        let block = block_2x2([[1.0, 1.0], [1.0, 1.0]]);
        normalize_fisher_rao_blocks(block.view().into_dyn(), 2, 2)
            .expect("a PSD-singular block must be accepted by the metric API");
    }

    #[test]
    fn isotropic_scale_vector_remains_accepted() {
        // A 1-D isotropic scale becomes diag(value) per row: PSD when non-negative.
        let scales = ndarray::Array1::from(vec![0.5_f64, 2.0, 1.0]);
        let out = normalize_fisher_rao_blocks(scales.view().into_dyn(), 3, 2)
            .expect("non-negative isotropic scales are PSD");
        assert_eq!(out[[1, 0, 0]], 2.0);
        assert_eq!(out[[1, 1, 1]], 2.0);
        assert_eq!(out[[1, 0, 1]], 0.0);
    }

    #[test]
    fn per_row_indefinite_block_is_rejected_with_its_row_index() {
        // A 3-D stack whose second row block is indefinite must be rejected and
        // name that row, confirming the check runs per row block.
        let mut stack = ndarray::Array3::<f64>::zeros((2, 2, 2));
        for row in 0..2 {
            stack[[row, 0, 0]] = 2.0;
            stack[[row, 1, 1]] = 2.0;
        }
        stack[[1, 0, 1]] = 3.0;
        stack[[1, 1, 0]] = 3.0; // eigenvalues {-1, 5}: indefinite.
        let err = normalize_fisher_rao_blocks(stack.view().into_dyn(), 2, 2)
            .expect_err("the indefinite row block must be rejected");
        assert!(err.contains("row 1"), "unexpected error message: {err}");
    }

    #[test]
    fn non_square_dynamic_input_is_still_rejected_by_shape_check() {
        let block = Array2::<f64>::zeros((3, 2));
        let err = normalize_fisher_rao_blocks(block.view().into_dyn(), 4, 2)
            .expect_err("a (3, 2) matrix is not a valid (2, 2) shared block");
        assert!(err.contains("shape"), "unexpected error message: {err}");
    }

    #[test]
    fn small_scale_indefinite_block_is_rejected_at_its_own_scale() {
        // [[1, 2], [2, 1]]·1e-12 has a non-negative diagonal and eigenvalues
        // {3e-12, -1e-12}, so zᵀ W z < 0 at z = (1, -1), in any unit.
        let block = block_2x2([[1.0e-12, 2.0e-12], [2.0e-12, 1.0e-12]]);
        let err = normalize_fisher_rao_blocks(block.view().into_dyn(), 2, 2)
            .expect_err("an indefinite block is indefinite in every unit");
        assert!(
            err.contains("positive semidefinite"),
            "unexpected error message: {err}"
        );
    }

    #[test]
    fn only_the_symmetric_part_of_a_block_is_the_metric() {
        // [[2, 3], [-1, 2]] induces the same rᵀ W r as its symmetric part
        // [[2, 1], [1, 2]] (eigenvalues {1, 3}), and that part is what returns.
        let block = block_2x2([[2.0, 3.0], [-1.0, 2.0]]);
        let out = normalize_fisher_rao_blocks(block.view().into_dyn(), 2, 2)
            .expect("a block whose symmetric part is PSD is a valid metric");
        for row in 0..2 {
            assert_eq!(out[[row, 0, 1]], 1.0);
            assert_eq!(out[[row, 1, 0]], 1.0);
            assert_eq!(out[[row, 0, 0]], 2.0);
            assert_eq!(out[[row, 1, 1]], 2.0);
        }
    }
}
