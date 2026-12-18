//! Solves with a triangular factor, all through faer's blocked kernel.
//!
//! The factor is a lower triangle `L`, read on and below its diagonal, so an
//! upper factor `R` goes in as `R.t()`. A zero on the diagonal makes the
//! solution non-finite: judging the factor belongs to the code that formed it.
//! Where the factor came from a Cholesky factorization and both solves are
//! wanted, the factorization solves by itself
//! ([`FaerCholeskyFactor`](crate::faer_ndarray::FaerCholeskyFactor)).

use crate::faer_ndarray::{
    FaerArrayView, array1_to_col_matmut, array2_to_matmut, decomposition_parallelism,
};
use faer::MatMut;
use faer::linalg::triangular_solve::{
    solve_lower_triangular_in_place, solve_upper_triangular_in_place,
};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

/// Overwrites `rhs` with `L⁻¹·rhs`.
fn forward(l: ArrayView2<'_, f64>, rhs: MatMut<'_, f64>) {
    let l = FaerArrayView::new(&l);
    solve_lower_triangular_in_place(l.as_ref(), rhs, decomposition_parallelism());
}

/// Overwrites `rhs` with `L⁻ᵀ·rhs`.
fn backward(l: ArrayView2<'_, f64>, rhs: MatMut<'_, f64>) {
    let l = FaerArrayView::new(&l);
    solve_upper_triangular_in_place(l.as_ref().transpose(), rhs, decomposition_parallelism());
}

/// `L⁻¹·b`.
pub fn forward_substitution_lower_vector<'l, 'b>(
    l: impl Into<ArrayView2<'l, f64>>,
    b: impl Into<ArrayView1<'b, f64>>,
) -> Array1<f64> {
    let mut x = b.into().to_owned();
    forward(l.into(), array1_to_col_matmut(&mut x));
    x
}

/// `L⁻¹·B`.
pub fn forward_substitution_lower_matrix<'l, 'b>(
    l: impl Into<ArrayView2<'l, f64>>,
    b: impl Into<ArrayView2<'b, f64>>,
) -> Array2<f64> {
    let mut x = b.into().to_owned();
    forward(l.into(), array2_to_matmut(&mut x));
    x
}

/// `L⁻ᵀ·y`.
pub fn back_substitution_lower_transpose<'l, 'y>(
    l: impl Into<ArrayView2<'l, f64>>,
    y: impl Into<ArrayView1<'y, f64>>,
) -> Array1<f64> {
    let mut x = y.into().to_owned();
    backward(l.into(), array1_to_col_matmut(&mut x));
    x
}

/// `L⁻ᵀ·B`.
pub fn back_substitution_lower_transpose_matrix<'l, 'b>(
    l: impl Into<ArrayView2<'l, f64>>,
    b: impl Into<ArrayView2<'b, f64>>,
) -> Array2<f64> {
    let mut x = b.into().to_owned();
    backward(l.into(), array2_to_matmut(&mut x));
    x
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Axis;

    /// A factor whose upper triangle holds what no solve may read.
    fn factor(p: usize) -> (Array2<f64>, Array2<f64>) {
        let clean = Array2::from_shape_fn((p, p), |(i, j)| match i.cmp(&j) {
            std::cmp::Ordering::Less => 0.0,
            std::cmp::Ordering::Equal => 1.5 + (i as f64).sin(),
            std::cmp::Ordering::Greater => (0.7 * (i * p + j) as f64).cos() / p as f64,
        });
        let stored =
            Array2::from_shape_fn((p, p), |(i, j)| if i < j { f64::NAN } else { clean[[i, j]] });
        (stored, clean)
    }

    /// Both triangles, for one side and for many, by rows and by columns, across the sizes where
    /// the blocked kernel changes its split.
    #[test]
    fn a_solve_leaves_the_right_hand_side_within_rounding() {
        for p in [1, 2, 5, 17, 70] {
            let (stored, clean) = factor(p);
            let truth = Array2::from_shape_fn((p, 3), |(i, j)| (i as f64 - 1.3 * j as f64).cos());
            let near = |got: &Array2<f64>, what: &str| {
                let gap = (got - &truth).iter().fold(0.0_f64, |gap, value| gap.max(value.abs()));
                assert!(gap <= 1.0e-13, "{what} at p={p}: {gap:e}");
            };
            let below = clean.dot(&truth);
            near(&forward_substitution_lower_matrix(&stored, &below), "L⁻¹B");
            near(
                &forward_substitution_lower_matrix(&stored, below.t().to_owned().t()),
                "L⁻¹B stored by columns",
            );
            let above = clean.t().dot(&truth);
            near(&back_substitution_lower_transpose_matrix(&stored, &above), "L⁻ᵀB");
            for (column, truth) in truth.axis_iter(Axis(1)).enumerate() {
                let forward = forward_substitution_lower_vector(&stored, below.column(column));
                let backward = back_substitution_lower_transpose(&stored, above.column(column));
                for solved in [forward, backward] {
                    assert!((solved - &truth).iter().all(|gap| gap.abs() <= 1.0e-13), "p={p}");
                }
            }
        }
    }

    #[test]
    fn a_zero_pivot_and_an_empty_system() {
        let singular = Array2::<f64>::zeros((2, 2));
        for value in back_substitution_lower_transpose(&singular, &Array1::<f64>::zeros(2)) {
            assert!(!value.is_finite());
        }
        let empty = Array2::<f64>::zeros((0, 0));
        assert_eq!(forward_substitution_lower_vector(&empty, &Array1::<f64>::zeros(0)).len(), 0);
        assert_eq!(forward_substitution_lower_matrix(&empty, &Array2::zeros((0, 4))).dim(), (0, 4));
    }
}
