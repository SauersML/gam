//! Coordinates in which `C + EᵀE` rounds only along the rows of `E`.
//!
//! The rows of `E` are the penalties' roots times the square roots of their strengths, and `C` is
//! all other curvature. The sum rounds at `ε·‖E‖²`, in the directions too that the penalties leave
//! free, and beside a strength of `e³⁷` that is more than most curvatures `C` has. In these
//! coordinates a long row of `E` is long, and rounds, only along its own directions.

use crate::faer_ndarray::{fast_ab, fast_abt, graded_basis};
use crate::matrix::symmetrize;
use ndarray::{Array1, Array2, ArrayView1, Axis};

/// The coordinates `θ` with `β = D⁻¹Qθ`, for an orthogonal `Q`.
pub struct GradedCoordinates {
    /// `D`: a power of two near the root of each coefficient's size in `C`, so that nothing in `θ`
    /// depends on the units of a coefficient.
    pub units: Array1<f64>,
    /// `Qᵀ`.
    pub turn: Array2<f64>,
    /// `QᵀD⁻¹Eᵀ`, a column for each row of `E`, exactly zero past its staircase.
    pub root: Array2<f64>,
}

impl GradedCoordinates {
    /// The coordinates for a `C` with the diagonal `sizes`.
    pub fn new(sizes: ArrayView1<'_, f64>, root: &Array2<f64>) -> Self {
        let units = Array1::from_shape_fn(sizes.len(), |i| {
            let penalty = root.column(i).dot(&root.column(i));
            let size = sizes[i].abs().max(f64::EPSILON * penalty);
            if size > 0.0 { 2.0_f64.powi((0.5 * size.log2()).round() as i32) } else { 1.0 }
        });
        let (turn, root) = graded_basis(&(root / &units));
        Self { units, turn, root }
    }

    /// `D⁻¹CD⁻¹`, exact up to underflow.
    pub fn in_units(&self, curvature: &Array2<f64>) -> Array2<f64> {
        &(curvature / &self.units) / &self.units.view().insert_axis(Axis(1))
    }

    /// `QᵀMQ` for a symmetric `M`.
    pub fn turned(&self, matrix: &Array2<f64>) -> Array2<f64> {
        symmetrize(&fast_abt(&fast_ab(&self.turn, matrix), &self.turn))
    }
}
