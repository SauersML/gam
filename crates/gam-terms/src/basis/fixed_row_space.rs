//! Taking the span of some columns out of the rows of a design.

use super::*;

/// `P = I − QQᵀ` for the span `Q` of some columns `C`.
///
/// A smooth collection takes the columns of other terms out of a smooth once, at the scales it
/// begins with. When a scale moves, the coefficients stay as they are and the design moves as
/// `P X_ψ T`: a new chart at every `ψ` would make its own motion a part of the derivative.
///
/// `Q` comes from an SVD of `C` with normalized columns, so the size of a column changes neither
/// `P` nor the rank.
#[derive(Debug, Clone)]
pub struct FixedRowSpaceProjector {
    /// `Q`.
    range_basis: Array2<f64>,
    /// `R` with `C·R = Q`: with the columns of `C` normalized, `C = U Σ Vᵀ D`, it is `D⁻¹VΣ⁻¹`.
    constraint_coordinates: Array2<f64>,
}

impl FixedRowSpaceProjector {
    pub fn from_constraint_block(constraint: ArrayView2<'_, f64>) -> Result<Self, BasisError> {
        let (n, q) = constraint.dim();
        if constraint.iter().any(|value| !value.is_finite()) {
            crate::bail_invalid_basis!("a column to project out has a value that is not finite");
        }
        if q == 0 {
            return Ok(Self {
                range_basis: Array2::zeros((n, 0)),
                constraint_coordinates: Array2::zeros((0, 0)),
            });
        }
        let mut normalized = constraint.to_owned();
        let norms = normalized.map_axis(Axis(0), |column| column.dot(&column).sqrt());
        let has_direction = |column: usize| norms[column] > 0.0 && norms[column].is_finite();
        for (index, mut column) in normalized.columns_mut().into_iter().enumerate() {
            if has_direction(index) {
                column /= norms[index];
            }
        }
        let (left, singular, right) =
            gam_linalg::faer_ndarray::FaerSvd::svd(&normalized, true, true)
                .map_err(BasisError::LinalgError)?;
        let (Some(left), Some(right)) = (left, right) else {
            crate::bail_invalid_basis!("the SVD of the columns to project out has no vectors");
        };
        let leading = singular.first().copied().unwrap_or(0.0);
        let cutoff = gam_linalg::roundoff::factor_singular_band(n, q, leading);
        let rank = singular.iter().filter(|&&value| value > cutoff).count();
        Ok(Self {
            range_basis: left.slice(s![.., 0..rank]).to_owned(),
            constraint_coordinates: Array2::from_shape_fn((q, rank), |(column, direction)| {
                if has_direction(column) {
                    right[[direction, column]] / (norms[column] * singular[direction])
                } else {
                    0.0
                }
            }),
        })
    }

    pub fn nrows(&self) -> usize {
        self.range_basis.nrows()
    }

    pub fn rank(&self) -> usize {
        self.range_basis.ncols()
    }

    pub(crate) fn project_vector_owned(&self, mut values: Array1<f64>) -> Array1<f64> {
        assert_eq!(values.len(), self.nrows());
        if self.rank() > 0 {
            let coordinates = self.range_basis.t().dot(&values);
            values -= &self.range_basis.dot(&coordinates);
        }
        values
    }

    pub fn project_matrix_in_place(&self, values: &mut Array2<f64>) -> Result<(), BasisError> {
        if values.nrows() != self.nrows() {
            crate::bail_dim_basis!(
                "the columns to project out have {} rows and the matrix {}",
                self.nrows(),
                values.nrows()
            );
        }
        if self.rank() > 0 {
            let coordinates = fast_atb(&self.range_basis, values);
            *values -= &fast_ab(&self.range_basis, &coordinates);
        }
        Ok(())
    }

    /// Whether the columns of `design` span the whole constraint block.
    ///
    /// Only then may a smooth delete directions of its coefficients in favour of the block: it
    /// loses functions the block keeps. A smooth that merely correlates with the block would
    /// lose functions no other term has (#2747).
    ///
    /// The largest `sin θ` between the two spans decides, the top singular value of
    /// `Q − X(XᵀX)⁻XᵀQ`. The residual is formed row by row, because `1 − cos²θ` cannot resolve a
    /// small angle; the Gram of the residual itself can. A contained constant comes out near `κ·ε`
    /// and a merely correlated one between 0.1 and 1, far on either side of `√ε`.
    pub fn is_spanned_by(&self, design: &DesignMatrix) -> Result<bool, BasisError> {
        if self.rank() == 0 {
            return Ok(true);
        }
        if design.ncols() < self.rank() {
            return Ok(false);
        }
        let (cross, gram) = design_cross_and_gram(design, self.range_basis.view())?;
        let (eigenvalues, eigenvectors) =
            FaerEigh::eigh(&gram, Side::Lower).map_err(BasisError::LinalgError)?;
        let top = eigenvalues.iter().copied().fold(0.0_f64, f64::max);
        let floor = top * design.ncols() as f64 * f64::EPSILON;
        let mut coordinates = fast_atb(&eigenvectors, &cross);
        for (mut row, &value) in coordinates.rows_mut().into_iter().zip(eigenvalues.iter()) {
            row *= if value > floor { 1.0 / value } else { 0.0 };
        }
        let coefficients = fast_ab(&eigenvectors, &coordinates);
        let mut gram = Array2::<f64>::zeros((self.rank(), self.rank()));
        for start in (0..design.nrows()).step_by(DESIGN_CROSS_CHUNK_SIZE) {
            let end = (start + DESIGN_CROSS_CHUNK_SIZE).min(design.nrows());
            let chunk = design
                .try_row_chunk(start..end)
                .map_err(|error| BasisError::InvalidInput(error.to_string()))?;
            let range_rows = self.range_basis.slice(s![start..end, ..]);
            gram += &fast_ata(&(&range_rows - &fast_ab(&chunk, &coefficients)));
        }
        let (sines_squared, _) =
            FaerEigh::eigh(&gram, Side::Lower).map_err(BasisError::LinalgError)?;
        Ok(sines_squared.iter().all(|&value| value <= f64::EPSILON))
    }

    /// `(P_C X)ᵀ(P_C X)`, from residuals formed row by row: where the block is contained,
    /// `XᵀX − XᵀQQᵀX` is a difference of nearly equal numbers.
    pub(crate) fn complement_gram(
        &self,
        design: &DesignMatrix,
    ) -> Result<Array2<f64>, BasisError> {
        let range_cross = design_constraint_cross(design, self.range_basis.view())?;
        let mut gram = Array2::<f64>::zeros((design.ncols(), design.ncols()));
        for start in (0..design.nrows()).step_by(DESIGN_CROSS_CHUNK_SIZE) {
            let end = (start + DESIGN_CROSS_CHUNK_SIZE).min(design.nrows());
            let chunk = design
                .try_row_chunk(start..end)
                .map_err(|error| BasisError::InvalidInput(error.to_string()))?;
            let range_rows = self.range_basis.slice(s![start..end, ..]);
            gram += &fast_ata(&(&chunk - &range_rows.dot(&range_cross.t())));
        }
        Ok(gram)
    }

    /// The `R` with `C·R = Q_C Q_Cᵀ X`, in the columns of the constraint block as it was given,
    /// so that `X − C·R = P_C X`.
    ///
    /// The caller forms `X − C·R` with the function a prediction forms it with, so the design of
    /// the fit and the saved model's rebuild are one computation (#3001).
    pub(crate) fn row_space_correction(
        &self,
        design: &DesignMatrix,
    ) -> Result<Array2<f64>, BasisError> {
        let range_cross = design_constraint_cross(design, self.range_basis.view())?;
        Ok(self.constraint_coordinates.dot(&range_cross.t()))
    }

    /// `D′` and `R′` of the block `D = X − C·R` with `CᵀD = 0`, when `C` moves too. `rest` is `D′`
    /// without the term `C·R′`, and `owed` is `−CᵀD′`, which `CᵀD = 0` gives from `C′` and `D`:
    ///
    /// `D′ = rest − Q(Qᵀrest + Kᵀowed)` and `R′ = K(Qᵀrest + Kᵀowed)` with `C·K = Q`.
    ///
    /// A second derivative has the same form with more products in `rest` and `owed`. The rank of
    /// `C` must not change on the way.
    pub(crate) fn derivative_of_rest(
        &self,
        mut rest: Array2<f64>,
        owed: &Array2<f64>,
    ) -> (Array2<f64>, Array2<f64>) {
        let coordinates =
            fast_atb(&self.range_basis, &rest) + fast_atb(&self.constraint_coordinates, owed);
        rest -= &fast_ab(&self.range_basis, &coordinates);
        (rest, fast_ab(&self.constraint_coordinates, &coordinates))
    }

    /// The rows `rows` of `Q`.
    pub(crate) fn range_rows(&self, rows: std::ops::Range<usize>) -> ArrayView2<'_, f64> {
        self.range_basis.slice(s![rows, ..])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The third column is seven times the first, so the correction in the columns as given has
    /// more than one form. All of them take the same functions out.
    #[test]
    fn the_correction_in_the_given_columns_is_the_projection() {
        let columns =
            Array2::from_shape_fn((5, 3), |(row, column)| [1.0, row as f64 - 2.0, 7.0][column]);
        let design = ndarray::array![[0.3, -1.0], [2.0, 0.5], [-0.7, 3.0], [1.4, -0.2], [4.0, 1.1]];
        let projector =
            FixedRowSpaceProjector::from_constraint_block(columns.view()).expect("a projector");
        assert_eq!(projector.rank(), 2);
        let mut projected = design.clone();
        projector.project_matrix_in_place(&mut projected).expect("a projection");
        let correction = projector.row_space_correction(&DesignMatrix::from(design.clone()));
        let correction = correction.expect("a correction");
        let corrected = &design - &columns.dot(&correction);
        assert!((&corrected - &projected).iter().all(|gap| gap.abs() < 1e-12));
        assert!(columns.t().dot(&corrected).iter().all(|value| value.abs() < 1e-11));
    }
}
