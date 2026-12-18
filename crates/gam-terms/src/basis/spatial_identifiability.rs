//! What a smooth of several covariates leaves to the intercept.

use super::*;

impl SpatialIdentifiability {
    /// The frame of the coefficients a design of `columns` columns keeps, `None` if it keeps all.
    /// `beside_intercept` makes the frame whose functions average to zero over the rows.
    ///
    /// Only the constant goes here. The kernel is already free of the other polynomials
    /// (`kernel_constraint_nullspace`), which are columns of their own. Two smooths that hold the
    /// same functions, such as one in the marginal and one in the slope formula, are told apart by
    /// the audit of the whole model (`audit_identifiability`).
    pub(crate) fn transform(
        &self,
        columns: usize,
        label: &str,
        beside_intercept: impl FnOnce() -> Result<Array2<f64>, BasisError>,
    ) -> Result<Option<Array2<f64>>, BasisError> {
        match self {
            Self::None => Ok(None),
            Self::OrthogonalToParametric => beside_intercept().map(Some),
            Self::FrozenTransform { transform } => {
                if transform.nrows() != columns {
                    crate::bail_dim_basis!(
                        "frozen {label} identifiability transform mismatch: rows={}, expected {columns}",
                        transform.nrows()
                    );
                }
                Ok(Some(transform.clone()))
            }
        }
    }
}

/// The frame of a stored design's functions that average to zero over the rows.
pub(crate) fn frame_beside_intercept(design: &DesignMatrix) -> Result<Array2<f64>, BasisError> {
    orthogonality_transform_for_design(design, Array2::<f64>::ones((design.nrows(), 1)).view())
}
