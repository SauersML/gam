//! The precision `W` of the residuals of a response-geometry fit, which weighs a tangent residual as
//! `rᵀ W r`.
//!
//! Only the symmetric part of `W` enters `rᵀ W r`, and the value is non-negative for every `r`
//! exactly when that part is positive semidefinite. A non-negative diagonal is not enough:
//! `[[1, 2], [2, 1]]` gives `−2` at `(1, −1)`.

use faer::Side;
use gam_linalg::faer_ndarray::FaerEigh;
use gam_linalg::matrix::symmetrize;
use ndarray::{Array2, Array3, ArrayViewD, Axis, Ix3};

/// The symmetric form of each row, `(n_rows, dim, dim)`.
///
/// `forms` is one `(dim, dim)` matrix for all rows, or one per row in `(n_rows, dim, dim)`. A
/// singular semidefinite matrix is accepted, an indefinite one refused.
pub fn residual_forms(
    forms: ArrayViewD<'_, f64>,
    n_rows: usize,
    dim: usize,
) -> Result<Array3<f64>, String> {
    let shared = forms.shape() == [dim, dim];
    if !shared && forms.shape() != [n_rows, dim, dim] {
        return Err(format!(
            "fisher_rao_w must have shape ({dim}, {dim}) or ({n_rows}, {dim}, {dim}); got {:?}",
            forms.shape()
        ));
    }
    let forms = if shared { forms.insert_axis(Axis(0)) } else { forms };
    let mut forms = forms.into_dimensionality::<Ix3>().map_err(|error| error.to_string())?.to_owned();
    for (row, mut form) in forms.outer_iter_mut().enumerate() {
        let symmetric = symmetrize(&form);
        refuse_negative_directions(&symmetric).map_err(|reason| format!("fisher_rao_w row {row} {reason}"))?;
        form.assign(&symmetric);
    }
    Ok(if shared { forms.select(Axis(0), &vec![0; n_rows]) } else { forms })
}

/// An eigenvalue inside the eigensolver's error band `dim·ε·max|λ|` counts as zero.
fn refuse_negative_directions(form: &Array2<f64>) -> Result<(), String> {
    if !form.iter().all(|value| value.is_finite()) {
        return Err("must contain only finite values".to_string());
    }
    if form.diag().iter().any(|&value| value < 0.0) {
        return Err("must have a non-negative diagonal".to_string());
    }
    let eigenvalues = form.eigenvalues(Side::Lower).map_err(|error| format!("has no eigenvalues: {error}"))?;
    let largest = eigenvalues.iter().fold(0.0_f64, |largest, value| largest.max(value.abs()));
    let smallest = eigenvalues.iter().copied().fold(f64::INFINITY, f64::min);
    if smallest < -(form.nrows() as f64 * f64::EPSILON * largest) {
        return Err(format!(
            "must be positive semidefinite, so that no residual has a negative weight rᵀ W r; its \
             smallest eigenvalue is {smallest}"
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn one_matrix_gives_every_row_its_symmetric_part() {
        let forms = residual_forms(array![[2.0, 3.0], [-1.0, 2.0]].view().into_dyn(), 3, 2).unwrap();
        assert_eq!(forms.dim(), (3, 2, 2));
        for form in forms.outer_iter() {
            assert_eq!(form, array![[2.0, 1.0], [1.0, 2.0]]);
        }
        // A direction of weight zero is allowed.
        let singular = array![[1.0, 1.0], [1.0, 1.0]];
        assert!(residual_forms(singular.view().into_dyn(), 1, 2).is_ok());
    }

    /// The diagonal is positive, and one eigenvalue is negative in any unit.
    #[test]
    fn an_indefinite_matrix_is_refused_with_its_row() {
        for unit in [1.0, 1.0e-12] {
            let forms = array![[[2.0, 0.0], [0.0, 2.0]], [[1.0, 2.0], [2.0, 1.0]]] * unit;
            let refusal = residual_forms(forms.view().into_dyn(), 2, 2).unwrap_err();
            assert!(refusal.contains("row 1 must be positive semidefinite"), "{refusal}");
        }
    }

    #[test]
    fn a_matrix_of_another_size_is_refused() {
        let refusal = residual_forms(Array2::zeros((3, 2)).view().into_dyn(), 4, 2).unwrap_err();
        assert!(refusal.contains("shape (2, 2) or (4, 2, 2); got [3, 2]"), "{refusal}");
    }
}
