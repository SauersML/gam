//! The coefficients that a radial kernel may have beside the free polynomials of its smooth.

use super::*;

/// `points` from the mean of `centers`, where the polynomials of a spline have their origin.
///
/// Far from zero `1` and `x` are nearly parallel, and a shift of a covariate would then change the
/// side conditions, the design and the fit (#1269, #1375). The centers move with the data and are
/// saved with the smooth, so a prediction finds the same origin.
pub(crate) fn from_mean_of(
    centers: ArrayView2<'_, f64>,
    points: ArrayView2<'_, f64>,
) -> Array2<f64> {
    let mut points = points.to_owned();
    for (mut column, centers) in points.columns_mut().into_iter().zip(centers.columns()) {
        let mean = centers.sum() / centers.len().max(1) as f64;
        column.mapv_inplace(|value| value - mean);
    }
    points
}

/// Refuse centers that the polynomials of `order` use up. The coefficients of the kernel
/// are orthogonal to the polynomials at the centers, so with no more centers than
/// polynomials the spline has no function that bends.
pub(crate) fn ensure_centers_beyond_polynomials(
    centers: ArrayView2<'_, f64>,
    order: DuchonNullspaceOrder,
) -> Result<(), BasisError> {
    let (count, dimension) = centers.dim();
    let polynomials = order.polynomials(dimension);
    if count <= polynomials {
        crate::bail_invalid_basis!(
            "a Duchon spline of {dimension} covariates with the null space {order:?} has \
             {polynomials} polynomials and needs more centers than that, got {count}"
        );
    }
    Ok(())
}

/// The frame `Z = null(P(centers)ᵀ)` of a Duchon spline's side conditions: `k` rows and
/// `k − C(d+r, r)` orthonormal columns.
///
/// With `α = Z γ` the coefficients of the kernel fulfil `P(centers)ᵀ α = 0`. The polynomials follow
/// as columns of their own without a penalty (`DuchonKernel::design`), so the spline has `k`
/// columns, as many as centers, whatever polynomials it leaves free.
/// [`SpatialIdentifiability::transform`] then takes out the intercept alone.
///
/// Whoever needs the `Z` of a design has to take it from here. Without the shift to the mean of
/// the centers it would be another basis of the same space, and would not fit the columns of the
/// design.
pub(crate) fn duchon_side_conditions(
    centers: ArrayView2<'_, f64>,
    order: DuchonNullspaceOrder,
) -> Result<Array2<f64>, BasisError> {
    ensure_centers_beyond_polynomials(centers, order)?;
    let centers = from_mean_of(centers, centers);
    kernel_constraint_nullspace_from_matrix(
        polynomial_block_from_order(centers.view(), order).view(),
    )
}

/// The order of the thin plate on `centers` and the frame `Z = null(P(centers)ᵀ)` of its side
/// conditions, where `P` holds the polynomials that order leaves free.
///
/// The order is the one with the most polynomials that the centers determine and that are fewer
/// than the centers ([`ThinPlateOrder`]). It depends on the centers alone, so a saved smooth finds
/// it again.
///
/// The centers are taken from their mean (#1269, #1375). The saved transform `V` of the kernel
/// belongs to that `Z`, and the penalties, the derivatives and the design in chunks come here with
/// the centers as they were saved. A shift or a scale changes the pivots of the QR, which gives
/// another basis `Z·W` of the same space, for which `V` would be wrong.
pub(crate) fn thin_plate_side_conditions(
    centers: ArrayView2<'_, f64>,
) -> Result<(ThinPlateOrder, Array2<f64>), BasisError> {
    let (k, dimension) = centers.dim();
    let centers_centered = from_mean_of(centers, centers);
    let centers = centers_centered.view();
    for order in ThinPlateOrder::candidates(dimension).filter(|order| order.polynomials() < k) {
        let (z, rank) =
            rrqr_nullspace_basis(&order.polynomial_block(centers)).map_err(BasisError::LinalgError)?;
        if rank == order.polynomials() {
            return Ok((order, z));
        }
    }
    crate::bail_invalid_basis!("a thin-plate spline needs at least 2 centers, got {k}")
}

pub(crate) fn matern_identifiability_transform(
    centers: ArrayView2<'_, f64>,
    identifiability: &MaternIdentifiability,
) -> Result<Option<Array2<f64>>, BasisError> {
    let k = centers.nrows();
    match identifiability {
        MaternIdentifiability::None => Ok(None),
        MaternIdentifiability::CenterSumToZero => {
            let q = Array2::<f64>::ones((k, 1));
            Ok(Some(kernel_constraint_nullspace_from_matrix(q.view())?))
        }
        MaternIdentifiability::CenterLinearOrthogonal => {
            let dimension = centers.ncols();
            if k <= dimension + 1 {
                crate::bail_invalid_basis!(
                    "a Matérn smooth of {dimension} covariates without its linear part needs at \
                     least {} centers, got {k}",
                    dimension + 2
                );
            }
            let q = polynomial_block_from_order(centers, DuchonNullspaceOrder::Linear);
            Ok(Some(kernel_constraint_nullspace_from_matrix(q.view())?))
        }
        MaternIdentifiability::FrozenTransform { transform, .. } => {
            if transform.nrows() != k {
                crate::bail_dim_basis!(
                    "frozen Matérn identifiability transform mismatch: centers={k}, transform rows={}",
                    transform.nrows()
                );
            }
            Ok(Some(transform.clone()))
        }
    }
}
