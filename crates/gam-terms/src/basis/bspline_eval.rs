use super::*;

/// Default number of rows in each block the streaming design evaluators
/// materialize at a time when the caller does not supply an explicit chunk
/// size. Bounds the transient working set (one `chunk_rows × p` dense block)
/// while staying large enough to amortize per-chunk kernel-column setup.
pub(crate) const DEFAULT_STREAMING_CHUNK_ROWS: usize = 2048;

/// Marker type for dense basis matrix output.
pub struct Dense;

/// Marker type for sparse basis matrix output.
pub struct Sparse;

/// The storage `create_basis` returns.
pub trait BasisOutputFormat {
    type Output;

    /// The `order`-th derivative of the B-splines at `data`.
    fn bspline(
        data: ArrayView1<f64>,
        knots: ArrayView1<f64>,
        degree: usize,
        order: usize,
    ) -> Result<Self::Output, BasisError>;

    /// The I-splines of `degree` at `data`.
    fn ispline(
        data: ArrayView1<f64>,
        knots: ArrayView1<f64>,
        degree: usize,
    ) -> Result<Self::Output, BasisError>;
}

impl BasisOutputFormat for Dense {
    type Output = Arc<Array2<f64>>;

    fn bspline(
        data: ArrayView1<f64>,
        knots: ArrayView1<f64>,
        degree: usize,
        order: usize,
    ) -> Result<Self::Output, BasisError> {
        Ok(Arc::new(BsplineRows::new(knots, degree, order)?.dense(data)))
    }

    fn ispline(
        data: ArrayView1<f64>,
        knots: ArrayView1<f64>,
        degree: usize,
    ) -> Result<Self::Output, BasisError> {
        Ok(Arc::new(create_ispline_dense(data, knots, degree)?))
    }
}

impl BasisOutputFormat for Sparse {
    type Output = SparseColMat<usize, f64>;

    fn bspline(
        data: ArrayView1<f64>,
        knots: ArrayView1<f64>,
        degree: usize,
        order: usize,
    ) -> Result<Self::Output, BasisError> {
        Ok(BsplineRows::new(knots, degree, order)?.sparse(data))
    }

    fn ispline(
        data: ArrayView1<f64>,
        knots: ArrayView1<f64>,
        degree: usize,
    ) -> Result<Self::Output, BasisError> {
        crate::bail_invalid_basis!(
            "the degree-{degree} I-splines on {} knots have no sparse form at {} points: each is \
             one to the right of its support; use Dense",
            knots.len(),
            data.len()
        );
    }
}

/// Evaluate a spline basis or one of its derivatives.
///
/// `create_basis::<Dense>` returns an `Array2<f64>` and `create_basis::<Sparse>`
/// a `SparseColMat` built without a dense intermediate. The knot vector is
/// either given or generated uniformly, and is returned with the matrix.
///
/// Outside the domain `[t_p, t_K]` B-splines continue linearly when both
/// boundary knots are repeated `p + 1` times and keep their boundary value
/// otherwise; I-splines keep their boundary value.
pub fn create_basis<O: BasisOutputFormat>(
    data: ArrayView1<f64>,
    knot_source: KnotSource<'_>,
    degree: usize,
    options: BasisOptions,
) -> Result<(O::Output, Array1<f64>), BasisError> {
    if degree < 1 {
        return Err(BasisError::InvalidDegree(degree));
    }
    let knot_degree = match options.basis_family {
        BasisFamily::BSpline => degree,
        BasisFamily::ISpline if options.derivative_order != 0 => {
            crate::bail_invalid_basis!(
                "I-spline derivatives are evaluated by create_ispline_derivative_dense"
            );
        }
        BasisFamily::ISpline => degree
            .checked_add(1)
            .ok_or_else(|| BasisError::InvalidInput("I-spline degree overflow".to_string()))?,
    };

    let knotvec: Array1<f64> = match knot_source {
        KnotSource::Provided(view) => view.to_vec().into(),
        KnotSource::Generate {
            data_range,
            num_internal_knots,
        } => {
            if data_range.0 > data_range.1 {
                return Err(BasisError::InvalidRange(data_range.0, data_range.1));
            }
            if data_range.0 == data_range.1 {
                return Err(BasisError::DegenerateRange(num_internal_knots));
            }
            internal::generate_full_knot_vector(data_range, num_internal_knots, knot_degree)?
        }
    };
    validate_knots_for_degree(knotvec.view(), knot_degree)?;
    validate_knot_spans_nondegenerate(knotvec.view(), knot_degree)?;

    let basis = match options.basis_family {
        BasisFamily::BSpline => {
            O::bspline(data, knotvec.view(), degree, options.derivative_order)?
        }
        BasisFamily::ISpline => O::ispline(data, knotvec.view(), degree)?,
    };
    Ok((basis, knotvec))
}

pub(crate) fn validate_knots_for_degree(
    knot_vector: ArrayView1<f64>,
    degree: usize,
) -> Result<(), BasisError> {
    if degree < 1 {
        return Err(BasisError::InvalidDegree(degree));
    }

    let required_knots = 2 * (degree + 1);
    if knot_vector.len() < required_knots {
        return Err(BasisError::InsufficientKnotsForDegree {
            degree,
            required: required_knots,
            provided: knot_vector.len(),
        });
    }

    if knot_vector.iter().any(|&k| !k.is_finite()) {
        return Err(BasisError::InvalidKnotVector(
            "knot vector contains non-finite (NaN or Infinity) values".to_string(),
        ));
    }

    if knot_vector.len() >= 2 {
        for i in 0..(knot_vector.len() - 1) {
            if knot_vector[i] > knot_vector[i + 1] {
                return Err(BasisError::InvalidKnotVector(
                    "knot vector is not non-decreasing".to_string(),
                ));
            }
        }
    }

    Ok(())
}

/// Rejects knot vectors with a basis function of zero support
/// (`t[i+degree+1] == t[i]` for some `i`), whose design column would be zero.
pub(crate) fn validate_knot_spans_nondegenerate(
    knot_vector: ArrayView1<f64>,
    degree: usize,
) -> Result<(), BasisError> {
    if knot_vector.len() <= degree + 1 {
        return Ok(());
    }
    let num_basis = knot_vector.len() - degree - 1;
    for i in 0..num_basis {
        let span = knot_vector[i + degree + 1] - knot_vector[i];
        if span <= 0.0 {
            return Err(BasisError::InvalidKnotVector(format!(
                "basis function {i} has zero support: t[i+degree+1]-t[i]={span:.3e} must be > 0"
            )));
        }
    }
    Ok(())
}
