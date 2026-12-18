use super::*;

/// `log|CᵀHC|₊` of the coefficients that no penalty reaches (`SC = 0`), which the criterion of a fit
/// with a learned link takes away from `log|H|`.
///
/// Those coefficients have a flat prior in the units of `η`. A link with a scale of its own lets `η`
/// grow by a factor `c` at the same probabilities, and `½log|H| − ½log|S|₊` then falls by `log c`
/// for each of them, without end. With `½log|CᵀHC|₊` taken away the two sides scale alike.
///
/// Its derivatives are those of `log|H|` read through `F` with `FFᵀ = C(CᵀHC)⁺Cᵀ`. A penalty has no
/// share in them, because it does not reach `C`.
pub struct FreeCurvature {
    logdet: f64,
    forward_error: Option<f64>,
    factor: Array2<f64>,
    cache: ProjectedFactorCache,
}

impl FreeCurvature {
    /// `basis` is `C` with orthonormal columns and `curvature` is `CᵀHC`.
    pub(crate) fn new(basis: &Array2<f64>, curvature: &DenseSpectralOperator) -> Self {
        Self {
            logdet: curvature.logdet(),
            forward_error: curvature.logdet_forward_error(),
            factor: gam_linalg::faer_ndarray::fast_ab(basis, curvature.logdet_gradient_factor()),
            cache: ProjectedFactorCache::default(),
        }
    }

    pub(crate) fn logdet(&self) -> f64 {
        self.logdet
    }

    pub(crate) fn forward_error(&self) -> Option<f64> {
        self.forward_error
    }

    /// `tr(FᵀḢF)`, the determinant's motion along `Ḣ`.
    pub(crate) fn trace(&self, drift: &DriftDerivResult) -> f64 {
        trace_drift_through_factor(drift, &self.factor, &self.cache)
    }

    /// `FᵀḢF`.
    pub(crate) fn projected(&self, drift: &DriftDerivResult) -> Array2<f64> {
        match drift {
            DriftDerivResult::Dense(matrix) => dense_projected_matrix(matrix, &self.factor),
            DriftDerivResult::Operator(operator) => {
                operator.projected_matrix_cached(&self.factor, &self.cache)
            }
        }
    }

    /// `diag(X·FFᵀ·Xᵀ)`.
    pub(crate) fn leverage(&self, x: &DesignMatrix) -> Array1<f64> {
        let mut leverage = Array1::<f64>::zeros(x.nrows());
        for_each_shared_projected_row_chunk(x, &self.factor, Some(&self.cache), |rows, xf| {
            let mut chunk = leverage.slice_mut(ndarray::s![rows]);
            for (value, row) in chunk.iter_mut().zip(xf.rows()) {
                *value = row.dot(&row);
            }
        });
        leverage
    }
}
