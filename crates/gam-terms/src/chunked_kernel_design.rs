//! Spatial-kernel design operators for basis construction.

use faer::{Accum, Par};
use gam_linalg::faer_ndarray::{fast_atv, fast_av, stream_weighted_crossprod_into};
use gam_linalg::matrix::{DenseDesignOperator, FiniteSignedWeightsView, LinearOperator};
use gam_problem::Gauge;
use gam_runtime::resource::{MaterializationPolicy, MatrixMaterializationError};
use ndarray::{Array1, Array2, ArrayViewMut2, Axis, s};
use rayon::iter::{IndexedParallelIterator, IntoParallelIterator, ParallelIterator};
use rayon::slice::ParallelSliceMut;
use std::ops::Range;
use std::sync::Arc;

const KERNEL_OPERATOR_ROW_CHUNK_SIZE: usize = 2048;

pub(crate) trait SpatialKernelEvaluator: Send + Sync + 'static {
    fn eval(&self, x: &[f64], c: &[f64]) -> f64;
}

impl<F> SpatialKernelEvaluator for F
where
    F: Fn(&[f64], &[f64]) -> f64 + Send + Sync + 'static,
{
    fn eval(&self, x: &[f64], c: &[f64]) -> f64 {
        self(x, c)
    }
}

impl<F> SpatialKernelEvaluator for Arc<F>
where
    F: Fn(&[f64], &[f64]) -> f64 + Send + Sync + 'static + ?Sized,
{
    fn eval(&self, x: &[f64], c: &[f64]) -> f64 {
        self.as_ref()(x, c)
    }
}

impl SpatialKernelEvaluator for Arc<dyn SpatialKernelEvaluator> {
    fn eval(&self, x: &[f64], c: &[f64]) -> f64 {
        self.as_ref().eval(x, c)
    }
}

/// The design `[K·Z | P]` of a spatial smooth that is too large to store: rows of the
/// kernel `K(data[i], centers[j])` are evaluated a chunk at a time, so it needs memory for
/// one chunk and not for all rows. `Z` is the optional gauge of the kernel coefficients and
/// `P` the optional polynomial columns.
pub(crate) struct ChunkedKernelDesignOperator<K: SpatialKernelEvaluator> {
    data: Arc<Array2<f64>>,
    centers: Arc<Array2<f64>>,
    kernel: K,
    kernel_gauge: Option<Arc<Gauge>>,
    poly_basis: Option<Arc<Array2<f64>>>,
    /// Columns of `K·Z`.
    kernel_cols: usize,
    /// The policy that chose streaming. Wrappers pass it on, so that no later caller stores
    /// the whole design after all.
    materialization_policy: MaterializationPolicy,
}

/// The same matrix with its rows contiguous.
fn row_major(matrix: Arc<Array2<f64>>) -> Arc<Array2<f64>> {
    if matrix.is_standard_layout() {
        matrix
    } else {
        Arc::new(matrix.as_standard_layout().into_owned())
    }
}

impl<K: SpatialKernelEvaluator> ChunkedKernelDesignOperator<K> {
    pub fn new(
        data: Arc<Array2<f64>>,
        centers: Arc<Array2<f64>>,
        kernel: K,
        kernel_gauge: Option<Arc<Gauge>>,
        poly_basis: Option<Arc<Array2<f64>>>,
        materialization_policy: MaterializationPolicy,
    ) -> Result<Self, String> {
        let n = data.nrows();
        let k = centers.nrows();
        if data.ncols() != centers.ncols() {
            return Err(format!(
                "ChunkedKernelDesignOperator: data dim {} != centers dim {}",
                data.ncols(),
                centers.ncols(),
            ));
        }
        if let Some(gauge) = kernel_gauge.as_ref()
            && gauge.raw_total() != k
        {
            return Err(format!(
                "ChunkedKernelDesignOperator: kernel gauge raw width {} != centers rows {}",
                gauge.raw_total(),
                k,
            ));
        }
        if let Some(poly) = poly_basis.as_ref()
            && poly.nrows() != n
        {
            return Err(format!(
                "ChunkedKernelDesignOperator: poly_basis rows {} != data rows {}",
                poly.nrows(),
                n,
            ));
        }
        Ok(Self {
            kernel_cols: kernel_gauge.as_ref().map_or(k, |gauge| gauge.reduced_total()),
            data: row_major(data),
            centers: row_major(centers),
            kernel,
            kernel_gauge,
            poly_basis,
            materialization_policy,
        })
    }

    /// Row `row` of the data and every center, as slices of coordinates.
    fn row_and_centers(&self, row: usize) -> (&[f64], std::slice::ChunksExact<'_, f64>) {
        let dim = self.data.ncols();
        let data = self
            .data
            .as_slice()
            .expect("ChunkedKernelDesignOperator stores standard-layout data");
        let centers = self
            .centers
            .as_slice()
            .expect("ChunkedKernelDesignOperator stores standard-layout centers");
        (&data[row * dim..(row + 1) * dim], centers.chunks_exact(dim))
    }

    /// The kernel values `K(x_i, c_j)` for a range of rows, one column per center,
    /// before the coefficient gauge.
    ///
    /// This is not a matrix Kronecker product. The center rows are coordinate
    /// arguments to `kernel.eval(data_row, center_row)`.
    fn kernel_values(&self, rows: Range<usize>) -> Array2<f64> {
        let centers = self.centers.nrows();
        let mut values = vec![0.0_f64; rows.len() * centers];
        values
            .par_chunks_mut(centers)
            .enumerate()
            .for_each(|(local, out)| {
                let (x, centers) = self.row_and_centers(rows.start + local);
                for (value, center) in out.iter_mut().zip(centers) {
                    *value = self.kernel.eval(x, center);
                }
            });
        Array2::from_shape_vec((rows.len(), centers), values)
            .expect("kernel chunk shape should match generated values")
    }

    /// Write the rows `[K·Z | poly]` of `rows` into `out`, chunks in parallel.
    fn write_rows(&self, rows: Range<usize>, mut out: ArrayViewMut2<'_, f64>) {
        let kernel_cols = self.kernel_cols;
        out.axis_chunks_iter_mut(Axis(0), KERNEL_OPERATOR_ROW_CHUNK_SIZE)
            .into_par_iter()
            .enumerate()
            .for_each(|(index, mut out)| {
                let start = rows.start + index * KERNEL_OPERATOR_ROW_CHUNK_SIZE;
                let end = start + out.nrows();
                let values = self.kernel_values(start..end);
                let kernel = match &self.kernel_gauge {
                    Some(gauge) => gauge.restrict_design_owned(values),
                    None => values,
                };
                out.slice_mut(s![.., ..kernel_cols]).assign(&kernel);
                if let Some(poly) = &self.poly_basis {
                    out.slice_mut(s![.., kernel_cols..])
                        .assign(&poly.slice(s![start..end, ..]));
                }
            });
    }

    /// The rows `rows` of the design.
    pub(crate) fn row_chunk_combined(&self, rows: Range<usize>) -> Array2<f64> {
        let mut out = Array2::<f64>::zeros((rows.len(), self.ncols()));
        self.write_rows(rows, out.view_mut());
        out
    }

    fn row_chunks(&self) -> Vec<Range<usize>> {
        let n = self.data.nrows();
        (0..n)
            .step_by(KERNEL_OPERATOR_ROW_CHUNK_SIZE)
            .map(|start| start..(start + KERNEL_OPERATOR_ROW_CHUNK_SIZE).min(n))
            .collect()
    }
}

impl<K: SpatialKernelEvaluator> LinearOperator for ChunkedKernelDesignOperator<K> {
    fn nrows(&self) -> usize {
        self.data.nrows()
    }
    fn ncols(&self) -> usize {
        self.kernel_cols + self.poly_basis.as_ref().map_or(0, |poly| poly.ncols())
    }
    /// `K·(Z·v) + poly·w`: the chart is applied to the coefficients once, not to
    /// every row of the kernel.
    fn apply(&self, vector: &Array1<f64>) -> Array1<f64> {
        let (reduced, poly_coefficients) = vector.view().split_at(Axis(0), self.kernel_cols);
        let raw: Vec<f64> = match &self.kernel_gauge {
            Some(gauge) => fast_av(&gauge.t_full, &reduced).to_vec(),
            None => reduced.to_vec(),
        };
        let mut result: Array1<f64> = (0..self.nrows())
            .into_par_iter()
            .map(|row| {
                let (x, centers) = self.row_and_centers(row);
                centers
                    .zip(&raw)
                    .map(|(center, coefficient)| self.kernel.eval(x, center) * coefficient)
                    .sum::<f64>()
            })
            .collect::<Vec<f64>>()
            .into();
        if let Some(poly) = &self.poly_basis {
            result += &fast_av(poly, &poly_coefficients);
        }
        result
    }
    /// `[Zᵀ·(Kᵀv) | polyᵀv]`, the chart applied once to the accumulated `Kᵀv`.
    fn apply_transpose(&self, vector: &Array1<f64>) -> Array1<f64> {
        let mut raw = Array1::<f64>::zeros(self.centers.nrows());
        for rows in self.row_chunks() {
            raw += &fast_atv(&self.kernel_values(rows.clone()), &vector.slice(s![rows]));
        }
        let mut result = Array1::<f64>::zeros(self.ncols());
        let (mut kernel, mut poly_part) =
            result.view_mut().split_at(Axis(0), self.kernel_cols);
        match &self.kernel_gauge {
            Some(gauge) => kernel.assign(&fast_atv(&gauge.t_full, &raw)),
            None => kernel.assign(&raw),
        }
        if let Some(poly) = &self.poly_basis {
            poly_part.assign(&fast_atv(poly, vector));
        }
        result
    }
    fn diag_xtw_x(&self, weights: &Array1<f64>) -> Result<Array2<f64>, String> {
        if weights.len() != self.nrows() {
            return Err(format!(
                "ChunkedSpatialKernelDesign::diag_xtw_x weight length mismatch: weights={}, nrows={}",
                weights.len(),
                self.nrows()
            ));
        }
        FiniteSignedWeightsView::try_from_array(weights)
            .map_err(|reason| format!("ChunkedSpatialKernelDesign::diag_xtw_x: {reason}"))?;
        let zeros = || Array2::<f64>::zeros((self.ncols(), self.ncols()));
        let chunks = self.row_chunks();
        // The sum over the chunks is a fixed tree, so its rounding does not depend on the
        // number of threads (#2228).
        let gram = gam_linalg::pairwise_reduce::par_deterministic_block_fold_by_work(
            chunks.len(),
            KERNEL_OPERATOR_ROW_CHUNK_SIZE,
            |block: Range<usize>| {
                let mut sum = zeros();
                for rows in &chunks[block] {
                    stream_weighted_crossprod_into(
                        &self.row_chunk_combined(rows.clone()),
                        &weights.slice(s![rows.clone()]),
                        &mut sum,
                        Accum::Add,
                        Par::Seq,
                    );
                }
                sum
            },
            |a, b| a + b,
        );
        Ok(gram.unwrap_or_else(zeros))
    }
}

impl<K: SpatialKernelEvaluator> DenseDesignOperator for ChunkedKernelDesignOperator<K> {
    /// A chunked kernel design never exposes an implicit full-design cache.
    /// Callers that explicitly accept densification must go through the
    /// governed `DenseDesignMatrix` materialization APIs.
    fn as_dense_ref(&self) -> Option<&Array2<f64>> {
        None
    }

    fn materialization_policy(&self) -> Option<MaterializationPolicy> {
        Some(self.materialization_policy.clone())
    }

    fn row_chunk_into(
        &self,
        rows: Range<usize>,
        out: ArrayViewMut2<'_, f64>,
    ) -> Result<(), MatrixMaterializationError> {
        if out.nrows() != rows.end - rows.start || out.ncols() != self.ncols() {
            return Err(MatrixMaterializationError::MissingRowChunk {
                context: "ChunkedKernelDesignOperator::row_chunk_into shape mismatch",
            });
        }
        self.write_rows(rows, out);
        Ok(())
    }

    fn to_dense(&self) -> Array2<f64> {
        self.row_chunk_combined(0..self.nrows())
    }
}

#[cfg(test)]
mod chunked_kernel_operator_tests {
    use super::*;
    use gam_linalg::matrix::DenseDesignMatrix;
    use ndarray::{Array1, Array2, array};
    use std::sync::Arc;

    fn strict_materialization_policy() -> MaterializationPolicy {
        gam_runtime::resource::ResourcePolicy::analytic_operator_required().material_policy()
    }

    #[test]
    fn chunked_kernel_operator_uses_center_rows_for_column_count() {
        let data = Arc::new(array![[0.0, 1.0], [1.0, 0.5]]);
        let centers = Arc::new(array![[0.0, 0.0], [1.0, 1.0], [2.0, -1.0]]);
        let kernel =
            |x: &[f64], c: &[f64]| x.iter().zip(c.iter()).map(|(xi, ci)| xi * ci).sum::<f64>();
        let operator = ChunkedKernelDesignOperator::new(
            data,
            centers,
            kernel,
            None,
            None,
            strict_materialization_policy(),
        )
        .expect("chunked kernel operator");

        assert_eq!(operator.ncols(), 3);
        let chunk = operator.row_chunk_combined(0..2);
        assert_eq!(chunk.dim(), (2, 3));
    }

    #[test]
    fn chunked_kernel_operator_rejects_incompatible_optional_shapes() {
        let data = Arc::new(array![[0.0, 1.0], [1.0, 0.5]]);
        let centers = Arc::new(array![[0.0, 0.0], [1.0, 1.0], [2.0, -1.0]]);
        let kernel = |_: &[f64], _: &[f64]| 0.0;
        let bad_gauge = Arc::new(gam_problem::Gauge::from_block_transforms(&[
            Array2::<f64>::zeros((2, 1)),
        ]));
        let bad_poly = Arc::new(Array2::<f64>::zeros((3, 1)));

        let gauge_err = match ChunkedKernelDesignOperator::new(
            data.clone(),
            centers.clone(),
            kernel,
            Some(bad_gauge),
            None,
            strict_materialization_policy(),
        ) {
            // SAFETY: test asserting validation rejects mismatched gauge raw width; Ok means the validator regressed.
            Ok(_) => panic!("gauge raw width should match centers rows"),
            Err(err) => err,
        };
        assert!(gauge_err.contains("kernel gauge raw width 2 != centers rows 3"));

        let poly_err = match ChunkedKernelDesignOperator::new(
            data,
            centers,
            kernel,
            None,
            Some(bad_poly),
            strict_materialization_policy(),
        ) {
            // SAFETY: test asserting validation rejects mismatched poly rows; Ok means the validator regressed.
            Ok(_) => panic!("poly rows should match data rows"),
            Err(err) => err,
        };
        assert!(poly_err.contains("poly_basis rows 3 != data rows 2"));
    }

    #[test]
    fn chunked_kernel_operator_canonicalizes_non_contiguous_inputs() {
        let data = Arc::new(array![[0.0, 1.0], [1.0, 0.5]].reversed_axes());
        let centers = Arc::new(array![[0.0, 1.0, 2.0], [0.0, 1.0, -1.0]].reversed_axes());
        assert!(!data.is_standard_layout());
        assert!(!centers.is_standard_layout());

        let kernel =
            |x: &[f64], c: &[f64]| x.iter().zip(c.iter()).map(|(xi, ci)| xi * ci).sum::<f64>();
        let operator = ChunkedKernelDesignOperator::new(
            data,
            centers,
            kernel,
            None,
            None,
            strict_materialization_policy(),
        )
        .expect("chunked kernel operator");
        let chunk = operator.row_chunk_combined(0..2);

        assert_eq!(chunk.dim(), (2, 3));
        assert_eq!(chunk[[0, 0]], 0.0);
        assert_eq!(chunk[[1, 1]], 1.5);
    }
    #[test]
    fn chunked_kernel_operator_never_exposes_an_implicit_dense_cache() {
        let data = Arc::new(array![[0.0, 1.0], [1.0, 0.5], [2.0, -1.0]]);
        let centers = Arc::new(array![[0.0, 0.0], [1.0, 1.0]]);
        let kernel =
            |x: &[f64], c: &[f64]| x.iter().zip(c.iter()).map(|(xi, ci)| xi * ci).sum::<f64>();
        let op = ChunkedKernelDesignOperator::new(
            data,
            centers,
            kernel,
            None,
            None,
            strict_materialization_policy(),
        )
        .expect("chunked kernel operator");
        let expected = op.to_dense();

        let dense_design = DenseDesignMatrix::from(Arc::new(op));

        let probe = Array1::from_elem(3, 1.0);
        let applied = dense_design.apply_transpose(&probe);
        let expected_applied = expected.t().dot(&probe);
        for (got, want) in applied.iter().zip(expected_applied.iter()) {
            assert!((got - want).abs() < 1e-12);
        }
        assert!(
            dense_design.as_dense_ref().is_none(),
            "chunked kernel operations must not warm a hidden full-design cache"
        );
    }

    /// The products that never form the design agree with the design, chart and
    /// polynomial columns included.
    #[test]
    fn chunked_kernel_products_match_the_dense_design_under_a_gauge() {
        let rows = KERNEL_OPERATOR_ROW_CHUNK_SIZE + 7;
        let data = Arc::new(Array2::from_shape_fn((rows, 2), |(i, a)| {
            ((i + 1) as f64 * (a + 2) as f64).sin()
        }));
        let centers = Arc::new(array![[0.0, 0.1], [0.7, -0.4], [-0.8, 0.3]]);
        let gauge = Arc::new(Gauge::from_block_transforms(&[array![
            [0.8, 0.1],
            [-0.5, 0.6],
            [-0.3, -0.7]
        ]]));
        let poly = Arc::new(Array2::from_shape_fn((rows, 1), |(i, _)| 1.0 + data[[i, 0]]));
        let kernel = |x: &[f64], c: &[f64]| {
            (-x.iter().zip(c).map(|(xi, ci)| (xi - ci) * (xi - ci)).sum::<f64>()).exp()
        };
        let op = ChunkedKernelDesignOperator::new(
            data,
            centers,
            kernel,
            Some(gauge),
            Some(poly),
            strict_materialization_policy(),
        )
        .expect("chunked kernel operator");
        let dense = op.to_dense();
        assert_eq!(dense.dim(), (rows, 3));

        let coefficients = array![1.3, -0.4, 0.9];
        let applied = op.apply(&coefficients);
        let expected = dense.dot(&coefficients);
        assert!((&applied - &expected).iter().all(|gap| gap.abs() < 1e-12));

        let row_weights = Array1::from_shape_fn(rows, |i| (i as f64).cos());
        let transposed = op.apply_transpose(&row_weights);
        let expected = dense.t().dot(&row_weights);
        assert!((&transposed - &expected).iter().all(|gap| gap.abs() < 1e-9));

        let tail = rows - 5..rows;
        let mut chunk = Array2::<f64>::zeros((5, 3));
        op.row_chunk_into(tail.clone(), chunk.view_mut()).expect("row chunk");
        assert_eq!(chunk, dense.slice(s![tail, ..]));
    }

    #[test]
    fn chunked_kernel_gram_is_signed_and_rejects_nonfinite_rows() {
        let data = Arc::new(array![[1.0], [2.0], [3.0]]);
        let centers = Arc::new(array![[0.5], [-1.0]]);
        let kernel = |x: &[f64], c: &[f64]| x[0] + c[0];
        let op = ChunkedKernelDesignOperator::new(
            data,
            centers,
            kernel,
            None,
            None,
            strict_materialization_policy(),
        )
        .unwrap();
        let dense = op.to_dense();
        let weights = array![2.0, -3.0, 0.25];
        let weighted_dense = dense.clone() * weights.view().insert_axis(ndarray::Axis(1));
        let expected = dense.t().dot(&weighted_dense);
        let got = op.diag_xtw_x(&weights).unwrap();
        assert!((&got - &expected).iter().all(|value| value.abs() < 1e-12));

        let err = op
            .diag_xtw_x(&array![1.0, f64::NAN, f64::INFINITY])
            .unwrap_err();
        assert!(err.contains("row 1"), "unexpected diagnostic: {err}");
    }
}
