#![cfg(test)]

/// Words of `product()` on a fresh pool of `width` threads.
fn words_at_width<T: Sync>(
    width: usize,
    product: impl Fn() -> T + Sync,
    words: impl Fn(&T) -> Vec<u64> + Sync,
) -> Vec<u64> {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(width)
        .build()
        .expect("pool");
    pool.install(|| words(&product()))
}

fn assert_pool_width_invariant<T: Sync>(
    label: &str,
    product: impl Fn() -> T + Sync,
    words: impl Fn(&T) -> Vec<u64> + Sync,
) {
    let single = words_at_width(1, &product, &words);
    for width in [2, 3, 8] {
        assert!(
            single == words_at_width(width, &product, &words),
            "{label}: pool width {width} changed the words"
        );
    }
}

/// The dense and sparse row reductions chunk their rows by shape alone, so
/// their sums carry the same words at every pool width, and agree with a
/// single serial pass to rounding.
#[test]
fn row_reductions_carry_the_same_words_at_every_pool_width() {
    use ndarray::{Array1, Array2};
    let n = 200_000usize;
    let p = 40usize;
    let weights = Array1::from_shape_fn(n, |i| (0.29 * i as f64).sin() + 0.2);

    let left = Array2::from_shape_fn((60_000, 20), |(i, j)| {
        ((i * 7 + j * 13) % 29) as f64 / 29.0 - 0.4 + 1e-3 * (i as f64).sqrt()
    });
    let right = Array2::from_shape_fn((60_000, 7), |(i, j)| {
        ((i * 11 + j * 5) % 31) as f64 / 31.0 - 0.6
    });
    let dense_weights = weights.slice(ndarray::s![..60_000]).to_owned();
    let matrix_words = |a: &Array2<f64>| a.iter().map(|v| v.to_bits()).collect::<Vec<u64>>();
    assert_pool_width_invariant(
        "weighted_crossprod_dense",
        || super::gram::weighted_crossprod_dense(&left, &dense_weights, &right).expect("product"),
        matrix_words,
    );
    let chunked =
        super::gram::weighted_crossprod_dense(&left, &dense_weights, &right).expect("product");
    let scaled = &right * &dense_weights.view().insert_axis(ndarray::Axis(1));
    let serial = left.t().dot(&scaled);
    let err = (&chunked - &serial)
        .iter()
        .fold(0.0_f64, |m, v| m.max(v.abs()));
    assert!(
        err <= 1e-9,
        "chunked dense reduction drifted {err:e} from one serial pass"
    );

    // Four entries per row at shifting columns: banded, so the products take the
    // sparse kernels rather than densifying.
    let entries: Vec<Triplet<usize, usize, f64>> = (0..n)
        .flat_map(|i| {
            let first = (i * 3) % (p - 4);
            (0..4).map(move |k| Triplet::new(i, first + k, ((i + 17 * k) % 23) as f64 / 23.0 - 0.3))
        })
        .collect();
    let sparse = SparseColMat::try_new_from_triplets(n, p, &entries).expect("banded design");
    let mut dense = Array2::<f64>::zeros((n, p));
    for entry in &entries {
        dense[[entry.row, entry.col]] = entry.val;
    }
    let sparse = DesignMatrix::from(sparse);
    let beta = Array1::from_shape_fn(p, |j| (0.7 * j as f64).cos());
    let vector_words = |v: &Array1<f64>| v.iter().map(|x| x.to_bits()).collect::<Vec<u64>>();
    let gram = || sparse.diag_xtw_x(&weights).expect("gram");
    let diagonal = || sparse.diag_gram(&weights).expect("diagonal");
    let forward = || sparse.apply(&beta);
    let backward = || sparse.apply_transpose(&weights);
    let normal = || {
        let finite = FiniteSignedWeightsView::try_from_array(&weights).expect("finite weights");
        sparse.apply_weighted_normal(finite, &beta, None, 0.5)
    };
    let response = || sparse.compute_xtwy(&weights, &forward()).expect("response");
    assert_pool_width_invariant("sparse gram", gram, matrix_words);
    assert_pool_width_invariant("sparse diagonal", diagonal, vector_words);
    assert_pool_width_invariant("sparse Xv", forward, vector_words);
    assert_pool_width_invariant("sparse Xᵀv", backward, vector_words);
    assert_pool_width_invariant("sparse XᵀWy", response, vector_words);

    let weighted = &dense * &weights.view().insert_axis(ndarray::Axis(1));
    let reference = dense.t().dot(&weighted);
    let near = |got: &Array1<f64>, want: &Array1<f64>, label: &str| {
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() <= 1e-9 * (1.0 + w.abs()), "{label}: {g} against {w}");
        }
    };
    let got = gram();
    for j in 0..p {
        near(&got.column(j).to_owned(), &reference.column(j).to_owned(), "gram");
    }
    near(&diagonal(), &reference.diag().to_owned(), "diagonal");
    near(&forward(), &dense.dot(&beta), "Xv");
    near(&backward(), &dense.t().dot(&weights), "Xᵀv");
    near(&response(), &reference.dot(&beta), "XᵀWy");
    near(&normal(), &(reference.dot(&beta) + 0.5 * &beta), "normal product");
}

#[test]
fn array2_bits_fingerprint_is_a_value_identity_not_an_address() {
    use ndarray::array;
    let a = array![[1.0, 2.0], [3.0, 4.0]];
    let same_values_elsewhere = a.clone();
    assert_eq!(
        super::array2_bits_fingerprint(&a),
        super::array2_bits_fingerprint(&same_values_elsewhere),
        "equal values must fingerprint equal wherever they live"
    );
    let one_ulp = array![[1.0, 2.0], [3.0, f64::from_bits(4.0_f64.to_bits() + 1)]];
    assert_ne!(super::array2_bits_fingerprint(&a), super::array2_bits_fingerprint(&one_ulp));
    let signed_zero = array![[0.0, 2.0], [3.0, 4.0]];
    let negative_zero = array![[-0.0, 2.0], [3.0, 4.0]];
    assert_ne!(
        super::array2_bits_fingerprint(&signed_zero),
        super::array2_bits_fingerprint(&negative_zero)
    );
    let transposed_shape = array![[1.0, 2.0, 3.0, 4.0]];
    assert_ne!(
        super::array2_bits_fingerprint(&a),
        super::array2_bits_fingerprint(&transposed_shape),
        "shape is part of the identity"
    );
}

/// A timestamp-like column, whose mean is about a million times its spread, has
/// a conditioned Gram as accurate as the Gram of the centred column.
#[test]
fn conditioned_gram_keeps_its_digits_when_a_mean_dwarfs_the_spread() {
    let n = 400usize;
    let mut centred = Array2::from_shape_fn((n, 3), |(i, j)| match j {
        0 => 1.0,
        1 => 1.7e12 + 1e6 * (0.37 * i as f64).sin(),
        _ => (0.11 * i as f64).cos(),
    });
    let raw = DesignMatrix::from(centred.clone());
    let (mean, scale) = (centred.column(1).sum() / n as f64, 7e5);
    centred.column_mut(1).mapv_inplace(|v| (v - mean) / scale);
    let conditioned = ConditionedDesign::new(raw, vec![(1, mean, scale)]);
    let weights = Array1::from_shape_fn(n, |i| 1.0 + 0.5 * (0.29 * i as f64).sin());
    let expected = centred.t().dot(&(&centred * &weights.view().insert_axis(Axis(1))));

    let gram = conditioned.diag_xtw_x(&weights).expect("gram");
    let diagonal = conditioned.diag_gram(&weights).expect("diagonal");
    let tolerance = 1e-12 * n as f64;
    for i in 0..3 {
        assert!((diagonal[i] - expected[[i, i]]).abs() <= tolerance, "diagonal {i}");
        for j in 0..3 {
            let (got, want) = (gram[[i, j]], expected[[i, j]]);
            assert!((got - want).abs() <= tolerance, "({i}, {j}): {got} against {want}");
            assert_eq!(got.to_bits(), gram[[j, i]].to_bits(), "({i}, {j}) is not symmetric");
        }
    }
    assert_eq!(conditioned.apply_columns(&[2, 1]), centred.select(Axis(1), &[2, 1]));
}

use crate::faer_ndarray::{fast_atv, fast_av};
use super::{
    BlockDesignOperator, CoefficientTransformOperator, ConditionedDesign, DenseDesignMatrix,
    DenseDesignOperator, DesignBlock, DesignMatrix, EmbeddedColumnBlock, FiniteSignedWeightsView,
    MultiChannelOperator, PsdWeightsView, RandomEffectOperator, ReparamOperator,
    RowwiseKroneckerOperator, SparseDesignMatrix, TensorProductDesignOperator,
};
use super::gram::{
    streamed_sparse_gram, weighted_crossprod_dense,
};
use super::materialize::dense_operator_to_dense_by_chunks;
use super::operator::certified_quadratic_form_diag;
use crate::matrix::LinearOperator;
use faer::sparse::{SparseColMat, SymbolicSparseColMat, Triplet};
use gam_runtime::resource::{MaterializationPolicy, MatrixMaterializationError, ResourcePolicy};
use ndarray::{Array1, Array2, ArrayView2, ArrayViewMut2, Axis, array, s};
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

struct ChunkOnlyOperator {
    n: usize,
    p: usize,
    row_chunk_calls: AtomicUsize,
    materialization_policy: Option<MaterializationPolicy>,
}

impl ChunkOnlyOperator {
    fn value(&self, i: usize, j: usize) -> f64 {
        ((i % 251) as f64) * 0.25 - ((j % 127) as f64) * 0.5 + ((i + j) % 7) as f64
    }
}

impl LinearOperator for ChunkOnlyOperator {
    fn nrows(&self) -> usize {
        self.n
    }

    fn ncols(&self) -> usize {
        self.p
    }

    fn apply(&self, vector: &Array1<f64>) -> Array1<f64> {
        let mut out = Array1::<f64>::zeros(self.n);
        for i in 0..self.n {
            let mut acc = 0.0;
            for j in 0..self.p {
                acc += self.value(i, j) * vector[j];
            }
            out[i] = acc;
        }
        out
    }

    fn apply_transpose(&self, vector: &Array1<f64>) -> Array1<f64> {
        let mut out = Array1::<f64>::zeros(self.p);
        for i in 0..self.n {
            for j in 0..self.p {
                out[j] += self.value(i, j) * vector[i];
            }
        }
        out
    }

    fn diag_xtw_x(&self, weights: &Array1<f64>) -> Result<Array2<f64>, String> {
        let dense = dense_operator_to_dense_by_chunks(self).map_err(|err| err.to_string())?;
        let psd = PsdWeightsView::try_new(weights.view())?;
        weighted_crossprod_dense(&dense, &psd.view().to_owned(), &dense)
    }
}

impl DenseDesignOperator for ChunkOnlyOperator {
    fn materialization_policy(&self) -> Option<MaterializationPolicy> {
        self.materialization_policy.clone()
    }

    fn row_chunk_into(
        &self,
        rows: Range<usize>,
        mut out: ArrayViewMut2<'_, f64>,
    ) -> Result<(), MatrixMaterializationError> {
        self.row_chunk_calls.fetch_add(1, Ordering::SeqCst);
        if out.nrows() != rows.end - rows.start || out.ncols() != self.p {
            return Err(MatrixMaterializationError::MissingRowChunk {
                context: "ChunkOnlyOperator::row_chunk_into shape mismatch",
            });
        }
        for (local, row) in rows.enumerate() {
            for col in 0..self.p {
                out[[local, col]] = self.value(row, col);
            }
        }
        Ok(())
    }

    fn to_dense(&self) -> Array2<f64> {
        // SAFETY: test-only mock asserting row_chunk_into is exercised; reaching to_dense indicates a routing regression.
        panic!("ChunkOnlyOperator::to_dense fallback must not be used")
    }
}

struct DirectFillOnlyOperator {
    values: Array2<f64>,
    row_chunk_calls: AtomicUsize,
}

impl LinearOperator for DirectFillOnlyOperator {
    fn nrows(&self) -> usize {
        self.values.nrows()
    }

    fn ncols(&self) -> usize {
        self.values.ncols()
    }

    fn apply(&self, vector: &Array1<f64>) -> Array1<f64> {
        self.values.dot(vector)
    }

    fn apply_transpose(&self, vector: &Array1<f64>) -> Array1<f64> {
        self.values.t().dot(vector)
    }

    fn diag_xtw_x(&self, weights: &Array1<f64>) -> Result<Array2<f64>, String> {
        let mut out = Array2::<f64>::zeros((self.ncols(), self.ncols()));
        for row in 0..self.nrows() {
            for left in 0..self.ncols() {
                for right in 0..self.ncols() {
                    out[[left, right]] +=
                        weights[row] * self.values[[row, left]] * self.values[[row, right]];
                }
            }
        }
        Ok(out)
    }
}

impl DenseDesignOperator for DirectFillOnlyOperator {
    fn row_chunk_into(
        &self,
        rows: Range<usize>,
        mut out: ArrayViewMut2<'_, f64>,
    ) -> Result<(), MatrixMaterializationError> {
        self.row_chunk_calls.fetch_add(1, Ordering::SeqCst);
        if rows.end > self.nrows()
            || out.nrows() != rows.end - rows.start
            || out.ncols() != self.ncols()
        {
            return Err(MatrixMaterializationError::MissingRowChunk {
                context: "DirectFillOnlyOperator::row_chunk_into shape mismatch",
            });
        }
        out.assign(&self.values.slice(s![rows, ..]));
        Ok(())
    }

    fn try_row_chunk(
        &self,
        rows: Range<usize>,
    ) -> Result<Array2<f64>, MatrixMaterializationError> {
        panic!(
            "DirectFillOnlyOperator owned row chunk {}..{} is forbidden",
            rows.start, rows.end
        )
    }

    fn to_dense(&self) -> Array2<f64> {
        panic!("DirectFillOnlyOperator dense materialization is forbidden")
    }
}

#[test]
fn fast_av_matches_ndarray_dot() {
    let x = array![[1.0, 2.0, -1.0], [0.5, -3.0, 4.0], [2.0, 0.0, 1.5]];
    let v = array![0.25, -1.0, 2.0];
    let expected = x.dot(&v);
    let got = fast_av(&x, &v);
    for i in 0..expected.len() {
        assert!((expected[i] - got[i]).abs() < 1e-12);
    }
}

#[test]
fn fast_atv_matches_ndarray_dot() {
    let x = array![[1.0, 2.0, -1.0], [0.5, -3.0, 4.0], [2.0, 0.0, 1.5]];
    let v = array![0.25, -1.0, 2.0];
    let expected = x.t().dot(&v);
    let got = fast_atv(&x, &v);
    for i in 0..expected.len() {
        assert!((expected[i] - got[i]).abs() < 1e-12);
    }
}

#[test]
fn sparse_to_dense_accumulates_duplicate_entries() {
    // `to_dense_arc` charges the process-global ledger, so this test must
    // not overlap the ledger-pressure test; see `LEDGER_PRESSURE`. Without
    // this guard the densification is refused and `panic_any`s, which
    // reads as a duplicate-accumulation failure it is not.
    let ledger = ledger_read_guard();
    assert_eq!(*ledger, (), "ledger read guard is held for this test");
    // Build a non-canonical CSC with duplicate row index in the same column.
    // This can happen if a caller bypasses canonical constructors.
    let symbolic = SymbolicSparseColMat::new_unsorted_checked(
        3,
        2,
        vec![0_usize, 2, 3],
        None,
        vec![1_usize, 1, 0],
    );
    let sparse = SparseColMat::new(symbolic, vec![2.0_f64, 3.5, -1.0]);
    let design = DesignMatrix::from(sparse);
    let dense = design.to_dense_arc();

    assert!((dense[[1, 0]] - 5.5).abs() < 1e-12);
    assert!((dense[[0, 1]] + 1.0).abs() < 1e-12);

    let v = array![4.0, -2.0];
    let y_sparse = design.matrixvectormultiply(&v);
    let y_dense = dense.dot(&v);
    for i in 0..y_sparse.len() {
        assert!((y_sparse[i] - y_dense[i]).abs() < 1e-12);
    }
}

#[test]
fn sparse_column_extractors_accumulate_duplicate_entries() {
    // `to_dense` charges the process-global ledger; see `LEDGER_PRESSURE`.
    let ledger = ledger_read_guard();
    assert_eq!(*ledger, (), "ledger read guard is held for this test");
    // Same non-canonical CSC as the to_dense fixture: column 0 carries two
    // entries at row 1 (2.0 + 3.5 = 5.5); column 1 a single -1.0 at row 0.
    // column_into and extract_columns must accumulate duplicates exactly
    // like to_dense/apply, not last-write-wins.
    let symbolic = SymbolicSparseColMat::new_unsorted_checked(
        3,
        2,
        vec![0_usize, 2, 3],
        None,
        vec![1_usize, 1, 0],
    );
    let sparse = SparseColMat::new(symbolic, vec![2.0_f64, 3.5, -1.0]);
    let design = DesignMatrix::from(sparse);
    let dense = design.to_dense();

    let mut col0 = Array1::<f64>::zeros(3);
    design.column_into(0, col0.view_mut());
    assert!((col0[1] - 5.5).abs() < 1e-12);
    for i in 0..3 {
        assert!((col0[i] - dense[[i, 0]]).abs() < 1e-12);
    }

    let block = design.extract_columns(&[0, 1]);
    assert!((block[[1, 0]] - 5.5).abs() < 1e-12);
    assert!((block[[0, 1]] + 1.0).abs() < 1e-12);
    for i in 0..3 {
        for (k, &j) in [0usize, 1].iter().enumerate() {
            assert!((block[[i, k]] - dense[[i, j]]).abs() < 1e-12);
        }
    }
}

#[test]
fn huge_sparse_densification_is_rejected_before_allocation() {
    // 2^44 × 4 cells → 2^49 dense bytes (512 TiB): over any physical
    // process budget, so the refusal is machine-independent. The column
    // count stays small so the sparse symbolic metadata is tiny.
    let sparse = SparseColMat::try_new_from_triplets(1usize << 44, 4, &[])
        .expect("empty sparse matrix should build");
    let design = SparseDesignMatrix::new(sparse);
    let err = design
        .try_to_dense_arc("matrix test")
        .expect_err("huge sparse densification should be rejected");
    assert!(err.contains("refusing to densify sparse design"));
}

/// Serializes the tests that make the process-global memory ledger
/// unavailable against the tests that need it.
///
/// `MemoryGovernor::global()` is process-wide and `cargo test` runs this
/// module's tests concurrently in one process, so a test that reserves
/// `governor.remaining_bytes()` makes EVERY concurrent densification
/// refuse — `SparseDesignMatrix::try_to_dense_arc` answers a refusal with
/// `panic_any`, which surfaces as an unrelated test failing on an
/// unrelated assertion. Ledger-exhausting tests take the write guard for
/// the whole of their pressure region; every test that densifies takes the
/// read guard, so they still run concurrently with each other.
static LEDGER_PRESSURE: std::sync::RwLock<()> = std::sync::RwLock::new(());

/// Guard for a test that densifies and therefore needs ledger headroom.
fn ledger_read_guard() -> std::sync::RwLockReadGuard<'static, ()> {
    LEDGER_PRESSURE
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[test]
fn streamed_sparse_gram_matches_dense_signed_weights() {
    let sparse = SparseColMat::try_new_from_triplets(
        4,
        3,
        &[
            Triplet::new(0, 0, 1.0),
            Triplet::new(1, 0, 2.0),
            Triplet::new(2, 0, -1.0),
            Triplet::new(0, 1, 0.5),
            Triplet::new(1, 1, -3.0),
            Triplet::new(3, 1, 4.0),
            Triplet::new(0, 2, 2.0),
            Triplet::new(2, 2, 1.5),
            Triplet::new(3, 2, -0.25),
        ],
    )
    .expect("sparse matrix");
    let design = SparseDesignMatrix::new(sparse.clone());
    // `to_dense_arc` charges the process-global ledger; see `LEDGER_PRESSURE`.
    let ledger = ledger_read_guard();
    assert_eq!(*ledger, (), "ledger read guard is held for this test");
    let dense = design.to_dense_arc();
    let weights = array![1.0, -2.0, 0.5, -1.5];
    let got = streamed_sparse_gram(&sparse, &weights);

    let mut expected = Array2::<f64>::zeros((3, 3));
    for row in 0..4 {
        for a in 0..3 {
            for b in 0..3 {
                expected[[a, b]] += weights[row] * dense[[row, a]] * dense[[row, b]];
            }
        }
    }
    let max_diff = (&got - &expected)
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_diff < 1e-12,
        "streamed sparse weighted Gram mismatch: max_diff={max_diff}"
    );
}

#[test]
fn clones_of_a_sparse_design_share_its_entries() {
    let entries = [Triplet::new(0, 0, 1.0), Triplet::new(2, 1, -3.0)];
    let design = SparseDesignMatrix::new(
        SparseColMat::try_new_from_triplets(3, 2, &entries).expect("sparse matrix"),
    );
    let copy = design.clone();
    assert!(std::ptr::eq(design.parts().1, copy.parts().1));
}

struct ColumnReadOperator {
    values: Array2<f64>,
    apply_calls: AtomicUsize,
}

impl LinearOperator for ColumnReadOperator {
    fn nrows(&self) -> usize {
        self.values.nrows()
    }

    fn ncols(&self) -> usize {
        self.values.ncols()
    }

    fn apply(&self, vector: &Array1<f64>) -> Array1<f64> {
        self.apply_calls.fetch_add(1, Ordering::SeqCst);
        self.values.dot(vector)
    }

    fn apply_transpose(&self, vector: &Array1<f64>) -> Array1<f64> {
        self.values.t().dot(vector)
    }

    fn diag_xtw_x(&self, weights: &Array1<f64>) -> Result<Array2<f64>, String> {
        let weighted = &self.values * &weights.view().insert_axis(Axis(1));
        Ok(self.values.t().dot(&weighted))
    }
}

impl DenseDesignOperator for ColumnReadOperator {
    fn row_chunk_into(
        &self,
        rows: Range<usize>,
        mut out: ArrayViewMut2<'_, f64>,
    ) -> Result<(), MatrixMaterializationError> {
        out.assign(&self.values.slice(s![rows, ..]));
        Ok(())
    }

    fn apply_columns(&self, cols: &[usize]) -> Array2<f64> {
        self.values.select(Axis(1), cols)
    }

    fn to_dense(&self) -> Array2<f64> {
        self.values.clone()
    }
}

#[test]
fn block_design_apply_columns_reads_owning_blocks_without_matvecs() {
    let eager = array![[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]];
    let lazy = Arc::new(ColumnReadOperator {
        values: array![[10.0, 11.0], [12.0, 13.0], [14.0, 15.0], [16.0, 17.0]],
        apply_calls: AtomicUsize::new(0),
    });
    let sparse = SparseColMat::<usize, f64>::try_new_from_triplets(
        4,
        3,
        &[
            Triplet::new(0, 0, 20.0),
            Triplet::new(1, 1, 21.0),
            Triplet::new(2, 2, 22.0),
            Triplet::new(3, 0, 23.0),
        ],
    )
    .expect("sparse block");
    let random_effect = Arc::new(RandomEffectOperator::new(
        vec![Some(0), None, Some(1), Some(0)],
        2,
    ));
    let op = BlockDesignOperator::new(vec![
        DesignBlock::Intercept(4),
        DesignBlock::Dense(DenseDesignMatrix::from(eager)),
        DesignBlock::Dense(DenseDesignMatrix::from(Arc::clone(&lazy))),
        DesignBlock::Sparse(SparseDesignMatrix::new(sparse)),
        DesignBlock::RandomEffect(random_effect),
    ])
    .expect("mixed block design");
    let dense = DenseDesignOperator::to_dense(&op);
    lazy.apply_calls.store(0, Ordering::SeqCst);

    let cols = [9, 3, 0, 4, 2, 7, 5, 3];
    let got = op.apply_columns(&cols);

    assert_eq!(got, dense.select(Axis(1), &cols));
    assert_eq!(lazy.apply_calls.load(Ordering::SeqCst), 0);
}

#[test]
fn select_columns_keeps_the_storage_class_and_the_entries() {
    let sparse = SparseColMat::try_new_from_triplets(
        3,
        4,
        &[
            Triplet::new(0, 0, 1.0),
            Triplet::new(2, 0, -2.0),
            Triplet::new(1, 1, 3.0),
            Triplet::new(0, 2, 0.5),
            Triplet::new(1, 3, -1.5),
            Triplet::new(2, 3, 4.0),
        ],
    )
    .expect("sparse matrix");
    let design = DesignMatrix::from(sparse);
    let ledger = ledger_read_guard();
    assert_eq!(*ledger, (), "ledger read guard is held for this test");
    let full = design.to_dense();
    let cols = [3, 0, 2];
    let selected = design.select_columns(&cols).expect("select columns");
    assert!(selected.is_sparse(), "a sparse design stays sparse");
    assert_eq!(selected.to_dense(), full.select(Axis(1), &cols));

    let dense = DesignMatrix::from(full.clone());
    let selected = dense.select_columns(&cols).expect("select columns");
    assert!(!selected.is_sparse());
    assert_eq!(selected.to_dense(), full.select(Axis(1), &cols));
}

#[test]
fn block_design_row_chunk_into_fills_mixed_blocks_without_owned_child_chunks() {
    let eager = array![[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]];
    let lazy = Arc::new(DirectFillOnlyOperator {
        values: array![[10.0, 11.0], [12.0, 13.0], [14.0, 15.0], [16.0, 17.0]],
        row_chunk_calls: AtomicUsize::new(0),
    });
    let sparse = SparseColMat::try_new_from_triplets(
        4,
        3,
        &[
            Triplet::new(0, 0, 20.0),
            Triplet::new(1, 1, 21.0),
            Triplet::new(2, 2, 22.0),
            Triplet::new(3, 0, 23.0),
        ],
    )
    .expect("sparse block");
    let random_effect = Arc::new(RandomEffectOperator::new(
        vec![Some(0), None, Some(1), Some(0)],
        2,
    ));
    let op = BlockDesignOperator::new(vec![
        DesignBlock::Dense(DenseDesignMatrix::from(eager)),
        DesignBlock::Dense(DenseDesignMatrix::from(Arc::clone(&lazy))),
        DesignBlock::Sparse(SparseDesignMatrix::new(sparse)),
        DesignBlock::RandomEffect(random_effect),
        DesignBlock::Intercept(4),
    ])
    .expect("mixed block design");

    let mut got = Array2::<f64>::from_elem((3, 10), f64::NAN);
    op.row_chunk_into(1..4, got.view_mut())
        .expect("mixed block direct row fill");

    assert_eq!(
        got,
        array![
            [3.0, 4.0, 12.0, 13.0, 0.0, 21.0, 0.0, 0.0, 0.0, 1.0],
            [5.0, 6.0, 14.0, 15.0, 0.0, 0.0, 22.0, 0.0, 1.0, 1.0],
            [7.0, 8.0, 16.0, 17.0, 23.0, 0.0, 0.0, 1.0, 0.0, 1.0],
        ]
    );
    assert_eq!(lazy.row_chunk_calls.load(Ordering::SeqCst), 1);
}

#[test]
fn multi_channel_row_chunk_into_crosses_boundary_without_owned_channel_chunks() {
    let first = Arc::new(DirectFillOnlyOperator {
        values: array![[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
        row_chunk_calls: AtomicUsize::new(0),
    });
    let second = Arc::new(DirectFillOnlyOperator {
        values: array![[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]],
        row_chunk_calls: AtomicUsize::new(0),
    });
    let op = MultiChannelOperator::new(vec![
        DesignMatrix::Dense(DenseDesignMatrix::from(Arc::clone(&first))),
        DesignMatrix::Dense(DenseDesignMatrix::from(Arc::clone(&second))),
    ])
    .expect("direct-fill multi-channel operator");

    let mut got = Array2::<f64>::from_elem((3, 2), f64::NAN);
    op.row_chunk_into(2..5, got.view_mut())
        .expect("cross-channel direct row fill");

    assert_eq!(got, array![[5.0, 6.0], [10.0, 20.0], [30.0, 40.0]]);
    assert_eq!(first.row_chunk_calls.load(Ordering::SeqCst), 1);
    assert_eq!(second.row_chunk_calls.load(Ordering::SeqCst), 1);
}

#[test]
fn multi_channel_operator_view_paths_match_stacked_dense_reference() {
    let dense_channel = array![[1.0, 2.0], [0.5, -1.0], [3.0, 0.25]];
    let sparse_dense = array![[0.0, 1.5], [2.0, 0.0], [-1.0, 0.75]];
    let sparse = SparseColMat::try_new_from_triplets(
        3,
        2,
        &[
            Triplet::new(1, 0, 2.0),
            Triplet::new(2, 0, -1.0),
            Triplet::new(0, 1, 1.5),
            Triplet::new(2, 1, 0.75),
        ],
    )
    .expect("sparse channel");
    let op = MultiChannelOperator::new(vec![
        DesignMatrix::Dense(DenseDesignMatrix::from(dense_channel.clone())),
        DesignMatrix::from(sparse),
    ])
    .expect("multi-channel operator");
    let mut stacked = Array2::<f64>::zeros((6, 2));
    stacked.slice_mut(s![0..3, ..]).assign(&dense_channel);
    stacked.slice_mut(s![3..6, ..]).assign(&sparse_dense);

    let beta = array![0.25, -0.4];
    let expected_apply = stacked.dot(&beta);
    let got_apply = op.apply(&beta);
    for i in 0..expected_apply.len() {
        assert!((expected_apply[i] - got_apply[i]).abs() < 1e-12);
    }

    let probe = array![0.5, -1.0, 0.25, 1.5, -0.75, 0.2];
    let expected_transpose = stacked.t().dot(&probe);
    let got_transpose = op.apply_transpose(&probe);
    for i in 0..expected_transpose.len() {
        assert!((expected_transpose[i] - got_transpose[i]).abs() < 1e-12);
    }

    let weights = array![1.0, -0.5, 0.75, 2.0, -0.25, 1.5];
    let weighted = stacked.clone() * weights.view().insert_axis(Axis(1));
    let expected_xtwx = stacked.t().dot(&weighted);
    let got_xtwx = op.diag_xtw_x(&weights).expect("multi-channel xtwx");
    for i in 0..expected_xtwx.nrows() {
        for j in 0..expected_xtwx.ncols() {
            assert!((expected_xtwx[[i, j]] - got_xtwx[[i, j]]).abs() < 1e-12);
        }
    }

    let expected_diag = Array1::from_iter((0..2).map(|j| expected_xtwx[[j, j]]));
    let got_diag = op.diag_gram(&weights).expect("multi-channel diag gram");
    for i in 0..expected_diag.len() {
        assert!((expected_diag[i] - got_diag[i]).abs() < 1e-12);
    }

    let y = array![1.0, 0.5, -0.25, 2.0, -1.0, 0.75];
    let expected_xtwy = stacked.t().dot(&(&weights * &y));
    let got_xtwy = op.compute_xtwy(&weights, &y).expect("multi-channel xtwy");
    for i in 0..expected_xtwy.len() {
        assert!((expected_xtwy[i] - got_xtwy[i]).abs() < 1e-12);
    }
}

#[test]
fn random_effect_weighted_operators_preserve_signed_curvature() {
    let op = RandomEffectOperator::new(vec![Some(0), Some(1), Some(0), None, Some(1)], 2);
    let weights = array![2.0, -3.0, 0.5, -7.0, 1.25];
    let expected_diag = array![2.5, -1.75];

    let gram = op.diag_xtw_x(&weights).expect("signed random-effect Gram");
    assert_eq!(gram, Array2::from_diag(&expected_diag));
    assert_eq!(
        op.diag_gram(&weights)
            .expect("fixture design and weight vector share n rows"),
        expected_diag
    );

    let dense = array![[1.0, 2.0], [3.0, -1.0], [4.0, 0.5], [9.0, 9.0], [-2.0, 3.0]];
    let cross = op
        .weighted_cross_with_dense(&dense, &weights)
        .expect("signed dense/random-effect cross product");
    let re_dense = op.to_dense();
    let expected_cross = dense
        .t()
        .dot(&(&re_dense * &weights.view().insert_axis(Axis(1))));
    assert_eq!(cross, expected_cross);

    let beta = array![4.0, -2.0];
    let finite = FiniteSignedWeightsView::try_from_array(&weights)
        .expect("fixture weights are finite and signed-representable");
    let normal = op.apply_weighted_normal(finite, &beta, None, 0.0);
    assert_eq!(normal, &expected_diag * &beta);

    let y = array![1.0, 2.0, -4.0, 100.0, 0.5];
    let got_xtwy = op
        .compute_xtwy(&weights, &y)
        .expect("fixture design and weight vector share n rows");
    let expected_xtwy = re_dense.t().dot(&(&weights * &y));
    assert_eq!(got_xtwy, expected_xtwy);
}

/// Columns whose mean exceeds their scale are centred first, the others corrected
/// afterwards; a design may hold both.
#[test]
fn conditioned_design_signed_gram_and_response_match_materialized_reference() {
    let raw = array![[1.0, 5.0, 0.5], [2.0, -1.0, 1.5], [-3.0, 2.0, -0.5], [4.0, 7.0, 2.0]];
    for columns in [vec![(1, 2.0, 3.0)], vec![(0, -5.0, 2.0)], vec![(0, -5.0, 2.0), (1, 2.0, 3.0)]] {
        let conditioned = ConditionedDesign::new(DesignMatrix::from(raw.clone()), columns);
        let dense = conditioned.to_dense();
        let weights = array![2.0, -4.0, 0.5, -1.5];
        let weighted = &dense * &weights.view().insert_axis(Axis(1));
        let expected_gram = dense.t().dot(&weighted);
        let got_gram = conditioned
            .diag_xtw_x(&weights)
            .expect("fixture design and weight vector share n rows");
        assert!(
            (&got_gram - &expected_gram)
                .iter()
                .all(|value| value.abs() < 1e-12)
        );
        let got_diag = conditioned
            .diag_gram(&weights)
            .expect("fixture design and weight vector share n rows");
        assert!(
            (&got_diag - &expected_gram.diag())
                .iter()
                .all(|value| value.abs() < 1e-12)
        );

        let y = array![0.5, -2.0, 3.0, 1.25];
        let expected_xtwy = dense.t().dot(&(&weights * &y));
        let got_xtwy = conditioned
            .compute_xtwy(&weights, &y)
            .expect("fixture design and weight vector share n rows");
        assert!(
            (&got_xtwy - &expected_xtwy)
                .iter()
                .all(|value| value.abs() < 1e-12)
        );
    }
}

#[test]
fn weighted_operator_certification_reports_smallest_nonfinite_row() {
    let channel = DesignMatrix::Dense(DenseDesignMatrix::from(array![[1.0], [2.0], [3.0]]));
    let op = MultiChannelOperator::new(vec![channel])
        .expect("a single channel is a valid multi-channel operator");
    let bad = array![1.0, f64::NAN, f64::INFINITY];

    for err in [
        op.diag_xtw_x(&bad).unwrap_err(),
        op.diag_gram(&bad).unwrap_err(),
        op.compute_xtwy(&bad, &array![1.0, 1.0, 1.0]).unwrap_err(),
    ] {
        assert!(err.contains("row 1"), "unexpected diagnostic: {err}");
    }
}

/// The Gram matrix and the row variances of a design in blocks are those of the
/// written-out matrix, for every pair of block kinds, over several row chunks and
/// with weights of both signs.
#[test]
fn every_pair_of_blocks_matches_the_written_out_design() {
    const N: usize = 1_000;
    let dense = |p: usize, phase: f64| {
        Array2::from_shape_fn((N, p), |(i, j)| ((i * (j + 2)) as f64 * 0.37 + phase).sin())
    };
    let level = |groups: usize| {
        let ids = (0..N).map(|i| (i % 11 != 3).then_some(i * i % groups)).collect();
        DesignBlock::RandomEffect(Arc::new(RandomEffectOperator::new(ids, groups)))
    };
    let entries: Vec<_> = (0..N)
        .flat_map(|i| [Triplet::new(i, i % 4, 1.0 + i as f64 / 500.0), Triplet::new(i, 4, -0.5)])
        .collect();
    let sparse = SparseColMat::try_new_from_triplets(N, 5, &entries).expect("sparse block");
    let lazy = ColumnReadOperator { values: dense(2, 0.9), apply_calls: AtomicUsize::new(0) };
    let op = BlockDesignOperator::new(vec![
        DesignBlock::Intercept(N),
        level(5),
        DesignBlock::Dense(DenseDesignMatrix::from(dense(3, 0.1))),
        DesignBlock::Sparse(SparseDesignMatrix::new(sparse)),
        DesignBlock::Dense(DenseDesignMatrix::from(Arc::new(lazy))),
        level(7),
        DesignBlock::Dense(DenseDesignMatrix::from(dense(4, 1.7))),
    ])
    .expect("block design");
    let x = DenseDesignOperator::to_dense(&op);
    let agree = |what: &str, got: ArrayView2<'_, f64>, expected: ArrayView2<'_, f64>| {
        assert_eq!(got.dim(), expected.dim());
        for (at, &value) in expected.indexed_iter() {
            let error = (got[at] - value).abs();
            assert!(error < 1e-9, "{what} at {at:?}: {} instead of {value}", got[at]);
        }
    };

    let weights = Array1::from_shape_fn(N, |i| (i as f64 * 0.71).cos());
    let gram = op.diag_xtw_x(&weights).expect("block Gram");
    let expected = x.t().dot(&(&x * &weights.view().insert_axis(Axis(1))));
    agree("Gram", gram.view(), expected.view());

    let p = x.ncols();
    let root = Array2::from_shape_fn((p, p), |(i, j)| ((3 * i + 5 * j) as f64).cos() / (1 + i) as f64);
    let middle = root.dot(&root.t());
    let diagonal = op.quadratic_form_diag(&middle).expect("block quadratic form");
    let expected = (&x.dot(&middle) * &x).sum_axis(Axis(1));
    let column = |values: Array1<f64>| values.insert_axis(Axis(1));
    agree("row variance", column(diagonal).view(), column(expected).view());
}

#[test]
fn block_design_intercept_cross_and_diag_are_sign_honest() {
    // Regression for the Intercept arms of `DesignBlock::diag_xtw_x` /
    // `diag_gram` and `BlockDesignOperator::cross_block` silently
    // clamping signed working weights to `w.max(0.0)`, corrupting the
    // intercept row/column of the observed-Hessian Gram whenever any
    // weight is negative (the normal case for non-canonical-link
    // observed-Hessian IRLS, e.g. binomial+cloglog, Gamma+identity).
    let x = array![[2.0], [5.0], [-1.0], [3.0]];
    let mut stacked = Array2::<f64>::zeros((4, 2));
    stacked.column_mut(0).fill(1.0);
    stacked.slice_mut(s![.., 1..2]).assign(&x);

    let blocks = vec![
        DesignBlock::Intercept(4),
        DesignBlock::Dense(DenseDesignMatrix::from(x)),
    ];
    let op = BlockDesignOperator::new(blocks).expect("block design");

    let weights = array![3.0, -1.0, 2.0, -0.5];
    let weighted = stacked.clone() * weights.view().insert_axis(Axis(1));
    let expected = stacked.t().dot(&weighted);

    let got = op.diag_xtw_x(&weights).expect("block fused xtwx");
    assert_eq!(got.dim(), (2, 2));
    let max_diff = (&got - &expected)
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_diff < 1e-10,
        "intercept-block Gram mismatch: got={got:?} expected={expected:?} max_diff={max_diff}"
    );

    // The intercept's own diagonal entry (Σw, signed) must match too.
    let intercept_block = &op.blocks[0];
    let diag = intercept_block
        .diag_xtw_x(&weights)
        .expect("intercept diag_xtw_x");
    assert!((diag[[0, 0]] - weights.sum()).abs() < 1e-12);
    let gram = intercept_block
        .diag_gram(&weights)
        .expect("intercept diag_gram");
    assert!((gram[0] - weights.sum()).abs() < 1e-12);
}

#[test]
#[should_panic(expected = "ReparamOperator: X cols (2) must match Qs rows (3)")]
fn reparam_operator_rejects_incompatible_transform_shape() {
    let x = array![[1.0, 2.0], [0.5, -1.0]];
    let qs = Arc::new(Array2::<f64>::zeros((3, 1)));
    ReparamOperator::new(DesignMatrix::Dense(DenseDesignMatrix::from(x)), qs);
}

/// Locks in the dispatch path for the BLAS-3 cross-block fast path:
/// when a `CoefficientTransformOperator` is wrapped as
/// `DenseDesignMatrix::Lazy`, `DenseDesignMatrix::as_dense_ref` must reach
/// the operator's cached materialization. The dispatch goes
/// `DenseDesignMatrix::as_dense_ref` → `DenseDesignOperator::as_dense_ref`,
/// so the override has to live on `DenseDesignOperator`, not
/// `LinearOperator`. A misplaced override on `LinearOperator` is a hard
/// build break today (E0407, fixed in b516891), but if `LinearOperator`
/// ever grew an `as_dense_ref` slot the silent failure would be
/// `BlockDesignOperator::cross_block` falling back to the chunked scalar
/// path with no test signal — this assertion is the missing signal.
#[test]
fn coefficient_transform_operator_exposes_cached_dense_to_block_dispatch() {
    let inner = array![[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]];
    let transform = array![[0.5, -1.0, 2.0], [1.0, 0.0, -0.5]];
    let expected = inner.dot(&transform);

    let op =
        CoefficientTransformOperator::new(DenseDesignMatrix::from(inner), transform.clone())
            .expect("coefficient transform operator");
    let dense_design = DenseDesignMatrix::from(Arc::new(op));

    // Touch the cache through any LinearOperator path (`apply_transpose`
    // short-circuits through `materialized_combined`). The OnceLock is empty
    // until something exercises it, so `as_dense_ref` would otherwise
    // return None before the first hot call.
    let probe = Array1::from_elem(3, 1.0);
    let warmed = dense_design.apply_transpose(&probe);
    assert_eq!(warmed.len(), expected.ncols());

    let dense_ref = dense_design
        .as_dense_ref()
        .expect("DenseDesignMatrix::as_dense_ref must reach the cached X·T");
    assert_eq!(dense_ref.dim(), expected.dim());
    for ((r, c), v) in expected.indexed_iter() {
        assert!((dense_ref[[r, c]] - v).abs() < 1e-12);
    }
}

#[test]
fn coefficient_transform_operator_preserves_lazy_inner_storage() {
    let transform = array![[0.5, -1.0], [1.0, 0.25]];
    // `ChunkOnlyOperator::to_dense` panics, so densifying the inner design
    // fails this test.
    let inner_op = Arc::new(ChunkOnlyOperator {
        n: 3,
        p: 2,
        row_chunk_calls: AtomicUsize::new(0),
        materialization_policy: None,
    });
    let expected = Array2::from_shape_fn((3, 2), |(i, j)| inner_op.value(i, j)).dot(&transform);
    let op = CoefficientTransformOperator::new(DenseDesignMatrix::from(inner_op), transform)
        .expect("coefficient transform operator");
    let dense_design = DenseDesignMatrix::from(Arc::new(op));

    let probe = Array1::from_elem(2, 1.0);
    let got = dense_design.apply(&probe);
    let want = expected.dot(&probe);
    for (got_i, want_i) in got.iter().zip(want.iter()) {
        assert!((got_i - want_i).abs() < 1e-12);
    }
    assert!(
        dense_design.as_dense_ref().is_none(),
        "coefficient transform must not materialize an operator-backed inner design"
    );
}

/// Counts the inner calls `CoefficientTransformOperator` makes. Its `to_dense`
/// panics, so any densification of the inner fails the test that uses it.
struct MatvecCountingOperator {
    values: Array2<f64>,
    apply_calls: AtomicUsize,
    apply_transpose_calls: AtomicUsize,
    row_chunk_calls: AtomicUsize,
}

impl LinearOperator for MatvecCountingOperator {
    fn nrows(&self) -> usize {
        self.values.nrows()
    }

    fn ncols(&self) -> usize {
        self.values.ncols()
    }

    fn apply(&self, vector: &Array1<f64>) -> Array1<f64> {
        self.apply_calls.fetch_add(1, Ordering::SeqCst);
        self.values.dot(vector)
    }

    fn apply_transpose(&self, vector: &Array1<f64>) -> Array1<f64> {
        self.apply_transpose_calls.fetch_add(1, Ordering::SeqCst);
        self.values.t().dot(vector)
    }

    fn diag_xtw_x(&self, weights: &Array1<f64>) -> Result<Array2<f64>, String> {
        let weighted = &self.values * &weights.view().insert_axis(Axis(1));
        Ok(self.values.t().dot(&weighted))
    }
}

impl DenseDesignOperator for MatvecCountingOperator {
    fn row_chunk_into(
        &self,
        rows: Range<usize>,
        mut out: ArrayViewMut2<'_, f64>,
    ) -> Result<(), MatrixMaterializationError> {
        self.row_chunk_calls.fetch_add(1, Ordering::SeqCst);
        out.assign(&self.values.slice(s![rows, ..]));
        Ok(())
    }

    fn to_dense(&self) -> Array2<f64> {
        // SAFETY: test-only mock; reaching to_dense means the transform densified its inner design.
        panic!("MatvecCountingOperator::to_dense must not be used")
    }
}

/// Over an operator-backed inner design (the sparse arm of the smooth
/// transform wraps its `SparseDesignMatrix` this way), each outer matvec is
/// exactly one inner matvec through `T`, with no row chunks and no cached `X · T`.
#[test]
fn coefficient_transform_operator_takes_one_inner_matvec_per_outer_matvec() {
    let values = array![[1.0, 0.0, 2.0], [0.0, -1.5, 0.5], [3.0, 0.25, 0.0], [0.0, 1.0, -2.0]];
    let transform = array![[0.5, -1.0], [1.0, 0.25], [-0.75, 2.0]];
    let expected = values.dot(&transform);
    let inner = Arc::new(MatvecCountingOperator {
        values,
        apply_calls: AtomicUsize::new(0),
        apply_transpose_calls: AtomicUsize::new(0),
        row_chunk_calls: AtomicUsize::new(0),
    });
    let op = CoefficientTransformOperator::new(DenseDesignMatrix::from(Arc::clone(&inner)), transform)
        .expect("coefficient transform operator");
    let dense_design = DenseDesignMatrix::from(Arc::new(op));

    let beta = array![0.5, -2.0];
    for _ in 0..3 {
        let got = dense_design.apply(&beta);
        for (got_i, want_i) in got.iter().zip(expected.dot(&beta).iter()) {
            assert!((got_i - want_i).abs() < 1e-12);
        }
    }
    let residual = array![1.0, -1.0, 0.5, 2.0];
    for _ in 0..2 {
        let got = dense_design.apply_transpose(&residual);
        for (got_i, want_i) in got.iter().zip(expected.t().dot(&residual).iter()) {
            assert!((got_i - want_i).abs() < 1e-12);
        }
    }
    assert_eq!(
        inner.apply_calls.load(Ordering::SeqCst),
        3,
        "each X · T β must be one inner X (T β)"
    );
    assert_eq!(
        inner.apply_transpose_calls.load(Ordering::SeqCst),
        2,
        "each (X · T)ᵀ r must be one inner Xᵀ r followed by Tᵀ"
    );
    assert_eq!(
        inner.row_chunk_calls.load(Ordering::SeqCst),
        0,
        "a matvec over an operator-backed inner must not stream its rows"
    );
    assert!(
        dense_design.as_dense_ref().is_none(),
        "an operator-backed inner must never populate the X · T cache"
    );
}

#[test]
fn sparse_factorized_solve_matches_dense_operator_solve() {
    let triplets = vec![
        Triplet::new(0usize, 0usize, 1.0),
        Triplet::new(1, 0, 2.0),
        Triplet::new(1, 1, -1.0),
        Triplet::new(2, 1, 3.0),
        Triplet::new(2, 2, 0.5),
    ];
    let sparse = SparseColMat::try_new_from_triplets(3, 3, &triplets)
        .expect("sparse design should build");
    let sparse_design = DesignMatrix::from(sparse);
    // `to_dense` charges the process-global ledger; see `LEDGER_PRESSURE`.
    let ledger = ledger_read_guard();
    assert_eq!(*ledger, (), "ledger read guard is held for this test");
    let dense_design = DesignMatrix::Dense(crate::matrix::DenseDesignMatrix::from(
        sparse_design.to_dense(),
    ));
    let weights = array![1.5, 0.75, 2.0];
    let rhs = array![1.0, -0.5, 2.0];
    let penalty = Array2::from_diag(&array![0.25, 0.5, 0.75]);

    let sparse_sol = sparse_design
        .solve_system_with_ridge_floor(&weights, &rhs, Some(&penalty), 0.0)
        .expect("sparse solve should factorize natively");
    let dense_sol = dense_design
        .solve_system_with_ridge_floor(&weights, &rhs, Some(&penalty), 0.0)
        .expect("dense solve should factorize");

    for i in 0..rhs.len() {
        assert!(
            (sparse_sol[i] - dense_sol[i]).abs() < 1e-10,
            "solution mismatch at {i}: sparse={} dense={}",
            sparse_sol[i],
            dense_sol[i]
        );
    }
}

#[test]
fn policy_solve_answers_the_penalized_normal_equations_on_a_wide_design() {
    // p = 64 > 3·n with n = 8 Walsh rows: XᵀX has rank 8 and a constant diagonal,
    // so XᵀX + ½I has at most nine distinct eigenvalues and the CG attempt can
    // answer within its products. Whichever route answers must solve the system.
    let (n, p) = (8usize, 64usize);
    let x = Array2::from_shape_fn((n, p), |(i, j)| {
        if (i & j).count_ones() % 2 == 0 { 1.0 } else { -1.0 }
    });
    let design = DesignMatrix::Dense(crate::matrix::DenseDesignMatrix::from(x.clone()));
    let weights = Array1::from_elem(n, 1.0);
    let penalty = Array2::<f64>::eye(p) * 0.5;
    let rhs = Array1::from_shape_fn(p, |j| (j as f64 * 0.37).sin());
    let beta = design
        .solve_system_with_ridge_floor(&weights, &rhs, Some(&penalty), 0.0)
        .expect("ridge-floored solve should answer a wide penalized system");
    let residual = (x.t().dot(&x) + &penalty).dot(&beta) - &rhs;
    let relative = residual.dot(&residual).sqrt() / rhs.dot(&rhs).sqrt();
    assert!(relative < 1e-10, "relative residual {relative:e}");
}

#[test]
fn solve_system_stabilizes_indefinite_penalty_and_returns_finite_solution() {
    let design = DesignMatrix::Dense(crate::matrix::DenseDesignMatrix::from(array![
        [1.0, 0.0],
        [0.0, 0.0]
    ]));
    let weights = array![1.0, 1.0];
    let rhs = array![2.0, 0.0];
    let penalty = array![[0.0, 0.0], [0.0, -1e-12]];

    let beta = design
        .solve_system_with_ridge_floor(&weights, &rhs, Some(&penalty), 0.0)
        .expect("the solve should stabilize indefinite systems");

    assert!(beta.iter().all(|v| v.is_finite()));
    assert!((beta[0] - 2.0).abs() < 1e-10);
    assert!(beta[1].abs() < 1e-8);
}

#[test]
fn large_lazy_dense_materialization_streams_chunks_without_to_dense_fallback() {
    let n = 11_000usize;
    let p = 128usize;
    let op = Arc::new(ChunkOnlyOperator {
        n,
        p,
        row_chunk_calls: AtomicUsize::new(0),
        materialization_policy: None,
    });
    let design = DenseDesignMatrix::from(Arc::clone(&op));

    // `to_dense_arc` on a lazy operator routes through
    // `LazyDense::try_governed_dense_arc`, which charges the
    // process-global ledger and `panic_any`s on refusal; see
    // `LEDGER_PRESSURE`.
    let ledger = ledger_read_guard();
    assert_eq!(*ledger, (), "ledger read guard is held for this test");
    let dense = design.to_dense_arc();

    assert_eq!(dense.dim(), (n, p));
    assert!(
        op.row_chunk_calls.load(Ordering::SeqCst) > 1,
        "expected dense materialization to stream more than one row chunk"
    );
    for &(i, j) in &[(0, 0), (8_191, 127), (8_192, 0), (10_999, 64)] {
        assert_eq!(dense[[i, j]], op.value(i, j));
    }
    assert!(
        design.as_dense_ref().is_some(),
        "as_dense_ref must expose a populated LazyDense memo so storage certificates can observe it"
    );
}

#[test]
fn construction_policy_survives_nested_coefficient_and_block_operators() {
    let strict = ResourcePolicy::analytic_operator_required().material_policy();
    let op = Arc::new(ChunkOnlyOperator {
        n: 32,
        p: 2,
        row_chunk_calls: AtomicUsize::new(0),
        materialization_policy: Some(strict),
    });
    let inner = DenseDesignMatrix::from(Arc::clone(&op));
    let transformed = CoefficientTransformOperator::new(inner, Array2::<f64>::eye(2))
        .expect("coefficient transform");
    let block = BlockDesignOperator::new(vec![DesignBlock::Dense(DenseDesignMatrix::from(
        Arc::new(transformed),
    ))])
    .expect("block design");
    let design = DenseDesignMatrix::from(Arc::new(block));

    let error = design
        .try_to_dense_arc("nested construction-policy regression")
        .expect_err("strict construction policy must survive every wrapper");
    assert!(error.contains("construction policy requires streamed storage"));
    assert_eq!(op.row_chunk_calls.load(Ordering::SeqCst), 0);
    assert!(design.as_dense_ref().is_none());
}

#[test]
fn try_to_dense_by_chunks_writes_directly_into_output_slices() {
    let n = 11_000usize;
    let p = 128usize;
    let op = Arc::new(ChunkOnlyOperator {
        n,
        p,
        row_chunk_calls: AtomicUsize::new(0),
        materialization_policy: None,
    });
    let design = DesignMatrix::Dense(DenseDesignMatrix::from(Arc::clone(&op)));

    let dense = design
        .try_to_dense_by_chunks("large chunked regression")
        .expect("chunked materialization");

    assert_eq!(dense.dim(), (n, p));
    assert!(
        op.row_chunk_calls.load(Ordering::SeqCst) > 1,
        "expected direct chunked conversion to use bounded row chunks"
    );
    for &(i, j) in &[(1, 7), (4_096, 12), (8_193, 63), (10_998, 127)] {
        assert_eq!(dense[[i, j]], op.value(i, j));
    }
}

#[test]
fn tensor_product_design_operator_matches_dense_2d() {
    use super::DenseDesignOperator;

    // Two marginal B-spline-like bases: 10 rows, 4 and 3 columns.
    let n = 10;
    let q1 = 4;
    let q2 = 3;
    let mut b1 = Array2::<f64>::zeros((n, q1));
    let mut b2 = Array2::<f64>::zeros((n, q2));
    // Fill with simple hat-function-like patterns (sparse per row).
    for i in 0..n {
        let t1 = i as f64 / (n - 1) as f64 * (q1 - 1) as f64;
        let j1 = (t1.floor() as usize).min(q1 - 2);
        let frac1 = t1 - j1 as f64;
        b1[[i, j1]] = 1.0 - frac1;
        b1[[i, j1 + 1]] = frac1;

        let t2 = i as f64 / (n - 1) as f64 * (q2 - 1) as f64;
        let j2 = (t2.floor() as usize).min(q2 - 2);
        let frac2 = t2 - j2 as f64;
        b2[[i, j2]] = 1.0 - frac2;
        b2[[i, j2 + 1]] = frac2;
    }

    let op = TensorProductDesignOperator::new(vec![Arc::new(b1.clone()), Arc::new(b2.clone())])
        .expect("fixture marginals share a row count");

    // Build dense reference via explicit Kronecker row products.
    let p = q1 * q2;
    let mut dense = Array2::<f64>::zeros((n, p));
    for i in 0..n {
        for j1 in 0..q1 {
            for j2 in 0..q2 {
                dense[[i, j1 * q2 + j2]] = b1[[i, j1]] * b2[[i, j2]];
            }
        }
    }

    // Test to_dense.
    let op_dense = op.to_dense();
    let max_diff = (&op_dense - &dense)
        .iter()
        .map(|v: &f64| v.abs())
        .fold(0.0f64, f64::max);
    assert!(max_diff < 1e-14, "to_dense mismatch: max_diff={max_diff}");

    // Test apply.
    let beta = Array1::from_vec((0..p).map(|j| (j as f64 + 1.0) * 0.1).collect());
    let ref_result = dense.dot(&beta);
    let op_result = op.apply(&beta);
    let max_diff = (&op_result - &ref_result)
        .iter()
        .map(|v: &f64| v.abs())
        .fold(0.0f64, f64::max);
    assert!(max_diff < 1e-12, "apply mismatch: max_diff={max_diff}");

    // Test apply_transpose.
    let v = Array1::from_vec((0..n).map(|i| (i as f64 + 1.0) * 0.3).collect());
    let ref_xt_v = dense.t().dot(&v);
    let op_xt_v = op.apply_transpose(&v);
    let max_diff = (&op_xt_v - &ref_xt_v)
        .iter()
        .map(|v: &f64| v.abs())
        .fold(0.0f64, f64::max);
    assert!(
        max_diff < 1e-12,
        "apply_transpose mismatch: max_diff={max_diff}"
    );

    // Test diag_xtw_x.
    let w = Array1::from_vec((0..n).map(|i| 1.0 + i as f64 * 0.1).collect());
    let ref_xtwx = {
        let mut out = Array2::<f64>::zeros((p, p));
        for i in 0..n {
            for a in 0..p {
                for b in 0..p {
                    out[[a, b]] += w[i] * dense[[i, a]] * dense[[i, b]];
                }
            }
        }
        out
    };
    let op_xtwx = op
        .diag_xtw_x(&w)
        .expect("fixture design and weight vector share n rows");
    let max_diff = (&op_xtwx - &ref_xtwx)
        .iter()
        .map(|v: &f64| v.abs())
        .fold(0.0f64, f64::max);
    assert!(max_diff < 1e-10, "diag_xtw_x mismatch: max_diff={max_diff}");
}

#[test]
fn tensor_product_design_operator_3d() {
    use super::DenseDesignOperator;

    let n = 8;
    let dims = [3, 2, 2];
    let mut marginals: Vec<Array2<f64>> = Vec::new();
    for &q in &dims {
        let mut b = Array2::<f64>::zeros((n, q));
        for i in 0..n {
            let t = i as f64 / (n - 1) as f64 * (q - 1) as f64;
            let j = (t.floor() as usize).min(q - 2);
            let frac = t - j as f64;
            b[[i, j]] = 1.0 - frac;
            b[[i, j + 1]] = frac;
        }
        marginals.push(b);
    }

    let op = TensorProductDesignOperator::new(
        marginals.iter().map(|m| Arc::new(m.clone())).collect(),
    )
    .expect("fixture marginals share a row count");

    // Dense reference.
    let p: usize = dims.iter().copied().product();
    let mut dense = Array2::<f64>::zeros((n, p));
    for i in 0..n {
        for j0 in 0..dims[0] {
            for j1 in 0..dims[1] {
                for j2 in 0..dims[2] {
                    let col = j0 * dims[1] * dims[2] + j1 * dims[2] + j2;
                    dense[[i, col]] =
                        marginals[0][[i, j0]] * marginals[1][[i, j1]] * marginals[2][[i, j2]];
                }
            }
        }
    }

    let op_dense = op.to_dense();
    let max_diff = (&op_dense - &dense)
        .iter()
        .map(|v: &f64| v.abs())
        .fold(0.0f64, f64::max);
    assert!(
        max_diff < 1e-14,
        "3D to_dense mismatch: max_diff={max_diff}"
    );

    // Test round-trip: apply then apply_transpose.
    let beta = Array1::from_vec((0..p).map(|j| (j as f64).sin()).collect());
    let xb = op.apply(&beta);
    let xtxb = op.apply_transpose(&xb);
    let ref_xtxb = dense.t().dot(&dense.dot(&beta));
    let max_diff = (&xtxb - &ref_xtxb)
        .iter()
        .map(|v: &f64| v.abs())
        .fold(0.0f64, f64::max);
    assert!(max_diff < 1e-10, "3D X'Xβ mismatch: max_diff={max_diff}");
}

#[test]
fn sparse_weighted_crossprod_parallel_path_matches_dense_reference() {
    use faer::sparse::Triplet;

    let n = 4096;
    let p = 192;
    let mut triplets = Vec::with_capacity(n * 4);
    let mut dense = Array2::<f64>::zeros((n, p));
    for i in 0..n {
        let base = (i * 37) % p;
        for k in 0..4 {
            let col = (base + k * 11) % p;
            let val = ((i + 3 * k + 1) as f64).sin() * 0.25 + 0.5;
            triplets.push(Triplet::new(i, col, val));
            dense[[i, col]] = val;
        }
    }
    let sparse = faer::sparse::SparseColMat::try_new_from_triplets(n, p, &triplets)
        .expect("fixture triplets lie inside the declared shape");
    let design = DesignMatrix::Sparse(SparseDesignMatrix::new(sparse));
    let weights = Array1::from_iter((0..n).map(|i| match i % 7 {
        0 => 0.0,
        r => 0.5 + r as f64 * 0.125,
    }));

    let got = <DesignMatrix as LinearOperator>::xt_diag_x_signed_op(
        &design,
        FiniteSignedWeightsView::try_from_array(&weights)
            .expect("fixture weights are finite and signed-representable"),
    )
    .expect("fixture design and weight vector share n rows");
    let mut reference = Array2::<f64>::zeros((p, p));
    for i in 0..n {
        let wi = weights[i];
        if wi == 0.0 {
            continue;
        }
        for a in 0..p {
            let xa = dense[[i, a]];
            if xa == 0.0 {
                continue;
            }
            for b in 0..p {
                reference[[a, b]] += wi * xa * dense[[i, b]];
            }
        }
    }
    let max_diff = (&got - &reference)
        .iter()
        .map(|v: &f64| v.abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_diff < 1e-10,
        "sparse xtwx mismatch: max_diff={max_diff}"
    );

    let got_diag = design
        .diag_gram(&weights)
        .expect("fixture design and weight vector share n rows");
    let ref_diag = reference.diag().to_owned();
    let max_diag_diff = (&got_diag - &ref_diag)
        .iter()
        .map(|v: &f64| v.abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_diag_diff < 1e-10,
        "sparse diag gram mismatch: max_diff={max_diag_diff}"
    );
}

#[test]
fn rowwise_kronecker_sparse_structured_xtwx_matches_dense_reference() {
    use faer::sparse::Triplet;

    let n = 2048;
    let p_cov = 64;
    let p_time = 6;
    let mut triplets = Vec::with_capacity(n * 3);
    let mut cov_dense = Array2::<f64>::zeros((n, p_cov));
    for i in 0..n {
        let base = (i * 17) % p_cov;
        for k in 0..3 {
            let col = (base + k * 7) % p_cov;
            let val = 0.2 + (((i + k) % 13) as f64) / 17.0;
            triplets.push(Triplet::new(i, col, val));
            cov_dense[[i, col]] = val;
        }
    }
    let cov_sparse = faer::sparse::SparseColMat::try_new_from_triplets(n, p_cov, &triplets)
        .expect("fixture triplets lie inside the declared shape");
    let cov = DesignMatrix::Sparse(SparseDesignMatrix::new(cov_sparse));
    let mut time = Array2::<f64>::zeros((n, p_time));
    for i in 0..n {
        for t in 0..p_time {
            time[[i, t]] = (((i + 1) * (t + 3)) as f64).cos() * 0.1 + 0.4;
        }
    }
    let op = RowwiseKroneckerOperator::new(cov, Arc::new(time.clone()))
        .expect("covariate and time marginals share n rows");
    let weights = Array1::from_iter((0..n).map(|i| 0.25 + ((i % 11) as f64) * 0.05));
    let got = op
        .diag_xtw_x(&weights)
        .expect("fixture design and weight vector share n rows");

    let p_total = p_cov * p_time;
    let mut reference = Array2::<f64>::zeros((p_total, p_total));
    for i in 0..n {
        for c1 in 0..p_cov {
            let x1 = cov_dense[[i, c1]];
            if x1 == 0.0 {
                continue;
            }
            for t1 in 0..p_time {
                let a = c1 * p_time + t1;
                let xa = x1 * time[[i, t1]];
                for c2 in 0..p_cov {
                    let x2 = cov_dense[[i, c2]];
                    if x2 == 0.0 {
                        continue;
                    }
                    for t2 in 0..p_time {
                        let b = c2 * p_time + t2;
                        reference[[a, b]] += weights[i] * xa * x2 * time[[i, t2]];
                    }
                }
            }
        }
    }
    let max_diff = (&got - &reference)
        .iter()
        .map(|v: &f64| v.abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_diff < 1e-9,
        "rowwise kronecker sparse xtwx mismatch: max_diff={max_diff}"
    );
}

#[test]
fn embedded_column_block_zero_row_local_materializes_empty_global_width() {
    let local = Array2::<f64>::zeros((0, 0));
    let out = EmbeddedColumnBlock::new(&local, 2..5, 7).materialize();
    assert_eq!(out.dim(), (0, 7));
}

/// gam#2684: a densification refusal must name the cap it compared against.
///
/// The refusal is `dense_bytes > limit`, and the message used to print only
/// `dense_bytes`. On a 300x12 design that reads
/// `300x12 (~0.00 GiB); use matrix-free or chunked code` — a size that is
/// obviously innocent (28,800 bytes) next to a limit that is not shown at
/// all. The reader cannot tell a real ceiling from a ceiling of ~0, and
/// those are opposite problems: the first is a genuine size refusal, the
/// second means the process could not size a budget and the fix lives at
/// the memory probe.
///
/// This pins the operands rather than the prose, so a future reword is free
/// but dropping either number is not.
#[test]
fn densification_refusal_names_both_operands_not_just_the_size() {
    // A deliberately near-zero cap, which is exactly the state a cgroup
    // probe failure produces (the governor fails closed to a zero budget by
    // design and "never silently inherits host capacity").
    let starved = ResourcePolicy {
        max_single_materialization_bytes: 0,
        ..ResourcePolicy::default_library()
    };
    let reason = super::materialize::panic_or_error_if_large_scale_mode_and_to_dense_called_with_policy(
        "unit_test", 300, 12, &starved,
    )
    .expect_err("a zero cap must refuse a 28,800-byte design");

    // The exact byte counts of BOTH operands, so neither can be hidden by
    // GiB rounding — 28,800 bytes renders as `0.00 GiB`, which is what made
    // the original message unreadable.
    assert!(
        reason.contains("28800"),
        "refusal must state the exact size in bytes: {reason}"
    );
    assert!(
        reason.contains("cap"),
        "refusal must name the cap it compared against: {reason}"
    );

    // Falsification guard for the assertions above: they must be capable of
    // failing. A cap comfortably above the request must NOT refuse at all,
    // so a message that always contained these substrings — or a predicate
    // that always refused — would be caught here.
    let roomy = ResourcePolicy {
        max_single_materialization_bytes: 1 << 30,
        ..ResourcePolicy::default_library()
    };
    super::materialize::panic_or_error_if_large_scale_mode_and_to_dense_called_with_policy(
        "unit_test", 300, 12, &roomy,
    )
    .expect("a 28,800-byte design must be admitted under a 1 GiB cap");

    // And the boundary is the comparison itself, not a rounded proxy: a cap
    // one byte below the request refuses, exactly at the request admits.
    // Without this, a limit compared in GiB would pass every assertion above
    // while still refusing 28,800 bytes against a 1 GiB ceiling.
    super::materialize::panic_or_error_if_large_scale_mode_and_to_dense_called_with_policy(
        "unit_test",
        300,
        12,
        &ResourcePolicy {
            max_single_materialization_bytes: 28_799,
            ..ResourcePolicy::default_library()
        },
    )
    .expect_err("one byte below the request must refuse");
    super::materialize::panic_or_error_if_large_scale_mode_and_to_dense_called_with_policy(
        "unit_test",
        300,
        12,
        &ResourcePolicy {
            max_single_materialization_bytes: 28_800,
            ..ResourcePolicy::default_library()
        },
    )
    .expect("exactly the request must be admitted");
}

#[test]
fn sparse_design_to_csr_arc_returns_some_for_well_formed_matrix() {
    let sparse = SparseColMat::try_new_from_triplets(
        4,
        3,
        &[
            Triplet::new(0, 0, 1.5),
            Triplet::new(1, 1, -2.0),
            Triplet::new(2, 2, 0.25),
            Triplet::new(3, 0, 4.0),
            Triplet::new(1, 2, 3.5),
        ],
    )
    .expect("Expected sparse constructor to accept a well-formed triplet list");

    let design = SparseDesignMatrix::new(sparse);
    let csr = design.to_csr_arc();

    assert!(
        csr.is_some(),
        "Expected to_csr_arc to return Some for a well-formed sparse matrix"
    );
}

#[test]
fn strict_policy_rejects_dense_materialization_with_helpful_message() {
    // Strict mode comes from the structural preset, not a row count.
    let policy = ResourcePolicy::analytic_operator_required();
    let err = super::materialize::panic_or_error_if_large_scale_mode_and_to_dense_called_with_policy(
        "TestOperator::to_dense",
        200_000,
        50,
        &policy,
    )
    .unwrap_err();
    // The error must name the operator (so users can find the missing analytic
    // path) and the policy mode (so the cause is unambiguous).
    assert!(
        err.contains("TestOperator::to_dense"),
        "expected operator name in error, got: {err}"
    );
    assert!(
        err.contains("AnalyticOperatorRequired"),
        "expected policy name in error, got: {err}"
    );
}

#[test]
fn default_library_admits_small_dense_materialization() {
    let policy =
        ResourcePolicy::for_problem(gam_runtime::resource::ProblemHints::default());
    // Small dense block (1k rows * 50 cols * 8 B = 400 KiB) is well under the
    // single-materialization cap and the policy is permissive, so the guard
    // returns Ok.
    super::materialize::panic_or_error_if_large_scale_mode_and_to_dense_called_with_policy(
        "TestOperator::to_dense",
        1_000,
        50,
        &policy,
    )
    .unwrap_or_else(|e| {
        panic!(
            "{} failed: {:?}",
            "small-data densification should be permitted", e
        )
    });
}

/// gnomon#2337: `row_chunk_matmul_into` is the row chunk times `rhs` in one
/// sequential GEMM, bit for bit, for every design type that does not keep an
/// association of its own: the materialized and lazy dense designs, sparse,
/// the reparameterized, random-effect, block, multi-channel, conditioned and
/// row-wise Kronecker operators, and `DesignMatrix` over dense and sparse. On
/// full, partial and one-row ranges and a one- and a four-column `rhs`. The
/// coefficient transform, which contracts `rhs` into its transform first, is
/// held to accuracy by the survival kernel's J·F gates instead.
#[test]
fn row_chunk_matmul_into_is_the_row_chunk_times_rhs_bitwise_2337() {
    let ledger = ledger_read_guard();
    assert_eq!(*ledger, (), "ledger read guard is held for this test");
    fn noise(i: usize, j: usize, salt: f64) -> f64 {
        ((i as f64 * 12.9898 + j as f64 * 78.233 + salt).sin() * 43758.5453).fract() - 0.5
    }
    fn sparse_of(dense: &Array2<f64>) -> SparseDesignMatrix {
        let triplets: Vec<Triplet<usize, usize, f64>> = dense
            .indexed_iter()
            .filter(|(_, value)| **value != 0.0)
            .map(|((i, j), value)| Triplet::new(i, j, *value))
            .collect();
        SparseDesignMatrix::new(
            SparseColMat::try_new_from_triplets(dense.nrows(), dense.ncols(), &triplets)
                .expect("sparse fixture"),
        )
    }
    let n = 37;
    let dense = Array2::from_shape_fn((n, 5), |(i, j)| noise(i, j, 1.0));
    let other = Array2::from_shape_fn((n, 3), |(i, j)| noise(i, j, 2.0));
    let holey = Array2::from_shape_fn((n, 5), |(i, j)| {
        if (i + 2 * j) % 3 == 0 {
            0.0
        } else {
            noise(i, j, 3.0)
        }
    });
    let dense_design = || DesignMatrix::Dense(DenseDesignMatrix::from(dense.clone()));
    let reparam = || {
        ReparamOperator::new(
            dense_design(),
            Arc::new(Array2::from_shape_fn((5, 3), |(i, j)| noise(i, j, 4.0))),
        )
    };
    let designs: Vec<(&str, Box<dyn DenseDesignOperator>)> = vec![
        (
            "dense materialized",
            Box::new(DenseDesignMatrix::from(dense.clone())),
        ),
        (
            "dense lazy",
            Box::new(DenseDesignMatrix::from(Arc::new(reparam()))),
        ),
        ("design dense", Box::new(dense_design())),
        (
            "design sparse",
            Box::new(DesignMatrix::Sparse(sparse_of(&holey))),
        ),
        ("reparam", Box::new(reparam())),
        (
            "random effect",
            Box::new(RandomEffectOperator::new(
                (0..n).map(|i| (i % 5 != 2).then_some(i % 4)).collect(),
                4,
            )),
        ),
        (
            "block",
            Box::new(
                BlockDesignOperator::new(vec![
                    DesignBlock::Dense(DenseDesignMatrix::from(dense.clone())),
                    DesignBlock::Sparse(sparse_of(&holey)),
                    DesignBlock::Intercept(n),
                ])
                .expect("block fixture"),
            ),
        ),
        (
            "multi-channel",
            Box::new(
                MultiChannelOperator::new(vec![
                    dense_design(),
                    DesignMatrix::Dense(DenseDesignMatrix::from(Array2::from_shape_fn(
                        (n, 5),
                        |(i, j)| noise(i, j, 5.0),
                    ))),
                ])
                .expect("multi-channel fixture"),
            ),
        ),
        (
            "conditioned",
            Box::new(ConditionedDesign::new(dense_design(), vec![(1, 0.25, 1.5)])),
        ),
        (
            "row-wise Kronecker",
            Box::new(
                RowwiseKroneckerOperator::new(
                    DesignMatrix::Sparse(sparse_of(&holey)),
                    Arc::new(other.clone()),
                )
                .expect("Kronecker fixture"),
            ),
        ),
    ];
    for (label, design) in &designs {
        let design: &dyn DenseDesignOperator = &**design;
        for rows in [0..n, 3..17, 20..21] {
            for rhs_cols in [1, 4] {
                let rhs = Array2::from_shape_fn((design.ncols(), rhs_cols), |(i, j)| {
                    noise(i, j, 6.0)
                });
                let mut chunk = Array2::<f64>::zeros((rows.len(), design.ncols()));
                design
                    .row_chunk_into(rows.clone(), chunk.view_mut())
                    .expect("row chunk");
                let mut expected = Array2::<f64>::zeros((rows.len(), rhs_cols));
                super::operator::sequential_matmul_into(chunk.view(), rhs.view(), expected.view_mut())
                    .expect("reference product");
                let mut got = Array2::<f64>::zeros((rows.len(), rhs_cols));
                design
                    .row_chunk_matmul_into(rows.clone(), rhs.view(), got.view_mut())
                    .expect("row chunk product");
                for (index, (a, b)) in got.iter().zip(expected.iter()).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "{label} rows {rows:?} rhs width {rhs_cols} entry {index}: {a:e} vs {b:e}"
                    );
                }
            }
        }
    }
}

/// #4113: the finished diagonal keeps every finite entry, sets rounding
/// drift below zero to zero, and refuses `NaN`, `+∞` and `−∞`. The old
/// `f64::max(0.0)` returned `0.0` for `NaN` and `−∞`.
#[test]
fn certified_quadratic_form_diag_refuses_non_finite_and_clamps_drift() {
    let kept = certified_quadratic_form_diag("Test", array![1.5, -1e-18, 0.0, 7.25])
        .expect("a finite diagonal is certified");
    assert_eq!(kept, array![1.5, 0.0, 0.0, 7.25]);
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let error = certified_quadratic_form_diag("Test", array![1.0, 2.0, bad])
            .expect_err("a non-finite diagonal entry has no variance");
        assert!(
            error.contains("Test::quadratic_form_diag") && error.contains("at row 2"),
            "error names the operator and the row: {error}"
        );
    }
}

/// #4113: a `NaN` in the middle matrix reaches `diag(X M Xᵀ)` on the dense,
/// sparse and one-hot random-effect paths, and each now returns an error
/// where it used to return a zero variance.
#[test]
fn quadratic_form_diag_refuses_non_finite_middle_on_dense_sparse_and_random_effect() {
    let x = array![[1.0, 2.0], [3.0, -1.0], [0.5, 4.0]];
    let mut middle = array![[2.0, 0.5], [0.5, 1.0]];
    middle[[1, 1]] = f64::NAN;

    let dense = DesignMatrix::Dense(DenseDesignMatrix::from(x.clone()));
    let error = DenseDesignOperator::quadratic_form_diag(&dense, &middle)
        .expect_err("dense diag(X M Xᵀ) with a NaN middle");
    assert!(error.contains("DenseDesignMatrix"), "{error}");

    let triplets: Vec<Triplet<usize, usize, f64>> = x
        .indexed_iter()
        .map(|((row, col), &value)| Triplet::new(row, col, value))
        .collect();
    let sparse = DesignMatrix::from(
        SparseColMat::try_new_from_triplets(3, 2, &triplets).expect("sparse fixture"),
    );
    let error = DenseDesignOperator::quadratic_form_diag(&sparse, &middle)
        .expect_err("sparse diag(X M Xᵀ) with a NaN middle");
    assert!(error.contains("SparseDesignMatrix"), "{error}");

    let random_effect = RandomEffectOperator::new(vec![Some(0), None, Some(1)], 2);
    let error = random_effect
        .quadratic_form_diag(&middle)
        .expect_err("random-effect diag(X M Xᵀ) with a NaN variance");
    assert!(error.contains("RandomEffectOperator"), "{error}");
    let mut negative_infinite = array![[2.0, 0.5], [0.5, 1.0]];
    negative_infinite[[0, 0]] = f64::NEG_INFINITY;
    let error = random_effect
        .quadratic_form_diag(&negative_infinite)
        .expect_err("random-effect diag(X M Xᵀ) with a −∞ variance");
    assert!(error.contains("-inf at row 0"), "{error}");
}

/// #4113: with a finite middle matrix the certified diagonal is exactly
/// `diag(X M Xᵀ)`. The fixture is dyadic, so every path is exact in `f64`.
#[test]
fn quadratic_form_diag_is_exact_for_finite_middle() {
    let x = array![[1.0, 2.0], [3.0, -1.0], [0.5, 4.0]];
    let middle = array![[2.0, 0.5], [0.5, 1.0]];
    let expected = array![8.0, 16.0, 18.5];

    let dense = DesignMatrix::Dense(DenseDesignMatrix::from(x.clone()));
    assert_eq!(
        DenseDesignOperator::quadratic_form_diag(&dense, &middle).expect("dense"),
        expected
    );

    let triplets: Vec<Triplet<usize, usize, f64>> = x
        .indexed_iter()
        .map(|((row, col), &value)| Triplet::new(row, col, value))
        .collect();
    let sparse = DesignMatrix::from(
        SparseColMat::try_new_from_triplets(3, 2, &triplets).expect("sparse fixture"),
    );
    assert_eq!(
        DenseDesignOperator::quadratic_form_diag(&sparse, &middle).expect("sparse"),
        expected
    );

    let random_effect = RandomEffectOperator::new(vec![Some(0), None, Some(1)], 2);
    assert_eq!(
        random_effect.quadratic_form_diag(&middle).expect("random effect"),
        array![2.0, 0.0, 1.0]
    );
}

/// Columns that are nearly equal lose their digits in a Gram matrix. In coordinates in which they
/// differ they keep them, whether the block stores its rows or computes them, and the block's
/// neighbours stay as they are.
#[test]
fn a_block_in_other_coordinates_is_squared_after_the_change() {
    let (n, p) = (700, 5);
    let apart = Array2::from_shape_fn((n, p), |(i, j)| (0.011 * (i * (j + 1)) as f64).cos());
    // `values = apart·R` with a condition of about 1e8, and `transform = R⁻¹`.
    let to_apart = Array2::from_shape_fn((p, p), |(i, j)| {
        if j < i { 0.0 } else { 100.0_f64.powi(-(i as i32)) * (1.0 + 0.1 * j as f64) }
    });
    let values = apart.dot(&to_apart);
    let transform = crate::decompose::solve(to_apart.view(), Array2::eye(p).view()).unwrap();
    let levels = RandomEffectOperator::new((0..n).map(|i| Some(i % 3)).collect(), 3);
    let levels = Arc::new(levels);
    let design = |block: DenseDesignMatrix| {
        let blocks = vec![
            DesignBlock::Intercept(n),
            DesignBlock::Dense(block),
            DesignBlock::RandomEffect(Arc::clone(&levels)),
        ];
        let design = BlockDesignOperator::new(blocks).unwrap();
        DesignMatrix::Dense(DenseDesignMatrix::from(Arc::new(design)))
    };
    let wanted = design(DenseDesignMatrix::from(apart.clone())).to_dense();
    let weights = Array1::from_shape_fn(n, |i| (0.3 * i as f64).sin() + 0.4);
    let gram = wanted.t().dot(&(&wanted * &weights.view().insert_axis(Axis(1))));
    let near = |name: &str, found: &Array2<f64>, wanted: &Array2<f64>, error: f64| {
        let off = (found - wanted).iter().fold(0.0_f64, |m, d| m.max(d.abs()));
        assert!(off < error, "{name}: off by {off}");
    };

    let computed = MatvecCountingOperator {
        values: values.clone(),
        apply_calls: AtomicUsize::new(0),
        apply_transpose_calls: AtomicUsize::new(0),
        row_chunk_calls: AtomicUsize::new(0),
    };
    let stored = design(DenseDesignMatrix::from(values));
    let computed = design(DenseDesignMatrix::from(Arc::new(computed)));
    for (name, given) in [("stored", stored), ("computed", computed)] {
        assert!(!given.holds_dense_block(&(0..p)), "{name}: no block has these columns");
        assert!(!given.holds_dense_block(&(p + 1..p + 4)), "{name}: levels are not dense");
        let found = given.with_coordinates(&(1..p + 1), &transform).expect("the dense block");
        near(name, &found.diag_xtw_x(&weights).unwrap(), &gram, 1e-4);
        near(name, &found.try_row_chunk(0..n).unwrap(), &wanted, 1e-7);
        let vector = Array1::from_shape_fn(p + 4, |j| 1.0 - 0.2 * j as f64);
        let product = |v: Array1<f64>| v.insert_axis(Axis(1));
        near(name, &product(found.apply(&vector)), &product(wanted.dot(&vector)), 1e-6);
        let transposed = found.apply_transpose(&weights);
        near(name, &product(transposed), &product(wanted.t().dot(&weights)), 1e-5);
    }
}
