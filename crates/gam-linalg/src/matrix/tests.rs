//! Every design is held to one law: its products are those of the matrix it stands for.

use crate::faer_ndarray::fast_xt_diag_y;
use super::materialize::allow_dense;
use super::operator::{certified_quadratic_form_diag, sequential_matmul_into};
use super::*;
use faer::sparse::{SparseColMat, SymbolicSparseColMat, Triplet};
use gam_runtime::resource::{MaterializationPolicy, MatrixMaterializationError, ResourcePolicy};
use ndarray::{Array1, Array2, ArrayViewMut2, Axis, array, concatenate, s};
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Deterministic values in `(-0.5, 0.5)`.
fn noise(i: usize, j: usize, salt: f64) -> f64 {
    ((i as f64 * 12.9898 + j as f64 * 78.233 + salt).sin() * 43758.5453).fract() - 0.5
}

fn matrix(rows: usize, cols: usize, salt: f64) -> Array2<f64> {
    Array2::from_shape_fn((rows, cols), |(i, j)| noise(i, j, salt))
}

fn column(values: Array1<f64>) -> Array2<f64> {
    values.insert_axis(Axis(1))
}

fn dense(x: &Array2<f64>) -> DenseDesignMatrix {
    DenseDesignMatrix::from(x.clone())
}

fn sparse(x: &Array2<f64>) -> SparseDesignMatrix {
    let entries: Vec<_> = x
        .indexed_iter()
        .filter(|(_, value)| **value != 0.0)
        .map(|((i, j), &value)| Triplet::new(i, j, value))
        .collect();
    SparseDesignMatrix::new(
        SparseColMat::try_new_from_triplets(x.nrows(), x.ncols(), &entries).expect("entries"),
    )
}

/// `A[i, :] ⊗ B[i, :]` in every row.
fn rows_times_rows(a: &Array2<f64>, b: &Array2<f64>) -> Array2<f64> {
    let q = b.ncols();
    Array2::from_shape_fn((a.nrows(), a.ncols() * q), |(i, j)| a[[i, j / q]] * b[[i, j % q]])
}

/// A design beside the matrix it stands for, written out from the same numbers.
struct Case {
    name: &'static str,
    design: Box<dyn DenseDesignOperator>,
    x: Array2<f64>,
    /// `rows · rhs` contracts `rhs` into a factor of the design first, so it is not the product
    /// with the written-out rows to the last bit.
    contracts_first: bool,
}

impl Case {
    fn new(name: &'static str, design: impl DenseDesignOperator + 'static, x: Array2<f64>) -> Self {
        Self { name, design: Box::new(design), x, contracts_first: false }
    }
}

/// Every kind of design, over more rows than an operator streams at a time.
fn cases() -> Vec<Case> {
    let n = 600;
    let (a, b, c) = (matrix(n, 5, 1.0), matrix(n, 3, 2.0), matrix(n, 2, 3.0));
    let holey =
        Array2::from_shape_fn((n, 5), |(i, j)| if (i + 2 * j) % 3 == 0 { 0.0 } else { noise(i, j, 4.0) });
    let turn = matrix(5, 3, 5.0);
    let levels = |count: usize| {
        let ids: Vec<Option<usize>> = (0..n).map(|i| (i % 11 != 3).then_some(i * i % count)).collect();
        let x = Array2::from_shape_fn((n, count), |(i, j)| f64::from(u8::from(ids[i] == Some(j))));
        (RandomEffectOperator::new(ids, count), x)
    };
    let (few, few_x) = levels(4);
    let (many, many_x) = levels(7);
    let reparam =
        || ReparamOperator::new(DesignMatrix::Dense(dense(&a)), Arc::new(turn.clone()));
    let transformed = |inner: DenseDesignMatrix| {
        CoefficientTransformOperator::new(inner, turn.clone()).expect("transform")
    };
    let blocks = vec![
        DesignBlock::Intercept(n),
        DesignBlock::RandomEffect(Arc::new(few.clone())),
        DesignBlock::Dense(dense(&b)),
        DesignBlock::Sparse(sparse(&holey)),
        DesignBlock::Dense(DenseDesignMatrix::from(Arc::new(reparam()))),
        DesignBlock::RandomEffect(Arc::new(many)),
        DesignBlock::Dense(dense(&c)),
    ];
    let ones = Array2::<f64>::ones((n, 1));
    let turned = a.dot(&turn);
    let beside = concatenate![Axis(1), ones, few_x, b, holey, turned, many_x, c];
    let channels = vec![DesignMatrix::Dense(dense(&a)), DesignMatrix::Sparse(sparse(&holey))];
    // The mean of the first column exceeds its scale and that of the second does not: the Gram
    // matrix centres the one before it squares and corrects the other afterwards.
    let units = vec![(0, -5.0, 2.0), (1, 0.25, 1.5)];
    let mut conditioned = a.clone();
    for &(j, mean, scale) in &units {
        conditioned.column_mut(j).mapv_inplace(|value| (value - mean) / scale);
    }
    let marginals = |parts: &[&Array2<f64>]| {
        tensor_product_design(parts.iter().map(|&part| DesignMatrix::from(part)).collect())
            .expect("marginals")
    };
    let by_time = |covariates: DesignMatrix| {
        RowwiseKroneckerOperator::new(covariates, Arc::new(b.clone())).expect("both factors")
    };
    vec![
        Case::new("dense", dense(&a), a.clone()),
        Case::new("dense design", DesignMatrix::Dense(dense(&a)), a.clone()),
        Case::new("sparse design", DesignMatrix::Sparse(sparse(&holey)), holey.clone()),
        Case::new("reparameterized", reparam(), turned.clone()),
        Case::new("lazy", DenseDesignMatrix::from(Arc::new(reparam())), turned.clone()),
        Case {
            contracts_first: true,
            ..Case::new("transformed dense", transformed(dense(&a)), turned.clone())
        },
        Case {
            contracts_first: true,
            ..Case::new(
                "transformed sparse",
                transformed(DenseDesignMatrix::from(Arc::new(DesignMatrix::Sparse(sparse(&holey))))),
                holey.dot(&turn),
            )
        },
        Case::new("levels", few, few_x),
        Case::new("blocks", BlockDesignOperator::new(blocks).expect("blocks"), beside),
        Case::new(
            "channels",
            MultiChannelOperator::new(channels).expect("channels"),
            concatenate![Axis(0), a, holey],
        ),
        Case::new(
            "conditioned",
            ConditionedDesign::new(DesignMatrix::Dense(dense(&a)), units),
            conditioned,
        ),
        Case::new("two marginals", marginals(&[&a, &b]), rows_times_rows(&a, &b)),
        Case::new(
            "three marginals",
            marginals(&[&a, &b, &c]),
            rows_times_rows(&rows_times_rows(&a, &b), &c),
        ),
        Case::new(
            "dense by time",
            by_time(DesignMatrix::Dense(dense(&a))),
            rows_times_rows(&a, &b),
        ),
        Case::new(
            "sparse by time",
            by_time(DesignMatrix::Sparse(sparse(&holey))),
            rows_times_rows(&holey, &b),
        ),
    ]
}

/// The weights have both signs, as those of an observed Hessian do. A weight that is no number is
/// refused with its row, and so is a variance that is none (#4113).
#[test]
fn the_products_of_a_design_are_those_of_its_matrix() {
    for Case { name, design, x, contracts_first } in cases() {
        let (n, p) = x.dim();
        assert_eq!((design.nrows(), design.ncols()), (n, p), "{name}");
        let same = |what: &str, got: Array2<f64>, want: Array2<f64>| {
            assert_eq!(got.dim(), want.dim(), "{name}: {what}");
            for (at, &want) in want.indexed_iter() {
                let gap = (got[at] - want).abs();
                assert!(gap <= 1e-11 * (1.0 + want.abs()), "{name}: {what} at {at:?} is off by {gap:e}");
            }
        };
        let beta = Array1::from_shape_fn(p, |j| noise(j, 1, 7.0));
        let probe = Array1::from_shape_fn(n, |i| noise(i, 2, 7.0));
        let mut weights = Array1::from_shape_fn(n, |i| noise(i, 3, 7.0));
        let weighted = &x * &weights.view().insert_axis(Axis(1));
        let gram = x.t().dot(&weighted);
        let root = matrix(p, p, 8.0);
        let mut middle = root.dot(&root.t());
        let variances = (&x.dot(&middle) * &x).sum_axis(Axis(1));
        let some = [p - 1, 0, p - 1];

        same("Xβ", column(design.apply(&beta)), column(x.dot(&beta)));
        same("Xᵀv", column(design.apply_transpose(&probe)), column(x.t().dot(&probe)));
        same("XᵀWX", design.diag_xtw_x(&weights).expect("Gram"), gram.clone());
        let diagonal = design.diag_gram(&weights).expect("its diagonal");
        same("the diagonal of XᵀWX", column(diagonal), column(gram.diag().to_owned()));
        let response = design.compute_xtwy(&weights, &probe).expect("response");
        same("XᵀWy", column(response), column(weighted.t().dot(&probe)));
        let got = design.quadratic_form_diag(&middle).expect("variances");
        same("the diagonal of XMXᵀ", column(got), column(variances));
        same("columns", design.apply_columns(&some), x.select(Axis(1), &some));

        for rows in [0..n, 3..17, 20..21] {
            let chunk = design.try_row_chunk(rows.clone()).expect("rows");
            same("rows", chunk.clone(), x.slice(s![rows.clone(), ..]).to_owned());
            for width in [1, 4] {
                let rhs = matrix(p, width, 9.0);
                let mut want = Array2::<f64>::zeros((rows.len(), width));
                let mut got = want.clone();
                sequential_matmul_into(chunk.view(), rhs.view(), want.view_mut()).expect("reference");
                design.row_chunk_matmul_into(rows.clone(), rhs.view(), got.view_mut()).expect("product");
                if contracts_first {
                    same("rows times a matrix", got, want);
                } else {
                    assert_eq!(words(&got), words(&want), "{name}: rows {rows:?} times {width} columns");
                }
            }
        }

        weights[1] = f64::NAN;
        weights[2] = f64::INFINITY;
        for refused in [
            design.diag_xtw_x(&weights).unwrap_err(),
            design.diag_gram(&weights).unwrap_err(),
            design.compute_xtwy(&weights, &probe).unwrap_err(),
        ] {
            assert!(refused.contains("row 1"), "{name}: {refused}");
        }
        middle[[0, 0]] = f64::NAN;
        assert!(design.quadratic_form_diag(&middle).is_err(), "{name}: a variance that is no number");
    }
}

/// #4113: rounding below zero is zero, and `f64::max` would have made zero of `NaN` and `−∞` too.
/// A stored row, a stored list of its nonzeros and a computed row, and every pair of them.
#[test]
fn one_row_adds_what_the_row_of_its_matrix_adds() {
    let (n, p, row, alpha) = (30, 5, 17, -1.75);
    let full = matrix(n, p, 1.0);
    let holes = |step: usize| {
        Array2::from_shape_fn((n, p), |(i, j)| if (i + step * j) % 3 == 0 { 0.0 } else { noise(i, j, 4.0) })
    };
    let (some, others, turn) = (holes(1), holes(2), matrix(p, p, 5.0));
    let computed = ReparamOperator::new(DesignMatrix::Dense(dense(&full)), Arc::new(turn.clone()));
    let designs = [
        (DesignMatrix::Dense(dense(&full)), full.clone()),
        (DesignMatrix::Sparse(sparse(&some)), some),
        (DesignMatrix::Sparse(sparse(&others)), others),
        (DesignMatrix::Dense(DenseDesignMatrix::from(Arc::new(computed))), full.dot(&turn)),
    ];
    let near = |got: Array2<f64>, want: Array2<f64>| {
        assert_eq!(got.dim(), want.dim());
        let furthest = (got - want).iter().fold(0.0_f64, |most, gap| most.max(gap.abs()));
        assert!(furthest <= 32.0 * f64::EPSILON, "off by {furthest:e}");
    };
    let start = matrix(p, p, 6.0);
    for (left, x) in &designs {
        let x = x.row(row);
        let first = start.row(0).to_owned();
        near(array![[left.dot_row(row, &first)]], array![[x.dot(&first)]]);
        let mut sum = first.clone();
        left.axpy_row_into(row, alpha, &mut sum.view_mut()).expect("a row of five");
        near(column(sum), column(&first + &(&x * alpha)));
        let mut square = start.clone();
        left.syr_row_into_view(row, alpha, square.view_mut()).expect("five by five");
        let outer = |y: ndarray::ArrayView1<'_, f64>| {
            Array2::from_shape_fn((p, p), |(i, j)| start[[i, j]] + alpha * x[i] * y[j])
        };
        near(square, outer(x));
        for (right, y) in &designs {
            let y = y.row(row);
            let mut product = start.clone();
            left.row_outer_into_view(row, right, alpha, product.view_mut()).expect("five by five");
            near(product, outer(y));
        }
        assert!(left.syr_row_into_view(row, alpha, Array2::zeros((p, p + 1)).view_mut()).is_err());
    }
}

#[test]
fn a_variance_is_finite_and_not_negative() {
    let kept = certified_quadratic_form_diag("Test", array![1.5, -1e-18, 0.0, 7.25]).expect("finite");
    assert_eq!(kept, array![1.5, 0.0, 0.0, 7.25]);
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let refused = certified_quadratic_form_diag("Test", array![1.0, 2.0, bad]).unwrap_err();
        assert!(refused.contains("Test") && refused.contains("at row 2"), "{refused}");
    }
}

fn words(x: &Array2<f64>) -> Vec<u64> {
    x.iter().map(|value| value.to_bits()).collect()
}

/// The sums over rows are split by the shape alone, so they carry the same words at every pool
/// width, and they are those of one serial pass to rounding.
#[test]
fn sums_over_rows_do_not_depend_on_the_number_of_threads() {
    let (n, p) = (200_000, 40);
    let weights = Array1::from_shape_fn(n, |i| noise(i, 0, 1.0) + 0.2);
    let (left, right) = (matrix(60_000, 20, 2.0), matrix(60_000, 7, 3.0));
    let few = weights.slice(s![..60_000]).to_owned();
    // Four entries per row at shifting columns: banded, so the products take the sparse kernels
    // rather than densifying.
    let banded = Array2::from_shape_fn((n, p), |(i, j)| {
        let lane = j.wrapping_sub(i * 3 % (p - 4));
        if lane < 4 { noise(i, lane, 4.0) + 1.0 } else { 0.0 }
    });
    let design = DesignMatrix::Sparse(sparse(&banded));
    let beta = Array1::from_shape_fn(p, |j| noise(j, 0, 5.0));
    let response = banded.dot(&beta);
    let weighted = |x: &Array2<f64>, w: &Array1<f64>| x * &w.view().insert_axis(Axis(1));
    let gram = banded.t().dot(&weighted(&banded, &weights));
    type Product<'a> = Box<dyn Fn() -> Array2<f64> + Sync + 'a>;
    let products: [(&str, Product<'_>, Array2<f64>); 6] = [
        (
            "dense AᵀWB",
            Box::new(|| fast_xt_diag_y(&left, &few, &right)),
            left.t().dot(&weighted(&right, &few)),
        ),
        (
            "sparse XᵀWX",
            Box::new(|| design.diag_xtw_x(&weights).expect("Gram")),
            gram.clone(),
        ),
        (
            "its diagonal",
            Box::new(|| column(design.diag_gram(&weights).expect("diagonal"))),
            column(gram.diag().to_owned()),
        ),
        ("sparse Xβ", Box::new(|| column(design.apply(&beta))), column(response.clone())),
        (
            "sparse Xᵀv",
            Box::new(|| column(design.apply_transpose(&weights))),
            column(banded.t().dot(&weights)),
        ),
        (
            "sparse XᵀWy",
            Box::new(|| column(design.compute_xtwy(&weights, &response).expect("response"))),
            column(gram.dot(&beta)),
        ),
    ];
    let on = |threads: usize, product: &Product<'_>| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().expect("pool");
        pool.install(product)
    };
    for (name, product, serial) in &products {
        let alone = on(1, product);
        for (got, want) in alone.iter().zip(serial) {
            assert!((got - want).abs() <= 1e-9 * (1.0 + want.abs()), "{name}: {got} against {want}");
        }
        for threads in [2, 3, 8] {
            assert!(words(&alone) == words(&on(threads, product)), "{name} on {threads} threads");
        }
    }
}

/// A sparse design and one that is computed row by row, over more rows than one chunk holds.
#[test]
fn two_designs_are_crossed_a_chunk_of_rows_at_a_time() {
    let n = 200_000;
    let (a, b, turn) = (matrix(n, 5, 1.0), matrix(n, 4, 2.0), matrix(4, 3, 3.0));
    let weights = Array1::from_shape_fn(n, |i| noise(i, 0, 4.0));
    let left = DesignMatrix::Sparse(sparse(&a));
    let computed = ReparamOperator::new(DesignMatrix::Dense(dense(&b)), Arc::new(turn.clone()));
    let right = DesignMatrix::Dense(DenseDesignMatrix::from(Arc::new(computed)));
    let crossed = left.weighted_cross(&weights, &right).expect("cross product");
    let mirrored = right.weighted_cross(&weights, &left).expect("cross product");
    let want = a.t().dot(&(b.dot(&turn) * &weights.view().insert_axis(Axis(1))));
    assert_eq!(crossed.dim(), want.dim());
    for (at, &want) in want.indexed_iter() {
        assert!((crossed[at] - want).abs() <= 1e-9 * (1.0 + want.abs()), "{at:?}");
        assert!((mirrored[(at.1, at.0)] - want).abs() <= 1e-9 * (1.0 + want.abs()), "{at:?} mirrored");
    }
    let shorter = left.weighted_cross(&weights, &DesignMatrix::from(turn));
    assert!(shorter.unwrap_err().contains("200000 rows on the left and 4 on the right"));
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

/// Counts what is asked of a design whose dense form must never be asked for.
struct Counting {
    values: Array2<f64>,
    policy: Option<MaterializationPolicy>,
    forward: AtomicUsize,
    backward: AtomicUsize,
    chunks: AtomicUsize,
}

impl Counting {
    fn new(values: Array2<f64>, policy: Option<MaterializationPolicy>) -> Arc<Self> {
        let [forward, backward, chunks] = [0; 3].map(AtomicUsize::new);
        Arc::new(Self { values, policy, forward, backward, chunks })
    }

    /// The forward products, the transposed ones and the row chunks since the last question.
    fn asked(&self) -> [usize; 3] {
        [&self.forward, &self.backward, &self.chunks].map(|count| count.swap(0, Ordering::SeqCst))
    }
}

impl LinearOperator for Counting {
    fn nrows(&self) -> usize {
        self.values.nrows()
    }

    fn ncols(&self) -> usize {
        self.values.ncols()
    }

    fn apply(&self, vector: &Array1<f64>) -> Array1<f64> {
        self.forward.fetch_add(1, Ordering::SeqCst);
        self.values.dot(vector)
    }

    fn apply_transpose(&self, vector: &Array1<f64>) -> Array1<f64> {
        self.backward.fetch_add(1, Ordering::SeqCst);
        self.values.t().dot(vector)
    }

    fn diag_xtw_x(&self, weights: &Array1<f64>) -> Result<Array2<f64>, String> {
        Ok(fast_xt_diag_y(&self.values, weights, &self.values))
    }
}

impl DenseDesignOperator for Counting {
    fn materialization_policy(&self) -> Option<MaterializationPolicy> {
        self.policy.clone()
    }

    fn row_chunk_into(
        &self,
        rows: Range<usize>,
        mut out: ArrayViewMut2<'_, f64>,
    ) -> Result<(), MatrixMaterializationError> {
        self.chunks.fetch_add(1, Ordering::SeqCst);
        out.assign(&self.values.slice(s![rows, ..]));
        Ok(())
    }

    fn apply_columns(&self, cols: &[usize]) -> Array2<f64> {
        self.values.select(Axis(1), cols)
    }

    fn to_dense(&self) -> Array2<f64> {
        panic!("the dense form of a streamed design was asked for")
    }
}

#[test]
fn a_composed_design_asks_its_parts_for_no_more_than_it_needs() {
    let part = Counting::new(matrix(6, 3, 1.0), None);
    let lazy = || DenseDesignMatrix::from(Arc::clone(&part));

    let blocks =
        BlockDesignOperator::new(vec![DesignBlock::Intercept(6), DesignBlock::Dense(lazy())])
            .expect("blocks");
    blocks.apply_columns(&[3, 0, 1]);
    assert_eq!(part.asked(), [0, 0, 0], "columns are read, not multiplied out");
    blocks.try_row_chunk(1..4).expect("rows");
    assert_eq!(part.asked(), [0, 0, 1]);

    let channels =
        MultiChannelOperator::new(vec![DesignMatrix::Dense(lazy()), DesignMatrix::Dense(lazy())])
            .expect("channels");
    channels.try_row_chunk(4..8).expect("rows of both channels");
    assert_eq!(part.asked(), [0, 0, 2]);

    // One product with the inner design per product with the transformed one, and no `X·T`.
    let transform = |inner| {
        let design = CoefficientTransformOperator::new(inner, matrix(3, 2, 2.0)).expect("transform");
        DenseDesignMatrix::from(Arc::new(design))
    };
    let transformed = transform(lazy());
    transformed.apply(&array![0.5, -2.0]);
    transformed.apply_transpose(&Array1::ones(6));
    assert_eq!(part.asked(), [1, 1, 0]);
    assert!(transformed.as_dense_ref().is_none());

    // Over a dense inner design `X·T` is formed once, and a block design finds it.
    let stored = transform(dense(&part.values));
    stored.apply_transpose(&Array1::ones(6));
    assert!(stored.as_dense_ref().is_some());
}

/// A design is written out in row chunks, only within the byte limit, and never where the policy
/// it was built under wants it streamed.
#[test]
fn a_design_is_written_out_within_its_policy() {
    let large = Counting::new(matrix(11_000, 128, 1.0), None);
    let lazy = || DenseDesignMatrix::from(Arc::clone(&large));
    let chunked = DesignMatrix::Dense(lazy()).try_to_dense_by_chunks("test").expect("dense");
    assert_eq!(chunked, large.values);
    assert!(large.asked()[2] > 1, "written out in one piece");
    let lazy = lazy();
    assert_eq!(*lazy.to_dense_arc(), large.values);
    assert!(large.asked()[2] > 1, "written out in one piece");
    assert!(lazy.as_dense_ref().is_some(), "written out twice");

    let streamed = ResourcePolicy::analytic_operator_required();
    let part = Counting::new(matrix(32, 2, 1.0), Some(streamed.material_policy()));
    let transformed =
        CoefficientTransformOperator::new(DenseDesignMatrix::from(Arc::clone(&part)), Array2::eye(2))
            .expect("transform");
    let block = DesignBlock::Dense(DenseDesignMatrix::from(Arc::new(transformed)));
    let nested = DenseDesignMatrix::from(Arc::new(BlockDesignOperator::new(vec![block]).expect("block")));
    let refused = nested.try_to_dense_arc("test").expect_err("a streamed design");
    assert!(refused.contains("requires that it is streamed"), "{refused}");
    assert_eq!(part.asked(), [0, 0, 0]);
    let small = DenseDesignMatrix::from(matrix(300, 12, 1.0));
    let refused = allow_dense(&small, &streamed, "Some::design").unwrap_err();
    assert!(refused.contains("Some::design") && refused.contains("streamed"), "{refused}");

    // #2684: a refusal states both numbers exactly.
    let limit = |bytes: usize| ResourcePolicy {
        max_single_materialization_bytes: bytes,
        ..ResourcePolicy::default_library()
    };
    allow_dense(&small, &limit(28_800), "test").expect("exactly the limit");
    let refused = allow_dense(&small, &limit(28_799), "test").unwrap_err();
    assert!(refused.contains("28800") && refused.contains("28799"), "{refused}");

    // 2^49 bytes: over the memory of any machine, and refused before they are allocated.
    let empty = SparseColMat::try_new_from_triplets(1usize << 44, 4, &[]).expect("no entries");
    let refused = SparseDesignMatrix::new(empty).try_to_dense_arc("test").unwrap_err();
    assert!(refused.contains("refusing to densify"), "{refused}");
}

/// A caller past the canonical constructors can store an entry in parts.
#[test]
fn the_parts_of_a_sparse_entry_are_added() {
    let pattern =
        SymbolicSparseColMat::new_unsorted_checked(3, 2, vec![0_usize, 2, 3], None, vec![1_usize, 1, 0]);
    let design = DesignMatrix::from(SparseColMat::new(pattern, vec![2.0, 3.5, -1.0]));
    let x = array![[0.0, -1.0], [5.5, 0.0], [0.0, 0.0]];
    assert_eq!(design.to_dense(), x);
    assert_eq!(design.extract_columns(&[1, 0]), x.select(Axis(1), &[1, 0]));
    let beta = array![4.0, -2.0];
    assert_eq!(design.matrixvectormultiply(&beta), x.dot(&beta));
}

#[test]
fn a_part_of_a_sparse_design_is_sparse_and_the_same_part() {
    let (n, p) = (1300, 9);
    let x = Array2::from_shape_fn((n, p), |(i, j)| if (i + j) % 3 == 0 { noise(i, j, 1.0) } else { 0.0 });
    let design = sparse(&x);
    assert!(std::ptr::eq(design.parts().1, design.clone().parts().1), "a clone copies the entries");
    let cols = [3, 0, 2];
    let selected = DesignMatrix::Sparse(design.clone()).select_columns(&cols).expect("columns");
    assert!(selected.is_sparse());
    assert_eq!(selected.to_dense(), x.select(Axis(1), &cols));

    let rows: Vec<usize> = (0..n).filter(|row| row % 5 != 2).collect();
    let (design, x) = (design.select_rows(&rows).expect("rows"), x.select(Axis(0), &rows));
    assert!(design.select_rows(&[0, rows.len()]).is_err());
    let weights = Array1::from_shape_fn(rows.len(), |i| noise(i, 0, 2.0));
    let beside = matrix(rows.len(), 4, 3.0);
    let near = |got: Array2<f64>, want: Array2<f64>| {
        assert!((&got - &want).iter().all(|gap| gap.abs() <= 1e-11), "{got} against {want}");
    };
    let product = x.t().dot(&(&beside * &weights.view().insert_axis(Axis(1))));
    near(design.xt_diag_y(&weights, &beside).expect("shapes"), product.clone());
    let mut left = beside.clone();
    design.subtract_product(&product, &mut left).expect("shapes");
    near(left, &beside - &x.dot(&product));
}

/// `(XᵀWX + S)β = r` on a design with more columns than rows, stored densely and sparsely, and
/// where the penalty leaves a direction without curvature.
#[test]
fn the_penalized_normal_equations_are_solved() {
    let (n, p) = (8, 64);
    let x = Array2::from_shape_fn((n, p), |(i, j)| if (i + j) % 3 == 0 { noise(i, j, 1.0) } else { 0.0 });
    let weights = Array1::from_shape_fn(n, |i| 1.0 + noise(i, 0, 2.0));
    let penalty = Array2::from_diag(&Array1::from_shape_fn(p, |j| 0.5 + 0.01 * j as f64));
    let rhs = Array1::from_shape_fn(p, |j| noise(j, 0, 3.0));
    let hessian = x.t().dot(&(&x * &weights.view().insert_axis(Axis(1)))) + &penalty;
    for design in [DesignMatrix::Dense(dense(&x)), DesignMatrix::Sparse(sparse(&x))] {
        let beta = design
            .solve_system_with_ridge_floor(&weights, &rhs, Some(&penalty), 0.0)
            .expect("a definite system");
        let gap = hessian.dot(&beta) - &rhs;
        assert!(gap.iter().all(|gap| gap.abs() <= 1e-11), "{gap}");
    }

    let flat = DesignMatrix::from(array![[1.0, 0.0], [0.0, 0.0]]);
    let beta = flat
        .solve_system_with_ridge_floor(
            &array![1.0, 1.0],
            &array![2.0, 0.0],
            Some(&array![[0.0, 0.0], [0.0, -1e-12]]),
            0.0,
        )
        .expect("a direction without curvature");
    assert!((beta[0] - 2.0).abs() < 1e-10 && beta[1].abs() < 1e-8, "{beta}");
}

/// Equal values have one fingerprint wherever they live; one last digit, the sign of a zero and the
/// shape each change it.
#[test]
fn a_fingerprint_names_the_values_and_the_shape() {
    let of = |x: &Array2<f64>| array2_bits_fingerprint(x);
    let a = array![[1.0, 2.0], [3.0, 0.0]];
    assert_eq!(of(&a), of(&a.clone()));
    for other in [
        array![[f64::from_bits(1.0_f64.to_bits() + 1), 2.0], [3.0, 0.0]],
        array![[1.0, 2.0], [3.0, -0.0]],
        array![[1.0, 2.0, 3.0, 0.0]],
    ] {
        assert_ne!(of(&a), of(&other), "{other}");
    }
}
