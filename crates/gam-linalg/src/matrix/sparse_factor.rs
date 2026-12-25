//! Row-sparse designs behind a small coefficient transform: `X = S·T`.
//!
//! A term collection of univariate B-splines is dense only through its
//! coefficient charts. The raw basis row has `degree + 1` nonzeros; centering
//! and orthogonalizing it multiplies by a `q × p` matrix that does not depend
//! on the row. Kept apart, the weighted Gram is
//!
//! `Xᵀ diag(w) X = Tᵀ (Sᵀ diag(w) S) T`,
//!
//! whose row pass costs the square of the raw support instead of `p²`. For
//! three 60-column smooths that is 160 multiply-adds a row in place of 16 836,
//! with the coordinates, and so the fitted model, unchanged (#4595).
//!
//! [`SparseFactor`] is the factorization an operator reports about itself
//! ([`DenseDesignOperator::sparse_factor`]); [`SparseFactorDesign`] is the
//! operator that evaluates it.

use super::dense_design::DenseDesignMatrix;
use super::design::DesignMatrix;
use super::gram::{SPARSE_ROW_PARALLEL_MIN_FLOPS, certify_signed_weights, sparse_row};
use super::operator::{
    DenseDesignOperator, LinearOperator, OPERATOR_ROW_CHUNK_SIZE, certified_quadratic_form_diag,
};
use super::random_effect::RandomEffectOperator;
use super::sparse_design::SparseDesignMatrix;
use crate::faer_ndarray::{fast_ab, fast_atb, fast_atv, fast_av};
use gam_runtime::resource::{Governed, MatrixMaterializationError, MemoryGovernor};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, ArrayViewMut2, Axis, s};
use rayon::prelude::*;
use std::ops::Range;
use std::sync::Arc;

/// Consecutive columns one stored run covers: the support of a cubic B-spline
/// row, and one AVX2 register of `f64`.
const RUN: usize = 4;

type Run = [f64; RUN];

/// `X = S·T` as reported by an operator: the columns of `S`, still in the
/// storage they came from, and the coefficient transform.
#[derive(Clone)]
pub struct SparseFactor {
    columns: Vec<FactorColumns>,
    /// `T`, or `None` for the identity on the columns of `S`.
    transform: Option<Array2<f64>>,
}

#[derive(Clone)]
enum FactorColumns {
    /// One column of ones.
    Ones(usize),
    Dense(Arc<Array2<f64>>),
    Sparse(SparseDesignMatrix),
    Levels(Arc<RandomEffectOperator>),
    Runs(Arc<Governed<RunRows>>),
}

impl FactorColumns {
    fn nrows(&self) -> usize {
        match self {
            Self::Ones(n) => *n,
            Self::Dense(x) => x.nrows(),
            Self::Sparse(x) => x.nrows(),
            Self::Levels(x) => x.n,
            Self::Runs(x) => x.n,
        }
    }

    fn ncols(&self) -> usize {
        match self {
            Self::Ones(_) => 1,
            Self::Dense(x) => x.ncols(),
            Self::Sparse(x) => x.ncols(),
            Self::Levels(x) => x.num_groups,
            Self::Runs(x) => x.q,
        }
    }
}

impl SparseFactor {
    fn leaf(columns: FactorColumns) -> Self {
        Self {
            columns: vec![columns],
            transform: None,
        }
    }

    pub(super) fn ones(n: usize) -> Self {
        Self::leaf(FactorColumns::Ones(n))
    }

    pub(super) fn dense(x: Arc<Array2<f64>>) -> Self {
        Self::leaf(FactorColumns::Dense(x))
    }

    pub(super) fn levels(x: Arc<RandomEffectOperator>) -> Self {
        Self::leaf(FactorColumns::Levels(x))
    }

    pub(super) fn sparse(x: &SparseDesignMatrix) -> Self {
        Self::leaf(FactorColumns::Sparse(x.clone()))
    }

    /// Whether some of its columns are stored by their nonzeros.
    pub(super) fn has_sparse_rows(&self) -> bool {
        let full = |block: &FactorColumns| {
            matches!(block, FactorColumns::Ones(_) | FactorColumns::Dense(_))
        };
        !self.columns.iter().all(full)
    }

    fn raw_ncols(&self) -> usize {
        self.columns.iter().map(FactorColumns::ncols).sum()
    }

    fn ncols(&self) -> usize {
        self.transform
            .as_ref()
            .map_or_else(|| self.raw_ncols(), |t| t.ncols())
    }

    fn into_transform(self) -> (Vec<FactorColumns>, Array2<f64>) {
        let q = self.raw_ncols();
        (
            self.columns,
            self.transform.unwrap_or_else(|| Array2::eye(q)),
        )
    }

    /// `S` and `T`, where `S` is one sparse matrix.
    pub(super) fn sparse_and_transform(
        &self,
    ) -> Option<(&SparseDesignMatrix, Option<&Array2<f64>>)> {
        match self.columns.as_slice() {
            [FactorColumns::Sparse(sparse)] => Some((sparse, self.transform.as_ref())),
            _ => None,
        }
    }

    /// `X·T₂`.
    pub(super) fn then(self, next: &Array2<f64>) -> Self {
        let transform = match self.transform {
            Some(t) => fast_ab(&t, next),
            None => next.clone(),
        };
        Self {
            columns: self.columns,
            transform: Some(transform),
        }
    }

    /// `[X₀ | X₁ | …]`.
    pub(super) fn beside(parts: Vec<Self>) -> Self {
        if parts.iter().all(|part| part.transform.is_none()) {
            return Self {
                columns: parts.into_iter().flat_map(|part| part.columns).collect(),
                transform: None,
            };
        }
        let q = parts.iter().map(Self::raw_ncols).sum();
        let p = parts.iter().map(Self::ncols).sum();
        let mut transform = Array2::<f64>::zeros((q, p));
        let mut columns = Vec::new();
        let (mut row, mut col) = (0, 0);
        for part in parts {
            let (part_columns, t) = part.into_transform();
            transform
                .slice_mut(s![row..row + t.nrows(), col..col + t.ncols()])
                .assign(&t);
            row += t.nrows();
            col += t.ncols();
            columns.extend(part_columns);
        }
        Self {
            columns,
            transform: Some(transform),
        }
    }

    /// `X` with column `j`, `raw(j)`, replaced by `(x_j − mean)/scale` for each
    /// listed `(j, mean, scale)`.
    ///
    /// The replacement is a combination of `x_j` and the ones, whose Gram entry
    /// is the difference of terms `(mean/scale)²` times its size. Where that
    /// factor passes one, the replaced column itself is stored instead.
    pub(super) fn conditioned(
        self,
        conditioned: &[(usize, f64, f64)],
        raw: impl Fn(usize) -> Array1<f64>,
    ) -> Self {
        let (mut columns, mut transform) = self.into_transform();
        let n = columns[0].nrows();
        let p = transform.ncols();
        let mut shift = Array1::<f64>::zeros(p);
        let mut stored = Vec::new();
        for &(j, mean, scale) in conditioned {
            if mean.abs() > scale {
                transform.column_mut(j).fill(0.0);
                let centred = raw(j).mapv_into(|value| (value - mean) / scale);
                stored.push((j, centred));
            } else {
                transform.column_mut(j).mapv_inplace(|value| value / scale);
                shift[j] = -mean / scale;
            }
        }
        let mut offset = 0;
        let ones = columns.iter().find_map(|block| {
            let start = offset;
            offset += block.ncols();
            match block {
                FactorColumns::Ones(_) => Some(start),
                FactorColumns::Runs(rows) => rows.ones.map(|column| start + column),
                _ => None,
            }
        });
        match ones {
            Some(row) => transform.row_mut(row).scaled_add(1.0, &shift),
            None => {
                columns.push(FactorColumns::Ones(n));
                transform
                    .push_row(shift.view())
                    .expect("the shift row has one entry per column of T");
            }
        }
        for (j, centred) in stored {
            columns.push(FactorColumns::Dense(Arc::new(centred.insert_axis(Axis(1)))));
            let unit = Array1::from_shape_fn(p, |column| f64::from(u8::from(column == j)));
            transform
                .push_row(unit.view())
                .expect("the unit row has one entry per column of T");
        }
        Self {
            columns,
            transform: Some(transform),
        }
    }
}

/// `S`, stored as the same number of [`RUN`]-wide column runs in every row.
struct RunRows {
    n: usize,
    q: usize,
    runs_per_row: usize,
    /// First column of each run; `start + RUN ≤ q`.
    starts: Vec<u32>,
    values: Vec<Run>,
    /// The column holding 1 in every row, when there is one.
    ones: Option<usize>,
}

/// One column of a dense or constant block, before duplicates are merged.
struct ScalarColumn<'a> {
    values: Option<ArrayView1<'a, f64>>,
}

impl ScalarColumn<'_> {
    fn is_ones(&self) -> bool {
        self.values
            .as_ref()
            .is_none_or(|column| column.iter().all(|&value| value == 1.0))
    }

    fn matches(&self, other: &Self) -> bool {
        match (&self.values, &other.values) {
            (Some(a), Some(b)) => a == b,
            _ => self.is_ones() && other.is_ones(),
        }
    }
}

/// The columns of a factor laid out for run storage: scalar columns first, each
/// distinct one that `T` reads once, then the row-sparse blocks. A smooth orthogonalized
/// against the parametric columns carries its own copies of them, so equal
/// scalar columns are the rule rather than a coincidence.
struct RowSource<'a> {
    blocks: &'a [FactorColumns],
    scalars: Vec<ScalarColumn<'a>>,
    /// The laid-out column of each listed one; any, where `T` does not read it.
    target: Vec<usize>,
    n: usize,
    q: usize,
}

impl<'a> RowSource<'a> {
    fn new(blocks: &'a [FactorColumns], transform: Option<&Array2<f64>>) -> Option<Self> {
        let n = blocks.first()?.nrows();
        let mut scalars: Vec<ScalarColumn<'a>> = Vec::new();
        let mut target = Vec::new();
        for block in blocks {
            let block_scalars: Vec<ScalarColumn<'a>> = match block {
                FactorColumns::Ones(_) => vec![ScalarColumn { values: None }],
                FactorColumns::Dense(x) => x
                    .columns()
                    .into_iter()
                    .map(|column| ScalarColumn {
                        values: Some(column),
                    })
                    .collect(),
                _ => {
                    // Placed after every scalar column, below.
                    target.extend(std::iter::repeat_n(usize::MAX, block.ncols()));
                    continue;
                }
            };
            for scalar in block_scalars {
                let read = transform
                    .is_none_or(|t| t.row(target.len()).iter().any(|&value| value != 0.0));
                if !read {
                    target.push(0);
                    continue;
                }
                let slot = scalars.iter().position(|kept| kept.matches(&scalar));
                target.push(slot.unwrap_or(scalars.len()));
                if slot.is_none() {
                    scalars.push(scalar);
                }
            }
        }
        let mut q = scalars.len();
        for slot in target.iter_mut().filter(|slot| **slot == usize::MAX) {
            *slot = q;
            q += 1;
        }
        (n > 0 && q >= RUN && u32::try_from(q).is_ok()).then_some(Self {
            blocks,
            scalars,
            target,
            n,
            q,
        })
    }

    /// The nonzeros of one row, in ascending column order.
    fn entries(&self, row: usize, out: &mut Vec<(usize, f64)>) {
        out.clear();
        for (column, scalar) in self.scalars.iter().enumerate() {
            out.push((column, scalar.values.as_ref().map_or(1.0, |values| values[row])));
        }
        let mut offset = 0;
        for block in self.blocks {
            let columns = &self.target[offset..offset + block.ncols()];
            offset += block.ncols();
            match block {
                FactorColumns::Ones(_) | FactorColumns::Dense(_) => {}
                FactorColumns::Sparse(x) => {
                    let (stored, values) = sparse_row(x.by_rows(), row);
                    let columns = stored.iter().map(|&column| columns[column]);
                    out.extend(columns.zip(values.iter().copied()));
                }
                FactorColumns::Levels(x) => {
                    out.extend(x.group_ids[row].map(|level| (columns[level], 1.0)));
                }
                FactorColumns::Runs(x) => {
                    for (start, run) in x.row(row) {
                        out.extend(columns[start..start + RUN].iter().copied().zip(*run));
                    }
                }
            }
        }
        out.retain(|&(_, value)| value != 0.0);
        out.sort_unstable_by_key(|&(column, _)| column);
    }

    /// The most runs any row needs, and the nonzeros of each laid-out column.
    fn measure(&self) -> (usize, Vec<usize>) {
        let chunk_rows = OPERATOR_ROW_CHUNK_SIZE;
        (0..self.n.div_ceil(chunk_rows))
            .into_par_iter()
            .fold(
                || (1, vec![0; self.q], Vec::new()),
                |(mut runs, mut filled, mut entries), chunk| {
                    for row in chunk * chunk_rows..((chunk + 1) * chunk_rows).min(self.n) {
                        self.entries(row, &mut entries);
                        runs = runs.max(cover_row(&entries, self.q, None));
                        for &(column, _) in &entries {
                            filled[column] += 1;
                        }
                    }
                    (runs, filled, entries)
                },
            )
            .map(|(runs, filled, _)| (runs, filled))
            .reduce(
                || (1, vec![0; self.q]),
                |(runs, mut filled), (other_runs, other_filled)| {
                    for (count, other) in filled.iter_mut().zip(other_filled) {
                        *count += other;
                    }
                    (runs.max(other_runs), filled)
                },
            )
    }

    /// The stored rows, or `None` when the memory governor refuses them.
    fn store(&self, runs_per_row: usize) -> Option<Governed<RunRows>> {
        let runs = self.n.checked_mul(runs_per_row)?;
        let bytes = runs.checked_mul(size_of::<u32>() + size_of::<Run>())?;
        let reservation = MemoryGovernor::global()
            .try_reserve(bytes, "SparseFactorDesign rows")
            .ok()?;
        let mut starts = vec![0_u32; self.n * runs_per_row];
        let mut values = vec![[0.0; RUN]; self.n * runs_per_row];
        starts
            .par_chunks_mut(runs_per_row)
            .zip(values.par_chunks_mut(runs_per_row))
            .enumerate()
            .for_each_init(Vec::new, |entries, (row, (starts, values))| {
                self.entries(row, entries);
                cover_row(entries, self.q, Some((starts, values)));
            });
        Some(reservation.bind(RunRows {
            n: self.n,
            q: self.q,
            runs_per_row,
            starts,
            values,
            ones: self.scalars.iter().position(ScalarColumn::is_ones),
        }))
    }
}

impl RunRows {
    #[inline(always)]
    fn row(&self, row: usize) -> impl Iterator<Item = (usize, &Run)> {
        let range = row * self.runs_per_row..(row + 1) * self.runs_per_row;
        self.starts[range.clone()]
            .iter()
            .map(|&start| start as usize)
            .zip(&self.values[range])
    }

    /// Accumulate the half Gram `U` of `rows`, with `Sᵀ diag(w) S = U + Uᵀ`:
    /// each pair of distinct runs once, and each run with itself at half
    /// weight.
    #[inline(always)]
    fn gram_rows_body(&self, w: &[f64], rows: Range<usize>, half: &mut [f64]) {
        let (q, r) = (self.q, self.runs_per_row);
        let range = rows.start * r..rows.end * r;
        for ((starts, runs), &wi) in self.starts[range.clone()]
            .chunks_exact(r)
            .zip(self.values[range].chunks_exact(r))
            .zip(&w[rows])
        {
            if wi == 0.0 {
                continue;
            }
            for a in 0..r {
                let first = starts[a] as usize * q;
                for lane in 0..RUN {
                    let scaled = wi * runs[a][lane];
                    let line = &mut half[first + lane * q..first + (lane + 1) * q];
                    let own = starts[a] as usize;
                    add_run(&mut line[own..own + RUN], 0.5 * scaled, &runs[a]);
                    for b in a + 1..r {
                        let start = starts[b] as usize;
                        add_run(&mut line[start..start + RUN], scaled, &runs[b]);
                    }
                }
            }
        }
    }

    /// `out[i] = S[i, :]·M` for the listed rows; `m` is row-major `q × width`.
    #[inline(always)]
    fn times_body(&self, rows: Range<usize>, m: &[f64], width: usize, out: &mut [f64]) {
        for (row, line) in rows.zip(out.chunks_exact_mut(width)) {
            line.fill(0.0);
            for (start, run) in self.row(row) {
                let block = &m[start * width..(start + RUN) * width];
                let (m0, rest) = block.split_at(width);
                let (m1, rest) = rest.split_at(width);
                let (m2, m3) = rest.split_at(width);
                for ((((out, &a), &b), &c), &d) in
                    line.iter_mut().zip(m0).zip(m1).zip(m2).zip(m3)
                {
                    *out = d.mul_add(
                        run[3],
                        c.mul_add(run[2], b.mul_add(run[1], a.mul_add(run[0], *out))),
                    );
                }
            }
        }
    }

    /// `out += S[rows, :]ᵀ·products` for row-major matrices of `width` columns.
    #[inline(always)]
    fn add_transposed_body(
        &self,
        rows: Range<usize>,
        products: &[f64],
        width: usize,
        out: &mut [f64],
    ) {
        for (row, line) in rows.zip(products.chunks_exact(width)) {
            for (start, run) in self.row(row) {
                let block = &mut out[start * width..(start + RUN) * width];
                for (out, &value) in block.chunks_exact_mut(width).zip(run) {
                    for (out, &product) in out.iter_mut().zip(line) {
                        *out = value.mul_add(product, *out);
                    }
                }
            }
        }
    }
}

/// Multiply-adds one row of `runs` runs costs in [`RunRows::gram_rows`].
fn gram_row_work(runs: usize) -> usize {
    runs * (runs + 1) / 2 * RUN * RUN
}

/// Cover one row's nonzeros, in ascending column order, with runs inside
/// `0..q`, write them to `emit`, and return how many there are.
fn cover_row(
    entries: &[(usize, f64)],
    q: usize,
    mut emit: Option<(&mut [u32], &mut [Run])>,
) -> usize {
    let mut runs = 0;
    let mut at = 0;
    while at < entries.len() {
        let start = entries[at].0.min(q - RUN);
        let mut run = [0.0; RUN];
        while at < entries.len() && entries[at].0 < start + RUN {
            run[entries[at].0 - start] += entries[at].1;
            at += 1;
        }
        if let Some((starts, values)) = emit.as_mut() {
            starts[runs] = start as u32;
            values[runs] = run;
        }
        runs += 1;
    }
    runs
}

#[inline(always)]
fn add_run(out: &mut [f64], scale: f64, run: &Run) {
    for (out, &value) in out.iter_mut().zip(run) {
        *out = scale.mul_add(value, *out);
    }
}

/// Compile a row kernel for `fma,avx2` and pick it when the CPU has them, so
/// the `mul_add`s are packed instructions. The value is the same either way.
macro_rules! row_kernel {
    ($name:ident, $wide:ident, $body:ident, ($($arg:ident: $ty:ty),*) $(-> $ret:ty)?) => {
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "fma,avx2")]
        fn $wide(&self, $($arg: $ty),*) $(-> $ret)? {
            self.$body($($arg),*)
        }

        fn $name(&self, $($arg: $ty),*) $(-> $ret)? {
            #[cfg(target_arch = "x86_64")]
            if crate::products::fma_avx2_available() {
                // SAFETY: the probe is for exactly the features the variant enables.
                return unsafe { self.$wide($($arg),*) };
            }
            self.$body($($arg),*)
        }
    };
}

// Below the macro, which it uses.
mod two_words;

impl RunRows {
    row_kernel!(gram_rows, gram_rows_wide, gram_rows_body,
        (w: &[f64], rows: Range<usize>, half: &mut [f64]));
    row_kernel!(times, times_wide, times_body,
        (rows: Range<usize>, m: &[f64], width: usize, out: &mut [f64]));
    row_kernel!(add_transposed, add_transposed_wide, add_transposed_body,
        (rows: Range<usize>, products: &[f64], width: usize, out: &mut [f64]));
}

/// The operator `X = S·T` evaluated through its factors.
#[derive(Clone)]
pub struct SparseFactorDesign {
    rows: Arc<Governed<RunRows>>,
    /// `T`, `q × p`, row-major.
    transform: Array2<f64>,
}

impl SparseFactorDesign {
    /// The factored evaluation of `factor`, or `None` when the weighted Gram of
    /// the product as it stands costs no more or its rows do not fit in memory.
    ///
    /// Factored, a Gram is the run kernel over the rows plus the conjugation
    /// `Tᵀ(·)T`; the kernel retires about half the multiply-adds per cycle a
    /// packed GEMM does, so its count is doubled. As it stands, the Gram costs
    /// half the square of the product's row fill, where a column that `T` only
    /// rescales is as sparse as the stored column behind it.
    fn from_factor(factor: SparseFactor) -> Option<Self> {
        let SparseFactor { columns, transform } = factor;
        let source = RowSource::new(&columns, transform.as_ref())?;
        let (n, q) = (source.n, source.q);
        let p = transform.as_ref().map_or(source.target.len(), |t| t.ncols());
        let mut merged = Array2::<f64>::zeros((q, p));
        match &transform {
            Some(transform) => {
                for (&row, values) in source.target.iter().zip(transform.rows()) {
                    merged.row_mut(row).scaled_add(1.0, &values);
                }
            }
            None => {
                for (column, &row) in source.target.iter().enumerate() {
                    merged[[row, column]] = 1.0;
                }
            }
        }
        let (runs_per_row, stored_fill) = source.measure();
        let mut product_fill = Array1::<f64>::zeros(p);
        for (&stored, values) in stored_fill.iter().zip(merged.rows()) {
            for (fill, &value) in product_fill.iter_mut().zip(values) {
                if value != 0.0 {
                    *fill += stored as f64 / n as f64;
                }
            }
        }
        let row_fill: f64 = product_fill.iter().map(|fill| fill.min(1.0)).sum();
        let conjugation = (q * p * (q + p)) as f64 / n as f64;
        if 2.0 * gram_row_work(runs_per_row) as f64 + conjugation >= 0.5 * row_fill * row_fill {
            return None;
        }
        let rows = match columns.as_slice() {
            [FactorColumns::Runs(rows)] => Arc::clone(rows),
            _ => Arc::new(source.store(runs_per_row)?),
        };
        Some(Self {
            rows,
            transform: merged,
        })
    }

    /// `X·T₂`, on the same stored rows.
    pub(super) fn turned(&self, next: &Array2<f64>) -> Self {
        Self { rows: Arc::clone(&self.rows), transform: self.transformed(next.view()) }
    }

    /// `‖(XF)_i‖²` for every row `i`.
    pub fn row_energies(&self, factor: ArrayView2<'_, f64>) -> Array1<f64> {
        let mut energies = Array1::<f64>::zeros(self.rows.n);
        let width = factor.ncols();
        if width == 0 {
            return energies;
        }
        let raw = self.transformed(factor);
        let raw = raw.as_slice().expect("a fresh product is row-major");
        energies
            .as_slice_mut()
            .expect("a fresh vector is contiguous")
            .par_chunks_mut(OPERATOR_ROW_CHUNK_SIZE)
            .enumerate()
            .for_each_init(
                || vec![0.0; OPERATOR_ROW_CHUNK_SIZE * width],
                |product, (chunk, energies)| {
                    let start = chunk * OPERATOR_ROW_CHUNK_SIZE;
                    let product = &mut product[..energies.len() * width];
                    self.rows.times(start..start + energies.len(), raw, width, product);
                    for (energy, row) in energies.iter_mut().zip(product.chunks_exact(width)) {
                        *energy = row.iter().map(|value| value * value).sum();
                    }
                },
            );
        energies
    }

    /// `Xᵀ·diag(w)·X·V`, two passes over the nonzeros of a row for all columns of `V` together.
    pub fn normal_product(&self, weights: &Array1<f64>, v: ArrayView2<'_, f64>) -> Array2<f64> {
        let (n, q, width) = (self.rows.n, self.rows.q, v.ncols());
        assert_eq!(weights.len(), n);
        if width == 0 {
            return Array2::zeros((self.ncols(), 0));
        }
        let raw = self.transformed(v);
        let raw = raw.as_slice().expect("a fresh product is row-major");
        let sum = crate::pairwise_reduce::par_deterministic_block_fold_by_work(
            n.div_ceil(OPERATOR_ROW_CHUNK_SIZE),
            OPERATOR_ROW_CHUNK_SIZE,
            |chunks| {
                let mut sum = Array2::<f64>::zeros((q, width));
                let out = sum.as_slice_mut().expect("a fresh matrix is row-major");
                let mut product = vec![0.0; OPERATOR_ROW_CHUNK_SIZE * width];
                for start in chunks.map(|chunk| chunk * OPERATOR_ROW_CHUNK_SIZE) {
                    let rows = start..(start + OPERATOR_ROW_CHUNK_SIZE).min(n);
                    let product = &mut product[..rows.len() * width];
                    self.rows.times(rows.clone(), raw, width, product);
                    for (line, row) in product.chunks_exact_mut(width).zip(rows.clone()) {
                        line.iter_mut().for_each(|value| *value *= weights[row]);
                    }
                    self.rows.add_transposed(rows, product, width, out);
                }
                sum
            },
            |sum, partial| sum + partial,
        )
        .unwrap_or_else(|| Array2::zeros((q, width)));
        fast_atb(&self.transform, &sum)
    }

    /// `T·M`, row-major.
    fn transformed(&self, m: ArrayView2<'_, f64>) -> Array2<f64> {
        fast_ab(&self.transform, &m).as_standard_layout().into_owned()
    }

    fn raw_gram(&self, weights: &Array1<f64>) -> Array2<f64> {
        let q = self.rows.q;
        let weights = weights.as_standard_layout();
        let w = weights.as_slice().expect("standard layout is contiguous");
        let n = self.rows.n;
        let chunk_rows = crate::parallel::row_reduction_chunk_rows(
            n,
            gram_row_work(self.rows.runs_per_row),
            q * q,
            SPARSE_ROW_PARALLEL_MIN_FLOPS,
        )
        .unwrap_or(n.max(1));
        let half = crate::pairwise_reduce::par_deterministic_block_fold_by_work(
            crate::parallel::row_reduction_chunk_count(n, chunk_rows),
            chunk_rows,
            |chunks| {
                let mut half = vec![0.0; q * q];
                let rows = chunks.start * chunk_rows..(chunks.end * chunk_rows).min(n);
                self.rows.gram_rows(w, rows, &mut half);
                half
            },
            |mut acc, partial| {
                for (acc, value) in acc.iter_mut().zip(partial) {
                    *acc += value;
                }
                acc
            },
        )
        .unwrap_or_else(|| vec![0.0; q * q]);
        Array2::from_shape_fn((q, q), |(i, j)| half[i * q + j] + half[j * q + i])
    }
}

impl LinearOperator for SparseFactorDesign {
    fn nrows(&self) -> usize {
        self.rows.n
    }

    fn ncols(&self) -> usize {
        self.transform.ncols()
    }

    fn apply(&self, vector: &Array1<f64>) -> Array1<f64> {
        let raw = fast_av(&self.transform, vector);
        let raw = raw.as_slice().expect("a fresh vector is contiguous");
        let mut out = Array1::<f64>::zeros(self.rows.n);
        out.as_slice_mut()
            .expect("a fresh vector is contiguous")
            .par_iter_mut()
            .with_min_len(OPERATOR_ROW_CHUNK_SIZE)
            .enumerate()
            .for_each(|(row, out)| {
                for (start, run) in self.rows.row(row) {
                    for (&value, &coefficient) in run.iter().zip(&raw[start..start + RUN]) {
                        *out += value * coefficient;
                    }
                }
            });
        out
    }

    fn apply_transpose(&self, vector: &Array1<f64>) -> Array1<f64> {
        let q = self.rows.q;
        let raw = crate::pairwise_reduce::par_deterministic_block_fold_by_work(
            self.rows.n.div_ceil(OPERATOR_ROW_CHUNK_SIZE),
            OPERATOR_ROW_CHUNK_SIZE,
            |chunks| {
                let mut acc = Array1::<f64>::zeros(q);
                let sums = acc.as_slice_mut().expect("a fresh vector is contiguous");
                let end = (chunks.end * OPERATOR_ROW_CHUNK_SIZE).min(self.rows.n);
                for row in chunks.start * OPERATOR_ROW_CHUNK_SIZE..end {
                    let scale = vector[row];
                    for (start, run) in self.rows.row(row) {
                        for (sum, &value) in sums[start..start + RUN].iter_mut().zip(run) {
                            *sum += scale * value;
                        }
                    }
                }
                acc
            },
            |acc, partial| acc + partial,
        )
        .unwrap_or_else(|| Array1::zeros(q));
        fast_atv(&self.transform, &raw)
    }

    fn diag_xtw_x(&self, weights: &Array1<f64>) -> Result<Array2<f64>, String> {
        certify_signed_weights("SparseFactorDesign::diag_xtw_x", weights, self.rows.n)?;
        let half = fast_ab(&self.raw_gram(weights), &self.transform);
        let gram = fast_atb(&self.transform, &half);
        Ok(Array2::from_shape_fn(gram.dim(), |(i, j)| {
            0.5 * (gram[[i, j]] + gram[[j, i]])
        }))
    }
}

impl DenseDesignOperator for SparseFactorDesign {
    fn sparse_factor(&self) -> Option<SparseFactor> {
        Some(SparseFactor {
            columns: vec![FactorColumns::Runs(Arc::clone(&self.rows))],
            transform: Some(self.transform.clone()),
        })
    }

    fn sparse_rows(&self) -> Option<SparseFactorDesign> {
        Some(self.clone())
    }

    fn quadratic_form_diag(&self, middle: &Array2<f64>) -> Result<Array1<f64>, String> {
        let p = self.ncols();
        if middle.dim() != (p, p) {
            return Err(format!(
                "SparseFactorDesign::quadratic_form_diag dimension mismatch: {:?} vs expected {p}x{p}",
                middle.dim()
            ));
        }
        let raw = fast_ab(&self.transformed(middle.view()), &self.transform.t());
        let mut out = Array1::<f64>::zeros(self.rows.n);
        out.as_slice_mut()
            .expect("a fresh vector is contiguous")
            .par_iter_mut()
            .with_min_len(OPERATOR_ROW_CHUNK_SIZE)
            .enumerate()
            .for_each(|(row, out)| {
                for (i, left) in self.rows.row(row) {
                    for (j, right) in self.rows.row(row) {
                        for (a, &x) in left.iter().enumerate() {
                            for (b, &y) in right.iter().enumerate() {
                                *out += x * raw[[i + a, j + b]] * y;
                            }
                        }
                    }
                }
            });
        certified_quadratic_form_diag("SparseFactorDesign", out)
    }

    fn row_chunk_into(
        &self,
        rows: Range<usize>,
        out: ArrayViewMut2<'_, f64>,
    ) -> Result<(), MatrixMaterializationError> {
        self.rows_times(rows, &self.transform, out)
    }

    fn row_chunk_matmul_into(
        &self,
        rows: Range<usize>,
        rhs: ArrayView2<'_, f64>,
        out: ArrayViewMut2<'_, f64>,
    ) -> Result<(), MatrixMaterializationError> {
        self.rows_times(rows, &self.transformed(rhs), out)
    }
}

impl SparseFactorDesign {
    /// `out = S[rows, :]·M` for a row-major `M`.
    fn rows_times(
        &self,
        rows: Range<usize>,
        m: &Array2<f64>,
        mut out: ArrayViewMut2<'_, f64>,
    ) -> Result<(), MatrixMaterializationError> {
        let width = m.ncols();
        if out.dim() != (rows.len(), width) || rows.end > self.rows.n {
            return Err(MatrixMaterializationError::MissingRowChunk {
                context: "SparseFactorDesign: row chunk shape mismatch",
            });
        }
        if width == 0 {
            return Ok(());
        }
        let m = m.as_slice().expect("the factor is row-major");
        match out.as_slice_mut() {
            Some(out) => self.rows.times(rows, m, width, out),
            None => {
                let mut product = Array2::<f64>::zeros((rows.len(), width));
                let buffer = product.as_slice_mut().expect("a fresh matrix is row-major");
                self.rows.times(rows, m, width, buffer);
                out.assign(&product);
            }
        }
        Ok(())
    }
}

impl DesignMatrix {
    /// This design evaluated as `S·T` where that is cheaper than its own
    /// storage, or the design unchanged. The entries are the same up to
    /// rounding, so a fit through either is the same fit.
    ///
    /// A design that is sparse as it stands keeps its storage: the sparse
    /// solvers read it directly.
    pub fn with_sparse_factor(self) -> Self {
        // Below two rows a column the conjugation alone costs the dense Gram.
        if self.nrows() < 2 * self.ncols() {
            return self;
        }
        let factor = match &self {
            Self::Dense(DenseDesignMatrix::Lazy(lazy)) => lazy.op.sparse_factor(),
            Self::Dense(DenseDesignMatrix::Materialized(matrix)) => {
                matrix.factor.as_deref().cloned()
            }
            Self::Sparse(_) => None,
        };
        match factor.and_then(SparseFactorDesign::from_factor) {
            Some(design) => Self::Dense(DenseDesignMatrix::from(Arc::new(design))),
            None => self,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::matrix::{
        BlockDesignOperator, CoefficientTransformOperator, ConditionedDesign, DesignBlock,
    };
    use faer::sparse::{SparseColMat, Triplet};

    /// Deterministic values in `(-1, 1)`.
    pub(super) fn noise(seed: usize) -> f64 {
        ((seed as f64 * 12.989_8).sin() * 43_758.545_3).fract()
    }

    pub(super) fn banded(n: usize, q: usize, seed: usize) -> SparseDesignMatrix {
        let mut triplets = Vec::new();
        for row in 0..n {
            let start = (noise(row * 7 + seed).abs() * (q - RUN + 1) as f64) as usize;
            for lane in 0..RUN {
                triplets.push(Triplet::new(row, start + lane, noise(row * 31 + lane + seed)));
            }
        }
        SparseDesignMatrix::new(SparseColMat::try_new_from_triplets(n, q, &triplets).unwrap())
    }

    pub(super) fn matrix(rows: usize, cols: usize, seed: usize) -> Array2<f64> {
        Array2::from_shape_fn((rows, cols), |(i, j)| noise(i * 131 + j * 17 + seed))
    }

    fn smooth(n: usize, seed: usize) -> DesignBlock {
        let inner = DenseDesignMatrix::from(Arc::new(DesignMatrix::Sparse(banded(n, 20, seed))));
        let centered = CoefficientTransformOperator::new(inner, matrix(20, 19, seed)).unwrap();
        DesignBlock::Dense(DenseDesignMatrix::from(Arc::new(centered)))
    }

    /// `[1 | parametric | B₁Z₁ | B₂Z₂ − C·R]`, conditioned: the shape a term
    /// collection with two centered B-splines hands the solver.
    pub(super) fn collection(n: usize) -> DesignMatrix {
        let parametric = Array2::from_shape_fn((n, 2), |(i, j)| match j {
            0 => f64::from(u8::from(i % 3 == 0)),
            _ => noise(i + 5),
        });
        let mut constraint = Array2::<f64>::ones((n, 3));
        constraint.slice_mut(s![.., 1..]).assign(&parametric);
        let stacked = BlockDesignOperator::new(vec![
            smooth(n, 2),
            DesignBlock::Dense(DenseDesignMatrix::from(constraint)),
        ])
        .unwrap();
        let corrected = CoefficientTransformOperator::new(
            DenseDesignMatrix::from(Arc::new(stacked)),
            matrix(22, 19, 9),
        )
        .unwrap();
        let block = BlockDesignOperator::new(vec![
            DesignBlock::Intercept(n),
            DesignBlock::Dense(DenseDesignMatrix::from(parametric)),
            smooth(n, 1),
            DesignBlock::Dense(DenseDesignMatrix::from(Arc::new(corrected))),
        ])
        .unwrap();
        let inner = DesignMatrix::Dense(DenseDesignMatrix::from(Arc::new(block)));
        let conditioned = ConditionedDesign::new(inner, vec![(1, 0.3, 0.5), (2, -0.1, 1.7)]);
        DesignMatrix::Dense(DenseDesignMatrix::from(Arc::new(conditioned)))
    }

    fn close(actual: &Array2<f64>, expected: &Array2<f64>) {
        assert_eq!(actual.dim(), expected.dim());
        let scale = expected.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
        for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
            assert!((a - e).abs() <= 1e-12 * scale, "entry {index}: {a} vs {e}");
        }
    }

    fn column(v: &Array1<f64>) -> Array2<f64> {
        v.clone().insert_axis(Axis(1))
    }

    #[test]
    fn factored_products_match_the_dense_design() {
        let n = 1_500;
        let design = collection(n);
        let factored = design.clone().with_sparse_factor();
        let DesignMatrix::Dense(DenseDesignMatrix::Lazy(lazy)) = &factored else {
            panic!("a factored design is an operator");
        };
        assert!(lazy.op.sparse_factor().is_some_and(
            |factor| matches!(factor.columns.as_slice(), [FactorColumns::Runs(_)])
        ));
        let x = design.to_dense();
        let p = x.ncols();
        close(&factored.to_dense(), &x);

        let v = Array1::from_shape_fn(p, |j| noise(j + 77));
        let w = Array1::from_shape_fn(n, |i| noise(i + 3));
        close(&column(&factored.apply(&v)), &column(&x.dot(&v)));
        close(&column(&factored.apply_transpose(&w)), &column(&x.t().dot(&w)));

        let weighted = &x * &w.view().insert_axis(Axis(1));
        close(&factored.diag_xtw_x(&w).unwrap(), &x.t().dot(&weighted));

        let f = matrix(p, 7, 41);
        let xf = x.dot(&f);
        let energy = factored.sparse_rows().unwrap().row_energies(f.view());
        close(
            &column(&energy),
            &column(&xf.map_axis(Axis(1), |row| row.dot(&row))),
        );
        let quadratic = factored.quadratic_form_diag(&f.dot(&f.t())).unwrap();
        close(&column(&quadratic), &column(&energy));

        let mut rows = Array2::zeros((40, 7));
        factored
            .row_chunk_matmul_into(1_000..1_040, f.view(), rows.view_mut())
            .unwrap();
        close(&rows, &xf.slice(s![1_000..1_040, ..]).to_owned());
    }

    #[test]
    fn a_reparameterized_factored_design_keeps_its_structure() {
        let design = collection(900);
        let q = matrix(design.ncols(), design.ncols(), 23);
        let x = design.to_dense().dot(&q);
        let reparam =
            crate::matrix::ReparamOperator::new(design.with_sparse_factor(), Arc::new(q));
        let f = matrix(x.ncols(), 5, 2);
        let energy = reparam.sparse_rows().unwrap().row_energies(f.view());
        let expected = x.dot(&f).map_axis(Axis(1), |row| row.dot(&row));
        close(&column(&energy), &column(&expected));
        let design = DesignMatrix::Dense(DenseDesignMatrix::from(Arc::new(reparam)));
        close(&design.with_sparse_factor().to_dense(), &x);
    }

    #[test]
    fn a_centered_basis_stays_dense_until_its_factor_is_asked_for() {
        let sparse = banded(800, 24, 6);
        let z = matrix(24, 23, 8);
        let product = DesignMatrix::Sparse(sparse.clone()).to_dense().dot(&z);
        let design = DenseDesignMatrix::from_sparse_product(product.clone(), &sparse, &z);
        assert!(design.is_materialized_dense());
        let factored = DesignMatrix::Dense(design).with_sparse_factor();
        assert!(factored.as_dense_ref().is_none());
        close(&factored.to_dense(), &product);
    }

    #[test]
    fn a_matrix_less_a_product_is_a_matrix_and_keeps_its_factor() {
        let (n, q) = (3_000, 60);
        let sparse = banded(n, q, 6);
        let z = matrix(q, q - 1, 8);
        let product = DesignMatrix::Sparse(sparse.clone()).to_dense().dot(&z);
        let (columns, coefficients) = (matrix(n, 2, 4), matrix(2, q - 1, 5));
        let expected = &product - &columns.dot(&coefficients);
        let less = |design: DenseDesignMatrix| {
            design.minus_product(columns.view(), coefficients.view())
        };

        let factored = less(DenseDesignMatrix::from_sparse_product(product.clone(), &sparse, &z));
        let factored = factored.expect("a product that is written out");
        let full = less(DenseDesignMatrix::from(product)).expect("a matrix");
        for design in [&factored, &full] {
            assert!(design.is_materialized_dense());
            close(&design.to_dense(), &expected);
        }
        let by_nonzeros = DesignMatrix::Dense(factored).with_sparse_factor();
        assert!(by_nonzeros.as_dense_ref().is_none());
        close(&by_nonzeros.to_dense(), &expected);
        assert!(DesignMatrix::Dense(full).with_sparse_factor().as_dense_ref().is_some());

        let operator = DenseDesignMatrix::from(Arc::new(DesignMatrix::Sparse(sparse)));
        assert!(less(operator).is_none());
    }

    /// At `mean/scale = 1e8` the raw column's `Σwx²` holds none of the digits
    /// of the centred one.
    #[test]
    fn a_column_far_from_zero_keeps_the_digits_of_its_centred_gram() {
        let n = 1_500;
        let raw = Array2::from_shape_fn((n, 1), |(i, _)| 1.0e8 + noise(i + 5));
        let block = BlockDesignOperator::new(vec![
            DesignBlock::Intercept(n),
            DesignBlock::Dense(DenseDesignMatrix::from(raw)),
            smooth(n, 1),
        ])
        .unwrap();
        let inner = DesignMatrix::Dense(DenseDesignMatrix::from(Arc::new(block)));
        let conditioned = ConditionedDesign::new(inner, vec![(1, 1.0e8, 1.0)]);
        let design = DesignMatrix::Dense(DenseDesignMatrix::from(Arc::new(conditioned)));
        let x = design.to_dense();
        let factored = design.clone().with_sparse_factor();
        assert_ne!(factored.cache_token(), design.cache_token());
        let w = Array1::from_shape_fn(n, |i| noise(i + 3));
        let weighted = &x * &w.view().insert_axis(Axis(1));
        close(&factored.diag_xtw_x(&w).unwrap(), &x.t().dot(&weighted));
    }

    #[test]
    fn a_design_without_sparse_rows_is_left_alone() {
        let x = matrix(300, 30, 1);
        let block = BlockDesignOperator::new(vec![
            DesignBlock::Intercept(300),
            DesignBlock::Dense(DenseDesignMatrix::from(x)),
        ])
        .unwrap();
        let design = DesignMatrix::Dense(DenseDesignMatrix::from(Arc::new(block)));
        let token = design.cache_token();
        assert_eq!(design.with_sparse_factor().cache_token(), token);
    }
}
