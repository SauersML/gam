// Real concern-organized submodule of the gamlss family stack.
// Cross-module items are re-exported flat through the parent (`gamlss.rs`),
// so `use super::*;` makes the sibling-concern symbols this module references
// resolve through the parent namespace.
use super::*;
use ndarray::{CowArray, Ix2};
use std::ops::Range;

/// A design and the coefficients of the joint vector that it reads.
pub(crate) struct RowCoeffChannel {
    range: Range<usize>,
    design: SharedDesign,
}

/// An immutable row design shared by every operator its owner builds, under an identity the
/// owner mints once. The pair-gram cache keys on that identity, never on the allocation's
/// address: an address is reused once its design is freed, so a table keyed on it can be read
/// back for a different design. Two owners holding identical content mint different identities
/// and miss each other's tables, which is the safe direction (#2940, #2515).
///
/// A design that is not a dense array stays as it is. It is applied through its own products or
/// one chunk of rows at a time, and never formed as a whole.
#[derive(Clone)]
pub(crate) struct SharedDesign {
    matrix: DesignMatrix,
    identity: u64,
}

impl SharedDesign {
    /// Give `matrix` a fresh identity. An owner calls this once and hands the result to every
    /// operator it builds.
    pub(crate) fn new(matrix: impl Into<DesignMatrix>) -> Self {
        static NEXT_IDENTITY: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        Self {
            matrix: matrix.into(),
            identity: NEXT_IDENTITY.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
        }
    }

    /// The design. There is no mutable access: a changed design is a new `SharedDesign` with a
    /// new identity, so an identity always names one content.
    pub(crate) fn matrix(&self) -> &DesignMatrix {
        &self.matrix
    }

    /// The rows `rows` as a dense block, borrowed where the design is a dense array.
    pub(crate) fn rows(&self, rows: Range<usize>) -> CowArray<'_, f64, Ix2> {
        match self.matrix.as_dense_ref() {
            Some(dense) => dense.slice(s![rows, ..]).into(),
            None => self
                .matrix
                .try_row_chunk(rows)
                .expect("a design yields every chunk of its rows")
                .into(),
        }
    }

    /// `X v`.
    pub(crate) fn times(&self, v: ArrayView1<'_, f64>) -> Array1<f64> {
        self.matrix.matrixvectormultiply(&v.to_owned())
    }

    /// `X V`.
    pub(crate) fn times_each(&self, columns: ArrayView2<'_, f64>) -> Array2<f64> {
        if let Some(dense) = self.matrix.as_dense_ref() {
            return fast_ab(dense, &columns);
        }
        let mut images = Array2::<f64>::zeros((self.matrix.nrows(), columns.ncols()));
        for (mut image, column) in images.columns_mut().into_iter().zip(columns.columns()) {
            image.assign(&self.times(column));
        }
        images
    }

    /// `X v`, written into `out`.
    fn times_into(&self, v: ArrayView1<'_, f64>, out: &mut Array1<f64>) {
        match self.matrix.as_dense_ref() {
            Some(dense) => gam_linalg::faer_ndarray::fast_av_into(dense, &v, out),
            None => out.assign(&self.times(v)),
        }
    }

    /// `Xᵀ r`.
    pub(crate) fn transpose_times(&self, r: &Array1<f64>) -> Array1<f64> {
        self.matrix.transpose_vector_multiply(r)
    }
}

/// Symmetric pair coefficients `c_{ab}` for `a ≤ b`. The operator adds
/// `X_a^T diag(c_{ab}) X_b` to the output of channel `a`'s coefficients and the
/// transpose contribution `X_b^T diag(c_{ab}) X_a` to channel `b`'s when `a != b`.
pub(crate) struct RowCoeffPair {
    pub(crate) a: usize,
    pub(crate) b: usize,
    pub(crate) coeff: Array1<f64>,
}

/// Pooled per-call scratch for `RowCoeffOperator::mul_vec`. Each call
/// pops a buffer set; if the pool is empty (parallel callers exhausted
/// it) we allocate fresh — the alloc is amortized as concurrent callers
/// recycle. The pool's `Mutex` is taken only for `pop`/`push` (constant
/// time), never during the matmul.
///
/// **Invariant**: every buffer in `pool[k].u[ch]` and `pool[k].r[ch]` has
/// length `nrows`. `mul_vec` overwrites `u` via `fast_av_into` and
/// zeroes-then-accumulates `r`, leaving both buffers in any state on
/// return — callers must not depend on residual content.
pub(crate) struct RowCoeffScratch {
    pub(crate) u: Vec<Array1<f64>>,
    pub(crate) r: Vec<Array1<f64>>,
}

/// Matrix-free operator for joint Hessians and their directional derivatives,
/// which decompose as `H = sum_{a,b} X_a^T diag(c_{ab}) X_b`
/// with each `X_a` an `n × p_a` design and `c_{ab}` an `n` row coefficient
/// vector. `mul_vec` applies the operator in O(n · sum_a p_a) per call,
/// reusing pre-sized scratch buffers for `u`, `r` from a small lock-pool
/// so concurrent `mul_vec` callers do not serialize on the same scratch.
///
/// Several channels may read the same coefficients; each one's contribution is
/// added into the slice of the output that it reads.
pub(crate) struct RowCoeffOperator {
    pub(crate) channels: Vec<RowCoeffChannel>,
    pub(crate) dim: usize,
    pub(crate) pair_coeffs: Vec<RowCoeffPair>,
    pub(crate) nrows: usize,
    pub(crate) scratch_pool: std::sync::Mutex<Vec<RowCoeffScratch>>,
}

impl RowCoeffOperator {
    /// The operator over `dim` coefficients from its channels, each with the
    /// coefficients it reads, and its pairs as `(a, b, coeff)`. Pre-allocates one
    /// scratch in the pool so the first `mul_vec` call skips allocation.
    pub(crate) fn new(
        dim: usize,
        channels: Vec<(Range<usize>, SharedDesign)>,
        pairs: Vec<(usize, usize, Array1<f64>)>,
        nrows: usize,
    ) -> Self {
        let channels: Vec<RowCoeffChannel> = channels
            .into_iter()
            .map(|(range, design)| RowCoeffChannel { range, design })
            .collect();
        let pair_coeffs: Vec<RowCoeffPair> = pairs
            .into_iter()
            .map(|(a, b, coeff)| RowCoeffPair { a, b, coeff })
            .collect();
        let n_ch = channels.len();
        let initial = RowCoeffScratch {
            u: (0..n_ch).map(|_| Array1::<f64>::zeros(nrows)).collect(),
            r: (0..n_ch).map(|_| Array1::<f64>::zeros(nrows)).collect(),
        };
        Self {
            channels,
            dim,
            pair_coeffs,
            nrows,
            scratch_pool: std::sync::Mutex::new(vec![initial]),
        }
    }

    /// Put the operator on an outer-subsample row measure: scale every pair
    /// coefficient by the per-row Horvitz–Thompson factor from
    /// [`outer_subsample_row_factor`]. The operator is row-linear in its pair
    /// coefficients, so this is exactly the subsampled sum. `None` (no
    /// subsample) returns the operator unchanged.
    pub(crate) fn with_row_factor(mut self, row_factor: Option<&Array1<f64>>) -> Self {
        if let Some(factor) = row_factor {
            for pair in &mut self.pair_coeffs {
                pair.coeff *= factor;
            }
        }
        self
    }

    pub(crate) fn acquire_scratch(&self) -> RowCoeffScratch {
        self.scratch_pool
            .lock()
            .expect("RowCoeffOperator scratch pool poisoned")
            .pop()
            .unwrap_or_else(|| {
                let n_ch = self.channels.len();
                RowCoeffScratch {
                    u: (0..n_ch)
                        .map(|_| Array1::<f64>::zeros(self.nrows))
                        .collect(),
                    r: (0..n_ch)
                        .map(|_| Array1::<f64>::zeros(self.nrows))
                        .collect(),
                }
            })
    }

    pub(crate) fn release_scratch(&self, scratch: RowCoeffScratch) {
        self.scratch_pool
            .lock()
            .expect("RowCoeffOperator scratch pool poisoned")
            .push(scratch);
    }

    /// Exact diagonal of the assembled operator, `O(n · Σ_a p_a)`.
    ///
    /// `H = Σ_{pairs} X_aᵀ diag(c) X_b (+ transpose when a ≠ b)`, so a pair
    /// contributes diagonal mass only when both channels read the SAME
    /// coefficients: `Σ_i c_i · X_a[i,j]²` for `a == b`, and
    /// `2 Σ_i c_i · X_a[i,j] · X_b[i,j]` for distinct channels of one block.
    /// Cross-block pairs land strictly off the block diagonal.
    ///
    /// This is what lets a matvec-only workspace hand
    /// `exact_newton_joint_hessian_source_from_workspace` a complete
    /// operator source: the resolver requires a finite diagonal (probe +
    /// preconditioner) alongside the HVP, and returning `None` there makes
    /// every joint-workspace fit of the family fail at the inner-solve
    /// boundary with "supplied no inner-solve curvature source" (#2299).
    pub(crate) fn diagonal(&self) -> Array1<f64> {
        let mut diag = Array1::<f64>::zeros(self.dim);
        for pair in &self.pair_coeffs {
            let (a, b) = (&self.channels[pair.a], &self.channels[pair.b]);
            if a.range != b.range {
                continue;
            }
            let mut block = diag.slice_mut(s![a.range.clone()]);
            if pair.a == pair.b {
                let squares = a.design.matrix().diag_gram(&pair.coeff);
                block += &squares.expect("one finite coefficient per row");
                continue;
            }
            for rows in exact_design_row_chunks(self.nrows, 2 * a.range.len()) {
                let left = a.design.rows(rows.clone());
                let right = b.design.rows(rows.clone());
                let lines = left.rows().into_iter().zip(right.rows());
                for ((left, right), c) in lines.zip(pair.coeff.slice(s![rows])) {
                    for ((entry, x_a), x_b) in block.iter_mut().zip(left).zip(right) {
                        *entry += 2.0 * c * x_a * x_b;
                    }
                }
            }
        }
        diag
    }

    /// The rows `rows` of every channel's design.
    fn design_rows(&self, rows: Range<usize>) -> Vec<CowArray<'_, f64, Ix2>> {
        self.channels.iter().map(|ch| ch.design.rows(rows.clone())).collect()
    }

    /// `X_c F` for every channel `c`, on the rows that `designs` holds.
    fn projected_channels(
        &self,
        designs: &[CowArray<'_, f64, Ix2>],
        factor: &Array2<f64>,
    ) -> Vec<Array2<f64>> {
        self.channels
            .iter()
            .zip(designs)
            .map(|(ch, design)| fast_ab(design, &factor.slice(s![ch.range.clone(), ..])))
            .collect()
    }

    pub(crate) fn projected_trace(&self, factor: &Array2<f64>) -> f64 {
        let grams = self.projected_pair_gram_table(factor);
        self.trace_from_pair_gram_table(grams.view())
    }

    pub(crate) fn projected_pair_gram_cache_id(&self) -> usize {
        let mut hasher = DefaultHasher::new();
        "RowCoeffOperator::projected_pair_gram_table".hash(&mut hasher);
        self.nrows.hash(&mut hasher);
        self.dim.hash(&mut hasher);
        self.channels.len().hash(&mut hasher);
        self.pair_coeffs.len().hash(&mut hasher);
        for (idx, ch) in self.channels.iter().enumerate() {
            idx.hash(&mut hasher);
            ch.design.identity.hash(&mut hasher);
            ch.range.hash(&mut hasher);
        }
        for (idx, pair) in self.pair_coeffs.iter().enumerate() {
            idx.hash(&mut hasher);
            pair.a.hash(&mut hasher);
            pair.b.hash(&mut hasher);
        }
        hasher.finish() as usize
    }

    pub(crate) fn projected_pair_gram_table(&self, factor: &Array2<f64>) -> Array2<f64> {
        assert_eq!(
            factor.nrows(),
            self.dim,
            "row-coefficient cached projected trace factor row mismatch: factor rows={} but dim={}",
            factor.nrows(),
            self.dim
        );
        let rank = factor.ncols();
        let pair_count = self.pair_coeffs.len();
        if self.nrows == 0 || rank == 0 || pair_count == 0 {
            return Array2::<f64>::zeros((self.nrows, pair_count));
        }
        let rows_per_chunk =
            gamlss_projected_trace_chunk_rows(rank, self.channels.len(), pair_count)
                .min(self.nrows.max(1));
        let mut grams = Array2::<f64>::zeros((self.nrows, pair_count));
        let fill_chunk = |start: usize, mut out_chunk: ndarray::ArrayViewMut2<'_, f64>| {
            let end = (start + rows_per_chunk).min(self.nrows);
            let projected = self.projected_channels(&self.design_rows(start..end), factor);
            for (pair_idx, pair) in self.pair_coeffs.iter().enumerate() {
                let u_a = &projected[pair.a];
                let u_b = &projected[pair.b];
                for local_i in 0..u_a.nrows() {
                    let mut value = 0.0;
                    for col in 0..rank {
                        value += u_a[[local_i, col]] * u_b[[local_i, col]];
                    }
                    out_chunk[[local_i, pair_idx]] = value;
                }
            }
        };
        if gam_runtime::parallel::at_top_level() && self.nrows > rows_per_chunk {
            gam_runtime::parallel::fan_out(|| {
                grams
                    .axis_chunks_iter_mut(Axis(0), rows_per_chunk)
                    .into_par_iter()
                    .enumerate()
                    .for_each(|(chunk_idx, out_chunk)| {
                        fill_chunk(chunk_idx * rows_per_chunk, out_chunk)
                    })
            });
        } else {
            for start in (0..self.nrows).step_by(rows_per_chunk) {
                let end = (start + rows_per_chunk).min(self.nrows);
                let out_chunk = grams.slice_mut(s![start..end, ..]);
                fill_chunk(start, out_chunk);
            }
        }
        grams
    }

    pub(crate) fn trace_from_pair_gram_table(&self, grams: ArrayView2<'_, f64>) -> f64 {
        assert_eq!(grams.nrows(), self.nrows);
        assert_eq!(grams.ncols(), self.pair_coeffs.len());
        let mut trace = 0.0;
        for i in 0..self.nrows {
            for (pair_idx, pair) in self.pair_coeffs.iter().enumerate() {
                let multiplier = if pair.a == pair.b { 1.0 } else { 2.0 };
                trace += multiplier * pair.coeff[i] * grams[[i, pair_idx]];
            }
        }
        trace
    }
}

impl gam_problem::HyperOperator for RowCoeffOperator {
    fn dim(&self) -> usize {
        self.dim
    }

    fn mul_vec(&self, v: &Array1<f64>) -> Array1<f64> {
        assert_eq!(v.len(), self.dim);
        let mut scratch = self.acquire_scratch();
        let RowCoeffScratch { u, r } = &mut scratch;

        // 1) u_a = X_a · v[range_a], into the pre-sized scratch buffer.
        for (ch, u) in self.channels.iter().zip(u.iter_mut()) {
            ch.design.times_into(v.slice(s![ch.range.clone()]), u);
        }

        // 2) r_a = sum_b c_{ab} ⊙ u_b. Zero-then-accumulate; pair coeffs
        //    contribute symmetrically when `a != b`.
        for slot in r.iter_mut() {
            slot.fill(0.0);
        }
        for pair in &self.pair_coeffs {
            let a = pair.a;
            let b = pair.b;
            let coeff = pair
                .coeff
                .as_slice()
                .expect("RowCoeffOperator pair coeff must be contiguous");
            // r[a] += coeff ⊙ u[b]; if a != b also r[b] += coeff ⊙ u[a].
            // Split the borrow so r[a] and r[b] (or u[a] and u[b]) can be
            // accessed simultaneously when a != b.
            // These per-row `r += c ⊙ u` updates are memory-bandwidth-bound
            // O(n) saxpys. Fanning each one out over Rayon is a net loss: the
            // real arithmetic is the design matvecs (`fast_av`/`fast_atv`,
            // already faer-parallel), and `to_dense` calls `mul_vec` `dim`
            // times, so a per-call Rayon fan-out here spends almost all its
            // wall time in join/latch thread-sync rather than the saxpy (#1720).
            // Run them serially.
            if a == b {
                let u_a = u[a]
                    .as_slice()
                    .expect("RowCoeffOperator u must be contiguous");
                let r_a = r[a]
                    .as_slice_mut()
                    .expect("RowCoeffOperator r must be contiguous");
                for ((r, c), u) in r_a.iter_mut().zip(coeff.iter()).zip(u_a.iter()) {
                    *r += c * u;
                }
            } else {
                let (r_a_slice, r_b_slice) = if a < b {
                    let (left, right) = r.split_at_mut(b);
                    (
                        left[a].as_slice_mut().expect("contiguous"),
                        right[0].as_slice_mut().expect("contiguous"),
                    )
                } else {
                    let (left, right) = r.split_at_mut(a);
                    (
                        right[0].as_slice_mut().expect("contiguous"),
                        left[b].as_slice_mut().expect("contiguous"),
                    )
                };
                let u_a = u[a].as_slice().expect("contiguous");
                let u_b = u[b].as_slice().expect("contiguous");
                for ((((ra, rb), c), ua), ub) in r_a_slice
                    .iter_mut()
                    .zip(r_b_slice.iter_mut())
                    .zip(coeff.iter())
                    .zip(u_a.iter())
                    .zip(u_b.iter())
                {
                    *ra += c * ub;
                    *rb += c * ua;
                }
            }
        }

        // 3) Output[range_a] += X_a^T r_a per channel.
        let mut out = Array1::<f64>::zeros(self.dim);
        for (ch, r) in self.channels.iter().zip(r.iter()) {
            let mut block = out.slice_mut(s![ch.range.clone()]);
            block += &ch.design.transpose_times(r);
        }
        self.release_scratch(scratch);
        out
    }

    /// All columns of `factor` share two products with each channel's design per row chunk.
    fn mul_mat(&self, factor: &Array2<f64>) -> Array2<f64> {
        assert_eq!(factor.nrows(), self.dim);
        let columns = factor.ncols();
        let mut out = Array2::<f64>::zeros((self.dim, columns));
        let rows_per_chunk =
            gamlss_projected_trace_chunk_rows(2 * columns, self.channels.len(), 0);
        for start in (0..self.nrows).step_by(rows_per_chunk) {
            let rows = start..(start + rows_per_chunk).min(self.nrows);
            let designs = self.design_rows(rows.clone());
            let projected = self.projected_channels(&designs, factor);
            let mut weighted =
                vec![Array2::<f64>::zeros((rows.len(), columns)); self.channels.len()];
            for pair in &self.pair_coeffs {
                let coeff = pair.coeff.slice(s![rows.clone()]);
                let both = [(pair.a, pair.b), (pair.b, pair.a)];
                let orders = if pair.a == pair.b { &both[..1] } else { &both[..] };
                for &(to, from) in orders {
                    let from = projected[from].columns();
                    for (image, from) in weighted[to].columns_mut().into_iter().zip(from) {
                        ndarray::Zip::from(image)
                            .and(from)
                            .and(coeff)
                            .for_each(|image, &from, &c| *image += c * from);
                    }
                }
            }
            for ((ch, design), weighted) in self.channels.iter().zip(&designs).zip(&weighted) {
                let mut block = out.slice_mut(s![ch.range.clone(), ..]);
                block += &gam_linalg::faer_ndarray::fast_atb(design, weighted);
            }
        }
        out
    }

    fn mul_basis_columns_into(&self, start: usize, mut out: ndarray::ArrayViewMut2<'_, f64>) {
        let cols = out.ncols();
        assert!(start + cols <= self.dim);
        let mut basis = Array1::<f64>::zeros(self.dim);
        for local_col in 0..cols {
            let global_col = start + local_col;
            basis[global_col] = 1.0;
            let col = self.mul_vec(&basis);
            out.column_mut(local_col).assign(&col);
            basis[global_col] = 0.0;
        }
    }

    fn to_dense(&self) -> Array2<f64> {
        // Assemble the dense operator directly from its `Σ X_aᵀ diag(c_ab) X_b`
        // structure instead of probing `dim` basis columns through `mul_vec`
        // (#1720). Basis probing runs `dim` matvecs on every channel design —
        // `O(dim · n · Σ p_b)` — and re-forms the same block Grams `dim` times;
        // the direct form computes each `p_a × p_b` block once as a single
        // weighted `Xᵀ(diag(c) X)` gemm, cutting both the matmul FLOPs and the
        // per-`mul_vec` scratch/latch traffic. The result is identical column
        // for column: `mul_vec(e_j)` is exactly column `j` of this matrix.
        let mut out = Array2::<f64>::zeros((self.dim, self.dim));
        for pair in &self.pair_coeffs {
            let (a, b) = (&self.channels[pair.a], &self.channels[pair.b]);
            let block = if pair.a == pair.b {
                xt_diag_x_design(a.design.matrix(), &pair.coeff)
            } else {
                xt_diag_y_design(a.design.matrix(), &pair.coeff, b.design.matrix())
            }
            .expect("one finite coefficient per row");
            let mut upper = out.slice_mut(s![a.range.clone(), b.range.clone()]);
            upper += &block;
            if pair.a != pair.b {
                // X_bᵀ diag(coeff) X_a is the transpose of the block above.
                let mut lower = out.slice_mut(s![b.range.clone(), a.range.clone()]);
                lower += &block.t();
            }
        }
        out
    }

    fn trace_projected_factor(&self, factor: &Array2<f64>) -> f64 {
        self.projected_trace(factor)
    }

    fn trace_projected_factor_cached(
        &self,
        factor: &Array2<f64>,
        cache: &gam_problem::ProjectedFactorCache,
    ) -> f64 {
        let key = gam_problem::ProjectedFactorKey::from_factor_view(
            self.projected_pair_gram_cache_id(),
            factor.view(),
        );
        let grams = cache.get_or_insert_with(key, || self.projected_pair_gram_table(factor));
        self.trace_from_pair_gram_table(grams.view())
    }

    fn is_implicit(&self) -> bool {
        true
    }
}

/// Dense per-row Horvitz–Thompson factor of an outer-row subsample: the
/// inverse-inclusion weight `1/π_i` on every sampled row and `0` on every other
/// row. A joint-Hessian workspace keeps it so that the value Hessian and its
/// β-directional derivatives `D_βH[u]` and `D²_βH[u,v]` all sum over one row
/// measure. Every one of them is row-linear in its row coefficients, so
/// scaling those coefficients by this factor is exactly the subsampled sum.
pub(crate) fn outer_subsample_row_factor(
    rows: &[crate::outer_subsample::WeightedOuterRow],
    n: usize,
) -> Array1<f64> {
    let mut factor = Array1::<f64>::zeros(n);
    for r in rows {
        factor[r.index] = r.weight;
    }
    factor
}

#[cfg(test)]
mod pair_gram_identity_tests {
    use super::*;

    fn design(n: usize, p: usize, salt: usize) -> Array2<f64> {
        Array2::from_shape_fn((n, p), |(i, j)| ((i * 7 + j * 3 + salt * 5) % 11) as f64 - 5.0)
    }

    fn operator(x_a: SharedDesign, x_b: SharedDesign, n: usize, scale: f64) -> RowCoeffOperator {
        let (pa, pb) = (x_a.matrix.ncols(), x_b.matrix.ncols());
        RowCoeffOperator::new(
            pa + pb,
            vec![(0..pa, x_a), (pa..pa + pb, x_b)],
            vec![
                (0, 0, Array1::from_elem(n, scale)),
                (0, 1, Array1::from_elem(n, 0.5 * scale)),
                (1, 1, Array1::from_elem(n, 2.0 * scale)),
            ],
            n,
        )
    }

    /// A pair-gram table depends only on the designs and the factor, so every operator one owner
    /// builds shares one identity, whatever its row coefficients. Two owners of identical content
    /// mint distinct identities, and miss each other's tables. And an owner built right after
    /// another is dropped never inherits the dropped owner's identity, even when the allocator
    /// hands it the freed memory: an allocation-address key fails this last check whenever that
    /// memory is reused (#2940, #2515).
    #[test]
    fn pair_gram_identity_follows_the_owner_not_the_address() {
        let n = 9;
        let x_a = SharedDesign::new(design(n, 3, 1));
        let x_b = SharedDesign::new(design(n, 2, 2));
        let first = operator(x_a.clone(), x_b.clone(), n, 1.0);
        let second = operator(x_a.clone(), x_b.clone(), n, -3.0);
        assert_eq!(
            first.projected_pair_gram_cache_id(),
            second.projected_pair_gram_cache_id(),
            "operators of one owner must share one pair-gram identity"
        );
        let twin = operator(
            SharedDesign::new(design(n, 3, 1)),
            SharedDesign::new(design(n, 2, 2)),
            n,
            1.0,
        );
        assert_ne!(
            first.projected_pair_gram_cache_id(),
            twin.projected_pair_gram_cache_id(),
            "two owners of identical content must mint distinct identities"
        );
        // Every dropped owner's identity is recorded: freed blocks of one size class can come
        // back in a different channel order, so reuse may surface an owner or two later.
        let mut seen = std::collections::HashSet::new();
        assert!(seen.insert(first.projected_pair_gram_cache_id()));
        assert!(seen.insert(twin.projected_pair_gram_cache_id()));
        drop(first);
        drop(second);
        drop(twin);
        drop(x_a);
        drop(x_b);
        for salt in 3..1003 {
            let other = operator(
                SharedDesign::new(design(n, 3, salt)),
                SharedDesign::new(design(n, 2, salt + 1)),
                n,
                1.0,
            );
            let identity = other.projected_pair_gram_cache_id();
            assert!(
                seen.insert(identity),
                "owner {salt} inherited the identity of a dropped owner"
            );
            drop(other);
        }
    }

    /// The pin an allocation-address key fails deterministically: trace through a cache that
    /// outlives the operator, then change the design in place at the same address. The rebuilt
    /// operator's cached trace must be the fresh trace, never the stale table's (#2940).
    #[test]
    fn a_design_changed_at_the_same_address_never_reads_the_old_pair_gram_table() {
        use gam_problem::HyperOperator;
        let n = 9;
        let cache = gam_problem::ProjectedFactorCache::default();
        let factor = Array2::from_shape_fn((5, 2), |(i, j)| ((i + 2 * j) % 5) as f64 - 2.0);
        let x_b = SharedDesign::new(design(n, 2, 2));
        let mut x_a = Arc::new(design(n, 3, 1));
        let original = operator(SharedDesign::new(x_a.clone()), x_b.clone(), n, 1.0);
        let before = original.trace_projected_factor_cached(&factor, &cache);
        drop(original);
        let address = Arc::as_ptr(&x_a);
        Arc::get_mut(&mut x_a)
            .expect("dropping the operator leaves the design uniquely owned")
            .mapv_inplace(|value| 2.0 * value + 1.0);
        assert_eq!(
            Arc::as_ptr(&x_a),
            address,
            "the control must change the design at the same address"
        );
        let rebuilt = operator(SharedDesign::new(x_a.clone()), x_b.clone(), n, 1.0);
        let fresh = rebuilt.trace_projected_factor(&factor);
        let cached = rebuilt.trace_projected_factor_cached(&factor, &cache);
        assert_ne!(
            before.to_bits(),
            fresh.to_bits(),
            "the control needs the changed design to change the trace"
        );
        assert_eq!(
            cached.to_bits(),
            fresh.to_bits(),
            "the rebuilt operator read a stale pair-gram table: cached {cached}, fresh {fresh}, \
             before {before}"
        );
    }
}

#[cfg(test)]
mod diagonal_exactness_tests {
    use super::*;
    use gam_problem::HyperOperator;

    /// The closed-form diagonal must match the dense assembly entry-for-entry
    /// across every pair kind: same-channel (`a == a`), distinct channels on
    /// one block (`2·c·X_a[i,j]·X_b[i,j]` — the mean-wiggle basis/basis_d1
    /// layout), and cross-block pairs (no diagonal mass).
    #[test]
    fn diagonal_matches_dense_assembly_for_every_pair_kind() {
        let n = 23;
        let (p0, p1) = (4, 3);
        let mix = |i: usize, j: usize, salt: usize| -> f64 {
            (((i * 31 + j * 17 + salt * 101) % 97) as f64 / 48.5) - 1.0
        };
        let x_eta = SharedDesign::new(Array2::from_shape_fn((n, p0), |(i, j)| mix(i, j, 1)));
        let basis = SharedDesign::new(Array2::from_shape_fn((n, p1), |(i, j)| mix(i, j, 2)));
        let basis_d1 = SharedDesign::new(Array2::from_shape_fn((n, p1), |(i, j)| mix(i, j, 3)));
        let c0 = Array1::from_shape_fn(n, |i| 0.4 + mix(i, 0, 4).abs());
        let c1 = Array1::from_shape_fn(n, |i| mix(i, 0, 5));
        let c2 = Array1::from_shape_fn(n, |i| mix(i, 0, 6));
        let c3 = Array1::from_shape_fn(n, |i| 0.3 + mix(i, 0, 7).abs());
        let c4 = Array1::from_shape_fn(n, |i| mix(i, 0, 8));
        let op = RowCoeffOperator::new(
            p0 + p1,
            vec![(0..p0, x_eta), (p0..p0 + p1, basis), (p0..p0 + p1, basis_d1)],
            vec![
                (0, 0, c0), // same channel, block 0
                (0, 1, c1), // cross block: no diagonal mass
                (0, 2, c2), // cross block: no diagonal mass
                (1, 1, c3), // same channel, block 1
                (1, 2, c4), // distinct channels sharing block 1
            ],
            n,
        );
        let diag = op.diagonal();
        let total = p0 + p1;
        assert_eq!(diag.len(), total);
        for j in 0..total {
            let mut e = Array1::<f64>::zeros(total);
            e[j] = 1.0;
            let column = op.mul_vec(&e);
            assert!(
                (diag[j] - column[j]).abs() <= 1e-12 * (1.0 + column[j].abs()),
                "diagonal entry {j}: closed-form {} vs dense {}",
                diag[j],
                column[j]
            );
        }
    }
}

#[cfg(test)]
mod to_dense_direct_1720_tests {
    use super::*;
    use gam_problem::HyperOperator;

    /// Deterministic, allocation-free pseudo-random value in `[-1, 1)` keyed by
    /// `(i, j, salt)` — a splitmix64 finaliser over a mixed index. Gives every
    /// test run identical designs/coefficients without an RNG dependency.
    fn pseudo(i: usize, j: usize, salt: u64) -> f64 {
        let mut z = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (j as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
            ^ salt.wrapping_mul(0x1656_67B1_9E37_79F9);
        z ^= z >> 30;
        z = z.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z ^= z >> 27;
        z = z.wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z as f64 / u64::MAX as f64) * 2.0 - 1.0
    }

    /// A two-block Gaussian-location-scale-shaped row-coefficient operator:
    /// designs `X_mu (n×pa)`, `X_ls (n×pb)`, and the three symmetric per-row
    /// pair coefficients `(0,0)`, `(0,1)`, `(1,1)` — the exact channel/pair
    /// layout of the outer Hessian correction.
    fn build_op(n: usize, pa: usize, pb: usize) -> RowCoeffOperator {
        let x_a = SharedDesign::new(Array2::from_shape_fn((n, pa), |(i, j)| pseudo(i, j, 1)));
        let x_b = SharedDesign::new(Array2::from_shape_fn((n, pb), |(i, j)| pseudo(i, j, 2)));
        let c_aa = Array1::from_shape_fn(n, |i| 0.5 + 0.25 * pseudo(i, 0, 3).abs());
        let c_ab = Array1::from_shape_fn(n, |i| pseudo(i, 0, 4));
        let c_bb = Array1::from_shape_fn(n, |i| 0.5 + 0.25 * pseudo(i, 0, 5).abs());
        RowCoeffOperator::new(
            pa + pb,
            vec![(0..pa, x_a), (pa..pa + pb, x_b)],
            vec![(0, 0, c_aa), (0, 1, c_ab), (1, 1, c_bb)],
            n,
        )
    }

    /// The direct block-Gram `to_dense` (#1720) must be identical, column for
    /// column, to the basis-vector-probing reference it replaced: column `j` of
    /// the dense operator is exactly `mul_vec(e_j)`. This is an independent code
    /// path (per-column matvec) from the direct `X_aᵀ diag(c) X_b` assembly, so
    /// agreement pins the fast path's correctness, not a value against itself.
    /// Both forms are linear in n at fixed width, so the #1720 gain is a
    /// constant factor that no row-scaling ratio can separate from the probe;
    /// this value pin is the change's whole contract.
    #[test]
    fn to_dense_matches_basis_probe_reference_1720() {
        let op = build_op(257, 5, 4);
        let direct = op.to_dense();
        let dim = op.dim();
        let mut reference = Array2::<f64>::zeros((dim, dim));
        for j in 0..dim {
            let mut e = Array1::<f64>::zeros(dim);
            e[j] = 1.0;
            reference.column_mut(j).assign(&op.mul_vec(&e));
        }
        let max_abs = direct
            .iter()
            .zip(reference.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let scale = reference
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max)
            .max(1.0);
        assert!(
            max_abs <= 1e-9 * scale,
            "direct to_dense diverged from the basis-probe reference: max_abs={max_abs} scale={scale}"
        );
    }

    /// More rows than one chunk holds, so the shares of the chunks have to add up.
    #[test]
    fn the_product_with_a_matrix_is_the_product_with_each_column() {
        let op = build_op(GAMLSS_PROJECTED_TRACE_MAX_CHUNK_ROWS + 57, 5, 4);
        let factor = Array2::from_shape_fn((op.dim(), 3), |(i, j)| pseudo(i, j, 6));
        let product = op.mul_mat(&factor);
        assert_eq!(product.dim(), factor.dim());
        for (image, column) in product.columns().into_iter().zip(factor.columns()) {
            let expected = op.mul_vec(&column.to_owned());
            let scale = expected.iter().fold(0.0_f64, |scale, value| scale.max(value.abs()));
            for (value, expected) in image.iter().zip(&expected) {
                assert!((value - expected).abs() <= 1e-10 * scale, "{value} for {expected}");
            }
        }
    }
}
