// Real concern-organized submodule of the gamlss family stack.
// Cross-module items are re-exported flat through the parent (`gamlss.rs`),
// so `use super::*;` makes the sibling-concern symbols this module references
// resolve through the parent namespace.
use super::*;

pub(crate) struct RowCoeffChannel {
    pub(crate) block: usize,
    pub(crate) design: Arc<Array2<f64>>,
    /// The identity of the [`SharedDesign`] this channel reads.
    pub(crate) identity: u64,
}

/// An immutable row design shared by every operator its owner builds, under an identity the
/// owner mints once. The pair-gram cache keys on that identity, never on the allocation's
/// address: an address is reused once its design is freed, so a table keyed on it can be read
/// back for a different design. Two owners holding identical content mint different identities
/// and miss each other's tables, which is the safe direction (#2940, #2515).
#[derive(Clone)]
pub(crate) struct SharedDesign {
    matrix: Arc<Array2<f64>>,
    identity: u64,
}

impl SharedDesign {
    /// The design. There is no mutable access: a changed design is a new `SharedDesign` with a
    /// new identity, so an identity always names one content.
    pub(crate) fn matrix(&self) -> &Arc<Array2<f64>> {
        &self.matrix
    }

    /// Own `matrix` under a fresh identity.
    pub(crate) fn new(matrix: Array2<f64>) -> Self {
        Self::from_arc(Arc::new(matrix))
    }

    /// Give an already shared design a fresh identity. An owner calls this once and hands the
    /// result to every operator it builds.
    pub(crate) fn from_arc(matrix: Arc<Array2<f64>>) -> Self {
        static NEXT_IDENTITY: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        Self {
            matrix,
            identity: NEXT_IDENTITY.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
        }
    }
}

/// Symmetric pair coefficients `c_{ab}` for `a ≤ b`. The operator adds
/// `X_a^T diag(c_{ab}) X_b` to block `block_a`'s output and the transpose
/// contribution `X_b^T diag(c_{ab}) X_a` to block `block_b` when `a != b`.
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

/// Matrix-free operator for two-block-style joint-Hessian directional
/// derivatives that decompose as `H = sum_{a,b} X_a^T diag(c_{ab}) X_b`
/// with each `X_a` an `n × p_a` design and `c_{ab}` an `n` row coefficient
/// vector. `mul_vec` applies the operator in O(n · sum_a p_a) per call,
/// reusing pre-sized scratch buffers for `u`, `r` from a small lock-pool
/// so concurrent `mul_vec` callers do not serialize on the same scratch.
///
/// `block_offsets` gives the starting column of each output block; the
/// operator dimension is the sum of all block widths. Each channel's
/// `mul_vec` contribution is added into the slice for its output block.
pub(crate) struct RowCoeffOperator {
    pub(crate) channels: Vec<RowCoeffChannel>,
    pub(crate) block_offsets: Vec<usize>,
    pub(crate) block_widths: Vec<usize>,
    pub(crate) dim: usize,
    pub(crate) pair_coeffs: Vec<RowCoeffPair>,
    pub(crate) nrows: usize,
    pub(crate) scratch_pool: std::sync::Mutex<Vec<RowCoeffScratch>>,
}

impl RowCoeffOperator {
    /// One-line constructor for the standard (channels, pair-coeffs)
    /// recipe used by every GAMLSS LS workspace: pass the block widths,
    /// the channel list as `(block_id, design)` tuples, and the pair
    /// list as `(a, b, coeff)` tuples. Pre-allocates one scratch in the
    /// pool so the first warm `mul_vec` call skips allocation.
    pub(crate) fn from_directions(
        block_widths: Vec<usize>,
        channels: Vec<(usize, SharedDesign)>,
        pairs: Vec<(usize, usize, Array1<f64>)>,
        nrows: usize,
    ) -> Self {
        let channels: Vec<RowCoeffChannel> = channels
            .into_iter()
            .map(|(block, design)| RowCoeffChannel {
                block,
                design: design.matrix,
                identity: design.identity,
            })
            .collect();
        let pair_coeffs: Vec<RowCoeffPair> = pairs
            .into_iter()
            .map(|(a, b, coeff)| RowCoeffPair { a, b, coeff })
            .collect();
        let mut block_offsets = Vec::with_capacity(block_widths.len());
        let mut acc = 0;
        for w in &block_widths {
            block_offsets.push(acc);
            acc += *w;
        }
        let n_ch = channels.len();
        let initial = RowCoeffScratch {
            u: (0..n_ch).map(|_| Array1::<f64>::zeros(nrows)).collect(),
            r: (0..n_ch).map(|_| Array1::<f64>::zeros(nrows)).collect(),
        };
        Self {
            channels,
            block_offsets,
            block_widths,
            dim: acc,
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
    /// contributes diagonal mass only when both channels write the SAME
    /// coefficient block: `Σ_i c_i · X_a[i,j]²` for `a == b`, and
    /// `2 Σ_i c_i · X_a[i,j] · X_b[i,j]` for distinct channels sharing one
    /// block. Cross-block pairs land strictly off the block diagonal.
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
            let channel_a = &self.channels[pair.a];
            let channel_b = &self.channels[pair.b];
            if channel_a.block != channel_b.block {
                continue;
            }
            let offset = self.block_offsets[channel_a.block];
            let width = self.block_widths[channel_a.block];
            let factor = if pair.a == pair.b { 1.0 } else { 2.0 };
            for j in 0..width {
                let mut acc = 0.0_f64;
                let col_a = channel_a.design.column(j);
                let col_b = channel_b.design.column(j);
                for ((&c, &xa), &xb) in pair.coeff.iter().zip(col_a.iter()).zip(col_b.iter()) {
                    acc += c * xa * xb;
                }
                diag[offset + j] += factor * acc;
            }
        }
        diag
    }

    /// `X_c F` on `rows`, for every channel `c`.
    fn projected_channels(
        &self,
        rows: std::ops::Range<usize>,
        factor: &Array2<f64>,
    ) -> Vec<Array2<f64>> {
        self.channels
            .iter()
            .map(|ch| {
                let start = self.block_offsets[ch.block];
                let columns = factor.slice(s![start..start + self.block_widths[ch.block], ..]);
                fast_ab(&ch.design.slice(s![rows.clone(), ..]), &columns)
            })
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
        self.block_widths.hash(&mut hasher);
        self.block_offsets.hash(&mut hasher);
        self.channels.len().hash(&mut hasher);
        self.pair_coeffs.len().hash(&mut hasher);
        for (idx, ch) in self.channels.iter().enumerate() {
            idx.hash(&mut hasher);
            ch.identity.hash(&mut hasher);
            ch.block.hash(&mut hasher);
            ch.design.nrows().hash(&mut hasher);
            ch.design.ncols().hash(&mut hasher);
            self.block_widths[ch.block].hash(&mut hasher);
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
            let projected = self.projected_channels(start..end, factor);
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

        // 1) u_a = X_a · v[block_a slice]. `fast_av_into` writes directly
        //    into the pre-sized scratch buffer — no per-call n-sized
        //    allocation.
        for (k, ch) in self.channels.iter().enumerate() {
            let start = self.block_offsets[ch.block];
            let width = self.block_widths[ch.block];
            assert_eq!(ch.design.ncols(), width);
            let v_slice = v.slice(s![start..start + width]);
            gam_linalg::faer_ndarray::fast_av_into(ch.design.as_ref(), &v_slice, &mut u[k]);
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

        // 3) Output[block] += X_a^T r_a per channel. Single output alloc.
        let mut out = Array1::<f64>::zeros(self.dim);
        for (k, ch) in self.channels.iter().enumerate() {
            let start = self.block_offsets[ch.block];
            let width = self.block_widths[ch.block];
            let mut block = out.slice_mut(s![start..start + width]);
            // Atv into a temporary, then accumulate; `fast_atv` allocates
            // a `width`-sized array, which is bounded and small relative
            // to the n-sized u/r buffers we already reuse.
            let contrib = fast_atv(ch.design.as_ref(), &r[k]);
            block += &contrib;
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
            let projected = self.projected_channels(rows.clone(), factor);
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
            for (ch, weighted) in self.channels.iter().zip(&weighted) {
                let start = self.block_offsets[ch.block];
                let mut block = out.slice_mut(s![start..start + self.block_widths[ch.block], ..]);
                block += &gam_linalg::faer_ndarray::fast_atb(
                    &ch.design.slice(s![rows.clone(), ..]),
                    weighted,
                );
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
            let ch_a = &self.channels[pair.a];
            let ch_b = &self.channels[pair.b];
            let oa = self.block_offsets[ch_a.block];
            let wa = self.block_widths[ch_a.block];
            let ob = self.block_offsets[ch_b.block];
            let wb = self.block_widths[ch_b.block];
            // block = X_aᵀ diag(coeff) X_b, formed by scaling each row i of X_b
            // by coeff[i] then a single AᵀB gemm.
            let coeff_col = pair.coeff.view().insert_axis(Axis(1));
            let weighted_b = &(*ch_b.design.as_ref()) * &coeff_col;
            let block = gam_linalg::faer_ndarray::fast_atb(ch_a.design.as_ref(), &weighted_b);
            let mut dst_ab = out.slice_mut(s![oa..oa + wa, ob..ob + wb]);
            dst_ab += &block;
            if pair.a != pair.b {
                // X_bᵀ diag(coeff) X_a is the transpose of the block above.
                let mut dst_ba = out.slice_mut(s![ob..ob + wb, oa..oa + wa]);
                dst_ba += &block.t();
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

/// Two-block row-coefficient operator backed by `DesignMatrix`.
///
/// This is the operator-form counterpart to `DesignTwoBlockRowCoeffOperator`'s
/// old dense-array storage: it must keep the realized block designs lazy all
/// the way through `Xv` and `X^T r`. Do not cache `Array2` snapshots here;
/// `NoDensifyOperator` regression tests rely on this type to panic if a future
/// change materializes spec-backed designs.
pub(crate) struct DesignTwoBlockRowCoeffOperator {
    pub(crate) x_a: DesignMatrix,
    pub(crate) x_b: DesignMatrix,
    pub(crate) c_aa: Arc<Array1<f64>>,
    pub(crate) c_ab: Arc<Array1<f64>>,
    pub(crate) c_bb: Arc<Array1<f64>>,
    pub(crate) dim: usize,
    pub(crate) nrows: usize,
    pub(crate) pa: usize,
}

impl gam_problem::HyperOperator for DesignTwoBlockRowCoeffOperator {
    fn dim(&self) -> usize {
        self.dim
    }

    fn mul_vec(&self, v: &Array1<f64>) -> Array1<f64> {
        assert_eq!(v.len(), self.dim);
        let v_a = v.slice(s![0..self.pa]);
        let v_b = v.slice(s![self.pa..self.dim]);
        let u_a = self.x_a.matrixvectormultiply(&v_a.to_owned());
        let u_b = self.x_b.matrixvectormultiply(&v_b.to_owned());
        assert_eq!(u_a.len(), self.nrows);
        assert_eq!(u_b.len(), self.nrows);
        let r_a = self.c_aa.as_ref() * &u_a + self.c_ab.as_ref() * &u_b;
        let r_b = self.c_ab.as_ref() * &u_a + self.c_bb.as_ref() * &u_b;
        let out_a = self.x_a.transpose_vector_multiply(&r_a);
        let out_b = self.x_b.transpose_vector_multiply(&r_b);
        let mut out = Array1::<f64>::zeros(self.dim);
        out.slice_mut(s![0..self.pa]).assign(&out_a);
        out.slice_mut(s![self.pa..self.dim]).assign(&out_b);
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
        let mut out = Array2::<f64>::zeros((self.dim, self.dim));
        self.mul_basis_columns_into(0, out.view_mut());
        out
    }

    fn trace_projected_factor(&self, factor: &Array2<f64>) -> f64 {
        // For the two-block row-coefficient operator
        //   B v = [X_a^T (c_aa·u_a + c_ab·u_b),  X_b^T (c_ab·u_a + c_bb·u_b)]
        // with u_a = X_a v_a, u_b = X_b v_b, the column-wise quadratic form is
        //   F[:,k]^T B F[:,k] = u_a^T r_a + u_b^T r_b
        //                    = Σ_i (c_aa[i] u_a[i]² + 2 c_ab[i] u_a[i] u_b[i]
        //                            + c_bb[i] u_b[i]²)
        // so the projected trace never needs the X^T r step that the default
        // mul_vec path computes, and the per-row coefficients fold the K
        // columns into a single weighted sum once U_a, U_b are formed.
        let grams = self.projected_row_gram_triples(factor);
        self.trace_from_row_gram_triples(grams.view())
    }

    fn trace_projected_factor_cached(
        &self,
        factor: &Array2<f64>,
        cache: &gam_problem::ProjectedFactorCache,
    ) -> f64 {
        // Validate the factor row count up front. Without this, a caller that
        // hands in a factor whose row count does not equal the joint p slips
        // into the per-column `mul_vec` slicing where a `assert_eq!`
        // panics with the generic `left/right` message — that loses the
        // operator identity and the (pa, pb) split which is the only useful
        // diagnostic when the trace caller's own dimension bookkeeping is
        // off. Validate at the operator boundary so the panic localises the
        // caller, and so this contract is enforced in release builds too
        // (the inner `assert_eq!` is a debug-only safety net).
        assert_eq!(
            factor.nrows(),
            self.dim,
            "two-block cached projected trace factor row mismatch: factor rows={} \
             but joint p={} (pa={}, pb={})",
            factor.nrows(),
            self.dim,
            self.pa,
            self.dim - self.pa,
        );
        let key = gam_problem::ProjectedFactorKey::from_factor_view(
            self.projected_row_gram_cache_id(),
            factor.view(),
        );
        let grams = cache.get_or_insert_with(key, || self.projected_row_gram_triples(factor));
        self.trace_from_row_gram_triples(grams.view())
    }

    fn is_implicit(&self) -> bool {
        true
    }
}

impl DesignTwoBlockRowCoeffOperator {
    pub(crate) fn projected_row_gram_cache_id(&self) -> usize {
        let mut hasher = DefaultHasher::new();
        "DesignTwoBlockRowCoeffOperator::projected_row_gram_triples".hash(&mut hasher);
        self.x_a.cache_token().hash(&mut hasher);
        self.x_b.cache_token().hash(&mut hasher);
        self.nrows.hash(&mut hasher);
        self.pa.hash(&mut hasher);
        self.dim.hash(&mut hasher);
        hasher.finish() as usize
    }

    pub(crate) fn projected_row_gram_triples(&self, factor: &Array2<f64>) -> Array2<f64> {
        assert_eq!(
            factor.nrows(),
            self.dim,
            "two-block cached projected trace factor row mismatch: factor rows={} \
             but joint p={} (pa={}, pb={})",
            factor.nrows(),
            self.dim,
            self.pa,
            self.dim - self.pa,
        );
        let rank = factor.ncols();
        let mut grams = Array2::<f64>::zeros((self.nrows, 3));
        if self.nrows == 0 || rank == 0 {
            return grams;
        }
        let rows_per_chunk = gamlss_projected_trace_chunk_rows(rank, 2, 3).min(self.nrows.max(1));
        let f_a = factor.slice(s![0..self.pa, ..]);
        let f_b = factor.slice(s![self.pa..self.dim, ..]);
        let fill_chunk = |start: usize, mut out_chunk: ndarray::ArrayViewMut2<'_, f64>| {
            let end = (start + rows_per_chunk).min(self.nrows);
            let rows = start..end;
            let x_a_chunk = self
                .x_a
                .try_row_chunk(rows.clone())
                .expect("two-block projected trace x_a row chunk materialization failed");
            let x_b_chunk = self
                .x_b
                .try_row_chunk(rows.clone())
                .expect("two-block projected trace x_b row chunk materialization failed");
            let u_a = fast_ab(&x_a_chunk, &f_a);
            let u_b = fast_ab(&x_b_chunk, &f_b);
            for local_i in 0..u_a.nrows() {
                let mut aa = 0.0;
                let mut ab = 0.0;
                let mut bb = 0.0;
                for col in 0..rank {
                    let a = u_a[[local_i, col]];
                    let b = u_b[[local_i, col]];
                    aa += a * a;
                    ab += a * b;
                    bb += b * b;
                }
                out_chunk[[local_i, 0]] = aa;
                out_chunk[[local_i, 1]] = ab;
                out_chunk[[local_i, 2]] = bb;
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

    pub(crate) fn trace_from_row_gram_triples(&self, grams: ArrayView2<'_, f64>) -> f64 {
        assert_eq!(grams.nrows(), self.nrows);
        assert_eq!(grams.ncols(), 3);
        let c_aa = self
            .c_aa
            .as_slice()
            .expect("c_aa is constructed contiguous");
        let c_ab = self
            .c_ab
            .as_slice()
            .expect("c_ab is constructed contiguous");
        let c_bb = self
            .c_bb
            .as_slice()
            .expect("c_bb is constructed contiguous");
        let mut trace = 0.0;
        for i in 0..self.nrows {
            trace +=
                c_aa[i] * grams[[i, 0]] + 2.0 * c_ab[i] * grams[[i, 1]] + c_bb[i] * grams[[i, 2]];
        }
        trace
    }
}

/// Matrix-free joint-Hessian operator for the two-block Gaussian
/// location-scale family. The dense Hessian decomposes as
///
///   H = [[X_mu^T diag(w) X_mu,    X_mu^T diag(cross) X_ls],
///        [X_ls^T diag(cross) X_mu, X_ls^T diag(scale) X_ls]],
///
/// with the OBSERVED joint coefficients `mm = w`, `cross = 2κm`,
/// `scale = κ′(a−n) + 2κ²n` (#1561 — the old block-Fisher object with
/// `cross ≡ 0`, `scale = 2κ²a` overstated σ-block information and biased
/// λ̂_σ upward on flat scale surfaces; at the null `n→a, m→0` observed
/// collapses back to Fisher). This MUST match the dense
/// `exact_newton_joint_hessian_from_designs` curvature object exactly, and
/// both read `gaussian_locscale_observed_joint_row_coeffs` as the single
/// source of truth so cross-block drift is structurally impossible.
/// The matvec applies
/// each block by a single design-matrix multiply on each side, so the cost
/// is Θ(n (p_mu + p_ls)) per `Hv` rather than Θ(n (p_mu + p_ls)²) to form
/// the dense matrix.
pub(crate) struct GaussianLocationScaleHessianWorkspace {
    pub(crate) family: GaussianLocationScaleFamily,
    pub(crate) block_states: Vec<ParameterBlockState>,
    pub(crate) xmu: Arc<Array2<f64>>,
    pub(crate) x_ls: Arc<Array2<f64>>,
    /// `xmu` and `x_ls` under the identities every directional operator of this workspace
    /// shares (#2940).
    pub(crate) xmu_design: SharedDesign,
    pub(crate) x_ls_design: SharedDesign,
    pub(crate) coeff_mm: Array1<f64>,
    pub(crate) coeff_ml: Array1<f64>,
    pub(crate) coeff_ll: Array1<f64>,
    /// Horvitz–Thompson row factor of the outer subsample, when one is
    /// applied; the β-directional derivative operators scale their row
    /// coefficients by it so they differentiate the masked value Hessian.
    pub(crate) outer_row_factor: Option<Array1<f64>>,
}

impl GaussianLocationScaleHessianWorkspace {
    pub(crate) fn new(
        family: GaussianLocationScaleFamily,
        block_states: Vec<ParameterBlockState>,
        xmu: Array2<f64>,
        x_ls: Array2<f64>,
    ) -> Result<Self, String> {
        let etamu = &block_states[GaussianLocationScaleFamily::BLOCK_MU].eta;
        let eta_ls = &block_states[GaussianLocationScaleFamily::BLOCK_LOG_SIGMA].eta;
        let rows = family.get_or_compute_row_scalars(etamu, eta_ls)?;
        // Single source of truth shared with the dense
        // `exact_newton_joint_hessian_from_designs`: observed joint Hessian
        // (mm=w, ml=2κm, ll=κ'(a−n)+2κ²n; #1561). Reading the same coefficients
        // as the dense path makes cross-block drift structurally impossible.
        let (coeff_mm, coeff_ml, coeff_ll) = gaussian_locscale_observed_joint_row_coeffs(&rows);
        let xmu = Arc::new(xmu);
        let x_ls = Arc::new(x_ls);
        Ok(Self {
            family,
            block_states,
            xmu_design: SharedDesign::from_arc(xmu.clone()),
            x_ls_design: SharedDesign::from_arc(x_ls.clone()),
            xmu,
            x_ls,
            coeff_mm,
            coeff_ml,
            coeff_ll,
            outer_row_factor: None,
        })
    }

    /// Apply a Horvitz–Thompson outer-row subsample mask to the precomputed
    /// per-row coefficient arrays in place.
    ///
    /// Each sampled row's `coeff_*[i]` is multiplied by its
    /// `WeightedOuterRow.weight` (the HT inverse-inclusion factor 1/π_i —
    /// uniform or stratified sampling both supported). All non-sampled rows
    /// are zeroed. Because every downstream assembly (`hessian_dense`,
    /// `hessian_matvec`, `hessian_diagonal`) is row-linear in these arrays
    /// via `Xᵀ diag(W) X`, the resulting joint-Hessian is an unbiased
    /// estimator of the full-data joint Hessian.
    ///
    /// The same factor is kept for the β-directional derivatives: the outer
    /// gradient differentiates this masked `log|H|`, so `D_βH[u]` and
    /// `D²_βH[u,v]` must sum over the same rows, or the gradient is not the
    /// derivative of the value it accompanies.
    pub(crate) fn apply_outer_subsample(
        &mut self,
        rows: &[crate::outer_subsample::WeightedOuterRow],
    ) {
        let factor = outer_subsample_row_factor(rows, self.coeff_mm.len());
        self.coeff_mm *= &factor;
        self.coeff_ml *= &factor;
        self.coeff_ll *= &factor;
        self.outer_row_factor = Some(factor);
    }
}

impl ExactNewtonJointHessianWorkspace for GaussianLocationScaleHessianWorkspace {
    /// `Σᵢ |Xᵢⱼ·scoreᵢ|` for the gradient `g = [Xμᵀ(−scoreμ); X_lsᵀ(−score_ls)]`
    /// ([`GaussianLocationScaleFamily::exact_newton_joint_gradient_from_designs`]).
    ///
    /// At a mode the assembled gradient is near zero while each row's term is of
    /// order `|y − μ|/σ²`, which grows without bound as σ shrinks against the
    /// response. A noise SD at 1e-4 of the spread gives terms near 1e4 in the
    /// standardized fit, so the sum rounds at about 1e-10, and a band built on the
    /// assembled gradient asked the inner solve for a residual of 1e-11 that its
    /// arithmetic cannot represent.
    fn joint_gradient_accumulation(
        &self,
    ) -> Result<Option<gam_linalg::roundoff::GradientAccumulation>, String> {
        let etamu = &self.block_states[GaussianLocationScaleFamily::BLOCK_MU].eta;
        let eta_ls = &self.block_states[GaussianLocationScaleFamily::BLOCK_LOG_SIGMA].eta;
        let rows = self.family.get_or_compute_row_scalars(etamu, eta_ls)?;
        let n = etamu.len();
        let mut mu_score = Array1::<f64>::zeros(n);
        let mut ls_score = Array1::<f64>::zeros(n);
        for i in 0..n {
            let score = rows.row(i).order2().gradient();
            mu_score[i] = score[0].abs();
            ls_score[i] = score[1].abs();
        }
        let mu_sums = self.xmu.t().mapv(f64::abs).dot(&mu_score);
        let ls_sums = self.x_ls.t().mapv(f64::abs).dot(&ls_score);
        Ok(Some(gam_linalg::roundoff::GradientAccumulation {
            accumulation_depth: n,
            absolute_sums: gaussian_pack_joint_score(&mu_sums, &ls_sums),
        }))
    }

    /// The error each row's score inherits from its predictors: `η_k = X_k β_k`
    /// is formed to within `δη_k = γ_{p_k+1}·Σ_l |X_k,il β_k,l|`, and the score
    /// `(s_μ, s_ls)` moves by the row Hessian times that, so row `i` contributes
    /// `|X_k,ij|·(|H_k,μ|·δη_μ + |H_k,ls|·δη_ls)` to coordinate `j` of block `k`.
    ///
    /// At high signal-to-noise this is the gradient's leading rounding term, not the
    /// row sum's: `s_μ = (y − μ)/σ²` resolves `μ` only to its own ulp, which at a
    /// noise SD below 1e-3 of the spread is about 1e-12 of σ, and the Newton iterate
    /// then alternates between two coefficient vectors whose computed residuals
    /// differ by that much (1.4e-7 and 8.8e-8 against a target of 1e-11). The
    /// offset's term is omitted from `δη`, so the band can only be too narrow.
    fn joint_gradient_formation_bands(&self) -> Result<Option<Array1<f64>>, String> {
        let mu_state = &self.block_states[GaussianLocationScaleFamily::BLOCK_MU];
        let ls_state = &self.block_states[GaussianLocationScaleFamily::BLOCK_LOG_SIGMA];
        let rows = self
            .family
            .get_or_compute_row_scalars(&mu_state.eta, &ls_state.eta)?;
        let n = mu_state.eta.len();
        let (hmumu, hmu_ls, h_ls_ls) = gaussian_locscale_observed_joint_row_coeffs(&rows);
        let predictor_formation = |design: &Array2<f64>, beta: &Array1<f64>, block: &str| {
            if design.ncols() != beta.len() || design.nrows() != n {
                return Err(format!(
                    "Gaussian location-scale {block} design is {}x{} for {} coefficients and {n} rows",
                    design.nrows(),
                    design.ncols(),
                    beta.len()
                ));
            }
            let growth = gam_linalg::roundoff::accumulation_growth(beta.len() + 1);
            Ok(design.mapv(f64::abs).dot(&beta.mapv(f64::abs)) * growth)
        };
        let mu_formation = predictor_formation(self.xmu.as_ref(), &mu_state.beta, "mean")?;
        let ls_formation = predictor_formation(self.x_ls.as_ref(), &ls_state.beta, "log-sigma")?;
        let mut mu_term = Array1::<f64>::zeros(n);
        let mut ls_term = Array1::<f64>::zeros(n);
        for i in 0..n {
            mu_term[i] = hmumu[i].abs() * mu_formation[i] + hmu_ls[i].abs() * ls_formation[i];
            ls_term[i] = hmu_ls[i].abs() * mu_formation[i] + h_ls_ls[i].abs() * ls_formation[i];
        }
        let mu_bands = self.xmu.t().mapv(f64::abs).dot(&mu_term);
        let ls_bands = self.x_ls.t().mapv(f64::abs).dot(&ls_term);
        Ok(Some(gaussian_pack_joint_score(&mu_bands, &ls_bands)))
    }

    fn hessian_dense(&self) -> Result<Option<Array2<f64>>, String> {
        // Same Hv structure as `hessian_matvec`, but built once via 3 GEMMs
        // (`Xᵀ diag(W) X` per block) instead of letting
        // `materialize_joint_hessian_source` reconstruct the
        // dense Hessian via `total` canonical-basis HVPs. At large scale
        // (n≈320k, p_total≈82) the canonical-basis path takes ~568s per κ-iter
        // while the dense build via fast_xt_diag_x/y is ~1s.
        let pmu = self.xmu.ncols();
        let p_ls = self.x_ls.ncols();
        let total = pmu + p_ls;
        let h_mm = xt_diag_x_dense(self.xmu.as_ref(), &self.coeff_mm)?;
        let h_ml = xt_diag_y_dense(self.xmu.as_ref(), &self.coeff_ml, self.x_ls.as_ref())?;
        let h_ll = xt_diag_x_dense(self.x_ls.as_ref(), &self.coeff_ll)?;
        let mut h = Array2::<f64>::zeros((total, total));
        h.slice_mut(s![0..pmu, 0..pmu]).assign(&h_mm);
        h.slice_mut(s![0..pmu, pmu..total]).assign(&h_ml);
        h.slice_mut(s![pmu..total, pmu..total]).assign(&h_ll);
        mirror_upper_to_lower(&mut h);
        Ok(Some(h))
    }

    fn hessian_matvec_available(&self) -> bool {
        true
    }

    fn hessian_matvec(&self, v: &Array1<f64>) -> Result<Option<Array1<f64>>, String> {
        let pmu = self.xmu.ncols();
        let p_ls = self.x_ls.ncols();
        let total = pmu + p_ls;
        if v.len() != total {
            return Err(GamlssError::DimensionMismatch {
                reason: format!(
                    "GaussianLocationScale matvec dimension mismatch: got {}, expected {}",
                    v.len(),
                    total
                ),
            }
            .into());
        }
        let u_mu = fast_av(self.xmu.as_ref(), &v.slice(s![0..pmu]));
        let u_ls = fast_av(self.x_ls.as_ref(), &v.slice(s![pmu..total]));
        let r_mu = &self.coeff_mm * &u_mu + &self.coeff_ml * &u_ls;
        let r_ls = &self.coeff_ml * &u_mu + &self.coeff_ll * &u_ls;
        let out_mu = fast_atv(self.xmu.as_ref(), &r_mu);
        let out_ls = fast_atv(self.x_ls.as_ref(), &r_ls);
        let mut out = Array1::<f64>::zeros(total);
        out.slice_mut(s![0..pmu]).assign(&out_mu);
        out.slice_mut(s![pmu..total]).assign(&out_ls);
        Ok(Some(out))
    }

    fn hessian_diagonal(&self) -> Result<Option<Array1<f64>>, String> {
        use rayon::iter::{IntoParallelIterator, ParallelIterator};
        let pmu = self.xmu.ncols();
        let p_ls = self.x_ls.ncols();
        let total = pmu + p_ls;
        // Per-column reduction is independent; parallelize across columns.
        let diag_mu: Vec<f64> = (0..pmu)
            .into_par_iter()
            .map(|j| {
                let col = self.xmu.column(j);
                col.iter()
                    .zip(self.coeff_mm.iter())
                    .map(|(&v, &c)| c * v * v)
                    .sum()
            })
            .collect();
        let diag_ls: Vec<f64> = (0..p_ls)
            .into_par_iter()
            .map(|j| {
                let col = self.x_ls.column(j);
                col.iter()
                    .zip(self.coeff_ll.iter())
                    .map(|(&v, &c)| c * v * v)
                    .sum()
            })
            .collect();
        let mut diag = Array1::<f64>::zeros(total);
        for (j, v) in diag_mu.into_iter().enumerate() {
            diag[j] = v;
        }
        for (j, v) in diag_ls.into_iter().enumerate() {
            diag[pmu + j] = v;
        }
        Ok(Some(diag))
    }

    fn directional_derivative(
        &self,
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        if self.outer_row_factor.is_some() {
            // The family's dense path sums every row; under a subsample the
            // masked operator is the derivative of the masked value Hessian.
            return Ok(self
                .directional_derivative_operator(d_beta_flat)?
                .map(|operator| operator.to_dense()));
        }
        self.family
            .exact_newton_joint_hessian_directional_derivative_from_designs(
                &self.block_states,
                &DenseOrOperator::Borrowed(self.xmu.as_ref()),
                &DenseOrOperator::Borrowed(self.x_ls.as_ref()),
                d_beta_flat,
            )
    }

    fn directional_derivative_operator(
        &self,
        d_beta_flat: &Array1<f64>,
    ) -> Result<Option<Arc<dyn gam_problem::HyperOperator>>, String> {
        let n = self.xmu.nrows();
        let pmu = self.xmu.ncols();
        let pls = self.x_ls.ncols();
        let total = pmu + pls;
        if d_beta_flat.len() != total {
            return Err(GamlssError::InvalidInput {
                reason: format!(
                    "GaussianLocationScale dH operator: d_beta length {} != {}",
                    d_beta_flat.len(),
                    total
                ),
            }
            .into());
        }
        let etamu = &self.block_states[GaussianLocationScaleFamily::BLOCK_MU].eta;
        let eta_ls = &self.block_states[GaussianLocationScaleFamily::BLOCK_LOG_SIGMA].eta;
        let rows = self.family.get_or_compute_row_scalars(etamu, eta_ls)?;
        let ximu = fast_av(self.xmu.as_ref(), &d_beta_flat.slice(s![0..pmu]));
        let xi_ls = fast_av(self.x_ls.as_ref(), &d_beta_flat.slice(s![pmu..total]));
        let directional = gaussian_joint_first_directionalweights(&rows, &ximu, &xi_ls);
        let c_mm = directional.0;
        let c_ml = directional.1;
        let c_ll = directional.2;
        // The value workspace carries the observed cross block H_{μ,ls}=2κm.
        // Its directional derivative is therefore the observed `directional.1`
        // channel too. Dropping it here made the operator-valued outer gradient
        // differentiate the old Fisher block (cross ≡ 0) while the LAML value
        // factorized the observed Hessian — an objective/gradient split (#1561).
        Ok(Some(Arc::new(
            make_two_block_row_coeff_operator(
                self.xmu_design.clone(),
                self.x_ls_design.clone(),
                c_mm,
                c_ml,
                c_ll,
                n,
            )
            .with_row_factor(self.outer_row_factor.as_ref()),
        )))
    }

    fn second_directional_derivative(
        &self,
        d_beta_u_flat: &Array1<f64>,
        d_beta_v_flat: &Array1<f64>,
    ) -> Result<Option<Array2<f64>>, String> {
        if self.outer_row_factor.is_some() {
            return Ok(self
                .second_directional_derivative_operator(d_beta_u_flat, d_beta_v_flat)?
                .map(|operator| operator.to_dense()));
        }
        self.family
            .exact_newton_joint_hessiansecond_directional_derivative_from_designs(
                &self.block_states,
                &DenseOrOperator::Borrowed(self.xmu.as_ref()),
                &DenseOrOperator::Borrowed(self.x_ls.as_ref()),
                d_beta_u_flat,
                d_beta_v_flat,
            )
    }

    fn second_directional_derivative_operator(
        &self,
        d_beta_u: &Array1<f64>,
        d_beta_v: &Array1<f64>,
    ) -> Result<Option<Arc<dyn gam_problem::HyperOperator>>, String> {
        let n = self.xmu.nrows();
        let pmu = self.xmu.ncols();
        let pls = self.x_ls.ncols();
        let total = pmu + pls;
        if d_beta_u.len() != total || d_beta_v.len() != total {
            return Err(GamlssError::InvalidInput {
                reason: format!(
                    "GaussianLocationScale d2H operator: d_beta_{{u,v}} length {}/{} != {}",
                    d_beta_u.len(),
                    d_beta_v.len(),
                    total
                ),
            }
            .into());
        }
        let etamu = &self.block_states[GaussianLocationScaleFamily::BLOCK_MU].eta;
        let eta_ls = &self.block_states[GaussianLocationScaleFamily::BLOCK_LOG_SIGMA].eta;
        let rows = self.family.get_or_compute_row_scalars(etamu, eta_ls)?;
        let ximu_u = fast_av(self.xmu.as_ref(), &d_beta_u.slice(s![0..pmu]));
        let xi_ls_u = fast_av(self.x_ls.as_ref(), &d_beta_u.slice(s![pmu..total]));
        let ximu_v = fast_av(self.xmu.as_ref(), &d_beta_v.slice(s![0..pmu]));
        let xi_ls_v = fast_av(self.x_ls.as_ref(), &d_beta_v.slice(s![pmu..total]));
        let directional =
            gaussian_jointsecond_directionalweights(&rows, &ximu_u, &xi_ls_u, &ximu_v, &xi_ls_v);
        let c_mm = directional.0;
        let c_ml = directional.1;
        let c_ll = directional.2;
        // Same observed-curvature contract at fourth order: the operator must
        // carry d²(2κm)[u,v], exactly as the dense path does. Otherwise the
        // analytic outer Hessian is not the second derivative of its value.
        Ok(Some(Arc::new(
            make_two_block_row_coeff_operator(
                self.xmu_design.clone(),
                self.x_ls_design.clone(),
                c_mm,
                c_ml,
                c_ll,
                n,
            )
            .with_row_factor(self.outer_row_factor.as_ref()),
        )))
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

/// Build a `RowCoeffOperator` for the standard two-block GAMLSS structure
/// with one design per block and three pair coefficients (a,a), (a,b), (b,b).
/// The resulting matrix mirrors the dense
/// `X_a^T diag(c_aa) X_a + X_a^T diag(c_ab) X_b + X_b^T diag(c_ab) X_a + X_b^T diag(c_bb) X_b`
/// assembly emitted by `gaussian_joint_hessian_from_designs` (Gaussian path)
/// and the `xt_diag_*` block writers (binomial path).
pub(crate) fn make_two_block_row_coeff_operator(
    x_a: SharedDesign,
    x_b: SharedDesign,
    c_aa: Array1<f64>,
    c_ab: Array1<f64>,
    c_bb: Array1<f64>,
    nrows: usize,
) -> RowCoeffOperator {
    let pa = x_a.matrix.ncols();
    let pb = x_b.matrix.ncols();
    RowCoeffOperator::from_directions(
        vec![pa, pb],
        vec![(0, x_a), (1, x_b)],
        vec![(0, 0, c_aa), (0, 1, c_ab), (1, 1, c_bb)],
        nrows,
    )
}

pub(crate) fn make_two_block_design_row_coeff_operator(
    x_a: DesignMatrix,
    x_b: DesignMatrix,
    c_aa: Arc<Array1<f64>>,
    c_ab: Arc<Array1<f64>>,
    c_bb: Arc<Array1<f64>>,
) -> Result<DesignTwoBlockRowCoeffOperator, String> {
    let nrows = x_a.nrows();
    if x_b.nrows() != nrows || c_aa.len() != nrows || c_ab.len() != nrows || c_bb.len() != nrows {
        return Err(GamlssError::DimensionMismatch { reason: format!(
            "two-block row coefficient operator dimension mismatch: rows a={}, b={}, coeffs={}/{}/{}",
            nrows,
            x_b.nrows(),
            c_aa.len(),
            c_ab.len(),
            c_bb.len()
        ) }.into());
    }
    let pa = x_a.ncols();
    let pb = x_b.ncols();
    Ok(DesignTwoBlockRowCoeffOperator {
        x_a,
        x_b,
        c_aa,
        c_ab,
        c_bb,
        dim: pa + pb,
        nrows,
        pa,
    })
}

#[cfg(test)]
mod pair_gram_identity_tests {
    use super::*;

    fn design(n: usize, p: usize, salt: usize) -> Array2<f64> {
        Array2::from_shape_fn((n, p), |(i, j)| ((i * 7 + j * 3 + salt * 5) % 11) as f64 - 5.0)
    }

    fn operator(x_a: SharedDesign, x_b: SharedDesign, n: usize, scale: f64) -> RowCoeffOperator {
        let widths = vec![x_a.matrix.ncols(), x_b.matrix.ncols()];
        RowCoeffOperator::from_directions(
            widths,
            vec![(0, x_a), (1, x_b)],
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
        let original = operator(SharedDesign::from_arc(x_a.clone()), x_b.clone(), n, 1.0);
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
        let rebuilt = operator(SharedDesign::from_arc(x_a.clone()), x_b.clone(), n, 1.0);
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
        let op = RowCoeffOperator::from_directions(
            vec![p0, p1],
            vec![(0, x_eta), (1, basis), (1, basis_d1)],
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
    /// layout `GaussianLocationScaleHessianWorkspace` builds for the outer
    /// Hessian correction.
    fn build_op(n: usize, pa: usize, pb: usize) -> RowCoeffOperator {
        let x_a = SharedDesign::new(Array2::from_shape_fn((n, pa), |(i, j)| pseudo(i, j, 1)));
        let x_b = SharedDesign::new(Array2::from_shape_fn((n, pb), |(i, j)| pseudo(i, j, 2)));
        let c_aa = Array1::from_shape_fn(n, |i| 0.5 + 0.25 * pseudo(i, 0, 3).abs());
        let c_ab = Array1::from_shape_fn(n, |i| pseudo(i, 0, 4));
        let c_bb = Array1::from_shape_fn(n, |i| 0.5 + 0.25 * pseudo(i, 0, 5).abs());
        RowCoeffOperator::from_directions(
            vec![pa, pb],
            vec![(0, x_a), (1, x_b)],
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
