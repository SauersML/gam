use super::*;

// ═══════════════════════════════════════════════════════════════════════════
//  Sparse Cholesky HessianFactorization implementation
// ═══════════════════════════════════════════════════════════════════════════

/// Sparse Cholesky Hessian operator.
///
/// Wraps an existing `SparseExactFactor` and provides logdet, trace, and solve
/// from the same Cholesky factorization.
pub struct SparseCholeskyOperator {
    /// The sparse Cholesky factorization.
    pub(crate) factor: std::sync::Arc<gam_linalg::sparse_exact::SparseExactFactor>,
    /// Takahashi selected inverse (precomputed H^{-1} entries on the filled pattern of L).
    /// When available, trace computations use direct lookups instead of column solves.
    pub(crate) takahashi: Option<std::sync::Arc<gam_linalg::sparse_exact::TakahashiInverse>>,
    /// Precomputed log-determinant from the Cholesky diagonal.
    pub(crate) cached_logdet: f64,
    /// Dimension of H.
    pub(crate) n_dim: usize,
    /// The factored `H` in upper-triangular CSC storage, when the caller has
    /// it. Its pattern lets block-root cross traces split off a block of `H`
    /// that is diagonal (see [`DiagonalBlockSchur`]).
    pub(crate) hessian: Option<std::sync::Arc<faer::sparse::SparseColMat<usize, f64>>>,
}

impl SparseCholeskyOperator {
    /// Create from an existing sparse factorization and its precomputed logdet.
    pub fn new(
        factor: std::sync::Arc<gam_linalg::sparse_exact::SparseExactFactor>,
        logdet_h: f64,
        dim: usize,
    ) -> Self {
        Self {
            factor,
            takahashi: None,
            cached_logdet: logdet_h,
            n_dim: dim,
            hessian: None,
        }
    }

    /// Attach the factored `H`, stored as its upper triangle (`row ≤ col`)
    /// like `SparsePenalizedSystem::h_sparse`.
    pub(crate) fn with_hessian(
        mut self,
        hessian: std::sync::Arc<faer::sparse::SparseColMat<usize, f64>>,
    ) -> Self {
        assert_eq!(hessian.nrows(), self.n_dim);
        assert_eq!(hessian.ncols(), self.n_dim);
        let col_ptr = hessian.symbolic().col_ptr();
        let row_idx = hessian.symbolic().row_idx();
        assert!(
            (0..self.n_dim).all(|col| row_idx[col_ptr[col]..col_ptr[col + 1]]
                .iter()
                .all(|&row| row <= col)),
            "SparseCholeskyOperator::with_hessian expects upper-triangular storage"
        );
        self.hessian = Some(hessian);
        self
    }

    pub(crate) fn with_takahashi(
        mut self,
        taka: std::sync::Arc<gam_linalg::sparse_exact::TakahashiInverse>,
    ) -> Self {
        self.takahashi = Some(taka);
        self
    }

    pub(crate) const OPERATOR_SOLVE_CHUNK: usize = 64;

    pub(crate) fn takahashi_block_trace(
        taka: &gam_linalg::sparse_exact::TakahashiInverse,
        block: &Array2<f64>,
        start: usize,
    ) -> f64 {
        assert_eq!(block.nrows(), block.ncols());
        let mut trace = 0.0;
        // An exactly zero entry contributes nothing, and skipping it spares the
        // column solve `TakahashiInverse::get` falls back to off the stored pattern.
        for i in 0..block.nrows() {
            let diag = block[[i, i]];
            if diag != 0.0 {
                trace += taka.get(start + i, start + i) * diag;
            }
            for j in (i + 1)..block.ncols() {
                let pair = block[[i, j]] + block[[j, i]];
                if pair != 0.0 {
                    trace += taka.get(start + i, start + j) * pair;
                }
            }
        }
        trace
    }

    pub(crate) fn takahashi_left_multiply_block(
        taka: &gam_linalg::sparse_exact::TakahashiInverse,
        block: &Array2<f64>,
        start: usize,
    ) -> Array2<f64> {
        let dim = block.nrows();
        let mut out = Array2::<f64>::zeros((dim, dim));
        for i in 0..dim {
            let z_diag = taka.get(start + i, start + i);
            if z_diag != 0.0 {
                for k in 0..dim {
                    out[[i, k]] += z_diag * block[[i, k]];
                }
            }
            for j in (i + 1)..dim {
                let z = taka.get(start + i, start + j);
                if z == 0.0 {
                    continue;
                }
                for k in 0..dim {
                    out[[i, k]] += z * block[[j, k]];
                    out[[j, k]] += z * block[[i, k]];
                }
            }
        }
        out
    }

    /// The coefficient range `op` acts on.
    fn operator_range(&self, op: &dyn HyperOperator) -> std::ops::Range<usize> {
        op.block_local_data()
            .map_or(0..self.n_dim, |(_, start, end)| start..end)
    }

    /// `op`'s columns over `range`, in chunks of [`Self::OPERATOR_SOLVE_CHUNK`].
    fn for_each_operator_chunk(
        &self,
        op: &dyn HyperOperator,
        range: std::ops::Range<usize>,
        mut visit: impl FnMut(usize, ArrayView2<'_, f64>),
    ) {
        let chunk = Self::OPERATOR_SOLVE_CHUNK.min(self.n_dim.max(1));
        let mut columns = Array2::<f64>::zeros((self.n_dim, chunk));
        let mut start = range.start;
        while start < range.end {
            let width = chunk.min(range.end - start);
            op.mul_basis_columns_into(start, columns.slice_mut(ndarray::s![.., ..width]));
            visit(start, columns.slice(ndarray::s![.., ..width]));
            start += width;
        }
    }

    /// `H⁻¹·rhs`.
    fn solve_columns(&self, rhs: ArrayView2<'_, f64>) -> Array2<f64> {
        Self::solved(gam_linalg::sparse_exact::solve_sparse_spdmulti(
            &self.factor,
            &rhs,
        ))
    }

    /// Unwrap a solve against the factor. The factor exists only after a
    /// successful SPD factorization and every right-hand side is built `n_dim`
    /// rows tall, so a failure means a corrupted factor.
    fn solved<T>(result: Result<T, impl std::fmt::Display>) -> T {
        result.unwrap_or_else(|error| {
            // SAFETY: self.factor is validated SPD; a sparse solve only fails on factor corruption.
            reml_contract_panic(format!("SparseCholeskyOperator solve failed: {error}"))
        })
    }

    pub(crate) fn trace_hinv_operator_exact(&self, op: &dyn HyperOperator) -> f64 {
        let mut trace = 0.0_f64;
        self.for_each_operator_chunk(op, self.operator_range(op), |start, columns| {
            trace += Self::solved(
                gam_linalg::sparse_exact::solve_sparse_spdmulti_diagonal_sum(
                    &self.factor,
                    &columns,
                    start,
                ),
            );
        });
        trace
    }

    /// `(H⁻¹·op)` on `rows × cols`.
    fn solve_operator_block(
        &self,
        op: &dyn HyperOperator,
        cols: std::ops::Range<usize>,
        rows: std::ops::Range<usize>,
    ) -> Array2<f64> {
        let mut solved = Array2::<f64>::zeros((rows.len(), cols.len()));
        let first = cols.start;
        self.for_each_operator_chunk(op, cols, |start, columns| {
            let offset = start - first;
            solved
                .slice_mut(ndarray::s![.., offset..offset + columns.ncols()])
                .assign(&Self::solved(
                    gam_linalg::sparse_exact::solve_sparse_spdmulti_rows(
                        &self.factor,
                        &columns,
                        rows.start,
                        rows.end,
                    ),
                ));
        });
        solved
    }

    /// `tr(H⁻¹·matrix·H⁻¹·op)`: over the operator's columns `j`, the product of
    /// row `j` of `H⁻¹·matrix` with column `j` of `H⁻¹·op`. An operator on part
    /// of the coefficients needs only those rows, which come from unit solves.
    pub(crate) fn trace_hinv_matrix_operator_cross_exact(
        &self,
        matrix: &Array2<f64>,
        op: &dyn HyperOperator,
    ) -> f64 {
        let range = self.operator_range(op);
        let solved_matrix = (range.len() == self.n_dim).then(|| self.solve_multi(matrix));
        let mut trace = 0.0_f64;
        self.for_each_operator_chunk(op, range, |start, columns| {
            let end = start + columns.ncols();
            let solved_op = self.solve_columns(columns);
            let rows_t = match solved_matrix.as_ref() {
                Some(solved) => solved.slice(ndarray::s![start..end, ..]).t().to_owned(),
                None => {
                    let mut unit = Array2::<f64>::zeros((self.n_dim, end - start));
                    for (local, index) in (start..end).enumerate() {
                        unit[[index, local]] = 1.0;
                    }
                    matrix.t().dot(&self.solve_columns(unit.view()))
                }
            };
            trace += (&rows_t * &solved_op).sum();
        });
        trace
    }

    pub(crate) fn trace_hinv_operator_cross_exact(
        &self,
        left: &dyn HyperOperator,
        right: &dyn HyperOperator,
    ) -> f64 {
        let (left_range, right_range) = (self.operator_range(left), self.operator_range(right));
        let solved_left =
            self.solve_operator_block(left, left_range.clone(), right_range.clone());
        if std::ptr::addr_eq(left, right) {
            return dense::trace_product(&solved_left, &solved_left);
        }
        let solved_right = self.solve_operator_block(right, right_range, left_range);
        (&solved_left * &solved_right.t()).sum()
    }
}

/// Nonzeros of a penalty root, row by row: `(local column, value)` pairs in
/// CSR layout, so a contraction against the root touches only its support.
struct RootRows {
    ptr: Vec<usize>,
    entries: Vec<(usize, f64)>,
}

impl RootRows {
    fn new(root: ArrayView2<'_, f64>) -> Self {
        let mut ptr = Vec::with_capacity(root.nrows() + 1);
        let mut entries = Vec::new();
        ptr.push(0);
        for row in root.outer_iter() {
            entries.extend(
                row.iter()
                    .enumerate()
                    .filter(|&(_, &value)| value != 0.0)
                    .map(|(col, &value)| (col, value)),
            );
            ptr.push(entries.len());
        }
        Self { ptr, entries }
    }

    fn rows(&self) -> usize {
        self.ptr.len() - 1
    }

    fn row(&self, row: usize) -> &[(usize, f64)] {
        &self.entries[self.ptr[row]..self.ptr[row + 1]]
    }
}

/// The block of `H` on the support `G` of two diagonal penalty Grams, when
/// that block is itself diagonal: `H_GG = D`.
///
/// This is the random-effect shape. A factor's level indicators never share a
/// row of `X`, and its ridge penalty is diagonal, so `H` is diagonal on the
/// levels and couples them only to the few other coefficients `N` that share
/// rows with them. With `U = D⁻¹ H_GN` and `W = (H⁻¹)_NN`, the block inverse
/// gives exactly
///
/// ```text
/// (H⁻¹)_GG = D⁻¹ + U W Uᵀ,
/// ```
///
/// and for diagonal `A = diag(a)`, `B = diag(b)` supported on `G`
///
/// ```text
/// tr(H⁻¹ A H⁻¹ B) = Σ_g a_g b_g / d_g² + 2 Σ_g a_g b_g (u_gᵀ W u_g) / d_g
///                   + tr(W Uᵀ A U W Uᵀ B).
/// ```
///
/// Every term is a sum of nonnegative products, so nothing cancels. The cost
/// is `|N|` solves for `W` plus `O(Σ_g |u_g|² + |N|³)`, independent of the
/// number of levels beyond the scan, where the generic route needs one solve
/// per root row: one per level.
pub(crate) struct DiagonalBlockSchur {
    /// `(d_g, a_g, b_g)` for each index of `G`.
    nodes: Vec<(f64, f64, f64)>,
    /// `N`, the indices outside `G` that `H` couples to it.
    coupled: Vec<usize>,
    /// Row `g` of `U`, CSR over `nodes`: `(position in coupled, H_gn / d_g)`.
    u_ptr: Vec<usize>,
    u_entries: Vec<(usize, f64)>,
}

impl DiagonalBlockSchur {
    /// `None` when either Gram is not diagonal by structure or `H_GG` is not
    /// diagonal.
    pub(crate) fn plan(
        hessian: &faer::sparse::SparseColMat<usize, f64>,
        a: &BlockRootDrift<'_>,
        b: &BlockRootDrift<'_>,
    ) -> Option<Self> {
        let p = hessian.nrows();
        let gram_a = gam_problem::penalty_coordinate::penalty_root_gram_diagonal(a.root)?;
        let gram_b = gam_problem::penalty_coordinate::penalty_root_gram_diagonal(b.root)?;
        let mut weight_a = vec![0.0; p];
        let mut weight_b = vec![0.0; p];
        for (offset, &value) in gram_a.iter().enumerate() {
            weight_a[a.start + offset] = value;
        }
        for (offset, &value) in gram_b.iter().enumerate() {
            weight_b[b.start + offset] = value;
        }
        let in_g = |index: usize| weight_a[index] != 0.0 || weight_b[index] != 0.0;

        // One pass over the stored upper triangle reads `D`, rejects any
        // `G–G` coupling, and collects every `G–N` coupling.
        let col_ptr = hessian.symbolic().col_ptr();
        let row_idx = hessian.symbolic().row_idx();
        let values = hessian.val();
        let mut diagonal = vec![0.0; p];
        let mut couplings: Vec<(usize, usize, f64)> = Vec::new();
        for col in 0..p {
            let col_in_g = in_g(col);
            for idx in col_ptr[col]..col_ptr[col + 1] {
                let (row, value) = (row_idx[idx], values[idx]);
                if value == 0.0 {
                    continue;
                }
                if row == col {
                    diagonal[col] = value;
                    continue;
                }
                match (in_g(row), col_in_g) {
                    (true, true) => return None,
                    (true, false) => couplings.push((row, col, value)),
                    (false, true) => couplings.push((col, row, value)),
                    (false, false) => {}
                }
            }
        }

        let mut coupled: Vec<usize> = couplings.iter().map(|&(_, n, _)| n).collect();
        coupled.sort_unstable();
        coupled.dedup();
        let mut coupled_position = vec![usize::MAX; p];
        for (position, &index) in coupled.iter().enumerate() {
            coupled_position[index] = position;
        }
        couplings.sort_unstable_by_key(|&(g, n, _)| (g, n));

        let mut nodes = Vec::new();
        let mut u_ptr = vec![0];
        let mut u_entries = Vec::with_capacity(couplings.len());
        let mut cursor = 0;
        for g in (0..p).filter(|&index| in_g(index)) {
            let d = diagonal[g];
            nodes.push((d, weight_a[g], weight_b[g]));
            while cursor < couplings.len() && couplings[cursor].0 == g {
                let (_, n, value) = couplings[cursor];
                u_entries.push((coupled_position[n], value / d));
                cursor += 1;
            }
            u_ptr.push(u_entries.len());
        }
        Some(Self {
            nodes,
            coupled,
            u_ptr,
            u_entries,
        })
    }

    fn u_row(&self, node: usize) -> &[(usize, f64)] {
        &self.u_entries[self.u_ptr[node]..self.u_ptr[node + 1]]
    }

    /// Flops after the plan: `|N|` solves, the `U`-weighted Grams, and the
    /// `|N|³` products.
    fn flops(&self, solve_flops: usize) -> usize {
        let m = self.coupled.len();
        let gram_flops: usize = (0..self.nodes.len())
            .map(|node| {
                let c = self.u_ptr[node + 1] - self.u_ptr[node];
                3 * c * c
            })
            .sum();
        m * solve_flops + gram_flops + 4 * m * m * m
    }

    pub(crate) fn trace(&self, op: &SparseCholeskyOperator) -> f64 {
        let m = self.coupled.len();
        let w = op.inverse_principal_block(&self.coupled);
        let mut gram_a = Array2::<f64>::zeros((m, m));
        let mut gram_b = Array2::<f64>::zeros((m, m));
        let mut direct = 0.0;
        let mut mixed = 0.0;
        for (node, &(d, a, b)) in self.nodes.iter().enumerate() {
            let u = self.u_row(node);
            let mut quadratic = 0.0;
            for &(j, u_j) in u {
                for &(k, u_k) in u {
                    quadratic += u_j * w[[j, k]] * u_k;
                    gram_a[[j, k]] += a * u_j * u_k;
                    gram_b[[j, k]] += b * u_j * u_k;
                }
            }
            direct += a * b / (d * d);
            mixed += a * b * quadratic / d;
        }
        let w_a = w.dot(&gram_a);
        let w_b = w.dot(&gram_b);
        direct + 2.0 * mixed + (&w_a * &w_b.t()).sum()
    }
}

impl SparseCholeskyOperator {
    /// Flops of one solve pair against the factor.
    fn solve_flops(&self) -> usize {
        4 * self.factor.factor_nnz() + self.n_dim
    }

    /// `(H⁻¹)_NN` for the listed indices, by one solve per index.
    fn inverse_principal_block(&self, indices: &[usize]) -> Array2<f64> {
        let m = indices.len();
        let chunk = Self::OPERATOR_SOLVE_CHUNK;
        let columns: Vec<Array2<f64>> = (0..m.div_ceil(chunk))
            .into_par_iter()
            .map(|block| {
                let cols = &indices[block * chunk..((block + 1) * chunk).min(m)];
                let mut rhs = Array2::<f64>::zeros((self.n_dim, cols.len()));
                for (c, &index) in cols.iter().enumerate() {
                    rhs[[index, c]] = 1.0;
                }
                let solved = self.solve_columns(rhs.view());
                let mut out = Array2::<f64>::zeros((m, cols.len()));
                for (r, &index) in indices.iter().enumerate() {
                    out.row_mut(r).assign(&solved.row(index));
                }
                out
            })
            .collect();
        let mut w = Array2::<f64>::zeros((m, m));
        for (block, solved) in columns.iter().enumerate() {
            let start = block * chunk;
            w.slice_mut(ndarray::s![.., start..start + solved.ncols()])
                .assign(solved);
        }
        w
    }

    /// `tr(H⁻¹ RaᵀRa H⁻¹ RbᵀRb) = ‖Ra (H⁻¹)_{Ia,Ib} Rbᵀ‖_F²`: one solve per row
    /// of the root with fewer rows, each contracted against the other root on
    /// its support.
    pub(crate) fn trace_hinv_block_root_cross_by_rows(
        &self,
        a: &BlockRootDrift<'_>,
        b: &BlockRootDrift<'_>,
    ) -> f64 {
        if a.root.nrows() <= b.root.nrows() {
            self.trace_hinv_block_root_cross_solving(a, b)
        } else {
            self.trace_hinv_block_root_cross_solving(b, a)
        }
    }

    /// [`Self::trace_hinv_block_root_cross_by_rows`] solving on `solved`'s rows.
    fn trace_hinv_block_root_cross_solving(
        &self,
        solved: &BlockRootDrift<'_>,
        other: &BlockRootDrift<'_>,
    ) -> f64 {
        let solved_rows = RootRows::new(solved.root);
        let other_rows = RootRows::new(other.root);
        let chunk = Self::OPERATOR_SOLVE_CHUNK;
        let rows = solved_rows.rows();
        let chunk_sums: Vec<f64> = (0..rows.div_ceil(chunk))
            .into_par_iter()
            .map(|block| {
                let first = block * chunk;
                let last = (first + chunk).min(rows);
                let mut rhs = Array2::<f64>::zeros((self.n_dim, last - first));
                for (c, row) in (first..last).enumerate() {
                    for &(col, value) in solved_rows.row(row) {
                        rhs[[solved.start + col, c]] = value;
                    }
                }
                // (H⁻¹)_{Ib,Ia} Raᵀ for this chunk of Ra's rows.
                let z = Self::solved(gam_linalg::sparse_exact::solve_sparse_spdmulti_rows(
                    &self.factor,
                    &rhs,
                    other.start,
                    other.end,
                ));
                let mut sum = 0.0;
                for other_row in 0..other_rows.rows() {
                    let support = other_rows.row(other_row);
                    for c in 0..z.ncols() {
                        let entry: f64 = support
                            .iter()
                            .map(|&(col, value)| value * z[[col, c]])
                            .sum();
                        sum += entry * entry;
                    }
                }
                sum
            })
            .collect();
        chunk_sums.iter().sum()
    }

    /// `tr(H⁻¹ RaᵀRa H⁻¹ RbᵀRb)`, by whichever exact route costs fewer flops.
    pub(crate) fn trace_hinv_block_root_cross(
        &self,
        a: &BlockRootDrift<'_>,
        b: &BlockRootDrift<'_>,
    ) -> f64 {
        assert_eq!(a.root.ncols(), a.end - a.start);
        assert_eq!(b.root.ncols(), b.end - b.start);
        let solve_flops = self.solve_flops();
        let nnz = |root: ArrayView2<'_, f64>| root.iter().filter(|&&value| value != 0.0).count();
        let (solved_rows, other_nnz) = if a.root.nrows() <= b.root.nrows() {
            (a.root.nrows(), nnz(b.root))
        } else {
            (b.root.nrows(), nnz(a.root))
        };
        let by_rows_flops = solved_rows * (solve_flops + 2 * other_nnz);
        if let Some(hessian) = self.hessian.as_deref() {
            // The plan's own scan reads all of `H`; skip it when the row route
            // is already cheaper than that scan.
            let scan_flops = hessian.compute_nnz() + a.root.len() + b.root.len();
            if scan_flops < by_rows_flops
                && let Some(schur) = DiagonalBlockSchur::plan(hessian, a, b)
                && scan_flops + schur.flops(solve_flops) < by_rows_flops
            {
                return schur.trace(self);
            }
        }
        self.trace_hinv_block_root_cross_by_rows(a, b)
    }
}

impl HessianFactorization for SparseCholeskyOperator {
    fn logdet(&self) -> f64 {
        self.cached_logdet
    }

    fn assemble_h_dense_for_tangent_projection(&self) -> Result<Array2<f64>, String> {
        let h = gam_linalg::sparse_exact::assemble_sparse_factor_h_dense(&self.factor)
            .map_err(|e| e.to_string())?;
        if h.nrows() != self.n_dim || h.ncols() != self.n_dim {
            return Err(format!(
                "sparse Cholesky tangent projection dense H has shape {}x{}, expected {}x{}",
                h.nrows(),
                h.ncols(),
                self.n_dim,
                self.n_dim
            ));
        }
        Ok(h)
    }

    fn trace_hinv_product(&self, a: &Array2<f64>) -> f64 {
        // When Takahashi is available, use direct entry lookup for tr(H^{-1} A).
        // This is O(p^2) via dense A iteration but avoids p column solves.
        if let Some(ref taka) = self.takahashi {
            let mut trace = 0.0;
            for i in 0..a.nrows() {
                let a_ii = a[[i, i]];
                if a_ii != 0.0 {
                    trace += taka.get(i, i) * a_ii;
                }
                for j in (i + 1)..a.ncols() {
                    let pair = a[[i, j]] + a[[j, i]];
                    if pair != 0.0 {
                        trace += taka.get(i, j) * pair;
                    }
                }
            }
            return trace;
        }
        self.solve_columns(a.view()).diag().sum()
    }

    fn trace_hinv_operator(&self, op: &dyn HyperOperator) -> f64 {
        if let Some(ref taka) = self.takahashi {
            if let Some((local, start, end)) = op.block_local_data() {
                assert_eq!(local.nrows(), end - start);
                return Self::takahashi_block_trace(taka, local, start);
            }
            // For other non-implicit operators: materialize and use Takahashi lookups
            if !op.is_implicit() {
                let dense = op.to_dense();
                return self.trace_hinv_product(&dense);
            }
        }
        self.trace_hinv_operator_exact(op)
    }

    fn trace_logdet_operator(&self, op: &dyn HyperOperator) -> f64 {
        self.trace_hinv_operator(op)
    }

    fn trace_logdet_block_local(
        &self,
        block: &Array2<f64>,
        scale: f64,
        start: usize,
        end: usize,
    ) -> f64 {
        assert_eq!(block.nrows(), end - start);
        match self.takahashi {
            // `A_block` shares `H`'s pattern on its block, so every entry of
            // `H⁻¹` it meets is a selected-inverse lookup.
            Some(ref taka) => scale * Self::takahashi_block_trace(taka, block, start),
            None => {
                let mut full = Array2::<f64>::zeros((self.n_dim, self.n_dim));
                full.slice_mut(ndarray::s![start..end, start..end])
                    .scaled_add(scale, block);
                self.trace_hinv_product(&full)
            }
        }
    }

    fn trace_logdet_block_root(
        &self,
        root: ndarray::ArrayView2<'_, f64>,
        start: usize,
        end: usize,
    ) -> f64 {
        assert_eq!(root.ncols(), end - start);
        let Some(ref taka) = self.takahashi else {
            let block = root.t().dot(&root);
            return self.trace_logdet_block_local(&block, 1.0, start, end);
        };
        taka.trace_root_gram(root, start)
    }

    fn solve(&self, rhs: &Array1<f64>) -> Array1<f64> {
        Self::solved(gam_linalg::sparse_exact::solve_sparse_spd(&self.factor, rhs))
    }

    fn solve_multi(&self, rhs: &Array2<f64>) -> Array2<f64> {
        self.solve_columns(rhs.view())
    }

    fn trace_hinv_product_cross(&self, a: &Array2<f64>, b: &Array2<f64>) -> f64 {
        // For general dense matrices, column solves are better than materializing
        // full Z from Takahashi (O(p * nnz) vs O(p³)). Takahashi cross-traces
        // are only used for block-local operators via trace_hinv_operator_cross.
        let solved_a = self.solve_multi(a);
        if std::ptr::eq(a, b) {
            return dense::trace_product(&solved_a, &solved_a);
        }
        let solved_b = self.solve_multi(b);
        dense::trace_product(&solved_a, &solved_b)
    }

    fn trace_hinv_matrix_operator_cross(
        &self,
        matrix: &Array2<f64>,
        op: &dyn HyperOperator,
    ) -> f64 {
        // For mixed dense-matrix × block-local-operator, column solves are
        // still better than materializing full Z. Only use Takahashi when both
        // sides are block-local (handled in trace_hinv_operator_cross).
        self.trace_hinv_matrix_operator_cross_exact(matrix, op)
    }

    fn trace_hinv_operator_cross(
        &self,
        left: &dyn HyperOperator,
        right: &dyn HyperOperator,
    ) -> f64 {
        // Takahashi fast path: when both operators are block-local to the same
        // block, compute tr(Z A Z B) using only the block of Z = H⁻¹.
        if let Some(ref taka) = self.takahashi
            && let (Some((a_local, a_start, a_end)), Some((b_local, b_start, b_end))) =
                (left.block_local_data(), right.block_local_data())
            && a_start == b_start
            && a_end == b_end
        {
            // Same block: tr(Z_block * A_local * Z_block * B_local)
            let za = Self::takahashi_left_multiply_block(taka, a_local, a_start);
            if std::ptr::addr_eq(left, right) {
                return dense::trace_product(&za, &za);
            }
            let zb = Self::takahashi_left_multiply_block(taka, b_local, b_start);
            // tr(ZA * ZB) = sum_ij (ZA)_ij * (ZB^T)_ij
            return (&za * &zb.t()).sum();
        }
        // Different blocks: column solves are better than materializing
        // full p×p Z. Fall through to exact path.
        self.trace_hinv_operator_cross_exact(left, right)
    }

    fn contracts_block_root_drifts(&self) -> bool {
        true
    }

    fn trace_logdet_hessian_cross_block_roots(
        &self,
        a: BlockRootDrift<'_>,
        b: BlockRootDrift<'_>,
    ) -> f64 {
        -(a.scale * b.scale) * self.trace_hinv_block_root_cross(&a, &b)
    }

    fn active_rank(&self) -> usize {
        self.n_dim
    }

    fn dim(&self) -> usize {
        self.n_dim
    }

    /// Componentwise (#2954), the sparse form of `DenseCholeskyOperator`'s
    /// bound. The computed factor is exact for `H + δH` with
    /// `|δH| ≤ γ_(r+1)·|L||Lᵀ|` (Higham, *Accuracy and Stability of Numerical
    /// Algorithms*, Thm 10.3, whose `n`-term inner products are here at most
    /// `r`-term, `r` the most entries in a row of `L`:
    /// [`gam_linalg::sparse_exact::SparseExactFactor::factor_max_row_nnz`]).
    /// With `D = diag(H)^(1/2)` and `H̃ = D⁻¹HD⁻¹` the dense argument carries
    /// over unchanged: `δ log|H| = tr(H⁻¹δH) ≤ p·γ_(r+1)·‖H̃⁻¹‖_F` and
    /// `‖H̃⁻¹‖_F ≤ tr H̃⁻¹ = Σ_i H_ii·(H⁻¹)_ii`, whose diagonal the selected
    /// inverse holds exactly.
    ///
    /// Without it the sparse exact path published no log-determinant error,
    /// so the Newton-decrement verdict was never taken there and the same REML
    /// fit stopped by a different rung on the sparse and the dense design
    /// (#3294).
    fn logdet_forward_error(&self) -> Option<f64> {
        let hessian = self.hessian.as_deref()?;
        let computed;
        let inverse = match self.takahashi.as_deref() {
            Some(inverse) => inverse,
            None => {
                computed = self.factor.selected_inverse().ok()?;
                &computed
            }
        };
        let col_ptr = hessian.symbolic().col_ptr();
        let row_idx = hessian.symbolic().row_idx();
        let values = hessian.val();
        let mut scaled_inverse_trace = 0.0_f64;
        for i in 0..self.n_dim {
            let diagonal = (col_ptr[i]..col_ptr[i + 1])
                .find(|&entry| row_idx[entry] == i)
                .map(|entry| values[entry])?;
            scaled_inverse_trace += diagonal.abs() * inverse.get(i, i);
        }
        let bound = self.n_dim as f64
            * gam_linalg::roundoff::accumulation_growth(self.factor.factor_max_row_nnz() + 1)
            * scaled_inverse_trace;
        (bound.is_finite() && bound > 0.0).then_some(bound)
    }
}

// ═══════════════════════════════════════════════════════════════════════════
//  Cholesky-backed exact positive-definite HessianFactorization
// ═══════════════════════════════════════════════════════════════════════════

/// Dense Cholesky-backed [`HessianFactorization`] for positive-definite Hessians.
///
/// A single LLT factor supplies the exact positive-definite log-determinant,
/// solves, first-order traces, and second-order cross traces. Consequently every
/// derivative lane prices the same scalar `log|H|`; no eigenspace threshold or
/// pseudo-spectral floor is involved.
///
/// LLT costs `O(p³/3)` flops versus
/// the `O(9·p³)` full eigendecomposition of [`DenseSpectralOperator`], giving
/// a multi-× speedup at the small and medium dense dimensions where exact outer
/// derivatives are required.
pub(crate) struct DenseCholeskyOperator {
    /// LLT Cholesky factor.
    pub(crate) chol: gam_linalg::faer_ndarray::FaerCholeskyFactor,
    /// `2 · Σ ln(diag L)` — cached at construction time.
    pub(crate) cached_logdet: f64,
    /// Full parameter dimension.
    pub(crate) n_dim: usize,
    /// Exact symmetric matrix represented by `chol`, retained for the uncommon
    /// active-constraint tangent-projection surface.
    pub(crate) matrix: Array2<f64>,
    /// Upper-triangular `F = L⁻ᵀ`, where `H = L Lᵀ`, so
    /// `H⁻¹ = F Fᵀ`. Operator traces use exact projected contractions through
    /// this factor instead of materializing each Hessian drift.
    pub(crate) inverse_root: Array2<f64>,
}

impl DenseCholeskyOperator {
    /// Construct `L⁻ᵀ` by stable triangular substitution without forming
    /// `H⁻¹`. This is the exact projection factor needed by
    /// `tr(H⁻¹A) = tr(FᵀAF)` and
    /// `tr(H⁻¹AH⁻¹B) = tr((FᵀAF)(FᵀBF))`.
    fn inverse_transpose_root(lower: &Array2<f64>) -> Array2<f64> {
        // Solve `L·R = I` for the lower-triangular `R` a row at a time, each a
        // combination of finished rows.
        let n = lower.nrows();
        let mut lower_inverse = Array2::<f64>::eye(n);
        for row in 0..n {
            let (done, mut rest) = lower_inverse.view_mut().split_at(ndarray::Axis(0), row);
            let mut target = rest.row_mut(0);
            for inner in 0..row {
                target
                    .slice_mut(ndarray::s![..=inner])
                    .scaled_add(-lower[[row, inner]], &done.slice(ndarray::s![inner, ..=inner]));
            }
            target /= lower[[row, row]];
        }
        lower_inverse.t().as_standard_layout().into_owned()
    }

    /// `Fᵀ A F = L⁻¹ A L⁻ᵀ`.
    #[inline]
    pub(crate) fn projected_dense(&self, matrix: &Array2<f64>) -> Array2<f64> {
        let matrix_factor = gam_linalg::faer_ndarray::fast_ab(matrix, &self.inverse_root);
        gam_linalg::faer_ndarray::fast_atb(&self.inverse_root, &matrix_factor)
    }

    #[inline]
    fn projected_cross(left: &Array2<f64>, right: &Array2<f64>) -> f64 {
        dense::trace_product(left, right)
    }

    /// Factorize `h` via LLT and cache the exact log-determinant, for
    /// [`PseudoLogdetMode::PositiveDefinite`].
    ///
    /// Failure is the requested definiteness certificate: callers must refuse
    /// the candidate rather than floor a saddle or singular mode.
    pub(crate) fn from_positive_definite(h: &Array2<f64>) -> Result<Self, String> {
        use faer::Side;
        use gam_linalg::faer_ndarray::FaerCholesky;

        let n = h.nrows();
        if n != h.ncols() {
            return Err(format!(
                "DenseCholeskyOperator: expected square matrix, got {}×{}",
                n,
                h.ncols()
            ));
        }
        if h.iter().any(|entry| !entry.is_finite()) {
            return Err("DenseCholeskyOperator: Hessian contains a non-finite entry".to_string());
        }

        // A Hessian represents a symmetric bilinear form. LLT libraries consume
        // one triangle, so accepting an asymmetric matrix would silently make
        // the represented operator depend on storage convention. Admit only
        // roundoff-scale skew, then factor and retain the same averaged matrix.
        let scale = h
            .iter()
            .fold(0.0_f64, |maximum, entry| maximum.max(entry.abs()))
            .max(1.0);
        let symmetry_tolerance = 64.0 * f64::EPSILON * n.max(1) as f64 * scale;
        let mut matrix = h.clone();
        for row in 0..n {
            for col in (row + 1)..n {
                let upper = h[[row, col]];
                let lower = h[[col, row]];
                let skew = (upper - lower).abs();
                if skew > symmetry_tolerance {
                    return Err(format!(
                        "DenseCholeskyOperator: Hessian is not symmetric at ({row}, {col}); \
                         |H_ij-H_ji|={skew:.3e} exceeds the roundoff envelope \
                         {symmetry_tolerance:.3e}"
                    ));
                }
                let symmetric = 0.5 * (upper + lower);
                matrix[[row, col]] = symmetric;
                matrix[[col, row]] = symmetric;
            }
        }

        let chol = matrix
            .cholesky(Side::Lower)
            .map_err(|e| format!("DenseCholeskyOperator LLT failed: {e}"))?;
        let diag = chol.diag();
        let cached_logdet = 2.0 * diag.iter().map(|&d| d.ln()).sum::<f64>();
        let inverse_root = Self::inverse_transpose_root(&chol.lower_triangular());
        Ok(Self {
            chol,
            cached_logdet,
            n_dim: n,
            matrix,
            inverse_root,
        })
    }
}

impl HessianFactorization for DenseCholeskyOperator {
    fn logdet(&self) -> f64 {
        self.cached_logdet
    }

    /// `H⁻¹ = F·Fᵀ` for the inverse root `F`, so `F`'s singular values are `1/√σ_i` and its largest
    /// is `H`'s softest mode (gam#2765). The factor is exact for `H + δH` with
    /// `‖H^(-1/2) δH H^(-1/2)‖₂` at most the bound `δ` of [`Self::logdet_forward_error`], so the
    /// softest `σ` is off by at most `δ·σ` (Ostrowski) and is resolved from zero when `δ < 1`. An
    /// eigensolver's band `p·ε·‖H‖₂` is not this factor's error: it moves with the units of a
    /// coefficient and with the largest smoothing strength, and the solves do not.
    ///
    /// Read only the softest pair: the SVD resolves a stiffer `σ_i` only to a relative
    /// `p·ε·√(σ_i/σ_min)`. `δ` bounds the factorization of `H`, not the forming of `H`: roundoff a
    /// penalty carries in a row that should be zero is part of the matrix that was factored.
    fn inverted_span(&self) -> Option<InvertedSpan> {
        use gam_linalg::faer_ndarray::FaerSvd;
        let (basis, singular, _) = self.inverse_root.svd(true, false).ok()?;
        let eigenvalues: Vec<f64> = singular.iter().map(|s| (s * s).recip()).collect();
        let softest = eigenvalues.iter().copied().fold(f64::INFINITY, f64::min);
        Some(InvertedSpan {
            basis: basis?,
            eigenvalues,
            rounding_band: softest * self.logdet_forward_error().unwrap_or(f64::INFINITY),
        })
    }

    fn assemble_h_dense_for_tangent_projection(&self) -> Result<Array2<f64>, String> {
        Ok(self.matrix.clone())
    }

    fn trace_hinv_product(&self, a: &Array2<f64>) -> f64 {
        let a_factor = gam_linalg::faer_ndarray::fast_ab(a, &self.inverse_root);
        self.inverse_root
            .iter()
            .zip(a_factor.iter())
            .map(|(&factor, &a_factor)| factor * a_factor)
            .sum()
    }

    fn trace_hinv_operator(&self, op: &dyn HyperOperator) -> f64 {
        op.trace_projected_factor(&self.inverse_root)
    }

    fn trace_logdet_operator(&self, op: &dyn HyperOperator) -> f64 {
        self.trace_hinv_operator(op)
    }

    fn solve(&self, rhs: &Array1<f64>) -> Array1<f64> {
        self.chol.solvevec(rhs)
    }

    fn solve_multi(&self, rhs: &Array2<f64>) -> Array2<f64> {
        self.chol.solve_mat(rhs)
    }

    fn trace_hinv_product_cross(&self, a: &Array2<f64>, b: &Array2<f64>) -> f64 {
        let projected_a = self.projected_dense(a);
        if std::ptr::eq(a, b) {
            return Self::projected_cross(&projected_a, &projected_a);
        }
        let projected_b = self.projected_dense(b);
        Self::projected_cross(&projected_a, &projected_b)
    }

    fn trace_hinv_matrix_operator_cross(
        &self,
        matrix: &Array2<f64>,
        op: &dyn HyperOperator,
    ) -> f64 {
        let projected_matrix = self.projected_dense(matrix);
        let projected_operator = op.projected_matrix(&self.inverse_root);
        Self::projected_cross(&projected_matrix, &projected_operator)
    }

    fn trace_hinv_operator_cross(
        &self,
        left: &dyn HyperOperator,
        right: &dyn HyperOperator,
    ) -> f64 {
        let projected_left = left.projected_matrix(&self.inverse_root);
        if std::ptr::addr_eq(left, right) {
            return Self::projected_cross(&projected_left, &projected_left);
        }
        let projected_right = right.projected_matrix(&self.inverse_root);
        Self::projected_cross(&projected_left, &projected_right)
    }

    /// `tr(H⁻¹RᵀR) = ‖R·F_block‖_F²`, without squaring `R` (#2644).
    fn trace_logdet_block_root(
        &self,
        root: ArrayView2<'_, f64>,
        start: usize,
        end: usize,
    ) -> f64 {
        let factor_block = self.inverse_root.slice(ndarray::s![start..end, ..]);
        root.dot(&factor_block).iter().map(|&v| v * v).sum()
    }

    fn trace_logdet_block_local(
        &self,
        block: &Array2<f64>,
        scale: f64,
        start: usize,
        end: usize,
    ) -> f64 {
        assert_eq!(block.dim(), (end - start, end - start));
        let factor_block = self.inverse_root.slice(ndarray::s![start..end, ..]);
        let block_factor = gam_linalg::faer_ndarray::fast_ab(block, &factor_block);
        scale
            * factor_block
                .iter()
                .zip(block_factor.iter())
                .map(|(&factor, &block_factor)| factor * block_factor)
                .sum::<f64>()
    }

    fn active_rank(&self) -> usize {
        // LLT succeeded ⟹ all pivots are positive ⟹ full rank.
        self.n_dim
    }

    fn dim(&self) -> usize {
        self.n_dim
    }

    /// Componentwise (#2954): the computed factor is exact for `H + δH` with
    /// `|δH| ≤ γ_(p+1)·|L||Lᵀ|` (Higham, *Accuracy and Stability of Numerical
    /// Algorithms*, Thm 10.3), and `δ log|H| = tr(H⁻¹δH)` to first order. With
    /// `D = diag(H)^(1/2)` and `H̃ = D⁻¹HD⁻¹`, whose factor `L̃ = D⁻¹L` has
    /// `‖L̃‖_F² = tr H̃ = p`, the trace is at most
    /// `γ_(p+1)·‖H̃⁻¹‖_F·‖|L̃||L̃ᵀ|‖_F ≤ p·γ_(p+1)·‖H̃⁻¹‖_F`, the equilibrated
    /// condition van der Sluis makes the right one for Cholesky, and
    /// `‖H̃⁻¹‖_F = ‖(D·L⁻ᵀ)(D·L⁻ᵀ)ᵀ‖_F ≤ ‖D·L⁻ᵀ‖_F²` from the inverse root in hand.
    fn logdet_forward_error(&self) -> Option<f64> {
        let p = self.n_dim;
        if self.matrix.nrows() != p || self.inverse_root.nrows() != p {
            return None;
        }
        let mut scaled_inverse_root = 0.0_f64;
        for i in 0..p {
            let scale = self.matrix[[i, i]].abs();
            for j in 0..self.inverse_root.ncols() {
                let entry = self.inverse_root[[i, j]];
                scaled_inverse_root += scale * entry * entry;
            }
        }
        let bound =
            p as f64 * gam_linalg::roundoff::accumulation_growth(p + 1) * scaled_inverse_root;
        (bound.is_finite() && bound > 0.0).then_some(bound)
    }
}

/// Factor an assembled joint Hessian the way `mode` asks: one exact LLT for
/// [`PseudoLogdetMode::PositiveDefinite`], one eigendecomposition for the
/// pseudo-logdet modes. Either reads the lower triangle, so the caller
/// symmetrizes first.
pub fn factor_joint_hessian(
    joint_hessian: &Array2<f64>,
    mode: PseudoLogdetMode,
) -> Result<Arc<dyn HessianFactorization>, String> {
    let factorization: Arc<dyn HessianFactorization> = match mode {
        PseudoLogdetMode::PositiveDefinite => Arc::new(
            DenseCholeskyOperator::from_positive_definite(joint_hessian)
                .map_err(|e| format!("joint Hessian positive-definite factor: {e}"))?,
        ),
        // On a positive-definite, fully active spectrum the log-determinant's
        // forward error is the LLT's componentwise one, which a diagonal
        // rescaling of the coefficients does not move; the eigensolver's
        // normwise Weyl bound `p·ε·‖H‖₂·Σ1/σᵢ` does (gam#3879, see
        // `DenseSpectralOperator::with_cholesky_logdet`). Any other spectrum
        // is left exactly as it was.
        PseudoLogdetMode::Smooth | PseudoLogdetMode::HardPseudo => Arc::new(
            DenseSpectralOperator::from_symmetric_with_mode(joint_hessian, mode)
                .map_err(|e| format!("joint Hessian eigendecomposition: {e}"))?
                .with_cholesky_logdet(joint_hessian),
        ),
    };
    Ok(factorization)
}

// ═══════════════════════════════════════════════════════════════════════════
//  Helpers for custom family → InnerSolution conversion
// ═══════════════════════════════════════════════════════════════════════════

/// Compute the square root of a symmetric positive semidefinite penalty matrix.
///
/// Returns R such that S = RᵀR, with R having `rank(S)` rows.
/// Uses eigendecomposition: S = U Λ U^T → R = Λ_+^{1/2} U_+^T.
pub fn penalty_matrix_root(s: &Array2<f64>) -> Result<Array2<f64>, String> {
    use faer::Side;
    let n = s.nrows();
    if n != s.ncols() {
        return Err(RemlError::DimensionMismatch {
            reason: format!(
                "penalty_matrix_root: expected square matrix, got {}×{}",
                n,
                s.ncols()
            ),
        }
        .into());
    }
    if n == 0 {
        return Ok(Array2::zeros((0, 0)));
    }

    let (eigenvalues, eigenvectors) = s
        .eigh(Side::Lower)
        .map_err(|e| format!("penalty_matrix_root eigendecomposition failed: {e}"))?;

    // The eigensolve's own rounding band `n·ε·λmax`, with no absolute floor:
    // `cS` has the rank of `S` for every `c > 0`, and a penalty whose largest
    // eigenvalue sits below a fixed floor keeps its range instead of losing
    // every row (#2469). `n ≥ 1` here because `n == 0` returned above.
    let max_ev = eigenvalues.iter().copied().fold(0.0_f64, f64::max);
    let tol = (n as f64) * f64::EPSILON * max_ev;

    let active: Vec<usize> = eigenvalues
        .iter()
        .enumerate()
        .filter(|(_, v)| **v > tol)
        .map(|(i, _)| i)
        .collect();
    let rank = active.len();

    let mut r = Array2::zeros((rank, n));
    for (out_row, &idx) in active.iter().enumerate() {
        let scale = eigenvalues[idx].sqrt();
        for col in 0..n {
            r[[out_row, col]] = scale * eigenvectors[[col, idx]];
        }
    }
    Ok(r)
}

/// Compute the exact pseudo-logdet log|S|₊ and its ρ-derivatives for a
/// blockwise penalty structure.
///
/// For each block, eigendecomposes S_b = Σ λ_k S_k, identifies the positive
/// eigenspace (structural nullspace detected from the eigenspectrum), and
/// computes exact derivatives on that subspace:
///
/// - L(S) = Σ_{σ_i > ε} log σ_i
/// - ∂/∂ρₖ L = tr(S⁺ Aₖ)
/// - ∂²/(∂ρₖ∂ρₗ) L = δ_{kl} ∂_k L − tr(S⁺ Aₗ S⁺ Aₖ)
///
/// For S(ρ) = Σ exp(ρ_k) S_k with S_k ⪰ 0, the nullspace N(S) = ∩_k N(S_k)
/// is structurally fixed (independent of ρ), so L is C∞ in ρ and these are
/// its exact derivatives.
///
/// `per_block_rho[b]` contains the log-lambdas for block b.
/// `per_block_penalties[b]` contains the penalty matrices for block b.
/// `ridge` is an additional ridge for logdet stability (0 if not applicable).
pub fn compute_block_penalty_logdet_derivs(
    per_block_rho: &[Array1<f64>],
    per_block_penalties: &[&[Array2<f64>]],
    ridge: f64,
) -> Result<PenaltyLogdetDerivs, String> {
    if per_block_rho.len() != per_block_penalties.len() {
        return Err(format!(
            "penalty-logdet received {} rho blocks and {} penalty blocks",
            per_block_rho.len(),
            per_block_penalties.len()
        ));
    }
    let key = BlockPenaltyGeometryKey::new(per_block_penalties);
    let geometry = BLOCK_PENALTY_LOGDET_GEOMETRY.with(|slot| {
        slot.borrow()
            .as_ref()
            .filter(|(cached_key, _)| cached_key == &key)
            .map(|(_, geometry)| std::sync::Arc::clone(geometry))
    });
    let geometry = match geometry {
        Some(geometry) => geometry,
        None => {
            let geometry = std::sync::Arc::new(BlockPenaltyLogdetGeometry::new(per_block_penalties)?);
            BLOCK_PENALTY_LOGDET_GEOMETRY.with(|slot| {
                *slot.borrow_mut() = Some((key, std::sync::Arc::clone(&geometry)));
            });
            geometry
        }
    };
    geometry.evaluate(per_block_rho, ridge)
}

/// Immutable, λ-independent geometry of one fixed collection of PSD penalty
/// components.
///
/// The structural range is built once from the sum of the component range
/// projectors, so it is invariant to each component's arbitrary physical
/// scale.  Every outer evaluation then factorizes the stacked, λ-scaled roots
/// in that fixed range with QR.  This retains the root-scale conditioning of
/// [`PenaltyPseudologdet`](super::super::penalty_logdet::PenaltyPseudologdet)'s
/// SVD construction without repeating component eigendecompositions or a
/// substantially more expensive SVD at every trial ρ.
#[derive(Debug)]
struct FixedPenaltyLogdetGeometry {
    /// Unit component roots expressed in the fixed structural range.
    reduced_roots: Vec<Array2<f64>>,
    /// Largest unit eigenvalue of each component. Used only to choose a common
    /// numerical scale before QR; it does not alter the represented penalty.
    component_scales: Vec<f64>,
    rank: usize,
    /// The unit pseudo-logdet and its rounding error when this geometry contains one component.
    singleton_unit_logdet: Option<(f64, f64)>,
}

impl FixedPenaltyLogdetGeometry {
    fn new(components: &[Array2<f64>]) -> Result<Self, String> {
        use gam_linalg::faer_ndarray::{FaerEigh, fast_ab};

        if components.is_empty() {
            return Ok(Self {
                reduced_roots: Vec::new(),
                component_scales: Vec::new(),
                rank: 0,
                singleton_unit_logdet: None,
            });
        }

        let p = components[0].nrows();
        if components
            .iter()
            .any(|component| component.nrows() != p || component.ncols() != p)
        {
            return Err(
                "penalty-logdet geometry requires equally-sized square component matrices"
                    .to_string(),
            );
        }

        let mut ambient_roots = Vec::with_capacity(components.len());
        let mut component_scales = Vec::with_capacity(components.len());
        let mut component_unit_logdets = Vec::with_capacity(components.len());
        let mut structural_projector = Array2::<f64>::zeros((p, p));

        for (component_index, component) in components.iter().enumerate() {
            if !component.iter().all(|value| value.is_finite()) {
                return Err(format!(
                    "penalty-logdet component {component_index} contains a non-finite entry"
                ));
            }
            let (eigenvalues, eigenvectors) = component.eigh(faer::Side::Lower).map_err(|error| {
                format!(
                    "penalty-logdet component {component_index} eigendecomposition failed: {error}"
                )
            })?;
            let eigenvalue_slice = eigenvalues
                .as_slice()
                .expect("eigh returns contiguous eigenvalues");
            let threshold = positive_eigenvalue_threshold(eigenvalue_slice);
            if let Some(negative) = eigenvalues
                .iter()
                .copied()
                .find(|value| *value < -threshold)
            {
                return Err(format!(
                    "penalty-logdet component {component_index} is indefinite: eigenvalue {negative} is below the PSD noise band {}",
                    -threshold
                ));
            }

            let active: Vec<usize> = eigenvalues
                .iter()
                .enumerate()
                .filter_map(|(index, &value)| (value > threshold).then_some(index))
                .collect();
            let mut root = Array2::<f64>::zeros((active.len(), p));
            let mut unit_logdet = 0.0;
            for (root_row, &eigen_index) in active.iter().enumerate() {
                let eigenvalue = eigenvalues[eigen_index];
                unit_logdet += eigenvalue.ln();
                let root_scale = eigenvalue.sqrt();
                for row in 0..p {
                    let basis_value = eigenvectors[[row, eigen_index]];
                    root[[root_row, row]] = root_scale * basis_value;
                    for col in 0..p {
                        structural_projector[[row, col]] +=
                            basis_value * eigenvectors[[col, eigen_index]];
                    }
                }
            }
            // Every eigenvalue moves by at most `p·ε·σ_max`.
            let largest = active.iter().map(|&index| eigenvalues[index]).fold(0.0_f64, f64::max);
            component_scales.push(largest);
            let unit_error = p as f64
                * f64::EPSILON
                * active.iter().map(|&index| largest / eigenvalues[index]).sum::<f64>();
            component_unit_logdets.push((unit_logdet, unit_error));
            ambient_roots.push(root);
        }

        if p == 0 {
            return Ok(Self {
                reduced_roots: ambient_roots,
                component_scales,
                rank: 0,
                singleton_unit_logdet: (components.len() == 1).then(|| component_unit_logdets[0]),
            });
        }

        let (range_eigenvalues, range_eigenvectors) = structural_projector
            .eigh(faer::Side::Lower)
            .map_err(|error| {
                format!("penalty-logdet structural-range eigendecomposition failed: {error}")
            })?;
        let range_threshold = positive_eigenvalue_threshold(
            range_eigenvalues
                .as_slice()
                .expect("eigh returns contiguous eigenvalues"),
        );
        let range_indices: Vec<usize> = range_eigenvalues
            .iter()
            .enumerate()
            .filter_map(|(index, &value)| (value > range_threshold).then_some(index))
            .collect();
        let rank = range_indices.len();
        let mut range_basis = Array2::<f64>::zeros((p, rank));
        for (range_col, &eigen_index) in range_indices.iter().enumerate() {
            range_basis
                .column_mut(range_col)
                .assign(&range_eigenvectors.column(eigen_index));
        }

        let reduced_roots = ambient_roots
            .iter()
            .map(|root| {
                if root.nrows() == 0 || rank == 0 {
                    Array2::<f64>::zeros((root.nrows(), rank))
                } else {
                    fast_ab(root, &range_basis)
                }
            })
            .collect();

        Ok(Self {
            reduced_roots,
            component_scales,
            rank,
            singleton_unit_logdet: (components.len() == 1).then(|| component_unit_logdets[0]),
        })
    }

    fn evaluate(
        &self,
        lambdas: &[f64],
        ridge: f64,
    ) -> Result<(f64, f64, Array1<f64>, Array2<f64>), String> {
        use gam_linalg::faer_ndarray::{FaerQr, fast_ab, fast_atb};

        if lambdas.len() != self.reduced_roots.len() {
            return Err(format!(
                "penalty-logdet geometry has {} components but received {} lambdas",
                self.reduced_roots.len(),
                lambdas.len()
            ));
        }
        if !(ridge.is_finite() && ridge >= 0.0) {
            return Err(format!(
                "penalty-logdet ridge must be finite and nonnegative, got {ridge}"
            ));
        }
        for (index, &lambda) in lambdas.iter().enumerate() {
            if !(lambda.is_finite() && lambda > 0.0) {
                return Err(format!(
                    "penalty-logdet lambda {index} must be finite and positive, got {lambda}"
                ));
            }
        }

        let component_count = lambdas.len();
        if self.rank == 0 {
            return Ok((
                0.0,
                0.0,
                Array1::zeros(component_count),
                Array2::zeros((component_count, component_count)),
            ));
        }

        // A singleton un-ridged factor is exactly affine in log λ. Besides
        // avoiding any factorization, this returns the algebraic zero Hessian
        // rather than a roundoff-sized approximation to zero.
        if component_count == 1
            && ridge == 0.0
            && let Some((unit_logdet, unit_error)) = self.singleton_unit_logdet
        {
            return Ok((
                unit_logdet + (self.rank as f64) * lambdas[0].ln(),
                unit_error + gam_linalg::roundoff::accumulation_growth(self.rank) * unit_logdet.abs(),
                Array1::from_elem(1, self.rank as f64),
                Array2::zeros((1, 1)),
            ));
        }

        // Scale the entire stacked root by one common physical precision.
        // The represented matrix is unchanged after adding rank·log(scale) to
        // the QR logdet, while every root entry stays near unit magnitude.
        let common_scale = lambdas
            .iter()
            .zip(&self.component_scales)
            .map(|(&lambda, &unit_scale)| lambda * unit_scale)
            .chain(std::iter::once(ridge))
            .fold(0.0_f64, f64::max);
        if !(common_scale.is_finite() && common_scale > 0.0) {
            return Err(format!(
                "penalty-logdet fixed structural range has nonpositive numerical scale {common_scale}"
            ));
        }

        let root_rows: usize = self.reduced_roots.iter().map(Array2::nrows).sum();
        let ridge_rows = usize::from(ridge > 0.0) * self.rank;
        let mut stacked = Array2::<f64>::zeros((root_rows + ridge_rows, self.rank));
        let mut row_offset = 0;
        for (&lambda, root) in lambdas.iter().zip(&self.reduced_roots) {
            let scale = (lambda / common_scale).sqrt();
            let end = row_offset + root.nrows();
            stacked
                .slice_mut(ndarray::s![row_offset..end, ..])
                .assign(&root.mapv(|value| scale * value));
            row_offset = end;
        }
        if ridge > 0.0 {
            let scale = (ridge / common_scale).sqrt();
            for index in 0..self.rank {
                stacked[[row_offset + index, index]] = scale;
            }
        }

        let (_, upper) = stacked
            .qr()
            .map_err(|error| format!("penalty-logdet root-scale QR failed: {error}"))?;
        if upper.dim() != (self.rank, self.rank) {
            return Err(format!(
                "penalty-logdet root-scale QR returned {}x{} R for structural rank {}",
                upper.nrows(),
                upper.ncols(),
                self.rank
            ));
        }

        let mut logdet = (self.rank as f64) * common_scale.ln();
        for index in 0..self.rank {
            let diagonal = upper[[index, index]].abs();
            if !(diagonal.is_finite() && diagonal > 0.0) {
                return Err(format!(
                    "penalty-logdet root-scale QR produced invalid diagonal {diagonal} at {index}"
                ));
            }
            logdet += 2.0 * diagonal.ln();
        }

        // RᵀR is the common-scale-normalized precision. R⁻¹R⁻ᵀ is therefore
        // its inverse, and all ρ derivatives can be evaluated with the
        // dimensionless weights λ/common_scale without ever squaring the
        // condition number in an assembled matrix.
        let mut inverse_upper = Array2::<f64>::zeros((self.rank, self.rank));
        for rhs_col in 0..self.rank {
            for reverse_row in 0..self.rank {
                let row = self.rank - 1 - reverse_row;
                let mut residual = f64::from(row == rhs_col);
                for col in (row + 1)..self.rank {
                    residual -= upper[[row, col]] * inverse_upper[[col, rhs_col]];
                }
                inverse_upper[[row, rhs_col]] = residual / upper[[row, row]];
            }
        }

        // The QR moves column `j` by at most `γ·‖a_j‖`, and `log|S|` by `2·tr(A⁺ΔA)`. Row `j` of
        // `A⁺ = R⁻¹Qᵀ` is as long as that row of `R⁻¹`. Each root carries its own eigensystem's
        // error too.
        let w_factor = &inverse_upper / common_scale.sqrt();
        let from_roots: f64 = lambdas
            .iter()
            .zip(&self.reduced_roots)
            .filter(|(_, root)| root.nrows() > 0)
            .map(|(&lambda, root)| {
                super::super::penalty_logdet::own_root_error(root.view(), lambda, &w_factor, 0..self.rank)
            })
            .sum();
        let logdet_error = from_roots + 2.0
            * gam_linalg::roundoff::accumulation_growth(stacked.len())
            * stacked
                .columns()
                .into_iter()
                .zip(inverse_upper.rows())
                .map(|(column, row)| (column.dot(&column) * row.dot(&row)).sqrt())
                .sum::<f64>();

        let projected_components: Vec<Array2<f64>> = self
            .reduced_roots
            .iter()
            .map(|root| {
                let transformed = fast_ab(root, &inverse_upper);
                fast_atb(&transformed, &transformed)
            })
            .collect();
        let scaled_lambdas: Vec<f64> = lambdas.iter().map(|lambda| lambda / common_scale).collect();
        let mut first = Array1::<f64>::zeros(component_count);
        for k in 0..component_count {
            first[k] = scaled_lambdas[k]
                * (0..self.rank)
                    .map(|index| projected_components[k][[index, index]])
                    .sum::<f64>();
        }
        let mut second = Array2::<f64>::zeros((component_count, component_count));
        for k in 0..component_count {
            for l in 0..component_count {
                let cross = super::super::penalty_logdet::PenaltyPseudologdet::trace_dense_product(
                    &projected_components[k],
                    &projected_components[l],
                );
                second[[k, l]] = if k == l { first[k] } else { 0.0 }
                    - scaled_lambdas[k] * scaled_lambdas[l] * cross;
            }
        }
        Ok((logdet, logdet_error, first, second))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct DensePenaltyGeometryKey {
    rows: usize,
    cols: usize,
    values: Vec<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct BlockPenaltyGeometryKey {
    blocks: Vec<Vec<DensePenaltyGeometryKey>>,
}

impl BlockPenaltyGeometryKey {
    fn new(per_block_penalties: &[&[Array2<f64>]]) -> Self {
        Self {
            blocks: per_block_penalties
                .iter()
                .map(|block| {
                    block
                        .iter()
                        .map(|matrix| DensePenaltyGeometryKey {
                            rows: matrix.nrows(),
                            cols: matrix.ncols(),
                            values: matrix.iter().map(|value| value.to_bits()).collect(),
                        })
                        .collect()
                })
                .collect(),
        }
    }
}

#[derive(Debug)]
struct PenaltyLogdetBlockGeometry {
    coordinate_count: usize,
    geometry: Option<FixedPenaltyLogdetGeometry>,
}

#[derive(Debug)]
struct BlockPenaltyLogdetGeometry {
    blocks: Vec<PenaltyLogdetBlockGeometry>,
}

impl BlockPenaltyLogdetGeometry {
    fn new(per_block_penalties: &[&[Array2<f64>]]) -> Result<Self, String> {
        let mut blocks = Vec::with_capacity(per_block_penalties.len());
        for (block_index, penalties) in per_block_penalties.iter().enumerate() {
            let geometry = if penalties.is_empty() {
                None
            } else {
                Some(
                    FixedPenaltyLogdetGeometry::new(penalties)
                        .map_err(|error| format!("penalty-logdet block {block_index}: {error}"))?,
                )
            };
            blocks.push(PenaltyLogdetBlockGeometry {
                coordinate_count: penalties.len(),
                geometry,
            });
        }
        Ok(Self { blocks })
    }

    fn evaluate(
        &self,
        per_block_rho: &[Array1<f64>],
        ridge: f64,
    ) -> Result<PenaltyLogdetDerivs, String> {
        if per_block_rho.len() != self.blocks.len() {
            return Err(format!(
                "penalty-logdet geometry has {} blocks but received {} rho blocks",
                self.blocks.len(),
                per_block_rho.len()
            ));
        }

        struct BlockResult {
            offset: usize,
            value: f64,
            value_error: f64,
            first: Array1<f64>,
            second: Array2<f64>,
        }

        let offsets: Vec<usize> = self
            .blocks
            .iter()
            .scan(0usize, |offset, block| {
                let current = *offset;
                *offset += block.coordinate_count;
                Some(current)
            })
            .collect();
        let evaluate_block = |(block_index, block): (usize, &PenaltyLogdetBlockGeometry)| {
            let rho = &per_block_rho[block_index];
            if rho.len() != block.coordinate_count {
                return Err(format!(
                    "penalty-logdet block {block_index} has {} components but received {} rho coordinates",
                    block.coordinate_count,
                    rho.len()
                ));
            }
            let lambdas = gam_problem::checked_exp_log_strengths(rho.iter().copied())
                .map_err(|error| format!("penalty-logdet block {block_index}: {error}"))?;
            let (value, value_error, first, second) = match &block.geometry {
                Some(geometry) => geometry
                    .evaluate(&lambdas, ridge)
                    .map_err(|error| format!("penalty-logdet block {block_index}: {error}"))?,
                None => (
                    0.0,
                    0.0,
                    Array1::<f64>::zeros(block.coordinate_count),
                    Array2::<f64>::zeros((block.coordinate_count, block.coordinate_count)),
                ),
            };
            Ok(BlockResult {
                offset: offsets[block_index],
                value,
                value_error,
                first,
                second,
            })
        };

        let block_results: Vec<BlockResult> = if !gam_runtime::parallel::at_top_level() {
            self.blocks
                .iter()
                .enumerate()
                .map(evaluate_block)
                .collect::<Result<Vec<_>, String>>()?
        } else {
            gam_runtime::parallel::fan_out(|| {
                self.blocks
                    .par_iter()
                    .enumerate()
                    .map(evaluate_block)
                    .collect::<Result<Vec<_>, String>>()
            })?
        };

        let total_coordinates: usize = self.blocks.iter().map(|block| block.coordinate_count).sum();
        let mut value = 0.0;
        let mut value_error = 0.0;
        let mut first = Array1::<f64>::zeros(total_coordinates);
        let mut second = Array2::<f64>::zeros((total_coordinates, total_coordinates));
        for block in block_results {
            value += block.value;
            value_error += block.value_error;
            for k in 0..block.first.len() {
                first[block.offset + k] = block.first[k];
                for l in 0..block.first.len() {
                    second[[block.offset + k, block.offset + l]] = block.second[[k, l]];
                }
            }
        }
        Ok(PenaltyLogdetDerivs {
            value,
            value_error,
            first,
            second: Some(second),
        })
    }
}

std::thread_local! {
    /// One exact penalty-layout geometry per calling thread. Outer iterations
    /// execute serially on one driver thread, so this retains the current fit's
    /// immutable geometry without a process-global, ever-growing model cache.
    static BLOCK_PENALTY_LOGDET_GEOMETRY:
        std::cell::RefCell<Option<(BlockPenaltyGeometryKey, std::sync::Arc<BlockPenaltyLogdetGeometry>)>>
        = const { std::cell::RefCell::new(None) };
}

// ═══════════════════════════════════════════════════════════════════════════
//  Stochastic trace estimation via Rademacher probes
// ═══════════════════════════════════════════════════════════════════════════
//
// For large-scale models, computing tr(H⁻¹ A_k) exactly via the full p×p
// eigendecomposition or column-by-column sparse solves costs O(p²) per
// coordinate k.  Stochastic trace estimation gives an unbiased estimate
// using only matrix–vector products (solves), at cost O(M·p) where M is the
// number of random probe vectors (typically 10–200).
//
// The Girard–Hutchinson estimator:
//
//   tr(H⁻¹ A_k) ≈ (1/M) Σ_m  z_mᵀ H⁻¹ A_k z_m
//
// where z_m are i.i.d. random vectors with E[zzᵀ] = I.
//
// Rademacher probes (entries ±1 with equal probability) have strictly
// lower variance than Gaussian probes:
//   Var_Rad = 2(‖S‖²_F − Σ_i S²_{ii})
//   Var_Gau = 2‖S‖²_F
// where S = sym(H⁻¹ A_k).  The diagonal variance term is always removed.
//
// Key efficiency: ONE H⁻¹ solve per probe, shared across ALL k
// coordinates.  For each probe z we compute w = H⁻¹z once, then for each k
// we get q_k = zᵀ(A_k w) with a cheap matrix–vector multiply.
