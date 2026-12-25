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
            let solved = self.solve_columns(columns);
            trace += (0..solved.ncols()).map(|col| solved[[start + col, col]]).sum::<f64>();
        });
        trace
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

    /// `tr(H⁻¹ RaᵀRa H⁻¹ RbᵀRb) = ‖Ra (H⁻¹)_{Ia,Ib} Rbᵀ‖_F²` of `solved` with each of `others`: one
    /// solve per row of `solved`'s root for all of them, contracted against each other root on its
    /// support.
    pub(crate) fn trace_hinv_block_root_crosses_solving(
        &self,
        solved: &BlockRootDrift<'_>,
        others: &[BlockRootDrift<'_>],
    ) -> Vec<f64> {
        if others.is_empty() {
            return Vec::new();
        }
        let solved_rows = RootRows::new(solved.root);
        let other_rows: Vec<RootRows> =
            others.iter().map(|other| RootRows::new(other.root)).collect();
        let chunk = Self::OPERATOR_SOLVE_CHUNK;
        let rows = solved_rows.rows();
        let chunk_sums: Vec<Vec<f64>> = (0..rows.div_ceil(chunk))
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
                // (H⁻¹)_{·,Ia} Raᵀ for this chunk of Ra's rows.
                let solved_columns = self.solve_columns(rhs.view());
                others
                    .iter()
                    .zip(&other_rows)
                    .map(|(other, other_rows)| {
                        let z = solved_columns.slice(ndarray::s![other.start..other.end, ..]);
                        let mut sum = 0.0;
                        for other_row in 0..other_rows.rows() {
                            let support = other_rows.row(other_row);
                            for c in 0..z.ncols() {
                                let entry: f64 =
                                    support.iter().map(|&(col, value)| value * z[[col, c]]).sum();
                                sum += entry * entry;
                            }
                        }
                        sum
                    })
                    .collect()
            })
            .collect();
        (0..others.len()).map(|other| chunk_sums.iter().map(|sums| sums[other]).sum()).collect()
    }

    /// `tr(H⁻¹ RaᵀRa H⁻¹ RbᵀRb)` for the `pairs` of `roots`, by the exact routes that cost the
    /// fewest flops. The pairs that solve on the rows of the same root share the solves.
    pub(crate) fn trace_hinv_block_root_crosses(
        &self,
        roots: &[BlockRootDrift<'_>],
        pairs: &[(usize, usize)],
    ) -> Vec<f64> {
        for root in roots {
            assert_eq!(root.root.ncols(), root.end - root.start);
        }
        let nonzeros: Vec<usize> = roots
            .iter()
            .map(|root| root.root.iter().filter(|&&value| value != 0.0).count())
            .collect();
        let mut partners = vec![Vec::new(); roots.len()];
        for (slot, &(a, b)) in pairs.iter().enumerate() {
            let (solved, other) =
                if roots[a].root.nrows() <= roots[b].root.nrows() { (a, b) } else { (b, a) };
            partners[solved].push((slot, other));
        }
        let mut traces = vec![0.0; pairs.len()];
        for (solved, partners) in partners.iter_mut().enumerate() {
            let others: Vec<usize> = partners.iter().map(|&(_, other)| other).collect();
            let mut plans = self.schur_plans(roots, &nonzeros, solved, &others).into_iter();
            partners.retain(|&(slot, _)| match plans.next().flatten() {
                Some(schur) => {
                    traces[slot] = schur.trace(self);
                    false
                }
                None => true,
            });
        }
        let shared: Vec<Vec<f64>> = partners
            .par_iter()
            .zip(roots)
            .map(|(partners, solved)| {
                let others: Vec<_> = partners.iter().map(|&(_, other)| roots[other]).collect();
                self.trace_hinv_block_root_crosses_solving(solved, &others)
            })
            .collect();
        for (partners, values) in partners.iter().zip(shared) {
            for (&(slot, _), value) in partners.iter().zip(values) {
                traces[slot] = value;
            }
        }
        traces
    }

    /// The Schur route of root `solved` with each of `others`, or `None` where the rows of `solved`
    /// are solved for. One such row route pays for the solves of all, so either every pair takes
    /// the Schur route, or those for which it costs less than their own contraction.
    pub(crate) fn schur_plans(
        &self,
        roots: &[BlockRootDrift<'_>],
        nonzeros: &[usize],
        solved: usize,
        others: &[usize],
    ) -> Vec<Option<DiagonalBlockSchur>> {
        let Some(hessian) = self.hessian.as_deref() else {
            return others.iter().map(|_| None).collect();
        };
        let solve_flops = self.solve_flops();
        let rows = roots[solved].root.nrows();
        let contraction = |other: usize| 2 * rows * nonzeros[other];
        // A plan reads all of `H`.
        let scan = |other: usize| {
            hessian.compute_nnz() + roots[solved].root.len() + roots[other].root.len()
        };
        let by_rows =
            rows * solve_flops + others.iter().map(|&other| contraction(other)).sum::<usize>();
        let all_may_pay = others.iter().map(|&other| scan(other)).sum::<usize>() < by_rows;
        let plans: Vec<Option<(DiagonalBlockSchur, usize)>> = others
            .iter()
            .map(|&other| {
                if !all_may_pay && scan(other) >= contraction(other) {
                    return None;
                }
                let schur = DiagonalBlockSchur::plan(hessian, &roots[solved], &roots[other])?;
                let flops = scan(other) + schur.flops(solve_flops);
                Some((schur, flops))
            })
            .collect();
        let by_schur: Option<usize> =
            plans.iter().map(|plan| plan.as_ref().map(|&(_, flops)| flops)).sum();
        let all = by_schur.is_some_and(|flops| flops < by_rows);
        plans
            .into_iter()
            .zip(others)
            .map(|(plan, &other)| {
                plan.filter(|&(_, flops)| all || flops < contraction(other)).map(|(schur, _)| schur)
            })
            .collect()
    }
}

impl HessianFactorization for SparseCholeskyOperator {
    fn logdet(&self) -> f64 {
        self.cached_logdet
    }

    fn assemble_h_dense_for_tangent_projection(&self) -> Result<Array2<f64>, String> {
        let h = self.factor.assemble_dense();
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

    fn trace_logdet_gradient(&self, a: &Array2<f64>) -> f64 {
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

    fn trace_logdet_operator(&self, op: &dyn HyperOperator) -> f64 {
        if let Some(ref taka) = self.takahashi {
            if let Some((local, start, end)) = op.block_local_data() {
                assert_eq!(local.nrows(), end - start);
                return Self::takahashi_block_trace(taka, local, start);
            }
            // For other non-implicit operators: materialize and use Takahashi lookups
            if !op.is_implicit() {
                return self.trace_logdet_gradient(&op.to_dense());
            }
        }
        self.trace_hinv_operator_exact(op)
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
                self.trace_logdet_gradient(&full)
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

    fn contracts_block_root_drifts(&self) -> bool {
        true
    }

    fn trace_logdet_hessian_cross_block_roots(
        &self,
        a: BlockRootDrift<'_>,
        b: BlockRootDrift<'_>,
    ) -> f64 {
        self.trace_logdet_hessian_crosses_block_roots(&[a.reborrow(), b.reborrow()], &[(0, 1)])[0]
    }

    fn trace_logdet_hessian_crosses_block_roots(
        &self,
        roots: &[BlockRootDrift<'_>],
        pairs: &[(usize, usize)],
    ) -> Vec<f64> {
        self.trace_hinv_block_root_crosses(roots, pairs)
            .into_iter()
            .zip(pairs)
            .map(|(trace, &(a, b))| -(roots[a].scale * roots[b].scale) * trace)
            .collect()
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
    pub(crate) inverse_root: InverseRoot,
}

impl DenseCholeskyOperator {
    /// Construct `L⁻ᵀ` by stable triangular substitution without forming
    /// `H⁻¹`. This is the exact projection factor needed by
    /// `tr(H⁻¹A) = tr(FᵀAF)` and
    /// `tr(H⁻¹AH⁻¹B) = tr((FᵀAF)(FᵀBF))`.
    pub(crate) fn inverse_transpose_root(lower: &Array2<f64>) -> Array2<f64> {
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
        let inverse_root = InverseRoot::new(Self::inverse_transpose_root(&chol.lower_triangular()));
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

    /// The factor is exact for `H + δH` with `‖H^(-1/2) δH H^(-1/2)‖₂` at most the bound of
    /// [`Self::logdet_forward_error`]. An eigensolver's band `p·ε·‖H‖₂` is not this factor's error:
    /// it moves with the units of a coefficient and with the largest smoothing strength, and the
    /// solves do not.
    ///
    /// It bounds the factorization of `H`, not the forming of `H`: roundoff a penalty carries in a
    /// row that should be zero is part of the matrix that was factored
    /// ([`PenalizedCurvature`] keeps it out).
    fn inverted_span(&self) -> Option<InvertedSpan> {
        self.inverse_root.span(self.logdet_forward_error().unwrap_or(f64::INFINITY))
    }

    fn assemble_h_dense_for_tangent_projection(&self) -> Result<Array2<f64>, String> {
        Ok(self.matrix.clone())
    }

    fn inverse_root(&self) -> Option<&InverseRoot> {
        Some(&self.inverse_root)
    }

    fn solve(&self, rhs: &Array1<f64>) -> Array1<f64> {
        self.chol.solvevec(rhs)
    }

    fn solve_multi(&self, rhs: &Array2<f64>) -> Array2<f64> {
        self.chol.solve_mat(rhs)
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
        let scaled_inverse_root: f64 = self
            .inverse_root
            .factor
            .indexed_iter()
            .map(|((row, _), entry)| self.matrix[[row, row]].abs() * entry * entry)
            .sum();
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
