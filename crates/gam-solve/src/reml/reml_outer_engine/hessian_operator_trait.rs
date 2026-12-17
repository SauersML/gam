use super::*;

/// A penalty drift `scale · rootᵀroot` embedded on the coefficient range
/// `[start, end)`, carried by its root so the `p × p` matrix need not exist.
#[derive(Clone, Copy, Debug)]
pub struct BlockRootDrift<'a> {
    pub root: ArrayView2<'a, f64>,
    pub start: usize,
    pub end: usize,
    pub scale: f64,
}

impl BlockRootDrift<'_> {
    /// The embedded `p × p` drift, squared exactly as
    /// `PenaltyCoordinate::scaled_dense_matrix` squares it.
    pub fn to_dense(&self, p: usize) -> Array2<f64> {
        let mut block = gam_problem::penalty_coordinate::penalty_root_gram(self.root);
        block *= self.scale;
        let mut out = Array2::<f64>::zeros((p, p));
        out.slice_mut(ndarray::s![self.start..self.end, self.start..self.end])
            .assign(&block);
        out
    }

    /// Whether `other` names the same drift (same root storage, range, scale).
    pub fn same_drift(&self, other: &BlockRootDrift<'_>) -> bool {
        std::ptr::eq(self.root.as_ptr(), other.root.as_ptr())
            && self.root.dim() == other.root.dim()
            && self.root.strides() == other.root.strides()
            && self.start == other.start
            && self.end == other.end
            && self.scale == other.scale
    }
}

/// `F` with `H₊⁻¹ = F·Fᵀ`, and the products with it that are kept. Every trace goes through it, as
/// `tr(H₊⁻¹A) = tr(FᵀAF)`, so that neither `H⁻¹` nor a drift is formed.
pub struct InverseRoot {
    pub(crate) factor: Array2<f64>,
    pub(crate) products: ProjectedFactorCache,
}

impl InverseRoot {
    pub(crate) fn new(factor: Array2<f64>) -> Self {
        Self { factor, products: ProjectedFactorCache::default() }
    }

    /// `FᵀAF`.
    pub(crate) fn projected(&self, matrix: &Array2<f64>) -> Array2<f64> {
        let image = gam_linalg::faer_ndarray::fast_ab(matrix, &self.factor);
        gam_linalg::faer_ndarray::fast_atb(&self.factor, &image)
    }

    pub(crate) fn trace(&self, matrix: &Array2<f64>) -> f64 {
        let image = gam_linalg::faer_ndarray::fast_ab(matrix, &self.factor);
        self.factor.iter().zip(&image).map(|(left, right)| left * right).sum()
    }

    /// `F`'s singular values are `1/√σ_i`, and its largest is `H`'s softest mode (gam#2765), which
    /// is resolved from zero when `relative_error`, that of every `σ_i` (Ostrowski), is below one.
    ///
    /// Read only the softest pair: the SVD resolves a stiffer `σ_i` only to a relative
    /// `p·ε·√(σ_i/σ_min)`.
    pub(crate) fn span(&self, relative_error: f64) -> Option<InvertedSpan> {
        let (basis, singular, _) = self.factor.svd(true, false).ok()?;
        let eigenvalues: Vec<f64> = singular.iter().map(|s| (s * s).recip()).collect();
        let softest = eigenvalues.iter().copied().fold(f64::INFINITY, f64::min);
        Some(InvertedSpan {
            basis: basis?,
            eigenvalues,
            rounding_band: softest * relative_error,
        })
    }
}

/// An orthonormal basis of the range of a root `B` with `H = BᵀB`, a row for each row of `B`, and
/// each penalty's rows there with its strength.
pub type RootRange<'a> = (&'a Array2<f64>, &'a [Option<(std::ops::Range<usize>, f64)>]);

/// A penalty's rows `Q_k` of an orthonormal basis of the range of a root `B` with `H = BᵀB`, whose
/// rows hold `√λ·R_k`: `λ·tr(H₊⁻¹S_k) = ‖Q_k‖²`.
pub struct PenaltyRange<'a> {
    /// A row for each row of `B`.
    pub(crate) basis: &'a Array2<f64>,
    pub(crate) own: std::ops::Range<usize>,
}

impl PenaltyRange<'_> {
    pub(crate) fn rows(&self) -> ArrayView2<'_, f64> {
        self.basis.slice(ndarray::s![self.own.clone(), ..])
    }

    pub(crate) fn trace(&self) -> f64 {
        self.rows().iter().map(|value| value * value).sum()
    }

    /// `tr L − tr L²` with `L = Q_kᵀQ_k`, the second derivative of `log|H|₊` in `log λ`. The Gram of
    /// all other rows is `I − L`, so it is a sum of squares, which neither cancels nor changes sign.
    pub(crate) fn curvature(&self) -> f64 {
        gam_linalg::faer_ndarray::fast_abt(&self.rows(), self.basis)
            .indexed_iter()
            .filter(|((_, row), _)| !self.own.contains(row))
            .map(|(_, value)| value * value)
            .sum()
    }
}

// ═══════════════════════════════════════════════════════════════════════════
//  Core traits
// ═══════════════════════════════════════════════════════════════════════════

/// Abstract interface for Hessian linear algebra operations.
///
/// All operations use the SAME internal decomposition, ensuring spectral
/// consistency between logdet (used in cost) and trace/solve (used in gradient).
///
/// Implementors:
/// - `DenseSpectralOperator`: eigendecomposition of dense H
/// - `DenseCholeskyOperator`: exact LLT of dense positive-definite H
/// - `PenalizedCholeskyOperator`: the same for `H = C + EᵀE` from its parts
/// - `PenalizedRoot`: the orthogonal factorization a Gaussian fit was solved with
/// - `SparseCholeskyOperator`: sparse LLT of positive-definite H
/// - `FaceModeResponse`: the mode response on an active constraint face
pub trait HessianFactorization: Send + Sync {
    /// log|H|₊ — pseudo-logdet using only active eigenvalues/pivots.
    fn logdet(&self) -> f64;

    /// tr(H₊⁻¹ A) — trace of pseudo-inverse times a symmetric matrix.
    /// Uses the SAME decomposition as `logdet`.
    fn trace_hinv_product(&self, a: &Array2<f64>) -> f64;

    /// Exact dense spectral representation, when this backend has one.
    ///
    /// Outer-Hessian assembly uses this to batch all logdet-Hessian cross
    /// traces in the eigenbasis. For CTN scale-dimension fits this avoids
    /// projecting the same implicit ψ drift once per upper-triangular pair.
    fn as_exact_dense_spectral(&self) -> Option<&DenseSpectralOperator> {
        None
    }

    /// `F` with `H₊⁻¹ = F·Fᵀ`, where this backend prices `log|H|₊` itself and holds it. The traces
    /// below then go through it.
    fn inverse_root(&self) -> Option<&InverseRoot> {
        None
    }

    /// `F` with `G = F·Fᵀ` for the kernel `G` of `∂log|H| = tr(G·∂H)`, and the products with it that
    /// are kept. A row kernel that is given `F` answers every pair's trace in one pass over the rows.
    fn trace_factor(&self) -> Option<(&Array2<f64>, &ProjectedFactorCache)> {
        if let Some(root) = self.inverse_root() {
            return Some((&root.factor, &root.products));
        }
        self.as_exact_dense_spectral()
            .map(|spectral| (spectral.logdet_gradient_factor(), &spectral.projected_factor_cache))
    }

    /// The parts `H = C + EᵀE` that this operator was built from, where it was.
    fn penalized_parts(&self) -> Option<&PenalizedCurvature> {
        None
    }

    /// The orthonormal factor of the root of `H`, where this backend factored one.
    fn root_range(&self) -> Option<RootRange<'_>> {
        None
    }

    /// Penalty `penalty`'s rows of [`Self::root_range`], or `None` without one that holds the
    /// penalty at the strength `scale`.
    fn penalty_range(&self, penalty: usize, scale: f64) -> Option<PenaltyRange<'_>> {
        let (basis, penalties) = self.root_range()?;
        let (own, lambda) = penalties.get(penalty)?.as_ref()?;
        (*lambda == scale).then(|| PenaltyRange { basis, own: own.clone() })
    }

    /// An orthonormal basis of the directions that [`Self::inverse_root`] leaves out.
    fn left_out(&self) -> Option<&Array2<f64>> {
        None
    }

    /// The orthonormal basis and the eigenvalues this backend's `solve` divides by on it
    /// (gam#2765), read from an exact dense spectral view. A backend whose `solve` lifts through a
    /// projection, or that holds its dense matrix, names its own. The default never densifies: a
    /// sparse factorization has no dense form to decompose within its memory budget, so it names
    /// no span, and a mode solved against it is not graded for a fold.
    fn inverted_span(&self) -> Option<InvertedSpan> {
        self.as_exact_dense_spectral()
            .and_then(InvertedSpan::from_dense_spectral)
    }

    /// The directions this backend's `solve` leaves out because it cannot resolve their curvature.
    fn unresolved_tangent(&self) -> Option<&UnresolvedTangent> {
        None
    }

    /// Assemble the raw dense Hessian represented by this backend for
    /// active-constraint tangent projection.
    ///
    /// Backends that do not store either a dense spectral decomposition or an
    /// explicit factorization should keep the default error.
    fn assemble_h_dense_for_tangent_projection(&self) -> Result<Array2<f64>, String> {
        Err("backend does not support tangent projection".to_string())
    }

    /// tr(H₊⁻¹ B) for an operator-backed Hessian drift.
    ///
    /// Default implementation materializes `B` densely. Backends with
    /// native operator traces (notably sparse Cholesky) should override it.
    fn trace_hinv_operator(&self, op: &dyn HyperOperator) -> f64 {
        if let Some(root) = self.inverse_root() {
            return op.trace_projected_factor_cached(&root.factor, &root.products);
        }
        if op.is_implicit() {
            log::debug!(
                "trace_hinv_operator: materializing implicit HyperOperator — \
                 backend should provide a matrix-free override"
            );
        }
        self.trace_hinv_product(&op.to_dense())
    }

    /// H⁻¹ v — linear solve using the active decomposition.
    fn solve(&self, rhs: &Array1<f64>) -> Array1<f64>;

    /// H⁻¹ M — multi-column solve.
    fn solve_multi(&self, rhs: &Array2<f64>) -> Array2<f64>;

    /// tr(H⁻¹ A H⁻¹ B) for dense symmetric Hessian drifts.
    ///
    /// This is the second-order trace object used by EFS denominators and the
    /// ψ-block trace Gram preconditioner. The default implementation computes
    /// both solved column stacks exactly and contracts them as
    /// `tr((H⁻¹A)(H⁻¹B))`.
    fn trace_hinv_product_cross(&self, a: &Array2<f64>, b: &Array2<f64>) -> f64 {
        if let Some(root) = self.inverse_root() {
            let left = root.projected(a);
            if std::ptr::eq(a, b) {
                return dense::trace_product(&left, &left);
            }
            return dense::trace_product(&left, &root.projected(b));
        }
        let solved_a = self.solve_multi(a);
        if std::ptr::eq(a, b) {
            return dense::trace_product(&solved_a, &solved_a);
        }
        let solved_b = self.solve_multi(b);
        dense::trace_product(&solved_a, &solved_b)
    }

    /// tr(H⁻¹ A H⁻¹ B) for a dense drift `A` and an operator-backed drift `B`.
    ///
    /// Default implementation materializes the operator and dispatches to the
    /// dense cross-trace path. Matrix-free and sparse backends should override
    /// this to avoid dense operator materialization.
    fn trace_hinv_matrix_operator_cross(
        &self,
        matrix: &Array2<f64>,
        op: &dyn HyperOperator,
    ) -> f64 {
        if let Some(root) = self.inverse_root() {
            let right = op.projected_matrix(&root.factor);
            return dense::trace_product(&root.projected(matrix), &right);
        }
        if op.is_implicit() {
            log::debug!(
                "trace_hinv_matrix_operator_cross: materializing implicit HyperOperator — \
                 backend should provide a matrix-free override"
            );
        }
        self.trace_hinv_product_cross(matrix, &op.to_dense())
    }

    /// tr(H⁻¹ A H⁻¹ B) for operator-backed Hessian drifts.
    ///
    /// Default implementation materializes both operators densely. Backends
    /// with native operator-aware cross traces should override this.
    fn trace_hinv_operator_cross(
        &self,
        left: &dyn HyperOperator,
        right: &dyn HyperOperator,
    ) -> f64 {
        if let Some(root) = self.inverse_root() {
            let projected = left.projected_matrix(&root.factor);
            if std::ptr::addr_eq(left, right) {
                return dense::trace_product(&projected, &projected);
            }
            return dense::trace_product(&projected, &right.projected_matrix(&root.factor));
        }
        if left.is_implicit() || right.is_implicit() {
            log::debug!(
                "trace_hinv_operator_cross: materializing implicit HyperOperator(s) — \
                 backend should provide a matrix-free override"
            );
        }
        self.trace_hinv_product_cross(&left.to_dense(), &right.to_dense())
    }

    /// tr(G_ε(H) A) — trace for the logdet gradient ∂_i log|R_ε(H)|.
    ///
    /// For non-spectral backends (Cholesky), G_ε = H⁻¹ and this reduces to
    /// `trace_hinv_product`. For spectral regularization, G_ε uses eigenvalues
    /// `φ'(σ_a) = 1/√(σ_a² + 4ε²)` instead of `1/r_ε(σ_a)`.
    fn trace_logdet_gradient(&self, a: &Array2<f64>) -> f64 {
        self.trace_hinv_product(a)
    }

    /// diag(X · G_ε(H) · Xᵀ) — the leverage corresponding to `trace_logdet_gradient`.
    /// `trace_logdet_gradient(Xᵀ diag(w) X) = Σᵢ wᵢ · h^G[i]`.
    ///
    /// Streams the rows of `X` through the design's `try_row_chunk` so
    /// operator-backed (Lazy) designs never materialize the full (n×p)
    /// block at large scale.
    fn xt_logdet_kernel_x_diagonal(&self, x: &DesignMatrix) -> Array1<f64> {
        assert!(self.logdet_traces_match_hinv_kernel());
        let n = x.nrows();
        let p = x.ncols();

        let block = gam_runtime::resource::byte_balanced_row_chunk(p, n);

        let mut h = Array1::<f64>::zeros(n);
        let mut start = 0usize;
        while start < n {
            let end = (start + block).min(n);
            let rows = x.try_row_chunk(start..end).unwrap_or_else(|err| {
                // SAFETY: `try_row_chunk` only fails on operator implementation
                // bugs — the `start..end` range is constructed from
                // `0..n = 0..x.nrows()` with `end = (start+block).min(n)`,
                // so it is always a valid sub-range of `x`. A failure here
                // means the operator violated its row-chunk contract.
                // SAFETY: row range built from 0..x.nrows(); failure means operator broke its contract.
                reml_contract_panic(format!(
                    "xt_logdet_kernel_x_diagonal: row chunk failed: {err}"
                ))
            });
            let chunk_t = rows.t().to_owned();
            let z_chunk = self.solve_multi(&chunk_t);
            for (i, (row, z_col)) in rows
                .outer_iter()
                .zip(z_chunk.columns().into_iter())
                .enumerate()
            {
                let mut acc = 0.0;
                for (row_value, z_value) in row.iter().copied().zip(z_col.iter().copied()) {
                    acc += row_value * z_value;
                }
                h[start + i] = acc;
            }
            start = end;
        }
        h
    }

    /// tr(G_ε(H) B) for an operator-backed Hessian drift.
    ///
    /// Default implementation materializes `B` densely. For Cholesky-based
    /// backends this equals `trace_hinv_operator`.
    fn trace_logdet_operator(&self, op: &dyn HyperOperator) -> f64 {
        if self.inverse_root().is_some() {
            return self.trace_hinv_operator(op);
        }
        if op.is_implicit() {
            log::debug!(
                "trace_logdet_operator: materializing implicit HyperOperator — \
                 backend should provide a matrix-free override"
            );
        }
        self.trace_logdet_gradient(&op.to_dense())
    }

    /// `tr(G_ε(H) · A_block)` for a PSD `A_block = rootᵀroot` given by its
    /// ROOT rather than by the squared block.
    ///
    /// Same quantity as [`Self::trace_logdet_block_local`] with
    /// `block = rootᵀroot`, and NOT the same arithmetic. The squared form
    /// evaluates `Σ_j g_jᵀ A g_j`, whose per-column error is `O(ε‖A‖‖g_j‖²)`;
    /// the `g_j` are scaled by `σ_j(H)^{-1/2}`, so the sum carries
    /// `O(ε·‖A‖/σ_min(H))` — `O(ε·κ(H))` on a trace bounded by `rank(A)`. On
    /// the `s(pc1,k=5)+s(pc2,k=5)` witness of #2644 that is `2.2e-16 · 6.2e11 /
    /// 0.16 ≈ 8.5e-4` per coordinate, against a stationarity bound of `3.0e-3`.
    ///
    /// The Gram form `‖root · G_block‖_F²` squares the residual instead
    /// (`O(ε²‖A‖/σ_min)`) and cannot come out negative. See
    /// `PenaltyCoordinate::scaled_block_root`.
    ///
    /// The default squares the root so every backend answers correctly;
    /// spectral backends override it.
    fn trace_logdet_block_root(
        &self,
        root: ndarray::ArrayView2<'_, f64>,
        start: usize,
        end: usize,
    ) -> f64 {
        if let Some(inverse) = self.inverse_root() {
            let image = root.dot(&inverse.factor.slice(ndarray::s![start..end, ..]));
            return image.iter().map(|value| value * value).sum();
        }
        let block = root.t().dot(&root);
        self.trace_logdet_block_local(&block, 1.0, start, end)
    }

    /// tr(G_ε(H) · A_block) where A_block is a p_block × p_block matrix
    /// embedded at rows/columns [start..end].
    ///
    /// This avoids materializing the full p×p matrix for block-structured
    /// penalties. The default implementation builds the full matrix and
    /// delegates to `trace_logdet_gradient`; spectral backends override
    /// this with O(p_block × active_rank) work.
    fn trace_logdet_block_local(
        &self,
        block: &Array2<f64>,
        scale: f64,
        start: usize,
        end: usize,
    ) -> f64 {
        if let Some(inverse) = self.inverse_root() {
            assert_eq!(block.dim(), (end - start, end - start));
            let factor = inverse.factor.slice(ndarray::s![start..end, ..]);
            let image = gam_linalg::faer_ndarray::fast_ab(block, &factor);
            return scale * factor.iter().zip(&image).map(|(left, right)| left * right).sum::<f64>();
        }
        let p = self.dim();
        let mut full = Array2::<f64>::zeros((p, p));
        let bs = end - start;
        for i in 0..bs {
            for j in 0..bs {
                full[[start + i, start + j]] = scale * block[[i, j]];
            }
        }
        self.trace_logdet_gradient(&full)
    }

    /// Cross-trace for the logdet Hessian:
    /// `∂²_{ij} log|R_ε(H)| = tr(G_ε Ḧ_{ij}) + spectral_cross(Ḣ_i, Ḣ_j)`.
    ///
    /// This method computes the `spectral_cross(Ḣ_i, Ḣ_j)` part, which for
    /// non-spectral backends equals `-tr(H⁻¹ Ḣ_j H⁻¹ Ḣ_i)`.
    ///
    /// For spectral regularization, the divided-difference kernel Γ_{ab} replaces
    /// the simple product of inverses.
    fn trace_logdet_hessian_cross(&self, h_i: &Array2<f64>, h_j: &Array2<f64>) -> f64 {
        // Default: standard formula -tr(H⁻¹ Ḣ_j H⁻¹ Ḣ_i) = -⟨Y_j^T, Y_i⟩_F
        // where Y_i = H⁻¹ Ḣ_i.
        let y_i = self.solve_multi(h_i);
        if std::ptr::eq(h_i, h_j) {
            return -dense::trace_product(&y_i, &y_i);
        }
        let y_j = self.solve_multi(h_j);
        -dense::trace_product(&y_j, &y_i)
    }

    /// Whether [`Self::trace_logdet_hessian_cross_block_roots`] contracts the
    /// roots directly. Only then does a caller gain by keeping a block-local
    /// penalty drift as its root instead of materializing it.
    fn contracts_block_root_drifts(&self) -> bool {
        false
    }

    /// [`Self::trace_logdet_hessian_cross`] for two penalty drifts given by
    /// their roots. The default materializes both drifts, squared exactly as
    /// `PenaltyCoordinate::scaled_dense_matrix` squares them.
    fn trace_logdet_hessian_cross_block_roots(
        &self,
        a: BlockRootDrift<'_>,
        b: BlockRootDrift<'_>,
    ) -> f64 {
        let dense_a = a.to_dense(self.dim());
        if a.same_drift(&b) {
            return self.trace_logdet_hessian_cross(&dense_a, &dense_a);
        }
        self.trace_logdet_hessian_cross(&dense_a, &b.to_dense(self.dim()))
    }

    /// Number of active dimensions (rank of pseudo-inverse).
    fn active_rank(&self) -> usize;

    /// Full dimension of H.
    fn dim(&self) -> usize;

    /// A first-order bound on the forward error of [`Self::logdet`] carried from
    /// this factorization's own backward error (#2954), with the `O(‖δH‖²)`
    /// remainder dropped. `None` when the backend forms none.
    fn logdet_forward_error(&self) -> Option<f64> {
        None
    }

    /// Whether stochastic Hutchinson estimates based on `H⁻¹` are valid for
    /// logdet-gradient / logdet-Hessian trace terms on this backend.
    ///
    /// This is true for plain SPD-logdet operators where
    /// `trace_logdet_gradient(A) = tr(H⁻¹ A)` and
    /// `trace_logdet_hessian_cross(A, B) = -tr(H⁻¹ A H⁻¹ B)`.
    ///
    /// Smooth spectral regularization does not satisfy those identities, so
    /// dense spectral backends must override this to `false`.
    fn logdet_traces_match_hinv_kernel(&self) -> bool {
        true
    }
}

/// Representative curvature scale for a Hessian operator.
///
/// Returns the geometric mean of the active Hessian eigenvalues,
/// `exp(log|H|_+ / rank(H))`. This has the same physical units as a Hessian
/// diagonal entry but is basis-invariant, cheap after the operator has computed
/// its log-determinant, and well-defined for both dense spectral and
/// matrix-free operator paths.
pub fn hessian_factorization_geometric_scale(op: &dyn HessianFactorization) -> Option<f64> {
    let rank = op.active_rank();
    if rank == 0 {
        return None;
    }
    let logdet = op.logdet();
    if !logdet.is_finite() {
        return None;
    }
    let scale = (logdet / rank as f64).exp();
    if scale.is_finite() && scale > 0.0 {
        Some(scale)
    } else {
        None
    }
}
