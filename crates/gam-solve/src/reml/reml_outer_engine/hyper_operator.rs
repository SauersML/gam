use super::*;
use gam_linalg::matrix::DenseDesignOperator;

pub(crate) trait DriftDerivTraceExt {
    fn trace_logdet(&self, hop: &dyn HessianFactorization) -> f64;
}

impl DriftDerivTraceExt for DriftDerivResult {
    fn trace_logdet(&self, hop: &dyn HessianFactorization) -> f64 {
        match self {
            Self::Dense(matrix) => hop.trace_logdet_gradient(matrix),
            Self::Operator(operator) => hop.trace_logdet_operator(operator.as_ref()),
        }
    }
}

#[derive(Clone)]
pub struct CompositeHyperOperator {
    pub dense: Option<Array2<f64>>,
    pub operators: Vec<Arc<dyn HyperOperator>>,
    pub dim_hint: usize,
}

/// `tr(Fᵀ·drift·F)`.
pub(crate) fn trace_drift_through_factor(
    drift: &DriftDerivResult,
    factor: &Array2<f64>,
    cache: &ProjectedFactorCache,
) -> f64 {
    match drift {
        DriftDerivResult::Dense(matrix) => dense_trace_projected_factor(matrix, factor),
        DriftDerivResult::Operator(op) => op.trace_projected_factor_cached(factor, cache),
    }
}

pub(crate) fn penalty_subspace_trace_factor(kernel: &PenaltySubspaceTrace) -> Array2<f64> {
    let (evals, evecs) = kernel
        .h_proj_inverse
        .eigh(faer::Side::Lower)
        .expect("PenaltySubspaceTrace kernel factor eigendecomposition failed");
    let r = evals.len();
    // F must satisfy F·Fᵀ = K exactly: the batched `tr(FᵀAF)` is consumed as
    // the gradient of the SAME pseudo-logdet criterion whose exact kernel the
    // per-coordinate path contracts via `h_proj_inverse` directly. The kernel
    // eigenvalues are `1/σ_a` over the kept Hessian spectrum, so their
    // dynamic range is the Hessian condition number — clamp ONLY the
    // roundoff-negative tail to zero (K is PSD by construction; a negative
    // eigenvalue is O(ε)·‖K‖ eigensolver noise, and √(max(λ,0)) is the
    // honest PSD square root). A relative floor here is NOT a stabilization:
    // raising `1/σ_max` to `√ε·r·(1/σ_min)` rewrites the criterion's
    // sensitivity along exactly the stiffest directions — where the ρ-drifts
    // `λ_k·S_k` live — inflating the analytic trace by up to `√ε·r·κ(H_pen)`
    // (O(1) once κ ≳ 1e7) while FD differentiates the true criterion. That
    // desync red-lined every iso-κ Duchon probit/logit FD test and starved
    // the spatial κ-optimizer of descent directions; Gaussian was immune
    // because the intrinsic kernel is only installed for c-nontrivial
    // families (#901).
    let mut root = evecs.clone();
    for col in 0..r {
        let scale = evals[col].max(0.0).sqrt();
        for row in 0..r {
            root[[row, col]] *= scale;
        }
    }
    gam_linalg::faer_ndarray::fast_ab(&kernel.u_s, &root)
}

pub(crate) fn penalty_subspace_trace_drifts_batched<'d>(
    kernel: &PenaltySubspaceTrace,
    drifts: impl IntoIterator<Item = &'d DriftDerivResult>,
) -> Vec<f64> {
    let factor = penalty_subspace_trace_factor(kernel);
    let cache = ProjectedFactorCache::default();
    drifts
        .into_iter()
        .map(|drift| trace_drift_through_factor(drift, &factor, &cache))
        .collect()
}

pub(crate) fn penalty_subspace_reduce_drifts_batched(
    kernel: &PenaltySubspaceTrace,
    drifts: &[DriftDerivResult],
) -> Vec<Array2<f64>> {
    drifts
        .iter()
        .map(|drift| match drift {
            DriftDerivResult::Dense(matrix) => kernel.reduce(matrix),
            // #901 layer-2 (outer-Hessian path): reduce the operator via
            // `U_Sᵀ·A·U_S = U_Sᵀ·A.mul_mat(U_S)` — NOT `op.to_dense()` then
            // reduce. For the GLM cubic correction `C[v] = Xᵀdiag(c⊙Xv)X` the
            // dense materialization computes near-null quadratic forms by
            // cancelling O(‖C‖) entries, and the spectral kernel's `1/σ_min`
            // then amplifies the roundoff (the +39-vs-−0.30 / ~−7.7e5 blow-up).
            // `reduce_operator` probes through the `X·U_S` matvecs instead, so
            // tiny² stays tiny — the same stability cure as the first-order
            // `trace_operator` path.
            DriftDerivResult::Operator(op) => kernel.reduce_operator(op.as_ref()),
        })
        .collect()
}

/// The kept–dropped blocks `U_Kᵀ · Ḣ · U_D` of every drift, which the exact pseudo-logdet cross
/// term pairs with the reduced blocks (`PenaltySubspaceTrace::pseudo_logdet_cross`, gam#2952).
/// Operators are probed through `U_D` the way [`penalty_subspace_reduce_drifts_batched`] probes
/// them through `U_S`.
pub(crate) fn penalty_subspace_couple_dropped_drifts_batched(
    kernel: &PenaltySubspaceTrace,
    drifts: &[DriftDerivResult],
) -> Vec<Array2<f64>> {
    drifts
        .iter()
        .map(|drift| match drift {
            DriftDerivResult::Dense(matrix) => kernel.couple_dropped(matrix),
            DriftDerivResult::Operator(op) => kernel.couple_dropped_operator(op.as_ref()),
        })
        .collect()
}

impl CompositeHyperOperator {
    /// `Fᵀ · dense · F`, zero without a dense part.
    fn projected_dense_part(&self, factor: &Array2<f64>) -> Array2<f64> {
        let rank = factor.ncols();
        self.dense.as_ref().map_or_else(
            || Array2::zeros((rank, rank)),
            |dense| dense_projected_matrix(dense, factor),
        )
    }
}

impl HyperOperator for CompositeHyperOperator {
    fn as_any(&self) -> &(dyn std::any::Any + 'static) {
        self
    }

    fn dim(&self) -> usize {
        self.dim_hint
    }

    fn mul_vec(&self, v: &Array1<f64>) -> Array1<f64> {
        let mut out = Array1::<f64>::zeros(v.len());
        self.mul_vec_into(v.view(), out.view_mut());
        out
    }

    fn mul_vec_view(&self, v: ArrayView1<'_, f64>) -> Array1<f64> {
        let mut out = Array1::<f64>::zeros(v.len());
        self.mul_vec_into(v, out.view_mut());
        out
    }

    fn mul_vec_into(&self, v: ArrayView1<'_, f64>, mut out: ArrayViewMut1<'_, f64>) {
        if self.dense.is_none() && self.operators.len() == 1 {
            self.operators[0].mul_vec_into(v, out);
            return;
        }

        out.fill(0.0);
        if let Some(dense) = self.dense.as_ref() {
            dense::matvec_into(dense, v, out.view_mut());
        }
        for op in &self.operators {
            op.scaled_add_mul_vec(v, 1.0, out.view_mut());
        }
    }

    fn mul_basis_columns_into(&self, start: usize, mut out: ArrayViewMut2<'_, f64>) {
        if self.dense.is_none() && self.operators.len() == 1 {
            self.operators[0].mul_basis_columns_into(start, out);
            return;
        }

        out.fill(0.0);
        let cols = out.ncols();
        let end = start + cols;
        if let Some(dense) = self.dense.as_ref() {
            out += &dense.slice(ndarray::s![.., start..end]);
        }
        let mut work = Array2::<f64>::zeros((out.nrows(), cols));
        for op in &self.operators {
            op.mul_basis_columns_into(start, work.view_mut());
            out += &work;
        }
    }

    fn scaled_add_mul_vec(
        &self,
        v: ArrayView1<'_, f64>,
        scale: f64,
        mut out: ArrayViewMut1<'_, f64>,
    ) {
        if scale == 0.0 {
            return;
        }
        if self.dense.is_none() && self.operators.len() == 1 {
            self.operators[0].scaled_add_mul_vec(v, scale, out);
            return;
        }

        if let Some(dense) = self.dense.as_ref() {
            dense::matvec_scaled_add_into(dense, v, scale, out.view_mut());
        }
        for op in &self.operators {
            op.scaled_add_mul_vec(v, scale, out.view_mut());
        }
    }

    /// Forward batched apply to inner operators so their `mul_mat` overrides
    /// (matrix-free Khatri–Rao BLAS3 fuses) fire instead of the default
    /// per-column parallel matvec — which would triple-nest rayon when an
    /// inner op already parallelizes internally.
    fn mul_mat(&self, factor: &Array2<f64>) -> Array2<f64> {
        if self.dense.is_none() && self.operators.len() == 1 {
            return self.operators[0].mul_mat(factor);
        }
        let p = factor.nrows();
        let k = factor.ncols();
        let mut out = Array2::<f64>::zeros((p, k));
        if let Some(dense) = self.dense.as_ref() {
            out += &dense.dot(factor);
        }
        for op in &self.operators {
            out += &op.mul_mat(factor);
        }
        out
    }

    fn trace_projected_factor(&self, factor: &Array2<f64>) -> f64 {
        let dense = self
            .dense
            .as_ref()
            .map_or(0.0, |dense| dense_trace_projected_factor(dense, factor));
        self.operators
            .iter()
            .fold(dense, |sum, op| sum + op.trace_projected_factor(factor))
    }

    fn trace_projected_factor_cached(
        &self,
        factor: &Array2<f64>,
        cache: &ProjectedFactorCache,
    ) -> f64 {
        let dense = self
            .dense
            .as_ref()
            .map_or(0.0, |dense| dense_trace_projected_factor(dense, factor));
        self.operators.iter().fold(dense, |sum, op| {
            sum + op.trace_projected_factor_cached(factor, cache)
        })
    }

    fn projected_matrix(&self, factor: &Array2<f64>) -> Array2<f64> {
        let mut projected = self.projected_dense_part(factor);
        for op in &self.operators {
            projected += &op.projected_matrix(factor);
        }
        projected
    }

    fn projected_matrix_cached(
        &self,
        factor: &Array2<f64>,
        cache: &ProjectedFactorCache,
    ) -> Array2<f64> {
        let mut projected = self.projected_dense_part(factor);
        for op in &self.operators {
            projected += &op.projected_matrix_cached(factor, cache);
        }
        projected
    }

    fn bilinear(&self, v: &Array1<f64>, u: &Array1<f64>) -> f64 {
        let mut total = 0.0;
        if let Some(dense) = self.dense.as_ref() {
            total += dense::bilinear(dense, v.view(), u.view());
        }
        for op in &self.operators {
            total += op.bilinear(v, u);
        }
        total
    }

    fn bilinear_view(&self, v: ArrayView1<'_, f64>, u: ArrayView1<'_, f64>) -> f64 {
        let mut total = 0.0;
        if let Some(dense) = self.dense.as_ref() {
            total += dense::bilinear(dense, v, u);
        }
        for op in &self.operators {
            total += op.bilinear_view(v, u);
        }
        total
    }

    fn to_dense(&self) -> Array2<f64> {
        let mut out = self
            .dense
            .clone()
            .unwrap_or_else(|| Array2::<f64>::zeros((self.dim_hint, self.dim_hint)));
        for op in &self.operators {
            out += &op.to_dense();
        }
        out
    }

    fn is_implicit(&self) -> bool {
        self.operators.iter().any(|op| op.is_implicit())
    }
}

use gam_runtime::resource::byte_balanced_row_chunk;

/// `n` rows in byte-balanced chunks, for matrices that have `width` columns together.
fn row_chunks(n: usize, width: usize) -> impl Iterator<Item = std::ops::Range<usize>> {
    let size = byte_balanced_row_chunk(width, n);
    (0..n).step_by(size).map(move |start| start..(start + size).min(n))
}

/// The product of every row of `a` with the same row of `b`.
fn row_dots(a: ArrayView2<'_, f64>, b: ArrayView2<'_, f64>) -> Array1<f64> {
    ndarray::Zip::from(a.rows()).and(b.rows()).map_collect(|a, b| a.dot(&b))
}

/// Hand the rows of `x` to `visit` a chunk at a time, each with the index of its first row, so that
/// an operator-backed design is never written out whole. `width` is the number of columns the
/// matrices of one chunk have together.
pub(crate) fn for_each_row_chunk(
    x: &DesignMatrix,
    width: usize,
    mut visit: impl FnMut(Array2<f64>, usize),
) {
    for chunk in row_chunks(x.nrows(), width) {
        let start = chunk.start;
        // SAFETY: the chunk is a sub-range of `0..x.nrows()`; a failure means the design broke its
        // row-chunk contract.
        let rows = x.try_row_chunk(chunk).unwrap_or_else(|err| {
            reml_contract_panic(format!("a design did not give its rows from {start} on: {err}"))
        });
        visit(rows, start);
    }
}

/// [`for_each_row_chunk`] with the product `X_c F` of each chunk's rows beside them.
pub(crate) fn for_each_projected_row_chunk(
    x_design: &DesignMatrix,
    factor: &Array2<f64>,
    mut visit: impl FnMut(Array2<f64>, Array2<f64>, usize),
) {
    for_each_row_chunk(x_design, factor.nrows() + factor.ncols(), |rows, start| {
        let xf = gam_linalg::faer_ndarray::fast_ab(&rows, factor);
        visit(rows, xf, start);
    });
}

/// `X · F`, which every coordinate of a design needs, from `cache`. `None` when it is over the
/// memory budget.
fn shared_projection(
    x_design: &DesignMatrix,
    factor: &Array2<f64>,
    cache: Option<&ProjectedFactorCache>,
) -> Option<Arc<Array2<f64>>> {
    let shape = (x_design.nrows(), factor.ncols());
    let bytes = shape.0.saturating_mul(shape.1).saturating_mul(size_of::<f64>());
    let limit = gam_runtime::resource::MemoryGovernor::global().single_materialization_cap_bytes();
    let cache = cache.filter(|_| bytes <= limit)?;
    Some(cache.get_or_insert_with(design_product_key("XF", x_design, factor), || {
        let mut xf = Array2::<f64>::zeros(shape);
        for_each_projected_row_chunk(x_design, factor, |_, chunk, start| {
            xf.slice_mut(ndarray::s![start..start + chunk.nrows(), ..])
                .assign(&chunk);
        });
        xf
    }))
}

/// `‖(XF)_i‖²` for every row `i`: the leverages, for `H₊⁻¹ = F·Fᵀ`.
pub(crate) fn row_energies(
    x: &DesignMatrix,
    factor: &Array2<f64>,
    cache: Option<&ProjectedFactorCache>,
) -> Array1<f64> {
    if let Some(rows) = x.sparse_rows() {
        return rows.row_energies(factor.view());
    }
    let mut energies = Array1::<f64>::zeros(x.nrows());
    for_each_shared_projected_row_chunk(x, factor, cache, |rows, xf| {
        energies.slice_mut(ndarray::s![rows]).assign(&row_dots(xf, xf));
    });
    energies
}

/// [`row_energies`] as one column from `cache`, for they serve every coordinate. `shared` is where
/// `XF` itself is kept, if something reads it again.
pub(crate) fn kept_row_energies(
    x: &DesignMatrix,
    factor: &Array2<f64>,
    cache: &ProjectedFactorCache,
    shared: Option<&ProjectedFactorCache>,
) -> Arc<Array2<f64>> {
    cache.get_or_insert_with(design_product_key("row energies", x, factor), || {
        row_energies(x, factor, shared).insert_axis(ndarray::Axis(1))
    })
}

/// Visit `(X · F)[rows, ·]` one row chunk at a time, through [`shared_projection`] where it is
/// kept.
pub(crate) fn for_each_shared_projected_row_chunk(
    x_design: &DesignMatrix,
    factor: &Array2<f64>,
    cache: Option<&ProjectedFactorCache>,
    mut visit: impl FnMut(std::ops::Range<usize>, ArrayView2<'_, f64>),
) {
    let Some(xf) = shared_projection(x_design, factor, cache) else {
        for_each_projected_row_chunk(x_design, factor, |_, xf, start| {
            visit(start..start + xf.nrows(), xf.view());
        });
        return;
    };
    for rows in row_chunks(x_design.nrows(), factor.nrows() + factor.ncols()) {
        visit(rows.clone(), xf.slice(ndarray::s![rows, ..]));
    }
}

/// Cache slot of `product(X, F)`: every operator built on a clone of one design
/// resolves to the same slot.
fn design_product_key(
    product: impl std::hash::Hash,
    x_design: &DesignMatrix,
    factor: &Array2<f64>,
) -> ProjectedFactorKey {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    product.hash(&mut hasher);
    x_design.cache_token().hash(&mut hasher);
    x_design.nrows().hash(&mut hasher);
    x_design.ncols().hash(&mut hasher);
    ProjectedFactorKey::from_factor_view(hasher.finish() as usize, factor.view())
}

/// `out += scale · diag(w) · values`.
fn add_weighted_rows(
    out: &mut Array2<f64>,
    scale: f64,
    w: ArrayView1<'_, f64>,
    values: ArrayView2<'_, f64>,
) {
    for ((mut row, &w), value) in out.rows_mut().into_iter().zip(w).zip(values.rows()) {
        row.scaled_add(scale * w, &value);
    }
}

/// A symmetric Hessian drift through the design:
///
/// ```text
///   B = Σ_k (D_kᵀ diag(w_k) X + Xᵀ diag(w_k) D_k) + Xᵀ diag(c) X
///       + D_aᵀ diag(w) D_b + D_bᵀ diag(w) D_a + S
/// ```
///
/// where the `D_k` are derivatives of the design. Every fixed-β drift of a
/// design-moving coordinate has this form in the original coefficient basis: the
/// first drift, its motion along the coefficients, and the second drift of a pair.
/// The weights are signed: a non-canonical link has negative observed curvature.
///
/// The correction `DᵦH[v] = Xᵀ diag(c ⊙ Xv) X` of a GLM is the case without a `D_k`. It has to be
/// traced through `XF` and never as a dense matrix (#901): on a soft eigenvector `u` of `H`,
/// `‖Xu‖²` is tiny, and a formed `B` gets it by cancelling entries of the size of `‖B‖`, whose
/// rounding the trace then divides by the small eigenvalue. Squared rows of `XF` keep it small.
pub(crate) struct DesignDriftOperator {
    pub(crate) x: Arc<DesignMatrix>,
    /// `(D_k, w_k)`; an absent weight is zero.
    pub(crate) moved: Vec<(
        Arc<super::super::HyperDesignDerivative>,
        Option<gam_linalg::matrix::SignedWeightsArc>,
    )>,
    /// `(a, b, w)`, where `a` and `b` are positions in `moved`.
    pub(crate) cross: Option<(usize, usize, gam_linalg::matrix::SignedWeightsArc)>,
    /// `c`.
    pub(crate) curvature: Option<gam_linalg::matrix::SignedWeightsArc>,
    /// `S`.
    pub(crate) penalty: Option<Arc<super::super::PenaltyMotion>>,
}

impl HyperOperator for DesignDriftOperator {
    fn dim(&self) -> usize {
        self.x.ncols()
    }

    fn mul_vec(&self, v: &Array1<f64>) -> Array1<f64> {
        let x_v = self.x.matrixvectormultiply(v);
        let moved_v: Vec<Array1<f64>> = self
            .moved
            .iter()
            .map(|(derivative, _)| {
                derivative
                    .forward_mul_original(v)
                    .expect("a design derivative has the design's width")
            })
            .collect();
        // The row weights are gathered under each transpose, so each is applied once.
        let mut under_x = self
            .curvature
            .as_ref()
            .map_or_else(|| Array1::zeros(x_v.len()), |c| &**c * &x_v);
        let mut under_moved = vec![Array1::<f64>::zeros(x_v.len()); self.moved.len()];
        for (((_, w), d_v), under) in self.moved.iter().zip(&moved_v).zip(&mut under_moved) {
            if let Some(w) = w {
                under_x += &(&**w * d_v);
                *under += &(&**w * &x_v);
            }
        }
        if let Some((a, b, w)) = self.cross.as_ref() {
            under_moved[*a] += &(&**w * &moved_v[*b]);
            under_moved[*b] += &(&**w * &moved_v[*a]);
        }
        let mut out = self.x.transpose_vector_multiply(&under_x);
        for ((derivative, _), under) in self.moved.iter().zip(&under_moved) {
            out += &derivative
                .transpose_mul_original(under)
                .expect("a design derivative has the design's rows");
        }
        if let Some(penalty) = self.penalty.as_ref() {
            out += &penalty.times(v);
        }
        out
    }

    /// `B·F` by columns, except where `X` alone is multiplied and is not a sparse matrix: then it
    /// takes two products per row chunk. A row chunk of a sparse matrix is mostly zeros.
    fn mul_mat(&self, factor: &Array2<f64>) -> Array2<f64> {
        if !self.moved.is_empty() || matches!(&*self.x, DesignMatrix::Sparse(_)) {
            return gam_problem::mul_mat_by_columns(self, factor);
        }
        let mut out = self.penalty.as_ref().map_or_else(
            || Array2::zeros(factor.raw_dim()),
            |penalty| penalty.total.dot(factor),
        );
        if let Some(c) = self.curvature.as_ref() {
            if let Some(rows) = self.x.sparse_rows() {
                return out + rows.normal_product(c, factor.view());
            }
            for_each_projected_row_chunk(&self.x, factor, |rows, xf, start| {
                let mut weighted = Array2::<f64>::zeros(xf.raw_dim());
                let c = c.slice(ndarray::s![start..start + xf.nrows()]);
                add_weighted_rows(&mut weighted, 1.0, c, xf.view());
                out += &gam_linalg::faer_ndarray::fast_atb(&rows, &weighted);
            });
        }
        out
    }

    /// Without a `D_k` it is one weighted Gram of the design in its own storage.
    fn to_dense(&self) -> Array2<f64> {
        let Some(c) = self.curvature.as_ref().filter(|_| self.moved.is_empty()) else {
            return self.mul_mat(&Array2::eye(self.dim()));
        };
        // SAFETY: the weights are finite, and there is one for each row of the design.
        let gram = self.x.diag_xtw_x(c).unwrap_or_else(|error| {
            reml_contract_panic(format!("Gram of a design drift failed: {error}"))
        });
        match self.penalty.as_ref() {
            Some(penalty) => gram + &penalty.total,
            None => gram,
        }
    }

    fn trace_projected_factor(&self, factor: &Array2<f64>) -> f64 {
        self.trace_over_rows(factor, None)
    }

    fn trace_projected_factor_cached(
        &self,
        factor: &Array2<f64>,
        cache: &ProjectedFactorCache,
    ) -> f64 {
        self.trace_over_rows(factor, Some(cache))
    }

    fn projected_matrix(&self, factor: &Array2<f64>) -> Array2<f64> {
        self.project_over_rows(factor, None)
    }

    fn projected_matrix_cached(
        &self,
        factor: &Array2<f64>,
        cache: &ProjectedFactorCache,
    ) -> Array2<f64> {
        self.project_over_rows(factor, Some(cache))
    }

    fn is_implicit(&self) -> bool {
        false
    }
}

impl DesignDriftOperator {
    /// Visit `(rows, [D_kF], XF)` one row chunk at a time.
    fn for_each_projected_chunk(
        &self,
        factor: &Array2<f64>,
        cache: Option<&ProjectedFactorCache>,
        mut visit: impl FnMut(std::ops::Range<usize>, &[Array2<f64>], ArrayView2<'_, f64>),
    ) {
        assert_eq!(factor.nrows(), self.dim());
        for_each_shared_projected_row_chunk(&self.x, factor, cache, |rows, xf| {
            let moved: Vec<Array2<f64>> = self
                .moved
                .iter()
                .map(|(derivative, _)| derivative.dense_rows_times(rows.clone(), factor))
                .collect();
            visit(rows, &moved, xf);
        });
    }

    /// `tr(FᵀBF)`, a contraction of the weights with row products that do not depend on them.
    ///
    /// The energies serve every coordinate. `⟨(D_kF)_i, (XF)_i⟩` serves every drift with `D_k`: the
    /// first-order one, its motion along each mode response, and the pairs of its coordinate.
    fn trace_over_rows(&self, factor: &Array2<f64>, cache: Option<&ProjectedFactorCache>) -> f64 {
        assert_eq!(factor.nrows(), self.dim());
        let n = self.x.nrows();
        // `XF` is worth keeping only where a `D_k` reads it again.
        let shared = cache.filter(|_| !self.moved.is_empty());
        let mut trace = self.penalty.as_ref().map_or(0.0, |penalty| penalty.trace_within(factor));
        if let Some(c) = self.curvature.as_ref() {
            trace += match cache {
                Some(cache) => {
                    c.dot(&kept_row_energies(&self.x, factor, cache, shared).column(0))
                }
                None => c.dot(&row_energies(&self.x, factor, None)),
            };
        }
        for (derivative, w) in &self.moved {
            let Some(w) = w else { continue };
            let form = || {
                let mut products = Array2::<f64>::zeros((n, 1));
                for_each_shared_projected_row_chunk(&self.x, factor, shared, |rows, xf| {
                    let moved = derivative.dense_rows_times(rows.clone(), factor);
                    products.slice_mut(ndarray::s![rows, 0]).assign(&row_dots(moved.view(), xf));
                });
                products
            };
            let key = || design_product_key(("moved rows", derivative.token()), &self.x, factor);
            let products = match cache {
                Some(cache) => cache.get_or_insert_with(key(), form),
                None => Arc::new(form()),
            };
            trace += 2.0 * w.dot(&products.column(0));
        }
        if let Some((a, b, w)) = self.cross.as_ref() {
            let (a, b) = (&self.moved[*a].0, &self.moved[*b].0);
            for rows in row_chunks(n, factor.nrows() + factor.ncols()) {
                let left = a.dense_rows_times(rows.clone(), factor);
                let right = b.dense_rows_times(rows.clone(), factor);
                trace += 2.0 * w.slice(ndarray::s![rows]).dot(&row_dots(left.view(), right.view()));
            }
        }
        trace
    }

    /// `(XF)ᵀ diag(c) XF`, one triangle formed and mirrored. The outer Hessian of a GLM takes one
    /// for every coordinate, and they are most of its cost.
    fn projected_curvature(
        &self,
        factor: &Array2<f64>,
        cache: Option<&ProjectedFactorCache>,
    ) -> Array2<f64> {
        let mut gram = Array2::<f64>::zeros((factor.ncols(), factor.ncols()));
        let Some(c) = self.curvature.as_ref() else { return gram };
        let by_nonzeros = self.x.sparse_rows();
        if let Some(gram) = by_nonzeros.and_then(|rows| rows.projected_gram(c, factor.view())) {
            return gram;
        }
        if let Some(xf) = shared_projection(&self.x, factor, cache) {
            return gam_linalg::faer_ndarray::fast_xt_diag_x(&*xf, &**c);
        }
        for_each_projected_row_chunk(&self.x, factor, |_, xf, start| {
            let c = c.slice(ndarray::s![start..start + xf.nrows()]);
            gram += &gam_linalg::faer_ndarray::fast_xt_diag_x(&xf, &c);
        });
        gram
    }

    /// `FᵀBF = M + Mᵀ + FᵀSF`, with
    /// `M = (Σ_k w_k⊙D_kF + ½c⊙XF)ᵀ XF + (w⊙D_aF)ᵀ D_bF`.
    fn project_over_rows(
        &self,
        factor: &Array2<f64>,
        cache: Option<&ProjectedFactorCache>,
    ) -> Array2<f64> {
        let mut out = if self.moved.is_empty() {
            self.projected_curvature(factor, cache)
        } else {
            let mut half = Array2::<f64>::zeros((factor.ncols(), factor.ncols()));
            self.for_each_projected_chunk(factor, cache, |rows, moved, xf| {
                let mut left = Array2::<f64>::zeros(xf.raw_dim());
                if let Some((a, b, w)) = self.cross.as_ref() {
                    let w = w.slice(ndarray::s![rows.clone()]);
                    add_weighted_rows(&mut left, 1.0, w, moved[*a].view());
                    half += &gam_linalg::faer_ndarray::fast_atb(&left, &moved[*b]);
                    left.fill(0.0);
                }
                for (values, (_, w)) in moved.iter().zip(&self.moved) {
                    if let Some(w) = w {
                        let w = w.slice(ndarray::s![rows.clone()]);
                        add_weighted_rows(&mut left, 1.0, w, values.view());
                    }
                }
                if let Some(c) = self.curvature.as_ref() {
                    add_weighted_rows(&mut left, 0.5, c.slice(ndarray::s![rows]), xf);
                }
                half += &gam_linalg::faer_ndarray::fast_atb(&left, &xf);
            });
            &half + &half.t()
        };
        if let Some(penalty) = self.penalty.as_ref() {
            out += &penalty.within(factor);
        }
        out
    }
}
