use super::*;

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

pub(crate) use gam_runtime::resource::byte_balanced_row_chunk;

/// Stream `X · F` in byte-balanced row chunks, handing each chunk's design
/// rows, `X_c F` and first row index to `visit`.
fn for_each_projected_row_chunk(
    x_design: &DesignMatrix,
    factor: &Array2<f64>,
    mut visit: impl FnMut(Array2<f64>, Array2<f64>, usize),
) {
    let n_obs = x_design.nrows();
    let chunk_rows = byte_balanced_row_chunk(factor.nrows() + factor.ncols(), n_obs);
    let mut start = 0usize;
    while start < n_obs {
        let end = (start + chunk_rows).min(n_obs);
        let rows = x_design
            .try_row_chunk(start..end)
            // SAFETY: `start..end` is a sub-range of `0..x_design.nrows()`;
            // a failure means the design broke its row-chunk contract.
            .unwrap_or_else(|err| {
                reml_contract_panic(format!("Hessian-drift row chunk failed: {err}"))
            });
        let xf = gam_linalg::faer_ndarray::fast_ab(&rows, factor);
        visit(rows, xf, start);
        start = end;
    }
}

/// Visit `X · F` one row chunk at a time. Every coordinate of a design needs the
/// same product, so it is kept in `cache` when it fits the library's
/// operator-cache limit.
fn for_each_shared_projected_row_chunk(
    x_design: &DesignMatrix,
    factor: &Array2<f64>,
    cache: Option<&ProjectedFactorCache>,
    mut visit: impl FnMut(std::ops::Range<usize>, ArrayView2<'_, f64>),
) {
    let (n_obs, rank) = (x_design.nrows(), factor.ncols());
    let bytes = n_obs.saturating_mul(rank).saturating_mul(size_of::<f64>());
    let limit = gam_runtime::resource::ResourcePolicy::default_library().max_operator_cache_bytes;
    let Some(cache) = cache.filter(|_| bytes <= limit) else {
        for_each_projected_row_chunk(x_design, factor, |_, xf, start| {
            visit(start..start + xf.nrows(), xf.view());
        });
        return;
    };
    let xf = cache.get_or_insert_with(design_product_key("XF", x_design, factor), || {
        let mut xf = Array2::<f64>::zeros((n_obs, rank));
        for_each_projected_row_chunk(x_design, factor, |_, chunk, start| {
            xf.slice_mut(ndarray::s![start..start + chunk.nrows(), ..])
                .assign(&chunk);
        });
        xf
    });
    let chunk_rows = byte_balanced_row_chunk(factor.nrows() + rank, n_obs);
    for start in (0..n_obs).step_by(chunk_rows) {
        let rows = start..(start + chunk_rows).min(n_obs);
        visit(rows.clone(), xf.slice(ndarray::s![rows, ..]));
    }
}

/// Cache slot of `product(X, F)`: a function of the design alone, so every
/// operator built on a clone of one design resolves to the same slot.
fn design_product_key(
    product: &'static str,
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
    pub(crate) dense: Option<Arc<Array2<f64>>>,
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
        if let Some(dense) = self.dense.as_ref() {
            out += &dense.dot(v);
        }
        out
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
    /// Visit row blocks `(L, R)` with `Fᵀ(B − S)F = Σ (LᵀR + RᵀL)`, one row
    /// chunk at a time. `None` when one of the `D_k` is a latent-coordinate
    /// derivative, whose rows exist only through its matvecs.
    fn for_each_half(
        &self,
        factor: &Array2<f64>,
        cache: Option<&ProjectedFactorCache>,
        mut visit: impl FnMut(ArrayView2<'_, f64>, ArrayView2<'_, f64>),
    ) -> Option<()> {
        assert_eq!(factor.nrows(), self.dim());
        if !self.moved.iter().all(|(derivative, _)| derivative.has_rows()) {
            return None;
        }
        for_each_shared_projected_row_chunk(&self.x, factor, cache, |rows, xf| {
            let moved: Vec<Array2<f64>> = self
                .moved
                .iter()
                .map(|(derivative, _)| {
                    derivative
                        .dense_rows_times(rows.clone(), factor)
                        .expect("a derivative with rows has every row")
                })
                .collect();
            if let Some((a, b, w)) = self.cross.as_ref() {
                let mut left = Array2::<f64>::zeros(xf.raw_dim());
                let w = w.slice(ndarray::s![rows.clone()]);
                add_weighted_rows(&mut left, 1.0, w, moved[*a].view());
                visit(left.view(), moved[*b].view());
            }
            let mut left = Array2::<f64>::zeros(xf.raw_dim());
            for (values, (_, w)) in moved.iter().zip(&self.moved) {
                if let Some(w) = w {
                    let w = w.slice(ndarray::s![rows.clone()]);
                    add_weighted_rows(&mut left, 1.0, w, values.view());
                }
            }
            if let Some(c) = self.curvature.as_ref() {
                add_weighted_rows(&mut left, 0.5, c.slice(ndarray::s![rows]), xf);
            }
            visit(left.view(), xf);
        });
        Some(())
    }

    /// `tr(FᵀBF) = 2 Σ ⟨L, R⟩ + tr(FᵀSF)`. The trait default applies `mul_vec`
    /// once per factor column, two or more `n × p` level-2 products for each
    /// derivative of the design (#2735).
    fn trace_over_rows(&self, factor: &Array2<f64>, cache: Option<&ProjectedFactorCache>) -> f64 {
        let mut half = 0.0_f64;
        self.for_each_half(factor, cache, |left, right| {
            half += Zip::from(left)
                .and(right)
                .fold(0.0, |sum, &l, &r| sum + l * r);
        })
        .map_or_else(
            || (factor * &self.mul_mat(factor)).sum(),
            |()| {
                let dense = self.dense.as_ref();
                2.0 * half + dense.map_or(0.0, |s| dense_trace_projected_factor(s, factor))
            },
        )
    }

    /// `FᵀBF = M + Mᵀ + FᵀSF`, with `M = Σ LᵀR`.
    fn project_over_rows(
        &self,
        factor: &Array2<f64>,
        cache: Option<&ProjectedFactorCache>,
    ) -> Array2<f64> {
        let mut half = Array2::<f64>::zeros((factor.ncols(), factor.ncols()));
        self.for_each_half(factor, cache, |left, right| {
            half += &gam_linalg::faer_ndarray::fast_atb(&left, &right);
        })
        .map_or_else(
            || gam_linalg::faer_ndarray::fast_atb(factor, &self.mul_mat(factor)),
            |()| {
                let mut out = &half + &half.t();
                if let Some(dense) = self.dense.as_ref() {
                    out += &dense_projected_matrix(dense, factor);
                }
                out
            },
        )
    }
}

/// Matrix-free GLM cubic-correction drift `C[v] = −Xᵀ diag(c ⊙ X v) X`
/// on the exact represented Hessian-curvature surface (sign folded into the
/// stored diagonal).
///
/// # Why this must stay an operator (#901 layer 2)
///
/// The spectral logdet kernel evaluates `tr(H⁺ · C)` as
/// `Σ_a (1/σ_a) · u_aᵀ C u_a` over the eigenpairs of `H_pen`. For a
/// near-null eigenvector (`σ_min ~ 1e−4` on the Duchon fixtures) the true
/// quadratic form is tiny — `‖X u_a‖² ≲ σ_a / w_min` — but a DENSE
/// materialization of `C` computes it as a cancellation across entries of
/// magnitude `‖C‖`, leaving roundoff `~ ε‖C‖p` that the kernel then
/// amplifies by `1/σ_min`. On the iso-κ Duchon binomial FD drivers this
/// turned a true cubic trace of `−0.30` into `+39.0`, and `~−7.7e5` on the
/// κ-scaled ψ arms where `‖C‖ ~ λ · ∂S/∂ψ` — the dominant #901 blow-up.
///
/// In operator form the kernel probes `C · u_a = −Xᵀ(d ⊙ (X u_a))`: the
/// cancellation happens inside the `X u_a` matvec (error `~ ε‖X‖‖u_a‖`),
/// and the quadratic form is the *square* of that already-small vector —
/// tiny² stays tiny, so the `1/σ_a` amplification acts on a relatively
/// accurate value. This is the same stability argument as evaluating
/// leverages via `(X u)ᵀ d (X u)` instead of `uᵀ (XᵀdX) u`.
pub struct GlmCurvatureCorrectionOperator {
    /// Design matrix X in the transformed basis (matrix-free capable).
    pub(crate) x_design: DesignMatrix,
    /// Pre-masked, sign-folded diagonal `−(c ⊙ X v)` over active rows.
    pub(crate) neg_c_xv: Array1<f64>,
    /// Total coefficient dimension.
    pub(crate) p: usize,
}

impl HyperOperator for GlmCurvatureCorrectionOperator {
    fn dim(&self) -> usize {
        self.p
    }

    fn mul_vec(&self, v: &Array1<f64>) -> Array1<f64> {
        assert_eq!(v.len(), self.p);
        let x_v = self.x_design.matrixvectormultiply(v);
        let weighted = &self.neg_c_xv * &x_v;
        self.x_design.transpose_vector_multiply(&weighted)
    }

    /// `C · F = Xᵀ (d ⊙ X F)` as two row-chunked GEMMs instead of `2·rank`
    /// design matvecs; the association (and so the #901 stability) is the
    /// per-column one.
    fn mul_mat(&self, factor: &Array2<f64>) -> Array2<f64> {
        assert_eq!(factor.nrows(), self.p);
        if matches!(self.x_design, DesignMatrix::Sparse(_)) {
            // A row chunk of a sparse design is mostly zeros; its own products skip them.
            return gam_problem::mul_mat_by_columns(self, factor);
        }
        let mut out = Array2::<f64>::zeros((self.p, factor.ncols()));
        for_each_projected_row_chunk(&self.x_design, factor, |rows, xf, start| {
            let mut weighted = xf;
            for (mut row, &d) in weighted
                .rows_mut()
                .into_iter()
                .zip(self.neg_c_xv.slice(ndarray::s![start..]).iter())
            {
                row *= d;
            }
            out += &gam_linalg::faer_ndarray::fast_atb(&rows, &weighted);
        });
        out
    }

    /// `tr(Fᵀ C F) = Σ_i d_i ‖(X F)_i‖²`: the same squared `X u` probes the
    /// per-column trace sums (see the type docs), contracted against `d`.
    fn trace_projected_factor(&self, factor: &Array2<f64>) -> f64 {
        self.neg_c_xv.dot(&self.projected_row_energy(factor))
    }

    /// The row energies `‖(X F)_i‖²` depend only on the design and the factor,
    /// not on `d`, so every coordinate's correction built on one design shares
    /// them: one `X · F` pass per outer evaluation, then an `O(n)` contraction
    /// per coordinate instead of an `O(n · p · rank)` projection each.
    fn trace_projected_factor_cached(
        &self,
        factor: &Array2<f64>,
        factor_cache: &ProjectedFactorCache,
    ) -> f64 {
        let key = design_product_key("row energies of XF", &self.x_design, factor);
        let energy = factor_cache.get_or_insert_with(key, || {
            self.projected_row_energy(factor).insert_axis(ndarray::Axis(1))
        });
        self.neg_c_xv.dot(&energy.column(0))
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

    /// One weighted Gram of the design in its own storage, sparse or streamed.
    fn to_dense(&self) -> Array2<f64> {
        FiniteSignedWeightsView::try_from_array(&self.neg_c_xv)
            .and_then(|weights| self.x_design.xt_diag_x_signed_op(weights))
            // SAFETY: the provider checked `neg_c_xv` and took it over the design's own rows.
            .unwrap_or_else(|error| {
                reml_contract_panic(format!("GLM curvature correction Gram failed: {error}"))
            })
    }

    fn as_any(&self) -> &(dyn std::any::Any + 'static) {
        self
    }

    fn is_implicit(&self) -> bool {
        false
    }
}

impl GlmCurvatureCorrectionOperator {
    /// `Fᵀ C F = (XF)ᵀ diag(d) XF`.
    fn project_over_rows(
        &self,
        factor: &Array2<f64>,
        cache: Option<&ProjectedFactorCache>,
    ) -> Array2<f64> {
        assert_eq!(factor.nrows(), self.p);
        let rank = factor.ncols();
        let mut projected = Array2::<f64>::zeros((rank, rank));
        for_each_shared_projected_row_chunk(&self.x_design, factor, cache, |rows, xf| {
            let mut weighted = xf.to_owned();
            for (mut row, i) in weighted.rows_mut().into_iter().zip(rows) {
                row *= self.neg_c_xv[i];
            }
            projected += &gam_linalg::faer_ndarray::fast_atb(&xf, &weighted);
        });
        projected
    }

    /// Row energies `e_i = ‖(X F)_i‖²`.
    fn projected_row_energy(&self, factor: &Array2<f64>) -> Array1<f64> {
        assert_eq!(factor.nrows(), self.p);
        let mut energy = Array1::<f64>::zeros(self.x_design.nrows());
        for_each_projected_row_chunk(&self.x_design, factor, |_, xf, start| {
            for (local, row) in xf.rows().into_iter().enumerate() {
                energy[start + local] = row.dot(&row);
            }
        });
        energy
    }
}

// ═══════════════════════════════════════════════════════════════════════════
//  Data structures
// ═══════════════════════════════════════════════════════════════════════════
