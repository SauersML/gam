use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct ConstraintNullspaceCacheKey {
    pub(crate) centersrows: usize,
    pub(crate) centers_cols: usize,
    pub(crate) centers_hash: u64,
    pub(crate) order: ConstraintNullspaceOrderKey,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum ConstraintNullspaceOrderKey {
    Duchon(DuchonNullspaceOrder),
    ThinPlate,
}

#[derive(Default, Clone, Debug)]
pub(crate) struct ConstraintNullspaceCache {
    pub(crate) map: HashMap<ConstraintNullspaceCacheKey, Arc<Array2<f64>>>,
    pub(crate) order: Vec<ConstraintNullspaceCacheKey>,
}

pub(crate) const CONSTRAINT_NULLSPACE_CACHE_MAX_ENTRIES: usize = 32;

impl ConstraintNullspaceCache {
    /// Keep a frame, and drop the oldest where there are too many.
    fn insert(&mut self, key: ConstraintNullspaceCacheKey, frame: Arc<Array2<f64>>) {
        self.map.insert(key, frame);
        self.order.push(key);
        while self.map.len() > CONSTRAINT_NULLSPACE_CACHE_MAX_ENTRIES && !self.order.is_empty() {
            let oldest = self.order.remove(0);
            self.map.remove(&oldest);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct OwnedDataCacheKey {
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    /// [`hash_arrayview2`] of the view's values: the identity of the MATRIX. A
    /// data pointer plus strides named an allocation instead (gam#2515): the
    /// cache outlives the views that feed it, a data matrix freed after one
    /// basis build is routinely reallocated at the same address for the next
    /// same-shaped one, and the hit then handed back the previous matrix's
    /// owned copy as this one's data.
    pub(crate) value_hash: u64,
}

#[derive(Debug)]
pub(crate) struct BasisCacheContext {
    pub(crate) constraint_nullspace: ConstraintNullspaceCache,
    pub(crate) owned_data: gam_runtime::resource::ByteLruCache<OwnedDataCacheKey, Arc<Array2<f64>>>,
}

impl BasisCacheContext {
    pub(crate) fn with_policy(policy: &gam_runtime::resource::ResourcePolicy) -> Self {
        Self {
            constraint_nullspace: ConstraintNullspaceCache::default(),
            owned_data: gam_runtime::resource::ByteLruCache::with_max_entries(
                policy.max_owned_data_cache_bytes,
                gam_runtime::resource::OWNED_DATA_CACHE_MAX_ENTRIES,
            ),
        }
    }
}

impl Default for BasisCacheContext {
    fn default() -> Self {
        Self::with_policy(&gam_runtime::resource::ResourcePolicy::default_library())
    }
}

/// Explicit per-run workspace for reusable basis-construction caches.
///
/// Pass one workspace through repeated basis builds to avoid global mutable state
/// and to keep caching scoped to a caller-controlled lifecycle.
///
/// Owned-data cache entries are byte-limited via the
/// [`gam_runtime::resource::ResourcePolicy`] provided at construction; use
/// [`BasisWorkspace::with_policy`] for large-scale workloads where a single
/// entry can be multiple gigabytes.
#[derive(Debug)]
pub struct BasisWorkspace {
    pub(crate) cache: BasisCacheContext,
    pub(crate) policy: gam_runtime::resource::ResourcePolicy,
}

impl BasisWorkspace {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_policy(policy: gam_runtime::resource::ResourcePolicy) -> Self {
        Self {
            cache: BasisCacheContext::with_policy(&policy),
            policy,
        }
    }

    pub fn default_library() -> Self {
        Self::with_policy(gam_runtime::resource::ResourcePolicy::default_library())
    }

    /// Returns the resource policy this workspace was configured with.
    pub fn policy(&self) -> &gam_runtime::resource::ResourcePolicy {
        &self.policy
    }
}

impl Default for BasisWorkspace {
    fn default() -> Self {
        Self::default_library()
    }
}

pub(crate) fn hash_arrayview2(values: ArrayView2<'_, f64>) -> u64 {
    let mut hasher = DefaultHasher::new();
    values.nrows().hash(&mut hasher);
    values.ncols().hash(&mut hasher);
    for v in values {
        v.to_bits().hash(&mut hasher);
    }
    hasher.finish()
}

pub(crate) fn shared_owned_data_matrix(
    data: ArrayView2<'_, f64>,
    cache: &BasisCacheContext,
) -> Arc<Array2<f64>> {
    let key = OwnedDataCacheKey {
        rows: data.nrows(),
        cols: data.ncols(),
        value_hash: hash_arrayview2(data),
    };
    if let Some(hit) = cache.owned_data.get(&key) {
        return hit;
    }

    let owned = Arc::new(data.to_owned());
    if let Some(hit) = cache.owned_data.get(&key) {
        return hit;
    }

    cache.owned_data.insert(key, owned.clone());
    owned
}

/// Minimal cache-less intern: wraps an `ArrayView2` into an `Arc<Array2<f64>>`.
///
/// Used by derivative-operator builders that don't have a `BasisCacheContext`
/// in scope (e.g. `build_aniso_design_psi_derivatives_shared`). The goal is the
/// same as `shared_owned_data_matrix`: move the owned payload into an `Arc`
/// once so that downstream `StreamingRadialState` copies share it via
/// `Arc::clone` instead of materializing a fresh n×d `Array2<f64>` per axis.
#[inline]
pub(crate) fn shared_owned_data_matrix_from_view(data: ArrayView2<'_, f64>) -> Arc<Array2<f64>> {
    Arc::new(data.to_owned())
}

/// Minimal cache-less intern for knot centers; mirrors
/// `shared_owned_data_matrix_from_view`. Centers are typically k×d with k
/// much smaller than n, but the `Arc::clone` pattern still avoids a k×d
/// copy per axis when the same operator feeds multiple derivative paths.
#[inline]
pub(crate) fn shared_owned_centers_matrix_from_view(
    centers: ArrayView2<'_, f64>,
) -> Arc<Array2<f64>> {
    Arc::new(centers.to_owned())
}

/// Compute the kernel reparameterisation transform `Z = null(P_centers^T)`.
///
/// `Z` is a `(k, k − C(d+r, r))` orthonormal matrix whose columns span the
/// null space of the polynomial side-condition system.  Reparameterising the
/// radial kernel coefficients as `α = Z γ` enforces `P_centers^T α = 0` and
/// reduces the kernel column count from `k` to `k − C(d+r, r)`.
///
/// After this projection the polynomial block `P_data` is appended as separate
/// explicit unpenalized columns (see `build_duchon_basis_designwithworkspace`),
/// so the pre-identifiability total width is always `k` (equal to the center
/// count), regardless of the polynomial null-space dimension.
///
/// This is the step that absorbs the full `C(d+r, r)`-dimensional polynomial
/// null space.  The subsequent `spatial_parametric_constraint_block` step only
/// removes the intercept.
pub(crate) fn kernel_constraint_nullspace(
    centers: ArrayView2<'_, f64>,
    order: DuchonNullspaceOrder,
    cache: &mut BasisCacheContext,
) -> Result<Array2<f64>, BasisError> {
    let centers_centered = mean_centered_centers(centers);
    let centers = centers_centered.view();
    let key = ConstraintNullspaceCacheKey {
        centersrows: centers.nrows(),
        centers_cols: centers.ncols(),
        centers_hash: hash_arrayview2(centers),
        order: ConstraintNullspaceOrderKey::Duchon(order),
    };

    if let Some(hit) = cache.constraint_nullspace.map.get(&key) {
        return Ok((**hit).clone());
    }

    let z = Arc::new(duchon_constraint_nullspace_of_centered(centers, order)?);
    cache.constraint_nullspace.insert(key, z.clone());
    Ok((*z).clone())
}

/// Translation-invariant side-condition frame (#1375, mirroring the #1269 tp
/// fix). `Z = null(P(centers)ᵀ)` is mathematically invariant to subtracting a
/// per-axis constant from `centers` (the polynomial columns `{1, x, …}` and
/// `{1, x − x̄, …}` span the same space, so `P` has the same column space and
/// `P^T` the same null space), but the RRQR pivoting that materialises `Z`
/// drifts under a large coordinate mean — landing on a different orthonormal
/// basis of the SAME null space, which would desync the design `K·Z` from the
/// penalty `ZᵀK_CC Z` across a covariate translation. Subtract the center-cloud
/// per-axis mean so the factorisation is location-standardized; both a raw and
/// an already-centered caller then produce bit-identical `Z`. The mean is a
/// fixed property of the (frozen `UserProvided`) centers, replayed identically
/// at predict.
pub(crate) fn mean_centered_centers(centers: ArrayView2<'_, f64>) -> Array2<f64> {
    let k = centers.nrows();
    let d = centers.ncols();
    let center_mean: Vec<f64> = (0..d)
        .map(|c| centers.column(c).sum() / (k.max(1) as f64))
        .collect();
    let mut centers_centered = centers.to_owned();
    for c in 0..d {
        let mu = center_mean[c];
        centers_centered.column_mut(c).mapv_inplace(|v| v - mu);
    }
    centers_centered
}

/// Refuse centers that the polynomials of `order` use up. The coefficients of the kernel
/// are orthogonal to the polynomials at the centers, so with no more centers than
/// polynomials the spline has no function that bends.
pub(crate) fn ensure_centers_beyond_polynomials(
    centers: ArrayView2<'_, f64>,
    order: DuchonNullspaceOrder,
) -> Result<(), BasisError> {
    let (count, dimension) = centers.dim();
    let polynomials = order.polynomials(dimension);
    if count <= polynomials {
        crate::bail_invalid_basis!(
            "a Duchon spline of {dimension} covariates with the null space {order:?} has \
             {polynomials} polynomials and needs more centers than that, got {count}"
        );
    }
    Ok(())
}

/// Factor `Z = null(P(centers)ᵀ)` for centers that are ALREADY mean-centered.
fn duchon_constraint_nullspace_of_centered(
    centers: ArrayView2<'_, f64>,
    order: DuchonNullspaceOrder,
) -> Result<Array2<f64>, BasisError> {
    ensure_centers_beyond_polynomials(centers, order)?;
    kernel_constraint_nullspace_from_matrix(polynomial_block_from_order(centers, order).view())
}

/// Cache-free canonical Duchon kernel-constraint null space: the SAME
/// mean-center → RRQR construction the cached design path uses.
/// Every consumer of a Duchon `Z` outside the workspace-cached design builder
/// (e.g. the FFI derivative jets, which must be the exact column-for-column
/// derivative of the forward design) must route through this one construction;
/// re-deriving `Z` without the centering lands on a different orthonormal
/// basis of the same null space and silently desyncs the jet's frame from the
/// design's.
pub fn duchon_kernel_constraint_nullspace(
    centers: ArrayView2<'_, f64>,
    order: DuchonNullspaceOrder,
) -> Result<Array2<f64>, BasisError> {
    duchon_constraint_nullspace_of_centered(mean_centered_centers(centers).view(), order)
}

/// The order of the thin plate on `centers` and the frame `Z = null(P(centers)ᵀ)` of its
/// side conditions, where `P` holds the polynomials that order leaves free.
///
/// The order is the one with the most polynomials that the centers determine and that are
/// fewer than the centers ([`ThinPlateOrder`]). It depends on the centers alone, so a
/// saved smooth finds it again.
///
/// Mean-centers the centers before the RRQR, exactly like the Duchon
/// [`kernel_constraint_nullspace`] (#1375). The dense thin-plate builder factors
/// the knot-mean-centered knots (#1269) and freezes its radial reparam `V` in
/// that `Z` frame, while every metadata consumer (the n-free penalty re-key, the
/// ψ / log-κ design and penalty derivatives, the lazy chunked design) calls this
/// function with the RAW frozen centers. Without the centering, a coordinate
/// offset or scale changes the RRQR pivot order, so those consumers land on a
/// rotated orthonormal basis `Z_raw = Z_centered·W` of the same null space and
/// apply the frozen `V` in the wrong frame (`Vᵀ Wᵀ Ω W V ≠ Vᵀ Ω V`).
/// Centering here makes a raw and an already-centered caller agree.
pub(crate) fn thin_plate_side_conditions(
    centers: ArrayView2<'_, f64>,
    cache: &mut BasisCacheContext,
) -> Result<(ThinPlateOrder, Array2<f64>), BasisError> {
    let (k, dimension) = centers.dim();
    let centers_centered = mean_centered_centers(centers);
    let centers = centers_centered.view();
    let key = ConstraintNullspaceCacheKey {
        centersrows: k,
        centers_cols: dimension,
        centers_hash: hash_arrayview2(centers),
        order: ConstraintNullspaceOrderKey::ThinPlate,
    };
    let held = cache.constraint_nullspace.map.get(&key).and_then(|z| {
        // No two orders have equally many polynomials.
        ThinPlateOrder::candidates(dimension)
            .find(|order| order.polynomials() == k - z.ncols())
            .map(|order| (order, (**z).clone()))
    });
    if let Some(held) = held {
        return Ok(held);
    }
    for order in ThinPlateOrder::candidates(dimension).filter(|order| order.polynomials() < k) {
        let (z, rank) =
            rrqr_nullspace_basis(&order.polynomial_block(centers)).map_err(BasisError::LinalgError)?;
        if rank == order.polynomials() {
            cache.constraint_nullspace.insert(key, Arc::new(z.clone()));
            return Ok((order, z));
        }
    }
    crate::bail_invalid_basis!("a thin-plate spline needs at least 2 centers, got {k}")
}

pub(crate) fn matern_identifiability_transform(
    centers: ArrayView2<'_, f64>,
    identifiability: &MaternIdentifiability,
) -> Result<Option<Array2<f64>>, BasisError> {
    let k = centers.nrows();
    match identifiability {
        MaternIdentifiability::None => Ok(None),
        MaternIdentifiability::CenterSumToZero => {
            let q = Array2::<f64>::ones((k, 1));
            Ok(Some(kernel_constraint_nullspace_from_matrix(q.view())?))
        }
        MaternIdentifiability::CenterLinearOrthogonal => {
            let dimension = centers.ncols();
            if k <= dimension + 1 {
                crate::bail_invalid_basis!(
                    "a Matérn smooth of {dimension} covariates without its linear part needs at \
                     least {} centers, got {k}",
                    dimension + 2
                );
            }
            let q = polynomial_block_from_order(centers, DuchonNullspaceOrder::Linear);
            Ok(Some(kernel_constraint_nullspace_from_matrix(q.view())?))
        }
        MaternIdentifiability::FrozenTransform { transform, .. } => {
            if transform.nrows() != k {
                crate::bail_dim_basis!(
                    "frozen Matérn identifiability transform mismatch: centers={k}, transform rows={}",
                    transform.nrows()
                );
            }
            Ok(Some(transform.clone()))
        }
    }
}

/// The penalties of a Matérn smooth, from what its metadata records.
///
/// The metadata keeps the length scale in the units of the data and the centers in the
/// standardized frame, so the scale is converted. At another scale than the design's the
/// penalty would charge functions the design does not hold (#706).
pub fn matern_operator_penalty_triplet_from_metadata(
    metadata: &BasisMetadata,
) -> Result<FilteredPenalties, BasisError> {
    let BasisMetadata::Matern {
        centers,
        length_scale,
        periodic,
        nu,
        include_intercept,
        identifiability_transform,
        aniso_log_scales,
        input_scale,
    } = metadata
    else {
        crate::bail_invalid_basis!("Matérn operator penalties require Matérn metadata");
    };
    matern_operator_penalty_triplet_at_length_scale(
        centers.view(),
        periodic.as_deref(),
        identifiability_transform.as_ref(),
        *nu,
        *include_intercept,
        aniso_log_scales.as_deref(),
        input_scale
            .to_standardized_units(*length_scale)
            .standardized_value(),
    )
}

/// The mass, tension, stiffness and, from ν = 5/2 on, third-order energies of a Matérn smooth
/// at its centers, each normalized and with a strength of its own.
///
/// They stand in place of the kernel norm `β'K_CCβ` of mgcv's `bs="gp"`. With the kernel norm
/// the error for ν = 3/2 was the same (0.0554), and `matern(x, nu=5/2)` on sin(2π·8·x) was
/// flattened (error 0.70), because one strength cannot let a high frequency through (#1074).
///
/// `effective_length_scale` is in the frame of the centers. The builder and the search over
/// the length scale both come here. Which energies there are follows from the smoothness of
/// the kernel and not from its length scale, and `operator_chart_scale` keeps that true in f64.
pub fn matern_operator_penalty_triplet_at_length_scale(
    centers: ArrayView2<'_, f64>,
    periodic: Option<&[Option<f64>]>,
    identifiability_transform: Option<&Array2<f64>>,
    nu: MaternNu,
    include_intercept: bool,
    aniso_log_scales: Option<&[f64]>,
    effective_length_scale: f64,
) -> Result<FilteredPenalties, BasisError> {
    let centers = expand_periodic_centers(&centers.to_owned(), periodic)?;
    filter_penalty_candidates(build_matern_operator_penalty_candidates(
        centers.view(),
        effective_length_scale,
        nu,
        include_intercept,
        identifiability_transform,
        aniso_log_scales,
    )?)
}

/// The penalties of [`matern_operator_penalty_triplet_at_length_scale`] before the empty ones
/// are taken out. `tension` and the third order leave out the decay to the nearest center,
/// which `f64` cannot hold at a short length scale.
pub(crate) fn build_matern_operator_penalty_candidates(
    centers: ArrayView2<'_, f64>,
    length_scale: f64,
    nu: MaternNu,
    include_intercept: bool,
    identifiability_transform: Option<&Array2<f64>>,
    aniso_log_scales: Option<&[f64]>,
) -> Result<Vec<PenaltyCandidate>, BasisError> {
    let ops = build_matern_collocation_operator_matrices(
        centers,
        None,
        length_scale,
        nu,
        include_intercept,
        identifiability_transform.map(|z| z.view()),
        aniso_log_scales,
    )?;
    let gate = DuchonOperatorPenaltySpec::matern_for_smoothness(nu, centers.ncols());
    let on = |dial: &OperatorPenaltySpec| matches!(dial, OperatorPenaltySpec::Active { .. });
    [
        (on(&gate.mass).then_some(&ops.d0), PenaltySource::OperatorMass, 0.0),
        (on(&gate.tension).then_some(&ops.d1), PenaltySource::OperatorTension, ops.decay),
        (on(&gate.stiffness).then_some(&ops.d2), PenaltySource::OperatorStiffness, 0.0),
        (ops.d3.as_ref(), PenaltySource::OperatorThirdOrder, ops.decay),
    ]
    .into_iter()
    .filter_map(|(operator, source, decay)| Some((operator?, source, decay)))
    .map(|(operator, source, decay)| {
        collocation_operator_penalty_candidate(operator, source, decay, "Matérn operator penalty")
    })
    .collect()
}

pub(crate) fn weighted_coefficient_sum_to_zero_transform(
    weights: ArrayView1<'_, f64>,
) -> Result<Array2<f64>, BasisError> {
    let k = weights.len();
    if k < 2 {
        return Err(BasisError::InsufficientColumnsForConstraint { found: k });
    }
    if weights.iter().any(|w| !w.is_finite() || *w < 0.0) {
        crate::bail_invalid_basis!(
            "sphere coefficient constraint weights must be finite and non-negative"
        );
    }
    let norm = weights.iter().map(|w| w * w).sum::<f64>().sqrt();
    if norm <= 0.0 {
        crate::bail_invalid_basis!("sphere coefficient constraint weights cannot all be zero");
    }
    let c = Array2::from_shape_vec((k, 1), weights.iter().map(|w| *w / norm).collect())
        .map_err(|e| BasisError::InvalidInput(format!("invalid sphere constraint weights: {e}")))?;
    let (z, rank) = rrqr_nullspace_basis(&c).map_err(BasisError::LinalgError)?;
    if rank >= k {
        return Err(BasisError::ConstraintNullspaceCollapsed {
            site: "weighted_coefficient_sum_to_zero_transform",
            cross_rank: rank,
            coeff_dim: k,
            cross_frobenius: 1.0,
            gram_spectrum: "not computed (structural rank collapse before Gram eigendecomposition)"
                .to_string(),
        });
    }
    Ok(z)
}

/// Streaming row chunk for dense basis evaluation, or `None` to materialize.
///
/// A basis streams exactly when its would-be dense buffer
/// (`n_rows × n_basis_cols` `f64`) exceeds the process's governed
/// single-materialization ceiling, the same authority
/// `should_use_lazy_spatial_design` consults, so a design that fits real memory
/// is never streamed and one that does not is never materialized (SPEC rules 6
/// and 10). A streamed chunk follows the library's one row-chunk rule,
/// `gam_runtime::resource::byte_balanced_row_chunk`.
pub fn auto_streaming_chunk_size_for_dense(n_rows: usize, n_basis_cols: usize) -> Option<usize> {
    if n_rows == 0 || n_basis_cols == 0 {
        return None;
    }
    let ceiling = gam_runtime::resource::ResourcePolicy::default_library()
        .max_single_materialization_bytes;
    (dense_design_bytes(n_rows, n_basis_cols) > ceiling)
        .then(|| gam_runtime::resource::byte_balanced_row_chunk(n_basis_cols, n_rows))
}
