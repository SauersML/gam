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
    /// [`hash_arrayview2`] of the values. An address would name the memory and not the matrix
    /// (gam#2515): the cache outlives the data, and the next matrix of the same shape often lands
    /// at the same address.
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

/// The caches that the bases of one run share. They live as long as the caller keeps this, and
/// there is no global state.
///
/// The copies of the data are limited in bytes by the [`gam_runtime::resource::ResourcePolicy`]
/// given to [`BasisWorkspace::with_policy`]. A single one can have gigabytes.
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

    /// The policy this workspace was made with.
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

/// The frame `Z = null(P(centers)ᵀ)` of a Duchon spline's side conditions: `k` rows and
/// `k − C(d+r, r)` orthonormal columns.
///
/// With `α = Z γ` the coefficients of the kernel fulfil `P(centers)ᵀ α = 0`. The polynomials follow
/// as columns of their own without a penalty (`DuchonKernel::design`), so the spline has `k`
/// columns, as many as centers, whatever polynomials it leaves free.
/// [`SpatialIdentifiability::transform`] then takes out the intercept alone.
pub(crate) fn kernel_constraint_nullspace(
    centers: ArrayView2<'_, f64>,
    order: DuchonNullspaceOrder,
    cache: &mut BasisCacheContext,
) -> Result<Array2<f64>, BasisError> {
    let centers_centered = from_mean_of(centers, centers);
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

/// `points` from the mean of `centers`, where the polynomials of a spline have their origin.
///
/// Far from zero `1` and `x` are nearly parallel, and a shift of a covariate would then change the
/// side conditions, the design and the fit (#1269, #1375). The centers move with the data and are
/// saved with the smooth, so a prediction finds the same origin.
pub(crate) fn from_mean_of(
    centers: ArrayView2<'_, f64>,
    points: ArrayView2<'_, f64>,
) -> Array2<f64> {
    let mut points = points.to_owned();
    for (mut column, centers) in points.columns_mut().into_iter().zip(centers.columns()) {
        let mean = centers.sum() / centers.len().max(1) as f64;
        column.mapv_inplace(|value| value - mean);
    }
    points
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

/// [`kernel_constraint_nullspace`] without a cache. Whoever needs the `Z` of a design has to take
/// it from here, as the derivatives for Python do. Without the shift to the mean of the centers it
/// would be another basis of the same space, and would not fit the columns of the design.
pub fn duchon_kernel_constraint_nullspace(
    centers: ArrayView2<'_, f64>,
    order: DuchonNullspaceOrder,
) -> Result<Array2<f64>, BasisError> {
    duchon_constraint_nullspace_of_centered(from_mean_of(centers, centers).view(), order)
}

/// The order of the thin plate on `centers` and the frame `Z = null(P(centers)ᵀ)` of its side
/// conditions, where `P` holds the polynomials that order leaves free.
///
/// The order is the one with the most polynomials that the centers determine and that are fewer
/// than the centers ([`ThinPlateOrder`]). It depends on the centers alone, so a saved smooth finds
/// it again.
///
/// The centers are taken from their mean (#1269, #1375). The saved transform `V` of the kernel
/// belongs to that `Z`, and the penalties, the derivatives and the design in chunks come here with
/// the centers as they were saved. A shift or a scale changes the pivots of the QR, which gives
/// another basis `Z·W` of the same space, for which `V` would be wrong.
pub(crate) fn thin_plate_side_conditions(
    centers: ArrayView2<'_, f64>,
    cache: &mut BasisCacheContext,
) -> Result<(ThinPlateOrder, Array2<f64>), BasisError> {
    let (k, dimension) = centers.dim();
    let centers_centered = from_mean_of(centers, centers);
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

/// How large the values are that a Matérn smooth's columns are made of ([`matern_value`]), as a root
/// mean square over the pairs of its centers, and the power of the length scale by which they fall
/// in a long kernel. `None` for another basis.
pub fn matern_value_size(metadata: &BasisMetadata) -> Result<Option<(f64, f64)>, BasisError> {
    let BasisMetadata::Matern {
        centers,
        length_scale,
        periodic,
        nu,
        identifiability_transform,
        aniso_log_scales,
        input_scale,
        ..
    } = metadata
    else {
        return Ok(None);
    };
    let (value, less_one) = matern_value(identifiability_transform.as_ref().map(|z| z.view()));
    let centers = expand_periodic_centers(centers, periodic.as_deref())?;
    let length_scale = input_scale.to_standardized_units(*length_scale).standardized_value();
    let k = centers.nrows();
    let mut squares = 0.0;
    for (row, column) in (0..k).flat_map(|row| (0..k).map(move |column| (row, column))) {
        let r = center_distance(centers.view(), row, column, aniso_log_scales.as_deref());
        squares += value(r, length_scale, *nu)?.powi(2);
    }
    let fall = if less_one { (2.0 * nu.half_integer_value()).min(2.0) } else { 0.0 };
    Ok(Some((squares.sqrt() / k as f64, fall)))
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
    let operators = MaternOperators::new(
        centers.view(),
        effective_length_scale,
        nu,
        include_intercept,
        identifiability_transform,
        aniso_log_scales,
    )?;
    filter_penalty_candidates(operators.candidates()?)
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
