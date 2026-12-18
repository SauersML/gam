use super::*;

/// The smooth on the sphere that `spec` describes, at the latitudes and longitudes in `data`.
pub fn build_spherical_spline_basis(
    data: ArrayView2<'_, f64>,
    spec: &SphericalSplineBasisSpec,
) -> Result<BasisBuildResult, BasisError> {
    validate_sphere_request(data, spec)?;
    match spec.method {
        SphereMethod::Harmonic => build_spherical_harmonic_basis(data, spec),
        SphereMethod::Wahba => build_wahba_basis(data, spec),
    }
}

/// The partial derivatives of one `order` (0, 1 or 2) of the design of
/// [`build_spherical_spline_basis`] in latitude and longitude, per unit of the input and with that
/// design's columns: `(rows, columns, 2^order)`. The binary digits of the last index are the axes,
/// 0 for the latitude.
pub(crate) fn spherical_spline_partials(
    data: ArrayView2<'_, f64>,
    spec: &SphericalSplineBasisSpec,
    order: usize,
) -> Result<Array3<f64>, BasisError> {
    validate_sphere_request(data, spec)?;
    let (degree, wahba) = match spec.method {
        SphereMethod::Harmonic => (spherical_harmonic_degree(data.nrows(), spec)?, None),
        SphereMethod::Wahba => {
            let basis = WahbaBasis::new(sphere_centers(data, spec)?, spec)?;
            let kernel = wahba_kernel_partials(data, basis.centers.view(), spec, order)?;
            (SPHERE_UNPENALIZED_LOW_DEGREE, Some((basis, kernel)))
        }
    };
    let harmonics = spherical_harmonics(data, degree, spec.radians, order);
    let columns = match &wahba {
        Some((basis, _)) => basis.centers.nrows(),
        None => harmonics.len_of(Axis(1)),
    };
    let (transform, gauge) = sphere_chart(spec, columns)?;
    let mut out = Array3::zeros((data.nrows(), transform.ncols(), 1 << order));
    for (part, mut out) in out.axis_iter_mut(Axis(2)).enumerate() {
        let harmonics = harmonics.index_axis(Axis(2), part);
        out.assign(&gauge.restrict_design_owned(match &wahba {
            Some((basis, kernel)) => basis.design(kernel.index_axis(Axis(2), part), harmonics),
            None => harmonics.to_owned(),
        }));
    }
    Ok(out)
}

fn validate_sphere_request(
    data: ArrayView2<'_, f64>,
    spec: &SphericalSplineBasisSpec,
) -> Result<(), BasisError> {
    validate_lat_lon_matrix(data, "a smooth on the sphere", spec.radians)?;
    if !(1..=4).contains(&spec.penalty_order) {
        crate::bail_invalid_basis!(
            "the penalty_order of a smooth on the sphere is 1, 2, 3 or 4, not {}",
            spec.penalty_order
        );
    }
    Ok(())
}

/// The columns of the realized design in those of a method's own basis.
///
/// The collection takes the columns of other terms out of the smooth and keeps the composed
/// transform in the spec, so that a prediction has the columns that were fitted (#1246). Before
/// that every column stays: neither basis has the constant, so none has to go for it.
fn sphere_chart(
    spec: &SphericalSplineBasisSpec,
    columns: usize,
) -> Result<(Array2<f64>, gam_problem::Gauge), BasisError> {
    let transform = match &spec.identifiability {
        SphericalSplineIdentifiability::CenterSumToZero => Array2::<f64>::eye(columns),
        SphericalSplineIdentifiability::FrozenTransform { transform } => {
            if transform.nrows() != columns {
                crate::bail_dim_basis!(
                    "the saved transform of a smooth on the sphere has {} rows for {columns} columns",
                    transform.nrows()
                );
            }
            transform.clone()
        }
    };
    let gauge = gam_problem::Gauge::from_block_transforms(&[transform.clone()]);
    Ok((transform, gauge))
}

fn build_wahba_basis(
    data: ArrayView2<'_, f64>,
    spec: &SphericalSplineBasisSpec,
) -> Result<BasisBuildResult, BasisError> {
    let basis = WahbaBasis::new(sphere_centers(data, spec)?, spec)?;
    let low_degree = |points: ArrayView2<'_, f64>| {
        spherical_harmonics(points, SPHERE_UNPENALIZED_LOW_DEGREE, spec.radians, 0)
            .index_axis_move(Axis(2), 0)
    };
    let kernel = spherical_wahba_kernel_matrix_with_kind(
        data,
        basis.centers.view(),
        spec.penalty_order,
        spec.radians,
        spec.wahba_kernel,
    )?;
    let raw_design = basis.design(kernel.view(), low_degree(data).view());
    let (transform, gauge) = sphere_chart(spec, raw_design.ncols())?;
    let roughness = ConstructiveQuadratic::try_from_dense_psd(
        symmetrize_penalty(&basis.roughness()),
        "Wahba sphere raw roughness",
    )?
    .restricted(&gauge, "Wahba sphere identifiability")?;
    let (_, scale) = normalize_penalty(roughness.dense());
    let mut candidates = vec![PenaltyCandidate {
        matrix: roughness.scaled(1.0 / scale, "normalized Wahba roughness")?,
        source: PenaltySource::Primary,
        normalization_scale: scale,
    }];
    if spec.double_penalty {
        // The ridge measures the functions without roughness by their values at the centers. In
        // coefficients it would depend on the chart.
        let at_centers = gauge.restrict_design(&basis.design(
            basis.center_kernel.view(),
            low_degree(basis.centers.view()).view(),
        ));
        let function_gram = symmetrize_penalty(&fast_ata(&at_centers));
        if let Some(ridge) = function_space_nullspace_shrinkage(roughness.dense(), &function_gram)? {
            let (ridge, scale) = normalize_penalty(&ridge);
            candidates.push(PenaltyCandidate {
                matrix: ConstructiveQuadratic::try_from_dense_psd(
                    ridge,
                    "Wahba sphere null-function ridge",
                )?,
                source: PenaltySource::DoublePenaltyNullspace,
                normalization_scale: scale,
            });
        }
    }
    let design = gauge.restrict_design_owned(raw_design);
    sphere_build_result(design, candidates, spec, basis.centers, None, transform)
}

fn build_spherical_harmonic_basis(
    data: ArrayView2<'_, f64>,
    spec: &SphericalSplineBasisSpec,
) -> Result<BasisBuildResult, BasisError> {
    let degree = spherical_harmonic_degree(data.nrows(), spec)?;
    let design =
        spherical_harmonics(data, degree, spec.radians, 0).index_axis_move(Axis(2), 0);
    let columns = design.ncols();
    let (transform, gauge) = sphere_chart(spec, columns)?;
    // The harmonics of degree `l` are eigenfunctions of the Laplacian on the sphere with one
    // eigenvalue, `l(l+1)`, so this is `‖Δ^{m/2} f‖²`, the same in every rotation of the sphere
    // (#1246). It isn't normalized: the functions are orthonormal, and λ belongs to that norm.
    let eigenvalues: Array1<f64> = (1..=degree)
        .flat_map(|l| {
            let laplacian = l as f64 * (l as f64 + 1.0);
            std::iter::repeat_n(laplacian.powi(spec.penalty_order as i32), 2 * l + 1)
        })
        .collect();
    let mut candidates = vec![PenaltyCandidate {
        matrix: ConstructiveQuadratic::try_from_dense_psd(
            Array2::from_diag(&eigenvalues),
            "spherical-harmonic raw roughness",
        )?
        .restricted(&gauge, "spherical-harmonic identifiability")?,
        source: PenaltySource::Primary,
        normalization_scale: 1.0,
    }];
    if spec.double_penalty {
        // Every column has a roughness, so the second penalty is a ridge on all of them.
        let ridge = ConstructiveQuadratic::try_from_dense_psd(
            Array2::eye(columns),
            "spherical-harmonic raw null ridge",
        )?
        .restricted(&gauge, "spherical-harmonic ridge identifiability")?;
        let (_, scale) = normalize_penalty(ridge.dense());
        candidates.push(PenaltyCandidate {
            matrix: ridge.scaled(1.0 / scale, "normalized spherical-harmonic null ridge")?,
            source: PenaltySource::DoublePenaltyNullspace,
            normalization_scale: scale,
        });
    }
    let design = gauge.restrict_design_owned(design);
    let centers = Array2::zeros((0, 2));
    sphere_build_result(design, candidates, spec, centers, Some(degree), transform)
}

fn sphere_build_result(
    design: Array2<f64>,
    candidates: Vec<PenaltyCandidate>,
    spec: &SphericalSplineBasisSpec,
    centers: Array2<f64>,
    max_degree: Option<usize>,
    transform: Array2<f64>,
) -> Result<BasisBuildResult, BasisError> {
    let penalties = filter_penalty_candidates(candidates)?;
    Ok(BasisBuildResult {
        design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(design)),
        affine_offset: None,
        active_penalties: penalties.active,
        dropped_penalties: penalties.dropped,
        metadata: BasisMetadata::Sphere {
            centers,
            penalty_order: spec.penalty_order,
            method: spec.method,
            max_degree,
            wahba_kernel: spec.wahba_kernel,
            constraint_transform: Some(transform),
        },
    })
}

/// Harmonics up to this degree are in a Wahba basis without a roughness, as the straight lines are
/// in a thin plate.
const SPHERE_UNPENALIZED_LOW_DEGREE: usize = 1;

/// The centers of a Wahba basis.
fn sphere_centers(
    data: ArrayView2<'_, f64>,
    spec: &SphericalSplineBasisSpec,
) -> Result<Array2<f64>, BasisError> {
    let centers = match realized_center_strategy(&spec.center_strategy) {
        CenterStrategy::FarthestPoint { num_centers } => {
            select_spherical_farthest_point_centers(data, *num_centers, spec.radians)?
        }
        _ => select_centers_by_strategy(data, &spec.center_strategy)?,
    };
    if centers.nrows() < 2 {
        return Err(BasisError::InsufficientColumnsForConstraint {
            found: centers.nrows(),
        });
    }
    Ok(centers)
}

/// A kernel basis on the sphere beside the low-degree harmonics `H`. Its functions are
/// `[K Z − H C | H]`, with `K` the kernel to the centers.
struct WahbaBasis {
    centers: Array2<f64>,
    /// `K` at the centers.
    center_kernel: Array2<f64>,
    /// `Z`, all kernel coefficients `c` with `Hᵀc = 0` at the centers. This takes out what `K c`
    /// and `H` have in common.
    kernel_basis: Array2<f64>,
    /// `C`, which makes `K Z − H C` orthogonal to `H` at the centers.
    projection: Array2<f64>,
    /// The columns of `H` that the centers tell apart, among all harmonics of the low degrees.
    /// Centers on one great circle have two of the three.
    harmonics: Vec<usize>,
}

impl WahbaBasis {
    fn new(centers: Array2<f64>, spec: &SphericalSplineBasisSpec) -> Result<Self, BasisError> {
        let center_kernel = spherical_wahba_kernel_matrix_with_kind(
            centers.view(),
            centers.view(),
            spec.penalty_order,
            spec.radians,
            spec.wahba_kernel,
        )?;
        let complete =
            spherical_harmonics(centers.view(), SPHERE_UNPENALIZED_LOW_DEGREE, spec.radians, 0)
                .index_axis_move(Axis(2), 0);
        let selection = rrqr_with_permutation(&complete).map_err(BasisError::LinalgError)?;
        // Never empty: the three harmonics of degree 1 are the coordinates of a unit vector.
        let harmonics = selection.column_permutation[..selection.rank].to_vec();
        let at_centers = complete.select(Axis(1), &harmonics);
        let (kernel_basis, rank) =
            rrqr_nullspace_basis(&at_centers).map_err(BasisError::LinalgError)?;
        if rank != harmonics.len() {
            crate::bail_invalid_basis!(
                "the centers on the sphere tell {} harmonics apart in one factorization and {rank} \
                 in the other",
                harmonics.len()
            );
        }
        let projection = least_squares(&at_centers, &center_kernel.dot(&kernel_basis))?;
        Ok(Self {
            centers,
            center_kernel,
            kernel_basis,
            projection,
            harmonics,
        })
    }

    /// The basis at some points from the kernel and the complete low-degree harmonics there, or
    /// one of its derivatives from the same derivative of both.
    fn design(
        &self,
        kernel: ArrayView2<'_, f64>,
        complete_harmonics: ArrayView2<'_, f64>,
    ) -> Array2<f64> {
        let low = complete_harmonics.select(Axis(1), &self.harmonics);
        // With 200 centers and 100,000 rows this product is most of the build. `fast_ab` gives a
        // large one to the graphics card.
        let mut smooth = fast_ab(&kernel, &self.kernel_basis);
        smooth -= &low.dot(&self.projection);
        let mut out = Array2::<f64>::zeros((kernel.nrows(), smooth.ncols() + low.ncols()));
        out.slice_mut(s![.., ..smooth.ncols()]).assign(&smooth);
        out.slice_mut(s![.., smooth.ncols()..]).assign(&low);
        out
    }

    /// `cᵀKc`, the squared norm of `K c` in the kernel's own space. The harmonics have none.
    fn roughness(&self) -> Array2<f64> {
        let kernel = self
            .kernel_basis
            .t()
            .dot(&self.center_kernel.dot(&self.kernel_basis));
        let smooth = kernel.nrows();
        let width = smooth + self.harmonics.len();
        let mut out = Array2::<f64>::zeros((width, width));
        out.slice_mut(s![..smooth, ..smooth]).assign(&kernel);
        out
    }
}

/// The `C` for which `A C` is closest to `B`, by a QR factorization of `A`. `AᵀA` would square the
/// condition number, which is large for centers close to one great circle.
fn least_squares(a: &Array2<f64>, b: &Array2<f64>) -> Result<Array2<f64>, BasisError> {
    use gam_linalg::faer_ndarray::{FaerArrayView, col_piv_qr_solve_lstsq};

    let shape = (a.ncols(), b.ncols());
    if b.ncols() == 0 {
        return Ok(Array2::zeros(shape));
    }
    let solved =
        col_piv_qr_solve_lstsq(FaerArrayView::new(a).as_ref(), FaerArrayView::new(b).as_ref());
    let out = Array2::from_shape_fn(shape, |(row, column)| solved[(row, column)]);
    if !out.iter().all(|value| value.is_finite()) {
        crate::bail_invalid_basis!(
            "the kernel on the sphere has no finite projection onto the low-degree harmonics"
        );
    }
    Ok(out)
}

/// The Wahba kernel between the rows of `data` and the centers, or its partial derivatives of one
/// `order` in the latitude and the longitude of the row, per unit of the input:
/// `(rows, centers, 2^order)`.
///
/// They go through `u = sin²(γ/2)`: `∂K = K'(u)·∂u` and `∂²K = K''(u)·∂u ∂uᵀ + K'(u)·∂²u`. The
/// same product through `cos γ` is `∞ · 0` in a cusp and has no digits left close to one (#2489),
/// and the centers are rows of the data.
fn wahba_kernel_partials(
    data: ArrayView2<'_, f64>,
    centers: ArrayView2<'_, f64>,
    spec: &SphericalSplineBasisSpec,
    order: usize,
) -> Result<Array3<f64>, BasisError> {
    let (penalty_order, kernel) = (spec.penalty_order, spec.wahba_kernel);
    if order == 0 {
        let radians = spec.radians;
        let values =
            spherical_wahba_kernel_matrix_with_kind(data, centers, penalty_order, radians, kernel)?;
        return Ok(values.insert_axis(Axis(2)));
    }
    let degree = radians_per_unit(spec.radians);
    let unit = degree.powi(order as i32);
    let trig = |point: ArrayView1<'_, f64>| {
        SphereTrig::from_radians(point[0] * degree, point[1] * degree)
    };
    let center_trig: Vec<SphereTrig<f64>> = centers.outer_iter().map(trig).collect();
    let mut out = Array3::<f64>::zeros((data.nrows(), centers.nrows(), 1 << order));
    out.axis_iter_mut(Axis(0))
        .into_par_iter()
        .zip(data.axis_iter(Axis(0)))
        .try_for_each(|(mut row, point)| -> Result<(), BasisError> {
            let point = trig(point);
            for (mut partials, &center) in row.outer_iter_mut().zip(&center_trig) {
                let separation = half_angle_separation_scalar(point, center);
                let at_center = separation.u <= 0.0;
                if order == 1 {
                    // At its center a kernel has a peak, where the slope is zero, or a cusp,
                    // where zero is the one value that prefers no direction.
                    if !at_center {
                        let slope = wahba_sphere_kernel_derivative_dhav_kind(
                            separation,
                            penalty_order,
                            kernel,
                        );
                        let (by_lat, by_lon) = half_angle_partials(point, center);
                        partials[0] = slope * by_lat * unit;
                        partials[1] = slope * by_lon * unit;
                    }
                    continue;
                }
                if at_center
                    && !wahba_sphere_kernel_hessian_exists_at_coincidence(penalty_order, kernel)
                {
                    crate::bail_invalid_basis!(
                        "a smooth on the sphere with penalty_order={penalty_order} has no second \
                         derivative at its centers, and one of the points is a center; take \
                         penalty_order=3 or points beside the centers"
                    );
                }
                let slope =
                    wahba_sphere_kernel_derivative_dhav_kind(separation, penalty_order, kernel);
                let (lat_lat, lat_lon, lon_lon) = half_angle_second_partials(point, center);
                let (bend, by_lat, by_lon) = if at_center {
                    // `K''` can be infinite here, and `∂u` is zero.
                    (0.0, 0.0, 0.0)
                } else {
                    let (by_lat, by_lon) = half_angle_partials(point, center);
                    let bend = wahba_sphere_kernel_second_derivative_dhav_kind(
                        separation,
                        penalty_order,
                        kernel,
                    );
                    (bend, by_lat, by_lon)
                };
                let mixed = bend * by_lat * by_lon + slope * lat_lon;
                partials[0] = (bend * by_lat * by_lat + slope * lat_lat) * unit;
                partials[1] = mixed * unit;
                partials[2] = mixed * unit;
                partials[3] = (bend * by_lon * by_lon + slope * lon_lon) * unit;
            }
            Ok(())
        })?;
    if !out.iter().all(|value| value.is_finite()) {
        crate::bail_invalid_basis!("a derivative of the kernel on the sphere is not finite");
    }
    Ok(out)
}

fn radians_per_unit(radians: bool) -> f64 {
    if radians { 1.0 } else { std::f64::consts::PI / 180.0 }
}

/// The real spherical harmonics of the degrees `1..=max_degree` at the latitudes and longitudes in
/// `data`, or their partial derivatives of one `order`, per unit of the input:
/// `(rows, L(L+2), 2^order)`. They are orthonormal on the sphere.
fn spherical_harmonics(
    data: ArrayView2<'_, f64>,
    max_degree: usize,
    radians: bool,
    order: usize,
) -> Array3<f64> {
    let degree = radians_per_unit(radians);
    let unit = degree.powi(order as i32);
    let (columns, parts) = (max_degree * (max_degree + 2), 1 << order);
    let mut out = Array3::<f64>::zeros((data.nrows(), columns, parts));
    out.as_slice_mut()
        .expect("a new array is contiguous")
        .par_chunks_mut(columns * parts)
        .enumerate()
        .with_min_len(256)
        .for_each_init(
            || HarmonicRow::new(max_degree),
            |harmonics, (row, out)| {
                let lat = (data[[row, 0]] * degree)
                    .clamp(-std::f64::consts::FRAC_PI_2, std::f64::consts::FRAC_PI_2);
                harmonics.move_to(lat, data[[row, 1]] * degree);
                for (partials, column) in out.chunks_exact_mut(parts).zip(harmonics.columns()) {
                    let Harmonic { l, m, norm, turn, quarter } = column;
                    let turns = m as f64;
                    match order {
                        0 => partials[0] = norm * harmonics.legendre(l, m) * turn,
                        1 => {
                            partials[0] = norm * turn * harmonics.slope(l, m) * unit;
                            partials[1] = norm * turns * quarter * harmonics.legendre(l, m) * unit;
                        }
                        _ => {
                            let mixed = norm * turns * quarter * harmonics.slope(l, m) * unit;
                            partials[0] = norm * turn * harmonics.bend(l, m) * unit;
                            partials[1] = mixed;
                            partials[2] = mixed;
                            partials[3] =
                                -norm * turns * turns * turn * harmonics.legendre(l, m) * unit;
                        }
                    }
                }
            },
        );
    out
}

/// One column of the harmonics at one point, `norm · P_lm(sin φ) · turn`. The turn is `sin mψ`,
/// `1` or `cos mψ`, with the derivative `m · quarter` in `ψ`.
struct Harmonic {
    l: usize,
    m: usize,
    norm: f64,
    turn: f64,
    quarter: f64,
}

/// What all harmonics at one point `(φ, ψ)` are made of.
struct HarmonicRow {
    max_degree: usize,
    norms: Vec<f64>,
    /// `P_lm(sin φ)`, with `(−1)^m` as in the recurrence.
    legendre: Vec<f64>,
    sin: [f64; SPHERICAL_HARMONIC_MAX_DEGREE + 1],
    cos: [f64; SPHERICAL_HARMONIC_MAX_DEGREE + 1],
}

impl HarmonicRow {
    fn new(max_degree: usize) -> Self {
        let width = max_degree + 1;
        let mut norms = vec![0.0; width * width];
        for l in 0..width {
            let base = ((2 * l + 1) as f64) / (4.0 * std::f64::consts::PI);
            norms[l * width] = base.sqrt();
            let mut ratio = 1.0_f64;
            for m in 1..=l {
                ratio /= ((l - m + 1) * (l + m)) as f64;
                norms[l * width + m] = std::f64::consts::SQRT_2 * (base * ratio).sqrt();
            }
        }
        Self {
            max_degree,
            norms,
            legendre: vec![0.0; width * width],
            sin: [0.0; SPHERICAL_HARMONIC_MAX_DEGREE + 1],
            cos: [0.0; SPHERICAL_HARMONIC_MAX_DEGREE + 1],
        }
    }

    fn move_to(&mut self, lat: f64, lon: f64) {
        let width = self.max_degree + 1;
        let at = |l: usize, m: usize| l * width + m;
        // `√(1 − sin² φ)` for the cosine would lose digits close to a pole.
        let (x, cos_lat) = lat.sin_cos();
        let p = &mut self.legendre;
        p[at(0, 0)] = 1.0;
        for m in 1..width {
            p[at(m, m)] = -((2 * m - 1) as f64) * cos_lat * p[at(m - 1, m - 1)];
        }
        for m in 0..self.max_degree {
            p[at(m + 1, m)] = ((2 * m + 1) as f64) * x * p[at(m, m)];
        }
        for m in 0..width {
            for l in (m + 2)..width {
                p[at(l, m)] = (((2 * l - 1) as f64) * x * p[at(l - 1, m)]
                    - ((l + m - 1) as f64) * p[at(l - 2, m)])
                    / ((l - m) as f64);
            }
        }
        let (sin, cos) = lon.sin_cos();
        (self.sin[1], self.cos[0], self.cos[1]) = (sin, 1.0, cos);
        for m in 2..width {
            self.sin[m] = 2.0 * cos * self.sin[m - 1] - self.sin[m - 2];
            self.cos[m] = 2.0 * cos * self.cos[m - 1] - self.cos[m - 2];
        }
    }

    /// Each degree `l` has `sin lψ, …, sin ψ, 1, cos ψ, …, cos lψ`.
    fn columns(&self) -> impl Iterator<Item = Harmonic> + '_ {
        (1..=self.max_degree).flat_map(move |l| {
            (0..=2 * l).map(move |place| {
                let m = place.abs_diff(l);
                let (turn, quarter) = match place.cmp(&l) {
                    std::cmp::Ordering::Less => (self.sin[m], self.cos[m]),
                    std::cmp::Ordering::Equal => (1.0, 0.0),
                    std::cmp::Ordering::Greater => (self.cos[m], -self.sin[m]),
                };
                Harmonic { l, m, norm: self.norms[l * (self.max_degree + 1) + m], turn, quarter }
            })
        })
    }

    fn legendre(&self, l: usize, m: usize) -> f64 {
        if m <= l { self.legendre[l * (self.max_degree + 1) + m] } else { 0.0 }
    }

    /// `dP_lm/dφ`. It is written without the division by `cos² φ` of the usual formula, which is
    /// `0/0` at a pole, and `P_{l,−1} = −P_l1/(l(l+1))` is inserted for `m = 0`.
    fn slope(&self, l: usize, m: usize) -> f64 {
        if m == 0 {
            return -self.legendre(l, 1);
        }
        let below = ((l + m) * (l - m + 1)) as f64;
        0.5 * (below * self.legendre(l, m - 1) - self.legendre(l, m + 1))
    }

    /// `d²P_lm/dφ²`, by the same formula once more.
    fn bend(&self, l: usize, m: usize) -> f64 {
        if m == 0 {
            return -self.slope(l, 1);
        }
        let below = ((l + m) * (l - m + 1)) as f64;
        let above = if m < l { self.slope(l, m + 1) } else { 0.0 };
        0.5 * (below * self.slope(l, m - 1) - above)
    }
}

/// Highest degree a harmonic basis can have.
pub(crate) const SPHERICAL_HARMONIC_MAX_DEGREE: usize = 32;

/// The degree a harmonic basis is built with.
fn spherical_harmonic_degree(
    n_rows: usize,
    spec: &SphericalSplineBasisSpec,
) -> Result<usize, BasisError> {
    let degree = spec
        .max_degree
        .unwrap_or_else(|| default_spherical_harmonic_degree(n_rows, spec.penalty_order));
    if !(1..=SPHERICAL_HARMONIC_MAX_DEGREE).contains(&degree) {
        crate::bail_invalid_basis!(
            "the max_degree of a smooth on the sphere is between 1 and \
             {SPHERICAL_HARMONIC_MAX_DEGREE}, not {degree}"
        );
    }
    Ok(degree)
}

/// The degree of the formula's default on a route that never grows its basis: the least one with a
/// quarter as many columns as there are rows, for at most 50 columns, and at least 2. Where the
/// basis grows, [`default_spherical_harmonic_degree`] is its start (#3149).
pub(crate) fn provisioned_spherical_harmonic_degree(n_rows: usize) -> usize {
    let columns = (n_rows as f64 / 4.0).clamp(3.0, 50.0);
    let mut degree = 2;
    while (degree * (degree + 2)) as f64 < columns {
        degree += 1;
    }
    degree
}

/// The degree a harmonic basis starts with when nobody chose one: the least with room for the
/// directions that `n_rows` rows resolve under the penalty. On the sphere its eigenvalues
/// `(l(l+1))^m` grow like those of an order-`m` penalty in the plane. The standard fit makes the
/// basis larger while its evidence asks for it.
pub(crate) fn default_spherical_harmonic_degree(n_rows: usize, penalty_order: usize) -> usize {
    let rank = penalized_resolution_rank(n_rows, 2, penalty_order.max(1));
    (1..=SPHERICAL_HARMONIC_MAX_DEGREE)
        .find(|&l| l * (l + 2) >= rank)
        .unwrap_or(SPHERICAL_HARMONIC_MAX_DEGREE)
}

pub fn build_matern_basis(
    data: ArrayView2<'_, f64>,
    spec: &MaternBasisSpec,
) -> Result<BasisBuildResult, BasisError> {
    let mut workspace = BasisWorkspace::default();
    build_matern_basiswithworkspace(data, spec, &mut workspace)
}

pub fn build_matern_basiswithworkspace(
    data: ArrayView2<'_, f64>,
    spec: &MaternBasisSpec,
    workspace: &mut BasisWorkspace,
) -> Result<BasisBuildResult, BasisError> {
    build_matern_basis_seeded(data, spec, workspace, AnisoSeedMode::AutoSeedFromGeometry, true)
}

/// `k(|A(x − c)|)` for one data row and one center, `A = diag(e^{η_a})` when
/// contrasts `η` are given.
fn matern_row_kernel(
    length_scale: f64,
    nu: MaternNu,
    aniso_log_scales: Option<&[f64]>,
) -> impl Fn(&[f64], &[f64]) -> f64 + Send + Sync + 'static {
    let axis_scales = aniso_log_scales.map(aniso_axis_scales);
    move |x, center| {
        let r = match &axis_scales {
            Some(scales) => stable_euclidean_norm(
                x.iter().zip(center).zip(scales).map(|((x, c), scale)| scale * (x - c)),
            ),
            None => stable_euclidean_norm(x.iter().zip(center).map(|(x, c)| x - c)),
        };
        matern_kernel_from_distance(r, length_scale, nu)
            .expect("validated Matérn inputs should not fail")
    }
}

/// What a Matérn build settles before it evaluates a row. The value build and both
/// ψ-derivative builds take it from here, so their columns agree by construction:
/// the rank reduction (#755) and the periodic copies decide the column count, and
/// the transform and the anisotropy are resolved over the surviving centers.
struct MaternGeometry {
    length_scale: f64,
    /// The surviving centers without their periodic copies, as the metadata keeps them.
    base_centers: Array2<f64>,
    centers: Array2<f64>,
    aniso: Option<Vec<f64>>,
    transform: Option<Array2<f64>>,
}

fn matern_geometry(
    data: ArrayView2<'_, f64>,
    spec: &MaternBasisSpec,
    aniso_seed_mode: AnisoSeedMode,
) -> Result<MaternGeometry, BasisError> {
    let length_scale = spec.length_scale.resolved().ok_or_else(|| {
        BasisError::InvalidInput(
            "Matérn Auto length_scale must be resolved before basis construction".to_string(),
        )
    })?;
    validate_matern_length_scale(length_scale)?;
    let selected_centers = select_centers_by_strategy(data, &spec.center_strategy)?;
    // Drop redundant centers when an over-specified `centers=K` exceeds the
    // Matérn kernel's numerical rank on the data cloud (#755). Reducing the base
    // (pre-periodic-expansion) center set keeps the stored metadata, the
    // periodic replication, the identifiability transform, and the penalty all
    // built from the same full-rank center subset. The contrasts used for the
    // rank Gram come from the selected centers so anisotropy is honored.
    //
    // The reduction depends on the realized kernel rank over *this* data cloud,
    // so it must run exactly once — at the cold (train-time) build that also
    // builds the identifiability transform over the surviving centers. A
    // `FrozenTransform` build replays a fit whose centers (pinned `UserProvided`)
    // and transform were already reduced and frozen mutually consistently; the
    // prediction/replay data cloud is different (and often smaller or degenerate)
    // and re-running RRQR here would prune to a *different* count (e.g. 16→0),
    // leaving a stale N-row transform over a reduced-column basis and a hard
    // "centers vs transform rows" dimension mismatch at predict time (#1090).
    // When frozen, keep the pinned centers verbatim.
    let base_centers = if matches!(
        spec.identifiability,
        MaternIdentifiability::FrozenTransform { .. }
    ) {
        selected_centers
    } else {
        matern_realized_centers(
            data,
            &selected_centers,
            length_scale,
            spec.nu,
            aniso_seed_mode,
            spec.aniso_log_scales.as_deref(),
        )?
    };
    let centers = expand_periodic_centers(&base_centers, spec.periodic.as_deref())?;
    // Resolve the anisotropy contrasts for the forward design (see
    // `resolve_matern_forward_aniso` / [`AnisoSeedMode`]): `Literal` honors an
    // explicit all-zero η as the isotropic metric (#1042), while
    // `AutoSeedFromGeometry` (the default for internal/fit builds) seeds η from
    // the knot cloud — the κ-optimizer's seeding sentinel.
    let aniso = resolve_matern_forward_aniso(
        aniso_seed_mode,
        centers.view(),
        spec.aniso_log_scales.as_deref(),
    );
    let transform = matern_identifiability_transform(centers.view(), &spec.identifiability)?;
    Ok(MaternGeometry {
        length_scale,
        base_centers,
        centers,
        aniso,
        transform,
    })
}

/// The penalties cost O(d²k³) and never touch the design or the metadata: a caller that reads
/// only those passes `realize_penalties = false` and gets empty penalty lists.
pub(crate) fn build_matern_basis_seeded(
    data: ArrayView2<'_, f64>,
    spec: &MaternBasisSpec,
    workspace: &mut BasisWorkspace,
    aniso_seed_mode: AnisoSeedMode,
    realize_penalties: bool,
) -> Result<BasisBuildResult, BasisError> {
    let MaternGeometry {
        length_scale,
        base_centers,
        centers,
        aniso,
        transform: z_opt,
    } = matern_geometry(data, spec, aniso_seed_mode)?;
    let identifiability_transform = z_opt.clone();
    let design_cols =
        z_opt.as_ref().map_or(centers.nrows(), Array2::ncols) + usize::from(spec.include_intercept);
    let dense_bytes = dense_design_bytes(data.nrows(), design_cols);
    if data.ncols() == 0 || centers.nrows() == 0 {
        crate::bail_invalid_basis!(
            "Matérn basis requires at least one covariate dimension and one center"
        );
    }
    if data.iter().chain(centers.iter()).any(|value| !value.is_finite()) {
        crate::bail_invalid_basis!("Matérn basis requires finite data and center values");
    }
    if let Some(eta) = aniso.as_ref() {
        if eta.len() != data.ncols() {
            crate::bail_dim_basis!(
                "aniso_log_scales length {} does not match data dimension {}",
                eta.len(),
                data.ncols()
            );
        }
        if eta.iter().any(|value| !value.is_finite()) {
            crate::bail_invalid_basis!("aniso_log_scales must contain finite values");
        }
    }
    let kernel = matern_row_kernel(length_scale, spec.nu, aniso.as_deref());
    let operator = ChunkedKernelDesignOperator::new(
        shared_owned_data_matrix(data, &workspace.cache),
        Arc::new(centers.clone()),
        kernel,
        z_opt
            .as_ref()
            .map(|z| Arc::new(gam_problem::Gauge::from_block_transforms(&[z.clone()]))),
        spec.include_intercept
            .then(|| Arc::new(Array2::<f64>::ones((data.nrows(), 1)))),
        workspace.policy().material_policy(),
    )
    .map_err(BasisError::InvalidInput)?;
    let design = if should_use_lazy_spatial_design(data.nrows(), design_cols, workspace.policy()) {
        // log::debug! — deliberate memory-saving choice, not an anomaly.
        log::debug!(
            "Matérn basis switching to lazy chunked design: n={} p={} ({:.1} MiB dense)",
            data.nrows(),
            design_cols,
            dense_bytes as f64 / (1024.0 * 1024.0),
        );
        gam_linalg::matrix::DenseDesignMatrix::from(Arc::new(operator))
    } else {
        gam_linalg::matrix::DenseDesignMatrix::from(operator.to_dense())
    };
    let design = DesignMatrix::Dense(design);
    let metadata = BasisMetadata::Matern {
        centers: base_centers,
        // `input_scale: ONE` below; see the Duchon builder in
        // `duchon_thinplate.rs` for why that makes this original units.
        length_scale: crate::OriginalUnits::new(length_scale),
        periodic: spec.periodic.clone(),
        nu: spec.nu,
        include_intercept: spec.include_intercept,
        identifiability_transform,
        input_scale: crate::IsotropicScale::ONE,
        aniso_log_scales: aniso,
    };
    let penalties = if realize_penalties {
        matern_operator_penalty_triplet_from_metadata(&metadata)?
    } else {
        FilteredPenalties { active: Vec::new(), dropped: Vec::new() }
    };
    Ok(BasisBuildResult {
        design,
        affine_offset: None,
        active_penalties: penalties.active,
        dropped_penalties: penalties.dropped,
        metadata,
    })
}

#[inline(always)]
pub(crate) fn eval_polywith_derivatives(coeffs: &[f64], a: f64) -> (f64, f64, f64) {
    let mut p = 0.0;
    let mut p1 = 0.0;
    let mut p2 = 0.0;
    for (i, &c) in coeffs.iter().enumerate() {
        p += c * a.powi(i as i32);
        if i >= 1 {
            p1 += (i as f64) * c * a.powi((i - 1) as i32);
        }
        if i >= 2 {
            p2 += (i as f64) * ((i - 1) as f64) * c * a.powi((i - 2) as i32);
        }
    }
    (p, p1, p2)
}

#[inline(always)]
pub(crate) fn maternvalue_psi_triplet(
    r: f64,
    length_scale: f64,
    nu: MaternNu,
) -> Result<(f64, f64, f64), BasisError> {
    // `φ(r) = P(a)·e^{−a}` with `a = s·r` and `s = √(2ν)·κ`, differentiated in `ψ = ln κ`.
    validate_matern_inputs(r, length_scale)?;

    let kappa = 1.0 / length_scale;
    let (s, p): (f64, &[f64]) = match nu {
        MaternNu::Half => (kappa, &[1.0]),
        MaternNu::ThreeHalves => (3.0_f64.sqrt() * kappa, &[1.0, 1.0]),
        MaternNu::FiveHalves => (5.0_f64.sqrt() * kappa, &[1.0, 1.0, 1.0 / 3.0]),
        MaternNu::SevenHalves => (7.0_f64.sqrt() * kappa, &[1.0, 1.0, 2.0 / 5.0, 1.0 / 15.0]),
        MaternNu::NineHalves => (
            9.0_f64.sqrt() * kappa,
            &[1.0, 1.0, 3.0 / 7.0, 2.0 / 21.0, 1.0 / 105.0],
        ),
    };
    let a = s * r;
    Ok(exp_poly_scaled_power_psi_triplet(s, a, p, 1.0, 0, 0.0))
}

/// `y(ψ) = scalar·s(ψ)^m·e^{−a}·P(a)` with its first two derivatives in `ψ = ln κ`. Here
/// `a = s·r`, so `ds/dψ = s` and `da/dψ = a`:
///   y'   = scalar·s^m e^{−a}[mP + a(P' − P)],
///   y''  = scalar·s^m e^{−a}[m²P + (2m+1)a(P' − P) + a²(P'' − 2P' + P)].
///
/// Half of the exponential is multiplied before the polynomial and half behind it, so a result
/// is zero only when it is too small for `f64` itself. A cutoff on `a` would take away the
/// derivatives of a kernel value that is still there. All three are multiplied by `exp(decay)`,
/// a constant here ([`nearest_decay`]).
#[inline(always)]
pub(crate) fn exp_poly_scaled_power_psi_triplet(
    s: f64,
    a: f64,
    coeffs: &[f64],
    scalar: f64,
    power: i32,
    decay: f64,
) -> (f64, f64, f64) {
    let half = (0.5 * (decay - a)).exp();
    if half == 0.0 {
        // The polynomial can be infinite here.
        return (0.0, 0.0, 0.0);
    }
    let (p0, p1, p2) = eval_polywith_derivatives(coeffs, a);
    let d = p1 - p0;
    let m = f64::from(power);
    let scale = scalar * s.powi(power) * half;
    (
        scale * p0 * half,
        scale * (m * p0 + a * d) * half,
        scale * (m * m * p0 + (2.0 * m + 1.0) * a * d + a * a * (p2 - 2.0 * p1 + p0)) * half,
    )
}

/// Third-order radial scalars of a Matérn kernel that admits the third-order
/// operator, with their ψ-derivatives at fixed `r` (ψ = log κ):
///   t(r)  = (φ''(r) − φ'(r)/r)/r² = s⁴e^{−a}T(a),
///   t'(r) = s⁵e^{−a}(T' − T)(a),
/// returned as `((t, t_ψ, t_ψψ), (t', t'_ψ, t'_ψψ))`, each times `exp(decay)`, or `None` for a
/// kernel without the operator.
pub(crate) fn matern_third_order_psi_scalars(
    r: f64,
    length_scale: f64,
    nu: MaternNu,
    decay: f64,
) -> Option<((f64, f64, f64), (f64, f64, f64))> {
    let kappa = 1.0 / length_scale;
    let (s, t_poly, t_r_poly): (f64, &[f64], &[f64]) = match nu {
        MaternNu::Half | MaternNu::ThreeHalves => return None,
        MaternNu::FiveHalves => (5.0_f64.sqrt() * kappa, &[1.0 / 3.0], &[-1.0 / 3.0]),
        MaternNu::SevenHalves => (
            7.0_f64.sqrt() * kappa,
            &[1.0 / 15.0, 1.0 / 15.0],
            &[0.0, -1.0 / 15.0],
        ),
        MaternNu::NineHalves => (
            3.0 * kappa,
            &[1.0 / 35.0, 1.0 / 35.0, 1.0 / 105.0],
            &[0.0, -1.0 / 105.0, -1.0 / 105.0],
        ),
    };
    let a = s * r;
    Some((
        exp_poly_scaled_power_psi_triplet(s, a, t_poly, 1.0, 4, decay),
        exp_poly_scaled_power_psi_triplet(s, a, t_r_poly, 1.0, 5, decay),
    ))
}

/// `s = √(2ν)/ℓ` and the coefficients of `Q` in `φ'(r)/r = −s²·e^{−a}·Q(a)`, `a = s·r`. For
/// ν = 1/2 it is `φ'(r)/r = −(s/r)·e^{−a}`.
fn matern_ratio_polynomial(length_scale: f64, nu: MaternNu) -> (f64, &'static [f64]) {
    let kappa = 1.0 / length_scale;
    match nu {
        MaternNu::Half => (kappa, &[1.0]),
        MaternNu::ThreeHalves => (3.0_f64.sqrt() * kappa, &[1.0]),
        MaternNu::FiveHalves => (5.0_f64.sqrt() * kappa, &[1.0 / 3.0, 1.0 / 3.0]),
        MaternNu::SevenHalves => (7.0_f64.sqrt() * kappa, &[1.0 / 5.0, 1.0 / 5.0, 1.0 / 15.0]),
        MaternNu::NineHalves => (
            9.0_f64.sqrt() * kappa,
            &[1.0 / 7.0, 1.0 / 7.0, 2.0 / 35.0, 1.0 / 105.0],
        ),
    }
}

/// `φ'(r)/r` and its first two derivatives in `ψ = ln κ` at a fixed `r`, each times `exp(decay)`.
/// For ν = 1/2 or a `decay` other than zero, `r` must be positive.
fn matern_ratio_psi_triplet(
    r: f64,
    length_scale: f64,
    nu: MaternNu,
    decay: f64,
) -> (f64, f64, f64) {
    let (s, q) = matern_ratio_polynomial(length_scale, nu);
    let (scalar, power) = if matches!(nu, MaternNu::Half) { (-1.0 / r, 1) } else { (-1.0, 2) };
    exp_poly_scaled_power_psi_triplet(s, s * r, q, scalar, power, decay)
}

#[inline(always)]
pub(crate) fn matern_operator_psi_triplet(
    r: f64,
    length_scale: f64,
    nu: MaternNu,
    dimension: usize,
) -> Result<
    (
        f64, // phi
        f64, // phi_psi
        f64, // phi_psi_psi
        f64, // phi_r_over_r
        f64, // derivative of phi_r_over_r with respect to psi
        f64, // second derivative of phi_r_over_r with respect to psi
        f64, // lap
        f64, // lap_psi
        f64, // lap_psi_psi
    ),
    BasisError,
> {
    // Operator-level analytic identities used by Thread-1 penalties:
    //   D0 uses phi,
    //   D1 uses phi'(r)/r,
    //   D2 uses full Hessian rows:
    //       ∂²φ/∂x_b∂x_c = δ_bc w_b q + (w_b h_b)(w_c h_c)t.
    //
    // For each half-integer nu, we use closed forms:
    //   phi''(r)      = s^2 * e^{-a} * R_nu(a),
    //   phi'(r)/r     = -s^2 * e^{-a} * Q_nu(a),  (nu>=3/2),
    // where Q_nu, R_nu are low-degree polynomials.
    // `matern_ratio_polynomial` and the `rr` arrays below are the literal
    // coefficients of Q_nu(a) and R_nu(a), including the normalization factors
    // such as 1/3, 1/15, and 1/105.
    //
    // Then psi-derivatives are obtained exactly through
    // exp_poly_scaled_power_psi_triplet.
    let (phi, phi_psi, phi_psi_psi) = maternvalue_psi_triplet(r, length_scale, nu)?;
    let d = dimension as f64;
    let (s, _) = matern_ratio_polynomial(length_scale, nu);
    let rr: &[f64] = match nu {
        MaternNu::Half => &[1.0],
        MaternNu::ThreeHalves => &[-1.0, 1.0],
        MaternNu::FiveHalves => &[-1.0 / 3.0, -1.0 / 3.0, 1.0 / 3.0],
        MaternNu::SevenHalves => &[-1.0 / 5.0, -1.0 / 5.0, 0.0, 1.0 / 15.0],
        MaternNu::NineHalves => &[
            -1.0 / 7.0,
            -1.0 / 7.0,
            -1.0 / 35.0,
            2.0 / 105.0,
            1.0 / 105.0,
        ],
    };
    let a = s * r;
    let (phi_rr, phi_rr_psi, phi_rr_psi_psi) =
        exp_poly_scaled_power_psi_triplet(s, a, rr, 1.0, 2, 0.0);

    // nu=1/2: phi'(r)/r = -(s/r)·e^{-a} diverges at a center collision. The
    // value path (`build_matern_collocation_operator_matrices`) defines it
    // there by the exact 1-D convention phi'/r = 0 (the 1-D Laplacian is
    // phi'' alone) and refuses d > 1, so the ψ-derivatives follow that same
    // convention instead of evaluating the divergent ratio at a floored r.
    let (ratio, ratio_psi, ratio_psi_psi) = if matches!(nu, MaternNu::Half) && r == 0.0 {
        if dimension > 1 {
            crate::bail_invalid_basis!(
                "Matérn nu=1/2 has singular Laplacian at center collisions for d>1; choose nu>=3/2 or avoid collocation at centers"
            );
        }
        (0.0, 0.0, 0.0)
    } else {
        matern_ratio_psi_triplet(r, length_scale, nu, 0.0)
    };

    let lap = phi_rr + (d - 1.0) * ratio;
    let lap_psi = phi_rr_psi + (d - 1.0) * ratio_psi;
    let lap_psi_psi = phi_rr_psi_psi + (d - 1.0) * ratio_psi_psi;

    if !phi.is_finite()
        || !phi_psi.is_finite()
        || !phi_psi_psi.is_finite()
        || !ratio.is_finite()
        || !ratio_psi.is_finite()
        || !ratio_psi_psi.is_finite()
        || !lap.is_finite()
        || !lap_psi.is_finite()
        || !lap_psi_psi.is_finite()
    {
        crate::bail_invalid_basis!(
            "non-finite Matérn psi-derivative operator values at r={r}, length_scale={length_scale}, nu={nu:?}"
        );
    }
    Ok((
        phi,
        phi_psi,
        phi_psi_psi,
        ratio,
        ratio_psi,
        ratio_psi_psi,
        lap,
        lap_psi,
        lap_psi_psi,
    ))
}

pub(crate) fn gram_and_psi_derivatives_from_operator(
    d: &Array2<f64>,
    d_psi: &Array2<f64>,
    d_psi_psi: &Array2<f64>,
) -> (Array2<f64>, Array2<f64>, Array2<f64>) {
    //   S = DᵀD,  S' = DᵀD' + (DᵀD')ᵀ,  S'' = P + Pᵀ with P = DᵀD'' + D'ᵀD'.
    let first = fast_atb(d, d_psi);
    let second = fast_atb(d, d_psi_psi) + fast_ata(d_psi);
    (fast_ata(d), &first + &first.t(), &second + &second.t())
}

/// `∂²(S/‖S‖_F)/∂ψ_a∂ψ_b` from the raw penalty `S` and its raw derivatives.
///
/// With `c = ‖S‖_F`, `u = S/c`, `u_a = S_a/c`, `u_b = S_b/c` and `u_ab = S_ab/c`:
///
///   u_ab − ⟨u,u_a⟩·u_b − ⟨u,u_b⟩·u_a + (3⟨u,u_a⟩⟨u,u_b⟩ − ⟨u_a,u_b⟩ − ⟨u,u_ab⟩)·u.
///
/// Only ratios to `c` enter. The Gram of a derivative operator decays like
/// `exp(−2κr)`, and the powers of `c` in the expanded quotient rule leave the range of
/// `f64` long before `S` does. An exactly zero penalty has no direction to follow.
pub(crate) fn normalize_penalty_cross_psi_derivative(
    s: &Array2<f64>,
    s_a: &Array2<f64>,
    s_b: &Array2<f64>,
    s_ab: &Array2<f64>,
) -> Array2<f64> {
    let c = stable_euclidean_norm(s.iter().copied());
    if c == 0.0 {
        return Array2::<f64>::zeros(s.raw_dim());
    }
    let [u, u_a, u_b, u_ab] = [s, s_a, s_b, s_ab].map(|m| m.mapv(|v| v / c));
    let (along_a, along_b) = ((&u * &u_a).sum(), (&u * &u_b).sum());
    let along = 3.0 * along_a * along_b - (&u_a * &u_b).sum() - (&u * &u_ab).sum();
    u_ab - u_b * along_a - u_a * along_b + u * along
}

/// The Frobenius-normalized penalty `S/c`, its first and second ψ-derivative, and `c`.
///
/// The value follows [`normalize_penalty`], so an exactly zero penalty keeps scale 1. Its
/// derivatives are zero.
pub(crate) fn normalize_penaltywith_psi_derivatives(
    s: &Array2<f64>,
    s_psi: &Array2<f64>,
    s_psi_psi: &Array2<f64>,
) -> (Array2<f64>, Array2<f64>, Array2<f64>, f64) {
    let (u, c) = normalize_penalty(s);
    if u.iter().all(|&v| v == 0.0) {
        let zero = Array2::<f64>::zeros(s.raw_dim());
        return (u, zero.clone(), zero, c);
    }
    let u_psi = s_psi.mapv(|v| v / c);
    let along = (&u * &u_psi).sum();
    let first = u_psi - &u * along;
    let second = normalize_penalty_cross_psi_derivative(s, s_psi, s_psi, s_psi_psi);
    (u, first, second, c)
}

pub fn build_matern_operator_penalty_psi_derivatives(
    centers: ArrayView2<'_, f64>,
    length_scale: f64,
    nu: MaternNu,
    include_intercept: bool,
    z_opt: Option<&Array2<f64>>,
    aniso_log_scales: Option<&[f64]>,
) -> Result<(Vec<PenaltyPsiDerivative>, Vec<PenaltyPsiDerivative>), BasisError> {
    let (p, d) = centers.dim();
    if d == 0 {
        crate::bail_invalid_basis!("a Matérn smooth needs at least one covariate");
    }
    let metric_weights = aniso_log_scales
        .map(centered_aniso_metric_weights)
        .unwrap_or_else(|| vec![1.0; d]);
    let decay = nearest_decay(centers, aniso_log_scales, length_scale, nu);

    // The operators of order 0, 1 and 2 have 1, `d` and `d²` rows a center. Each row holds the
    // operator and its first and second ψ-derivative side by side.
    let [mut mass, mut tension, mut stiffness] =
        [1, d, d * d].map(|rows| Array2::<f64>::zeros((p * rows, 3 * p)));
    mass.axis_chunks_iter_mut(Axis(0), 1)
        .into_par_iter()
        .zip(tension.axis_chunks_iter_mut(Axis(0), d))
        .zip(stiffness.axis_chunks_iter_mut(Axis(0), d * d))
        .enumerate()
        .try_for_each(|(k, ((mut mass, mut tension), mut stiffness))| -> Result<(), BasisError> {
            for j in 0..p {
                let r = center_distance(centers, k, j, aniso_log_scales);
                let (phi, phi_psi, phi_psi_psi, q, q_psi, q_psi_psi, _, lap_psi, lap_psi_psi) =
                    matern_operator_psi_triplet(r, length_scale, nu, d)?;
                let (_, _, t, _, _) =
                    matern_aniso_extended_radial_scalars(r, length_scale, nu, 0.0)?;
                // `t = (Δφ − d·q)/r²`, and `r` stays where it is as ψ moves. At a coincidence the
                // displacements that `t` is multiplied with are zero.
                let mixed = |lap: f64, q: f64| if r == 0.0 { 0.0 } else { (lap - d as f64 * q) / (r * r) };
                // Zero at a coincidence, and without the decay that all other entries share.
                let slope = if r > 0.0 {
                    matern_ratio_psi_triplet(r, length_scale, nu, decay)
                } else {
                    (0.0, 0.0, 0.0)
                };
                let sides = [
                    (phi, slope.0, q, t),
                    (phi_psi, slope.1, q_psi, mixed(lap_psi, q_psi)),
                    (phi_psi_psi, slope.2, q_psi_psi, mixed(lap_psi_psi, q_psi_psi)),
                ];
                for (side, (value, slope, q, t)) in sides.into_iter().enumerate() {
                    let column = side * p + j;
                    mass[[0, column]] = value;
                    for b in 0..d {
                        let h_b = centers[[k, b]] - centers[[j, b]];
                        let w_b = metric_weights[b];
                        tension[[b, column]] = slope * w_b * h_b;
                        for c in 0..d {
                            let h_c = centers[[k, c]] - centers[[j, c]];
                            let w_c = metric_weights[c];
                            stiffness[[b * d + c, column]] =
                                hessian_operator_entry(q, t, h_b, h_c, w_b, w_c, b, c);
                        }
                    }
                }
            }
            Ok(())
        })?;

    // `Zᵀ(DᵀD)Z = (DZ)ᵀ(DZ)`, and `Z` does not move with ψ.
    let coefficient_gauge = z_opt.map(|z| gam_problem::Gauge::from_block_transforms(&[z.clone()]));
    let kernel_cols = z_opt.map_or(p, |z| z.ncols());
    let in_chart = |rows: &Array2<f64>, side: usize, intercept: f64| -> Array2<f64> {
        let raw = rows.slice(s![.., side * p..(side + 1) * p]);
        let kernel = match &coefficient_gauge {
            Some(gauge) => gauge.restrict_design(&raw),
            None => raw.to_owned(),
        };
        if !include_intercept {
            return kernel;
        }
        let mut padded = Array2::<f64>::from_elem((kernel.nrows(), kernel_cols + 1), intercept);
        padded.slice_mut(s![.., ..kernel_cols]).assign(&kernel);
        padded
    };

    // The operators of the forward builder, in its order (`build_matern_operator_penalty_candidates`).
    let gate = DuchonOperatorPenaltySpec::matern_for_smoothness(nu, d);
    let mut operators = Vec::with_capacity(4);
    for (dial, rows, intercept) in
        [(gate.mass, mass, 1.0), (gate.tension, tension, 0.0), (gate.stiffness, stiffness, 0.0)]
    {
        if matches!(dial, OperatorPenaltySpec::Active { .. }) {
            operators.push([(0, intercept), (1, 0.0), (2, 0.0)].map(|(side, end)| in_chart(&rows, side, end)));
        }
    }
    if nu.admits_third_order_operator() {
        let radial = |_: usize, r: f64| -> Result<[(f64, f64); 3], BasisError> {
            let ((t, t_psi, t_psi_psi), (t_r, t_r_psi, t_r_psi_psi)) =
                matern_third_order_psi_scalars(r, length_scale, nu, decay).ok_or_else(|| {
                    BasisError::InvalidInput(format!(
                        "Matérn nu={nu:?} admits no third-order operator"
                    ))
                })?;
            Ok([(t, t_r), (t_psi, t_r_psi), (t_psi_psi, t_r_psi_psi)])
        };
        let columns = kernel_cols + usize::from(include_intercept);
        let mut rows = Array2::<f64>::zeros((0, 3 * columns));
        third_order_operator_blocks(centers, aniso_log_scales, radial, |block| {
            let kept = rows.nrows();
            let mut stacked = Array2::<f64>::zeros((kept + block.nrows(), 3 * columns));
            stacked.slice_mut(s![..kept, ..]).assign(&rows);
            for side in 0..3 {
                stacked
                    .slice_mut(s![kept.., side * columns..(side + 1) * columns])
                    .assign(&in_chart(&block, side, 0.0));
            }
            // The operator has `C(d+2, 3)` rows a center. The triangle of its QR factorization
            // stands for all rows it has had so far: every product of two sides is the same.
            rows = if stacked.nrows() > 12 * columns { householder_r(stacked) } else { stacked };
        })?;
        operators.push([0, 1, 2].map(|side| {
            rows.slice(s![.., side * columns..(side + 1) * columns]).to_owned()
        }));
    }

    let mut first = Vec::with_capacity(operators.len());
    let mut second = Vec::with_capacity(operators.len());
    for [operator, slope, bend] in operators {
        // An operator that is zero throughout makes no penalty (`filter_penalty_candidates`).
        let Some(operator) = NormalizedOperator::new(&operator) else { continue };
        let slope = operator.slope(slope);
        second.push(operator.second(&slope, &slope, bend));
        first.push(operator.derivative(&slope));
    }
    Ok((first, second))
}

pub(crate) struct DuchonRawPenaltyPsiDerivativeBlocks {
    pub(crate) d0: Array2<f64>,
    pub(crate) d1: Array2<f64>,
    pub(crate) d2: Array2<f64>,
    pub(crate) d0_psi: Array2<f64>,
    pub(crate) d1_psi: Array2<f64>,
    pub(crate) d2_psi: Array2<f64>,
    pub(crate) d0_psi_psi: Array2<f64>,
    pub(crate) d1_psi_psi: Array2<f64>,
    pub(crate) d2_psi_psi: Array2<f64>,
}

impl DuchonRawPenaltyPsiDerivativeBlocks {
    pub(crate) fn zeros(p: usize, d: usize, cols: usize) -> Self {
        Self {
            d0: Array2::<f64>::zeros((p, cols)),
            d1: Array2::<f64>::zeros((p * d, cols)),
            d2: Array2::<f64>::zeros((p * d * d, cols)),
            d0_psi: Array2::<f64>::zeros((p, cols)),
            d1_psi: Array2::<f64>::zeros((p * d, cols)),
            d2_psi: Array2::<f64>::zeros((p * d * d, cols)),
            d0_psi_psi: Array2::<f64>::zeros((p, cols)),
            d1_psi_psi: Array2::<f64>::zeros((p * d, cols)),
            d2_psi_psi: Array2::<f64>::zeros((p * d * d, cols)),
        }
    }

    pub(crate) fn add_assign(&mut self, rhs: &Self) {
        self.d0 += &rhs.d0;
        self.d1 += &rhs.d1;
        self.d2 += &rhs.d2;
        self.d0_psi += &rhs.d0_psi;
        self.d1_psi += &rhs.d1_psi;
        self.d2_psi += &rhs.d2_psi;
        self.d0_psi_psi += &rhs.d0_psi_psi;
        self.d1_psi_psi += &rhs.d1_psi_psi;
        self.d2_psi_psi += &rhs.d2_psi_psi;
    }
}

pub fn build_duchon_operator_penalty_psi_derivatives(
    collocation_points: ArrayView2<'_, f64>,
    centers: ArrayView2<'_, f64>,
    spec: &DuchonBasisSpec,
    identifiability_transform: Option<&Array2<f64>>,
    workspace: &mut BasisWorkspace,
) -> Result<(Vec<PenaltySource>, Vec<Array2<f64>>, Vec<Array2<f64>>), BasisError> {
    let mut per_direction = build_duchon_operator_penalty_psi_derivatives_in_directions(
        collocation_points,
        centers,
        spec,
        identifiability_transform,
        workspace,
        &[DuchonPsiDirection::Global],
    )?;
    Ok(per_direction.remove(0))
}

/// The operator-collocation penalty ψ-derivatives, one bundle per requested
/// [`DuchonPsiDirection`] — and the per-axis bundles are the isotropic one
/// scaled, because the operator penalties DO NOT DEPEND ON η (gam#2735).
///
/// That is a property of the value side, stated in
/// `duchon_operator_penalty_candidates`' own doc: *"The operators use the
/// ISOTROPIC metric (`aniso = None`) … Keeping these low-order stabilizers
/// isotropic makes their `η`-gradient identically zero, so the REML anisotropy
/// optimization stays consistent without per-axis operator derivatives."* The
/// anisotropy lives entirely in the curvature (`Primary`) RKHS Gram, which is
/// the native half.
///
/// So with `κ = exp(mean ψ)` and `∂η_b/∂ψ_a` contributing nothing,
///
/// ```text
///     ∂S/∂ψ_a = (1/d) ∂S/∂log κ          ∂²S/∂ψ_a² = (1/d²) ∂²S/∂log κ²
/// ```
///
/// and `Σ_a ∂S/∂ψ_a = ∂S/∂log κ` still holds. Normalization does not disturb
/// this: the normalized first derivative is linear in the raw first and the
/// normalized second is (first-order linear in the raw second, quadratic in the
/// raw first), so the same `(1/d, 1/d²)` scaling passes through it exactly.
pub(crate) fn build_duchon_operator_penalty_psi_derivatives_in_directions(
    collocation_points: ArrayView2<'_, f64>,
    centers: ArrayView2<'_, f64>,
    spec: &DuchonBasisSpec,
    identifiability_transform: Option<&Array2<f64>>,
    workspace: &mut BasisWorkspace,
    directions: &[DuchonPsiDirection],
) -> Result<Vec<(Vec<PenaltySource>, Vec<Array2<f64>>, Vec<Array2<f64>>)>, BasisError> {
    let length_scale = spec.hybrid_length_scale()?.ok_or_else(|| {
        BasisError::InvalidInput(
            "exact Duchon log-kappa derivatives require hybrid Duchon with length_scale"
                .to_string(),
        )
    })?;
    let p_order = duchon_p_from_nullspace_order(spec.nullspace_order);
    let s_order = spec.hybrid_s_order()?;
    let dim = centers.ncols();
    let two_pps = 2.0 * (p_order as f64 + spec.power);
    let mut effective_operator_penalties = spec.operator_penalties.clone();
    if two_pps <= dim as f64 + 1.0 {
        effective_operator_penalties.tension = OperatorPenaltySpec::Disabled;
    }
    if two_pps <= dim as f64 + 2.0 {
        effective_operator_penalties.stiffness = OperatorPenaltySpec::Disabled;
    }
    let max_derivative_order =
        duchon_max_active_operator_derivative_order(&effective_operator_penalties);
    if max_derivative_order == 0
        && !matches!(
            effective_operator_penalties.mass,
            OperatorPenaltySpec::Active { .. }
        )
    {
        return Ok(directions
            .iter()
            .map(|_| (Vec::new(), Vec::new(), Vec::new()))
            .collect());
    }
    validate_duchon_collocation_orders(
        Some(length_scale),
        p_order,
        s_order as f64,
        dim,
        max_derivative_order,
    )?;
    // Hybrid Matérn partial-fraction expansion requires integer s; the
    // assertion fires here rather than at the spec layer so the
    // scale-free path stays fractional-clean.
    let coeffs = duchon_partial_fraction_coeffs(p_order, s_order, 1.0 / length_scale);
    // gam#979: the forward operator quadratures carry the kernel chart
    // amplitude `α` (`build_duchon_collocation_operator_matriceswithworkspace`),
    // computed with the same isotropic metric the operators use. A normalized
    // penalty is invariant under any positive scalar function of ψ, so `α`
    // enters these jets as a CONSTANT: it sets the scale the normalization
    // sees, not the derivative. Without it the raw Grams of the benchmark's
    // 16-D power-9 kernel sat near 1e-30, the normalization's absolute floor
    // returned zero ψ-jets, and the analytic κ-gradient silently dropped the
    // mass and tension penalties — measured as `|∂S̃/∂ψ| = 0` against central
    // differences of 0.73 and 0.87 (`duchon_hybrid_psi_components_*_16d`).
    let kernel_chart = duchon_kernel_chart(
        centers,
        Some(length_scale),
        p_order,
        s_order,
        dim,
        None,
        Some(&coeffs),
        None,
    );
    let kernel_amplification = kernel_chart.amplification;
    let amp2 = kernel_amplification * kernel_amplification;
    // The amplitude multiplies the KERNEL block only. With a polynomial block
    // whose centered columns are non-zero (`Linear` and above) the quadrature
    // Gram `[α·K·Z | P]ᵀ[α·K·Z | P]` is not a uniform multiple of a
    // ψ-independent matrix, so normalization does not remove `α(ψ)`'s own
    // motion and the kernel block's jets must carry the chart's log-jets
    // `L = ∂ln α/∂ψ`, `Λ = ∂²ln α/∂ψ²` exactly as the design operator does:
    // `(αK)_ψ = α(K_ψ + L K)`, `(αK)_ψψ = α(K_ψψ + 2L K_ψ + (Λ + L²) K)`.
    // (Constant-only null space: the centered constant column is zero, the
    // Gram IS a uniform multiple, and `L`, `Λ` drop out — measured at 16-D
    // order 0 as a 1e-6 match with and without them; at 16-D `Linear` the
    // mass jet was 7× off without them.)
    let (chart_first, chart_second) = match design_chart_jets(
        kernel_chart.design_chart(),
        centers,
        None,
        &RadialScalarKind::Duchon {
            length_scale,
            p_order,
            s_order,
            dim,
            coeffs: coeffs.clone(),
        },
        false,
        duchon_scaling_exponent(p_order, s_order, dim),
    )? {
        Some(jets) => (jets.first[0], jets.second[[0, 0]]),
        None => (0.0, 0.0),
    };
    // #1355: assemble the operator-penalty ψ-derivatives in the SAME rotated
    // radial basis (`K·Z·V`) the forward build's operator collocation matrices
    // use (`duchon_operator_penalty_candidates` threads `radial_reparam` into
    // `build_duchon_collocation_operator_matriceswithworkspace`). Differentiating the
    // operator Gram in the raw `Z` frame while the REML cost is built in the
    // `Z·V` frame is a design↔penalty desync that puts the analytic
    // mass/tension log-κ gradient orders of magnitude off a central difference
    // of the rebuilt penalty.
    let z_kernel = duchon_frozen_radial_chart(
        kernel_constraint_nullspace(centers, spec.nullspace_order, &mut workspace.cache)?,
        spec,
        "operator penalty",
    )?;
    let n_basis = centers.nrows();
    if collocation_points.ncols() != dim {
        crate::bail_dim_basis!(
            "Duchon psi-derivative collocation dim {} != centers dim {dim}",
            collocation_points.ncols()
        );
    }
    let p_colloc = collocation_points.nrows();
    let d = dim;
    let kernel_cols = z_kernel.ncols();

    // gam#2735 — the METRIC here is isotropic, because the value is.
    //
    // `duchon_operator_penalty_candidates` builds its collocation operators with
    // `aniso = None` on purpose: the anisotropy lives entirely in the curvature
    // (`Primary`) RKHS Gram, and keeping these low-order stabilizers isotropic
    // is what makes their η-gradient identically zero. This routine used to read
    // `spec.aniso_log_scales` and differentiate an anisotropic operator penalty
    // the design never ships — a value/derivative desync on every `scale_dims`
    // Duchon, which is exactly the configuration whose geometry the outer loop
    // is supposed to be learning.
    let per_axis_relevance = match spec.aniso_log_scales.as_deref() {
        Some(eta) if eta.len() != d => {
            crate::bail_dim_basis!(
                "Duchon anisotropy dimension mismatch: got {}, expected {d}",
                eta.len()
            );
        }
        Some(_) => true,
        None => false,
    };
    let aniso: Option<&[f64]> = None;
    let metric_weights: Option<Vec<f64>> = None;
    // Only assemble derivative-order blocks that the *enabled* operator
    // penalties actually consume. `max_derivative_order` is computed from
    // `effective_operator_penalties`, which has tension/stiffness already
    // disabled when the kernel is too rough to admit them (the
    // `two_pps <= dim + k` guards above). Computing higher-order blocks
    // anyway is not just wasted work — the d2 collision branch calls
    // `duchonphi_rr_collision_psi_triplet`, which requires
    // `2(p+s) > dim + 2` and aborts the whole fit when the upstream
    // auto-disable has correctly recognized the boundary case. Gating the
    // accumulators here keeps the contract between the operator-spec
    // validator and the per-pair worker consistent.
    let need_d1 = max_derivative_order >= 1;
    let need_d2 = max_derivative_order >= 2;
    let chunk_count = rayon::current_num_threads().max(1);
    let chunk_size = p_colloc.div_ceil(chunk_count).max(1);
    let chunks: Vec<(usize, usize)> = (0..p_colloc)
        .step_by(chunk_size)
        .map(|start| (start, (start + chunk_size).min(p_colloc)))
        .collect();
    let partial_blocks = chunks
        .into_par_iter()
        .map(
            |(start, end)| -> Result<DuchonRawPenaltyPsiDerivativeBlocks, BasisError> {
                let mut local =
                    DuchonRawPenaltyPsiDerivativeBlocks::zeros(p_colloc, d, kernel_cols);
                for i in start..end {
                    for j in 0..n_basis {
                        let r = if let Some(eta) = aniso {
                            let row_i: Vec<f64> =
                                (0..d).map(|a| collocation_points[[i, a]]).collect();
                            let row_j: Vec<f64> = (0..d).map(|a| centers[[j, a]]).collect();
                            let (r, _) = aniso_distance_and_components(&row_i, &row_j, eta);
                            r
                        } else {
                            stable_euclidean_norm(
                                (0..d)
                                    .map(|axis| collocation_points[[i, axis]] - centers[[j, axis]]),
                            )
                        };
                        let core = duchon_radial_core_value_jet(
                            r,
                            length_scale,
                            p_order,
                            s_order,
                            d,
                            &coeffs,
                        )?;
                        let (phi_psi, phi_psi_psi) = scaled_log_kappa_derivatives(
                            core.value,
                            core.first,
                            core.second,
                            core.exponent,
                            r,
                        );
                        for col in 0..kernel_cols {
                            let z_jc = z_kernel[[j, col]];
                            local.d0[[i, col]] += core.value * z_jc;
                            local.d0_psi[[i, col]] += phi_psi * z_jc;
                            local.d0_psi_psi[[i, col]] += phi_psi_psi * z_jc;
                        }
                        if !need_d1 && !need_d2 {
                            continue;
                        }
                        // The pointwise radial chain here and the collision
                        // limit in the `else` arm are the two branches of ONE
                        // function: the chain is the kernel at a separation, the
                        // limit is its exact value at no separation. A pair is at
                        // the collision exactly when the collocation point IS the
                        // centre, which is `r == 0` — `r` is a norm of coordinate
                        // differences and vanishes only when every difference
                        // does. Any positive `r` is a real separation with a
                        // nonzero first derivative, so routing it to the
                        // zero-separation limit drops a contribution that exists.
                        if r > 0.0 {
                            let jets =
                                duchon_radial_jets(r, length_scale, p_order, s_order, d, &coeffs)?;
                            let q = jets.q;
                            let (q_psi, q_psi_psi) =
                                duchon_q_psi_triplet_from_jets(&jets, p_order, s_order, d, r);
                            let t_exponent = duchon_scaling_exponent(p_order, s_order, d) + 4.0;
                            let (t_psi, t_psi_psi) = scaled_log_kappa_derivatives(
                                jets.t, jets.t_r, jets.t_rr, t_exponent, r,
                            );
                            if need_d1 {
                                for axis in 0..d {
                                    let delta = collocation_points[[i, axis]] - centers[[j, axis]];
                                    let axis_scale = metric_weights
                                        .as_ref()
                                        .map(|weights| weights[axis])
                                        .unwrap_or(1.0);
                                    let row = i * d + axis;
                                    for col in 0..kernel_cols {
                                        let z_jc = z_kernel[[j, col]];
                                        local.d1[[row, col]] += q * axis_scale * delta * z_jc;
                                        local.d1_psi[[row, col]] +=
                                            q_psi * axis_scale * delta * z_jc;
                                        local.d1_psi_psi[[row, col]] +=
                                            q_psi_psi * axis_scale * delta * z_jc;
                                    }
                                }
                            }
                            if need_d2 {
                                for col in 0..kernel_cols {
                                    let z_jc = z_kernel[[j, col]];
                                    for axis_b in 0..d {
                                        let h_b =
                                            collocation_points[[i, axis_b]] - centers[[j, axis_b]];
                                        let w_b = metric_weights
                                            .as_ref()
                                            .map(|weights| weights[axis_b])
                                            .unwrap_or(1.0);
                                        for axis_c in 0..d {
                                            let h_c = collocation_points[[i, axis_c]]
                                                - centers[[j, axis_c]];
                                            let w_c = metric_weights
                                                .as_ref()
                                                .map(|weights| weights[axis_c])
                                                .unwrap_or(1.0);
                                            let row = (i * d + axis_b) * d + axis_c;
                                            local.d2[[row, col]] += hessian_operator_entry(
                                                q, jets.t, h_b, h_c, w_b, w_c, axis_b, axis_c,
                                            ) * z_jc;
                                            local.d2_psi[[row, col]] += hessian_operator_entry(
                                                q_psi, t_psi, h_b, h_c, w_b, w_c, axis_b, axis_c,
                                            ) * z_jc;
                                            local.d2_psi_psi[[row, col]] += hessian_operator_entry(
                                                q_psi_psi, t_psi_psi, h_b, h_c, w_b, w_c, axis_b,
                                                axis_c,
                                            ) * z_jc;
                                        }
                                    }
                                }
                            }
                        } else if need_d2 {
                            let (phi_rr, phi_rr_psi, phi_rr_psi_psi) =
                                duchonphi_rr_collision_psi_triplet(
                                    length_scale,
                                    p_order,
                                    s_order,
                                    d,
                                    &coeffs,
                                )?;
                            for col in 0..kernel_cols {
                                let z_jc = z_kernel[[j, col]];
                                for axis in 0..d {
                                    let w_axis = metric_weights
                                        .as_ref()
                                        .map(|weights| weights[axis])
                                        .unwrap_or(1.0);
                                    let row = (i * d + axis) * d + axis;
                                    local.d2[[row, col]] += w_axis * phi_rr * z_jc;
                                    local.d2_psi[[row, col]] += w_axis * phi_rr_psi * z_jc;
                                    local.d2_psi_psi[[row, col]] += w_axis * phi_rr_psi_psi * z_jc;
                                }
                            }
                        }
                    }
                }
                Ok(local)
            },
        )
        .collect::<Result<Vec<_>, BasisError>>()?;
    let mut raw = DuchonRawPenaltyPsiDerivativeBlocks::zeros(p_colloc, d, kernel_cols);
    for partial in &partial_blocks {
        raw.add_assign(partial);
    }
    // Chart the kernel-only raw blocks (second jet first: it reads the
    // un-charted first jet and value; then the first jet reads the value).
    for (value, first, second) in [
        (&mut raw.d0, &mut raw.d0_psi, &mut raw.d0_psi_psi),
        (&mut raw.d1, &mut raw.d1_psi, &mut raw.d1_psi_psi),
        (&mut raw.d2, &mut raw.d2_psi, &mut raw.d2_psi_psi),
    ] {
        let curvature = chart_second + chart_first * chart_first;
        ndarray::Zip::from(second.view_mut())
            .and(first.view())
            .and(value.view())
            .for_each(|s2, &s1, &s0| {
                *s2 = kernel_amplification * (*s2 + 2.0 * chart_first * s1 + curvature * s0);
            });
        ndarray::Zip::from(first.view_mut())
            .and(value.view())
            .for_each(|s1, &s0| *s1 = kernel_amplification * (*s1 + chart_first * s0));
        value.mapv_inplace(|v| v * kernel_amplification);
    }
    let d0_raw = raw.d0;
    let d1_raw = raw.d1;
    let d2_raw = raw.d2;
    let d0_raw_psi = raw.d0_psi;
    let d1_raw_psi = raw.d1_psi;
    let d2_raw_psi = raw.d2_psi;
    let d0_raw_psi_psi = raw.d0_psi_psi;
    let d1_raw_psi_psi = raw.d1_psi_psi;
    let d2_raw_psi_psi = raw.d2_psi_psi;

    let poly = polynomial_block_from_order(centers, spec.nullspace_order);
    let kernel_cols = d0_raw.ncols();
    let poly_cols = poly.ncols();
    let total_cols = kernel_cols + poly_cols;
    let mut d0 = Array2::<f64>::zeros((p_colloc, total_cols));
    let mut d1 = Array2::<f64>::zeros((p_colloc * d, total_cols));
    let mut d2 = Array2::<f64>::zeros((p_colloc * d * d, total_cols));
    let mut d0_psi = Array2::<f64>::zeros((p_colloc, total_cols));
    let mut d1_psi = Array2::<f64>::zeros((p_colloc * d, total_cols));
    let mut d2_psi = Array2::<f64>::zeros((p_colloc * d * d, total_cols));
    let mut d0_psi_psi = Array2::<f64>::zeros((p_colloc, total_cols));
    let mut d1_psi_psi = Array2::<f64>::zeros((p_colloc * d, total_cols));
    let mut d2_psi_psi = Array2::<f64>::zeros((p_colloc * d * d, total_cols));
    d0.slice_mut(s![.., 0..kernel_cols]).assign(&d0_raw);
    d1.slice_mut(s![.., 0..kernel_cols]).assign(&d1_raw);
    d2.slice_mut(s![.., 0..kernel_cols]).assign(&d2_raw);
    // Fill the polynomial null-space columns of the operator design exactly as the
    // value-side `build_duchon_collocation_operator_matriceswithworkspace` does: the monomial
    // value (D0), gradient (D1), and Hessian (D2) evaluated at the collocation
    // sites. The operator penalties (mass `Σ(f−f̄)²`, tension `Σ‖∇f‖²`, stiffness
    // `Σ‖∇²f‖²`) penalize the WHOLE function, whose polynomial trend block is part
    // of the collocation Gram `S = DᵀD` — leaving these columns at zero silently
    // dropped the trend block from the derivative-side penalty. The polynomial
    // block is κ-independent, so its ψ-derivative columns stay zero; but its
    // presence in `D` (not `D_ψ`) is precisely the kernel↔trend cross term
    // `D_ψᵀ P + Pᵀ D_ψ` that the analytic `S_ψ = D_ψᵀ D + Dᵀ D_ψ` was missing.
    // Without it the analytic operator-penalty log-κ gradient disagreed with a
    // central finite difference of the rebuilt penalty (the native Primary Gram
    // was correct because it genuinely leaves the polynomial null space
    // unpenalized).
    if poly_cols > 0 {
        d0.slice_mut(s![.., kernel_cols..total_cols])
            .assign(&polynomial_block_from_order(
                collocation_points,
                spec.nullspace_order,
            ));
        if need_d1 {
            d1.slice_mut(s![.., kernel_cols..total_cols])
                .assign(&polynomial_derivative_block(
                    collocation_points,
                    spec.nullspace_order,
                    1,
                ));
        }
        if need_d2 {
            d2.slice_mut(s![.., kernel_cols..total_cols])
                .assign(&polynomial_derivative_block(
                    collocation_points,
                    spec.nullspace_order,
                    2,
                ));
        }
    }
    d0_psi.slice_mut(s![.., 0..kernel_cols]).assign(&d0_raw_psi);
    d1_psi.slice_mut(s![.., 0..kernel_cols]).assign(&d1_raw_psi);
    d2_psi.slice_mut(s![.., 0..kernel_cols]).assign(&d2_raw_psi);
    d0_psi_psi
        .slice_mut(s![.., 0..kernel_cols])
        .assign(&d0_raw_psi_psi);
    d1_psi_psi
        .slice_mut(s![.., 0..kernel_cols])
        .assign(&d1_raw_psi_psi);
    d2_psi_psi
        .slice_mut(s![.., 0..kernel_cols])
        .assign(&d2_raw_psi_psi);
    // The polynomial block is the Duchon nullspace. Keep it in the total
    // coordinate system so identifiability transforms line up, but leave its
    // operator columns and psi-derivatives at zero so it remains unpenalized.

    let coefficient_gauge =
        identifiability_transform.map(|z| gam_problem::Gauge::from_block_transforms(&[z.clone()]));
    let project = |mat: Array2<f64>| {
        if let Some(gauge) = coefficient_gauge.as_ref() {
            gauge.restrict_design(&mat)
        } else {
            mat
        }
    };
    let d0 = project(d0);
    let d1 = project(d1);
    let d2 = project(d2);
    let d0_psi = project(d0_psi);
    let d1_psi = project(d1_psi);
    let d2_psi = project(d2_psi);
    let d0_psi_psi = project(d0_psi_psi);
    let d1_psi_psi = project(d1_psi_psi);
    let d2_psi_psi = project(d2_psi_psi);

    // gam#2735 — build, normalize and PSD-check ONLY the operator blocks the
    // effective spec keeps, as the value's closed-form candidates do: each block
    // is assembled inside its own `OperatorPenaltySpec::Active` arm there. This
    // builder used to assemble mass, tension and stiffness unconditionally and
    // discard the disabled ones only after `try_from_dense_psd` had judged them,
    // so a refusal raised by a block the design never carries refused the whole
    // ψ rebuild. At `2(p+s) = d+2` stiffness is disabled while its closed-form
    // q=2 predicate still converges; on the `large_scale_reml_stress` κ phase
    // that block was materially indefinite at a trial ψ the value realized
    // cleanly (minimum eigenvalue −3.219e-3 against tolerance
    // 1.779e-8), and every such refusal halved the outer line search. Pushing
    // each survivor together with its derivatives also makes `original_index`
    // the derivative map by construction, not by the disabled block sitting last.
    let mass_active = matches!(
        effective_operator_penalties.mass,
        OperatorPenaltySpec::Active { .. }
    );
    let tension_active = matches!(
        effective_operator_penalties.tension,
        OperatorPenaltySpec::Active { .. }
    );
    let stiffness_active = matches!(
        effective_operator_penalties.stiffness,
        OperatorPenaltySpec::Active { .. }
    );

    // Match the value-side Duchon penalty exactly. q=0 mass remains the
    // collocation Gram; q∈{1,2} uses the continuous closed-form Lebesgue
    // penalty wherever `DuchonPairKernel` admits the order. Polynomial columns
    // are zero-padded in the closed-form block because they are the unpenalized
    // Duchon nullspace. That block takes the same isotropic metric `aniso` as
    // the collocation operators above, because the value does: `DuchonPairKernel`
    // knows no other. Differentiating it at the spec's η instead
    // differentiated a block the design never carries (gam#2735).
    let kappa = duchon_inverse_length_scale(length_scale, "sphere Duchon operator penalty")?;

    // gam#2735 — MIRROR THE VALUE'S TENSION SPLIT.
    //
    // When `scale_dims` is on and tension is a collocation-valid active order,
    // `duchon_operator_penalty_candidates` REPLACES the single isotropic
    // gradient penalty `Σ‖∇f‖²` with `dim` per-axis penalties `Σ(∂f/∂x_a)²`,
    // one `PenaltySource::OperatorRelevance { axis }` each. This builder emitted
    // a single `OperatorTension` block regardless, so on every `scale_dims`
    // Duchon the realized design carried `2 + dim` operator penalties while the
    // derivative carried 3 — and the consumer zips them POSITIONALLY, so the
    // tension ψ-derivative was being attributed to `OperatorRelevance { 0 }` and
    // the remaining `dim − 1` relevance blocks were left with no ψ-derivative at
    // all. Splitting here is what makes that zip mean what it says.
    //
    // `D1` rows are indexed `collocation_i · dim + axis`, so axis `a` owns the
    // strided row set `a, a+dim, a+2·dim, …` — the same slice the value uses.
    let split_tension = per_axis_relevance && tension_active;
    let mut candidates = Vec::new();
    let mut first_derivs = Vec::new();
    let mut second_derivs = Vec::new();
    if mass_active {
        let (s0, s0_psi, s0_psi_psi) =
            centered_operator_gram_and_psi_derivatives(&d0, &d0_psi, &d0_psi_psi);
        let (s0_norm, s0_norm_psi, s0_norm_psi_psi, c0) =
            normalize_penaltywith_psi_derivatives(&s0, &s0_psi, &s0_psi_psi);
        candidates.push(PenaltyCandidate {
            matrix: ConstructiveQuadratic::try_from_dense_psd(
                s0_norm,
                "spherical operator mass penalty",
            )?,
            source: PenaltySource::OperatorMass,
            normalization_scale: c0,
        });
        first_derivs.push(s0_norm_psi);
        second_derivs.push(s0_norm_psi_psi);
    }
    if split_tension {
        for axis in 0..d {
            let stride = ndarray::s![axis..; d, ..];
            let (relevance, relevance_psi, relevance_psi_psi) =
                gram_and_psi_derivatives_from_operator(
                    &d1.slice(stride).to_owned(),
                    &d1_psi.slice(stride).to_owned(),
                    &d1_psi_psi.slice(stride).to_owned(),
                );
            let (norm, norm_psi, norm_psi_psi, scale) = normalize_penaltywith_psi_derivatives(
                &relevance,
                &relevance_psi,
                &relevance_psi_psi,
            );
            candidates.push(PenaltyCandidate {
                matrix: ConstructiveQuadratic::try_from_dense_psd(
                    norm,
                    "Duchon operator per-axis relevance penalty",
                )?,
                source: PenaltySource::OperatorRelevance { axis },
                normalization_scale: scale,
            });
            first_derivs.push(norm_psi);
            second_derivs.push(norm_psi_psi);
        }
    } else if tension_active {
        let (s1, s1_psi, s1_psi_psi) =
            match DuchonPairKernel::new(1, d, p_order, s_order, kappa) {
                Some(kernel) => kernel
                    .penalties::<3>(centers, &z_kernel, poly_cols, identifiability_transform)
                    .map(|block| amp2 * block)
                    .into(),
                None => gram_and_psi_derivatives_from_operator(&d1, &d1_psi, &d1_psi_psi),
            };
        let (s1_norm, s1_norm_psi, s1_norm_psi_psi, c1) =
            normalize_penaltywith_psi_derivatives(&s1, &s1_psi, &s1_psi_psi);
        candidates.push(PenaltyCandidate {
            matrix: ConstructiveQuadratic::try_from_dense_psd(
                s1_norm,
                "spherical operator tension penalty",
            )?,
            source: PenaltySource::OperatorTension,
            normalization_scale: c1,
        });
        first_derivs.push(s1_norm_psi);
        second_derivs.push(s1_norm_psi_psi);
    }
    if stiffness_active {
        let (s2, s2_psi, s2_psi_psi) =
            match DuchonPairKernel::new(2, d, p_order, s_order, kappa) {
                Some(kernel) => kernel
                    .penalties::<3>(centers, &z_kernel, poly_cols, identifiability_transform)
                    .map(|block| amp2 * block)
                    .into(),
                None => gram_and_psi_derivatives_from_operator(&d2, &d2_psi, &d2_psi_psi),
            };
        let (s2_norm, s2_norm_psi, s2_norm_psi_psi, c2) =
            normalize_penaltywith_psi_derivatives(&s2, &s2_psi, &s2_psi_psi);
        candidates.push(PenaltyCandidate {
            matrix: ConstructiveQuadratic::try_from_dense_psd(
                s2_norm,
                "spherical operator stiffness penalty",
            )?,
            source: PenaltySource::OperatorStiffness,
            normalization_scale: c2,
        });
        first_derivs.push(s2_norm_psi);
        second_derivs.push(s2_norm_psi_psi);
    }

    let candidates = operator_penalty_candidates_from_derivative_candidates(
        candidates,
        &effective_operator_penalties,
    );

    let filtered = filter_penalty_candidates(candidates)?;
    let active_sources = filtered
        .active
        .iter()
        .map(|penalty| penalty.info.source.clone())
        .collect::<Vec<_>>();
    // Select by `original_index`, not by SOURCE. `active_operator_penalty_derivatives`
    // maps mass/tension/stiffness onto three fixed slots, which cannot express the
    // per-axis relevance split — and a source-keyed lookup would have to invent an
    // ordering for `dim` blocks that share a discriminant. The filter already
    // records where each survivor came from in the list this function just built,
    // in the same order as `first_derivs` / `second_derivs`, so the index IS the map.
    let select = |blocks: &[Array2<f64>]| -> Result<Vec<Array2<f64>>, BasisError> {
        filtered
            .active
            .iter()
            .map(|penalty| {
                blocks
                    .get(penalty.info.original_index)
                    .cloned()
                    .ok_or_else(|| {
                        BasisError::InvalidInput(format!(
                            "Duchon operator penalty derivative index {} out of range for {} \
                             emitted block(s) ({:?})",
                            penalty.info.original_index,
                            blocks.len(),
                            penalty.info.source
                        ))
                    })
            })
            .collect()
    };
    let penalties_derivative = select(&first_derivs)?;
    let penaltiessecond_derivative = select(&second_derivs)?;

    // Per-axis bundles are the isotropic one scaled — see this function's doc.
    let inv_d = 1.0 / d.max(1) as f64;
    Ok(directions
        .iter()
        .map(|direction| {
            let (first_scale, second_scale) = match direction {
                DuchonPsiDirection::Global => (1.0, 1.0),
                DuchonPsiDirection::Axis(_) => (inv_d, inv_d * inv_d),
            };
            (
                active_sources.clone(),
                penalties_derivative
                    .iter()
                    .map(|block| block.mapv(|value| value * first_scale))
                    .collect(),
                penaltiessecond_derivative
                    .iter()
                    .map(|block| block.mapv(|value| value * second_scale))
                    .collect(),
            )
        })
        .collect())
}

pub(crate) fn operator_penalty_candidates_from_derivative_candidates(
    candidates: Vec<PenaltyCandidate>,
    spec: &DuchonOperatorPenaltySpec,
) -> Vec<PenaltyCandidate> {
    candidates
        .into_iter()
        .filter(|candidate| match candidate.source {
            PenaltySource::OperatorMass => matches!(spec.mass, OperatorPenaltySpec::Active { .. }),
            PenaltySource::OperatorTension => {
                matches!(spec.tension, OperatorPenaltySpec::Active { .. })
            }
            PenaltySource::OperatorStiffness => {
                matches!(spec.stiffness, OperatorPenaltySpec::Active { .. })
            }
            _ => true,
        })
        .collect()
}

pub fn build_duchon_native_penalty_psi_derivatives(
    centers: ArrayView2<'_, f64>,
    spec: &DuchonBasisSpec,
    identifiability_transform: Option<&Array2<f64>>,
    workspace: &mut BasisWorkspace,
) -> Result<(Vec<PenaltySource>, Vec<Array2<f64>>, Vec<Array2<f64>>), BasisError> {
    let mut per_direction = build_duchon_native_penalty_psi_derivatives_in_directions(
        centers,
        spec,
        identifiability_transform,
        workspace,
        &[DuchonPsiDirection::Global],
    )?;
    Ok(per_direction.remove(0))
}

/// The native (kernel-Gram + trend-ridge) penalty ψ-derivatives, one bundle per
/// requested [`DuchonPsiDirection`].
///
/// Every direction shares one evaluation of the center-kernel radial jets — the
/// Bessel-dominated cost — and one assembly path. Only the *contraction* of
/// those jets differs, which is what keeps the isotropic and per-axis routes
/// from being two derivations of the same penalty (gam#2735).
pub(crate) fn build_duchon_native_penalty_psi_derivatives_in_directions(
    centers: ArrayView2<'_, f64>,
    spec: &DuchonBasisSpec,
    identifiability_transform: Option<&Array2<f64>>,
    workspace: &mut BasisWorkspace,
    directions: &[DuchonPsiDirection],
) -> Result<Vec<(Vec<PenaltySource>, Vec<Array2<f64>>, Vec<Array2<f64>>)>, BasisError> {
    let length_scale = spec.hybrid_length_scale()?.ok_or_else(|| {
        BasisError::InvalidInput(
            "exact Duchon native penalty log-kappa derivatives require hybrid Duchon with length_scale"
                .to_string(),
        )
    })?;
    let p_order = duchon_p_from_nullspace_order(spec.nullspace_order);
    let s_order = spec.hybrid_s_order()?;
    let dim = centers.ncols();
    // #1355: project the penalty ψ-derivatives in the SAME rotated radial basis
    // as the forward penalty (`Vᵀ Ω(ψ) V`), bit-consistent with the design.
    let z = duchon_frozen_radial_chart(
        kernel_constraint_nullspace(centers, spec.nullspace_order, &mut workspace.cache)?,
        spec,
        "native penalty",
    )?;
    let kernel_cols = z.ncols();
    let poly_cols = polynomial_block_from_order(centers, spec.nullspace_order).ncols();
    let total_cols = kernel_cols + poly_cols;
    let coeffs = duchon_partial_fraction_coeffs(
        p_order,
        s_order,
        duchon_inverse_length_scale(length_scale, "sphere Duchon native penalty")?,
    );
    let kernel_amp = duchon_kernel_amplification(
        centers,
        Some(length_scale),
        p_order,
        s_order,
        dim,
        spec.aniso_log_scales.as_deref(),
        Some(&coeffs),
        None,
    );
    let aniso = spec.aniso_log_scales.as_deref();
    let axis_scales = aniso.map(aniso_axis_scales);
    let n_centers = centers.nrows();
    let n_dir = directions.len();
    let mut kernel = Array2::<f64>::zeros((n_centers, n_centers));
    let mut kernel_psi_by_dir = vec![Array2::<f64>::zeros((n_centers, n_centers)); n_dir];
    let mut kernel_psi_psi_by_dir = vec![Array2::<f64>::zeros((n_centers, n_centers)); n_dir];
    // One radial evaluation per center pair, contracted once per direction.
    let mut row_i = vec![0.0_f64; dim];
    let mut row_j = vec![0.0_f64; dim];
    for i in 0..n_centers {
        for j in i..n_centers {
            let (r, components) = if let Some(scales) = axis_scales.as_deref() {
                for axis in 0..dim {
                    row_i[axis] = centers[[i, axis]];
                    row_j[axis] = centers[[j, axis]];
                }
                let r = aniso_distance_rows_with_scales(centers, i, centers, j, scales);
                let components: Vec<f64> = (0..dim)
                    .map(|axis| {
                        let scaled = scales[axis] * (row_i[axis] - row_j[axis]);
                        scaled * scaled
                    })
                    .collect();
                (r, components)
            } else {
                let r = euclidean_distance_rows(centers, i, centers, j);
                let components: Vec<f64> = (0..dim)
                    .map(|axis| {
                        let h = centers[[i, axis]] - centers[[j, axis]];
                        h * h
                    })
                    .collect();
                (r, components)
            };
            let core =
                duchon_radial_core_value_jet(r, length_scale, p_order, s_order, dim, &coeffs)?;
            let shares = duchon_axis_shares(&components, r);
            kernel[[i, j]] = core.value;
            kernel[[j, i]] = core.value;
            for (slot, &direction) in directions.iter().enumerate() {
                let (psi, psi_psi) = duchon_direction_derivatives(
                    direction, core.value, core.first, core.second, core.exponent, r, dim, &shares,
                );
                kernel_psi_by_dir[slot][[i, j]] = psi;
                kernel_psi_by_dir[slot][[j, i]] = psi;
                kernel_psi_psi_by_dir[slot][[i, j]] = psi_psi;
                kernel_psi_psi_by_dir[slot][[j, i]] = psi_psi;
            }
        }
    }

    let amp2 = kernel_amp * kernel_amp;
    let kernel_gauge = gam_problem::Gauge::from_block_transforms(&[z.clone()]);
    let project_kernel = |k: &Array2<f64>| kernel_gauge.restrict_penalty(k).mapv(|v| v * amp2);
    let omega = project_kernel(&kernel);
    let candidates = duchon_native_penalty_candidates(
        centers,
        Some(length_scale),
        spec.power,
        spec.nullspace_order,
        aniso,
        &z,
        identifiability_transform,
    )?;
    let filtered = filter_penalty_candidates(candidates)?;

    let mut out = Vec::with_capacity(n_dir);
    for slot in 0..n_dir {
        let kernel_psi = &kernel_psi_by_dir[slot];
        let kernel_psi_psi = &kernel_psi_psi_by_dir[slot];
        let omega_psi = project_kernel(kernel_psi);
        let omega_psi_psi = project_kernel(kernel_psi_psi);

    // Mirror `duchon_native_penalty_candidates`' Primary construction exactly:
    // the shipped curvature block is the RANGE-FLOORED Gram (#1815), whose
    // eigenvalue clamp has a nontrivial ψ-derivative (the clamped near-null
    // modes track the moving floor `c·λ_max(ψ)` rather than their own `λ'`).
    // Differentiate the clamp via `duchon_range_floor_curvature_psi_jet` so the
    // Primary log-κ derivative matches a finite difference of the rebuilt
    // penalty (without this the analytic gradient overstates it by ~60%).
    // `embedded_penalty_dim = total_cols` matches the forward `n_pre`.
    let floored = crate::basis::duchon_range_floor_curvature_psi_jet(
        &omega,
        &omega_psi,
        &omega_psi_psi,
        total_cols,
    )?;

    let outer_gauge =
        identifiability_transform.map(|z| gam_problem::Gauge::from_block_transforms(&[z.clone()]));
    // Embed the kernel block into the total (kernel|poly) frame, place the
    // κ-dependent machine-scale ridge on the affine SLOPE columns (constant
    // column stays free) exactly as the forward builder does, then apply the
    // outer identifiability projection. `poly_cols` (= total_cols - kernel_cols)
    // is already in scope from the design assembly above.
    let embed = |block: &Array2<f64>, ridge: f64| {
        let mut out = Array2::<f64>::zeros((total_cols, total_cols));
        out.slice_mut(s![..kernel_cols, ..kernel_cols])
            .assign(block);
        if poly_cols > 1 {
            for col in (kernel_cols + 1)..total_cols {
                out[[col, col]] = ridge;
            }
        }
        match outer_gauge.as_ref() {
            Some(gauge) => symmetrize(&gauge.restrict_penalty(&out)),
            None => symmetrize(&out),
        }
    };
    // Affine ridge = DUCHON_AFFINE_NATIVE_RIDGE_REL · curvature_scale, where the
    // curvature scale is the mean diagonal of the FLOORED kernel block (matching
    // the forward builder); its ψ-derivatives follow from the floored block's.
    let mean_diag = |m: &Array2<f64>| -> f64 {
        if kernel_cols == 0 {
            return 0.0;
        }
        (0..kernel_cols).map(|i| m[[i, i]]).sum::<f64>() / kernel_cols as f64
    };
    let curvature_scale = mean_diag(&floored.value).abs();
    let (ridge, ridge_psi, ridge_psi_psi) = if poly_cols > 1 {
        if curvature_scale > 0.0 {
            (
                DUCHON_AFFINE_NATIVE_RIDGE_REL * curvature_scale,
                DUCHON_AFFINE_NATIVE_RIDGE_REL * mean_diag(&floored.first),
                DUCHON_AFFINE_NATIVE_RIDGE_REL * mean_diag(&floored.second),
            )
        } else {
            (DUCHON_AFFINE_NATIVE_RIDGE_REL, 0.0, 0.0)
        }
    } else {
        (0.0, 0.0, 0.0)
    };
    let primary = embed(&floored.value, ridge);
    let primary_psi = embed(&floored.first, ridge_psi);
    let primary_psi_psi = embed(&floored.second, ridge_psi_psi);
    let (_, primary_psi_norm, primary_psi_psi_norm, _) =
        normalize_penaltywith_psi_derivatives(&primary, &primary_psi, &primary_psi_psi);

    // The native trend block is a function penalty, so its κ derivative comes
    // from the moving center-chart Gram, not from a frozen Euclidean selector.
    // The chart matches `duchon_native_penalty_candidates` exactly:
    //
    //   B    = [alpha K_CC Z | P(C)] T,
    //   B_p  = [alpha K_CC,p Z | 0] T,
    //   B_pp = [alpha K_CC,pp Z | 0] T.
    //
    // `alpha` is the fixed numerical chart amplification used throughout the
    // existing analytic Duchon derivative surface.  The structural target is
    // the surviving polynomial subspace after T (or the explicit nonconstant
    // polynomial columns when no outer intercept constraint is present).
    let center_mean: Vec<f64> = (0..dim)
        .map(|axis| centers.column(axis).sum() / n_centers.max(1) as f64)
        .collect();
    let mut centered = centers.to_owned();
    for axis in 0..dim {
        let mean = center_mean[axis];
        centered.column_mut(axis).mapv_inplace(|value| value - mean);
    }
    let center_poly = polynomial_block_from_order(centered.view(), spec.nullspace_order);
    let kernel_center_design = fast_ab(&kernel, &z).mapv(|value| value * kernel_amp);
    let kernel_center_design_psi = fast_ab(&kernel_psi, &z).mapv(|value| value * kernel_amp);
    let kernel_center_design_psi_psi =
        fast_ab(&kernel_psi_psi, &z).mapv(|value| value * kernel_amp);
    let mut center_design = Array2::<f64>::zeros((n_centers, total_cols));
    let mut center_design_psi = Array2::<f64>::zeros((n_centers, total_cols));
    let mut center_design_psi_psi = Array2::<f64>::zeros((n_centers, total_cols));
    center_design
        .slice_mut(s![.., 0..kernel_cols])
        .assign(&kernel_center_design);
    center_design
        .slice_mut(s![.., kernel_cols..])
        .assign(&center_poly);
    center_design_psi
        .slice_mut(s![.., 0..kernel_cols])
        .assign(&kernel_center_design_psi);
    center_design_psi_psi
        .slice_mut(s![.., 0..kernel_cols])
        .assign(&kernel_center_design_psi_psi);
    // Differentiate the same RAW-chart trend functional used by the value
    // builder. The outer gauge is a fixed chart, so its congruence is applied
    // to the value and every derivative only after the raw jet is assembled.
    // This matches the collection's restrict-then-rebuild order (#2433).
    let mut trend_frame = Array2::<f64>::zeros((total_cols, poly_cols.saturating_sub(1)));
    for column in 1..poly_cols {
        trend_frame[[kernel_cols + column, column - 1]] = 1.0;
    }
    let gram = symmetrize_penalty(&fast_ata(&center_design));
    let gram_psi = symmetrize_penalty(
        &(fast_atb(&center_design_psi, &center_design)
            + fast_atb(&center_design, &center_design_psi)),
    );
    let gram_psi_psi = symmetrize_penalty(
        &(fast_atb(&center_design_psi_psi, &center_design)
            + fast_atb(&center_design_psi, &center_design_psi).mapv(|value| 2.0 * value)
            + fast_atb(&center_design, &center_design_psi_psi)),
    );
    // Complementary metric ridge (gam#2372) of the forward `duchon_native_penalty_candidates`
    // trend block: `N(NᵀG(ψ)N)Nᵀ` is linear in `G`, so its derivatives are the ridges of `G`'s.
    let trend_ridge = |g: &Array2<f64>| function_space_subspace_trend_ridge(&trend_frame, g);
    // Mirror the value path's STRUCTURAL metric-consistent rebuild (#2445):
    // the shipped trend block is `F (Fᵀ R_c F) Fᵀ` with `F` the structural
    // null frame carried by the Primary — a ψ-INVARIANT frame, so the jet of
    // the shipped block is the same sandwich applied to the jet of `R_c`,
    // with no frame-motion terms. (Before #2445 the value path rebuilt onto
    // `null(S_c)` from a rank test; that frame rotates with ψ at the scale of
    // the affine conditioning ridge, and the un-mirrored rotation was the
    // whole 2.3e-6 FD residue of #2444.) With no outer chart the projected
    // jet already lives in `span(F)`, so the sandwich is exactly the
    // identity there and only the charted path moves.
    let structural_frame =
        duchon_structural_trend_null_frame(kernel_cols, total_cols, identifiability_transform)?;
    let structural_sandwich = |x: &Array2<f64>| -> Array2<f64> {
        if structural_frame.ncols() == 0 {
            return Array2::<f64>::zeros(x.raw_dim());
        }
        let middle = structural_frame.t().dot(x).dot(&structural_frame);
        symmetrize(&structural_frame.dot(&middle).dot(&structural_frame.t()))
    };
    let trend_value = structural_sandwich(&project_penalty_matrix(
        &trend_ridge(&gram)?,
        identifiability_transform,
    ));
    let trend_first = structural_sandwich(&project_penalty_matrix(
        &trend_ridge(&gram_psi)?,
        identifiability_transform,
    ));
    let trend_second = structural_sandwich(&project_penalty_matrix(
        &trend_ridge(&gram_psi_psi)?,
        identifiability_transform,
    ));
    let (_, trend_psi_norm, trend_psi_psi_norm, _) =
        normalize_penaltywith_psi_derivatives(&trend_value, &trend_first, &trend_second);
        let mut sources = Vec::new();
        let mut first = Vec::new();
        let mut second = Vec::new();
        for penalty in &filtered.active {
            sources.push(penalty.info.source.clone());
            match penalty.info.source {
                PenaltySource::Primary => {
                    first.push(primary_psi_norm.clone());
                    second.push(primary_psi_psi_norm.clone());
                }
                PenaltySource::DoublePenaltyNullspace => {
                    first.push(trend_psi_norm.clone());
                    second.push(trend_psi_psi_norm.clone());
                }
                ref other => {
                    crate::bail_invalid_basis!(
                        "unexpected Duchon native penalty source in derivative path: {other:?}"
                    );
                }
            }
        }
        out.push((sources, first, second));
    }
    Ok(out)
}

/// Collapse duplicate periodic Duchon centers, honoring an explicit
/// domain-wrap `period`.
///
/// The period is the circumference of the circle the smooth lives on, NOT the
/// span of the supplied centers. On a half-open lattice — e.g.
/// `linspace(0, 1, K, endpoint=false)` with `period = 1.0` — the centers cover
/// only `period − one_spacing`, so deriving the period from the center span
/// (`right − left`) undershoots the true wrap. That undersized period made the
/// Bernoulli Green's-function kernel evaluate at the wrong argument and the
/// resulting Gram was no longer the operator's true reproducing-norm matrix
/// (gam#580). When `explicit_period` is `Some(P)` we use `P` as the wrap and
/// require every center to fit inside one period (`span ≤ P`); when `None` we
/// fall back to the legacy center-span period (the closed lattice the formula
/// DSL builds, where the endpoints span exactly one period).
pub(crate) fn prepare_periodic_duchon_centers_1d_with_period(
    centers: Array2<f64>,
    explicit_period: Option<f64>,
) -> Result<(Array2<f64>, f64, f64), BasisError> {
    if centers.ncols() != 1 {
        crate::bail_invalid_basis!(
            "periodic Duchon smooths currently require exactly one covariate"
        );
    }
    let left = centers
        .column(0)
        .iter()
        .fold(f64::INFINITY, |a, &b| a.min(b));
    let right = centers
        .column(0)
        .iter()
        .fold(f64::NEG_INFINITY, |a, &b| a.max(b));
    if !left.is_finite() || !right.is_finite() || left >= right {
        return Err(BasisError::InvalidRange(left, right));
    }
    let span = right - left;
    let period = match explicit_period {
        Some(p) => {
            if !p.is_finite() || p <= 0.0 {
                crate::bail_invalid_basis!(
                    "periodic Duchon period must be finite and positive; got {p}"
                );
            }
            // Every center must lie inside a single period; the wrap may be
            // larger than the center span (half-open lattice) but never
            // smaller (that would fold distinct centers onto each other).
            if p < span - 1.0e-10 * span.max(1.0) {
                crate::bail_invalid_basis!(
                    "periodic Duchon period ({p}) is smaller than the center span ({span}); \
                     every center must lie within a single period"
                );
            }
            p
        }
        None => span,
    };
    let centers = collapse_periodic_endpoint(centers, left, period);
    Ok((centers, left, period))
}

pub(crate) fn build_matern_design_psi_derivatives(
    data: ArrayView2<'_, f64>,
    centers: ArrayView2<'_, f64>,
    length_scale: f64,
    nu: MaternNu,
    include_intercept: bool,
    z_opt: Option<&Array2<f64>>,
    aniso_log_scales: Option<&[f64]>,
) -> Result<ImplicitDesignPsiDerivative, BasisError> {
    build_scalar_design_psi_derivatives_shared(
        data,
        centers,
        aniso_log_scales,
        z_opt.cloned(),
        None,
        usize::from(include_intercept),
        RadialScalarKind::Matern { length_scale, nu },
        0.0,
        DesignKernelChart::IDENTITY,
    )
}

pub fn build_matern_basis_log_kappa_derivatives(
    data: ArrayView2<'_, f64>,
    spec: &MaternBasisSpec,
) -> Result<BasisPsiDerivativeBundle, BasisError> {
    let MaternGeometry {
        length_scale,
        centers,
        aniso,
        transform: z_opt,
        ..
    } = matern_geometry(data, spec, AnisoSeedMode::AutoSeedFromGeometry)?;
    let aniso = aniso.as_deref();
    let design_operator = build_matern_design_psi_derivatives(
        data,
        centers.view(),
        length_scale,
        spec.nu,
        spec.include_intercept,
        z_opt.as_ref(),
        aniso,
    )?;
    let (penalties_derivative, penaltiessecond_derivative) =
        build_matern_operator_penalty_psi_derivatives(
            centers.view(),
            length_scale,
            spec.nu,
            spec.include_intercept,
            z_opt.as_ref(),
            aniso,
        )?;

    Ok(BasisPsiDerivativeBundle::operator_backed(
        design_operator,
        penalties_derivative,
        penaltiessecond_derivative,
    ))
}

/// Build per-axis ψ_a design-matrix derivatives for anisotropic Matérn terms.
///
/// The optimized coordinates are the raw per-axis log-scales `psi_a`, so the
/// isotropic all-ones direction is part of this coordinate system. For Matérn
/// kernels there is no extra isotropic prefactor, so the raw-`psi` derivatives
/// are exactly the familiar shape-only terms.
pub(crate) fn build_matern_design_psi_aniso_derivatives(
    data: ArrayView2<'_, f64>,
    centers: ArrayView2<'_, f64>,
    length_scale: f64,
    nu: MaternNu,
    eta: &[f64],
    include_intercept: bool,
    z_opt: Option<&Array2<f64>>,
) -> Result<AnisoBasisPsiDerivatives, BasisError> {
    let k = centers.nrows();
    let p_constrained = z_opt.map(|z| z.ncols()).unwrap_or(k);
    let n_poly = usize::from(include_intercept);
    let p_smooth = p_constrained + n_poly;
    build_aniso_design_psi_derivatives_shared(
        data,
        centers,
        eta,
        p_smooth,
        z_opt.cloned(),
        None,
        n_poly,
        RadialScalarKind::Matern { length_scale, nu },
        DesignKernelChart::IDENTITY,
    )
}

/// Build per-axis ψ_a derivatives for anisotropic Matérn terms, including
/// both design-matrix and penalty derivatives.
///
/// For each axis a (0..d), produces exact first and second derivatives.
pub fn build_matern_basis_log_kappa_aniso_derivatives(
    data: ArrayView2<'_, f64>,
    spec: &MaternBasisSpec,
) -> Result<AnisoBasisPsiDerivatives, BasisError> {
    if spec.aniso_log_scales.is_none() {
        return Err(BasisError::InvalidInput(
            "aniso derivatives require aniso_log_scales to be set".to_string(),
        ));
    }
    let dim = data.ncols();

    let MaternGeometry {
        length_scale,
        centers,
        aniso,
        transform: z_opt,
        ..
    } = matern_geometry(data, spec, AnisoSeedMode::Literal)?;
    let eta = aniso.as_deref().ok_or_else(|| {
        BasisError::InvalidInput(
            "aniso derivatives require resolved aniso_log_scales from the value build".to_string(),
        )
    })?;
    if eta.len() != dim {
        crate::bail_dim_basis!(
            "resolved aniso_log_scales length {} != data dimension {dim}",
            eta.len()
        );
    }

    let mut result = build_matern_design_psi_aniso_derivatives(
        data,
        centers.view(),
        length_scale,
        spec.nu,
        eta,
        spec.include_intercept,
        z_opt.as_ref(),
    )?;

    let (per_axis, cross_pairs, cross_provider) = build_matern_operator_penalty_aniso_derivatives(
        centers.view(),
        length_scale,
        spec.nu,
        spec.include_intercept,
        z_opt.as_ref(),
        eta,
    )?;
    (result.penalties_first, result.penalties_second_diag) = per_axis.into_iter().unzip();
    result.penalties_cross_pairs = cross_pairs;
    result.penalties_cross_provider = Some(cross_provider);

    // gam#1376 — NO cross-axis centering of the per-axis ψ derivatives.
    //
    // The κ-optimizer's per-axis coordinate is the RAW `psi_a`, decoded by
    // `spatial_term_psi_to_length_scale_and_aniso` into BOTH halves of the
    // metric at once: the global length scale `ℓ = exp(−mean(psi))` AND the
    // centered contrast `eta_a = psi_a − mean(psi)` (which is then passed as
    // `aniso_log_scales`, already mean-zero). In the kernel argument these two
    // recombine. The Matérn design uses `x = r/ℓ` with the centered-contrast
    // distance `r = √(Σ_a exp(2·eta_a)·h_a²)` (`aniso_distance_and_components`,
    // `centered_aniso_metric_weights`), so
    //
    //   x² = r²/ℓ² = Σ_a exp(2·(psi_a − mean(psi)))·exp(2·mean(psi))·h_a²
    //              = Σ_a exp(2·psi_a)·h_a²,
    //
    // i.e. the `mean(psi)` cancels EXACTLY and the effective per-axis exponent
    // is the raw `psi_a`. Therefore the criterion derivative w.r.t. the
    // optimizer coordinate `psi_a` is the NATIVE, un-centered per-axis ψ
    // derivative `∂φ/∂psi_a = q·s_a` that the per-axis builders already produce
    // (`design_first`, `penalties_first`, `penalties_second_diag`, and the cross
    // provider).
    //
    // An earlier #1376 change installed the centering projection
    // `P = I − 11ᵀ/d` (∂F/∂η_a = ∂F/∂ψ_a − (1/d)Σ_b ∂F/∂ψ_b) on the reasoning
    // that a uniform η-shift is a no-op of the centered metric. That reasoning
    // omits the length-scale half of the coordinate map: a uniform shift of the
    // optimizer coordinate `psi` is NOT a no-op — it rescales `ℓ`. P annihilated
    // the all-ones (global-scale) direction, making the analytic outer gradient
    // sum-zero / antisymmetric while the FD of the full criterion (which moves
    // raw `psi`, hence both `ℓ` and the contrast) is not, yielding the rel≈0.85
    // FD gap. Removing the projection restores agreement; the per-axis contrast
    // `g_signal − g_noise` (an FD-visible descent direction) is unchanged by the
    // removal, since centering only subtracts a common mean from every axis.

    Ok(result)
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod matern_rough_kernel_log_kappa_alignment_tests {
    use super::*;
    use ndarray::Array2;

    fn centers_1d() -> Array2<f64> {
        Array2::from_shape_vec((6, 1), vec![0.0, 0.15, 0.4, 0.55, 0.8, 1.0]).expect("6x1 centers")
    }

    fn rough_spec(centers: &Array2<f64>, log_kappa: f64) -> MaternBasisSpec {
        MaternBasisSpec {
            center_strategy: CenterStrategy::UserProvided(centers.clone()),
            periodic: None,
            length_scale: MaternLengthScale::fixed((-log_kappa).exp()),
            nu: MaternNu::Half,
            include_intercept: false,
            identifiability: Default::default(),
            aniso_log_scales: None,
        }
    }

    fn forward_penalties(centers: &Array2<f64>, log_kappa: f64) -> Vec<Array2<f64>> {
        build_matern_basis(centers.view(), &rough_spec(centers, log_kappa))
            .expect("ν = 1/2 Matérn basis in 1-D")
            .active_penalties
            .into_iter()
            .map(|penalty| penalty.matrix)
            .collect()
    }

    fn max_abs(a: &Array2<f64>) -> f64 {
        a.iter().fold(0.0_f64, |m, &v| m.max(v.abs()))
    }

    /// ν = 1/2 keeps only the mass operator (#707), so the non-double-penalty
    /// κ-derivative bundle must carry exactly the forward active blocks — not the
    /// canonical tension/stiffness blocks the forward build never has, which the
    /// positional `penalty_start + j` numbering downstream would attach to other
    /// penalties — and the surviving block must be the derivative of the forward
    /// penalty.
    #[test]
    fn rough_matern_log_kappa_derivatives_align_with_forward_penalties() {
        let centers = centers_1d();
        let log_kappa: f64 = 0.4;
        let bundle = build_matern_basis_log_kappa_derivatives(
            centers.view(),
            &rough_spec(&centers, log_kappa),
        )
        .expect("ν = 1/2 κ-derivative bundle");
        let first = bundle.first.penalties_derivative;
        let second = bundle.second.penaltiessecond_derivative;
        let center = forward_penalties(&centers, log_kappa);
        assert_eq!(center.len(), 1, "ν = 1/2 keeps the mass operator alone");
        assert_eq!(
            first.len(),
            center.len(),
            "first-derivative blocks must match the forward list"
        );
        assert_eq!(
            second.len(),
            center.len(),
            "second-derivative blocks must match the forward list"
        );

        let h = 1e-4;
        let plus = forward_penalties(&centers, log_kappa + h);
        let minus = forward_penalties(&centers, log_kappa - h);
        let fd_first = (&plus[0] - &minus[0]) / (2.0 * h);
        let fd_second = (&plus[0] - &(&center[0] * 2.0) + &minus[0]) / (h * h);
        let first_gap = max_abs(&(&first[0].matrix - &fd_first));
        let second_gap = max_abs(&(&second[0].matrix - &fd_second));
        let first_scale = max_abs(&fd_first).max(1.0);
        let second_scale = max_abs(&fd_second).max(1.0);
        assert!(first_gap < 1e-5 * first_scale, "∂S₀/∂ψ gap {first_gap:.3e}");
        assert!(
            second_gap < 1e-3 * second_scale,
            "∂²S₀/∂ψ² gap {second_gap:.3e}"
        );
    }

    /// A sweep of any size evaluates the Matérn jets pair by pair, so every entry of
    /// the design derivatives carries its own rounding, not that of an interpolation
    /// over all radii.
    #[test]
    fn matern_log_kappa_design_derivatives_are_exact_in_a_large_sweep() {
        let (n, k, length_scale, nu) = (400, 50, 0.2, MaternNu::FiveHalves);
        assert!(n * k >= RADIAL_PROFILE_MIN_PAIRS);
        let data = Array2::from_shape_fn((n, 1), |(i, _)| 1e-3 + i as f64 / (n - 1) as f64);
        let centers = Array2::from_shape_fn((k, 1), |(j, _)| j as f64 / (k - 1) as f64);
        let spec = MaternBasisSpec {
            nu,
            length_scale: MaternLengthScale::fixed(length_scale),
            identifiability: MaternIdentifiability::FrozenTransform {
                transform: Array2::eye(k),
            },
            ..rough_spec(&centers, 0.0)
        };
        let operator = build_matern_basis_log_kappa_derivatives(data.view(), &spec)
            .expect("Matérn κ-derivative bundle")
            .implicit_operator
            .expect("design derivative operator");
        let first = operator.materialize_first(0).expect("first derivative");
        let second = operator
            .materialize_second_diag(0)
            .expect("second derivative");
        for i in 0..n {
            for j in 0..k {
                let r = (data[[i, 0]] - centers[[j, 0]]).abs();
                // The kernel is (1 + a + a²/3) e^{-a}, and κ ∂a/∂κ = a.
                let a = 5.0_f64.sqrt() * r / length_scale;
                let exact_first = -a * a * (1.0 + a) / 3.0 * (-a).exp();
                let exact_second = a * a * (a * a - 2.0 * a - 2.0) / 3.0 * (-a).exp();
                for (got, exact) in [
                    (first[[i, j]], exact_first),
                    (second[[i, j]], exact_second),
                ] {
                    assert!(
                        (got - exact).abs() <= 1e-14,
                        "pair ({i}, {j}) at r={r}: {got:e} against {exact:e}"
                    );
                }
            }
        }
    }

    /// At a center collision the ν = 1/2 ratio φ'/r takes the value path's exact
    /// 1-D convention (0, constant in ψ), and d > 1 is refused as the forward
    /// collocation builder refuses it — no finite r-floor stands in for either.
    #[test]
    fn rough_matern_collision_ratio_follows_the_value_path_convention() {
        let (_, _, _, ratio, ratio_psi, ratio_psi_psi, _, _, _) =
            matern_operator_psi_triplet(0.0, 0.7, MaternNu::Half, 1)
                .expect("1-D ν = 1/2 collision is defined");
        assert_eq!((ratio, ratio_psi, ratio_psi_psi), (0.0, 0.0, 0.0));
        assert!(matern_operator_psi_triplet(0.0, 0.7, MaternNu::Half, 2).is_err());
    }
}

#[cfg(test)]
mod penalty_normalization_tests {
    use super::*;
    use ndarray::array;

    /// The normalized penalty does not depend on the scale of the raw one, so neither do
    /// its derivatives, down to scales whose square and cube are not representable.
    #[test]
    fn normalized_penalty_derivatives_do_not_depend_on_the_raw_scale() {
        let s = array![[2.0, 0.3, 0.1], [0.3, 1.5, -0.4], [0.1, -0.4, 0.7]];
        let s_a = array![[-1.0, 0.2, 0.5], [0.2, 0.9, 0.3], [0.5, 0.3, -0.6]];
        let s_b = array![[0.4, -0.7, 0.2], [-0.7, 0.1, 0.8], [0.2, 0.8, 1.3]];
        let s_ab = array![[0.6, 0.1, -0.9], [0.1, -1.1, 0.2], [-0.9, 0.2, 0.5]];
        let jets = |scale: f64| {
            let [s, s_a, s_b, s_ab] = [&s, &s_a, &s_b, &s_ab].map(|m| m * scale);
            let (value, first, second, _) = normalize_penaltywith_psi_derivatives(&s, &s_a, &s_ab);
            let cross = normalize_penalty_cross_psi_derivative(&s, &s_a, &s_b, &s_ab);
            [value, first, second, cross]
        };
        let unit = jets(1.0);
        for scale in [1e-90, 1e-110, 1e-150, 1e-160, 1e-200, 1e150] {
            for (order, (scaled, unit)) in jets(scale).iter().zip(&unit).enumerate() {
                for (got, want) in scaled.iter().zip(unit) {
                    assert!(
                        (got - want).abs() <= 1e-12,
                        "scale {scale:e}, jet {order}: {got:e} against {want:e}"
                    );
                }
            }
        }
        let zero = Array2::<f64>::zeros((3, 3));
        let (_, first, second, scale) = normalize_penaltywith_psi_derivatives(&zero, &s_a, &s_ab);
        assert_eq!((first, second, scale), (zero.clone(), zero, 1.0));
    }

    /// At a kernel range far below the centre spacing the tension Gram is tiny, and its
    /// normalized form still moves with the range.
    #[test]
    fn short_range_matern_penalty_derivatives_match_central_differences() {
        let centers = array![[0.0], [0.15], [0.4], [0.5505], [0.8], [1.0]];
        let blocks = |psi: f64| {
            build_matern_operator_penalty_psi_derivatives(
                centers.view(),
                (-psi).exp(),
                MaternNu::FiveHalves,
                false,
                None,
                None,
            )
            .expect("Matérn operator penalty derivatives")
        };
        let h = 1e-5;
        for scaled_spacing in [20.0, 120.0, 180.0, 300.0, 730.0] {
            let psi = (scaled_spacing / (5.0_f64.sqrt() * 0.15)).ln();
            let (_, second) = blocks(psi);
            let (plus, _) = blocks(psi + h);
            let (minus, _) = blocks(psi - h);
            assert_eq!(second.len(), 4, "all four penalties are active");
            for (block, second) in second.iter().enumerate() {
                let difference = (&plus[block].matrix - &minus[block].matrix) / (2.0 * h);
                // The difference itself is good to about 1e-8 here.
                let scale = difference.iter().fold(1e-3_f64, |m, v| m.max(v.abs()));
                for (got, want) in second.matrix.iter().zip(&difference) {
                    assert!(
                        (got - want).abs() <= 1e-4 * scale,
                        "κr = {scaled_spacing}, block {block}: {got:e} against {want:e}"
                    );
                }
            }
        }
    }
}
