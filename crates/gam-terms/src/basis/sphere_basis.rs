use super::sphere_centers::select_spherical_farthest_point_centers;
use super::sphere_kernels::sphere_kernel_partials;
use super::*;

/// The smooth on the sphere that `spec` describes, at the latitudes and longitudes in `data`.
pub fn build_spherical_spline_basis(
    data: ArrayView2<'_, f64>,
    spec: &SphericalSplineBasisSpec,
) -> Result<BasisBuildResult<SphericalSplineBasisSpec>, BasisError> {
    build_spherical_spline_basis_realizing(data, spec, true)
}

/// [`build_spherical_spline_basis`], without penalties where `realize_penalties` is false: a
/// prediction reads the design alone.
pub(crate) fn build_spherical_spline_basis_realizing(
    data: ArrayView2<'_, f64>,
    spec: &SphericalSplineBasisSpec,
    realize_penalties: bool,
) -> Result<BasisBuildResult<SphericalSplineBasisSpec>, BasisError> {
    validate_sphere_request(data, spec)?;
    match spec.method {
        SphereMethod::Harmonic => build_spherical_harmonic_basis(data, spec, realize_penalties),
        SphereMethod::Wahba => build_wahba_basis(data, spec, realize_penalties),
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
            let kernel = sphere_kernel_partials(data, basis.centers.view(), spec, order)?;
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

fn validate_lat_lon_matrix(
    data: ArrayView2<'_, f64>,
    what: &str,
    radians: bool,
) -> Result<(), BasisError> {
    if data.ncols() != 2 {
        crate::bail_dim_basis!(
            "{what} needs two columns, the latitude and the longitude, not {}",
            data.ncols()
        );
    }
    let (highest, unit) =
        if radians { (std::f64::consts::FRAC_PI_2, "radians") } else { (90.0, "degrees") };
    for (row, place) in data.outer_iter().enumerate() {
        let (lat, lon) = (place[0], place[1]);
        if !lat.is_finite() || !lon.is_finite() {
            crate::bail_invalid_basis!(
                "{what} needs finite latitudes and longitudes; row {row} has ({lat}, {lon})"
            );
        }
        if lat.abs() > highest {
            crate::bail_invalid_basis!(
                "{what} has the latitude {lat} in row {row}, and latitudes are from -{highest} to \
                 {highest} {unit}; the latitude comes before the longitude"
            );
        }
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
    realize_penalties: bool,
) -> Result<BasisBuildResult<SphericalSplineBasisSpec>, BasisError> {
    let basis = WahbaBasis::new(sphere_centers(data, spec)?, spec)?;
    let low_degree = |points: ArrayView2<'_, f64>| {
        spherical_harmonics(points, SPHERE_UNPENALIZED_LOW_DEGREE, spec.radians, 0)
            .index_axis_move(Axis(2), 0)
    };
    let kernel = sphere_kernel_partials(data, basis.centers.view(), spec, 0)?;
    let raw_design =
        basis.design(kernel.index_axis(Axis(2), 0), low_degree(data).view());
    let (transform, gauge) = sphere_chart(spec, raw_design.ncols())?;
    let mut candidates = Vec::new();
    if realize_penalties {
        let roughness = ConstructiveQuadratic::try_from_dense_psd(
            symmetrize(&basis.roughness()),
            "Wahba sphere raw roughness",
        )?
        .with_structural_null_frame(basis.free_functions(), "harmonics of the Wahba sphere")?
        .restricted(&gauge, "Wahba sphere identifiability")?;
        let free = if spec.double_penalty { free_functions(&roughness)? } else { None };
        candidates.push(normalize_constructive_penalty_candidate(
            roughness,
            PenaltySource::Primary,
        )?);
        if let Some(free) = free {
            // The ridge measures a function by its values at the centers. In coefficients it would
            // depend on the chart.
            let at_centers = gauge.restrict_design(&basis.design(
                basis.center_kernel.view(),
                low_degree(basis.centers.view()).view(),
            ));
            candidates.push(normalize_constructive_penalty_candidate(
                ridge_on_values(&at_centers, &free, "Wahba sphere null-function ridge")?,
                PenaltySource::DoublePenaltyNullspace,
            )?);
        }
    }
    let design = gauge.restrict_design_owned(raw_design);
    sphere_build_result(design, candidates, spec, basis.centers, None, transform)
}

fn build_spherical_harmonic_basis(
    data: ArrayView2<'_, f64>,
    spec: &SphericalSplineBasisSpec,
    realize_penalties: bool,
) -> Result<BasisBuildResult<SphericalSplineBasisSpec>, BasisError> {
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
    let mut candidates = Vec::new();
    if realize_penalties {
        candidates.push(PenaltyCandidate {
            matrix: ConstructiveQuadratic::try_from_dense_psd(
                Array2::from_diag(&eigenvalues),
                "spherical-harmonic raw roughness",
            )?
            .restricted(&gauge, "spherical-harmonic identifiability")?,
            source: PenaltySource::Primary,
            normalization_scale: 1.0,
        });
    }
    if realize_penalties && spec.double_penalty {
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
) -> Result<BasisBuildResult<SphericalSplineBasisSpec>, BasisError> {
    let penalties = filter_penalty_candidates(candidates)?;
    Ok(BasisBuildResult {
        design: DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(design)),
        affine_offset: None,
        active_penalties: penalties.active,
        dropped_penalties: penalties.dropped,
        spec: SphericalSplineBasisSpec {
            center_strategy: CenterStrategy::UserProvided(centers),
            max_degree,
            identifiability: SphericalSplineIdentifiability::FrozenTransform { transform },
            ..spec.clone()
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
    validate_lat_lon_matrix(centers.view(), "the centers of a smooth on the sphere", spec.radians)?;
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
        let center_kernel = sphere_kernel_partials(centers.view(), centers.view(), spec, 0)?
            .index_axis_move(Axis(2), 0);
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

    /// The functions without a roughness as an orthonormal frame, which are the harmonics.
    fn free_functions(&self) -> Array2<f64> {
        let smooth = self.kernel_basis.ncols();
        Array2::from_shape_fn((smooth + self.harmonics.len(), self.harmonics.len()), |(i, j)| {
            if i == smooth + j { 1.0 } else { 0.0 }
        })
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

pub(crate) fn radians_per_unit(radians: bool) -> f64 {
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
    while columns > (degree * (degree + 2)) as f64 {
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

#[cfg(test)]
mod tests;
