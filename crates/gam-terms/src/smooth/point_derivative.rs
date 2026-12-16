use super::*;
use crate::OriginalUnits;
use crate::basis::{
    CubicRegressionBasis, FixedBasis, FixedDuchonBasis, SphericalSplineIdentifiability,
    duchon_p_from_nullspace_order,
};
use ndarray::Array3;
use ndarray::linalg::general_mat_mul;

/// The derivative of the design of one smooth in the coordinates of its points, for points that
/// are themselves parameters of the fit. Row `i` of the design moves with point `i` alone.
#[derive(Debug)]
pub struct DesignPointDerivative {
    /// `(points, coordinates of a point, columns)`
    partials: Array3<f64>,
}

/// The design of a built smooth is `basis(points · scales) · chart`, and constant columns after it.
struct Realization<'a> {
    basis: FixedBasis,
    scales: Vec<f64>,
    chart: Option<&'a Array2<f64>>,
    constants: usize,
}

/// `points` as the data that a smooth reads, and the rows of which the first coordinate runs
/// backwards there. A point may walk over a pole of a sphere, where a column of latitudes ends: 91
/// degrees on one meridian are 89 degrees on the opposite one.
fn as_data(spec: &SmoothBasisSpec, points: ArrayView2<'_, f64>) -> (Array2<f64>, Vec<usize>) {
    let mut data = points.to_owned();
    let mut backwards = Vec::new();
    if let SmoothBasisSpec::Sphere { spec, .. } = spec {
        let half_turn = if spec.radians { std::f64::consts::PI } else { 180.0 };
        let pole = 0.5 * half_turn;
        for (row, mut point) in data.rows_mut().into_iter().enumerate() {
            if point[0].abs() <= pole {
                continue;
            }
            let from_south = (point[0] + pole).rem_euclid(2.0 * half_turn);
            if from_south <= half_turn {
                point[0] = from_south - pole;
            } else {
                point[0] = (half_turn - from_south) + pole;
                point[1] += half_turn;
                backwards.push(row);
            }
        }
    }
    (data, backwards)
}

impl StandardLatentCoordConfig {
    /// Writes `points` into the columns of `data` from which the smooth of this latent in `spec`
    /// reads them.
    pub fn write_points(
        &self,
        points: &crate::latent::LatentCoordValues,
        spec: &TermCollectionSpec,
        data: &mut Array2<f64>,
    ) {
        let smooth = &spec.smooth_terms[self.term_index.get()].basis;
        let points = as_data(smooth, points.as_matrix().view()).0;
        for (point, &column) in points.columns().into_iter().zip(&self.feature_cols) {
            data.column_mut(column).assign(&point);
        }
    }
}

impl DesignPointDerivative {
    /// `metadata` is that of the built smooth: it has the knots or centers and the chart from the
    /// functions of the basis to the coefficients of the fit.
    pub fn of_smooth(
        spec: &SmoothBasisSpec,
        metadata: &BasisMetadata,
        points: ArrayView2<'_, f64>,
    ) -> Result<Self, BasisError> {
        if let (BasisMetadata::Pca { basis_matrix, .. }, SmoothBasisSpec::Pca { .. }) =
            (metadata, spec)
        {
            let shape = (points.nrows(), basis_matrix.nrows(), basis_matrix.ncols());
            return Ok(Self {
                partials: Array3::from_shape_fn(shape, |(_, axis, column)| {
                    basis_matrix[[axis, column]]
                }),
            });
        }
        let Realization {
            basis,
            scales,
            chart,
            constants,
        } = Realization::new(spec, metadata)?;
        let dim = basis.dim();
        if !basis.is_differentiable() {
            crate::bail_invalid_basis!(
                "this smooth cannot take latent coordinates: its functions have a kink at every \
                 knot or a cone point at every center, and no derivative there; take a B-spline of \
                 degree 2 or more, a Matérn kernel with nu >= 3/2, a Duchon smooth with \
                 2(m + power) - d > 1, or a sphere with m >= 2"
            );
        }
        let functions = basis.columns();
        if let Some(chart) = chart
            && chart.nrows() != functions
        {
            crate::bail_dim_basis!(
                "the chart of this smooth takes {} functions, its basis has {functions}",
                chart.nrows()
            );
        }
        let (mut scaled, backwards) = as_data(spec, points);
        for (mut coordinate, &scale) in scaled.columns_mut().into_iter().zip(&scales) {
            coordinate *= scale;
        }
        let raw = basis.partials(scaled.view(), 1)?;
        let columns = chart.map_or(functions, |chart| chart.ncols());
        let mut partials = Array3::zeros((points.nrows(), dim, columns + constants));
        for (axis, &scale) in scales.iter().enumerate() {
            let raw = raw.index_axis(Axis(2), axis);
            let mut out = partials.slice_mut(s![.., axis, ..columns]);
            match chart {
                Some(chart) => general_mat_mul(scale, &raw, chart, 0.0, &mut out),
                None => out.scaled_add(scale, &raw),
            }
        }
        for row in backwards {
            partials.slice_mut(s![row, 0, ..]).mapv_inplace(|partial| -partial);
        }
        Ok(Self { partials })
    }

    /// How many rows the design has, one for each point.
    pub fn rows(&self) -> usize {
        self.partials.dim().0
    }

    /// How many columns the design of the smooth has.
    pub fn columns(&self) -> usize {
        self.partials.dim().2
    }

    /// How many coordinates all points have together.
    pub fn coordinates(&self) -> usize {
        self.partials.dim().0 * self.partials.dim().1
    }

    /// The one row that moves with a coordinate, and its derivative. The coordinates are numbered
    /// point by point.
    pub fn row(&self, coordinate: usize) -> (usize, ArrayView1<'_, f64>) {
        let dim = self.partials.dim().1;
        let (row, axis) = (coordinate / dim, coordinate % dim);
        (row, self.partials.slice(s![row, axis, ..]))
    }
}

impl<'a> Realization<'a> {
    /// `metadata` alone does not say what was built: that of a smooth with a `by=` variable is the
    /// one of the basis inside it.
    fn new(spec: &SmoothBasisSpec, metadata: &'a BasisMetadata) -> Result<Self, BasisError> {
        // The order of a penalty plays no part in a design.
        let no_penalty = 0;
        let (basis, scale, chart) = match (metadata, spec) {
            (
                BasisMetadata::BSpline1D {
                    knots,
                    identifiability_transform,
                    periodic,
                    degree,
                    anchor_offset_coeffs: None,
                    ..
                },
                SmoothBasisSpec::BSpline1D { spec, .. },
            ) => {
                let degree = degree.unwrap_or(spec.degree);
                let basis = match *periodic {
                    Some((start, period, functions)) => {
                        let circle = (start, start + period);
                        FixedBasis::closed_bspline(circle, functions, degree, no_penalty)?
                    }
                    None => FixedBasis::bspline(knots.clone(), degree, no_penalty)?,
                };
                (basis, 1.0, identifiability_transform)
            }
            (
                BasisMetadata::CubicRegression1D {
                    knots,
                    identifiability_transform,
                },
                SmoothBasisSpec::BSpline1D { .. },
            ) => {
                let basis = CubicRegressionBasis::new(knots.clone())?;
                (FixedBasis::CubicRegression(basis), 1.0, identifiability_transform)
            }
            (
                BasisMetadata::TensorBSpline {
                    knots,
                    degrees,
                    periods,
                    is_cr,
                    identifiability_transform,
                    ..
                },
                SmoothBasisSpec::TensorBSpline { .. },
            ) => {
                let margin = |axis: usize| {
                    let (knots, degree) = (&knots[axis], degrees[axis]);
                    if is_cr[axis] {
                        return CubicRegressionBasis::new(knots.clone())
                            .map(FixedBasis::CubicRegression);
                    }
                    match periods[axis] {
                        Some(period) => {
                            let circle = (knots[0], knots[0] + period);
                            FixedBasis::closed_bspline(circle, knots.len(), degree, no_penalty)
                        }
                        None => FixedBasis::bspline(knots.clone(), degree, no_penalty),
                    }
                };
                let margins = (0..knots.len()).map(margin).collect::<Result<_, _>>()?;
                (FixedBasis::Tensor(margins), 1.0, identifiability_transform)
            }
            (
                BasisMetadata::Duchon {
                    centers,
                    length_scale,
                    periodic,
                    power,
                    nullspace_order,
                    identifiability_transform,
                    input_scale,
                    aniso_log_scales,
                    radial_reparam,
                    spectral_basis,
                    ..
                },
                // A thin-plate smooth with few centers becomes a Duchon smooth.
                SmoothBasisSpec::Duchon { .. } | SmoothBasisSpec::ThinPlate { .. },
            ) if aniso_log_scales.iter().flatten().all(|&eta| eta == 0.0) => {
                let standardized =
                    |length| input_scale.to_standardized_units(length).standardized_value();
                let periods: Vec<Option<f64>> = match periodic {
                    Some(periods) => periods
                        .iter()
                        .map(|period| period.map(|period| standardized(OriginalUnits::new(period))))
                        .collect(),
                    None => vec![None; centers.ncols()],
                };
                let open = periods.iter().all(Option::is_none);
                let mut basis = FixedDuchonBasis::new(
                    centers.view(),
                    duchon_p_from_nullspace_order(*nullspace_order),
                    &periods,
                    length_scale.map(standardized),
                    open.then_some(*power),
                )?;
                match (
                    spectral_basis.as_ref().and_then(|basis| basis.kernel_transform()),
                    radial_reparam,
                ) {
                    (Some(functions), _) => basis.z = functions.clone(),
                    (None, Some(rotation)) => basis.z = basis.z.dot(rotation),
                    (None, None) => {}
                }
                (
                    FixedBasis::Duchon(basis),
                    input_scale.reciprocal(),
                    identifiability_transform,
                )
            }
            (
                BasisMetadata::Matern {
                    centers,
                    length_scale,
                    periodic,
                    nu,
                    include_intercept,
                    identifiability_transform,
                    input_scale,
                    aniso_log_scales,
                },
                SmoothBasisSpec::Matern { .. },
            ) if periodic.iter().flatten().all(Option::is_none) => {
                let stretch: Vec<f64> = match aniso_log_scales {
                    Some(etas) => etas.iter().map(|eta| eta.exp()).collect(),
                    None => vec![1.0; centers.ncols()],
                };
                let basis = FixedBasis::matern(
                    centers * &ArrayView1::from(&stretch),
                    *nu,
                    input_scale
                        .to_standardized_units(*length_scale)
                        .standardized_value(),
                )?;
                return Ok(Self {
                    basis,
                    scales: stretch
                        .iter()
                        .map(|stretch| stretch * input_scale.reciprocal())
                        .collect(),
                    chart: identifiability_transform.as_ref(),
                    constants: usize::from(*include_intercept),
                });
            }
            (
                BasisMetadata::Sphere {
                    centers,
                    penalty_order,
                    method,
                    max_degree,
                    wahba_kernel,
                    constraint_transform,
                },
                SmoothBasisSpec::Sphere { spec, .. },
            ) => {
                let basis = FixedBasis::sphere(SphericalSplineBasisSpec {
                    center_strategy: CenterStrategy::UserProvided(centers.clone()),
                    penalty_order: *penalty_order,
                    double_penalty: false,
                    radians: spec.radians,
                    method: *method,
                    max_degree: *max_degree,
                    wahba_kernel: *wahba_kernel,
                    identifiability: SphericalSplineIdentifiability::CenterSumToZero,
                    adaptive_degree: false,
                })?;
                (basis, 1.0, constraint_transform)
            }
            _ => crate::bail_invalid_basis!(
                "latent coordinates go into a B-spline without a fixed end value, a cubic \
                 regression spline, a tensor product of these, a Duchon smooth without scales per \
                 axis, a Matérn smooth without a period, a sphere or a projection, not into this \
                 {} smooth",
                spec.structural_kind()
            ),
        };
        Ok(Self {
            scales: vec![scale; basis.dim()],
            basis,
            chart: chart.as_ref(),
            constants: 0,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::formula_dsl::parse_formula;
    use crate::term_builder::build_termspec;
    use gam_data::{ColumnKindTag, DataSchema, EncodedDataset, SchemaColumn};

    /// Each column with the interval that it fills, at rates that no two columns share.
    const COLUMNS: [(&str, f64, f64); 6] = [
        ("y", 0.0, 1.0),
        ("x", 0.0, 1.0),
        ("z", -1.0, 2.0),
        ("w", 2.0, 4.0),
        ("lat", -60.0, 60.0),
        ("lon", -150.0, 150.0),
    ];

    fn table() -> EncodedDataset {
        let values = Array2::from_shape_fn((60, COLUMNS.len()), |(row, column)| {
            let (_, low, high) = COLUMNS[column];
            low + (high - low) * ((row + 1) as f64 * (2.0 + column as f64).sqrt()).fract()
        });
        let columns = COLUMNS.map(|(name, ..)| SchemaColumn {
            name: name.to_string(),
            kind: ColumnKindTag::Continuous,
            levels: vec![],
        });
        EncodedDataset {
            headers: COLUMNS.map(|(name, ..)| name.to_string()).to_vec(),
            schema: DataSchema { columns: columns.to_vec() },
            column_kinds: vec![ColumnKindTag::Continuous; COLUMNS.len()],
            values,
        }
    }

    fn spec(term: &str) -> TermCollectionSpec {
        let data = table();
        let terms = parse_formula(&format!("y ~ {term}")).expect(term).terms;
        let mut spec =
            build_termspec(&terms, &data, &data.column_map(), &mut Vec::new()).expect(term);
        if let SmoothBasisSpec::Matern { spec, .. } = &mut spec.smooth_terms[0].basis
            && let Some(etas) = &mut spec.aniso_log_scales
        {
            *etas = vec![0.4, -0.4];
        }
        spec
    }

    /// The columns of the one smooth of `spec`, and what was built for them.
    fn build(data: &Array2<f64>, spec: &TermCollectionSpec) -> (Array2<f64>, TermCollectionDesign) {
        let term = &spec.smooth_terms[0];
        let features = smooth_term_feature_cols(term);
        let points = as_data(&term.basis, data.select(Axis(1), &features).view()).0;
        let mut data = data.clone();
        for (point, feature) in points.columns().into_iter().zip(features) {
            data.column_mut(feature).assign(&point);
        }
        let built = build_term_collection_design(data.view(), spec).expect("a design");
        let first = built.design.ncols() - built.smooth.total_smooth_cols();
        (built.design.to_dense().slice(s![.., first..]).to_owned(), built)
    }

    fn derivative(
        data: &Array2<f64>,
        spec: &TermCollectionSpec,
        built: &TermCollectionDesign,
    ) -> Result<DesignPointDerivative, BasisError> {
        let term = &spec.smooth_terms[0];
        let points = data.select(Axis(1), &smooth_term_feature_cols(term));
        let metadata = &built.smooth.terms[0].metadata;
        DesignPointDerivative::of_smooth(&term.basis, metadata, points.view())
    }

    /// A fit builds its frozen terms again whenever it moves the points. The points here are the
    /// data, which has centers and knots among its rows, and then points of which some lie outside
    /// the range of the data and some over a pole.
    #[test]
    fn it_is_the_derivative_of_the_design_that_a_fit_builds_again() {
        for term in [
            "s(x)",
            "s(x, bs=ps, degree=2)",
            "s(x, bs=cr, k=6)",
            "s(x, bs=cyclic, k=9, period=1.5, origin=-0.1)",
            "te(x, z)",
            "te(x, z, bs=[cyclic, cr], k=[6, 5], period=[1.5, none])",
            "ti(x, z, k=5)",
            "duchon(x, centers=9)",
            "duchon(x, centers=8, period=1.5)",
            "duchon(x, z, centers=12)",
            "duchon(x, z, centers=12, order=1, power=0)",
            "duchon(x, z, centers=12, order=1, power=0.75)",
            "duchon(x, z, centers=14, order=2, power=0)",
            "duchon(x, z, centers=12, order=1, power=1, length_scale=0.8)",
            "duchon(x, z, centers=12, order=1, power=0, period=[1.5, none])",
            "duchon(x, z, centers=12, order=1, power=0, period=[1.5, 4])",
            "duchon(x, z, centers=20, rank=8)",
            "duchon(x, z, w, centers=15)",
            "matern(x, z, centers=8, nu=1.5, length_scale=0.6)",
            "matern(x, z, centers=8, nu=2.5, include_intercept=true)",
            "matern(x, z, centers=8, nu=2.5, scale_dims=true)",
            "sphere(lat, lon, centers=12)",
            "sphere(lat, lon, degree=4)",
            "pca(x, z, basis=[[1, 0.5], [-1, 2]])",
        ] {
            let data = table().values;
            let spec = spec(term);
            let frozen = freeze_term_collection_from_design(&spec, &build(&data, &spec).1)
                .expect("a frozen term");
            let features = smooth_term_feature_cols(&frozen.smooth_terms[0]);
            for stretch in [1.0, 2.0] {
                let data = &data * stretch;
                let (design, built) = build(&data, &frozen);
                let exact = derivative(&data, &frozen, &built).expect(term);
                assert_eq!((exact.rows(), exact.columns()), design.dim(), "{term}");
                assert_eq!(exact.coordinates(), design.nrows() * features.len(), "{term}");
                for (axis, &feature) in features.iter().enumerate() {
                    let (_, low, high) = COLUMNS[feature];
                    let step = 1e-6 * (high - low);
                    let moved = |step: f64| {
                        let mut data = data.clone();
                        data.column_mut(feature).mapv_inplace(|value| value + step);
                        build(&data, &frozen).0
                    };
                    let difference = (moved(step) - moved(-step)) / (2.0 * step);
                    let size = difference.iter().fold(0.0_f64, |size, value| size.max(value.abs()));
                    assert!(size > 0.0, "{term}");
                    for (row, difference) in difference.rows().into_iter().enumerate() {
                        let (moving, exact) = exact.row(row * features.len() + axis);
                        assert_eq!(moving, row, "{term}");
                        let gaps = &exact - &difference;
                        let gap = gaps.iter().fold(0.0_f64, |gap, value| gap.max(value.abs()));
                        assert!(
                            gap <= 1e-5 * size,
                            "{term}, points times {stretch}, axis {axis}, row {row}: \
                             gap {gap:e}, size {size:e}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn a_point_may_walk_over_a_pole() {
        let degrees = spec("sphere(lat, lon, degree=4)").smooth_terms.remove(0).basis;
        let mut radians = degrees.clone();
        let SmoothBasisSpec::Sphere { spec: sphere, .. } = &mut radians else {
            panic!("not a sphere");
        };
        sphere.radians = true;
        for (point, same, turned) in [
            ([-90.0, 7.0], [-90.0, 7.0], false),
            ([91.0, 10.0], [89.0, 190.0], true),
            ([-100.0, 0.0], [-80.0, 180.0], true),
            ([181.0, 0.0], [-1.0, 180.0], true),
            ([270.0, 5.0], [-90.0, 5.0], false),
            ([400.0, 5.0], [40.0, 5.0], false),
        ] {
            let moved = as_data(&degrees, ndarray::aview2(&[point]));
            assert_eq!(moved, (ndarray::arr2(&[same]), vec![0; usize::from(turned)]));
        }
        let pole = std::f64::consts::FRAC_PI_2;
        for latitude in [pole.next_up(), (-pole).next_down(), 3.0 * pole, -3.0 * pole, 1e9] {
            let (data, _) = as_data(&radians, ndarray::aview2(&[[latitude, 0.0]]));
            assert!(data[[0, 0]].abs() <= pole, "{latitude}: {data}");
            assert!((data[[0, 0]].sin() - latitude.sin()).abs() < 1e-6, "{latitude}: {data}");
        }
    }

    /// Without a gradient at every point there is none for a fit that moves the points.
    #[test]
    fn a_smooth_without_a_derivative_everywhere_is_refused() {
        let data = table().values;
        for (term, reason) in [
            ("s(x, bs=ps, degree=1, penalty_order=1)", "a kink at every knot"),
            ("duchon(x, centers=9, order=0)", "cone point"),
            ("matern(x, z, centers=8, nu=0.5, length_scale=0.6)", "cone point"),
            ("sphere(lat, lon, centers=12, penalty_order=1)", "cone point"),
            ("s(x, z)", "not into this thin_plate smooth"),
            ("s(x, bs=cr, by=w)", "not into this by_variable smooth"),
            ("duchon(x, centers=9, by=w)", "not into this by_variable smooth"),
        ] {
            let spec = spec(term);
            let refused = derivative(&data, &spec, &build(&data, &spec).1);
            let error = refused.expect_err(term).to_string();
            assert!(error.contains(reason), "{term}: {error}");
        }
    }
}
