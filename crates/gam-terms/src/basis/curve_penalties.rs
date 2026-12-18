//! The penalties of a one-dimensional smooth: its roughness and, with a double
//! penalty, a ridge on the functions the roughness leaves free.
//!
//! The ridge charges `∫(Πf)²`, where `Πf` is a function without roughness that
//! stands for `f`. `Π` is defined by functionals of `f`, so the charge belongs to
//! the function and not to its coefficients (SPEC rule 5): it is the same in every
//! coefficient chart. A ridge that projects the coefficients onto the null space
//! instead changes when the basis functions are rescaled.
//!
//! On an open interval `Πf` is the free function with the same mean derivatives
//! `∫f^{(ν)}/(b − a)` as `f`. A centered smooth of order 2 has one free function,
//! the line, and its functional is the mean slope `(f(b) − f(a))/(b − a)` (#1561):
//! a curve whose ends agree is not charged. The alternatives do worse. The `L²`
//! projection charges the sine modes, and the mean end slope charges the steep
//! ends of any curve (#1266). On a circle `Π` is the `L²` projection onto the free
//! functions, which are the constant and the fundamental.
//!
//! The ridge has full rank on the free functions, so `log|λ₁S + λ₂R|` is
//! `rank(S)·ρ₁ + rank(R)·ρ₂ + const`. It also charges curves whose mean
//! derivatives are not zero, so `S·R` is not zero.

use super::*;
use gam_linalg::faer_ndarray::{FaerLu, FaerSvd};

/// The penalties of a one-dimensional smooth on its raw coefficients.
pub(crate) struct CurvePenalties {
    roughness: ConstructiveQuadratic,
    null_charge: Option<NullCharge>,
}

struct NullCharge {
    /// Energy factor of `∫f²`.
    mass: Array2<f64>,
    /// Rows of functionals that tell the free functions apart, or `None` for
    /// their `L²` products with `f`.
    functionals: Option<Array2<f64>>,
}

impl CurvePenalties {
    /// B-splines on an interval, with `∫(f^{(order)})²`. `chart` maps the
    /// smooth's own coefficients to those of the B-splines.
    pub(crate) fn open(
        knots: &Array1<f64>,
        degree: usize,
        order: usize,
        double_penalty: bool,
        chart: Option<&Array2<f64>>,
    ) -> Result<Self, BasisError> {
        let in_chart = |rows: Array2<f64>| match chart {
            Some(chart) => fast_ab(&rows, chart),
            None => rows,
        };
        let roughness = ConstructiveQuadratic::from_energy_factor(
            in_chart(bspline_derivative_penalty_factor(
                knots.view(),
                degree,
                order,
            )?),
            "B-spline roughness",
        )?;
        let null_charge = if double_penalty {
            let mass = bspline_mass_factor(knots.view(), degree)?;
            let functionals = mean_derivative_rows(knots, degree, order, &mass)?;
            Some(NullCharge {
                mass: in_chart(mass),
                functionals: Some(in_chart(functionals)),
            })
        } else {
            None
        };
        Ok(Self {
            roughness,
            null_charge,
        })
    }

    /// A natural cubic regression spline on its values at `knots`.
    ///
    /// Its free functions are declared: on two knots there are no others, and a rank
    /// test would take the rounding of their curvature for roughness.
    pub(crate) fn natural_cubic(
        knots: &Array1<f64>,
        double_penalty: bool,
    ) -> Result<Self, BasisError> {
        let (spline_knots, chart) = natural_cubic_chart(knots)?;
        let Self { roughness, null_charge } =
            Self::open(&spline_knots, 3, 2, double_penalty, Some(&chart))?;
        Ok(Self {
            roughness: roughness
                .with_structural_null_frame(lines_at(knots), "cubic regression roughness")?,
            null_charge,
        })
    }

    /// B-splines on a circle.
    ///
    /// The smoothest periodic functions are the constant and the fundamental
    /// harmonic, so roughness of order `m ≥ 2` is the harmonic roughness
    /// `∮(f^{(m)} + ω²(f − f̄)^{(m−2)})²` (`cyclic_bspline_harmonic_penalty_factor`),
    /// which leaves exactly `{1, sin ωθ, cos ωθ}` free, as `∫(f'')²` leaves
    /// `{1, x}` free on an interval. `∮(f^{(m)})²` would charge the fundamental,
    /// and one `λ` could not keep a strong slow cycle without its harmonics too.
    /// Order 1 has no harmonic form and keeps `∮(f')²`.
    ///
    /// The free functions are declared, not measured: on the spline chart the
    /// fundamental keeps alias energy at the frequencies `1 ± K, 1 ± 2K, …`, which
    /// is small but above any rank cutoff (#2445).
    ///
    /// The ridge is needed even where centering leaves it nothing to charge. With
    /// `identifiability='none'` the constant survives and is aliased with the
    /// intercept, which the rank audit refuses unless it is penalized (#2783).
    pub(crate) fn cyclic(
        degree: usize,
        order: usize,
        period: f64,
        num_basis: usize,
        double_penalty: bool,
    ) -> Result<Self, BasisError> {
        let context = "cyclic B-spline roughness";
        let roughness = if order >= 2 {
            ConstructiveQuadratic::from_energy_factor(
                cyclic_bspline_harmonic_penalty_factor(degree, num_basis, period, order)?,
                context,
            )?
            .with_structural_null_frame(cyclic_harmonic_null_frame(num_basis)?, context)?
        } else {
            ConstructiveQuadratic::from_energy_factor(
                cyclic_bspline_derivative_penalty_factor(degree, num_basis, period, order)?,
                context,
            )?
        };
        let null_charge = if double_penalty {
            Some(NullCharge {
                mass: cyclic_mass_factor(degree, num_basis, period)?,
                functionals: None,
            })
        } else {
            None
        };
        Ok(Self {
            roughness,
            null_charge,
        })
    }

    /// The penalties in the chart `β = T·θ`, each with unit Frobenius norm. That is
    /// the scale the brackets and the prior of λ are set for (#1365, #1266); the
    /// fit at the REML optimum does not depend on it.
    pub(crate) fn in_chart(
        &self,
        transform: Option<&Array2<f64>>,
    ) -> Result<FilteredPenalties, BasisError> {
        let roughness = self.roughness_in_chart(transform)?;
        let ridge = self.ridge_in_chart(&roughness, transform)?;
        let mut candidates = vec![normalize_constructive_penalty_candidate(
            roughness,
            PenaltySource::Primary,
        )?];
        candidates.extend(ridge);
        filter_penalty_candidates(candidates)
    }

    fn roughness_in_chart(
        &self,
        transform: Option<&Array2<f64>>,
    ) -> Result<ConstructiveQuadratic, BasisError> {
        let Some(transform) = transform else {
            return Ok(self.roughness.clone());
        };
        if transform.nrows() != self.roughness.ncols() {
            crate::bail_dim_basis!(
                "the chart of a one-dimensional smooth has {} rows for {} basis functions",
                transform.nrows(),
                self.roughness.ncols()
            );
        }
        let gauge = gam_problem::Gauge::from_block_transforms(&[transform.clone()]);
        self.roughness
            .restricted(&gauge, "roughness in the smooth's chart")
    }

    /// The ridge on what `roughness`, already in the chart, leaves free there. It
    /// is zero, and later dropped, where nothing is left.
    fn ridge_in_chart(
        &self,
        roughness: &ConstructiveQuadratic,
        transform: Option<&Array2<f64>>,
    ) -> Result<Option<PenaltyCandidate>, BasisError> {
        let Some(charge) = &self.null_charge else {
            return Ok(None);
        };
        let in_chart = |rows: &Array2<f64>| match transform {
            Some(transform) => fast_ab(rows, transform),
            None => rows.clone(),
        };
        let ridge = match free_functions(roughness)? {
            Some(free) => free_function_ridge(
                &free,
                &in_chart(&charge.mass),
                charge.functionals.as_ref().map(in_chart).as_ref(),
            )?,
            None => ConstructiveQuadratic::zero(roughness.ncols()),
        };
        normalize_constructive_penalty_candidate(ridge, PenaltySource::DoublePenaltyNullspace)
            .map(Some)
    }
}

/// The values of the straight lines at `knots`, as an orthonormal frame.
fn lines_at(knots: &Array1<f64>) -> Array2<f64> {
    let count = knots.len();
    let (first, last) = (knots[0], knots[count - 1]);
    let mut slope = knots.mapv(|knot| (knot - first) / (last - first));
    for _ in 0..gam_math::roundoff::GRAM_SCHMIDT_PASSES {
        let mean = slope.sum() / count as f64;
        slope -= mean;
    }
    let size = slope.dot(&slope).sqrt();
    slope /= size;
    let constant = (count as f64).sqrt().recip();
    Array2::from_shape_fn((count, 2), |(knot, function)| {
        if function == 0 { constant } else { slope[knot] }
    })
}

/// `R` with `βᵀRβ = ∫(Πf)²`: `Πf` is the combination of the `free` functions that
/// agrees with `f` on as many of the functionals as there are free functions.
///
/// Where constraints leave fewer free functions than functionals, those that
/// tell the free functions apart most clearly are used. Their size is measured on
/// free functions of unit `L²` norm, so the choice does not depend on the chart.
fn free_function_ridge(
    free: &Array2<f64>,
    mass: &Array2<f64>,
    functionals: Option<&Array2<f64>>,
) -> Result<ConstructiveQuadratic, BasisError> {
    let count = free.ncols();
    let (_, singular, right) = fast_ab(mass, free)
        .svd(false, true)
        .map_err(BasisError::LinalgError)?;
    let right = right.ok_or_else(|| {
        BasisError::InvalidInput("the free functions' singular vectors are missing".to_string())
    })?;
    let mut unit = fast_abt(free, &right);
    for (mut function, norm) in unit.columns_mut().into_iter().zip(&singular) {
        function /= *norm;
    }
    let moments;
    // At very large bases the rank cutoff can count more free functions than the
    // roughness has; their `L²` products tell those apart too.
    let functionals = match functionals {
        Some(functionals) if functionals.nrows() >= count => functionals,
        _ => {
            moments = fast_atb(&fast_ab(mass, &unit), mass);
            &moments
        }
    };
    let on_free = fast_ab(functionals, &unit);
    let chosen = clearest_rows(&on_free);
    let system = faer::Mat::<f64>::from_fn(count, count, |row, column| {
        on_free[[chosen[row], column]]
    });
    let values = faer::Mat::<f64>::from_fn(count, functionals.ncols(), |row, column| {
        functionals[[chosen[row], column]]
    });
    let part = FaerLu::new(system.as_ref())
        .map_err(|column| {
            BasisError::InvalidInput(format!(
                "the double penalty's functionals do not determine free function {column}"
            ))
        })?
        .solve(values.as_ref());
    ConstructiveQuadratic::from_energy_factor(
        Array2::from_shape_fn((count, functionals.ncols()), |(row, column)| {
            part[(row, column)]
        }),
        "ridge on the functions without roughness",
    )
}

/// As many rows as there are columns, each the largest after removing its part
/// along the rows already taken.
fn clearest_rows(rows: &Array2<f64>) -> Vec<usize> {
    let mut rest = rows.clone();
    let mut chosen = Vec::with_capacity(rows.ncols());
    for _ in 0..rows.ncols().min(rows.nrows()) {
        let mut best = (0, 0.0_f64);
        for (index, row) in rest.rows().into_iter().enumerate() {
            let size = row.dot(&row);
            if size > best.1 && !chosen.contains(&index) {
                best = (index, size);
            }
        }
        let direction = rest.row(best.0).mapv(|value| value / best.1.sqrt());
        for mut row in rest.rows_mut() {
            let along = row.dot(&direction);
            row.scaled_add(-along, &direction);
        }
        chosen.push(best.0);
    }
    chosen
}

/// The mean of `f^{(ν)}` over the interval for `ν = 0 … order − 1`, times the
/// `ν`-th power of the interval's length, as rows over the raw coefficients.
fn mean_derivative_rows(
    knots: &Array1<f64>,
    degree: usize,
    order: usize,
    mass: &Array2<f64>,
) -> Result<Array2<f64>, BasisError> {
    let (left, right) = BsplineRows::new(knots.view(), degree, 0)?.domain();
    let length = right - left;
    let mut rows = Array2::<f64>::zeros((order, mass.ncols()));
    // The basis functions sum to one, so `∫Bᵢ = Σⱼ ∫BᵢBⱼ`.
    rows.row_mut(0)
        .assign(&(mass.t().dot(&mass.sum_axis(Axis(1))) / length));
    for nu in 1..order {
        let step = bspline_endpoint_row(knots, degree, nu - 1, true)?
            - bspline_endpoint_row(knots, degree, nu - 1, false)?;
        rows.row_mut(nu)
            .assign(&(step * length.powi(nu as i32 - 1)));
    }
    Ok(rows)
}

/// Give a one-dimensional smooth that a collection placed in its own chart the
/// ridge of that chart, as the frozen replay of the saved smooth builds it.
/// `metadata` carries the placed chart.
pub(crate) fn with_placed_curve_ridge(
    mut candidates: Vec<PenaltyCandidate>,
    spec: &BSplineBasisSpec,
    metadata: &BasisMetadata,
) -> Result<Vec<PenaltyCandidate>, BasisError> {
    if !spec.double_penalty {
        return Ok(candidates);
    }
    let (penalties, transform) = match metadata {
        BasisMetadata::BSpline1D {
            knots,
            identifiability_transform: Some(transform),
            periodic,
            degree,
            ..
        } => {
            let (degree, order) = (degree.unwrap_or(spec.degree), spec.penalty_order);
            let penalties = match *periodic {
                Some((_, period, num_basis)) => {
                    CurvePenalties::cyclic(degree, order, period, num_basis, true)?
                }
                None => CurvePenalties::open(knots, degree, order, true, None)?,
            };
            (penalties, transform)
        }
        BasisMetadata::CubicRegression1D {
            knots,
            identifiability_transform: Some(transform),
        } => (CurvePenalties::natural_cubic(knots, true)?, transform),
        _ => return Ok(candidates),
    };
    let roughness = penalties.roughness_in_chart(Some(transform))?;
    let ridge = penalties.ridge_in_chart(&roughness, Some(transform))?;
    for candidate in &mut candidates {
        if let Some(ridge) = &ridge
            && matches!(candidate.source, PenaltySource::DoublePenaltyNullspace)
        {
            candidate.clone_from(ridge);
        }
    }
    Ok(candidates)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    fn spec(order: usize, knotspec: BSplineKnotSpec) -> BSplineBasisSpec {
        BSplineBasisSpec {
            degree: 3,
            penalty_order: order,
            knotspec,
            double_penalty: true,
            identifiability: BSplineIdentifiability::default(),
            boundary: OneDimensionalBoundary::Open,
            boundary_conditions: BSplineBoundaryConditions::default(),
        }
    }

    fn uneven_points() -> Array1<f64> {
        Array1::from_shape_fn(90, |i| 2.0 + 3.0 * ((i as f64 + 0.5) / 90.0).powf(1.4))
    }

    /// Simpson's rule on 4,000 cells.
    fn integral(range: (f64, f64), f: impl Fn(f64) -> f64) -> f64 {
        let step = (range.1 - range.0) / 4000.0;
        (0..4000)
            .map(|cell| {
                let left = range.0 + step * cell as f64;
                (f(left) + 4.0 * f(left + 0.5 * step) + f(left + step)) * step / 6.0
            })
            .sum()
    }

    /// The charge is `c·∫(Πf)²` with `Πf` worked out from the fitted curve alone:
    /// its end values and end slopes give the centered polynomial with the same
    /// mean derivatives. No coefficient, Gram or null space enters, so a ridge
    /// that projects coefficients fails.
    #[test]
    fn the_open_ridge_charges_a_polynomial_read_off_the_curve() {
        let x = uneven_points();
        let knots = BSplineKnotSpec::Provided(array![
            2.0, 2.0, 2.0, 2.0, 2.2, 2.5, 3.4, 3.6, 4.4, 5.0, 5.0, 5.0, 5.0
        ]);
        let natural = BSplineKnotSpec::NaturalCubicRegression {
            knots: array![2.0, 2.3, 2.7, 3.5, 3.7, 4.5, 5.0],
        };
        let range = (2.0, 5.0);
        let length = range.1 - range.0;
        for (label, order, knotspec) in [
            ("order 2", 2, knots.clone()),
            ("order 3", 3, knots),
            ("cubic regression", 2, natural),
        ] {
            let mut spec = spec(order, knotspec);
            let built = build_bspline_basis_1d(x.view(), &spec).unwrap();
            let ridge = &built.active_penalties[1].matrix;
            assert_eq!(built.active_penalties[1].info.effective_rank, order - 1);
            // The same smooth on a fine grid.
            spec.identifiability = BSplineIdentifiability::FrozenTransform {
                transform: match &built.metadata {
                    BasisMetadata::BSpline1D {
                        identifiability_transform: Some(transform),
                        ..
                    }
                    | BasisMetadata::CubicRegression1D {
                        identifiability_transform: Some(transform),
                        ..
                    } => transform.clone(),
                    other => panic!("{label}: unexpected metadata {other:?}"),
                },
            };
            let near = 1e-4;
            let ends = array![2.0, 2.0 + near, 5.0 - near, 5.0];
            let at_ends = build_bspline_basis_1d(ends.view(), &spec)
                .unwrap()
                .design
                .to_dense();
            let mut ratios = Vec::new();
            for draw in 0..6 {
                let beta = Array1::from_shape_fn(ridge.ncols(), |i| {
                    ((3 * draw + 1) as f64 * (i as f64 + 0.7)).sin()
                });
                let f = at_ends.dot(&beta);
                // Mean first and second derivative; the end slopes are one-sided
                // differences, exact to `near`.
                let slope = (f[3] - f[0]) / length;
                let bend = if order == 3 {
                    ((f[3] - f[2]) - (f[1] - f[0])) / near / length
                } else {
                    0.0
                };
                let mid = 0.5 * (range.0 + range.1);
                let free = |u: f64| (slope * (u - mid)) + 0.5 * bend * (u - mid).powi(2);
                let mean = x.mapv(free).mean().unwrap();
                let want = integral(range, |u| (free(u) - mean).powi(2));
                ratios.push(beta.dot(&ridge.dot(&beta)) / want);
            }
            for ratio in &ratios {
                assert!(
                    (ratio / ratios[0] - 1.0).abs() < 2e-2,
                    "{label}: the ridge is not a multiple of the free function's energy: {ratios:?}"
                );
            }
        }
    }

    /// A straight line has no roughness: on two knots the ridge is the only penalty, and
    /// without it there is none. A third knot adds the first function that bends.
    #[test]
    fn a_cubic_regression_spline_on_two_knots_has_no_roughness() {
        let x = array![2.0, 5.0, 5.0, 2.0, 2.0];
        for (knots, double_penalty, sources) in [
            (array![2.0, 5.0], true, vec![PenaltySource::DoublePenaltyNullspace]),
            (array![2.0, 5.0], false, vec![]),
            (array![2.0, 3.0, 5.0], false, vec![PenaltySource::Primary]),
        ] {
            let columns = knots.len() - 1;
            let mut spec = spec(2, BSplineKnotSpec::NaturalCubicRegression { knots });
            spec.double_penalty = double_penalty;
            let built = build_bspline_basis_1d(x.view(), &spec).unwrap();
            assert_eq!(built.design.ncols(), columns);
            let got: Vec<_> =
                built.active_penalties.iter().map(|penalty| penalty.info.source.clone()).collect();
            assert_eq!(got, sources, "{columns} columns, double_penalty={double_penalty}");
            assert!(built.active_penalties.iter().all(|p| p.info.effective_rank == 1));
        }
    }

    /// Two knots on an interval and three translates on a circle hold free functions only.
    /// The declaration says so in every chart, whatever rounding leaves of the roughness.
    #[test]
    fn a_space_without_roughness_has_none_in_any_chart() {
        for penalties in [
            CurvePenalties::natural_cubic(&array![0.3, 1.7], true).unwrap(),
            CurvePenalties::cyclic(2, 2, 2.0, 3, true).unwrap(),
        ] {
            let p = penalties.roughness.ncols();
            for kept in [p, p - 1] {
                let chart = Array2::from_shape_fn((p, kept), |(i, j)| {
                    f64::from(i == j) + 0.2 * ((i * 7 + j * 3) as f64).sin()
                });
                let filtered = penalties.in_chart(Some(&chart)).unwrap();
                let dropped: Vec<_> = filtered.dropped.iter().map(|info| &info.source).collect();
                assert_eq!(dropped, [&PenaltySource::Primary], "{kept} of {p} functions");
                let ranks: Vec<_> =
                    filtered.active.iter().map(|penalty| penalty.info.effective_rank).collect();
                assert_eq!(ranks, [kept], "{kept} of {p} functions");
            }
        }
    }

    /// Another basis of the same functions carries the same charge.
    #[test]
    fn the_ridge_does_not_depend_on_the_coefficients() {
        let knots = array![0.0, 0.0, 0.0, 0.0, 0.1, 0.3, 0.35, 0.8, 1.0, 1.0, 1.0, 1.0];
        let cases = [
            CurvePenalties::open(&knots, 3, 1, true, None).unwrap(),
            CurvePenalties::open(&knots, 3, 2, true, None).unwrap(),
            CurvePenalties::open(&knots, 3, 3, true, None).unwrap(),
            CurvePenalties::natural_cubic(&array![0.0, 0.1, 0.3, 0.35, 0.8, 1.0], true).unwrap(),
            CurvePenalties::cyclic(3, 1, 2.0, 8, true).unwrap(),
            CurvePenalties::cyclic(3, 2, 2.0, 8, true).unwrap(),
        ];
        for (index, penalties) in cases.iter().enumerate() {
            let p = penalties.roughness.ncols();
            // A chart that keeps all functions, and one that drops a direction.
            for kept in [p, p - 1] {
                let chart = Array2::from_shape_fn((p, kept), |(i, j)| {
                    f64::from(i == j) + 0.2 * ((i * 7 + j * 3) as f64).sin()
                });
                let change = Array2::from_shape_fn((kept, kept), |(i, j)| {
                    f64::from(i == j) * (0.3 + (i % 4) as f64)
                        + 0.1 * ((i * 5 + j) as f64).cos()
                });
                let physical = |transform: &Array2<f64>| {
                    let roughness = penalties.roughness_in_chart(Some(transform)).unwrap();
                    let ridge = penalties
                        .ridge_in_chart(&roughness, Some(transform))
                        .unwrap()
                        .unwrap();
                    ridge.matrix.dense() * ridge.normalization_scale
                };
                let want = change.t().dot(&physical(&chart)).dot(&change);
                let got = physical(&chart.dot(&change));
                let size = want.iter().fold(0.0_f64, |s, v| s.max(v.abs()));
                let error = (&got - &want)
                    .iter()
                    .fold(0.0_f64, |s, v| s.max(v.abs()));
                assert!(
                    error <= 1e-8 * size,
                    "case {index}, {kept} functions: {error:e} against {size:e}"
                );
            }
        }
    }
}
