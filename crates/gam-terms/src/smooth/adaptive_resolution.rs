//! The resolution of a formula-default smooth basis that nobody chose.
//!
//! A formula default (`s(x)`, `s(x, bs="cyclic")`, `fs(x, g)`, an auto-sized
//! radial or sphere smooth) is built at its provisioned size, adequate without
//! growth, because most routes never refine it. The standard formula workflow
//! does: it starts every basis it grows at the penalized-resolution pilot
//! ([`starting_resolution`]) and refines it from the converged fit's own
//! evidence (#1689, #3078, #3149). This module is the one place that knows,
//! per basis family, what that resolution is, where the loop starts it, how
//! one level of nested refinement changes it, how far the data can identify
//! it, how many raw coefficients it realizes, and how to write it back into
//! the spec. An explicit user size carries no adaptive provenance and is never
//! touched.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, CowArray, Ix2};
use serde::{Deserialize, Serialize};

use super::{ByVariableSpec, SmoothBasisSpec};
use crate::basis::{
    BSplineKnotPlacement, BSplineKnotSpec, CenterStrategy,
    SPHERICAL_HARMONIC_MAX_DEGREE, SphereMethod, center_strategy_is_auto,
    center_strategy_spectral_basis, center_strategy_with_num_centers, count_unique_coordinate_rows,
    default_num_centers, default_spherical_harmonic_degree,
    minimal_embedding_order, penalized_resolution_rank,
    realized_center_strategy, refined_harmonic_degree, refined_internal_knots, refined_num_centers,
    refined_periodic_basis, starting_num_centers, ThinPlateOrder,
};
use crate::term_builder::{
    default_tensor_margin_sizes, factor_smooth_pilot_internal_knots, pilot_cyclic_basis_dim,
    pilot_duchon_center_count, pilot_internal_knots, pilot_univariate_spline_basis_dim,
    tensor_margin_sizes,
};

/// The resolution coordinate of one adaptive smooth basis.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub enum AdaptiveResolution {
    /// Requested center count of an auto-sized radial basis (thin-plate,
    /// Duchon, constant-curvature, Wahba sphere).
    Centers(usize),
    /// Internal-knot count of an open formula-default B-spline, or of the
    /// shared marginal of a factor smooth. Of a B-spline with a given number of knots that nobody
    /// placed, that number.
    InternalKnots(usize),
    /// Internal-knot count of an open B-spline with even knots, which a formula asked for or the
    /// rows chose for a given number ([`super::needed_internal_knots`]).
    EvenKnots(usize),
    /// Basis dimension of a formula-default cyclic smooth.
    PeriodicBasis(usize),
    /// Maximum degree of a formula-default spherical-harmonic basis.
    HarmonicDegree(usize),
    /// Knot-interval count of every margin of a formula-default tensor smooth
    /// (`te`/`ti`/`t2`), in the spec's canonical margin order: `k − 1` for a
    /// cubic-regression margin with `k` value-knots, `K + 1` for an open
    /// B-spline margin with `K` internal knots, `b` for a cyclic margin with
    /// `b` functions. Splitting every interval once doubles each count.
    TensorIntervals(Vec<usize>),
}

impl AdaptiveResolution {
    /// `self` with its one number at most `most`. A tensor's intervals stay as they are.
    pub fn at_most(self, most: usize) -> Self {
        match self {
            Self::Centers(v) => Self::Centers(v.min(most)),
            Self::InternalKnots(v) => Self::InternalKnots(v.min(most)),
            Self::EvenKnots(v) => Self::EvenKnots(v.min(most)),
            Self::PeriodicBasis(v) => Self::PeriodicBasis(v.min(most)),
            Self::HarmonicDegree(v) => Self::HarmonicDegree(v.min(most)),
            Self::TensorIntervals(_) => self,
        }
    }

    /// The one number of a resolution that is no tensor's.
    pub fn scalar(&self) -> Option<usize> {
        match self {
            Self::Centers(v)
            | Self::InternalKnots(v)
            | Self::EvenKnots(v)
            | Self::PeriodicBasis(v)
            | Self::HarmonicDegree(v) => Some(*v),
            Self::TensorIntervals(_) => None,
        }
    }

    /// The tensor halfway to `finer` in coefficients, each margin at the geometric mean of its two
    /// numbers of intervals. `None` where no whole number lies between them in any margin.
    pub fn halfway_to(&self, finer: &Self) -> Option<Self> {
        let (Self::TensorIntervals(from), Self::TensorIntervals(to)) = (self, finer) else {
            return None;
        };
        let mean = |(&a, &b): (&usize, &usize)| ((a * b) as f64).sqrt().round() as usize;
        let halfway = Self::TensorIntervals(from.iter().zip(to).map(mean).collect());
        (halfway.exceeds(self) && finer.exceeds(&halfway)).then_some(halfway)
    }

    fn same_kind(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::TensorIntervals(a), Self::TensorIntervals(b)) => a.len() == b.len(),
            // Both count the knots of one curve, wherever they lie.
            (Self::InternalKnots(_), Self::EvenKnots(_))
            | (Self::EvenKnots(_), Self::InternalKnots(_)) => true,
            _ => std::mem::discriminant(self) == std::mem::discriminant(other),
        }
    }

    /// `self` held to `bound`, coordinate by coordinate. A `bound` of another
    /// kind leaves `self` unchanged.
    fn capped_by(&self, bound: &Self) -> Self {
        if !self.same_kind(bound) {
            return self.clone();
        }
        match (self, bound) {
            (Self::TensorIntervals(a), Self::TensorIntervals(b)) => {
                Self::TensorIntervals(a.iter().zip(b).map(|(&x, &y)| x.min(y)).collect())
            }
            _ => bound.scalar().map_or_else(|| self.clone(), |most| self.clone().at_most(most)),
        }
    }

    /// Whether `self` exceeds `other` in some coordinate.
    pub fn exceeds(&self, other: &Self) -> bool {
        if !self.same_kind(other) {
            return false;
        }
        match (self, other) {
            (Self::TensorIntervals(a), Self::TensorIntervals(b)) => {
                a.iter().zip(b).any(|(x, y)| x > y)
            }
            _ => self.scalar() > other.scalar(),
        }
    }
}

impl std::fmt::Display for AdaptiveResolution {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Centers(c) => write!(f, "{c} centers"),
            Self::InternalKnots(k) => write!(f, "{k} internal knots"),
            Self::EvenKnots(k) => write!(f, "{k} even knots"),
            Self::PeriodicBasis(b) => write!(f, "cyclic basis dimension {b}"),
            Self::HarmonicDegree(l) => write!(f, "harmonic degree {l}"),
            Self::TensorIntervals(m) => write!(f, "tensor margin intervals {m:?}"),
        }
    }
}

fn radial_center_strategy(basis: &SmoothBasisSpec) -> Option<(&CenterStrategy, &[usize])> {
    radial_center_strategy_any(basis)
        .filter(|(strategy, cols)| !cols.is_empty() && center_strategy_is_auto(strategy))
}

/// The center strategy of a radial basis whether or not anybody sized it: a
/// frozen (fitted) spec carries `UserProvided` centers, which the nesting
/// check reads.
fn radial_center_strategy_any(basis: &SmoothBasisSpec) -> Option<(&CenterStrategy, &[usize])> {
    use SmoothBasisSpec as B;
    match basis {
        B::ThinPlate {
            feature_cols, spec, ..
        } => Some((&spec.center_strategy, feature_cols.as_slice())),
        B::Duchon {
            feature_cols, spec, ..
        } => Some((&spec.center_strategy, feature_cols.as_slice())),
        B::ConstantCurvature { feature_cols, spec } => {
            Some((&spec.center_strategy, feature_cols.as_slice()))
        }
        B::Sphere { feature_cols, spec } if matches!(spec.method, SphereMethod::Wahba) => {
            Some((&spec.center_strategy, feature_cols.as_slice()))
        }
        // Each size has the length that suits it best. Its evidence is still that of one prior on
        // the same rows, because a Matérn smooth leaves no function unpenalized.
        B::Matern {
            feature_cols, spec, ..
        } => Some((&spec.center_strategy, feature_cols.as_slice())),
        _ => None,
    }
}

fn radial_center_strategy_mut(
    basis: &mut SmoothBasisSpec,
) -> Option<(&mut CenterStrategy, Vec<usize>)> {
    use SmoothBasisSpec as B;
    match basis {
        B::ThinPlate {
            feature_cols, spec, ..
        } => Some((&mut spec.center_strategy, feature_cols.clone())),
        B::Duchon {
            feature_cols, spec, ..
        } => Some((&mut spec.center_strategy, feature_cols.clone())),
        B::Matern {
            feature_cols, spec, ..
        } => Some((&mut spec.center_strategy, feature_cols.clone())),
        B::ConstantCurvature { feature_cols, spec } => {
            Some((&mut spec.center_strategy, feature_cols.clone()))
        }
        B::Sphere { feature_cols, spec } if matches!(spec.method, SphereMethod::Wahba) => {
            Some((&mut spec.center_strategy, feature_cols.clone()))
        }
        _ => None,
    }
}

/// Whether one level of [`refined_adaptive_resolution`] of `basis` realizes a
/// basis whose span CONTAINS the current one (#3331).
///
/// The growth loop compares two fits' REML/LAML evidence. That comparison is a
/// Bayes factor between nested smoothing priors only when the coarse basis is a
/// subspace of the fine one with the same unpenalized null space and penalty
/// order; between non-nested bases the difference in evidence is the
/// difference of two unrelated prior normalizers and says nothing about
/// resolution. So a term is eligible only when its refinement is nested by
/// construction:
///
/// * open B-spline, factor-smooth marginal: `K → 2K + 1` internal knots keeps
///   every old knot (quantile placement `j/(K+1)` and uniform spacing `h/2`
///   are both exact in floating point at the refined level);
/// * cyclic basis: `b → 2b` on the same period halves the uniform spacing;
/// * harmonic degree: the span of degrees `≤ L` is structural;
/// * radial centers: only farthest-point centers without a learned spectral
///   subspace, whose greedy maximin order is (up to capped tie orbits, which
///   [`realized_basis_nests`] rejects after the fact) a prefix of the refined
///   selection. Equal-mass, k-means, grid and spectral plans re-place every
///   center and never nest.
pub fn adaptive_refinement_can_nest(basis: &SmoothBasisSpec) -> bool {
    let basis = multiplied_smooth(basis);
    match adaptive_resolution_of(basis) {
        Some(AdaptiveResolution::Centers(_)) => {
            radial_center_strategy(basis).is_some_and(|(strategy, _)| {
                center_strategy_spectral_basis(strategy).is_none()
                    && matches!(
                        realized_center_strategy(strategy),
                        CenterStrategy::FarthestPoint { .. }
                    )
            })
        }
        Some(_) => true,
        None => false,
    }
}

/// `a ⊆ b` as multisets of sorted knot vectors, by exact equality.
fn knots_nest(coarse: &Array1<f64>, fine: &Array1<f64>) -> bool {
    let mut fine_iter = fine.iter().copied();
    'coarse: for &c in coarse.iter() {
        for f in fine_iter.by_ref() {
            if f == c {
                continue 'coarse;
            }
            if f > c {
                return false;
            }
        }
        return false;
    }
    true
}

fn knotspec_nests(coarse: &BSplineKnotSpec, fine: &BSplineKnotSpec) -> bool {
    match (coarse, fine) {
        (
            BSplineKnotSpec::Provided(a) | BSplineKnotSpec::Placed { knots: a, .. },
            BSplineKnotSpec::Provided(b) | BSplineKnotSpec::Placed { knots: b, .. },
        ) => knots_nest(a, b),
        // A natural cubic spline on the coarse value-knots is one on the fine
        // knots exactly when the fine set contains them and ends at the same
        // two boundary knots, where both are held linear.
        (
            BSplineKnotSpec::NaturalCubicRegression { knots: a },
            BSplineKnotSpec::NaturalCubicRegression { knots: b },
        ) => knots_nest(a, b) && a.first() == b.first() && a.last() == b.last(),
        (
            BSplineKnotSpec::PeriodicUniform {
                data_range: range_a,
                num_basis: b1,
                ..
            },
            BSplineKnotSpec::PeriodicUniform {
                data_range: range_b,
                num_basis: b2,
                ..
            },
        ) => range_a == range_b && *b1 > 0 && b2 % b1 == 0,
        _ => false,
    }
}

fn bspline_nests(
    coarse: &crate::basis::BSplineBasisSpec,
    fine: &crate::basis::BSplineBasisSpec,
) -> bool {
    same_penalty(coarse, fine) && knotspec_nests(&coarse.knotspec, &fine.knotspec)
}

/// Whether two B-splines are penalized by the same functional of their curves, but for the range
/// of their knots.
fn same_penalty(a: &crate::basis::BSplineBasisSpec, b: &crate::basis::BSplineBasisSpec) -> bool {
    a.degree == b.degree
        && a.penalty_order == b.penalty_order
        && a.double_penalty == b.double_penalty
}

/// Whether the knots of two B-splines of one kind cover the same range.
fn same_range(a: &BSplineKnotSpec, b: &BSplineKnotSpec) -> bool {
    use BSplineKnotSpec as K;
    match (a, b) {
        (K::Provided(a) | K::Placed { knots: a, .. }, K::Provided(b) | K::Placed { knots: b, .. })
        | (K::NaturalCubicRegression { knots: a }, K::NaturalCubicRegression { knots: b }) => {
            a.first() == b.first() && a.last() == b.last()
        }
        (K::PeriodicUniform { data_range: a, .. }, K::PeriodicUniform { data_range: b, .. }) => {
            a == b
        }
        _ => false,
    }
}

fn rows_nest(coarse: &Array2<f64>, fine: &Array2<f64>) -> bool {
    coarse.ncols() == fine.ncols()
        && coarse
            .rows()
            .into_iter()
            .all(|row| fine.rows().into_iter().any(|other| other == row))
}

/// Whether the FROZEN (fitted) spec `fine` realizes a basis whose span contains
/// the frozen spec `coarse`'s, with the same degree, penalty order and null
/// space (#3331). Both arguments come from
/// [`super::freeze_term_collection_from_design`], so they carry the knots and
/// centers the fits actually used, not the requests that produced them. The
/// check is exact: a refinement whose realized knots or centers drifted is not
/// nested and its evidence is never compared against the coarse fit's.
///
/// A curve and the margins of a tensor only have to cover the same ranges, because a curve can
/// change to even knots and a tensor also grows by less than a split of its intervals. Their
/// penalties are functionals of the curve or surface and leave the same functions free in every
/// size, so the evidence compares two sizes nested or not.
pub fn realized_basis_nests(coarse: &SmoothBasisSpec, fine: &SmoothBasisSpec) -> bool {
    use SmoothBasisSpec as B;
    match (coarse, fine) {
        (B::ByVariable { inner: a, .. }, B::ByVariable { inner: b, .. }) => {
            realized_basis_nests(a, b)
        }
        (
            B::BSpline1D {
                feature_col: col_a,
                spec: a,
            },
            B::BSpline1D {
                feature_col: col_b,
                spec: b,
            },
        ) => col_a == col_b && same_penalty(a, b) && same_range(&a.knotspec, &b.knotspec),
        (B::FactorSmooth { spec: a }, B::FactorSmooth { spec: b }) => {
            a.feature_col == b.feature_col
                && a.group_col == b.group_col
                && std::mem::discriminant(&a.flavour) == std::mem::discriminant(&b.flavour)
                && bspline_nests(&a.marginal, &b.marginal)
        }
        (
            B::TensorBSpline {
                feature_cols: cols_a,
                spec: a,
            },
            B::TensorBSpline {
                feature_cols: cols_b,
                spec: b,
            },
        ) => {
            cols_a == cols_b
                && a.double_penalty == b.double_penalty
                && std::mem::discriminant(&a.identifiability)
                    == std::mem::discriminant(&b.identifiability)
                && std::mem::discriminant(&a.penalty_decomposition)
                    == std::mem::discriminant(&b.penalty_decomposition)
                && a.marginalspecs.len() == b.marginalspecs.len()
                && a.marginalspecs
                    .iter()
                    .zip(&b.marginalspecs)
                    .all(|(x, y)| same_penalty(x, y) && same_range(&x.knotspec, &y.knotspec))
        }
        (B::Sphere { spec: a, .. }, B::Sphere { spec: b, .. })
            if matches!(a.method, SphereMethod::Harmonic)
                && matches!(b.method, SphereMethod::Harmonic) =>
        {
            a.penalty_order == b.penalty_order
                && a.double_penalty == b.double_penalty
                && matches!((a.max_degree, b.max_degree), (Some(la), Some(lb)) if lb >= la)
        }
        _ => match (
            radial_center_strategy_any(coarse),
            radial_center_strategy_any(fine),
        ) {
            (
                Some((CenterStrategy::UserProvided(a), cols_a)),
                Some((CenterStrategy::UserProvided(b), cols_b)),
            ) => {
                std::mem::discriminant(coarse) == std::mem::discriminant(fine)
                    && cols_a == cols_b
                    && rows_nest(a, b)
            }
            _ => false,
        },
    }
}

/// The smooth a `by=` variable multiplies, or `basis` itself.
fn multiplied_smooth(basis: &SmoothBasisSpec) -> &SmoothBasisSpec {
    match basis {
        SmoothBasisSpec::ByVariable { inner, .. } => multiplied_smooth(inner),
        plain => plain,
    }
}

/// The rows of `data` on which a `by=` variable does not multiply the smooth by zero. They
/// are the rows it is fitted on, so its resolution is what they support: the rows of a level,
/// or those with a value other than zero.
fn fitted_rows(data: ArrayView2<'_, f64>, by_col: usize, by: &ByVariableSpec) -> Option<Vec<usize>> {
    let values = column(data, by_col)?;
    let rows = values.iter().enumerate().filter(|&(_, &value)| by.factor(value) != 0.0);
    Some(rows.map(|(row, _)| row).collect())
}

/// `data` held to `rows`, without a copy when they are all of them.
fn held_to<'a>(data: ArrayView2<'a, f64>, rows: &[usize]) -> CowArray<'a, f64, Ix2> {
    if rows.len() == data.nrows() {
        data.into()
    } else {
        data.select(Axis(0), rows).into()
    }
}

/// Whether two terms are levels of one `s(x, by=g)`, which a formula turns into a term for
/// every level of the factor `g`.
pub fn levels_of_one_smooth(a: &SmoothBasisSpec, b: &SmoothBasisSpec) -> bool {
    use SmoothBasisSpec::ByVariable;
    match (a, b) {
        (
            ByVariable { inner: a, by_col: g, by: ByVariableSpec::Level { .. } },
            ByVariable { inner: b, by_col: h, by: ByVariableSpec::Level { .. } },
        ) => g == h && a.structural_feature_cols() == b.structural_feature_cols(),
        _ => false,
    }
}

/// Whether the rows choose how large `basis` is, and not only where a given number of knots goes.
/// A `by=` variable does not change it.
pub fn grows_with_the_rows(basis: &SmoothBasisSpec) -> bool {
    adaptive_resolution_of(basis).is_some() && !only_places_are_open(multiplied_smooth(basis))
}

/// Whether `basis` has a given number of knots that nobody placed
/// ([`BSplineKnotPlacement::QuantileOrUniform`]).
fn only_places_are_open(basis: &SmoothBasisSpec) -> bool {
    let SmoothBasisSpec::BSpline1D { spec, .. } = basis else {
        return false;
    };
    let placement = BSplineKnotPlacement::QuantileOrUniform;
    matches!(&spec.knotspec, BSplineKnotSpec::Automatic { placement: own, .. } if *own == placement)
}

/// The current resolution of `basis` when nobody chose it, or nobody placed the number of knots
/// that somebody chose, else `None`. A `by=` variable does not change it.
pub fn adaptive_resolution_of(basis: &SmoothBasisSpec) -> Option<AdaptiveResolution> {
    use SmoothBasisSpec as B;
    let basis = multiplied_smooth(basis);
    if let Some((strategy, cols)) = radial_center_strategy(basis) {
        return Some(AdaptiveResolution::Centers(
            strategy.planned_num_centers(cols.len()),
        ));
    }
    match basis {
        B::BSpline1D { spec, .. } => match &spec.knotspec {
            BSplineKnotSpec::Automatic { num_internal_knots: knots, placement, adaptive }
                if *adaptive || only_places_are_open(basis) =>
            {
                Some(match placement {
                    BSplineKnotPlacement::Uniform => AdaptiveResolution::EvenKnots(*knots),
                    _ => AdaptiveResolution::InternalKnots(*knots),
                })
            }
            BSplineKnotSpec::PeriodicUniform { num_basis, adaptive: true, .. } => {
                Some(AdaptiveResolution::PeriodicBasis(*num_basis))
            }
            _ => None,
        },
        B::FactorSmooth { spec } if spec.adaptive => {
            match &spec.marginal.knotspec {
                BSplineKnotSpec::Generate {
                    num_internal_knots, ..
                }
                | BSplineKnotSpec::Automatic {
                    num_internal_knots, ..
                } => Some(AdaptiveResolution::InternalKnots(*num_internal_knots)),
                _ => None,
            }
        }
        B::Sphere { spec, .. }
            if spec.adaptive_degree && matches!(spec.method, SphereMethod::Harmonic) =>
        {
            spec.max_degree.map(AdaptiveResolution::HarmonicDegree)
        }
        B::TensorBSpline { spec, .. } if spec.adaptive => spec
            .marginalspecs
            .iter()
            .map(tensor_margin_intervals)
            .collect::<Option<Vec<_>>>()
            .map(AdaptiveResolution::TensorIntervals),
        _ => None,
    }
}

/// Knot intervals of one tensor margin ([`AdaptiveResolution::TensorIntervals`]),
/// or `None` for a margin whose knots no nested chain refines.
fn tensor_margin_intervals(margin: &crate::basis::BSplineBasisSpec) -> Option<usize> {
    match &margin.knotspec {
        BSplineKnotSpec::NaturalCubicRegression { knots } => knots.len().checked_sub(1),
        BSplineKnotSpec::Generate {
            num_internal_knots, ..
        } => Some(num_internal_knots + 1),
        BSplineKnotSpec::PeriodicUniform { num_basis, .. } => Some(*num_basis),
        _ => None,
    }
}

/// Basis dimension of a tensor margin at `intervals` knot intervals: `m + 1`
/// value-knots for a cubic-regression margin, `m − 1` internal knots of a
/// degree-`d` open B-spline (`m + d` functions), `m` cyclic functions.
fn tensor_margin_width(margin: &crate::basis::BSplineBasisSpec, intervals: usize) -> usize {
    match &margin.knotspec {
        BSplineKnotSpec::NaturalCubicRegression { .. } => intervals + 1,
        BSplineKnotSpec::PeriodicUniform { .. } => intervals,
        _ => intervals + margin.degree,
    }
}

/// The resolution the standard formula workflow starts a basis it grows at:
/// the penalized-resolution pilot, the smallest basis whose penalized span
/// holds every direction an optimally smoothed fit on the basis's rows keeps,
/// held to what the data can identify ([`adaptive_resolution_support`]).
/// `None` for a basis the loop does not grow ([`adaptive_resolution_of`]), which
/// keeps its provisioned formula default: the pilot is a start the loop refines,
/// not a final basis (#3149). A given number of knots starts and ends at that number.
///
/// `observations[i]` is how many observations row `i` carries (`None`: one each): its prior
/// weight where the family reads weights as frequencies, so `w` on a row and `w` replicated
/// rows start the loop at the same basis, and `0` for a row a zero weight excludes. A `by=`
/// smooth starts where the plain smooth of its own rows does, so a level is not handed a
/// basis its rows cannot support (#1561, #3179).
///
/// * open B-spline: the order-`m` null space plus the `⌈n^{1/3}⌉` directions
///   the roughest admissible truth keeps (the penalized resolution rank of the
///   minimal embedding order, not of the penalty's own order; #3331);
/// * cyclic basis: the constant plus the same rank, at least `degree + 1`;
/// * factor-smooth marginal: the least-populated group's pilot, held below the
///   smallest group's covariate resolution;
/// * radial centers: the polynomial null space plus the penalized resolution
///   rank of the minimal embedding order (a 1-D Duchon also at least the pilot
///   `s(x)`, #1867); a Matérn smooth and a 1-D thin-plate or curvature smooth
///   start at their formula default;
/// * Wahba sphere centers: the constant plus the order-`m` rank on the 2-D
///   sphere;
/// * harmonic degree: the least degree whose span holds the order-`m` rank.
pub fn starting_resolution(
    basis: &SmoothBasisSpec,
    data: ArrayView2<'_, f64>,
    observations: Option<ArrayView1<'_, f64>>,
) -> Option<AdaptiveResolution> {
    use SmoothBasisSpec as B;
    if let B::ByVariable { inner, by_col, by } = basis {
        let rows = fitted_rows(data, *by_col, by)?;
        let own = observations.map(|counts| counts.select(Axis(0), &rows));
        let counts = own.as_ref().map(|counts| counts.view());
        return starting_resolution(inner, held_to(data, &rows).view(), counts);
    }
    let current = adaptive_resolution_of(basis)?;
    if !grows_with_the_rows(basis) {
        return Some(current);
    }
    let n = observations.map_or(data.nrows(), |counts| counts.sum().round() as usize);
    let start = match (&current, basis) {
        (AdaptiveResolution::Centers(planned), _) => {
            let centers = match basis {
                B::Duchon {
                    feature_cols, spec, ..
                } => {
                    let d = feature_cols.len();
                    let polynomial_cols = spec.nullspace_order.polynomials(d);
                    let univariate_floor = match feature_cols.as_slice() {
                        [col] => pilot_univariate_spline_basis_dim(column(data, *col)?, n),
                        _ => 0,
                    };
                    pilot_duchon_center_count(n, d, polynomial_cols, univariate_floor)
                }
                B::ThinPlate { feature_cols, .. } if feature_cols.len() > 1 => {
                    let d = feature_cols.len();
                    // The polynomials the smooth has room for: there are at most `n` centers.
                    starting_num_centers(n, d, ThinPlateOrder::on_centers(d, n).polynomials())
                }
                B::ConstantCurvature { feature_cols, .. } if feature_cols.len() > 1 => {
                    starting_num_centers(n, feature_cols.len(), 1)
                }
                B::Sphere { spec, .. } => 1usize
                    .saturating_add(penalized_resolution_rank(n, 2, spec.penalty_order.max(1)))
                    .min(n)
                    .max(1),
                _ => *planned,
            };
            AdaptiveResolution::Centers(centers)
        }
        (
            AdaptiveResolution::InternalKnots(_) | AdaptiveResolution::EvenKnots(_),
            B::BSpline1D { spec, .. },
        ) => {
            let order = spec.penalty_order.min(spec.degree).max(1);
            let start = pilot_internal_knots(n, spec.degree, order);
            match current {
                AdaptiveResolution::EvenKnots(_) => AdaptiveResolution::EvenKnots(start),
                _ => AdaptiveResolution::InternalKnots(start),
            }
        }
        (AdaptiveResolution::InternalKnots(_), B::FactorSmooth { spec }) => {
            AdaptiveResolution::InternalKnots(factor_smooth_pilot_internal_knots(
                column(data, spec.feature_col)?,
                column(data, spec.group_col)?,
                spec.marginal.degree,
                spec.marginal.penalty_order,
            ))
        }
        (AdaptiveResolution::PeriodicBasis(_), B::BSpline1D { spec, .. }) => {
            AdaptiveResolution::PeriodicBasis(pilot_cyclic_basis_dim(n, spec.degree))
        }
        (AdaptiveResolution::HarmonicDegree(_), B::Sphere { spec, .. }) => {
            AdaptiveResolution::HarmonicDegree(default_spherical_harmonic_degree(
                n,
                spec.penalty_order,
            ))
        }
        (
            AdaptiveResolution::TensorIntervals(current),
            B::TensorBSpline {
                feature_cols, spec, ..
            },
        ) => {
            // The formula default's per-margin sizes, sized from the
            // observations rather than the rows the spec was built on; each
            // margin keeps its knot family, never below the least size it has.
            let sizes = default_tensor_margin_sizes(data, feature_cols, n);
            AdaptiveResolution::TensorIntervals(
                spec.marginalspecs
                    .iter()
                    .zip(sizes)
                    .zip(current)
                    .map(|((margin, k), &current)| match &margin.knotspec {
                        BSplineKnotSpec::NaturalCubicRegression { .. } if k >= 3 => k - 1,
                        BSplineKnotSpec::NaturalCubicRegression { .. } => current,
                        BSplineKnotSpec::PeriodicUniform { .. } => k.max(margin.degree + 1),
                        _ => k.saturating_sub(margin.degree).max(1),
                    })
                    .collect(),
            )
        }
        _ => return None,
    };
    let support = adaptive_resolution_support(basis, data)?;
    Some(start.capped_by(&support))
}

/// A bound on the bends of a basis at its [`starting_resolution`]: `rows` observations never start
/// it with more, beside the functions its penalties leave free. `None` for a basis whose size stays
/// as it was asked for, for the sphere and a curved space, and for a factor smooth: the random
/// curves of `fs` keep their whole prior as it is.
pub fn starting_bends(basis: &SmoothBasisSpec, rows: usize) -> Option<usize> {
    let resolved = |covariates| {
        penalized_resolution_rank(rows, covariates, minimal_embedding_order(covariates))
    };
    match basis.without_by() {
        SmoothBasisSpec::BSpline1D { .. } => Some(resolved(1)),
        SmoothBasisSpec::ThinPlate { feature_cols, .. } => Some(resolved(feature_cols.len())),
        // Its penalties can charge the constant and the lines too.
        SmoothBasisSpec::Duchon { feature_cols, .. } => {
            Some(resolved(feature_cols.len()) + feature_cols.len() + 1)
        }
        SmoothBasisSpec::TensorBSpline { feature_cols, .. } => {
            let margins = feature_cols.len();
            let budget = default_num_centers(rows, margins);
            let sizes = tensor_margin_sizes(&vec![rows; margins], budget);
            // Without the constant.
            Some(sizes.iter().product::<usize>().max(budget).saturating_sub(1))
        }
        _ => None,
    }
}

/// One level of nested refinement of `current` inside the data's `support`
/// ([`adaptive_resolution_support`]): every knot interval split once, every
/// center cell given one new center, the harmonic span paired with one new
/// direction per existing one. An open B-spline's split lands where its
/// interval's data can resolve it ([`crate::basis::BSplineKnotPlacement::Refined`]).
///
/// A level that would leave the support is not taken, since a level clamped to
/// it would not be nested in the chain: a scalar resolution then stays at
/// `current`, and a tensor margin keeps its intervals while the margins that
/// still resolve split theirs (the unsplit margin is nested in itself).
pub fn refined_adaptive_resolution(
    current: &AdaptiveResolution,
    support: &AdaptiveResolution,
) -> AdaptiveResolution {
    use AdaptiveResolution as R;
    let next = match current {
        R::Centers(c) => R::Centers(refined_num_centers(*c)),
        R::InternalKnots(k) => R::InternalKnots(refined_internal_knots(*k)),
        R::EvenKnots(k) => R::EvenKnots(refined_internal_knots(*k)),
        R::PeriodicBasis(b) => R::PeriodicBasis(refined_periodic_basis(*b)),
        R::HarmonicDegree(l) => R::HarmonicDegree(refined_harmonic_degree(*l)),
        R::TensorIntervals(margins) => {
            let bounds = match support {
                R::TensorIntervals(bounds) if bounds.len() == margins.len() => bounds,
                _ => return current.clone(),
            };
            return R::TensorIntervals(
                margins
                    .iter()
                    .zip(bounds)
                    .map(|(&m, &bound)| {
                        let split = m.saturating_mul(2);
                        if split <= bound { split } else { m }
                    })
                    .collect(),
            );
        }
    };
    if next.exceeds(support) {
        current.clone()
    } else {
        next
    }
}

fn distinct_finite(column: ArrayView1<'_, f64>) -> usize {
    let mut values: Vec<f64> = column.iter().copied().filter(|v| v.is_finite()).collect();
    values.sort_by(f64::total_cmp);
    values.dedup();
    values.len()
}

fn column(data: ArrayView2<'_, f64>, col: usize) -> Option<ArrayView1<'_, f64>> {
    (col < data.ncols()).then(move || data.index_axis_move(Axis(1), col))
}

/// The largest resolution the data can identify for `basis`: a function
/// observed at `u` distinct covariate values has at most `u` identifiable
/// values, so each family's interpolating limit is its support bound.
///
/// * open B-spline (and the shared factor-smooth marginal): `K + d + 1 ≤ u`, or the number of
///   knots that somebody chose;
/// * cyclic basis: dimension `≤ u`;
/// * radial centers: at most one per distinct coordinate row;
/// * harmonic degree: the non-constant span `L(L + 2)` leaves the constant
///   direction to the intercept, `L(L + 2) ≤ u − 1`, within the engine's
///   largest supported degree.
///
/// A `by=` smooth is held to the rows it is fitted on. `None` when `basis` is not adaptive or
/// references a column `data` lacks.
pub fn adaptive_resolution_support(
    basis: &SmoothBasisSpec,
    data: ArrayView2<'_, f64>,
) -> Option<AdaptiveResolution> {
    use SmoothBasisSpec as B;
    if let B::ByVariable { inner, by_col, by } = basis {
        let rows = fitted_rows(data, *by_col, by)?;
        return adaptive_resolution_support(inner, held_to(data, &rows).view());
    }
    let current = adaptive_resolution_of(basis)?;
    if let Some((_, cols)) = radial_center_strategy(basis) {
        if cols.iter().any(|&c| c >= data.ncols()) {
            return None;
        }
        return Some(AdaptiveResolution::Centers(count_unique_coordinate_rows(
            data, cols,
        )));
    }
    match (basis, &current) {
        (
            B::BSpline1D { feature_col, spec },
            AdaptiveResolution::InternalKnots(_) | AdaptiveResolution::EvenKnots(_),
        ) => {
            if !grows_with_the_rows(basis) {
                return Some(current.clone());
            }
            let u = distinct_finite(column(data, *feature_col)?);
            Some(AdaptiveResolution::InternalKnots(
                u.saturating_sub(spec.degree + 1),
            ))
        }
        (B::BSpline1D { feature_col, .. }, AdaptiveResolution::PeriodicBasis(_)) => Some(
            AdaptiveResolution::PeriodicBasis(distinct_finite(column(data, *feature_col)?)),
        ),
        (B::FactorSmooth { spec }, AdaptiveResolution::InternalKnots(_)) => {
            // The groups share one marginal basis, so its identifiable span is
            // the pooled covariate's; each group's curve is penalized toward
            // the shared fit, never identified by its own rows alone.
            let u = distinct_finite(column(data, spec.feature_col)?);
            Some(AdaptiveResolution::InternalKnots(
                u.saturating_sub(spec.marginal.degree + 1),
            ))
        }
        (
            B::TensorBSpline {
                feature_cols, spec, ..
            },
            AdaptiveResolution::TensorIntervals(_),
        ) => {
            // Each margin's basis dimension is held to its covariate's distinct
            // values, the same bound a univariate smooth of that covariate has.
            let bounds = feature_cols
                .iter()
                .zip(&spec.marginalspecs)
                .map(|(&col, margin)| {
                    let u = distinct_finite(column(data, col)?);
                    let intervals = match &margin.knotspec {
                        BSplineKnotSpec::NaturalCubicRegression { .. } => u.saturating_sub(1),
                        BSplineKnotSpec::PeriodicUniform { .. } => u,
                        _ => u.saturating_sub(margin.degree),
                    };
                    Some(intervals)
                })
                .collect::<Option<Vec<_>>>()?;
            Some(AdaptiveResolution::TensorIntervals(bounds))
        }
        (B::Sphere { feature_cols, .. }, AdaptiveResolution::HarmonicDegree(_)) => {
            if feature_cols.iter().any(|&c| c >= data.ncols()) {
                return None;
            }
            let directions = count_unique_coordinate_rows(data, feature_cols).saturating_sub(1);
            let degree = (1..=SPHERICAL_HARMONIC_MAX_DEGREE)
                .take_while(|&l| l * (l + 2) <= directions)
                .last()
                .unwrap_or(0);
            Some(AdaptiveResolution::HarmonicDegree(degree))
        }
        _ => None,
    }
}

/// Raw coefficient width `basis` realizes at `resolution`, before any
/// identifiability constraint. Only differences between two resolutions of
/// the same term are meaningful: they are the coefficients a refinement adds.
pub fn adaptive_resolution_width(
    basis: &SmoothBasisSpec,
    data: ArrayView2<'_, f64>,
    resolution: &AdaptiveResolution,
) -> usize {
    use SmoothBasisSpec as B;
    match (multiplied_smooth(basis), resolution) {
        (_, AdaptiveResolution::Centers(c)) => *c,
        (_, AdaptiveResolution::PeriodicBasis(b)) => *b,
        (_, AdaptiveResolution::HarmonicDegree(l)) => l.saturating_mul(l + 2),
        (B::FactorSmooth { spec }, AdaptiveResolution::InternalKnots(k)) => {
            let levels = match &spec.group_frozen_levels {
                Some(levels) => levels.len(),
                None => column(data, spec.group_col).map_or(1, distinct_finite),
            };
            (k + spec.marginal.degree + 1).saturating_mul(levels.max(1))
        }
        (
            B::BSpline1D { spec, .. },
            AdaptiveResolution::InternalKnots(k) | AdaptiveResolution::EvenKnots(k),
        ) => k + spec.degree + 1,
        (_, AdaptiveResolution::InternalKnots(k) | AdaptiveResolution::EvenKnots(k)) => *k,
        (B::TensorBSpline { spec, .. }, AdaptiveResolution::TensorIntervals(margins)) => spec
            .marginalspecs
            .iter()
            .zip(margins)
            .map(|(margin, &m)| tensor_margin_width(margin, m))
            .product(),
        (_, AdaptiveResolution::TensorIntervals(margins)) => margins.iter().product(),
    }
}

/// Write `resolution` into `basis`, keeping its adaptive provenance so every
/// refit stays owned by the same loop.
pub fn apply_adaptive_resolution(
    basis: &mut SmoothBasisSpec,
    data: ArrayView2<'_, f64>,
    resolution: &AdaptiveResolution,
) -> Result<(), String> {
    use SmoothBasisSpec as B;
    if let B::ByVariable { inner, .. } = basis {
        return apply_adaptive_resolution(inner, data, resolution);
    }
    let current = adaptive_resolution_of(basis).ok_or_else(|| {
        "adaptive resolution requested for a basis nobody left unsized".to_string()
    })?;
    if !current.same_kind(resolution) {
        return Err(format!(
            "adaptive resolution {resolution:?} does not match the basis resolution {current:?}"
        ));
    }
    if let AdaptiveResolution::Centers(centers) = resolution {
        let (strategy, cols) = radial_center_strategy_mut(basis)
            .ok_or_else(|| "adaptive center count requested for a non-radial basis".to_string())?;
        *strategy = center_strategy_with_num_centers(strategy, *centers, cols.len())
            .map_err(|error| error.to_string())?;
        return Ok(());
    }
    let unsupported = |basis: &str| {
        format!("adaptive resolution {resolution:?} cannot be written into a {basis} basis")
    };
    match (basis, resolution) {
        (
            B::BSpline1D { spec, .. },
            AdaptiveResolution::InternalKnots(k) | AdaptiveResolution::EvenKnots(k),
        ) => {
            match &mut spec.knotspec {
                BSplineKnotSpec::Automatic { num_internal_knots, placement, .. } => {
                    *num_internal_knots = *k;
                    if matches!(resolution, AdaptiveResolution::EvenKnots(_)) {
                        *placement = BSplineKnotPlacement::Uniform;
                    } else if let BSplineKnotPlacement::Refined { root } = placement {
                        // The first size written is the one the fit starts with.
                        *root = root.or(Some(*k));
                    }
                }
                other => return Err(unsupported(&format!("B-spline {other:?}"))),
            }
        }
        (B::BSpline1D { spec, .. }, AdaptiveResolution::PeriodicBasis(b)) => {
            match &mut spec.knotspec {
                BSplineKnotSpec::PeriodicUniform { num_basis, .. } => *num_basis = *b,
                other => return Err(unsupported(&format!("B-spline {other:?}"))),
            }
        }
        (B::FactorSmooth { spec }, AdaptiveResolution::InternalKnots(k)) => {
            match &mut spec.marginal.knotspec {
                BSplineKnotSpec::Generate {
                    num_internal_knots, ..
                } => *num_internal_knots = *k,
                BSplineKnotSpec::Automatic {
                    num_internal_knots, ..
                } => *num_internal_knots = *k,
                other => return Err(unsupported(&format!("factor-smooth {other:?}"))),
            }
        }
        (B::Sphere { spec, .. }, AdaptiveResolution::HarmonicDegree(l)) => {
            spec.max_degree = Some(*l);
        }
        (B::TensorBSpline { feature_cols, spec }, AdaptiveResolution::TensorIntervals(margins)) => {
            for ((margin, &col), &intervals) in spec
                .marginalspecs
                .iter_mut()
                .zip(feature_cols.iter())
                .zip(margins)
            {
                match &mut margin.knotspec {
                    // Value-knots at the same unique-data quantile positions,
                    // so `k − 1 → 2(k − 1)` intervals keeps every old knot.
                    BSplineKnotSpec::NaturalCubicRegression { knots } => {
                        let values = column(data, col).ok_or_else(|| {
                            format!("tensor margin column {col} is not in the data")
                        })?;
                        *knots = crate::basis::select_cr_knots(values, intervals + 1)
                            .map_err(|error| error.to_string())?;
                    }
                    BSplineKnotSpec::Generate {
                        num_internal_knots, ..
                    } => *num_internal_knots = intervals.saturating_sub(1),
                    BSplineKnotSpec::PeriodicUniform { num_basis, .. } => *num_basis = intervals,
                    other => return Err(unsupported(&format!("tensor margin {other:?}"))),
                }
            }
        }
        (other, _) => return Err(unsupported(&format!("{other:?}"))),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::AdaptiveResolution as R;
    use super::{knots_nest, knotspec_nests};
    use crate::basis::BSplineKnotSpec;
    use ndarray::Array1;

    /// Quantile knots at level `k` sit at `j/(k+1)`; the refined level
    /// `2k+1` places `2j/(2k+2)`, which rounds to the same float, so the
    /// realized coarse knot vector is a sub-multiset of the refined one.
    #[test]
    fn quantile_and_uniform_knot_chains_nest_exactly() {
        let lo = -1.3_f64;
        let hi = 2.7_f64;
        for k in [1usize, 3, 4, 7, 10, 19] {
            let fine_k = crate::basis::refined_internal_knots(k);
            let quantile =
                |m: usize| -> Array1<f64> { (1..=m).map(|j| j as f64 / (m + 1) as f64).collect() };
            assert!(
                knots_nest(&quantile(k), &quantile(fine_k)),
                "quantile k={k}"
            );
            let uniform = |m: usize| -> Array1<f64> {
                let h = (hi - lo) / (m + 1) as f64;
                let mut v: Vec<f64> = vec![lo; 4];
                v.extend((1..=m).map(|j| lo + j as f64 * h));
                v.extend([hi; 4]);
                Array1::from(v)
            };
            assert!(knots_nest(&uniform(k), &uniform(fine_k)), "uniform k={k}");
            // A different, non-refined level does not nest.
            assert!(
                !knots_nest(&uniform(k + 1), &uniform(fine_k)),
                "k+1={}",
                k + 1
            );
        }
        // Boundary multiplicity counts: a coarse vector with more repeats
        // than the fine one is not contained.
        let a = Array1::from(vec![0.0, 0.0, 0.0, 1.0]);
        let b = Array1::from(vec![0.0, 0.0, 0.5, 1.0]);
        assert!(!knots_nest(&a, &b));
    }

    #[test]
    fn periodic_chain_nests_only_on_the_same_period() {
        let spec = |range: (f64, f64), b: usize| BSplineKnotSpec::PeriodicUniform {
            data_range: range,
            num_basis: b,
            adaptive: false,
        };
        assert!(knotspec_nests(&spec((0.0, 1.0), 6), &spec((0.0, 1.0), 12)));
        assert!(!knotspec_nests(&spec((0.0, 1.0), 6), &spec((0.0, 1.0), 9)));
        assert!(!knotspec_nests(&spec((0.0, 1.0), 6), &spec((0.0, 1.1), 12)));
    }

    /// A refinement never leaves the support: a scalar level that would stays
    /// put, and a tensor splits only the margins that still resolve.
    #[test]
    fn refinement_stays_nested_inside_the_support() {
        use super::refined_adaptive_resolution as refine;
        assert_eq!(
            refine(&R::InternalKnots(8), &R::InternalKnots(40)),
            R::InternalKnots(17)
        );
        assert_eq!(
            refine(&R::InternalKnots(8), &R::InternalKnots(16)),
            R::InternalKnots(8)
        );
        assert_eq!(
            refine(
                &R::TensorIntervals(vec![4, 6]),
                &R::TensorIntervals(vec![7, 40])
            ),
            R::TensorIntervals(vec![4, 12])
        );
        let saturated = R::TensorIntervals(vec![4, 6]);
        assert_eq!(
            refine(&saturated, &R::TensorIntervals(vec![7, 11])),
            saturated
        );
        let halfway = |from: [usize; 2], to: [usize; 2]| {
            R::TensorIntervals(from.to_vec()).halfway_to(&R::TensorIntervals(to.to_vec()))
        };
        assert_eq!(halfway([8, 8], [16, 16]), Some(R::TensorIntervals(vec![11, 11])));
        assert_eq!(halfway([8, 4], [8, 8]), Some(R::TensorIntervals(vec![8, 6])));
        assert_eq!(halfway([1, 4], [2, 4]), None);
        assert!(R::TensorIntervals(vec![4, 12]).exceeds(&saturated));
        assert!(!saturated.exceeds(&R::TensorIntervals(vec![4, 12])));
        assert!(!R::TensorIntervals(vec![9]).exceeds(&saturated));
        assert!(!R::Centers(4).exceeds(&R::Centers(4)));
        assert!(R::Centers(5).exceeds(&R::Centers(4)));
        assert!(!R::Centers(5).exceeds(&R::InternalKnots(4)));
    }
}
