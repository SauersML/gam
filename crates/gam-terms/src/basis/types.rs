use super::*;

pub use gam_problem::{BasisError, CovariateSpan};

/// Which functions `create_basis` evaluates.
#[derive(Clone, Copy, Debug, Default)]
pub struct BasisOptions {
    /// Derivative order; 0 is the value.
    pub derivative_order: usize,
    pub basis_family: BasisFamily,
}

impl BasisOptions {
    /// The values of B-splines.
    pub const fn value() -> Self {
        Self {
            derivative_order: 0,
            basis_family: BasisFamily::BSpline,
        }
    }

    /// Their first derivatives.
    pub const fn first_derivative() -> Self {
        Self {
            derivative_order: 1,
            basis_family: BasisFamily::BSpline,
        }
    }

    /// Their second derivatives.
    pub const fn second_derivative() -> Self {
        Self {
            derivative_order: 2,
            basis_family: BasisFamily::BSpline,
        }
    }

    /// The values of I-splines.
    pub const fn i_spline() -> Self {
        Self {
            derivative_order: 0,
            basis_family: BasisFamily::ISpline,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BasisFamily {
    #[default]
    BSpline,
    /// Integrated M-splines: sums of B-splines of one degree more, taken from the right.
    ISpline,
}

/// Where `create_basis` takes its knots from.
#[derive(Clone, Debug)]
pub enum KnotSource<'a> {
    Provided(ArrayView1<'a, f64>),
    /// Equally spaced.
    Generate {
        data_range: (f64, f64),
        num_internal_knots: usize,
    },
}

/// A thin-plate regression spline and its penalties.
///
/// The columns are `[K·Z | P]`. `K` holds the kernel at the centers, `Z` keeps the coefficients `α`
/// with `P(centers)ᵀ·α = 0`, and `P` holds the polynomials of the spline's [`ThinPlateOrder`]
/// (`[1, x_1, ..., x_d]` for `d <= 3` and more than `d + 1` centers). The bending penalty is
/// `Zᵀ·Ω·Z` on the first block and zero on the polynomials; `penalty_ridge` shrinks those.
#[derive(Debug, Clone)]
pub(crate) struct ThinPlateSplineBasis {
    pub basis: Array2<f64>,
    pub penalty_bending: Array2<f64>,
    pub penalty_ridge: Array2<f64>,
    pub num_kernel_basis: usize,
    pub num_polynomial_basis: usize,
    /// The directions of `ZᵀΩZ` with positive bending energy, one per column. The others leave the
    /// basis, so this can be rectangular: the design is `K·Z·V` and its penalty the diagonal of the
    /// kept eigenvalues.
    pub radial_reparam: Array2<f64>,
}

/// The smoothness ν of a Matérn kernel. Half-integers have closed forms.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub enum MaternNu {
    Half,
    ThreeHalves,
    FiveHalves,
    SevenHalves,
    NineHalves,
}

impl MaternNu {
    pub const fn half_integer_value(self) -> f64 {
        match self {
            MaternNu::Half => 0.5,
            MaternNu::ThreeHalves => 1.5,
            MaternNu::FiveHalves => 2.5,
            MaternNu::SevenHalves => 3.5,
            MaternNu::NineHalves => 4.5,
        }
    }

    /// The orders of the derivatives whose energies a Matérn smooth penalizes, 0 being its value.
    ///
    /// The kernel's space is the Sobolev space `H^m` with `m = ν + d/2`, whose norm holds the
    /// derivatives up to the order `m`. A penalty of a higher one would charge for a roughness the
    /// kernel allows, and one that is missing leaves too many effective degrees of freedom. In
    /// every dimension `m ≥ 2` from ν = 3/2 on and `m ≥ 3` from ν = 5/2 on.
    ///
    /// The derivatives must also exist at a center. ν = 1/2 has a cusp there and keeps the value
    /// alone (#707), and the third derivative of ν = 3/2 changes its sign there.
    pub(crate) fn penalty_orders(self) -> std::ops::RangeInclusive<usize> {
        match self {
            MaternNu::Half => 0..=0,
            MaternNu::ThreeHalves => 0..=2,
            MaternNu::FiveHalves | MaternNu::SevenHalves | MaternNu::NineHalves => 0..=3,
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct DuchonBasisDesign {
    pub(crate) basis: Array2<f64>,
}

/// Whether a smooth of one covariate ends or goes round.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub enum OneDimensionalBoundary {
    #[default]
    Open,
    /// The two ends are one point: `x` and `x + (end − start)` give the same row, and B-splines
    /// agree there up to their derivative `degree − 1`.
    Cyclic { start: f64, end: f64 },
}

impl OneDimensionalBoundary {
    pub(crate) fn period(&self) -> Option<(f64, f64, f64)> {
        match *self {
            OneDimensionalBoundary::Open => None,
            OneDimensionalBoundary::Cyclic { start, end } if end > start => {
                Some((start, end, end - start))
            }
            OneDimensionalBoundary::Cyclic { .. } => None,
        }
    }
}

/// The knots of a B-spline basis.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum BSplineKnotSpec {
    Generate {
        data_range: (f64, f64),
        num_internal_knots: usize,
    },
    /// Equally spaced around the loop `[data_range.0, data_range.1)`. `num_basis` must be at least
    /// `degree + 1`, or a function would meet itself.
    PeriodicUniform {
        data_range: (f64, f64),
        num_basis: usize,
        /// `true` when nobody chose `num_basis`, see [`BSplineKnotSpec::Automatic`].
        adaptive: bool,
    },
    Automatic {
        /// The caller always gives it. The builder has no default of its own.
        num_internal_knots: usize,
        placement: BSplineKnotPlacement,
        /// `true` when nobody chose `num_internal_knots`. The formula workflow then starts from it
        /// and refines while the fitted model shows a need. A `k=` or `knots=` is `false` and stays
        /// as it is.
        adaptive: bool,
    },
    Provided(Array1<f64>),
    /// A natural cubic regression spline (`bs="cr"`). Its coefficients are the values at these `k`
    /// knots, so it has as many functions as knots.
    NaturalCubicRegression {
        knots: Array1<f64>,
    },
}

/// Where knots go that nobody placed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BSplineKnotPlacement {
    Uniform,
    Quantile,
    /// The formula default, where nobody chose the number of knots (#3993). Each knot splits the
    /// interval with the most distinct observed values, the leftmost of equals, at the coarsest
    /// dyadic point that separates them. So the knots at `K` are among those at `K + 1`.
    ///
    /// Where the data cover the range evenly, `2^j − 1` knots are the uniform grid. But one outlier
    /// makes most of a range empty, and a uniform grid would spend its knots there and leave the
    /// bulk coarse. An interval that holds one value is never split, because a knot there separates
    /// nothing. `K` can reach `u − degree − 1` for `u` distinct values: `K + 1` intervals always
    /// leave one that holds two.
    Fullest,
}

/// A B-spline smooth of one covariate.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BSplineBasisSpec {
    pub degree: usize,
    pub penalty_order: usize,
    pub knotspec: BSplineKnotSpec,
    pub double_penalty: bool,
    pub identifiability: BSplineIdentifiability,
    pub boundary: OneDimensionalBoundary,
    pub boundary_conditions: BSplineBoundaryConditions,
}

/// What is fixed at one end of a B-spline.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub enum BSplineEndpointBoundaryCondition {
    #[default]
    Free,
    /// The slope is zero.
    Clamped,
    /// The slope is zero and the function has this value.
    Anchored { value: f64 },
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub struct BSplineBoundaryConditions {
    pub left: BSplineEndpointBoundaryCondition,
    pub right: BSplineEndpointBoundaryCondition,
}

impl BSplineBoundaryConditions {
    pub const fn is_free(&self) -> bool {
        matches!(self.left, BSplineEndpointBoundaryCondition::Free)
            && matches!(self.right, BSplineEndpointBoundaryCondition::Free)
    }

    /// Whether an end fixes the level of the function, one end or both (#2297).
    ///
    /// It then does the intercept's work. Centering the smooth as well would exclude every anchored
    /// function whose mean isn't zero, and a free intercept would lift the whole curve off its
    /// anchor.
    pub const fn has_anchor(&self) -> bool {
        matches!(self.left, BSplineEndpointBoundaryCondition::Anchored { .. })
            || matches!(
                self.right,
                BSplineEndpointBoundaryCondition::Anchored { .. }
            )
    }

    pub(crate) fn has_nonzero_anchor(&self) -> bool {
        let nonzero = |condition: BSplineEndpointBoundaryCondition| {
            matches!(
                condition,
                BSplineEndpointBoundaryCondition::Anchored { value } if value != 0.0
            )
        };
        nonzero(self.left) || nonzero(self.right)
    }
}

/// How a B-spline smooth is told apart from the rest of the model: its design becomes `B·Z` and
/// every penalty `Zᵀ·S·Z`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum BSplineIdentifiability {
    None,
    /// `Bᵀ·w = 0`, by default with equal weights, so that the smooth can't take over the intercept.
    WeightedSumToZero { weights: Option<Array1<f64>> },
    /// Without its constant and its straight line, found from the Greville abscissae.
    RemoveLinearTrend,
    /// `(B·Z)ᵀ·W·C = 0` for the given columns `C`.
    OrthogonalToDesignColumns {
        columns: Array2<f64>,
        weights: Option<Array1<f64>>,
    },
    /// The `Z` of a fitted model. A prediction must not compute one from its own rows.
    FrozenTransform { transform: Array2<f64> },
}

impl Default for BSplineIdentifiability {
    fn default() -> Self {
        BSplineIdentifiability::WeightedSumToZero { weights: None }
    }
}

/// How the centers of a radial smooth are chosen. `num_centers` counts centers alone; the builders
/// add the polynomials.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum CenterStrategy {
    Auto(Box<CenterStrategy>),
    /// Many knots, of whose kernel only the leading eigenfunctions are kept.
    DuchonSpectral {
        knots: Box<CenterStrategy>,
        basis: DuchonSpectralBasis,
    },
    UserProvided(Array2<f64>),
    /// Cells with equally many rows, over all axes together.
    EqualMass {
        num_centers: usize,
    },
    /// Cells with equally many rows along one chosen axis.
    EqualMassCovarRepresentative {
        num_centers: usize,
    },
    FarthestPoint {
        num_centers: usize,
    },
    KMeans {
        num_centers: usize,
        max_iter: usize,
    },
    UniformGrid {
        points_per_dim: usize,
    },
}

impl CenterStrategy {
    /// How many centers this will select from data of `d` covariates. The frozen matrix can't tell:
    /// in a periodic smooth it also holds the images of the centers.
    pub fn planned_num_centers(&self, d: usize) -> usize {
        match self {
            Self::Auto(inner) => inner.planned_num_centers(d),
            Self::DuchonSpectral { knots, .. } => knots.planned_num_centers(d),
            Self::UserProvided(centers) => centers.nrows(),
            Self::EqualMass { num_centers }
            | Self::EqualMassCovarRepresentative { num_centers }
            | Self::FarthestPoint { num_centers }
            | Self::KMeans { num_centers, .. } => *num_centers,
            Self::UniformGrid { points_per_dim } => {
                points_per_dim.saturating_pow(d.clamp(1, u32::MAX as usize) as u32)
            }
        }
    }
}

/// How many centers a radial smooth gets when nobody chose and nothing will refine it. A fit that
/// refines starts lower, at [`starting_num_centers`].
///
/// [`penalized_resolution_rank`] is the least number that doesn't bias the fit before its smoothing
/// parameter is chosen, `⌈n^{d/(2m+d)}⌉` with `m` from [`minimal_embedding_order`]. One step of
/// [`refined_num_centers`] above it is the step a fit without refinement cannot earn. More than
/// [`SPATIAL_CENTER_GRAM_MAX_COLUMNS`] cannot be built, and more than there are rows do not exist.
///
/// | n         | d=1 | d=2 | d=3 | d=5 | d=16 |
/// |-----------|-----|-----|-----|-----|------|
/// | 800       | 20  | 20  | 36  | 42  | 48   |
/// | 10 000    | 44  | 44  | 104 | 132 | 154  |
/// | 50 000    | 74  | 74  | 208 | 274 | 326  |
/// | 100 000   | 94  | 94  | 278 | 376 | 452  |
/// | 300 000   | 134 | 134 | 446 | 618 | 756  |
///
/// No floor, cap or factor per dimension was chosen by hand (#2993, #3149). Conditioning is the
/// smoothing parameter's work.
pub fn default_num_centers(n: usize, d: usize) -> usize {
    let pilot = starting_num_centers(n, d, 0);
    refined_num_centers(pilot)
        .min(SPATIAL_CENTER_GRAM_MAX_COLUMNS)
        .min(n)
        .max(1)
}

/// The most centers whose `k × k` kernel matrix fits into [`SPATIAL_CENTER_CENTER_MAX_BYTES`], the
/// budget that `assert_spatial_centers_below_large_scale_cap` holds a realized set against.
pub const SPATIAL_CENTER_GRAM_MAX_COLUMNS: usize =
    (SPATIAL_CENTER_CENTER_MAX_BYTES / std::mem::size_of::<f64>()).isqrt();

/// How many centers a smooth of a scale or shape parameter gets when nobody chose.
///
/// The response shows the mean directly, but a scale only through noisy squared residuals. Where
/// the fitted scale is small the observed information collapses, and with it the determinant that
/// holds the wiggles down, so a basis as rich as the mean's overfits (#501).
pub fn conservative_secondary_centers(n: usize, d: usize) -> usize {
    const BASE_1D_CENTERS: usize = 15;
    let modest = BASE_1D_CENTERS.saturating_mul(d.max(1));
    default_num_centers(n, d).min(modest).max(1)
}

/// How many directions `n` rows resolve under a roughness penalty of order `m` in `d` dimensions:
/// the least integer `r >= n^{d/(2m+d)}`.
///
/// The eigenvalues of that penalty grow as `j^{2m/d}`, so an optimally smoothed fit keeps a number
/// of directions that grows as `n^{d/(2m+d)}` (Wahba; Utreras; Claeskens, Krivobokova & Opsomer
/// 2009). A basis with fewer biases the fit before its smoothing parameter is chosen. One with more
/// does no harm, because the penalty shrinks what the data do not support.
pub fn penalized_resolution_rank(n: usize, d: usize, m: usize) -> usize {
    let d = d.max(1) as u32;
    let q = 2u32.saturating_mul(m.max(1) as u32).saturating_add(d);
    least_root_bound(n, d, q)
}

/// The least integer `r >= 1` with `r^den >= n^num`, `n` itself for `n <= 1`. It is exact wherever
/// the powers fit into `u128`, so rounding cannot lift `n = 10^5` with `m = 2`, `d = 1` above 10.
fn least_root_bound(n: usize, num: u32, den: u32) -> usize {
    if n <= 1 {
        return n;
    }
    let g = greatest_common_divisor(num, den);
    let (num, den) = (num / g, den / g);
    let resolves = |r: usize| -> bool {
        match ((r as u128).checked_pow(den), (n as u128).checked_pow(num)) {
            (Some(lhs), Some(rhs)) => lhs >= rhs,
            _ => f64::from(den) * (r as f64).ln() >= f64::from(num) * (n as f64).ln(),
        }
    };
    let estimate = (n as f64).powf(f64::from(num) / f64::from(den));
    let mut rank = (estimate.floor() as usize).max(1);
    while rank > 1 && resolves(rank - 1) {
        rank -= 1;
    }
    while !resolves(rank) {
        rank += 1;
    }
    rank
}

fn greatest_common_divisor(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a.max(1)
}

/// The least order `m` whose roughness penalty is the norm of a reproducing kernel in `d`
/// dimensions: `2m > d` (Duchon). Of all orders a radial smooth can have it leaves the most
/// directions to resolve.
pub const fn minimal_embedding_order(d: usize) -> usize {
    d / 2 + 1
}

/// How many centers a fit starts with that refines its smooths (#1689): the polynomials of the null
/// space and the [`penalized_resolution_rank`] of the least smooth penalty.
pub fn starting_num_centers(n: usize, d: usize, nullspace_dim: usize) -> usize {
    let rank = penalized_resolution_rank(n, d, minimal_embedding_order(d));
    nullspace_dim.saturating_add(rank).min(n).max(1)
}

/// One step of refinement of a grid of knots: each of the `internal_knots + 1` intervals is split
/// once.
///
/// The old spline space lies in the new one, so the evidence of the two fits can be compared. Where
/// the knots go is the matter of [`BSplineKnotPlacement::Fullest`].
pub const fn refined_internal_knots(internal_knots: usize) -> usize {
    internal_knots.saturating_mul(2).saturating_add(1)
}

/// One step of refinement around a loop: each of the `num_basis` intervals is split once.
pub const fn refined_periodic_basis(num_basis: usize) -> usize {
    num_basis.saturating_mul(2)
}

/// One step of refinement of a set of centers: each cell receives one more. The old ones stay, so
/// the new span contains the old one.
pub const fn refined_num_centers(centers: usize) -> usize {
    centers.saturating_mul(2)
}

/// One step of refinement of spherical harmonics: the least degree `L` whose `L(L + 2)` functions
/// beside the constant are at least twice as many as now.
pub fn refined_harmonic_degree(max_degree: usize) -> usize {
    let target = refined_num_centers(max_degree.saturating_mul(max_degree.saturating_add(2)));
    let mut degree = max_degree.saturating_add(1);
    while degree.saturating_mul(degree.saturating_add(2)) < target {
        degree += 1;
    }
    degree
}

/// Where the centers of a radial smooth of dimension `d` go.
///
/// Up to three dimensions each new center is the row farthest from the others. Kriging and Duchon
/// errors follow the largest gap, and midpoints of cells of equal mass leave holes and bare edges,
/// which REML answers by smoothing too much (#504). In higher dimensions they are representatives
/// of cells of equal mass.
pub const fn default_spatial_center_strategy(num_centers: usize, d: usize) -> CenterStrategy {
    if d <= 3 {
        CenterStrategy::FarthestPoint { num_centers }
    } else {
        CenterStrategy::EqualMassCovarRepresentative { num_centers }
    }
}

/// [`default_spatial_center_strategy`] for a number nobody chose, which the fit may refine.
pub(crate) fn auto_spatial_center_strategy(num_centers: usize, d: usize) -> CenterStrategy {
    CenterStrategy::Auto(Box::new(default_spatial_center_strategy(num_centers, d)))
}

pub const fn center_strategy_is_auto(strategy: &CenterStrategy) -> bool {
    match strategy {
        CenterStrategy::Auto(_) => true,
        CenterStrategy::DuchonSpectral { knots, .. } => center_strategy_is_auto(knots),
        _ => false,
    }
}

pub(crate) fn realized_center_strategy(strategy: &CenterStrategy) -> &CenterStrategy {
    match strategy {
        CenterStrategy::Auto(inner) => inner.as_ref(),
        CenterStrategy::DuchonSpectral { knots, .. } => realized_center_strategy(knots),
        other => other,
    }
}

pub(crate) fn center_strategy_spectral_basis(
    strategy: &CenterStrategy,
) -> Option<&DuchonSpectralBasis> {
    match strategy {
        CenterStrategy::Auto(inner) => center_strategy_spectral_basis(inner),
        CenterStrategy::DuchonSpectral { basis, .. } => Some(basis),
        _ => None,
    }
}

/// Whether the plan of a Duchon smooth holds all a fit has settled: the centers and, for a spectral
/// one, the transform learned from them.
pub(crate) fn duchon_center_strategy_is_frozen(strategy: &CenterStrategy) -> bool {
    match strategy {
        CenterStrategy::UserProvided(_) => true,
        CenterStrategy::DuchonSpectral {
            knots,
            basis: DuchonSpectralBasis::Frozen { .. },
        } => matches!(knots.as_ref(), CenterStrategy::UserProvided(_)),
        _ => false,
    }
}

#[cfg(test)]
mod duchon_center_state_tests {
    use super::*;

    #[test]
    fn spectral_state_is_frozen_only_when_knots_and_transform_are_resolved() {
        let centers = Array2::zeros((3, 2));
        let unresolved = CenterStrategy::DuchonSpectral {
            knots: Box::new(CenterStrategy::UserProvided(centers.clone())),
            basis: DuchonSpectralBasis::Fresh { rank: 2 },
        };
        assert!(!duchon_center_strategy_is_frozen(&unresolved));

        let resolved = CenterStrategy::DuchonSpectral {
            knots: Box::new(CenterStrategy::UserProvided(centers)),
            basis: DuchonSpectralBasis::Frozen {
                rank: 2,
                kernel_transform: Array2::zeros((3, 1)),
                bending_penalty: Array2::zeros((1, 1)),
            },
        };
        assert!(duchon_center_strategy_is_frozen(&resolved));
    }
}

pub fn center_strategy_num_centers(strategy: &CenterStrategy) -> Option<usize> {
    match strategy {
        CenterStrategy::Auto(inner) => center_strategy_num_centers(inner.as_ref()),
        CenterStrategy::DuchonSpectral { knots, .. } => center_strategy_num_centers(knots),
        CenterStrategy::UserProvided(centers) => Some(centers.nrows()),
        CenterStrategy::EqualMass { num_centers }
        | CenterStrategy::EqualMassCovarRepresentative { num_centers }
        | CenterStrategy::FarthestPoint { num_centers }
        | CenterStrategy::KMeans { num_centers, .. } => Some(*num_centers),
        CenterStrategy::UniformGrid { .. } => None,
    }
}

pub fn center_strategy_with_num_centers(
    strategy: &CenterStrategy,
    num_centers: usize,
    d: usize,
) -> Result<CenterStrategy, BasisError> {
    validate_center_count(num_centers)?;
    fn rebuild_inner(
        strategy: &CenterStrategy,
        num_centers: usize,
        d: usize,
    ) -> Result<CenterStrategy, BasisError> {
        match strategy {
            CenterStrategy::Auto(inner) => rebuild_inner(inner.as_ref(), num_centers, d),
            CenterStrategy::DuchonSpectral { knots, basis } => Ok(CenterStrategy::DuchonSpectral {
                knots: Box::new(rebuild_inner(knots, num_centers, d)?),
                basis: basis.clone(),
            }),
            CenterStrategy::EqualMass { .. } => Ok(CenterStrategy::EqualMass { num_centers }),
            CenterStrategy::EqualMassCovarRepresentative { .. } => {
                Ok(CenterStrategy::EqualMassCovarRepresentative { num_centers })
            }
            CenterStrategy::FarthestPoint { .. } => {
                Ok(CenterStrategy::FarthestPoint { num_centers })
            }
            CenterStrategy::KMeans { max_iter, .. } => Ok(CenterStrategy::KMeans {
                num_centers,
                max_iter: *max_iter,
            }),
            CenterStrategy::UniformGrid { .. } if d == 1 => Ok(CenterStrategy::UniformGrid {
                points_per_dim: num_centers,
            }),
            CenterStrategy::UserProvided(_) | CenterStrategy::UniformGrid { .. } => {
                Err(BasisError::InvalidInput(
                    "given centers and a grid over several axes have no count to replace"
                        .to_string(),
                ))
            }
        }
    }
    let rebuilt = rebuild_inner(strategy, num_centers, d)?;
    Ok(match strategy {
        CenterStrategy::Auto(_) => CenterStrategy::Auto(Box::new(rebuilt)),
        _ => rebuilt,
    })
}

/// A thin-plate smooth.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThinPlateBasisSpec {
    pub center_strategy: CenterStrategy,
    pub periodic: Option<Vec<Option<f64>>>,
    pub length_scale: f64,
    pub double_penalty: bool,
    pub identifiability: SpatialIdentifiability,
    /// The radial directions of a fitted model, which a prediction must use as they are.
    pub radial_reparam: Option<Array2<f64>>,
}

/// How a thin-plate or Duchon smooth is told apart from the parametric columns `C` of the model:
/// its design becomes `B·Z` with `(B·Z)ᵀ·C = 0`. Alone, a smooth knows the intercept; the builder
/// of the whole model adds the linear terms.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub enum SpatialIdentifiability {
    None,
    #[default]
    OrthogonalToParametric,
    /// The `Z` of a fitted model.
    FrozenTransform { transform: Array2<f64> },
}

/// The length scale of a kernel, and whose it is. An automatic one stays automatic after the
/// planner has given it a value and while the fit searches for a better one.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub enum MaternLengthScale {
    Auto { resolved: Option<f64> },
    Fixed(f64),
}

impl MaternLengthScale {
    pub const fn auto() -> Self {
        Self::Auto { resolved: None }
    }

    pub const fn fixed(value: f64) -> Self {
        Self::Fixed(value)
    }

    /// An automatic scale that has a value, from the data or from a fitted model.
    pub const fn auto_resolved(value: f64) -> Self {
        Self::Auto {
            resolved: Some(value),
        }
    }

    pub const fn is_fixed(self) -> bool {
        matches!(self, Self::Fixed(_))
    }

    pub const fn resolved(self) -> Option<f64> {
        match self {
            Self::Auto { resolved } => resolved,
            Self::Fixed(value) => Some(value),
        }
    }

    /// Give the scale a value. Whose it is stays.
    pub fn set_resolved(&mut self, value: f64) {
        match self {
            Self::Auto { resolved } => *resolved = Some(value),
            Self::Fixed(fixed) => *fixed = value,
        }
    }

    /// Give an automatic scale its first value. A later plan keeps the one it has.
    pub(crate) fn resolve_auto_once(&mut self, value: f64) {
        if let Self::Auto { resolved } = self
            && resolved.is_none()
        {
            *resolved = Some(value);
        }
    }
}

/// A Matérn smooth.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MaternBasisSpec {
    pub center_strategy: CenterStrategy,
    pub periodic: Option<Vec<Option<f64>>>,
    pub length_scale: MaternLengthScale,
    pub nu: MaternNu,
    pub include_intercept: bool,
    pub identifiability: MaternIdentifiability,
    /// The anisotropy `η_a` of the axes, with `Ση_a = 0`: the kernel sees the distance
    /// `r = κ·√(Σ_a exp(2η_a)·(x_a − c_a)²)`, and without it `κ·‖x − c‖`.
    ///
    /// The common scale κ keeps its meaning, and the axes add `d − 1` shapes. The kernel stays
    /// positive definite under every invertible linear map (Schoenberg).
    pub aniso_log_scales: Option<Vec<f64>>,
}

/// How a Matérn smooth is told apart from the rest of the model. The conditions are on its
/// coefficients at the centers, so they do not depend on the rows or their weights.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub enum MaternIdentifiability {
    None,
    /// The coefficients sum to zero, so that the smooth can't take over the mean level.
    #[default]
    CenterSumToZero,
    /// They are orthogonal to `[1, c_1, ..., c_d]`, for models with linear terms of their own.
    CenterLinearOrthogonal,
    /// The `Z` of a fitted model.
    FrozenTransform { transform: Array2<f64> },
}

/// The greatest degree of the polynomials a Duchon spline leaves unpenalized, `order=` in a
/// formula: `Zero`, `Linear` or `Degree(k)` for `k ≥ 2`. Duchon's `m` is one more, because
/// `‖D^m f‖²` vanishes on the polynomials of degree below `m`.
///
/// There are `C(d + k, k)` of them. The kernel's coefficients `α` are held to `P(centers)ᵀ·α = 0`,
/// which takes as many directions as the polynomials then add. So the design has exactly as many
/// columns as centers: `duchon(a, b, c, centers=10, order=1)` has 6 of the kernel and the 4 columns
/// `1, a, b, c`, before the smooth is made orthogonal to the parametric terms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DuchonNullspaceOrder {
    Zero,
    Linear,
    Degree(usize),
}

impl DuchonNullspaceOrder {
    /// How many polynomials of `dimension` covariates the order leaves free.
    pub fn polynomials(self, dimension: usize) -> usize {
        match self {
            Self::Zero => 1,
            Self::Linear => dimension + 1,
            Self::Degree(degree) => duchon_nullspace_dimension(dimension, degree),
        }
    }
}

/// The leading eigenfunctions of a Duchon kernel. `rank` counts them with the polynomials.
///
/// `Fresh` asks the builder to compute them. `Frozen` carries the transform from the centers and
/// the reduced bending energy to predictions and derivatives. Both are kept, because `Vᵀ·K·V`
/// computed again is not to rounding the operator the eigensolver certified.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case", deny_unknown_fields)]
pub enum DuchonSpectralBasis {
    Fresh {
        rank: usize,
    },
    Frozen {
        rank: usize,
        kernel_transform: Array2<f64>,
        bending_penalty: Array2<f64>,
    },
}

impl DuchonSpectralBasis {
    pub fn rank(&self) -> usize {
        match self {
            Self::Fresh { rank } | Self::Frozen { rank, .. } => *rank,
        }
    }

    pub(crate) fn kernel_transform(&self) -> Option<&Array2<f64>> {
        match self {
            Self::Fresh { .. } => None,
            Self::Frozen {
                kernel_transform, ..
            } => Some(kernel_transform),
        }
    }

    pub(crate) fn bending_penalty(&self) -> Option<&Array2<f64>> {
        match self {
            Self::Fresh { .. } => None,
            Self::Frozen {
                bending_penalty, ..
            } => Some(bending_penalty),
        }
    }
}

/// A Duchon smooth.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DuchonBasisSpec {
    pub center_strategy: CenterStrategy,
    pub periodic: Option<Vec<Option<f64>>>,
    /// Without one the spectrum is `‖w‖^(2p + 2s)` and the kernel has no scale. With one it is
    /// `‖w‖^(2p)·(κ² + ‖w‖²)^s` with `κ = 1/length_scale`, and [`MaternLengthScale`] says whether
    /// the user fixed it or the fit searches for it (#3020).
    pub length_scale: Option<MaternLengthScale>,
    /// The spectral power `s`. The kernel without a scale is `r^(2(p + s) − d)`, with a logarithm
    /// where that exponent is an even integer: `s = 0` gives the thin plate's, and `s = (d − 1)/2`
    /// the cubic `r³` in every dimension.
    ///
    /// It is taken literally. The cubic default for a spline whose power nobody gave is chosen
    /// before, by [`duchon_cubic_default`]. With a length scale it must be an integer
    /// (`DuchonBasisSpec::hybrid_s_order`).
    pub power: f64,
    pub nullspace_order: DuchonNullspaceOrder,
    pub identifiability: SpatialIdentifiability,
    /// The anisotropy `η_a` of the axes, as in [`MaternBasisSpec`]. Without a length scale it is
    /// centered before use, so it brings none in.
    pub aniso_log_scales: Option<Vec<f64>>,
    pub operator_penalties: DuchonOperatorPenaltySpec,
    pub boundary: OneDimensionalBoundary,
    /// The radial directions `V` of the dense builder: generalized eigenvectors of
    /// `Ω_c·v = μ·G_c·v`, orthonormal under the Gram matrix `G_c` of the data. The penalty is then
    /// the diagonal of the curvatures per unit of variance, which keeps REML from smoothing down to
    /// a straight line (#1355). Predictions and derivatives use the fitted `V` as it is. A streamed
    /// design has none.
    pub radial_reparam: Option<Array2<f64>>,
}

impl DuchonBasisSpec {
    /// Whether the user fixed the length scale.
    pub const fn length_scale_is_fixed(&self) -> bool {
        matches!(self.length_scale, Some(MaternLengthScale::Fixed(_)))
    }

    /// The length scale, `None` for a kernel without one. An automatic one that the planner hasn't
    /// given a value is an error; building without it would give the other kernel.
    pub fn hybrid_length_scale(&self) -> Result<Option<f64>, BasisError> {
        match self.length_scale {
            None => Ok(None),
            Some(scale) => scale.resolved().map(Some).ok_or_else(|| {
                BasisError::InvalidInput(
                    "hybrid Duchon Auto length_scale must be resolved before basis construction"
                        .to_string(),
                )
            }),
        }
    }

    pub(crate) fn hybrid_s_order(&self) -> Result<usize, BasisError> {
        duchon_hybrid_s_order(self.power)
    }
}

/// The order `s` of a Duchon kernel with a length scale. The kernel comes from the partial
/// fractions of `1/(ρ^{2p}(κ² + ρ²)^s)`, which exist for integers only, so a fractional one is
/// refused (#3541).
pub(crate) fn duchon_hybrid_s_order(power: f64) -> Result<usize, BasisError> {
    if !power.is_finite() || power < 0.0 || power.fract() != 0.0 {
        crate::bail_invalid_basis!(
            "hybrid Duchon (length_scale set) requires a non-negative integer spectral power s: \
             the partial-fraction split of 1/(ρ^(2p)(κ²+ρ²)^s) exists only for integer s; \
             got power={power}. Drop length_scale for a fractional power"
        );
    }
    Ok(power as usize)
}

/// `power` for the kernel routines that ask for an integer. Only a kernel with a length scale reads
/// it, and [`duchon_hybrid_s_order`] has checked that one. The others read `power` itself.
pub(crate) fn duchon_power_to_usize(power: f64) -> usize {
    if power.is_finite() && power >= 0.0 && power.fract() == 0.0 {
        power as usize
    } else {
        0
    }
}

/// The penalties on a Duchon spline's values, first and second derivatives, beside the one of its
/// kernel. They belong to a spline without a length scale.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DuchonOperatorPenaltySpec {
    pub mass: OperatorPenaltySpec,
    pub tension: OperatorPenaltySpec,
    pub stiffness: OperatorPenaltySpec,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum OperatorPenaltySpec {
    Active {
        initial_log_lambda: f64,
        prior: Option<RhoPrior>,
    },
    Disabled,
}

impl Default for DuchonOperatorPenaltySpec {
    fn default() -> Self {
        // The kernel's own penalty is the exact curvature. The energies of the values and of the
        // first derivatives complete the scale below it, and REML drops those the data don't
        // support. A second measure of curvature would add nothing.
        Self {
            mass: OperatorPenaltySpec::Active {
                initial_log_lambda: 0.0,
                prior: None,
            },
            tension: OperatorPenaltySpec::Active {
                initial_log_lambda: 0.0,
                prior: None,
            },
            stiffness: OperatorPenaltySpec::Disabled,
        }
    }
}

impl DuchonOperatorPenaltySpec {
    pub fn all_disabled() -> Self {
        Self {
            mass: OperatorPenaltySpec::Disabled,
            tension: OperatorPenaltySpec::Disabled,
            stiffness: OperatorPenaltySpec::Disabled,
        }
    }

    pub(crate) fn any_active(&self) -> bool {
        [&self.mass, &self.tension, &self.stiffness]
            .iter()
            .any(|penalty| matches!(penalty, OperatorPenaltySpec::Active { .. }))
    }
}

/// What a built basis must remember, so that a prediction builds the same one.
#[derive(Debug, Clone)]
pub enum BasisMetadata {
    BSpline1D {
        knots: Array1<f64>,
        identifiability_transform: Option<Array2<f64>>,
        periodic: Option<(f64, f64, usize)>,
        /// The degree on `knots`; `None` stands for that of the `BSplineBasisSpec`.
        degree: Option<usize>,
        /// The coefficients `β_p` of the fixed offset `B(x)·β_p` that an end with a value other
        /// than zero needs beside its design `B(x)·Z` (#2297).
        anchor_offset_coeffs: Option<Array1<f64>>,
    },
    CubicRegression1D {
        knots: Array1<f64>,
        identifiability_transform: Option<Array2<f64>>,
    },
    ThinPlate {
        /// In the STANDARDIZED frame, `x / input_scale`.
        centers: Array2<f64>,
        /// In the user's ORIGINAL units, unlike `centers`.
        /// [`crate::IsotropicScale::to_standardized_units`] brings it into theirs, and the type
        /// makes forgetting that a compile error (#2636).
        length_scale: crate::OriginalUnits,
        periodic: Option<Vec<Option<f64>>>,
        identifiability_transform: Option<Array2<f64>>,
        input_scale: crate::IsotropicScale,
        /// The radial directions of the dense builder, for predictions. A streamed design has none.
        radial_reparam: Option<Array2<f64>>,
    },
    Sphere {
        centers: Array2<f64>,
        penalty_order: usize,
        method: SphereMethod,
        max_degree: Option<usize>,
        wahba_kernel: SphereWahbaKernel,
        constraint_transform: Option<Array2<f64>>,
    },
    /// A smooth of geodesic distances on a space of constant curvature (#944).
    ConstantCurvature {
        centers: Array2<f64>,
        kappa: f64,
        length_scale: f64,
        constraint_transform: Option<Array2<f64>>,
    },
    Matern {
        /// In the STANDARDIZED frame, `x / input_scale`.
        centers: Array2<f64>,
        /// In the user's ORIGINAL units, see [`BasisMetadata::ThinPlate::length_scale`].
        length_scale: crate::OriginalUnits,
        periodic: Option<Vec<Option<f64>>>,
        nu: MaternNu,
        include_intercept: bool,
        identifiability_transform: Option<Array2<f64>>,
        input_scale: crate::IsotropicScale,
        /// The anisotropy of the axes, as in [`MaternBasisSpec`].
        aniso_log_scales: Option<Vec<f64>>,
    },
    Duchon {
        /// In the STANDARDIZED frame, `x / input_scale`.
        centers: Array2<f64>,
        /// In the user's ORIGINAL units, see [`BasisMetadata::ThinPlate::length_scale`]. `None` for
        /// a kernel without a scale.
        length_scale: Option<crate::OriginalUnits>,
        periodic: Option<Vec<Option<f64>>>,
        power: f64,
        nullspace_order: DuchonNullspaceOrder,
        identifiability_transform: Option<Array2<f64>>,
        input_scale: crate::IsotropicScale,
        aniso_log_scales: Option<Vec<f64>>,
        /// The radial directions `V` of [`DuchonBasisSpec`].
        radial_reparam: Option<Array2<f64>>,
        /// The transform from the centers, unlike `V` with the side conditions of the polynomials
        /// in it.
        spectral_basis: Option<DuchonSpectralBasis>,
    },
    Pca {
        feature_cols: Vec<usize>,
        basis_matrix: Array2<f64>,
        centered: bool,
        center_mean: Option<Array1<f64>>,
    },
    TensorBSpline {
        feature_cols: Vec<usize>,
        knots: Vec<Array1<f64>>,
        degrees: Vec<usize>,
        periods: Vec<Option<f64>>,
        /// Which margins are natural cubic regression splines (`bs="cr"`) and not B-splines.
        is_cr: Vec<bool>,
        identifiability_transform: Option<Array2<f64>>,
    },
    /// The B-spline and the levels of `s(x, g, bs="fs"|"sz")`.
    FactorSmooth {
        feature_col: usize,
        group_col: usize,
        knots: Array1<f64>,
        degree: usize,
        periodic: Option<(f64, f64, usize)>,
        group_levels: Vec<u64>,
    },
}

/// A built basis.
#[derive(Clone)]
pub struct BasisBuildResult {
    pub design: DesignMatrix,
    /// A known function that the basis adds to `design·β`, from an end fixed at a value other than
    /// zero. It joins the offset of the likelihood, in fits and in predictions.
    pub affine_offset: Option<Array1<f64>>,
    pub active_penalties: Vec<ActivePenalty>,
    /// Penalties that turned out empty. They get no smoothing parameter.
    pub dropped_penalties: Vec<DroppedPenaltyInfo>,
    pub metadata: BasisMetadata,
}

impl std::fmt::Debug for BasisBuildResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BasisBuildResult")
            .field("design", &self.design)
            .field(
                "affine_offset_len",
                &self.affine_offset.as_ref().map(|offset| offset.len()),
            )
            .field("active_penalties", &self.active_penalties)
            .field("dropped_penalties", &self.dropped_penalties)
            .field("metadata", &self.metadata)
            .finish()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum PenaltySource {
    Primary,
    DoublePenaltyNullspace,
    OperatorMass,
    OperatorTension,
    OperatorStiffness,
    /// The energy `Σ_abc (∂³f/∂x_a∂x_b∂x_c)²` of a Matérn smooth whose kernel has it
    /// ([`MaternNu::penalty_orders`]).
    OperatorThirdOrder,
    /// The energy `Σ(∂f/∂x_a)²` along one axis of a Duchon smooth with `scale_dims`. Each axis has
    /// its own smoothing parameter, so REML flattens the ones that don't matter.
    OperatorRelevance {
        axis: usize,
    },
    /// A part of the roughness `∫ (∂ᵐ_dim f)²` of a margin of `te()`. The margins in
    /// `range_margins` enter with the mass outside the null space of their penalties, the others
    /// with the mass inside (#3951).
    TensorMarginal {
        dim: usize,
        range_margins: Vec<usize>,
    },
    TensorSeparable {
        penalized_margins: Vec<usize>,
    },
    TensorGlobalRidge,
    Other(String),
}

impl PenaltySource {
    /// Whether this is the curvature of a smooth, whose null space the double penalty shrinks. A
    /// smooth can have one for every level.
    pub(crate) fn is_curvature(&self) -> bool {
        matches!(self, Self::Primary)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum PenaltyDropReason {
    ZeroMatrix,
    NumericalRankZero,
    /// The builder declared every function of the basis free, whatever rounding says.
    DeclaredNullOnWholeChart,
}

/// What a penalty with a smoothing parameter is.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActivePenaltyInfo {
    pub source: PenaltySource,
    pub original_index: usize,
    pub effective_rank: usize,
    pub normalization_scale: f64,
    /// The functions the penalty leaves free, as its builder declared them
    /// (`ConstructiveQuadratic::with_structural_null_frame`), in the penalty's own coefficients.
    /// Not saved: a rebuilt basis declares them again.
    #[serde(skip)]
    pub structural_null_frame: Option<Array2<f64>>,
    /// The factor `A` with `AᵀA = matrix`, if the builder had one. The ridge of a linear or random
    /// effect has none.
    ///
    /// The rank must be read from it. A singular value `σ` of `A` is `σ²` in the matrix, whose
    /// rounding hides everything below `σ/σ_max ≈ 1e-7`; the factor's own hides only what is below
    /// `1e-14`. A Matérn penalty has real directions between the two (#1561, #2959, #3236).
    ///
    /// A change of coefficients `T` makes `TᵀST` and `A·T`, so the two agree everywhere to
    /// rounding, but not to the last bit. Not saved, like the frame.
    #[serde(skip)]
    pub energy_factor: Option<Array2<f64>>,
}

/// A penalty that turned out empty.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DroppedPenaltyInfo {
    pub source: PenaltySource,
    pub original_index: usize,
    pub reason: PenaltyDropReason,
    pub normalization_scale: f64,
}

/// A penalty with a smoothing parameter. All that belongs to it moves with it.
#[derive(Clone)]
pub struct ActivePenalty {
    pub matrix: Array2<f64>,
    pub nullity: usize,
    pub info: ActivePenaltyInfo,
}

impl ActivePenalty {
    /// The penalty as the quadratic its builder made: its matrix, its energy factor and the
    /// null space the builder declared.
    pub(crate) fn quadratic(&self, context: &str) -> Result<ConstructiveQuadratic, BasisError> {
        let mut quadratic = match &self.info.energy_factor {
            Some(factor) => ConstructiveQuadratic {
                factor: factor.clone(),
                matrix: self.matrix.clone(),
                structural_null_frame: None,
            },
            None => ConstructiveQuadratic::try_from_dense_psd(self.matrix.clone(), context)?,
        };
        quadratic.structural_null_frame = self.info.structural_null_frame.clone();
        Ok(quadratic)
    }

    /// The penalty over its Frobenius norm, which moves into `normalization_scale`. Its rank,
    /// its null space and its place in the numbering stay.
    pub(crate) fn normalized(mut self) -> Self {
        let norm = stable_euclidean_norm(self.matrix.iter().copied());
        if norm > 0.0 {
            self.matrix /= norm;
            if let Some(factor) = &mut self.info.energy_factor {
                *factor /= norm.sqrt();
            }
            self.info.normalization_scale *= norm;
        }
        self
    }
}

impl std::fmt::Debug for ActivePenalty {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ActivePenalty")
            .field(
                "matrix",
                &format_args!("{}×{}", self.matrix.nrows(), self.matrix.ncols()),
            )
            .field("nullity", &self.nullity)
            .field("info", &self.info)
            .finish()
    }
}

#[derive(Debug, Clone)]
pub struct FilteredPenalties {
    pub active: Vec<ActivePenalty>,
    pub dropped: Vec<DroppedPenaltyInfo>,
}

impl FilteredPenalties {
    /// Give penalties that were filtered a second time the numbers of the first.
    ///
    /// `filter_penalty_candidates` counts from zero, and a second pass sees only what the first one
    /// kept. A Matérn trial that had kept mass 0 and stiffness 2 got them back as 0 and 1. The fit
    /// then paired the cached tension 1 with the stiffness and stopped (#2817, #2953).
    /// `original_indices[j]` is the number of the j-th candidate of the second pass.
    pub fn with_build_numbering(mut self, original_indices: &[usize]) -> Result<Self, BasisError> {
        let build_index = |position: usize| {
            original_indices.get(position).copied().ok_or_else(|| {
                BasisError::InvalidInput(format!(
                    "penalty re-filter record {position} names no candidate among the {} it was given",
                    original_indices.len()
                ))
            })
        };
        for active in &mut self.active {
            active.info.original_index = build_index(active.info.original_index)?;
        }
        for dropped in &mut self.dropped {
            dropped.original_index = build_index(dropped.original_index)?;
        }
        Ok(self)
    }
}

/// A penalty `‖A·β‖²`, positive semidefinite because it is built from its factor `A`. The matrix
/// `AᵀA` is kept for those who need one. Ranks and null spaces come from the factor, never from the
/// signs of a rounded matrix's eigenvalues (#2318).
#[derive(Clone)]
pub struct ConstructiveQuadratic {
    factor: Array2<f64>,
    matrix: Array2<f64>,
    /// An orthonormal frame of the functions the penalty leaves free, if the builder knows them.
    ///
    /// The matrix cannot tell: that of a Duchon spline holds a ridge of relative size `√ε` on its
    /// polynomials, which a rank test counts as a penalty (#1561, #2445). A frame without columns
    /// says that no function is free.
    structural_null_frame: Option<Array2<f64>>,
}

impl ConstructiveQuadratic {
    /// The penalty `AᵀA`.
    pub(crate) fn from_energy_factor(factor: Array2<f64>, context: &str) -> Result<Self, BasisError> {
        if factor.iter().any(|value| !value.is_finite()) {
            crate::bail_invalid_basis!(
                "{context}: constructive penalty factor contains a non-finite value"
            );
        }
        let matrix = fast_ata(&factor);
        if matrix.iter().any(|value| !value.is_finite()) {
            crate::bail_invalid_basis!("{context}: constructive penalty Gram is not representable");
        }
        Ok(Self {
            factor,
            matrix,
            structural_null_frame: None,
        })
    }

    /// Declare the functions the penalty leaves free, as an orthonormal frame. Its builder knows
    /// them as a theorem, for a Duchon spline the polynomials.
    pub(crate) fn with_structural_null_frame(
        mut self,
        frame: Array2<f64>,
        context: &str,
    ) -> Result<Self, BasisError> {
        if frame.nrows() != self.matrix.nrows() {
            crate::bail_dim_basis!(
                "{context}: structural null frame has {} rows but the quadratic chart has {}",
                frame.nrows(),
                self.matrix.nrows()
            );
        }
        if frame.iter().any(|value| !value.is_finite()) {
            crate::bail_invalid_basis!("{context}: structural null frame is not finite");
        }
        // How far `FᵀF` of an orthonormal frame may read from one, from three kinds of rounding:
        // that of its Gram-Schmidt pass, or of a Householder QR, which is smaller; that of a
        // column's length; and that of the inner product itself. The last goes by the lengths of
        // the two columns, so a frame that was never normalized is judged by its own size.
        let gram = fast_ata(&frame);
        let rows = frame.nrows();
        let column_energy: Vec<f64> = (0..frame.ncols())
            .map(|col| {
                frame
                    .column(col)
                    .iter()
                    .map(|value| value * value)
                    .sum::<f64>()
            })
            .collect();
        let construction_band = gam_math::roundoff::gram_schmidt_residual_band(
            gam_math::roundoff::GRAM_SCHMIDT_PASSES,
            frame.ncols().saturating_sub(1),
            rows,
            1.0,
        ) + gam_math::roundoff::unit_normalization_band(rows);
        for row in 0..gram.nrows() {
            for col in 0..gram.ncols() {
                let expected = if row == col { 1.0 } else { 0.0 };
                let band = construction_band
                    + gam_linalg::roundoff::accumulation_band(
                        rows,
                        (column_energy[row] * column_energy[col]).sqrt(),
                    );
                if (gram[[row, col]] - expected).abs() > band {
                    crate::bail_invalid_basis!(
                        "{context}: structural null frame is not orthonormal \
                         (FᵀF deviates by {:.3e} at [{row},{col}], band {band:.3e})",
                        (gram[[row, col]] - expected).abs()
                    );
                }
            }
        }
        self.structural_null_frame = Some(frame);
        Ok(self)
    }

    /// The declared frame of the functions the penalty leaves free.
    pub fn structural_null_frame(&self) -> Option<&Array2<f64>> {
        self.structural_null_frame.as_ref()
    }

    /// The penalty of a matrix whose factor nobody has. A factor is taken from its spectrum, and a
    /// matrix with negative curvature beyond rounding is refused.
    pub fn try_from_dense_psd(dense: Array2<f64>, context: &str) -> Result<Self, BasisError> {
        if dense.nrows() != dense.ncols() {
            crate::bail_dim_basis!(
                "{context}: dense penalty must be square, got {}x{}",
                dense.nrows(),
                dense.ncols()
            );
        }
        if dense.iter().any(|value| !value.is_finite()) {
            crate::bail_invalid_basis!("{context}: dense penalty contains a non-finite value");
        }
        if dense.nrows() == 0 {
            return Self::from_energy_factor(Array2::zeros((0, 0)), context);
        }
        let (_, evals, evecs) = spectral_summary(&dense)?;
        let tolerance = spectral_tolerance(&evals);
        if let Some(&negative) = evals.iter().find(|&&value| value < -tolerance) {
            return Err(BasisError::IndefinitePenalty {
                context: context.to_string(),
                min_eigenvalue: negative,
                tolerance,
                guidance: "supply the native energy factor for a PSD function penalty; negative curvature is not a penalty null direction".to_string(),
            });
        }
        let positive: Vec<usize> = evals
            .iter()
            .enumerate()
            .filter_map(|(index, &value)| (value > tolerance).then_some(index))
            .collect();
        let mut factor = Array2::<f64>::zeros((positive.len(), dense.nrows()));
        for (row, index) in positive.into_iter().enumerate() {
            let scale = evals[index].sqrt();
            for column in 0..dense.nrows() {
                factor[[row, column]] = scale * evecs[[column, index]];
            }
        }
        Self::from_energy_factor(factor, context)
    }

    /// The factor `A`.
    pub fn factor(&self) -> &Array2<f64> {
        &self.factor
    }

    /// The matrix `AᵀA`.
    pub fn dense(&self) -> &Array2<f64> {
        &self.matrix
    }

    /// The penalty in the coefficients of `gauge`, `A·T`. The declared frame goes along (#2445).
    pub fn restricted(
        &self,
        gauge: &gam_problem::Gauge,
        context: &str,
    ) -> Result<Self, BasisError> {
        let mut out =
            Self::from_energy_factor(gauge.restrict_quadratic_factor(&self.factor), context)?;
        if let Some(frame) = self.structural_null_frame.as_ref() {
            if gauge.n_blocks() == 1 {
                let transform = gauge.block_transform(0);
                out.structural_null_frame = transport_structural_null_frame(frame, &transform);
            }
            // No penalty with a frame meets a gauge of several blocks. Without a frame the free
            // functions are measured, which is always safe.
        }
        Ok(out)
    }

    pub fn scaled(&self, scale: f64, context: &str) -> Result<Self, BasisError> {
        if !scale.is_finite() || scale < 0.0 {
            crate::bail_invalid_basis!(
                "{context}: constructive penalty scale must be finite and non-negative, got {scale}"
            );
        }
        let root = scale.sqrt();
        let matrix = self.matrix.mapv(|value| value * scale);
        if matrix.iter().any(|value| !value.is_finite()) {
            crate::bail_invalid_basis!("{context}: constructive penalty Gram is not representable");
        }
        Ok(Self {
            factor: self.factor.mapv(|value| value * root),
            matrix,
            // Zero times a penalty leaves everything free, and the frame would no longer say so.
            structural_null_frame: (scale > 0.0).then(|| self.structural_null_frame.clone()).flatten(),
        })
    }

    /// The quadratic over its Frobenius norm, and that norm. An exactly zero one has no scale:
    /// it is returned as it is, with scale one.
    pub(crate) fn normalized(self) -> (Self, f64) {
        let norm = stable_euclidean_norm(self.matrix.iter().copied());
        if norm == 0.0 {
            return (self, 1.0);
        }
        let normalized = Self {
            factor: self.factor / norm.sqrt(),
            matrix: self.matrix / norm,
            structural_null_frame: self.structural_null_frame,
        };
        (normalized, norm)
    }

    /// `S₁ ⊗ S₂` on the products of two charts' coefficients, with the factor `A₁ ⊗ A₂`.
    ///
    /// The matrix is the product of the two matrices and not the Gram of the new factor, so a
    /// zero in either stays an exact zero: `I ⊗ S` is block diagonal, and its spectrum is that
    /// of `S`.
    pub(crate) fn kronecker(&self, right: &Self) -> Self {
        use gam_problem::penalty_matrix::kronecker_product;
        Self {
            factor: kronecker_product(&self.factor, &right.factor),
            matrix: kronecker_product(&self.matrix, &right.matrix),
            structural_null_frame: None,
        }
    }

    /// The sum: its factor is all factors under each other.
    pub fn sum(terms: &[Self], context: &str) -> Result<Self, BasisError> {
        let coefficient_dim = terms.first().map(|term| term.factor.ncols()).unwrap_or(0);
        if terms
            .iter()
            .any(|term| term.factor.ncols() != coefficient_dim)
        {
            crate::bail_dim_basis!(
                "{context}: constructive penalty sum has inconsistent coefficient dimensions"
            );
        }
        let rows = terms.iter().map(|term| term.factor.nrows()).sum();
        let mut factor = Array2::<f64>::zeros((rows, coefficient_dim));
        let mut start = 0usize;
        for term in terms {
            let end = start + term.factor.nrows();
            factor.slice_mut(s![start..end, ..]).assign(&term.factor);
            start = end;
        }
        let mut out = Self::from_energy_factor(factor, context)?;
        // What every term leaves free, the sum leaves free, and nothing else.
        let frame = terms.first().and_then(|term| term.structural_null_frame.as_ref());
        if terms.iter().all(|term| term.structural_null_frame.as_ref() == frame) {
            out.structural_null_frame = frame.cloned();
        }
        Ok(out)
    }

    pub fn zero(dimension: usize) -> Self {
        Self {
            factor: Array2::zeros((0, dimension)),
            matrix: Array2::zeros((dimension, dimension)),
            structural_null_frame: None,
        }
    }
}

/// The frame of `TᵀST` when `frame` is that of `S`: the `γ` with `T·γ` in its span, or the null
/// space of `(I − FFᵀ)·T`. `None` only if the shapes don't fit or the factorization fails.
fn transport_structural_null_frame(
    frame: &Array2<f64>,
    transform: &Array2<f64>,
) -> Option<Array2<f64>> {
    if transform.nrows() != frame.nrows() {
        return None;
    }
    let projected = transform - &frame.dot(&frame.t().dot(transform));
    // The function returns the null space of its argument's transpose. The singular values are
    // sines of angles between frames, so the gap is wide unless the new coefficients graze the free
    // functions.
    //
    // What lies inside the span leaves only rounding: the frame's own defect, that of the two
    // products and that of the factorization. All three go by the size of `T` and not of
    // `projected`, which is nothing but this rounding where the frame holds everything.
    let size = stable_euclidean_norm(transform.iter().copied());
    let (raw, reduced) = transform.dim();
    let held = frame.ncols();
    let products = held as f64 * gam_linalg::roundoff::accumulation_growth(raw + held);
    let defect = gam_linalg::roundoff::basis_orthonormality_defect(frame.view());
    let cutoff = size * (defect + products)
        + gam_linalg::roundoff::householder_qr_backward_band(reduced, raw, size);
    gam_linalg::faer_ndarray::rrqr_nullspace_basis_with_cutoff(&projected.t(), cutoff)
        .ok()
        .map(|(null, _)| null)
}

impl std::fmt::Debug for ConstructiveQuadratic {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ConstructiveQuadratic")
            .field(
                "factor",
                &format_args!("{}×{}", self.factor.nrows(), self.factor.ncols()),
            )
            .field(
                "matrix",
                &format_args!("{}×{}", self.matrix.nrows(), self.matrix.ncols()),
            )
            .field(
                "structural_null_frame",
                &self
                    .structural_null_frame
                    .as_ref()
                    .map(|frame| format!("{}×{}", frame.nrows(), frame.ncols())),
            )
            .finish()
    }
}

impl std::ops::Deref for ConstructiveQuadratic {
    type Target = Array2<f64>;

    fn deref(&self) -> &Self::Target {
        &self.matrix
    }
}

#[derive(Clone)]
pub struct PenaltyCandidate {
    pub matrix: ConstructiveQuadratic,
    pub source: PenaltySource,
    pub normalization_scale: f64,
}

impl std::fmt::Debug for PenaltyCandidate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PenaltyCandidate")
            .field(
                "matrix",
                &format_args!("{}×{}", self.matrix.nrows(), self.matrix.ncols()),
            )
            .field("source", &self.source)
            .field("normalization_scale", &self.normalization_scale)
            .finish()
    }
}

#[derive(Clone)]
pub struct CanonicalPenaltyBlock {
    pub sym_penalty: Array2<f64>,
    pub eigenvalues: Array1<f64>,
    pub eigenvectors: Array2<f64>,
    pub rank: usize,
    pub nullity: usize,
    /// Directions of negative curvature, which belong neither to the range nor to the null space
    /// (#1425).
    pub negative_dim: usize,
    pub rank_tol: f64,
    pub noise_tol: f64,
    pub iszero: bool,
}

impl std::fmt::Debug for CanonicalPenaltyBlock {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CanonicalPenaltyBlock")
            .field(
                "sym_penalty",
                &format_args!("{}×{}", self.sym_penalty.nrows(), self.sym_penalty.ncols()),
            )
            .field("eigenvalues", &self.eigenvalues)
            .field(
                "eigenvectors",
                &format_args!(
                    "{}×{}",
                    self.eigenvectors.nrows(),
                    self.eigenvectors.ncols()
                ),
            )
            .field("rank", &self.rank)
            .field("nullity", &self.nullity)
            .field("negative_dim", &self.negative_dim)
            .field("rank_tol", &self.rank_tol)
            .field("noise_tol", &self.noise_tol)
            .field("iszero", &self.iszero)
            .finish()
    }
}

pub use gam_problem::PenaltyPsiDerivative;

#[derive(Debug)]
pub struct BasisPsiDerivativeResult {
    pub design_derivative: Array2<f64>,
    pub penalties_derivative: Vec<PenaltyPsiDerivative>,
    /// Operator-backed design derivative for standalone first-derivative
    /// callers. Bundled first+second callers receive the shared operator on
    /// `BasisPsiDerivativeBundle` instead.
    pub implicit_operator: Option<ImplicitDesignPsiDerivative>,
}

#[derive(Debug)]
pub struct BasisPsiSecondDerivativeResult {
    pub designsecond_derivative: Array2<f64>,
    pub penaltiessecond_derivative: Vec<PenaltyPsiDerivative>,
    /// Operator-backed design derivative for standalone second-derivative
    /// callers. Bundled first+second callers receive the shared operator on
    /// `BasisPsiDerivativeBundle` instead.
    pub implicit_operator: Option<ImplicitDesignPsiDerivative>,
}

#[derive(Debug)]
pub struct BasisPsiDerivativeBundle {
    pub first: BasisPsiDerivativeResult,
    pub second: BasisPsiSecondDerivativeResult,
    /// The derivatives of the design as one operator for both orders.
    pub implicit_operator: Option<ImplicitDesignPsiDerivative>,
}

impl BasisPsiDerivativeBundle {
    /// A bundle whose design derivatives live in `design_operator` alone; its
    /// dense matrices are empty.
    pub(crate) fn operator_backed(
        design_operator: ImplicitDesignPsiDerivative,
        penalties_derivative: Vec<PenaltyPsiDerivative>,
        penaltiessecond_derivative: Vec<PenaltyPsiDerivative>,
    ) -> Self {
        Self {
            first: BasisPsiDerivativeResult {
                design_derivative: Array2::zeros((0, 0)),
                penalties_derivative,
                implicit_operator: None,
            },
            second: BasisPsiSecondDerivativeResult {
                designsecond_derivative: Array2::zeros((0, 0)),
                penaltiessecond_derivative,
                implicit_operator: None,
            },
            implicit_operator: Some(design_operator),
        }
    }
}

/// The derivatives of an anisotropic smooth by the `ψ_a = log κ_a` of its axes: `d` first ones, `d`
/// second ones, and the mixed ones on demand.
///
/// A mixed one is `∂²φ/∂ψ_a∂ψ_b = t·s_a·s_b`, so `implicit_operator` keeps `t` and the `s_a` and
/// not `d²` matrices. Without that operator at most one axis moves the design, and there is no
/// mixed one.
#[derive(Clone)]
pub struct AnisoBasisPsiDerivatives {
    /// `∂X/∂ψ_a`, one matrix per axis. Empty where only the operator has it.
    pub design_first: Vec<Array2<f64>>,
    /// `∂²X/∂ψ_a²`, one matrix per axis. Empty where only the operator has it.
    pub design_second_diag: Vec<Array2<f64>>,
    /// `∂S_m/∂ψ_a` for each axis and penalty.
    pub penalties_first: Vec<Vec<PenaltyPsiDerivative>>,
    /// `∂²S_m/∂ψ_a²` for each axis and penalty.
    pub penalties_second_diag: Vec<Vec<PenaltyPsiDerivative>>,
    /// The pairs `a < b` for which there is a mixed derivative of the penalties.
    pub penalties_cross_pairs: Vec<(usize, usize)>,
    /// Those derivatives, one pair at a time.
    pub penalties_cross_provider: Option<AnisoPenaltyCrossProvider>,
    /// The derivatives of the design as an operator, the mixed ones included.
    pub implicit_operator: Option<ImplicitDesignPsiDerivative>,
}

#[derive(Clone)]
pub struct AnisoPenaltyCrossProvider(
    std::sync::Arc<
        dyn Fn(usize, usize) -> Result<Vec<PenaltyPsiDerivative>, BasisError>
            + Send
            + Sync
            + 'static,
    >,
);

impl AnisoPenaltyCrossProvider {
    pub(crate) fn new<F>(f: F) -> Self
    where
        F: Fn(usize, usize) -> Result<Vec<PenaltyPsiDerivative>, BasisError>
            + Send
            + Sync
            + 'static,
    {
        Self(std::sync::Arc::new(f))
    }

    pub fn evaluate(
        &self,
        axis_a: usize,
        axis_b: usize,
    ) -> Result<Vec<PenaltyPsiDerivative>, BasisError> {
        (self.0)(axis_a, axis_b)
    }
}


pub const SPATIAL_CENTER_CENTER_MAX_BYTES: usize = 512 * 1024 * 1024; // 512 MiB
pub(crate) const DESIGN_CROSS_CHUNK_SIZE: usize = 1024;

/// Whether the derivatives of an `n × p` design by `d` axes are kept as an operator: whether the
/// first, second and mixed ones as matrices, about `3d` of them, would take more than
/// `policy.max_single_materialization_bytes`. The operator takes `n · centers · d` numbers.
pub fn should_use_implicit_operators_with_policy(
    n: usize,
    p: usize,
    d: usize,
    policy: &gam_runtime::resource::ResourcePolicy,
) -> bool {
    let dense_bytes = 3usize
        .saturating_mul(n)
        .saturating_mul(p)
        .saturating_mul(d)
        .saturating_mul(8);
    dense_bytes > policy.max_single_materialization_bytes
}

pub(crate) fn implicit_radial_cache_bytes(n: usize, k: usize, n_axes: usize) -> usize {
    n.saturating_mul(k)
        .saturating_mul(n_axes.saturating_add(3))
        .saturating_mul(8)
}

pub(crate) fn should_cache_implicit_radial_components(
    n: usize,
    k: usize,
    n_axes: usize,
    policy: &gam_runtime::resource::ResourcePolicy,
) -> bool {
    implicit_radial_cache_bytes(n, k, n_axes) <= policy.max_operator_cache_bytes
}

pub(crate) fn assert_no_dense_derivative_materialization(n: usize, p: usize, d_pc: usize) {
    let first = dense_design_bytes(n, p).saturating_mul(d_pc);
    let second = dense_design_bytes(n, p).saturating_mul(d_pc.saturating_mul(d_pc));
    // A policy that demands operators refuses every dense derivative, the default one only those
    // that together exceed the budget for one matrix.
    let policy = gam_runtime::resource::ResourcePolicy::default_library();
    let budget = policy.max_single_materialization_bytes;
    let needed = first.saturating_add(second);
    match policy.derivative_storage_mode {
        gam_runtime::resource::DerivativeStorageMode::AnalyticOperatorRequired => {
            // SAFETY: the caller has built what the policy forbids.
            panic!(
                "spatial PC Duchon derivative designs must remain operator-backed; refused persistent dense derivative materialization (n={n}, p={p}, d_pc={d_pc}, first_order={:.1} MiB, second_order={:.1} MiB)",
                first as f64 / (1024.0 * 1024.0),
                second as f64 / (1024.0 * 1024.0),
            );
        }
        gam_runtime::resource::DerivativeStorageMode::MaterializeIfSmall => {
            // SAFETY: the caller should have taken the operator.
            assert!(
                needed <= budget,
                "spatial PC Duchon derivative designs would exceed the single-materialization budget; refused persistent dense derivative materialization (n={n}, p={p}, d_pc={d_pc}, first_order={:.1} MiB, second_order={:.1} MiB, budget={:.1} MiB)",
                first as f64 / (1024.0 * 1024.0),
                second as f64 / (1024.0 * 1024.0),
                budget as f64 / (1024.0 * 1024.0),
            );
        }
    }
}

pub(crate) fn assert_spatial_centers_below_large_scale_cap(
    d_pc: usize,
    centers: ArrayView2<'_, f64>,
) -> Result<(), BasisError> {
    if centers.ncols() != d_pc {
        crate::bail_dim_basis!(
            "spatial PC center dimension mismatch: centers have {} columns, expected {d_pc}",
            centers.ncols()
        );
    }
    let k = centers.nrows();
    let centers_bytes = dense_design_bytes(k, d_pc);
    let center_center_bytes = dense_design_bytes(k, k);
    if centers_bytes > SPATIAL_CENTER_CENTER_MAX_BYTES {
        crate::bail_invalid_basis!(
            "spatial PC centers exceed center storage cap: K={k}, d_pc={d_pc}, centers={:.1} MiB, cap={:.1} MiB",
            centers_bytes as f64 / (1024.0 * 1024.0),
            SPATIAL_CENTER_CENTER_MAX_BYTES as f64 / (1024.0 * 1024.0),
        );
    }
    if center_center_bytes > SPATIAL_CENTER_CENTER_MAX_BYTES {
        crate::bail_invalid_basis!(
            "spatial PC centers exceed center-center large-scale cap: K={k}, d_pc={d_pc}, KxK={:.1} MiB, cap={:.1} MiB",
            center_center_bytes as f64 / (1024.0 * 1024.0),
            SPATIAL_CENTER_CENTER_MAX_BYTES as f64 / (1024.0 * 1024.0),
        );
    }
    Ok(())
}

pub(crate) fn dense_design_bytes(n: usize, p: usize) -> usize {
    n.saturating_mul(p)
        .saturating_mul(std::mem::size_of::<f64>())
}

pub(crate) fn should_use_lazy_spatial_design(
    n: usize,
    p: usize,
    policy: &gam_runtime::resource::ResourcePolicy,
) -> bool {
    matches!(
        policy.derivative_storage_mode,
        gam_runtime::resource::DerivativeStorageMode::AnalyticOperatorRequired
    ) || dense_design_bytes(n, p) > policy.max_single_materialization_bytes
}

pub(crate) fn wrap_dense_design_with_transform(
    design: DesignMatrix,
    transform: &Array2<f64>,
    label: &str,
) -> Result<DesignMatrix, BasisError> {
    match design {
        DesignMatrix::Dense(inner) => {
            let op = CoefficientTransformOperator::new(inner, transform.clone()).map_err(|e| {
                BasisError::InvalidInput(format!("{label} coefficient transform failed: {e}"))
            })?;
            Ok(DesignMatrix::Dense(
                gam_linalg::matrix::DenseDesignMatrix::from(Arc::new(op)),
            ))
        }
        DesignMatrix::Sparse(_) => Err(BasisError::InvalidInput(format!(
            "{label} coefficient transform requires a dense/operator-backed design"
        ))),
    }
}

/// `BᵀC` of a design read in row chunks.
pub(crate) fn design_constraint_cross(
    design: &DesignMatrix,
    constraint_matrix: ArrayView2<'_, f64>,
) -> Result<Array2<f64>, BasisError> {
    Ok(design_cross_and_optional_gram(design, constraint_matrix, false)?.0)
}

/// `(BᵀC, BᵀB)` of a design read in row chunks, each chunk once for both products: a lazy
/// design evaluates all its kernel columns again for every chunk that is read.
pub(crate) fn design_cross_and_gram(
    design: &DesignMatrix,
    constraint_matrix: ArrayView2<'_, f64>,
) -> Result<(Array2<f64>, Array2<f64>), BasisError> {
    design_cross_and_optional_gram(design, constraint_matrix, true)
}

fn design_cross_and_optional_gram(
    design: &DesignMatrix,
    constraint_matrix: ArrayView2<'_, f64>,
    with_gram: bool,
) -> Result<(Array2<f64>, Array2<f64>), BasisError> {
    let n = design.nrows();
    let k = design.ncols();
    if constraint_matrix.nrows() != n {
        return Err(BasisError::ConstraintMatrixRowMismatch {
            basisrows: n,
            constraintrows: constraint_matrix.nrows(),
        });
    }
    let mut cross = Array2::<f64>::zeros((k, constraint_matrix.ncols()));
    let mut gram = Array2::<f64>::zeros((k, k));
    for start in (0..n).step_by(DESIGN_CROSS_CHUNK_SIZE) {
        let end = (start + DESIGN_CROSS_CHUNK_SIZE).min(n);
        let basis_chunk = design
            .try_row_chunk(start..end)
            .map_err(|e| BasisError::InvalidInput(e.to_string()))?;
        cross += &fast_atb(&basis_chunk, &constraint_matrix.slice(s![start..end, ..]));
        if with_gram {
            gram += &fast_ata(&basis_chunk);
        }
    }
    Ok((cross, gram))
}

/// The eigenvectors of `gram` whose eigenvalues stand out of rounding, an orthonormal frame. The
/// others carry nothing of the design on the rows `gram` was formed from.
///
/// They are not divided by `√λ`, which would make the design orthonormal on those rows. A function
/// whose support lies in a gap of the data has a small `λ`, and `s(x, by=factor)` with a sparse
/// level always has one: at a new row in the gap its column would read `1/√λ`, 2·10⁵ on a level of
/// nine rows. The penalty `TᵀST` would spread by `1/λ`, and since its rank is read against its
/// largest eigenvalue, penalized directions would pass for free ones and lose their curvature
/// penalty. An orthonormal `T` interlaces the spectrum of `S`, so the rank stays what it was.
pub(crate) fn positive_spectral_frame_from_gram(
    gram: &Array2<f64>,
) -> Result<Array2<f64>, BasisError> {
    let (eigenvalues, eigenvectors) = gram.eigh(Side::Lower).map_err(BasisError::LinalgError)?;
    let max_eval = eigenvalues.iter().copied().fold(0.0_f64, f64::max);
    // The eigensolver's own rounding, which scales with the matrix. An absolute floor would swallow
    // a sound but small one, such as that of a Duchon kernel with a length scale in many
    // dimensions. A matrix of zeros keeps nothing (#4045).
    let tol = gam_linalg::roundoff::symmetric_spectrum_rounding_band(
        eigenvalues.as_slice().expect("contiguous eigenvalues"),
    );
    let keep = eigenvalues.iter().filter(|&&ev| ev > tol).count();
    if keep == 0 {
        let min_ev = eigenvalues.iter().copied().fold(f64::INFINITY, f64::min);
        return Err(BasisError::ConstraintNullspaceCollapsed {
            site: "positive_spectral_frame_from_gram",
            cross_rank: 0,
            coeff_dim: gram.nrows(),
            cross_frobenius: gram.iter().map(|v| v * v).sum::<f64>().sqrt(),
            gram_spectrum: format!(
                "max eigenvalue {max_eval:.3e} (min {min_ev:.3e}, spectral tolerance {tol:.3e})"
            ),
        });
    }
    // Eigenvalues come in ascending order.
    let eig_start = eigenvalues.len() - keep;
    Ok(eigenvectors.slice(s![.., eig_start..]).to_owned())
}

pub(crate) fn stabilized_orthogonality_transform_from_gram(
    gram: &Array2<f64>,
    transform: &Array2<f64>,
) -> Result<Array2<f64>, BasisError> {
    let constrained_gram = {
        let gt = fast_ab(gram, transform);
        fast_atb(transform, &gt)
    };
    let frame = positive_spectral_frame_from_gram(&constrained_gram)?;
    Ok(fast_ab(transform, &frame))
}

pub(crate) fn orthogonality_transform_from_cross_and_gram(
    constraint_cross: &Array2<f64>,
    gram: &Array2<f64>,
) -> Result<Array2<f64>, BasisError> {
    // The null space is taken from the cross product alone, in the coefficients of the design. In
    // the range of a collinear design it might find no room, although `k − rank(M) > 0` whenever
    // the constraints are fewer than the columns.
    if constraint_cross.nrows() == 0 {
        return Err(BasisError::InsufficientColumnsForConstraint { found: 0 });
    }
    let transform_raw = constraint_nullspace(
        &constraint_cross.view(),
        "orthogonality_transform_from_cross_and_gram",
    )?;

    // Of those coefficients keep the ones the design can see.
    stabilized_orthogonality_transform_from_gram(gram, &transform_raw)
}

/// `constraint_matrix` with columns of unit length.
///
/// How many directions a constraint takes from a design is the rank of `BᵀC`, against a floor that
/// is absolute for a small product. Unit columns make that a statement about cosines. A column of
/// ones has length √n and lifted the rounding of a design already orthogonal to it up to the floor,
/// so that turning the covariates decided whether a direction was lost (#1818).
fn with_unit_columns(constraint_matrix: ArrayView2<'_, f64>) -> Array2<f64> {
    let mut constraint = constraint_matrix.to_owned();
    for mut column in constraint.columns_mut() {
        let norm = column.dot(&column).sqrt();
        if norm > 0.0 && norm.is_finite() {
            column /= norm;
        }
    }
    constraint
}

/// The orthonormal frame of all coefficients `β` of a design with `(Bβ)ᵀC = 0`, also of those
/// with `Bβ = 0`: functions that no row sees.
pub(crate) fn coefficients_orthogonal_to(
    design: &DesignMatrix,
    constraint_matrix: ArrayView2<'_, f64>,
) -> Result<Array2<f64>, BasisError> {
    if design.ncols() == 0 {
        return Err(BasisError::InsufficientColumnsForConstraint { found: 0 });
    }
    let constraint = with_unit_columns(constraint_matrix);
    let cross = design_constraint_cross(design, constraint.view())?;
    constraint_nullspace(&cross.view(), "coefficients_orthogonal_to")
}

/// The orthonormal coefficient frame `Z` of a design's directions orthogonal to every column of
/// `constraint_matrix`: `(B·Z)ᵀC = 0`.
///
/// It costs the design one coefficient direction for each constraint direction it overlaps. That
/// is free only where the design spans the constraint, see
/// [`FixedRowSpaceProjector::is_spanned_by`].
pub(crate) fn orthogonality_transform_for_design(
    design: &DesignMatrix,
    constraint_matrix: ArrayView2<'_, f64>,
) -> Result<Array2<f64>, BasisError> {
    let k = design.ncols();
    if k == 0 {
        return Err(BasisError::InsufficientColumnsForConstraint { found: 0 });
    }
    if constraint_matrix.ncols() == 0 {
        return Ok(Array2::eye(k));
    }
    let constraint = with_unit_columns(constraint_matrix);
    let (constraint_cross, gram) = design_cross_and_gram(design, constraint.view())?;
    orthogonality_transform_from_cross_and_gram(&constraint_cross, &gram)
}

#[cfg(test)]
mod saturation_escalation_tests {
    use super::*;

    #[test]
    fn resolution_rank_is_the_exact_penalized_rate() {
        // Cubic-spline penalty (m = 2) on one axis: ceil(n^{1/5}).
        assert_eq!(penalized_resolution_rank(100, 1, 2), 3);
        assert_eq!(penalized_resolution_rank(1_000, 1, 2), 4);
        assert_eq!(penalized_resolution_rank(10_000, 1, 2), 7);
        // n = 10^5 is an exact fifth power: the rank is exactly 10, not the
        // 11 a floating-point `ceil(10.000000000000002)` would give.
        assert_eq!(penalized_resolution_rank(100_000, 1, 2), 10);
        assert_eq!(penalized_resolution_rank(100_001, 1, 2), 11);
        // Thin-plate order in 2-D (m = 2): ceil(n^{1/3}); 1000 is a cube.
        assert_eq!(penalized_resolution_rank(1_000, 2, 2), 10);
        assert_eq!(penalized_resolution_rank(1_001, 2, 2), 11);
        assert_eq!(penalized_resolution_rank(0, 2, 2), 0);
        assert_eq!(penalized_resolution_rank(1, 2, 2), 1);
        // Growth is unbounded in n: no constant ceiling.
        let mut previous = 0;
        for exponent in 2..=9 {
            let rank = penalized_resolution_rank(10usize.pow(exponent), 1, 2);
            assert!(rank >= previous);
            previous = rank;
        }
        assert!(penalized_resolution_rank(1_000_000_000, 1, 2) >= 63);
        // Very high dimensions fall back to the log comparison without
        // overflow and still satisfy r^den >= n^num.
        let rank = penalized_resolution_rank(1_000_000, 16, 9);
        assert!((rank as f64).ln() * 34.0 >= 16.0 * (1.0e6f64).ln() - 1e-9);
        assert!(((rank - 1) as f64).ln() * 34.0 < 16.0 * (1.0e6f64).ln());
    }

    #[test]
    fn minimal_embedding_order_is_the_least_rkhs_order() {
        assert_eq!(minimal_embedding_order(1), 1);
        assert_eq!(minimal_embedding_order(2), 2);
        assert_eq!(minimal_embedding_order(3), 2);
        assert_eq!(minimal_embedding_order(4), 3);
        for d in 1..20 {
            assert!(2 * minimal_embedding_order(d) > d);
            assert!(2 * (minimal_embedding_order(d) - 1) <= d);
        }
    }

    #[test]
    fn starting_count_is_nullspace_plus_resolution_rank() {
        // 2-D thin plate: 3 null directions + ceil(n^{1/3}).
        assert_eq!(starting_num_centers(400, 2, 3), 3 + 8);
        assert_eq!(starting_num_centers(1_500, 2, 3), 3 + 12);
        assert_eq!(starting_num_centers(100_000, 2, 3), 3 + 47);
        // No constant low-rank resolution: the pilot tracks n in every
        // dimension, where `10 * 3^(d-1)` pinned it.
        assert!(starting_num_centers(100_000, 2, 3) > starting_num_centers(10_000, 2, 3));
        assert!(starting_num_centers(10_000, 2, 3) > starting_num_centers(1_000, 2, 3));
        // Bounded only by the row count: at n = 16 a 2-D thin plate keeps its
        // 3 null directions plus the penalized span the rows resolve.
        assert_eq!(starting_num_centers(16, 2, 3), 3 + 3);
        // The provisioned default is one nested refinement of the SAME rank,
        // carrying no null space of its own, so the two sit a factor of two
        // apart and neither is a clamp on the other (#3149).
        assert_eq!(default_num_centers(16, 2), refined_num_centers(3));
        for (n, d) in [(20, 2), (100, 4), (100_000, 1), (5_000, 16)] {
            assert!(starting_num_centers(n, d, d + 1) <= n);
        }
        assert_eq!(starting_num_centers(3, 5, 6), 3);
        assert_eq!(starting_num_centers(1, 2, 3), 1);
    }

    #[test]
    fn refinement_is_one_nested_uniform_split() {
        // K internal knots bound K + 1 intervals; splitting each once leaves
        // 2(K + 1) intervals, i.e. 2K + 1 internal knots, and every old knot
        // is still a knot.
        assert_eq!(refined_internal_knots(0), 1);
        assert_eq!(refined_internal_knots(4), 9);
        assert_eq!(refined_periodic_basis(6), 12);
        assert_eq!(refined_num_centers(15), 30);
        // Harmonic degree: L(L+2) non-constant directions; 3 -> 15 directions,
        // the refined degree is the least with at least 30.
        assert_eq!(refined_harmonic_degree(3), 5);
        assert_eq!(refined_harmonic_degree(0), 1);
        for l in 1..30usize {
            let refined = refined_harmonic_degree(l);
            assert!(refined * (refined + 2) >= 2 * l * (l + 2));
            assert!((refined - 1) * (refined + 1) < 2 * l * (l + 2) || refined == l + 1);
        }
        assert_eq!(refined_internal_knots(usize::MAX), usize::MAX);
    }
}

#[cfg(test)]
mod containment_tests {
    use super::*;
    fn dense(m: Array2<f64>) -> DesignMatrix {
        DesignMatrix::Dense(gam_linalg::matrix::DenseDesignMatrix::from(m))
    }

    fn projector(constraint: &Array2<f64>) -> FixedRowSpaceProjector {
        FixedRowSpaceProjector::from_constraint_block(constraint.view()).expect("projector")
    }

    fn spans(basis: &Array2<f64>, constraint: &Array2<f64>) -> bool {
        projector(constraint).is_spanned_by(&dense(basis.clone())).expect("containment")
    }

    /// The frame `T` a smooth keeps when `constraint` is projected out of its rows, and its
    /// block `X·T − C·R`.
    fn residualized(basis: &Array2<f64>, constraint: &Array2<f64>) -> (Array2<f64>, Array2<f64>) {
        let projector = projector(constraint);
        let gram = projector.complement_gram(&dense(basis.clone())).expect("residual Gram");
        let frame = positive_spectral_frame_from_gram(&gram).expect("frame");
        let kept = basis.dot(&frame);
        let correction = projector.row_space_correction(&dense(kept.clone())).expect("correction");
        (frame, kept - constraint.dot(&correction))
    }

    #[test]
    fn a_polynomial_basis_spans_the_constant() {
        let n = 40usize;
        let mut basis = Array2::<f64>::zeros((n, 3));
        for i in 0..n {
            let x = i as f64 / (n as f64 - 1.0);
            basis[[i, 0]] = 1.0;
            basis[[i, 1]] = x;
            basis[[i, 2]] = x * x;
        }
        let intercept = Array2::<f64>::ones((n, 1));
        assert!(spans(&basis, &intercept), "the constant is the first column");
    }

    /// A design that merely CORRELATES with the constant contributes nothing to
    /// residualize against — deleting a coefficient direction there removes a
    /// function the parametric block does not carry.
    #[test]
    fn a_basis_that_only_correlates_with_the_constant_does_not_span_it() {
        let n = 40usize;
        // Two strictly positive, non-constant columns: heavily correlated with
        // the constant (cosines ~0.99) and containing it in neither.
        let mut basis = Array2::<f64>::zeros((n, 2));
        for i in 0..n {
            let x = i as f64 / (n as f64 - 1.0);
            basis[[i, 0]] = (-0.3 * x).exp();
            basis[[i, 1]] = (-0.9 * x).exp();
        }
        let intercept = Array2::<f64>::ones((n, 1));
        assert!(
            !spans(&basis, &intercept),
            "a merely-correlated constant is not contained and licenses no deletion"
        );
        // And the correlation really is high, so this is not passing by the
        // directions being unrelated: the test would be vacuous if it were.
        let ones = Array1::<f64>::ones(n);
        let cross = basis.t().dot(&ones);
        let gram = basis.t().dot(&basis);
        let (evals, evecs) = FaerEigh::eigh(&gram, Side::Lower).expect("gram");
        let projected = evecs.t().dot(&cross);
        let mut solved = Array1::<f64>::zeros(projected.len());
        for i in 0..projected.len() {
            solved[i] = projected[i] / evals[i];
        }
        let fitted = basis.dot(&evecs.dot(&solved));
        let residual = &ones - &fitted;
        let sine = residual.dot(&residual).sqrt() / ones.dot(&ones).sqrt();
        assert!(
            sine > 1.0e-3 && sine < 0.5,
            "the fixture must be genuinely correlated-but-not-containing; sin θ = {sine}"
        );
    }

    /// One direction of the block outside the span is enough: deleting for it would lose a
    /// function no other term has.
    #[test]
    fn a_block_with_one_direction_outside_the_span_is_not_spanned() {
        let n = 40usize;
        let mut basis = Array2::<f64>::zeros((n, 2));
        for i in 0..n {
            let x = i as f64 / (n as f64 - 1.0);
            basis[[i, 0]] = 1.0;
            basis[[i, 1]] = (-0.9 * x).exp();
        }
        let mut block = Array2::<f64>::zeros((n, 2));
        for i in 0..n {
            let x = i as f64 / (n as f64 - 1.0);
            block[[i, 0]] = 1.0;
            block[[i, 1]] = x;
        }
        assert!(spans(&basis, &block.slice(s![.., ..1]).to_owned()), "the constant is in the span");
        assert!(!spans(&basis, &block), "the straight line is not");
    }

    /// The span-preserving construction, on the fixture that made the deletion
    /// wrong: two decaying exponentials that CORRELATE with the constant.
    ///
    /// Three properties, and they are the whole argument for residualizing
    /// rather than deleting:
    ///
    /// 1. the realized block comes out orthogonal to the constraint at roundoff
    ///    — the invariant the step exists for;
    /// 2. it costs NO coefficient direction — the deletion costs one;
    /// 3. `span([C | X·T − C·R]) == span([C | X])` exactly, which is what makes
    ///    (2) a fact rather than a preference.
    #[test]
    fn residualizing_a_correlated_block_is_orthogonal_and_costs_no_dimension() {
        let n = 40usize;
        let mut basis = Array2::<f64>::zeros((n, 2));
        for i in 0..n {
            let x = i as f64 / (n as f64 - 1.0);
            basis[[i, 0]] = (-0.3 * x).exp();
            basis[[i, 1]] = (-0.9 * x).exp();
        }
        let intercept = Array2::<f64>::ones((n, 1));
        let (frame, realized) = residualized(&basis, &intercept);
        assert_eq!(
            frame.ncols(),
            2,
            "a non-contained constraint costs no coefficient direction"
        );
        let cross = realized.t().dot(&intercept);
        let relative = cross.iter().map(|v| v * v).sum::<f64>().sqrt()
            / (realized.iter().map(|v| v * v).sum::<f64>().sqrt()
                * intercept.iter().map(|v| v * v).sum::<f64>().sqrt());
        // The bar is DERIVED rather than chosen. `X̃ᵀC` is accumulated over `n`
        // products of size `‖x‖‖c‖`, so relative to `‖X̃‖‖C‖` its floating-point
        // floor carries the amplification `‖X‖/‖X̃‖` — which on a fixture built
        // to be nearly collinear with its constraint is exactly `1/sin θ` and is
        // the reason a fixed `1e-14` would be a statement about this fixture
        // rather than about the arithmetic.
        let amplification = basis.iter().map(|v| v * v).sum::<f64>().sqrt()
            / realized.iter().map(|v| v * v).sum::<f64>().sqrt();
        let floor = (n as f64) * f64::EPSILON * amplification;
        assert!(
            floor < 1.0e-8,
            "the derived floor must stay far below the shipped ORTHOGONALITY_REL_RESIDUAL_TOL \
             or this assertion is vacuous; got {floor:e} at amplification {amplification:e}"
        );
        assert!(
            relative <= floor,
            "residualized block must be orthogonal to its constraint at the accumulation's own \
             floor; got {relative:e} against {floor:e}"
        );
        // Span preservation, stated as a measurement: the orthogonal projection
        // of an arbitrary vector onto `[C | X]` and onto `[C | X·T − C·R]` must
        // agree. The classical deletion FAILS this, and the same statistic on it
        // is asserted below so the test cannot pass by the fixture being easy.
        let mut target = Array1::<f64>::zeros(n);
        for i in 0..n {
            let x = i as f64 / (n as f64 - 1.0);
            target[i] = (-0.6 * x).exp();
        }
        let mut original = Array2::<f64>::zeros((n, 3));
        original.slice_mut(s![.., ..1]).assign(&intercept);
        original.slice_mut(s![.., 1..]).assign(&basis);
        let mut residualized = Array2::<f64>::zeros((n, 3));
        residualized.slice_mut(s![.., ..1]).assign(&intercept);
        residualized.slice_mut(s![.., 1..]).assign(&realized);
        let gap = |design: &Array2<f64>| -> f64 {
            let gram = design.t().dot(design);
            let rhs = design.t().dot(&target);
            let (evals, evecs) = FaerEigh::eigh(&gram, Side::Lower).expect("gram");
            let top = evals.iter().cloned().fold(0.0_f64, f64::max);
            let projected = evecs.t().dot(&rhs);
            let mut solved = Array1::<f64>::zeros(projected.len());
            for i in 0..projected.len() {
                if evals[i] > top * 1.0e-12 {
                    solved[i] = projected[i] / evals[i];
                }
            }
            let fitted = design.dot(&evecs.dot(&solved));
            let residual = &target - &fitted;
            residual.dot(&residual).sqrt() / target.dot(&target).sqrt()
        };
        let original_gap = gap(&original);
        let residualized_gap = gap(&residualized);
        assert!(
            (original_gap - residualized_gap).abs() <= 1.0e-10 * (1.0 + original_gap),
            "residualization must preserve the model span: {original_gap:e} vs {residualized_gap:e}"
        );
        // The negative control: the deletion this replaces LOSES span here.
        let deletion =
            orthogonality_transform_for_design(&dense(basis.clone()), intercept.view())
                .expect("test");
        assert_eq!(
            deletion.ncols(),
            1,
            "the deletion costs exactly the dimension this test is about"
        );
        let mut deleted = Array2::<f64>::zeros((n, 2));
        deleted.slice_mut(s![.., ..1]).assign(&intercept);
        deleted.slice_mut(s![.., 1..]).assign(&basis.dot(&deletion));
        let deleted_gap = gap(&deleted);
        assert!(
            deleted_gap > 10.0 * original_gap.max(1.0e-14),
            "the fixture must be one where the deletion actually loses something: \
             {original_gap:e} -> {deleted_gap:e}"
        );
    }

    /// On a span that CONTAINS the constant, residualization reproduces the
    /// classical constrained basis: it drops exactly one coefficient direction,
    /// by the rank test rather than by a predicate, and lands on the same span.
    ///
    /// This is the continuity claim made concrete — the two constructions are
    /// not alternatives that meet at a threshold, they agree at containment.
    #[test]
    fn residualizing_a_contained_block_reproduces_the_classical_deletion() {
        let n = 40usize;
        let mut basis = Array2::<f64>::zeros((n, 3));
        for i in 0..n {
            let x = i as f64 / (n as f64 - 1.0);
            basis[[i, 0]] = 1.0;
            basis[[i, 1]] = x;
            basis[[i, 2]] = x * x;
        }
        let intercept = Array2::<f64>::ones((n, 1));
        let (frame, realized) = residualized(&basis, &intercept);
        assert_eq!(
            frame.ncols(),
            2,
            "the constant IS in this span, so the rank test drops exactly one direction"
        );
        let deletion =
            orthogonality_transform_for_design(&dense(basis.clone()), intercept.view())
                .expect("test");
        let deleted = basis.dot(&deletion);
        assert_eq!(deleted.ncols(), realized.ncols());
        // Same span: each block's columns are reproduced by the other to
        // roundoff.
        let reproduces = |from: &Array2<f64>, to: &Array2<f64>| -> f64 {
            let gram = from.t().dot(from);
            let rhs = from.t().dot(to);
            let (evals, evecs) = FaerEigh::eigh(&gram, Side::Lower).expect("gram");
            let top = evals.iter().cloned().fold(0.0_f64, f64::max);
            let mut solved = evecs.t().dot(&rhs);
            for i in 0..evals.len() {
                let scale = if evals[i] > top * 1.0e-12 {
                    1.0 / evals[i]
                } else {
                    0.0
                };
                for j in 0..solved.ncols() {
                    solved[[i, j]] *= scale;
                }
            }
            let approximation = from.dot(&evecs.dot(&solved));
            let gap = to - &approximation;
            gap.iter().map(|v| v * v).sum::<f64>().sqrt()
                / to.iter().map(|v| v * v).sum::<f64>().sqrt().max(1.0e-300)
        };
        assert!(
            reproduces(&realized, &deleted) < 1.0e-12,
            "the deletion's span must be inside the residualization's"
        );
        assert!(
            reproduces(&deleted, &realized) < 1.0e-12,
            "the residualization's span must be inside the deletion's"
        );
        let cross = realized.t().dot(&intercept);
        let relative = cross.iter().map(|v| v * v).sum::<f64>().sqrt()
            / (realized.iter().map(|v| v * v).sum::<f64>().sqrt()
                * intercept.iter().map(|v| v * v).sum::<f64>().sqrt());
        assert!(relative < 1.0e-14, "got {relative:e}");
    }

    /// Linear hat functions on `knots`, evaluated at `x`: a partition of unity
    /// with local support, the shape of every B-spline by-level block.
    fn hat_basis(x: &[f64], knots: &[f64]) -> Array2<f64> {
        let mut basis = Array2::<f64>::zeros((x.len(), knots.len()));
        for (row, &xi) in x.iter().enumerate() {
            for (col, &center) in knots.iter().enumerate() {
                let left = if col == 0 { center } else { knots[col - 1] };
                let right = if col + 1 == knots.len() { center } else { knots[col + 1] };
                let value = if xi <= center && center > left {
                    (xi - left) / (center - left)
                } else if xi >= center && right > center {
                    (right - xi) / (right - center)
                } else if xi == center {
                    1.0
                } else {
                    0.0
                };
                basis[[row, col]] = value.max(0.0);
            }
        }
        basis
    }

    /// The fz0072 shape: a by-level whose rows leave a gap in the covariate, so
    /// one basis function barely touches the fit rows. The collection gauge's
    /// coefficient transform must be an orthonormal frame on BOTH arms:
    ///
    /// * the realized row at a new point inside the gap stays the size of the
    ///   raw basis row, instead of being amplified by `1/√λ` of the starved
    ///   direction (the whitened chart's failure, measured below as the
    ///   negative control);
    /// * the congruence-carried penalty `TᵀST` interlaces the spectrum of `S`,
    ///   so a rank decision made on it is the one made on `S`.
    #[test]
    fn the_collection_gauge_is_an_orthonormal_frame_across_a_data_gap() {
        let knots: Vec<f64> = (0..11).map(|k| k as f64 / 10.0).collect();
        // Fit rows on [0, 0.402] ∪ [0.598, 1]: the hat centred at 0.5 is
        // touched only at its two outermost rows, at height 0.02.
        let fit_x: Vec<f64> = (0..20)
            .map(|i| 0.402 * i as f64 / 19.0)
            .chain((0..20).map(|i| 0.598 + 0.402 * i as f64 / 19.0))
            .collect();
        let basis = hat_basis(&fit_x, &knots);
        let gap_row = hat_basis(&[0.5], &knots);
        let gap_norm = gap_row.iter().map(|v| v * v).sum::<f64>().sqrt();
        let intercept = Array2::<f64>::ones((fit_x.len(), 1));
        // Second-difference penalty on the hat coefficients.
        let p = knots.len();
        let mut diff = Array2::<f64>::zeros((p - 2, p));
        for r in 0..p - 2 {
            diff[[r, r]] = 1.0;
            diff[[r, r + 1]] = -2.0;
            diff[[r, r + 2]] = 1.0;
        }
        let penalty = diff.t().dot(&diff);
        let (penalty_evals, _) = FaerEigh::eigh(&penalty, Side::Lower).expect("penalty");
        let penalty_top = penalty_evals.iter().cloned().fold(0.0_f64, f64::max);

        let (residualized, _) = residualized(&basis, &intercept);
        let deleted =
            orthogonality_transform_for_design(&dense(basis.clone()), intercept.view())
                .expect("delete");
        for (arm, transform) in [("residualize", &residualized), ("delete", &deleted)] {
            let m = transform.ncols();
            assert_eq!(m, p - 1, "{arm}: the hats contain the constant, so one direction goes");
            let gram = transform.t().dot(transform);
            let off_identity = (&gram - &Array2::<f64>::eye(m))
                .iter()
                .fold(0.0_f64, |acc, v| acc.max(v.abs()));
            assert!(
                off_identity <= (p as f64) * 16.0 * f64::EPSILON,
                "{arm}: TᵀT must be the identity, off by {off_identity:e}"
            );
            let realized_gap = gap_row.dot(transform);
            let realized_norm = realized_gap.iter().map(|v| v * v).sum::<f64>().sqrt();
            assert!(
                realized_norm <= gap_norm * (1.0 + 1.0e-12),
                "{arm}: a gap row must not grow under the gauge: {realized_norm} vs {gap_norm}"
            );
            // Cauchy interlacing for the compression `TᵀST` of `S`:
            // λ_k(S) ≤ λ_k(TᵀST) ≤ λ_{k+p−m}(S), ascending.
            let (compressed, _) =
                FaerEigh::eigh(&transform.t().dot(&penalty).dot(transform), Side::Lower)
                    .expect("compressed penalty");
            let slack = (p as f64) * 64.0 * f64::EPSILON * penalty_top;
            for k in 0..m {
                assert!(
                    compressed[k] >= penalty_evals[k] - slack
                        && compressed[k] <= penalty_evals[k + p - m] + slack,
                    "{arm}: eigenvalue {k} of TᵀST ({:e}) left [{:e}, {:e}]",
                    compressed[k],
                    penalty_evals[k],
                    penalty_evals[k + p - m]
                );
            }
        }

        // Negative control: the whitened chart `U₊Λ₊^{-1/2}` this replaced
        // (on the delete arm the realized Gram in the frame chart IS `Λ₊`, so
        // re-whitening it reconstructs that chart up to a rotation) amplifies
        // the gap row by the starved direction's `1/√λ`. Without this the
        // fixture could pass by having no starved direction at all.
        let fit_gram = {
            let realized = basis.dot(&deleted);
            realized.t().dot(&realized)
        };
        let (evals, evecs) = FaerEigh::eigh(&fit_gram, Side::Lower).expect("fit gram");
        let smallest = evals.iter().cloned().fold(f64::INFINITY, f64::min);
        let largest = evals.iter().cloned().fold(0.0_f64, f64::max);
        let whitened_gap_norm = {
            let mut whitener = evecs.clone();
            for (col, &ev) in evals.iter().enumerate() {
                whitener.column_mut(col).mapv_inplace(|v| v / ev.sqrt());
            }
            let row = gap_row.dot(&deleted).dot(&whitener);
            row.iter().map(|v| v * v).sum::<f64>().sqrt()
        };
        assert!(
            largest / smallest > 1.0e2 && whitened_gap_norm > 10.0 * gap_norm,
            "the fixture must starve a direction: condition {:e}, whitened gap row {whitened_gap_norm} \
             vs raw {gap_norm}",
            largest / smallest
        );
    }
}
