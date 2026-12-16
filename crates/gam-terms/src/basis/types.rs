use super::*;

/// Wrapper to send a raw pointer across thread boundaries for parallel buffer fills.
/// SAFETY: every `SendPtr` value must be built from live, properly aligned `f64`
/// storage whose mutable borrow is held until all worker threads finish; callers
/// may only dereference offsets that are in-bounds and disjoint across workers.
#[derive(Clone, Copy)]
pub(crate) struct SendPtr(pub(crate) *mut f64);

// SAFETY: SendPtr only grants raw-pointer transport. Actual dereferences occur
// at call sites after row-chunk partitioning proves each thread writes a
// distinct in-bounds element of the backing Array/Vec allocation.
unsafe impl Send for SendPtr {}

// SAFETY: shared references to SendPtr are sound because the pointee is never
// accessed through the wrapper without the call-site disjoint-offset proof.
unsafe impl Sync for SendPtr {}

impl SendPtr {
    #[inline(always)]
    pub(crate) fn add(self, offset: usize) -> *mut f64 {
        // SAFETY: callers pass offsets within the backing allocation and only
        // dereference the returned pointer after proving the target element is
        // uniquely owned by that worker's chunk for the whole parallel region.
        unsafe { self.0.add(offset) }
    }
}

/// Re-export of the neutral basis-error contract. #1521: `BasisError` lives
/// in `gam-problem` so `EstimationError` can wrap it (`#[from]`) without a
/// back-edge; gam-terms re-exports it to preserve `gam_terms::basis::BasisError`.
pub use gam_problem::{BasisError, CovariateSpan};

// ============================================================================
// Unified Basis Generation API
// ============================================================================

/// Options for basis generation, controlling derivative order.
#[derive(Clone, Copy, Debug, Default)]
pub struct BasisOptions {
    /// Derivative order: 0 = value (default), 1 = first derivative, 2 = second derivative
    pub derivative_order: usize,
    /// Basis family to evaluate.
    pub basis_family: BasisFamily,
}

impl BasisOptions {
    /// Create options for evaluating basis functions (no derivative).
    pub const fn value() -> Self {
        Self {
            derivative_order: 0,
            basis_family: BasisFamily::BSpline,
        }
    }

    /// Create options for evaluating first derivatives of basis functions.
    pub const fn first_derivative() -> Self {
        Self {
            derivative_order: 1,
            basis_family: BasisFamily::BSpline,
        }
    }

    /// Create options for evaluating second derivatives of basis functions.
    pub const fn second_derivative() -> Self {
        Self {
            derivative_order: 2,
            basis_family: BasisFamily::BSpline,
        }
    }

    /// Create options for evaluating I-spline basis values.
    pub const fn i_spline() -> Self {
        Self {
            derivative_order: 0,
            basis_family: BasisFamily::ISpline,
        }
    }
}

/// Basis-family selector for 1D spline evaluation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BasisFamily {
    /// Standard B-splines.
    #[default]
    BSpline,
    /// M-splines: normalized B-splines, M_i = ((k+1)/(t_{i+k+1}-t_i)) B_i.
    MSpline,
    /// I-splines: integrated M-splines, implemented by right-cumulative
    /// sums of B-splines at degree k+1.
    ISpline,
}

/// Specifies the source of knots for basis generation.
#[derive(Clone, Debug)]
pub enum KnotSource<'a> {
    /// Use a pre-computed knot vector.
    Provided(ArrayView1<'a, f64>),
    /// Generate uniformly spaced knots based on data range.
    Generate {
        /// Data range (min, max) for knot placement.
        data_range: (f64, f64),
        /// Number of internal knots to place between boundaries.
        num_internal_knots: usize,
    },
}
/// Thin-plate regression spline basis and penalty (order m=2).
///
/// The returned basis has columns `[K_c | P]` where:
/// - `K_c` is the constrained radial basis block (`K * Z`) with
///   `P(knots)^T * α = 0` enforced via nullspace projection
/// - `P` is the TPS polynomial null-space block containing all monomials of
///   total degree `< m`, where `m = thin_plate_penalty_order(d)` (so `P` is
///   just `[1, x_1, ..., x_d]` for `d <= 3`)
///
/// The returned penalty matrix is block-diagonal with:
/// - upper-left `Omega_c = Z^T Omega Z` for the constrained radial block
/// - zero lower-right block for unpenalized polynomial terms.
///
/// For double-penalty GAMs, a second ridge penalty `I` is also returned so the
/// caller can optimize `(lambda_bending, lambdaridge)` jointly.
#[derive(Debug, Clone)]
pub(crate) struct ThinPlateSplineBasis {
    pub basis: Array2<f64>,
    pub penalty_bending: Array2<f64>,
    pub penalty_ridge: Array2<f64>,
    pub num_kernel_basis: usize,
    pub num_polynomial_basis: usize,
    /// Wood-TPRS radial reparameterization matrix `V`.
    ///
    /// Rows live in the side-constrained radial coefficient space. Columns are
    /// the retained positive bending eigendirections of `Z' Ω Z`; numerically
    /// near-null radial directions are dropped before the basis is exposed.
    /// Therefore `V` can be rectangular: design columns are `Φ Z V`, and the
    /// radial penalty is `diag(Λ_retained)`.
    pub radial_reparam: Array2<f64>,
}

/// Matérn smoothness parameter `nu` (half-integer variants with closed forms).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub enum MaternNu {
    Half,
    ThreeHalves,
    FiveHalves,
    SevenHalves,
    NineHalves,
}

impl MaternNu {
    /// The half-integer smoothness value ν as an `f64` (0.5, 1.5, …).
    pub const fn half_integer_value(self) -> f64 {
        match self {
            MaternNu::Half => 0.5,
            MaternNu::ThreeHalves => 1.5,
            MaternNu::FiveHalves => 2.5,
            MaternNu::SevenHalves => 3.5,
            MaternNu::NineHalves => 4.5,
        }
    }

    /// Whether the kernel carries the collocated third-derivative operator
    /// penalty `Σ_abc (∂³f/∂x_a∂x_b∂x_c)²` ([`PenaltySource::OperatorThirdOrder`]).
    ///
    /// The RKHS of a Matérn-ν kernel in `d` dimensions is the Sobolev space
    /// `H^m`, `m = ν + d/2`, so derivative energies through order `m` belong to
    /// its norm, and `m ≥ 3` for every ν ≥ 5/2. The collocated third derivatives
    /// must also exist at a coincident center: `φ(r)` of ν = 3/2 carries an `r³`
    /// term whose third derivative changes sign across `r = 0` (ν = 1/2 has a
    /// cusp), while ν ≥ 5/2 is `C⁴` there.
    pub const fn admits_third_order_operator(self) -> bool {
        matches!(
            self,
            MaternNu::FiveHalves | MaternNu::SevenHalves | MaternNu::NineHalves
        )
    }
}

/// Matérn radial basis and penalties.
#[derive(Debug, Clone)]
pub(crate) struct MaternSplineBasis {
    pub basis: Array2<f64>,
    pub penalty_kernel: Array2<f64>,
    pub num_polynomial_basis: usize,
}

#[derive(Debug, Clone)]
pub(crate) struct DuchonBasisDesign {
    pub(crate) basis: Array2<f64>,
}

/// Boundary-condition policy for one-dimensional smooth bases.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub enum OneDimensionalBoundary {
    /// Ordinary open interval basis with clamped endpoint behavior.
    #[default]
    Open,
    /// Periodic/cyclic basis over the half-open interval `[start, end)`.
    ///
    /// Values are evaluated modulo `period = end - start`; the basis and its
    /// first `degree - 1` derivatives agree at the two endpoints for B-splines.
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

/// Which knot strategy to use for 1D B-spline bases.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum BSplineKnotSpec {
    Generate {
        data_range: (f64, f64),
        num_internal_knots: usize,
    },
    /// Uniform cyclic B-spline basis on `[data_range.0, data_range.1)`.
    ///
    /// The first and last endpoints are identified, so evaluating at `x` and
    /// `x + m * period` gives identical rows. `num_basis` is the number of
    /// periodic control sites around the loop and must be at least
    /// `degree + 1` for an unaliased local support stencil.
    PeriodicUniform {
        data_range: (f64, f64),
        num_basis: usize,
        /// `true` when nobody chose `num_basis`: it is the formula default's
        /// starting resolution, which the standard formula workflow refines
        /// from the converged fit's own evidence (see
        /// [`BSplineKnotSpec::Automatic`]'s `adaptive`). An explicit `k=` is
        /// `false` and honoured verbatim.
        #[serde(default)]
        adaptive: bool,
    },
    Automatic {
        /// Internal-knot count. Always resolved by the caller (the formula
        /// default is `provisioned_internal_knots_for_column`, and the standard
        /// workflow starts a default it grows at its pilot); the basis builder
        /// has no second, row-count-based default of its own.
        num_internal_knots: usize,
        placement: BSplineKnotPlacement,
        /// `true` when nobody chose `num_internal_knots`: it is the formula
        /// default's starting resolution, which the standard formula workflow
        /// refines from the converged fit's own adequacy evidence (the same
        /// loop that resolves `CenterStrategy::Auto` spatial smooths). An
        /// explicit `k=`/`knots=` count is `false` and is honoured verbatim.
        /// Freezing replaces the whole variant with `Provided`, so a fitted
        /// model never re-reads it.
        #[serde(default)]
        adaptive: bool,
    },
    Provided(Array1<f64>),
    /// Natural cubic regression spline (`bs="cr"`) knot set (#1074).
    ///
    /// Unlike the open-spline variants above, these `knots` are the `k`
    /// Lancaster–Salkauskas knots `x*_1 < … < x*_k` that *directly* index the
    /// basis values `β_i = f(x*_i)` — the basis dimension equals `knots.len()`
    /// (not `knots.len() - degree - 1`). The 1-D builder routes this variant to
    /// the cubic-regression builder; the cr identity therefore round-trips
    /// through freeze/reload by virtue of the variant itself (no separate
    /// metadata marker is required), and tensor margins inherit cr by carrying
    /// this knotspec into `build_bspline_basis_1d`.
    NaturalCubicRegression {
        knots: Array1<f64>,
    },
}

/// Internal-knot placement strategy when knots are automatically inferred.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BSplineKnotPlacement {
    Uniform,
    Quantile,
    /// The nested refinement chain of the adaptive formula default (#3993).
    ///
    /// Up to `root` internal knots it is the uniform grid on the covariate's
    /// range: `root` is the starting resolution the adaptive loop began at,
    /// so the pilot basis is exactly the uniform one. Beyond `root`, every
    /// knot of the previous level is kept and each knot interval that holds
    /// at least two distinct observed values gains one knot: the coarsest
    /// dyadic point of the interval that separates its observations. An
    /// interval holding one value or none gains nothing, because a knot there
    /// cannot separate two observations and adds no identifiable direction.
    /// A partial level splits the intervals holding the most distinct values
    /// first (ties left to right), so every count `K` is a prefix of `K + 1`.
    ///
    /// When every interval has data on both sides of its midpoint, a level is
    /// exactly the uniform `2K + 1` grid. A covariate stretched by an outlier
    /// has empty intervals, and the uniform grid would spend every level on
    /// them while the bulk of the data never gains a knot; this chain spends
    /// each level only where the data can resolve it, and it reaches the
    /// support bound `K = u − degree − 1` because `K + 1` intervals over `u`
    /// distinct values always leave one that holds two.
    UniformRefined { root: usize },
}

/// 1D B-spline basis configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BSplineBasisSpec {
    pub degree: usize,
    pub penalty_order: usize,
    pub knotspec: BSplineKnotSpec,
    pub double_penalty: bool,
    pub identifiability: BSplineIdentifiability,
    #[serde(default)]
    pub boundary: OneDimensionalBoundary,
    /// Optional endpoint boundary constraints (Hermite-style pin of value and/or
    /// derivative at the left/right knot extents). Default = `Free` on both
    /// sides which is a no-op.
    #[serde(default)]
    pub boundary_conditions: BSplineBoundaryConditions,
}

/// Per-endpoint boundary constraint policy for B-spline 1D bases.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub enum BSplineEndpointBoundaryCondition {
    /// No endpoint constraint.
    #[default]
    Free,
    /// Pin the first derivative to zero at this endpoint.
    Clamped,
    /// Hermite pin: fix the endpoint value to `value` and its first derivative
    /// to zero.
    Anchored { value: f64 },
}

/// Left/right pair of B-spline endpoint constraints.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub struct BSplineBoundaryConditions {
    #[serde(default)]
    pub left: BSplineEndpointBoundaryCondition,
    #[serde(default)]
    pub right: BSplineEndpointBoundaryCondition,
}

impl BSplineBoundaryConditions {
    pub const fn is_free(&self) -> bool {
        matches!(self.left, BSplineEndpointBoundaryCondition::Free)
            && matches!(self.right, BSplineEndpointBoundaryCondition::Free)
    }

    /// Whether either endpoint fixes the function's absolute level.
    ///
    /// An anchored endpoint (one *or* both sides) replaces the global intercept
    /// as the level-setting constraint: the fitted function itself, not only a
    /// centered deviation, must obey the endpoint pin. Centering that same
    /// smooth to zero would impose a second, incompatible level constraint and
    /// exclude every non-zero-mean anchored function from the model space, and a
    /// free global intercept would float the whole curve off its pin. A
    /// *two*-sided anchor fixes the level even more strongly than a one-sided
    /// one, so it must be treated identically here — the earlier XOR (exactly
    /// one endpoint) silently dropped both pins for the two-sided case (#2297).
    pub const fn has_anchor(&self) -> bool {
        matches!(self.left, BSplineEndpointBoundaryCondition::Anchored { .. })
            || matches!(
                self.right,
                BSplineEndpointBoundaryCondition::Anchored { .. }
            )
    }

    /// Whether either endpoint carries an inhomogeneous value constraint.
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

/// Per-smooth identifiability policy for 1D B-spline bases.
///
/// These constraints are applied directly in the builder via a reparameterization
/// `B_constrained = B * Z`, and every penalty matrix is projected as
/// `S_constrained = Z' S Z`, so solver geometry stays consistent.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum BSplineIdentifiability {
    /// Keep unconstrained basis columns.
    None,
    /// Enforce weighted sum-to-zero: `B' w = 0` (or unweighted when `weights=None`).
    // Smooth terms are centered by default to avoid intercept confounding.
    WeightedSumToZero { weights: Option<Array1<f64>> },
    /// Remove intercept + linear trend in coefficient space using Greville geometry.
    RemoveLinearTrend,
    /// Enforce orthogonality to supplied design columns `C` (n x q):
    /// `B_c' W C = 0` (or unweighted when `weights=None`).
    ///
    /// To enforce `[intercept, x, ...]`, provide `columns` with those columns.
    OrthogonalToDesignColumns {
        columns: Array2<f64>,
        weights: Option<Array1<f64>>,
    },
    /// Apply an explicit coefficient-space transform `Z` learned at fit time.
    ///
    /// This freezes identifiability behavior so prediction cannot drift based on
    /// new-data distribution. The constrained basis is `B * Z`.
    FrozenTransform { transform: Array2<f64> },
}

impl Default for BSplineIdentifiability {
    fn default() -> Self {
        BSplineIdentifiability::WeightedSumToZero { weights: None }
    }
}

/// Spatial center selection strategy.
///
/// `num_centers` is the exact number of knot/center rows selected by the
/// strategy. Polynomial nullspace columns are added separately by each basis
/// builder and must never be folded into this count.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum CenterStrategy {
    Auto(Box<CenterStrategy>),
    /// Select a potentially rich knot cloud, then retain an explicit
    /// low-dimensional spectral subspace of its kernel. The knot strategy and
    /// retained rank are independent by construction.
    DuchonSpectral {
        knots: Box<CenterStrategy>,
        basis: DuchonSpectralBasis,
    },
    UserProvided(Array2<f64>),
    /// Joint multidimensional equal-mass partitioning in the full smooth space.
    EqualMass {
        num_centers: usize,
    },
    /// Covariate-representative equal-mass partitioning along one selected axis.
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
    /// The number of centers this strategy will select, computed from the
    /// strategy alone (no data pass). `d` is the smooth's covariate
    /// dimensionality, needed only by `UniformGrid` whose count is
    /// `points_per_dim^d`. Adaptive-fit provenance consults this before freeze,
    /// because the frozen center matrix can contain periodic image expansion
    /// and therefore is not the requested resolution for the next refit.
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum CenterStrategyKind {
    UserProvided,
    EqualMass,
    EqualMassCovarRepresentative,
    FarthestPoint,
    KMeans,
    UniformGrid,
}

/// Provisioned default center count for a spatial smooth (thin plate, Duchon,
/// Matérn, constant curvature, Wahba sphere) whose size nobody chose.
///
/// This is the size a route WITHOUT a resolution loop builds at, and the size
/// a basis the loop cannot grow keeps (#3149). The route that does grow its
/// bases starts them one step lower, at [`starting_num_centers`], and refines
/// from there on the converged fit's own REML evidence.
///
/// # Where the number comes from
///
/// Two derived quantities and nothing else:
///
/// * [`penalized_resolution_rank`]`(n, d, `[`minimal_embedding_order`]`(d))` —
///   the number of directions an optimally smoothed order-`m` penalized smooth
///   on `d` covariates keeps at `n` rows, `⌈n^{d/(2m+d)}⌉`. It carries the
///   domain dimension through the SAME exponent the smoothing rate does, which
///   is the property the deleted `1 + 0.15·(d−1)` factor claimed and did not
///   have: a 15%-per-axis widening keeps per-axis mesh density constant in no
///   dimension, so in 16-D it bought a 2000-column dense block and not one
///   extra resolved direction (#2993).
/// * one level of [`refined_num_centers`] on top of it. The rank is the
///   SMALLEST basis that does not bias the fit before λ is chosen; a route
///   that will never refine has to enter above that floor, and the loop's own
///   refinement step — every center's cell receives one new center — is the
///   step this basis is being handed in advance instead of earning.
///
/// The result is held to what can be built and to what exists: the widest
/// center set whose dense center–center Gram fits
/// [`SPATIAL_CENTER_CENTER_MAX_BYTES`]
/// ([`SPATIAL_CENTER_GRAM_MAX_COLUMNS`]), and the row count, since a center is
/// a row.
///
/// | n         | d=1 | d=2 | d=3 | d=5 | d=16 |
/// |-----------|-----|-----|-----|-----|------|
/// | 800       | 20  | 20  | 36  | 42  | 48   |
/// | 10 000    | 44  | 44  | 104 | 132 | 154  |
/// | 50 000    | 74  | 74  | 208 | 274 | 326  |
/// | 100 000   | 94  | 94  | 278 | 376 | 452  |
/// | 300 000   | 134 | 134 | 446 | 618 | 756  |
///
/// The 16-D column is the one #2993 reported: a joint Duchon over 16 ancestry
/// PCs took 1 971 centers at n = 50 000 and the 2 000-column cap from n =
/// 250 000 up, two dense `n x 2000` blocks in a marginal-slope fit. It now
/// takes 326 and 694, and it keeps GROWING with n instead of saturating,
/// because the count is a resolution rate and not a cap.
///
/// # What is NOT here any more
///
/// `C = 8`, the `n^0.4` growth exponent, the 15%-per-dimension factor, the
/// `K_MIN = 200` floor, the `K_MAX = 2000` cap, the `n/4` conditioning cap and
/// the `n/8` support divisor: seven hand-set constants, none of which came from
/// the data, from `eps`, or from a stated budget (#3149). Conditioning is not
/// bought by an `n/4` ratio — it is what the REML penalty weight λ is for, as
/// the deleted comment itself said — and a floor of 200 columns on 1 600 rows
/// was the cost that floor was introduced to avoid (#718).
///
/// # Arguments
/// * `n` - sample size (number of observations)
/// * `d` - covariate dimensionality (number of input variables in the smooth)
pub fn default_num_centers(n: usize, d: usize) -> usize {
    let pilot = starting_num_centers(n, d, 0);
    refined_num_centers(pilot)
        .min(SPATIAL_CENTER_GRAM_MAX_COLUMNS)
        .min(n)
        .max(1)
}

/// Widest center set whose dense center–center Gram is inside the basis
/// layer's declared materialization budget: `k` centers form a `k × k` `f64`
/// kernel matrix, so the budget bounds `k` at
/// `sqrt(SPATIAL_CENTER_CENTER_MAX_BYTES / size_of::<f64>())`.
///
/// Derived from the budget rather than chosen, so moving the budget moves the
/// width and the two cannot drift apart. It is the same budget
/// `assert_spatial_centers_below_large_scale_cap` refuses a realized center set
/// against, so a default can never ask for a center set the realization would
/// then reject.
pub const SPATIAL_CENTER_GRAM_MAX_COLUMNS: usize =
    (SPATIAL_CENTER_CENTER_MAX_BYTES / std::mem::size_of::<f64>()).isqrt();

/// Conservative center count for a *secondary* (distributional) predictor's
/// spatial smooth — e.g. the log-σ scale model in a Gaussian location-scale
/// fit.
///
/// The mean is identified directly by the response, so it warrants the
/// generous [`default_num_centers`] basis. A scale/shape predictor is
/// identified only through (noisy) squared residuals: handing it a basis sized
/// for the mean lets REML/LAML smoothing selection over-fit it, because where
/// the fitted scale is driven small the *observed* information collapses and
/// the determinant penalty stops holding the wiggle down (#501). This mirrors
/// standard GAMLSS/mgcv practice of giving distribution parameters a modest
/// default (mgcv's modest default basis for a 1-D `s()`), grown gently with
/// dimensionality and never exceeding the generous primary-predictor default.
pub fn conservative_secondary_centers(n: usize, d: usize) -> usize {
    const BASE_1D_CENTERS: usize = 15;
    let modest = BASE_1D_CENTERS.saturating_mul(d.max(1));
    default_num_centers(n, d).min(modest).max(1)
}

/// Rank of the penalized function space that `n` rows resolve under an
/// order-`m` roughness penalty in `d` dimensions: the smallest integer
/// `r >= n^{d/(2m+d)}`.
///
/// This is the rate at which the effective dimension of an order-`m`
/// penalized smoother on `d` covariates grows at its REML/GCV-optimal
/// smoothing parameter: the eigenvalues of an order-`m` roughness penalty over
/// a `d`-dimensional domain grow as `j^{2m/d}`, so the count of directions the
/// optimally smoothed fit keeps grows as `n^{d/(2m+d)}` (Wahba, Utreras;
/// Claeskens, Krivobokova & Opsomer 2009 for penalized splines). A basis whose
/// penalized span holds fewer directions biases the fit before λ is chosen; one
/// holding more is harmless because the penalty shrinks what the data do not
/// support. It is therefore the smallest data-derived basis resolution — the
/// *pilot* — and the adequacy loop grows past it only on the fit's own evidence.
///
/// Computed exactly in integers wherever the powers fit in `u128`, so a sample
/// size that is a perfect power (`n = 10^5`, `m = 2`, `d = 1`) is not bumped
/// past its exact rank by floating-point rounding.
pub fn penalized_resolution_rank(n: usize, d: usize, m: usize) -> usize {
    let d = d.max(1) as u32;
    let q = 2u32.saturating_mul(m.max(1) as u32).saturating_add(d);
    least_root_bound(n, d, q)
}

/// The least integer `r >= 1` with `r^den >= n^num` (`n` itself for `n <= 1`),
/// exact in integers wherever the powers fit in `u128`.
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

/// The least derivative order `m` whose roughness penalty is a reproducing
/// kernel norm on `d`-dimensional space: `2m > d`, i.e. `m = ⌊d/2⌋ + 1`.
///
/// A radial smooth's penalty must at least embed its function space in the
/// continuous functions (Duchon's condition), so this is the smoothness a
/// radial basis can be assumed to carry without reading its kernel options.
/// It is the most demanding admissible order for the pilot's rank, since a
/// rougher order leaves more directions for the fit to resolve.
pub const fn minimal_embedding_order(d: usize) -> usize {
    d / 2 + 1
}

/// Starting center count for evidence-driven spatial fitting.
///
/// The term's unpenalized polynomial null space (`nullspace_dim` columns) plus
/// the [`penalized_resolution_rank`] of its minimal-embedding-order penalty:
/// the smallest basis whose penalized span holds every direction an optimally
/// smoothed fit on `n` rows keeps. It grows with `n` without bound other than
/// the row count (a center is a row); the adequacy loop refines it further only
/// when the converged fit's own evidence says the surface is under-resolved
/// (#1689).
pub fn starting_num_centers(n: usize, d: usize, nullspace_dim: usize) -> usize {
    let rank = penalized_resolution_rank(n, d, minimal_embedding_order(d));
    nullspace_dim.saturating_add(rank).min(n).max(1)
}

/// One level of nested refinement of a knot grid: every one of the
/// `internal_knots + 1` intervals is split once, giving
/// `2 * internal_knots + 1` internal knots.
///
/// Nesting is what makes the refined fit comparable to the current one: the
/// old spline space is a subspace of the new, so the refined REML fit can only
/// resolve *more*, and the evidence comparison in the adequacy loop decides
/// whether it did. Splitting each interval once is the least nested
/// refinement that reaches every interval — one split per interval is the
/// smallest integer ratio above one. Where each split lands, and which
/// intervals the data can resolve at all, is the knot chain's business
/// ([`BSplineKnotPlacement::UniformRefined`]): this is only the count.
pub const fn refined_internal_knots(internal_knots: usize) -> usize {
    internal_knots.saturating_mul(2).saturating_add(1)
}

/// One level of uniform nested refinement of a periodic knot grid: each of the
/// `num_basis` intervals around the loop is split once (see
/// [`refined_internal_knots`]).
pub const fn refined_periodic_basis(num_basis: usize) -> usize {
    num_basis.saturating_mul(2)
}

/// One level of refinement of a radial center set: every existing center's
/// cell receives one new center, the radial analogue of splitting every knot
/// interval once. The old centers are kept, so the new span contains the old.
pub const fn refined_num_centers(centers: usize) -> usize {
    centers.saturating_mul(2)
}

/// One level of refinement of a spherical-harmonic basis of maximum degree
/// `max_degree`: the least degree whose non-constant harmonic span
/// `L(L + 2)` at least matches one refinement of the current span (every
/// existing direction paired with one new one), mirroring
/// [`refined_num_centers`] for the harmonic chart.
pub fn refined_harmonic_degree(max_degree: usize) -> usize {
    let target = refined_num_centers(max_degree.saturating_mul(max_degree.saturating_add(2)));
    let mut degree = max_degree.saturating_add(1);
    while degree.saturating_mul(degree.saturating_add(2)) < target {
        degree += 1;
    }
    degree
}

/// The one center-placement rule for a spatial (radial-kernel) smooth of
/// dimension `d`.
///
/// In low dimensions (`d <= 3`) a center count is a resolution request, so the
/// centers are deterministic maximin (farthest-point) geometry: kriging and
/// Duchon accuracy are governed by fill distance, and equal-mass midpoints
/// leave holes and endpoint under-resolution that REML then compensates for by
/// over-smoothing low-noise signals (#504). In higher dimensions the centers
/// are equal-mass covariance representatives.
pub const fn default_spatial_center_strategy(num_centers: usize, d: usize) -> CenterStrategy {
    if d <= 3 {
        CenterStrategy::FarthestPoint { num_centers }
    } else {
        CenterStrategy::EqualMassCovarRepresentative { num_centers }
    }
}

/// [`default_spatial_center_strategy`] for an inferred center count, wrapped in
/// `Auto` so adaptive resolution may resize it before the centers are frozen.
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

/// Whether a Duchon center plan is fully fit-time-resolved.
///
/// A spectral plan is frozen only when both pieces of fit-time state are
/// explicit: the selected knots and the learned kernel-to-basis transform.
/// Keeping this predicate beside the state types prevents model validation
/// from accidentally treating the spectral wrapper itself as an unresolved
/// center-selection strategy.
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

pub(crate) fn center_strategy_kind(strategy: &CenterStrategy) -> CenterStrategyKind {
    match strategy {
        CenterStrategy::Auto(inner) => center_strategy_kind(inner.as_ref()),
        CenterStrategy::DuchonSpectral { knots, .. } => center_strategy_kind(knots),
        CenterStrategy::UserProvided(_) => CenterStrategyKind::UserProvided,
        CenterStrategy::EqualMass { .. } => CenterStrategyKind::EqualMass,
        CenterStrategy::EqualMassCovarRepresentative { .. } => {
            CenterStrategyKind::EqualMassCovarRepresentative
        }
        CenterStrategy::FarthestPoint { .. } => CenterStrategyKind::FarthestPoint,
        CenterStrategy::KMeans { .. } => CenterStrategyKind::KMeans,
        CenterStrategy::UniformGrid { .. } => CenterStrategyKind::UniformGrid,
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
                Err(BasisError::InvalidInput(format!(
                    "cannot replace center count for {:?} strategy",
                    center_strategy_kind(strategy)
                )))
            }
        }
    }
    let rebuilt = rebuild_inner(strategy, num_centers, d)?;
    Ok(match strategy {
        CenterStrategy::Auto(_) => CenterStrategy::Auto(Box::new(rebuilt)),
        _ => rebuilt,
    })
}

/// Thin-plate basis configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThinPlateBasisSpec {
    pub center_strategy: CenterStrategy,
    #[serde(default)]
    pub periodic: Option<Vec<Option<f64>>>,
    pub length_scale: f64,
    pub double_penalty: bool,
    #[serde(default)]
    pub identifiability: SpatialIdentifiability,
    /// Frozen Wood-TPRS radial reparameterization. When `Some`, the builder
    /// reuses this `(raw_radial_cols) × (kept_radial_cols)` matrix instead of
    /// recomputing it from the constrained kernel penalty eigensystem. The
    /// rectangular case is the truncated regression-spline path; carrying it
    /// into prediction guarantees identical radial modes to fit-time.
    #[serde(default)]
    pub radial_reparam: Option<Array2<f64>>,
}

/// Per-smooth identifiability policy for spatial (TPS / Duchon) bases.
///
/// For a raw local basis `B` and parametric design block `C`, the orthogonalized
/// basis is `B_c = B Z` where columns of `Z` span `null((B^T C)^T)`. This enforces:
///   `B_c^T C = 0`
/// in the unweighted inner product, so spatial effects cannot absorb parametric
/// directions that actually exist in the model. The standalone basis builder has
/// only an implicit intercept available, so it centers smooths against that
/// intercept. The term-collection builder augments `C` with explicit linear
/// terms when those terms are present in the formula.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub enum SpatialIdentifiability {
    /// Keep unconstrained basis columns.
    None,
    /// Orthogonalize the smooth against model-owned parametric columns.
    // "Magic" default for modular GAMs with explicit parametric block:
    // keep spatial smooth orthogonal to intercept/linear terms.
    // ApproxKind: Exact (orthogonalization is an exact projection).
    #[default]
    OrthogonalToParametric,
    /// Freeze a fit-time transform `Z`; prediction uses `B_new * Z` unchanged.
    FrozenTransform { transform: Array2<f64> },
}

pub(crate) use sphere_half_angle::{
    SphereTrig, ambient_half_angle_separation, half_angle_partials, half_angle_second_partials,
    half_angle_separation, half_angle_separation_scalar,
};

pub(crate) use sphere_kernels::{
    wahba_sphere_kernel_derivative_dhav_kind, wahba_sphere_kernel_hessian_exists_at_coincidence,
    wahba_sphere_kernel_kind, wahba_sphere_kernel_second_derivative_dhav_kind,
    wahba_sphere_kernel_simd_kind, wahba_sphere_kernel_sobolev_derivative_dhav,
};

pub(crate) use sphere_spectral::sobolev_s2_truncated_coefficients;

/// User intent and resolved numeric state for a Matérn kernel length scale.
///
/// `Auto` remains auto-owned after the planner resolves its data-dependent
/// numeric seed.  This is deliberately not represented by a magic floating
/// point value: callers can distinguish an omitted `length_scale` from an
/// explicit value before and after center planning, and subsequent κ updates
/// preserve that provenance.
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

    /// An engine-owned (learned) scale whose numeric value is already known,
    /// e.g. a data-derived seed or a value replayed from a frozen fit.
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

    /// Install a numeric value without changing who owns the scale.
    pub fn set_resolved(&mut self, value: f64) {
        match self {
            Self::Auto { resolved } => *resolved = Some(value),
            Self::Fixed(fixed) => *fixed = value,
        }
    }

    /// Resolve an omitted scale exactly once.  Replanning a frozen or
    /// κ-updated Auto scale must retain its current numeric value.
    pub(crate) fn resolve_auto_once(&mut self, value: f64) {
        if let Self::Auto { resolved } = self
            && resolved.is_none()
        {
            *resolved = Some(value);
        }
    }
}

/// Matérn basis configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MaternBasisSpec {
    pub center_strategy: CenterStrategy,
    #[serde(default)]
    pub periodic: Option<Vec<Option<f64>>>,
    pub length_scale: MaternLengthScale,
    pub nu: MaternNu,
    #[serde(default)]
    pub include_intercept: bool,
    pub double_penalty: bool,
    #[serde(default)]
    pub identifiability: MaternIdentifiability,
    /// Per-axis anisotropy log-scales η_a (contrasts with Ση_a = 0).
    ///
    /// This implements geometric anisotropy: Λ = κA where A = diag(exp(η_a)),
    /// det(A) = 1. The kernel is evaluated at r = κ|Ah| instead of r = κ|h|.
    /// The decomposition preserves the isotropic scaling law for global κ
    /// and adds d−1 shape parameters for directional relevance.
    ///
    /// Conditional positive definiteness is preserved under any invertible
    /// linear coordinate transform (Schoenberg), so the kernel remains valid.
    ///
    /// When Some, the distance is r = √(Σ_a exp(2η_a) · (x_a - c_a)²).
    /// When None, isotropic distance r = ‖x - c‖ is used.
    #[serde(default)]
    pub aniso_log_scales: Option<Vec<f64>>,
}

/// Per-smooth identifiability policy for Matérn kernel coefficients.
///
/// These constraints are geometric (center-based), so they are stable across
/// train/predict and do not depend on response weights.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub enum MaternIdentifiability {
    /// Keep the unconstrained kernel coefficient space.
    None,
    /// Enforce `1^T alpha = 0` at center locations (removes constant drift).
    // Safe default with model intercepts: prevent kernel block from absorbing
    // a global mean level.
    #[default]
    CenterSumToZero,
    /// Enforce orthogonality to `[1, c_1, ..., c_d]` at centers.
    /// Use this when explicit linear terms should own global trends.
    CenterLinearOrthogonal,
    /// Freeze a fit-time transform `Z` so prediction cannot drift.
    FrozenTransform { transform: Array2<f64> },
}

/// Duchon null-space polynomial degree.
///
/// Controls the polynomial null space of the Duchon / polyharmonic spline. The
/// Duchon seminorm `‖D^m f‖²` annihilates all polynomials of total degree
/// `< m`, so those polynomials must be handled as explicit unpenalized columns.
///
/// The user-facing `order` knob selects the polynomial degree cutoff `r`, and
/// the resulting polynomial null space has dimension `C(d + r, r)` where `d`
/// is the covariate dimension.  In the `duchon(...)` formula DSL:
///
/// | `order=` | Variant         | max total degree | null-space dim  |
/// |----------|-----------------|------------------|-----------------|
/// | `0`      | `Zero`          | 0                | `C(d+0,0) = 1`  |
/// | `1`      | `Linear`        | 1                | `C(d+1,1) = d+1`|
/// | `k≥2`    | `Degree(k)`     | k                | `C(d+k,k)`      |
///
/// **How the polynomial null space is consumed during basis construction:**
///
/// 1. `polynomial_block_from_order` materialises an `(n, C(d+r,r))` block `P`
///    of monomials up to total degree `r` at the selected `centers`.
/// 2. `kernel_constraint_nullspace` computes `Z = null(P_centers^T)`, a
///    `(k, k − C(d+r,r))` matrix. Reparameterising the radial kernel
///    coefficients as `α = Z γ` enforces the side condition `P_centers^T α = 0`
///    and yields `k − C(d+r,r)` free kernel parameters.
/// 3. The polynomial block `P_data` evaluated at the data rows is appended to
///    the kernel block `Φ Z`, giving a total of
///    `(k − C(d+r,r)) + C(d+r,r) = k` columns before the spatial
///    identifiability transform.  Crucially, the total width equals the
///    requested center count `k`, **not** `k + C(d+r,r)`.
///
/// **Example — `duchon(PC1, PC2, PC3, centers=10, order=1)` (d=3):**
///
/// - Polynomial null space: `C(3+1,1) = 4` monomials `{1, x₁, x₂, x₃}`.
/// - Kernel columns after constraint: `10 − 4 = 6`.
/// - Appended polynomial block: 4 columns.
/// - Pre-identifiability total: `6 + 4 = 10` columns, i.e. exactly `centers`.
///
/// The variant naming matches the Duchon `m` parameter:
/// `Zero` → `m=1`, `Linear` → `m=2`, `Degree(k)` → `m=k+1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DuchonNullspaceOrder {
    Zero,
    Linear,
    Degree(usize),
}

/// Explicit low-rank spectral construction for a Duchon kernel.
///
/// `rank` is the total retained spline dimension, including the polynomial
/// null space. `Fresh` asks the basis builder to compute the dominant
/// center-kernel eigenspace once. `Frozen` carries both the resulting direct
/// center-to-radial transform and the reduced bending operator into prediction
/// and derivative rebuilds. Keeping both pieces in the state is essential:
/// recomputing `Vᵀ K V` after a residual-certified Ritz solve silently replaces
/// the tiny tridiagonal's Galerkin operator by a numerically different one.
#[derive(Debug, Clone, Serialize, Deserialize)]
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

/// Duchon-like basis configuration with explicit low-frequency null-space
/// control and explicit spectral power.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DuchonBasisSpec {
    pub center_strategy: CenterStrategy,
    #[serde(default)]
    pub periodic: Option<Vec<Option<f64>>>,
    /// Optional hybrid Matérn width, with its provenance (#3020).
    ///
    /// * `None` — pure scale-free Duchon, spectrum `||w||^(2p + 2s)`; there is
    ///   no κ to learn or pin.
    /// * `Some(_)` — the hybrid spectrum `||w||^(2p) * (kappa^2 + ||w||^2)^s`,
    ///   `kappa = 1/length_scale`, where the [`MaternLengthScale`] records who
    ///   owns ℓ: `Fixed(ℓ)` is a user-pinned width that no family re-learns,
    ///   and `Auto` is a width the planner seeds from the data and REML then
    ///   estimates. A κ write-back goes through [`MaternLengthScale::set_resolved`],
    ///   so a learned value never masquerades as a typed one.
    pub length_scale: Option<MaternLengthScale>,
    /// Literal Duchon spectral power `s` (`f64`, fractional values fully
    /// threaded end-to-end). The pure-Duchon kernel exponent is `2(p + s) − d`,
    /// so this is the knob that sets `φ(r)`: `s = 0` is the integer-order Duchon
    /// kernel `r^{2p−d}` (its `r²·log r` log case in even `d`, ≡ the thin-plate
    /// kernel); `s = (d − 1)/2` gives the cubic `r³` in every dimension.
    ///
    /// This field is taken LITERALLY by the basis builder — `power = 0` means
    /// `s = 0`, NOT "use a default". The magic cubic default (applied when the
    /// user gives no explicit power) is a request-layer choice resolved by the
    /// formula / CLI / pyffi front-ends via [`duchon_cubic_default`]; by the time
    /// a spec reaches the builder this value is the final intended `s`. The
    /// hybrid Duchon–Matérn path (`length_scale = Some`) requires an integer
    /// `s` and refuses a fractional one (`DuchonBasisSpec::hybrid_s_order`).
    pub power: f64,
    pub nullspace_order: DuchonNullspaceOrder,
    #[serde(default)]
    pub identifiability: SpatialIdentifiability,
    /// Per-axis anisotropy log-scales η_a.
    ///
    /// For hybrid Duchon (`length_scale=Some`), these are centered contrasts in
    /// the decomposition Λ = κA with det(A)=1. For pure Duchon
    /// (`length_scale=None`), they parameterize shape-only axis warping on the
    /// public path and are centered before basis evaluation/writeback so no
    /// global length scale is introduced.
    ///
    /// When Some, the distance is r = √(Σ_a exp(2η_a) · (x_a - c_a)²).
    /// When None, isotropic distance r = ‖x - c‖ is used.
    #[serde(default)]
    pub aniso_log_scales: Option<Vec<f64>>,
    #[serde(default)]
    pub operator_penalties: DuchonOperatorPenaltySpec,
    #[serde(default)]
    pub boundary: OneDimensionalBoundary,
    /// Data-metric radial reparameterization `V` (#1355), mirroring the
    /// thin-plate Wood-TPRS reparam. When `Some`, the constrained kernel
    /// transform is folded to `Z·V` so the realized design columns rotate into
    /// the `G_c`-orthonormal generalized eigenbasis of `Ω_c v = μ G_c v` and the
    /// native penalty becomes the diagonal curvature-per-unit-data-variance
    /// spectrum (mgcv's cliff), preventing the REML over-smoothing collapse to
    /// EDF = 1. Frozen at the cold dense build and replayed verbatim by the
    /// predict / κ-trial / ψ-derivative paths so they stay bit-consistent with
    /// the fit-time design. `None` on the lazy/streaming path (huge `n`), which
    /// retains the original constrained basis.
    #[serde(default)]
    pub radial_reparam: Option<Array2<f64>>,
}

impl DuchonBasisSpec {
    /// Whether this is the hybrid Duchon–Matérn kernel (a κ exists), whatever
    /// owns its width.
    pub const fn is_hybrid(&self) -> bool {
        self.length_scale.is_some()
    }

    /// Whether the hybrid width is user-pinned (`length_scale=ℓ`).
    pub const fn length_scale_is_fixed(&self) -> bool {
        matches!(self.length_scale, Some(MaternLengthScale::Fixed(_)))
    }

    /// The realized hybrid width ℓ = 1/κ: `Ok(None)` for the scale-free
    /// kernel, `Ok(Some(ℓ))` for a pinned or resolved hybrid width, and an
    /// error for an `Auto` width the planner has not resolved yet — building
    /// from it would silently realize the scale-free kernel instead.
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

    /// The integer Matérn order `s` of a hybrid spec (`length_scale = Some`);
    /// see [`duchon_hybrid_s_order`].
    pub(crate) fn hybrid_s_order(&self) -> Result<usize, BasisError> {
        duchon_hybrid_s_order(self.power)
    }
}

/// The integer Matérn order `s` of a hybrid Duchon–Matérn kernel
/// (`length_scale = Some`), or a refusal when `power` is not a non-negative
/// integer. The hybrid kernel is built from the partial-fraction split of
/// `1/(ρ^{2p}(κ²+ρ²)^s)`, which exists only for integer `s`; a fractional
/// request has no hybrid kernel to build, so it is refused rather than read
/// as some other order (#3541). The scale-free kernel (`length_scale = None`)
/// takes a fractional `power` literally and never asks for this.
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

/// The integer order handed to kernel routines that dispatch on
/// `length_scale`. Only their hybrid branch reads it, and a hybrid power has
/// already passed [`duchon_hybrid_s_order`] through
/// `validate_duchon_kernel_orders`, so there it is that same integer. The
/// scale-free branch evaluates the literal `power` and ignores this value,
/// which is why a fractional `power` maps to `0` here instead of refusing.
pub(crate) fn duchon_power_to_usize(power: f64) -> usize {
    if power.is_finite() && power >= 0.0 && power.fract() == 0.0 {
        power as usize
    } else {
        0
    }
}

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
        // ALL ON. The Duchon penalty is a Hilbert scale: curvature is the
        // always-on exact RKHS `Primary` Gram and the trend ridge is always on;
        // the lower orders — mass (amplitude `Σ(f−f̄)²`) and tension (first-order
        // roughness `Σ‖∇f‖²`) — are active here, collocated on a density-blind
        // data-support sample. REML deselects any the data don't support (SPEC:
        // recover the null by default, opt INTO overfitting). Stiffness (`D2`)
        // stays off — `Primary` is the exact, superior curvature. (The Matérn
        // collocation overlay picks its dials with `matern_for_smoothness`; SAE
        // atoms, which ship only `Primary`, use `all_disabled()`.)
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

    /// Operator-penalty dials appropriate for a Matérn-ν kernel in dimension `d`.
    ///
    /// The Matérn-ν RKHS is the Sobolev space `H^m` with `m = ν + d/2`: its
    /// squared norm controls the order-`j` derivative in L2 exactly when
    /// `j ≤ m`. The collocation overlay penalizes the squared L2 norms of the
    /// value (mass, `D0`, j=0), gradient (tension, `D1`, j=1) and Hessian
    /// (stiffness, `D2`, j=2). Activating a penalty whose derivative order
    /// exceeds the RKHS smoothness (`j > m`) imposes a roughness constraint the
    /// true kernel does NOT — it over-smooths the reduced-rank fit relative to
    /// the exact GP (mgcv `bs="gp"`, GpGp).
    ///
    /// The ν=1/2 Ornstein–Uhlenbeck kernel is the sole exception: its cusp at a
    /// center makes the collocated gradient/Hessian undefined, so it retains
    /// mass only (#707). Every differentiable order uses the inclusive Sobolev
    /// boundary. In particular ν=3/2 in d=1 has `m=2`, and its finite `D2`
    /// stiffness energy belongs to H². Omitting that block leaves the rough
    /// kernel with only mass+tension, inflates EDF, and changes the REML model
    /// class relative to its stated RKHS.
    pub(crate) fn matern_for_smoothness(nu: MaternNu, d: usize) -> Self {
        // `m` and every gated order are small half-integers, which f64 represents
        // exactly, so the inclusive `j ≤ m` boundary is an exact comparison.
        let m = nu.half_integer_value() + 0.5 * d as f64;
        let active = || OperatorPenaltySpec::Active {
            initial_log_lambda: 0.0,
            prior: None,
        };
        let gate = |order: f64| {
            if !matches!(nu, MaternNu::Half) && m >= order {
                active()
            } else {
                OperatorPenaltySpec::Disabled
            }
        };
        Self {
            mass: active(),
            tension: gate(1.0),
            stiffness: gate(2.0),
        }
    }
}

/// Resolve a fully admissible Duchon `(nullspace_order, power)` pair.
///
/// Three constraints fold into one resolution:
///   (a) operator collocation up to `max_op`:        `2(p + s) > d + max_op`
///   (b) pure-mode CPD vs polynomial nullspace P_p:  `2s < d`
///       (Wendland Thm 8.17: pure polyharmonic kernel of order m = p+s in
///        R^d is CPD of order `m − ⌊d/2⌋ + 1[d even, log] / m − (d−1)/2
///        [d odd]`, and Duchon interpolation against P_p is well-posed iff
///        CPD order ≤ p, which collapses to `2s < d` since 2s, d are
///        integers and 2s is even.)
///   (a) implies the kernel-existence condition `2(p + s) > d`.
///   (b) is dropped when `length_scale` is `Some` (hybrid Matérn-blended
///       kernel is strictly PD, CPD order 0).
///
/// Strategy: at the requested `nullspace_order`, take the smallest `s`
/// satisfying (a). If that `s` violates (b) in pure mode, escalate the
/// nullspace order by one and retry. Termination: at `p ≥ ⌈(d+max_op)/2⌉ + 1`
/// the operator constraint (a) admits `s = 0`, and `0 < d` satisfies (b)
/// for any `d ≥ 1`, so escalation always converges.
///
/// The returned nullspace order is monotone in the request: it never
/// decreases the user's requested order — only strengthens it when pure-mode
/// CPD requires a richer polynomial absorption space.
pub fn resolve_duchon_orders(
    dim: usize,
    requested_nullspace_order: DuchonNullspaceOrder,
    max_operator_derivative_order: usize,
    length_scale: Option<f64>,
) -> (DuchonNullspaceOrder, usize) {
    assert!(dim >= 1, "Duchon basis requires dim >= 1");
    let pure = length_scale.is_none();
    let mut nullspace = requested_nullspace_order;
    // Bounded loop: escalation terminates by the argument above.
    for _ in 0..=(dim + max_operator_derivative_order + 1) {
        let p = duchon_p_from_nullspace_order(nullspace);
        // Smallest s with 2(p + s) > d + max_op:
        //   2p > d + max_op            ⇒ s = 0
        //   else s = ⌈(d + max_op + 1 − 2p) / 2⌉ = (d + max_op + 2 − 2p) / 2
        let s_op = if 2 * p > dim + max_operator_derivative_order {
            0
        } else {
            (dim + max_operator_derivative_order + 2 - 2 * p) / 2
        };
        if !pure || 2 * s_op < dim {
            return (nullspace, s_op);
        }
        nullspace = duchon_next_nullspace_order(nullspace);
    }
    // Bounded-loop fallback: by the analysis in the docstring, for
    // `p >= ceil((dim + max_op) / 2) + 1` the operator constraint admits
    // `s = 0` and (in pure mode) `0 < dim` satisfies the kernel-existence
    // condition. The loop above always reaches that regime within the bound,
    // so returning the last `nullspace` with `s = 0` is a valid answer.
    (nullspace, 0)
}

#[inline]
pub(crate) fn duchon_next_nullspace_order(order: DuchonNullspaceOrder) -> DuchonNullspaceOrder {
    match order {
        DuchonNullspaceOrder::Zero => DuchonNullspaceOrder::Linear,
        DuchonNullspaceOrder::Linear => DuchonNullspaceOrder::Degree(2),
        DuchonNullspaceOrder::Degree(k) => DuchonNullspaceOrder::Degree(k + 1),
    }
}

pub(crate) fn duchon_previous_nullspace_order(order: DuchonNullspaceOrder) -> DuchonNullspaceOrder {
    match order {
        DuchonNullspaceOrder::Zero => DuchonNullspaceOrder::Zero,
        DuchonNullspaceOrder::Linear => DuchonNullspaceOrder::Zero,
        DuchonNullspaceOrder::Degree(2) => DuchonNullspaceOrder::Linear,
        DuchonNullspaceOrder::Degree(k) => DuchonNullspaceOrder::Degree(k - 1),
    }
}

/// Returns the maximum derivative order required by the *active* operator
/// penalties: 2 if stiffness is Active, else 1 if tension is Active, else 0.
/// Mass-only (or no active operator) penalties only require kernel validity
/// (`2(p+s) > d`), tension requires D1 collocation (`2(p+s) > d+1`), and
/// stiffness requires D2 collocation (`2(p+s) > d+2`).
pub fn duchon_max_active_operator_derivative_order(
    operator_penalties: &DuchonOperatorPenaltySpec,
) -> usize {
    if matches!(
        operator_penalties.stiffness,
        OperatorPenaltySpec::Active { .. }
    ) {
        2
    } else if matches!(
        operator_penalties.tension,
        OperatorPenaltySpec::Active { .. }
    ) {
        1
    } else {
        0
    }
}

/// Metadata returned by generic basis builders.
#[derive(Debug, Clone)]
pub enum BasisMetadata {
    BSpline1D {
        knots: Array1<f64>,
        identifiability_transform: Option<Array2<f64>>,
        periodic: Option<(f64, f64, usize)>,
        /// Effective B-spline polynomial degree carried by `knots`.
        ///
        /// Persisted alongside `knots` so prediction can reconstruct an
        /// evaluator that matches fit-time geometry, even when the fit-time
        /// auto-shrink (issue #340) reduced the user's requested degree to
        /// fit the available data (`n` too small for cubic ⇒ quadratic ⇒
        /// linear). When `None` the consumer should fall back to the
        /// upstream `BSplineBasisSpec.degree` (legacy / non-shrunk path).
        degree: Option<usize>,
        /// Human-readable description of an automatic basis shrink (issue #340)
        /// when the user's requested `(degree, num_internal_knots)` exceeded the
        /// available evaluation count `n`. `Some(note)` records the before→after
        /// configuration; `None` means no auto-shrink occurred for this basis.
        auto_shrink_note: Option<String>,
        /// Raw-basis particular-solution coefficients `β_p` for a *non-zero*
        /// endpoint anchor (#2297), if any. The term carries a fixed affine
        /// offset function `B_raw(x) · β_p` in addition to its constrained
        /// design `B_raw(x) · Z`; the design assembler realizes that offset into
        /// the model's linear predictor at both fit and predict time. `None`
        /// for free / clamped / zero-anchor bases (the ordinary pure-linear
        /// chart). Recomputed deterministically from the frozen `knots`,
        /// `degree` and boundary conditions on every rebuild, so a saved model
        /// replays the identical offset; it is serialized here so the assembler
        /// need not re-derive it from the spec. This metadata is transient
        /// (rebuilt at predict from the serialized frozen spec), not persisted.
        anchor_offset_coeffs: Option<Array1<f64>>,
    },
    /// Natural cubic regression spline (`bs="cr"`) metadata (#1074).
    ///
    /// `knots` are the `k` Lancaster–Salkauskas knots that index the basis
    /// values directly (basis dim = `knots.len()`). Predict-time rebuilds
    /// reconstruct the cr geometry from `knots` and replay the captured
    /// `identifiability_transform` exactly, mirroring `BSpline1D`.
    CubicRegression1D {
        knots: Array1<f64>,
        identifiability_transform: Option<Array2<f64>>,
    },
    ThinPlate {
        /// Kernel centers in the STANDARDIZED frame (`x / input_scale`).
        centers: Array2<f64>,
        /// Kernel range in the user's ORIGINAL units — a different frame from
        /// `centers`.  Any consumer that evaluates the kernel against
        /// `centers` must first go through
        /// [`crate::IsotropicScale::to_standardized_units`]; the frame tag is
        /// what makes forgetting that a compile error (#2636).
        length_scale: crate::OriginalUnits,
        periodic: Option<Vec<Option<f64>>>,
        identifiability_transform: Option<Array2<f64>>,
        /// Uniform coordinate scale used for isotropic input standardization.
        input_scale: crate::IsotropicScale,
        /// Wood-TPRS radial reparameterization carried into prediction so the
        /// rotated radial basis at predict-time matches fit-time exactly. `None`
        /// in the lazy/streaming path which retains the original basis.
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
    /// Constant-curvature (`M_κ`) geodesic-kernel smooth (#944). `kappa` and
    /// the realized `length_scale` are persisted so predict-time (and the
    /// future ψ-channel per-trial) rebuilds replay the exact fit-time
    /// geometry; `constraint_transform` is the composed `z · z_parametric`
    /// frozen by the global identifiability pipeline (#532 pattern).
    ConstantCurvature {
        centers: Array2<f64>,
        kappa: f64,
        length_scale: f64,
        constraint_transform: Option<Array2<f64>>,
    },
    /// Measure-jet spline smooth: multiscale local-jet-residual energy of the
    /// empirical measure, quadratured on the center set. `centers` are the
    /// REALIZED barycenter nodes; `order_s` stores the spec's order sentinel
    /// verbatim as the mode marker (0.0 = per-level/spectral, > 0 = fused
    /// pin — persisting a realized default would flip the rebuilt mode). The
    /// penalty depends on the FIT data through `masses`, the realized
    /// `eps_band`, the support anchors, and the normalization scales, so all
    /// are persisted and replayed verbatim by
    /// predict-time (and per-ψ-trial) rebuilds — recomputing either from
    /// predict rows would change the penalty the coefficients were estimated
    /// under. `constraint_transform` is the composed `z · z_parametric`
    /// frozen by the global identifiability pipeline (#532 pattern).
    MeasureJet {
        centers: Array2<f64>,
        input_scale: crate::IsotropicScale,
        /// Kernel range in the STANDARDIZED frame — the SAME frame as
        /// `centers`, and the odd one out among the four Euclidean spatial
        /// families (ThinPlate/Matern/Duchon all store original units).  The
        /// asymmetry is deliberate: a frozen MeasureJet range replays
        /// verbatim.  It used to live only in a private policy enum
        /// (`InputFrameNormalization::AutoStandardizedFreshOriginalReplayRealized`)
        /// that the value could not carry; the tag now carries it (#2636).
        length_scale: crate::StandardizedUnits,
        eps_band: Vec<f64>,
        order_s: f64,
        alpha: f64,
        masses: Array1<f64>,
        support_means: Vec<f64>,
        penalty_normalization_scales: Vec<f64>,
        raw_penalty_normalization_scales: Vec<f64>,
        fused_penalty_normalization_scale: Option<f64>,
        constraint_transform: Option<Array2<f64>>,
        /// Ambient input-measurement-error scale `σ_coord` (issue #2225): the
        /// perpendicular off-manifold residual spread of the fit rows, in the
        /// centers' (standardized) frame. `None` when it could not be estimated.
        /// Carried into `MeasureJetFrozenQuadrature::sigma_coord` at freeze time.
        sigma_coord: Option<f64>,
    },
    Matern {
        /// Kernel centers in the STANDARDIZED frame (`x / input_scale`).
        centers: Array2<f64>,
        /// Kernel range in the user's ORIGINAL units; see
        /// [`BasisMetadata::ThinPlate::length_scale`] for the frame contract.
        length_scale: crate::OriginalUnits,
        periodic: Option<Vec<Option<f64>>>,
        nu: MaternNu,
        include_intercept: bool,
        identifiability_transform: Option<Array2<f64>>,
        /// Uniform coordinate scale used for isotropic input standardization.
        input_scale: crate::IsotropicScale,
        /// Per-axis anisotropy log-scales η_a for geometric anisotropy.
        /// When Some, distance is r = √(Σ_a exp(2η_a) · (x_a - c_a)²).
        aniso_log_scales: Option<Vec<f64>>,
    },
    Duchon {
        /// Kernel centers in the STANDARDIZED frame (`x / input_scale`).
        centers: Array2<f64>,
        /// Hybrid Duchon–Matérn range in the user's ORIGINAL units, or `None`
        /// for the pure scale-free spectrum; see
        /// [`BasisMetadata::ThinPlate::length_scale`] for the frame contract.
        length_scale: Option<crate::OriginalUnits>,
        periodic: Option<Vec<Option<f64>>>,
        power: f64,
        nullspace_order: DuchonNullspaceOrder,
        identifiability_transform: Option<Array2<f64>>,
        /// Uniform coordinate scale used for isotropic input standardization.
        input_scale: crate::IsotropicScale,
        /// Per-axis anisotropy log-scales η_a, stored for prediction.
        aniso_log_scales: Option<Vec<f64>>,
        /// Support points used to build the active lower-order operator
        /// penalties (mass/tension/stiffness). Stored so runtime adaptive
        /// caches can rebuild the exact same operator rows instead of guessing
        /// from centers.
        operator_collocation_points: Option<Array2<f64>>,
        /// Data-metric radial reparameterization `V` (#1355). When `Some`, the
        /// constrained kernel transform is folded to `Z·V` so predict-time and
        /// κ-trial rebuilds replay the exact fit-time rotated radial basis.
        /// `None` on the lazy/streaming path (original constrained basis).
        radial_reparam: Option<Array2<f64>>,
        /// Frozen direct center-to-radial transform for an explicitly spectral
        /// basis. Unlike `radial_reparam`, this already includes the polynomial
        /// side-condition projection and therefore has `centers.nrows()` rows.
        spectral_basis: Option<DuchonSpectralBasis>,
    },
    Pca {
        feature_cols: Vec<usize>,
        basis_matrix: Array2<f64>,
        centered: bool,
        center_mean: Option<Array1<f64>>,
        pca_basis_path: Option<std::path::PathBuf>,
        chunk_size: usize,
    },
    TensorBSpline {
        feature_cols: Vec<usize>,
        knots: Vec<Array1<f64>>,
        degrees: Vec<usize>,
        periods: Vec<Option<f64>>,
        /// Per-margin flag: `true` when that margin is a natural cubic
        /// regression spline (`NaturalCubicRegression` knotspec) rather than an
        /// open/periodic B-spline (#1074). Persisted so the tensor freeze
        /// rebuilds the cr marginal knotspec (value-at-knot) instead of an open
        /// `Provided(knots)` B-spline, keeping predict-time marginals identical
        /// to the fit-time cr margins. Defaults to all-`false` (legacy B-spline
        /// tensors) when deserialized from an older persisted model (the
        /// older-model default is applied on the persisted `SmoothBasisSpec`
        /// side; `BasisMetadata` itself is transient builder output and is not
        /// serde-serialized, so it carries no `#[serde]` attributes).
        is_cr: Vec<bool>,
        identifiability_transform: Option<Array2<f64>>,
    },
    SphereHarmonics {
        max_degree: usize,
        radians: bool,
    },
    /// Wrap an inner basis metadata to record a multiplicative `by` (continuous or
    /// factor) along a column of the dataset.
    BySmooth {
        inner: Box<BasisMetadata>,
        by_col: usize,
        levels: Option<Vec<u64>>,
        ordered: bool,
    },
    /// Factor-by-smooth (mgcv-style `s(x, by=g, bs="fs"|"sz"|"re")`).
    FactorSmooth {
        continuous_cols: Vec<usize>,
        group_col: usize,
        knots: Array1<f64>,
        degree: usize,
        periodic: Option<(f64, f64, usize)>,
        group_levels: Vec<u64>,
        flavour: String,
        /// `true` when the per-level marginal is a cubic regression spline
        /// (`NaturalCubicRegression` knotspec, mgcv's `bs="sz"` default marginal,
        /// #1074). Predict-time freeze must then restore a cr knotspec from the
        /// stored value-knots rather than treating them as a B-spline knot
        /// vector. Defaults to `false` (B-spline marginal) for backward compat.
        marginal_is_cr: bool,
    },
}

/// Standardized basis build result for engine-level composition.
#[derive(Clone)]
pub struct BasisBuildResult {
    pub design: DesignMatrix,
    /// Fixed row-wise contribution carried by an affine basis chart.
    ///
    /// Ordinary bases are linear in their fitted coefficients and leave this
    /// as `None`. An inhomogeneous boundary condition, such as a non-zero
    /// B-spline endpoint anchor, realizes the basis as
    /// `offset(x) + design(x) * beta`; the known `offset(x)` belongs here, not
    /// in a fake coefficient column. Term-collection assembly sums these
    /// channels and routes the result through the model's ordinary likelihood
    /// offset at fit and prediction time.
    pub affine_offset: Option<Array1<f64>>,
    /// Canonical active penalties. Matrix, spectral metadata, operator form,
    /// and semantic identity are one record so dropping an earlier candidate
    /// cannot shift one channel without shifting all of them.
    pub active_penalties: Vec<ActivePenalty>,
    /// Candidate diagnostics excluded from the active smoothing-parameter
    /// layout. Dropped candidates never share a positional container with
    /// active matrices.
    pub dropped_penalties: Vec<DroppedPenaltyInfo>,
    pub metadata: BasisMetadata,
    /// Joint-null absorption rotation for this basis, when the basis carries
    /// any penalties with a non-trivial joint null space.
    ///
    /// `Some(rotation)` records `Q = [U_range | U_null]` where `U_null` spans
    /// the joint null space `null(Σ_k S_k)` over this basis's active
    /// penalties (unscaled — the structural joint null is independent of
    /// `λ`). After the basis pipeline applies this rotation, the design
    /// becomes `X · Q` and each penalty becomes `Qᵀ S_k Q`, block-diagonal
    /// with a guaranteed-zero null tail. The same `Q` must be replayed at
    /// prediction time, so it is persisted in the fitted model. `None`
    /// indicates either no penalties on this basis, or a full-rank joint
    /// penalty (joint nullity = 0). A `Some` value is never recorded with
    /// `joint_nullity == 0` — the `None` discriminant is canonical for
    /// "nothing to absorb".
    ///
    /// Stage-2 commit A: this field is plumbed into the struct but neither
    /// computed nor applied yet. Stage-2 commit B populates it; Stage-2
    /// commit D applies the rotation to `design` and `penalties`.
    pub joint_null_rotation: Option<JointNullRotation>,
}

/// Joint-null absorption rotation, attached to a smooth's basis when the
/// basis's joint penalty `Σ_k S_k` has a non-trivial null space.
///
/// The `rotation` field stores the orthonormal eigenvector matrix
/// `Q = [U_range | U_null]` of the symmetric joint penalty: the first
/// `range_dim = rotation.ncols() - joint_nullity` columns span
/// `range(Σ_k S_k)`; the remaining `joint_nullity` columns span
/// `null(Σ_k S_k)`. After the pipeline applies the rotation, the smooth's
/// coefficient vector satisfies `β = Q · γ`, the design becomes `X · Q`,
/// and each per-block penalty `S_k` becomes `Qᵀ S_k Q`, which is guaranteed
/// block-diagonal with a zero `(joint_nullity × joint_nullity)` tail
/// (because the joint null annihilates every active `S_k`).
#[derive(Clone, Serialize, Deserialize)]
pub struct JointNullRotation {
    /// `(p_smooth × p_smooth)` orthonormal matrix; range columns first,
    /// joint-null columns last.
    pub rotation: Array2<f64>,
    /// Number of columns at the tail of `rotation` that span the joint
    /// null space. Always `> 0` when wrapped in `Some` — the value `0`
    /// is encoded as `None`.
    pub joint_nullity: usize,
}

impl std::fmt::Debug for JointNullRotation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("JointNullRotation")
            .field(
                "rotation",
                &format_args!("{}×{}", self.rotation.nrows(), self.rotation.ncols()),
            )
            .field("joint_nullity", &self.joint_nullity)
            .finish()
    }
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
            .field("joint_null_rotation", &self.joint_null_rotation)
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
    /// Collocated third-derivative energy `Σ_abc (∂³f/∂x_a∂x_b∂x_c)²` of a
    /// Matérn smooth whose kernel admits it, under the isotropic or an
    /// anisotropic metric ([`MaternNu::admits_third_order_operator`]): the order-3 term of the
    /// kernel's Sobolev norm, which mass, tension and stiffness do not control.
    OperatorThirdOrder,
    /// One per input axis `a` of a multivariate Duchon smooth: the gradient
    /// energy along axis `a`, `Σ(∂f/∂x_a)²`, each with its own REML λ_a. REML
    /// shrinks an axis's contribution toward flat only when it does not earn
    /// its keep — penalty-based ARD / variable relevance, the replacement for
    /// brittle kernel-η optimization. Emitted when `scale_dims` is on.
    OperatorRelevance {
        axis: usize,
    },
    /// One functional-ANOVA part of te margin `dim`'s roughness
    /// `∫ (∂ᵐ_dim f)²`: the other margins in `range_margins` enter through the
    /// mass of their functions' complement to their penalty null functions, the
    /// rest through the mass of their null-function component (#3951).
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

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum PenaltyDropReason {
    ZeroMatrix,
    NumericalRankZero,
    /// The builder declared a structural null frame spanning the whole chart,
    /// so the seminorm vanishes on every representable function whatever the
    /// spectrum's roundoff or alias energy says.
    DeclaredNullOnWholeChart,
}

fn default_normalization_scale() -> f64 {
    1.0
}

/// Metadata for one retained penalty coordinate.
///
/// This type is active-only by construction. In particular it has no
/// `active` flag or optional drop reason: those fields allowed a metadata
/// position to exist without a corresponding matrix and made positional
/// indexing silently wrong after an earlier candidate was dropped.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActivePenaltyInfo {
    pub source: PenaltySource,
    pub original_index: usize,
    pub effective_rank: usize,
    #[serde(default = "default_normalization_scale")]
    pub normalization_scale: f64,
    /// Kronecker factors preserved from tensor penalty construction.
    /// When present, spectral decomposition can use per-factor eigendecomposition.
    #[serde(skip)]
    pub kronecker_factors: Option<Vec<Array2<f64>>>,
    /// Structural null frame carried from the candidate's
    /// [`ConstructiveQuadratic`] (see
    /// `ConstructiveQuadratic::with_structural_null_frame`): the declared
    /// null space of the seminorm this penalty represents, in the penalty's
    /// own coefficient chart. Downstream rebuilds
    /// (`rebuild_metric_consistent_ridge` at the term-collection chokepoint)
    /// re-attach it so the double-penalty topology stays a carried theorem
    /// through every chart instead of a per-chart rank measurement (#2445).
    /// Runtime-only, like `kronecker_factors`: a frozen replay rebuilds it
    /// from the basis factory, which is the single source.
    #[serde(skip)]
    pub structural_null_frame: Option<Array2<f64>>,
    /// The candidate's energy factor `A` with `AᵀA = matrix`, when its factory
    /// built the quadratic from one (`ConstructiveQuadratic::from_energy_factor`).
    ///
    /// It is carried because the RANK of an accumulated penalty cannot be read
    /// back off its matrix. A direction whose factor singular value is `σ`
    /// appears in `S = AᵀA` as `σ²`, so resolving it against the Gram's band
    /// `p·ε·‖S‖₂` needs `σ/σ_max > √(p·ε) ≈ 1e-7`, while resolving it against
    /// the factor's own band needs `σ/σ_max > max(m,n)·ε ≈ 1e-14`. Squaring
    /// throws away half the digits the factor has, which is why a Matérn
    /// collocation Gram "loses genuine modes to its band" (gam#3236) and why a
    /// rank frozen at one κ cannot be realized at another (gam#2959, gam#1561).
    ///
    /// `None` for a factory whose matrix is authoritative and not accumulated (a
    /// closed-form analytic penalty, a ridge, a Kronecker product): reading its
    /// Gram IS reading the object, and no factor is missing.
    ///
    /// Runtime-only, like `kronecker_factors` and `structural_null_frame`: a
    /// frozen replay rebuilds it from the basis factory, the single source.
    /// It travels with `matrix` through every congruence -- a rotation `Q`
    /// sends `matrix ← QᵀSQ` and `A ← AQ`, since `(AQ)ᵀ(AQ) = QᵀAᵀAQ` -- so
    /// `AᵀA` equals `matrix` wherever the record goes, to the rounding of the
    /// symmetrization `matrix` carries and the congruence's own arithmetic. It
    /// is not a bitwise identity and no consumer may test it as one.
    #[serde(skip)]
    pub energy_factor: Option<Array2<f64>>,
}

/// Diagnostic for one penalty candidate excluded from the optimizer layout.
/// It is intentionally a different type from [`ActivePenaltyInfo`] so a
/// dropped record cannot be used as an active matrix index.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DroppedPenaltyInfo {
    pub source: PenaltySource,
    pub original_index: usize,
    pub reason: PenaltyDropReason,
    #[serde(default = "default_normalization_scale")]
    pub normalization_scale: f64,
}

/// One atomic active penalty identity.
///
/// Every field describes the same retained candidate. Consumers may reorder,
/// transform, or remove a penalty only by moving the whole record, which makes
/// matrix/role/nullity/operator skew unrepresentable.
#[derive(Clone)]
pub struct ActivePenalty {
    pub matrix: Array2<f64>,
    pub nullity: usize,
    pub null_eigenvectors: Option<Array2<f64>>,
    pub op: Option<std::sync::Arc<dyn crate::analytic_penalties::PenaltyOp>>,
    pub info: ActivePenaltyInfo,
}

impl std::fmt::Debug for ActivePenalty {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ActivePenalty")
            .field(
                "matrix",
                &format_args!("{}×{}", self.matrix.nrows(), self.matrix.ncols()),
            )
            .field("nullity", &self.nullity)
            .field(
                "null_eigenvectors",
                &self
                    .null_eigenvectors
                    .as_ref()
                    .map(|basis| format!("{}×{}", basis.nrows(), basis.ncols())),
            )
            .field("op_dim", &self.op.as_ref().map(|op| op.dim()))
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
    /// Give a re-filter's records the numbering of the build it re-filtered.
    ///
    /// `filter_penalty_candidates` numbers its input from zero. A re-filter's
    /// input is an earlier build's ACTIVE penalties after a chart change, one
    /// candidate each and in order, so a candidate's position equals its
    /// `original_index` only while that build dropped nothing. Once it did, the
    /// positions compact. A Matérn trial whose odd-order collocation Grams
    /// underflowed kept [Mass 0, Stiffness 2] and dropped Tension 1 and
    /// ThirdOrder 3, and the re-filter handed the survivors back as [Mass 0,
    /// Stiffness 1] beside those drops. A consumer selecting by
    /// `original_index` then reads the wrong block: the incremental realizer
    /// paired the cached Tension slot with Stiffness and aborted the fit instead
    /// of refusing the trial (#2817, #2953).
    ///
    /// `original_indices[j]` is the `original_index` of the j-th candidate the
    /// re-filter was given. Each survivor, and each block the re-filter itself
    /// drops, takes back its candidate's index.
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

/// A positive-semidefinite quadratic with a construction witness.
///
/// `factor` is the authoritative representation: for coefficients `β`, the
/// penalty is `‖factor · β‖²`, hence its dense matrix is
/// `factorᵀ factor` by construction.  The cached dense matrix exists only for
/// consumers that require it; rank/null-space logic must use the factor and
/// must never attempt to recover PSD provenance from signed eigenvalues of a
/// rounded dense congruence (#2318).
#[derive(Clone)]
pub struct ConstructiveQuadratic {
    factor: Array2<f64>,
    matrix: Array2<f64>,
    /// Orthonormal basis, in this quadratic's own coefficient chart, for the
    /// null space of the seminorm this matrix REPRESENTS — as opposed to the
    /// numerical null space of the matrix itself, which can differ by a
    /// deliberate conditioning term (#2445: the Duchon affine native ridge is
    /// `√ε`-relative and sits within a decade of the spectral rank cutoff, so
    /// a rank test on the shipped matrix decides penalty TOPOLOGY by the
    /// Gram's conditioning). `None` means "no structural declaration; a
    /// consumer that needs the null space must measure it". `Some` with zero
    /// columns is a declaration that the seminorm is structurally full rank.
    structural_null_frame: Option<Array2<f64>>,
}

impl ConstructiveQuadratic {
    /// Construct directly from an energy factor `A`, representing `AᵀA`.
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

    /// Declare the structural null frame of the represented seminorm (see the
    /// field doc). The frame is a carried certificate (#2427): the factory
    /// that BUILT the seminorm knows its null space as a theorem (Duchon's
    /// polynomial block), and consumers that decide topology
    /// (`crate::basis::rebuild_metric_consistent_ridge`) consume the
    /// declaration instead of re-deriving it from a rank test on a matrix
    /// that deliberately contains a conditioning term.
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
        // Orthonormality is what makes the congruence transport below exact. How
        // far a frame that IS orthonormal may read off `FᵀF = I` is not a taste
        // parameter; it is the sum of three bands, each read off the frame:
        //
        //  * the frame was orthogonalized in binary64, so a column's residual
        //    against the other `ncols − 1` directions sits inside
        //    `gram_schmidt_residual_band` at unit norm — that band covers a
        //    reorthogonalized Gram-Schmidt append and bounds the shorter
        //    Householder-QR residual;
        //  * a column normalized in binary64 reads `‖f‖² = 1` only within
        //    `unit_normalization_band(rows)`;
        //  * forming `FᵀF` is a `rows`-term inner product per entry, within
        //    `accumulation_band(rows, Σ|F_ir·F_ic|)` of the exact Gram, and
        //    Cauchy-Schwarz bounds that magnitude sum by `‖f_r‖·‖f_c‖`.
        //
        // The last term is per-entry and read at the columns' own scale, so a
        // frame that is not normalized at all is judged at its own magnitude
        // rather than at an assumed unit one.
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

    /// The declared structural null frame, if any (see
    /// `Self::with_structural_null_frame`).
    pub fn structural_null_frame(&self) -> Option<&Array2<f64>> {
        self.structural_null_frame.as_ref()
    }

    /// The declared frame restricted to the coefficient block `[lo, hi)`,
    /// or `None` when no frame is declared or the frame has support outside
    /// the block (in which case the block does not own the null space and a
    /// consumer must fall back to measuring).
    pub(crate) fn structural_null_frame_block(&self, lo: usize, hi: usize) -> Option<Array2<f64>> {
        let frame = self.structural_null_frame.as_ref()?;
        if lo >= hi || hi > frame.nrows() {
            return None;
        }
        let outside = frame
            .rows()
            .into_iter()
            .enumerate()
            .filter(|(row, _)| *row < lo || *row >= hi)
            .flat_map(|(_, row)| row.to_vec())
            .fold(0.0_f64, |acc, value| acc.max(value.abs()));
        // A declared frame's columns are unit vectors orthogonalized in binary64,
        // so a coordinate outside the block is rounding only up to the residual
        // that orthogonalization leaves on a unit vector. Above it, the frame
        // genuinely has support the block does not own.
        let support_band = gam_math::roundoff::gram_schmidt_residual_band(
            gam_math::roundoff::GRAM_SCHMIDT_PASSES,
            frame.ncols(),
            frame.nrows(),
            1.0,
        );
        if outside > support_band {
            return None;
        }
        Some(frame.slice(s![lo..hi, ..]).to_owned())
    }

    /// Checked bridge for legacy dense factories that already produce a PSD
    /// function quadratic but do not yet expose their native energy factor.
    ///
    /// This is deliberately fallible and reconstructs a factor from the
    /// canonical range spectrum. Material negative curvature is rejected; a
    /// caller can no longer place an unchecked `Array2` in a
    /// [`PenaltyCandidate`]. New factories should use
    /// `Self::from_energy_factor` so PSD is true by construction rather than
    /// inferred after dense assembly.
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
        let sym = symmetrize_penalty(&dense);
        let (evals, evecs) = FaerEigh::eigh(&sym, Side::Lower).map_err(BasisError::LinalgError)?;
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

    /// The rounding band of an assembled symmetric Gram,
    /// `dim·ε·(max|Sᵢⱼ| + assembly_magnitude)`.
    ///
    /// `max|Sᵢⱼ|` bounds the eigensolver's backward error in the Gram's own
    /// entries. `assembly_magnitude` is the largest entry of the absolute-summand
    /// Gram the caller accumulated (`|D|ᵀ|D|` for `DᵀD`, `Σ|term|` for a Gram
    /// summed in closed form), which bounds the rounding the assembly left in
    /// those entries when its terms cancel. Both are absolute scales, never
    /// relative to the Gram's spectrum: a near-underflow Gram carries rounding
    /// that is large against its own eigenvalues.
    pub fn gram_rounding_band(sym: &Array2<f64>, assembly_magnitude: f64) -> f64 {
        let entrywise = sym.iter().fold(0.0_f64, |acc, value| acc.max(value.abs()));
        sym.nrows() as f64 * f64::EPSILON * (entrywise + assembly_magnitude.abs())
    }

    /// A Gram as a unit-Frobenius constructive quadratic that is a continuous
    /// function of the Gram, with its normalization scale `c = ‖S₊‖_F`.
    ///
    /// Every positive eigenvalue is kept, and a negative eigenvalue is clamped to
    /// zero only inside [`Self::gram_rounding_band`]. Beyond the band the Gram is
    /// refused as [`BasisError::IndefinitePenalty`].
    ///
    /// [`Self::try_from_dense_psd`] instead keeps only eigenvalues above
    /// `spectral_tolerance`, and refuses below minus it. The two differ in WHERE
    /// they cut, not in kind: this constructor keeps every positive eigenvalue
    /// and bands only the negatives, while the bridge bands both.
    ///
    /// THAT CUTOFF USED TO BE `dim·1e-10·max|ev|` AND IS NOT ANY MORE. It became
    /// the eigensolver's own band `dim·ε·max|λ|` at `0f72c1e70e` (#2901), five
    /// decades tighter. This paragraph described the old constant in the present
    /// tense for nine days, and gam#1561 landed a repair aimed at it on the
    /// strength of this sentence, quoting it rather than reading the predicate;
    /// that commit had to be reverted (`264ea264d8`). What follows is the
    /// HISTORY of the old constant, kept because it is why the rule changed:
    ///
    /// A cutoff relative to the spectrum is a topology decision. On a penalty
    /// rebuilt while a length scale moves it changed between two nearby trials,
    /// so the block lost a rank-one piece and the REML criterion jumped. Its
    /// refusal cutoff also followed the spectrum down: a near-underflow tension
    /// Gram whose largest eigenvalue was ≈1.8e-12 made a −5.585e-16 residual
    /// fatal (MSI job 608882, periodic Matérn bug-hunt fixture, ψ = 5.577).
    pub fn unit_frobenius_from_gram_within_rounding_band(
        gram: &Array2<f64>,
        assembly_magnitude: f64,
        context: &str,
    ) -> Result<(Self, f64), BasisError> {
        if gram.nrows() != gram.ncols() {
            crate::bail_dim_basis!(
                "{context}: Gram must be square, got {}x{}",
                gram.nrows(),
                gram.ncols()
            );
        }
        if gram.iter().any(|value| !value.is_finite()) || !assembly_magnitude.is_finite() {
            crate::bail_invalid_basis!("{context}: Gram or its assembly magnitude is not finite");
        }
        let dim = gram.nrows();
        if dim == 0 {
            return Ok((Self::from_energy_factor(Array2::zeros((0, 0)), context)?, 1.0));
        }
        let sym = symmetrize_penalty(gram);
        let rounding_band = Self::gram_rounding_band(&sym, assembly_magnitude);
        let (evals, evecs) = FaerEigh::eigh(&sym, Side::Lower).map_err(BasisError::LinalgError)?;
        if let Some(&negative) = evals.iter().find(|&&value| value < -rounding_band) {
            return Err(BasisError::IndefinitePenalty {
                context: context.to_string(),
                min_eigenvalue: negative,
                tolerance: rounding_band,
                guidance: format!(
                    "the eigenvalue lies beyond the Gram's rounding band dim·ε·(max|S|={:e} + \
                     assembly={assembly_magnitude:e})",
                    sym.iter().fold(0.0_f64, |acc, value| acc.max(value.abs()))
                ),
            });
        }
        let positive: Vec<usize> = evals
            .iter()
            .enumerate()
            .filter_map(|(index, &value)| (value > 0.0).then_some(index))
            .collect();
        let frobenius = positive
            .iter()
            .map(|&index| evals[index] * evals[index])
            .sum::<f64>()
            .sqrt();
        let normalization_scale = if frobenius > 0.0 { frobenius } else { 1.0 };
        let root_scale = normalization_scale.sqrt();
        let mut factor = Array2::<f64>::zeros((positive.len(), dim));
        for (row, &index) in positive.iter().enumerate() {
            let scale = evals[index].sqrt() / root_scale;
            for column in 0..dim {
                factor[[row, column]] = scale * evecs[[column, index]];
            }
        }
        Ok((Self::from_energy_factor(factor, context)?, normalization_scale))
    }

    /// The authoritative rectangular energy factor.
    pub fn factor(&self) -> &Array2<f64> {
        &self.factor
    }

    /// Dense materialization `AᵀA` for consumers that require a matrix.
    pub fn dense(&self) -> &Array2<f64> {
        &self.matrix
    }

    /// Apply a coefficient gauge to the factor, preserving PSD by
    /// construction instead of multiplying the rounded dense Gram twice.
    ///
    /// A declared structural null frame is transported through the same
    /// congruence: for the (single-block) transform `T`, the structural null
    /// space of `TᵀST` is `{γ : Tγ ∈ span(F)} = null((I − FFᵀ)T)`, which is a
    /// well-conditioned computation on orthonormal inputs — the rank decision
    /// has O(1) principal-angle gaps, never the conditioning of `S` (#2445).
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
            // Multi-block gauges do not arise on the paths that declare
            // frames; dropping the declaration is always safe (consumers
            // fall back to measuring), inventing one is not.
        }
        Ok(out)
    }

    /// Multiply the represented quadratic by a finite non-negative scalar.
    pub fn scaled(&self, scale: f64, context: &str) -> Result<Self, BasisError> {
        if !scale.is_finite() || scale < 0.0 {
            crate::bail_invalid_basis!(
                "{context}: constructive penalty scale must be finite and non-negative, got {scale}"
            );
        }
        let root = scale.sqrt();
        let mut out = Self::from_energy_factor(self.factor.mapv(|value| value * root), context)?;
        // A positive rescale does not move the null space; scaling to exactly
        // zero collapses the seminorm and voids the declaration.
        if scale > 0.0 {
            out.structural_null_frame = self.structural_null_frame.clone();
        }
        Ok(out)
    }

    /// Sum PSD quadratics by vertically concatenating their energy factors.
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
        Self::from_energy_factor(factor, context)
    }

    /// The exact zero quadratic on a coefficient chart of `dimension`.
    pub fn zero(dimension: usize) -> Self {
        Self {
            factor: Array2::zeros((0, dimension)),
            matrix: Array2::zeros((dimension, dimension)),
            structural_null_frame: None,
        }
    }
}

/// Transport a structural null frame through an injective coefficient
/// transform `T` (raw → reduced): the structural null space of `TᵀST` is
/// `{γ : Tγ ∈ span(F)} = null((I − FFᵀ)T)`, computed with a rank-revealing QR
/// on orthonormal inputs. Returns `Some` with possibly zero columns (a
/// structural "no null space survives the chart" is a valid declaration);
/// `None` only when the shapes cannot compose or the factorization fails, in
/// which case the declaration is dropped rather than guessed.
fn transport_structural_null_frame(
    frame: &Array2<f64>,
    transform: &Array2<f64>,
) -> Option<Array2<f64>> {
    if transform.nrows() != frame.nrows() {
        return None;
    }
    let projected = transform - &frame.dot(&frame.t().dot(transform));
    // `rrqr_nullspace_basis(a)` returns an orthonormal basis of `null(aᵀ)`,
    // so pass `projectedᵀ` to obtain `null(projected)` over the reduced
    // coordinates. The rank is the factorization's own backward-error band
    // (#4045); the singular values here are sines of principal angles between
    // orthonormal frames, so the rank gap is O(1) unless the chart genuinely
    // grazes the subspace.
    gam_linalg::faer_ndarray::rrqr_nullspace_basis(&projected.t().to_owned())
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
    /// Constructive PSD quadratic. Raw dense matrices cannot inhabit a
    /// candidate without passing through a checked constructor.
    pub matrix: ConstructiveQuadratic,
    pub source: PenaltySource,
    pub normalization_scale: f64,
    /// Optional Kronecker factors whose product equals `matrix`.
    /// When present, spectral decomposition can be done per-factor
    /// (O(Σ q_j³) instead of O((Π q_j)³)).
    pub kronecker_factors: Option<Vec<Array2<f64>>>,
    /// Optional operator-form handle whose `as_dense()` matches `matrix`. When
    /// populated by the closed-form factories, this is propagated through to
    /// `CanonicalPenaltyBlock` so downstream consumers can use exact matvec
    /// algebra without rebuilding the dense Gram. When `None`, only the dense
    /// `matrix` path is available.
    pub op: Option<std::sync::Arc<dyn crate::analytic_penalties::PenaltyOp>>,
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
            .field(
                "kronecker_factors",
                &self.kronecker_factors.as_ref().map(|v| v.len()),
            )
            .field("op", &self.op.as_ref().map(|o| o.dim()))
            .finish()
    }
}

#[derive(Clone)]
pub struct CanonicalPenaltyBlock {
    pub sym_penalty: Array2<f64>,
    /// Eigenvalues from spectral decomposition (retained to avoid recomputation).
    pub eigenvalues: Array1<f64>,
    /// Eigenvectors from spectral decomposition (retained to avoid recomputation).
    pub eigenvectors: Array2<f64>,
    pub rank: usize,
    pub nullity: usize,
    /// Number of genuine negative-curvature eigendirections (`ev < -tol`).
    /// A non-PSD penalty has `negative_dim > 0`; these directions are
    /// neither range nor null and are never absorbed as unpenalized (#1425).
    pub negative_dim: usize,
    pub rank_tol: f64,
    pub noise_tol: f64,
    pub iszero: bool,
    /// Optional operator-form handle that is bit-equivalent to `sym_penalty`.
    /// Propagated from `PenaltyCandidate.op` when present so downstream
    /// consumers can use matvec without rebuilding the dense Gram.
    pub op: Option<std::sync::Arc<dyn crate::analytic_penalties::PenaltyOp>>,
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
            .field("op", &self.op.as_ref().map(|o| o.dim()))
            .finish()
    }
}

#[derive(Debug)]
pub struct BasisPsiDerivativeResult {
    pub design_derivative: Array2<f64>,
    pub penalties_derivative: Vec<Array2<f64>>,
    /// Operator-backed design derivative for standalone first-derivative
    /// callers. Bundled first+second callers receive the shared operator on
    /// `BasisPsiDerivativeBundle` instead.
    pub implicit_operator: Option<ImplicitDesignPsiDerivative>,
}

#[derive(Debug)]
pub struct BasisPsiSecondDerivativeResult {
    pub designsecond_derivative: Array2<f64>,
    pub penaltiessecond_derivative: Vec<Array2<f64>>,
    /// Operator-backed design derivative for standalone second-derivative
    /// callers. Bundled first+second callers receive the shared operator on
    /// `BasisPsiDerivativeBundle` instead.
    pub implicit_operator: Option<ImplicitDesignPsiDerivative>,
}

#[derive(Debug)]
pub struct BasisPsiDerivativeBundle {
    pub first: BasisPsiDerivativeResult,
    pub second: BasisPsiSecondDerivativeResult,
    /// Shared operator-backed design derivative for the first and second
    /// psi derivatives. Bundled callers consume this once instead of storing
    /// duplicate materialized/streaming operators in both derivative payloads.
    pub implicit_operator: Option<ImplicitDesignPsiDerivative>,
}

impl BasisPsiDerivativeBundle {
    /// A bundle whose design derivatives live in `design_operator` alone; its
    /// dense matrices are empty.
    pub(crate) fn operator_backed(
        design_operator: ImplicitDesignPsiDerivative,
        penalties_derivative: Vec<Array2<f64>>,
        penaltiessecond_derivative: Vec<Array2<f64>>,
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

/// Per-axis psi_a derivative package for anisotropic spatial terms.
///
/// For a d-dimensional anisotropic term, the kernel phi(r) depends on
/// the anisotropic distance r = |Lambda h| where Lambda = diag(kappa_a). Each axis a
/// has its own log-scale psi_a = log(kappa_a), yielding d first derivatives,
/// d diagonal second derivatives, and d*(d-1)/2 cross second derivatives.
///
/// The cross second derivative d2 phi/(d psi_a d psi_b) = t * s_a * s_b (a != b)
/// is rank-1, so we store the t_values and s_components vectors rather
/// than materializing d^2 matrices.
#[derive(Clone)]
pub struct AnisoBasisPsiDerivatives {
    /// d matrices, each (n x p_smooth): dX/d psi_a.
    pub design_first: Vec<Array2<f64>>,
    /// d matrices, each (n x p_smooth): d2X/d psi_a^2 (diagonal second derivatives).
    pub design_second_diag: Vec<Array2<f64>>,
    /// Cross second derivatives d2X/(d psi_a d psi_b) for a < b.
    pub design_second_cross: Vec<Array2<f64>>,
    /// Axis-pair indices corresponding to `design_second_cross`.
    pub design_second_cross_pairs: Vec<(usize, usize)>,
    /// d x num_penalties: dS_m/d psi_a for each axis a and penalty m.
    pub penalties_first: Vec<Vec<Array2<f64>>>,
    /// d x num_penalties: d2S_m/d psi_a^2 for each axis a and penalty m.
    pub penalties_second_diag: Vec<Vec<Array2<f64>>>,
    /// The (a, b) axis pairs supported by the on-demand cross-penalty
    /// provider. Only the upper triangle (a < b) is stored.
    pub penalties_cross_pairs: Vec<(usize, usize)>,
    /// On-demand cross-penalty second-derivative provider. Exact anisotropic
    /// cross-axis penalty seconds are streamed one pair at a time rather than
    /// stored as a dense upper triangle of blocks.
    pub penalties_cross_provider: Option<AnisoPenaltyCrossProvider>,
    /// Shared operator-backed representation of the anisotropic kernel-side
    /// design derivatives. When `design_first` / `design_second_diag` are empty,
    /// callers must use this operator directly; when they are present, this
    /// operator still provides exact cross-axis second derivatives without
    /// duplicating separate `t` / `s_a` storage layouts.
    pub implicit_operator: Option<ImplicitDesignPsiDerivative>,
}

#[derive(Clone)]
pub struct AnisoPenaltyCrossProvider(
    std::sync::Arc<
        dyn Fn(usize, usize) -> Result<Vec<Array2<f64>>, BasisError> + Send + Sync + 'static,
    >,
);

impl AnisoPenaltyCrossProvider {
    pub(crate) fn new<F>(f: F) -> Self
    where
        F: Fn(usize, usize) -> Result<Vec<Array2<f64>>, BasisError> + Send + Sync + 'static,
    {
        Self(std::sync::Arc::new(f))
    }

    pub fn evaluate(&self, axis_a: usize, axis_b: usize) -> Result<Vec<Array2<f64>>, BasisError> {
        (self.0)(axis_a, axis_b)
    }
}

/// `Qᵀ S Q` for one penalty-derivative block, or `None` when `S` is not square
/// in `Q`'s dimension.
fn rotate_psi_penalty_block(s_local: &Array2<f64>, q: &Array2<f64>) -> Option<Array2<f64>> {
    if s_local.nrows() != q.nrows() || s_local.ncols() != q.nrows() {
        return None;
    }
    Some(fast_ab(&fast_atb(q, s_local), q))
}

impl AnisoBasisPsiDerivatives {
    /// Carry a per-axis ψ-derivative bundle through the stage-2 joint-null
    /// absorption rotation `Q` the realized design was built in (gam#2760).
    ///
    /// `Q` acts on the smooth's COEFFICIENTS: the design becomes `X·Q` and each
    /// penalty block `S_k` becomes `Qᵀ S_k Q`, so every ψ-derivative of either
    /// object transforms the same way — differentiation and the (ψ-independent)
    /// rotation commute. The isotropic arm of the spatial ψ route has always
    /// done this; a per-axis bundle handed to a rotated design without it is an
    /// unrotated derivative of a rotated model, which is why the enrollment
    /// predicate used to exclude rotated terms from per-axis ψ altogether.
    ///
    /// Returns `Ok(None)` — an honest decline, matching the isotropic arm —
    /// when a block's shape does not admit `Q`, so the caller can fall back
    /// rather than assert on a mismatch it cannot repair.
    ///
    /// MUST be applied before any fixed row-space projector: `Q` acts on
    /// coefficients and the projector on rows, and the implicit operator
    /// refuses a coefficient transform once its projector is installed.
    pub fn rotated_by_joint_null(
        mut self,
        rotation: &JointNullRotation,
    ) -> Result<Option<Self>, BasisError> {
        let q = &rotation.rotation;
        if q.nrows() != q.ncols() {
            return Ok(None);
        }
        for matrix in self
            .design_first
            .iter_mut()
            .chain(self.design_second_diag.iter_mut())
            .chain(self.design_second_cross.iter_mut())
        {
            if matrix.ncols() != q.nrows() {
                return Ok(None);
            }
            *matrix = fast_ab(&*matrix, q);
        }
        for blocks in self
            .penalties_first
            .iter_mut()
            .chain(self.penalties_second_diag.iter_mut())
        {
            for block in blocks.iter_mut() {
                let Some(rotated) = rotate_psi_penalty_block(block, q) else {
                    return Ok(None);
                };
                *block = rotated;
            }
        }
        if let Some(provider) = self.penalties_cross_provider.take() {
            let q_owned = q.clone();
            self.penalties_cross_provider = Some(AnisoPenaltyCrossProvider::new(
                move |axis_a, axis_b| {
                    provider
                        .evaluate(axis_a, axis_b)?
                        .into_iter()
                        .map(|block| {
                            rotate_psi_penalty_block(&block, &q_owned).ok_or_else(|| {
                                BasisError::InvalidInput(format!(
                                    "anisotropic cross-penalty block for axes ({axis_a}, {axis_b}) \
                                     is {}x{}, which the joint-null rotation's {} coefficients \
                                     cannot rotate",
                                    block.nrows(),
                                    block.ncols(),
                                    q_owned.nrows()
                                ))
                            })
                        })
                        .collect()
                },
            ));
        }
        if let Some(operator) = self.implicit_operator.take() {
            if operator.p_out() != q.nrows() {
                return Ok(None);
            }
            self.implicit_operator = Some(operator.append_full_transform(q)?);
        }
        Ok(Some(self))
    }
}

// ═══════════════════════════════════════════════════════════════════════════
//  Implicit derivative operator for scalable anisotropic REML gradients
// ═══════════════════════════════════════════════════════════════════════════

pub const SPATIAL_CENTER_CENTER_MAX_BYTES: usize = 512 * 1024 * 1024; // 512 MiB
pub(crate) const DESIGN_CROSS_CHUNK_SIZE: usize = 1024;

/// Determine whether implicit operators should be used based on problem size
/// and the supplied `ResourcePolicy`.
///
/// Returns `true` when the dense materialization of D first-derivative
/// matrices would exceed `policy.max_single_materialization_bytes`.
///
/// For D axes with n data points and p_smooth basis columns, the dense path
/// allocates D * n * p_smooth * 8 bytes for first-derivative matrices alone
/// (plus a similar amount for second derivatives). The implicit path stores
/// only the compact (n * n_knots) radial jets plus (n * n_knots * D) axis
/// fractions, which is O(n * k * D) instead of O(n * p * D).
pub fn should_use_implicit_operators_with_policy(
    n: usize,
    p: usize,
    d: usize,
    policy: &gam_runtime::resource::ResourcePolicy,
) -> bool {
    // Each first-derivative matrix is (n x p) f64 → n*p*8 bytes.
    // We need D of them for first derivatives, D for second diag, plus
    // the cross-t matrix and s_components. Conservative estimate: 3*D matrices.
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
    // Consult the library default ResourcePolicy. Production large-scale runs
    // configure `AnalyticOperatorRequired`, which still refuses every dense
    // materialization here. The default `MaterializeIfSmall` mode lets tiny
    // problems (and small-data/test usage) materialize as long as the combined
    // first- and second-order dense bytes fit under the single-materialization
    // byte budget. `DiagnosticsOnly` is treated like `MaterializeIfSmall` for
    // this guard: it permits dense materialization under the same byte cap.
    let policy = gam_runtime::resource::ResourcePolicy::default_library();
    let budget = policy.max_single_materialization_bytes;
    let needed = first.saturating_add(second);
    match policy.derivative_storage_mode {
        gam_runtime::resource::DerivativeStorageMode::AnalyticOperatorRequired => {
            // SAFETY: this assertion helper exists specifically to enforce
            // the large-scale invariant that spatial-PC Duchon derivative
            // designs never persist as dense `Array2<f64>` storage. When the
            // resource policy is `AnalyticOperatorRequired`, any caller that
            // reached this point has materialized something the strict
            // operator contract forbids.
            // SAFETY: AnalyticOperatorRequired forbids dense derivative materialization.
            panic!(
                "spatial PC Duchon derivative designs must remain operator-backed; refused persistent dense derivative materialization (n={n}, p={p}, d_pc={d_pc}, first_order={:.1} MiB, second_order={:.1} MiB)",
                first as f64 / (1024.0 * 1024.0),
                second as f64 / (1024.0 * 1024.0),
            );
        }
        gam_runtime::resource::DerivativeStorageMode::MaterializeIfSmall
        | gam_runtime::resource::DerivativeStorageMode::DiagnosticsOnly => {
            // SAFETY: exceeding the single-materialization budget here is a
            // contract violation by an upstream caller that must route through
            // the operator-backed path; failing loudly surfaces it rather than
            // silently materializing an oversized dense derivative design.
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

/// Single-pass `(Bᵀ(W·C), BᵀB)` accumulation over the streamed design.
///
/// Materialises each row chunk of the design **once** and reuses it for both
/// the constraint cross `Bᵀ(W·C)` and the Gram `BᵀB`. On the lazy chunked
/// spatial path each `try_row_chunk` re-evaluates all kernel columns for the
/// chunk, so accumulating both products in a single sweep halves the per-build
/// kernel re-evaluation work (the dominant cost at large scale) versus two
/// independent streaming passes — without changing the result beyond
/// floating-point reassociation. The cross is masked off (`q == 0`) by the
/// caller, which never invokes this when there is no constraint block.
pub(crate) fn design_cross_and_gram(
    design: &DesignMatrix,
    constraint_matrix: ArrayView2<'_, f64>,
    weights: Option<ArrayView1<'_, f64>>,
) -> Result<(Array2<f64>, Array2<f64>), BasisError> {
    let n = design.nrows();
    let k = design.ncols();
    if constraint_matrix.nrows() != n {
        return Err(BasisError::ConstraintMatrixRowMismatch {
            basisrows: n,
            constraintrows: constraint_matrix.nrows(),
        });
    }
    if let Some(w) = weights
        && w.len() != n
    {
        return Err(BasisError::WeightsDimensionMismatch {
            expected: n,
            found: w.len(),
        });
    }
    let q = constraint_matrix.ncols();
    let mut cross = Array2::<f64>::zeros((k, q));
    let mut gram = Array2::<f64>::zeros((k, k));
    for start in (0..n).step_by(DESIGN_CROSS_CHUNK_SIZE) {
        let end = (start + DESIGN_CROSS_CHUNK_SIZE).min(n);
        let basis_chunk = design
            .try_row_chunk(start..end)
            .map_err(|e| BasisError::InvalidInput(e.to_string()))?;
        let mut constraint_chunk = constraint_matrix.slice(s![start..end, ..]).to_owned();
        if let Some(w) = weights {
            for (mut row, &weight) in constraint_chunk
                .axis_iter_mut(Axis(0))
                .zip(w.slice(s![start..end]).iter())
            {
                row *= weight;
            }
        }
        cross += &fast_atb(&basis_chunk, &constraint_chunk);
        gram += &fast_atb(&basis_chunk, &basis_chunk);
    }
    Ok((cross, gram))
}

/// The orthonormal coefficient frame of the positive part of `gram`.
///
/// Returns the eigenvectors of `gram` whose eigenvalues exceed the relative
/// rank tolerance `α·ε·n·max_eval`, as an `(n × keep)` matrix with
/// orthonormal columns. Directions at or below the tolerance are *dropped*:
/// they carry nothing of the design's column space on the rows `gram` was
/// formed from, and removing them keeps the post-transform orthogonality
/// residual at the genuine floating-point limit.
///
/// # Why a frame and not a whitener
///
/// This used to return `U₊·Λ₊^{-1/2}`, the chart in which the realized
/// design is orthonormal on the FIT rows. That chart is conditioned on where
/// the fit rows happen to fall, and nothing downstream is invariant to it:
///
/// * a direction with little energy on the fit rows — a basis function whose
///   support sits in a gap of the data, as every level of a sparse
///   `s(x, by=factor)` has — is scaled by `1/√λ`, so its column is O(1) on the
///   fit rows and `‖X_new u‖/√λ` at a new row inside the gap: 2·10⁵ measured
///   on a nine-row level;
/// * the penalty is carried by congruence, `TᵀST`, so its spectrum picks up
///   the same `1/λ` spread (4·10¹⁰ on that level), and every penalty-rank
///   decision downstream is relative to the largest eigenvalue. Genuinely
///   penalized directions are read as null, handed to the null-space ridge,
///   and fitted without their curvature penalty — which is what then
///   extrapolates across the gap.
///
/// An orthonormal `T` is norm-preserving, so `TᵀST` interlaces the spectrum
/// of `S` and a rank decision made on it is the one made on `S`. The realized
/// span is the same as the whitener's; only the coordinate chart differs,
/// and it is the one the local sum-to-zero constraint already uses.
pub(crate) fn positive_spectral_frame_from_gram(
    gram: &Array2<f64>,
) -> Result<Array2<f64>, BasisError> {
    let (eigenvalues, eigenvectors) = gram.eigh(Side::Lower).map_err(BasisError::LinalgError)?;
    let max_eval = eigenvalues.iter().copied().fold(0.0_f64, f64::max);
    // Scale-invariant rank tolerance: the cutoff is the eigensolver's own
    // backward-error band `n·ε·max|λ|` (Weyl), so `keep` is invariant to a
    // uniform rescaling of the Gram. An absolute floor would swallow the whole
    // spectrum of a well-conditioned but small-magnitude Gram (e.g. a Duchon
    // hybrid whose kernel sits far below unit scale in high d). An all-zero Gram
    // has a zero band and an exactly zero spectrum, so it keeps nothing (#4045).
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
    // `eigh` returns eigenvalues in ascending order, so the largest `keep`
    // eigenvalues live at the tail.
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
    // Compute null(M^T) directly on M = B^T W C (k × q) via column-pivoted QR.
    // Working in the original k-dim coefficient space rather than first
    // whitening by B^T B avoids a fundamental failure mode: when B is heavily
    // collinear, `positive_spectral_frame_from_gram` truncates the design
    // column-space to a `keep`-dim subspace, and if `keep <= q` the subsequent
    // nullspace search has no room — even though dim null(M^T) = k - rank(M)
    // ≥ k - q is always positive when k > q. The constraint nullspace is a
    // property of M alone; conditioning of the design only matters for the
    // downstream stabilization of B*K_raw.
    let k = constraint_cross.nrows();
    if k == 0 {
        return Err(BasisError::InsufficientColumnsForConstraint { found: 0 });
    }
    let (transform_raw, rank) =
        rrqr_nullspace_basis(constraint_cross).map_err(BasisError::LinalgError)?;
    if rank >= k || transform_raw.ncols() == 0 {
        return Err(BasisError::ConstraintNullspaceCollapsed {
            site: "orthogonality_transform_from_cross_and_gram",
            cross_rank: rank,
            coeff_dim: k,
            cross_frobenius: constraint_cross.iter().map(|v| v * v).sum::<f64>().sqrt(),
            gram_spectrum: "not computed (structural cross-rank collapse: null(Mᵀ) is empty, \
                            so no constrained design exists to eigendecompose)"
                .to_string(),
        });
    }

    // Restrict K_raw to the directions the design actually spans. If the
    // constrained Gram K_raw^T G K_raw is rank-deficient (because some
    // directions in null(M^T) collapse under B), the spectral frame drops
    // them — a degenerate column never contributes to B's column space and
    // shouldn't appear in the reparameterized basis. The kept directions stay
    // orthonormal in coefficient space (see `positive_spectral_frame_from_gram`).
    stabilized_orthogonality_transform_from_gram(gram, &transform_raw)
}

/// The part of `constraint_matrix` that `design`'s realized column span actually
/// **CONTAINS**, as vectors in row space (an `n × r` block, `r ≤ q`).
///
/// # Overlap is not containment, and only containment licenses a deletion
///
/// `orthogonality_transform_for_design` removes `rank(BᵀWC)` coefficient
/// directions from the smooth — one for every parametric direction the design
/// has any measurable overlap with. That is the wrong predicate. A direction may
/// be deleted **without loss** only when it is contained in the design's span:
/// then the deleted function IS the parametric column, the parametric block
/// keeps it, and the model span is unchanged. When the design merely
/// *correlates* with the parametric column, the deleted direction is a genuine
/// function the model can no longer represent at all.
///
/// `smooth_requires_parametric_orthogonality` asserts containment for the whole
/// kernel/radial class — *"their realized column span contains the constant …
/// a structural rank-1 collision"* — and for the constant-curvature geodesic
/// kernel that is false. Measured on the `kappa_one_...` fixture (400 rows, 30
/// centers), the orthogonal projection of the planted truth onto the span — the
/// best R² any fit could reach at any smoothing parameter — falls from **0.9984
/// to 0.8957** when the constraint is applied, and the loss grows with the
/// kernel range (0.9440 → 0.8915 from `ℓ = 0.2` to `ℓ = 3`) because the columns
/// grow more collinear and the deleted mean-carrying direction carries more.
/// The shipped pipeline's ceiling matches the hand-applied constraint to six
/// decimals at every range, and the fitted R² sits AT that ceiling: the fit is
/// not failing, a model dimension is missing.
///
/// # The test
///
/// Principal angles between `span(B)` and `span(C)`: with `G = BᵀWB`,
/// `M = BᵀWC` and `N = CᵀWC`, the generalized problem `MᵀG⁻M v = cos²θ · N v`
/// gives `cos θ_i` per direction, and `θ = 0` is containment. The decision is
/// made on `sin²θ = 1 − cos²θ`, and its threshold is DERIVED from that
/// expression's own resolution rather than chosen: it is a difference of two
/// `O(1)` quantities accumulated over `k + q` terms, so anything below
/// `(k + q)·ε` is indistinguishable from zero and anything above it is real.
/// The two populations are nowhere near that boundary — a contained constant
/// sits at `κ·ε`, a merely-correlated one at `10⁻¹`–`10⁰` — so the floor has six
/// orders of margin on both sides and no fixture rides it.
///
/// When EVERY direction is contained the original `constraint_matrix` is
/// returned unchanged rather than a rotation of it, so a basis whose span really
/// does contain the constant keeps its transform bit-for-bit.
pub fn contained_constraint_directions(
    design: &DesignMatrix,
    constraint_matrix: ArrayView2<'_, f64>,
    weights: Option<ArrayView1<'_, f64>>,
) -> Result<Array2<f64>, BasisError> {
    let n = design.nrows();
    let k = design.ncols();
    let q = constraint_matrix.ncols();
    if q == 0 || k == 0 {
        return Ok(Array2::zeros((n, 0)));
    }
    let normalized = unit_normalize_constraint_columns(constraint_matrix, weights);
    let (cross, gram) = design_cross_and_gram(design, normalized.view(), weights)?;
    // `N = CᵀWC` on the unit-normalized block: unit diagonal, off-diagonal
    // cosines between constraint columns.
    let mut constraint_gram = Array2::<f64>::zeros((q, q));
    for i in 0..q {
        for j in i..q {
            let mut acc = 0.0_f64;
            for row in 0..n {
                let w = weights.map_or(1.0, |ws| ws[row]);
                acc += w * normalized[[row, i]] * normalized[[row, j]];
            }
            constraint_gram[[i, j]] = acc;
            constraint_gram[[j, i]] = acc;
        }
    }
    // `MᵀG⁻M`, with `G⁻` truncated at the design Gram's own spectral floor.
    let (design_evals, design_evecs) =
        FaerEigh::eigh(&gram, Side::Lower).map_err(BasisError::LinalgError)?;
    let design_top = design_evals.iter().cloned().fold(0.0_f64, f64::max);
    let mut whitened_cross = design_evecs.t().dot(&cross);
    for i in 0..k {
        let scale = if design_evals[i] > design_top * (k as f64) * f64::EPSILON {
            1.0 / design_evals[i].sqrt()
        } else {
            0.0
        };
        for j in 0..q {
            whitened_cross[[i, j]] *= scale;
        }
    }
    let cos2 = whitened_cross.t().dot(&whitened_cross);
    // Whiten the constraint side so the problem is an ordinary symmetric
    // eigenproblem; a constraint block with dependent columns simply loses those
    // directions, which cannot be contained in anything as separate directions.
    let (constraint_evals, constraint_evecs) =
        FaerEigh::eigh(&constraint_gram, Side::Lower).map_err(BasisError::LinalgError)?;
    let constraint_top = constraint_evals.iter().cloned().fold(0.0_f64, f64::max);
    let keep: Vec<usize> = (0..q)
        .filter(|&i| constraint_evals[i] > constraint_top * (q as f64) * f64::EPSILON)
        .collect();
    if keep.is_empty() {
        return Ok(Array2::zeros((n, 0)));
    }
    let mut inverse_root = Array2::<f64>::zeros((q, keep.len()));
    for (slot, &i) in keep.iter().enumerate() {
        let scale = 1.0 / constraint_evals[i].sqrt();
        for row in 0..q {
            inverse_root[[row, slot]] = constraint_evecs[[row, i]] * scale;
        }
    }
    let reduced = inverse_root.t().dot(&cos2).dot(&inverse_root);
    let (_, angle_evecs) =
        FaerEigh::eigh(&reduced, Side::Lower).map_err(BasisError::LinalgError)?;
    // The principal directions themselves, in row space. The DECISION is not
    // taken on the eigenvalues: `sin²θ = 1 − cos²θ` is a difference of two O(1)
    // quantities and cannot resolve a small angle at all. Forming the residual
    // `c − B(BᵀWB)⁻BᵀWc` explicitly costs one `n × k` pass per direction and is
    // accurate to `ε‖c‖` however small the angle is, which is what makes `√ε` a
    // usable bar rather than a hopeful one.
    let directions = normalized.dot(&inverse_root.dot(&angle_evecs));
    let mut direction_cross = Array2::<f64>::zeros((k, directions.ncols()));
    for start in (0..n).step_by(DESIGN_CROSS_CHUNK_SIZE) {
        let end = (start + DESIGN_CROSS_CHUNK_SIZE).min(n);
        let basis_chunk = design
            .try_row_chunk(start..end)
            .map_err(|e| BasisError::InvalidInput(e.to_string()))?;
        let mut direction_chunk = directions.slice(s![start..end, ..]).to_owned();
        if let Some(ws) = weights {
            for (mut row, &weight) in direction_chunk
                .axis_iter_mut(Axis(0))
                .zip(ws.slice(s![start..end]).iter())
            {
                row *= weight;
            }
        }
        direction_cross += &fast_atb(&basis_chunk, &direction_chunk);
    }
    let mut design_pinv_cross = design_evecs.t().dot(&direction_cross);
    for i in 0..k {
        let scale = if design_evals[i] > design_top * (k as f64) * f64::EPSILON {
            1.0 / design_evals[i]
        } else {
            0.0
        };
        for j in 0..directions.ncols() {
            design_pinv_cross[[i, j]] *= scale;
        }
    }
    let coefficients = design_evecs.dot(&design_pinv_cross);
    let mut residual_sq = vec![0.0_f64; directions.ncols()];
    let mut direction_sq = vec![0.0_f64; directions.ncols()];
    for start in (0..n).step_by(DESIGN_CROSS_CHUNK_SIZE) {
        let end = (start + DESIGN_CROSS_CHUNK_SIZE).min(n);
        let basis_chunk = design
            .try_row_chunk(start..end)
            .map_err(|e| BasisError::InvalidInput(e.to_string()))?;
        let approximation = basis_chunk.dot(&coefficients);
        for j in 0..directions.ncols() {
            for row in start..end {
                let w = weights.map_or(1.0, |ws| ws[row]);
                let target = directions[[row, j]];
                let gap = target - approximation[[row - start, j]];
                residual_sq[j] += w * gap * gap;
                direction_sq[j] += w * target * target;
            }
        }
    }
    // `√ε`: the direction is reproduced by the design to within the square root
    // of machine precision, i.e. it IS in the span as far as this arithmetic can
    // tell. The two populations sit seven orders either side of it — a contained
    // constant reproduces at `κ·ε`, a merely-correlated one at `10⁻¹`–`10⁰`.
    let containment_bar = f64::EPSILON.sqrt();
    let contained: Vec<usize> = (0..directions.ncols())
        .filter(|&i| {
            direction_sq[i] > 0.0 && (residual_sq[i] / direction_sq[i]).sqrt() <= containment_bar
        })
        .collect();
    if contained.is_empty() {
        return Ok(Array2::zeros((n, 0)));
    }
    if contained.len() == keep.len() {
        // Every resolvable parametric direction is inside the span: this is the
        // case the shipped transform was written for, and it keeps it verbatim
        // rather than a rotation of it, so those bases do not move at all.
        return Ok(constraint_matrix.to_owned());
    }
    let mut out = Array2::<f64>::zeros((n, contained.len()));
    for (slot, &i) in contained.iter().enumerate() {
        for row in 0..n {
            out[[row, slot]] = directions[[row, i]];
        }
    }
    Ok(out)
}

/// The span-preserving orthogonalization of a smooth design against a
/// constraint block: the realized block becomes `X·T − C·R`.
///
/// See `parametric_residualization_for_design` for the derivation. `T` is the
/// ordinary coefficient-space transform every basis already carries (it goes
/// into the basis metadata and restricts the penalties); `R` is the part that is
/// new, and it is what makes the construction cost no model dimension.
#[derive(Clone, Debug)]
pub struct ParametricResidualization {
    /// `T` — the coefficient-space transform, `p × k`.
    pub coefficient_transform: Array2<f64>,
    /// `R = B·T` in the RAW constraint block's own columns, `q × k`. The
    /// realized block is `X·T − C·R`, so a predict-time rebuild needs `C` at the
    /// new rows and this matrix, and nothing else.
    pub row_space_correction: Array2<f64>,
}

/// Orthogonalize `design` against `constraint_matrix` **without deleting a model
/// dimension**, by projecting in row space rather than restricting in
/// coefficient space.
///
/// # Why this and not `orthogonality_transform_for_design`
///
/// That function returns a `Z` spanning `null((XᵀWC)ᵀ)`, so the realized block
/// becomes `X·Z` with span `col(X) ∩ col(C)^⊥` — it drops one coefficient
/// direction per parametric direction the cross resolves, whatever the geometry.
/// `76a520c45` established that such a deletion is free only under CONTAINMENT
/// (see [`contained_constraint_directions`]): when `C`'s direction is inside
/// `col(X)`, the deleted function IS the parametric column and the parametric
/// block keeps it. When it is not, the deleted direction is a genuine function
/// nothing else carries. That fix withheld the deletion, and left nothing in its
/// place — measured (gam#2747),
/// the shipped smooth block then sits at `‖XᵀC‖/(‖X‖‖C‖) = 1.6e-1 … 4.9e-1`
/// against the `1e-8` bar the same step asserts whenever a transform IS applied,
/// and `analyze_smooth_ownership`'s hierarchy is inert for every dependent
/// smooth, because an owner's realized columns are contained in no other basis's
/// span.
///
/// Residualization is the operation that is licensed unconditionally:
///
/// ```text
///     X̃ = X − C(CᵀWC)⁻CᵀWX          span([C | X̃]) = span([C | X])   ALWAYS
/// ```
///
/// — column operations on a block whose partner is in the model — so it makes
/// `X̃ᵀWC = 0` exactly while the joint span is untouched. The rank of `X̃` falls
/// by `dim(col X ∩ col C)` and by nothing else, so the spectral frame below drops
/// precisely the directions the deletion is entitled to drop and no others.
///
/// It is also CONTINUOUS in the containment residual, which the delete/don't
/// dichotomy is not: the direction the classical constraint removes has
/// residualized norm exactly `sin θ = ‖1 − P_X 1‖/‖1‖`, so as a basis approaches
/// containment its extra direction shrinks to zero and the two constructions
/// meet, instead of the model dimension stepping by one when a fit walks its own
/// range across a threshold.
///
/// # Numerics
///
/// `G̃ = X̃ᵀWX̃` is formed from `X̃` STREAMED chunk by chunk, not as
/// `G − M N⁻ Mᵀ`. The two are equal in exact arithmetic and the second is a
/// difference of near-equal `O(‖G‖)` quantities precisely in the contained case
/// this has to resolve — the same argument `contained_constraint_directions`
/// makes for forming its residual explicitly rather than reading `sin²θ` off
/// `1 − cos²θ`.
///
/// The constraint columns are unit-normalized internally, for the scale reason
/// `orthogonality_transform_for_design` documents at length; the normalization
/// is folded back into `row_space_correction` so the returned matrix is stated
/// against the RAW block a predict-time rebuild will reconstruct.
pub(crate) fn parametric_residualization_for_design(
    design: &DesignMatrix,
    constraint_matrix: ArrayView2<'_, f64>,
    weights: Option<ArrayView1<'_, f64>>,
) -> Result<ParametricResidualization, BasisError> {
    let n = design.nrows();
    let p = design.ncols();
    let q = constraint_matrix.ncols();
    if p == 0 {
        return Err(BasisError::InsufficientColumnsForConstraint { found: 0 });
    }
    if q == 0 {
        return Ok(ParametricResidualization {
            coefficient_transform: Array2::eye(p),
            row_space_correction: Array2::zeros((0, p)),
        });
    }
    if constraint_matrix.nrows() != n {
        return Err(BasisError::ConstraintMatrixRowMismatch {
            basisrows: n,
            constraintrows: constraint_matrix.nrows(),
        });
    }
    // Column norms are needed twice: to condition the cross/Gram below, and to
    // restate the correction against the raw block at the end.
    let mut column_norms = vec![0.0_f64; q];
    for (col, norm) in column_norms.iter_mut().enumerate() {
        let mut norm_sq = 0.0_f64;
        for row in 0..n {
            let value = constraint_matrix[[row, col]];
            let weight = weights.map_or(1.0, |ws| ws[row]);
            norm_sq += weight * value * value;
        }
        *norm = norm_sq.sqrt();
    }
    let normalized = unit_normalize_constraint_columns(constraint_matrix, weights);

    // `N = ĈᵀWĈ`, and its pseudo-inverse truncated at its own spectral floor so
    // a constraint block with dependent columns simply loses those directions:
    // a direction that is a combination of the others is already projected out
    // by them.
    let mut constraint_gram = Array2::<f64>::zeros((q, q));
    for i in 0..q {
        for j in i..q {
            let mut acc = 0.0_f64;
            for row in 0..n {
                let weight = weights.map_or(1.0, |ws| ws[row]);
                acc += weight * normalized[[row, i]] * normalized[[row, j]];
            }
            constraint_gram[[i, j]] = acc;
            constraint_gram[[j, i]] = acc;
        }
    }
    let (constraint_evals, constraint_evecs) =
        FaerEigh::eigh(&constraint_gram, Side::Lower).map_err(BasisError::LinalgError)?;
    let constraint_top = constraint_evals.iter().cloned().fold(0.0_f64, f64::max);
    let constraint_floor = constraint_top * (q as f64) * f64::EPSILON;
    let mut constraint_pinv = Array2::<f64>::zeros((q, q));
    for slot in 0..q {
        if constraint_evals[slot] <= constraint_floor {
            continue;
        }
        let scale = 1.0 / constraint_evals[slot];
        for i in 0..q {
            for j in 0..q {
                constraint_pinv[[i, j]] +=
                    scale * constraint_evecs[[i, slot]] * constraint_evecs[[j, slot]];
            }
        }
    }

    // `B̂ = N⁻ ĈᵀWX` (q × p): the regression of the design on the normalized
    // constraint block.
    let (cross, _gram) = design_cross_and_gram(design, normalized.view(), weights)?;
    let regression = constraint_pinv.dot(&cross.t());

    // `G̃ = X̃ᵀWX̃`, streamed from the explicit residual.
    let mut residual_gram = Array2::<f64>::zeros((p, p));
    for start in (0..n).step_by(DESIGN_CROSS_CHUNK_SIZE) {
        let end = (start + DESIGN_CROSS_CHUNK_SIZE).min(n);
        let basis_chunk = design
            .try_row_chunk(start..end)
            .map_err(|e| BasisError::InvalidInput(e.to_string()))?;
        let residual_chunk = &basis_chunk - &normalized.slice(s![start..end, ..]).dot(&regression);
        let weighted = match weights {
            Some(ws) => {
                let mut scaled = residual_chunk.clone();
                for (mut row, &weight) in scaled
                    .axis_iter_mut(Axis(0))
                    .zip(ws.slice(s![start..end]).iter())
                {
                    row *= weight;
                }
                scaled
            }
            None => residual_chunk.clone(),
        };
        residual_gram += &fast_atb(&residual_chunk, &weighted);
    }
    // The streamed accumulation is symmetric in exact arithmetic; make it so in
    // floating point before the eigensolver is asked to assume it.
    for i in 0..p {
        for j in (i + 1)..p {
            let averaged = 0.5 * (residual_gram[[i, j]] + residual_gram[[j, i]]);
            residual_gram[[i, j]] = averaged;
            residual_gram[[j, i]] = averaged;
        }
    }
    let coefficient_transform = positive_spectral_frame_from_gram(&residual_gram)?;

    // Restate the correction against the RAW constraint columns: with
    // `Ĉ = C·diag(1/‖c_j‖)`, `Ĉ·B̂·T = C·(diag(1/‖c_j‖)·B̂·T)`.
    let mut row_space_correction = regression.dot(&coefficient_transform);
    for (row, norm) in column_norms.iter().enumerate() {
        let scale = if *norm > 0.0 && norm.is_finite() {
            1.0 / norm
        } else {
            0.0
        };
        for col in 0..row_space_correction.ncols() {
            row_space_correction[[row, col]] *= scale;
        }
    }
    Ok(ParametricResidualization {
        coefficient_transform,
        row_space_correction,
    })
}

pub(crate) fn orthogonality_transform_for_design(
    design: &DesignMatrix,
    constraint_matrix: ArrayView2<'_, f64>,
    weights: Option<ArrayView1<'_, f64>>,
) -> Result<Array2<f64>, BasisError> {
    let k = design.ncols();
    if k == 0 {
        return Err(BasisError::InsufficientColumnsForConstraint { found: 0 });
    }
    let q = constraint_matrix.ncols();
    if q == 0 {
        return Ok(Array2::eye(k));
    }
    // Scale every constraint column to unit (weighted) L2 norm before forming the
    // design/constraint cross `M = Bᵀ W C`. The downstream rank detection
    // (`rrqr_nullspace_basis`) decides HOW MANY parametric directions the smooth
    // genuinely spans by testing the pivoted magnitudes of `M` against an
    // essentially absolute floor `α·ε·max(k,q)` (the `max(|R₀₀|, 1)` reference
    // clamps to 1 whenever the cross is sub-unit). With a RAW constraint column
    // that floor is scale-wrong: the all-ones intercept has norm √n, so `M`
    // carries a √n factor while the tolerance is referenced to 1. For a
    // kernel/radial smooth whose realized design is already (numerically)
    // orthogonal to the constant, `‖Bᵀ1‖` is pure floating-point roundoff
    // (~ε·‖B‖·√n); the √n inflation lands it right at the floor, so a rigid
    // rotation of the covariates — which only perturbs that roundoff — flips the
    // detected rank between 0 and 1. A spurious rank 1 then removes an ARBITRARY
    // real smooth direction (the pivot of a noise vector), and the fitted
    // surface, its EDF, and the REML-selected λ all drift under rotation
    // (gam#1818). Measuring the design's overlap with UNIT constraint directions
    // turns the test into a genuine rotation-invariant cosine: a real overlap is
    // O(1) and always detected, while roundoff-level overlap stays consistently
    // below the floor (rank 0). Column scaling of `C` leaves `null(Mᵀ)` — hence
    // the constrained-design span and the emitted transform — unchanged wherever
    // the rank is unchanged; it only removes the roundoff-driven rank flip.
    let normalized_constraint = unit_normalize_constraint_columns(constraint_matrix, weights);
    let (constraint_cross, gram) =
        design_cross_and_gram(design, normalized_constraint.view(), weights)?;
    orthogonality_transform_from_cross_and_gram(&constraint_cross, &gram)
}

/// Scale each column of a constraint block to unit L2 norm under the inner
/// product used to form the identifiability cross — the `weights`-weighted
/// product when `Some`, the plain product otherwise. A column that is already
/// numerically zero (norm 0 or non-finite) is left untouched: its cross entries
/// are zero regardless, so it contributes no rank. The returned owned copy is
/// used only to build the cross; the emitted transform and the realized
/// constrained design are unaffected (column scaling of `C` preserves
/// `null(Mᵀ)`).
fn unit_normalize_constraint_columns(
    constraint_matrix: ArrayView2<'_, f64>,
    weights: Option<ArrayView1<'_, f64>>,
) -> Array2<f64> {
    let mut c = constraint_matrix.to_owned();
    let (n, q) = c.dim();
    for col in 0..q {
        let mut norm_sq = 0.0_f64;
        for row in 0..n {
            let v = c[[row, col]];
            let w = weights.map_or(1.0, |ws| ws[row]);
            norm_sq += w * v * v;
        }
        let norm = norm_sq.sqrt();
        if norm > 0.0 && norm.is_finite() {
            let inv = 1.0 / norm;
            for row in 0..n {
                c[[row, col]] *= inv;
            }
        }
    }
    c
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

    /// A design whose span CONTAINS the constant keeps its constraint block
    /// verbatim — the shipped transform is right for it and must not move.
    #[test]
    fn a_span_that_contains_the_constant_keeps_the_whole_constraint_block() {
        let n = 40usize;
        let mut basis = Array2::<f64>::zeros((n, 3));
        for i in 0..n {
            let x = i as f64 / (n as f64 - 1.0);
            basis[[i, 0]] = 1.0;
            basis[[i, 1]] = x;
            basis[[i, 2]] = x * x;
        }
        let intercept = Array2::<f64>::ones((n, 1));
        let contained =
            contained_constraint_directions(&dense(basis), intercept.view(), None).expect("test");
        assert_eq!(
            contained.dim(),
            (n, 1),
            "the constant IS in this span, so the whole block is contained"
        );
        assert!(
            contained.iter().all(|&v| (v - 1.0).abs() < 1e-14),
            "an all-contained block must come back verbatim, not rotated"
        );
    }

    /// A design that merely CORRELATES with the constant contributes nothing to
    /// residualize against — deleting a coefficient direction there removes a
    /// function the parametric block does not carry.
    #[test]
    fn a_span_that_only_correlates_with_the_constant_contains_nothing() {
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
        let contained =
            contained_constraint_directions(&dense(basis.clone()), intercept.view(), None)
                .expect("test");
        assert_eq!(
            contained.ncols(),
            0,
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

    /// A block with one contained direction and one merely-correlated one keeps
    /// exactly the contained one, and it comes back orthogonal to nothing in
    /// particular — only its span matters downstream.
    #[test]
    fn a_mixed_block_keeps_exactly_the_contained_direction() {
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
        let contained =
            contained_constraint_directions(&dense(basis), block.view(), None).expect("test");
        assert_eq!(
            contained.ncols(),
            1,
            "one of the two block directions is in the span and the other is not"
        );
        // The kept direction must BE the constant, up to scale and sign.
        let column = contained.column(0).to_owned();
        let first = column[0];
        assert!(
            first.abs() > 1e-8,
            "the kept direction must be non-degenerate"
        );
        assert!(
            column.iter().all(|&v| (v / first - 1.0).abs() < 1e-8),
            "the kept direction must be the constant, got {column:?}"
        );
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
        let plan =
            parametric_residualization_for_design(&dense(basis.clone()), intercept.view(), None)
                .expect("test");
        assert_eq!(
            plan.coefficient_transform.ncols(),
            2,
            "a non-contained constraint costs no coefficient direction"
        );
        assert_eq!(plan.row_space_correction.dim(), (1, 2));
        let realized =
            basis.dot(&plan.coefficient_transform) - intercept.dot(&plan.row_space_correction);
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
            orthogonality_transform_for_design(&dense(basis.clone()), intercept.view(), None)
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
        let plan =
            parametric_residualization_for_design(&dense(basis.clone()), intercept.view(), None)
                .expect("test");
        assert_eq!(
            plan.coefficient_transform.ncols(),
            2,
            "the constant IS in this span, so the rank test drops exactly one direction"
        );
        let realized =
            basis.dot(&plan.coefficient_transform) - intercept.dot(&plan.row_space_correction);
        let deletion =
            orthogonality_transform_for_design(&dense(basis.clone()), intercept.view(), None)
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
        // And the correction is genuinely inert here: with the constant in the
        // span, the spectral frame already produced a block orthogonal to it.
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

        let residualized =
            parametric_residualization_for_design(&dense(basis.clone()), intercept.view(), None)
                .expect("residualize")
                .coefficient_transform;
        let deleted =
            orthogonality_transform_for_design(&dense(basis.clone()), intercept.view(), None)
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

#[cfg(test)]
mod rounding_band_tests {
    use super::*;

    /// `H·diag(eigenvalues)·Hᵀ` with the Householder reflection
    /// `H = I − 2vvᵀ/(vᵀv)`, `v = (1, …, 1)`, so every entry mixes every eigenvalue.
    fn mixed_gram(eigenvalues: &[f64]) -> Array2<f64> {
        let n = eigenvalues.len();
        let householder =
            Array2::<f64>::eye(n) - &Array2::<f64>::from_elem((n, n), 2.0 / n as f64);
        let diagonal = Array2::from_diag(&ndarray::arr1(eigenvalues));
        householder.dot(&diagonal).dot(&householder.t())
    }

    fn max_abs_difference(left: &Array2<f64>, right: &Array2<f64>) -> f64 {
        left.iter()
            .zip(right.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max)
    }

    /// The periodic Matérn trial at ψ = 5.577 (MSI job 608882) refused a tension
    /// Gram whose largest eigenvalue was ≈1.8e-12 over a −5.585e-16 residual. A
    /// residual inside the Gram's assembly band is rounding: it is clamped, and
    /// only the positive spectrum enters the factor. The spectrum-relative cutoff
    /// refuses the same Gram.
    #[test]
    fn a_negative_residual_inside_the_assembly_band_is_clamped_not_refused() {
        let gram = mixed_gram(&[1.8e-12, 4.0e-13, -5.6e-16]);
        let assembly_magnitude = 1.0;
        let band = ConstructiveQuadratic::gram_rounding_band(&gram, assembly_magnitude);
        assert!(band > 5.6e-16, "assembly band {band:e} must cover the residual");
        let (quadratic, scale) = ConstructiveQuadratic::unit_frobenius_from_gram_within_rounding_band(
            &gram,
            assembly_magnitude,
            "clamp pin",
        )
        .expect("a residual inside the assembly band is clamped, not refused");
        assert_eq!(quadratic.factor().nrows(), 2, "only the positive spectrum enters the factor");
        let expected_scale = (1.8e-12_f64.powi(2) + 4.0e-13_f64.powi(2)).sqrt();
        assert!(
            (scale - expected_scale).abs() <= 1e-6 * expected_scale,
            "normalization scale {scale:e} must be the clamped Gram's Frobenius norm {expected_scale:e}"
        );
        assert!(
            ConstructiveQuadratic::try_from_dense_psd(gram, "relative cutoff contrast").is_err(),
            "the spectrum-relative cutoff refuses the same rounding residual"
        );
    }

    #[test]
    fn a_negative_eigenvalue_beyond_the_band_is_refused() {
        let gram = mixed_gram(&[1.8e-12, 4.0e-13, -5.6e-16]);
        let refused = ConstructiveQuadratic::unit_frobenius_from_gram_within_rounding_band(
            &gram,
            0.0,
            "refusal pin",
        );
        assert!(
            matches!(refused, Err(BasisError::IndefinitePenalty { .. })),
            "without an assembly magnitude the residual lies beyond the entrywise band"
        );
    }

    /// The criterion jump the rule removes: a positive eigenvalue crossing the old
    /// relative cutoff `dim·1e-10·max|ev|` changed the dense block's rank between
    /// two nearby Grams. Under the rounding band the block moves by the size of the
    /// perturbation, never by a dropped rank-one piece. `try_from_dense_psd` reads
    /// the eigensolver's own band `dim·ε·max|ev|` since `0f72c1e70e` (#2901), so it
    /// keeps both eigenvalues too: neither route has a cutoff between the two Grams.
    #[test]
    fn the_block_is_continuous_across_the_old_relative_cutoff() {
        let below = mixed_gram(&[1.0, 1.9e-10]);
        let above = mixed_gram(&[1.0, 2.1e-10]);
        for (gram, label) in [(&below, "below"), (&above, "above")] {
            assert_eq!(
                ConstructiveQuadratic::try_from_dense_psd(gram.clone(), label)
                    .expect(label)
                    .factor()
                    .nrows(),
                2,
                "{label} the old cutoff, the eigensolver's band keeps the small eigenvalue"
            );
        }
        let (below_quadratic, _) =
            ConstructiveQuadratic::unit_frobenius_from_gram_within_rounding_band(&below, 0.0, "below")
                .expect("below");
        let (above_quadratic, _) =
            ConstructiveQuadratic::unit_frobenius_from_gram_within_rounding_band(&above, 0.0, "above")
                .expect("above");
        assert_eq!(below_quadratic.factor().nrows(), 2);
        assert_eq!(above_quadratic.factor().nrows(), 2);
        let gap = max_abs_difference(below_quadratic.dense(), above_quadratic.dense());
        assert!(
            gap < 1e-10,
            "the normalized blocks must differ by the perturbation, got {gap:e}"
        );
    }

    #[test]
    fn the_block_is_normalized_to_unit_frobenius_with_its_scale() {
        let gram = Array2::from_diag(&ndarray::arr1(&[3.0, 4.0]));
        let (quadratic, scale) =
            ConstructiveQuadratic::unit_frobenius_from_gram_within_rounding_band(&gram, 0.0, "scale pin")
                .expect("a PSD Gram is accepted");
        assert!((scale - 5.0).abs() < 1e-12, "scale {scale} must be ‖S‖_F = 5");
        let frobenius = quadratic.dense().iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!((frobenius - 1.0).abs() < 1e-12, "normalized block has ‖S‖_F = {frobenius}");
    }
}
