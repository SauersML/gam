//! The coefficients averaged over one smoothing parameter instead of read at its best value.
//!
//! Where the data hardly support a bend, the best strength `λ` of its penalty is infinite: the
//! curve is a straight line, and its interval treats the line as certain. The average over `λ`
//! keeps the bends that the data still allow, in the curve and in its interval.
//!
//! # Along the line
//! `S = RᵀR` is the penalty, `d = λ^(−1/2)`, and `d = 0` is the limit. The other strengths stay at
//! their optimum, and the likelihood is quadratic with Hessian `G` and `XᵀWz = Gβ̂ + ∂ℓ/∂β`, exactly
//! so for a Gaussian. With `H₀ = G + Σ_{j≠k} λ_j S_j + λ₀S` for any one finite `λ₀`, let
//! `RH₀⁻¹Rᵀ = UθUᵀ`, `W = H₀⁻¹RᵀU` and `γ = WᵀXᵀWz`, and let `aθ = θ − λ₀θ²` be the diagonal of
//! `Wᵀ(G + Σ_{j≠k} λ_j S_j)W`. Each direction adds
//! `e_i(d) = d²/(θ_i(a_i d² + θ_i))` to the limit:
//!
//! - the coefficients are `b(0) + W(e∘γ)`,
//! - `H(d)⁻¹ = H(0)⁻¹ + W·diag(e)·Wᵀ`,
//! - the penalized deviance is `D(∞) + Σ γ_i²/(a_i(a_i d² + θ_i))`,
//! - `ln|H(d)| − ln|S(d)|₊ = Σ ln(a_i d² + θ_i) − Σ ln(a'_i d² + θ'_i)` up to a constant, with `θ'`
//!   and `a'` the same numbers of the penalties alone.
//!
//! A direction that neither the data nor another penalty sees has `a = 0`. One that only this
//! penalty restrains has `a' = 0`. All of them are read off a root of `H⁻¹` at the fitted strengths
//! (`crate::penalty_directions`).
//!
//! # The prior
//! `√φ·d` is the standard deviation that the penalty gives a direction. It is half-Cauchy, with the
//! density `1/(1 + d²/m²)` and the median `m`, and `m` is where the term has half of the degrees of
//! freedom that the data can give it, `Σ d²·(WᵀGW)_ii/(θ_i(a_i d² + θ_i))`. So more than half is as
//! likely as less, and no scale is left to choose. Of a single coefficient the degrees of freedom have
//! the arcsine law: nearly none and nearly all are the likeliest. A prior under which every number of
//! them is equally likely has no density at the limit. In simulations its bands were narrower around a
//! weak bend, which they held less often, and wider around a strong one.
//!
//! # A direction that nothing else sees
//! Its `a` and `γ` are zero, so `e` grows like `d²` and nothing in the likelihood holds it. With `n`
//! directions that have an `a > 0` and `n'` with an `a' > 0`, the density of `d` falls like
//! `d^−(n − n' + 2)`, and `d²` has an average only for `n − n' ≥ 2`. What the levels of a factor share
//! beside an intercept is such a direction, and the average of its variance is infinite for two
//! levels. Its `E[φe]` is then replaced by `E[φ]` times the `e` at the average of `ln λ`, which exist. All
//! other directions have their average, and [`SmoothingCorrectionMethod`] counts the strength as
//! `unbounded`.
//!
//! # Several strengths
//! Each is averaged with the others at their optimum. What an average adds to the variance of a
//! direction is added for every strength. Where an average leaves less variance than the optimum,
//! the direction has the variance that a larger strength gives it, and it is these strengths that
//! add up. Their sum keeps the covariance positive definite, where a sum of the lost variances
//! would pass zero once four penalties restrain the same two directions. One strength alone has
//! exactly its average.
//!
//! # Constraints
//! A line knows no constraint. The strengths of constrained coefficients have no average: with a
//! weaker penalty the free fit would run further across the constraint, and that distance is no
//! uncertainty of the constrained fit, whose intervals could then miss their own estimate. The
//! rows that hold the mode stay where they are along the lines of the other strengths. `H⁻¹` is
//! `Z(ZᵀHZ)⁻¹Zᵀ` there, with `Z` the directions those rows leave free, and what they hold the
//! coefficients at is an offset.

use crate::estimate::smooth_floor_dp;
use crate::line_average::{Line, LineError, LinePoint, average_over_line};
use crate::model_types::{NormalLaw, SmoothingCorrectionMethod, SmoothingFactors};
use crate::penalty_directions::{PenaltyDirections, Whitened};
use faer::Side;
use gam_linalg::faer_ndarray::{
    FaerEigh, FaerQr, FaerSvd, fast_ab, fast_abt, fast_ata, fast_atb, householder_r,
    inverse_of_upper, rrqr_nullspace_basis,
};
use gam_linalg::roundoff::accumulation_growth;
use gam_terms::basis::coupled_coefficients;
use gam_terms::construction::{CanonicalPenalty, PenaltyOnColumns, balanced_penalty_structural_rank};
use ndarray::{Array1, Array2, ArrayView2, Axis, ShapeBuilder, s};

/// The largest error of an averaged mean, in its standard deviations, and of a variance, relative.
const RESOLUTION: f64 = 1e-4;

/// The noise variance `φ` in the coefficients' law `N(β̂, φH⁻¹)`.
#[derive(Clone, Copy, Debug)]
pub enum NoiseVariance {
    Known(f64),
    /// `estimate` at the fit, whose penalized deviance is `deviance`, and in proportion to that
    /// deviance at every other strength. `degrees` of freedom belong to it, and `floor` is the
    /// scale of its rounding.
    Profiled { estimate: f64, deviance: f64, degrees: f64, floor: f64 },
}

impl NoiseVariance {
    fn at_the_fit(self) -> f64 {
        match self {
            Self::Known(noise) => noise,
            Self::Profiled { estimate, .. } => estimate,
        }
    }
}

/// A fit at its optimum, with a likelihood that is quadratic in the coefficients. `gram` and
/// `response` are `G` and `XᵀWz`, both without the factor `1/φ`. Penalties of fixed strength come
/// after all others.
pub struct QuadraticFit<'a> {
    pub gram: &'a Array2<f64>,
    /// How many rows `gram` is a sum over.
    pub rows: usize,
    pub response: &'a Array1<f64>,
    pub penalties: &'a [CanonicalPenalty],
    pub strengths: &'a Array1<f64>,
    pub noise: NoiseVariance,
}

/// What the average over every strength makes of the covariance `φ̂H⁻¹`.
pub struct AveragedCorrection {
    /// What it adds. The variance along some directions falls, so this can be indefinite.
    pub matrix: Array2<f64>,
    pub method: SmoothingCorrectionMethod,
    noise: f64,
    /// `M`, one column for each direction that lost variance.
    narrowing: Array2<f64>,
    /// `B`, about the average's own mean.
    spread: Array2<f64>,
    /// That mean less the coefficients.
    shift: Array1<f64>,
}

impl AveragedCorrection {
    /// `R` with `R·Rᵀ` the averaged covariance, from `Z` with `Z·Zᵀ = H⁻¹`.
    ///
    /// That covariance is `noise·(H + M·Mᵀ)⁻¹ + B·Bᵀ`, and the first part is
    /// `noise·Z(1 + ZᵀM·MᵀZ)⁻¹Zᵀ`. No difference is left in it, so the root keeps the digits that
    /// `φ̂H⁻¹` and `matrix` lose when they are added.
    pub fn covariance_root(&self, inverse_root: &Array2<f64>) -> Array2<f64> {
        let spread = beside(&self.spread, &self.shift);
        root_of_the_law(inverse_root, self.noise, &self.narrowing, &spread)
    }

    /// The same about the average's own mean, and that mean less the coefficients.
    pub(crate) fn root_and_shift(&self, inverse_root: &Array2<f64>) -> (Array2<f64>, Array1<f64>) {
        let root = root_of_the_law(inverse_root, self.noise, &self.narrowing, &self.spread);
        (root, self.shift.clone())
    }

    /// The average as a law of the coefficients, with `spread·spreadᵀ` more covariance.
    pub fn law(&self, inverse_root: &Array2<f64>, spread: &Array2<f64>) -> NormalLaw {
        let (root, shift) = self.root_and_shift(inverse_root);
        NormalLaw { shift: Some(shift), root: Some(root_of_the_sum(root, spread)) }
    }

    /// Its mean less the coefficients.
    pub fn shift(&self) -> &Array1<f64> {
        &self.shift
    }
}

/// The spread about the coefficients of a law with this one about its mean, `shift` from them.
fn beside(spread: &Array2<f64>, shift: &Array1<f64>) -> Array2<f64> {
    ndarray::concatenate![Axis(1), *spread, shift.view().insert_axis(Axis(1))]
}

/// `R` with `R·Rᵀ = noise·(H + M·Mᵀ)⁻¹ + B·Bᵀ`, from `Z` with `Z·Zᵀ = H⁻¹`.
fn root_of_the_law(
    inverse_root: &Array2<f64>,
    noise: f64,
    narrowing: &Array2<f64>,
    spread: &Array2<f64>,
) -> Array2<f64> {
    let narrowed = narrowed_root(inverse_root, &fast_atb(narrowing, inverse_root));
    root_of_the_sum(narrowed * noise.sqrt(), spread)
}

/// `R·(1 + SᵀS)^(−1/2)` up to a rotation: with `R = Z`, `Z·Zᵀ = H⁻¹` and `S = MᵀZ` a root of
/// `(H + M·Mᵀ)⁻¹`.
pub(crate) fn narrowed_root(root: &Array2<f64>, seen: &Array2<f64>) -> Array2<f64> {
    if seen.is_empty() {
        return root.clone();
    }
    let grown = householder_r(stacked(Array2::eye(root.ncols()).view(), seen.view()));
    fast_ab(root, &inverse_of_upper(&grown))
}

/// What the average over every strength makes of the law `N(β̂, φ̂H⁻¹)`, without `H⁻¹` itself.
pub(crate) struct AveragedLaw {
    pub(crate) method: SmoothingCorrectionMethod,
    noise: f64,
    at_fit: f64,
    /// `M`: where directions are narrowed, the Hessian grows by `M·Mᵀ`.
    narrowing: Array2<f64>,
    /// `H⁻¹·M`, along the directions that the constraints leave free.
    narrowed: Array2<f64>,
    /// `B`.
    spread: Array2<f64>,
    /// Its mean less the coefficients.
    shift: Array1<f64>,
}

impl AveragedLaw {
    /// A root of the covariance about its mean, from a `Z` with `Z·Zᵀ = H⁻¹`, and that mean less the
    /// coefficients.
    pub(crate) fn root_and_shift(self, inverse_root: &Array2<f64>) -> (Array2<f64>, Array1<f64>) {
        let root = root_of_the_law(inverse_root, self.noise, &self.narrowing, &self.spread);
        (root, self.shift)
    }

    /// The averaged covariance about the coefficients as `hessian` and factors, for a fit without
    /// `H⁻¹`. Behind `walls` the
    /// directions move along the free space alone, and the Hessian takes those moves to its own `M`.
    pub(crate) fn factors(self, hessian: &Array2<f64>, walls: Option<&Walls>) -> SmoothingFactors {
        let narrowing = match walls {
            Some(_) => fast_ab(hessian, &self.narrowed),
            None => self.narrowing,
        };
        SmoothingFactors {
            noise: self.noise / self.at_fit,
            narrowing: no_wider_than_high(narrowing),
            spread: no_wider_than_high(beside(&self.spread, &self.shift)),
        }
    }

    /// What it adds to the covariance as a matrix, from a `Z` with `Z·Zᵀ = H⁻¹`.
    fn correction(
        self,
        inverse_root: &Array2<f64>,
        walls: Option<&Walls>,
    ) -> Result<AveragedCorrection, String> {
        let Self { method, noise, at_fit, narrowing, spread, shift, .. } = self;
        let mut matrix = fast_ata(&beside(&spread, &shift).t());
        matrix.scaled_add(noise - at_fit, &fast_ata(&inverse_root.t()));
        if narrowing.ncols() > 0 {
            // `H⁻¹ − (H + M·Mᵀ)⁻¹ = Z·S(1 + SᵀS)⁻¹Sᵀ·Zᵀ` with `S = ZᵀM`, as a square. The directions of
            // several penalties depend on each other, and `1 + MᵀH⁻¹M` as a sum loses its 1.
            let root = match walls {
                Some(walls) => walls.root_along(inverse_root)?,
                None => inverse_root.clone(),
            };
            let seen = fast_atb(&root, &narrowing);
            let grown = householder_r(stacked(Array2::eye(narrowing.ncols()).view(), seen.view()));
            let lost = fast_ab(&root, &fast_ab(&seen, &inverse_of_upper(&grown)));
            matrix.scaled_add(-noise, &fast_ata(&lost.t()));
        }
        gam_linalg::matrix::symmetrize_in_place(&mut matrix);
        Ok(AveragedCorrection { matrix, method, noise, narrowing, spread, shift })
    }
}

/// `R`, no wider than it is high, with `R·Rᵀ = A·Aᵀ + B·Bᵀ`.
pub(crate) fn root_of_the_sum(a: Array2<f64>, b: &Array2<f64>) -> Array2<f64> {
    householder_r(stacked(a.t(), b.t())).reversed_axes()
}

/// `R` with `R·Rᵀ = covariance`. A negative variance along an axis counts as zero.
pub(crate) fn root_of(covariance: &Array2<f64>) -> Result<Array2<f64>, String> {
    let (variances, axes) = covariance
        .eigh(Side::Lower)
        .map_err(|error| format!("the root of a covariance: {error}"))?;
    Ok(axes * variances.mapv(|variance| variance.max(0.0).sqrt()))
}

/// A matrix with the same product with its transpose, and with no more columns than rows.
fn no_wider_than_high(part: Array2<f64>) -> Array2<f64> {
    if part.ncols() <= part.nrows() {
        return part;
    }
    let nothing = Array2::zeros((part.nrows(), 0));
    root_of_the_sum(part, &nothing)
}

/// The rows of `upper` above those of `lower`, stored by columns.
fn stacked(upper: ArrayView2<'_, f64>, lower: ArrayView2<'_, f64>) -> Array2<f64> {
    let above = upper.nrows();
    let mut rows = Array2::zeros((above + lower.nrows(), upper.ncols()).f());
    rows.slice_mut(s![..above, ..]).assign(&upper);
    rows.slice_mut(s![above.., ..]).assign(&lower);
    rows
}

/// What the average over one strength makes of the law `N(β̂, φ̂H⁻¹)`: its mean is `β̂ + shift` and its
/// covariance `noise·H⁻¹ + W·(diag(within − noise·fitted) + between·betweenᵀ)·Wᵀ`.
pub(crate) struct StrengthAverage {
    /// The average of `ln λ` and its standard deviation.
    log_strength: [f64; 2],
    shift: Array1<f64>,
    noise: f64,
    /// `W`, with `WᵀHW = diag(1/fitted)`.
    directions: Array2<f64>,
    /// `HW` on the columns of the penalty. It is zero on all others.
    images: Array2<f64>,
    /// `e` at the optimum.
    fitted: Array1<f64>,
    /// The average of `φe`.
    within: Array1<f64>,
    /// A root of the covariance of the averaged fits' own coefficients.
    between: Array2<f64>,
    /// Whether the average of `φe` is infinite along a direction that nothing else sees. There, `within` is
    /// `noise` times the `e` at the average of `ln λ`.
    unbounded: bool,
}

impl StrengthAverage {
    /// `within − noise·fitted`, of either sign.
    fn change(&self) -> Array1<f64> {
        &self.within - &(&self.fitted * self.noise)
    }
}

/// `θ` and `a` of the directions of one penalty. A direction that nothing else sees has `a = 0`.
struct Directions {
    held: Array1<f64>,
    free: Array1<f64>,
}

impl Directions {
    /// `a_i d² + θ_i`.
    fn denominators(&self, squared: f64) -> Array1<f64> {
        &self.free * squared + &self.held
    }

    /// Raises each `a` to the one that has its place, in order of size, among the `shared` directions. What
    /// else sees the directions only adds to what other penalties do there, so no `a` is smaller than that.
    /// Where all others are weak, rounding hides it, and with fewer `a > 0` than `a' > 0` the density of
    /// `d` would not fall.
    fn raise_to(&mut self, shared: &Directions) {
        let by_size = |free: &Array1<f64>| {
            let mut places: Vec<usize> = (0..free.len()).collect();
            places.sort_by(|&one, &other| free[other].total_cmp(&free[one]));
            places
        };
        for (at, other) in by_size(&self.free).into_iter().zip(by_size(&shared.free)) {
            self.free[at] = self.free[at].max(shared.free[other]);
        }
    }

    /// The `d²` at which the directions have half of the degrees of freedom that data with this
    /// `curvature` along them can give them. Direction `i` has `w_i·d²/(d² + r_i)`, with `r = θ/a` and
    /// `w = (WᵀGW)_ii/(aθ)`. Where `a` is zero, the data see nothing.
    fn half_used(&self, curvature: &Array1<f64>) -> f64 {
        let seen: Vec<(f64, f64)> = curvature
            .iter()
            .zip(self.free.iter().zip(&self.held))
            .filter(|&(_, (&free, _))| free > 0.0)
            .map(|(curvature, (free, held))| (curvature / (free * held), (held / free).ln()))
            .collect();
        let half = 0.5 * seen.iter().map(|(all, _)| all).sum::<f64>();
        // It rises with `d²`, and is below half of it all before the first `r_i` and above behind the last.
        let mut low = seen.iter().map(|&(_, place)| place).fold(f64::INFINITY, f64::min);
        let mut high = seen.iter().map(|&(_, place)| place).fold(f64::NEG_INFINITY, f64::max);
        while high - low > RESOLUTION * RESOLUTION {
            let middle = 0.5 * (low + high);
            let used: f64 = seen.iter().map(|(all, place)| all / (1.0 + (place - middle).exp())).sum();
            *if used < half { &mut low } else { &mut high } = middle;
        }
        (0.5 * (low + high)).exp()
    }
}

/// The directions of one penalty and the curvature of the data along them.
struct Seen {
    /// `W`.
    directions: Array2<f64>,
    /// `RᵀU`.
    forces: Array2<f64>,
    /// `Wᵀr` for the response `r`, less what coefficients held at a wall take of it.
    pull: Array1<f64>,
    /// The diagonal of `WᵀGW`.
    curvature: Array1<f64>,
    own: Directions,
}

/// Constraints within reach of a fit's posterior.
pub struct Walls {
    /// The constrained mode.
    pub mode: Array1<f64>,
    /// Whether a constraint acts on each coefficient.
    pub constrained: Vec<bool>,
    /// `Z`, orthonormal, and the identity on the coefficients without a constraint.
    pub free: Array2<f64>,
}

impl Walls {
    fn act_on(&self, penalty: &CanonicalPenalty) -> bool {
        self.constrained[penalty.col_range.clone()].contains(&true)
    }

    /// `Y` with `Y·Yᵀ` the inverse of `H` along the free directions, from `Z` with `Z·Zᵀ = H⁻¹`.
    fn root_along(&self, inverse_root: &Array2<f64>) -> Result<Array2<f64>, String> {
        if self.free.ncols() == self.free.nrows() {
            return Ok(inverse_root.clone());
        }
        let (held, _) = rrqr_nullspace_basis(&self.free).map_err(|error| error.to_string())?;
        let (moves, _) = inverse_root.t().dot(&held).qr().map_err(|error| error.to_string())?;
        Ok(inverse_root - &inverse_root.dot(&moves).dot(&moves.t()))
    }
}

/// The strength at which a penalty is as large as the curvature `gram` on its coefficients.
fn balance(penalty: &CanonicalPenalty, gram: &Array2<f64>) -> f64 {
    let data: f64 = penalty.col_range.clone().map(|column| gram[[column, column]]).sum();
    data / penalty.root.iter().map(|entry| entry * entry).sum::<f64>()
}

impl QuadraticFit<'_> {
    /// What the uncertainty of the strengths adds to the covariance `φ̂H⁻¹`, with `φ̂ > 0`.
    /// `inverse_root` is a `Z` with `Z·Zᵀ = H⁻¹`, and `V_ρ = rho_covariance` is the covariance of
    /// `ln λ`, zero for a strength at its limit. A strength behind its last row is fixed and has no average.
    ///
    /// A strength without an average keeps its part of the first-order correction `J·V_ρ·Jᵀ`, where
    /// `slopes` is the `J = ∂β̂/∂ln λ` of that correction, with either sign. It is a covariance about the
    /// coefficients, so the distance of the average's mean from them belongs to it.
    ///
    /// Its method says how many strengths have no average. `None` where the `walls` leave no strength to
    /// average over. An average that misses its precision is an error.
    pub fn averaged_correction(
        &self,
        inverse_root: &Array2<f64>,
        rho_covariance: &Array2<f64>,
        slopes: &Array2<f64>,
        walls: Option<&Walls>,
    ) -> Result<Option<AveragedCorrection>, String> {
        self.averaged_law(inverse_root, rho_covariance, slopes, walls)?
            .map(|law| law.correction(inverse_root, walls))
            .transpose()
    }

    /// [`Self::averaged_correction`] as factors beside the Hessian, for a fit that forms no covariance.
    pub(crate) fn averaged_law(
        &self,
        inverse_root: &Array2<f64>,
        rho_covariance: &Array2<f64>,
        slopes: &Array2<f64>,
        walls: Option<&Walls>,
    ) -> Result<Option<AveragedLaw>, String> {
        let mut searched = self.penalties.iter().take(rho_covariance.nrows());
        if walls.is_some_and(|walls| searched.all(|penalty| walls.act_on(penalty))) {
            return Ok(None);
        }
        self.averages(inverse_root, rho_covariance.nrows(), walls, None)
            .and_then(|averages| self.combined(averages, rho_covariance, slopes))
            .map(Some)
            .map_err(|error| error.to_string())
    }

    fn whitened(&self, inverse_root: &Array2<f64>, walls: Option<&Walls>) -> Result<Whitened<'_>, String> {
        let root = match walls {
            Some(walls) => walls.root_along(inverse_root)?,
            None => inverse_root.clone(),
        };
        let Self { gram, rows, penalties, strengths, .. } = *self;
        Ok(Whitened { gram, rows, penalties, strengths, root })
    }

    /// The force on the coefficients at the place where the `walls` hold them, or at zero.
    fn force(&self, walls: Option<&Walls>) -> Array1<f64> {
        let mut force = self.response.clone();
        if let Some(Walls { mode, free, .. }) = walls {
            let place = mode - &free.dot(&free.t().dot(mode));
            force -= &self.gram.dot(&place);
            for (penalty, &strength) in self.penalties.iter().zip(self.strengths) {
                let columns = penalty.col_range.clone();
                let held = penalty.root.dot(&place.slice(s![columns.clone()]));
                force.slice_mut(s![columns]).scaled_add(-strength, &penalty.root.t().dot(&held));
            }
        }
        force
    }

    /// The average over each of the first `searched` strengths, the others where they are.
    /// `inverse_root` is a `Z` with `Z·Zᵀ = H⁻¹`.
    ///
    /// The prior's median is read off data with the curvature `information`, and with that of the
    /// likelihood where there is none. A curved likelihood has less curvature the farther a weak penalty
    /// lets the curve go, and a prior that follows it down has its mass wherever the fit is.
    pub(crate) fn averages(
        &self,
        inverse_root: &Array2<f64>,
        searched: usize,
        walls: Option<&Walls>,
        information: Option<&Array2<f64>>,
    ) -> Result<Vec<Option<StrengthAverage>>, LineError<String>> {
        let fit = self.whitened(inverse_root, walls).map_err(LineError::Point)?;
        let counted = information.map(|information| fit.beside(information)).transpose();
        let counted = counted.map_err(LineError::Point)?;
        let average = |(index, penalty): (usize, &CanonicalPenalty)| {
            if walls.is_some_and(|walls| walls.act_on(penalty)) {
                return Ok(None);
            }
            self.averaged_over(index, &fit, counted.as_ref(), walls)
        };
        self.penalties.iter().enumerate().take(searched).map(average).collect()
    }

    /// The averages of all `ln λ`, and how far the farthest is from its `ln λ` here, in standard
    /// deviations.
    ///
    /// Where the likelihood gives a strength no average, the prior alone says where it is: penalty and
    /// `information` are as large as each other. A strength that `information` doesn't see stays.
    pub(crate) fn centres(
        &self,
        averages: &[Option<StrengthAverage>],
        information: &Array2<f64>,
    ) -> (Array1<f64>, f64) {
        let mut centres = self.strengths.mapv(f64::ln);
        let mut farthest = 0.0_f64;
        for (index, average) in averages.iter().enumerate() {
            let [centre, deviation] = match average {
                Some(average) => average.log_strength,
                None => [balance(&self.penalties[index], information).ln(), 1.0],
            };
            if centre.is_finite() {
                farthest = farthest.max((centre - centres[index]).abs() / deviation);
                centres[index] = centre;
            }
        }
        (centres, farthest)
    }

    /// The law that the `averages` together make of `N(β̂, φ̂H⁻¹)`.
    pub(crate) fn combined(
        &self,
        averages: Vec<Option<StrengthAverage>>,
        rho_covariance: &Array2<f64>,
        slopes: &Array2<f64>,
    ) -> Result<AveragedLaw, LineError<String>> {
        let refused = |error: ndarray::ShapeError| LineError::Point(error.to_string());
        let p = self.gram.nrows();
        let at_fit = self.noise.at_the_fit();
        let mut noise = at_fit;
        let mut spread = Array2::<f64>::zeros((p, 0));
        let mut shift = Array1::<f64>::zeros(p);
        let searched = rho_covariance.nrows();
        let mut slopes = slopes.slice(s![.., ..searched]).to_owned();
        let (mut first_order, mut unbounded) = (0, 0);
        let mut narrowing = Array2::<f64>::zeros((p, 0));
        let mut narrowed = Array2::<f64>::zeros((p, 0));
        for (index, average) in averages.into_iter().enumerate() {
            let penalty = &self.penalties[index];
            let columns = penalty.col_range.clone();
            let Some(average) = average else {
                // A penalty without rows restrains nothing and lacks nothing.
                first_order += usize::from(penalty.root.nrows() > 0);
                continue;
            };
            slopes.column_mut(index).fill(0.0);
            unbounded += usize::from(average.unbounded);
            let change = average.change();
            let gained = Array2::from_diag(&change.mapv(|change| change.max(0.0).sqrt()));
            let added = householder_r(stacked(average.between.t(), gained.view()));
            spread
                .append(Axis(1), fast_abt(&average.directions, &added).view())
                .map_err(refused)?;
            for (direction, change) in change.into_iter().enumerate().filter(|&(_, change)| change < 0.0) {
                // The part of the variance that is lost, over the part that is left.
                let loss = -change / average.within[direction];
                let scale = (loss * average.fitted[direction]).sqrt();
                let mut image = Array1::<f64>::zeros(p);
                image
                    .slice_mut(s![columns.clone()])
                    .scaled_add(scale, &average.images.column(direction));
                narrowing.push_column(image.view()).map_err(refused)?;
                let solution = &average.directions.column(direction) * scale;
                narrowed.push_column(solution.view()).map_err(refused)?;
            }
            noise *= average.noise / at_fit;
            shift += &average.shift;
        }
        if searched > 0 {
            let (variances, axes) = rho_covariance.eigh(Side::Lower).map_err(|error| {
                LineError::Point(format!("the strengths' covariance has no spectrum: {error}"))
            })?;
            let axes = axes * &variances.mapv(|variance| variance.max(0.0).sqrt());
            spread.append(Axis(1), slopes.dot(&axes).view()).map_err(refused)?;
        }
        let rho_dimension = searched;
        let method =
            SmoothingCorrectionMethod::AveragedOverStrengths { rho_dimension, first_order, unbounded };
        Ok(AveragedLaw { method, noise, at_fit, narrowing, narrowed, spread, shift })
    }

    /// The average over the strength of penalty `index`, from the parts of the `fit` and, for the prior,
    /// from those with the curvature that is `counted`. `None` where it doesn't exist: the data say
    /// nothing about the coefficients that it restrains, or the likelihood is curved the wrong way
    /// along one of them, and without the penalty the quadratic has no mode.
    fn averaged_over(
        &self,
        index: usize,
        fit: &Whitened<'_>,
        counted: Option<&Whitened<'_>>,
        walls: Option<&Walls>,
    ) -> Result<Option<StrengthAverage>, LineError<String>> {
        let reference = balance(&self.penalties[index], counted.unwrap_or(fit).gram);
        if !(reference.is_finite() && reference > 0.0) {
            return Ok(None);
        }
        let seen = |by: &Whitened<'_>| self.seen(index, by, reference, walls).map_err(LineError::Point);
        let Some(own) = seen(fit)? else {
            return Ok(None);
        };
        let counted = counted.map(seen).transpose()?;
        if matches!(counted, Some(None)) {
            return Ok(None);
        }
        self.averaged_along(index, reference, own, counted.flatten()).map(Some)
    }

    /// The directions of penalty `index` in the `fit`, scaled for the Hessian `H₀` at the strength
    /// `reference`. `None` as for [`Self::averaged_over`].
    fn seen(
        &self,
        index: usize,
        fit: &Whitened<'_>,
        reference: f64,
        walls: Option<&Walls>,
    ) -> Result<Option<Seen>, String> {
        let Some(found) = fit.directions(index)? else {
            return Ok(None);
        };
        let PenaltyDirections { coefficients, turn, own, others, data } = found;
        if data.iter().any(|&data| data < 0.0) || !(data.sum() > 0.0) {
            return Ok(None);
        }
        let pull = coefficients.t().dot(&self.force(walls));
        let strength = self.strengths[index];
        // What is left at `reference` of a curvature that is one at the fit.
        let moved = &others + &(&own * (reference / strength));
        let held = &own / &moved / strength;
        let lengths = (own / strength).mapv(f64::sqrt) / &moved;
        let mut pull = pull * &lengths;
        let mut free = others / &moved;
        // Along a direction that nothing else sees, the pull and `a` are both rounding. The mean moves
        // by the pull times `d²`, and without an `a` nothing stops it. A real `a` this small cannot be
        // told from the rounding of the sums over the rows.
        let rounding = accumulation_growth(coefficients.nrows());
        for (free, pull) in free.iter_mut().zip(&mut pull).filter(|(free, _)| **free <= rounding) {
            (*free, *pull) = (0.0, 0.0);
        }
        Ok(Some(Seen {
            directions: coefficients * &lengths,
            forces: fast_atb(&self.penalties[index].root, &turn),
            pull,
            curvature: data * &lengths * &lengths,
            own: Directions { held, free },
        }))
    }

    /// The average along the directions `seen`. The prior's median is that of `counted`, or of `seen`
    /// where there is none.
    fn averaged_along(
        &self,
        index: usize,
        reference: f64,
        seen: Seen,
        counted: Option<Seen>,
    ) -> Result<StrengthAverage, LineError<String>> {
        let Seen { directions, forces, pull, curvature, mut own } = seen;
        let half = match &counted {
            Some(counted) => counted.own.half_used(&counted.curvature),
            None => own.half_used(&curvature),
        };
        let shared = self.shared_directions(index, reference).map_err(LineError::Point)?;
        own.raise_to(&shared);
        let restrained = own.free.iter().filter(|&&free| free > 0.0).count();
        let finite = restrained >= shared.free.len() + 2;
        let unbounded: Vec<usize> =
            (0..own.free.len()).filter(|&at| !finite && own.free[at] == 0.0).collect();

        // What the penalty adds to the deviance. As a sum of positive terms it falls with `d` in
        // every digit, also where the fit leaves no noise.
        let penalized = |denominators: &Array1<f64>| -> f64 {
            let terms = pull.iter().zip(&own.free).zip(denominators);
            terms
                .filter(|&((_, &free), _)| free > 0.0)
                .map(|((pull, free), under)| pull * pull / (free * under))
                .sum()
        };
        let fit_squared = self.strengths[index].recip();
        let fit_denominators = own.denominators(fit_squared);
        let fitted = fit_squared / (&own.held * &fit_denominators);
        let at_fit = penalized(&fit_denominators);
        let point = |d: f64| {
            let squared = d * d;
            let denominators = own.denominators(squared);
            let mut excess = squared / (&own.held * &denominators);
            unbounded.iter().for_each(|&at| excess[at] = 0.0);
            // The distance from the fit. In a fit without noise the coefficients are so many
            // standard deviations from zero that the difference of two of them is all rounding.
            let moved = (squared - fit_squared) / (&denominators * &fit_denominators);
            let penalized = penalized(&denominators);
            let (misfit, noise) = match self.noise {
                NoiseVariance::Known(noise) => (penalized / (2.0 * noise), noise),
                NoiseVariance::Profiled { estimate, deviance, degrees, floor } => {
                    let unpenalized = (deviance - at_fit).max(0.0);
                    let [here, there] = [penalized, at_fit]
                        .map(|penalized| smooth_floor_dp(unpenalized + penalized, floor).0);
                    (0.5 * degrees * here.ln(), estimate * here / there)
                }
            };
            let volume = denominators.mapv(f64::ln).sum()
                - shared.denominators(squared).mapv(f64::ln).sum();
            LinePoint {
                cost: misfit + 0.5 * volume + (squared / half).ln_1p(),
                mean: moved * &pull,
                variance: excess * noise,
                carried: noise,
            }
        };
        let line = Line::Half { scale: reference.sqrt().recip() };
        let average = average_over_line(line, RESOLUTION, |d, _| Ok(point(d)))?;

        let noise: f64 = average.nodes.iter().map(|node| node.weight * node.point.carried).sum();
        let mut within = Array1::<f64>::zeros(fitted.len());
        for node in &average.nodes {
            within.scaled_add(node.weight, &node.point.variance);
        }
        let logs = || average.nodes.iter().map(|node| (node.weight, -2.0 * node.place.ln()));
        let centre: f64 = logs().map(|(weight, log)| weight * log).sum();
        let variance: f64 = logs().map(|(weight, log)| weight * (log - centre).powi(2)).sum();
        unbounded.iter().for_each(|&at| within[at] = noise * (-centre).exp() / own.held[at].powi(2));
        Ok(StrengthAverage {
            log_strength: [centre, variance.sqrt()],
            shift: directions.dot(&average.mean),
            noise,
            directions,
            images: forces / (&own.held * &fitted),
            fitted,
            within,
            between: average.root_of_the_means(),
            unbounded: !unbounded.is_empty(),
        })
    }

    /// The directions of penalty `index` that other penalties restrain too. In `d`, the determinant of all
    /// penalties together goes like the product of `a·d² + θ` over them.
    ///
    /// The ranks of the penalties say how many there are, at any strengths. They are the combinations of
    /// this one's rows that vanish where all others do. With `μ` their squared lengths in the inverse of
    /// the others, `θ = μ/(1 + μλ₀)` and `a = 1/(1 + μλ₀)`, so no part is what another leaves.
    fn shared_directions(&self, index: usize, reference: f64) -> Result<Directions, String> {
        let mut span = self.penalties[index].col_range.clone();
        let mut together = vec![index];
        while let Some(next) = (0..self.penalties.len()).find(|other| {
            let columns = &self.penalties[*other].col_range;
            !together.contains(other) && columns.start < span.end && span.start < columns.end
        }) {
            let columns = &self.penalties[next].col_range;
            span = span.start.min(columns.start)..span.end.max(columns.end);
            together.push(next);
        }
        let mut lengths = Vec::new();
        if together.len() > 1 {
            // Coefficients that no row of a root ties together have directions of their own, as the
            // levels of a group smooth do.
            let mut tied = Array2::<f64>::zeros((span.len(), span.len()));
            for penalty in together.iter().map(|&other| &self.penalties[other]) {
                let before = penalty.col_range.start - span.start;
                for row in penalty.root.rows() {
                    let mut acting = (0..row.len()).filter(|&column| row[column] != 0.0);
                    if let Some(first) = acting.next() {
                        acting.for_each(|other| tied[[before + other, before + first]] = 1.0);
                    }
                }
            }
            for mut columns in coupled_coefficients(&tied) {
                columns.iter_mut().for_each(|column| *column += span.start);
                let Some(own) = self.penalties[index].on_columns(&columns) else { continue };
                let others: Vec<(f64, PenaltyOnColumns<'_>)> = together[1..]
                    .iter()
                    .filter_map(|&other| Some((self.strengths[other], self.penalties[other].on_columns(&columns)?)))
                    .collect();
                lengths.extend(lengths_in_the_inverse(&own, &others, columns.len())?);
            }
        }
        let own = Array1::from_vec(lengths);
        let whole = 1.0 + &own * reference;
        Ok(Directions { held: own / &whole, free: whole.recip() })
    }
}

/// The squared lengths, in the inverse of the `others` at their strengths, of the combinations of the rows
/// of `own` that vanish where all others do.
fn lengths_in_the_inverse<'a>(
    own: &PenaltyOnColumns<'a>,
    others: &[(f64, PenaltyOnColumns<'a>)],
    columns: usize,
) -> Result<Vec<f64>, String> {
    let rank = |penalties: &[&PenaltyOnColumns<'a>]| {
        let matrices = penalties.iter().map(|penalty| (penalty.local.view(), penalty.place.clone()));
        balanced_penalty_structural_rank(matrices, columns).map_err(|error| error.to_string())
    };
    let beside: Vec<&PenaltyOnColumns<'a>> = others.iter().map(|(_, other)| other).collect();
    let restrained = rank(&beside)?;
    let shared = (rank(&[own])? + restrained)
        .checked_sub(rank(&[&[own], &beside[..]].concat())?)
        .ok_or("two penalties together have a larger rank than both apart")?;
    if shared == 0 {
        return Ok(Vec::new());
    }
    let stacked = |scale: &dyn Fn(f64, &PenaltyOnColumns<'a>) -> f64| -> Result<Array2<f64>, String> {
        let mut rows = Array2::<f64>::zeros((0, columns));
        for (strength, other) in others {
            let mut more = Array2::<f64>::zeros((other.root.nrows(), columns));
            more.slice_mut(s![.., other.place.clone()]).assign(&(&other.root * scale(*strength, other)));
            rows.append(Axis(0), more.view()).map_err(|error| error.to_string())?;
        }
        Ok(rows)
    };
    let vectors = |matrix: &Array2<f64>, left: bool| {
        let (u, _, vt) = matrix.svd(left, !left).map_err(|error| format!("no spectrum: {error:?}"))?;
        if left { u } else { vt }.ok_or_else(|| "no singular vectors".to_string())
    };
    // What the others restrain, whatever their strengths are.
    let even = stacked(&|_, other| other.root.iter().map(|value| value * value).sum::<f64>().sqrt().recip())?;
    let range = vectors(&even, false)?.slice_move(s![..restrained, ..]).reversed_axes();
    let mut rows = Array2::<f64>::zeros((own.root.nrows(), columns));
    rows.slice_mut(s![.., own.place.clone()]).assign(&own.root);
    let within = fast_ab(&rows, &range);
    let turn = vectors(&(rows - fast_abt(&within, &range)), true)?;
    let within = fast_atb(&turn.slice(s![.., turn.ncols() - shared..]), &within);
    let upper = householder_r(fast_ab(&stacked(&|strength, _| strength.sqrt())?, &range));
    let (_, lengths, _) = fast_ab(&within, &inverse_of_upper(&upper))
        .svd(false, false)
        .map_err(|error| format!("the shared directions have no spectrum: {error:?}"))?;
    Ok(lengths.iter().map(|length| length * length).collect())
}

#[cfg(test)]
#[path = "strength_average_tests.rs"]
mod strength_average_tests;
