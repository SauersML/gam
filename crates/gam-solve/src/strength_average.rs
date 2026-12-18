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
//! penalty restrains has `a' = 0`.
//!
//! # The prior
//! Every number of degrees of freedom that the term can have is equally likely. The density of `d`
//! is then the slope of those degrees of freedom, `Σ 2d·(WᵀGW)_ii/(a_i d² + θ_i)²`, and it has no
//! scale to choose.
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

use crate::estimate::reml::reml_outer_engine::positive_eigenvalue_threshold;
use crate::estimate::smooth_floor_dp;
use crate::line_average::{Line, LineError, LinePoint, average_over_line};
use crate::model_types::{SmoothingCorrectionMethod, SmoothingFactors};
use faer::Side;
use gam_linalg::faer_ndarray::{
    FaerCholesky, FaerEigh, FaerQr, FaerSvd, fast_ab, fast_abt, fast_ata, fast_atb, householder_r,
    inverse_of_upper, rrqr_nullspace_basis,
};
use gam_linalg::roundoff::accumulation_growth;
use gam_terms::basis::coupled_coefficients;
use gam_terms::construction::CanonicalPenalty;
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
    /// `B`.
    spread: Array2<f64>,
}

impl AveragedCorrection {
    /// `R` with `R·Rᵀ` the averaged covariance, from `Z` with `Z·Zᵀ = H⁻¹`.
    ///
    /// That covariance is `noise·(H + M·Mᵀ)⁻¹ + B·Bᵀ`, and the first part is
    /// `noise·Z(1 + ZᵀM·MᵀZ)⁻¹Zᵀ`. No difference is left in it, so the root keeps the digits that
    /// `φ̂H⁻¹` and `matrix` lose when they are added.
    pub fn covariance_root(&self, inverse_root: &Array2<f64>) -> Array2<f64> {
        root_of_the_law(inverse_root, self.noise, &self.narrowing, &self.spread)
    }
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
    /// The same law about the coefficients: how far they are from its mean belongs to `B`.
    fn about_the_coefficients(self) -> Self {
        let away = self.shift.view().insert_axis(Axis(1));
        let spread = ndarray::concatenate![Axis(1), self.spread, away];
        Self { shift: Array1::zeros(self.shift.len()), spread, ..self }
    }

    /// A root of the covariance about its mean, from a `Z` with `Z·Zᵀ = H⁻¹`, and that mean less the
    /// coefficients.
    pub(crate) fn root_and_shift(self, inverse_root: &Array2<f64>) -> (Array2<f64>, Array1<f64>) {
        let root = root_of_the_law(inverse_root, self.noise, &self.narrowing, &self.spread);
        (root, self.shift)
    }

    /// The averaged covariance as `hessian` and factors, for a fit without `H⁻¹`. Behind `walls` the
    /// directions move along the free space alone, and the Hessian takes those moves to its own `M`.
    pub(crate) fn factors(self, hessian: &Array2<f64>, walls: Option<&Walls>) -> SmoothingFactors {
        let narrowing = match walls {
            Some(_) => fast_ab(hessian, &self.narrowed),
            None => self.narrowing,
        };
        SmoothingFactors {
            noise: self.noise / self.at_fit,
            narrowing: no_wider_than_high(narrowing),
            spread: no_wider_than_high(self.spread),
        }
    }

    /// What it adds to the covariance as a matrix, from a `Z` with `Z·Zᵀ = H⁻¹`.
    fn correction(
        self,
        inverse_root: &Array2<f64>,
        walls: Option<&Walls>,
    ) -> Result<AveragedCorrection, String> {
        let Self { method, noise, at_fit, narrowing, spread, .. } = self;
        let mut matrix = fast_ata(&spread.t());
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
        Ok(AveragedCorrection { matrix, method, noise, narrowing, spread })
    }
}

/// `R`, no wider than it is high, with `R·Rᵀ = A·Aᵀ + B·Bᵀ`.
pub(crate) fn root_of_the_sum(a: Array2<f64>, b: &Array2<f64>) -> Array2<f64> {
    householder_r(stacked(a.t(), b.t())).reversed_axes()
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

fn column_squares(matrix: &Array2<f64>) -> Array1<f64> {
    (matrix * matrix).sum_axis(Axis(0))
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
    /// `slopes` is the `J = ∂β̂/∂ln λ` of that correction, with either sign. The coefficients are
    /// reported at their mode, so the average's distance from it belongs to their variance.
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
        self.averaged_law(rho_covariance, slopes, walls)?
            .map(|law| law.correction(inverse_root, walls))
            .transpose()
    }

    /// [`Self::averaged_correction`] for a fit whose `H⁻¹` is too large to form.
    pub(crate) fn averaged_law(
        &self,
        rho_covariance: &Array2<f64>,
        slopes: &Array2<f64>,
        walls: Option<&Walls>,
    ) -> Result<Option<AveragedLaw>, String> {
        let mut searched = self.penalties.iter().take(rho_covariance.nrows());
        if walls.is_some_and(|walls| searched.all(|penalty| walls.act_on(penalty))) {
            return Ok(None);
        }
        self.averages(rho_covariance.nrows(), walls, None)
            .and_then(|averages| self.combined(averages, rho_covariance, slopes))
            .map(|law| Some(law.about_the_coefficients()))
            .map_err(|error| error.to_string())
    }

    /// The average over each of the first `searched` strengths, the others where they are.
    ///
    /// The prior counts degrees of freedom of data with the curvature `information`, and with that of
    /// the likelihood where there is none. A curved likelihood has less curvature the farther a weak
    /// penalty lets the curve go, and a prior that follows it down has its mass wherever the fit is.
    pub(crate) fn averages(
        &self,
        searched: usize,
        walls: Option<&Walls>,
        information: Option<&Array2<f64>>,
    ) -> Result<Vec<Option<StrengthAverage>>, LineError<String>> {
        let average = |(index, penalty): (usize, &CanonicalPenalty)| {
            if walls.is_some_and(|walls| walls.act_on(penalty)) {
                return Ok(None);
            }
            self.averaged_over(index, walls, information)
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
        let mut first_order = 0;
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
        let method = SmoothingCorrectionMethod::AveragedOverStrengths { rho_dimension: searched, first_order };
        Ok(AveragedLaw { method, noise, at_fit, narrowing, narrowed, spread, shift })
    }

    /// The average over the strength of penalty `index`. `None` where it doesn't exist: the data
    /// say nothing about the coefficients that it restrains, or the likelihood is curved the wrong
    /// way along one of them, and without the penalty the quadratic has no mode.
    fn averaged_over(
        &self,
        index: usize,
        walls: Option<&Walls>,
        information: Option<&Array2<f64>>,
    ) -> Result<Option<StrengthAverage>, LineError<String>> {
        let reference = balance(&self.penalties[index], information.unwrap_or(self.gram));
        if !(reference.is_finite() && reference > 0.0) {
            return Ok(None);
        }
        let Some(seen) = self.seen(index, self.gram, reference, walls)? else {
            return Ok(None);
        };
        let counted = match information {
            Some(information) => self.seen(index, information, reference, walls)?,
            None => None,
        };
        if information.is_some() && counted.is_none() {
            return Ok(None);
        }
        self.averaged_along(index, reference, seen, counted).map(Some)
    }

    /// The directions of penalty `index` where the data have the curvature `gram`, from the Hessian
    /// `H₀` at the strength `reference`. `None` as for [`Self::averaged_over`].
    fn seen(
        &self,
        index: usize,
        gram: &Array2<f64>,
        reference: f64,
        walls: Option<&Walls>,
    ) -> Result<Option<Seen>, LineError<String>> {
        let penalty = &self.penalties[index];
        let block = penalty.col_range.clone();
        let p = gram.nrows();
        let mut hessian = gram.clone();
        for (other, penalty) in self.penalties.iter().enumerate() {
            let strength = if other == index { reference } else { self.strengths[other] };
            let columns = penalty.col_range.clone();
            hessian
                .slice_mut(s![columns.clone(), columns])
                .scaled_add(strength, &penalty.local);
        }
        let along = walls.map(|walls| fast_ab(&fast_atb(&walls.free, &hessian), &walls.free));
        let Ok(factor) = along.as_ref().unwrap_or(&hessian).cholesky(Side::Lower) else {
            return Ok(None);
        };
        let mut solved = Array2::<f64>::zeros((p, penalty.root.nrows()));
        solved.slice_mut(s![block.clone(), ..]).assign(&penalty.root.t());
        if let Some(walls) = walls {
            solved = fast_atb(&walls.free, &solved);
        }
        factor.solve_mat_in_place(&mut solved);
        drop(factor);
        if let Some(walls) = walls {
            solved = fast_ab(&walls.free, &solved);
        }
        let mut held = fast_ab(&penalty.root, &solved.slice(s![block, ..]));
        gam_linalg::matrix::symmetrize_in_place(&mut held);
        let (held, rotation) = held
            .eigh(Side::Lower)
            .map_err(|error| {
                LineError::Point(format!("the penalized directions have no spectrum: {error}"))
            })?;
        if held.iter().any(|&held| !(held > 0.0)) {
            return Ok(None);
        }
        let directions = fast_ab(&solved, &rotation);
        drop(solved);
        let forces = fast_atb(&penalty.root, &rotation);
        let mut pull = directions.t().dot(self.response);
        if let Some(Walls { mode, free, .. }) = walls {
            let held_at = mode - &free.dot(&free.t().dot(mode));
            pull -= &directions.t().dot(&hessian.dot(&held_at));
        }
        drop(hessian);

        // Zero where it is only its own rounding.
        let sizes = directions.mapv(f64::abs);
        let terms = (fast_ab(&gram.mapv(f64::abs), &sizes) * &sizes).sum_axis(Axis(0));
        let mut curvature = (fast_ab(gram, &directions) * &directions).sum_axis(Axis(0));
        curvature.zip_mut_with(&terms, |curvature, &terms| {
            if curvature.abs() <= accumulation_growth(p) * terms {
                *curvature = 0.0;
            }
        });
        if curvature.iter().any(|&curvature| curvature < 0.0) || !(curvature.sum() > 0.0) {
            return Ok(None);
        }
        let mut free = curvature.clone();
        for (other, penalty) in self.penalties.iter().enumerate().filter(|&(other, _)| other != index) {
            let part = fast_ab(&penalty.root, &directions.slice(s![penalty.col_range.clone(), ..]));
            free.scaled_add(self.strengths[other], &column_squares(&part));
        }
        free /= &held;
        Ok(Some(Seen { directions, forces, pull, curvature, own: Directions { held, free } }))
    }

    /// The average along the directions `seen`. The prior counts the degrees of freedom of `counted`,
    /// or of `seen` where there is none.
    fn averaged_along(
        &self,
        index: usize,
        reference: f64,
        seen: Seen,
        counted: Option<Seen>,
    ) -> Result<StrengthAverage, LineError<String>> {
        let Seen { directions, forces, pull, curvature, own } = seen;
        let (curvature, counted) = match &counted {
            Some(counted) => (&counted.curvature, &counted.own),
            None => (&curvature, &own),
        };
        let p = directions.nrows();
        let shared = self.shared_directions(index, reference).map_err(LineError::Point)?;

        // What the penalty adds to the deviance. As a sum of positive terms it falls with `d` in
        // every digit, also where the fit leaves no noise. Along a direction that nothing else sees,
        // the pull and `a` can both be rounding, and the square of the one over the other larger
        // than the deviance. With so small an `a` a term is the same up to `d² = θ/a`, which is far
        // beyond every place that counts, so it is left out.
        let rounding = accumulation_growth(p);
        let penalized = |denominators: &Array1<f64>| -> f64 {
            let terms = pull.iter().zip(&own.free).zip(denominators);
            terms
                .filter(|&((_, &free), _)| free > rounding)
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
            let excess = squared / (&own.held * &denominators);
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
            let density: f64 = curvature
                .iter()
                .zip(&counted.denominators(squared))
                .map(|(curvature, under)| 2.0 * d * curvature / (under * under))
                .sum();
            let volume = denominators.mapv(f64::ln).sum()
                - shared.denominators(squared).mapv(f64::ln).sum();
            LinePoint {
                cost: misfit + 0.5 * volume - density.ln(),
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
        Ok(StrengthAverage {
            log_strength: [centre, variance.sqrt()],
            shift: directions.dot(&average.mean),
            noise,
            directions,
            images: forces / (&own.held * &fitted),
            fitted,
            within,
            between: average.root_of_the_means(),
        })
    }

    /// The directions of penalty `index` that another penalty restrains too.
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
        if together.len() == 1 {
            return Ok(Directions { held: Array1::zeros(0), free: Array1::zeros(0) });
        }
        // Coefficients that no row of a root ties together have directions of their own, as the levels
        // of a group smooth do.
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
        // The roots are stacked and not the penalties added: a strength at its limit is larger than
        // the others by more than the digits of a sum.
        let mut spectra = Vec::new();
        for mut columns in coupled_coefficients(&tied) {
            columns.iter_mut().for_each(|column| *column += span.start);
            let mut stacked = Array2::<f64>::zeros((0, columns.len()));
            for &other in &together {
                let Some(penalty) = self.penalties[other].on_columns(&columns) else { continue };
                let strength = if other == index { reference } else { self.strengths[other] };
                let mut rows = Array2::<f64>::zeros((penalty.root.nrows(), columns.len()));
                rows.slice_mut(s![.., penalty.place]).assign(&(&penalty.root * strength.sqrt()));
                stacked.append(Axis(0), rows.view()).map_err(|error| error.to_string())?;
            }
            if stacked.is_empty() {
                continue;
            }
            let (_, lengths, vectors) = stacked
                .svd(false, true)
                .map_err(|error| format!("the penalties together have no spectrum: {error:?}"))?;
            let vectors = vectors.ok_or("the penalties together have no singular vectors")?;
            spectra.push((columns, lengths, vectors));
        }
        let lengths: Vec<f64> = spectra.iter().flat_map(|(_, lengths, _)| lengths.to_vec()).collect();
        let smallest = positive_eigenvalue_threshold(&lengths);
        let mut held = Vec::new();
        for (columns, lengths, vectors) in &spectra {
            let Some(own) = self.penalties[index].on_columns(columns) else { continue };
            let resolved: Vec<usize> = (0..lengths.len()).filter(|&at| lengths[at] > smallest).collect();
            let vectors = vectors.select(Axis(0), &resolved);
            let part = fast_abt(&own.root, &vectors.slice(s![.., own.place]))
                / &lengths.select(Axis(0), &resolved);
            let (values, _) = fast_ata(&part.t())
                .eigh(Side::Lower)
                .map_err(|error| format!("the shared directions have no spectrum: {error}"))?;
            held.extend(values);
        }
        let held = Array1::from_vec(held);
        let free = held.mapv(|held| {
            let free = 1.0 - reference * held;
            if free > accumulation_growth(span.len()) { free } else { 0.0 }
        });
        Ok(Directions { held, free })
    }
}

#[cfg(test)]
#[path = "strength_average_tests.rs"]
mod strength_average_tests;
