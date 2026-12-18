//! The normalizer of the constrained Laplace posterior, `L = ½ ln|M| + C`, as one quantity in
//! the natural parameters of its constraint sites (gam#2765).
//!
//! # What it is
//!
//! [`super`] defines the posterior of a shape- or box-constrained fit: to Laplace order
//! `N(β_unc, M⁻¹)` truncated to `{β : Aβ ≥ b}`, with `β_unc = β̂ − M⁻¹g`, `g = ∇F(β̂)` the KKT
//! gradient `A_actᵀμ` and `M` the precision the criterion prices. A REML/LAML criterion needs
//! that law's normalizer:
//!
//! ```text
//! −ln ∫_{Aβ≥b} e^{−F} ≈ F(β̂) + ½ln|M| − (p/2)ln 2π + C,
//! C = −½gᵀM⁻¹g − ln P(u ≥ 0),   u ~ N(Aβ̂ − b − AM⁻¹g, AM⁻¹Aᵀ).
//! ```
//!
//! No active set enters, so `L` is continuous where a row leaves or joins the face: its
//! multiplier and its slack pass through zero together. `½ln|ZᵀMZ|` on the face
//! `Z = null(A_act)` is an integral over a space whose dimension changes there, and jumps by the
//! row's `½ln` of normal curvature.
//!
//! # Why not through `M⁻¹`
//!
//! Take a row active with multiplier `μ > 0`, and let `σ` be `M`'s curvature along the row's
//! normal given the face (the Schur complement of `M` onto `t = aᵀδ`). As `σ → 0⁺`,
//! `½ln|M| → −∞` and `C → +∞`, while their sum tends to `ln μ + ½ln 2π`. At `σ < 0` a
//! pseudo-inverse drops the direction from both pieces, and the sum loses `ln μ`, a jump of
//! about 5 over Δρ ≈ 3e-3 on the #3006 link-wiggle fits. The quantity itself is not singular
//! there: its normal factor `∫₀^∞ e^{−μt − σt²/2} dt` is smooth in `σ` through zero
//! ([`gam_math::gaussian_reciprocal::half_line_gaussian_log_jet`]).
//!
//! # What is priced
//!
//! `P(u ≥ 0)` has no closed form beyond two rows. It is estimated by expectation propagation on
//! the rows' indicators (Cunningham, Hennig and Lacoste-Julien, 2011): deterministic, smooth in
//! its inputs, and exact for one row and for rows whose normals are `M⁻¹`-orthogonal. The Gaussian
//! part is in the coefficient space's natural parameters. The sites are `(τ̃, ν̃)` over
//! `u = Aβ − b`, the posterior precision is `Λ = M + AᵀT̃A`, and `h = −g + Aᵀ(ν̃ − T̃d)` at the
//! mode's slack `d = Aβ̂ − b`. With `δ̄ = Λ⁻¹h`,
//!
//! ```text
//! L = ½ln|M| + C = ½ln|Λ| − ½hᵀδ̄ − Σ_i (ν̃_i d_i − ½τ̃_i d_i²) − Σ_i ln c_i,
//! ```
//!
//! where `c_i` is the normalizer that gives site `i`'s Gaussian the tilted mass of its cavity.
//! - **No `M⁻¹`.** Nothing forms `M⁻¹`, `W` or `ln|M|`. An active site's precision is about `μ²`,
//!   so `Λ` is positive definite where `M`'s curvature along the binding rows' normals stays above
//!   `−μ²`.
//! - **Curvature past the continuation.** A multiplier alone makes a strict minimum of a mode with
//!   any curvature along its normals. Where that curvature is too negative for the half-line's
//!   expansion to say anything, `M` is priced with the curvature's size
//!   ([`super::normal_lift`]), and everything here reads that precision as `M`.
//! - **Continuation.** A cavity with non-positive precision along its normal reads its tilted
//!   moments off the principal-value continuation of the half-line integral, which is exact for
//!   one row on either side of `σ = 0`.
//! - **The fold.** A continued tilted variance that is not positive is refused by name
//!   ([`ConeLaplaceRefusal::Fold`]). The starting cavities are far from one, since no curvature along
//!   the binding normals is priced below `−0.09` of the multipliers' own; on the way to the fixed
//!   point the sites may go negative and a cavity can still reach it.
//!
//! # Where EP starts
//!
//! A row at zero slack carries a KKT multiplier `μ_i` in `g = A_actᵀμ`. Its site starts at the
//! boundary limit: an exponential law of rate `μ_i` against a flat cavity, `(τ̃, ν̃) = (μ_i², 2μ_i)`.
//! Every other site starts at zero. The start only selects where EP begins. Its fixed point, and so
//! `L`, does not depend on it.
//!
//! # Which rows
//!
//! A row enters when the posterior puts more than `f64::EPSILON` of its mass outside the row's
//! half-space. A row beyond that horizon moves `L` by at most `ε`.
//! It is judged on the posterior, since `M` may be indefinite and has no prior marginal:
//! - first on the posterior of the starting sites;
//! - then again on the converged posterior, until no excluded row is inside the horizon.
//!
//! Of rows with one normal only the one with the largest bound enters: its half-space lies inside those
//! of the others, and EP would count the truncation of each. A family that declares its cone over the
//! data rows repeats a row for every tie.
//!
//! # Derivatives
//!
//! At the EP fixed point `L` is stationary in the sites. So its derivative along an outer coordinate
//! is the fixed-site derivative of the Gaussian part:
//!
//! ```text
//! dL/dθ = ½tr(Λ⁻¹Ṁ) + δ̄ᵀġ + ½δ̄ᵀṀδ̄ − (ν̃ − T̃ū)ᵀAβ̂̇,    ū = Aδ̄ + d.
//! ```
//!
//! - **The trace term** is the log-determinant trace a criterion takes on `Λ`, which is `M` with
//!   the rows that [`ConeLaplace::added_rows`] returns. [`ConeLaplace::first_order`] returns the
//!   rest, the derivative of the share `L − ½ln|Λ|`.
//! - **The Hessian** is not stationary in the sites. The sites move along the linearized fixed
//!   point, a `2q × 2q` system in the posterior of `u`, `(Σ_u, ū) = (AΛ⁻¹Aᵀ, Aδ̄ + d)`.
//! - **What [`ConeLaplace::second_order`] returns** is everything in `d²L` except the fixed-site
//!   log-determinant Hessian `½tr(Λ⁻¹M̈) − ½tr(Λ⁻¹Ṁ_lΛ⁻¹Ṁ_k)`. That includes the sites' motion
//!   through the trace term.
//!
//! # Rows that move (gam#3171)
//!
//! A family's inequality rows can depend on an outer coordinate: the transformation-normal
//! monotonicity rows are built on the covariate design, which moves with its length scale. Along
//! such a coordinate `A` and `b` move too, so `Λ̇ = Ṁ + ȦᵀT̃A + AᵀT̃Ȧ` and the slack moves by
//! `ḋ = Aβ̂̇ + Ȧβ̂ − ḃ`. The fixed-site derivative becomes
//!
//! ```text
//! dL/dθ = ½tr(Λ⁻¹Ṁ) + tr(T̃ȦR) + δ̄ᵀġ + ½δ̄ᵀṀδ̄ − (ν̃ − T̃ū)ᵀe,    e = Aβ̂̇ + Ȧ(β̂ + δ̄) − ḃ,
//! ```
//!
//! still with no site term, because each `ln c_i` is stationary in its own cavity at the fixed
//! point. `tr(T̃ȦR) = ½tr(Λ⁻¹(ȦᵀT̃A + AᵀT̃Ȧ))` is the share of the log-determinant trace that a
//! criterion taking `½tr(Λ⁻¹Ṁ)` on its own precision drift does not see, so the first order
//! returns it. The second order returns every term of `½tr(Λ⁻¹Λ̈) − ½tr(Λ⁻¹Λ̇_lΛ⁻¹Λ̇_k)` that is not
//! the criterion's `Ṁ` part, and the sites move under the row motion of `Σ_u = AΛ⁻¹Aᵀ`,
//! `Σ̇_u = ȦR + RᵀȦᵀ − RᵀΛ̇R`.
//!
//! `L` depends on each row only through its half-space, so it is unchanged by a positive
//! rescaling of any row with its bound, at every `θ`. The term holds its rows at unit scale at the
//! mode it was evaluated on. It therefore takes the caller's row rates `(ȧ_i, ḃ_i)` at the caller's
//! scale and divides them by that row's norm there, a constant rescaling that leaves `L` unchanged.

use super::normal_lift::{BindingFace, ConvergedSites, LiftedPosterior, NormalLift, NormalLiftRate, RaisedPrecision};
use crate::estimate::reml::reml_outer_engine::SignedRows;
use faer::Side;
use gam_linalg::faer_ndarray::{
    FaerArrayView, FaerCholesky, FaerLu, array1_to_col_matmut, array2_to_matmut, fast_ab, fast_abt,
    fast_atb, fast_xt_diag_x,
};
use gam_linalg::matrix::symmetrize;
use gam_math::gaussian_reciprocal::half_line_gaussian_log_jet;
use gam_math::probability::standard_normal_quantile;
use gam_math::roundoff::accumulation_growth;
use ndarray::linalg::general_mat_mul;
use ndarray::{Array1, Array2, Axis, s};
use std::ops::Range;

/// Sites an EP sweep moves between two updates of a group's part of `Λ⁻¹`. The sites of a block
/// still read each other's moves; the block only turns the work per site into matrix products.
const SWEEP_BLOCK: usize = 32;

/// Neighbouring constraint rows, over the coefficients that some of them read.
#[derive(Clone, Debug)]
struct RowGroup {
    rows: Range<usize>,
    /// The coefficients, ascending.
    support: Vec<usize>,
    reads: Array2<f64>,
}

impl RowGroup {
    /// The part of a `p × p` matrix that these rows read.
    fn part(&self, matrix: &Array2<f64>) -> Array2<f64> {
        matrix.select(Axis(0), &self.support).select(Axis(1), &self.support)
    }

    /// Those of `pairs` that lie in the support: the place among `pairs`, and both places here.
    fn pairs(&self, pairs: &[(usize, usize)]) -> Vec<(usize, usize, usize)> {
        let place = |coefficient: usize| self.support.binary_search(&coefficient).ok();
        let own = |(index, &(a, c)): (usize, &(usize, usize))| Some((index, place(a)?, place(c)?));
        pairs.iter().enumerate().filter_map(own).collect()
    }
}

/// Constraint rows, with the groups that a product over all of them goes through.
///
/// A row of a transformation-normal monotonicity system reads 13 of 156 coefficients, and there are
/// thousands of them. What a site reads off `Λ⁻¹` and adds to `Λ` lies in those 13.
#[derive(Clone, Debug)]
struct ConstraintRows {
    matrix: Array2<f64>,
    groups: Vec<RowGroup>,
}

impl std::ops::Deref for ConstraintRows {
    type Target = Array2<f64>;

    fn deref(&self) -> &Array2<f64> {
        &self.matrix
    }
}

impl ConstraintRows {
    /// Rows that read the same coefficients are one group where they follow each other, as
    /// [`distinct_unit_rows`] puts them. Neighbouring groups are joined while a sweep inside them,
    /// `rows × support²`, costs less than taking its moves over into `Λ⁻¹`, `p² × support`.
    fn new(matrix: Array2<f64>) -> Self {
        let p = matrix.ncols();
        let mut alike: Vec<(Range<usize>, Vec<usize>)> = Vec::new();
        for (i, row) in matrix.rows().into_iter().enumerate() {
            let support: Vec<usize> = (0..p).filter(|&a| row[a] != 0.0).collect();
            match alike.last_mut() {
                Some((rows, before)) if *before == support => rows.end = i + 1,
                _ => alike.push((i..i + 1, support)),
            }
        }
        let mut joined: Vec<(Range<usize>, Vec<usize>)> = Vec::new();
        for (rows, support) in alike {
            if let Some((before, held)) = joined.last_mut() {
                let both: std::collections::BTreeSet<usize> = held.iter().chain(&support).copied().collect();
                if (rows.end - before.start) * both.len() <= p * p {
                    before.end = rows.end;
                    *held = both.into_iter().collect();
                    continue;
                }
            }
            joined.push((rows, support));
        }
        let groups = joined
            .into_iter()
            .map(|(rows, support)| RowGroup {
                reads: matrix.slice(s![rows.clone(), ..]).select(Axis(1), &support),
                rows,
                support,
            })
            .collect();
        Self { matrix, groups }
    }

    /// `Aᵀdiag(weights)A`, exactly symmetric.
    fn gram(&self, weights: &Array1<f64>) -> Array2<f64> {
        let mut gram = Array2::zeros((self.ncols(), self.ncols()));
        for group in &self.groups {
            let own = fast_xt_diag_x(&group.reads, &weights.slice(s![group.rows.clone()]));
            for ((i, j), value) in own.indexed_iter() {
                gram[[group.support[i], group.support[j]]] += value;
            }
        }
        gram
    }

    /// `a_iᵀΛ⁻¹a_i` of every row.
    fn variances(&self, inverse: &Array2<f64>) -> Array1<f64> {
        let mut variances = Array1::zeros(self.nrows());
        for group in &self.groups {
            let read = fast_ab(&group.reads, &group.part(inverse)) * &group.reads;
            variances.slice_mut(s![group.rows.clone()]).assign(&read.sum_axis(Axis(1)));
        }
        variances
    }

    /// `Λ⁻¹Aᵀ`, `p × q`.
    fn solves(&self, inverse: &Array2<f64>) -> Array2<f64> {
        let mut solves = Array2::zeros((self.ncols(), self.nrows()));
        for group in &self.groups {
            let own = fast_abt(&inverse.select(Axis(1), &group.support), &group.reads);
            solves.slice_mut(s![.., group.rows.clone()]).assign(&own);
        }
        solves
    }
}

/// The continued tilted variance changes sign at `τ_c = −CONTINUED_VARIANCE_ZERO·ν_c²`. With
/// `z = |ν_c|/√(2|τ_c|)` the continued mass is `√(2/|τ_c|)` times Dawson's function of `z`, and the
/// second derivative of its logarithm vanishes at `z = 1.751946`, where this is `1/(2z²)`.
const CONTINUED_VARIANCE_ZERO: f64 = 0.162903;

/// Why the constrained Laplace term could not be formed at a trial point.
#[derive(Clone, Debug)]
pub enum ConeLaplaceRefusal {
    /// An input (a row, bound, coefficient, gradient or precision) was not finite.
    NonFinite { what: &'static str },
    /// The inputs disagree in dimension.
    Dimension { reason: String },
    /// `Λ = M + AᵀT̃A` is not positive definite at these sites: the mode is not a strict minimum
    /// on the cone at Laplace order.
    NotPositiveDefinite { sweep: usize },
    /// A site's cavity has no decay along its row's normal: non-positive precision with a shift
    /// that does not pull toward the boundary.
    NotIntegrable { row: usize, cavity_precision: f64, cavity_shift: f64, sweep: usize },
    /// The continued tilted variance of a site is not positive: the constrained mode's fold.
    ///
    /// It carries the cavity that produced it. The variance is negative below
    /// `τ_c = −0.162903ν_c²` (`CONTINUED_VARIANCE_ZERO`), so a cavity near that boundary returns a
    /// small negative number, and only the cavity says whether it is past the fold or unresolved
    /// from zero. At `τ_c > 0` the variance is a genuine one, and a non-positive value is a
    /// degeneracy (gam#4571).
    Fold {
        row: usize,
        variance: f64,
        cavity_precision: f64,
        cavity_shift: f64,
        /// `τ̃_i` and `Σ_ii`, the two operands the cavity precision is the difference of.
        site_precision: f64,
        posterior_variance: f64,
        /// `(max L_ii / min L_ii)²` of `Λ`'s Cholesky, a LOWER bound on `κ₂(Λ)` and so on the band
        /// the product `τ̃_i·Σ_ii` is read against. One-sided in the direction that matters: a
        /// product within `condition_floor·ε` of 1 means the cavity's sign is the subtraction's
        /// FOR CERTAIN, which is the reading that makes this refusal a defect. A product outside
        /// it is NOT thereby genuine, because a lower bound cannot establish the converse
        /// (gam#4571).
        condition_floor: f64,
        sweep: usize,
    },
    /// EP's damped update stopped moving the sites before they settled to their rounding.
    NotContracting { sweeps: usize, fraction: f64, step: f64 },
    /// A system EP's derivatives solve is singular.
    Singular { reason: String },
    /// The producer of the constraint system's ψ motion could not serve it (gam#3171). It is a
    /// refusal of the DERIVATIVE, not of the value: the term itself priced.
    RowMotion { reason: String },
}

impl std::fmt::Display for ConeLaplaceRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NonFinite { what } => {
                write!(f, "constrained Laplace term: non-finite {what} (gam#2765)")
            }
            Self::Dimension { reason } => write!(f, "constrained Laplace term: {reason} (gam#2765)"),
            Self::NotPositiveDefinite { sweep } => write!(
                f,
                "constrained Laplace term: M + AᵀT̃A is not positive definite at sweep {sweep}; the \
                 mode is not a strict minimum on the cone at Laplace order (gam#2765)"
            ),
            Self::NotIntegrable { row, cavity_precision, cavity_shift, sweep } => write!(
                f,
                "constrained Laplace term: row {row}'s cavity has precision {cavity_precision:e} and \
                 shift {cavity_shift:e} at sweep {sweep}, so its half-line has no decay (gam#2765)"
            ),
            Self::Fold {
                row,
                variance,
                cavity_precision,
                cavity_shift,
                site_precision,
                posterior_variance,
                condition_floor,
                sweep,
            } => write!(
                f,
                "constrained Laplace term: row {row}'s continued tilted variance is {variance:e} at \
                 sweep {sweep}, from a cavity with precision {cavity_precision:e} and shift \
                 {cavity_shift:e} against the continuation's boundary {:e}; that precision is \
                 1/Sigma_ii - tau_i with tau_i={site_precision:e}, Sigma_ii={posterior_variance:e} \
                 and tau_i*Sigma_ii={:.17e}, which sits {:.3e} from 1 against a band of at least \
                 {:.3e}; the constrained mode is at a fold, outside the boundary Laplace regime \
                 (gam#2765, gam#3173, gam#4571)",
                -CONTINUED_VARIANCE_ZERO * cavity_shift * cavity_shift,
                site_precision * posterior_variance,
                (1.0 - site_precision * posterior_variance).abs(),
                condition_floor * f64::EPSILON,
            ),
            Self::NotContracting { sweeps, fraction, step } => write!(
                f,
                "constrained Laplace term: EP stopped contracting after {sweeps} sweeps: a sweep damped \
                 to fraction {fraction:e} moved no site while its full update still moved one {step:e} \
                 times its rounding (gam#2765)"
            ),
            Self::Singular { reason } => write!(f, "constrained Laplace term: {reason} (gam#2765)"),
            Self::RowMotion { reason } => write!(
                f,
                "constrained Laplace term: the constraint rows' psi motion is unavailable: {reason} (gam#3171)"
            ),
        }
    }
}

impl From<ConeLaplaceRefusal> for String {
    fn from(refusal: ConeLaplaceRefusal) -> Self {
        refusal.to_string()
    }
}

/// The standardized slack beyond which a row's mass outside its half-space is below `f64::EPSILON`.
fn slack_horizon() -> Result<f64, ConeLaplaceRefusal> {
    standard_normal_quantile(f64::EPSILON)
        .map(|quantile| -quantile)
        .map_err(|_| ConeLaplaceRefusal::NonFinite { what: "slack horizon" })
}

/// One site's moment-matching update from its cavity `(τ_c, ν_c)` over `u ≥ 0`, with the
/// partials of the new site in the cavity.
///
/// The tilted law is `e^{ν_c u − τ_c u²/2}` on the half-line, whose cumulants are those of the
/// half-line integral at `(μ, σ) = (−ν_c, τ_c)`. So `∂κ_k/∂ν_c = κ_{k+1}`,
/// `∂κ₁/∂τ_c = −½(κ₃ + 2κ₁κ₂)` and `∂κ₂/∂τ_c = −½(κ₄ + 2κ₂² + 2κ₁κ₃)`. The new site is
/// `τ̃ = 1/κ₂ − τ_c` and `ν̃ = κ₁/κ₂ − ν_c`. At `τ_c > 0` this is the covariance form's
/// `τ̃ = −τ_cψ(z)`, `ν̃ = √τ_c·χ(z)`.
struct SiteUpdate {
    tau: f64,
    nu: f64,
    /// `[∂τ̃/∂τ_c, ∂τ̃/∂ν_c, ∂ν̃/∂τ_c, ∂ν̃/∂ν_c]`.
    jacobian: [f64; 4],
}

/// The tilted log mass of a cavity that pulls toward the boundary, and nothing else.
///
/// `share_and_magnitude` reads this and no other cumulant, so it must not inherit the
/// moment-matching condition [`site_update`] applies: the share is a VALUE, and `κ₂` enters only
/// through `τ̃ = 1/κ₂ − τ_c`, which the share never forms. Reading the mass through `site_update`
/// refused an evaluation on a quantity it does not use, and did it at sweep 0 — at the starting
/// sites, before EP has moved anything — where the module's own premise is that the start "only
/// selects where EP begins" and its fixed point does not depend on it (gam#4571).
fn tilted_log_mass(
    row: usize,
    tau_c: f64,
    nu_c: f64,
    sweep: usize,
) -> Result<f64, ConeLaplaceRefusal> {
    // The mass needs no cumulant beyond itself, so it takes no site operands either.
    let [log_mass, ..] =
        half_line_gaussian_log_jet(-nu_c, tau_c).ok_or(ConeLaplaceRefusal::NotIntegrable {
            row,
            cavity_precision: tau_c,
            cavity_shift: nu_c,
            sweep,
        })?;
    Ok(log_mass)
}

fn site_update(
    row: usize,
    tau_c: f64,
    nu_c: f64,
    site_precision: f64,
    posterior_variance: f64,
    condition_floor: f64,
    sweep: usize,
) -> Result<SiteUpdate, ConeLaplaceRefusal> {
    // The tilted mass is read by `tilted_log_mass` on the share path; this update reads the cumulants only.
    let [_, k1, k2, k3, k4] = half_line_gaussian_log_jet(-nu_c, tau_c).ok_or(
        ConeLaplaceRefusal::NotIntegrable { row, cavity_precision: tau_c, cavity_shift: nu_c, sweep },
    )?;
    if !(k2 > 0.0) {
        return Err(ConeLaplaceRefusal::Fold {
            row,
            variance: k2,
            cavity_precision: tau_c,
            cavity_shift: nu_c,
            site_precision,
            posterior_variance,
            condition_floor,
            sweep,
        });
    }
    let dk1_dtau = -0.5 * (k3 + 2.0 * k1 * k2);
    let dk2_dtau = -0.5 * (k4 + 2.0 * k2 * k2 + 2.0 * k1 * k3);
    let k2_squared = k2 * k2;
    Ok(SiteUpdate {
        tau: 1.0 / k2 - tau_c,
        nu: k1 / k2 - nu_c,
        jacobian: [
            -dk2_dtau / k2_squared - 1.0,
            -k3 / k2_squared,
            dk1_dtau / k2 - k1 * dk2_dtau / k2_squared,
            -k1 * k3 / k2_squared,
        ],
    })
}

/// The Gaussian part at a set of sites: `Λ = M + AᵀT̃A` and what the posterior of `u` reads off
/// it.
struct GaussianPart {
    inverse: Array2<f64>,
    log_det: f64,
    h: Array1<f64>,
    mean_offset: Array1<f64>,
    variance: Array1<f64>,
    posterior_mean: Array1<f64>,
    /// `(max L_ii / min L_ii)²` of `Λ`'s Cholesky: a lower bound on `κ₂(Λ)`.
    condition_floor: f64,
    /// The forward error of `½ln|Λ| − ½hᵀδ̄` as computed through `Λ`'s Cholesky; see
    /// [`SitePrecision::value_forward_error`].
    value_forward_error: f64,
}

/// `Λ = M + AᵀT̃A` at a set of sites, with what is read through its Cholesky.
struct SitePrecision {
    inverse: Array2<f64>,
    log_det: f64,
    h: Array1<f64>,
    /// `δ̄ = Λ⁻¹h`, solved through the Cholesky.
    mean_offset: Array1<f64>,
    condition_floor: f64,
    /// A first-order bound on the forward error of `½ln|Λ| − ½hᵀδ̄` as computed (gam#4573).
    ///
    /// The Cholesky is exact for `Λ + ΔΛ` with `|ΔΛ| ≤ γ_{p+1}|L||Lᵀ|`, and a solve through it for
    /// `Λ + ΔΛ'` with `|ΔΛ'| ≤ γ_{3p+1}|L||Lᵀ|` (Higham, *Accuracy and Stability of Numerical
    /// Algorithms*, Thms 10.3 and 10.4). So `δ ln|Λ| = tr(Λ⁻¹ΔΛ)` is at most
    /// `γ_{p+1}·Σ_ab |Λ⁻¹|_ab (|L||Lᵀ|)_ab`, and `hᵀδ̄` moves by `δ̄ᵀΔΛ'δ̄`, at most
    /// `γ_{3p+1}·‖|Lᵀ||δ̄|‖²`, plus the product's own `γ_p·|h|ᵀ|δ̄|`. Both are amplified by `Λ`'s
    /// conditioning, which a band formed from the terms' magnitudes alone does not carry: on the
    /// gam#3257 capture (κ(Λ) near 1e10) the computed `½ln|Λ|` and `½hᵀδ̄` sat 1.1e-6 and 3e-6 from
    /// their 40-digit values, against a magnitude band of 7e-12.
    value_forward_error: f64,
}

/// `Λ = M + AᵀT̃A`, `Λ⁻¹`, `ln|Λ|` and `δ̄ = Λ⁻¹h` at a set of sites.
fn site_precision(
    precision_m: &Array2<f64>,
    gradient: &Array1<f64>,
    rows: &ConstraintRows,
    slack: &Array1<f64>,
    tau: &Array1<f64>,
    nu: &Array1<f64>,
    sweep: usize,
) -> Result<SitePrecision, ConeLaplaceRefusal> {
    let p = precision_m.nrows();
    let q = rows.nrows();
    let precision = symmetrize(&(precision_m + &rows.gram(tau)));
    let factor = precision
        .cholesky(Side::Lower)
        .map_err(|_| ConeLaplaceRefusal::NotPositiveDefinite { sweep })?;
    // The Cholesky's pivots, from the walk `log_det` already makes, give a FREE lower bound on
    // `κ₂(Λ)`: `Λ_ii = Σ_{k≤i} L_ik² ≥ L_ii²` puts `max_i L_ii² ≤ λ_max`, and the i-th pivot
    // squared is the Schur complement `1/(Λ⁻¹)_ii` with `(Λ⁻¹)_ii ≤ 1/λ_min`, so
    // `min_i L_ii² ≥ λ_min`. Hence `(max L_ii / min L_ii)² ≤ κ₂(Λ)`. It is what the cavity's own
    // band is denominated in, and it costs nothing beyond the reduction below (gam#4571).
    let (mut log_det, mut widest, mut narrowest) = (0.0_f64, 0.0_f64, f64::INFINITY);
    for pivot in factor.diag().iter() {
        log_det += 2.0 * pivot.ln();
        widest = widest.max(*pivot);
        narrowest = narrowest.min(*pivot);
    }
    let condition_floor = if narrowest > 0.0 {
        let ratio = widest / narrowest;
        ratio * ratio
    } else {
        f64::INFINITY
    };
    let inverse = symmetrize(&factor.solve_mat(&Array2::<f64>::eye(p)));
    let shift = Array1::from_shape_fn(q, |i| nu[i] - tau[i] * slack[i]);
    let h = rows.t().dot(&shift) - gradient;
    let mean_offset = factor.solvevec(&h);
    if !(log_det.is_finite() && mean_offset.iter().all(|value| value.is_finite())) {
        return Err(ConeLaplaceRefusal::NonFinite { what: "posterior of the sites" });
    }
    let lower = factor.lower_triangular().mapv(f64::abs);
    let factor_product = fast_abt(&lower, &lower);
    let log_det_error = accumulation_growth(p + 1)
        * inverse
            .iter()
            .zip(factor_product.iter())
            .map(|(inverse_entry, product)| inverse_entry.abs() * product)
            .sum::<f64>();
    let loaded = lower.t().dot(&mean_offset.mapv(f64::abs));
    let quadratic_error = accumulation_growth(3 * p + 1) * loaded.dot(&loaded)
        + accumulation_growth(p) * h.iter().zip(mean_offset.iter()).map(|(a, b)| (a * b).abs()).sum::<f64>();
    let value_forward_error = 0.5 * (log_det_error + quadratic_error);
    if !value_forward_error.is_finite() {
        return Err(ConeLaplaceRefusal::NonFinite { what: "posterior of the sites" });
    }
    Ok(SitePrecision { inverse, log_det, h, mean_offset, condition_floor, value_forward_error })
}

fn gaussian_part(
    precision_m: &Array2<f64>,
    gradient: &Array1<f64>,
    rows: &ConstraintRows,
    slack: &Array1<f64>,
    tau: &Array1<f64>,
    nu: &Array1<f64>,
    sweep: usize,
) -> Result<GaussianPart, ConeLaplaceRefusal> {
    let SitePrecision { inverse, log_det, h, mean_offset, condition_floor, value_forward_error } =
        site_precision(precision_m, gradient, rows, slack, tau, nu, sweep)?;
    let variance = rows.variances(&inverse);
    let posterior_mean = rows.dot(&mean_offset) + slack;
    if !variance.iter().all(|value| value.is_finite()) {
        return Err(ConeLaplaceRefusal::NonFinite { what: "posterior of the sites" });
    }
    Ok(GaussianPart {
        inverse,
        log_det,
        h,
        mean_offset,
        variance,
        posterior_mean,
        condition_floor,
        value_forward_error,
    })
}

/// `L`'s share beside `½ln|Λ|`, `−½hᵀδ̄ − Σ(ν̃d − ½τ̃d²) − Σ ln c_i`, with the summed magnitude of
/// its terms.
///
/// `ln c_i` is site `i`'s tilted log mass less the log mass of its posterior marginal Gaussian
/// `(τ_p, ν_p) = (τ_c + τ̃, ν_c + ν̃)`. A cavity that does not pull toward the boundary
/// (`ν_c ≥ 0`) has `τ_c > 0`. Its tilted mass is the cavity Gaussian's times `Φ(z)`, `z = ν_c/√τ_c`,
/// and the two Gaussians' `ν²/2τ` terms, large for a distant row, are differenced in the form
/// `(τ̃ν_c²/τ_c − 2ν_cν̃ − ν̃²)/(2τ_p)`, which does not cancel. A cavity that pulls toward the
/// boundary is read off the half-line jet, whose value stays of order one there.
fn share_and_magnitude(
    part: &GaussianPart,
    slack: &Array1<f64>,
    tau: &Array1<f64>,
    nu: &Array1<f64>,
    sweep: usize,
) -> Result<(f64, f64), ConeLaplaceRefusal> {
    let quadratic = -0.5 * part.h.dot(&part.mean_offset);
    let (mut total, mut magnitude) = (quadratic, quadratic.abs());
    for i in 0..slack.len() {
        let slack_term = -(nu[i] * slack[i] - 0.5 * tau[i] * slack[i] * slack[i]);
        total += slack_term;
        magnitude += slack_term.abs();
        let s_ii = part.variance[i];
        let tau_p = 1.0 / s_ii;
        let nu_p = part.posterior_mean[i] / s_ii;
        let tau_c = tau_p - tau[i];
        let nu_c = nu_p - nu[i];
        let site = if nu_c >= 0.0 && tau_c > 0.0 {
            let z = nu_c / tau_c.sqrt();
            let log_cdf = gam_math::probability::normal_logcdf_derivatives(z)[0];
            let gaussian = 0.5 * (tau[i] / tau_c).ln_1p()
                + (tau[i] * nu_c * nu_c / tau_c - 2.0 * nu_c * nu[i] - nu[i] * nu[i]) / (2.0 * tau_p);
            magnitude += log_cdf.abs() + gaussian.abs();
            -(log_cdf + gaussian)
        } else {
            let tilted = tilted_log_mass(i, tau_c, nu_c, sweep)?;
            let gaussian = 0.5 * (2.0 * std::f64::consts::PI / tau_p).ln() + nu_p * nu_p / (2.0 * tau_p);
            magnitude += tilted.abs() + gaussian.abs();
            -(tilted - gaussian)
        };
        total += site;
    }
    if !total.is_finite() {
        return Err(ConeLaplaceRefusal::NonFinite { what: "constrained Laplace share" });
    }
    Ok((total, magnitude))
}

/// The motion of the constraint system `rows · β ≥ bounds` along one coordinate (or, in a
/// [`ConeLaplacePairMotion`], its second derivative along a pair), over the rows exactly as the
/// caller passed them to [`ConeLaplace::evaluate`]: row `i` of `rows` is `ȧ_i` and `bounds[i]` is
/// `ḃ_i`, at the caller's row scale.
#[derive(Clone, Debug)]
pub struct ConeRowMotion {
    pub rows: Array2<f64>,
    pub bounds: Array1<f64>,
}

/// One outer coordinate's first-order motion of the state the term reads: the mode response
/// `β̂̇`, the KKT gradient's total derivative `ġ`, the precision's motion `Ṁ` applied to
/// `δ̄` ([`ConeLaplace::mean_offset`]) and to each column of `R = Λ⁻¹Aᵀ`
/// ([`ConeLaplace::normal_solves`]), and the constraint system's motion where the coordinate
/// moves it (`None` where the rows and bounds do not depend on it).
#[derive(Clone, Debug)]
pub struct ConeLaplaceMotion {
    pub mode_response: Array1<f64>,
    pub gradient_rate: Array1<f64>,
    pub precision_rate_on_mean: Array1<f64>,
    pub precision_rate_on_normals: Array2<f64>,
    pub constraint_rate: Option<ConeRowMotion>,
}

/// One coordinate pair's second-order motion: `β̈_kl`, `g̈_kl`, `M̈_kl` applied to each column of
/// [`ConeLaplace::pair_loads`], and `(Ä_kl, b̈_kl)` where the pair moves the constraint system.
#[derive(Clone, Debug)]
pub struct ConeLaplacePairMotion {
    pub mode_response: Array1<f64>,
    pub gradient_rate: Array1<f64>,
    pub precision_rate_on_loads: Array2<f64>,
    pub constraint_rate: Option<ConeRowMotion>,
}

/// A coordinate's row motion on the retained rows at unit scale: `Ȧ`, with the solves
/// `Q = Λ⁻¹Ȧᵀ` (`p × q`). The `q × q` products of the rows are never formed.
#[derive(Clone, Debug)]
struct RetainedRowRate {
    rows: Array2<f64>,
    solved: Array2<f64>,
}

/// A coordinate's first derivative of `L` less the criterion's own trace `½tr(Λ⁻¹Ṁ)`, with the
/// rates its pairs reuse.
#[derive(Clone, Debug)]
pub struct ConeLaplaceFirstOrder {
    /// `tr(T̃ȦR) + δ̄ᵀġ + ½δ̄ᵀṀδ̄ − (ν̃ − T̃ū)ᵀe`.
    pub derivative: f64,
    mode_response: Array1<f64>,
    gradient_rate: Array1<f64>,
    precision_rate_on_mean: Array1<f64>,
    precision_rate_on_normals: Array2<f64>,
    row_rate: Option<RetainedRowRate>,
    lift_rate: Option<NormalLiftRate>,
    /// `e = Aβ̂̇ + Ȧ(β̂ + δ̄) − ḃ`, the slack's motion with the posterior's offset carried by the rows.
    slack_rate: Array1<f64>,
    /// `δ̄̇` and `ū̇` at fixed sites.
    mean_offset_rate: Array1<f64>,
    posterior_mean_rate: Array1<f64>,
    /// `∂(dL/dθ)/∂τ̃` and `∂(dL/dθ)/∂ν̃`, the trace term included.
    tau_partial: Array1<f64>,
    nu_partial: Array1<f64>,
    /// The sites' motion `(τ̃̇, ν̃̇)` along this coordinate.
    tau_rate: Array1<f64>,
    nu_rate: Array1<f64>,
}

/// What the sites' motion reads at a fixed point that does not depend on the direction of the
/// motion: each site's update partials in its cavity and a factored `I − ∂F/∂s`.
#[derive(Clone, Debug)]
struct SiteMotionSystem {
    jacobians: Vec<[f64; 4]>,
    solver: SiteMotionSolver,
}

/// Two exact factorizations of the linearized fixed point `I − ∂F/∂s = (I + D) − DCR_dV`.
///
/// `D` is block diagonal in the sites, `D_j` the `2 × 2` partials of site `j`'s update in its cavity,
/// and `C_j = [[−1/Σ_jj², 0], [−ū_j/Σ_jj², 1/Σ_jj]]` maps the motion of its posterior marginal
/// `(dΣ_jj, dū_j)` to its cavity's. The marginals move through `m = p(p+1)/2 + p` numbers: with
/// `w_j = Λ⁻¹a_j`, `dΣ_jj = −Σ_kΣ_jk²dτ̃_k = −w_jᵀ(Aᵀdiag(dτ̃)A)w_j` and
/// `dū_j = Σ_kΣ_jk(dν̃_k − ū_kdτ̃_k) = w_jᵀAᵀ(dν̃ − ū∘dτ̃)`, so `V ds = [upper(Aᵀdiag(dτ̃)A);
/// Aᵀ(dν̃ − ū∘dτ̃)]` and `R_d` reads `(−w_jᵀZw_j, w_jᵀz)` back off each site. The coupling has
/// rank at most `m`, not `p`: the variance channel is the Hadamard square `Σ∘Σ`, whose rank is
/// that of the symmetric `p × p` matrices, so no `p × p` system carries it. `Aᵀdiag(dτ̃)A` is zero
/// at every coefficient pair no row reads together ([`coupled_pairs`]), so `m` counts only the
/// pairs that occur.
#[derive(Clone, Debug)]
enum SiteMotionSolver {
    /// The partial-pivoting LU of the `2q × 2q` system.
    Direct(FaerLu),
    /// Woodbury through the `m` coordinates: `(I + D_j)⁻¹` per site, `P_j = (I + D_j)⁻¹D_jC_j`,
    /// and the partial-pivoting LU of the capacitance `I_m − VP R_d`.
    Capacitance {
        pairs: Vec<(usize, usize)>,
        site_inverse: Vec<[f64; 4]>,
        coupling: Vec<[f64; 4]>,
        factor: FaerLu,
    },
}

/// The coefficient pairs `a ≤ c` that some row reads together, in row-major order. Rows over
/// separate blocks of coefficients couple only inside a block.
fn coupled_pairs(rows: &Array2<f64>) -> Vec<(usize, usize)> {
    let p = rows.ncols();
    let mut coupled = Array2::from_elem((p, p), false);
    for row in rows.rows() {
        let support: Vec<usize> = (0..p).filter(|&a| row[a] != 0.0).collect();
        for (i, &a) in support.iter().enumerate() {
            for &c in &support[i..] {
                coupled[[a, c]] = true;
            }
        }
    }
    coupled.indexed_iter().filter(|&(_, &read)| read).map(|(pair, _)| pair).collect()
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum SiteMotionRoute {
    Direct,
    Capacitance,
}

impl SiteMotionRoute {
    /// The route with the smaller leading flop count at `q` sites over `m` coordinates: the
    /// direct LU costs `(2/3)(2q)³`, the capacitance `(2/3)m³` to factor and, to form, `2m` for every
    /// site and each coordinate its group moves. Both
    /// are exact, so the choice moves cost and rounding, not the quantity. The capacitance is also
    /// the one whose memory, `m²` against `(2q)²`, stays bounded as `q` grows to the full
    /// constraint count.
    fn cheaper(rows: &ConstraintRows) -> Self {
        let pairs = coupled_pairs(rows);
        let (q, m) = (rows.nrows() as f64, (pairs.len() + rows.ncols()) as f64);
        let moved = |group: &RowGroup| group.rows.len() * (group.pairs(&pairs).len() + group.support.len());
        let direct = 2.0 / 3.0 * (2.0 * q).powi(3);
        let capacitance =
            2.0 * m * rows.groups.iter().map(moved).sum::<usize>() as f64 + 2.0 / 3.0 * m.powi(3);
        if capacitance < direct { Self::Capacitance } else { Self::Direct }
    }
}

/// The constrained Laplace term `L = ½ln|M| + C` at one inner mode, with the state its outer
/// derivatives contract.
#[derive(Clone, Debug)]
pub struct ConeLaplace {
    value: f64,
    log_det_half: f64,
    band: f64,
    /// Unit-scaled rows inside the horizon, `q × p`.
    rows: ConstraintRows,
    /// The caller's row each was read from, its norm there, and how many rows the caller passed.
    sources: Vec<usize>,
    norms: Vec<f64>,
    caller_rows: usize,
    /// `β̂`.
    mode: Array1<f64>,
    tau: Array1<f64>,
    nu: Array1<f64>,
    inverse: Array2<f64>,
    mean_offset: Array1<f64>,
    normal_solves: Array2<f64>,
    variance: Array1<f64>,
    posterior_mean: Array1<f64>,
    /// A lower bound on `κ₂(Λ)` at the returned sites, for the cavity band the derivative path's
    /// refusals are read against.
    condition_floor: f64,
    sweeps: usize,
    fraction: f64,
    /// What was added to `M` along the binding normals, where anything was.
    lifted: Option<LiftedPosterior>,
    site_motion_system: std::sync::OnceLock<Result<SiteMotionSystem, ConeLaplaceRefusal>>,
}

/// The unit rows of `rows · β ≥ bounds`, the tightest of each normal, and those that read the same
/// coefficients next to each other.
#[derive(Default)]
struct DistinctRows {
    units: Vec<Array1<f64>>,
    /// The slack of each at `β`, with its rounding band.
    slacks: Vec<f64>,
    slack_bands: Vec<f64>,
    /// The caller's row each was read from, and that row's norm.
    sources: Vec<usize>,
    norms: Vec<f64>,
}

fn distinct_unit_rows(rows: &Array2<f64>, bounds: &Array1<f64>, beta: &Array1<f64>) -> DistinctRows {
    let p = beta.len();
    let support = |row: usize| (0..p).filter(|&a| rows[[row, a]] != 0.0).collect::<Vec<_>>();
    let mut order: Vec<usize> = (0..rows.nrows()).collect();
    order.sort_by_cached_key(|&row| support(row));
    // The unit normal, the bound, the caller's row and its norm.
    let mut kept = Vec::<(Array1<f64>, f64, usize, f64)>::new();
    let mut normals = std::collections::HashMap::<Vec<u64>, usize>::new();
    for row in order {
        let norm = rows.row(row).dot(&rows.row(row)).sqrt();
        if !(norm > 0.0) {
            continue;
        }
        let unit = rows.row(row).mapv(|value| value / norm);
        let bound = bounds[row] / norm;
        let normal: Vec<u64> = unit.iter().map(|value| (value + 0.0).to_bits()).collect();
        let at = *normals.entry(normal).or_insert(kept.len());
        match kept.get_mut(at) {
            None => kept.push((unit, bound, row, norm)),
            Some(first) if bound > first.1 => *first = (unit, bound, row, norm),
            Some(_) => {}
        }
    }
    let growth = accumulation_growth(p + 1);
    let mut distinct = DistinctRows::default();
    for (unit, bound, source, norm) in kept {
        let evaluated: f64 = unit.iter().zip(beta.iter()).map(|(a, b)| (a * b).abs()).sum();
        distinct.slacks.push(unit.dot(beta) - bound);
        distinct.slack_bands.push(growth * (evaluated + bound.abs()));
        distinct.units.push(unit);
        distinct.sources.push(source);
        distinct.norms.push(norm);
    }
    distinct
}

impl DistinctRows {
    fn at_zero_slack(&self) -> Vec<usize> {
        (0..self.units.len()).filter(|&i| self.slacks[i] <= self.slack_bands[i]).collect()
    }

    fn face<'a>(&self, zero: &[usize], multipliers: &'a Array1<f64>, p: usize) -> BindingFace<'a> {
        BindingFace {
            rows: stack_rows(&self.units, zero, p),
            sources: zero.iter().map(|&i| self.sources[i]).collect(),
            norms: zero.iter().map(|&i| self.norms[i]).collect(),
            multipliers,
        }
    }
}

/// [`RaisedPrecision`] at the mode `beta` of `F` under `rows · β ≥ bounds`, with `gradient = ∇F(β̂)`
/// and `precision = ∇²F(β̂)`. `None` where the precision is positive definite and stays as it is,
/// refused where it is not so on the face of the binding rows.
pub fn raised_precision(
    rows: &Array2<f64>,
    bounds: &Array1<f64>,
    beta: &Array1<f64>,
    gradient: &Array1<f64>,
    precision: &Array2<f64>,
) -> Result<Option<RaisedPrecision>, ConeLaplaceRefusal> {
    let distinct = distinct_unit_rows(rows, bounds, beta);
    let zero = distinct.at_zero_slack();
    let multipliers = zero_slack_multipliers(&stack_rows(&distinct.units, &zero, beta.len()), gradient)?;
    RaisedPrecision::at(precision, &distinct.face(&zero, &multipliers, beta.len()))
}

/// What EP reads at one mode, over every distinct row.
#[derive(Clone, Copy)]
struct ModeInputs<'a> {
    precision: &'a Array2<f64>,
    gradient: &'a Array1<f64>,
    beta: &'a Array1<f64>,
    distinct: &'a DistinctRows,
    caller_rows: usize,
}

/// The caller's row rates at the unit scale of the rows read from `sources`.
fn unit_row_rates(rates: &Array2<f64>, sources: &[usize], norms: &[f64]) -> Array2<f64> {
    Array2::from_shape_fn((sources.len(), rates.ncols()), |(i, a)| rates[[sources[i], a]] / norms[i])
}

fn stack_rows(units: &[Array1<f64>], chosen: &[usize], p: usize) -> Array2<f64> {
    let mut stacked = Array2::<f64>::zeros((chosen.len(), p));
    for (i, &index) in chosen.iter().enumerate() {
        stacked.row_mut(i).assign(&units[index]);
    }
    stacked
}

/// The KKT multipliers of the rows at zero slack, `μ = (A₀A₀ᵀ)⁺A₀g`, the minimum-norm solution of
/// `A₀ᵀμ = g` over those rows (their normals may be dependent). The Gram's null directions are
/// those at its rounding band.
fn zero_slack_multipliers(zero_rows: &Array2<f64>, gradient: &Array1<f64>) -> Result<Array1<f64>, ConeLaplaceRefusal> {
    use gam_linalg::faer_ndarray::FaerEigh;
    let n = zero_rows.nrows();
    if n == 0 {
        return Ok(Array1::zeros(0));
    }
    let gram = symmetrize(&zero_rows.dot(&zero_rows.t()));
    let (values, vectors) = gram
        .eigh(Side::Lower)
        .map_err(|error| ConeLaplaceRefusal::Singular { reason: format!("zero-slack Gram: {error:?}") })?;
    let spectrum = values.as_slice().ok_or(ConeLaplaceRefusal::Singular {
        reason: "zero-slack Gram spectrum is not contiguous".to_string(),
    })?;
    let band = gam_linalg::roundoff::symmetric_spectrum_rounding_band(spectrum);
    let projected = vectors.t().dot(&zero_rows.dot(gradient));
    let scaled = Array1::from_shape_fn(n, |k| if values[k] > band { projected[k] / values[k] } else { 0.0 });
    Ok(vectors.dot(&scaled))
}

/// The share of its full update every site takes on the next sweep, after a sweep whose full update
/// moved the sites `step` rounding units against `previous_step` on the sweep before: half after a
/// move that did not shrink, and double, up to the whole update, after one that did.
///
/// No share moves a fixed point: a damped sweep takes `(1 − f)·s + f·u(s)` at each site, which
/// equals `s` exactly when `u(s) = s`, for every `f` in `(0, 1]`. The share sets only the rate,
/// about `f` of a full sweep's contraction per sweep, so it has to be restored once the sweeps
/// contract: near the fixed point `step` fluctuates in rounding units, and halving alone would
/// bring it to nothing (gam#3257). Where the sweeps stop contracting, EP takes its Newton step
/// instead ([`newton_probe`]).
fn next_fraction(fraction: f64, step: f64, previous_step: f64) -> f64 {
    if step < previous_step { (2.0 * fraction).min(1.0) } else { 0.5 * fraction }
}

/// The mode-side inputs every EP posterior is formed from: `M`, `∇F(β̂)`, and the retained unit rows
/// with their slacks; with the growth factor a site's formation is rounded by, and the sweep being
/// run, which the refusals name.
struct ModeSites<'a> {
    precision_m: &'a Array2<f64>,
    gradient: &'a Array1<f64>,
    rows: &'a ConstraintRows,
    slack: &'a Array1<f64>,
    growth: f64,
    sweep: usize,
}

/// Move every site once by `fraction` of its full update, each reading the moves of those before
/// it. Returns the largest move a full update makes to a site and whether any site moved.
///
/// `L` is stationary in the sites, so its change alone would stop EP while the sites, and so every
/// derivative, are still off their fixed point by the square root of its band. EP therefore settles
/// on the sites, and the move is in units of the rounding of the site's own formation, a difference
/// of the tilted and cavity natural parameters.
///
/// The sweep carries `Λ⁻¹` and `δ̄` of `part` from site to site by the rank-one update a site's move
/// makes to `Λ`, and leaves the rest of `part` behind. With `w = Λ⁻¹a_j`, `Σ_jj = a_jᵀw`,
/// `ū_j = a_jᵀδ̄ + d_j` and `c = Δτ̃/(1 + Δτ̃ Σ_jj)`, `Λ⁻¹ ← Λ⁻¹ − c wwᵀ` and
/// `δ̄ ← δ̄ + w(Δν̃ − Δτ̃ ū_j)/(1 + Δτ̃ Σ_jj)`. Within a block the later sites' `w` and `Σ_jk` take
/// each move at once, and `Λ⁻¹` takes the block's moves together.
///
/// The sites of a group read only the part of both over their own `s` coefficients `S`, so a site
/// costs `O(s²)`. The rest takes the moves of the whole group at once. They add
/// `K = Σ_j Δτ̃_j a_ja_jᵀ` to `Λ` and, at the means `ū_j` before them, pull `δ̄` by
/// `e = Σ_j (Δν̃_j − Δτ̃_jū_j)a_j`, so that with `C = Λ⁻¹_{·S}` and `B = I + KΛ⁻¹_{SS}`,
/// `Λ⁻¹ ← Λ⁻¹ − C B⁻¹K Cᵀ` and `δ̄ ← δ̄ + C B⁻¹e`.
fn sweep_sites(
    mode: &ModeSites<'_>,
    part: &mut GaussianPart,
    tau: &mut Array1<f64>,
    nu: &mut Array1<f64>,
    fraction: f64,
) -> Result<(f64, bool), ConeLaplaceRefusal> {
    let sweep = mode.sweep;
    let relative = |delta: f64, rounding: f64| if delta == 0.0 { 0.0 } else { delta.abs() / rounding };
    let (mut step, mut moved) = (0.0_f64, false);
    for group in &mode.rows.groups {
        let RowGroup { rows, support, reads } = group;
        let own = s![rows.clone()];
        let [tau_before, nu_before] = [&*tau, &*nu].map(|sites| sites.slice(own).to_owned());
        let (inverse_before, mean_before) =
            (group.part(&part.inverse), part.mean_offset.select(Axis(0), support));
        let (mut inverse, mut mean_offset) = (inverse_before.clone(), mean_before.clone());
        for (block, start) in
            reads.axis_chunks_iter(Axis(0), SWEEP_BLOCK).zip(rows.clone().step_by(SWEEP_BLOCK))
        {
            let mut solves = block.dot(&inverse);
            let mut covariance = solves.dot(&block.t());
            let mut moves = Array2::<f64>::zeros(solves.dim());
            for i in 0..block.nrows() {
                let j = start + i;
                let s_jj = covariance[[i, i]];
                let mean_j = block.row(i).dot(&mean_offset) + mode.slack[j];
                let tau_c = 1.0 / s_jj - tau[j];
                let nu_c = mean_j / s_jj - nu[j];
                let update = site_update(j, tau_c, nu_c, tau[j], s_jj, part.condition_floor, sweep)?;
                let tau_rounding = mode.growth * (tau_c.abs() + (tau_c + update.tau).abs());
                let nu_rounding = mode.growth * (nu_c.abs() + (nu_c + update.nu).abs());
                step = step
                    .max(relative(update.tau - tau[j], tau_rounding))
                    .max(relative(update.nu - nu[j], nu_rounding));
                let new_tau = (1.0 - fraction) * tau[j] + fraction * update.tau;
                let new_nu = (1.0 - fraction) * nu[j] + fraction * update.nu;
                moved |= new_tau != tau[j] || new_nu != nu[j];
                let (d_tau, d_nu) = (new_tau - tau[j], new_nu - nu[j]);
                tau[j] = new_tau;
                nu[j] = new_nu;
                let denominator = 1.0 + d_tau * s_jj;
                if !(denominator > 0.0) {
                    return Err(ConeLaplaceRefusal::NotPositiveDefinite { sweep });
                }
                let (settled, mut later) = solves.view_mut().split_at(Axis(0), i + 1);
                let solved = settled.row(i);
                mean_offset.scaled_add((d_nu - d_tau * mean_j) / denominator, &solved);
                let shrink = d_tau / denominator;
                moves.row_mut(i).scaled_add(shrink, &solved);
                let (settled, mut later_covariance) = covariance.view_mut().split_at(Axis(0), i + 1);
                let coupling = settled.row(i);
                for (k, mut later_solve) in later.rows_mut().into_iter().enumerate() {
                    let share = -shrink * coupling[i + 1 + k];
                    later_solve.scaled_add(share, &solved);
                    later_covariance.row_mut(k).scaled_add(share, &coupling);
                }
            }
            general_mat_mul(-1.0, &solves.t(), &moves, 1.0, &mut inverse);
        }
        if support.len() == mode.rows.ncols() {
            (part.inverse, part.mean_offset) = (inverse, mean_offset);
            continue;
        }
        let d_tau = &tau.slice(own) - &tau_before;
        let means = reads.dot(&mean_before) + mode.slack.slice(own);
        let pull = reads.t().dot(&(&nu.slice(own) - &nu_before - &d_tau * &means));
        let curvature = fast_xt_diag_x(reads, &d_tau);
        let mut system = curvature.dot(&inverse_before);
        system.diag_mut().mapv_inplace(|value| value + 1.0);
        let factor = FaerLu::new(FaerArrayView::new(&system).as_ref())
            .map_err(|_| ConeLaplaceRefusal::NotPositiveDefinite { sweep })?;
        let mut change = ndarray::concatenate![Axis(1), curvature, pull.insert_axis(Axis(1))];
        factor.solve_in_place(array2_to_matmut(&mut change));
        let through = part.inverse.select(Axis(1), support);
        part.mean_offset += &through.dot(&change.column(support.len()));
        let shrunk = symmetrize(&change.slice(s![.., ..support.len()]));
        part.inverse -= &fast_abt(&fast_ab(&through, &shrunk), &through);
    }
    Ok((step, moved))
}

/// What EP's Newton step from a set of sites found (gam#3257, gam#4573).
enum NewtonProbe {
    /// The full Newton step moves `L` by no more than the band it is computed to: the sites are at
    /// the EP fixed point to `L`'s resolution. The stepped sites, closer to it still, and that move.
    Settled { tau: Array1<f64>, nu: Array1<f64>, part: GaussianPart, value_motion: f64 },
    /// A step along the Newton direction lowered the EP map's residual.
    Stepped { tau: Array1<f64>, nu: Array1<f64>, part: GaussianPart },
    /// No step along the Newton direction lowered the residual before its move fell under every
    /// site's rounding, or the linearization is not available here.
    Unavailable,
}

/// Every site's full EP update at once, read off the posterior `part` of `(tau, nu)`, stacked as
/// `[τ̃; ν̃]`, with each site's formation rounding (the rounding of the difference of its tilted and
/// cavity natural parameters, as a sweep measures it).
fn full_update(
    part: &GaussianPart,
    tau: &Array1<f64>,
    nu: &Array1<f64>,
    growth: f64,
    sweep: usize,
) -> Result<(Array1<f64>, Array1<f64>), ConeLaplaceRefusal> {
    let q = tau.len();
    let mut update = Array1::<f64>::zeros(2 * q);
    let mut units = Array1::<f64>::zeros(2 * q);
    for j in 0..q {
        let s_jj = part.variance[j];
        let tau_c = 1.0 / s_jj - tau[j];
        let nu_c = part.posterior_mean[j] / s_jj - nu[j];
        let site = site_update(j, tau_c, nu_c, tau[j], s_jj, part.condition_floor, sweep)?;
        update[j] = site.tau;
        update[q + j] = site.nu;
        units[j] = growth * (tau_c.abs() + (tau_c + site.tau).abs());
        units[q + j] = growth * (nu_c.abs() + (nu_c + site.nu).abs());
    }
    Ok((update, units))
}

/// The largest residual of the EP map `F(s) − s` in its sites' rounding units.
fn scaled_residual(update: &Array1<f64>, sites: &Array1<f64>, units: &Array1<f64>) -> f64 {
    update
        .iter()
        .zip(sites.iter())
        .zip(units.iter())
        .map(|((&next, &current), &unit)| if next == current { 0.0 } else { (next - current).abs() / unit })
        .fold(0.0_f64, f64::max)
}

/// EP's Newton step from the sites `(tau, nu)`, whose posterior is `part` and whose `L` is `value`,
/// computed to within `band`.
///
/// The step solves the linearized fixed point `(I − ∂F/∂s)d = F(s) − s`, the same system the sites'
/// motion along an outer coordinate solves ([`ConeLaplace::first_order`]), so near the fixed point
/// it converges quadratically where the damped sweeps crawl: on the gam#3257 capture the EP map's
/// Jacobian has spectral radius 1.8 at its fixed point, so undamped sweeps diverge and damped ones
/// contract at the share's rate. `d` is the first-order displacement to the fixed point, and `L` is
/// stationary there, so `L(s + d) − L(s)` is `L(s)`'s own error to second order: once it is within
/// the band `L` is computed to, nothing a further step resolves is left. Otherwise the step is
/// taken, halved until the map's residual falls, and never below the sites' rounding, where no
/// representable move is left to make. The linearization promises a share `t` of the step the fall
/// of the residual `r` to `(1 − t)r`; half of that fall is asked for, so that a run of these steps
/// ends.
fn newton_probe(
    mode: &ModeSites<'_>,
    tau: &Array1<f64>,
    nu: &Array1<f64>,
    part: &GaussianPart,
    value: f64,
    band: f64,
) -> Result<NewtonProbe, ConeLaplaceRefusal> {
    let q = mode.rows.nrows();
    let (growth, sweep) = (mode.growth, mode.sweep);
    let Ok((update, units)) = full_update(part, tau, nu, growth, sweep) else {
        return Ok(NewtonProbe::Unavailable);
    };
    let mut sites = Array1::<f64>::zeros(2 * q);
    sites.slice_mut(s![0..q]).assign(tau);
    sites.slice_mut(s![q..2 * q]).assign(nu);
    let current = scaled_residual(&update, &sites, &units);
    let normal_solves = mode.rows.solves(&part.inverse);
    let point = SiteFixedPoint {
        rows: mode.rows,
        variance: &part.variance,
        posterior_mean: &part.posterior_mean,
        normal_solves: &normal_solves,
        tau,
        nu,
        condition_floor: part.condition_floor,
        sweep,
    };
    let Ok(system) = point.form(SiteMotionRoute::cheaper(mode.rows)) else {
        return Ok(NewtonProbe::Unavailable);
    };
    let mut direction = &update - &sites;
    point.solve(&system.solver, &mut direction);
    if !direction.iter().all(|value| value.is_finite()) {
        return Ok(NewtonProbe::Unavailable);
    }
    let mut length = 1.0_f64;
    loop {
        let trial = &sites + &(&direction * length);
        let trial_tau = trial.slice(s![0..q]).to_owned();
        let trial_nu = trial.slice(s![q..2 * q]).to_owned();
        if let Ok(trial_part) =
            gaussian_part(mode.precision_m, mode.gradient, mode.rows, mode.slack, &trial_tau, &trial_nu, sweep)
            && let Ok((trial_update, trial_units)) = full_update(&trial_part, &trial_tau, &trial_nu, growth, sweep)
        {
            if length == 1.0
                && let Ok((trial_share, _)) = share_and_magnitude(&trial_part, mode.slack, &trial_tau, &trial_nu, sweep)
            {
                let value_motion = (0.5 * trial_part.log_det + trial_share - value).abs();
                if value_motion <= band {
                    return Ok(NewtonProbe::Settled {
                        tau: trial_tau,
                        nu: trial_nu,
                        part: trial_part,
                        value_motion,
                    });
                }
            }
            if scaled_residual(&trial_update, &trial, &trial_units) <= (1.0 - 0.5 * length) * current {
                return Ok(NewtonProbe::Stepped { tau: trial_tau, nu: trial_nu, part: trial_part });
            }
        }
        length *= 0.5;
        if direction.iter().zip(units.iter()).all(|(&move_by, &unit)| (length * move_by).abs() <= unit) {
            return Ok(NewtonProbe::Unavailable);
        }
    }
}

impl ConeLaplace {
    /// Evaluate `L` at a mode. `rows · β ≥ bounds` is the constraint system over the joint
    /// coefficients (any row scale), `gradient` is `∇F(β̂)`, and `precision` is the precision `M`
    /// the criterion prices, which may be indefinite along active normals.
    pub fn evaluate(
        rows: &Array2<f64>,
        bounds: &Array1<f64>,
        beta: &Array1<f64>,
        gradient: &Array1<f64>,
        precision: &Array2<f64>,
    ) -> Result<Self, ConeLaplaceRefusal> {
        let p = beta.len();
        if rows.ncols() != p || bounds.len() != rows.nrows() || gradient.len() != p || precision.dim() != (p, p)
        {
            return Err(ConeLaplaceRefusal::Dimension {
                reason: format!(
                    "rows {:?}, bounds {}, mode {p}, gradient {}, precision {:?}",
                    rows.dim(),
                    bounds.len(),
                    gradient.len(),
                    precision.dim()
                ),
            });
        }
        if rows.iter().chain(bounds.iter()).any(|value| !value.is_finite()) {
            return Err(ConeLaplaceRefusal::NonFinite { what: "constraint rows or bounds" });
        }
        if beta.iter().chain(gradient.iter()).any(|value| !value.is_finite()) {
            return Err(ConeLaplaceRefusal::NonFinite { what: "mode or gradient" });
        }
        if precision.iter().any(|value| !value.is_finite()) {
            return Err(ConeLaplaceRefusal::NonFinite { what: "precision" });
        }
        let horizon = slack_horizon()?;
        let distinct = distinct_unit_rows(rows, bounds, beta);
        let (units, slacks) = (&distinct.units, &distinct.slacks);
        let total = units.len();
        // The boundary start: rows at zero slack with a positive multiplier.
        let zero = distinct.at_zero_slack();
        let multipliers = zero_slack_multipliers(&stack_rows(units, &zero, p), gradient)?;
        let face = distinct.face(&zero, &multipliers, p);
        let lift = NormalLift::at(precision, face, gradient)?;
        let lifted_precision = lift.as_ref().map(|lift| precision + &lift.added_precision());
        let precision = lifted_precision.as_ref().unwrap_or(precision);
        let mut start_tau = Array1::<f64>::zeros(total);
        let mut start_nu = Array1::<f64>::zeros(total);
        for (k, &i) in zero.iter().enumerate() {
            if multipliers[k] > 0.0 {
                start_tau[i] = multipliers[k] * multipliers[k];
                start_nu[i] = 2.0 * multipliers[k];
            }
        }
        let all_rows = ConstraintRows::new(stack_rows(units, &(0..total).collect::<Vec<_>>(), p));
        let all_slack = Array1::from(slacks.clone());
        let SitePrecision { inverse: start_inverse, mean_offset: start_offset, .. } =
            site_precision(precision, gradient, &all_rows, &all_slack, &start_tau, &start_nu, 0)?;
        // Every row's standardized posterior slack `ū_i/√(a_iᵀΛ⁻¹a_i)`.
        let standardized = |inverse: &Array2<f64>, offset: &Array1<f64>| {
            (all_rows.dot(offset) + &all_slack) / all_rows.variances(inverse).mapv(f64::sqrt)
        };
        let mode = ModeInputs { precision, gradient, beta, distinct: &distinct, caller_rows: rows.nrows() };
        let mut inside = standardized(&start_inverse, &start_offset).mapv(|distance| distance < horizon);
        inside.zip_mut_with(&start_tau, |inside, &tau| *inside |= tau > 0.0);
        loop {
            let chosen: Vec<usize> = (0..total).filter(|&i| inside[i]).collect();
            let [tau, nu] = [&start_tau, &start_nu].map(|start| start.select(Axis(0), &chosen));
            let term = Self::converge(&mode, &chosen, tau, nu)?;
            let distances = standardized(&term.inverse, &term.mean_offset);
            inside.zip_mut_with(&distances, |inside, &distance| *inside |= distance < horizon);
            if inside.iter().filter(|&&inside| inside).count() == chosen.len() {
                return Ok(match lift {
                    Some(lift) => term.with_lift(lift),
                    None => term,
                });
            }
            for (k, &i) in chosen.iter().enumerate() {
                (start_tau[i], start_nu[i]) = (term.tau[k], term.nu[k]);
            }
        }
    }

    /// The term with the lift its precision carries, for the derivatives.
    fn with_lift(mut self, lift: NormalLift) -> Self {
        let (lifted, error) = LiftedPosterior::new(
            lift,
            &ConvergedSites {
                rows: &self.rows,
                sources: &self.sources,
                tau: &self.tau,
                inverse: &self.inverse,
                mean_offset: &self.mean_offset,
            },
        );
        self.band += error;
        self.lifted = Some(lifted);
        self
    }

    /// EP on the rows `chosen` of the mode's distinct rows from the sites `(tau, nu)`.
    fn converge(
        mode: &ModeInputs<'_>,
        chosen: &[usize],
        mut tau: Array1<f64>,
        mut nu: Array1<f64>,
    ) -> Result<Self, ConeLaplaceRefusal> {
        let ModeInputs { precision: precision_m, gradient, beta, distinct, caller_rows } = *mode;
        let p = gradient.len();
        let q = chosen.len();
        let rows = ConstraintRows::new(stack_rows(&distinct.units, chosen, p));
        let slack = Array1::from_shape_fn(q, |i| distinct.slacks[chosen[i]]);
        // Every term of `L`, and every site's cavity, is formed in at most `p² + 4q² + 8q` rounded
        // operations: the Cholesky pivots and solves accumulate `p` products per entry over `p`
        // entries, and a sweep carries one rank-one update per site, `q` in all, into each entry of
        // `Λ⁻¹` and reads each cavity through two length-`p` products, which the `p²` already
        // counts.
        let growth = accumulation_growth(p * p + 4 * q * q + 8 * q);
        // `L` and the band it is computed to. It is formed from fixed sites to within its terms'
        // accumulated rounding, and through `Λ`'s Cholesky to within that factorization's forward
        // error, which `Λ`'s conditioning amplifies (gam#4573).
        let price = |part: &GaussianPart, tau: &Array1<f64>, nu: &Array1<f64>, sweep: usize| {
            let (share, magnitude) = share_and_magnitude(part, &slack, tau, nu, sweep)?;
            Ok::<_, ConeLaplaceRefusal>((
                0.5 * part.log_det + share,
                growth * (magnitude + 0.5 * part.log_det.abs()) + part.value_forward_error,
            ))
        };
        let mut part = gaussian_part(precision_m, gradient, &rows, &slack, &tau, &nu, 0)?;
        let mut previous_step = f64::INFINITY;
        let mut fraction = 1.0_f64;
        let mut largest_fraction = 1.0_f64;
        let mut sweeps = 0;
        loop {
            sweeps += 1;
            let mode_sites =
                ModeSites { precision_m, gradient, rows: &rows, slack: &slack, growth, sweep: sweeps };
            let (step, moved) = sweep_sites(&mode_sites, &mut part, &mut tau, &mut nu, fraction)?;
            part = gaussian_part(precision_m, gradient, &rows, &slack, &tau, &nu, sweeps)?;
            if !step.is_finite() {
                return Err(ConeLaplaceRefusal::NonFinite { what: "EP site update" });
            }
            let (mut value, mut band) = price(&part, &tau, &nu, sweeps)?;
            let mut settled = step <= 1.0;
            // The sweeps stopped contracting. A damped sweep's change in `L` says nothing about how
            // far the sites are from their fixed point, since `L` is stationary there, so the
            // distance is measured instead: EP's Newton step `d = (I − ∂F/∂s)⁻¹(F(s) − s)` is the
            // first-order displacement to the fixed point, and `L(s + d) − L(s)` is `L`'s error at
            // `s` to second order ([`newton_probe`]). Where that is within the band `L` is computed
            // to, the sites are at the fixed point to `L`'s own resolution; otherwise the Newton step,
            // shortened until the EP map's residual falls, carries EP toward it (gam#3257), and only
            // Newton steps follow it. Far from the fixed point they can end where no step lowers the
            // residual. Then the sweeps go on from their own sites, since one that does not contract
            // would throw back what the steps gained, and with a smaller largest share, so that the
            // two cannot alternate forever.
            if !settled && !(step < previous_step) {
                let mut stepped: Option<(Array1<f64>, Array1<f64>, GaussianPart, f64, f64)> = None;
                loop {
                    let probe = match &stepped {
                        Some((tau, nu, part, value, band)) => {
                            newton_probe(&mode_sites, tau, nu, part, *value, *band)?
                        }
                        None => newton_probe(&mode_sites, &tau, &nu, &part, value, band)?,
                    };
                    match probe {
                        NewtonProbe::Settled { tau: next_tau, nu: next_nu, part: next_part, value_motion } => {
                            (tau, nu, part) = (next_tau, next_nu, next_part);
                            (value, band) = price(&part, &tau, &nu, sweeps)?;
                            band += value_motion;
                            settled = true;
                            break;
                        }
                        NewtonProbe::Stepped { tau, nu, part } => {
                            let (value, band) = price(&part, &tau, &nu, sweeps)?;
                            stepped = Some((tau, nu, part, value, band));
                        }
                        NewtonProbe::Unavailable => {
                            if stepped.is_some() {
                                largest_fraction = 0.5 * fraction;
                            }
                            break;
                        }
                    }
                }
            }
            if settled {
                return Ok(Self {
                    value,
                    log_det_half: 0.5 * part.log_det,
                    band,
                    normal_solves: rows.solves(&part.inverse),
                    rows,
                    sources: chosen.iter().map(|&i| distinct.sources[i]).collect(),
                    norms: chosen.iter().map(|&i| distinct.norms[i]).collect(),
                    caller_rows,
                    mode: beta.clone(),
                    tau,
                    nu,
                    inverse: part.inverse,
                    mean_offset: part.mean_offset,
                    variance: part.variance,
                    posterior_mean: part.posterior_mean,
                    condition_floor: part.condition_floor,
                    sweeps,
                    fraction,
                    lifted: None,
                    site_motion_system: std::sync::OnceLock::new(),
                });
            }
            if !moved {
                return Err(ConeLaplaceRefusal::NotContracting { sweeps, fraction, step });
            }
            // The change need not fall monotonically: on strongly correlated rows it can grow for
            // one sweep and then contract geometrically, so the share each later site takes of its
            // full update follows the sweeps ([`next_fraction`]).
            fraction = next_fraction(fraction, step, previous_step).min(largest_fraction);
            previous_step = step;
        }
    }

    /// `L = ½ln|M| + C`.
    pub fn value(&self) -> f64 {
        self.value
    }

    /// `½ln|Λ|` for `Λ = M + AᵀT̃A` at the fixed point, which a criterion prices by itself.
    pub fn log_det_half(&self) -> f64 {
        self.log_det_half
    }

    /// `L − ½ln|Λ|`.
    pub fn share(&self) -> f64 {
        self.value - self.log_det_half
    }

    /// The band `L` is known to: its terms' accumulated rounding, the forward error its
    /// Cholesky-read pieces carry through `Λ`'s conditioning, and, where EP settled by its Newton
    /// step, how far that step still moved `L` (gam#4573).
    pub fn value_band(&self) -> f64 {
        self.band
    }

    /// The rows of `Λ − M`: `AᵀT̃A`, and what was added along the binding normals. They are never
    /// read off `Λ`, whose own rounding a strong penalty in `M` can lift above them.
    pub fn added_rows(&self) -> SignedRows {
        let sites = SignedRows::of(&self.tau, &self.rows);
        match &self.lifted {
            Some(lifted) => sites.and(&lifted.added_rows()),
            None => sites,
        }
    }

    /// `Λ⁻¹`.
    pub fn laplace_precision_inverse(&self) -> &Array2<f64> {
        &self.inverse
    }

    /// `δ̄ = Λ⁻¹h`.
    pub fn mean_offset(&self) -> &Array1<f64> {
        &self.mean_offset
    }

    /// `R = Λ⁻¹Aᵀ`, `p × q`.
    pub fn normal_solves(&self) -> &Array2<f64> {
        &self.normal_solves
    }

    /// The vectors a pair's second precision drift `M̈` is read on, one per column: `δ̄`, then one for
    /// each direction off the face whose curvature was lifted.
    pub fn pair_loads(&self) -> Array2<f64> {
        let mean = self.mean_offset.view().insert_axis(Axis(1));
        match &self.lifted {
            Some(lifted) => ndarray::concatenate![Axis(1), mean, lifted.loads().view()],
            None => mean.to_owned(),
        }
    }

    /// Rows inside the horizon.
    pub fn retained_rows(&self) -> usize {
        self.rows.nrows()
    }

    /// EP sweeps at this mode, in the last round of the row selection.
    pub fn sweeps(&self) -> usize {
        self.sweeps
    }

    /// The share of its full update each site took on the last sweep.
    pub fn ep_step_fraction(&self) -> f64 {
        self.fraction
    }

    /// `Ȧ` and `ḃ` on the retained rows at unit scale, from the caller's rates at its own row scale.
    fn retained_rate(&self, motion: &ConeRowMotion) -> Result<(Array2<f64>, Array1<f64>), ConeLaplaceRefusal> {
        let p = self.mode.len();
        if motion.rows.dim() != (self.caller_rows, p) || motion.bounds.len() != self.caller_rows {
            return Err(ConeLaplaceRefusal::Dimension {
                reason: format!(
                    "row motion {:?} and bound motion {} against {} rows over {p} coefficients",
                    motion.rows.dim(),
                    motion.bounds.len(),
                    self.caller_rows
                ),
            });
        }
        if motion.rows.iter().chain(motion.bounds.iter()).any(|value| !value.is_finite()) {
            return Err(ConeLaplaceRefusal::NonFinite { what: "constraint row or bound motion" });
        }
        let rows = unit_row_rates(&motion.rows, &self.sources, &self.norms);
        let bounds = Array1::from_shape_fn(self.rows.nrows(), |i| motion.bounds[self.sources[i]] / self.norms[i]);
        Ok((rows, bounds))
    }

    /// `T̃A`.
    fn site_weighted_rows(&self) -> Array2<f64> {
        &self.rows.matrix * &self.tau.view().insert_axis(Axis(1))
    }

    /// `Σ_i τ̃_i x_iᵀy_i` over the columns of two `p × q` matrices.
    fn site_weighted_column_dot(&self, x: &Array2<f64>, y: &Array2<f64>) -> f64 {
        (0..self.rows.nrows()).map(|i| self.tau[i] * x.column(i).dot(&y.column(i))).sum()
    }

    /// First derivative of `L` less the criterion's trace `½tr(Λ⁻¹Ṁ)` along one coordinate, with
    /// the rates its pairs reuse.
    pub fn first_order(&self, motion: &ConeLaplaceMotion) -> Result<ConeLaplaceFirstOrder, ConeLaplaceRefusal> {
        let q = self.rows.nrows();
        let site_residual = &self.nu - &(&self.tau * &self.posterior_mean);
        let mut slack_rate = self.rows.dot(&motion.mode_response);
        let row_rate = match &motion.constraint_rate {
            None => None,
            Some(constraint_rate) => {
                let (rows, bounds) = self.retained_rate(constraint_rate)?;
                slack_rate += &(rows.dot(&(&self.mode + &self.mean_offset)) - &bounds);
                let solved = fast_abt(&self.inverse, &rows);
                Some(RetainedRowRate { rows, solved })
            }
        };
        // What was added to `M` along the binding normals moves too, and the criterion's trace does
        // not see it.
        let mut precision_rate_on_mean = motion.precision_rate_on_mean.clone();
        let mut precision_rate_on_normals = motion.precision_rate_on_normals.clone();
        let mut lift_trace = 0.0;
        let lift_rate = self.lifted.as_ref().map(|lifted| {
            let (sources, norms) = lifted.sources();
            let rows = motion.constraint_rate.as_ref().map(|rate| unit_row_rates(&rate.rows, sources, norms));
            let rate = lifted.rate(&motion.gradient_rate, &motion.precision_rate_on_normals, rows);
            let drift = lifted.drift(&rate);
            precision_rate_on_mean += &drift.dot(&self.mean_offset);
            precision_rate_on_normals += &drift.dot(&self.normal_solves);
            lift_trace = 0.5 * (&self.inverse * &drift).sum();
            rate
        });
        let tau_slack_rate = &self.tau * &slack_rate;
        // `δ̄̇ = Λ⁻¹(ḣ − Λ̇δ̄) = Λ⁻¹(−ġ − Ṁδ̄ − AᵀT̃e + Ȧᵀ(ν̃ − T̃ū))` at fixed sites.
        let mut rhs = -&motion.gradient_rate - &self.rows.t().dot(&tau_slack_rate) - &precision_rate_on_mean;
        if let Some(rate) = &row_rate {
            rhs += &rate.rows.t().dot(&site_residual);
        }
        let mean_offset_rate = self.inverse.dot(&rhs);
        let posterior_mean_rate = self.rows.dot(&mean_offset_rate) + &slack_rate;
        let mut derivative = self.mean_offset.dot(&motion.gradient_rate)
            + 0.5 * self.mean_offset.dot(&precision_rate_on_mean)
            + lift_trace
            - site_residual.dot(&slack_rate);
        // The diagonal of the fixed-site `dΣ_u = ȦR + RᵀȦᵀ − RᵀΛ̇R`: `−r_jᵀṀr_j`, and where the rows
        // move `2C_jj − 2Σ_i τ̃_iΣ_ijC_ij`. Half of it is the trace term's rate in `τ̃_j`.
        let mut sigma_rate = Array1::from_shape_fn(q, |j| {
            -self.normal_solves.column(j).dot(&precision_rate_on_normals.column(j))
        });
        let mut nu_partial = self.normal_solves.t().dot(&motion.gradient_rate)
            + self.normal_solves.t().dot(&precision_rate_on_mean)
            - &slack_rate
            + self.rows.dot(&self.normal_solves.dot(&tau_slack_rate));
        if let Some(rate) = &row_rate {
            // With `C = ȦR`, `Σ_i τ̃_iΣ_ijC_ij = r_jᵀ(AᵀT̃Ȧ)r_j`.
            let weighted =
                fast_ab(&fast_atb(&self.site_weighted_rows(), &rate.rows), &self.normal_solves);
            for j in 0..q {
                let solve = self.normal_solves.column(j);
                let own = rate.rows.row(j).dot(&solve);
                derivative += self.tau[j] * own;
                sigma_rate[j] += 2.0 * (own - solve.dot(&weighted.column(j)));
            }
            nu_partial -= &self.normal_solves.t().dot(&rate.rows.t().dot(&site_residual));
        }
        let tau_partial = 0.5 * &sigma_rate - &(&self.posterior_mean * &nu_partial);
        let (tau_rate, nu_rate) = self.site_motion(&sigma_rate, &posterior_mean_rate)?;
        if !derivative.is_finite() {
            return Err(ConeLaplaceRefusal::NonFinite { what: "first-order share" });
        }
        Ok(ConeLaplaceFirstOrder {
            derivative,
            mode_response: motion.mode_response.clone(),
            gradient_rate: motion.gradient_rate.clone(),
            precision_rate_on_mean,
            precision_rate_on_normals,
            row_rate,
            lift_rate,
            slack_rate,
            mean_offset_rate,
            posterior_mean_rate,
            tau_partial,
            nu_partial,
            tau_rate,
            nu_rate,
        })
    }

    /// Everything in `d²L/dθ_kdθ_l` except the criterion's fixed-site log-determinant Hessian
    /// `½tr(Λ⁻¹M̈_kl) − ½tr(Λ⁻¹Ṁ_lΛ⁻¹Ṁ_k)`: the rest of the fixed-site second derivative, the row
    /// motion's share of `½tr(Λ⁻¹Λ̈) − ½tr(Λ⁻¹Λ̇_lΛ⁻¹Λ̇_k)` included, and the sites' motion through
    /// the whole first derivative, the trace term included.
    pub fn second_order(
        &self,
        first_k: &ConeLaplaceFirstOrder,
        first_l: &ConeLaplaceFirstOrder,
        pair: &ConeLaplacePairMotion,
    ) -> Result<f64, ConeLaplaceRefusal> {
        let q = self.rows.nrows();
        let site_residual = &self.nu - &(&self.tau * &self.posterior_mean);
        // `ė_kl = Aβ̈ + Ä(β̂ + δ̄) − b̈ + Ȧ_lβ̂̇_k + Ȧ_k(β̂̇_l + δ̄̇_l)`.
        let mut slack_pair_rate = self.rows.dot(&pair.mode_response);
        let mut trace = 0.0;
        if let Some(constraint_rate) = &pair.constraint_rate {
            let (rows, bounds) = self.retained_rate(constraint_rate)?;
            slack_pair_rate += &(rows.dot(&(&self.mode + &self.mean_offset)) - &bounds);
            // `½tr(Λ⁻¹(ÄᵀT̃A + AᵀT̃Ä)) = Σ_i τ̃_i ä_iᵀr_i`.
            trace += (0..q).map(|i| self.tau[i] * rows.row(i).dot(&self.normal_solves.column(i))).sum::<f64>();
        }
        if let Some(rate_l) = &first_l.row_rate {
            slack_pair_rate += &rate_l.rows.dot(&first_k.mode_response);
            // `−½tr(Λ⁻¹(Ȧ_lᵀT̃A + AᵀT̃Ȧ_l)Λ⁻¹Ṁ_k) = −Σ_i τ̃_i (Ṁ_kr_i)ᵀΛ⁻¹ȧ_{l,i}`.
            trace -= self.site_weighted_column_dot(&first_k.precision_rate_on_normals, &rate_l.solved);
        }
        if let Some(rate_k) = &first_k.row_rate {
            slack_pair_rate += &rate_k.rows.dot(&(&first_l.mode_response + &first_l.mean_offset_rate));
            // The rate of `tr(T̃Ȧ_kR)` through `Ṙ = −Λ⁻¹Ṁ_lR` along `l`'s precision drift.
            trace -= self.site_weighted_column_dot(&rate_k.solved, &first_l.precision_rate_on_normals);
        }
        if let (Some(rate_k), Some(rate_l)) = (&first_k.row_rate, &first_l.row_rate) {
            // The rest of the rate of `tr(T̃Ȧ_kR)`, `Ṙ = Λ⁻¹Ȧ_lᵀ − Λ⁻¹(Ȧ_lᵀT̃A + AᵀT̃Ȧ_l)R`:
            // `Σ_i τ̃_i (B − BT̃Σ_u − C_kT̃C_l)_ii` with `B = Ȧ_kΛ⁻¹Ȧ_lᵀ`.
            // `C_l = Ȧ_lR` and `Σ_u = AR`, so both products over sites read through `R`.
            let weighted_solves = &self.normal_solves * &self.tau;
            let through = fast_ab(&rate_l.solved, &self.site_weighted_rows())
                + fast_ab(&weighted_solves, &rate_l.rows);
            let sites = fast_ab(&rate_k.rows, &through);
            for i in 0..q {
                let own = rate_k.rows.row(i).dot(&rate_l.solved.column(i));
                trace += self.tau[i] * (own - sites.row(i).dot(&self.normal_solves.column(i)));
            }
        }
        let fixed_sites = trace
            + first_l.mean_offset_rate.dot(&first_k.gradient_rate)
            + self.mean_offset.dot(&pair.gradient_rate)
            + first_l.mean_offset_rate.dot(&first_k.precision_rate_on_mean)
            + 0.5 * self.mean_offset.dot(&pair.precision_rate_on_loads.column(0))
            + (&self.tau * &first_l.posterior_mean_rate).dot(&first_k.slack_rate)
            - site_residual.dot(&slack_pair_rate);
        let sites = first_k.tau_partial.dot(&first_l.tau_rate) + first_k.nu_partial.dot(&first_l.nu_rate);
        let lift = match (&self.lifted, &first_k.lift_rate, &first_l.lift_rate) {
            (Some(lifted), Some(rate_k), Some(rate_l)) => {
                let (sources, norms) = lifted.sources();
                lifted.second_order(
                    rate_k,
                    rate_l,
                    &pair.gradient_rate,
                    &pair.precision_rate_on_loads.slice(s![.., 1..]).to_owned(),
                    pair.constraint_rate.as_ref().map(|rate| unit_row_rates(&rate.rows, sources, norms)),
                )
            }
            _ => 0.0,
        };
        let second = fixed_sites + sites + lift;
        if !second.is_finite() {
            return Err(ConeLaplaceRefusal::NonFinite { what: "second-order share" });
        }
        Ok(second)
    }

    /// The sites' motion `(τ̃̇, ν̃̇)` along a direction that moves the posterior of `u` by
    /// `dΣ_jj = sigma_rate[j]` and `dū = mean_rate` at fixed sites, from `(I − ∂F/∂s) ds = ∂F/∂θ dθ`.
    fn site_motion(
        &self,
        sigma_rate: &Array1<f64>,
        mean_rate: &Array1<f64>,
    ) -> Result<(Array1<f64>, Array1<f64>), ConeLaplaceRefusal> {
        let q = self.rows.nrows();
        if q == 0 {
            return Ok((Array1::zeros(0), Array1::zeros(0)));
        }
        let system = self.linearized_fixed_point()?;
        let mut rhs = Array1::<f64>::zeros(2 * q);
        for j in 0..q {
            let s_jj = self.variance[j];
            let s2 = s_jj * s_jj;
            let [dt_dtc, dt_dnc, dn_dtc, dn_dnc] = system.jacobians[j];
            let dtc = -sigma_rate[j] / s2;
            let dnc = mean_rate[j] / s_jj - self.posterior_mean[j] * sigma_rate[j] / s2;
            rhs[j] = dt_dtc * dtc + dt_dnc * dnc;
            rhs[q + j] = dn_dtc * dtc + dn_dnc * dnc;
        }
        self.solve_linearized_fixed_point(&system.solver, &mut rhs);
        Ok((rhs.slice(s![0..q]).to_owned(), rhs.slice(s![q..2 * q]).to_owned()))
    }

    /// The EP map's linearization at these sites, read off their posterior.
    fn fixed_point(&self) -> SiteFixedPoint<'_> {
        SiteFixedPoint {
            rows: &self.rows,
            variance: &self.variance,
            posterior_mean: &self.posterior_mean,
            normal_solves: &self.normal_solves,
            tau: &self.tau,
            nu: &self.nu,
            condition_floor: self.condition_floor,
            sweep: self.sweeps,
        }
    }

    /// Overwrite `rhs = [τ̃ block; ν̃ block]` with `(I − ∂F/∂s)⁻¹rhs`.
    fn solve_linearized_fixed_point(&self, solver: &SiteMotionSolver, rhs: &mut Array1<f64>) {
        self.fixed_point().solve(solver, rhs);
    }

    /// The site partials and the factored linearized fixed point `I − ∂F/∂s`, formed once for these
    /// sites, by the cheaper of its two exact routes. Per unit site change the posterior of `u` moves
    /// by `dΣ/dτ̃_k = −Σ_{:k}Σ_{k:}`, `dū/dτ̃_k = −Σ_{:k}ū_k` and `dū/dν̃_k = Σ_{:k}`, and site `j`
    /// reads the cavity `(1/Σ_jj − τ̃_j, ū_j/Σ_jj − ν̃_j)`.
    fn linearized_fixed_point(&self) -> Result<&SiteMotionSystem, ConeLaplaceRefusal> {
        self.site_motion_system
            .get_or_init(|| self.fixed_point().form(SiteMotionRoute::cheaper(&self.rows)))
            .as_ref()
            .map_err(|refusal| refusal.clone())
    }
}

/// The EP map `F` at one set of sites, through the posterior those sites give: what its
/// linearization `I − ∂F/∂s` reads. The sites' own motion along an outer coordinate solves it
/// ([`ConeLaplace::first_order`]), and so does EP's Newton step toward the fixed point
/// ([`ConeLaplace::converge`]).
struct SiteFixedPoint<'a> {
    rows: &'a ConstraintRows,
    variance: &'a Array1<f64>,
    posterior_mean: &'a Array1<f64>,
    normal_solves: &'a Array2<f64>,
    tau: &'a Array1<f64>,
    nu: &'a Array1<f64>,
    condition_floor: f64,
    sweep: usize,
}

impl SiteFixedPoint<'_> {
    /// Overwrite `rhs = [τ̃ block; ν̃ block]` with `(I − ∂F/∂s)⁻¹rhs`.
    fn solve(&self, solver: &SiteMotionSolver, rhs: &mut Array1<f64>) {
        let (q, p) = self.rows.dim();
        match solver {
            SiteMotionSolver::Direct(factor) => factor.solve_in_place(array1_to_col_matmut(rhs)),
            SiteMotionSolver::Capacitance { pairs, site_inverse, coupling, factor } => {
                let quad = pairs.len();
                // x₀ = (I + D)⁻¹rhs.
                let mut x_tau = Array1::<f64>::zeros(q);
                let mut x_nu = Array1::<f64>::zeros(q);
                for j in 0..q {
                    let a = site_inverse[j];
                    x_tau[j] = a[0] * rhs[j] + a[1] * rhs[q + j];
                    x_nu[j] = a[2] * rhs[j] + a[3] * rhs[q + j];
                }
                // V x₀ = [upper(Aᵀdiag(x_τ)A); Aᵀ(x_ν − ū∘x_τ)].
                let gram = self.rows.gram(&x_tau);
                let mut moved = Array1::<f64>::zeros(quad + p);
                for (value, &pair) in moved.iter_mut().zip(pairs) {
                    *value = gram[pair];
                }
                let linear = self.rows.t().dot(&(&x_nu - &(self.posterior_mean * &x_tau)));
                moved.slice_mut(s![quad..]).assign(&linear);
                factor.solve_in_place(array1_to_col_matmut(&mut moved));
                // ds = x₀ + P R_d z, with R_d reading (−w_jᵀZw_j, w_jᵀz) off each site.
                let mut z_matrix = Array2::<f64>::zeros((p, p));
                for (&value, &(a, c)) in moved.iter().zip(pairs) {
                    z_matrix[[a, c]] = value;
                    z_matrix[[c, a]] = value;
                }
                let z_linear = moved.slice(s![quad..]);
                let quadratic = fast_ab(&z_matrix, self.normal_solves);
                for j in 0..q {
                    let w = self.normal_solves.column(j);
                    let read_variance = -quadratic.column(j).dot(&w);
                    let read_mean = w.dot(&z_linear);
                    let [p00, p01, p10, p11] = coupling[j];
                    rhs[j] = x_tau[j] + p00 * read_variance + p01 * read_mean;
                    rhs[q + j] = x_nu[j] + p10 * read_variance + p11 * read_mean;
                }
            }
        }
    }

    fn form(&self, route: SiteMotionRoute) -> Result<SiteMotionSystem, ConeLaplaceRefusal> {
        let (q, p) = self.rows.dim();
        let (variance, mean) = (self.variance, self.posterior_mean);
        let mut jacobians = Vec::with_capacity(q);
        for j in 0..q {
            let s_jj = variance[j];
            let tau_c = 1.0 / s_jj - self.tau[j];
            let nu_c = mean[j] / s_jj - self.nu[j];
            jacobians.push(
                site_update(j, tau_c, nu_c, self.tau[j], s_jj, self.condition_floor, self.sweep)?.jacobian,
            );
        }
        let solver = match route {
            SiteMotionRoute::Direct => {
                let sigma = symmetrize(&fast_ab(&self.rows.matrix, self.normal_solves));
                let mut system = Array2::<f64>::eye(2 * q);
                for j in 0..q {
                    let [dt_dtc, dt_dnc, dn_dtc, dn_dnc] = jacobians[j];
                    let s_jj = variance[j];
                    let s2 = s_jj * s_jj;
                    let cavity_rate =
                        |d_sjj: f64, d_mean: f64| -> (f64, f64) { (-d_sjj / s2, d_mean / s_jj - mean[j] * d_sjj / s2) };
                    for k in 0..q {
                        let (dtc, dnc) = cavity_rate(-sigma[[j, k]] * sigma[[j, k]], -sigma[[j, k]] * mean[k]);
                        let dtc = if k == j { dtc - 1.0 } else { dtc };
                        system[[j, k]] -= dt_dtc * dtc + dt_dnc * dnc;
                        system[[q + j, k]] -= dn_dtc * dtc + dn_dnc * dnc;
                        let (dtc, dnc) = cavity_rate(0.0, sigma[[j, k]]);
                        let dnc = if k == j { dnc - 1.0 } else { dnc };
                        system[[j, q + k]] -= dt_dtc * dtc + dt_dnc * dnc;
                        system[[q + j, q + k]] -= dn_dtc * dtc + dn_dnc * dnc;
                    }
                }
                // Factored once and solved per direction: an explicit inverse would cost `O(q³)`
                // more work and `O(q²)` more memory for nothing a solve does not already give.
                SiteMotionSolver::Direct(FaerLu::new(FaerArrayView::new(&system).as_ref()).map_err(|column| {
                    ConeLaplaceRefusal::Singular {
                        reason: format!(
                            "the linearized EP fixed point has no pivot in column {column} of {}",
                            2 * q
                        ),
                    }
                })?)
            }
            SiteMotionRoute::Capacitance => {
                let pairs = coupled_pairs(self.rows);
                let quad = pairs.len();
                let m = quad + p;
                let mut site_inverse = Vec::with_capacity(q);
                let mut coupling = Vec::with_capacity(q);
                for j in 0..q {
                    let [d00, d01, d10, d11] = jacobians[j];
                    let (a00, a01, a10, a11) = (1.0 + d00, d01, d10, 1.0 + d11);
                    let det = a00 * a11 - a01 * a10;
                    if !(det != 0.0 && det.is_finite()) {
                        return Err(ConeLaplaceRefusal::Singular {
                            reason: format!("the EP site map at row {j} has determinant {det:e}"),
                        });
                    }
                    let inverse = [a11 / det, -a01 / det, -a10 / det, a00 / det];
                    let s_jj = variance[j];
                    let s2 = s_jj * s_jj;
                    let (c00, c01, c10, c11) = (-1.0 / s2, 0.0, -mean[j] / s2, 1.0 / s_jj);
                    let dc = [
                        d00 * c00 + d01 * c10,
                        d00 * c01 + d01 * c11,
                        d10 * c00 + d11 * c10,
                        d10 * c01 + d11 * c11,
                    ];
                    coupling.push([
                        inverse[0] * dc[0] + inverse[1] * dc[2],
                        inverse[0] * dc[1] + inverse[1] * dc[3],
                        inverse[2] * dc[0] + inverse[3] * dc[2],
                        inverse[2] * dc[1] + inverse[3] * dc[3],
                    ]);
                    site_inverse.push(inverse);
                }
                // `I_m − Σ_j V_jP_jR_{d,j}`, where site j's columns of V are
                // τ̃_j → [upper(a_ja_jᵀ); −ū_ja_j] and ν̃_j → [0; a_j], and its rows of R_d read
                // (dΣ_jj, dū_j) as [−(2 − δ_ac)w_aw_c; 0] and [0; w_j]. The sites of a group move
                // only the coordinates that the group reads. It is accumulated over blocks of `p`
                // sites, so no intermediate is larger than `m × p`.
                let mut capacitance = Array2::<f64>::eye(m);
                for group in &self.rows.groups {
                    let own = group.pairs(&pairs);
                    let moved: Vec<usize> = own
                        .iter()
                        .map(|&(index, ..)| index)
                        .chain(group.support.iter().map(|&a| quad + a))
                        .collect();
                    for (reads, start) in
                        group.reads.axis_chunks_iter(Axis(0), p).zip(group.rows.clone().step_by(p))
                    {
                        let n = reads.nrows();
                        let solves = self.normal_solves.slice(s![.., start..start + n]).reversed_axes();
                        let mut through_variance = Array2::<f64>::zeros((moved.len(), n));
                        let mut through_mean = through_variance.clone();
                        let mut spread = Array2::<f64>::zeros((n, quad));
                        for (i, row) in reads.rows().into_iter().enumerate() {
                            let [p00, p01, p10, p11] = coupling[start + i];
                            let mean = mean[start + i];
                            for (k, &(_, a, c)) in own.iter().enumerate() {
                                through_variance[[k, i]] = -p00 * row[a] * row[c];
                                through_mean[[k, i]] = p01 * row[a] * row[c];
                            }
                            for (k, &read) in row.iter().enumerate() {
                                through_variance[[own.len() + k, i]] = (p00 * mean - p10) * read;
                                through_mean[[own.len() + k, i]] = (p11 - p01 * mean) * read;
                            }
                            let w = solves.row(i);
                            for (value, &(a, c)) in spread.row_mut(i).iter_mut().zip(&pairs) {
                                *value = if a == c { w[a] * w[a] } else { 2.0 * w[a] * w[c] };
                            }
                        }
                        let on_pairs = fast_ab(&through_variance, &spread);
                        let on_means = fast_ab(&through_mean, &solves);
                        for (k, &index) in moved.iter().enumerate() {
                            let mut row = capacitance.row_mut(index);
                            row.slice_mut(s![..quad]).scaled_add(-1.0, &on_pairs.row(k));
                            row.slice_mut(s![quad..]).scaled_add(-1.0, &on_means.row(k));
                        }
                    }
                }
                let factor = FaerLu::new(FaerArrayView::new(&capacitance).as_ref()).map_err(|column| {
                    ConeLaplaceRefusal::Singular {
                        reason: format!("the EP site system's capacitance has no pivot in column {column} of {m}"),
                    }
                })?;
                SiteMotionSolver::Capacitance { pairs, site_inverse, coupling, factor }
            }
        };
        Ok(SiteMotionSystem { jacobians, solver })
    }
}

#[cfg(test)]
mod tests;
