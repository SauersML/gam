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
//! Rows repeated exactly enter once: they are one half-space, and EP would count each copy's
//! truncation. A family that declares its cone over the data rows repeats a row for every tie.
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
//! - **The trace term** is the log-determinant trace a criterion takes on `Λ`, the precision that
//!   [`ConeLaplace::laplace_precision`] returns. [`ConeLaplace::first_order`] returns the rest,
//!   the derivative of the share `L − ½ln|Λ|`.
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
use faer::Side;
use gam_linalg::faer_ndarray::{FaerArrayView, FaerCholesky, FaerLu, array1_to_col_matmut};
use gam_math::gaussian_reciprocal::half_line_gaussian_log_jet;
use gam_math::probability::standard_normal_quantile;
use gam_math::roundoff::accumulation_growth;
use ndarray::linalg::general_mat_mul;
use ndarray::{Array1, Array2, Axis, s};

/// Sites an EP sweep moves between two updates of `Λ⁻¹`. The sites of a block still read each
/// other's moves; the block only turns the `O(p²)` work per site into matrix products.
const SWEEP_BLOCK: usize = 32;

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

fn symmetrized(matrix: &Array2<f64>) -> Array2<f64> {
    let n = matrix.nrows();
    Array2::from_shape_fn((n, n), |(i, j)| 0.5 * (matrix[[i, j]] + matrix[[j, i]]))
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
    precision: Array2<f64>,
    inverse: Array2<f64>,
    log_det: f64,
    h: Array1<f64>,
    mean_offset: Array1<f64>,
    normal_solves: Array2<f64>,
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
    precision: Array2<f64>,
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
    rows: &Array2<f64>,
    slack: &Array1<f64>,
    tau: &Array1<f64>,
    nu: &Array1<f64>,
    sweep: usize,
) -> Result<SitePrecision, ConeLaplaceRefusal> {
    let p = precision_m.nrows();
    let q = rows.nrows();
    let moved: Vec<usize> = (0..q).filter(|&i| tau[i] != 0.0).collect();
    let moved_rows = rows.select(Axis(0), &moved);
    let weighted = &moved_rows * &tau.select(Axis(0), &moved).insert_axis(Axis(1));
    let precision = symmetrized(&(precision_m + &moved_rows.t().dot(&weighted)));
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
    let inverse = symmetrized(&factor.solve_mat(&Array2::<f64>::eye(p)));
    let shift = Array1::from_shape_fn(q, |i| nu[i] - tau[i] * slack[i]);
    let h = rows.t().dot(&shift) - gradient;
    let mean_offset = factor.solvevec(&h);
    if !(log_det.is_finite() && mean_offset.iter().all(|value| value.is_finite())) {
        return Err(ConeLaplaceRefusal::NonFinite { what: "posterior of the sites" });
    }
    let lower = factor.lower_triangular().mapv(f64::abs);
    let factor_product = lower.dot(&lower.t());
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
    Ok(SitePrecision { precision, inverse, log_det, h, mean_offset, condition_floor, value_forward_error })
}

fn gaussian_part(
    precision_m: &Array2<f64>,
    gradient: &Array1<f64>,
    rows: &Array2<f64>,
    slack: &Array1<f64>,
    tau: &Array1<f64>,
    nu: &Array1<f64>,
    sweep: usize,
) -> Result<GaussianPart, ConeLaplaceRefusal> {
    let SitePrecision { precision, inverse, log_det, h, mean_offset, condition_floor, value_forward_error } =
        site_precision(precision_m, gradient, rows, slack, tau, nu, sweep)?;
    let normal_solves = inverse.dot(&rows.t());
    let variance = (rows * &normal_solves.t()).sum_axis(Axis(1));
    let posterior_mean = rows.dot(&mean_offset) + slack;
    if !variance.iter().all(|value| value.is_finite()) {
        return Err(ConeLaplaceRefusal::NonFinite { what: "posterior of the sites" });
    }
    Ok(GaussianPart {
        precision,
        inverse,
        log_det,
        h,
        mean_offset,
        normal_solves,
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
    /// direct LU costs `(2/3)(2q)³`, the capacitance `2q·m²` to form and `(2/3)m³` to factor. Both
    /// are exact, so the choice moves cost and rounding, not the quantity. The capacitance is also
    /// the one whose memory, `m²` against `(2q)²`, stays bounded as `q` grows to the full
    /// constraint count.
    fn cheaper(rows: &Array2<f64>) -> Self {
        let (q, m) = (rows.nrows() as f64, (coupled_pairs(rows).len() + rows.ncols()) as f64);
        let direct = 2.0 / 3.0 * (2.0 * q).powi(3);
        let capacitance = 2.0 * q * m * m + 2.0 / 3.0 * m.powi(3);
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
    rows: Array2<f64>,
    /// The caller's row each was read from, its norm there, and how many rows the caller passed.
    sources: Vec<usize>,
    norms: Vec<f64>,
    caller_rows: usize,
    /// `β̂`.
    mode: Array1<f64>,
    tau: Array1<f64>,
    nu: Array1<f64>,
    precision: Array2<f64>,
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

/// The distinct unit rows of `rows · β ≥ bounds`, one per half-space.
struct DistinctRows {
    units: Vec<Array1<f64>>,
    /// The slack of each at `β`, with its rounding band.
    slacks: Vec<f64>,
    slack_bands: Vec<f64>,
    /// The caller's row each was first read from, and that row's norm.
    sources: Vec<usize>,
    norms: Vec<f64>,
}

fn distinct_unit_rows(rows: &Array2<f64>, bounds: &Array1<f64>, beta: &Array1<f64>) -> DistinctRows {
    let mut units = Vec::new();
    let mut slacks = Vec::new();
    let mut slack_bands = Vec::new();
    let mut sources = Vec::new();
    let mut norms = Vec::new();
    let mut half_spaces = std::collections::HashSet::<Vec<u64>>::new();
    let p = beta.len();
    for row in 0..rows.nrows() {
        let norm = rows.row(row).dot(&rows.row(row)).sqrt();
        if !(norm > 0.0) {
            continue;
        }
        let unit = rows.row(row).mapv(|value| value / norm);
        let bound = bounds[row] / norm;
        // A row repeated exactly bounds the same half-space, and an intersection holds it once.
        let half_space: Vec<u64> =
            unit.iter().chain(std::iter::once(&bound)).map(|value| (value + 0.0).to_bits()).collect();
        if !half_spaces.insert(half_space) {
            continue;
        }
        let evaluated: f64 = unit.iter().zip(beta.iter()).map(|(a, b)| (a * b).abs()).sum();
        slacks.push(unit.dot(beta) - bound);
        slack_bands.push(accumulation_growth(p + 1) * (evaluated + bound.abs()));
        units.push(unit);
        sources.push(row);
        norms.push(norm);
    }
    DistinctRows { units, slacks, slack_bands, sources, norms }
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
    let gram = symmetrized(&zero_rows.dot(&zero_rows.t()));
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

/// How EP damps its site updates from one sweep to the next (gam#3257). [`RecoveringDamping`] is
/// the rule EP runs; the seam exists so a test can run a superseded rule through the same sweep.
trait EpDampingRule {
    /// The share of its full update every site takes on the next sweep, after a sweep whose full
    /// update moved the sites `step` rounding units against `previous_step` on the sweep before.
    fn next_fraction(&self, fraction: f64, step: f64, previous_step: f64) -> f64;
}

/// Halve the share after a sweep whose full update did not shrink and double it back, up to the
/// whole update, after one that did.
///
/// Neither rule moves a fixed point: a damped sweep takes `(1 − f)·s + f·u(s)` at each site, which
/// equals `s` exactly when `u(s) = s`, for every `f` in `(0, 1]`. The damping sets only the rate,
/// about `f` of a full sweep's contraction per sweep, so a share that is never restored keeps EP
/// crawling long after the transient that cut it has passed. Near its fixed point `step` is
/// measured in rounding units and fluctuates, and under a halve-only rule each non-decrease was
/// another permanent halving (to `2⁻³⁷` on the #3257 fit). Where the sweeps stop contracting, EP
/// takes its Newton step instead ([`newton_probe`]).
struct RecoveringDamping;

impl EpDampingRule for RecoveringDamping {
    fn next_fraction(&self, fraction: f64, step: f64, previous_step: f64) -> f64 {
        if step < previous_step {
            (2.0 * fraction).min(1.0)
        } else {
            0.5 * fraction
        }
    }
}

/// The mode-side inputs every EP posterior is formed from: `M`, `∇F(β̂)`, and the retained unit rows
/// with their slacks; with the growth factor a site's formation is rounded by, and the sweep being
/// run, which the refusals name.
struct ModeSites<'a> {
    precision_m: &'a Array2<f64>,
    gradient: &'a Array1<f64>,
    rows: &'a Array2<f64>,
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
/// `δ̄ ← δ̄ + w(Δν̃ − Δτ̃ ū_j)/(1 + Δτ̃ Σ_jj)`. A site costs `O(p²)`, where carrying the `q × q`
/// covariance of the rows would cost `O(q²)` and `q` is in the thousands on a
/// transformation-normal monotonicity system. Within a block the later sites' `w` and `Σ_jk` take
/// each move at once, and `Λ⁻¹` takes the block's moves together.
fn sweep_sites(
    mode: &ModeSites<'_>,
    part: &mut GaussianPart,
    tau: &mut Array1<f64>,
    nu: &mut Array1<f64>,
    fraction: f64,
) -> Result<(f64, bool), ConeLaplaceRefusal> {
    let (q, sweep) = (tau.len(), mode.sweep);
    let relative = |delta: f64, rounding: f64| if delta == 0.0 { 0.0 } else { delta.abs() / rounding };
    let (mut step, mut moved) = (0.0_f64, false);
    for start in (0..q).step_by(SWEEP_BLOCK) {
        let block = mode.rows.slice(s![start..(start + SWEEP_BLOCK).min(q), ..]);
        let mut solves = block.dot(&part.inverse);
        let mut covariance = solves.dot(&block.t());
        let mut moves = Array2::<f64>::zeros(solves.dim());
        for i in 0..block.nrows() {
            let j = start + i;
            let s_jj = covariance[[i, i]];
            let mean_j = block.row(i).dot(&part.mean_offset) + mode.slack[j];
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
            part.mean_offset.scaled_add((d_nu - d_tau * mean_j) / denominator, &solved);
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
        general_mat_mul(-1.0, &solves.t(), &moves, 1.0, &mut part.inverse);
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
    let point = SiteFixedPoint {
        rows: mode.rows,
        variance: &part.variance,
        posterior_mean: &part.posterior_mean,
        normal_solves: &part.normal_solves,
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
        Self::evaluate_with_damping(rows, bounds, beta, gradient, precision, &RecoveringDamping)
    }

    /// [`Self::evaluate`] under a named EP damping rule.
    fn evaluate_with_damping(
        rows: &Array2<f64>,
        bounds: &Array1<f64>,
        beta: &Array1<f64>,
        gradient: &Array1<f64>,
        precision: &Array2<f64>,
        damping: &dyn EpDampingRule,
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
        let mut start_tau = vec![0.0_f64; total];
        let mut start_nu = vec![0.0_f64; total];
        for (k, &i) in zero.iter().enumerate() {
            if multipliers[k] > 0.0 {
                start_tau[i] = multipliers[k] * multipliers[k];
                start_nu[i] = 2.0 * multipliers[k];
            }
        }
        let all_rows = stack_rows(units, &(0..total).collect::<Vec<_>>(), p);
        let all_slack = Array1::from(slacks.clone());
        let SitePrecision { inverse: start_inverse, mean_offset: start_offset, .. } = site_precision(
            precision,
            gradient,
            &all_rows,
            &all_slack,
            &Array1::from(start_tau.clone()),
            &Array1::from(start_nu.clone()),
            0,
        )?;
        // Every row's standardized posterior slack `ū_i/√(a_iᵀΛ⁻¹a_i)`, read through one product
        // `AΛ⁻¹` over all the distinct rows, which number in the tens of thousands on a
        // transformation-normal monotonicity system, rather than through a matvec per row.
        let standardized = |inverse: &Array2<f64>, offset: &Array1<f64>| {
            let solved = all_rows.dot(inverse);
            let means = all_rows.dot(offset);
            Array1::from_shape_fn(total, |i| (means[i] + slacks[i]) / solved.row(i).dot(&all_rows.row(i)).sqrt())
        };
        let mode = ModeInputs { precision, gradient, beta, distinct: &distinct, caller_rows: rows.nrows() };
        let start_standardized = standardized(&start_inverse, &start_offset);
        let mut chosen: Vec<usize> =
            (0..total).filter(|&i| start_tau[i] > 0.0 || start_standardized[i] < horizon).collect();
        let mut tau: Vec<f64> = chosen.iter().map(|&i| start_tau[i]).collect();
        let mut nu: Vec<f64> = chosen.iter().map(|&i| start_nu[i]).collect();
        loop {
            let term = Self::converge(&mode, &chosen, &tau, &nu, damping)?;
            let mut added = false;
            let term_standardized = standardized(&term.inverse, &term.mean_offset);
            for i in 0..total {
                if !chosen.contains(&i) && term_standardized[i] < horizon {
                    chosen.push(i);
                    added = true;
                }
            }
            if !added {
                return Ok(match lift {
                    Some(lift) => term.with_lift(lift),
                    None => term,
                });
            }
            tau = term.tau.to_vec();
            nu = term.nu.to_vec();
            tau.resize(chosen.len(), 0.0);
            nu.resize(chosen.len(), 0.0);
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
        tau: &[f64],
        nu: &[f64],
        damping: &dyn EpDampingRule,
    ) -> Result<Self, ConeLaplaceRefusal> {
        let ModeInputs { precision: precision_m, gradient, beta, distinct, caller_rows } = *mode;
        let p = gradient.len();
        let q = chosen.len();
        let rows = stack_rows(&distinct.units, chosen, p);
        let slack = Array1::from_shape_fn(q, |i| distinct.slacks[chosen[i]]);
        let mut tau = Array1::from(tau.to_vec());
        let mut nu = Array1::from(nu.to_vec());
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
                    rows,
                    sources: chosen.iter().map(|&i| distinct.sources[i]).collect(),
                    norms: chosen.iter().map(|&i| distinct.norms[i]).collect(),
                    caller_rows,
                    mode: beta.clone(),
                    tau,
                    nu,
                    precision: part.precision,
                    inverse: part.inverse,
                    mean_offset: part.mean_offset,
                    normal_solves: part.normal_solves,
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
            // full update follows the sweeps ([`RecoveringDamping`]); no share moves a fixed point.
            fraction = damping.next_fraction(fraction, step, previous_step).min(largest_fraction);
            previous_step = step;
        }
    }

    /// `L = ½ln|M| + C`.
    pub fn value(&self) -> f64 {
        self.value
    }

    /// `½ln|Λ|`, the log-determinant a criterion prices on [`Self::laplace_precision`].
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

    /// `Λ = M + AᵀT̃A` at the fixed point.
    pub fn laplace_precision(&self) -> &Array2<f64> {
        &self.precision
    }

    /// `Λ − M`: `AᵀT̃A`, and what was added along the binding normals. It is never read off `Λ`,
    /// whose own rounding a strong penalty in `M` can lift above it.
    pub fn added_precision(&self) -> Array2<f64> {
        let sites = self.rows.t().dot(&self.site_weighted_rows());
        match &self.lifted {
            Some(lifted) => sites + lifted.added_precision(),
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
        &self.rows * &self.tau.view().insert_axis(Axis(1))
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
                let solved = self.inverse.dot(&rows.t());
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
            let weighted = self.site_weighted_rows().t().dot(&rate.rows).dot(&self.normal_solves);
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
            let through = rate_l.solved.dot(&self.site_weighted_rows()) + weighted_solves.dot(&rate_l.rows);
            let sites = rate_k.rows.dot(&through);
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
    rows: &'a Array2<f64>,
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
                let weighted = Array2::from_shape_fn((q, p), |(j, a)| x_tau[j] * self.rows[[j, a]]);
                let gram = self.rows.t().dot(&weighted);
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
                let quadratic = z_matrix.dot(self.normal_solves);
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
                let sigma = symmetrized(&self.rows.dot(self.normal_solves));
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
                // (dΣ_jj, dū_j) as [−(2 − δ_ac)w_aw_c; 0] and [0; w_j]. It is accumulated over
                // blocks of `p` sites, so no intermediate is larger than `m × 2p`.
                let mut capacitance = Array2::<f64>::eye(m);
                let block = p.max(1);
                let mut start = 0;
                while start < q {
                    let end = (start + block).min(q);
                    let n = end - start;
                    let mut v = Array2::<f64>::zeros((m, 2 * n));
                    let mut read = Array2::<f64>::zeros((2 * n, m));
                    for (i, j) in (start..end).enumerate() {
                        let row = self.rows.row(j);
                        let w = self.normal_solves.column(j);
                        let [p00, p01, p10, p11] = coupling[j];
                        for (index, &(a, c)) in pairs.iter().enumerate() {
                            v[[index, 2 * i]] = row[a] * row[c];
                            let weight = if a == c { 1.0 } else { 2.0 };
                            let spread = weight * w[a] * w[c];
                            read[[2 * i, index]] = -p00 * spread;
                            read[[2 * i + 1, index]] = -p10 * spread;
                        }
                        for a in 0..p {
                            v[[quad + a, 2 * i]] = -mean[j] * row[a];
                            v[[quad + a, 2 * i + 1]] = row[a];
                            read[[2 * i, quad + a]] = p01 * w[a];
                            read[[2 * i + 1, quad + a]] = p11 * w[a];
                        }
                    }
                    capacitance -= &v.dot(&read);
                    start = end;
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
mod tests {
    use super::*;
    use gam_math::probability::normal_logcdf;
    use ndarray::array;

    /// Central differences of `f` at `h` and `h/2`, Richardson-combined, with an error bar: the gap
    /// between the two levels plus the noise `noise` of each evaluation, which a difference quotient
    /// amplifies by `1/h`.
    fn richardson(f: &dyn Fn(f64) -> (f64, f64), h: f64) -> (f64, f64) {
        let (plus, plus_noise) = f(h);
        let (minus, minus_noise) = f(-h);
        let (half_plus, half_plus_noise) = f(0.5 * h);
        let (half_minus, half_minus_noise) = f(-0.5 * h);
        let coarse = (plus - minus) / (2.0 * h);
        let fine = (half_plus - half_minus) / h;
        let noise = (plus_noise + minus_noise) / (2.0 * h) + (half_plus_noise + half_minus_noise) / h;
        ((4.0 * fine - coarse) / 3.0, (fine - coarse).abs() + 4.0 * noise)
    }

    /// The EP damping rule [`RecoveringDamping`] replaced, exactly: the share only ever halves.
    struct HalveOnlyDamping;

    impl EpDampingRule for HalveOnlyDamping {
        fn next_fraction(&self, fraction: f64, step: f64, previous_step: f64) -> f64 {
            if step < previous_step {
                fraction
            } else {
                0.5 * fraction
            }
        }
    }

    /// EP reaches its fixed point on a hard pricing, and `L` lands within the band it reports
    /// of that point's `L`, under either damping rule (gam#3257, gam#4573).
    ///
    /// The instance is a cone-Laplace pricing of the binomial `flexible(probit)` fit: eleven
    /// rows `β_w ≥ 0` on a 13-coefficient mode, one at the wall, and a warp block penalized at
    /// `λ ≈ 1.4·10⁷`. Its EP map has spectral radius 1.8 at the fixed point, so undamped sweeps
    /// diverge and damped ones crawl.
    ///
    /// `EXACT` is the fixed point's `L` from the same `(M, g, β̂, A, b)` in 40-digit
    /// arithmetic, by Newton on the EP fixed point to a residual of 3e-33. A band that carries
    /// neither `Λ`'s conditioning nor the sites' distance from their fixed point is near 7e-12,
    /// and the two rules' `L` were 8e-6 and 4e-6 off.
    ///
    /// No sweep count is asserted: it belongs to the EP map and the damping, not to the
    /// contract.
    #[test]
    fn ep_prices_the_3257_capture_within_its_band_of_the_exact_fixed_point_4573() {
        const EXACT: f64 = 78.098_189_477_853_06;
        let precision = ndarray::array![
            [
                674.5813074433105, -310.1827473636024, -3.6108125975714453, -7.142175676922976,
                -5.860997277998256, 4.1397006851389, 14.782970050149356, 12.805000800702553,
                0.13673370277701596, -9.397823998628024, -8.064379431233155, -3.481723644485358,
                -0.7650023523350322,
            ],
            [
                -310.18274736360246, 791.6987068009604, 13.824030835146214, 31.048402673992257,
                40.10004109000729, 32.06778123159466, 11.364742939872032, -9.393042405813638,
                -28.066050935001865, -36.19378789618029, -26.193858412443817, -12.035389777067873,
                -2.9075334634508736,
            ],
            [
                -3.6108125975714436, 13.824030835146214, 83782371.82609095, -62836716.113520764,
                13963702.831609407, 1.754713720629778, -3.2885123052758214, -5.5394263901767005,
                -4.941797812946503, -2.7957016339132252, -0.9915324177574697, -0.31115466311935125,
                -0.06458682961198949,
            ],
            [
                -7.142175676922973, 31.048402673992264, -62836716.11352077, 52363950.97374576,
                -17454615.333592217, 3490930.9291131618, -7.298588344416003, -13.968184855104019,
                -12.755559176212397, -7.173045832356873, -2.4633383979341876, -0.7461839069153365,
                -0.15180513930031253,
            ],
            [
                -5.860997277998253, 40.10004109000729, 13963702.831609407, -17454615.333592217,
                13963747.182602776, -9309122.118370317, 2327275.606128796, -21.103690529577843,
                -20.63173386307935, -11.664758169554965, -3.8492367079084326, -1.104937864474891,
                -0.21716439810570917,
            ],
            [
                4.139700685138897, 32.06778123159466, 1.754713720407446, 3490930.9291131618,
                -9309122.118370319, 13963745.51859758, -9309133.21316085, 2327264.9554497497,
                -23.420760684784057, -14.154969769520234, -4.551591663416387, -1.2164152072759824,
                -0.2254809206319379,
            ],
            [
                14.782970050149354, 11.364742939872032, -3.2885123053012952, -7.298588344408338,
                2327275.606128796, -9309133.21316085, 13963740.996271253, -9309133.78167376,
                2327271.0728080436, -10.431400349600231, -3.6202976645465927, -0.9211115581324422,
                -0.15790351142964087,
            ],
            [
                12.805000800702553, -9.39304240581364, -5.539426390246151, -13.968184855063173,
                -21.103690529535417, 2327264.9554497497, -9309133.78167376, 13963744.475156993,
                -9309126.13212818, 2327283.6517242333, -0.7550532531779872, -0.2144233808679621,
                -0.024501863766303315,
            ],
            [
                0.1367337027770171, -28.06605093500187, -4.941797812963871, -12.75555917635677,
                -20.631733862477216, -23.42076068514051, 2327271.0728080436, -9309126.132128181,
                13963747.516128812, -9309124.918883655, 2327286.097183382, 0.7765196641133881,
                0.15224613519172311,
            ],
            [
                -9.397823998628024, -36.1937878961803, -2.7957016341413143, -7.173045832583775,
                -11.664758169296102, -14.154969769010657, -10.431400350104541, 2327283.651724234,
                -9309124.918883657, 13963734.362895725, -9309134.823170416, 3490925.406889451,
                0.26391249138644257,
            ],
            [
                -8.064379431233151, -26.193858412443817, -0.991532416345837, -2.463338398063727,
                -3.849236708164254, -4.551591664645125, -3.620297663786411, -0.7550532535939708,
                2327286.0971833817, -9309134.823170416, 13963720.94983781, -17454634.183277622,
                13963695.941960784,
            ],
            [
                -3.481723644485361, -12.035389777067873, -0.3111546680337974, -0.746183910163516,
                -1.1049378642771197, -1.2164152072524392, -0.9211115580574509,
                -0.21442338095084007, 0.7765196637583346, 3490925.406889451, -17454634.183277622,
                52363930.98284782, -62836725.79169249,
            ],
            [
                -0.7650023523350333, -2.9075334634508727, -0.06458682639988948,
                -0.15180513753496297, -0.21716439972851267, -0.22548092007488843,
                -0.15790351149551646, -0.024501863691042087, 0.1522461350594899,
                0.2639124917167722, 13963695.941960784, -62836725.79169249, 83782364.75258636,
            ],
        ];
        let beta = ndarray::array![
            0.31873625063538497, 1.061361357803822, 0.0, 0.033198289254217604, 0.14939249795902548,
            0.24898777342402817, 0.34858290357646415, 0.44817780785432004, 0.5477721846845723,
            0.6473658666062775, 0.746958961991805, 0.5643676357176183, 0.29878252891695467,
        ];
        let gradient = ndarray::array![
            -1.5417778165272011e-09, -4.056847080491366e-09, 0.0008503931962016709,
            -9.993317284795467e-11, 6.538760644048125e-10, -1.784550285321984e-11,
            4.628781802296089e-10, 6.323260248741747e-10, -2.5134505587942613e-09,
            -8.797795825188359e-11, 1.9496240177829804e-09, 7.658542688915304e-10,
            1.2902381940627095e-10,
        ];
        let rows = Array2::from_shape_fn((11, 13), |(i, j)| if j == i + 2 { 1.0 } else { 0.0 });
        let bounds = Array1::<f64>::zeros(11);
        let run = |rule: &dyn EpDampingRule, label: &str| {
            ConeLaplace::evaluate_with_damping(&rows, &bounds, &beta, &gradient, &precision, rule)
                .unwrap_or_else(|refusal| panic!("{label} EP converges: {refusal}"))
        };
        for (label, rule) in [
            ("recovering", &RecoveringDamping as &dyn EpDampingRule),
            ("halve-only", &HalveOnlyDamping),
        ] {
            let term = run(rule, label);
            let miss = (term.value() - EXACT).abs();
            eprintln!(
                "[3257-EP] {label}: sweeps {} fraction {:e} L {:.15e} miss {miss:.3e} band {:.3e}",
                term.sweeps(),
                term.ep_step_fraction(),
                term.value(),
                term.value_band(),
            );
            assert!(
                miss <= term.value_band(),
                "{label}: L = {:.15e} misses the fixed point's {EXACT:.15e} by {miss:.3e}, outside \
                 its reported band {:.3e}",
                term.value(),
                term.value_band()
            );
        }
    }

    /// One evaluation of `s(x, k = 40, shape = convex)` on 400 simulated rows. The full sweeps
    /// grow once before they contract, and the Newton steps taken there end short of the fixed point.
    /// EP goes on with its sweeps, and `L` is the same under either damping rule.
    #[test]
    fn ep_goes_on_where_its_newton_steps_end() {
        #[derive(serde::Deserialize)]
        struct Capture {
            precision: Vec<Vec<f64>>,
            gradient: Vec<f64>,
            rows: Vec<Vec<f64>>,
            slack: Vec<f64>,
            beta: Vec<f64>,
        }
        let capture: Capture = serde_json::from_str(include_str!("../constrained_posterior_convex_start.json"))
            .expect("the capture parses");
        let beta = Array1::from(capture.beta);
        let matrix = |rows: &[Vec<f64>]| Array2::from_shape_fn((rows.len(), beta.len()), |(i, j)| rows[i][j]);
        let rows = matrix(&capture.rows);
        let bounds = rows.dot(&beta) - Array1::from(capture.slack);
        let gradient = Array1::from(capture.gradient);
        let precision = matrix(&capture.precision);
        let [recovering, halving] = [&RecoveringDamping as &dyn EpDampingRule, &HalveOnlyDamping].map(|rule| {
            let term = ConeLaplace::evaluate_with_damping(&rows, &bounds, &beta, &gradient, &precision, rule)
                .unwrap_or_else(|refusal| panic!("EP converges: {refusal}"));
            (term.value(), term.value_band())
        });
        assert!(
            (recovering.0 - halving.0).abs() <= recovering.1 + halving.1,
            "L {recovering:?} against {halving:?}, each with its band"
        );
    }

    /// Correlated rows on which a Newton step and the sweeps after it undo each other: EP must end,
    /// with a term or a refusal. The mode is zero, so the bounds are the slacks negated.
    #[test]
    fn ep_ends_where_its_sweeps_undo_its_newton_steps() {
        for (precision, gradient, rows, bounds) in [
            (
                array![[1.3415593776003112, 0.14829966000563122, 0.5350165395455658], [0.14829966000563122, 0.4149915544075056, -0.01875649684855588], [0.5350165395455658, -0.01875649684855588, -0.729467804374818]],
                array![0.19017360732093982, 0.05698728710977458, 2.5440200529074968],
                array![[0.07452660482951916, 0.022332589083032452, 0.9969689266157864], [0.05829169560302411, 0.03039349530516377, 0.9978368171534159]],
                array![0.0, -0.001296490298842633],
            ),
            (
                array![[1.8658341858224203, -6.9481133493279525, -1.461031315078989], [-6.9481133493279525, 4.2391341255789765, 2.7275347498968556], [-1.461031315078989, 2.7275347498968556, 0.8425704169925676]],
                array![-3.232371567540496, -4.670767165769497, 0.5039204125128751],
                array![[-0.5668365478659437, -0.8190771020006538, 0.08836871042190352], [-0.45022112068173825, -0.8929163613456989, 0.0011463565052229065], [-0.47124402753729916, -0.8786263326949156, 0.07710274966243888], [-0.48218215973027817, -0.8692073094967331, 0.10944870010783572], [-0.5602012283678981, -0.8265022942790221, 0.05539441566268909]],
                array![0.0, -0.2117062693709335, -2.1935135718886287, -0.012511289445922393, -2.3961397056590283],
            ),
            (
                array![[-4.856629773604722]],
                array![5.5512998484338105],
                array![[1.0], [1.0]],
                array![0.0, -0.0021246788282424708],
            ),
        ] {
            let beta = Array1::<f64>::zeros(gradient.len());
            match ConeLaplace::evaluate(&rows, &bounds, &beta, &gradient, &precision) {
                Ok(term) => assert!(term.value().is_finite() && term.value_band().is_finite()),
                Err(refusal) => assert!(
                    matches!(refusal, ConeLaplaceRefusal::NotContracting { .. }),
                    "{refusal}"
                ),
            }
        }
    }

    /// Rows with `M⁻¹`-orthogonal normals: `L = ½ln|M| + Σ_i (−½w_iμ_i² − ln Φ((d_i − w_iμ_i)/√w_i))`
    /// exactly, `w_i = a_iᵀM⁻¹a_i`. The second row goes from active through its switch to
    /// inactive, where `½ln|ZᵀMZ|` on the face jumps and `L` does not. The last row is far beyond
    /// the horizon and does not enter, and a row given twice enters once.
    #[test]
    fn rows_with_independent_normals_have_the_exact_term_2765() {
        let root: Array2<f64> = array![
            [1.4, 0.0, 0.0, 0.0],
            [0.3, 1.2, 0.0, 0.0],
            [-0.2, 0.4, 1.1, 0.0],
            [0.1, 0.0, 0.3, 0.9]
        ];
        let m = root.dot(&root.t());
        let scales: Array1<f64> = array![1.3, 1.0, 0.5, 2.0];
        let rows = Array2::from_shape_fn((4, 4), |(i, j)| scales[i] * root[[j, i]]);
        let beta = array![0.5, -0.2, 0.4, 0.1];
        let half_log_det = root.diag().iter().map(|pivot| pivot.ln()).sum::<f64>();
        for (multiplier, slack) in [(0.7, 0.0), (1e-7, 0.0), (0.0, 0.0), (0.0, 1e-7), (0.0, 0.4)] {
            let multipliers: Array1<f64> = array![1.3, multiplier, 0.0, 0.0];
            let slacks: Array1<f64> = array![0.0, slack, 0.35, 1.0e3];
            let bounds = rows.dot(&beta) - &slacks;
            let gradient = rows.t().dot(&multipliers);
            let term = ConeLaplace::evaluate(&rows, &bounds, &beta, &gradient, &m)
                .unwrap_or_else(|refusal| panic!("the term converges: {refusal}"));
            let (mut exact, mut magnitude) = (half_log_det, half_log_det.abs());
            for ((mu, d), scale) in multipliers.iter().zip(&slacks).zip(&scales) {
                let drop = 0.5 * (scale * mu).powi(2);
                let log_mass = normal_logcdf(d / scale - scale * mu);
                exact -= drop + log_mass;
                magnitude += drop + log_mass.abs();
            }
            let bar = 8.0 * (term.value_band() + accumulation_growth(64) * magnitude);
            assert_eq!(term.retained_rows(), 3, "the row 1e3 beyond its bound does not enter");
            let twice = [0, 1, 1, 2, 3];
            let repeated = ConeLaplace::evaluate(
                &rows.select(Axis(0), &twice),
                &bounds.select(Axis(0), &twice),
                &beta,
                &gradient,
                &m,
            )
            .unwrap_or_else(|refusal| panic!("the term with a repeated row converges: {refusal}"));
            assert_eq!(repeated.retained_rows(), 3, "a repeated row is one half-space");
            assert!((repeated.value() - exact).abs() <= bar, "{} against {exact}", repeated.value());
            assert!(
                (term.value() - exact).abs() <= bar,
                "μ = {multiplier}, d = {slack}: L {} against {exact}, gap {:e} above {bar:e}",
                term.value(),
                (term.value() - exact).abs()
            );
        }
    }

    /// More rows than one block of a sweep holds: the posterior a sweep carries across its blocks is
    /// the one its new sites give.
    #[test]
    fn a_sweep_over_several_blocks_carries_the_posterior_of_its_sites_4567() {
        let (q, p) = (2 * SWEEP_BLOCK + 9, 6);
        let raw = Array2::from_shape_fn((q, p), |(i, j)| (1.7 * (i * (j + 1)) as f64 + j as f64).cos());
        let norms = raw.mapv(|value| value * value).sum_axis(Axis(1)).mapv(f64::sqrt);
        let rows = &raw / &norms.insert_axis(Axis(1));
        let m = Array2::from_shape_fn((p, p), |(i, j)| {
            if i == j { 2.0 + 0.3 * i as f64 } else { 0.4 / (1.0 + i.abs_diff(j) as f64) }
        });
        // Two active rows, one in the first block and one in the last.
        let multipliers =
            Array1::from_shape_fn(q, |i| if i == 3 { 0.7 } else if i == q - 2 { 1.1 } else { 0.0 });
        let slack =
            Array1::from_shape_fn(q, |i| if multipliers[i] > 0.0 { 0.0 } else { 0.4 + 0.02 * i as f64 });
        let gradient = rows.t().dot(&multipliers);
        let (mut tau, mut nu) = (&multipliers * &multipliers, 2.0 * &multipliers);
        let mode = ModeSites {
            precision_m: &m,
            gradient: &gradient,
            rows: &rows,
            slack: &slack,
            growth: accumulation_growth(p * p + 4 * q * q),
            sweep: 1,
        };
        let formed = |tau: &Array1<f64>, nu: &Array1<f64>| {
            gaussian_part(&m, &gradient, &rows, &slack, tau, nu, 1)
                .unwrap_or_else(|refusal| panic!("the sites have a posterior: {refusal}"))
        };
        let mut part = formed(&tau, &nu);
        let (step, moved) = sweep_sites(&mode, &mut part, &mut tau, &mut nu, 1.0)
            .unwrap_or_else(|refusal| panic!("the sweep runs: {refusal}"));
        assert!(moved && step > 1.0 && tau.iter().all(|&site| site != 0.0));
        let exact = formed(&tau, &nu);
        let gap = |a: &Array2<f64>, b: &Array2<f64>| (a - b).iter().fold(0.0_f64, |m, d| m.max(d.abs()));
        assert!(gap(&part.inverse, &exact.inverse) < 1e-12, "{:e}", gap(&part.inverse, &exact.inverse));
        let offset = (&part.mean_offset - &exact.mean_offset).iter().fold(0.0_f64, |m, d| m.max(d.abs()));
        assert!(offset < 1e-12, "{offset:e}");
    }

    /// One active row with multiplier `μ`, normal curvature `σ` given the face, and a unit face
    /// curvature: `L = ½ln 2π − ln J(μ, σ)` exactly, since EP is exact for one row. That holds on
    /// both sides of `σ = 0` and at it, where the covariance form's `W = 1/σ` is infinite and
    /// the kept spectrum drops the direction for `σ < 0`, losing `ln μ + ½ln 2π`.
    #[test]
    fn one_active_row_is_smooth_through_zero_normal_curvature_2765() {
        let (mu, coupling) = (3.0, 0.3);
        let rows = array![[1.0, 0.0]];
        let bounds = array![0.0];
        let beta = array![0.0, 0.0];
        let gradient = array![mu, 0.0];
        for schur in [0.4, 1e-3, 1e-7, 0.0, -1e-7, -1e-3, -0.05] {
            let m = array![[coupling * coupling + schur, coupling], [coupling, 1.0]];
            let term = ConeLaplace::evaluate(&rows, &bounds, &beta, &gradient, &m)
                .unwrap_or_else(|refusal| panic!("σ = {schur}: {refusal}"));
            let jet = half_line_gaussian_log_jet(mu, schur).expect("an active row's half-line mass");
            let exact = 0.5 * (2.0 * std::f64::consts::PI).ln() - jet[0];
            let bar = term.value_band() + accumulation_growth(64) * exact.abs();
            assert!(
                (term.value() - exact).abs() <= bar,
                "σ = {schur}: L {} against ½ln2π − ln J = {exact}, gap {:e} above {bar:e}",
                term.value(),
                (term.value() - exact).abs()
            );
        }
    }

    /// A planted two-coordinate family: `M(θ)`, `g(θ)` and `β̂(θ)` bilinear in `θ`, the mode moving
    /// along the active face. Where the rows move, `A(θ)` is bilinear too and the bounds follow it,
    /// `b(θ) = A(θ)β̂(θ) − s`, so every row keeps its slack `s` at the caller's scale.
    struct Family {
        a: [Array2<f64>; 4],
        bounds: Array1<f64>,
        slack: Array1<f64>,
        moving: bool,
        /// The linearized fixed point's route where a test fixes it, the cheaper one otherwise.
        route: Option<SiteMotionRoute>,
        m: [Array2<f64>; 4],
        g: [Array1<f64>; 4],
        /// The multipliers of a mode the rows hold at every `θ`: `g(θ) = A(θ)ᵀμ(θ)` takes the place of `g`.
        multipliers: Option<[Array1<f64>; 4]>,
        v: [Array1<f64>; 4],
    }

    impl Family {
        /// Two active rows with correlated normals and one inactive row; `corner` sets `M₁₁`, and
        /// below about `0.0201` the precision is indefinite along the active normals.
        fn new(corner: f64) -> Self {
            let rows = array![[1.0, 0.0, 0.0], [0.6, 0.8, 0.0], [0.0, 0.2, 1.0]];
            let beta = array![0.4, -0.3, 0.2];
            let slack = array![0.0, 0.0, 0.3];
            let bounds = rows.dot(&beta) - &slack;
            let m0 = array![[corner, 0.0, 0.2], [0.0, 1.0, 0.1], [0.2, 0.1, 2.0]];
            let m1 = array![[0.3, 0.05, 0.0], [0.05, -0.2, 0.1], [0.0, 0.1, 0.4]];
            let m2 = array![[-0.1, 0.0, 0.05], [0.0, 0.3, -0.05], [0.05, -0.05, 0.2]];
            let m12 = array![[0.05, 0.02, 0.0], [0.02, 0.1, 0.0], [0.0, 0.0, -0.1]];
            let g0 = rows.t().dot(&array![2.5, 1.5, 0.0]);
            let zero = Array2::<f64>::zeros((3, 3));
            Self {
                a: [rows, zero.clone(), zero.clone(), zero],
                bounds,
                slack,
                moving: false,
                route: None,
                m: [m0, m1, m2, m12],
                g: [g0, array![0.2, -0.1, 0.05], array![-0.1, 0.3, 0.0], array![0.05, 0.05, -0.02]],
                multipliers: None,
                v: [beta, array![0.0, 0.0, 0.3], array![0.0, 0.0, -0.2], array![0.0, 0.0, 0.1]],
            }
        }

        /// A third active row in the plane of the first two.
        fn dependent(corner: f64) -> Self {
            let mut family = Self::new(corner);
            family.a[0] = array![[1.0, 0.0, 0.0], [0.6, 0.8, 0.0], [0.8, 0.6, 0.0]];
            family.slack = Array1::zeros(3);
            family.bounds = family.a[0].dot(&family.v[0]);
            let zero_third = |g: &Array1<f64>| array![g[0], g[1], 0.0];
            family.g = [
                zero_third(&family.g[0]),
                zero_third(&family.g[1]),
                zero_third(&family.g[2]),
                zero_third(&family.g[3]),
            ];
            family
        }

        /// The same family with rows that move in every entry, held at scales `2`, `½` and `3`.
        fn moving(corner: f64) -> Self {
            let mut family = Self::new(corner);
            let scale = array![[2.0], [0.5], [3.0]];
            family.a = [
                &family.a[0] * &scale,
                array![[0.1, 0.2, -0.3], [0.05, 0.0, 0.2], [0.1, -0.2, 0.3]],
                array![[-0.2, 0.1, 0.1], [0.1, 0.1, -0.1], [0.2, 0.0, -0.1]],
                array![[0.05, -0.05, 0.1], [0.0, 0.05, 0.05], [-0.1, 0.05, 0.0]],
            ];
            family.slack = &family.slack * &scale.column(0);
            family.moving = true;
            family
        }

        fn at<T: Clone + std::ops::Add<Output = T> + std::ops::Mul<f64, Output = T>>(
            parts: &[T; 4],
            theta: [f64; 2],
        ) -> T {
            parts[0].clone() + parts[1].clone() * theta[0] + parts[2].clone() * theta[1]
                + parts[3].clone() * (theta[0] * theta[1])
        }

        /// `∂X/∂θ_k` of a bilinear `X` at `θ`.
        fn rate<T: Clone + std::ops::Add<Output = T> + std::ops::Mul<f64, Output = T>>(
            parts: &[T; 4],
            theta: [f64; 2],
            k: usize,
        ) -> T {
            parts[k + 1].clone() + parts[3].clone() * theta[1 - k]
        }

        /// `∂²X/∂θ_k∂θ_l` of a bilinear `X`.
        fn pair_rate<T: Clone + std::ops::Mul<f64, Output = T>>(parts: &[T; 4], k: usize, l: usize) -> T {
            parts[3].clone() * if k == l { 0.0 } else { 1.0 }
        }

        fn bounds_at(&self, theta: [f64; 2]) -> Array1<f64> {
            if self.moving {
                Self::at(&self.a, theta).dot(&Self::at(&self.v, theta)) - &self.slack
            } else {
                self.bounds.clone()
            }
        }

        /// The moving family with a constrained mode at every `θ`. At `θ = 0` its gradient is `g`'s.
        fn moving_at_a_mode(corner: f64) -> Self {
            let mut family = Self::moving(corner);
            family.multipliers = Some([
                array![1.25, 3.0, 0.0],
                array![0.15, -0.1, 0.0],
                array![-0.1, 0.2, 0.0],
                array![0.05, 0.03, 0.0],
            ]);
            family
        }

        fn gradient_at(&self, theta: [f64; 2]) -> Array1<f64> {
            match &self.multipliers {
                Some(mu) => Self::at(&self.a, theta).t().dot(&Self::at(mu, theta)),
                None => Self::at(&self.g, theta),
            }
        }

        fn gradient_rate(&self, theta: [f64; 2], k: usize) -> Array1<f64> {
            match &self.multipliers {
                Some(mu) => {
                    Self::rate(&self.a, theta, k).t().dot(&Self::at(mu, theta))
                        + Self::at(&self.a, theta).t().dot(&Self::rate(mu, theta, k))
                }
                None => Self::rate(&self.g, theta, k),
            }
        }

        /// `∂²g/∂θ_k∂θ_l` at `θ = 0`.
        fn gradient_pair_rate(&self, k: usize, l: usize) -> Array1<f64> {
            let theta = [0.0, 0.0];
            match &self.multipliers {
                Some(mu) => {
                    Self::pair_rate(&self.a, k, l).t().dot(&mu[0])
                        + Self::rate(&self.a, theta, k).t().dot(&Self::rate(mu, theta, l))
                        + Self::rate(&self.a, theta, l).t().dot(&Self::rate(mu, theta, k))
                        + self.a[0].t().dot(&Self::pair_rate(mu, k, l))
                }
                None => Self::pair_rate(&self.g, k, l),
            }
        }

        /// The same family with its linearized fixed point solved by `route`.
        fn through(mut self, route: SiteMotionRoute) -> Self {
            self.route = Some(route);
            self
        }

        fn term(&self, theta: [f64; 2]) -> ConeLaplace {
            let term = ConeLaplace::evaluate(
                &Self::at(&self.a, theta),
                &self.bounds_at(theta),
                &Self::at(&self.v, theta),
                &self.gradient_at(theta),
                &Self::at(&self.m, theta),
            )
            .unwrap_or_else(|refusal| panic!("θ = {theta:?}: {refusal}"));
            if let Some(route) = self.route {
                term.site_motion_system
                    .set(term.fixed_point().form(route))
                    .expect("a freshly evaluated term has not formed its site motion yet");
            }
            term
        }

        /// `(Ȧ_k, ḃ_k)` at `θ`, `ḃ_k = Ȧ_kβ̂ + Aβ̂̇_k`, where the rows move.
        fn row_motion(&self, theta: [f64; 2], k: usize) -> Option<ConeRowMotion> {
            self.moving.then(|| {
                let rows = Self::rate(&self.a, theta, k);
                let bounds = rows.dot(&Self::at(&self.v, theta))
                    + Self::at(&self.a, theta).dot(&Self::rate(&self.v, theta, k));
                ConeRowMotion { rows, bounds }
            })
        }

        /// `(Ä_kl, b̈_kl)` at `θ = 0`, `b̈ = Äβ̂ + Ȧ_kβ̂̇_l + Ȧ_lβ̂̇_k + Aβ̂̈`, where the rows move.
        fn row_pair_motion(&self, k: usize, l: usize) -> Option<ConeRowMotion> {
            let theta = [0.0, 0.0];
            self.moving.then(|| {
                let rows = Self::pair_rate(&self.a, k, l);
                let bounds = rows.dot(&self.v[0])
                    + Self::rate(&self.a, theta, k).dot(&Self::rate(&self.v, theta, l))
                    + Self::rate(&self.a, theta, l).dot(&Self::rate(&self.v, theta, k))
                    + self.a[0].dot(&Self::pair_rate(&self.v, k, l));
                ConeRowMotion { rows, bounds }
            })
        }

        fn motion(&self, term: &ConeLaplace, theta: [f64; 2], k: usize) -> (ConeLaplaceMotion, Array2<f64>) {
            let m_rate = Self::rate(&self.m, theta, k);
            let motion = ConeLaplaceMotion {
                mode_response: Self::rate(&self.v, theta, k),
                gradient_rate: self.gradient_rate(theta, k),
                precision_rate_on_mean: m_rate.dot(term.mean_offset()),
                precision_rate_on_normals: m_rate.dot(term.normal_solves()),
                constraint_rate: self.row_motion(theta, k),
            };
            (motion, m_rate)
        }

        /// `dL/dθ_k = ½tr(Λ⁻¹Ṁ_k) + dshare/dθ_k`, with its rounding band.
        fn first_derivative(&self, theta: [f64; 2], k: usize) -> (f64, f64) {
            let term = self.term(theta);
            let (motion, m_rate) = self.motion(&term, theta, k);
            let first = term.first_order(&motion).unwrap_or_else(|refusal| panic!("first order: {refusal}"));
            let trace = 0.5 * (term.laplace_precision_inverse() * &m_rate).sum();
            (trace + first.derivative, term.value_band())
        }

        /// `d²L/dθ_kdθ_l` at `θ = 0`: the fixed-site log-determinant Hessian on `Λ` plus
        /// [`ConeLaplace::second_order`].
        fn second_derivative(&self, k: usize, l: usize) -> f64 {
            let theta = [0.0, 0.0];
            let term = self.term(theta);
            let (motion_k, m_k) = self.motion(&term, theta, k);
            let (motion_l, m_l) = self.motion(&term, theta, l);
            let first_k = term.first_order(&motion_k).unwrap_or_else(|refusal| panic!("first order: {refusal}"));
            let first_l = term.first_order(&motion_l).unwrap_or_else(|refusal| panic!("first order: {refusal}"));
            let m_pair = Self::pair_rate(&self.m, k, l);
            let pair = ConeLaplacePairMotion {
                mode_response: Self::pair_rate(&self.v, k, l),
                gradient_rate: self.gradient_pair_rate(k, l),
                precision_rate_on_loads: m_pair.dot(&term.pair_loads()),
                constraint_rate: self.row_pair_motion(k, l),
            };
            let inverse = term.laplace_precision_inverse();
            let solved_l = inverse.dot(&m_l);
            let solved_k = inverse.dot(&m_k);
            let log_det_hessian = 0.5 * (inverse * &m_pair).sum() - 0.5 * (&solved_l * &solved_k.t()).sum();
            log_det_hessian
                + term.second_order(&first_k, &first_l, &pair).unwrap_or_else(|refusal| panic!("second order: {refusal}"))
        }

        /// The first derivative against Richardson differences of `L`.
        fn check_first_order(&self, label: &str) {
            for k in 0..2 {
                let (analytic, _) = self.first_derivative([0.0, 0.0], k);
                let along = |h: f64| {
                    let mut theta = [0.0, 0.0];
                    theta[k] = h;
                    let term = self.term(theta);
                    (term.value(), term.value_band())
                };
                let (estimate, bar) = richardson(&along, 1e-3);
                eprintln!("[CL] {label} θ{k}: analytic {analytic:.12e} FD {estimate:.12e} bar {bar:e}");
                assert!(
                    (analytic - estimate).abs() <= bar,
                    "{label}, θ{k}: analytic {analytic} against FD {estimate}, gap {:e} above {bar:e}",
                    (analytic - estimate).abs()
                );
            }
        }

        /// The second derivative against Richardson differences of the analytic first derivative.
        fn check_second_order(&self, label: &str) {
            for (k, l) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                let analytic = self.second_derivative(k, l);
                let along = |h: f64| {
                    let mut theta = [0.0, 0.0];
                    theta[l] = h;
                    self.first_derivative(theta, k)
                };
                let (estimate, bar) = richardson(&along, 1e-3);
                eprintln!("[CL] {label} θ{k}θ{l}: analytic {analytic:.12e} FD {estimate:.12e} bar {bar:e}");
                assert!(
                    (analytic - estimate).abs() <= bar,
                    "{label}, θ{k}θ{l}: analytic {analytic} against FD {estimate}, gap {:e} above {bar:e}",
                    (analytic - estimate).abs()
                );
            }
        }
    }

    /// The analytic first derivative is the derivative of `L` where `M` is positive definite, where
    /// it is indefinite along the active normals (the continuation), and at `M₁₁ = 0.0201`, within
    /// `10⁻⁶` of where `M`'s smallest eigenvalue crosses zero (`M₁₁ = 0.04/1.99`).
    #[test]
    fn first_order_is_the_derivative_of_the_value_2765() {
        for corner in [0.3, 0.0201, -0.02] {
            Family::new(corner).check_first_order(&format!("M11 {corner}"));
        }
    }

    /// The analytic second derivative, the sites' motion included, is the derivative of the analytic
    /// first derivative, on both sides of the indefinite crossing.
    #[test]
    fn second_order_is_the_derivative_of_the_first_order_2765() {
        for corner in [0.3, -0.02] {
            Family::new(corner).check_second_order(&format!("M11 {corner}"));
        }
    }

    /// Rows and bounds that move with the coordinates, at scales other than one: the first
    /// derivative carries `tr(T̃ȦR)` and the slack's motion through the rows, on both sides of the
    /// indefinite crossing.
    #[test]
    fn first_order_carries_the_rows_motion_3171() {
        for corner in [0.3, -0.02] {
            Family::moving(corner).check_first_order(&format!("moving rows, M11 {corner}"));
        }
    }

    /// The second derivative with moving rows: the row motion's share of the log-determinant
    /// Hessian on `Λ`, the sites' motion under `Σ̇_u = ȦR + RᵀȦᵀ − RᵀΛ̇R`, and the pair's `Ä`, `b̈`.
    #[test]
    fn second_order_carries_the_rows_motion_3171() {
        for corner in [0.3, -0.02] {
            Family::moving(corner).check_second_order(&format!("moving rows, M11 {corner}"));
        }
    }

    /// The capacitance route carries the same sites' motion as the direct one. This family's size
    /// puts it on the direct route by cost, so the second-order checks above never reach the
    /// capacitance; it is fixed here, with rows at rest and moving, on both sides of the indefinite
    /// crossing, against the same finite differences.
    #[test]
    fn the_capacitance_route_carries_the_same_site_motion_2765() {
        assert_eq!(
            SiteMotionRoute::cheaper(&Family::new(0.3).term([0.0, 0.0]).rows),
            SiteMotionRoute::Direct,
            "the family reaches the capacitance by cost, so fixing it here tests nothing new"
        );
        for corner in [0.3, -0.02] {
            Family::new(corner)
                .through(SiteMotionRoute::Capacitance)
                .check_second_order(&format!("capacitance, M11 {corner}"));
            Family::moving(corner)
                .through(SiteMotionRoute::Capacitance)
                .check_second_order(&format!("capacitance, moving rows, M11 {corner}"));
        }
    }

    /// Rows over separate blocks of coefficients, as a family gives them that bounds each block on
    /// its own: only the pairs inside a block carry the variance channel, and both routes solve the
    /// same system.
    #[test]
    fn rows_over_separate_blocks_have_the_same_motion_on_both_routes() {
        let (blocks, width, per_block) = (3, 2, 8);
        let (q, p) = (blocks * per_block, blocks * width);
        let rows = Array2::from_shape_fn((q, p), |(j, a)| {
            let angle = 0.1 + 0.15 * (j % per_block) as f64;
            match (a / width == j / per_block, a % width) {
                (false, _) => 0.0,
                (true, 0) => angle.cos(),
                (true, _) => angle.sin(),
            }
        });
        assert_eq!(coupled_pairs(&rows).len(), blocks * width * (width + 1) / 2);
        let m = Array2::from_shape_fn((p, p), |(i, j)| {
            if i == j { 2.0 + 0.3 * i as f64 } else { 0.4 / (1.0 + i.abs_diff(j) as f64) }
        });
        let term = ConeLaplace::evaluate(
            &rows,
            &Array1::zeros(q),
            &Array1::from_elem(p, 0.3),
            &Array1::zeros(p),
            &m,
        )
        .unwrap_or_else(|refusal| panic!("the term converges: {refusal}"));
        assert_eq!(term.retained_rows(), q);
        let solved = |route| {
            let system = term
                .fixed_point()
                .form(route)
                .unwrap_or_else(|refusal| panic!("{route:?} factors: {refusal}"));
            let mut motion = Array1::from_shape_fn(2 * q, |i| (0.7 * i as f64).sin());
            term.fixed_point().solve(&system.solver, &mut motion);
            motion
        };
        let (direct, reduced) = (solved(SiteMotionRoute::Direct), solved(SiteMotionRoute::Capacitance));
        let largest = |x: &Array1<f64>| x.iter().fold(0.0_f64, |m, value| m.max(value.abs()));
        let gap = largest(&(&direct - &reduced));
        assert!(gap <= 1e-10 * largest(&direct), "{gap:e} on {:e}", largest(&direct));
    }

    /// One active row whose curvature along its normal runs from inside the continuation to far past
    /// the point where the multiplier alone holds the quadratic: `L = ½ln 2π − ln J(μ, σ')`, `σ'` the
    /// curvature as priced, which is `σ` itself down to `−κμ²`, never below `−0.09μ²`, and `|σ|` far
    /// down.
    #[test]
    fn a_binding_row_is_priced_at_any_curvature_along_its_normal_3173() {
        let mu = 2.0_f64;
        let kappa = -0.5 / f64::EPSILON.ln();
        for ratio in [-0.5 * kappa, -kappa, -1.5 * kappa, -0.1, -0.16, -0.5, -1.0, -2.0, -46.0] {
            let m = array![[ratio * mu * mu, 0.0], [0.0, 1.0]];
            let term =
                ConeLaplace::evaluate(&array![[1.0, 0.0]], &array![0.0], &array![0.0, 0.0], &array![mu, 0.0], &m)
                    .unwrap_or_else(|refusal| panic!("curvature {ratio}μ²: {refusal}"));
            let w = (-ratio - kappa).max(0.0);
            let priced = (ratio + 2.0 * w * w * w / (w * w + 0.0625)) * mu * mu;
            assert!(priced >= -0.09 * mu * mu, "{ratio}μ² is priced at {priced}");
            let jet = half_line_gaussian_log_jet(mu, priced).expect("an active row's half-line mass");
            let exact = 0.5 * (2.0 * std::f64::consts::PI).ln() - jet[0];
            let bar = term.value_band() + accumulation_growth(64) * exact.abs();
            assert!((term.value() - exact).abs() <= bar, "{ratio}μ²: L {} against {exact}, bar {bar:e}", term.value());
        }
    }

    /// A row about to leave the face: `μ → 0` at the curvature `−1` along its normal. `L` goes to
    /// `½ln 2π − ln√(π/2) = ln 2`. A price that is a multiple of `μ²` goes to minus infinity here.
    #[test]
    fn a_row_that_leaves_the_face_has_a_finite_price_3173() {
        let limit = std::f64::consts::LN_2;
        for mu in [1e-2, 1e-4, 1e-6] {
            let m = array![[-1.0, 0.0], [0.0, 1.0]];
            let term =
                ConeLaplace::evaluate(&array![[1.0, 0.0]], &array![0.0], &array![0.0, 0.0], &array![mu, 0.0], &m)
                    .unwrap_or_else(|refusal| panic!("multiplier {mu}: {refusal}"));
            assert!((term.value() - limit).abs() <= mu, "multiplier {mu}: L {} against {limit}", term.value());
        }
    }

    /// A face that is not a strict minimum has no Laplace term, whatever its binding rows hold.
    /// Off the face the negative eigenvalue of `X` becomes the floor, with its eigenvector, and
    /// nothing else moves (gam#4638).
    #[test]
    fn a_raised_precision_has_no_negative_curvature_off_the_face_4638() {
        let rows = array![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let (bounds, beta) = (array![0.0, 0.0, -5.0], array![0.0, 0.0, 0.3]);
        let multipliers = [2.0, 3.0];
        let gradient = array![multipliers[0], multipliers[1], 0.0];
        let precision = array![[-1.0, 2.5, 0.4], [2.5, 1.5, -0.7], [0.4, -0.7, 2.0]];
        let off_the_face = |m: &Array2<f64>| {
            Array2::from_shape_fn((2, 2), |(i, j)| {
                (m[[i, j]] - m[[i, 2]] * m[[2, j]] / m[[2, 2]]) / (multipliers[i] * multipliers[j])
            })
        };
        let raised = raised_precision(&rows, &bounds, &beta, &gradient, &precision)
            .expect("the precision is positive on the face")
            .expect("the precision is indefinite");
        assert!(raised.precision.cholesky(Side::Lower).is_ok(), "{:?}", raised.precision);
        for k in 0..3 {
            assert!((raised.precision[[2, k]] - precision[[2, k]]).abs() <= 1e-14, "the face moved");
        }
        let (own, law) = (off_the_face(&precision), off_the_face(&raised.precision));
        let determinant = |m: &Array2<f64>| m[[0, 0]] * m[[1, 1]] - m[[0, 1]] * m[[1, 0]];
        let half = 0.5 * (own[[0, 0]] + own[[1, 1]]);
        let apart = (half * half - determinant(&own)).sqrt();
        assert!((raised.lowest - (half - apart)).abs() <= 1e-12, "{} against {}", raised.lowest, half - apart);
        let floor = crate::constrained_posterior::ORTHANT_MOMENT_RELATIVE_TOLERANCE / 3.0;
        assert!((law[[0, 0]] + law[[1, 1]] - (floor + half + apart)).abs() <= 1e-12, "eigenvalues of {law:?}");
        assert!((determinant(&law) - floor * (half + apart)).abs() <= 1e-12, "eigenvalues of {law:?}");
        let turned = own.dot(&law) - law.dot(&own);
        assert!(turned.iter().all(|value| value.abs() <= 1e-12), "the eigenvectors moved: {turned:?}");

        let definite = array![[4.0, 1.0, 0.0], [1.0, 3.0, 0.0], [0.0, 0.0, 2.0]];
        let kept = raised_precision(&rows, &bounds, &beta, &gradient, &definite);
        assert!(matches!(kept, Ok(None)), "a positive definite precision stays as it is: {kept:?}");
        let on_the_face = array![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -2.0]];
        let refused = raised_precision(&rows, &bounds, &beta, &gradient, &on_the_face);
        assert!(refused.is_err(), "no multiplier holds the third coordinate: {refused:?}");
    }

    /// One row with multiplier `μ` and curvature `−aμ²`. In `e = μt` the density is `e^{−e + ae²/2}`
    /// up to its turning point `1/a`. Its spread is `1 + 3a + 20.5a² + …`, so the law without that
    /// curvature is short by about `3a`, which is what the fit's note says.
    #[test]
    fn a_law_without_its_negative_curvature_is_short_by_three_times_it_4638() {
        let multiplier = 3.0_f64;
        let floor = crate::constrained_posterior::ORTHANT_MOMENT_RELATIVE_TOLERANCE / 3.0;
        // Mean and spread of `e^{−e − xe²/2}` on `0 ≤ e ≤ end`, by Simpson's rule.
        let law = |x: f64, end: f64| {
            let steps = 400_000;
            let mut sums = [0.0_f64; 3];
            for k in 0..=steps {
                let e = end * f64::from(k) / f64::from(steps);
                let weight = if k == 0 || k == steps { 1.0 } else if k % 2 == 1 { 4.0 } else { 2.0 };
                let density = weight * (-e - 0.5 * x * e * e).exp();
                for (power, sum) in sums.iter_mut().enumerate() {
                    *sum += density * e.powi(power as i32);
                }
            }
            let mean = sums[1] / sums[0];
            (mean, (sums[2] / sums[0] - mean * mean).sqrt())
        };
        for size in [0.005_f64, 0.01, 0.02] {
            let raised = raised_precision(
                &array![[1.0]],
                &array![0.0],
                &array![0.0],
                &array![multiplier],
                &array![[-size * multiplier * multiplier]],
            )
            .expect("the multiplier holds the row")
            .expect("the curvature is negative");
            let curvature = raised.precision[[0, 0]] / (multiplier * multiplier);
            assert!((curvature - floor).abs() <= 1e-13 && (raised.lowest + size).abs() <= 1e-13, "{raised:?}");
            let ((own_mean, own_spread), (mean, spread)) = (law(-size, 1.0 / size), law(curvature, 60.0));
            assert!((own_spread - spread - 3.0 * (size + floor)).abs() <= 30.0 * size * size, "at {size}: {own_spread}, {spread}");
            assert!((own_mean - mean - 2.0 * (size + floor)).abs() <= 15.0 * size * size, "at {size}: {own_mean}, {mean}");
        }
    }

    #[test]
    fn negative_curvature_on_the_face_is_refused_by_name_2765() {
        let m = array![[1.0, 0.0], [0.0, -0.1]];
        let refusal =
            ConeLaplace::evaluate(&array![[1.0, 0.0]], &array![0.0], &array![0.0, 0.0], &array![2.0, 0.0], &m)
                .expect_err("the free direction has negative curvature");
        assert!(matches!(refusal, ConeLaplaceRefusal::NotPositiveDefinite { .. }), "{refusal}");
    }

    /// Both derivatives where the curvature along the normals is lifted: below `−κ` of the
    /// multipliers' own, past the fold of the continuation, and past the point where `M + AᵀT̃A` at
    /// the starting sites is indefinite. Rows at rest, moving, and three over two directions, whose
    /// multipliers are only fixed as the shortest ones. The lift reads the multipliers of `g = Aᵀμ`, so
    /// the moving rows hold the mode at every `θ`.
    #[test]
    fn both_derivatives_hold_where_the_normal_curvature_is_lifted_3173() {
        for corner in [-0.2, -1.5, -9.0] {
            for (label, family) in [
                ("rows at rest", Family::new(corner)),
                ("moving rows", Family::moving_at_a_mode(corner)),
                ("dependent rows", Family::dependent(corner)),
            ] {
                assert!(family.term([0.0, 0.0]).lifted.is_some(), "{label}, M11 {corner}: nothing was lifted");
                family.check_first_order(&format!("{label}, M11 {corner}"));
                family.check_second_order(&format!("{label}, M11 {corner}"));
            }
        }
    }

    /// The negative control the fold refusal needs: the same one-row geometry on the indefinite
    /// side of `M11 = 0`, where the other derivative pins in this module already evaluate, must
    /// PRICE rather than refuse. A refusal that fires on every indefinite `M` would be
    /// indistinguishable from the one above, and the whole point of the continuation is that an
    /// indefinite `M` is inside the regime until the boundary (gam#4571).
    #[test]
    fn an_indefinite_precision_inside_the_continuation_prices_rather_than_folding_4571() {
        let mu = 2.0;
        let m = array![[-0.02, 0.0], [0.0, 1.0]];
        let priced = ConeLaplace::evaluate(
            &array![[1.0, 0.0]],
            &array![0.0],
            &array![0.0, 0.0],
            &array![mu, 0.0],
            &m,
        )
        .expect("an indefinite precision inside the continuation is inside the regime");
        assert!(
            priced.value().is_finite(),
            "the term prices a finite value there: {:e}",
            priced.value()
        );
    }
}
