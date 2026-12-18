//! The curvature a constrained mode is priced with along the normals of its binding rows, where the
//! precision's own is negative (gam#3173).
//!
//! # What it is for
//!
//! At a constrained mode with multipliers `μ` the posterior falls off along a binding row's
//! normal as `e^{−μt − σt²/2}`. The multiplier alone makes the mode a strict minimum, so `σ` may
//! be negative. With `x = σ/μ²` the half-line's mass is `(1/μ)·(1 − x + 3x² − …)`: every power of
//! `x` is one order of the Laplace expansion further out. The series diverges, and for `x < 0`
//! what it defines is only fixed up to the tail `e^{−1/(2|x|)}` where `μt` and `|σ|t²/2` balance.
//! Below about `x = −0.16` the continued variance is negative, and no tilted law that depends on
//! the cavity alone has a positive one below `x = −1/4`. A mode there has a posterior. It is the
//! quadratic along the normal that has stopped describing it.
//!
//! # What is priced
//!
//! With `B = diag(μ)A` over the binding rows, `t = Bδ` measures a step off the face in units of
//! its multipliers. The curvature of `M` given the face, in those units, is the symmetric `X` with
//! `tᵀXt = min{δᵀMδ : Bδ = t}`; one row has `X = σ/μ²`. The precision that is priced is
//!
//! ```text
//! M' = M + Bᵀh(X)B,    h(x) = 2w³/(w² + s²),  w = max(0, −x − κ),  s = 1/4,
//! ```
//!
//! with `h` a matrix function. An eigenvalue at or above `−κ` stays as it is. One far below is
//! priced at its size, `|x| − 2κ`, and none below `−0.09`. `h` has two continuous derivatives, so
//! the criterion keeps its gradient and Hessian where an eigenvalue passes `−κ`.
//!
//! `κ = 1/(2 ln(1/ε))` is where the tail `e^{−1/(2|x|)}` falls under the rounding `ε`: down to
//! there the continuation is one number, and it is priced exactly. The turn to `|x|` is centred on
//! the `1/4` below which no tilted variance is left to continue. At `x = −0.1` the priced mass is
//! still within 5% of the continued one.
//!
//! Far below, `μ` is no longer the scale the posterior falls off on. A row about to leave the face
//! has `μ → 0` at a finite `σ`, and any price that is a multiple of `μ²` there gives it the mass
//! `1/μ`: a criterion of minus infinity at an ordinary smoothing strength. `|σ|` is the scale that
//! is left, and the mass goes to `√(π/(2|σ|))`. How far the density really reaches depends on
//! derivatives that `M` does not hold, so this is a size and not an approximation with an order.
//!
//! # How it is computed
//!
//! For any `c` with `Λ_c = M + cBᵀB` positive definite, `G = BΛ_c⁻¹Bᵀ = (X + c)⁻¹`. Dependent
//! normals give `G` a zero eigenvalue, the direction no step reaches. So
//! `Bᵀh(X)B = BᵀΦ(G)B` with `Φ(γ) = h(1/γ − c)`, and `Φ(0) = 0`. The result does not depend on
//! `c`. Such a `c` exists exactly when `M` is positive definite on the face.

use super::cone_laplace::ConeLaplaceRefusal;
use crate::estimate::reml::reml_outer_engine::SignedRows;
use faer::Side;
use gam_linalg::dense::trace_product;
use gam_linalg::faer_ndarray::{FaerCholesky, FaerEigh};
use gam_linalg::matrix::symmetrize;
use gam_math::roundoff::accumulation_growth;
use ndarray::{Array1, Array2, Axis};

/// `κ`: the relative curvature down to which the half-line's continuation is one number to
/// rounding, `e^{−1/(2κ)} = ε`.
fn resolved_curvature() -> f64 {
    -0.5 / f64::EPSILON.ln()
}

/// `s²`: the lift passes half of `2w` at `w = s`.
const TURN_SQUARED: f64 = 1.0 / 16.0;

/// `h` in `w = −x − κ`.
fn lift(w: f64) -> f64 {
    if w > 0.0 { 2.0 * w * w * w / (w * w + TURN_SQUARED) } else { 0.0 }
}

/// `h[w₁, w₂]`. Where both are lifted, `h(w) = 2w − 2s²·Re 1/(w + is)` gives it without a
/// difference.
fn lift_difference(a: f64, b: f64) -> f64 {
    let (a, b) = (a.max(b), a.min(b));
    if a <= 0.0 {
        return 0.0;
    }
    if b <= 0.0 {
        return lift(a) / (a - b);
    }
    let s2 = TURN_SQUARED;
    2.0 - 2.0 * s2 * (s2 - a * b) / ((a * a + s2) * (b * b + s2))
}

/// `h[w₁, w₂, w₃]`.
fn lift_second_difference(w: [f64; 3]) -> f64 {
    let mut w = w;
    w.sort_by(|a, b| b.total_cmp(a));
    let [a, b, c] = w;
    if a <= 0.0 {
        return 0.0;
    }
    if c > 0.0 {
        let s2 = TURN_SQUARED;
        return -2.0 * s2 * (a * b * c - s2 * (a + b + c)) / ((a * a + s2) * (b * b + s2) * (c * c + s2));
    }
    (lift_difference(a, b) - lift_difference(b, c)) / (a - c)
}

/// The rows at zero slack with what the lift reads of the mode there.
pub(super) struct BindingFace<'a> {
    /// Unit normals, one per row at zero slack.
    pub rows: Array2<f64>,
    /// The caller's row each was read from, and its norm there.
    pub sources: Vec<usize>,
    pub norms: Vec<f64>,
    /// The minimum-norm multipliers of `g = Aᵀμ`.
    pub multipliers: &'a Array1<f64>,
}

/// `X` at one face of a precision that is not positive definite, read through `G = BΛ_c⁻¹Bᵀ`.
struct FaceCurvature {
    /// `c`, and the diagonal of `Λ_c`'s Cholesky factor.
    shift: f64,
    factor: Array1<f64>,
    /// `Λ_c⁻¹`, `B`, `V = Λ_c⁻¹Bᵀ` and `G = BV`.
    inverse: Array2<f64>,
    weighted: Array2<f64>,
    solved: Array2<f64>,
    coupled: Array2<f64>,
    /// `G`'s largest eigenvalue, its eigenvectors, and `1/γ = x + c` (infinite in a direction no
    /// step reaches).
    largest: f64,
    basis: Array2<f64>,
    reciprocal: Vec<f64>,
}

impl FaceCurvature {
    /// `None` where `M` is positive definite: `X` has a negative eigenvalue only where `M` has one.
    fn at(precision: &Array2<f64>, face: &BindingFace<'_>) -> Result<Option<Self>, ConeLaplaceRefusal> {
        if precision.cholesky(Side::Lower).is_ok() {
            return Ok(None);
        }
        let (n, p) = face.rows.dim();
        let binding = face.multipliers.mapv(|value| value.max(0.0));
        let weighted = scaled_rows(&binding, &face.rows);
        let weight = weighted.t().dot(&weighted);
        let largest = |matrix: &Array2<f64>| matrix.diag().iter().fold(0.0_f64, |top, value| top.max(value.abs()));
        let (weight_scale, precision_scale) = (largest(&weight), largest(precision));
        let refused = ConeLaplaceRefusal::NotPositiveDefinite { sweep: 0 };
        if weight_scale == 0.0 {
            return Err(refused);
        }
        // Doubled until `Λ_c` is positive definite, then once more, which keeps every `x + c` above
        // `c/2`. Once `M` is lost in the rounding of `cBᵀB`, the face itself is not positive definite.
        let mut shift = 1.0_f64;
        while symmetrize(&(precision + &(shift * &weight))).cholesky(Side::Lower).is_err() {
            shift *= 2.0;
            if !(shift * weight_scale * f64::EPSILON < precision_scale) {
                return Err(refused);
            }
        }
        shift *= 2.0;
        let factor = symmetrize(&(precision + &(shift * &weight))).cholesky(Side::Lower).map_err(|_| refused)?;
        let inverse = symmetrize(&factor.solve_mat(&Array2::<f64>::eye(p)));
        let solved = inverse.dot(&weighted.t());
        let coupled = symmetrize(&weighted.dot(&solved));
        let (values, basis) = coupled.eigh(Side::Lower).map_err(|error| ConeLaplaceRefusal::Singular {
            reason: format!("binding normals: {error:?}"),
        })?;
        let band = gam_linalg::roundoff::symmetric_spectrum_rounding_band(&values.to_vec());
        let reciprocal =
            values.iter().map(|&value| if value > band { 1.0 / value } else { f64::INFINITY }).collect();
        Ok(Some(Self {
            shift,
            factor: factor.diag().to_owned(),
            inverse,
            weighted,
            solved,
            coupled,
            largest: values[n - 1],
            basis,
            reciprocal,
        }))
    }
}

/// The precision of the normal law that stands, cut off at the constraints, for the posterior at a
/// constrained mode whose own precision `M` is not positive definite (gam#4638).
///
/// It is `M + Bᵀ(max(X, x₀) − X)B`, with the eigenvectors of `X`: along the binding normals a
/// curvature below `x₀` becomes `x₀`, and nothing else moves. It is positive definite wherever `M`
/// is so on the face. There the multipliers hold the mode, and the law is theirs: exponential in the
/// distance from the bound.
///
/// In units of `1/μ` a curvature `x` moves the mean of that distance by `−2x` and its spread by
/// `−3x`. So `|x|` in place of `x` would be off by twice as much, and too narrow the more the
/// curvature is negative. `x₀` moves the spread by the accuracy the moments are computed to.
#[derive(Clone, Debug)]
pub struct RaisedPrecision {
    pub precision: Array2<f64>,
    /// The lowest `x`, in units of the squared multipliers.
    pub lowest: f64,
}

impl RaisedPrecision {
    pub(super) fn at(precision: &Array2<f64>, face: &BindingFace<'_>) -> Result<Option<Self>, ConeLaplaceRefusal> {
        let Some(FaceCurvature { shift, weighted, basis, reciprocal, .. }) = FaceCurvature::at(precision, face)?
        else {
            return Ok(None);
        };
        let lowest = reciprocal.iter().fold(f64::INFINITY, |low, &s| low.min(s - shift));
        if !(lowest < 0.0) {
            return Ok(None);
        }
        let floor = super::ORTHANT_MOMENT_RELATIVE_TOLERANCE / 3.0;
        let heights = Array1::from_iter(reciprocal.iter().map(|&s| (floor + shift - s).max(0.0)));
        let on_normals = basis.t().dot(&weighted);
        let added = on_normals.t().dot(&scaled_rows(&heights, &on_normals));
        Ok(Some(Self { precision: symmetrize(&(precision + &added)), lowest }))
    }
}

/// `Bᵀh(X)B` at one mode where it is not zero, with what its derivatives read.
#[derive(Clone, Debug)]
pub(super) struct NormalLift {
    rows: Array2<f64>,
    sources: Vec<usize>,
    norms: Vec<f64>,
    /// `(AᵀA)⁺`, through which the minimum-norm multipliers move.
    normal_inverse: Array2<f64>,
    multipliers: Array1<f64>,
    /// `(AᵀA)⁺g`, so that `μ = A·potential`.
    potential: Array1<f64>,
    shift: f64,
    /// `Λ_c⁻¹`, `B`, `V = Λ_c⁻¹Bᵀ` and `G = BV`.
    inverse: Array2<f64>,
    weighted: Array2<f64>,
    solved: Array2<f64>,
    coupled: Array2<f64>,
    /// `G`'s eigenvectors, `1/γ` (infinite in a direction no step reaches) and `w = −x − κ`.
    basis: Array2<f64>,
    reciprocal: Vec<f64>,
    excess: Vec<f64>,
    /// `Φ(G)`.
    curvature: Array2<f64>,
    /// A bound on the rounding of `G`, amplified by `Λ_c`'s conditioning.
    coupled_error: f64,
}

/// One coordinate's motion of the lift.
#[derive(Clone, Debug)]
pub(super) struct NormalLiftRate {
    rows: Array2<f64>,
    multipliers: Array1<f64>,
    potential: Array1<f64>,
    /// `Ḃ`, `Λ̇_cV`, `V̇` and `Φ̇`.
    weighted: Array2<f64>,
    precision_on_solved: Array2<f64>,
    solved: Array2<f64>,
    curvature: Array2<f64>,
    /// `Ġ` in `G`'s eigenbasis.
    coupled: Array2<f64>,
    /// `Y = ΦḂ + ½Φ̇B`, so that the lift moves by `BᵀY + YᵀB`.
    half: Array2<f64>,
    /// `ṀΛ⁻¹Bᵀ` for the unlifted drift, and `(Ṁ + BᵀY + YᵀB)Λ⁻¹Bᵀ`.
    drift_on_normals: Array2<f64>,
    lifted_drift_on_normals: Array2<f64>,
}

/// What the lift's derivatives contract at the converged posterior `(Λ, δ̄)`.
#[derive(Clone, Debug)]
pub(super) struct LiftedPosterior {
    lift: NormalLift,
    /// `Λ⁻¹Bᵀ = R·to_weighted` and `V = R·to_solved` over the retained rows' solves `R = Λ⁻¹Aᵀ`, so
    /// a precision drift known on `R` is known on both.
    to_weighted: Array2<f64>,
    to_solved: Array2<f64>,
    /// `Λ⁻¹`, and `Λ⁻¹Bᵀ`.
    inverse: Array2<f64>,
    normal_solves: Array2<f64>,
    /// `K = Λ⁻¹ + δ̄δ̄ᵀ` against `Bᵀ`, and `K` itself.
    moment: Array2<f64>,
    moment_on_weighted: Array2<f64>,
    /// `DΦ[BKBᵀ]`, and `BKBᵀ` in `G`'s eigenbasis.
    adjoint: Array2<f64>,
    moment_coupled: Array2<f64>,
    /// The vectors `ℓ_a` a second precision drift is read on, one per lifted direction, and `y_a`:
    /// `tr(DΦ[BKBᵀ]·VᵀM̈V) = 2Σ_a y_aᵀM̈ℓ_a`.
    loads: Array2<f64>,
    partners: Array2<f64>,
}

/// `X + Xᵀ`.
fn with_transpose(matrix: &Array2<f64>) -> Array2<f64> {
    matrix + &matrix.t()
}

fn scaled_rows(scale: &Array1<f64>, rows: &Array2<f64>) -> Array2<f64> {
    rows * &scale.view().insert_axis(Axis(1))
}

impl NormalLift {
    /// The lift of `precision` at this face, `None` where no eigenvalue of `X` lies below `−κ`.
    pub(super) fn at(
        precision: &Array2<f64>,
        face: BindingFace<'_>,
        gradient: &Array1<f64>,
    ) -> Result<Option<Self>, ConeLaplaceRefusal> {
        let Some(FaceCurvature { shift, factor, inverse, weighted, solved, coupled, largest, basis, reciprocal }) =
            FaceCurvature::at(precision, &face)?
        else {
            return Ok(None);
        };
        let BindingFace { rows, sources, norms, multipliers } = face;
        let (n, p) = rows.dim();
        let singular = |what: &str, reason: String| ConeLaplaceRefusal::Singular { reason: format!("{what}: {reason}") };
        let kappa = resolved_curvature();
        let excess: Vec<f64> = reciprocal.iter().map(|&s| shift - s - kappa).collect();
        if !excess.iter().any(|&w| w > 0.0) {
            return Ok(None);
        }
        let heights = Array1::from_iter(excess.iter().map(|&w| lift(w)));
        let curvature = basis.dot(&scaled_rows(&heights, &basis.t().to_owned()));
        let (normal_values, normal_vectors) = symmetrize(&rows.t().dot(&rows))
            .eigh(Side::Lower)
            .map_err(|error| singular("zero-slack normals", format!("{error:?}")))?;
        let band = gam_linalg::roundoff::symmetric_spectrum_rounding_band(&normal_values.to_vec());
        let reciprocals = normal_values.mapv(|value| if value > band { 1.0 / value } else { 0.0 });
        let normal_inverse = normal_vectors.dot(&scaled_rows(&reciprocals, &normal_vectors.t().to_owned()));
        let (widest, narrowest) = factor
            .iter()
            .fold((0.0_f64, f64::INFINITY), |(widest, narrowest), &pivot| (widest.max(pivot), narrowest.min(pivot)));
        Ok(Some(Self {
            potential: normal_inverse.dot(gradient),
            coupled_error: accumulation_growth(3 * p + n + 1) * (widest / narrowest).powi(2) * largest,
            rows,
            sources,
            norms,
            normal_inverse,
            multipliers: multipliers.clone(),
            shift,
            inverse,
            weighted,
            solved,
            coupled,
            basis,
            reciprocal,
            excess,
            curvature,
        }))
    }

    /// `Bᵀh(X)B`.
    pub(super) fn added_precision(&self) -> Array2<f64> {
        symmetrize(&self.weighted.t().dot(&self.curvature.dot(&self.weighted)))
    }

    /// `Φ[γ_i, γ_j]`. With `s = 1/γ` it is `s_is_j·h[w_i, w_j]`, and `Φ(0) = 0` where one is infinite.
    fn difference(&self, i: usize, j: usize) -> f64 {
        let (s_i, s_j) = (self.reciprocal[i], self.reciprocal[j]);
        let (w_i, w_j) = (self.excess[i], self.excess[j]);
        match (s_i.is_finite(), s_j.is_finite()) {
            (true, true) => s_i * s_j * lift_difference(w_i, w_j),
            (true, false) => s_i * lift(w_i),
            (false, true) => s_j * lift(w_j),
            (false, false) => 0.0,
        }
    }

    /// `Φ[γ_i, γ_j, γ_k] = s_is_js_k·(s_i·h[w_i, w_j, w_k] − h[w_j, w_k])`, and its limits where an
    /// `s` is infinite.
    fn second_difference(&self, indices: [usize; 3]) -> f64 {
        let mut finite = [(0.0_f64, 0.0_f64); 3];
        let mut count = 0;
        for index in indices {
            if self.reciprocal[index].is_finite() {
                finite[count] = (self.reciprocal[index], self.excess[index]);
                count += 1;
            }
        }
        let [(s_i, w_i), (s_j, w_j), (s_k, w_k)] = finite;
        match count {
            3 => {
                s_i * s_j * s_k * (s_i * lift_second_difference([w_i, w_j, w_k]) - lift_difference(w_j, w_k))
            }
            2 => s_i * s_j * (s_i * lift_difference(w_i, w_j) - lift(w_j)),
            1 => s_i * s_i * lift(w_i),
            _ => 0.0,
        }
    }

    fn in_basis(&self, matrix: &Array2<f64>) -> Array2<f64> {
        self.basis.t().dot(&matrix.dot(&self.basis))
    }

    /// `DΦ(G)[E]` in `G`'s eigenbasis, from `E` there.
    fn curvature_rate_in_basis(&self, rate: &Array2<f64>) -> Array2<f64> {
        Array2::from_shape_fn(rate.dim(), |(i, j)| self.difference(i, j) * rate[[i, j]])
    }

    /// The motion `μ' = r₁ + A·ω` with `Aᵀμ' = r₂`, and `ω`: what differentiating `μ = A·potential`,
    /// `Aᵀμ = g` leaves to solve at every order.
    fn multiplier_motion(&self, direct: Array1<f64>, moment: &Array1<f64>) -> (Array1<f64>, Array1<f64>) {
        let potential = self.normal_inverse.dot(&(moment - &self.rows.t().dot(&direct)));
        (direct + self.rows.dot(&potential), potential)
    }

    /// `diag(scale)·rows` over the rows that bind: one with no positive multiplier is not in `B`.
    fn binding(&self, scale: &Array1<f64>, rows: &Array2<f64>) -> Array2<f64> {
        let kept = Array1::from_shape_fn(scale.len(), |i| if self.multipliers[i] > 0.0 { scale[i] } else { 0.0 });
        scaled_rows(&kept, rows)
    }
}

/// The converged posterior a [`LiftedPosterior`] reads.
pub(super) struct ConvergedSites<'a> {
    /// The retained unit rows `A`, their caller rows and site precisions.
    pub rows: &'a Array2<f64>,
    pub sources: &'a [usize],
    pub tau: &'a Array1<f64>,
    pub inverse: &'a Array2<f64>,
    pub mean_offset: &'a Array1<f64>,
}

impl LiftedPosterior {
    /// The rows of what the lift adds to the precision, `Bᵀh(X)B`: one for each eigenvector of `G`
    /// whose curvature it lifts.
    pub(super) fn added_rows(&self) -> SignedRows {
        let NormalLift { basis, excess, weighted, .. } = &self.lift;
        let heights = excess.iter().map(|&w| lift(w)).collect();
        SignedRows::of(&heights, &basis.t().dot(weighted))
    }

    /// What the derivatives read, with the error the lift leaves in `L`.
    pub(super) fn new(lift: NormalLift, sites: &ConvergedSites<'_>) -> (Self, f64) {
        let n = lift.sources.len();
        // Every row with a positive multiplier is retained.
        let to_weighted = Array2::from_shape_fn((sites.sources.len(), n), |(retained, i)| {
            if sites.sources[retained] == lift.sources[i] { lift.multipliers[i].max(0.0) } else { 0.0 }
        });
        // `ΛV = Bᵀ(I + (Φ − c)G) + AᵀT̃AV`.
        let mut share = lift.curvature.dot(&lift.coupled) - &(lift.shift * &lift.coupled);
        share.diag_mut().mapv_inplace(|value| value + 1.0);
        let to_solved = to_weighted.dot(&share) + scaled_rows(sites.tau, &sites.rows.dot(&lift.solved));
        let offset = sites.mean_offset.view().insert_axis(Axis(1));
        let moment = sites.inverse + &offset.dot(&offset.t());
        let moment_on_weighted = moment.dot(&lift.weighted.t());
        let moment_coupled = lift.in_basis(&lift.weighted.dot(&moment_on_weighted));
        let adjoint_in_basis = lift.curvature_rate_in_basis(&moment_coupled);
        let adjoint = lift.basis.dot(&adjoint_in_basis).dot(&lift.basis.t());
        let lifted: Vec<usize> = (0..n).filter(|&a| lift.excess[a] > 0.0).collect();
        // `DΦ[·]` has no entry between two directions that are not lifted, so it is
        // `Σ_a (u_aq_aᵀ + q_au_aᵀ)` over the lifted ones, each shared pair halved.
        let shares = Array2::from_shape_fn((n, lifted.len()), |(j, a)| {
            let half = if lift.excess[j] > 0.0 { 0.5 } else { 1.0 };
            half * adjoint_in_basis[[lifted[a], j]]
        });
        let to_coefficients = lift.solved.dot(&lift.basis);
        // `L` moves by `½tr(K·BᵀDΦ[δG]B) = ½tr(DΦ[BKBᵀ]·δG)` with an error `δG`.
        let error = 0.5 * lift.coupled_error * adjoint_in_basis.iter().map(|value| value.abs()).sum::<f64>();
        let posterior = Self {
            to_weighted,
            to_solved,
            inverse: sites.inverse.clone(),
            normal_solves: sites.inverse.dot(&lift.weighted.t()),
            moment,
            moment_on_weighted,
            adjoint,
            moment_coupled,
            loads: to_coefficients.select(Axis(1), &lifted),
            partners: to_coefficients.dot(&shares),
            lift,
        };
        (posterior, error)
    }

    /// The caller's row each row at zero slack was read from, and its norm there.
    pub(super) fn sources(&self) -> (&[usize], &[f64]) {
        (&self.lift.sources, &self.lift.norms)
    }

    /// The vectors a pair's second precision drift is read on.
    pub(super) fn loads(&self) -> &Array2<f64> {
        &self.loads
    }

    /// The lift's motion along a coordinate with KKT-gradient rate `ġ`, precision drift `Ṁ` known on
    /// `R`, and normals moving by `row_rate`.
    pub(super) fn rate(
        &self,
        gradient_rate: &Array1<f64>,
        precision_rate_on_normals: &Array2<f64>,
        row_rate: Option<Array2<f64>>,
    ) -> NormalLiftRate {
        let lift = &self.lift;
        let rows = row_rate.unwrap_or_else(|| Array2::zeros(lift.rows.raw_dim()));
        let (multipliers, potential) = lift.multiplier_motion(
            rows.dot(&lift.potential),
            &(gradient_rate - &rows.t().dot(&lift.multipliers)),
        );
        let weighted = lift.binding(&multipliers, &lift.rows) + lift.binding(&lift.multipliers, &rows);
        let moved_on_solved = weighted.dot(&lift.solved);
        let precision_on_solved = precision_rate_on_normals.dot(&self.to_solved)
            + lift.shift * (weighted.t().dot(&lift.coupled) + lift.weighted.t().dot(&moved_on_solved));
        let solved = lift.inverse.dot(&(&weighted.t() - &precision_on_solved));
        let coupled = lift.in_basis(
            &(with_transpose(&moved_on_solved) - &symmetrize(&lift.solved.t().dot(&precision_on_solved))),
        );
        let curvature = lift.basis.dot(&lift.curvature_rate_in_basis(&coupled)).dot(&lift.basis.t());
        let half = lift.curvature.dot(&weighted) + 0.5 * curvature.dot(&lift.weighted);
        let drift_on_normals = precision_rate_on_normals.dot(&self.to_weighted);
        let lifted_drift_on_normals = &drift_on_normals
            + &lift.weighted.t().dot(&half.dot(&self.normal_solves))
            + half.t().dot(&lift.weighted.dot(&self.normal_solves));
        NormalLiftRate {
            rows,
            multipliers,
            potential,
            weighted,
            precision_on_solved,
            solved,
            curvature,
            coupled,
            half,
            drift_on_normals,
            lifted_drift_on_normals,
        }
    }

    /// `BᵀY + YᵀB`, the lift's own drift.
    pub(super) fn drift(&self, rate: &NormalLiftRate) -> Array2<f64> {
        with_transpose(&self.lift.weighted.t().dot(&rate.half))
    }

    /// `½tr(KD̈) − ½tr(Λ⁻¹Ṁ'_lΛ⁻¹Ṁ'_k) + ½tr(Λ⁻¹Ṁ_lΛ⁻¹Ṁ_k)`, with `D = Bᵀh(X)B` and `Ṁ' = Ṁ + Ḋ`:
    /// the share of `d²L` that `D̈` carries, and what a criterion that takes its log-determinant
    /// Hessian on `Ṁ` leaves out of the one on `Ṁ'`.
    pub(super) fn second_order(
        &self,
        rate_k: &NormalLiftRate,
        rate_l: &NormalLiftRate,
        gradient_pair_rate: &Array1<f64>,
        precision_pair_rate_on_loads: &Array2<f64>,
        row_pair_rate: Option<Array2<f64>>,
    ) -> f64 {
        let lift = &self.lift;
        let rows = row_pair_rate.unwrap_or_else(|| Array2::zeros(lift.rows.raw_dim()));
        let direct = rate_k.rows.dot(&rate_l.potential) + rate_l.rows.dot(&rate_k.potential) + rows.dot(&lift.potential);
        let moment = gradient_pair_rate
            - &rate_k.rows.t().dot(&rate_l.multipliers)
            - &rate_l.rows.t().dot(&rate_k.multipliers)
            - &rows.t().dot(&lift.multipliers);
        let (multipliers, _) = lift.multiplier_motion(direct, &moment);
        let weighted = lift.binding(&multipliers, &lift.rows)
            + lift.binding(&rate_k.multipliers, &rate_l.rows)
            + lift.binding(&rate_l.multipliers, &rate_k.rows)
            + lift.binding(&lift.multipliers, &rows);
        // `tr(DΦ[BKBᵀ]·G̈)`: what moves `G` twice, the shift's own share of `Λ̈_c` included.
        let on_solved = weighted.dot(&lift.solved);
        let (moved_k, moved_l) = (rate_k.weighted.dot(&lift.solved), rate_l.weighted.dot(&lift.solved));
        let shifted = 2.0 * (on_solved.t().dot(&lift.coupled) + moved_k.t().dot(&moved_l));
        let coupled_twice = 2.0 * trace_product(&self.adjoint, &on_solved)
            + 2.0 * trace_product(&self.adjoint, &rate_k.weighted.dot(&rate_l.solved))
            - 2.0 * trace_product(&self.adjoint, &rate_l.solved.t().dot(&rate_k.precision_on_solved))
            - lift.shift * trace_product(&self.adjoint, &shifted)
            - 2.0 * (&self.partners * precision_pair_rate_on_loads).sum();
        let n = lift.excess.len();
        let mut curved = 0.0;
        for i in 0..n {
            for j in 0..n {
                for c in 0..n {
                    if lift.excess[i] > 0.0 || lift.excess[j] > 0.0 || lift.excess[c] > 0.0 {
                        curved += lift.second_difference([i, j, c])
                            * self.moment_coupled[[i, j]]
                            * rate_k.coupled[[i, c]]
                            * rate_l.coupled[[c, j]];
                    }
                }
            }
        }
        let moment_trace = 2.0 * trace_product(&lift.curvature, &weighted.dot(&self.moment_on_weighted))
            + 2.0
                * trace_product(
                    &lift.curvature,
                    &rate_k.weighted.dot(&self.moment.dot(&rate_l.weighted.t())),
                )
            + 2.0 * trace_product(&rate_l.curvature, &rate_k.weighted.dot(&self.moment_on_weighted))
            + 2.0 * trace_product(&rate_k.curvature, &rate_l.weighted.dot(&self.moment_on_weighted))
            + coupled_twice
            + 2.0 * curved;
        // `tr(Λ⁻¹(BᵀY + YᵀB)Λ⁻¹X) = 2tr(YΛ⁻¹·XΛ⁻¹Bᵀ)`.
        let crossed = trace_product(&rate_l.half.dot(&self.inverse), &rate_k.lifted_drift_on_normals)
            + trace_product(&rate_k.half.dot(&self.inverse), &rate_l.drift_on_normals);
        0.5 * moment_trace - crossed
    }
}
