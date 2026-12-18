//! The posterior of a fit whose coefficients satisfy `Aβ ≥ b`.
//!
//! # What the posterior is when inequality constraints are active
//!
//! A shape- or box-constrained fit restricts the PRIOR SUPPORT to the feasible
//! set `C = {β : Aβ ≥ b}` (a user asserting monotonicity is asserting that the
//! non-monotone coefficient vectors have prior mass zero). The posterior is
//! therefore the penalized likelihood restricted to `C` and renormalized:
//!
//! ```text
//! π(β | y) ∝ exp(−ℓ_p(β)) · 1_C(β)
//! ```
//!
//! Expanding `ℓ_p` at the constrained mode `β̂` — where the KKT conditions give
//! `g := ∇ℓ_p(β̂) = A_actᵀλ` with `λ ≥ 0` and `H := ∇²ℓ_p(β̂)` — and completing
//! the square gives, to Laplace order,
//!
//! ```text
//! π ≈ N(β; β_unc, Σ) truncated to C,   β_unc = β̂ − Σ·∇ℓ_p(β̂),   Σ = φ·H⁻¹
//! ```
//!
//! The Gaussian is centred at the UNCONSTRAINED centre `β_unc`, not at the
//! boundary mode: truncating a Gaussian does not move its pre-truncation mean,
//! so a law centred at the KKT mode is a different (half-normal-shaped)
//! distribution. The posterior draws of a constrained Gaussian fit are of this law.
//!
//! # The exact decomposition this module computes
//!
//! Let `A` be the retained constraint rows (`q × p`), `W = A Σ Aᵀ` and
//! `G = Σ Aᵀ W⁻¹`, and let `P = I − G A` be the `Σ⁻¹`-orthogonal projector onto
//! `null(A)`. Split the deviation `d = β − β_unc` as `d = P d + G(A d)` and set
//! `t = P d`, `u = A β − b = (A β_unc − b) + A d`. Under the UNTRUNCATED law:
//!
//! * `Cov(t, u) = P Σ Aᵀ = Σ Aᵀ − Σ Aᵀ W⁻¹ (A Σ Aᵀ) = 0`, so `t` and `u` are
//!   independent;
//! * `E[t] = 0` and `Cov(t) = P Σ Pᵀ = Z(Zᵀ Σ⁻¹ Z)⁻¹Zᵀ` for any basis `Z` of
//!   `null(A)`;
//! * `u ~ N(A β_unc − b, W)`.
//!
//! Feasibility is `u ≥ 0` and what the rows beside `A` ask of `u` (below), which
//! constrains ONLY `u`. Because `t` is independent of `u`, conditioning leaves `t`
//! untouched, so the truncated moments are exactly
//!
//! ```text
//! E_π[β]   = β_unc + G·(E[u] − E_untrunc[u])
//! Cov_π[β] = Σ − G·(W − Cov[u])·Gᵀ
//! ```
//!
//! with `(E[u], Cov[u])` the first two moments of the `q`-dimensional Gaussian
//! `N(A β_unc − b, W)` restricted to that region.
//!
//! # Why the two obvious answers are both wrong
//!
//! Reading the covariance formula at its two endpoints:
//!
//! * `Cov[u] := W` (no truncation) returns `Σ` — the full unconstrained
//!   covariance. This is the answer that ignores the constraint entirely, and
//!   it over-states the spread along every constrained direction.
//! * `Cov[u] := 0` returns `Σ − G W Gᵀ = P Σ Pᵀ`, the active-face reduction
//!   `Z(ZᵀHZ)⁻¹Zᵀ`, which reports EXACTLY ZERO variance for a fully pinned
//!   coordinate. That is the `λ → ∞` limit: it is correct only for a
//!   constraint whose multiplier is infinite.
//!
//! An EQUALITY / gauge / identifiability constraint genuinely deletes a degree
//! of freedom and zero variance is right for it — but those are absorbed into
//! the basis in this codebase, so the deleted direction is not a coordinate at
//! all. An INEQUALITY does not delete a direction, it halves one: the posterior
//! along the constraint normal is supported on a half-line, its mode sits at
//! the endpoint, and its variance does not. In the scalar case `X ~ N(μ,σ²)`
//! truncated to `[0,∞)` with `α = −μ/σ` and `λ(α) = φ(α)/Φ̄(α)`,
//! `Var(X) = σ²(1 + αλ − λ²)`, which is `0.3634σ²` when the mode sits exactly
//! on the bound and decays as `σ²/α²` only as the multiplier diverges.
//!
//! Since truncating a Gaussian to a convex set can only shrink its covariance,
//! `P Σ Pᵀ ≺ Cov_π[β] ≺ Σ` strictly at every finite multiplier.
//!
//! # No tightness predicate
//!
//! Nothing here classifies a row as "active". A row enters through its
//! standardized slack `s_j = (a_jᵀβ_unc − b_j)/sd_j` and its contribution
//! varies smoothly with it, so a row at slack `1e-9` and a row at slack `0`
//! give nearly the same answer instead of differing by a full `σ²`. The only
//! cut on TIGHTNESS is dropping rows whose truncated mass `Φ̄(s_j)` is below
//! double-precision resolution, a bound read off `f64::EPSILON` rather than
//! tuned.
//!
//! # More rows than directions
//!
//! A shape constraint can bring far more rows than the coefficients have directions: a
//! derivative bound at every observed exit time, or the `2k(k − 1)` differences of a `k × k`
//! surface that rises both ways, all of which meet where the surface is flat. `W = A Σ Aᵀ` over
//! all of them is singular, so the coordinates `u` are as many independent rows as have a lift
//! `G = Σ Aᵀ W⁻¹` to the accuracy the moments are reported to. Every other row the law reaches
//! is linear in `u` up to a part without posterior spread, `a·β − b = c·u − t` with `c = a·G`,
//! and stays as the wall `c·u ≥ t` ([`ConstrainedPosteriorCorrection::walls`]). The far side of
//! a two-sided bound is the wall `−u_k ≥ −upper`. Without these walls the mean of a surface
//! fitted to falling data lies outside its constraints. Neighbouring rows of a derivative bound
//! ask nearly the same, so of many walls only those are kept that hold the moments.

use gam_math::probability::{normal_logsf, standard_normal_quantile_from_log_cdf};
use crate::estimate::ParametricColumnConditioning;
use crate::strength_average::{AveragedCorrection, Walls};
use gam_linalg::triangular::{
    back_substitution_lower_transpose_matrix, forward_substitution_lower_matrix,
};
use gam_problem::LinearInequalityConstraints;

/// `ln(1 − e^d)` for `d`, the log of the fraction of a half-line's mass that an
/// upper limit removes. `d = −∞` is the unbounded coordinate and returns exactly
/// `0`, which is what lets an infinite upper limit reproduce the half-line
/// arithmetic bit for bit; a fraction that rounded to one or above leaves no
/// mass, `−∞`.
#[inline]
fn log1mexp_of_log_removed_mass(d: f64) -> f64 {
    if d >= 0.0 {
        return f64::NEG_INFINITY;
    }
    gam_math::probability::log1mexp_positive(-d)
}
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};
use serde::{Deserialize, Serialize};

mod orthant_rule;
use orthant_rule::{OrthantRule, holding_walls, truncated_moments};
mod projection;
pub use projection::ConstrainedProjectionLaw;
mod projection_mixture;
pub use projection_mixture::NormalMixture;
mod cone_laplace;
#[cfg(test)]
mod held_by_multipliers_tests;
mod normal_lift;
mod nearest_curve;
use nearest_curve::{NearestCurveRule, node_normals};
pub use nearest_curve::{NearestCurveLaw, ShapedCurve, ShapedCurves};
pub use cone_laplace::{
    ConeLaplace, ConeLaplaceFirstOrder, ConeLaplaceMotion, ConeLaplacePairMotion, ConeLaplaceRefusal,
    ConeRowMotion, raised_precision,
};
pub use normal_lift::RaisedPrecision;

/// Relative accuracy demanded of the orthant-moment cubature, measured against
/// the PRE-TRUNCATION scale `sd_i = sqrt(W_ii)` so the criterion is invariant
/// to how the constraint rows happen to be scaled.
///
/// The target is set by what the number is FOR. The cubature resolves `Δ`, the
/// variance the truncation removes, on the scale of the variance before it, and
/// the reported variance is `Σ − GΔGᵀ`. Where the share `v` of a variance is
/// left, an error `ε` moves the reported variance by `ε/v` of itself and the
/// reported standard error by half of that. At `3e-3` that is 0.15 % of an
/// interval's width where the constraints remove little, and 1.5 % where they
/// leave a tenth of the variance. A credible interval is not known to that
/// resolution. Demanding more is not free: at `1e-3` a rising smooth with 101
/// functions took 14 times as long. The orthant integrand is unbounded at
/// the cube boundary (the second moment grows like `log 1/(1−x)`), so the
/// quasi-Monte-Carlo rate is closer to `N⁻¹` than the `N⁻²` a bounded
/// integrand would give, and every extra digit costs two decades of nodes.
///
/// What is certified to this accuracy is the replicate STANDARD ERROR of every
/// moment entry ([`orthant_rule::certified_orthant_moments`]): the spread of
/// [`ORTHANT_MOMENT_REPLICATES`] independently shifted lattices around their
/// pooled estimate, measured in the same metric. That is the estimator's own
/// error at the node count it stopped at, which is what an accuracy claim about
/// a cubature is a statement about.
const ORTHANT_MOMENT_RELATIVE_TOLERANCE: f64 = 3e-3;

/// Nodes per replicate lattice at the first pass. Each later pass EXTENDS every
/// replicate, reusing every node already evaluated, until the replicate standard
/// error is within the accuracy asked for. This is a starting point rather than a
/// budget.
const ORTHANT_MOMENT_INITIAL_POINTS: usize = 1 << 9;

/// Number of independently shifted replicate lattices the certificate is read
/// from. Each replicate is the same Kronecker lattice under a deterministic
/// shift, so the replicates are distinct equidistributed point sets whose
/// spread is the estimator's error at the current node count.
///
/// The certificate is the LARGEST standard error over the `O(q²)` moment entries,
/// so it reads the upper tail of a `χ` on `replicates − 1` degrees of freedom, and
/// on seven that tail decides the node count: on the 120-row face of #979 the
/// largest of 7380 entries reads 1.6 times the largest true standard error,
/// which costs 2.5 times the nodes. On 31 degrees of freedom it reads 1.3 times.
const ORTHANT_MOMENT_REPLICATES: usize = 32;

/// Replicate lattices of a [`ConstrainedPosteriorJointRule`]. Fewer than the moments'
/// own: its consumers keep one accumulator per replicate for every row they predict,
/// and the lattice converges faster than the replicates average.
const JOINT_RULE_REPLICATES: usize = 8;

/// Total node count, over all replicates, past which the cubature refuses
/// rather than keep doubling. The refusal names the proposal's measured
/// efficiency, because that is what this bound is about: a proposal whose
/// effective sample size is `e` of its nodes reaches a standard error of
/// `ORTHANT_MOMENT_RELATIVE_TOLERANCE` in about `1/(e·ε²)` nodes, so `2^25`
/// is where a proposal at roughly 0.3% efficiency certifies. The ordered,
/// saddle-point-tilted rule runs at 25% on the hardest production face
/// measured (#979); a face that needs `2^25` is one whose proposal has
/// collapsed, and a collapsed proposal is reported, not run to exhaustion. Silently reporting
/// the last iterate would ship an uncertified number into every interval built
/// from the fit.
const ORTHANT_MOMENT_MAXIMUM_POINTS: usize = 1 << 25;

/// The low-rank correction that turns the unconstrained Laplace covariance into
/// the truncated-posterior covariance.
///
/// Carrying the factored form rather than a dense `p × p` matrix lets a
/// consumer that never materializes `Σ` (the factorized inference path, the
/// prediction backends) apply the same correction with `q` extra solves:
/// `xᵀΣ_π x = xᵀΣx − ‖Δ^{1/2} Gᵀ x‖²`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ConstrainedPosteriorCorrection {
    /// `G = Σ Aᵀ W⁻¹`, `p × q`.
    pub lift: Array2<f64>,
    /// `Δ = W − Cov[u] ⪰ 0`, `q × q`: the variance the truncation removes from
    /// the constraint-normal coordinates.
    pub removed_normal_variance: Array2<f64>,
    /// `E[u] − E_untrunc[u]`, `q`: how far truncation moves the posterior mean
    /// in constraint-normal coordinates. Positive componentwise for a
    /// half-line coordinate — the posterior mean is interior even when the mode
    /// is not — and of either sign where a wall pulls the mean back down.
    pub normal_mean_shift: Array1<f64>,
    /// Indices, into the caller's constraint system, of the rows retained.
    pub rows: Vec<usize>,
    /// What the other rows the law reaches ask of the retained ones: `walls.a · u ≥ walls.b`,
    /// beside `u ≥ 0`. A row that these leave without a say in the moments is not among them.
    pub walls: LinearInequalityConstraints,
    /// The law of `u` where it is not the normal cut off at the constraints, but the curves of a
    /// shape nearest to a normal one. The fields above are then its moments.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nearest: Option<NearestCurveLaw>,
}

impl ConstrainedPosteriorCorrection {
    /// The rows `T` and the bounds `t` of the coordinates `u = T·β − t`: the retained rows of
    /// `constraints`, and those that complete the curves of a [`NearestCurveLaw`].
    pub fn coordinates(
        &self,
        constraints: &LinearInequalityConstraints,
    ) -> Result<(Array2<f64>, Array1<f64>), String> {
        if let Some(&row) = self.rows.iter().find(|&&row| row >= constraints.a.nrows()) {
            return Err(format!(
                "retained row {row} is outside the {}-row constraint system it indexes",
                constraints.a.nrows()
            ));
        }
        let rows = constraints.a.select(Axis(0), &self.rows);
        let bounds = constraints.b.select(Axis(0), &self.rows);
        let Some(law) = &self.nearest else {
            return Ok((rows, bounds));
        };
        let open = Array1::zeros(law.free().nrows());
        let joined = ndarray::concatenate(Axis(0), &[rows.view(), law.free().view()]);
        let limits = ndarray::concatenate(Axis(0), &[bounds.view(), open.view()]);
        joined.and_then(|rows| Ok((rows, limits?))).map_err(|error| error.to_string())
    }

    /// `Σ ← Σ − G Δ Gᵀ`, in place. The correction is rank `q`, so this never
    /// allocates a second `p × p` matrix next to the one being corrected.
    pub fn apply_to_covariance_in_place(&self, covariance: &mut Array2<f64>) {
        let scaled = self.lift.dot(&self.removed_normal_variance);
        let p = covariance.nrows();
        for i in 0..p {
            for j in 0..=i {
                let removed = scaled.row(i).dot(&self.lift.row(j));
                covariance[[i, j]] -= removed;
                if i != j {
                    covariance[[j, i]] = covariance[[i, j]];
                }
            }
        }
    }

    /// `Σ_π = Σ − G Δ Gᵀ`.
    pub fn apply_to_covariance(&self, covariance: &Array2<f64>) -> Array2<f64> {
        let mut corrected = covariance.clone();
        self.apply_to_covariance_in_place(&mut corrected);
        corrected
    }

    /// The same `Σ_π`, assembled as a SUM OF TWO GRAMS instead of as a
    /// subtraction — so its diagonal cannot be a cancellation and cannot come
    /// out negative (#2705 group A).
    ///
    /// `Σ − GΔGᵀ` is the difference of two nearly equal numbers exactly where
    /// the answer matters most. A coordinate the constraint PINS has essentially
    /// all of its variance removed: on `y ~ s(x, shape=convex)` the measured
    /// entry went from `Σ_ii = 2.30e-2` to `6.23e-13` — eleven digits gone — and
    /// on the neighbouring sqrt fixture the same subtraction lands at
    /// `−3.09e-15`, which is not a small variance but a rounding residue with a
    /// sign. Everything downstream (`se_from_covariance`, the dense SE loop)
    /// then has to argue about whether that sign is real.
    ///
    /// Split the correction at `Δ = W − C`, `C = Cov[u] ⪰ 0` the truncated
    /// constraint-normal covariance, and the same quantity is two Grams:
    ///
    /// ```text
    ///     Σ − GΔGᵀ = (Σ − G W Gᵀ) + G C Gᵀ = P Σ Pᵀ + G C Gᵀ,   P = I − G A.
    /// ```
    ///
    /// With `Σ = L Lᵀ` and `C = L_C L_Cᵀ` that is `(P L)(P L)ᵀ + (G L_C)(G L_C)ᵀ`,
    /// and every diagonal entry is a sum of squares. The cancellation does not
    /// disappear — it moves INSIDE `P L`, where each entry carries an absolute
    /// error `O(ε‖L‖)` and is then SQUARED, so a pinned coordinate's variance
    /// picks up `O(p ε² Σ_ii)` instead of `O(ε Σ_ii)`: sixteen orders smaller,
    /// and non-negative by construction rather than by luck.
    ///
    /// `covariance` must be the SPD matrix this correction was built for, and
    /// `constraints` the system its `rows` index. Both are exactly what the
    /// caller already holds where a dense `Σ` exists at all.
    ///
    /// `C` is a cubature result, so it can carry a small negative eigenvalue —
    /// `certify_removed_variance` admits `Δ_ii` up to `slack·W_ii` past `W_ii`.
    /// Eigenvalues inside that certified band are read as the zero they are
    /// approximating; anything below it is refused, because a `C` that is
    /// materially indefinite is a broken moment computation and not a rounding
    /// question.
    pub fn truncated_covariance_psd(
        &self,
        covariance: &Array2<f64>,
        constraints: &LinearInequalityConstraints,
    ) -> Result<Array2<f64>, String> {
        use gam_linalg::faer_ndarray::{FaerCholesky, FaerEigh};

        let p = covariance.nrows();
        if covariance.ncols() != p {
            return Err(format!(
                "truncated covariance needs a square Σ, got {}x{}",
                covariance.nrows(),
                covariance.ncols()
            ));
        }
        if self.lift.nrows() != p {
            return Err(format!(
                "truncated covariance: the lift has {} rows against a {p}x{p} Σ",
                self.lift.nrows()
            ));
        }
        if constraints.a.ncols() != p {
            return Err(format!(
                "truncated covariance: the constraint system has {} columns against a {p}x{p} Σ",
                constraints.a.ncols()
            ));
        }
        let (retained, _) = self.coordinates(constraints)?;
        let q = retained.nrows();
        if self.lift.ncols() != q || self.removed_normal_variance.dim() != (q, q) {
            return Err(format!(
                "truncated covariance: {q} retained row(s) against a lift of {} column(s) and a \
                 removed-variance block of {:?}",
                self.lift.ncols(),
                self.removed_normal_variance.dim()
            ));
        }

        // `W = A Σ Aᵀ` on the retained face, recomputed from the very Σ being
        // corrected so `C = W − Δ` cannot mix two different covariances.
        let sigma_at = covariance.dot(&retained.t());
        let mut w = retained.dot(&sigma_at);
        gam_linalg::matrix::symmetrize_in_place(&mut w);
        let mut truncated_normal = &w - &self.removed_normal_variance;
        gam_linalg::matrix::symmetrize_in_place(&mut truncated_normal);

        let (eigenvalues, eigenvectors) = truncated_normal
            .eigh(faer::Side::Lower)
            .map_err(|error| format!("truncated constraint-normal covariance eigendecomposition: {error:?}"))?;
        // The cubature certifies `Δ` relative to the PRE-TRUNCATION scale, so that same band — carried on
        // the largest pre-truncation variance, times the face dimension the
        // certificate is stated over — is the resolution at which an eigenvalue
        // of `C = W − Δ` can be called negative.
        let pre_truncation_scale = (0..q).fold(0.0_f64, |worst, index| worst.max(w[[index, index]]));
        let negative_floor =
            -ORTHANT_MOMENT_RELATIVE_TOLERANCE * (q as f64) * pre_truncation_scale;
        let mut normal_factor = Array2::<f64>::zeros((q, q));
        for index in 0..q {
            let eigenvalue = eigenvalues[index];
            if !eigenvalue.is_finite() {
                return Err(format!(
                    "truncated constraint-normal covariance has a non-finite eigenvalue at {index}"
                ));
            }
            if eigenvalue < negative_floor {
                return Err(format!(
                    "the truncated constraint-normal covariance is materially indefinite: \
                     eigenvalue {eigenvalue:.6e} at {index} is below the cubature's own \
                     resolution {negative_floor:.6e} (pre-truncation scale \
                     {pre_truncation_scale:.6e} over {q} retained row(s))"
                ));
            }
            let scale = eigenvalue.max(0.0).sqrt();
            for row in 0..q {
                normal_factor[[row, index]] = eigenvectors[[row, index]] * scale;
            }
        }

        let sigma_factor = covariance
            .cholesky(faer::Side::Lower)
            .map_err(|error| {
                format!("truncated covariance requires an SPD Σ to factor: {error:?}")
            })?
            .lower_triangular();
        // `P L = L − G(A L)`, `O(p²q)` rather than the `O(p³)` a materialized
        // `P` would cost.
        let projected_factor = &sigma_factor - &self.lift.dot(&retained.dot(&sigma_factor));
        let normal_lift = self.lift.dot(&normal_factor);

        let mut truncated = projected_factor.dot(&projected_factor.t());
        truncated += &normal_lift.dot(&normal_lift.t());
        gam_linalg::matrix::symmetrize_in_place(&mut truncated);
        // State the diagonal's non-negativity rather than inheriting it from
        // whatever order a GEMM happens to accumulate in — the same reason
        // `smoothing_correction_gram` writes its own diagonal.
        for index in 0..p {
            let projected_row = projected_factor.row(index);
            let normal_row = normal_lift.row(index);
            truncated[[index, index]] =
                projected_row.dot(&projected_row) + normal_row.dot(&normal_row);
        }
        Ok(truncated)
    }

    /// `diag(G Δ Gᵀ)` — the per-coefficient variance the truncation removes,
    /// for consumers that only ever build the covariance diagonal.
    pub(crate) fn removed_variance_diagonal(&self) -> Array1<f64> {
        let scaled = self.lift.dot(&self.removed_normal_variance);
        let p = self.lift.nrows();
        let mut diagonal = Array1::<f64>::zeros(p);
        for i in 0..p {
            diagonal[i] = scaled.row(i).dot(&self.lift.row(i));
        }
        diagonal
    }

    /// `E_π[β] = β_unc + G·(E[u] − E_untrunc[u])`.
    pub fn posterior_mean(&self, unconstrained_center: &Array1<f64>) -> Array1<f64> {
        unconstrained_center + &self.lift.dot(&self.normal_mean_shift)
    }
}

/// Live properness evidence carried by a declined cone-posterior moment route.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum ConePropernessEvidence {
    Certificate(crate::cone_reduction::ConeProperness),
    CertificationFailed { reason: String },
}

impl ConePropernessEvidence {
    pub fn is_proper(&self) -> Option<bool> {
        match self {
            Self::Certificate(certificate) => certificate.is_proper(),
            Self::CertificationFailed { .. } => None,
        }
    }

    pub fn summary(&self) -> String {
        match self {
            Self::Certificate(certificate) => certificate.summary(),
            Self::CertificationFailed { reason } => format!(
                "cone-truncated posterior properness could not be certified: {reason}"
            ),
        }
    }

    fn validate(&self, ambient_dimension: usize, constraint_count: usize) -> Result<(), String> {
        match self {
            Self::CertificationFailed { reason } => {
                if reason.trim().is_empty() {
                    return Err(
                        "cone properness certification failure has an empty reason".to_string(),
                    );
                }
            }
            Self::Certificate(certificate) => {
                if certificate.reduced.dim() != (constraint_count, constraint_count) {
                    return Err(format!(
                        "cone properness reduced precision has shape {:?}, expected ({constraint_count}, {constraint_count})",
                        certificate.reduced.dim(),
                    ));
                }
                if certificate.reduced.iter().any(|value| !value.is_finite())
                    || !certificate.minimum_rounding.is_finite()
                    || certificate
                        .copositive_minimum
                        .is_some_and(|value| !value.is_finite())
                {
                    return Err(
                        "cone properness certificate contains a non-finite value".to_string(),
                    );
                }
                let total = |inertia: crate::cone_reduction::Inertia| {
                    inertia.positive + inertia.zero + inertia.negative
                };
                if total(certificate.reduced_inertia) != constraint_count
                    || total(certificate.lineality_inertia)
                        != ambient_dimension.saturating_sub(constraint_count)
                {
                    return Err(format!(
                        "cone properness inertia dimensions disagree with ambient p={ambient_dimension} and face q={constraint_count}"
                    ));
                }
                if certificate
                    .copositive_minimizer
                    .as_ref()
                    .is_some_and(|point| {
                        point.len() != constraint_count || point.iter().any(|value| !value.is_finite())
                    })
                {
                    return Err(format!(
                        "cone properness simplex minimizer must be a finite point of length {constraint_count}"
                    ));
                }
                // A proved-improper certificate is storable (#979): it proves the QUADRATIC
                // approximation improper on the cone, which says nothing against the true
                // posterior or against the converged mode the decline keeps.
            }
        }
        Ok(())
    }
}

/// Why a converged constrained fit has no reportable posterior moments.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ConePosteriorMomentDecline {
    pub ambient_precision_failure: String,
    pub properness: ConePropernessEvidence,
    /// Constraint rows the converged mode binds (#979).
    pub active_rows: Vec<usize>,
}

impl ConePosteriorMomentDecline {
    /// The decline for a converged constrained mode whose ambient precision admits
    /// no covariance: the exact cone properness certificate at `precision`, and the
    /// constraint rows `mode` binds.
    ///
    /// An unreachable proper posterior and a proved-improper quadratic approximation
    /// both keep the mode under this decline (#979). The certificate says which one
    /// it is, and every covariance consumer refuses by [`Self::summary`].
    pub fn at_converged_mode(
        precision: ndarray::ArrayView2<'_, f64>,
        constraints: &LinearInequalityConstraints,
        mode: &Array1<f64>,
        ambient_precision_failure: String,
    ) -> Result<Self, String> {
        let active_rows = crate::active_set::active_face(mode, constraints)
            .ok_or_else(|| {
                format!(
                    "posterior-moment decline: the converged mode has {} coordinates against {} \
                     constraint columns",
                    mode.len(),
                    constraints.a.ncols()
                )
            })?
            .active_idx;
        let properness = match crate::cone_reduction::cone_properness_certificate(
            precision,
            constraints.a.view(),
        ) {
            Ok(certificate) => ConePropernessEvidence::Certificate(certificate),
            Err(reason) => ConePropernessEvidence::CertificationFailed { reason },
        };
        Ok(Self {
            ambient_precision_failure,
            properness,
            active_rows,
        })
    }

    pub fn summary(&self) -> String {
        format!(
            "ambient covariance route declined ({}); {}; the converged mode binds constraint \
             row(s) {:?}",
            self.ambient_precision_failure,
            self.properness.summary(),
            self.active_rows,
        )
    }
}

fn validate_decline(
    decline: &ConePosteriorMomentDecline,
    dimension: usize,
    constraint_count: usize,
) -> Result<(), String> {
    if decline.ambient_precision_failure.trim().is_empty() {
        return Err(
            "constrained posterior moment decline has an empty ambient-precision reason"
                .to_string(),
        );
    }
    let mut unique_active = decline.active_rows.clone();
    unique_active.sort_unstable();
    unique_active.dedup();
    if unique_active.len() != decline.active_rows.len()
        || unique_active.iter().any(|&row| row >= constraint_count)
    {
        return Err(format!(
            "constrained posterior moment decline names active rows {:?} that are not \
             unique valid indices for {constraint_count} inequalities",
            decline.active_rows
        ));
    }
    decline.properness.validate(dimension, constraint_count)
}

/// Required wire discriminator for the formerly-overloaded `None` state.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum ConstrainedPosteriorMomentStatus {
    Available,
    Declined(ConePosteriorMomentDecline),
}

/// The rows of `Aβ ≥ b` that hold one coefficient alone: `s·β_j ≥ b` as `(j, s, b)`.
pub struct CoefficientBounds(Vec<(usize, f64, f64)>);

impl CoefficientBounds {
    pub fn of(constraints: &LinearInequalityConstraints) -> Self {
        let alone = |(row, &bound): (ArrayView1<'_, f64>, &f64)| {
            let mut entries = row.iter().enumerate().filter(|(_, value)| **value != 0.0);
            match (entries.next(), entries.next()) {
                (Some((index, value)), None) => {
                    Some((index, value.signum(), bound / value.abs()))
                }
                _ => None,
            }
        };
        Self(constraints.a.outer_iter().zip(&constraints.b).filter_map(alone).collect())
    }

    /// Put a coefficient that rounding left outside its bound onto it. What is non-negative
    /// under the constraints, as a hazard is, would come out below zero.
    pub fn hold(&self, coefficients: &mut Array1<f64>) {
        for &(index, sign, bound) in &self.0 {
            if sign * coefficients[index] < bound {
                coefficients[index] = sign * bound;
            }
        }
    }
}

/// Persisted identity of an inequality-constrained Laplace posterior.
///
/// `mode` is always the feasible optimizer solution. When moments are
/// available, the ambient centre and correction define the posterior-mean
/// estimand. When they are declined, the cone, mode, and properness evidence
/// survive without fabricating either unavailable moment.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ConstrainedPosteriorGeometry {
    /// Exact inequality system `Aβ ≥ b` in the same coefficient frame as the
    /// locations, correction lift, and ambient precision.
    pub constraints: LinearInequalityConstraints,
    /// Feasible optimizer solution; never a substitute for a declined posterior mean.
    pub mode: Array1<f64>,
    /// The rows of `constraints` that hold `mode`, found in the units of the solve, whose
    /// tolerance decides it. In the units of a covariate a free coefficient can be below it.
    binding_rows: Vec<usize>,
    unconstrained_center: Option<Array1<f64>>,
    /// Present only when `moment_status` is `Available`; `None` then means the
    /// constraint is invisible at f64 resolution.
    correction: Option<ConstrainedPosteriorCorrection>,
    /// Whether reportable moments exist, with typed evidence when they do not.
    pub moment_status: ConstrainedPosteriorMomentStatus,
    /// The log-likelihood at [`Self::mode`], kept when the fit publishes this
    /// posterior's mean as its coefficients (gam#2921). The fit's reported
    /// `log_likelihood` is evaluated at the published coefficients, so the
    /// returned model reproduces it; a statistic that belongs to the mode, such
    /// as a profile cost paired with the mode's envelope gradient, reads this.
    /// `None` when no mean was published.
    pub mode_log_likelihood: Option<f64>,
    /// One coefficient unit of the solve, in the units of `mode`.
    coefficient_unit: f64,
    /// Set where the fit's own curvature is negative across its binding constraints and these
    /// moments are those of the raised precision ([`RaisedPrecision`]).
    pub added_curvature: Option<AddedCurvature>,
}

/// The curvature a constrained posterior was given along its binding normals (gam#4638).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AddedCurvature {
    /// The lowest curvature there before, in units of the squared multipliers. The law has none in
    /// its place, so its spread along that normal is short by three times this number to first
    /// order, and by more where it is not small.
    pub lowest: f64,
    /// Why the fit's own curvature gives no moments.
    pub evidence: ConePosteriorMomentDecline,
}

impl ConstrainedPosteriorGeometry {
    /// One coefficient unit of the solve this posterior comes from. The solver's
    /// tolerances are absolute in it.
    pub fn coefficient_unit(&self) -> f64 {
        self.coefficient_unit
    }

    /// The rows that `mode` binds. One of another length is left to
    /// [`Self::validate_for_dimension`].
    fn rows_binding(constraints: &LinearInequalityConstraints, mode: &Array1<f64>) -> Vec<usize> {
        crate::active_set::active_face(mode, constraints)
            .map_or_else(Vec::new, |face| face.active_idx)
    }

    /// The constraints that hold the mode, each row of norm one, and their bounds.
    pub(crate) fn binding(&self) -> (Array2<f64>, Array1<f64>) {
        let mut rows = self.constraints.a.select(Axis(0), &self.binding_rows);
        let mut bounds = self.constraints.b.select(Axis(0), &self.binding_rows);
        for (mut row, bound) in rows.outer_iter_mut().zip(&mut bounds) {
            let norm = row.dot(&row).sqrt();
            if norm > 0.0 {
                row /= norm;
                *bound /= norm;
            }
        }
        (rows, bounds)
    }

    /// The violation of a unit-norm constraint row the solver accepts as feasible.
    pub fn feasibility_tolerance(&self) -> f64 {
        crate::active_set::ACTIVE_SET_PRIMAL_FEASIBILITY_TOL * self.coefficient_unit
    }

    pub fn with_moments(
        constraints: LinearInequalityConstraints,
        mode: Array1<f64>,
        unconstrained_center: Array1<f64>,
        correction: Option<ConstrainedPosteriorCorrection>,
    ) -> Self {
        Self {
            binding_rows: Self::rows_binding(&constraints, &mode),
            constraints,
            mode,
            unconstrained_center: Some(unconstrained_center),
            correction,
            moment_status: ConstrainedPosteriorMomentStatus::Available,
            mode_log_likelihood: None,
            added_curvature: None,
            coefficient_unit: 1.0,
        }
    }

    pub fn with_decline(
        constraints: LinearInequalityConstraints,
        mode: Array1<f64>,
        decline: ConePosteriorMomentDecline,
    ) -> Self {
        Self {
            binding_rows: Self::rows_binding(&constraints, &mode),
            constraints,
            mode,
            unconstrained_center: None,
            correction: None,
            moment_status: ConstrainedPosteriorMomentStatus::Declined(decline),
            mode_log_likelihood: None,
            added_curvature: None,
            coefficient_unit: 1.0,
        }
    }

    /// What a reader of the fit has to know where curvature was added.
    pub fn added_curvature_note(&self) -> Option<String> {
        let lowest = self.added_curvature.as_ref()?.lowest;
        Some(format!(
            "Constraints hold this fit where its curvature is negative ({lowest:.2e} of the squared \
             multipliers). Its posterior leaves that curvature out, so the distance of the estimates \
             from those constraints, and its spread, may be too small by {:.2} of themselves or more: \
             nearly twice that at 0.18, and near 1 they are orders of magnitude only.",
            -3.0 * lowest
        ))
    }

    pub fn with_added_curvature(mut self, added: Option<AddedCurvature>) -> Self {
        self.added_curvature = added;
        self
    }

    /// Why the fit's own curvature gives no moments, whether or not a law stands in for it.
    pub fn moment_evidence(&self) -> Option<&ConePosteriorMomentDecline> {
        match &self.moment_status {
            ConstrainedPosteriorMomentStatus::Available => self.added_curvature.as_ref().map(|added| &added.evidence),
            ConstrainedPosteriorMomentStatus::Declined(decline) => Some(decline),
        }
    }

    /// Why this fit reports no posterior moments, if it reports none.
    pub fn decline(&self) -> Option<&ConePosteriorMomentDecline> {
        match &self.moment_status {
            ConstrainedPosteriorMomentStatus::Available => None,
            ConstrainedPosteriorMomentStatus::Declined(decline) => Some(decline),
        }
    }

    /// Whether a constraint holds the mode: the fit without the constraints breaks one of them.
    pub fn holds_the_mode(&self) -> bool {
        self.unconstrained_center.as_ref().is_some_and(|center| {
            self.constraints.a.dot(center).iter().zip(&self.constraints.b).any(|(at, b)| at < b)
        })
    }

    pub fn unconstrained_center(&self) -> Result<&Array1<f64>, String> {
        match &self.moment_status {
            ConstrainedPosteriorMomentStatus::Available => self
                .unconstrained_center
                .as_ref()
                .ok_or_else(|| {
                    "available constrained posterior is missing its ambient centre".to_string()
                }),
            ConstrainedPosteriorMomentStatus::Declined(decline) => Err(format!(
                "constrained posterior has no ambient centre because its moments were declined: {}",
                decline.summary(),
            )),
        }
    }

    pub fn correction(&self) -> Result<Option<&ConstrainedPosteriorCorrection>, String> {
        match &self.moment_status {
            ConstrainedPosteriorMomentStatus::Available => Ok(self.correction.as_ref()),
            ConstrainedPosteriorMomentStatus::Declined(decline) => Err(format!(
                "constrained posterior has no moment correction because its moments were declined: {}",
                decline.summary(),
            )),
        }
    }

    /// The same posterior in units `scale` times smaller. `locate` maps a coefficient
    /// vector, by `scale` and by a shift that no constraint row reads.
    pub(crate) fn rescale(&mut self, scale: f64, locate: impl Fn(&mut Array1<f64>)) {
        self.coefficient_unit *= scale;
        self.constraints.b *= scale;
        locate(&mut self.mode);
        if let Some(center) = self.unconstrained_center.as_mut() {
            locate(center);
        }
        if let Some(correction) = self.correction.as_mut() {
            correction.removed_normal_variance *= scale * scale;
            correction.normal_mean_shift *= scale;
            correction.walls.b *= scale;
            if let Some(law) = correction.nearest.as_mut() {
                law.rescale(scale);
            }
        }
    }

    /// The same posterior for the coefficients of the original columns, from the one
    /// for the conditioned columns a standard fit solves in.
    pub(crate) fn rebase(&mut self, conditioning: &ParametricColumnConditioning) {
        self.constraints.a = conditioning.right_multiply_by_m_inv(&self.constraints.a);
        self.mode = conditioning.backtransform_beta(&self.mode);
        if let Some(center) = self.unconstrained_center.as_mut() {
            *center = conditioning.backtransform_beta(center);
        }
        if let Some(correction) = self.correction.as_mut() {
            correction.lift = conditioning.left_multiply_by_m(&correction.lift);
        }
    }

    pub fn posterior_mean(&self) -> Result<Array1<f64>, String> {
        let center = self.unconstrained_center()?;
        let mut mean = match self.correction()? {
            Some(correction) => correction.posterior_mean(center),
            None => center.clone(),
        };
        CoefficientBounds::of(&self.constraints).hold(&mut mean);
        Ok(mean)
    }

    /// The slope of the log density that this law keeps when its Gaussian widens, for
    /// `Σ = scale·precision⁻¹`: `Σ⁻¹(ĉ − β̂)` at the mode, which is zero unless the constraints
    /// hold the mode away from the centre.
    pub fn slope_at_mode(
        &self,
        precision: &Array2<f64>,
        scale: f64,
    ) -> Result<Array1<f64>, String> {
        let displacement = self.unconstrained_center()? - &self.mode;
        // A posterior of zero dispersion is a point, which has no slope to keep.
        Ok(if scale == 0.0 {
            Array1::zeros(displacement.len())
        } else {
            precision.dot(&displacement) / scale
        })
    }

    /// The law of the curves with a shape, where it is not the normal cut off at the constraints.
    pub fn nearest_curves(&self) -> Option<&NearestCurveLaw> {
        self.correction.as_ref().and_then(|correction| correction.nearest.as_ref())
    }

    /// The rows whose products with the covariance [`Self::under`] takes.
    pub fn normal_rows(&self) -> Result<Array2<f64>, String> {
        match &self.correction {
            Some(correction) if correction.nearest.is_some() => {
                Ok(correction.coordinates(&self.constraints)?.0)
            }
            _ => Ok(self.constraints.a.clone()),
        }
    }

    /// This posterior with the uncertainty `C = J·V_ρ·Jᵀ` of the smoothing parameters added to the
    /// covariance `Σ` of its Gaussian. `self` is the conditional law, the one without `C`.
    /// `normals` is `(Σ + C)·Aᵀ`, `A` the [`Self::normal_rows`], and `shift` is `C·g` with `g` the
    /// slope of the log density at the mode ([`Self::slope_at_mode`]). A constraint too far away to
    /// matter leaves the correction of an unconstrained fit.
    ///
    /// To first order the joint log density at the mode is
    /// `gᵀb − ½·bᵀΣ⁻¹b + bᵀΣ⁻¹J·δ − ½·δᵀ(V_ρ⁻¹ + JᵀΣ⁻¹J)·δ` in `b = β − β̂` and `δ = ρ − ρ̂`.
    /// Integrating `δ` out keeps the slope and widens the Gaussian, so its centre moves with it, to
    /// `ĉ + C·g`. Keeping `ĉ` would flatten the density at the mode and leave the law too wide
    /// beside an active constraint.
    ///
    /// The moments are taken again, because a lift derived from another covariance is not a
    /// projector for this one (#2705).
    ///
    /// The law of the nearest curves keeps the centre: it is the free fit's, which has no slope at
    /// its mode ([`NearestCurveLaw`]).
    pub fn under(
        &self,
        normals: ArrayView2<'_, f64>,
        shift: &Array1<f64>,
    ) -> Result<Self, String> {
        if let Some((correction, law)) =
            self.correction.as_ref().and_then(|held| Some((held, held.nearest.as_ref()?)))
        {
            let (rows, bounds) = correction.coordinates(&self.constraints)?;
            let center = rows.dot(self.unconstrained_center()?) - bounds;
            let mut covariance = rows.dot(&normals);
            gam_linalg::matrix::symmetrize_in_place(&mut covariance);
            let law = law.under(covariance);
            return Ok(Self {
                correction: Some(law.correction(&rows, normals, &center)?),
                ..self.clone()
            });
        }
        let center = self.unconstrained_center()? + shift;
        let correction = constrained_posterior_correction(normals, &center, &self.constraints)?;
        Ok(Self {
            unconstrained_center: Some(center),
            correction,
            ..self.clone()
        })
    }

    /// [`Self::under`] for covariances held as matrices, and the covariance `Σ + C` it is under.
    pub fn smoothing_corrected(
        &self,
        conditional: &Array2<f64>,
        correction: &Array2<f64>,
        slope: &Array1<f64>,
    ) -> Result<(Array2<f64>, Self), String> {
        let mut ambient = conditional + correction;
        gam_linalg::matrix::symmetrize_in_place(&mut ambient);
        let normals = ambient.dot(&self.normal_rows()?.t());
        let law = self.under(normals.view(), &correction.dot(slope))?;
        Ok((ambient, law))
    }

    /// What averaging over the smoothing parameters adds to `conditional`, the covariance of this
    /// conditional law's Gaussian. `average` is given the constraints as [`Walls`], or nothing where
    /// no draw meets one, neither of this law nor of the one that the average widens.
    pub fn averaged_correction(
        &self,
        conditional: &Array2<f64>,
        average: impl Fn(Option<&Walls>) -> Result<Option<AveragedCorrection>, String>,
    ) -> Result<Option<AveragedCorrection>, String> {
        self.averaged(average, |added| {
            let mut ambient = conditional + &added.matrix;
            gam_linalg::matrix::symmetrize_in_place(&mut ambient);
            Ok(ambient.dot(&self.constraints.a.t()))
        })
    }

    /// [`Self::averaged_correction`] for a covariance in whatever form: `normals` is
    /// `(Σ + C)·Aᵀ` for the average's `C`.
    pub(crate) fn averaged<T>(
        &self,
        average: impl Fn(Option<&Walls>) -> Result<Option<T>, String>,
        normals: impl Fn(&T) -> Result<Array2<f64>, String>,
    ) -> Result<Option<T>, String> {
        // The nearest curves are those of the free fit, which no constraint holds.
        if self.nearest_curves().is_some() {
            return average(None);
        }
        let out_of_reach = |law: &Self| matches!(law.correction(), Ok(None));
        if out_of_reach(self) {
            let Some(added) = average(None)? else {
                return Ok(None);
            };
            let unmoved = Array1::zeros(self.mode.len());
            let widened =
                normals(&added).and_then(|normals| self.under(normals.view(), &unmoved));
            if widened.is_ok_and(|law| out_of_reach(&law)) {
                return Ok(Some(added));
            }
        }
        average(Some(&self.walls()?))
    }

    fn walls(&self) -> Result<Walls, String> {
        let acts_on = |column: ArrayView1<'_, f64>| column.iter().any(|entry| *entry != 0.0);
        let constrained: Vec<bool> =
            self.constraints.a.columns().into_iter().map(acts_on).collect();
        let (touched, others): (Vec<usize>, Vec<usize>) =
            (0..constrained.len()).partition(|&column| constrained[column]);
        let (binding, _) = self.binding();
        let along = crate::active_set::free_basis_of_rows(&binding.select(Axis(1), &touched))
            .map_err(|error| error.to_string())?
            .unwrap_or_else(|| Array2::eye(touched.len()));
        let moving = along.ncols();
        let mut free = Array2::<f64>::zeros((constrained.len(), moving + others.len()));
        for (row, &column) in along.rows().into_iter().zip(&touched) {
            for (place, &entry) in row.iter().enumerate() {
                free[[column, place]] = entry;
            }
        }
        for (place, &column) in others.iter().enumerate() {
            free[[column, moving + place]] = 1.0;
        }
        Ok(Walls { mode: self.mode.clone(), constrained, free })
    }

    /// `count` draws of the coefficients under the law of the curves with a shape, a row for each,
    /// `ambient` being the covariance of its Gaussian. Consecutive ones come from one chain, and
    /// they lie as far apart in it as the certified moments allow.
    pub fn curve_draws(
        &self,
        ambient: &Array2<f64>,
        count: usize,
        seed: u64,
    ) -> Result<Array2<f64>, String> {
        use gam_linalg::faer_ndarray::FaerCholesky;

        let correction = self.correction()?;
        let Some((correction, law)) = correction.and_then(|held| Some((held, held.nearest.as_ref()?)))
        else {
            return Err("this posterior has no law of nearest curves".to_string());
        };
        let (rows, bounds) = correction.coordinates(&self.constraints)?;
        let location = self.unconstrained_center()?;
        let center = rows.dot(location) - bounds;
        let rule = law.rule(&center, seed)?;
        let chains = nearest_curve::CHAINS;
        let each = count.div_ceil(chains);
        let length = rule.certified_nodes()?.max(each);
        let root = ambient
            .cholesky(faer::Side::Lower)
            .map_err(|error| format!("the covariance of a constrained posterior: {error:?}"))?
            .lower_triangular();
        let root = &root - &correction.lift.dot(&rows.dot(&root));
        let mut draws = Array2::zeros((count, location.len()));
        for (chain, mut part) in draws.axis_chunks_iter_mut(Axis(0), each.max(1)).enumerate() {
            let nodes = rule.nodes(chain, 0, length)?;
            for (draw, mut coefficients) in part.rows_mut().into_iter().enumerate() {
                let node = (draw + 1) * length / each - 1;
                let rest = Array1::from_vec(node_normals(chain, node, seed, location.len())?);
                let moved = correction.lift.dot(&(&nodes.row(node) - &center)) + root.dot(&rest);
                coefficients.assign(&(location + &moved));
            }
        }
        Ok(draws)
    }

    /// The covariance of this posterior, `ambient` being that of its Gaussian. It is a sum of
    /// Grams, so the variance of a coordinate the constraints pin is a sum of squares and not a
    /// cancellation (#2705).
    pub fn covariance(&self, ambient: &Array2<f64>) -> Result<Array2<f64>, String> {
        match self.correction()? {
            Some(correction) => correction.truncated_covariance_psd(ambient, &self.constraints),
            None => Ok(ambient.clone()),
        }
    }

    pub fn validate_for_dimension(&self, dimension: usize) -> Result<(), String> {
        if self.constraints.a.ncols() != dimension
            || self.constraints.a.nrows() != self.constraints.b.len()
        {
            return Err(format!(
                "constrained posterior inequalities have shape {}x{} with {} bounds, expected {dimension} columns",
                self.constraints.a.nrows(),
                self.constraints.a.ncols(),
                self.constraints.b.len()
            ));
        }
        if self.mode.len() != dimension {
            return Err(format!(
                "constrained posterior mode has length {}, expected {dimension}",
                self.mode.len(),
            ));
        }
        if self.binding_rows.iter().any(|&row| row >= self.constraints.a.nrows()) {
            return Err(format!(
                "constrained posterior names binding rows {:?} of {} inequalities",
                self.binding_rows,
                self.constraints.a.nrows()
            ));
        }
        if self
            .mode
            .iter()
            .chain(self.unconstrained_center.iter().flat_map(|center| center.iter()))
            .chain(self.constraints.a.iter())
            .chain(self.constraints.b.iter())
            .any(|value| !value.is_finite())
        {
            return Err("constrained posterior geometry contains a non-finite value".to_string());
        }
        match &self.moment_status {
            ConstrainedPosteriorMomentStatus::Available => {
                if self
                    .unconstrained_center
                    .as_ref()
                    .is_none_or(|center| center.len() != dimension)
                {
                    return Err(format!(
                        "available constrained posterior centre has length {:?}, expected {dimension}",
                        self.unconstrained_center.as_ref().map(Array1::len),
                    ));
                }
                if let Some(added) = &self.added_curvature {
                    if !(added.lowest < 0.0 && added.lowest.is_finite()) {
                        return Err(format!(
                            "constrained posterior was given curvature where its own is {:e}, which is not negative",
                            added.lowest
                        ));
                    }
                    validate_decline(&added.evidence, dimension, self.constraints.a.nrows())?;
                }
            }
            ConstrainedPosteriorMomentStatus::Declined(decline) => {
                if self.unconstrained_center.is_some() || self.correction.is_some() {
                    return Err(
                        "declined constrained posterior must not carry fabricated ambient moments"
                            .to_string(),
                    );
                }
                validate_decline(decline, dimension, self.constraints.a.nrows())?;
            }
        }
        if let Some(correction) = self.correction.as_ref() {
            let q = correction.lift.ncols();
            if correction.lift.nrows() != dimension {
                return Err(format!(
                    "constrained posterior lift has {} rows, expected {dimension}",
                    correction.lift.nrows()
                ));
            }
            let beside = correction.nearest.as_ref().map_or(0, |law| law.free().nrows());
            if correction.removed_normal_variance.dim() != (q, q)
                || correction.normal_mean_shift.len() != q
                || correction.rows.len() + beside != q
                || correction.nearest.as_ref().is_some_and(|law| {
                    law.free().ncols() != dimension || law.tables().any(|table| table.dim() != (q, q))
                })
                || correction.walls.a.dim() != (correction.walls.b.len(), q)
            {
                return Err(format!(
                    "constrained posterior normal geometry is inconsistent: lift={}x{q}, \
                     removed={:?}, mean={}, rows={}, walls={:?} with {} bounds",
                    correction.lift.nrows(),
                    correction.removed_normal_variance.dim(),
                    correction.normal_mean_shift.len(),
                    correction.rows.len(),
                    correction.walls.a.dim(),
                    correction.walls.b.len()
                ));
            }
            let mut unique_rows = correction.rows.clone();
            unique_rows.sort_unstable();
            unique_rows.dedup();
            if unique_rows.len() != correction.rows.len()
                || unique_rows
                    .iter()
                    .any(|&row| row >= self.constraints.a.nrows())
            {
                return Err(format!(
                    "constrained posterior retained rows {:?} are not unique valid indices for {} inequalities",
                    correction.rows,
                    self.constraints.a.nrows()
                ));
            }
            if correction
                .lift
                .iter()
                .chain(correction.removed_normal_variance.iter())
                .chain(correction.normal_mean_shift.iter())
                .chain(&correction.walls.a)
                .chain(&correction.walls.b)
                .chain(correction.nearest.iter().flat_map(|law| law.tables().chain([law.free()]).flatten()))
                .any(|value| !value.is_finite())
            {
                return Err(
                    "constrained posterior correction contains a non-finite value".to_string()
                );
            }
        }
        Ok(())
    }
}

/// One low-discrepancy rule over the coordinates and the tangent of an inequality-truncated
/// Gaussian, served a replicate lattice at a time (#2679). It integrates a nonlinear functional
/// of `β` over that law.
///
/// The moment-matched normal has an error no work removes, since the image of a truncated law
/// is not normal, and it puts mass outside the constraints. A Gaussian tensor rule inside every
/// node of the truncated cubature is exact and costs the product of both node counts at each
/// evaluation point.
///
/// This rule has dimension `q + tangent_dimension`. Its first `q` coordinates run the map, tilt
/// and weights of the module's own cubature, so at equal node counts a replicate has the
/// `u`-marginal of that replicate of the certified moments, bit for bit. The others carry
/// standard normals for the tangent, without the accuracy a Gauss–Hermite tensor rule has on a
/// smooth integrand.
///
/// A consumer certifies its integrand on the spread of the replicates (#2917). Each is the
/// lattice under a deterministic shift of its own and a prefix sequence, so it grows from `N`
/// to `2N` nodes by visiting `N..2N` alone. Comparing consecutive doublings of one lattice
/// cannot see its bias.
///
/// For curves nearest to a normal one ([`NearestCurveLaw`]) a replicate is an independent chain,
/// whose nodes all weigh the same.
pub struct ConstrainedPosteriorJointRule {
    rule: JointRule,
}

enum JointRule {
    Orthant(OrthantRule),
    Nearest { rule: NearestCurveRule, tangent_dimension: usize, seed: u64 },
}

impl ConstrainedPosteriorJointRule {
    /// The rule of a law with these constraint normals and `tangent_dimension`
    /// independent standard-normal coordinates. With no constraint normal the law
    /// is an ordinary Gaussian: every node has unit weight and only its tangent
    /// coordinates.
    pub fn new(
        normal_center: &Array1<f64>,
        normal_covariance: &Array2<f64>,
        walls: &LinearInequalityConstraints,
        tangent_dimension: usize,
    ) -> Result<Self, String> {
        let rule = OrthantRule::with_tangent(
            normal_center,
            walls,
            normal_covariance,
            tangent_dimension,
            JOINT_RULE_REPLICATES,
        )?;
        Ok(Self { rule: JointRule::Orthant(rule) })
    }

    /// The rule of the coordinates of `correction`, whichever law they have.
    pub fn of(
        correction: &ConstrainedPosteriorCorrection,
        normal_center: &Array1<f64>,
        normal_covariance: &Array2<f64>,
        tangent_dimension: usize,
    ) -> Result<Self, String> {
        match &correction.nearest {
            Some(law) => Self::of_curves(law, normal_center, tangent_dimension, 0),
            None => Self::new(normal_center, normal_covariance, &correction.walls, tangent_dimension),
        }
    }

    fn of_curves(
        law: &NearestCurveLaw,
        center: &Array1<f64>,
        tangent_dimension: usize,
        seed: u64,
    ) -> Result<Self, String> {
        let rule = law.rule(center, seed)?;
        Ok(Self { rule: JointRule::Nearest { rule, tangent_dimension, seed } })
    }

    /// Independently shifted replicate lattices the rule carries. A certificate
    /// read from their spread has one degree of freedom fewer.
    pub fn replicates(&self) -> usize {
        match &self.rule {
            JointRule::Orthant(rule) => rule.replicates(),
            JointRule::Nearest { .. } => nearest_curve::CHAINS,
        }
    }

    /// The relative accuracy the law's constraint-normal moments are certified to.
    /// A functional integrated against this law resolves nothing finer than the law
    /// itself, so this is the accuracy a consumer's own certificate states.
    pub fn relative_tolerance(&self) -> f64 {
        ORTHANT_MOMENT_RELATIVE_TOLERANCE
    }

    /// Visit nodes `first..last` of replicate lattice `replicate`.
    ///
    /// Each visit hands over the node's UNNORMALIZED log weight, its
    /// constraint-normal coordinates `u = Aβ − b` on the retained rows — non-negative
    /// and inside the walls by construction, so a consumer puts no mass on
    /// coefficient vectors the fit excluded — and its `tangent_dimension`
    /// independent standard-normal coordinates. A node whose feasible mass
    /// underflowed is not visited. The first error `visit` returns is returned, and
    /// no node after it is visited.
    pub fn visit_nodes(
        &self,
        replicate: usize,
        first: usize,
        last: usize,
        mut visit: impl FnMut(f64, &Array1<f64>, &[f64]) -> Result<(), String>,
    ) -> Result<(), String> {
        let rule = match &self.rule {
            JointRule::Orthant(rule) => rule,
            JointRule::Nearest { rule, tangent_dimension, seed } => {
                let nodes = rule.nodes(replicate, first, last)?;
                return nodes.rows().into_iter().zip(first..last).try_for_each(|(point, node)| {
                    let tangent = node_normals(replicate, node, *seed, *tangent_dimension)?;
                    visit(0.0, &point.to_owned(), &tangent)
                });
            }
        };
        let mut point = Array1::<f64>::zeros(rule.dimension());
        rule.for_each_block(replicate, first, last, |block| {
            for (node, &log_weight) in block.log_weight().iter().enumerate() {
                if log_weight == f64::NEG_INFINITY {
                    continue;
                }
                point.assign(&block.point().column(node));
                visit(log_weight, &point, &block.tangent().column(node).to_vec())?;
            }
            Ok(())
        })
    }
}

/// Quantile of `N(mean, variance)` restricted to `[0, upper]`.
fn scalar_truncated_quantile(
    mean: f64,
    variance: f64,
    upper: f64,
    probability: f64,
) -> Result<f64, String> {
    if !(variance.is_finite() && variance > 0.0) {
        return Err(format!(
            "scalar truncated quantile needs positive finite variance, got {variance:?}"
        ));
    }
    if !(probability.is_finite() && probability > 0.0 && probability < 1.0) {
        return Err(format!(
            "scalar truncated quantile probability must lie in (0, 1), got {probability}"
        ));
    }
    if !(upper > 0.0) {
        return Err(format!(
            "scalar truncated quantile needs the upper limit above the wall, got {upper:?}"
        ));
    }
    let sd = variance.sqrt();
    let alpha = -mean / sd;
    if !upper.is_finite() {
        // P(Z > z | Z >= alpha) = (1-p) P(Z >= alpha). Work entirely in
        // log-survival space so a deeply pinned face never forms `1-Phi(alpha)`.
        let log_tail = (1.0 - probability).ln() + normal_logsf(alpha);
        let z = -standard_normal_quantile_from_log_cdf(log_tail)
            .map_err(|error| format!("scalar truncated quantile: {error}"))?;
        return Ok(mean + sd * z);
    }
    let beta = (upper - mean) / sd;
    // Same reflection as the moments: put the retained slab in the upper tail so
    // its mass is a difference of directly-evaluated tail probabilities. Under
    // the reflection the probability runs the other way.
    let reflect = alpha + beta < 0.0;
    let (low, high, probability) = if reflect {
        (-beta, -alpha, 1.0 - probability)
    } else {
        (alpha, beta, probability)
    };
    let log_tail_low = normal_logsf(low);
    let removed = normal_logsf(high) - log_tail_low;
    // `Φ̄(z) = Φ̄(low)·(1 − p(1 − e^removed))`, the inversion the cubature uses.
    let log_tail = log_tail_low + (-probability * -removed.exp_m1()).ln_1p();
    let z = -standard_normal_quantile_from_log_cdf(log_tail)
        .map_err(|error| format!("scalar truncated quantile: {error}"))?;
    let z = z.clamp(low, high);
    // Reflected, `z` standardizes `−X` about `−mean`, so `X = mean − sd·z`.
    Ok(if reflect {
        mean - sd * z
    } else {
        mean + sd * z
    })
}

/// Build the truncated-posterior correction for a fit carrying linear
/// inequality constraints, or `None` when no constraint row is close enough to
/// the posterior centre to move the answer at double precision.
///
/// * `covariance` — `Σ`, the PRE-TRUNCATION posterior covariance on the same
///   coefficient frame as `constraints` and `unconstrained_center`. This is the
///   dispersion-scaled `φ·H⁻¹`: truncation is a statement about the posterior's
///   own spread, so it must be applied in the scaled metric, not to `H⁻¹`.
/// * `unconstrained_center` — `β_unc = β̂ − Σ·∇ℓ_p(β̂)`.
/// * `constraints` — `A β ≥ b`.
///
/// `None` is returned when no row is within reach of a draw, which
/// includes the case of a fit whose constraints are all inactive. Callers must then
/// report `Σ` unchanged, bit for bit.
pub fn constrained_posterior_correction_from_covariance(
    covariance: &Array2<f64>,
    unconstrained_center: &Array1<f64>,
    constraints: &LinearInequalityConstraints,
) -> Result<Option<ConstrainedPosteriorCorrection>, String> {
    let p = covariance.nrows();
    if covariance.ncols() != p {
        return Err(format!(
            "constrained posterior correction needs a square covariance, got {}x{}",
            covariance.nrows(),
            covariance.ncols()
        ));
    }
    if constraints.a.ncols() != p {
        return Err(format!(
            "constrained posterior correction: covariance is {p}x{p} but the constraint \
             system has {} columns",
            constraints.a.ncols()
        ));
    }
    let sigma_times_at = covariance.dot(&constraints.a.t());
    constrained_posterior_correction(sigma_times_at.view(), unconstrained_center, constraints)
}

/// Same correction for a caller that never materializes `Σ`.
///
/// Everything the decomposition needs from the covariance is the `p × m` block
/// `Σ Aᵀ` — column `j` is `Σ a_j`, `W_ij = a_iᵀ(Σ a_j)`, and the lift is
/// `(Σ Aᵀ)W⁻¹` — so a factorized inference path supplies `m` solves instead of
/// a `p × p` inverse.
pub fn constrained_posterior_correction(
    sigma_times_constraint_transpose: ArrayView2<'_, f64>,
    unconstrained_center: &Array1<f64>,
    constraints: &LinearInequalityConstraints,
) -> Result<Option<ConstrainedPosteriorCorrection>, String> {
    let mut rows = constraint_face_candidates(
        sigma_times_constraint_transpose,
        unconstrained_center,
        constraints,
    )?;
    if rows.first().is_some_and(|(_, slack, _)| *slack < 0.0) {
        measure_from_mode(&mut rows, unconstrained_center, constraints)?;
    }
    within_reach(rows, |near, others| {
        let Some(face) = retained_face(near, constraints)? else {
            return Ok(None);
        };
        let walls = walls_on_face(&face, near, unconstrained_center, constraints)?;
        let normal_center = constraints.a.select(Axis(0), &face.rows).dot(unconstrained_center)
            - constraints.b.select(Axis(0), &face.rows);
        let walls = holding_walls(&normal_center, walls, &face.w)?;
        let (mean, covariance) = truncated_moments(&normal_center, &walls, &face.w)?;
        let mut removed = &face.w - &covariance;
        gam_linalg::matrix::symmetrize_in_place(&mut removed);
        certify_removed_variance(&removed, &face.w)?;
        let correction = ConstrainedPosteriorCorrection {
            lift: face.lift,
            removed_normal_variance: removed,
            normal_mean_shift: mean - normal_center,
            rows: face.rows,
            walls,
            nearest: None,
        };
        let mean = correction.posterior_mean(unconstrained_center);
        standardize_slack(others, &mean, constraints)?;
        Ok(Some(correction))
    })
}

/// The rows of `taken` beside the retained `face`, as walls on its coordinates.
///
/// With `c = a·G` a row is `a·β − b = c·u − t + r·(β − β_unc)`, where `r = a − c·A` is
/// uncorrelated with `u` and all but free of spread. The row is taken at the mean of that part.
fn walls_on_face(
    face: &RetainedFace,
    taken: &[RowNearFace],
    center: &Array1<f64>,
    constraints: &LinearInequalityConstraints,
) -> Result<LinearInequalityConstraints, String> {
    let rows = constraints.a.select(Axis(0), &face.rows);
    let bounds = constraints.b.select(Axis(0), &face.rows);
    let sizes = rows.mapv(f64::abs);
    let (mut slopes, mut heights) = (Vec::new(), Vec::new());
    for (index, _, _) in taken.iter().filter(|(index, _, _)| !face.rows.contains(index)) {
        let row = constraints.a.row(*index);
        let slope = row.dot(&face.lift);
        // What is left of `r` after rounding would meet a centre that may lie anywhere.
        let size = slope.mapv(f64::abs).dot(&sizes) + row.mapv(f64::abs);
        let mut rest = &row - &slope.dot(&rows);
        let terms = 2 * (row.len() + face.rows.len());
        rest.zip_mut_with(&size, |rest, &size| {
            if rest.abs() <= gam_linalg::roundoff::accumulation_band(terms, size) {
                *rest = 0.0;
            }
        });
        let height = constraints.b[*index] - slope.dot(&bounds) - rest.dot(center);
        // `u ≥ 0` implies a wall that rises with every coordinate from at most zero.
        if height > 0.0 || slope.iter().any(|&slope| slope < 0.0) {
            slopes.extend(slope);
            heights.push(height);
        }
    }
    let slopes = Array2::from_shape_vec((heights.len(), face.rows.len()), slopes)
        .map_err(|error| error.to_string())?;
    LinearInequalityConstraints::new(slopes, Array1::from_vec(heights))
}

/// Measure `rows` from the mode under all of them, the feasible point nearest to `center` in
/// the metric `Σ⁻¹`.
fn measure_from_mode(
    rows: &mut [RowNearFace],
    center: &Array1<f64>,
    constraints: &LinearInequalityConstraints,
) -> Result<(), String> {
    let Some(face) = retained_face(rows, constraints)? else {
        return Ok(());
    };
    // The point `center + G·L·s` is `|s|` away and a row changes there by its loadings times `s`.
    // The unit is the largest distance, so the solver's tolerance is relative.
    let unit = rows.iter().fold(1.0_f64, |unit, (_, slack, _)| unit.max(slack.abs()));
    let missing = |(row, _, _): &RowNearFace| {
        (constraints.b[*row] - constraints.a.row(*row).dot(center)) / unit
    };
    let region = LinearInequalityConstraints::new(face.loadings, rows.iter().map(missing).collect())?;
    let origin = Array1::<f64>::zeros(face.rows.len());
    let nearest = crate::active_set::solve_quadratic_with_linear_constraints(
        &Array2::eye(origin.len()),
        &origin,
        &origin,
        &region,
        None,
    )
    .map_err(|error| format!("the mode of a constrained posterior: {error}"))?
    .0;
    let mode = center + &face.lift.dot(&face.factor.dot(&(nearest * unit)));
    standardize_slack(rows, &mode, constraints)
}

/// Independent rows among the ones taken, the coordinates of the law.
struct RetainedFace {
    rows: Vec<usize>,
    /// `W = A Σ Aᵀ` over them, and its lower Cholesky factor `L`.
    w: Array2<f64>,
    factor: Array2<f64>,
    /// What each taken row reads of `s` where the retained ones read `L·s`.
    loadings: Array2<f64>,
    /// `G = Σ Aᵀ W⁻¹`.
    lift: Array2<f64>,
}

/// As many independent rows of `taken` as have a lift to the accuracy the moments are reported
/// to. `None` without rows.
///
/// This is the Cholesky factorization of all rows' covariance, pivoted on the share of a row's
/// variance that the rows before it leave free; of equal shares the nearest row comes first.
/// The other rows are then combinations of the retained ones with coefficients of order one.
/// Taken by distance alone, the first rows of a dense grid are neighbours, the coefficients
/// reach 3e5 on 40 rows over 5 coefficients (1.1 by pivots), and moments right to
/// 3e-3 in the retained rows say nothing about the others.
///
/// The lift is solved through the factor and loses `ε / share` of its accuracy, which ends the
/// walk where a row is within `3e-7` radians of the span of the others. The face can be worse
/// conditioned than its last row, which then leaves until `A G = I` holds (#2714). The lift of
/// a single row is exact.
fn retained_face(
    taken: &[RowNearFace],
    constraints: &LinearInequalityConstraints,
) -> Result<Option<RetainedFace>, String> {
    if taken.is_empty() {
        return Ok(None);
    }
    let order: Vec<usize> = taken.iter().map(|(row, _, _)| *row).collect();
    let normals = constraints.a.select(Axis(0), &order);
    let variance: Array1<f64> =
        taken.iter().zip(normals.rows()).map(|((_, _, reach), normal)| normal.dot(reach)).collect();
    let mut free = variance.clone();
    let mut pivots: Vec<usize> = Vec::new();
    let (mut crossed, mut columns) = (Vec::<Array1<f64>>::new(), Vec::<Array1<f64>>::new());
    loop {
        let share = |row: usize| free[row] / variance[row];
        let next = (1..taken.len()).fold(0, |best, row| if share(row) > share(best) { row } else { best });
        let floor = (pivots.len() + 1) as f64 * f64::EPSILON / ORTHANT_MOMENT_RELATIVE_TOLERANCE;
        if !(share(next) > floor) {
            break;
        }
        let own = free[next].sqrt();
        let cross = normals.dot(&taken[next].2);
        let mut column = cross.clone();
        for before in &columns {
            column.scaled_add(-before[next], before);
        }
        column /= own;
        column[next] = own;
        for &settled in &pivots {
            column[settled] = 0.0;
        }
        free.zip_mut_with(&column, |free, part| *free -= part * part);
        free[next] = 0.0;
        pivots.push(next);
        crossed.push(cross);
        columns.push(column);
    }
    let stacked = |axis: Axis, vectors: Vec<ArrayView1<'_, f64>>| {
        ndarray::stack(axis, &vectors).map_err(|error| error.to_string())
    };
    loop {
        let q = pivots.len();
        let rows: Vec<usize> = pivots.iter().map(|&row| order[row]).collect();
        let loadings = stacked(Axis(1), columns[..q].iter().map(|column| column.view()).collect())?;
        let factor = loadings.select(Axis(0), &pivots);
        let reach = stacked(Axis(0), pivots.iter().map(|&row| taken[row].2.view()).collect())?;
        let half = forward_substitution_lower_matrix(&factor, &reach);
        let lift = back_substitution_lower_transpose_matrix(&factor, &half).reversed_axes();
        let identity = constraints.a.select(Axis(0), &rows).dot(&lift) - Array2::<f64>::eye(q);
        if q == 1 || identity.iter().all(|off| off.abs() <= ORTHANT_MOMENT_RELATIVE_TOLERANCE) {
            let w = Array2::from_shape_fn((q, q), |(i, j)| crossed[i.min(j)][pivots[i.max(j)]]);
            return Ok(Some(RetainedFace { rows, w, factor, loadings, lift }));
        }
        pivots.pop();
    }
}

/// `(row index, standardized slack, Σ a_row)`.
type RowNearFace = (usize, f64, Array1<f64>);

/// The largest probability of an event that moves no moment by more than
/// [`ORTHANT_MOMENT_RELATIVE_TOLERANCE`].
///
/// Where `P(|X| > t) ≤ 2 exp(−t²/2)`, an event of probability `δ` holds at most
/// `∫ min(δ, P(X² > s)) ds = δ·(2 + 2 ln(2/δ))` of `E X²`, and less of `E|X|`. The two
/// steps approach the root from below.
fn negligible_probability() -> f64 {
    let step = |probability: f64| {
        ORTHANT_MOMENT_RELATIVE_TOLERANCE / (2.0 + 2.0 * (2.0 / probability).ln())
    };
    step(step(ORTHANT_MOMENT_RELATIVE_TOLERANCE.powi(2)))
}

/// Whether a law leaves all of some constraints out of its reach, from the `distances` of its mean
/// to them in standard deviations of its Gaussian: it violates any of them with no more than the
/// [`negligible_probability`].
pub fn out_of_reach(distances: impl IntoIterator<Item = f64>) -> bool {
    let violated: f64 =
        distances.into_iter().map(|distance| (-0.5 * distance.max(0.0).powi(2)).exp()).sum();
    violated <= negligible_probability()
}

/// How many of `rows`, the nearest first, a law reaches: it violates any of the others
/// with no more than the [`negligible_probability`].
fn reached(rows: &[RowNearFace]) -> usize {
    let negligible = negligible_probability();
    let mut violated = 0.0;
    rows.iter()
        .rposition(|(_, slack, _)| {
            violated += (-0.5 * slack.max(0.0).powi(2)).exp();
            violated > negligible
        })
        .map_or(0, |last| last + 1)
}

/// The correction by the rows its own law reaches.
///
/// Conditioning a Gaussian on a convex set leaves it as log-concave as it was, so a row's value
/// keeps the tail `exp(−t²/2)` around its mean, `t` in standard deviations of the Gaussian. The
/// mean of the law depends on the rows, and many of them together move it by several of
/// these, so the rows left out are judged again from the mean the others give.
///
/// `rows` start in the order of their distance from a feasible point. `correct` takes the
/// moments under the first of them and measures the others from the mean it finds.
fn within_reach(
    mut rows: Vec<RowNearFace>,
    correct: impl Fn(
        &[RowNearFace],
        &mut [RowNearFace],
    ) -> Result<Option<ConstrainedPosteriorCorrection>, String>,
) -> Result<Option<ConstrainedPosteriorCorrection>, String> {
    let mut near = reached(&rows);
    loop {
        let (taken, others) = rows.split_at_mut(near);
        let correction = correct(taken, others)?;
        let more = if correction.is_some() { reached(others) } else { 0 };
        if more == 0 {
            return Ok(correction);
        }
        near += more;
    }
}

/// Measure `rows` from `location` in their standard deviations, and sort them.
fn standardize_slack(
    rows: &mut [RowNearFace],
    location: &Array1<f64>,
    constraints: &LinearInequalityConstraints,
) -> Result<(), String> {
    for (index, slack, sigma_row) in rows.iter_mut() {
        let row = constraints.a.row(*index);
        let distance = row.dot(location) - constraints.b[*index];
        *slack = distance / row.dot(sigma_row).sqrt();
        if !slack.is_finite() {
            return Err(format!("constraint row {index} produced a non-finite standardized slack"));
        }
    }
    rows.sort_by(|left, right| left.1.total_cmp(&right.1).then_with(|| left.0.cmp(&right.0)));
    Ok(())
}

/// The constraint rows with posterior spread, in the order of their distance from `location`.
fn constraint_face_candidates(
    sigma_times_constraint_transpose: ArrayView2<'_, f64>,
    location: &Array1<f64>,
    constraints: &LinearInequalityConstraints,
) -> Result<Vec<RowNearFace>, String> {
    let p = location.len();
    if sigma_times_constraint_transpose.dim() != (p, constraints.a.nrows())
        || constraints.a.ncols() != p
    {
        return Err(format!(
            "constrained posterior correction: Sigma·Aᵀ is {:?} for {:?} constraint rows and \
             {p} coefficients",
            sigma_times_constraint_transpose.dim(),
            constraints.a.dim()
        ));
    }
    let mut candidates: Vec<RowNearFace> = Vec::new();
    for (index, row) in constraints.a.outer_iter().enumerate() {
        let sigma_row = sigma_times_constraint_transpose.column(index).to_owned();
        let variance = row.dot(&sigma_row);
        // The fit cannot move along a normal without posterior spread, so its row removes
        // nothing.
        if variance.is_finite() && variance > 0.0 {
            candidates.push((index, 0.0, sigma_row));
        }
    }
    standardize_slack(&mut candidates, location, constraints)?;
    Ok(candidates)
}

/// Refuse a correction that is not a genuine variance REMOVAL. `Δ = W − Cov[u]`
/// must be positive semidefinite (truncation cannot inflate a Gaussian's
/// covariance) and must not exceed `W` (it cannot remove more variance than
/// there was). Either failure means the cubature returned something that is not
/// the moment of a distribution, which is a numerical failure and not a number
/// to report.
fn certify_removed_variance(removed: &Array2<f64>, w: &Array2<f64>) -> Result<(), String> {
    let q = removed.nrows();
    // Scale-free bound: both `Δ` and `W − Δ = Cov[u]` are checked against the
    // cubature's own accuracy in the pre-truncation metric.
    let slack = ORTHANT_MOMENT_RELATIVE_TOLERANCE * (q as f64);
    for i in 0..q {
        let scale = w[[i, i]];
        if removed[[i, i]] < -slack * scale {
            return Err(format!(
                "truncated orthant moments inflated the constraint-normal variance at index {i} \
                 (removed {:.6e} against scale {scale:.6e}); truncation cannot increase a \
                 Gaussian covariance",
                removed[[i, i]]
            ));
        }
        if removed[[i, i]] > (1.0 + slack) * scale {
            return Err(format!(
                "truncated orthant moments removed more variance than exists at index {i} \
                 (removed {:.6e} against scale {scale:.6e})",
                removed[[i, i]]
            ));
        }
        for j in 0..q {
            if !removed[[i, j]].is_finite() {
                return Err(format!(
                    "truncated orthant moments produced a non-finite entry at ({i},{j})"
                ));
            }
        }
    }
    Ok(())
}

/// Mean and variance of `N(mean, variance)` restricted to `[0, upper]`, where
/// `upper = f64::INFINITY` is the half-line.
///
/// Three positive sums over the distance `d` from the truncated law's own mode, in
/// standard deviations: a wall when the centre lies beyond it, else the centre. The
/// closed form `1 + α·m − m²` with the inverse Mills ratio `m` loses `α⁴·ε` of the
/// variance at a wall `α` deviations away, and all of it past `α ≈ 1e4`.
fn scalar_truncated_moments(
    mean: f64,
    variance: f64,
    upper: f64,
) -> Result<(Array1<f64>, Array2<f64>), String> {
    /// `e^{−40}` of the density at the mode is below the rounding of the sums.
    const NEGLIGIBLE_LOG_DENSITY: f64 = 40.0;
    if !(variance.is_finite() && variance > 0.0) {
        return Err(format!(
            "scalar truncated moments need a positive finite variance, got {variance:?}"
        ));
    }
    if !(upper > 0.0) {
        return Err(format!(
            "scalar truncated moments need the upper limit above the wall, got {upper:?}"
        ));
    }
    let sd = variance.sqrt();
    let mode = mean.clamp(0.0, upper);
    let slope = (mode - mean) / sd;
    // `|slope|·d + ½d²` reaches the negligible level here.
    let reach = 2.0 * NEGLIGIBLE_LOG_DENSITY
        / (slope.abs() + (slope * slope + 2.0 * NEGLIGIBLE_LOG_DENSITY).sqrt());
    let low = (-mode / sd).max(-reach);
    let width = ((upper - mode) / sd).min(reach) - low;
    // `d = low + width·logistic(π·sinh t)` makes the integrand vanish doubly
    // exponentially at both walls.
    let [mass, first, second] = crate::quadrature::settled_trapezoid(-3.0, 3.0, |t: f64| {
        let s = std::f64::consts::PI * t.sinh();
        let share = gam_math::special::logistic(s);
        let d = low + width * share;
        let weight = (-d * (slope + 0.5 * d)).exp()
            * share
            * gam_math::special::logistic(-s)
            * t.cosh();
        [weight, weight * d, weight * d * d]
    });
    let shift = first / mass;
    let truncated_mean = mode + sd * shift;
    let truncated_variance = variance * (second / mass - shift * shift);
    if !(truncated_mean.is_finite() && truncated_variance.is_finite() && truncated_variance >= 0.0) {
        return Err(format!(
            "scalar truncated moments of N({mean:.6e}, {variance:.6e}) on [0, {upper:.6e}] are \
             mean {truncated_mean:?} and variance {truncated_variance:?}"
        ));
    }
    Ok((
        Array1::from_elem(1, truncated_mean),
        Array2::from_elem((1, 1), truncated_variance),
    ))
}

#[cfg(test)]
mod tests;
