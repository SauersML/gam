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
//! distribution. This is the same law `sample_truncated_gaussian_posterior`
//! draws from, and for the same reason.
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
//! all of them is singular, so the coordinates `u` are a RETAINED FACE. Rows are walked in
//! ascending standardized slack and one joins while its normal is independent enough of those
//! already accepted for the lift `G = Σ Aᵀ W⁻¹` to be solved to the accuracy the moments are
//! reported to; the assembled face is then checked as a whole, and its least independent row
//! leaves it until the check passes.
//!
//! Leaving the face is not leaving the law. Every other row the law reaches is linear in `u` up
//! to a part without posterior spread, `a·β − b = c·u − t` with `c = a·G`, and stays as the
//! wall `c·u ≥ t` ([`ConstrainedPosteriorCorrection::walls`]). The far side of a two-sided bound
//! is the wall `−u_k ≥ −upper`. Without these walls the mean of a surface fitted to falling
//! data lies outside its constraints.

use gam_math::probability::{normal_logsf, standard_normal_quantile_from_log_cdf};
use crate::estimate::ParametricColumnConditioning;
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
use gam_linalg::triangular::forward_substitution_lower_matrix;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};
use serde::{Deserialize, Serialize};

mod boundary_mode;
pub use boundary_mode::{BoundaryModeApproximation, BoundaryModeCertificate, BoundaryModeRefusal};
mod orthant_rule;
use orthant_rule::{OrthantRule, truncated_moments};
mod projection;
pub use projection::ConstrainedProjectionLaw;
mod cone_laplace;
mod normal_lift;
pub use cone_laplace::{
    ConeLaplace, ConeLaplaceFirstOrder, ConeLaplaceMotion, ConeLaplacePairMotion, ConeLaplaceRefusal,
    ConeRowMotion,
};

/// Relative accuracy demanded of the orthant-moment cubature, measured against
/// the PRE-TRUNCATION scale `sd_i = sqrt(W_ii)` so the criterion is invariant
/// to how the constraint rows happen to be scaled.
///
/// The target is set by what the number is FOR. The cubature resolves `Δ`, the
/// variance the truncation removes, and the reported variance is `Σ − GΔGᵀ`
/// with the removed part never exceeding the total. A relative error `ε` in `Δ`
/// therefore moves a reported variance by at most `ε` relative, and a reported
/// standard error by at most `ε/2`. At `1e-3` no reported interval half-width
/// can move in its fourth significant digit — far below the Laplace
/// approximation's own error, and far below any resolution a credible interval
/// carries. Demanding more is not free: the orthant integrand is unbounded at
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
const ORTHANT_MOMENT_RELATIVE_TOLERANCE: f64 = 1e-3;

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

/// Replicate lattices of a [`ConstrainedPosteriorJointRule`], and the nodes each
/// starts from. Fewer and longer than the moments' own: its consumers keep one
/// accumulator per replicate for every row they predict, and the lattice converges
/// faster than the replicates average.
const JOINT_RULE_REPLICATES: usize = 8;
const JOINT_RULE_INITIAL_POINTS: usize = 1 << 11;

/// Total node count, over all replicates, past which the cubature refuses
/// rather than keep doubling. The refusal names the proposal's measured
/// efficiency, because that is what this bound is about: a proposal whose
/// effective sample size is `e` of its nodes reaches a standard error of
/// `ORTHANT_MOMENT_RELATIVE_TOLERANCE` in about `1/(e·ε²)` nodes, so `2^25`
/// is where a proposal at roughly 3% efficiency certifies. The ordered,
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
    /// beside `u ≥ 0`.
    pub walls: LinearInequalityConstraints,
}

impl ConstrainedPosteriorCorrection {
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
        let q = self.rows.len();
        if self.lift.ncols() != q || self.removed_normal_variance.dim() != (q, q) {
            return Err(format!(
                "truncated covariance: {q} retained row(s) against a lift of {} column(s) and a \
                 removed-variance block of {:?}",
                self.lift.ncols(),
                self.removed_normal_variance.dim()
            ));
        }
        let mut retained = Array2::<f64>::zeros((q, p));
        for (position, &row) in self.rows.iter().enumerate() {
            if row >= constraints.a.nrows() {
                return Err(format!(
                    "truncated covariance: retained row {row} is outside the {}-row constraint \
                     system it indexes",
                    constraints.a.nrows()
                ));
            }
            retained.row_mut(position).assign(&constraints.a.row(row));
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
    /// Constraint rows the converged mode binds (#979). Absent from declines
    /// persisted before it existed.
    #[serde(default)]
    pub active_rows: Vec<usize>,
    /// Why no boundary-mode approximation replaced this decline, with the measured
    /// certificate (such as its overturn tail mass) when it got that far. `None` when no
    /// approximation was attempted, and on declines persisted before it existed.
    #[serde(default)]
    pub boundary_approximation_refusal: Option<boundary_mode::BoundaryModeRefusal>,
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
            boundary_approximation_refusal: None,
        })
    }

    pub fn summary(&self) -> String {
        let refusal = self
            .boundary_approximation_refusal
            .as_ref()
            .map_or_else(String::new, |refusal| {
                format!("; no boundary-mode approximation: {refusal}")
            });
        format!(
            "ambient covariance route declined ({}); {}; the converged mode binds constraint \
             row(s) {:?}{refusal}",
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
    if let Some(certificate) = decline
        .boundary_approximation_refusal
        .as_ref()
        .and_then(|refusal| refusal.certificate.as_ref())
        && !(0.0..=1.0).contains(&certificate.overturn_tail_mass)
    {
        return Err(format!(
            "constrained posterior moment decline records a boundary-mode refusal whose overturn \
             tail mass {:e} is not a probability",
            certificate.overturn_tail_mass
        ));
    }
    decline.properness.validate(dimension, constraint_count)
}

/// Required wire discriminator for the formerly-overloaded `None` state.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum ConstrainedPosteriorMomentStatus {
    Available,
    Declined(ConePosteriorMomentDecline),
    /// The quadratic model is improper on the cone and the certified boundary-mode law
    /// supplies the moments instead (#979, ruling (c)). `decline` keeps the evidence the
    /// ambient route was abandoned on.
    BoundaryApproximation {
        decline: ConePosteriorMomentDecline,
        approximation: BoundaryModeApproximation,
    },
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
    /// `None` when no mean was published and on geometry saved before it existed.
    #[serde(default)]
    pub mode_log_likelihood: Option<f64>,
    /// One coefficient unit of the solve, in the units of `mode`.
    #[serde(default = "unscaled")]
    coefficient_unit: f64,
}

fn unscaled() -> f64 {
    1.0
}

impl ConstrainedPosteriorGeometry {
    /// One coefficient unit of the solve this posterior comes from. The solver's
    /// tolerances are absolute in it.
    pub fn coefficient_unit(&self) -> f64 {
        self.coefficient_unit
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
            constraints,
            mode,
            unconstrained_center: Some(unconstrained_center),
            correction,
            moment_status: ConstrainedPosteriorMomentStatus::Available,
            mode_log_likelihood: None,
            coefficient_unit: 1.0,
        }
    }

    pub fn with_decline(
        constraints: LinearInequalityConstraints,
        mode: Array1<f64>,
        decline: ConePosteriorMomentDecline,
    ) -> Self {
        Self {
            constraints,
            mode,
            unconstrained_center: None,
            correction: None,
            moment_status: ConstrainedPosteriorMomentStatus::Declined(decline),
            mode_log_likelihood: None,
            coefficient_unit: 1.0,
        }
    }

    /// The certified boundary-mode law (#979, ruling (c)). The ambient centre and the
    /// truncation correction describe a cone-truncated Gaussian this fit does not have,
    /// so neither is stored.
    pub fn with_boundary_approximation(
        constraints: LinearInequalityConstraints,
        mode: Array1<f64>,
        decline: ConePosteriorMomentDecline,
        approximation: BoundaryModeApproximation,
    ) -> Self {
        Self {
            constraints,
            mode,
            unconstrained_center: None,
            correction: None,
            moment_status: ConstrainedPosteriorMomentStatus::BoundaryApproximation {
                decline,
                approximation,
            },
            mode_log_likelihood: None,
            coefficient_unit: 1.0,
        }
    }

    /// Why this fit reports no posterior moments, if it reports none. A certified
    /// boundary-mode law is a reportable posterior, so it declines nothing here; its
    /// improper-quadratic evidence stays on [`ConstrainedPosteriorMomentStatus`].
    pub fn decline(&self) -> Option<&ConePosteriorMomentDecline> {
        match &self.moment_status {
            ConstrainedPosteriorMomentStatus::Available
            | ConstrainedPosteriorMomentStatus::BoundaryApproximation { .. } => None,
            ConstrainedPosteriorMomentStatus::Declined(decline) => Some(decline),
        }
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
            ConstrainedPosteriorMomentStatus::BoundaryApproximation { approximation, .. } => {
                Err(format!(
                    "constrained posterior has no ambient centre: its moments come from the {}",
                    approximation.summary(),
                ))
            }
        }
    }

    pub fn correction(&self) -> Result<Option<&ConstrainedPosteriorCorrection>, String> {
        match &self.moment_status {
            ConstrainedPosteriorMomentStatus::Available => Ok(self.correction.as_ref()),
            ConstrainedPosteriorMomentStatus::Declined(decline) => Err(format!(
                "constrained posterior has no moment correction because its moments were declined: {}",
                decline.summary(),
            )),
            ConstrainedPosteriorMomentStatus::BoundaryApproximation { approximation, .. } => {
                Err(format!(
                    "constrained posterior has no truncation correction: its moments come from \
                     the {}",
                    approximation.summary(),
                ))
            }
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
        if let ConstrainedPosteriorMomentStatus::BoundaryApproximation { approximation, .. } =
            &self.moment_status
        {
            return Ok(approximation.mean.clone());
        }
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

    /// This posterior with the uncertainty `C = J·V_ρ·Jᵀ` of the smoothing parameters added to the
    /// covariance `Σ` of its Gaussian. `self` is the conditional law, the one without `C`.
    /// `normals` is `(Σ + C)·Aᵀ`, and `shift` is `C·g` with `g` the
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
    pub fn under(
        &self,
        normals: ArrayView2<'_, f64>,
        shift: &Array1<f64>,
    ) -> Result<Self, String> {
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
        let normals = ambient.dot(&self.constraints.a.t());
        let law = self.under(normals.view(), &correction.dot(slope))?;
        Ok((ambient, law))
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
            ConstrainedPosteriorMomentStatus::BoundaryApproximation {
                decline,
                approximation,
            } => {
                if self.unconstrained_center.is_some() || self.correction.is_some() {
                    return Err(
                        "a boundary-mode constrained posterior must not carry cone-truncated \
                         ambient moments"
                            .to_string(),
                    );
                }
                let q = self.constraints.a.nrows();
                validate_decline(decline, dimension, q)?;
                approximation.validate(dimension, q)?;
                if approximation.active_rows != decline.active_rows {
                    return Err(format!(
                        "boundary-mode approximation binds rows {:?} but its decline records {:?}",
                        approximation.active_rows, decline.active_rows
                    ));
                }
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
            if correction.removed_normal_variance.dim() != (q, q)
                || correction.normal_mean_shift.len() != q
                || correction.rows.len() != q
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

/// A single low-discrepancy rule over the constraint-normal AND tangent
/// coordinates of an inequality-truncated Gaussian, served one replicate lattice
/// at a time.
///
/// Why this exists (#2679). A consumer that integrates a nonlinear functional
/// of `β` over this posterior has, until now, had two options, and both are
/// wrong for a different reason:
///
/// * Integrate the moment-matched NORMAL. Its error is a FLOOR — the
///   pushforward of a cone-truncated joint is not normal for `q > 1`, so
///   matching two moments cannot be improved by any amount of extra work — and
///   it puts a measurable fraction of its mass outside the cone.
/// * Nest a Gaussian tensor rule inside every node of the truncated cubature.
///   That is exact, and it costs `nodes × outer × inner` evaluations per
///   evaluation point, which is not a production integration rule.
///
/// This is the third option: ONE rule in dimension `q + tangent_dimension`. The
/// first `q` lattice coordinates run the same separation-of-variables map, tilt
/// and weighting the module's own cubature uses — so the `u`-marginal of a
/// replicate is bit-identical to that replicate of the certified moments at equal
/// node counts — and the remaining coordinates carry standard normals for the
/// tangent. The per-evaluation-point cost is the node count, with no factor of
/// the cubature's node count in it.
///
/// The price is real and is the caller's to gate: a lattice rule on the smooth
/// tangent block does not have the spectral accuracy of the Gauss-Hermite tensor
/// rule it replaces, and a consumer must measure itself against a reference built
/// from the DENSITY rather than from this rule. What the rule supplies for its
/// consumer's own certificate is its replicates (#2917). Every replicate is the
/// lattice under its own deterministic shift, and the Kronecker sequence is a
/// prefix sequence, so a consumer extends each replicate from `N` to `2N` nodes by
/// visiting `N..2N` alone and certifies its integrand on the spread of the
/// replicate estimates at the node count it stopped at, as the module's own
/// moments are certified. Comparing consecutive doublings of one lattice cannot
/// see bias, which is why this module retired that rule.
pub struct ConstrainedPosteriorJointRule {
    rule: OrthantRule,
}

impl ConstrainedPosteriorJointRule {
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
        Ok(Self { rule })
    }

    /// Independently shifted replicate lattices the rule carries. A certificate
    /// read from their spread has one degree of freedom fewer.
    pub fn replicates(&self) -> usize {
        self.rule.replicates()
    }

    /// Nodes per replicate at a certified consumer's first pass: a starting point,
    /// not a budget.
    pub fn initial_points(&self) -> usize {
        JOINT_RULE_INITIAL_POINTS
    }

    /// Nodes over all replicates past which a certified consumer refuses rather
    /// than keep doubling, as the module's own moments do.
    pub fn maximum_points(&self) -> usize {
        ORTHANT_MOMENT_MAXIMUM_POINTS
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
        let mut point = Array1::<f64>::zeros(self.rule.dimension());
        self.rule.for_each_block(replicate, first, last, |block| {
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
        let Some((face, lift)) = liftable_face(near, constraints)? else {
            return Ok(None);
        };
        let walls = walls_on_face(&face.rows, &lift, near, unconstrained_center, constraints)?;
        let normal_center = constraints.a.select(Axis(0), &face.rows).dot(unconstrained_center)
            - constraints.b.select(Axis(0), &face.rows);
        let (mean, covariance) = truncated_moments(&normal_center, &walls, &face.w)?;
        let mut removed = &face.w - &covariance;
        gam_linalg::matrix::symmetrize_in_place(&mut removed);
        certify_removed_variance(&removed, &face.w)?;
        let correction = ConstrainedPosteriorCorrection {
            lift,
            removed_normal_variance: removed,
            normal_mean_shift: mean - normal_center,
            rows: face.rows,
            walls,
        };
        let mean = correction.posterior_mean(unconstrained_center);
        standardize_slack(others, &mean, constraints)?;
        Ok(Some(correction))
    })
}

/// The rows of `taken` beside the retained `face`, as walls on its coordinates.
///
/// With `c = a·G` a row is `a·β − b = c·u − t + r·(β − β_unc)`, where `r = a − c·A` is
/// uncorrelated with `u`. A row refused as dependent leaves `r` no spread. One that left the
/// face for the sake of the lift has a little, and is taken at its mean.
fn walls_on_face(
    face: &[usize],
    lift: &Array2<f64>,
    taken: &[RowNearFace],
    center: &Array1<f64>,
    constraints: &LinearInequalityConstraints,
) -> Result<LinearInequalityConstraints, String> {
    let rows = constraints.a.select(Axis(0), face);
    let bounds = constraints.b.select(Axis(0), face);
    let sizes = rows.mapv(f64::abs);
    let (mut slopes, mut heights) = (Vec::new(), Vec::new());
    for (index, _, _) in taken.iter().filter(|(index, _, _)| !face.contains(index)) {
        let row = constraints.a.row(*index);
        let slope = row.dot(lift);
        // What is left of `r` after rounding would meet a centre that may lie anywhere.
        let size = slope.mapv(f64::abs).dot(&sizes) + row.mapv(f64::abs);
        let mut rest = &row - &slope.dot(&rows);
        rest.zip_mut_with(&size, |rest, &size| {
            if rest.abs() <= gam_linalg::roundoff::accumulation_band(2 * (row.len() + face.len()), size) {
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
    let slopes = Array2::from_shape_vec((heights.len(), face.len()), slopes)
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
    let Some((face, lift)) = liftable_face(rows, constraints)? else {
        return Ok(());
    };
    // With `W = LLᵀ`, the point `center + G·L·s` is `|s|` away and the row `a` changes there by
    // `sᵀL⁻¹·A·Σa`. The unit is the largest distance, so the solver's tolerance is relative.
    let order: Vec<usize> = rows.iter().map(|(row, _, _)| *row).collect();
    let columns: Vec<ArrayView1<'_, f64>> = rows.iter().map(|(_, _, column)| column.view()).collect();
    let columns = ndarray::stack(Axis(1), &columns).map_err(|error| error.to_string())?;
    let retained = constraints.a.select(Axis(0), &face.rows);
    let normals = forward_substitution_lower_matrix(face.factor.view(), &retained.dot(&columns));
    let unit = rows.iter().fold(1.0_f64, |unit, (_, slack, _)| unit.max(slack.abs()));
    let near = constraints.a.select(Axis(0), &order);
    let bounds = (constraints.b.select(Axis(0), &order) - near.dot(center)) / unit;
    let region = LinearInequalityConstraints::new(normals.reversed_axes(), bounds)?;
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
    let mode = center + &lift.dot(&face.factor.dot(&(nearest * unit)));
    standardize_slack(rows, &mode, constraints)
}

/// A face of independent rows among `candidates`, and its lift `G = Σ Aᵀ W⁻¹` to the
/// accuracy the moments are reported to. `None` without candidates.
///
/// Every row can clear the floor of [`assemble_retained_face`] and the face still be worse
/// conditioned than any of them. Then the row most nearly dependent on the others leaves it and
/// the face is built again (#2714). Each pass takes one row out for good, and the lift of the
/// last one alone is exact, so the walk ends.
fn liftable_face(
    candidates: &[RowNearFace],
    constraints: &LinearInequalityConstraints,
) -> Result<Option<(RetainedFace, Array2<f64>)>, String> {
    let mut excluded = Vec::new();
    while let Some(face) = assemble_retained_face(candidates, constraints, &excluded) {
        // `W Gᵀ = (Σ Aᵀ)ᵀ`, one column of `Gᵀ` at a time.
        let lift = cholesky_solve_right(&face.factor, &face.sigma_at)?;
        if lift_identity_departure(&lift, constraints, &face.rows)? <= ORTHANT_MOMENT_RELATIVE_TOLERANCE {
            return Ok(Some((face, lift)));
        }
        excluded.push(face.least_independent);
    }
    if candidates.is_empty() {
        Ok(None)
    } else {
        Err(format!(
            "none of {} constraint rows has a lift that is accurate on its own",
            candidates.len()
        ))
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

/// The constraint rows with posterior spread, in the order of their distance from
/// `location`, which is the one the rank filter walks them in.
///
/// The order is by standardized slack: a row that leaves the face for the sake of its lift is
/// taken at the mean of what the others leave open, which should cost the tightest rows last.
/// It does not reveal the face's conditioning, so the caller checks the assembled face.
///
/// Named and extracted so a test can build the same candidate list the
/// production walk builds, rather than a second implementation of it.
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

/// One assembled constraint face: the retained rows in acceptance order, the
/// lower Cholesky factor of `W = A Σ Aᵀ` built while retaining them, `W` itself,
/// and the `Σ Aᵀ` block restricted to those rows.
struct RetainedFace {
    rows: Vec<usize>,
    factor: Array2<f64>,
    w: Array2<f64>,
    sigma_at: Array2<f64>,
    /// The retained row whose `pivot/diagonal` is smallest: the squared sine of the angle, in the
    /// `Σ` metric, between its normal and the span of the rows accepted before it.
    ///
    /// The first accepted row has `pivot == diagonal` and a ratio of exactly `1`, the maximum;
    /// with ties broken toward the later, slacker row, the tightest wall is the one row a face
    /// of two or more never loses.
    least_independent: usize,
}

/// Greedy pivoted-Cholesky rank filter on `W = A Σ Aᵀ`, walking the candidates
/// in their slack order and skipping any whose constraint-row index appears in
/// `excluded`.
///
/// The factor is built incrementally here and handed back, so the face is
/// factorized exactly once: a second factorization of the same `W` under a
/// different guard would let one matrix be judged by two standards, and near the
/// retention floor those two standards disagree.
///
/// `excluded` is the caller's record of the rows its previous faces already
/// judged too nearly dependent to lift accurately.
fn assemble_retained_face(
    candidates: &[RowNearFace],
    constraints: &LinearInequalityConstraints,
    excluded: &[usize],
) -> Option<RetainedFace> {
    let mut rows: Vec<usize> = Vec::new();
    let mut least_independent: Option<(usize, f64)> = None;
    let mut sigma_a_columns: Vec<Array1<f64>> = Vec::new();
    let mut w_accepted = Array2::<f64>::zeros((0, 0));
    let mut factor = Array2::<f64>::zeros((0, 0));
    for (row_index, _, sigma_row) in candidates {
        if excluded.contains(row_index) {
            continue;
        }
        let row = constraints.a.row(*row_index);
        let accepted = rows.len();
        let diagonal = row.dot(sigma_row);
        let mut cross = Array1::<f64>::zeros(accepted);
        for (position, column) in sigma_a_columns.iter().enumerate() {
            cross[position] = row.dot(column);
        }
        // Forward-substitute the new column through the accepted factor.
        let mut new_column = Array1::<f64>::zeros(accepted);
        for i in 0..accepted {
            let mut sum = cross[i];
            for k in 0..i {
                sum -= factor[[i, k]] * new_column[k];
            }
            new_column[i] = sum / factor[[i, i]];
        }
        let pivot = diagonal - new_column.dot(&new_column);
        // `pivot / diagonal` is the squared sine of the angle between this row's
        // constraint normal and the span of the rows accepted before it, in the
        // `Σ` metric. The lift `G = Σ Aᵀ W⁻¹` is solved through this same factor,
        // so its relative error grows like `ε · diagonal / pivot`. A floor at the
        // bare DETECTABILITY limit — `pivot ≈ ε · diagonal`, i.e. "reject only a
        // row that is dependent to the last bit" — therefore retains rows whose
        // lift carries no correct digits: measured 1.3e-2 relative error against
        // an exact rational reference at `pivot = 2 ε · diagonal`.
        //
        // So the floor is the one that keeps the retained face's own numerical
        // error under the accuracy its moments are reported to. A row below it
        // lies within `5e-7` radians of the span of the others.
        //
        // This is necessary and NOT sufficient, which is why the caller checks
        // the assembled face and excludes its least independent row when it
        // falls short: `min pivot / diagonal` is the smallest pivot of the
        // correlation matrix and bounds its smallest eigenvalue only when the
        // elimination is ordered by pivot magnitude. This walk is ordered by
        // slack, so every row can clear the floor while the face as a whole
        // does not.
        let rank_floor =
            (accepted + 1) as f64 * f64::EPSILON * diagonal / ORTHANT_MOMENT_RELATIVE_TOLERANCE;
        if !(pivot.is_finite() && pivot > rank_floor) {
            continue;
        }
        let mut grown = Array2::<f64>::zeros((accepted + 1, accepted + 1));
        grown
            .slice_mut(ndarray::s![..accepted, ..accepted])
            .assign(&factor);
        for i in 0..accepted {
            grown[[accepted, i]] = new_column[i];
        }
        grown[[accepted, accepted]] = pivot.sqrt();
        factor = grown;

        let mut grown_w = Array2::<f64>::zeros((accepted + 1, accepted + 1));
        grown_w
            .slice_mut(ndarray::s![..accepted, ..accepted])
            .assign(&w_accepted);
        for i in 0..accepted {
            grown_w[[accepted, i]] = cross[i];
            grown_w[[i, accepted]] = cross[i];
        }
        grown_w[[accepted, accepted]] = diagonal;
        w_accepted = grown_w;

        rows.push(*row_index);
        sigma_a_columns.push(sigma_row.clone());
        // The independence ratio of the row just accepted. `diagonal > 0` is
        // guaranteed by `constraint_face_candidates`, and `pivot > rank_floor > 0`
        // by the branch above, so the ratio is a finite positive number and the
        // comparison never sees a NaN.
        //
        // `<=` keeps the LAST minimizer, and the rows arrive in ascending slack
        // order, so a tie is broken toward the slacker row. That matters at the
        // one tie that is structural rather than accidental: the first accepted
        // row has an empty `new_column`, hence `pivot == diagonal` and a ratio
        // of exactly `1`, so on a face whose rows are all mutually orthogonal
        // in the `Σ` metric every ratio is `1` and a `<` rule would drop the
        // TIGHTEST wall.
        let independence = pivot / diagonal;
        if least_independent.is_none_or(|(_, best)| independence <= best) {
            least_independent = Some((*row_index, independence));
        }
    }
    let (least_independent, _) = least_independent?;
    let q = rows.len();
    let p = sigma_a_columns[0].len();
    let mut sigma_at = Array2::<f64>::zeros((p, q));
    for (position, column) in sigma_a_columns.iter().enumerate() {
        sigma_at.column_mut(position).assign(column);
    }
    Some(RetainedFace { rows, factor, w: w_accepted, sigma_at, least_independent })
}

/// `max |A G - I|` over the retained rows.
///
/// `G = Σ Aᵀ W⁻¹` satisfies `A G = I` on those rows EXACTLY, because
/// `A (Σ Aᵀ) = W` by construction of `W`. The departure from that identity is
/// therefore not a modelling approximation: it is precisely the accuracy the
/// retained face's conditioning destroyed, measured on the object that is
/// actually used rather than on a proxy for it. Across a sweep of near-parallel
/// constraint normals it tracked the true error in `G` — against an exact
/// rational reference — to three significant digits at every angle.
fn lift_identity_departure(
    lift: &Array2<f64>,
    constraints: &LinearInequalityConstraints,
    rows: &[usize],
) -> Result<f64, String> {
    let q = rows.len();
    let mut departure = 0.0_f64;
    for (i, &row_index) in rows.iter().enumerate() {
        let row = constraints.a.row(row_index);
        for j in 0..q {
            let entry = row.dot(&lift.column(j));
            let target = if i == j { 1.0 } else { 0.0 };
            let deviation = (entry - target).abs();
            if !deviation.is_finite() {
                return Err(format!(
                    "the constraint-normal lift is not finite at retained row {row_index}, \
                     constraint-normal coordinate {j}"
                ));
            }
            departure = departure.max(deviation);
        }
    }
    Ok(departure)
}

/// Solve `X W = B` for `X` given the lower Cholesky factor `L` of the symmetric
/// `W = L Lᵀ`, i.e. return `B W⁻¹`. `W` is symmetric so `X = (W⁻¹ Bᵀ)ᵀ`.
///
/// The triangular solves themselves belong to `gam_linalg::triangular`, which
/// owns the dense scalar Cholesky kernel (#4544). This keeps only the shape
/// check and the transpose that turns a right-solve into the owner's
/// left-solve; the owner walks the same rows in the same order, so every entry
/// is the one the hand-rolled loop produced.
fn cholesky_solve_right(factor: &Array2<f64>, b: &Array2<f64>) -> Result<Array2<f64>, String> {
    let q = factor.nrows();
    if b.ncols() != q {
        return Err(format!(
            "constraint-normal solve: factor is {q}x{q} but the right-hand side has {} columns",
            b.ncols()
        ));
    }
    Ok(
        gam_linalg::triangular::cholesky_solve_matrix(factor.view(), b.t())
            .t()
            .to_owned(),
    )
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
mod tests {
    use super::*;
    use gam_math::probability::{normal_cdf, standard_normal_quantile};
    use ndarray::{Axis, array};

    /// Far outside its bound, a coefficient's mean is nearer to the bound than its centre is
    /// resolved, and comes out on either side of it.
    #[test]
    fn a_mean_never_rounds_past_the_bound_of_its_coefficient() {
        let covariance = array![[1.0, 0.3], [0.3, 2.0]];
        for sign in [1.0, -1.0] {
            let constraints = LinearInequalityConstraints::new(array![[3.0 * sign, 0.0]], array![0.0])
                .expect("one bound");
            let mut rounded = 0;
            for step in 1..100 {
                let center = array![-1.37e8 * sign * f64::from(step).sqrt(), 1.0];
                let correction = constrained_posterior_correction_from_covariance(
                    &covariance,
                    &center,
                    &constraints,
                )
                .expect("the moments of one bound")
                .expect("a binding bound");
                rounded += usize::from(sign * correction.posterior_mean(&center)[0] < 0.0);
                let mean = ConstrainedPosteriorGeometry::with_moments(
                    constraints.clone(),
                    array![0.0, 1.0],
                    center,
                    Some(correction),
                )
                .posterior_mean()
                .expect("a mean");
                assert!(sign * mean[0] >= 0.0, "step {step}, sign {sign}: {:e}", mean[0]);
            }
            assert!(rounded > 0, "sign {sign}: no centre rounds past the bound");
        }
    }

    fn equal_tailed_interval(
        covariance: &Array2<f64>,
        geometry: &ConstrainedPosteriorGeometry,
        contrast: &Array1<f64>,
        level: f64,
    ) -> Result<(f64, f64), String> {
        let law = ConstrainedProjectionLaw::new(covariance, geometry)?;
        Ok(law.equal_tailed_intervals(contrast.view().insert_axis(Axis(0)), level)?[0])
    }

    /// Independent reference: Simpson quadrature of `N(mean, variance)`
    /// restricted to `[0, ∞)`, with the density rescaled by its value at the
    /// truncation point so a deeply pinned centre does not underflow.
    fn quadrature_truncated_moments(mean: f64, variance: f64) -> (f64, f64) {
        let sd = variance.sqrt();
        let alpha = -mean / sd;
        let panels = 400_000usize;
        let upper = alpha + 60.0;
        let step = (upper - alpha) / panels as f64;
        let mut mass = 0.0f64;
        let mut first = 0.0f64;
        let mut second = 0.0f64;
        for index in 0..=panels {
            let z = alpha + step * index as f64;
            let simpson = if index == 0 || index == panels {
                1.0
            } else if index % 2 == 1 {
                4.0
            } else {
                2.0
            };
            let density = (-(z * z - alpha * alpha) / 2.0).exp();
            mass += simpson * density;
            first += simpson * density * z;
            second += simpson * density * z * z;
        }
        let m1 = first / mass;
        let m2 = second / mass;
        (mean + sd * m1, variance * (m2 - m1 * m1))
    }

    /// The scalar closed form against the textbook truncated-normal moments at
    /// the three regimes the estimand argument turns on.
    #[test]
    fn scalar_truncated_moments_match_the_closed_form_at_every_regime() {
        // Mode exactly on the bound: half-normal, variance (1 - 2/pi) sigma^2.
        let (mean, variance) = scalar_truncated_moments(0.0, 1.0, f64::INFINITY).expect("half normal");
        let expected_mean = (2.0 / std::f64::consts::PI).sqrt();
        assert!(
            (mean[0] - expected_mean).abs() < 1e-12,
            "half-normal mean {} vs {expected_mean}",
            mean[0]
        );
        let expected_variance = 1.0 - 2.0 / std::f64::consts::PI;
        assert!(
            (variance[[0, 0]] - expected_variance).abs() < 1e-12,
            "half-normal variance {} vs {expected_variance}",
            variance[[0, 0]]
        );
        assert!(
            variance[[0, 0]] > 0.36 && variance[[0, 0]] < 0.37,
            "a coefficient whose mode sits exactly on its bound keeps a THIRD of its \
             unconstrained variance, not zero: got {}",
            variance[[0, 0]]
        );

        // Strongly pinned: checked against an INDEPENDENT quadrature of the
        // truncated density rather than against an asymptotic, because the
        // leading `sigma^2/alpha^2` term carries an O(alpha^-4) deficit that a
        // tolerance would have to absorb.
        for center in [-2.0, -4.0, -8.0] {
            let (deep_mean, deep) = scalar_truncated_moments(center, 1.0, f64::INFINITY).expect("deep tail");
            let (reference_mean, reference_variance) = quadrature_truncated_moments(center, 1.0);
            assert!(
                (deep_mean[0] - reference_mean).abs() < 1e-9 * reference_mean.abs().max(1.0),
                "closed-form mean {} vs quadrature {reference_mean} at centre {center}",
                deep_mean[0]
            );
            assert!(
                (deep[[0, 0]] / reference_variance - 1.0).abs() < 1e-8,
                "closed-form variance {} vs quadrature {reference_variance} at centre {center}",
                deep[[0, 0]]
            );
            assert!(
                deep[[0, 0]] > 0.0,
                "a finite multiplier never gives zero variance, got {} at centre {center}",
                deep[[0, 0]]
            );
        }
        // Deeper, against the asymptotic series, whose next terms are below rounding. The
        // closed form in the inverse Mills ratio has no correct digit left at 1e4.
        for depth in [1e3, 1e4, 1e5, 1e6] {
            for upper in [1.0, f64::INFINITY] {
                let (mean, variance) =
                    scalar_truncated_moments(-depth, 1.0, upper).expect("deep wall");
                let square = depth.powi(-2);
                let relative_mean = mean[0] * depth / (1.0 - 2.0 * square + 10.0 * square * square);
                let relative_variance = variance[[0, 0]] * depth * depth
                    / (1.0 - 6.0 * square + 50.0 * square * square);
                assert!(
                    (relative_mean - 1.0).abs() < 1e-11 && (relative_variance - 1.0).abs() < 1e-11,
                    "depth {depth:e}, upper {upper}: {relative_mean} and {relative_variance}"
                );
            }
        }

        // Constraint far away: the moments relax back to the untruncated ones,
        // but only to the order of the tail mass the constraint still removes —
        // a bound five standard deviations below the centre still moves the mean
        // by `sd·φ(5)/Φ(5) ≈ 3e-6`, which is exactly the smooth dependence on
        // slack that makes a tightness predicate unnecessary.
        let (far_mean, far_variance) = scalar_truncated_moments(10.0, 4.0, f64::INFINITY).expect("inactive");
        let (reference_mean, reference_variance) = quadrature_truncated_moments(10.0, 4.0);
        assert!(
            (far_mean[0] - reference_mean).abs() < 1e-9,
            "inactive-bound mean {} vs quadrature {reference_mean}",
            far_mean[0]
        );
        assert!(
            (far_variance[[0, 0]] - reference_variance).abs() < 1e-9,
            "inactive-bound variance {} vs quadrature {reference_variance}",
            far_variance[[0, 0]]
        );
        assert!(
            (far_mean[0] - 10.0).abs() < 1e-5 && far_mean[0] > 10.0,
            "a bound five sd away moves the mean by the tail mass and no more, got {}",
            far_mean[0]
        );
        assert!(
            (far_variance[[0, 0]] - 4.0).abs() < 1e-4 && far_variance[[0, 0]] < 4.0,
            "a bound five sd away shrinks the variance by the tail mass and no more, got {}",
            far_variance[[0, 0]]
        );
    }

    #[test]
    fn equal_tailed_projection_interval_is_asymmetric_for_a_half_normal() {
        let covariance = array![[1.0]];
        let center = array![0.0];
        let constraints =
            LinearInequalityConstraints::new(array![[1.0]], array![0.0]).expect("constraint");
        let correction =
            constrained_posterior_correction_from_covariance(&covariance, &center, &constraints)
                .expect("correction")
                .expect("active half-space");
        let geometry = ConstrainedPosteriorGeometry {
            constraints,
            mode: array![0.0],
            unconstrained_center: Some(center),
            correction: Some(correction),
            moment_status: ConstrainedPosteriorMomentStatus::Available,
            mode_log_likelihood: None,
            coefficient_unit: 1.0,
        };
        let (lower, upper) = equal_tailed_interval(
            &covariance,
            &geometry,
            &array![1.0],
            0.95,
        )
        .expect("equal-tailed interval");

        // For Z | Z>=0, F(z)=2 Phi(z)-1. The equal-tailed endpoints are
        // Phi^-1((1+p)/2), p in {0.025, 0.975}.
        let expected_lower = standard_normal_quantile(0.5125).expect("lower quantile");
        let expected_upper = standard_normal_quantile(0.9875).expect("upper quantile");
        assert!(
            (lower - expected_lower).abs() < 2e-3,
            "half-normal lower endpoint {lower} vs {expected_lower}"
        );
        assert!(
            (upper - expected_upper).abs() < 2e-3,
            "half-normal upper endpoint {upper} vs {expected_upper}"
        );
        let posterior_mean = (2.0 / std::f64::consts::PI).sqrt();
        assert!(
            (posterior_mean - lower) < (upper - posterior_mean),
            "the exact skew interval must not collapse back to mean +/- z*sd"
        );
    }

    #[test]
    fn equal_tailed_projection_sweep_has_exact_mass_and_repairs_the_short_symmetric_band() {
        let covariance = array![[1.0]];
        let constraints =
            LinearInequalityConstraints::new(array![[1.0]], array![0.0]).expect("constraint");
        let alpha = 0.025;
        let ambient_width =
            2.0 * standard_normal_quantile(1.0 - alpha).expect("ambient quantile");
        let mut saw_repaired_short_symmetric_band = false;

        for center_value in [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0] {
            let center = array![center_value];
            let correction = constrained_posterior_correction_from_covariance(
                &covariance,
                &center,
                &constraints,
            )
            .expect("correction")
            .expect("finite lower truncation");
            let posterior_variance =
                1.0 - correction.removed_variance_diagonal()[0];
            let geometry = ConstrainedPosteriorGeometry {
                constraints: constraints.clone(),
                mode: array![center_value.max(0.0)],
                unconstrained_center: Some(center),
                correction: Some(correction),
                moment_status: ConstrainedPosteriorMomentStatus::Available,
                mode_log_likelihood: None,
                coefficient_unit: 1.0,
            };
            let (lower, upper) = equal_tailed_interval(
                &covariance,
                &geometry,
                &array![1.0],
                0.95,
            )
            .expect("equal-tailed interval");

            let mass_below_bound = normal_cdf(-center_value);
            let retained_mass = 1.0 - mass_below_bound;
            let truncated_cdf = |value: f64| {
                (normal_cdf(value - center_value) - mass_below_bound) / retained_mass
            };
            assert!(
                (truncated_cdf(lower) - alpha).abs() < 2e-8
                    && (truncated_cdf(upper) - (1.0 - alpha)).abs() < 2e-8,
                "centre {center_value}: endpoints [{lower}, {upper}] do not enclose exact \
                 posterior mass 0.95"
            );
            assert!(
                lower >= 0.0,
                "centre {center_value}: lower endpoint {lower} escaped the saved cone"
            );
            assert!(
                upper - lower <= ambient_width + 1e-10,
                "centre {center_value}: truncation widened [{lower}, {upper}] beyond the \
                 ambient Gaussian interval"
            );

            if center_value == 3.0 {
                let symmetric_width = 2.0
                    * standard_normal_quantile(1.0 - alpha).expect("symmetric quantile")
                    * posterior_variance.sqrt();
                assert!(
                    upper - lower > symmetric_width,
                    "the exact 3-SE interval must repair the moment-matched symmetric interval's \
                     short, under-covering band: exact width {}, symmetric width {symmetric_width}",
                    upper - lower
                );
                saw_repaired_short_symmetric_band = true;
            }
        }

        assert!(
            saw_repaired_short_symmetric_band,
            "the sweep must include its 3-SE regression cell"
        );
    }

    /// Prediction reads many contrasts of one law: the batched intervals must
    /// be the single-contrast intervals exactly, and both must carry the
    /// posterior mass an independent sampler of the truncated law puts there.
    ///
    /// Two monotone-difference walls are both active, so the retained face is
    /// two-dimensional and neither the scalar closed form nor a Gaussian
    /// shortcut applies. The contrasts cover both batched paths: coordinates and
    /// a generic mix keep a tangent residual (the node mixture `Σ w_i N(m_i, s²)`),
    /// and a wall normal is carried entirely by the face (the step law of the
    /// nodes themselves).
    #[test]
    fn batched_projection_intervals_match_single_rows_and_rejection_sampling() {
        use rand::SeedableRng;
        use rand::rngs::StdRng;
        use rand_distr::{Distribution, StandardNormal};

        let covariance = array![[1.0, 0.3, 0.1], [0.3, 1.0, 0.2], [0.1, 0.2, 1.0]];
        let center = array![0.0, -0.2, 0.1];
        let constraints = LinearInequalityConstraints::new(
            array![[-1.0, 1.0, 0.0], [0.0, -1.0, 1.0]],
            array![0.0, 0.0],
        )
        .expect("monotone difference walls");
        let correction =
            constrained_posterior_correction_from_covariance(&covariance, &center, &constraints)
                .expect("correction")
                .expect("active walls");
        assert_eq!(
            correction.rows.len(),
            2,
            "both walls must be retained for a two-dimensional face"
        );
        let geometry = ConstrainedPosteriorGeometry {
            constraints: constraints.clone(),
            mode: array![-0.05, -0.05, 0.1],
            unconstrained_center: Some(center.clone()),
            correction: Some(correction),
            moment_status: ConstrainedPosteriorMomentStatus::Available,
            mode_log_likelihood: None,
            coefficient_unit: 1.0,
        };
        let contrasts = array![
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.5, -0.3, 0.8],
            [-1.0, 1.0, 0.0],
        ];
        let level = 0.95;
        let law = ConstrainedProjectionLaw::new(&covariance, &geometry).expect("projection law");
        let batched = law
            .equal_tailed_intervals(contrasts.view(), level)
            .expect("batched intervals");

        let mut factor = Array2::<f64>::zeros((3, 3));
        for i in 0..3 {
            for j in 0..=i {
                let partial = covariance[[i, j]]
                    - (0..j).map(|k| factor[[i, k]] * factor[[j, k]]).sum::<f64>();
                factor[[i, j]] = if i == j { partial.sqrt() } else { partial / factor[[j, j]] };
            }
        }
        let mut rng = StdRng::seed_from_u64(20_260_919);
        let mut accepted: Vec<Array1<f64>> = Vec::new();
        while accepted.len() < 400_000 {
            let z = Array1::from_shape_simple_fn(3, || StandardNormal.sample(&mut rng));
            let draw = &center + &factor.dot(&z);
            if constraints.a.dot(&draw).iter().zip(constraints.b.iter()).all(|(v, b)| v >= b) {
                accepted.push(draw);
            }
        }

        for (row, contrast) in contrasts.outer_iter().enumerate() {
            let single = equal_tailed_interval(
                &covariance,
                &geometry,
                &contrast.to_owned(),
                level,
            )
            .expect("single-row interval");
            assert_eq!(
                batched[row], single,
                "row {row}: the batched interval must be the single-row interval exactly"
            );
            let (lower, upper) = batched[row];
            let mut projections: Vec<f64> =
                accepted.iter().map(|draw| contrast.dot(draw)).collect();
            projections.sort_unstable_by(f64::total_cmp);
            let below = |value: f64| {
                projections.partition_point(|&projection| projection < value) as f64
                    / projections.len() as f64
            };
            // Binomial sampling error of a tail fraction near 0.025 over 4e5
            // draws is 2.5e-4; five of those bound the check.
            for (endpoint, probability) in [(lower, 0.025), (upper, 0.975)] {
                assert!(
                    (below(endpoint) - probability).abs() < 1.25e-3,
                    "row {row}: endpoint {endpoint} carries sampled mass {} below it, not \
                     {probability}",
                    below(endpoint)
                );
            }
        }
    }

    /// A constraint row whose normal is nearly a combination of the accepted
    /// ones must be dropped — and the reason matters. It is not dropped because
    /// it is undetectable: its pivot sits two hundred times above the bare
    /// `ε·diagonal` limit at which an exactly dependent row stops being
    /// distinguishable. It is dropped because retaining it reports a lift
    /// `G = Σ Aᵀ W⁻¹` whose error exceeds the accuracy this module certifies its
    /// own moments to, and a wrong lift is worse than a missing row that imposes
    /// nothing the retained one does not already impose.
    ///
    /// Both arms are asserted so the gate discriminates: a filter that never
    /// drops fails the near-degenerate arm, one that always drops fails the
    /// resolvable arm.
    #[test]
    fn a_constraint_row_below_the_lift_accuracy_floor_is_dropped_though_detectable() {
        let identity = Array2::<f64>::eye(4);
        let center = Array1::<f64>::zeros(4);

        let mut resolvable = Array2::<f64>::zeros((3, 4));
        resolvable[[0, 0]] = 1.0;
        resolvable[[1, 1]] = 1.0;
        resolvable[[2, 2]] = 1.0;
        let constraints = LinearInequalityConstraints::new(resolvable, Array1::<f64>::zeros(3))
            .expect("orthogonal constraint rows");
        let correction =
            constrained_posterior_correction_from_covariance(&identity, &center, &constraints)
                .expect("orthogonal face")
                .expect("an active face at zero slack");
        assert_eq!(
            correction.rows,
            vec![0, 1, 2],
            "three mutually independent constraint normals must all be retained"
        );

        // Row 1 is row 0 rotated by `sine` in the `Σ` metric, so its pivot is
        // exactly `sine²` against a diagonal of `1 + sine²`.
        let sine = 3.0e-7;
        let pivot = sine * sine;
        let diagonal = 1.0 + pivot;
        let detectability_limit = 2.0 * f64::EPSILON * diagonal;
        assert!(
            pivot > detectability_limit,
            "the fixture must be DETECTABLE, or the drop below proves nothing: pivot \
             {pivot:e} against the bare rank limit {detectability_limit:e}"
        );
        assert!(
            pivot < detectability_limit / ORTHANT_MOMENT_RELATIVE_TOLERANCE,
            "the fixture must sit below the accuracy the first pass demands"
        );

        let mut degenerate = Array2::<f64>::zeros((3, 4));
        degenerate[[0, 0]] = 1.0;
        degenerate[[1, 0]] = 1.0;
        degenerate[[1, 1]] = sine;
        degenerate[[2, 2]] = 1.0;
        let constraints = LinearInequalityConstraints::new(degenerate, Array1::<f64>::zeros(3))
            .expect("near-parallel constraint rows");
        let correction =
            constrained_posterior_correction_from_covariance(&identity, &center, &constraints)
                .expect("near-degenerate face")
                .expect("an active face at zero slack");
        assert_eq!(
            correction.rows,
            vec![0, 2],
            "the near-parallel row must be dropped: retaining it reports a lift whose own \
             defining identity A·G = I fails by more than the certified accuracy"
        );
    }

    /// The retention floor is necessary and NOT sufficient, so the assembled
    /// face has to be checked and the floor raised until it delivers. Because
    /// the filter walks candidates in slack order rather than in pivot order —
    /// a statistical choice, since two near-parallel rows with different offsets
    /// are not the same constraint and the tighter one dominates — its per-row
    /// pivots do not reveal the assembled face's conditioning. Every pivot can
    /// clear the floor while the face as a whole does not.
    ///
    /// A Vandermonde face in clustered nodes is the sharp case: seven rows whose
    /// effective rank is five, all within reach of a draw so nothing is
    /// dropped for statistical reasons. Measured `max|A G − I|` on the face this
    /// fixture produces:
    ///
    /// * bare detectability floor, no check — `3.26e-1`, 326× the accuracy this
    ///   module reports its moments to;
    /// * one pass at the derived floor — `1.21e-1`, still 121× over;
    /// * the floor raised by the amount it missed by — `3.53e-5`, inside, in two
    ///   passes.
    ///
    /// So this gate fails on the shipped filter, fails on a single-pass floor
    /// change, and passes only when the realized lift governs the retained face.
    #[test]
    fn the_retained_face_satisfies_the_identity_that_defines_its_lift() {
        const ROWS: usize = 7;
        const DIMENSION: usize = 8;
        const DEGREE: usize = 5;
        const SPACING: f64 = 1.0e-2;

        let mut a = Array2::<f64>::zeros((ROWS, DIMENSION));
        for row in 0..ROWS {
            let node = row as f64 * SPACING;
            for power in 0..DEGREE {
                a[[row, power]] = node.powi(power as i32);
            }
        }
        let constraints = LinearInequalityConstraints::new(a.clone(), Array1::<f64>::zeros(ROWS))
            .expect("clustered Vandermonde rows");

        // Place the centre so every row sits at ~3 standardized units of slack:
        // within reach of a draw, so each row is a genuine candidate and nothing is
        // dropped for being statistically irrelevant, while the truncation itself is
        // small — which keeps this gate a statement about the lift rather than about
        // the cubature.
        let covariance = Array2::<f64>::eye(DIMENSION);
        let mut center = Array1::<f64>::zeros(DIMENSION);
        center[0] = 3.0;
        let sigma_at = covariance.dot(&constraints.a.t());
        let candidates = constraint_face_candidates(sigma_at.view(), &center, &constraints)
            .expect("candidate rows");
        assert_eq!(reached(&candidates), ROWS, "every row must be within reach");

        let correction =
            constrained_posterior_correction_from_covariance(&covariance, &center, &constraints)
                .expect("clustered Vandermonde face")
                .expect("a face within reach");

        assert!(
            correction.rows.len() < ROWS,
            "the fixture must exercise the filter: all {ROWS} rows were retained"
        );
        assert!(
            correction.rows.len() >= 2,
            "the face must not collapse to a single row, or the identity below is vacuous: \
             retained {:?}",
            correction.rows
        );

        let mut departure = 0.0_f64;
        for (i, &row_index) in correction.rows.iter().enumerate() {
            for j in 0..correction.rows.len() {
                let entry = a.row(row_index).dot(&correction.lift.column(j));
                let target = if i == j { 1.0 } else { 0.0 };
                departure = departure.max((entry - target).abs());
            }
        }
        assert!(
            departure <= ORTHANT_MOMENT_RELATIVE_TOLERANCE,
            "the reported lift must satisfy A·G = I, the identity it is defined by, to the \
             accuracy this module certifies its moments to: max|A G - I| = {departure:e} on \
             the retained rows {:?}",
            correction.rows
        );
    }

    /// The retained-face walk and its oracle, sharing one face assembler.
    ///
    /// `excluded` is the set of constraint-row indices held out of the greedy
    /// walk. Returns the retained rows and whether their lift satisfies the
    /// identity that defines it, or `None` when the exclusion leaves no face.
    fn face_at_exclusion(
        candidates: &[(usize, f64, Array1<f64>)],
        constraints: &LinearInequalityConstraints,
        excluded: &[usize],
    ) -> Option<(Vec<usize>, bool)> {
        let face = assemble_retained_face(candidates, constraints, excluded)?;
        let lift = cholesky_solve_right(&face.factor, &face.sigma_at).expect("lift solve");
        let departure =
            lift_identity_departure(&lift, constraints, &face.rows).expect("identity departure");
        Some((face.rows, departure <= ORTHANT_MOMENT_RELATIVE_TOLERANCE))
    }

    /// #2714: the walk must return the LARGEST admissible face.
    ///
    /// The oracle here is brute force over EVERY exclusion set, which is the
    /// full family the walk searches (128 of them at `ROWS = 7`).
    /// Both sides use the SAME `constraint_face_candidates` /
    /// `assemble_retained_face`, so this compares search strategies over one
    /// face family rather than two implementations of the face.
    #[test]
    fn the_walk_returns_the_largest_admissible_face_2714() {
        const ROWS: usize = 7;
        const DIMENSION: usize = 8;
        const DEGREE: usize = 5;
        const SPACING: f64 = 1.0e-2;

        let mut a = Array2::<f64>::zeros((ROWS, DIMENSION));
        for row in 0..ROWS {
            let node = row as f64 * SPACING;
            for power in 0..DEGREE {
                a[[row, power]] = node.powi(power as i32);
            }
        }
        let constraints = LinearInequalityConstraints::new(a.clone(), Array1::<f64>::zeros(ROWS))
            .expect("clustered Vandermonde rows");
        let covariance = Array2::<f64>::eye(DIMENSION);
        let mut center = Array1::<f64>::zeros(DIMENSION);
        center[0] = 3.0;

        let correction =
            constrained_posterior_correction_from_covariance(&covariance, &center, &constraints)
                .expect("clustered Vandermonde face")
                .expect("a face within reach");

        let sigma_at = covariance.dot(&constraints.a.t());
        let candidates = constraint_face_candidates(sigma_at.view(), &center, &constraints)
            .expect("candidate rows");
        let candidate_rows: Vec<usize> = candidates.iter().map(|(row, _, _)| *row).collect();

        let mut admissible_faces: Vec<Vec<usize>> = Vec::new();
        let mut distinct_faces: Vec<Vec<usize>> = Vec::new();
        for mask in 0..(1u32 << candidate_rows.len()) {
            let excluded: Vec<usize> = candidate_rows
                .iter()
                .enumerate()
                .filter(|(position, _)| mask & (1 << position) != 0)
                .map(|(_, row)| *row)
                .collect();
            let Some((rows, admissible)) =
                face_at_exclusion(&candidates, &constraints, &excluded)
            else {
                continue;
            };
            if !distinct_faces.contains(&rows) {
                distinct_faces.push(rows.clone());
            }
            if admissible && !admissible_faces.contains(&rows) {
                admissible_faces.push(rows);
            }
        }
        let largest = admissible_faces
            .iter()
            .map(Vec::len)
            .max()
            .expect("some exclusion set must yield a face satisfying its own identity");

        // Non-vacuity: the fixture has to make the walk WORK. If the unexcluded
        // face were already admissible, or if only one face existed, this test
        // would pass on a walk that never ran.
        assert!(
            distinct_faces.len() >= 3,
            "#2714: the exclusion sweep saw only {} distinct face(s), so the fixture does not \
             exercise a walk: {distinct_faces:?}",
            distinct_faces.len()
        );
        let (unexcluded, unexcluded_admissible) =
            face_at_exclusion(&candidates, &constraints, &[])
                .expect("the unexcluded face");
        assert!(
            !unexcluded_admissible,
            "#2714: the unexcluded face {unexcluded:?} already satisfies its own lift identity, \
             so the walk is not exercised"
        );
        assert!(
            unexcluded.len() > largest,
            "#2714: the unexcluded face {unexcluded:?} is no larger than the {largest}-row \
             answer, so nothing had to be dropped"
        );

        // The walk's face must BE one of the admissible faces — this is what
        // says it returned a face it can actually lift — and it must be one of
        // the largest, which is what says it stopped dropping as soon as it
        // could. Asserting membership plus size rather than equality with one
        // enumerated face is deliberate: several distinct faces reach the
        // maximum, so an equality would be pinning the oracle's enumeration
        // order, not a property of the walk.
        assert!(
            admissible_faces.contains(&correction.rows),
            "#2714: the walk returned {:?}, which is not among the {} faces whose lift satisfies \
             its own identity: {admissible_faces:?}",
            correction.rows,
            admissible_faces.len()
        );
        assert_eq!(
            correction.rows.len(),
            largest,
            "#2714: the walk returned the {}-row face {:?} where an admissible face of {largest} \
             rows exists. Dropping the least independent accepted row is the step that reaches \
             the largest one; stepping a retention floor cannot, because the floor is a proxy \
             for the face and the proxy is not injective.",
            correction.rows.len(),
            correction.rows
        );
        // And among the largest, the one the SLACK ordering asks for: the walk
        // opens on the tightest candidate row and only ever drops rows that are
        // nearly dependent on rows already accepted, so the binding wall cannot
        // be the row that leaves. An enumeration over exclusion sets has no
        // such preference — on this fixture it also reaches a maximum-size face
        // that drops the tightest row — so this is the assertion that separates
        // the walk from "any largest face".
        assert_eq!(
            correction.rows.first(),
            candidate_rows.first(),
            "#2714: the walk returned {:?}, which does not retain the tightest candidate row \
             {:?}. The slack ordering is the reason a dropped row imposes no constraint the \
             retained ones do not; dropping the binding wall would relax the posterior by a \
             multiple of its own standard deviation.",
            correction.rows,
            candidate_rows.first()
        );
    }

    /// The production entry point on the geometry #2714's witness actually has:
    /// far MORE constraint rows than the coefficient block has columns, so
    /// `W = A Σ Aᵀ` is structurally rank-deficient and the retention walk is the
    /// only thing between the fit and a face it can lift.
    ///
    /// A shape-constrained survival fit imposes its monotonicity guard at every
    /// observed exit time — one constraint row per data row, on a time block of
    /// a few coefficients — and the rows are near-collinear because adjacent
    /// times give near-identical derivative-basis rows. This fixture is that
    /// shape with the data removed: 40 Vandermonde rows at closely spaced nodes
    /// on 5 columns, identity covariance, every row within reach of a draw.
    /// Nothing here is a recorded spectrum; the geometry is written down and the
    /// numbers follow from it.
    ///
    /// The old retention ladder PANICS on this input. Its step
    /// `d ← max_r (k+1)·ε·diagonal_r/pivot_r` retains the row it was aimed at
    /// on pass 26, rebuilds a bit-identical face, recomputes the same step, and
    /// trips `assert!(next < demanded_accuracy)` — which is why this test's
    /// primary assertion is that the call RETURNS. `constrained_posterior_correction`
    /// is reached from the terminal geometry of every constrained fit, so a
    /// panic there is a panic in a library, on data.
    #[test]
    fn a_rank_deficient_constraint_system_still_yields_a_liftable_face_2714() {
        const ROWS: usize = 40;
        const DIMENSION: usize = 5;
        const SPACING: f64 = 2.0e-2;

        let mut a = Array2::<f64>::zeros((ROWS, DIMENSION));
        for row in 0..ROWS {
            let node = row as f64 * SPACING;
            for power in 0..DIMENSION {
                a[[row, power]] = node.powi(power as i32);
            }
        }
        let constraints = LinearInequalityConstraints::new(a, Array1::<f64>::zeros(ROWS))
            .expect("clustered Vandermonde rows");
        let covariance = Array2::<f64>::eye(DIMENSION);
        // Every row's value at the centre is its constant term, so every row
        // sits one unit above its wall in unscaled units, less than one of its
        // own standard deviations: all 40 are candidates, against 5 columns.
        let mut center = Array1::<f64>::zeros(DIMENSION);
        center[0] = 1.0;

        let sigma_at = covariance.dot(&constraints.a.t());
        let candidates = constraint_face_candidates(sigma_at.view(), &center, &constraints)
            .expect("candidate rows");
        assert!(
            candidates.len() > DIMENSION,
            "#2714: the fixture must be rank-deficient to exercise the walk, and it offers only \
             {} candidate row(s) against {DIMENSION} columns",
            candidates.len()
        );
        let (unexcluded, unexcluded_admissible) =
            face_at_exclusion(&candidates, &constraints, &[])
                .expect("the unexcluded face");
        assert!(
            !unexcluded_admissible,
            "#2714: the unexcluded face {unexcluded:?} already satisfies its own lift identity, \
             so the walk never runs and this fixture asserts nothing"
        );

        let correction =
            constrained_posterior_correction_from_covariance(&covariance, &center, &constraints)
                .expect("a rank-deficient constraint system must still produce a face")
                .expect("a face within reach");

        // The face it settled on has to satisfy the identity that DEFINES the
        // lift, recomputed here from the returned `lift` rather than from the
        // walk's own bookkeeping.
        let departure = lift_identity_departure(&correction.lift, &constraints, &correction.rows)
            .expect("identity departure of the returned lift");
        assert!(
            departure <= ORTHANT_MOMENT_RELATIVE_TOLERANCE,
            "#2714: the returned {}-row face {:?} misses the identity that defines its lift by \
             {departure:.6e}, above {ORTHANT_MOMENT_RELATIVE_TOLERANCE:.1e}",
            correction.rows.len(),
            correction.rows
        );
        assert!(
            correction.rows.len() < unexcluded.len(),
            "#2714: the walk returned {:?}, which is not smaller than the inadmissible \
             unexcluded face {unexcluded:?} — so it accepted a face it had already rejected",
            correction.rows
        );
        assert_eq!(
            correction.rows.first(),
            candidates.first().map(|(row, _, _)| row),
            "#2714: the walk dropped the tightest candidate row"
        );
    }

    /// A row close to the truncated mean enters although it is far from the centre: forty
    /// independent bounds move the mean of their sum by five standard deviations.
    #[test]
    fn a_row_the_law_moves_towards_is_taken_up() {
        const BOUNDS: usize = 40;
        let sum = Array2::from_elem((1, BOUNDS), -1.0);
        let rows = ndarray::concatenate![Axis(0), Array2::<f64>::eye(BOUNDS), sum];
        let mut bounds = Array1::<f64>::zeros(BOUNDS + 1);
        // The half-normal sum has mean `40·√(2/π) = 31.9` and standard deviation `3.8`.
        bounds[BOUNDS] = -36.0;
        let constraints = LinearInequalityConstraints::new(rows, bounds).expect("rows");
        let center = Array1::<f64>::zeros(BOUNDS);
        let covariance = Array2::<f64>::eye(BOUNDS);
        let sigma_at = covariance.dot(&constraints.a.t());
        let candidates = constraint_face_candidates(sigma_at.view(), &center, &constraints)
            .expect("candidate rows");
        assert_eq!(reached(&candidates), BOUNDS, "5.7 deviations from the centre");
        let taken = std::cell::Cell::new(0);
        let correction = within_reach(candidates, |near, others| {
            taken.set(near.len());
            let rows: Vec<usize> = near.iter().map(|(row, _, _)| *row).take(BOUNDS).collect();
            let correction = ConstrainedPosteriorCorrection {
                lift: Array2::eye(BOUNDS),
                removed_normal_variance: Array2::zeros((BOUNDS, BOUNDS)),
                normal_mean_shift: Array1::from_elem(BOUNDS, (2.0 / std::f64::consts::PI).sqrt()),
                rows,
                walls: ceilings(&[f64::INFINITY; BOUNDS]),
            };
            let mean = correction.posterior_mean(&center);
            standardize_slack(others, &mean, &constraints)?;
            Ok(Some(correction))
        });
        assert!(correction.expect("the walk ends").is_some());
        assert_eq!(taken.get(), BOUNDS + 1);
    }

    /// Forty slabs over five columns: whatever leaves the face keeps both its sides in the law
    /// (#2714, #2523).
    #[test]
    fn every_slab_of_a_rank_deficient_system_holds_the_mean() {
        const NODES: usize = 40;
        const DIMENSION: usize = 5;
        const SPACING: f64 = 2.0e-2;
        // The far wall, in the same units as the near one. Every row's value at
        // the centre is `1`, so `3` leaves a two-unit-wide feasible slab in
        // every constraint-normal direction — wide enough that the region is
        // not near-empty and narrow enough that a draw reaches the far wall.
        const FAR_WALL: f64 = 3.0;

        let mut a = Array2::<f64>::zeros((2 * NODES, DIMENSION));
        let mut b = Array1::<f64>::zeros(2 * NODES);
        for node in 0..NODES {
            let position = node as f64 * SPACING;
            for power in 0..DIMENSION {
                let entry = position.powi(power as i32);
                a[[node, power]] = entry;
                a[[NODES + node, power]] = -entry;
            }
            b[node] = 0.0;
            b[NODES + node] = -FAR_WALL;
        }
        let constraints =
            LinearInequalityConstraints::new(a, b).expect("two-sided Vandermonde slabs");
        let covariance = Array2::<f64>::eye(DIMENSION);
        let mut center = Array1::<f64>::zeros(DIMENSION);
        center[0] = 1.0;

        let correction =
            constrained_posterior_correction_from_covariance(&covariance, &center, &constraints)
                .expect("a two-sided rank-deficient system must still produce a face")
                .expect("a face within reach");
        assert!(correction.walls.b.len() >= NODES, "both sides of the slabs: {:?}", correction.walls.b);
        let mean = correction.posterior_mean(&center);
        for (row, slack) in (constraints.a.dot(&mean) - &constraints.b).iter().enumerate() {
            assert!(*slack > 0.0, "row {row} is {slack} below its wall at {mean}");
        }
    }

    /// Upper limits on coordinates that are non-negative anyway, as walls; `∞` is none.
    pub(super) fn ceilings(upper: &[f64]) -> LinearInequalityConstraints {
        let finite: Vec<usize> = (0..upper.len()).filter(|&k| upper[k].is_finite()).collect();
        LinearInequalityConstraints {
            a: Array2::from_shape_fn((finite.len(), upper.len()), |(wall, k)| {
                if finite[wall] == k { -1.0 } else { 0.0 }
            }),
            b: finite.iter().map(|&k| -upper[k]).collect(),
        }
    }

    /// How often each rank falls on each cell when a `side × side` table is filled in every
    /// order that increases along rows and columns.
    fn count_rankings(
        side: usize,
        filled: &mut Vec<usize>,
        placed: &mut Vec<usize>,
        counts: &mut Array2<f64>,
    ) {
        if placed.len() == side * side {
            for (rank, &cell) in placed.iter().enumerate() {
                counts[[cell, rank]] += 1.0;
            }
        }
        for row in 0..side {
            if filled[row] < side && (row == 0 || filled[row - 1] > filled[row]) {
                placed.push(row * side + filled[row]);
                filled[row] += 1;
                count_rankings(side, filled, placed, counts);
                filled[row] -= 1;
                placed.pop();
            }
        }
    }

    /// A surface that rises both ways has `2k(k − 1)` rows over `k² − 1` directions, and they all
    /// meet where it is flat. Independent standard normal coefficients conditioned on them are
    /// `k²` ranked draws in one of the orders the rows allow, each as likely as the others, so
    /// the moments follow from those of the order statistics.
    #[test]
    fn a_corner_with_more_rows_than_directions_has_the_law_of_ranked_draws() {
        for side in [2, 3, 4] {
            let cells = side * side;
            let mut pairs = Vec::new();
            for cell in 0..cells {
                if cell % side + 1 < side {
                    pairs.push((cell + 1, cell));
                }
                if cell + side < cells {
                    pairs.push((cell + side, cell));
                }
            }
            let a = Array2::from_shape_fn((pairs.len(), cells), |(row, cell)| {
                f64::from(u8::from(pairs[row].0 == cell)) - f64::from(u8::from(pairs[row].1 == cell))
            });
            let constraints = LinearInequalityConstraints::new(a, Array1::zeros(pairs.len()))
                .expect("a rising surface");
            let covariance = Array2::<f64>::eye(cells);
            let center = Array1::<f64>::zeros(cells);
            let correction =
                constrained_posterior_correction_from_covariance(&covariance, &center, &constraints)
                    .expect("the moments of the corner")
                    .expect("binding rows");
            assert_eq!(correction.rows.len(), cells - 1);
            assert_eq!(correction.walls.b.len(), pairs.len() + 1 - cells);

            let mut counts = Array2::<f64>::zeros((cells, cells));
            count_rankings(side, &mut vec![0; side], &mut Vec::new(), &mut counts);
            let orders = counts.row(0).sum();
            // Order statistics of `cells` draws, by the trapezoid rule.
            let mut moments = Array2::<f64>::zeros((cells, 3));
            for step in -900..=900 {
                let x = f64::from(step) * 0.01;
                for rank in 0..cells {
                    let density = normal_cdf(x).powi(rank as i32)
                        * normal_cdf(-x).powi((cells - 1 - rank) as i32)
                        * (-0.5 * x * x).exp();
                    for power in 0..3 {
                        moments[[rank, power]] += density * x.powi(power as i32);
                    }
                }
            }
            let mean = correction.posterior_mean(&center);
            let truncated = correction.apply_to_covariance(&covariance);
            for cell in 0..cells {
                let over_ranks = |power: usize| {
                    (0..cells)
                        .map(|rank| counts[[cell, rank]] / orders * moments[[rank, power]] / moments[[rank, 0]])
                        .sum::<f64>()
                };
                let (first, second) = (over_ranks(1), over_ranks(2));
                assert!(
                    (mean[cell] - first).abs() < 10.0 * ORTHANT_MOMENT_RELATIVE_TOLERANCE,
                    "side {side}, cell {cell}: mean {} against {first}",
                    mean[cell]
                );
                assert!(
                    (truncated[[cell, cell]] - (second - first * first)).abs()
                        < 10.0 * ORTHANT_MOMENT_RELATIVE_TOLERANCE,
                    "side {side}, cell {cell}: variance {} against {}",
                    truncated[[cell, cell]],
                    second - first * first
                );
            }
        }
    }

    /// The same surface fitted to steeply falling data. The mean has to rise both ways, which it
    /// did not when only independent rows were kept, and the cubature has to certify it.
    #[test]
    fn a_surface_against_its_data_keeps_a_mean_inside_every_row() {
        const SIDE: usize = 5;
        const CELLS: usize = SIDE * SIDE;
        let mut rows = Vec::new();
        for cell in 0..CELLS {
            for (inside, next) in [(cell % SIDE + 1 < SIDE, cell + 1), (cell + SIDE < CELLS, cell + SIDE)] {
                if inside {
                    let mut row = [0.0; CELLS];
                    row[next] = 1.0;
                    row[cell] = -1.0;
                    rows.push(row);
                }
            }
        }
        let a = Array2::from_shape_fn((rows.len(), CELLS), |(row, cell)| rows[row][cell]);
        let constraints = LinearInequalityConstraints::new(a, Array1::zeros(rows.len())).expect("rows");
        // Neighbours share half their spread, and the data fall by twelve deviations each way.
        let covariance = Array2::from_shape_fn((CELLS, CELLS), |(one, two)| {
            let apart = (one / SIDE).abs_diff(two / SIDE) + (one % SIDE).abs_diff(two % SIDE);
            0.5_f64.powi(apart as i32)
        });
        let center =
            Array1::from_shape_fn(CELLS, |cell| -3.0 * (cell / SIDE + cell % SIDE) as f64);
        let correction =
            constrained_posterior_correction_from_covariance(&covariance, &center, &constraints)
                .expect("the cubature certifies the corner")
                .expect("binding rows");
        let mean = correction.posterior_mean(&center);
        for (row, slack) in constraints.a.dot(&mean).iter().enumerate() {
            assert!(*slack > 0.0, "row {row} is {slack} at the mean");
        }
    }

    /// A row across two coordinates that cuts their corner off, against the density on a grid.
    #[test]
    fn a_wall_across_two_coordinates_cuts_the_corner_off() {
        let covariance = array![[1.0, 0.5], [0.5, 1.0]];
        let center = array![-0.3, 0.4];
        let constraints = LinearInequalityConstraints::new(
            array![[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
            array![0.0, 0.0, 1.5],
        )
        .expect("a cut corner");
        let correction =
            constrained_posterior_correction_from_covariance(&covariance, &center, &constraints)
                .expect("the moments of a cut corner")
                .expect("binding rows");
        let precision = array![[4.0, -2.0], [-2.0, 4.0]] / 3.0;
        let simpson = |k: usize, last: usize| match k {
            0 => 1.0,
            k if k == last => 1.0,
            k => 2.0 + 2.0 * (k % 2) as f64,
        };
        // Along each coordinate from its lowest feasible value; the first one's grid has a node
        // where that of the second bends.
        let (coarse, fine) = (600, 600);
        let mut sums = [0.0_f64; 6];
        for i in 0..=coarse {
            let x = 7.5 * i as f64 / coarse as f64;
            let from = (1.5 - x).max(0.0);
            for j in 0..=fine {
                let y = from + 8.0 * j as f64 / fine as f64;
                let away = array![x, y] - &center;
                let weight = simpson(i, coarse) * simpson(j, fine)
                    * (-0.5 * away.dot(&precision.dot(&away))).exp();
                for (sum, value) in sums.iter_mut().zip([1.0, x, y, x * x, x * y, y * y]) {
                    *sum += weight * value;
                }
            }
        }
        let [mass, x, y, xx, xy, yy] = sums;
        let (x, y) = (x / mass, y / mass);
        let mean = correction.posterior_mean(&center);
        let truncated = correction.apply_to_covariance(&covariance);
        for (name, got, want) in [
            ("first mean", mean[0], x),
            ("second mean", mean[1], y),
            ("first variance", truncated[[0, 0]], xx / mass - x * x),
            ("covariance", truncated[[0, 1]], xy / mass - x * y),
            ("second variance", truncated[[1, 1]], yy / mass - y * y),
        ] {
            assert!((got - want).abs() < 4e-3, "{name}: {got} against {want}");
        }
    }

    /// The cubature must reproduce the closed form when the orthant factorizes
    /// into independent coordinates, which is the only multivariate case with
    /// an exact answer to check against. The bound is the module's own
    /// certified accuracy, [`ORTHANT_MOMENT_RELATIVE_TOLERANCE`], measured on
    /// the pre-truncation scale — asserting tighter would assert something the
    /// algorithm does not promise.
    #[test]
    fn cubature_reproduces_independent_coordinates_within_its_certified_accuracy() {
        let mean = array![-0.5, 0.25, -1.5];
        let covariance = array![[2.0, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 1.0]];
        let (moment_mean, moment_covariance) =
            truncated_moments(&mean, &ceilings(&[f64::INFINITY; 3]), &covariance)
                .expect("independent orthant");
        for i in 0..3 {
            let (exact_mean, exact_variance) =
                scalar_truncated_moments(mean[i], covariance[[i, i]], f64::INFINITY).expect("scalar");
            let scale = covariance[[i, i]].sqrt();
            assert!(
                (moment_mean[i] - exact_mean[0]).abs()
                    < ORTHANT_MOMENT_RELATIVE_TOLERANCE * scale,
                "coordinate {i} mean {} vs exact {}",
                moment_mean[i],
                exact_mean[0]
            );
            assert!(
                (moment_covariance[[i, i]] - exact_variance[[0, 0]]).abs()
                    < ORTHANT_MOMENT_RELATIVE_TOLERANCE * covariance[[i, i]],
                "coordinate {i} variance {} vs exact {}",
                moment_covariance[[i, i]],
                exact_variance[[0, 0]]
            );
            for j in 0..3 {
                if i != j {
                    assert!(
                        moment_covariance[[i, j]].abs()
                            < ORTHANT_MOMENT_RELATIVE_TOLERANCE
                                * scale
                                * covariance[[j, j]].sqrt(),
                        "independent coordinates must stay uncorrelated under an orthant \
                         truncation, got {} at ({i},{j})",
                        moment_covariance[[i, j]]
                    );
                }
            }
        }
    }

    /// The whole point of the module: the correction lands strictly between the
    /// two answers the two fit paths ship today.
    #[test]
    fn correction_lands_strictly_between_full_space_and_active_face() {
        let covariance = array![[1.0, 0.4], [0.4, 1.0]];
        let constraints =
            LinearInequalityConstraints::new(array![[1.0, 0.0]], array![0.0]).expect("cone");
        // Unconstrained centre BELOW the bound: the constrained mode is pinned.
        let center = array![-0.6, 0.3];
        let correction = constrained_posterior_correction_from_covariance(&covariance, &center, &constraints)
            .expect("correction")
            .expect("an active row");
        let truncated = correction.apply_to_covariance(&covariance);

        // Active-face answer: the same formula with the normal variance removed
        // in full.
        let mut face = covariance.clone();
        let full_removal = correction.lift.dot(&array![[1.0]]).dot(&correction.lift.t());
        face -= &full_removal;

        assert!(
            truncated[[0, 0]] > face[[0, 0]] + 1e-6,
            "truncated variance {} must exceed the active-face answer {}",
            truncated[[0, 0]],
            face[[0, 0]]
        );
        assert!(
            truncated[[0, 0]] < covariance[[0, 0]] - 1e-6,
            "truncated variance {} must fall below the unconstrained answer {}",
            truncated[[0, 0]],
            covariance[[0, 0]]
        );
        assert!(
            face[[0, 0]].abs() < 1e-12,
            "the active-face answer for a single pinned coordinate is exactly zero, got {}",
            face[[0, 0]]
        );
        assert!(
            correction.normal_mean_shift[0] > 0.0,
            "truncation moves the posterior mean INTO the feasible region, shift was {}",
            correction.normal_mean_shift[0]
        );
    }

    /// A constraint far from the posterior centre must leave the covariance
    /// untouched, so unconstrained-in-practice fits keep their exact bytes.
    #[test]
    fn inactive_constraints_produce_no_correction() {
        let covariance = array![[1.0, 0.0], [0.0, 1.0]];
        let constraints =
            LinearInequalityConstraints::new(array![[1.0, 0.0]], array![0.0]).expect("cone");
        let center = array![40.0, 0.0];
        let correction = constrained_posterior_correction_from_covariance(&covariance, &center, &constraints)
            .expect("correction");
        assert!(
            correction.is_none(),
            "a bound 40 posterior standard deviations away cannot move any moment at double \
             precision"
        );
    }

    /// A row fifty deviations outside its wall, anti-correlated with one ten
    /// deviations inside its own: truncating the first drags the second to
    /// `10 − 0.9·50 = −35`, far outside. The second is negligible only under the
    /// untruncated Gaussian, so both walls bind and the mean lies inside both.
    ///
    /// The reference is a Simpson rule over the orthant on the scale of the
    /// density's own decay at the corner, sharing nothing with the module.
    #[test]
    fn a_row_the_truncation_carries_to_its_wall_joins_the_face() {
        let covariance = array![[1.0, -0.9], [-0.9, 1.0]];
        let center = array![-50.0, 10.0];
        let constraints = LinearInequalityConstraints {
            a: Array2::eye(2),
            b: Array1::zeros(2),
        };
        let correction =
            constrained_posterior_correction_from_covariance(&covariance, &center, &constraints)
                .expect("both walls are liftable")
                .expect("the posterior is truncated");
        let mut rows = correction.rows.clone();
        rows.sort_unstable();
        assert_eq!(rows, vec![0, 1]);
        let mean = &center + &correction.lift.dot(&correction.normal_mean_shift);

        let determinant = 1.0 - 0.9 * 0.9;
        let precision = array![[1.0 / determinant, 0.9 / determinant], [0.9 / determinant, 1.0 / determinant]];
        let decay = -precision.dot(&center);
        assert!(decay.iter().all(|&rate| rate > 0.0));
        let intervals = 2000usize;
        let nodes: Vec<(f64, f64)> = (0..=intervals)
            .map(|k| {
                let weight = if k == 0 || k == intervals {
                    1.0
                } else if k % 2 == 1 {
                    4.0
                } else {
                    2.0
                };
                (40.0 * k as f64 / intervals as f64, weight)
            })
            .collect();
        let (mut mass, mut first) = (0.0_f64, [0.0_f64; 2]);
        for &(s, weight_s) in &nodes {
            for &(t, weight_t) in &nodes {
                let u = array![s / decay[0], t / decay[1]];
                // `½(u − c)ᵀP(u − c)` less its value at the corner.
                let exponent = 0.5 * u.dot(&precision.dot(&u)) + s + t;
                let density = weight_s * weight_t * (-exponent).exp();
                mass += density;
                first[0] += density * u[0];
                first[1] += density * u[1];
            }
        }
        for k in 0..2 {
            let reference = first[k] / mass;
            assert!(
                (mean[k] - reference).abs() <= ORTHANT_MOMENT_RELATIVE_TOLERANCE,
                "coordinate {k}: mean {} against the quadrature's {reference}",
                mean[k]
            );
            assert!(mean[k] > 0.0, "coordinate {k} is outside its wall: {}", mean[k]);
        }
    }

    /// More rows than directions, around a centre at `(−50, 3)` with correlation `−0.9`.
    /// The corner `β₀ ≥ 0`, `β₁ ≥ 0` implies the third row, which the centre violates by more
    /// than the second. In the second row's place it leaves `β₁` a mean of `−42` under
    /// `β₀ + β₁ ≥ −44`, and one below zero under `β₀ + β₁ ≥ 0`, which touches the corner.
    #[test]
    fn a_row_violated_at_the_centre_only_does_not_displace_a_binding_one() {
        let covariance = array![[1.0, -0.9], [-0.9, 1.0]];
        let center = array![-50.0, 3.0];
        for (sum_at_least, implied) in [(-44.0, 2), (0.0, 0)] {
            let mut rows = vec![([1.0, 0.0], 0.0), ([0.0, 1.0], 0.0)];
            rows.insert(implied, ([1.0, 1.0], sum_at_least));
            let constraints = LinearInequalityConstraints {
                a: Array2::from_shape_fn((3, 2), |(row, column)| rows[row].0[column]),
                b: Array1::from_shape_fn(3, |row| rows[row].1),
            };
            let correction = constrained_posterior_correction_from_covariance(
                &covariance,
                &center,
                &constraints,
            )
            .expect("the moments of the corner")
            .expect("two binding rows");
            assert_eq!(correction.rows.len(), 2);
            // Along either edge of the corner the density falls like `exp(−gx)`, with
            // `g = −Σ⁻¹c = (249.0, 221.1)`.
            let mean = &center + &correction.lift.dot(&correction.normal_mean_shift);
            for (value, rate) in mean.iter().zip([47.3 / 0.19, 42.0 / 0.19]) {
                assert!((value * rate - 1.0).abs() < 1e-3, "{mean} against 1/{rate}");
            }
        }
    }

    /// A duplicated constraint row must not make `W` singular.
    #[test]
    fn redundant_rows_are_dropped_by_the_rank_filter() {
        let covariance = array![[1.0, 0.2], [0.2, 1.0]];
        let constraints = LinearInequalityConstraints::new(
            array![[1.0, 0.0], [2.0, 0.0], [0.0, 1.0]],
            array![0.0, 0.0, 0.0],
        )
        .expect("cone");
        let center = array![-0.2, -0.3];
        let correction = constrained_posterior_correction_from_covariance(&covariance, &center, &constraints)
            .expect("correction")
            .expect("active rows");
        assert_eq!(
            correction.rows.len(),
            2,
            "the duplicated half-space must be filtered out, kept rows {:?}",
            correction.rows
        );
    }

    /// The correction must never inflate a variance or drive one negative.
    #[test]
    fn corrected_covariance_stays_between_zero_and_the_unconstrained_answer() {
        let covariance = array![
            [1.0, 0.3, 0.1],
            [0.3, 1.2, -0.2],
            [0.1, -0.2, 0.8]
        ];
        let constraints = LinearInequalityConstraints::new(
            array![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            array![0.0, 0.0],
        )
        .expect("cone");
        for center in [
            array![-2.0, -1.0, 0.5],
            array![0.0, 0.0, 0.0],
            array![-0.1, 0.4, -3.0],
        ] {
            let correction = constrained_posterior_correction_from_covariance(&covariance, &center, &constraints)
                .expect("correction")
                .expect("active rows");
            let truncated = correction.apply_to_covariance(&covariance);
            for i in 0..3 {
                assert!(
                    truncated[[i, i]] > 0.0,
                    "coordinate {i} lost all variance at centre {center:?}: {}",
                    truncated[[i, i]]
                );
                assert!(
                    truncated[[i, i]] <= covariance[[i, i]] + 1e-9,
                    "coordinate {i} gained variance at centre {center:?}: {} vs {}",
                    truncated[[i, i]],
                    covariance[[i, i]]
                );
            }
            let diagonal = correction.removed_variance_diagonal();
            for i in 0..3 {
                assert!(
                    (diagonal[i] - (covariance[[i, i]] - truncated[[i, i]])).abs() < 1e-9,
                    "the diagonal-only accessor must agree with the dense correction at {i}"
                );
            }
        }
    }
    // ---------------------------------------------------------------- #2523

    /// The two rows a `linear(min=l, max=u)` term emits: `+e_0ᵀβ ≥ l` and
    /// `−e_0ᵀβ ≥ −u`, exactly as `gam-terms/src/smooth/term_design.rs` builds
    /// them.
    fn two_sided_bound_rows(lower: f64, upper: f64, columns: usize) -> LinearInequalityConstraints {
        let mut a = Array2::<f64>::zeros((2, columns));
        a[[0, 0]] = 1.0;
        a[[1, 0]] = -1.0;
        LinearInequalityConstraints::new(a, array![lower, -upper])
            .expect("two-sided bound rows")
    }

    /// Independent reference: Simpson quadrature of `N(mean, variance)`
    /// restricted to `[0, upper]`, built directly from the density rather than
    /// from any tail function the code under test also uses.
    fn quadrature_box_moments(mean: f64, variance: f64, upper: f64) -> (f64, f64) {
        let sd = variance.sqrt();
        let low = -mean / sd;
        let high = (upper - mean) / sd;
        let reference = if low <= 0.0 && 0.0 <= high {
            0.0
        } else if high < 0.0 {
            high
        } else {
            low
        };
        let panels = 400_000usize;
        let step = (high - low) / panels as f64;
        let (mut mass, mut first, mut second) = (0.0f64, 0.0f64, 0.0f64);
        for index in 0..=panels {
            let z = low + step * index as f64;
            let simpson = if index == 0 || index == panels {
                1.0
            } else if index % 2 == 1 {
                4.0
            } else {
                2.0
            };
            let density = (-(z * z - reference * reference) / 2.0).exp();
            mass += simpson * density;
            first += simpson * density * z;
            second += simpson * density * z * z;
        }
        let m1 = first / mass;
        let m2 = second / mass;
        (mean + sd * m1, variance * (m2 - m1 * m1))
    }

    /// The defect: a row that is anti-parallel to an accepted one carries no new
    /// constraint-normal DIRECTION and is still a constraint. It must survive as
    /// the coordinate's upper limit rather than be dropped as redundant.
    ///
    /// The fixture is the one measured on #2523 — `Σ = I`, `0 ≤ β₀ ≤ 2`, ambient
    /// centre `0.6` — where both walls are within reach of a draw (`0.6` and `1.4`
    /// standard deviations), so neither is discarded as statistically irrelevant.
    #[test]
    fn two_sided_coefficient_bound_keeps_its_far_wall_2523() {
        let columns = 3;
        let covariance = Array2::<f64>::eye(columns);
        let centre = array![0.6, 0.0, 0.0];
        let constraints = two_sided_bound_rows(0.0, 2.0, columns);
        let correction = constrained_posterior_correction_from_covariance(
            &covariance,
            &centre,
            &constraints,
        )
        .expect("two-sided correction")
        .expect("an active two-sided bound corrects the posterior");

        assert_eq!(
            correction.rows.len(),
            1,
            "the anti-parallel row adds no direction, so exactly one is retained"
        );
        assert_eq!(correction.walls.a, array![[-1.0]]);
        assert!(
            (correction.walls.b[0] + 2.0).abs() < 1e-12,
            "the far wall of [0, 2] must stay in the law, got {:?}",
            correction.walls
        );

        // The retained law is now `u ~ N(0.6, 1)` on `[0, 2]`, not on `[0, ∞)`.
        // Both moments must be the bounded ones.
        let (bounded_mean, bounded_variance) =
            quadrature_box_moments(0.6, 1.0, 2.0);
        let (half_line_mean, half_line_variance) = quadrature_truncated_moments(0.6, 1.0);
        let reported_mean = 0.6 + correction.normal_mean_shift[0];
        let reported_variance = 1.0 - correction.removed_normal_variance[[0, 0]];
        assert!(
            (reported_mean - bounded_mean).abs() < 1e-6,
            "reported mean {reported_mean} must be the [0,2] mean {bounded_mean}, \
             not the [0,inf) mean {half_line_mean}"
        );
        assert!(
            (reported_variance - bounded_variance).abs() < 1e-6,
            "reported variance {reported_variance} must be the [0,2] variance \
             {bounded_variance}, not the [0,inf) variance {half_line_variance}"
        );
        // Discrimination: the two laws are far apart, so agreeing with one is
        // evidence against the other rather than a bound both would clear.
        assert!(
            (bounded_mean - half_line_mean).abs() > 0.1
                && (bounded_variance - half_line_variance).abs() > 0.1,
            "the fixture must separate the two answers: means {bounded_mean} vs \
             {half_line_mean}, variances {bounded_variance} vs {half_line_variance}"
        );
    }

    /// Control for the test above: push the far wall out of reach
    /// and the answer must return to the half-line one BIT FOR BIT. A coordinate
    /// with no reachable upper limit is not merely close to the old arithmetic,
    /// it takes it.
    #[test]
    fn a_far_wall_out_of_reach_restores_the_half_line_answer_exactly() {
        let columns = 3;
        let covariance = Array2::<f64>::eye(columns);
        let centre = array![0.6, 0.0, 0.0];
        let two_sided = constrained_posterior_correction_from_covariance(
            &covariance,
            &centre,
            &two_sided_bound_rows(0.0, 40.0, columns),
        )
        .expect("wide two-sided correction")
        .expect("the lower wall is still active");

        let mut lower_only = Array2::<f64>::zeros((1, columns));
        lower_only[[0, 0]] = 1.0;
        let one_sided = constrained_posterior_correction_from_covariance(
            &covariance,
            &centre,
            &LinearInequalityConstraints::new(lower_only, array![0.0]).expect("lower wall"),
        )
        .expect("one-sided correction")
        .expect("an active lower bound corrects the posterior");

        assert_eq!(two_sided.rows.len(), 1);
        assert_eq!(
            two_sided.walls.b.len(),
            0,
            "a wall 39.4 standard deviations away is not a candidate at all"
        );
        assert_eq!(
            two_sided.normal_mean_shift[0], one_sided.normal_mean_shift[0],
            "no reachable upper limit must reproduce the half-line mean shift exactly"
        );
        assert_eq!(
            two_sided.removed_normal_variance[[0, 0]],
            one_sided.removed_normal_variance[[0, 0]],
            "no reachable upper limit must reproduce the half-line variance exactly"
        );
    }

    /// A correction reloads as it was, with and without walls (#2601).
    #[test]
    fn a_correction_survives_the_json_round_trip_2601() {
        let covariance = Array2::<f64>::eye(3);
        for (far, walls) in [(2.0, 1), (40.0, 0)] {
            let correction = constrained_posterior_correction_from_covariance(
                &covariance,
                &array![0.6, 0.0, 0.0],
                &two_sided_bound_rows(0.0, far, 3),
            )
            .expect("a correction")
            .expect("an active lower bound corrects the posterior");
            assert_eq!(correction.walls.b.len(), walls);
            assert!(gam_problem::ensure_serialized_floats_are_finite(&correction).is_ok());
            let json = serde_json::to_string(&correction).expect("serialize");
            let back: ConstrainedPosteriorCorrection =
                serde_json::from_str(&json).expect("a correction must reload");
            assert_eq!(back.walls.a, correction.walls.a);
            assert_eq!(back.walls.b, correction.walls.b);
            assert_eq!(back.normal_mean_shift, correction.normal_mean_shift);
        }
    }

    /// The regime a two-sided bound is declared FOR: the unconstrained fit lands
    /// beyond the far wall, so the retained slab sits deep in a tail. This is
    /// what the reflection inside the cubature and the closed form exist for; a
    /// sign error there puts the posterior mean outside its own box.
    #[test]
    fn a_box_the_unconstrained_centre_overshoots_stays_inside_itself() {
        let columns = 2;
        let covariance = Array2::<f64>::eye(columns);
        // Ambient centre at -3 with the box [-1, 1]: the coordinate
        // `u = beta_0 + 1` has untruncated mean -2 and lives on [0, 2].
        let centre = array![-3.0, 0.0];
        let correction = constrained_posterior_correction_from_covariance(
            &covariance,
            &centre,
            &two_sided_bound_rows(-1.0, 1.0, columns),
        )
        .expect("overshooting correction")
        .expect("both walls bind");

        let reported_mean = -2.0 + correction.normal_mean_shift[0];
        let reported_variance = 1.0 - correction.removed_normal_variance[[0, 0]];
        assert!(
            reported_mean > 0.0 && reported_mean < 2.0,
            "the posterior mean of a law supported on [0, 2] cannot sit outside it, \
             got {reported_mean}"
        );
        // Popoviciu: any law on an interval of width `w` has variance at most
        // `w²/4`.
        assert!(
            reported_variance > 0.0 && reported_variance <= 1.0,
            "variance {reported_variance} exceeds the width bound for [0, 2]"
        );
        let (expected_mean, expected_variance) = quadrature_box_moments(-2.0, 1.0, 2.0);
        assert!(
            (reported_mean - expected_mean).abs() < 1e-6
                && (reported_variance - expected_variance).abs() < 1e-6,
            "deep-tail slab moments {reported_mean}/{reported_variance} against the \
             independent quadrature {expected_mean}/{expected_variance}"
        );
    }

    /// The two branches of the scalar closed form are separate code, so they are
    /// checked against each other where they must agree: an upper limit far
    /// enough out that it removes no representable mass.
    #[test]
    fn the_two_sided_scalar_form_meets_the_mills_branch_at_a_distant_wall() {
        for &(mean, variance) in &[(0.6f64, 1.0f64), (-2.5, 1.0), (0.0, 4.0), (3.0, 0.25)] {
            let sd: f64 = variance.sqrt();
            let distant = mean + 40.0 * sd;
            let (bounded_mean, bounded_variance) =
                scalar_truncated_moments(mean, variance, distant).expect("bounded");
            let (open_mean, open_variance) =
                scalar_truncated_moments(mean, variance, f64::INFINITY).expect("half line");
            assert!(
                (bounded_mean[0] - open_mean[0]).abs() <= 1e-12 * open_mean[0].abs().max(1.0),
                "mean {} vs {} at mean={mean} variance={variance}",
                bounded_mean[0],
                open_mean[0]
            );
            assert!(
                (bounded_variance[[0, 0]] - open_variance[[0, 0]]).abs()
                    <= 1e-12 * open_variance[[0, 0]].abs().max(1.0),
                "variance {} vs {} at mean={mean} variance={variance}",
                bounded_variance[[0, 0]],
                open_variance[[0, 0]]
            );
        }
    }

    /// The two-sided closed form across the regimes the reflection switches on,
    /// against Simpson quadrature of the density itself.
    #[test]
    fn the_two_sided_scalar_form_matches_an_independent_quadrature() {
        for &(mean, variance, upper) in &[
            (0.6f64, 1.0f64, 2.0f64),
            (-1.5, 1.0, 0.5),
            (3.0, 0.25, 0.4),
            (-4.0, 1.0, 0.2),
            (0.05, 1.0, 0.1),
            (-2.0, 1.0, 2.0),
            (0.5, 9.0, 12.0),
        ] {
            let (moment_mean, moment_variance) =
                scalar_truncated_moments(mean, variance, upper).expect("two-sided moments");
            let (reference_mean, reference_variance) =
                quadrature_box_moments(mean, variance, upper);
            let scale = variance.sqrt();
            assert!(
                (moment_mean[0] - reference_mean).abs() < 1e-9 * scale,
                "mean {} vs {reference_mean} at mean={mean} variance={variance} upper={upper}",
                moment_mean[0]
            );
            assert!(
                (moment_variance[[0, 0]] - reference_variance).abs() < 1e-9 * variance,
                "variance {} vs {reference_variance} at mean={mean} variance={variance} \
                 upper={upper}",
                moment_variance[[0, 0]]
            );
            assert!(
                moment_mean[0] > 0.0 && moment_mean[0] < upper,
                "the mean of a law on [0, {upper}] must lie inside it, got {}",
                moment_mean[0]
            );
        }
    }

    /// The multivariate cubature over a genuine box, against the same
    /// coordinatewise reference on a product law where the two agree exactly.
    /// A diagonal covariance makes the box-truncated joint the product of its
    /// box-truncated marginals, so the reference needs no second cubature.
    #[test]
    fn the_box_cubature_reproduces_a_product_law_it_cannot_shortcut() {
        let mean = array![0.4, -1.2, 0.9];
        let covariance = Array2::from_diag(&array![1.0, 0.5, 2.0]);
        let upper = vec![1.5, 0.8, f64::INFINITY];
        let (cubature_mean, cubature_covariance) =
            truncated_moments(&mean, &ceilings(&upper), &covariance).expect("box moments");
        for i in 0..mean.len() {
            let (reference_mean, reference_variance) =
                scalar_truncated_moments(mean[i], covariance[[i, i]], upper[i])
                    .expect("marginal closed form");
            let sd = covariance[[i, i]].sqrt();
            assert!(
                (cubature_mean[i] - reference_mean[0]).abs()
                    < ORTHANT_MOMENT_RELATIVE_TOLERANCE * sd,
                "coordinate {i} mean {} vs {}",
                cubature_mean[i],
                reference_mean[0]
            );
            assert!(
                (cubature_covariance[[i, i]] - reference_variance[[0, 0]]).abs()
                    < ORTHANT_MOMENT_RELATIVE_TOLERANCE * covariance[[i, i]],
                "coordinate {i} variance {} vs {}",
                cubature_covariance[[i, i]],
                reference_variance[[0, 0]]
            );
        }
        // Independence survives truncation to a product region, so every
        // off-diagonal must vanish. This is what a mis-indexed upper limit would
        // break first.
        for i in 0..mean.len() {
            for j in 0..mean.len() {
                if i == j {
                    continue;
                }
                let sd = (covariance[[i, i]] * covariance[[j, j]]).sqrt();
                assert!(
                    cubature_covariance[[i, j]].abs() < ORTHANT_MOMENT_RELATIVE_TOLERANCE * sd,
                    "a product law truncated to a box stays a product law: entry ({i},{j}) \
                     is {}",
                    cubature_covariance[[i, j]]
                );
            }
        }
    }

    /// The reflection inside the cubature, gated where it decides the answer
    /// rather than where it is merely present.
    ///
    /// A slab sitting `d` standard deviations BELOW the mean has both endpoints
    /// deep in the lower tail, where `Φ̄` is within rounding of one and the
    /// slab's whole mass is the difference between them. Measured against a
    /// Simpson reference on a diagonal `q = 2` law — where the box-truncated
    /// joint is exactly the product of its box-truncated marginals, so the
    /// reference needs no second cubature — the unreflected arithmetic holds to
    /// `d = 9` and then fails completely: at `d = 12` it returns zero for a mean
    /// of 1.9019, and by `d = 40` every node has underflowed and there is no
    /// mass left to normalize. Reflected, the error is 2.2e-5 at `d = 12` and
    /// keeps FALLING with depth, reaching 6.1e-6 at `d = 40`.
    ///
    /// `d = 12` is therefore the shallowest depth at which this test can tell
    /// the two apart, which is why it is the depth used.
    #[test]
    fn a_slab_twelve_deviations_below_the_mean_keeps_its_mass() {
        let depth = 12.0_f64;
        let mean = array![depth, depth];
        let covariance = Array2::<f64>::eye(2);
        let upper = vec![2.0, 2.0];
        let (cubature_mean, cubature_covariance) = truncated_moments(&mean, &ceilings(&upper), &covariance)
            .expect("a slab deep in a tail still carries mass");
        let (reference_mean, reference_variance) = quadrature_box_moments(depth, 1.0, 2.0);
        // The density rises across the whole slab, so the mean sits near the far
        // wall; a lost slab would report 0 and a mis-signed reflection would
        // report the mirror image near the near wall.
        assert!(
            reference_mean > 1.85 && reference_mean < 2.0,
            "the fixture must place the mean near the far wall, got {reference_mean}"
        );
        for i in 0..2 {
            assert!(
                (cubature_mean[i] - reference_mean).abs() < 1e-3,
                "coordinate {i} mean {} against the Simpson reference {reference_mean}",
                cubature_mean[i]
            );
            assert!(
                (cubature_covariance[[i, i]] - reference_variance).abs() < 1e-3,
                "coordinate {i} variance {} against the Simpson reference {reference_variance}",
                cubature_covariance[[i, i]]
            );
        }
    }

    /// Independent reference: Simpson CDF of `N(mean, variance)` restricted to
    /// `[0, upper]`, evaluated at `x`. Built from the density, so it shares no
    /// tail function with the quantile under test.
    fn quadrature_box_cdf(mean: f64, variance: f64, upper: f64, x: f64) -> f64 {
        let sd = variance.sqrt();
        let low = -mean / sd;
        let high = (upper - mean) / sd;
        let point = (x - mean) / sd;
        let reference = if low <= 0.0 && 0.0 <= high {
            0.0
        } else if high < 0.0 {
            high
        } else {
            low
        };
        let mass = |from: f64, to: f64| -> f64 {
            let panels = 200_000usize;
            let step = (to - from) / panels as f64;
            let mut total = 0.0f64;
            for index in 0..=panels {
                let z = from + step * index as f64;
                let simpson = if index == 0 || index == panels {
                    1.0
                } else if index % 2 == 1 {
                    4.0
                } else {
                    2.0
                };
                total += simpson * (-(z * z - reference * reference) / 2.0).exp();
            }
            total * step
        };
        mass(low, point) / mass(low, high)
    }

    /// The quantile's reflection is a SEPARATE sign from the mass's, and a
    /// mass-only gate passes straight over a broken one.
    ///
    /// Credit to the #2529 lane, who hit exactly this: their first deep-tail
    /// interval returned the upper endpoint for every requested fraction — a
    /// perfectly in-bounds, monotone-looking answer — while the mass beside it
    /// stayed correct, and every case shallower than about 9σ passed. This
    /// module has a clamp into `[low, high]` on the inverted quantile, which is
    /// justified as rounding but is exactly the construct that would render
    /// such a collapse as a clean in-range number.
    ///
    /// So this asserts the round trip rather than the range: distinct, strictly
    /// increasing answers, strictly interior, and `F(Q(f)) = f` against a
    /// Simpson CDF built from the density. At `d = 12` the reported errors are
    /// at 1e-14; a collapse would show as equal answers and `F` pinned at one.
    #[test]
    fn the_deep_tail_quantile_round_trips_rather_than_collapsing_to_an_endpoint() {
        let mean = 12.0_f64;
        let variance = 1.0_f64;
        let upper = 2.0_f64;
        let fractions = [0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99];
        let mut previous = 0.0_f64;
        for &fraction in &fractions {
            let point = scalar_truncated_quantile(mean, variance, upper, fraction)
                .expect("a slab deep in a tail still has quantiles");
            assert!(
                point > 0.0 && point < upper,
                "the {fraction} quantile of a law on [0, {upper}] must be interior, got {point}"
            );
            assert!(
                point > previous,
                "quantiles must be strictly increasing in the probability; {fraction} gave \
                 {point} against {previous} for the fraction before it, which is what a \
                 collapse to one endpoint looks like"
            );
            previous = point;
            let recovered = quadrature_box_cdf(mean, variance, upper, point);
            assert!(
                (recovered - fraction).abs() < 1e-6,
                "round trip at {fraction}: the quantile returned {point}, whose independent \
                 Simpson CDF is {recovered}"
            );
        }
        // The span is bracketed rather than merely bounded below, because a
        // degenerate rule can be increasing and interior and still useless, and
        // a rule with the wrong scale can be wide.
        //
        // The bracket is derived, not chosen. Across a slab this far into a
        // tail the Gaussian log-density is very nearly linear, with slope
        // `(mean - x)/variance` — steepest at the near wall, shallowest at the
        // far one. An exponential law of rate `λ` puts its 1%-99% span at
        // `ln(99)/λ`, so the true span must sit between the values those two
        // slopes give. At `mean = 12`, `variance = 1`, `upper = 2` that is
        // `[ln(99)/12, ln(99)/10] = [0.3829, 0.4595]`, and the rule returns
        // 0.4453. The first version of this assertion used `0.25 * upper`, a
        // guess, and it was wrong in the direction that would have made the
        // test reject a correct answer — the span is set by the density's
        // steepness, not by the width of the box.
        let first = scalar_truncated_quantile(mean, variance, upper, 0.01).expect("low");
        let last = scalar_truncated_quantile(mean, variance, upper, 0.99).expect("high");
        let span = last - first;
        let steepest = mean / variance;
        let shallowest = (mean - upper) / variance;
        let narrowest = 99.0_f64.ln() / steepest;
        let widest = 99.0_f64.ln() / shallowest;
        assert!(
            span >= narrowest && span <= widest,
            "the 1%-99% span {span} is outside the [{narrowest}, {widest}] the log-density's \
             own slopes allow across this slab"
        );
    }

    /// A two-sided bound with no width between its walls is an equality
    /// constraint, and this module reports moments of a density. It refuses
    /// rather than reporting the moments of a point.
    #[test]
    fn coincident_two_sided_walls_are_refused_not_collapsed() {
        let columns = 2;
        let covariance = Array2::<f64>::eye(columns);
        let centre = array![0.5, 0.0];
        let error = constrained_posterior_correction_from_covariance(
            &covariance,
            &centre,
            &two_sided_bound_rows(0.25, 0.25, columns),
        )
        .expect_err("an empty slab has no posterior to report");
        assert!(
            error.contains("no width between them"),
            "the refusal must name the geometry, got: {error}"
        );
    }

    /// The interval path reads the same box the moments do. An equal-tailed
    /// interval for a bounded coordinate cannot leave the coordinate's own
    /// bounds — which is exactly the confidently-wrong report #2523 describes.
    #[test]
    fn a_two_sided_projection_interval_stays_within_its_own_bounds() {
        let columns = 2;
        let covariance = Array2::<f64>::eye(columns);
        let centre = array![0.6, 0.0];
        let constraints = two_sided_bound_rows(0.0, 1.0, columns);
        let correction = constrained_posterior_correction_from_covariance(
            &covariance,
            &centre,
            &constraints,
        )
        .expect("correction")
        .expect("active");
        let geometry = ConstrainedPosteriorGeometry {
            constraints,
            mode: array![0.6, 0.0],
            unconstrained_center: Some(centre),
            correction: Some(correction),
            moment_status: ConstrainedPosteriorMomentStatus::Available,
            mode_log_likelihood: None,
            coefficient_unit: 1.0,
        };
        let (low, high) = equal_tailed_interval(
            &covariance,
            &geometry,
            &array![1.0, 0.0],
            0.95,
        )
        .expect("two-sided projection interval");
        assert!(
            low >= -1e-9 && high <= 1.0 + 1e-9,
            "a coefficient declared to lie in [0, 1] cannot be reported in [{low}, {high}]"
        );
        assert!(low < high, "the interval must be non-degenerate");
    }
}

/// Coverage gate for #2417.
///
/// The estimand is settled by COVERAGE against a known truth, not by the two
/// fit paths agreeing: two paths agreeing on a wrong covariance is not
/// progress. Each cell simulates from a known constrained model, refits with
/// the production constrained-quadratic solver, and measures what fraction of
/// nominal-95% intervals actually contain the truth under four procedures:
///
/// * **full space** `Σ = φH⁻¹` centred at the constrained mode — what the PIRLS
///   path reported before this change, with no reference to the active geometry;
/// * **active face** `Z(ZᵀHZ)⁻¹Zᵀ` centred at the mode — what the blockwise path
///   reports, reproduced here with the SAME tightness predicate it uses
///   (`scaled slack ≤ ACTIVE_SET_WORKING_FACE_TOL`, `covariance.rs:1583-1592`);
/// * **truncated** `Σ − G(W − Cov[u])Gᵀ` centred at the mode — what this module
///   computes and what the fit now reports;
/// * **truncated, mean-centred** — the same covariance around the truncated
///   posterior MEAN rather than the mode. Not what the fit ships (moving the
///   reported coefficients is out of scope for #2417); measured so the size of
///   the mode-vs-mean effect is on the record rather than asserted.
///
/// Among procedures that reach nominal coverage, expected interval length is
/// the tie-break.
#[cfg(test)]
mod coverage_gate_tests {
    use super::*;
    use gam_linalg::triangular::{CholeskyGuard, cholesky_factor_in_place, cholesky_solve_vector};

    /// Deterministic SplitMix64 — the gate must produce the same numbers on
    /// every host, so no external RNG and no thread-local state.
    struct SplitMix64 {
        state: u64,
    }

    impl SplitMix64 {
        fn new(seed: u64) -> Self {
            Self { state: seed }
        }
        fn next_u64(&mut self) -> u64 {
            gam_linalg::utils::splitmix64(&mut self.state)
        }
        fn unit(&mut self) -> f64 {
            ((self.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        }
        fn normal(&mut self) -> f64 {
            // `unit` draws from the open interval (0, 1), so `ln u1` is finite.
            let (u1, u2) = (self.unit(), self.unit());
            (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
        }
    }

    /// Realized coverage and mean half-width of one interval procedure.
    struct CoverageTally {
        covered: usize,
        replicates: usize,
        total_half_width: f64,
    }

    impl CoverageTally {
        fn new() -> Self {
            Self {
                covered: 0,
                replicates: 0,
                total_half_width: 0.0,
            }
        }
        fn record(&mut self, center: f64, half_width: f64, truth: f64) {
            self.replicates += 1;
            self.total_half_width += half_width;
            if (truth - center).abs() <= half_width {
                self.covered += 1;
            }
        }
        fn coverage(&self) -> f64 {
            self.covered as f64 / self.replicates as f64
        }
        fn mean_half_width(&self) -> f64 {
            self.total_half_width / self.replicates as f64
        }
    }

    /// The four procedures the gate compares, in one bundle.
    struct CellResult {
        full_space: CoverageTally,
        active_face: CoverageTally,
        truncated: CoverageTally,
        truncated_mean_centred: CoverageTally,
        pinned_fraction: f64,
    }

    /// Two-sided nominal level the gate reports against.
    const NOMINAL_HALF_WIDTH_MULTIPLIER: f64 = 1.959_963_984_540_054;
    const NOMINAL_COVERAGE: f64 = 0.95;

    /// `Σ = σ²(XᵀX)⁻¹` for a fixed design.
    fn gaussian_posterior_covariance(gram: &Array2<f64>, noise_variance: f64) -> Array2<f64> {
        let p = gram.nrows();
        let factor = cholesky_factor_in_place(gram.view(), CholeskyGuard::FiniteStrict)
            .expect("simulation design is full rank");
        let mut covariance = Array2::<f64>::zeros((p, p));
        for j in 0..p {
            let mut unit = Array1::<f64>::zeros(p);
            unit[j] = 1.0;
            let column = cholesky_solve_vector(&factor, &unit);
            for i in 0..p {
                covariance[[i, j]] = noise_variance * column[i];
            }
        }
        covariance
    }

    /// Rows of `A β ≥ b` that are tight at `beta`, under the SAME scaled-slack
    /// predicate the blockwise covariance path applies at `β̂`.
    fn tight_rows_at(constraints: &LinearInequalityConstraints, beta: &Array1<f64>) -> Vec<usize> {
        let mut tight = Vec::new();
        for row_index in 0..constraints.a.nrows() {
            let row = constraints.a.row(row_index).to_owned();
            let norm = row.dot(&row).sqrt();
            if norm > 0.0
                && (row.dot(beta) - constraints.b[row_index]) / norm
                    <= crate::active_set::ACTIVE_SET_WORKING_FACE_TOL
            {
                tight.push(row_index);
            }
        }
        tight
    }

    /// `Σ_face = Σ − ΣA_tᵀ(A_tΣA_tᵀ)⁻¹A_tΣ` on the tight rows: the active-face
    /// reduction written as the same low-rank removal, so the comparator and
    /// the estimand under test differ ONLY in whether the constraint-normal
    /// variance is removed in full or only by the truncated part.
    fn active_face_variance(
        covariance: &Array2<f64>,
        constraints: &LinearInequalityConstraints,
        tight: &[usize],
        index: usize,
    ) -> f64 {
        if tight.is_empty() {
            return covariance[[index, index]];
        }
        let q = tight.len();
        let mut sigma_at = Array2::<f64>::zeros((covariance.nrows(), q));
        for (position, &row_index) in tight.iter().enumerate() {
            let column = covariance.dot(&constraints.a.row(row_index).to_owned());
            sigma_at.column_mut(position).assign(&column);
        }
        let mut normal = Array2::<f64>::zeros((q, q));
        for (i, &row_i) in tight.iter().enumerate() {
            for j in 0..q {
                normal[[i, j]] = constraints
                    .a
                    .row(row_i)
                    .to_owned()
                    .dot(&sigma_at.column(j).to_owned());
            }
        }
        let Some(factor) = cholesky_factor_in_place(normal.view(), CholeskyGuard::FiniteStrict)
        else {
            // A rank-deficient tight face pins every direction it spans; the
            // face answer for this coordinate is zero variance.
            return 0.0;
        };
        let row = sigma_at.row(index).to_owned();
        let solved = cholesky_solve_vector(&factor, &row);
        covariance[[index, index]] - row.dot(&solved)
    }

    /// One simulation cell: a fixed design, a known truth strictly inside
    /// `A β ≥ 0`, and `replicates` refits under Gaussian noise with a KNOWN
    /// noise scale, so the comparison isolates the covariance question from
    /// dispersion estimation.
    fn run_cell(
        design: &Array2<f64>,
        truth: &Array1<f64>,
        constraints: &LinearInequalityConstraints,
        reported_index: usize,
        noise_sd: f64,
        replicates: usize,
        seed: u64,
    ) -> CellResult {
        let n = design.nrows();
        let p = design.ncols();
        let gram = design.t().dot(design);
        let covariance = gaussian_posterior_covariance(&gram, noise_sd * noise_sd);
        let mut rng = SplitMix64::new(seed);
        let mut result = CellResult {
            full_space: CoverageTally::new(),
            active_face: CoverageTally::new(),
            truncated: CoverageTally::new(),
            truncated_mean_centred: CoverageTally::new(),
            pinned_fraction: 0.0,
        };
        let mean_response = design.dot(truth);
        let mut pinned = 0usize;

        for _ in 0..replicates {
            let mut response = Array1::<f64>::zeros(n);
            for i in 0..n {
                response[i] = mean_response[i] + noise_sd * rng.normal();
            }
            let rhs = design.t().dot(&response);
            let start = crate::active_set::feasible_point_for_linear_constraints(constraints, p)
                .expect("the simulation cone has an interior");
            let (beta_hat, _) = crate::active_set::solve_quadratic_with_linear_constraints(
                &gram,
                &rhs,
                &start,
                constraints,
                None,
            )
            .expect("constrained quadratic solve");

            let full_half_width =
                NOMINAL_HALF_WIDTH_MULTIPLIER * covariance[[reported_index, reported_index]].sqrt();
            result.full_space.record(
                beta_hat[reported_index],
                full_half_width,
                truth[reported_index],
            );

            let tight = tight_rows_at(constraints, &beta_hat);
            if !tight.is_empty() {
                pinned += 1;
            }
            let face_variance =
                active_face_variance(&covariance, constraints, &tight, reported_index);
            result.active_face.record(
                beta_hat[reported_index],
                NOMINAL_HALF_WIDTH_MULTIPLIER * face_variance.max(0.0).sqrt(),
                truth[reported_index],
            );

            // `β_unc = β̂ − Σ ∇ℓ_p(β̂)` with `∇ℓ_p(β̂) = XᵀXβ̂ − Xᵀy`. For this
            // Gaussian cell that is exactly the unconstrained least-squares
            // solution — the centre a truncated Gaussian keeps.
            let penalized_gradient = gram.dot(&beta_hat) - &rhs;
            let center = &beta_hat
                - &(covariance.dot(&penalized_gradient) / (noise_sd * noise_sd));
            let correction =
                constrained_posterior_correction_from_covariance(&covariance, &center, constraints)
                    .expect("truncated correction");
            let (truncated_half_width, truncated_center) = match correction {
                None => (full_half_width, beta_hat[reported_index]),
                Some(ref correction) => {
                    let variance = covariance[[reported_index, reported_index]]
                        - correction.removed_variance_diagonal()[reported_index];
                    (
                        NOMINAL_HALF_WIDTH_MULTIPLIER * variance.max(0.0).sqrt(),
                        correction.posterior_mean(&center)[reported_index],
                    )
                }
            };
            result.truncated.record(
                beta_hat[reported_index],
                truncated_half_width,
                truth[reported_index],
            );
            result.truncated_mean_centred.record(
                truncated_center,
                truncated_half_width,
                truth[reported_index],
            );
        }
        result.pinned_fraction = pinned as f64 / replicates as f64;
        result
    }

    fn report_cell(label: &str, cell: &CellResult) {
        eprintln!(
            "[#2417 coverage] {label}: nominal {NOMINAL_COVERAGE:.2}, {} replicates, mode pinned \
             in {:.1}% of them",
            cell.full_space.replicates,
            100.0 * cell.pinned_fraction
        );
        for (name, tally) in [
            ("full space          ", &cell.full_space),
            ("active face         ", &cell.active_face),
            ("truncated           ", &cell.truncated),
            ("truncated+mean shift", &cell.truncated_mean_centred),
        ] {
            eprintln!(
                "[#2417 coverage]   {name} coverage {:.4}  mean half-width {:.5}",
                tally.coverage(),
                tally.mean_half_width()
            );
        }
    }

    /// A single box bound with the truth half a standard error inside the
    /// feasible region: the regime where the constrained mode pins in about a
    /// third of replicates, so the active-face answer reports a ZERO-WIDTH
    /// interval a third of the time and cannot possibly cover.
    #[test]
    fn box_bound_at_half_a_standard_error_separates_the_three_covariances() {
        let n = 60;
        let mut rng = SplitMix64::new(20_417);
        let mut design = Array2::<f64>::zeros((n, 2));
        for i in 0..n {
            design[[i, 0]] = 1.0;
            design[[i, 1]] = rng.normal();
        }
        let gram = design.t().dot(&design);
        let noise_sd = 1.0;
        let covariance = gaussian_posterior_covariance(&gram, noise_sd * noise_sd);
        let standard_error = covariance[[1, 1]].sqrt();
        let truth = Array1::from_vec(vec![0.3, 0.5 * standard_error]);
        let constraints =
            LinearInequalityConstraints::new(ndarray::array![[0.0, 1.0]], ndarray::array![0.0])
                .expect("nonnegativity bound");

        let cell = run_cell(&design, &truth, &constraints, 1, noise_sd, 4000, 91_137);
        report_cell("box bound, truth 0.5 se", &cell);

        // The mode pins often enough that a zero-width interval is not a corner
        // case; if it stopped pinning the cell would stop testing anything.
        assert!(
            cell.pinned_fraction > 0.2,
            "the cell must actually exercise the boundary, pinned fraction {:.3}",
            cell.pinned_fraction
        );
        assert!(
            cell.active_face.coverage() < 0.80,
            "the active-face covariance must under-cover catastrophically here — it reports a \
             zero-width interval whenever the mode pins — but coverage was {:.4}",
            cell.active_face.coverage()
        );
        assert!(
            cell.truncated.coverage() >= NOMINAL_COVERAGE - 0.01,
            "the truncated covariance must reach nominal coverage, got {:.4}",
            cell.truncated.coverage()
        );
        assert!(
            cell.truncated_mean_centred.coverage() >= NOMINAL_COVERAGE - 0.01,
            "and it must still reach it once the centre moves to the truncated posterior \
             mean, got {:.4}",
            cell.truncated_mean_centred.coverage()
        );
        assert!(
            cell.truncated.mean_half_width() < 0.85 * cell.full_space.mean_half_width(),
            "the truncated covariance must buy its coverage with materially SHORTER intervals \
             than the full-space answer: {:.5} vs {:.5}",
            cell.truncated.mean_half_width(),
            cell.full_space.mean_half_width()
        );
        assert!(
            cell.full_space.coverage() >= NOMINAL_COVERAGE,
            "the full-space covariance over-covers by construction, got {:.4}",
            cell.full_space.coverage()
        );
    }

    /// The truth pushed further from the bound, where the mode is pinned less
    /// often but is much further from the truth when it is. This cell is the
    /// counterexample to narrowing the covariance ALONE.
    ///
    /// Measured here: the truncated covariance around the constrained MODE
    /// covers 0.873 against a nominal 0.95 — worse than both the full-space
    /// answer (0.976) and the active face (0.910) — while the SAME covariance
    /// around the truncated posterior MEAN covers 0.966 at an interval 16%
    /// shorter than full space. Truncating the spread without moving the
    /// location keeps the interval centred on a point the posterior says is its
    /// least-likely feasible value, then makes it narrower. The two halves of
    /// the estimand are not separable, and this test exists so that fact cannot
    /// be lost: a covariance-only change is a REGRESSION here.
    #[test]
    fn narrowing_the_covariance_without_moving_the_mean_is_a_regression() {
        let n = 60;
        let mut rng = SplitMix64::new(31_417);
        let mut design = Array2::<f64>::zeros((n, 2));
        for i in 0..n {
            design[[i, 0]] = 1.0;
            design[[i, 1]] = rng.normal();
        }
        let gram = design.t().dot(&design);
        let noise_sd = 1.0;
        let covariance = gaussian_posterior_covariance(&gram, noise_sd * noise_sd);
        let standard_error = covariance[[1, 1]].sqrt();
        let truth = Array1::from_vec(vec![-0.2, 1.5 * standard_error]);
        let constraints =
            LinearInequalityConstraints::new(ndarray::array![[0.0, 1.0]], ndarray::array![0.0])
                .expect("nonnegativity bound");

        let cell = run_cell(&design, &truth, &constraints, 1, noise_sd, 4000, 47_903);
        report_cell("box bound, truth 1.5 se", &cell);

        assert!(
            cell.truncated.coverage() < NOMINAL_COVERAGE - 0.02,
            "this cell exists BECAUSE the mode-centred truncated interval under-covers here; \
             if it stopped doing so the counterexample would no longer be testing anything, \
             got {:.4}",
            cell.truncated.coverage()
        );
        assert!(
            cell.truncated.coverage() < cell.active_face.coverage(),
            "the point of the cell: narrowing the covariance while leaving the interval \
             centred on the mode is worse than the active-face answer it replaces, {:.4} vs \
             {:.4}",
            cell.truncated.coverage(),
            cell.active_face.coverage()
        );
        assert!(
            cell.truncated_mean_centred.coverage() >= NOMINAL_COVERAGE - 0.01,
            "moving the centre to the truncated posterior mean recovers nominal coverage with \
             the same covariance, got {:.4}",
            cell.truncated_mean_centred.coverage()
        );
        assert!(
            cell.truncated_mean_centred.mean_half_width() < cell.full_space.mean_half_width(),
            "and it does so with shorter intervals than the full-space answer: {:.5} vs {:.5}",
            cell.truncated_mean_centred.mean_half_width(),
            cell.full_space.mean_half_width()
        );
    }

    /// Two coupled bounds, so the correction runs through the multivariate
    /// orthant cubature rather than the scalar closed form.
    #[test]
    fn two_coupled_bounds_exercise_the_orthant_cubature() {
        let n = 80;
        let mut rng = SplitMix64::new(74_211);
        let mut design = Array2::<f64>::zeros((n, 3));
        for i in 0..n {
            design[[i, 0]] = 1.0;
            let shared = rng.normal();
            design[[i, 1]] = shared;
            // Correlated with column 1, so the two bounds are coupled and the
            // constraint-normal covariance `W` is not diagonal.
            design[[i, 2]] = 0.7 * shared + 0.7 * rng.normal();
        }
        let gram = design.t().dot(&design);
        let noise_sd = 1.0;
        let covariance = gaussian_posterior_covariance(&gram, noise_sd * noise_sd);
        let truth = Array1::from_vec(vec![
            0.25,
            0.5 * covariance[[1, 1]].sqrt(),
            0.5 * covariance[[2, 2]].sqrt(),
        ]);
        let constraints = LinearInequalityConstraints::new(
            ndarray::array![[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            ndarray::array![0.0, 0.0],
        )
        .expect("two nonnegativity bounds");

        let cell = run_cell(&design, &truth, &constraints, 1, noise_sd, 600, 55_301);
        report_cell("two coupled bounds, truth 0.5 se", &cell);

        assert!(
            cell.active_face.coverage() < 0.85,
            "the active-face covariance must under-cover here too, got {:.4}",
            cell.active_face.coverage()
        );
        assert!(
            cell.truncated.coverage() >= NOMINAL_COVERAGE - 0.03,
            "the truncated covariance must reach nominal coverage through the orthant \
             cubature, got {:.4}",
            cell.truncated.coverage()
        );
        assert!(
            cell.truncated.mean_half_width() < cell.full_space.mean_half_width(),
            "shorter intervals at nominal coverage: {:.5} vs {:.5}",
            cell.truncated.mean_half_width(),
            cell.full_space.mean_half_width()
        );
    }

}

#[cfg(test)]
mod projection_law_2446_tests {
    use super::*;
    use ndarray::array;

    /// The integrand a locscale response-moment consumer actually evaluates:
    /// a survival probability read off an inverse link at `eta0 + w`. Smooth,
    /// bounded, and monotone, so nothing about the comparison below depends on
    /// picking an integrand that flatters the mixture.
    fn integrand(w: f64) -> f64 {
        1.0 / (1.0 + (-0.5 + w).exp())
    }

    /// Composite Simpson on `[0, upper]`, odd `points`.
    fn simpson<F: Fn(f64) -> f64>(lower: f64, upper: f64, points: usize, f: F) -> f64 {
        assert!(points % 2 == 1, "Simpson needs an odd point count");
        let h = (upper - lower) / ((points - 1) as f64);
        let mut total = 0.0;
        for index in 0..points {
            let weight = if index == 0 || index == points - 1 {
                1.0
            } else if index % 2 == 1 {
                4.0
            } else {
                2.0
            };
            total += weight * f(lower + h * (index as f64));
        }
        total * h / 3.0
    }

    /// `E[f(cᵀβ)]` under `N(center, covariance)` restricted to `β ≥ 0`, for a
    /// two-dimensional fixture and a scalar functional `f`, by tensor Simpson on
    /// the exact density. This is the reference: it never calls the cubature under
    /// test, and its own error is `O(h⁴)` at `h ≈ 3e-3`.
    fn exact_orthant_expectation_of<F: Fn(f64) -> f64>(
        center: &Array1<f64>,
        covariance: &Array2<f64>,
        contrast: &Array1<f64>,
        functional: F,
    ) -> f64 {
        let det = covariance[[0, 0]] * covariance[[1, 1]] - covariance[[0, 1]] * covariance[[1, 0]];
        let inverse = array![
            [covariance[[1, 1]] / det, -covariance[[0, 1]] / det],
            [-covariance[[1, 0]] / det, covariance[[0, 0]] / det]
        ];
        let density = |b0: f64, b1: f64| -> f64 {
            let d0 = b0 - center[0];
            let d1 = b1 - center[1];
            let quadratic = inverse[[0, 0]] * d0 * d0
                + 2.0 * inverse[[0, 1]] * d0 * d1
                + inverse[[1, 1]] * d1 * d1;
            (-0.5 * quadratic).exp()
        };
        // 12 sd past the wall in each coordinate leaves `exp(-72)` of the mass
        // outside the box, which is below the reference's own quadrature error
        // by more than twenty orders.
        let upper0 = center[0].max(0.0) + 12.0 * covariance[[0, 0]].sqrt();
        let upper1 = center[1].max(0.0) + 12.0 * covariance[[1, 1]].sqrt();
        let points = 2001;
        let mass = simpson(0.0, upper0, points, |b0| {
            simpson(0.0, upper1, points, |b1| density(b0, b1))
        });
        let weighted = simpson(0.0, upper0, points, |b0| {
            simpson(0.0, upper1, points, |b1| {
                density(b0, b1) * functional(contrast[0] * b0 + contrast[1] * b1)
            })
        });
        weighted / mass
    }

    /// `E[f(w)]` under `N(mean, variance)` on the WHOLE line — the law the
    /// locscale warp integral ships today: the normal carrying the constrained
    /// posterior's first two moments.
    fn normal_expectation(mean: f64, variance: f64) -> f64 {
        let sd = variance.sqrt();
        let points = 4001;
        simpson(mean - 12.0 * sd, mean + 12.0 * sd, points, |w| {
            let z = (w - mean) / sd;
            (-0.5 * z * z).exp() * integrand(w)
        }) / (sd * (2.0 * std::f64::consts::PI).sqrt())
    }

    /// #2679: the same claim for the JOINT rule, on a fixture whose contrast is
    /// NOT carried entirely by the constraint normals.
    ///
    /// The law is `x = cᵀu + s·t` with `u` the two-row truncated cone above and
    /// `t` an independent standard normal — the exact structure a response
    /// moment sees, where the cone moves the whole coefficient vector and the
    /// tangent adds the part of the predictor's variance the constraint normals
    /// do not carry.
    ///
    /// The reference folds the tangent into the functional analytically-in-form
    /// (`g(x) = E_t[f(x + s·t)]`, a 1-D Gauss-Hermite rule) and then integrates
    /// `g` against the exact truncated density by the tensor Simpson rule of
    /// `exact_orthant_expectation_of`. Neither half calls the cubature under test.
    ///
    /// Three separate properties are asserted, because the rule has to have all
    /// three before it can price a moment on a predict path:
    ///
    /// * **support** — every point is feasible, exactly, not to a tolerance;
    /// * **tangent measure** — the tangent block really is standard normal
    ///   under the SOV importance weights, which is free to fail (the weights
    ///   are a function of the constraint-normal coordinates of the same
    ///   lattice point, so an aliased generator would correlate them);
    /// * **accuracy** — against the density reference, and by a wide margin
    ///   over the moment-matched normal that is what ships today.
    #[test]
    fn joint_cubature_carries_the_tangent_block_at_a_bounded_point_count_2679() {
        let ambient = array![[0.40, 0.24], [0.24, 0.36]];
        let center = array![0.05, -0.10];
        let contrast = array![0.70, 0.30];
        // Tangent share of the predictor. Large enough that a rule which simply
        // dropped the tangent would miss by far more than the bound below.
        let tangent_sd = 0.6_f64;
        let constraints =
            LinearInequalityConstraints::new(array![[1.0, 0.0], [0.0, 1.0]], array![0.0, 0.0])
                .expect("build the two-row non-negativity cone");
        let correction =
            constrained_posterior_correction_from_covariance(&ambient, &center, &constraints)
                .expect("the correction is computable on this face")
                .expect("a centre straddling both walls must retain the face");
        let mut retained = correction.rows.clone();
        retained.sort_unstable();
        assert_eq!(
            retained,
            vec![0, 1],
            "the fixture must retain BOTH rows or the pushforward is the closed-form case"
        );

        // `A = I`, so the constraint-normal coordinate IS the coefficient
        // vector and `W = Σ`, `E_untrunc[u] = centre`.
        let normal_center = Array1::from_vec(
            correction
                .rows
                .iter()
                .map(|&row| center[row])
                .collect::<Vec<_>>(),
        );
        let normal_covariance = {
            let mut out = Array2::<f64>::zeros((2, 2));
            for (i, &row_i) in correction.rows.iter().enumerate() {
                for (j, &row_j) in correction.rows.iter().enumerate() {
                    out[[i, j]] = ambient[[row_i, row_j]];
                }
            }
            out
        };
        let lift_contrast = Array1::from_vec(
            correction
                .rows
                .iter()
                .map(|&row| contrast[row])
                .collect::<Vec<_>>(),
        );

        const POINTS: usize = 1 << 13;
        let rule =
            ConstrainedPosteriorJointRule::new(&normal_center, &normal_covariance, &correction.walls, 1)
                .expect("joint rule on a retained two-row face");
        // Replicate 0 as `(log weight, u, t)`, normalized below over the nodes visited.
        let mut joint: Vec<(f64, Array1<f64>, f64)> = Vec::with_capacity(POINTS);
        rule.visit_nodes(0, 0, POINTS, |log_weight, normal_coordinates, tangent| {
            joint.push((log_weight, normal_coordinates.clone(), tangent[0]));
            Ok(())
        })
        .expect("visit the joint rule's first replicate");
        assert_eq!(
            joint.len(),
            POINTS,
            "the joint rule's cost is the point count it was asked for and nothing else"
        );
        let max_log_weight = joint
            .iter()
            .map(|node| node.0)
            .fold(f64::NEG_INFINITY, f64::max);
        let weight_sum = joint
            .iter()
            .map(|node| (node.0 - max_log_weight).exp())
            .sum::<f64>();
        for node in joint.iter_mut() {
            node.0 = (node.0 - max_log_weight).exp() / weight_sum;
        }

        // (a) support. Exact, not to a tolerance: the SOV map cannot produce an
        // infeasible point, so any tolerance here would be hiding a bug.
        let infeasible_points = joint
            .iter()
            .filter(|node| node.1.iter().any(|&value| value < 0.0))
            .count();
        assert_eq!(
            infeasible_points, 0,
            "every joint point must lie in the retained cone; {infeasible_points} of {POINTS} did \
             not"
        );

        // (b) the tangent block is standard normal under the SAME weights.
        let tangent_mean = joint.iter().map(|node| node.0 * node.2).sum::<f64>();
        let tangent_second = joint
            .iter()
            .map(|node| node.0 * node.2 * node.2)
            .sum::<f64>();
        eprintln!(
            "[2679] points={POINTS} tangent_mean={tangent_mean:.6e} \
             tangent_second={tangent_second:.6e}"
        );
        assert!(
            tangent_mean.abs() < 2.0e-2,
            "the tangent block must integrate to a zero mean under the SOV weights, got \
             {tangent_mean:.6e}"
        );
        assert!(
            (tangent_second - 1.0).abs() < 5.0e-2,
            "the tangent block must integrate to unit variance under the SOV weights, got \
             {tangent_second:.6e}"
        );

        let joint_value = joint
            .iter()
            .map(|node| {
                let normal_part = lift_contrast.dot(&node.1);
                node.0 * integrand(normal_part + tangent_sd * node.2)
            })
            .sum::<f64>();

        // (c) accuracy against a reference built from the density.
        //
        // The tangent fold `g(x) = E_t[f(x + s·t)]` is a Gaussian expectation of
        // a logistic, which is analytic in the strip `|Im t| < π/s`, so a
        // Gauss-Hermite rule converges geometrically and 64 nodes leave the fold
        // at roundoff. The tensor Simpson below evaluates the fold at 2001² points,
        // so a 4001-point Simpson fold made the reference 1.6e10 integrand
        // evaluations: 412s for this test in a 12-thread nextest run.
        let hermite =
            gam_math::quadrature::gauss_hermite_rule(64).expect("64-node Gauss-Hermite rule");
        let convolved = |x: f64| -> f64 {
            hermite
                .nodes
                .iter()
                .zip(&hermite.weights)
                .map(|(&node, &weight)| {
                    weight * integrand(x + tangent_sd * std::f64::consts::SQRT_2 * node)
                })
                .sum::<f64>()
                / std::f64::consts::PI.sqrt()
        };
        let reference = exact_orthant_expectation_of(&center, &ambient, &contrast, convolved);

        // What ships today: the moment-matched normal, with the tangent's
        // variance folded into it — which is exactly how the locscale rule
        // treats the same decomposition.
        let posterior_mean = contrast.dot(&correction.posterior_mean(&center));
        let corrected = correction.apply_to_covariance(&ambient);
        let posterior_variance =
            contrast.dot(&corrected.dot(&contrast)) + tangent_sd * tangent_sd;
        let normal_value = normal_expectation(posterior_mean, posterior_variance);

        let joint_error = (joint_value - reference).abs();
        let normal_error = (normal_value - reference).abs();
        eprintln!(
            "[2679] reference={reference:.12e} joint={joint_value:.12e} (err {joint_error:.3e}) \
             normal={normal_value:.12e} (err {normal_error:.3e})"
        );
        assert!(
            normal_error > 1.0e-4,
            "the fixture must leave the moment-matched normal measurably wrong, or the \
             comparison below is vacuous; got {normal_error:.3e}"
        );
        assert!(
            joint_error < 0.2 * normal_error,
            "the joint rule must be decisively closer to the exact pushforward than the \
             moment-matched normal: joint error {joint_error:.3e} vs normal error \
             {normal_error:.3e} against reference {reference:.12e}"
        );
    }
}
