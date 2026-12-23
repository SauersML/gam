use faer::Side;
use ndarray::{Array1, Array2};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;

use crate::model_types::{Dispersion, EstimationError};
use crate::strength_average::root_of;
use gam_linalg::faer_ndarray::FaerCholesky;
use gam_linalg::utils::stack_offsets;
use gam_terms::inference::smooth_score_test::WorkingModel;
use gam_problem::{
    FitStationarityEvidence, GlmLikelihoodSpec, InverseLink, LatentCLogLogState,
    LikelihoodScaleMetadata, LikelihoodSpec, LogLikelihoodNormalization, MixtureLinkSpec,
    BetaLogisticState, MixtureLinkState, ResponseFamily, StandardLink, StationarityRung,
};

pub fn dispersion_from_likelihood(
    likelihood: &GlmLikelihoodSpec,
    profiled_gaussian_standard_deviation: Option<f64>,
) -> Result<Dispersion, EstimationError> {
    use gam_problem::ResolvedLikelihoodScale as Scale;

    let invalid = |reason: String| {
        EstimationError::InvalidInput(format!(
            "cannot resolve response dispersion for {}: {reason}",
            likelihood.spec.response.name()
        ))
    };
    let dispersion = |phi, estimated| {
        let made = if estimated { Dispersion::estimated(phi) } else { Dispersion::known(phi) };
        made.map_err(|err| invalid(err.to_string()))
    };
    let resolved = likelihood
        .resolved_scale()
        .map_err(|error| invalid(error.to_string()))?;

    if !matches!(resolved, Scale::ProfiledGaussian)
        && profiled_gaussian_standard_deviation.is_some()
    {
        return Err(invalid(
            "a profiled Gaussian standard deviation was supplied for a non-profiled likelihood"
                .to_string(),
        ));
    }

    match resolved {
        Scale::ProfiledGaussian => {
            let standard_deviation = profiled_gaussian_standard_deviation.ok_or_else(|| {
                invalid(
                    "profiled Gaussian requires an explicit fitted standard deviation".to_string(),
                )
            })?;
            if !(standard_deviation.is_finite() && standard_deviation >= 0.0) {
                return Err(invalid(format!(
                    "profiled Gaussian standard deviation must be finite and non-negative, got {standard_deviation}"
                )));
            }
            let phi = standard_deviation * standard_deviation;
            if !phi.is_finite() || (standard_deviation > 0.0 && phi == 0.0) {
                return Err(invalid(format!(
                    "squared profiled Gaussian standard deviation is not representable: {standard_deviation}^2"
                )));
            }
            dispersion(phi, true)
        }
        Scale::FixedGaussian { phi } => dispersion(phi.value(), false),
        Scale::Unit | Scale::NegativeBinomial { .. } => Ok(Dispersion::UNIT),
        Scale::Gamma { scale: gam_problem::ResolvedGammaScale::Shape(shape), estimated } => {
            Dispersion::from_reciprocal(shape.value(), estimated)
                .map_err(|err| invalid(err.to_string()))
        }
        Scale::Gamma { scale: gam_problem::ResolvedGammaScale::Dispersion(phi), estimated }
        | Scale::Tweedie { phi, estimated }
        | Scale::Dispersion { phi, estimated } => dispersion(phi.value(), estimated),
        Scale::BetaPrecision { precision, estimated } => {
            let precision = precision.value();
            let phi = if precision >= 1.0 {
                let inv_precision = 1.0 / precision;
                inv_precision / (1.0 + inv_precision)
            } else {
                1.0 / (1.0 + precision)
            };
            dispersion(phi, estimated)
        }
        Scale::Unspecified => Err(invalid(
            "Royston-Parmar has no GLM scalar response dispersion".to_string(),
        )),
    }
}

/// ρ margin (in log-λ units) within which an outer smoothing coordinate
/// counts as railed against its box bound.
pub(crate) const CERTIFICATE_RAIL_MARGIN: f64 = 0.5;

/// Which exact test proved a rail face's first-order expansion positive.
///
/// Off a face `F` the criterion is `V_∞ + f(t) + O(|t|²)` with
/// `f(t) = ½tr((Σ_{j∈F} A_j/t_j)⁻¹C)`, `t_j = e^{−ρ_j} ≥ 0`. `f` is
/// homogeneous of degree one, so positivity on the closed orthant is
/// positivity on the simplex — and two of its cases are decided exactly.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FacePositivityRoute {
    /// `C ≻ 0`: every compression of `C` is positive definite, so `f > 0` for
    /// every weighting. Sufficient, not necessary.
    PositiveForm,
    /// The released ranges of the face penalties are linearly independent
    /// (`Σ_j rank A_j = q`). A congruence then block-diagonalizes every `A_j`
    /// at once, `f(t) = Σ_j c_j t_j` is exactly LINEAR, and `f > 0` on the
    /// simplex iff every identified `c_j > 0` — the KKT test at the face.
    IndependentRanges,
    /// The released ranges OVERLAP, so `f` is genuinely nonlinear and neither
    /// the per-axis slopes nor `C ≻ 0` decides it (both axis laws can be
    /// positive while a joint release descends). The weighted parallel sum
    /// `M(t) = (Σ_j A_j/t_j)⁻¹` is matrix-concave, so on the spectral split
    /// `C = C₊ − C₋` the expansion is a difference of concave functions; a
    /// simplicial branch-and-bound bounds it below on every cell (vertex values
    /// of the concave part, a tangent plane of the subtracted one) and proves
    /// `f > 0` on the whole simplex, each cell's bound clearing its own
    /// rounding band.
    SimplexBound,
    /// The ZERO-smoothing face (`λ_j → 0`, `j ∈ L`) of penalties whose ranges
    /// the surviving penalties already cover. There the criterion is jointly
    /// analytic in `λ_L` — no logdet rank changes as they vanish — so
    /// `V = V(0) + Σ_{j∈L} c′_j λ_j + O(|λ|²)` on the closed orthant, exactly
    /// linear at first order, and the face is a strict minimizer iff every
    /// `c′_j` clears its rounding band `τ_j` (the KKT test at `λ = 0`).
    CoveredZeroSmoothing,
}

/// What established a rail coordinate's tail law, and the standard it cleared (#2348).
///
/// The two routes apply different standards to different evidence, and their floors are not
/// comparable: one is a settlement radius on a measured estimate of `ĉ`, the other a
/// backward-error threshold on the smallest eigenvalue of a matrix.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum RailTailEvidence {
    /// PROVEN at the face. The `λ = ∞` limit was formed exactly and the criterion's first-order
    /// expansion off the face, `V = V_∞ + ½tr((Σ_j A_j/t_j)⁻¹C) + O(|t|²)` with `t_j =
    /// e^{−ρ_j}`, is strictly positive for every way of coming off it: every finite smoothing
    /// parameter on the face and on every sub-face, at once. [`FacePositivityRoute`] names the
    /// test that decided it.
    ///
    /// A coordinate whose own penalty releases nothing once the REST of the face is at `λ = ∞`
    /// is unidentified there: `V` does not depend on its smoothing parameter, and the proof
    /// derives `tail_constant = 0` for it exactly.
    AnalyticFaceProof {
        /// Which exact positivity test proved the face.
        route: FacePositivityRoute,
        /// The route's decisive statistic: `λ_min(C)` on
        /// [`FacePositivityRoute::PositiveForm`], the binding coordinate's
        /// analytic pencil constant `c_j` on
        /// [`FacePositivityRoute::IndependentRanges`], the binding simplex
        /// cell's lower bound on `f` on [`FacePositivityRoute::SimplexBound`],
        /// the binding coordinate's `λ`-slope `c′_j` on
        /// [`FacePositivityRoute::CoveredZeroSmoothing`].
        statistic: f64,
        /// The rounding band that statistic had to clear, from the measured
        /// error of forming `C` in floating point (never a tuned margin).
        band: f64,
    },
    /// MEASURED by probing back from the rail: the pencil constant
    /// `ĉ = ∓e^{±ρ}·∂V/∂ρ`, read off analytic gradients that each cleared their
    /// own rounding band, settled within those bands to a limit `c` with a
    /// derived settlement radius. The evidence is a window at finite `λ`, so a
    /// constant the radius cannot separate from zero is the instrument
    /// reporting itself rather than a tail law.
    ProbedTail {
        /// The rounding bound on the rail-most probe's gradient, from the
        /// measured magnitudes of the parts that gradient was summed from.
        gradient_band: f64,
        /// The settlement radius `R`: `|c − ĉ| ≤ R` for the reported constant.
        extrapolation_radius: f64,
    },
}

impl RailTailEvidence {
    /// Whether `tail_constant` is well formed for this route.
    ///
    /// A probed tail reads `ĉ` off a window of measured gradients, where a constant its
    /// settlement radius cannot separate from zero is noise. A proven face derives `ĉ` from the
    /// limit itself, and derives exactly zero for a coordinate the rest of the face has already
    /// pinned, which takes a face of two or more coordinates.
    pub fn admits(&self, tail_constant: f64) -> bool {
        if !tail_constant.is_finite() {
            return false;
        }
        match self {
            Self::AnalyticFaceProof {
                statistic, band, ..
            } => {
                // Re-check the proof's own inequality: `certifies()` may be
                // asked of a DESERIALIZED certificate, where these are only
                // numbers someone supplied.
                tail_constant >= 0.0
                    && statistic.is_finite()
                    && band.is_finite()
                    && *band >= 0.0
                    && *statistic > *band
            }
            Self::ProbedTail {
                gradient_band,
                extrapolation_radius,
            } => {
                // Deserialized certificates carry only numbers someone
                // supplied, so the settlement inequality is re-checked here.
                gradient_band.is_finite()
                    && *gradient_band >= 0.0
                    && extrapolation_radius.is_finite()
                    && *extrapolation_radius >= 0.0
                    && tail_constant > *extrapolation_radius
            }
        }
    }

    /// A short label naming the route, for logs and refusal summaries.
    pub fn route(&self) -> &'static str {
        match self {
            Self::AnalyticFaceProof { .. } => "analytic face proof",
            Self::ProbedTail { .. } => "probed tail",
        }
    }
}

/// An outer smoothing coordinate without an interior optimum, whose fit has reached the limit at
/// its rail within the tolerance (#2348, #2337 Thm 2.1). The numbers come from
/// `crate::rho_optimizer::asymptote_certificate::assess_coordinate`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RailCoordinate {
    /// The ρ-block index of the railed coordinate.
    pub index: usize,
    /// Which rail (`λ → ∞` upper, `λ → 0` lower) it is approaching.
    pub side: crate::rho_optimizer::asymptote_certificate::AsymptoteSide,
    /// The constant `ĉ` of the tail law `∂V/∂ρ = −ĉ·e^{−ρ}`: the limit measured by probing back
    /// from the rail, or `½tr((QᵀS_kQ)⁻¹QᵀCQ)` of the face proof. Zero for a coordinate that the
    /// rest of the face pins, on which the criterion does not depend.
    pub tail_constant: f64,
    /// The exact remaining criterion value-gap to the rail, `|∂V/∂ρ| = ĉ·e^{−ρ}`.
    pub value_gap: f64,
    /// The bound on remaining coefficient travel to the rail limit.
    pub estimand_travel_bound: f64,
    /// Which route established the tail. What a valid `tail_constant` is depends on it.
    pub evidence: RailTailEvidence,
}

/// The stationarity equation that certified an outer optimum.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum OuterStationarityCertificate {
    /// KKT-projected analytic objective gradient.
    AnalyticGradient {
        grad_norm: f64,
        projected_grad_norm: f64,
        bound: f64,
        /// Which rung produced `bound` (#2530), which alone doesn't say what standard it is: the
        /// bounds here span nine orders.
        rung: CertifiedRung,
    },
    /// The coordinates away from a rail are stationary. Each one whose gradient stays above the
    /// bound up to its rail has a confirmed exponential tail, and the fit is at its limit within
    /// the tolerance (#2348). `interior_projected_grad_norm` leaves the railed ones out and is
    /// compared with `bound`.
    AsymptoteRail {
        interior_projected_grad_norm: f64,
        bound: f64,
        /// Which rung produced `bound` (#2530).
        rung: CertifiedRung,
        rails: Vec<RailCoordinate>,
    },
}

impl OuterStationarityCertificate {
    pub fn raw_norm(&self) -> f64 {
        match self {
            Self::AnalyticGradient { grad_norm, .. } => *grad_norm,
            // The railed coordinates are certified by their tails and not by a small residual.
            Self::AsymptoteRail {
                interior_projected_grad_norm,
                ..
            } => *interior_projected_grad_norm,
        }
    }

    pub fn projected_norm(&self) -> f64 {
        match self {
            Self::AnalyticGradient {
                projected_grad_norm,
                ..
            } => *projected_grad_norm,
            Self::AsymptoteRail {
                interior_projected_grad_norm,
                ..
            } => *interior_projected_grad_norm,
        }
    }

    pub fn bound(&self) -> f64 {
        match self {
            Self::AnalyticGradient { bound, .. }
            | Self::AsymptoteRail { bound, .. } => *bound,
        }
    }

    /// The rung that produced [`Self::bound`] (#2530).
    pub fn rung(&self) -> &CertifiedRung {
        match self {
            Self::AnalyticGradient { rung, .. }
            | Self::AsymptoteRail { rung, .. } => rung,
        }
    }

    /// The certified asymptote rails, when this is an `AsymptoteRail`.
    pub fn rails(&self) -> &[RailCoordinate] {
        match self {
            Self::AsymptoteRail { rails, .. } => rails,
            _ => &[],
        }
    }
}

/// The gradient-residue floor's verdict on the interior curvature.
///
/// [`OuterCriterionCertificate::hessian_psd`] says whether the interior block is positive
/// semidefinite as assembled. This says whether its most negative direction can be told from zero
/// by the instrument that measured it, which may admit an optimum whose block is not.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CurvatureFloorClearance {
    /// Smallest eigenvalue of the interior (un-railed) sub-block, as assembled.
    pub interior_min_eigenvalue: f64,
    /// `max_k |g_k|` over the JUDGED coordinates. By Weyl this is the most
    /// negative curvature the floor can absorb:
    /// `λ_min(H) + min|g| ≤ λ_min(H + diag|g|) ≤ λ_min(H) + max|g|`.
    pub gradient_floor: f64,
    /// Smallest eigenvalue of `H + diag(|g|)` on the judged sub-block, the matrix whose sign
    /// decides `cleared` (#2748). The two fields above are the ends of the Weyl sandwich around
    /// it.
    pub floored_min_eigenvalue: f64,
    /// The measured curvature resolution `‖δH‖₂` (#2748): the maximum of the identities that
    /// are exactly zero in exact arithmetic (the symmetrization defect, the penalty-map
    /// invariance residual). `0.0` when neither could be taken; the arithmetic shift `√ε·max(1,
    /// max|H_ii|)` then decides.
    pub measured_resolution: f64,
    /// The shift the verdict was decided at (#2748): the larger of
    /// [`Self::measured_resolution`] and the arithmetic shift `√ε·max(1, max|H_ii|)`. A later
    /// layer that judges the same direction must use this one: the eigensolver's own backward
    /// error can be eight orders smaller, and would refuse what this certificate admitted.
    pub decided_at_resolution: f64,
    /// Whether `H + diag(|g|)` is positive semidefinite on that sub-block.
    pub cleared: bool,
}

/// One railed coordinate with the interval and margin it was judged against (#2530). The index
/// alone is no verdict: `ρ = 29.994` is railed against `[-30, 30]` and interior to `[-100,
/// 100]`, and the margin is capped by each coordinate's own width.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RailedCoordinateFact {
    /// Index into the θ vector — the same index that appears in
    /// `lambdas_railed` when the coordinate is in the ρ block.
    pub index: usize,
    /// The coordinate's value at the certified point.
    pub theta: f64,
    /// Lower box bound it was tested against.
    pub lower: f64,
    /// Upper box bound it was tested against.
    pub upper: f64,
    /// The width-capped margin in force for THIS coordinate.
    pub margin: f64,
    /// What the bound it is railed at is (#2954).
    pub face: RailFaceKind,
}

/// The kind of box face a railed coordinate sits on (#2954, #2627).
///
/// A minimum on a face certifies only where the face belongs to the model. A bound on ρ that a
/// route derives from the term's limit model does (#2812): there the degrees of freedom of every
/// direction are those of λ → ∞ (the null-space fit) or λ → 0 (the unpenalized one), to the
/// resolution of the criterion's gradient. Any other bound says where numbers end or where a route
/// stopped, and a projected gradient of zero there says nothing about the data.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RailFaceKind {
    /// A bound the route derived from the term's limit model.
    LimitModel,
    /// A literal bound: box-KKT does not certify here.
    Representability,
}

impl std::fmt::Display for RailedCoordinateFact {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "#{} theta={:.6e} box=[{:.6e}, {:.6e}] margin={:.3e}",
            self.index, self.theta, self.lower, self.upper, self.margin
        )
    }
}

/// The rung a certificate was decided against (#2530). It owns its label, because a stored fit
/// can't be read back into the `&'static str` of [`StationarityRung::label`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CertifiedRung {
    /// Stable rung label, e.g. `"curvature-resolvability"`.
    pub label: String,
    /// Whether this rung is the derived resolvability standard rather than a
    /// gradient-magnitude substitute.
    pub derived_standard: bool,
}

impl From<StationarityRung> for CertifiedRung {
    fn from(rung: StationarityRung) -> Self {
        Self {
            label: rung.label.to_string(),
            derived_standard: rung.derived_standard,
        }
    }
}

impl std::fmt::Display for CertifiedRung {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "rung={} derived_standard={}",
            self.label, self.derived_standard
        )
    }
}

/// What curvature evidence a certificate has (#2561). Only [`Self::Measured`] with `psd: false`
/// is a negative verdict; every other state passes.
///
/// Serializes as an `Option<bool>` under the key `hessian_psd`, a published Python contract
/// (`gamfit/_summary.py`) whose domain is `null | true | false`. Every unmeasured state reloads
/// as `NotAvailable`, which loses nothing that decides acceptance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(from = "Option<bool>", into = "Option<bool>")]
pub enum CurvatureEvidence {
    /// A Hessian existed at the certified point and was tested.
    Measured { psd: bool },
    /// A screening pass declined to spend the order-four ladder. A certificate
    /// minted at `CertificationFidelity::Mint` must never carry this.
    NotSpent,
    /// The route exposes no analytic Hessian, so there was nothing to test.
    NotAvailable,
    /// No outer coordinate, so there is no curvature to ask about. [`Self::NotAvailable`] is a
    /// question that could not be answered.
    NoEstimand,
    /// A measured negative direction along which the criterion does not fall (#2612).
    ///
    /// The trial steps along the eigenvector go from one e-fold down to the step whose predicted
    /// decrease `½|λ_min|α²` reaches the criterion's resolution, so they cover every step that
    /// predicts something visible. This says that the matrix is wrong there and not that the point
    /// is a minimum, so it is not [`Self::Measured`] with `psd: true`.
    CriterionContradicted,
    /// A measured negative direction whose claim the criterion can't resolve at any step (#3036):
    /// even the largest predicts a decrease under its resolution, so none was tried. Admissible,
    /// like a direction inside the gradient-residue floor.
    CriterionUnresolvable,
    /// A Hessian existed, but the model does not publish the terms `missing` names, so the
    /// matrix's signature settles nothing about the criterion's.
    Incomplete {
        // The type is stored as `Option<bool>`. Without this the derive asks for `'de: 'static`.
        #[serde(skip)]
        missing: &'static str,
    },
}

impl CurvatureEvidence {
    /// The raw PSD verdict when one was measured, `None` otherwise: what the
    /// published `hessian_psd` surface shows.
    pub fn psd(self) -> Option<bool> {
        match self {
            Self::Measured { psd } => Some(psd),
            Self::NotSpent
            | Self::NotAvailable
            | Self::NoEstimand
            | Self::CriterionContradicted
            | Self::CriterionUnresolvable
            | Self::Incomplete { .. } => None,
        }
    }

    /// Whether the criterion withdrew a measured negative direction, by contradicting it (#2612) or
    /// because it can't resolve it (#3036). The matrix is then wrong along it by at least
    /// `|λ_min|`, at the criterion's resolution.
    pub fn withdrawn_by_criterion(self) -> bool {
        match self {
            Self::CriterionContradicted | Self::CriterionUnresolvable => true,
            Self::Measured { .. }
            | Self::NotSpent
            | Self::NotAvailable
            | Self::NoEstimand
            | Self::Incomplete { .. } => false,
        }
    }

    /// Build from a raw optional measurement: `Some` was measured, `None` means the route had
    /// no analytic Hessian to test. Sites that mean [`Self::NotSpent`] or [`Self::NoEstimand`]
    /// must say so explicitly.
    pub(crate) fn from_measurement(psd: Option<bool>) -> Self {
        match psd {
            Some(psd) => Self::Measured { psd },
            None => Self::NotAvailable,
        }
    }
}

impl From<Option<bool>> for CurvatureEvidence {
    fn from(psd: Option<bool>) -> Self {
        Self::from_measurement(psd)
    }
}

impl From<CurvatureEvidence> for Option<bool> {
    fn from(evidence: CurvatureEvidence) -> Self {
        evidence.psd()
    }
}

impl std::fmt::Display for CurvatureEvidence {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // `yes`/`NO` are asserted on downstream (run_plan_tests) and read by
        // humans in refusal text; they must not drift.
        f.write_str(match self {
            Self::Measured { psd: true } => "yes",
            Self::Measured { psd: false } => "NO",
            Self::NotSpent => "not-spent",
            Self::NotAvailable => "n/a",
            Self::NoEstimand => "no-estimand",
            Self::CriterionContradicted => "criterion-contradicted",
            Self::CriterionUnresolvable => "criterion-unresolvable",
            Self::Incomplete { .. } => "not-checked",
        })
    }
}

/// What second-order admissibility a certificate can claim (#2578). `Unevaluated` is the
/// absence of evidence: it does not refuse, because a route with no analytic Hessian
/// (the support-sparse grouped-LAML lane) is legitimate, but a consumer that
/// needs a second-order guarantee can tell it from `Admissible`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CurvatureAdmissibility {
    /// A Hessian existed at the certified point and it is admissible: measured
    /// PSD, or measured indefinite with its most negative direction below the
    /// instrument's own resolution.
    Admissible,
    /// A Hessian existed and it is indefinite by more than the floor allows.
    /// `floor_consulted` records whether a floor verdict was available at all,
    /// so the refusal can say whether the negative direction was judged against
    /// a resolution or simply taken at face value.
    Inadmissible { floor_consulted: bool },
    /// No curvature question was answered here, and this is why.
    Unevaluated { evidence: CurvatureEvidence },
    /// The criterion does not fall along the reported negative direction
    /// ([`CurvatureEvidence::CriterionContradicted`], #2612). That shows no minimum, and it takes
    /// away the evidence against one.
    CriterionContradicted,
}

impl std::fmt::Display for CurvatureAdmissibility {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Admissible => f.write_str("admissible"),
            Self::Inadmissible { floor_consulted } => write!(
                f,
                "INADMISSIBLE (floor {})",
                if *floor_consulted {
                    "consulted, not cleared"
                } else {
                    "not available"
                }
            ),
            Self::Unevaluated { evidence } => write!(f, "unevaluated ({evidence})"),
            Self::CriterionContradicted => f.write_str(
                "CONTRADICTED (the criterion does not fall along the reported negative direction)",
            ),
        }
    }
}

/// Analytic optimality certificate at the returned optimum (#934), from the analytic objective
/// alone: whether the KKT-projected stationarity equation vanishes here
/// ([`Self::is_stationary`]), whether the outer curvature is admissible for a minimum
/// ([`Self::curvature_verdict`]), and which smoothing coordinates railed to a box bound
/// (`lambdas_railed`). A certificate that fails rejects the fit as non-convergence.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OuterCriterionCertificate {
    pub stationarity: OuterStationarityCertificate,
    /// What curvature evidence this certificate has, and why it has no more
    /// than that (#2561). Serializes as the optional bool `hessian_psd`; read
    /// the raw verdict through [`Self::hessian_psd`].
    #[serde(rename = "hessian_psd")]
    pub curvature: CurvatureEvidence,
    /// Leading smoothing coordinates (ρ block) pinned within
    /// `CERTIFICATE_RAIL_MARGIN` of either box bound at the optimum.
    pub lambdas_railed: Vec<usize>,
    /// The interval and margin each railed coordinate was judged against
    /// (#2530). Empty when nothing is railed.
    pub railed_facts: Vec<RailedCoordinateFact>,
    /// The gradient-residue floor's verdict on that curvature, where it was computed.
    pub curvature_floor: Option<CurvatureFloorClearance>,
    /// The Newton steps the mint took from the point the search handed over
    /// before this certificate judged it (#2954). `None` when none were taken.
    pub newton_polish: Option<NewtonPolishRecord>,
    /// How far the reported criterion value can lie above the minimum (#3331). `Some` only where a
    /// Newton decrement was formed at the point: a bound on the gradient bounds the slope and not
    /// the value.
    pub criterion_error: Option<CriterionErrorBound>,
    /// The rounding band of the criterion value at the certified point, whatever the verdict. The
    /// value plus this band is an upper bound of the minimum also where nothing bounds the decrease
    /// left. `None` where the producer measured no band.
    pub value_band: Option<f64>,
}

/// The error of the certified criterion value (#3331), in the criterion's own units. The criteria
/// of two fits are told apart only outside the sum of both fits' bounds.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CriterionErrorBound {
    /// `λ̂² + band_λ²`: the Newton decrement's bound on `V(ρ̂) − min V` with its own rounding. The
    /// value can lie this far above the minimum.
    pub decrease_left: f64,
    /// The rounding of `V(ρ̂)` itself, in either direction.
    pub value_band: f64,
}

/// The Newton steps a mint took before it certified (#2954).
///
/// Its verdict is stricter than any stop of a search, so the point a search hands over can leave a
/// decrease that the arithmetic resolves. The mint steps on the free coordinates while each step
/// lowers the criterion by more than its band and the decrement shrinks, and judges the point it
/// reaches. Where the decrease left is resolvable and that of a step is not, the last step is a
/// settling step whose point must certify. A coordinate whose steps toward its bound shrink slower
/// than Newton's quadratic rate is railed there if that lowers the criterion by more than its band,
/// and the others are polished on that face.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NewtonPolishRecord {
    /// `λ̂²` at the point the search handed over.
    pub lambda_sq_before: f64,
    /// `λ̂²` at the point this certificate judged.
    pub lambda_sq_after: f64,
    /// The criterion decrease each accepted step bought, in order. A settling
    /// step's is within the band and may be negative.
    pub decreases: Vec<f64>,
    /// Whether the last step was a settling step (#3012): the decrease left to
    /// the minimum was resolvable, the full step's own model decrease was not.
    pub settled: bool,
    /// The coordinates the polish railed, in order.
    pub rails: Vec<NewtonPolishRail>,
    /// The θ point the search handed over, where the polish began.
    pub entry: Vec<f64>,
}

/// One coordinate a mint's polish moved to its box bound (#2954).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NewtonPolishRail {
    /// The θ coordinate railed.
    pub index: usize,
    /// Its value before the rail, and the bound it was moved to.
    pub from: f64,
    pub to: f64,
    /// `V(from) − V(to)`, never negative.
    pub decrease: f64,
    /// How many Newton steps the polish had taken before this rail.
    pub steps_before: usize,
    /// The kind of face it was railed at. A polish rails only at a limit model.
    pub face: RailFaceKind,
}

impl OuterCriterionCertificate {
    /// First-order (KKT) stationarity: the projected analytic gradient clears
    /// its declared bound.
    pub fn is_stationary(&self) -> bool {
        self.stationarity.projected_norm().is_finite()
            && self.stationarity.projected_norm() <= self.stationarity.bound()
    }

    /// The coordinates without a finite variance (#2337 Thm 2.3): those at a bound of the box, and
    /// those certified on a rail by the law of their tail.
    pub fn coordinates_at_a_rail(&self) -> Vec<usize> {
        let certified = self.stationarity.rails().iter().map(|rail| rail.index);
        self.lambdas_railed.iter().copied().chain(certified).collect()
    }

    /// The raw PSD verdict, `None` when no curvature question was answered.
    /// Ask [`Self::curvature`] directly to learn WHY there is no verdict.
    pub fn hessian_psd(&self) -> Option<bool> {
        self.curvature.psd()
    }

    /// Second-order admissibility: a certified optimum must not sit on genuinely indefinite
    /// analytic curvature. A nearby box rail is only a diagnostic; it cannot waive negative
    /// curvature in unrelated free directions. `Unevaluated` does not refuse; a caller that
    /// needs a second-order guarantee asks for `Admissible` (#2578).
    pub fn curvature_verdict(&self) -> CurvatureAdmissibility {
        match self.curvature {
            CurvatureEvidence::Measured { psd: true } => CurvatureAdmissibility::Admissible,
            CurvatureEvidence::Measured { psd: false } => {
                // Only here does the floor say whether the negative direction could be told from
                // zero.
                let cleared = self
                    .curvature_floor
                    .is_some_and(|clearance| clearance.cleared);
                if cleared {
                    CurvatureAdmissibility::Admissible
                } else {
                    CurvatureAdmissibility::Inadmissible {
                        floor_consulted: self.curvature_floor.is_some(),
                    }
                }
            }
            CurvatureEvidence::CriterionContradicted => {
                CurvatureAdmissibility::CriterionContradicted
            }
            CurvatureEvidence::CriterionUnresolvable => CurvatureAdmissibility::Admissible,
            evidence @ (CurvatureEvidence::NotSpent
            | CurvatureEvidence::NotAvailable
            | CurvatureEvidence::NoEstimand
            | CurvatureEvidence::Incomplete { .. }) => CurvatureAdmissibility::Unevaluated { evidence },
        }
    }

    /// Whether the second-order conjunct does not refuse this certificate, the shape
    /// [`Self::refusal`] needs. That is weaker than having been found admissible (#2578).
    pub(crate) fn curvature_not_refused(&self) -> bool {
        !matches!(
            self.curvature_verdict(),
            CurvatureAdmissibility::Inadmissible { .. }
        )
    }

    /// Whether the certificate accepts the returned point as a constrained minimum. `false`
    /// rejects the fit with typed non-convergence.
    pub fn certifies(&self) -> bool {
        self.refusal().is_none()
    }

    /// Which conjunct refused, or `None` when the certificate accepts (#2550). The conjuncts
    /// are tried in the order of the match, and the first that fails is reported.
    pub fn refusal(&self) -> Option<CertificationRefusal> {
        if !self.stationarity.raw_norm().is_finite()
            || self.stationarity.raw_norm() < 0.0
            || self.stationarity.projected_norm() < 0.0
        {
            return Some(CertificationRefusal::UnusableNorms {
                raw: self.stationarity.raw_norm(),
                projected: self.stationarity.projected_norm(),
            });
        }
        if !self.stationarity.bound().is_finite() || self.stationarity.bound() < 0.0 {
            return Some(CertificationRefusal::UnusableBound {
                bound: self.stationarity.bound(),
            });
        }
        if let Some(malformed) = self.first_malformed_rail() {
            return Some(malformed);
        }
        if !self.is_stationary() {
            return Some(CertificationRefusal::NotStationary {
                projected: self.stationarity.projected_norm(),
                bound: self.stationarity.bound(),
            });
        }
        if let CurvatureAdmissibility::Inadmissible { floor_consulted } = self.curvature_verdict() {
            return Some(CertificationRefusal::InadmissibleCurvature {
                floor_consulted,
                floor: self.curvature_floor,
            });
        }
        None
    }

    /// The first rail that fails its own route's admissibility, named.
    ///
    /// An `AsymptoteRail` certificate needs at least one rail, and every rail finite facts,
    /// non-negative gaps and a pencil constant its route admits ([`RailTailEvidence::admits`]).
    /// Other certificates pass.
    fn first_malformed_rail(&self) -> Option<CertificationRefusal> {
        let OuterStationarityCertificate::AsymptoteRail { rails, .. } = &self.stationarity else {
            return None;
        };
        if rails.is_empty() {
            return Some(CertificationRefusal::NoRailOnRailCertificate);
        }
        rails.iter().find_map(|rail| {
            let fault = if !rail.evidence.admits(rail.tail_constant) {
                RailFault::TailConstantRefusedByRoute
            } else if !(rail.value_gap.is_finite() && rail.value_gap >= 0.0) {
                RailFault::UnusableValueGap
            } else if !(rail.estimand_travel_bound.is_finite() && rail.estimand_travel_bound >= 0.0)
            {
                RailFault::UnusableTravelBound
            } else {
                return None;
            };
            Some(CertificationRefusal::MalformedRail {
                index: rail.index,
                route: rail.evidence.route(),
                tail_constant: rail.tail_constant,
                fault,
            })
        })
    }

    /// Whether every audited fact is clean (stationary, PSD-or-untracked
    /// curvature, no railed smoothing coordinate) — the report-level verdict.
    pub fn is_clean(&self) -> bool {
        self.certifies()
            && !matches!(
                self.curvature,
                CurvatureEvidence::Measured { psd: false } | CurvatureEvidence::Incomplete { .. }
            )
            && self.lambdas_railed.is_empty()
    }

    /// One-line human-readable rendering for logs and reports.
    pub fn summary(&self) -> String {
        let stationarity = match &self.stationarity {
            OuterStationarityCertificate::AnalyticGradient {
                grad_norm,
                projected_grad_norm,
                bound,
                rung,
            } => format!(
                "gradient |g|={grad_norm:.3e} |Pg|={projected_grad_norm:.3e} bound={bound:.3e} ({rung})"
            ),
            OuterStationarityCertificate::AsymptoteRail {
                interior_projected_grad_norm,
                bound,
                rung,
                rails,
            } => {
                let rail_summary = rails
                    .iter()
                    .map(|rail| {
                        format!(
                            "#{}{} ĉ={:.3e} gap={:.3e} travel={:.3e} via {}",
                            rail.index,
                            match rail.side {
                                crate::rho_optimizer::asymptote_certificate::AsymptoteSide::Upper =>
                                    "↑",
                                crate::rho_optimizer::asymptote_certificate::AsymptoteSide::Lower =>
                                    "↓",
                            },
                            rail.tail_constant,
                            rail.value_gap,
                            rail.estimand_travel_bound,
                            rail.evidence.route(),
                        )
                    })
                    .collect::<Vec<_>>()
                    .join(", ");
                format!(
                    "asymptote-rail |Pg_interior|={interior_projected_grad_norm:.3e} bound={bound:.3e} ({rung}) rails=[{rail_summary}]"
                )
            }
        };
        let railed = if self.railed_facts.is_empty() {
            format!("{:?}", self.lambdas_railed)
        } else {
            format!(
                "{:?} [{}]",
                self.lambdas_railed,
                self.railed_facts
                    .iter()
                    .map(|fact| fact.to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        };
        let verdict = match self.refusal() {
            None => "stationary".to_string(),
            Some(refusal) => refusal.to_string(),
        };
        // A `psd=false` that was admitted was admitted by the gradient-residue floor, so the
        // line shows the numbers that admitted it (#2748). The smoothing correction judges the
        // same direction again and prints its own when it refuses.
        let curvature_detail = match (self.curvature, self.curvature_floor) {
            (CurvatureEvidence::Measured { psd: false }, Some(clearance)) => format!(
                " (cleared={} λ_min(H)={:.6e} λ_min(H+diag|g|)={:.6e} max_k|g_k|={:.6e} \
                 measured_resolution={:.6e} decided_at={:.6e})",
                clearance.cleared,
                clearance.interior_min_eigenvalue,
                clearance.floored_min_eigenvalue,
                clearance.gradient_floor,
                clearance.measured_resolution,
                clearance.decided_at_resolution,
            ),
            (CurvatureEvidence::Incomplete { missing }, _) => format!(" (missing: {missing})"),
            _ => String::new(),
        };
        format!(
            "{stationarity} hessian_psd={}{curvature_detail} railed={} → {verdict}",
            self.curvature, railed,
        )
    }
}

/// Which conjunct of [`OuterCriterionCertificate::certifies`] refused. Every rendering of a
/// non-certifying verdict is built from this, so none can name a cause that was not tested
/// (#2550).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CertificationRefusal {
    /// A stationarity norm is non-finite or negative — no comparison is
    /// possible, so nothing downstream of it was tested.
    UnusableNorms { raw: f64, projected: f64 },
    /// The bound the norms would be compared against is non-finite or negative.
    UnusableBound { bound: f64 },
    /// A rail certificate carrying no rail at all. Deserialization can produce
    /// this; a mint cannot.
    NoRailOnRailCertificate,
    /// A rail whose certified facts its own route does not admit.
    MalformedRail {
        index: usize,
        route: &'static str,
        tail_constant: f64,
        fault: RailFault,
    },
    /// The projected norm exceeds its bound: the point is not a stationary
    /// point of the outer problem.
    NotStationary { projected: f64, bound: f64 },
    /// Measured indefinite curvature that no floor clearance excused. **The
    /// only variant permitted to speak about curvature.**
    InadmissibleCurvature {
        floor_consulted: bool,
        /// The clearance actually consulted, so the refusal can say by how much
        /// the floor missed rather than only that it did. `None` when no floor
        /// was consulted at all.
        floor: Option<CurvatureFloorClearance>,
    },
}

/// Which of a rail's certified facts its route refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RailFault {
    /// The pencil constant is outside what this rail's route admits. The rule
    /// is the route's, not a fixed `ĉ > 0`.
    TailConstantRefusedByRoute,
    UnusableValueGap,
    UnusableTravelBound,
}

impl std::fmt::Display for RailFault {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::TailConstantRefusedByRoute => "pencil constant not admitted by its route",
            Self::UnusableValueGap => "non-finite or negative value gap",
            Self::UnusableTravelBound => "non-finite or negative estimand travel bound",
        })
    }
}

impl std::fmt::Display for CertificationRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnusableNorms { raw, projected } => write!(
                f,
                "UNUSABLE STATIONARITY NORMS (|g|={raw:.3e}, |Pg|={projected:.3e})"
            ),
            Self::UnusableBound { bound } => {
                write!(f, "UNUSABLE STATIONARITY BOUND ({bound:.3e})")
            }
            Self::NoRailOnRailCertificate => f.write_str("RAIL CERTIFICATE CARRIES NO RAIL"),
            Self::MalformedRail {
                index,
                route,
                tail_constant,
                fault,
            } => write!(
                f,
                "MALFORMED RAIL #{index} via {route}: {fault} (ĉ={tail_constant:.3e})"
            ),
            Self::NotStationary { projected, bound } => write!(
                f,
                "NOT STATIONARY (|Pg|={projected:.3e} > bound={bound:.3e})"
            ),
            // Refusal texts downstream are asserted on this wording.
            Self::InadmissibleCurvature {
                floor_consulted,
                floor,
            } => {
                f.write_str("INDEFINITE CURVATURE AT INTERIOR OPTIMUM")?;
                if *floor_consulted {
                    f.write_str(" (curvature floor did not clear)")?;
                }
                // Without the measured quantities a reader cannot tell a genuine saddle from a
                // negative eigenvalue at the noise floor of a nearly flat direction, and the
                // two call for opposite responses.
                if let Some(clearance) = floor {
                    write!(
                        f,
                        " [interior lambda_min={:.3e}, gradient_floor={:.3e}, \
                         floored lambda_min={:.3e} (this is the one the verdict was taken on), \
                         measured resolution={:.3e}]",
                        clearance.interior_min_eigenvalue,
                        clearance.gradient_floor,
                        clearance.floored_min_eigenvalue,
                        clearance.measured_resolution
                    )?;
                }
                Ok(())
            }
        }
    }
}

/// Proof that both optimization layers of a fitted model reached certified optima.
///
/// The fields are private and reading a stored one checks it again, so nobody can make this proof
/// from status flags. A [`UnifiedFitResult`] owns one: that it exists is the verdict.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(try_from = "SerializedFitConvergenceEvidence")]
pub struct FitConvergenceEvidence {
    inner_status: crate::pirls::PirlsStatus,
    outer_iterations: usize,
    outer: FitOuterConvergenceEvidence,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
enum FitOuterConvergenceEvidence {
    /// No smoothing coordinate was optimized. There is no outer stationarity
    /// equation to solve, so a converged inner mode is the complete proof.
    Fixed,
    /// Analytic constrained-stationarity/curvature proof at the selected rho.
    Analytic(OuterCriterionCertificate),
}

#[derive(Deserialize)]
struct SerializedFitConvergenceEvidence {
    inner_status: crate::pirls::PirlsStatus,
    outer_iterations: usize,
    outer: FitOuterConvergenceEvidence,
}

/// Reading a stored fit can't weaken what assembling one requires: a stalled checkpoint is a
/// diagnostic, not a model.
impl TryFrom<SerializedFitConvergenceEvidence> for FitConvergenceEvidence {
    type Error = String;

    fn try_from(stored: SerializedFitConvergenceEvidence) -> Result<Self, String> {
        let SerializedFitConvergenceEvidence { inner_status, outer_iterations, outer } = stored;
        if !inner_status.is_converged() {
            return Err(format!("inner optimizer status {inner_status:?} is not converged"));
        }
        match &outer {
            FitOuterConvergenceEvidence::Fixed if outer_iterations != 0 => {
                return Err(format!(
                    "fixed-outer convergence evidence cannot carry {outer_iterations} outer \
                     iterations"
                ));
            }
            FitOuterConvergenceEvidence::Analytic(certificate) if !certificate.certifies() => {
                return Err(format!(
                    "analytic outer convergence evidence does not certify: {}",
                    certificate.summary()
                ));
            }
            FitOuterConvergenceEvidence::Fixed | FitOuterConvergenceEvidence::Analytic(_) => {}
        }
        Ok(Self { inner_status, outer_iterations, outer })
    }
}

impl FitConvergenceEvidence {
    /// The diagnostic terminal status of the certified inner solve.
    pub fn inner_status(&self) -> crate::pirls::PirlsStatus {
        self.inner_status
    }

    /// Number of outer iterations covered by this proof.
    pub fn outer_iterations(&self) -> usize {
        self.outer_iterations
    }

    /// Analytic outer certificate, or `None` when no outer coordinate existed.
    pub fn outer_certificate(&self) -> Option<&OuterCriterionCertificate> {
        match &self.outer {
            FitOuterConvergenceEvidence::Fixed => None,
            FitOuterConvergenceEvidence::Analytic(certificate) => Some(certificate),
        }
    }
}

#[derive(Clone, Debug)]
pub struct FitOptions {
    pub latent_cloglog: Option<LatentCLogLogState>,
    pub mixture_link: Option<MixtureLinkSpec>,
    pub optimize_mixture: bool,
    pub beta_logistic: Option<BetaLogisticState>,
    pub optimize_beta_logistic: bool,
    pub compute_inference: bool,
    pub max_iter: usize,
    pub tol: f64,
    pub nullspace_dims: Vec<usize>,
    pub linear_constraints: Option<crate::pirls::LinearInequalityConstraints>,
    /// Use Jeffreys/Firth bias reduction for supported likelihoods. The baseline fit, the search,
    /// the refits and the inference must all be told the same, or they optimize different targets.
    pub firth_bias_reduction: bool,
    /// Prior on the smoothing parameters, added to the criterion. `Flat` leaves
    /// it plain REML/LAML.
    pub rho_prior: gam_problem::RhoPrior,
    /// Fit for the evidence alone: the search ends at its certified Laplace
    /// optimum and integrates no skewed directions. A fit under inequality
    /// constraints stays at its mode and forms no moments of its posterior. The
    /// basis-growth loop compares sizes by that evidence and returns none of
    /// these fits.
    pub evidence_only: bool,
    /// Where the search starts, one entry per penalty block, when an earlier fit
    /// of the same terms left it: `ln(λ/c)`, `c` the scale the block's penalty was
    /// normalized by. That is the strength of the penalty itself, which a nested
    /// basis of another size shares and the normalized `λ` does not. An entry that
    /// is not finite is not known, and the search places it as in a first fit.
    pub start_log_strengths: Option<Vec<f64>>,
    /// The likelihood that fit ended at. Where this one searches the shape of its link, or the
    /// parameters of its likelihood, beside the strengths, it starts from the values there.
    pub start_likelihood: Option<LikelihoodSpec>,
    /// The fit is only where another search starts. Its own search stops at the first
    /// certified point. It integrates no skewed directions and does not follow the
    /// criterion along level smoothing parameters: the later search does that at its own
    /// end, on the model that is published.
    pub preliminary: bool,
}

impl Default for FitOptions {
    fn default() -> Self {
        Self {
            latent_cloglog: None,
            mixture_link: None,
            optimize_mixture: false,
            beta_logistic: None,
            optimize_beta_logistic: false,
            compute_inference: true,
            max_iter: 100,
            tol: 1e-6,
            nullspace_dims: Vec::new(),
            linear_constraints: None,
            firth_bias_reduction: false,
            rho_prior: gam_problem::RhoPrior::default(),
            evidence_only: false,
            start_log_strengths: None,
            start_likelihood: None,
            preliminary: false,
        }
    }
}

/// Why a fit that could have published a coefficient covariance did not (gam#2718, gam#2484).
///
/// A bare `None` on [`UnifiedFitResult::covariance_conditional`] or
/// [`UnifiedFitResult::covariance_corrected`] means not requested or not computed. This is
/// `Some` only when a fit reached a point where a covariance was expected, could not stand
/// behind one, and published its point estimates anyway. A covariance known to be too narrow
/// would look like a corrected one to every reader.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "reason", rename_all = "kebab-case")]
pub enum CovarianceDeclined {
    /// A Bernoulli marginal-slope fit whose latent score was calibrated on the same data, with a
    /// latent measure that is not `StandardNormal` and without a derivative of what a row owes to
    /// the other rows' `zeta_j` (gam#2484).
    ///
    /// A `global-empirical` measure has that derivative in closed form: its equal-mass bins are cut
    /// by cumulative weight, and the allocation is constant in `zeta`. A `local-empirical` one
    /// comes only from a saved model and keeps no record of the allocation. Where a bin boundary
    /// cuts a group of tied `zeta`, the derivatives from the left and the right differ.
    BmsGeneratedRegressorLatentMeasureNotStandardNormal {
        /// The measure the adequacy gate selected instead, as named by
        /// `LatentMeasureKind`: `global-empirical` or `local-empirical`.
        latent_measure: String,
        /// Which channel this fit's shape or data could not supply. Not named
        /// `reason`: that is this enum's serde tag.
        unavailable_channel: String,
    },
    /// A survival marginal-slope fit with such a calibration whose family has no derivative of a
    /// row's score in its `zeta_i` (gam#2768). With several scores the shared-slope kernel sees
    /// only their sum, and a law of the scores may have no derivative in them.
    SurvivalMarginalSlopeGeneratedRegressorSensitivityUnavailable {
        /// The family's own account of which channel it could not produce.
        /// Not named `reason`: that is this enum's serde tag.
        unavailable_channel: String,
        /// The coefficient covariance given the fitted first stage. A
        /// posterior-mean point integrates it; an interval must not.
        given_first_stage: Array2<f64>,
    },
    /// A Bernoulli marginal-slope fit with such a calibration and a residual repair block
    /// (gam#2924) whose joint `(z, r)` covariance went over to the conditional `Σ(a)` (gam#2985).
    ///
    /// `Σ(a)` is fitted on the calibrated score, so every `zeta_j` moves every row's anchor through
    /// it, and that derivative is not supplied. The pooled covariance has it, and the fit's
    /// covariance is then corrected.
    BmsGeneratedRegressorResidualRepairChannelUnavailable {
        /// Which channel is missing. Not named `reason`: that is this enum's
        /// serde tag.
        unavailable_channel: String,
    },
    /// An expectile fit whose inner solve published no dense covariance: the memory governor
    /// refused it, or inference was not computed.
    ///
    /// The covariance of an expectile is the penalized Newey–Powell sandwich
    /// `H⁻¹(c·Xᵀdiag(w²r²)X + φ̂S_λ)H⁻¹`, which needs all of `Vb`. The diagonal of the Gaussian
    /// working model would cover too little under its name.
    ExpectileSandwichRequiresDenseCovariance {
        /// Coefficient count whose dense covariance was not admitted.
        coefficients: usize,
    },
}

impl CovarianceDeclined {
    /// The reason in words, for a command line or an error.
    pub fn explain(&self) -> String {
        let first_stage = |fit: String, channel: &str, issue: &str| {
            format!(
                "no coefficient covariance was published for this {fit}: its latent score was \
                 calibrated on the same data, and the correction for that (Murphy and Topel) needs \
                 the whole derivative of the coefficients' score in the latent score, of which a \
                 part is missing: {channel}. A covariance without the correction leaves out the \
                 uncertainty of the calibration, so its intervals would be too narrow, and nothing \
                 would tell them from corrected ones. The point estimates are unaffected and are \
                 published. See {issue}."
            )
        };
        match self {
            Self::BmsGeneratedRegressorLatentMeasureNotStandardNormal {
                latent_measure,
                unavailable_channel,
            } => first_stage(
                format!("bernoulli marginal-slope fit with a `{latent_measure}` latent measure"),
                unavailable_channel,
                "gam#2484",
            ),
            Self::SurvivalMarginalSlopeGeneratedRegressorSensitivityUnavailable {
                unavailable_channel,
                ..
            } => first_stage(
                "survival marginal-slope fit".to_string(),
                unavailable_channel,
                "gam#2768",
            ),
            Self::BmsGeneratedRegressorResidualRepairChannelUnavailable {
                unavailable_channel,
            } => first_stage(
                "bernoulli marginal-slope fit with a residual repair block (gam#2924)".to_string(),
                unavailable_channel,
                "gam#2985",
            ),
            Self::ExpectileSandwichRequiresDenseCovariance { coefficients } => format!(
                "no coefficient covariance was published for this expectile fit: its inner solve \
                 published no dense covariance of its {coefficients} coefficients (the memory \
                 governor did not admit it, or inference was not computed), and the Newey-Powell \
                 sandwich corrects that whole matrix. The standard errors of the Gaussian working \
                 model would be too small wherever the noise is large, because the asymmetric \
                 weights are not inverse variances. The point estimates are unaffected and are \
                 published."
            ),
        }
    }
}

/// A check for a basin lower than the one a certified outer search reached (#1561, #1464), run by
/// [`crate::rho_optimizer::probe_face_for_a_lower_basin`].
///
/// A certified optimum is a local minimum. The criterion is read once more, with one inner solve,
/// at a face of the search box: the least-penalized face on the standard REML path, or the one
/// opposite a railed curvature κ̂. A lower value there proves a lower basin, and a second certified
/// search runs from the face. The lower of the two optima is published.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FaceProbe {
    /// The face the criterion was read at.
    pub face_rho: Vec<f64>,
    /// The criterion at the face, or why its inner solve refused it.
    pub face: FaceValue,
    /// The criterion at the first search's certified optimum.
    pub certified_criterion: f64,
    /// What the second search did.
    pub second_search: FaceSearch,
}

/// The criterion at the probed face.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum FaceValue {
    Evaluated { criterion: f64 },
    /// The inner solve at the face refused; nothing is compared.
    Refused { reason: String },
}

/// The search a lower face triggers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum FaceSearch {
    /// The face was not below the certified optimum, or was not evaluated.
    NotRun,
    /// The search from the face certified at `criterion`, at `rho`;
    /// `published` when it displaced the first search's optimum.
    Certified { criterion: f64, rho: Vec<f64>, published: bool },
    /// The search from the face did not certify; the first optimum stands.
    NotCertified { reason: String },
}

/// The normal laws that stand for the posterior of the coefficients. The published coefficients are
/// the mode of a fit without inequality constraints at its best smoothing parameters, and the
/// published covariances are about them. The mean of the posterior is elsewhere under a curved link,
/// where the posterior is skewed, and where the smoothing parameters are uncertain: the best ones can
/// flatten a curve that most of the others leave bent.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum PosteriorCenter {
    /// At the published coefficients.
    #[default]
    AtCoefficients,
    /// Beside them.
    Beside {
        /// At the fitted smoothing parameters.
        conditional: NormalLaw,
        /// Averaged over the smoothing parameters. `None` for a fit without such a covariance.
        corrected: Option<NormalLaw>,
    },
    /// Nowhere that could be found, for this reason: the data say too little for a posterior mean.
    NotFound(String),
}

impl PosteriorCenter {
    /// The published law at the fitted smoothing parameters, and `law` averaged over them.
    pub fn averaged(law: NormalLaw) -> Self {
        if law == NormalLaw::default() {
            return Self::AtCoefficients;
        }
        Self::Beside { conditional: NormalLaw::default(), corrected: Some(law) }
    }

    /// Moves the laws to other coordinates of the coefficients, their shifts by `vector` and their
    /// roots by `matrix`.
    pub fn carry(
        &mut self,
        vector: impl Fn(&Array1<f64>) -> Array1<f64>,
        matrix: impl Fn(&Array2<f64>) -> Array2<f64>,
    ) {
        let Self::Beside { conditional, corrected } = self else {
            return;
        };
        for law in std::iter::once(conditional).chain(corrected) {
            if let Some(shift) = &mut law.shift {
                *shift = vector(shift);
            }
            if let Some(root) = &mut law.root {
                *root = matrix(root);
            }
        }
    }
}

/// A normal law of the coefficients, as far as it is not the published one.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct NormalLaw {
    /// Its centre less the published coefficients. `None` where they are its centre.
    pub shift: Option<Array1<f64>>,
    /// `R` with `R·Rᵀ` its covariance. `None` where the published one is near enough.
    pub root: Option<Array2<f64>>,
}

/// `R` with `R·Rᵀ = V` for the covariances `V` of a fit, one row a coefficient.
///
/// Where the columns of a design are nearly collinear, the entries of `V` are so large that the
/// variance `x'Vx` of a row is a small difference of them, and its digits are lost. `|Rᵀx|²` is a
/// sum of squares. A root is taken from the fit's own factors, because one of the rounded `V` has
/// lost the same digits.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CovarianceRoots {
    /// Of [`UnifiedFitResult::covariance_conditional`]. `None` where inequality constraints
    /// truncate it, and for a family that states only the matrix.
    pub conditional: Option<Array2<f64>>,
    /// Of [`UnifiedFitResult::covariance_corrected`], as above.
    pub corrected: Option<Array2<f64>>,
}

impl CovarianceRoots {
    /// Moves both to other coordinates of the coefficients, `R → J·R`.
    pub fn carry(&mut self, step: impl Fn(&Array2<f64>) -> Array2<f64>) {
        for root in [&mut self.conditional, &mut self.corrected].into_iter().flatten() {
            *root = step(root);
        }
    }
}

/// Post-fit artifacts needed by downstream diagnostics/inference without
/// re-running PIRLS.
#[derive(Clone, Default, Serialize, Deserialize)]
pub struct FitArtifacts {
    #[serde(default, skip_serializing, skip_deserializing)]
    pub pirls: Option<crate::pirls::PirlsResult>,
    /// Read through [`UnifiedFitResult::posterior_shift`] and [`UnifiedFitResult::posterior_root`].
    pub posterior_center: PosteriorCenter,
    /// Read through [`UnifiedFitResult::beta_covariance_root`] and
    /// [`UnifiedFitResult::beta_covariance_corrected_root`].
    pub covariance_roots: CovarianceRoots,
    pub null_space_logdet: Option<f64>,
    pub null_space_dim: Option<usize>,
    /// Deviance `D₀` of the intercept-only model on the training rows, for the deviance explained
    /// `1 − D/D₀`: a saved model keeps no response. `None` when the fit has no single intercept or
    /// has an offset, where that model is not nested in the fitted one.
    pub null_deviance: Option<f64>,
    /// Whether this binomial fit read its prior weights as trial counts: the response held a
    /// proportion strictly inside `(0, 1)`, so a row of weight `m` is `Binomial(m, p)/m`. The
    /// weights of a 0/1 response are case weights on a Bernoulli row. The observation band and
    /// generative draws pick the predictive law by it.
    pub binomial_trial_counts: bool,
    pub survival_link_wiggle_knots: Option<Array1<f64>>,
    pub survival_link_wiggle_degree: Option<usize>,
    /// The certificate of the outer search (#934), `None` where none ran.
    pub criterion_certificate: Option<OuterCriterionCertificate>,
    /// What the probe of the least-penalized face found after the first certified search of the
    /// standard REML path (#1561). `None` on every other route and in a model older than the probe.
    pub lower_face_probe: Option<FaceProbe>,
    /// The regularized inverse of the criterion's Hessian over `ρ = log λ`, aligned with
    /// [`UnifiedFitResult::lambdas`]: Lawley's correction of a likelihood-ratio test at estimated λ
    /// reads it (#740). It can be derived again and is not saved.
    #[serde(default, skip_serializing, skip_deserializing)]
    pub rho_covariance: Option<Array2<f64>>,
    /// The selected log strengths of a joint penalty over all coefficients (gam#1587, gam#561),
    /// such as the multinomial's centered `Σ_t λ_t (M ⊗ S_t)`. Such a family leaves the per-block
    /// penalties and [`UnifiedFitResult::lambdas`] empty, and its report reads the λ, the degrees
    /// of freedom of each class and `F = I − H⁻¹S_λ` from here. Not saved.
    #[serde(default, skip_serializing, skip_deserializing)]
    pub joint_log_lambdas: Option<Array1<f64>>,
    /// Whether the fit optimized the Firth/Jeffreys-adjusted likelihood. Saved, because sampling a
    /// posterior without `Φ(β)` would silently sample another model (#2245).
    pub firth_bias_reduction: bool,
    /// The evidence on which the custom-family lifecycle armed this fit's Jeffreys prior (#979),
    /// `None` where it did not. Saved, so a model says which objective its coefficients are the
    /// mode of, and why.
    pub jeffreys_arming_evidence: Option<gam_problem::jeffreys_arming::JeffreysArmingEvidence>,
    /// The directions on which that prior reads the information, as columns in the active frame of
    /// the penalized Hessian. A sampler needs them: `Φ` moves with the coefficients.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jeffreys_span: Option<Array2<f64>>,
    /// The part of a custom family's penalized Hessian that comes neither from its likelihood nor
    /// from a penalty: `−∇²Φ` of that prior, and what a constrained fit added across its binding
    /// rows. In that Hessian's active frame, `None` where there is neither.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub curvature_beside_penalties: Option<Array2<f64>>,
    /// The evidence on which that lifecycle arms: this unarmed, unconstrained mode has a singular
    /// penalized information on the directions that no smoothing parameter reaches, so its Laplace
    /// posterior is improper (#3164). Only the lifecycle reads it, and it is not saved.
    #[serde(default, skip_serializing, skip_deserializing)]
    pub improper_penalty_null_posterior:
        Option<gam_problem::jeffreys_arming::JeffreysArmingEvidence>,
    /// Why this fit withheld a coefficient covariance it could have published (gam#2718), see
    /// [`CovarianceDeclined`]. `None` makes no claim: a covariance may be there, or absent because
    /// nobody asked for it. A consumer must pass an absence on and never put a zero or an identity
    /// in its place.
    ///
    /// What is withheld can still be computed, because degrees of freedom, whitening and prediction
    /// read [`UnifiedFitResult::penalized_hessian`]. `φ·H⁻¹` leaves the uncertainty of the first
    /// stage out and is too narrow, so it is never published under the name of the corrected one.
    pub covariance_declined: Option<CovarianceDeclined>,
    /// The certified outer point of the published search in the optimizer's own coordinates, which
    /// `gamfit.fit(..., warm_start_from=model)` offers to a new fit (gam#3002,
    /// `OuterProblem::with_warm_start`). A search takes it only where it is certified for its own
    /// criterion. `None` on a route that records none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outer_warm_start: Option<OuterWarmStartRecord>,
    /// Which rule selected the coefficient mode this fit reports (#2366,
    /// #2661).
    pub coefficient_mode_selection: CoefficientModeSelection,
    /// `tr(G·C)`, with `C` the first-order smoothing correction, where the criterion reads another
    /// likelihood curvature `G` than `H − S(λ)`
    /// (`CustomFamily::criterion_curvature_family`, gam#2748). The corrected degrees of freedom
    /// need a `G` that is never negative, and the observed curvature of a learned link can be.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub criterion_correction_trace: Option<f64>,
    /// The working linear model that the score tests of a standard fit and of a Gaussian
    /// location-scale fit read (`gam_terms::inference::smooth_score_test`), in the frame of
    /// `beta`: a saved fit keeps no rows to rebuild it from. `None` for a family that
    /// records none, whose tests read its stationarity instead.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub working_model: Option<WorkingModel>,
}

/// A certified outer point (gam#3002): `theta`, the outer coordinates in the order
/// the fit's outer problem holds them (ρ, then the log length scales, then the
/// auxiliary coordinates), `beta`, the inner coefficient mode there flattened
/// across blocks, `value`, the criterion the search certified there, and the
/// fingerprint of the inputs the point is certified for.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OuterWarmStartRecord {
    /// v25 wrote the ρ-only point as `rho`.
    #[serde(alias = "rho")]
    pub theta: Vec<f64>,
    pub beta: Vec<f64>,
    /// `value` and `input_fingerprint` are `None` in a v25 record, which predates
    /// them; such a point can only join a search, never resume as a certificate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_fingerprint: Option<String>,
}

/// Which rule selected a fit's coefficient mode (#2366, #2661).
///
/// A nonconvex inner objective can have several modes at one ρ, and `V(ρ)` is a function of ρ only
/// once a rule says which one counts. The anchored continuation from maximal smoothing is that
/// rule, and a homotopy of the objective that the family declares is a stronger one. Where the
/// continuation declines, the fit goes on from the caller's seed and its mode depends on it.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(tag = "rule", rename_all = "kebab-case")]
pub enum CoefficientModeSelection {
    /// No rule was recorded: a payload written before this record existed, or
    /// a route that selects its mode elsewhere and records nothing here.
    #[default]
    NotRecorded,
    /// The inner objective has one mode: the family's Hessian does not depend
    /// on β, or the family certifies global convexity.
    UniqueMode,
    /// The endpoint of the family's certified coefficient-objective homotopy.
    ObjectiveHomotopy { steps: usize },
    /// The endpoint of the #2661 anchored continuation, certified.
    AnchoredContinuation {
        steps: usize,
        endpoint_discrepancy: f64,
    },
    /// No rule selected the mode, so it is the one the caller's seed reached.
    /// `reason` says why no rule applied: the continuation's refusal, or the
    /// route having no smoothing parameter to anchor a continuation at.
    SeedSelected { reason: String },
}

impl std::fmt::Debug for FitArtifacts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FitArtifacts")
            .field("pirls", &self.pirls.as_ref().map(|_| "..."))
            .field("posterior_center", &self.posterior_center)
            .field(
                "covariance_roots",
                &[&self.covariance_roots.conditional, &self.covariance_roots.corrected]
                    .map(|root| root.as_ref().map(|root| root.dim())),
            )
            .field("null_space_logdet", &self.null_space_logdet)
            .field("null_space_dim", &self.null_space_dim)
            .field("null_deviance", &self.null_deviance)
            .field("binomial_trial_counts", &self.binomial_trial_counts)
            .field(
                "survival_link_wiggle_knots",
                &self
                    .survival_link_wiggle_knots
                    .as_ref()
                    .map(|knots| knots.len()),
            )
            .field(
                "survival_link_wiggle_degree",
                &self.survival_link_wiggle_degree,
            )
            .field("criterion_certificate", &self.criterion_certificate)
            .field("lower_face_probe", &self.lower_face_probe)
            .field(
                "rho_covariance",
                &self.rho_covariance.as_ref().map(|m| m.dim()),
            )
            .field(
                "joint_log_lambdas",
                &self.joint_log_lambdas.as_ref().map(|v| v.len()),
            )
            .field("covariance_declined", &self.covariance_declined)
            .field(
                "coefficient_mode_selection",
                &self.coefficient_mode_selection,
            )
            .field("jeffreys_arming_evidence", &self.jeffreys_arming_evidence)
            .field("jeffreys_span", &self.jeffreys_span.as_ref().map(|span| span.dim()))
            .field(
                "curvature_beside_penalties",
                &self.curvature_beside_penalties.as_ref().map(|curvature| curvature.dim()),
            )
            .field("criterion_correction_trace", &self.criterion_correction_trace)
            .field(
                "improper_penalty_null_posterior",
                &self.improper_penalty_null_posterior,
            )
            .field(
                "outer_warm_start",
                &self
                    .outer_warm_start
                    .as_ref()
                    .map(|seed| (seed.theta.len(), seed.beta.len())),
            )
            .field("working_model", &self.working_model)
            .finish()
    }
}

/// Which posterior covariance definition an uncertainty surface was built from. It lives beside
/// [`SmoothingCorrectionMethod`] and not in the prediction crate, because a family with its own
/// prediction surface (the multinomial) sits below that crate and must name the matrix it read
/// too (gam#2612).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum InferenceCovarianceMode {
    /// Use conditional posterior covariance only:
    ///   Var(beta | lambda_hat) ~= H_{rho_hat}^{-1}.
    Conditional,
    /// Require the covariance that also holds the uncertainty of the smoothing parameters:
    ///   Var(beta) ~= H_{rho_hat}^{-1} + C,
    /// with `C` from [`SmoothingCorrectionMethod`]. Absence is an error; this mode never
    /// substitutes conditional covariance.
    SmoothingCorrected,
}

impl InferenceCovarianceMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Conditional => "conditional",
            Self::SmoothingCorrected => "smoothing-corrected",
        }
    }
}

impl std::str::FromStr for InferenceCovarianceMode {
    type Err = String;

    /// The one vocabulary of the covariance-mode option (`gam predict --covariance-mode`,
    /// Python `covariance_mode`): the short names of both frontends and the canonical
    /// `smoothing-corrected`. An unknown string is an error, so a typo never becomes a default
    /// covariance.
    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "conditional" => Ok(Self::Conditional),
            "corrected" | "smoothing" | "smoothing-corrected" => Ok(Self::SmoothingCorrected),
            other => Err(format!(
                "covariance mode must be one of \"conditional\", \"corrected\", or \"smoothing\"; got \"{other}\""
            )),
        }
    }
}

/// Serialized provenance of a retained smoothing-uncertainty correction.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum SmoothingCorrectionMethod {
    /// First-order IFT propagation on the explicitly identified outer-Hessian
    /// subspace, with no perturbation of either inner or outer covariance.
    FirstOrderIdentifiedSubspace {
        active_rank: usize,
        rho_dimension: usize,
    },
    /// The first-order correction with each parameter's own part exchanged for the average over it
    /// ([`crate::strength_average`]). `first_order` of them have no average and keep their part.
    /// `unbounded` of them alone restrain a direction whose variance has no finite average, as what two
    /// levels of a factor share beside an intercept. It has that of one strength, the average of `ln λ`.
    AveragedOverStrengths { rho_dimension: usize, first_order: usize, unbounded: usize },
}

/// Why a fit that selected smoothing parameters retains no smoothing-uncertainty correction.
///
/// Minted where the correction was attempted, at fit time, so a consumer asked for the corrected
/// covariance names the structural cause instead of reporting a bare absence (#2677).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum SmoothingCorrectionAbsence {
    /// The outer search declared no analytic ρ-Hessian, so there is no `V_ρ` to propagate.
    OuterHessianUndeclared { reason: OuterHessianAbsence },
    /// The interior ρ-Hessian was formed but refused inversion on its identified subspace.
    InteriorRhoHessianRefused { refusal: String },
    /// The corrected covariance could not be truncated to the constrained feasible set.
    ConstrainedTruncationRefused { detail: String },
    /// A fit whose inference stayed factorized (the dense covariance bundle was not reserved)
    /// could not reserve the workspace the first-order correction is assembled in (#3283).
    CorrectionWorkspaceRefused { detail: String },
    /// The certified outer optimum moved family hyperparameters `ψ`, but the terminal evaluation
    /// that owns the coefficient mode assembled no ψ scores `∂_ψ∇_β F`, so the mode response
    /// `∂β̂/∂ψ` that carries their uncertainty into the coefficients is unknown (#2677).
    FamilyHyperScoresUnrecorded { psi_dimension: usize },
}

/// Why an outer search has no analytic ρ-Hessian.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum OuterHessianAbsence {
    /// The fit's options turned the outer Hessian off.
    DisabledByOptions,
    /// The armed Jeffreys term needs a third information derivative the family does not provide.
    ArmedJeffreysWithoutThirdInformationDerivative,
    /// The smoothing selector published no analytic ρ-Hessian at its terminal point, or its
    /// criterion has none.
    NotPublished,
}

impl std::fmt::Display for OuterHessianAbsence {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::DisabledByOptions => "the fit's options turned the outer Hessian off",
            Self::ArmedJeffreysWithoutThirdInformationDerivative => {
                "the armed Jeffreys term needs a third information derivative the family does not provide"
            }
            Self::NotPublished => {
                "the smoothing selector published no analytic rho-Hessian at its terminal point"
            }
        })
    }
}

impl std::fmt::Display for SmoothingCorrectionAbsence {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::OuterHessianUndeclared { reason } => {
                write!(f, "no analytic outer rho-Hessian was declared: {reason}")
            }
            Self::InteriorRhoHessianRefused { refusal } => {
                write!(f, "the interior rho-Hessian refused inversion: {refusal}")
            }
            Self::ConstrainedTruncationRefused { detail } => write!(
                f,
                "the corrected covariance could not be truncated to the feasible set: {detail}"
            ),
            Self::CorrectionWorkspaceRefused { detail } => write!(
                f,
                "the factorized fit could not reserve the smoothing correction's workspace: {detail}"
            ),
            Self::FamilyHyperScoresUnrecorded { psi_dimension } => write!(
                f,
                "the evaluation that owns the coefficient mode recorded no scores for its \
                 {psi_dimension} family hyperparameter(s), so their mode response is unknown"
            ),
        }
    }
}

/// The smoothing-corrected covariance `Vp = noise·φ(H + M·Mᵀ)⁻¹ + B·Bᵀ` of a fit whose conditional
/// one is `φH⁻¹`, in what it needs beside the penalized Hessian `H`.
///
/// The average over a smoothing parameter narrows some directions and widens others. As a growing
/// Hessian the narrower ones take no difference of two covariances.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SmoothingFactors {
    /// The averaged noise variance over the one at the fit.
    pub noise: f64,
    /// `M`, in the frame of [`FitInference::penalized_hessian`].
    pub narrowing: Array2<f64>,
    /// `B`, in the frame of the published coefficients.
    pub spread: Array2<f64>,
}

/// The smoothing-parameter correction of a fit whose inference stayed factorized (#3283).
///
/// When the resource governor refuses the dense covariance bundle, the standard optimizer
/// publishes standard errors without a covariance (#2960). It averages over the smoothing
/// parameters as every other fit does, and keeps the average as factors. A constrained fit's
/// corrected law is the truncation at `Vp·Aᵀ`, as the dense branch builds it.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FactorizedSmoothingCorrection {
    pub factors: SmoothingFactors,
    /// `sqrt(diag(Vp))` of the published coefficients, truncated to the feasible set on a
    /// constrained fit, solved beside [`FitInference::factorized_standard_errors`].
    pub standard_errors: Array1<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FitInference {
    pub edf_by_block: Vec<f64>,
    /// `tr_kk = λ_kk·tr(H⁻¹S_kk)` of each penalty block, one for each smoothing parameter, not
    /// clamped.
    ///
    /// A term has `|coeff_range| − Σ_{kk∈term} tr_kk` degrees of freedom, the trace of
    /// `F = H⁻¹X'WX` over its coefficients. These add up to `edf_total` over the terms. A sum of
    /// `edf_by_block` is not a term's: where several penalties share its coefficients (`te`/`ti`,
    /// anisotropic, adaptive) it can exceed the total of the model (#1219).
    pub penalty_block_trace: Vec<f64>,
    /// Why the trace of each penalty block lies in `[0, rank_k]`, or that this is not certified
    /// (#2901). A block that is not publishes its raw trace, and then neither its `edf_by_block`
    /// nor `edf_total` is clamped. Empty for paths that record no rank bound.
    pub edf_rank_bound: Vec<crate::estimate::EdfRankBound>,
    pub edf_total: f64,
    pub smoothing_correction: Option<Array2<f64>>,
    /// Method that produced `smoothing_correction`, or the factors in
    /// `smoothing_correction_factorized`. Required whenever either is present;
    /// `None` means no correction was retained.
    pub smoothing_correction_method: Option<SmoothingCorrectionMethod>,
    /// `J·V_ρ·Jᵀ` beside an averaged `smoothing_correction`, for the corrected degrees of freedom.
    pub smoothing_correction_first_order: Option<Array2<f64>>,
    /// The typed reason a fit that selected smoothing parameters publishes no
    /// `beta_covariance_corrected`. `None` whenever the corrected covariance is published, in
    /// full or as the factorized branch's `smoothing_correction_factorized` (#3283), or the fit
    /// has no smoothing coordinate.
    pub smoothing_correction_absence: Option<SmoothingCorrectionAbsence>,
    /// `H = X'W_HX + S(λ)` WITHOUT the dispersion: `Vb` needs [`Self::dispersion`] beside it. In
    /// the active frame of [`UnifiedFitResult::geometry`], with
    /// `geometry.coefficient_gauge.reduced_total()` rows, and in the saved frame where there is no
    /// geometry.
    pub penalized_hessian: gam_problem::dispersion_cov::UnscaledPrecision,
    /// The scale of every coefficient covariance.
    pub dispersion: Dispersion,
    /// Standard errors WITHOUT a covariance: where the memory governor refuses the dense matrices,
    /// the standard optimizer solves `diag(M·Σ·Mᵀ)` through the Hessian's factor (#2960). Every
    /// other fit derives them from its covariance ([`UnifiedFitResult::beta_standard_errors`],
    /// #2955), and one that carries both is refused.
    pub factorized_standard_errors: Option<Array1<f64>>,
    /// The smoothing correction and the corrected standard errors beside
    /// [`Self::factorized_standard_errors`], and only there (#3283).
    pub smoothing_correction_factorized: Option<FactorizedSmoothingCorrection>,
    /// Frequentist covariance Ve = H⁻¹ X'WX H⁻¹ * φ̂.
    pub beta_covariance_frequentist: Option<Array2<f64>>,
    /// Coefficient-space influence matrix F = H⁻¹ X'WX. Its trace is the total EDF.
    /// Where inequality constraints bind, it is the mode's influence on its active
    /// face, `Z(ZᵀHZ)⁻¹Zᵀ·X'WX`.
    pub coefficient_influence: Option<Array2<f64>>,
    /// `X'WX = H − S(λ)` in the frame of the penalized Hessian, and in the saved frame through
    /// [`UnifiedFitResult::saved_frame_weighted_gram`] (gam#3346).
    ///
    /// It is positive semidefinite in a GLM, which `tr(X'WX·Σ_ρ)` of the corrected degrees of
    /// freedom needs: `H·F` equals it only where the stored Hessian satisfies `H·F = X'WX` (#1027).
    /// A custom family publishes the observed information of its likelihood here, which is so only
    /// at a maximum of the likelihood. The score test refuses a term whose score covariance it
    /// leaves indefinite, and where the criterion reads another curvature the corrected degrees of
    /// freedom take that one ([`FitArtifacts::criterion_correction_trace`]).
    pub weighted_gram: Option<Array2<f64>>,
    /// The coefficient directions that the data and the penalties pin down at the fitted smoothing
    /// parameters (#2901). `None` where the criterion did not take `½log|H|₊` over them: a Firth
    /// fit with its structural rank, the strict factorization of a sparse Hessian, or a route that
    /// does not form this Hessian.
    pub identified_subspace: Option<IdentifiedCoefficientSubspace>,
}

/// The coefficient directions over which the criterion took `½log|H|₊` at the fitted smoothing
/// parameters, and those it dropped (#2901).
///
/// It keeps the eigenvalues of `H = XᵀWX + S_λ` above the rounding band `p·ε·‖H‖₂`, and never fewer
/// than `rank(S_λ)`. The others lie in `null(X) ∩ null(S_λ)` to that resolution: neither an
/// observation nor a penalty pins the coefficients along them, and the fit reports the solution of
/// minimum norm.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct IdentifiedCoefficientSubspace {
    /// The number of identified coefficient directions.
    pub rank: usize,
    /// One column per unidentified direction, `p × (p − rank)`, in the same
    /// coefficient frame as [`FitInference::penalized_hessian`]; empty at full
    /// rank. The columns are orthonormal in the solver's internal frame and are
    /// carried to the original frame like β.
    pub unidentified_basis: Array2<f64>,
    /// Whether `rank` was certified constant over the outer certificate's step.
    pub rank_constancy: IdentifiedRankConstancy,
}

/// Whether the identified rank was certified constant over the outer
/// certificate's own Newton step (#2901 V22). A fit whose rank can change inside
/// that step is refused, so a published fit carries one of these two.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum IdentifiedRankConstancy {
    /// Certified over the step whose largest coordinate is `step_radius`.
    Certified {
        step_radius: f64,
        /// The smallest identified eigenvalue `σ_r`.
        smallest_identified: f64,
        /// The largest unidentified eigenvalue `σ_{r+1}`; `None` at full rank.
        largest_unidentified: Option<f64>,
        /// `H`'s rounding band `p·ε·‖H‖₂`.
        band: f64,
    },
    /// Not evaluated, for the typed reason.
    NotEvaluated { reason: RankConstancyNotEvaluated },
}

/// Why the identified rank's constancy was not evaluated at the fitted smoothing
/// parameters (#2901 V22).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RankConstancyNotEvaluated {
    /// The fit has no smoothing parameters, so there is no step to certify over.
    NoSmoothingParameters,
    /// The outer search also moved link or likelihood parameters, whose Hessian
    /// drift the bound does not model, or the link has a shape, whose criterion is
    /// priced on another weight than the bound reads.
    LinkCoordinates,
    /// The criterion priced the Hessian on an active linear-constraint face.
    ActiveConstraintFace,
    /// The fit carries no row curvature derivative to bound the weight motion by.
    NoRowCurvatureDerivative,
    /// The outer search tracked no Hessian over the certified coordinates, so its
    /// certificate has no Newton step.
    NoOuterHessian,
    /// The criterion priced every mode from the Hessian's root (#2644, gam#2735,
    /// gam#2959). The root resolves modes below the assembled Hessian's rounding
    /// band, which step bounds taken on the assembled matrix cannot resolve.
    RootScalePricedRank,
    /// The criterion's builder published no rank decision at the fitted
    /// smoothing parameters: the sparse route prices a strict factorization.
    NoPublishedRankDecision,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum FittedLinkState {
    Standard(Option<StandardLink>),
    LatentCLogLog {
        state: LatentCLogLogState,
    },
    BetaLogistic {
        state: BetaLogisticState,
        covariance: Option<Array2<f64>>,
    },
    Mixture {
        state: MixtureLinkState,
        covariance: Option<Array2<f64>>,
    },
}

impl Default for FittedLinkState {
    fn default() -> Self {
        FittedLinkState::Standard(None)
    }
}

/// The link a fit ended with, before the uncertainty of its shape is known.
impl From<InverseLink> for FittedLinkState {
    fn from(link: InverseLink) -> Self {
        let covariance = None;
        match link {
            InverseLink::Standard(_) => Self::Standard(None),
            InverseLink::LatentCLogLog(state) => Self::LatentCLogLog { state },
            InverseLink::BetaLogistic(state) => Self::BetaLogistic { state, covariance },
            InverseLink::Mixture(state) => Self::Mixture { state, covariance },
        }
    }
}

pub fn saved_mixture_state_from_fit(fit: &UnifiedFitResult) -> Option<MixtureLinkState> {
    match &fit.fitted_link {
        FittedLinkState::Mixture { state, .. } => Some(state.clone()),
        _ => None,
    }
}

pub fn saved_latent_cloglog_state_from_fit(fit: &UnifiedFitResult) -> Option<LatentCLogLogState> {
    match &fit.fitted_link {
        FittedLinkState::LatentCLogLog { state } => Some(*state),
        _ => None,
    }
}

pub fn saved_beta_logistic_state_from_fit(fit: &UnifiedFitResult) -> Option<BetaLogisticState> {
    match &fit.fitted_link {
        FittedLinkState::BetaLogistic { state, .. } => Some(*state),
        _ => None,
    }
}

pub(crate) fn validate_fitted_link_estimation(
    fitted_link: &FittedLinkState,
) -> Result<(), EstimationError> {
    match fitted_link {
        FittedLinkState::Standard(_) => Ok(()),
        FittedLinkState::LatentCLogLog { state } => {
            finite("latent_cloglog.latent_sd", [&state.latent_sd])
        }
        FittedLinkState::Mixture { state, covariance } => {
            finite("mixture_link_rho", &state.rho)?;
            finite("mixture_linkweights", &state.pi)?;
            finite("mixture_link_param_covariance", covariance.iter().flatten())
        }
        FittedLinkState::BetaLogistic { state, covariance } => {
            finite("beta_logistic_epsilon", [&state.epsilon()])?;
            finite("beta_logistic_log_delta", [&state.log_delta()])?;
            finite("beta_logistic_param_covariance", covariance.iter().flatten())
        }
    }
}

// ═══════════════════════════════════════════════════════════════════════════
//  Unified fit result — single type for all model families
// ═══════════════════════════════════════════════════════════════════════════

/// Role of a coefficient block within a multi-parameter model.
pub use gam_problem::BlockRole;

/// Inference quantities for one coefficient block.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FittedBlock {
    /// Coefficients at the converged mode.
    pub beta: Array1<f64>,
    /// Role of this block within the model.
    pub role: BlockRole,
    /// Effective degrees of freedom (sum of leverages).
    pub edf: f64,
    /// Smoothing parameters for this block.
    pub lambdas: Array1<f64>,
}

/// The working weights and response of a fit with one IRLS row for each observation. Exact-Newton
/// and multi-parameter fits have none, so whoever needs them (leave-one-out, the centering of a
/// constrained Gaussian) must require this value.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WorkingGeometry {
    /// Score-side Fisher IRLS weights paired with `response`.
    pub weights: Array1<f64>,
    /// IRLS working response at convergence.
    pub response: Array1<f64>,
}

/// Coefficient geometry retained at convergence for inference and post-fit
/// diagnostics.
///
/// The saved coefficient blocks are always in the raw reporting frame. The
/// geometry may occupy a smaller active frame; `coefficient_gauge` is the
/// required affine map `β_saved = T θ_active + a` connecting the two.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FitGeometry {
    /// The affine lift from the active coordinates (the columns of `T`) to the saved coefficient
    /// blocks (its rows). Required in a saved model, because nobody can guess that it is the
    /// identity.
    pub coefficient_gauge: gam_problem::gauge::Gauge,
    /// Joint penalized Hessian `H = X'W_HX + S(λ)` at convergence, in the
    /// active coordinates of `coefficient_gauge` (dimension
    /// `coefficient_gauge.reduced_total()`).
    /// Stored as `UnscaledPrecision` so the dispersion-ownership invariant
    /// (this matrix is *not* φ-scaled) is enforced at the type level.
    pub penalized_hessian: gam_problem::dispersion_cov::UnscaledPrecision,
    /// The posterior law under the linear inequality constraints of the fitted model, in the
    /// active coefficient frame. The key is required, so a reported coefficient vector is never
    /// read as both a posterior mean and an optimizer mode.
    pub constrained_posterior: Option<crate::constrained_posterior::ConstrainedPosteriorGeometry>,
    /// Row-wise diagonal IRLS evidence. `None` states that the terminal solver geometry has no
    /// single diagonal row representation.
    ///
    /// In memory only and never serialized: both vectors have one entry per training row, and a
    /// saved model carries no per-row training data. A loaded fit reads `None`.
    #[serde(skip)]
    pub working: Option<WorkingGeometry>,
}

#[derive(Clone)]
pub struct UnifiedFitResultParts {
    pub blocks: Vec<FittedBlock>,
    /// Number of training rows that carry weight ([`weighted_row_count`]), not
    /// multiplied by the number of response coordinates.
    pub training_sample_size: usize,
    /// [`fn@training_response_fingerprint`] of the rows this fit was trained on, when the
    /// construction site holds them (#4556 P3). `None` means that this construction has no
    /// training response to identify; a comparison then falls back to the necessary conditions
    /// it can test.
    pub training_response_fingerprint: Option<u64>,
    pub log_lambdas: Array1<f64>,
    pub lambdas: Array1<f64>,
    pub likelihood_family: Option<LikelihoodSpec>,
    pub likelihood_scale: LikelihoodScaleMetadata,
    pub log_likelihood_normalization: LogLikelihoodNormalization,
    pub log_likelihood: f64,
    pub deviance: f64,
    /// The fit's REML/LAML criterion, or `None` when no finite criterion exists
    /// at this fit (the exact-fit Gaussian boundary). See
    /// [`UnifiedFitResult::reml_score`].
    pub reml_score: Option<f64>,
    pub stable_penalty_term: f64,
    /// Absent exactly when [`Self::reml_score`] is absent; the constructor
    /// rejects any other pairing.
    pub penalized_objective: Option<f64>,
    pub outer_iterations: usize,
    pub outer_gradient_norm: Option<f64>,
    pub standard_deviation: f64,
    pub covariance_conditional: Option<Array2<f64>>,
    pub covariance_corrected: Option<Array2<f64>>,
    pub inference: Option<FitInference>,
    pub fitted_link: FittedLinkState,
    pub geometry: Option<FitGeometry>,
    pub block_states: Vec<gam_problem::ParameterBlockState>,
    // Terminal state of the inner solve.
    pub pirls_status: crate::pirls::PirlsStatus,
    pub max_abs_eta: f64,
    pub artifacts: FitArtifacts,
    pub inner_cycles: usize,
}

impl FitConvergenceEvidence {
    /// The inner certificate's own evidence, for a refusal that names the inner status (#2705).
    /// `FitDidNotConverge` otherwise quotes only the outer stationarity residual. The inner
    /// certificate is
    ///
    /// ```text
    /// ‖g‖ < tol·√n·√p        OR        ‖g‖ / (1 + natural scale) < tol
    /// ```
    ///
    /// and for a CONSTRAINED fit `‖g‖` is the largest of primal feasibility, dual feasibility,
    /// complementarity and stationarity. The four do not carry the same units, so the text says
    /// which one decides.
    fn inner_certificate_evidence(parts: &UnifiedFitResultParts) -> String {
        let Some(pirls) = parts.artifacts.pirls.as_ref() else {
            return String::new();
        };
        let n = pirls.final_eta.len().max(1) as f64;
        let p = (pirls.penalized_gradient_transformed.len() as f64).max(1.0);
        let relative_bound_scale = 1.0 + pirls.gradient_natural_scale;
        let tolerance_text = pirls
            .final_kkt_tolerance
            .map_or("not evaluated".to_string(), |value| format!("{value:.6e}"));
        let dimension_bound_text = pirls.final_kkt_tolerance.map_or_else(
            || "not evaluated".to_string(),
            |value| format!("{:.6e}", value * n.sqrt() * p.sqrt()),
        );
        let mut evidence = format!(
            " [inner certificate: kkt_tol={tolerance_text} \
             dimension_bound={dimension_bound_text} (tol·√{n:.0}·√{p:.0}) \
             natural_scale={:.6e} raw_gradient_l2={:.6e} iterations={} \
             last_deviance_change={:.6e}",
            pirls.gradient_natural_scale,
            pirls.lastgradient_norm,
            pirls.iteration,
            pirls.last_deviance_change,
        );
        if let Some(kkt) = pirls.constraint_kkt.as_ref() {
            let residual = kkt
                .primal_feasibility
                .max(kkt.dual_feasibility)
                .max(kkt.complementarity)
                .max(kkt.stationarity);
            let deciding = if residual == kkt.stationarity {
                "stationarity"
            } else if residual == kkt.complementarity {
                "complementarity"
            } else if residual == kkt.primal_feasibility {
                "primal_feasibility"
            } else {
                "dual_feasibility"
            };
            evidence.push_str(&format!(
                "; constrained residual={residual:.6e} decided by {deciding} \
                 (primal={:.6e} dual={:.6e} complementarity={:.6e} stationarity={:.6e}) \
                 active={}/{} gradient_scale={:.6e} \
                 relative={:.6e} vs tol={tolerance_text}",
                kkt.primal_feasibility,
                kkt.dual_feasibility,
                kkt.complementarity,
                kkt.stationarity,
                kkt.n_active,
                kkt.n_constraints,
                kkt.gradient_scale,
                residual / relative_bound_scale,
            ));
        } else {
            evidence.push_str(&format!(
                "; unconstrained relative={:.6e} vs tol={tolerance_text}",
                pirls.lastgradient_norm / relative_bound_scale,
            ));
        }
        evidence.push(']');
        evidence
    }

    fn assembly_error(parts: &UnifiedFitResultParts, outer_status: String) -> EstimationError {
        let certificate = parts.artifacts.criterion_certificate.as_ref();
        EstimationError::FitDidNotConverge {
            inner_status: format!(
                "{:?}{}",
                parts.pirls_status,
                Self::inner_certificate_evidence(parts)
            ),
            outer_status,
            outer_iterations: parts.outer_iterations,
            final_value: parts.reml_score,
            // Both halves from the same certificate or neither: a gradient norm of another
            // provenance is a different quantity.
            stationarity: certificate.map_or(FitStationarityEvidence::NoComparison, |value| {
                FitStationarityEvidence::Certified {
                    residual: value.stationarity.projected_norm(),
                    bound: value.stationarity.bound(),
                }
            }),
            rho_checkpoint: parts.log_lambdas.to_vec(),
        }
    }

    fn try_from_parts(parts: &UnifiedFitResultParts) -> Result<Self, EstimationError> {
        // Each layer needs its own proof: an outer certificate says nothing about the coefficient
        // mode. A check of the final state that proves convergence sets the status to `Converged`
        // before the assembly (SPEC rule 20).
        if !parts.pirls_status.is_converged() {
            return Err(Self::assembly_error(
                parts,
                "outer evidence was not considered because the inner mode did not report convergence"
                    .to_string(),
            ));
        }
        let (outer_iterations, outer) = FitOuterConvergenceEvidence::of(
            parts.outer_iterations,
            &parts.log_lambdas,
            &parts.artifacts,
        )
        .map_err(|reason| Self::assembly_error(parts, reason))?;
        Ok(Self {
            inner_status: parts.pirls_status,
            outer_iterations,
            outer,
        })
    }
}

impl FitOuterConvergenceEvidence {
    /// The proof in a fit's fields and the number of outer iterations it covers, or why they hold
    /// none.
    fn of(
        outer_iterations: usize,
        log_lambdas: &Array1<f64>,
        artifacts: &FitArtifacts,
    ) -> Result<(usize, Self), String> {
        if has_no_smoothing_coordinate(log_lambdas, artifacts) {
            // A zero-dimensional analytic certificate (|g|=|Pg|=bound=0) proves no equation:
            // there was no smoothing coordinate to optimize, whatever the outer driver counted.
            return Ok((0, Self::Fixed));
        }
        match artifacts.criterion_certificate.as_ref() {
            Some(certificate) if certificate.certifies() => {
                Ok((outer_iterations, Self::Analytic(certificate.clone())))
            }
            Some(certificate) => {
                Err(format!("analytic certificate failed: {}", certificate.summary()))
            }
            None if outer_iterations == 0 => Ok((0, Self::Fixed)),
            None => Err(
                "outer iterations ran without an analytic stationarity certificate".to_string(),
            ),
        }
    }
}

/// Whether a fit had no smoothing coordinate to select, neither in a block nor in a joint penalty,
/// which leaves the per-block vector empty (gam#1587, #2898).
fn has_no_smoothing_coordinate(log_lambdas: &Array1<f64>, artifacts: &FitArtifacts) -> bool {
    log_lambdas.is_empty()
        && artifacts
            .joint_log_lambdas
            .as_ref()
            .is_none_or(|joint| joint.is_empty())
}

/// Standard errors and covariance of one definition (#2296), from
/// [`UnifiedFitResult::display_coefficient_uncertainty`].
#[derive(Clone, Debug)]
pub struct DisplayCoefficientUncertainty<'a> {
    /// Resolved from the matrices the fit has, never from the caller's request.
    pub definition: InferenceCovarianceMode,
    /// Derived from the covariance of the same definition (#2955).
    pub standard_errors: Array1<f64>,
    /// The covariance matrix of the same definition, when the fit persists
    /// it. `None` here never falls back to another definition's matrix.
    pub covariance: Option<&'a Array2<f64>>,
}

/// `sqrt(diag)` of a published covariance, by the rule of `se_from_covariance`. The checks of a fit
/// refuse a covariance that this rule refuses. One changed after them reads back `NaN` on a
/// coordinate of negative variance, never an invented standard error.
fn standard_errors_of_published_covariance(covariance: &Array2<f64>) -> Array1<f64> {
    match gam_problem::dispersion_cov::se_from_covariance(covariance) {
        Ok(standard_errors) => standard_errors,
        Err(_) => covariance.diag().mapv(f64::sqrt),
    }
}

/// The identity of the data a fit was trained on, by the values of every column its likelihood
/// reads (#4556 P3).
///
/// A model comparison is an evidence ratio only between two fits of one experiment, which equal row
/// counts, families and null deviances do not establish. A standard fit passes its response and
/// prior weights; a survival transformation fit passes the entry time, the exit time, the event
/// code and the weights. Two runs over one file agree, and a change to one observation shows. An
/// empty column set identifies nothing.
pub fn training_response_fingerprint(columns: &[ndarray::ArrayView1<'_, f64>]) -> u64 {
    // One matrix over all columns, whose first row holds their lengths. The columns of a fit have
    // one length. Any other set gets an identity of its own, so a shorter column padded with zeros
    // can't pass for one with genuine zeros.
    let rows = columns.iter().map(|column| column.len()).max().unwrap_or(0);
    let mut stacked = Array2::<f64>::zeros((rows + 1, columns.len().max(1)));
    for (index, column) in columns.iter().enumerate() {
        stacked[[0, index]] = column.len() as f64;
        for (row, value) in column.iter().enumerate() {
            stacked[[row + 1, index]] = *value;
        }
    }
    gam_linalg::matrix::array2_bits_fingerprint(&stacked)
}

/// The rows that carry weight. A row of weight zero is an absent row: it counts in no
/// sample size and leaves no residual degree of freedom.
pub fn weighted_row_count(weights: ndarray::ArrayView1<'_, f64>) -> usize {
    weights.iter().filter(|&&weight| weight > 0.0).count()
}

/// Unified fit result for all model types (standard GAM, GAMLSS, survival).
///
/// Standard models have a single block; GAMLSS and survival models have
/// multiple blocks with different roles.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UnifiedFitResult {
    // ── canonical fields ──────────────────────────────────────────────────
    /// Coefficient blocks (1 for standard GAM, N for GAMLSS/survival).
    pub blocks: Vec<FittedBlock>,
    /// Number of training rows that carry weight. Inference after the fit reads the sample size
    /// only here: a prediction grid, the IRLS rows and the number of response coordinates are other
    /// counts.
    training_sample_size: std::num::NonZeroUsize,
    /// Value identity of the training response and weights
    /// ([`fn@training_response_fingerprint`], #4556 P3), when the fit was built
    /// where those rows were in hand.
    training_response_fingerprint: Option<u64>,
    /// Log-smoothing parameters (all blocks concatenated in block order).
    pub log_lambdas: Array1<f64>,
    /// Smoothing parameters (exp of log_lambdas).
    pub lambdas: Array1<f64>,
    /// Explicit engine-level family, when the fit uses a built-in family.
    pub likelihood_family: Option<LikelihoodSpec>,
    /// Fixed-scale metadata for the fitted likelihood.
    pub likelihood_scale: LikelihoodScaleMetadata,
    /// Whether `log_likelihood` includes response-only normalization constants.
    pub log_likelihood_normalization: LogLikelihoodNormalization,
    /// Log-likelihood at the converged mode.
    pub log_likelihood: f64,
    /// Explicit deviance reported by the fitting path.
    pub deviance: f64,
    /// The complete REML/LAML criterion that selected the smoothing.
    ///
    /// `None` says that there is **no finite value at this fit**. Where the fitted mean reproduces
    /// a Gaussian response to rounding, the profiled scale `φ̂` is zero, the restricted likelihood
    /// is unbounded, and what derives from it is undefined rather than large. Whoever ranks,
    /// compares or normalizes must refuse `None` by name, so the field is private (#2595).
    /// `log_likelihood = 0.0` with [`LogLikelihoodNormalization::UserProvided`] says the same
    /// there.
    reml_score: Option<f64>,
    /// The quadratic penalty `βᵀSβ` of the published coefficients.
    pub stable_penalty_term: f64,
    /// The objective reported for the fit. For REML/LAML it is `reml_score` itself, not
    /// `-ℓ + penalty + reml_score`, and absent where that is.
    penalized_objective: Option<f64>,
    /// Number of outer (smoothing parameter) iterations.
    pub outer_iterations: usize,
    /// The proof of convergence, private so that no struct literal gets past the constructor. See
    /// [`Self::convergence_evidence`].
    convergence: FitConvergenceEvidence,
    /// Final gradient norm of the outer search. `None` where none was measured: a converged point
    /// from a cache, a search without gradients, or no search.
    pub outer_gradient_norm: Option<f64>,
    /// Residual scale on the response scale.
    ///
    /// Contract: Gaussian identity models store residual standard deviation
    /// sigma here. Non-Gaussian families keep the response-scale summary used
    /// by their explicit likelihood-scale metadata.
    pub standard_deviation: f64,
    /// Vb: Bayesian/conditional covariance Var(β | λ) = H⁻¹ * φ̂ for the joint coefficient vector.
    pub covariance_conditional: Option<Array2<f64>>,
    /// Vp: Bayesian covariance with smoothing-parameter uncertainty correction.
    pub covariance_corrected: Option<Array2<f64>>,
    /// Inference quantities from the inner solver (EDF, Hessian, etc.).
    pub inference: Option<FitInference>,
    /// Fitted link parameters (BetaLogistic, Mixture).
    pub fitted_link: FittedLinkState,
    /// Working-set geometry at convergence (for ALO diagnostics and
    /// saved-model covariance reconstruction).
    pub geometry: Option<FitGeometry>,
    /// Internal block states from custom-family paths.
    #[serde(skip)]
    pub block_states: Vec<gam_problem::ParameterBlockState>,
    /// Joint coefficient vector (first block for standard GAMs, concatenated for multi-block).
    pub beta: Array1<f64>,
    /// Maximum absolute linear predictor value at convergence.
    pub max_abs_eta: f64,
    /// Solver artifacts (e.g. cached PIRLS result for ALO).
    pub artifacts: FitArtifacts,
    /// Inner iterations of the final certified inner solve at the reported
    /// smoothing parameters: P-IRLS iterations on the standard path, blockwise
    /// cycles on the custom-family path.
    pub inner_cycles: usize,
    /// Cost-only evaluations of the outer search. A diagnostic that guards the work it takes
    /// (#1575), zero on paths without the standard REML optimizer.
    pub outer_cost_evals: usize,
    /// Inner P-IRLS solves over all rows that the fit really did, from the first grid to the final
    /// fit and without those a cache answered: its true cost (#1575). Zero on the same paths.
    pub inner_pirls_solves: usize,
}

/// Refuse a fit result that violates its own consistency contract. These
/// checks describe the engine's assembly, not the caller's data, so they carry
/// [`EstimationError::FitResultInvariantViolated`] rather than `InvalidInput`
/// (#2937).
macro_rules! bail_fit_result_invariant {
    ($fmt:literal $(, $($arg:tt)*)?) => {
        return Err(EstimationError::FitResultInvariantViolated(format!($fmt $(, $($arg)*)?)))
    };
}

fn validate_likelihood_scale_estimation(
    scale: LikelihoodScaleMetadata,
) -> Result<(), EstimationError> {
    let (name, value) = match scale {
        LikelihoodScaleMetadata::ProfiledGaussian | LikelihoodScaleMetadata::Unspecified => {
            return Ok(());
        }
        LikelihoodScaleMetadata::FixedDispersion { phi }
        | LikelihoodScaleMetadata::EstimatedBetaPhi { phi }
        | LikelihoodScaleMetadata::FixedBetaPhi { phi }
        | LikelihoodScaleMetadata::EstimatedTweediePhi { phi }
        | LikelihoodScaleMetadata::EstimatedDispersion { phi } => ("phi", phi),
        LikelihoodScaleMetadata::FixedGammaShape { shape }
        | LikelihoodScaleMetadata::EstimatedGammaShape { shape } => ("shape", shape),
        LikelihoodScaleMetadata::EstimatedNegBinTheta { theta }
        | LikelihoodScaleMetadata::FixedNegBinTheta { theta } => ("theta", theta),
    };
    if value.is_finite() && value > 0.0 {
        return Ok(());
    }
    Err(EstimationError::InvalidInput(format!(
        "fit_result.likelihood_scale.{name} must be finite and > 0, got {value}"
    )))
}

/// Refuses values of the fit that are not finite, by their name in it.
fn finite<'a>(
    name: &str,
    values: impl IntoIterator<Item = &'a f64>,
) -> Result<(), EstimationError> {
    validate_all_finite_estimation(&format!("fit_result.{name}"), values.into_iter().copied())
}

/// The same for what `H⁻¹` gives at the fitted mode. It is not finite where the curvature at this ρ
/// is singular, which is a property of the trial point, and the error's type says so (#2593).
fn finite_at_trial_point(name: &str, matrix: &Option<Array2<f64>>) -> Result<(), EstimationError> {
    gam_problem::validate_all_finite_trial_point(
        &format!("fit_result.{name}"),
        matrix.iter().flatten().copied(),
    )
}

fn require_shape(
    name: &str,
    matrix: &Option<Array2<f64>>,
    shape: (usize, usize),
) -> Result<(), EstimationError> {
    if let Some(matrix) = matrix
        && matrix.dim() != shape
    {
        bail_fit_result_invariant!(
            "UnifiedFitResult {name} shape mismatch: got {:?}, expected {shape:?}",
            matrix.dim()
        );
    }
    Ok(())
}

fn require_nonnegative(name: &str, values: &Array1<f64>) -> Result<(), EstimationError> {
    if let Some((index, value)) = values.iter().enumerate().find(|&(_, &value)| value < 0.0) {
        bail_fit_result_invariant!("UnifiedFitResult {name} {index} is negative: {value:?}");
    }
    Ok(())
}

pub(crate) use gam_problem::validate_all_finite_estimation;
pub use gam_problem::{ensure_finite_scalar, validate_all_finite};

impl FitGeometry {
    pub fn validate_numeric_finiteness(&self) -> Result<(), EstimationError> {
        self.coefficient_gauge.validate().map_err(|reason| {
            EstimationError::InvalidInput(format!(
                "fit_result.geometry.coefficient_gauge is invalid: {reason}"
            ))
        })?;
        finite("geometry.penalized_hessian", self.penalized_hessian.iter())?;
        if let Some(constrained) = self.constrained_posterior.as_ref() {
            constrained
                .validate_for_dimension(self.coefficient_gauge.reduced_total())
                .map_err(|reason| {
                    EstimationError::InvalidInput(format!(
                        "fit_result.geometry.constrained_posterior is invalid: {reason}"
                    ))
                })?;
        }
        if let Some(working) = self.working.as_ref() {
            working.validate_numeric_finiteness()?;
        }
        Ok(())
    }
}

impl WorkingGeometry {
    pub fn validate_numeric_finiteness(&self) -> Result<(), EstimationError> {
        if self.weights.len() != self.response.len() {
            return Err(EstimationError::InvalidInput(format!(
                "fit_result.geometry working vector length mismatch: weights={}, response={}",
                self.weights.len(),
                self.response.len(),
            )));
        }
        finite("geometry.working.weights", &self.weights)?;
        finite("geometry.working.response", &self.response)?;
        Ok(())
    }
}

impl FitInference {
    /// Every correction the fit holds, for a change of coordinates or of units.
    pub fn smoothing_corrections_mut(&mut self) -> impl Iterator<Item = &mut Array2<f64>> {
        [&mut self.smoothing_correction, &mut self.smoothing_correction_first_order]
            .into_iter()
            .flatten()
    }

    pub fn validate_numeric_finiteness(&self) -> Result<(), EstimationError> {
        finite("edf_total", [&self.edf_total])?;
        finite("edf_by_block", &self.edf_by_block)?;
        finite("penalty_block_trace", &self.penalty_block_trace)?;
        finite("penalized_hessian", self.penalized_hessian.iter())?;
        finite("factorized_standard_errors", self.factorized_standard_errors.iter().flatten())?;
        if let Some(factorized) = self.smoothing_correction_factorized.as_ref() {
            let SmoothingFactors { noise, narrowing, spread } = &factorized.factors;
            finite(
                "smoothing_correction_factorized.factors",
                narrowing.iter().chain(spread).chain([noise]),
            )?;
            finite(
                "smoothing_correction_factorized.standard_errors",
                &factorized.standard_errors,
            )?;
        }
        finite_at_trial_point("beta_covariance_frequentist", &self.beta_covariance_frequentist)?;
        finite_at_trial_point("coefficient_influence", &self.coefficient_influence)?;
        if let Some(subspace) = self.identified_subspace.as_ref() {
            finite("identified_subspace.unidentified_basis", &subspace.unidentified_basis)?;
        }
        finite_at_trial_point("weighted_gram", &self.weighted_gram)?;
        finite("smoothing_correction", self.smoothing_correction.iter().flatten())?;
        finite(
            "smoothing_correction_first_order",
            self.smoothing_correction_first_order.iter().flatten(),
        )?;
        Ok(())
    }
}

/// Check an exported penalized Hessian: its shape, that it is finite and symmetric, and that it is
/// no placeholder of zeros.
///
/// It may be only positive *semi*definite. Coefficients on a constraint lose their curvature, and
/// the ridge that a rank-deficient penalty needs during the fit is not in the exported
/// `H + Σ λ_k S_k`. [`validate_explicit_dense_hessian_for_whitening`] asks for more.
pub fn validate_dense_hessian_export(
    label: &str,
    hessian: &Array2<f64>,
    expected_dim: usize,
) -> Result<(), EstimationError> {
    if hessian.nrows() != expected_dim || hessian.ncols() != expected_dim {
        crate::bail_invalid_estim!(
            "{label} shape mismatch: got {}x{}, expected {}x{}",
            hessian.nrows(),
            hessian.ncols(),
            expected_dim,
            expected_dim
        );
    }
    if expected_dim == 0 {
        return Ok(());
    }
    validate_all_finite_estimation(label, hessian.iter().copied())?;
    if !hessian.iter().any(|value| value.abs() > 0.0) {
        crate::bail_invalid_estim!(
            "{label} must be an explicit dense Hessian; zero placeholders are not allowed at fit export"
        );
    }
    let symmetry_tol = 1e-10;
    for i in 0..expected_dim {
        for j in 0..i {
            let a = hessian[[i, j]];
            let b = hessian[[j, i]];
            let scale = 1.0_f64.max(a.abs()).max(b.abs());
            if (a - b).abs() > symmetry_tol * scale {
                crate::bail_invalid_estim!(
                    "{label} must be symmetric at fit export; entries ({i},{j})={a} and ({j},{i})={b} differ"
                );
            }
        }
    }
    Ok(())
}

/// [`validate_dense_hessian_export`] and a Cholesky factorization without a ridge, because the
/// whitening Jacobian of HMC feels any artificial floor. Only for that: a fit on a constraint fails
/// it and is fine for everything else.
pub fn validate_explicit_dense_hessian_for_whitening(
    label: &str,
    hessian: &Array2<f64>,
    expected_dim: usize,
) -> Result<(), EstimationError> {
    validate_dense_hessian_export(label, hessian, expected_dim)?;
    if expected_dim == 0 {
        return Ok(());
    }
    hessian.to_owned().cholesky(Side::Lower).map_err(|err| {
        EstimationError::InvalidInput(format!(
            "{label} must be positive definite for HMC whitening; Cholesky failed: {err:?}"
        ))
    })?;
    Ok(())
}

fn log_lambdas_match_lambdas(log_lambdas: &Array1<f64>, lambdas: &Array1<f64>) -> bool {
    if log_lambdas.len() != lambdas.len() {
        return false;
    }
    log_lambdas.iter().zip(lambdas).all(|(&log_lam, &lam)| {
        gam_problem::checked_exp_log_strength(log_lam)
            .is_ok_and(|expected| lam.to_bits() == expected.to_bits())
    })
}

/// One field of all blocks as one vector, in block order.
fn flatten_blocks_field(
    blocks: &[FittedBlock],
    field: impl Fn(&FittedBlock) -> &Array1<f64>,
) -> Array1<f64> {
    let parts: Vec<&Array1<f64>> = blocks.iter().map(field).collect();
    stack_offsets(&parts)
}

fn flatten_block_betas(blocks: &[FittedBlock]) -> Array1<f64> {
    flatten_blocks_field(blocks, |b| &b.beta)
}

fn flatten_block_lambdas(blocks: &[FittedBlock]) -> Array1<f64> {
    flatten_blocks_field(blocks, |b| &b.lambdas)
}

/// Why a fit at the zero-dispersion boundary has no criterion at all (#2595).
const NO_CRITERION_AT_EXACT_FIT: &str = "this fit has no REML/LAML criterion value: the fitted mean reproduces the response to \
     floating-point resolution, so the profiled Gaussian scale is exactly zero and the \
     restricted likelihood is unbounded. Evidence, Bayes factors and cross-model comparison \
     are undefined for an exactly-interpolating fit; compare it on predictive accuracy \
     instead, or refit on data whose response is not an exact function of the design";

/// The one explanation for a fit that has a raw REML/LAML criterion but no
/// comparable one: the Tierney-Kadane normalizer needs the penalty null space,
/// and this fit family does not produce it (#2627).
pub const NO_COMPARABLE_CRITERION_WITHOUT_NULL_SPACE: &str = "this fit reports its raw REML/LAML criterion (raw_reml_score) but no comparable one: \
     the Tierney-Kadane normalizer that makes criteria comparable across fits needs the \
     penalty null-space dimension and log-determinant, and this fit family does not produce \
     them. Compare its raw criterion only against fits of the same family and penalty \
     structure, or compare on predictive accuracy";

/// Why a fit under inequality constraints has no comparable criterion. It integrates over what
/// they leave of the posterior and does not divide by what they leave of the prior.
const NO_COMPARABLE_CRITERION_UNDER_CONSTRAINTS: &str = "this fit obeys inequality constraints (a shape, a bound on a coefficient or an increasing \
     link), and its raw REML/LAML criterion (raw_reml_score) leaves out what they rule out, so \
     it can't be compared with the criterion of another model. Compare on corrected AIC or on \
     predictive accuracy";

/// One function serves the accessor of a fit, the constructor's check and a payload read from disk.
/// With two copies a fit could report a criterion that the accessor refuses to read.
pub fn is_zero_dispersion_boundary(
    likelihood_family: Option<&LikelihoodSpec>,
    likelihood_scale: LikelihoodScaleMetadata,
    standard_deviation: f64,
) -> bool {
    likelihood_family.is_some_and(|family| family.is_gaussian_identity())
        && matches!(likelihood_scale, LikelihoodScaleMetadata::ProfiledGaussian)
        && standard_deviation == 0.0
}

/// [`UnifiedFitResult::search_seed_log_lambdas`] over a fit's `log λ` and its
/// certificate (#2954).
fn search_seed_from(
    mut seed: Array1<f64>,
    certificate: Option<&OuterCriterionCertificate>,
) -> Array1<f64> {
    let Some(certificate) = certificate else {
        return seed;
    };
    let Some(polish) = certificate.newton_polish.as_ref() else {
        return seed;
    };
    for fact in &certificate.railed_facts {
        let entry = polish.entry.get(fact.index).copied();
        if let (Some(value), Some(entry)) = (seed.get_mut(fact.index), entry)
            && entry.is_finite()
        {
            *value = entry;
        }
    }
    seed
}

impl UnifiedFitResult {
    /// The proof that every fitted model carries. Nobody needs to check a flag again.
    pub fn convergence_evidence(&self) -> &FitConvergenceEvidence {
        &self.convergence
    }

    /// The log strengths at which a search seeded from this fit starts (#2954). A coordinate that
    /// the certificate's Newton polish carried onto a face, by a rail or a clamped step, starts
    /// from the value the search handed to the polish: the face is a fact about this fit's
    /// criterion, not a place to start another one. Every other coordinate starts from the fit's
    /// `λ`.
    pub fn search_seed_log_lambdas(&self) -> Array1<f64> {
        search_seed_from(
            self.lambdas.mapv(f64::ln),
            self.artifacts.criterion_certificate.as_ref(),
        )
    }

    /// Number of training rows that carry weight.
    pub fn training_sample_size(&self) -> usize {
        self.training_sample_size.get()
    }

    /// Value identity of the rows this fit was trained on, when it has one
    /// ([`fn@training_response_fingerprint`], #4556 P3).
    pub fn training_response_fingerprint(&self) -> Option<u64> {
        self.training_response_fingerprint
    }

    /// The fit's REML/LAML criterion, or `None` when no finite criterion exists at this fit.
    ///
    /// Callers that rank, compare, or normalize must propagate the absence, not substitute a
    /// number for it; [`Self::no_comparable_criterion`] explains it. The answer is decided by
    /// [`Self::at_zero_dispersion_boundary`] and not by the stored number alone.
    pub fn reml_score(&self) -> Option<f64> {
        self.reml_score
            .filter(|_| !self.at_zero_dispersion_boundary())
    }

    /// [`Self::reml_score`] made comparable across models by a unit-information
    /// prior on this fit's penalty null space in place of the flat one.
    ///
    /// A raw criterion integrates the `q` null directions against `dβ`, so two
    /// models whose null spaces differ in dimension differ by an amount that
    /// depends on the units of the data. The prior `N(β̂₀, (H₀/(nφ))⁻¹)` holds
    /// the information of one row. Minus its log density at the mode is
    /// `½·q·log 2π − ½·log|H₀/(nφ)|`, which cancels those units and leaves the
    /// `½·q·log n` of BIC.
    ///
    /// `Ok(None)` exactly when [`Self::no_comparable_criterion`] gives a reason.
    pub fn comparable_reml_score(&self) -> Result<Option<f64>, String> {
        match self.no_comparable_criterion() {
            Some(_) => Ok(None),
            None => self.normalized_reml_score(),
        }
    }

    /// [`Self::comparable_reml_score`] whether or not the fit is constrained. It ranks only
    /// fits under the same constraints, such as the candidates of one topology choice.
    pub fn normalized_reml_score(&self) -> Result<Option<f64>, String> {
        match (self.artifacts.null_space_dim, self.artifacts.null_space_logdet) {
            (Some(null_dim), Some(hessian_logdet)) => {
                self.comparable_reml_score_over(null_dim, hessian_logdet)
            }
            _ => Ok(None),
        }
    }

    /// Why this fit has no criterion that ranks it against another model, if it has none.
    pub fn no_comparable_criterion(&self) -> Option<&'static str> {
        let constrained = self
            .geometry
            .as_ref()
            .is_some_and(|geometry| geometry.constrained_posterior.is_some());
        let normalized =
            self.artifacts.null_space_dim.is_some() && self.artifacts.null_space_logdet.is_some();
        if self.reml_score().is_none() {
            Some(NO_CRITERION_AT_EXACT_FIT)
        } else if constrained {
            Some(NO_COMPARABLE_CRITERION_UNDER_CONSTRAINTS)
        } else if !normalized {
            Some(NO_COMPARABLE_CRITERION_WITHOUT_NULL_SPACE)
        } else {
            None
        }
    }

    /// [`Self::comparable_reml_score`] for a null space of dimension `null_dim`
    /// on which the penalized Hessian has log-determinant `hessian_logdet`.
    pub fn comparable_reml_score_over(
        &self,
        null_dim: usize,
        hessian_logdet: f64,
    ) -> Result<Option<f64>, String> {
        let Some(raw) = self.reml_score() else {
            return Ok(None);
        };
        let q = null_dim as f64;
        let phi = self
            .coefficient_covariance_scale()
            .map_err(|error| error.to_string())?;
        let unit_information_logdet =
            hessian_logdet - q * (self.training_sample_size() as f64 * phi).ln();
        // The integral over the null space gives `−½·q·log 2π`, which cancels the
        // prior's. Only the profiled Gaussian criterion holds that term.
        let log_two_pi = match self.likelihood_scale {
            LikelihoodScaleMetadata::ProfiledGaussian => (2.0 * std::f64::consts::PI).ln(),
            _ => 0.0,
        };
        Ok(Some(raw + 0.5 * (q * log_two_pi - unit_information_logdet)))
    }

    /// `true` at the exact-fit Gaussian boundary: a profiled Gaussian scale estimated as
    /// exactly zero, the one state in which a fit has neither a normalized density nor a
    /// REML/LAML criterion. Derived from the fit's own persisted family, scale metadata and
    /// `σ̂`, so a loaded model reaches the same verdict as the live one.
    pub fn at_zero_dispersion_boundary(&self) -> bool {
        is_zero_dispersion_boundary(
            self.likelihood_family.as_ref(),
            self.likelihood_scale,
            self.standard_deviation,
        )
    }

    /// The fit's log-likelihood, or `None` at the boundary where the criterion is absent too.
    /// The stored `0.0` under [`LogLikelihoodNormalization::UserProvided`] states there that no
    /// normalized density exists; ranking on it would let an exactly interpolating fit win an
    /// AIC comparison with `−2·0 + 2·edf`.
    pub fn reported_log_likelihood(&self) -> Option<f64> {
        (!self.at_zero_dispersion_boundary()).then_some(self.log_likelihood)
    }

    /// The log-likelihood at the fitted coefficient mode (gam#2921).
    ///
    /// A constrained custom-family fit publishes its truncated posterior mean as
    /// the coefficients, and [`Self::log_likelihood`] is evaluated there, so the
    /// returned model reproduces it. The mode's value is kept on the
    /// constrained-posterior geometry for statistics that belong to the mode.
    /// Every fit that publishes its mode returns `log_likelihood` itself.
    pub fn log_likelihood_at_mode(&self) -> f64 {
        self.geometry
            .as_ref()
            .and_then(|geometry| geometry.constrained_posterior.as_ref())
            .and_then(|constrained| constrained.mode_log_likelihood)
            .unwrap_or(self.log_likelihood)
    }

    /// Public objective value reported for the fit; absent exactly when
    /// [`Self::reml_score`] is absent.
    pub fn penalized_objective(&self) -> Option<f64> {
        self.penalized_objective
            .filter(|_| !self.at_zero_dispersion_boundary())
    }

    /// Shift the criterion by an additive constant: a response-rescaling Jacobian, a
    /// normalizer, any term that moves the objective without re-solving it. An absent criterion
    /// stays absent.
    pub fn shift_criterion(&mut self, delta: f64) {
        self.reml_score = self.reml_score.map(|value| value + delta);
        self.penalized_objective = self.penalized_objective.map(|value| value + delta);
    }

    /// Denominator degrees of freedom of Wald and F tests with an estimated scale, one definition
    /// for a live fit and a saved one.
    pub fn wald_residual_degrees_of_freedom(&self) -> Option<f64> {
        self.edf_total().and_then(|edf| {
            let residual_df = self.training_sample_size.get() as f64 - edf;
            (edf.is_finite() && residual_df.is_finite() && residual_df > 0.0).then_some(residual_df)
        })
    }

    /// Why the coefficients are the mode of a constrained fit and not the posterior mean.
    pub fn posterior_moment_decline(
        &self,
    ) -> Option<&crate::constrained_posterior::ConePosteriorMomentDecline> {
        self.geometry
            .as_ref()
            .and_then(|geometry| geometry.constrained_posterior.as_ref())
            .and_then(crate::constrained_posterior::ConstrainedPosteriorGeometry::decline)
    }

    /// Refuse an operation that would call a constrained mode a posterior mean. The fit itself is
    /// valid; a predictive model of an estimand whose moments were declined is not.
    pub fn require_posterior_mean(&self, operation: &str) -> Result<(), EstimationError> {
        if let Some(decline) = self.posterior_moment_decline() {
            return Err(EstimationError::InvalidInput(format!(
                "{operation} requires posterior-mean coefficients, but this converged constrained fit stores its optimizer mode under a typed posterior-moment decline: {}",
                decline.summary(),
            )));
        }
        Ok(())
    }

    /// The normal law under `mode`, where it is not the published one.
    fn normal_law(&self, mode: InferenceCovarianceMode) -> Option<&NormalLaw> {
        let PosteriorCenter::Beside { conditional, corrected } = &self.artifacts.posterior_center
        else {
            return None;
        };
        match mode {
            InferenceCovarianceMode::SmoothingCorrected if self.has_smoothing_coordinate() => {
                corrected.as_ref()
            }
            // Where nothing was smoothed the two are one law.
            InferenceCovarianceMode::SmoothingCorrected | InferenceCovarianceMode::Conditional => {
                Some(conditional)
            }
        }
    }

    /// The centre of the posterior under `mode` less the published coefficients, `None` where they are
    /// the centre. A fit whose posterior has no centre refuses, with the reason.
    pub fn posterior_shift(
        &self,
        mode: InferenceCovarianceMode,
    ) -> Result<Option<&Array1<f64>>, EstimationError> {
        if let PosteriorCenter::NotFound(reason) = &self.artifacts.posterior_center {
            return Err(EstimationError::InvalidInput(reason.clone()));
        }
        Ok(self.normal_law(mode).and_then(|law| law.shift.as_ref()))
    }

    /// `R` with `R·Rᵀ` the covariance about the centre of the posterior under `mode`, `None` where it
    /// is the published covariance.
    pub fn posterior_root(&self, mode: InferenceCovarianceMode) -> Option<&Array2<f64>> {
        self.normal_law(mode).and_then(|law| law.root.as_ref())
    }

    /// The mean of the coefficients under `mode`. A fit whose posterior has no centre refuses.
    pub fn posterior_mean(
        &self,
        mode: InferenceCovarianceMode,
    ) -> Result<Array1<f64>, EstimationError> {
        Ok(match self.posterior_shift(mode)? {
            Some(shift) => &self.beta + shift,
            None => self.beta.clone(),
        })
    }

    /// The mean and the covariance of the coefficients under `mode`. `None` for a fit without that
    /// covariance. A fit whose posterior has no centre refuses.
    pub fn posterior_moments(
        &self,
        mode: InferenceCovarianceMode,
    ) -> Result<Option<(Array1<f64>, Cow<'_, Array2<f64>>)>, EstimationError> {
        let mean = self.posterior_mean(mode)?;
        let covariance = match self.posterior_root(mode) {
            Some(root) => Some(Cow::Owned(root.dot(&root.t()))),
            None => match mode {
                InferenceCovarianceMode::Conditional => self.beta_covariance(),
                InferenceCovarianceMode::SmoothingCorrected => self.beta_covariance_corrected(),
            }
            .map(Cow::Borrowed),
        };
        Ok(covariance.map(|covariance| (mean, covariance)))
    }

    /// Assemble a fit from parts that prove a converged one and agree with each other.
    pub fn try_from_parts(mut parts: UnifiedFitResultParts) -> Result<Self, EstimationError> {
        let convergence = FitConvergenceEvidence::try_from_parts(&parts)?;
        if has_no_smoothing_coordinate(&parts.log_lambdas, &parts.artifacts) {
            // The stored fields say what the sealed evidence says. The gradient of no coordinate
            // and its certificate are vacuous, not a measured stationary outer equation.
            parts.outer_iterations = 0;
            parts.outer_gradient_norm = None;
            parts.artifacts.criterion_certificate = None;
        }
        let Some(training_sample_size) = std::num::NonZeroUsize::new(parts.training_sample_size)
        else {
            bail_fit_result_invariant!("UnifiedFitResult training_sample_size must be positive");
        };
        let fit = Self {
            beta: flatten_block_betas(&parts.blocks),
            blocks: parts.blocks,
            training_sample_size,
            training_response_fingerprint: parts.training_response_fingerprint,
            log_lambdas: parts.log_lambdas,
            lambdas: parts.lambdas,
            likelihood_family: parts.likelihood_family,
            likelihood_scale: parts.likelihood_scale,
            log_likelihood_normalization: parts.log_likelihood_normalization,
            log_likelihood: parts.log_likelihood,
            deviance: parts.deviance,
            reml_score: parts.reml_score,
            stable_penalty_term: parts.stable_penalty_term,
            penalized_objective: parts.penalized_objective,
            outer_iterations: parts.outer_iterations,
            convergence,
            outer_gradient_norm: parts.outer_gradient_norm,
            standard_deviation: parts.standard_deviation,
            covariance_conditional: parts.covariance_conditional,
            covariance_corrected: parts.covariance_corrected,
            inference: parts.inference,
            fitted_link: parts.fitted_link,
            geometry: parts.geometry,
            block_states: parts.block_states,
            max_abs_eta: parts.max_abs_eta,
            artifacts: parts.artifacts,
            inner_cycles: parts.inner_cycles,
            // The external REML fit path (`fit.rs`) fills both in from the optimizer's counters
            // (#1575).
            outer_cost_evals: 0,
            inner_pirls_solves: 0,
        };
        fit.validate_fields()?;
        Ok(fit)
    }

    /// Whether the fit still holds what its assembly established: its fields are public, and a
    /// saved one was written elsewhere.
    pub fn validate_numeric_finiteness(&self) -> Result<(), EstimationError> {
        if self.outer_iterations != self.convergence.outer_iterations() {
            bail_fit_result_invariant!(
                "UnifiedFitResult outer iteration count does not match its sealed convergence \
                 evidence"
            );
        }
        if self.beta != flatten_block_betas(&self.blocks) {
            bail_fit_result_invariant!(
                "UnifiedFitResult decoded beta must match coefficient blocks concatenated in \
                 block order"
            );
        }
        let evidence = FitOuterConvergenceEvidence::of(
            self.outer_iterations,
            &self.log_lambdas,
            &self.artifacts,
        );
        let certified = match evidence {
            Ok((_, outer)) => matches!(outer, FitOuterConvergenceEvidence::Analytic(_)),
            Err(reason) => bail_fit_result_invariant!(
                "UnifiedFitResult holds no evidence of its convergence: {reason}"
            ),
        };
        if self.convergence.outer_certificate().is_some() != certified {
            bail_fit_result_invariant!(
                "UnifiedFitResult convergence evidence kind does not match its \
                 smoothing-coordinate geometry"
            );
        }
        self.validate_fields()
    }

    /// Whether every field is finite and agrees with the others.
    fn validate_fields(&self) -> Result<(), EstimationError> {
        if self.blocks.is_empty() {
            bail_fit_result_invariant!("UnifiedFitResult requires at least one coefficient block");
        }
        if self.log_lambdas.len() != self.lambdas.len() {
            bail_fit_result_invariant!(
                "UnifiedFitResult lambda mismatch: log_lambdas={}, lambdas={}",
                self.log_lambdas.len(),
                self.lambdas.len()
            );
        }
        for (idx, block) in self.blocks.iter().enumerate() {
            finite(&format!("blocks[{idx}].beta"), &block.beta)?;
            finite(&format!("blocks[{idx}].edf"), [&block.edf])?;
            finite(&format!("blocks[{idx}].lambdas"), &block.lambdas)?;
        }
        self.validate_centre_and_roots()?;
        if flatten_block_lambdas(&self.blocks) != self.lambdas {
            bail_fit_result_invariant!(
                "UnifiedFitResult top-level lambdas must match block lambdas concatenated in \
                 block order"
            );
        }
        finite("log_lambdas", &self.log_lambdas)?;
        finite("lambdas", &self.lambdas)?;
        if !log_lambdas_match_lambdas(&self.log_lambdas, &self.lambdas) {
            bail_fit_result_invariant!(
                "UnifiedFitResult log_lambdas must equal ln(lambdas) elementwise"
            );
        }
        validate_likelihood_scale_estimation(self.likelihood_scale)?;
        if let Some(spec) = self.likelihood_family.as_ref() {
            GlmLikelihoodSpec { spec: spec.clone(), scale: self.likelihood_scale }
                .resolved_scale()?;
        }
        finite("log_likelihood", [&self.log_likelihood])?;
        finite("deviance", [&self.deviance])?;
        finite("stable_penalty_term", [&self.stable_penalty_term])?;
        finite("standard_deviation", [&self.standard_deviation])?;
        finite("outer_gradient_norm", &self.outer_gradient_norm)?;
        // `None` is the one way to say that there is no criterion. The two are one objective under
        // two names, so a reader of either must learn that it is absent.
        finite("reml_score", &self.reml_score)?;
        finite("penalized_objective", &self.penalized_objective)?;
        if self.reml_score.is_none() != self.penalized_objective.is_none() {
            bail_fit_result_invariant!(
                "UnifiedFitResult reml_score and penalized_objective must be present or absent \
                 together; got reml_score={:?}, penalized_objective={:?}",
                self.reml_score,
                self.penalized_objective
            );
        }
        // At the exact-fit Gaussian boundary `φ̂ = 0` makes the restricted likelihood unbounded, so
        // a number here stands in for `−∞`. Refused here, no route can bring back the placeholder
        // 0.0 that a summary once printed as a criterion (#2595).
        if let Some(reml_score) = self.reml_score
            && self.at_zero_dispersion_boundary()
        {
            bail_fit_result_invariant!(
                "UnifiedFitResult reports a REML/LAML criterion {reml_score} at the exact-fit \
                 Gaussian boundary (profiled scale sigma_hat = 0), where the restricted \
                 likelihood is unbounded and no finite criterion exists; report `None`"
            );
        }
        let p = self.beta.len();
        for (label, name, covariance) in [
            ("conditional", "beta_covariance", &self.covariance_conditional),
            ("smoothing-corrected", "beta_covariance_corrected", &self.covariance_corrected),
        ] {
            finite(name, covariance.iter().flatten())?;
            require_shape(&format!("{label} covariance"), covariance, (p, p))?;
            // The published standard errors derive from these (#2955), so a diagonal that has none
            // is refused here, by name, and they need no `Result`.
            if let Some(covariance) = covariance {
                gam_problem::dispersion_cov::se_from_covariance(covariance).map_err(|reason| {
                    EstimationError::InvalidInput(format!(
                        "UnifiedFitResult {label} covariance has an invalid diagonal: {reason}"
                    ))
                })?;
            }
        }
        for (idx, state) in self.block_states.iter().enumerate() {
            finite(&format!("block_states[{idx}].beta"), &state.beta)?;
            finite(&format!("block_states[{idx}].eta"), &state.eta)?;
        }
        if !self.block_states.is_empty() && self.block_states.len() != self.blocks.len() {
            bail_fit_result_invariant!(
                "UnifiedFitResult block state count mismatch: blocks={}, block_states={}",
                self.blocks.len(),
                self.block_states.len()
            );
        }
        validate_fitted_link_estimation(&self.fitted_link)?;
        let active_dim = match self.geometry.as_ref() {
            Some(geometry) => self.validate_geometry(geometry)?,
            None => p,
        };
        if let Some(inference) = self.inference.as_ref() {
            self.validate_inference(inference, active_dim)?;
        }
        Ok(())
    }

    /// The posterior's centre and the roots of the covariances have the coefficients' coordinates.
    fn validate_centre_and_roots(&self) -> Result<(), EstimationError> {
        let p = self.beta.len();
        if let PosteriorCenter::Beside { conditional, corrected } = &self.artifacts.posterior_center {
            for NormalLaw { shift, root } in std::iter::once(conditional).chain(corrected) {
                if let Some(shift) = shift {
                    finite("posterior_center", shift)?;
                }
                if let Some(root) = root {
                    finite("posterior_center", root)?;
                }
                let rows = [shift.as_ref().map(Array1::len), root.as_ref().map(Array2::nrows)];
                if let Some(rows) = rows.into_iter().flatten().find(|&rows| rows != p) {
                    bail_fit_result_invariant!(
                        "UnifiedFitResult has a posterior law of {rows} coefficients for {p}"
                    );
                }
            }
            if self.covariance_corrected.is_some() && corrected.is_none() {
                bail_fit_result_invariant!(
                    "UnifiedFitResult has a posterior law without its smoothing-corrected part"
                );
            }
        }
        let roots = &self.artifacts.covariance_roots;
        for (label, root, covariance) in [
            ("conditional", &roots.conditional, &self.covariance_conditional),
            ("corrected", &roots.corrected, &self.covariance_corrected),
        ] {
            let Some(root) = root else { continue };
            finite("covariance_roots", root)?;
            if covariance.is_none() || root.nrows() != p {
                bail_fit_result_invariant!(
                    "UnifiedFitResult has a root of its {label} covariance with {} rows for {p} \
                     coefficients, and the covariance itself is {}",
                    root.nrows(),
                    if covariance.is_some() { "there" } else { "missing" }
                );
            }
        }
        Ok(())
    }

    /// The geometry lifts to these blocks. Returns the number of its active coordinates, the frame
    /// of the penalized Hessian.
    fn validate_geometry(&self, geometry: &FitGeometry) -> Result<usize, EstimationError> {
        geometry.validate_numeric_finiteness()?;
        let sample_size = self.training_sample_size.get();
        if let Some(working) = geometry.working.as_ref()
            && working.response.len() < sample_size
        {
            bail_fit_result_invariant!(
                "UnifiedFitResult has {} working rows for a training_sample_size of {sample_size}",
                working.response.len()
            );
        }
        let gauge = &geometry.coefficient_gauge;
        let raw_widths = gauge.raw_widths();
        if !raw_widths.iter().copied().eq(self.blocks.iter().map(|block| block.beta.len())) {
            bail_fit_result_invariant!(
                "UnifiedFitResult geometry coefficient gauge has raw blocks of widths \
                 {raw_widths:?}, not those of the {} fitted blocks",
                self.blocks.len()
            );
        }
        let active_dim = gauge.reduced_total();
        validate_dense_hessian_export(
            "UnifiedFitResult geometry active-coordinate penalized Hessian",
            &geometry.penalized_hessian,
            active_dim,
        )?;
        Ok(active_dim)
    }

    fn validate_inference(
        &self,
        inference: &FitInference,
        active_dim: usize,
    ) -> Result<(), EstimationError> {
        inference.validate_numeric_finiteness()?;
        let p = self.beta.len();
        for (name, count) in [
            ("edf_by_block", inference.edf_by_block.len()),
            ("penalty_block_trace", inference.penalty_block_trace.len()),
        ] {
            if count != self.lambdas.len() {
                bail_fit_result_invariant!(
                    "UnifiedFitResult EDF smoothing-parameter count mismatch: {name}={count}, \
                     lambdas={}",
                    self.lambdas.len()
                );
            }
        }
        validate_dense_hessian_export(
            "UnifiedFitResult inference penalized Hessian",
            &inference.penalized_hessian,
            active_dim,
        )?;
        if let Some(geometry) = self.geometry.as_ref()
            && geometry.penalized_hessian != inference.penalized_hessian
        {
            bail_fit_result_invariant!(
                "UnifiedFitResult geometry penalized Hessian must match inference.penalized_hessian"
            );
        }
        if let Some(errors) = inference.factorized_standard_errors.as_ref() {
            if errors.len() != p {
                bail_fit_result_invariant!(
                    "UnifiedFitResult factorized standard error length mismatch: got {}, expected \
                     {p}",
                    errors.len()
                );
            }
            require_nonnegative("factorized standard error", errors)?;
            // Beside a covariance they would be a second copy of its diagonal, which can go stale
            // (#2955).
            if self.covariance_conditional.is_some() {
                bail_fit_result_invariant!(
                    "UnifiedFitResult carries factorized standard errors beside a conditional \
                     covariance; the standard errors of a published covariance derive from it"
                );
            }
        }
        if let Some(factorized) = inference.smoothing_correction_factorized.as_ref() {
            // It is solved with the standard errors beside it. A fit that publishes a covariance
            // carries the correction and the corrected covariance themselves (#3283).
            if inference.factorized_standard_errors.is_none() || self.covariance_corrected.is_some()
            {
                bail_fit_result_invariant!(
                    "UnifiedFitResult carries a factorized smoothing correction beside a \
                     published covariance; it exists only beside factorized standard errors"
                );
            }
            let SmoothingFactors { noise, narrowing, spread } = &factorized.factors;
            if spread.nrows() != p
                || factorized.standard_errors.len() != p
                || narrowing.nrows() != active_dim
            {
                bail_fit_result_invariant!(
                    "UnifiedFitResult factorized smoothing correction shape mismatch: spread \
                     {:?}, standard errors {}, expected {p} coefficients; narrowing {:?}, \
                     expected {active_dim} rows",
                    spread.dim(),
                    factorized.standard_errors.len(),
                    narrowing.dim()
                );
            }
            if !(*noise > 0.0) {
                bail_fit_result_invariant!(
                    "UnifiedFitResult factorized smoothing correction scales the noise by {noise:?}"
                );
            }
            require_nonnegative(
                "factorized corrected standard error",
                &factorized.standard_errors,
            )?;
        }
        // `XᵀWX` is a covariant quadratic form like `H`, so it lives in `H`'s active frame
        // (gam#3346).
        for (name, matrix, dim) in [
            ("frequentist covariance", &inference.beta_covariance_frequentist, p),
            ("weighted Gram", &inference.weighted_gram, active_dim),
            ("coefficient influence", &inference.coefficient_influence, p),
            ("smoothing correction", &inference.smoothing_correction, p),
            ("first-order smoothing correction", &inference.smoothing_correction_first_order, p),
        ] {
            require_shape(name, matrix, (dim, dim))?;
        }
        Ok(())
    }
}

impl UnifiedFitResult {
    /// The conditional Bayesian covariance `Vb = T H⁻¹ Tᵀ·φ` in the saved frame `β = Tθ + a`.
    ///
    /// It takes `λ̂` as known, which is right where the caller fixed the smoothing parameters.
    /// Where they were estimated, the default, an interval wants
    /// [`Self::beta_covariance_corrected`], and `predict()` uses that.
    ///
    /// Unlike the sampling covariance `Vf` it holds the bias of the smoothing,
    /// `Vb − Vf = φ·H⁻¹SH⁻¹ ⪰ 0`. That is why its intervals cover at their nominal rate across the
    /// function (Nychka 1988, Marra & Wood 2012).
    pub fn beta_covariance(&self) -> Option<&Array2<f64>> {
        self.covariance_conditional.as_ref()
    }

    /// `R` with `R·Rᵀ` the covariance of [`Self::beta_covariance`], where the fit has one
    /// ([`CovarianceRoots`]).
    pub fn beta_covariance_root(&self) -> Option<&Array2<f64>> {
        self.artifacts.covariance_roots.conditional.as_ref()
    }

    /// `R` with `R·Rᵀ` the covariance of [`Self::beta_covariance_corrected`], where the fit has one.
    pub fn beta_covariance_corrected_root(&self) -> Option<&Array2<f64>> {
        match self.covariance_corrected {
            Some(_) => self.artifacts.covariance_roots.corrected.as_ref(),
            None => has_no_smoothing_coordinate(&self.log_lambdas, &self.artifacts)
                .then(|| self.beta_covariance_root())
                .flatten(),
        }
    }

    /// The frequentist sandwich covariance `Ve = H⁻¹ X'WX H⁻¹ * φ̂` of Wood and mgcv.
    pub fn beta_covariance_ve(&self) -> Option<&Array2<f64>> {
        self.inference
            .as_ref()
            .and_then(|inf| inf.beta_covariance_frequentist.as_ref())
    }

    /// Get coefficient-space influence matrix `F = H^{-1}X'WX` if available.
    pub fn coefficient_influence(&self) -> Option<&Array2<f64>> {
        self.inference
            .as_ref()
            .and_then(|inf| inf.coefficient_influence.as_ref())
    }

    /// The weighted Gram `X'WX = H − S(λ)` in the saved frame of `beta` and the covariances, which
    /// the corrected degrees of freedom of Wood, Pya and Säfken pair with the uncertainty of the
    /// smoothing parameters (#1027).
    ///
    /// It is stored in the active frame of the penalized Hessian and moves like
    /// [`Self::saved_frame_penalized_hessian`] (gam#3346). `Ok(None)` when the fit carries none,
    /// `Err` when the gauge is rectangular and it has no unique form.
    pub fn saved_frame_weighted_gram(
        &self,
    ) -> Result<Option<std::borrow::Cow<'_, Array2<f64>>>, String> {
        self.inference
            .as_ref()
            .and_then(|inf| inf.weighted_gram.as_ref())
            .map(|gram| self.active_quadratic_form_in_saved_frame(gram))
            .transpose()
    }

    /// The penalized Hessian in the saved coefficient frame: `T⁻ᵀ H_θ T⁻¹` under a square gauge
    /// `β = Tθ + a`. Under a rectangular one it has none, which is an `Err` and not a Hessian of
    /// the wrong frame (gam#3346).
    pub fn saved_frame_penalized_hessian(
        &self,
    ) -> Result<Option<std::borrow::Cow<'_, Array2<f64>>>, String> {
        self.penalized_hessian()
            .map(|hessian| self.active_quadratic_form_in_saved_frame(hessian))
            .transpose()
    }

    /// `β̂ − a`: the saved-frame coefficients measured from the gauge's affine
    /// shift `a` of `β = Tθ + a`.
    ///
    /// The active penalty `θᵀS_θθ` is centred at `a` in the saved frame,
    /// `(β − a)ᵀ T⁻ᵀS_θT⁻¹ (β − a)`, so stationarity in θ pushes forward to
    /// `H_saved·(β̂ − a) = X_savedᵀW(z − X_saved·a)`: a score read off `H·β`
    /// must read it off `H·(β̂ − a)`, with the shift as the known offset every
    /// `τ = 0` null keeps (gam#3346).
    pub fn beta_from_gauge_shift(&self) -> Result<std::borrow::Cow<'_, Array1<f64>>, String> {
        match self.geometry.as_ref() {
            Some(geometry)
                if geometry
                    .coefficient_gauge
                    .affine_shift
                    .iter()
                    .any(|&shift| shift != 0.0) =>
            {
                let shift = &geometry.coefficient_gauge.affine_shift;
                if shift.len() != self.beta.len() {
                    return Err(format!(
                        "the coefficient gauge's affine shift has {} coordinates but beta has {}",
                        shift.len(),
                        self.beta.len()
                    ));
                }
                Ok(std::borrow::Cow::Owned(&self.beta - shift))
            }
            _ => Ok(std::borrow::Cow::Borrowed(&self.beta)),
        }
    }

    fn active_quadratic_form_in_saved_frame<'a>(
        &self,
        form: &'a Array2<f64>,
    ) -> Result<std::borrow::Cow<'a, Array2<f64>>, String> {
        match self.geometry.as_ref() {
            Some(geometry) if !geometry.coefficient_gauge.is_identity() => geometry
                .coefficient_gauge
                .push_forward_quadratic_form(form)
                .map(std::borrow::Cow::Owned),
            _ => Ok(std::borrow::Cow::Borrowed(form)),
        }
    }

    /// The likelihood of a built-in family and its response dispersion, which Royston-Parmar
    /// survival doesn't have. `None` for a custom family.
    fn likelihood_and_dispersion(
        &self,
    ) -> Result<Option<(GlmLikelihoodSpec, Option<Dispersion>)>, EstimationError> {
        use gam_problem::ResolvedLikelihoodScale::{ProfiledGaussian, Unspecified};
        let Some(spec) = self.likelihood_family.clone() else {
            return Ok(None);
        };
        let likelihood = GlmLikelihoodSpec { spec, scale: self.likelihood_scale };
        let scale = likelihood.resolved_scale()?;
        let dispersion = match scale {
            Unspecified => None,
            ProfiledGaussian => {
                Some(dispersion_from_likelihood(&likelihood, Some(self.standard_deviation))?)
            }
            _ => Some(dispersion_from_likelihood(&likelihood, None)?),
        };
        Ok(Some((likelihood, dispersion)))
    }

    /// Dispersion used to scale covariance matrices.
    pub fn dispersion(&self) -> Option<Dispersion> {
        self.inference.as_ref().map(|inf| inf.dispersion)
    }

    /// The dispersion `φ̂` of the response: `σ̂²` of a Gaussian, `1/shape` of a Gamma, `1/(1+φ)` of
    /// a Beta, `1` where the family fixes it. It widens the intervals of *observations*. The
    /// covariance of the coefficients has another scale ([`Self::coefficient_covariance_scale`]),
    /// because most working weights already carry `1/φ` (#679).
    ///
    /// It comes from the family and its scale, so a saved fit without an inference block has it
    /// too, and a dispersion in that block must agree with it exactly. A family without one is an
    /// error.
    pub fn dispersion_phi(&self) -> Result<f64, EstimationError> {
        self.scalar_dispersion_phi()?.ok_or_else(|| {
            EstimationError::InvalidInput(
                "this fit's family has no scalar response dispersion".to_string(),
            )
        })
    }

    /// [`Self::dispersion_phi`], or `None` for a fit that has none: a custom family or
    /// Royston-Parmar survival. Every other failure is still an error (gam#3297).
    pub fn scalar_dispersion_phi(&self) -> Result<Option<f64>, EstimationError> {
        let Some((_, Some(dispersion))) = self.likelihood_and_dispersion()? else {
            return Ok(None);
        };
        if let Some(cached) = self.dispersion()
            && cached != dispersion
        {
            return Err(EstimationError::InvalidInput(format!(
                "cached inference dispersion {cached:?} disagrees with family-resolved dispersion \
                 {dispersion:?}"
            )));
        }
        Ok(Some(dispersion.phi()))
    }

    /// The factor of `H⁻¹` in `Vb`, for a saved model whose `Vb` is formed again from the
    /// factorized Hessian.
    ///
    /// It is `σ̂²` for the profiled Gaussian and one for every family whose working weight already
    /// carries the dispersion or the full Fisher information (#679). It is one for a custom family
    /// too, whose objective is its complete negative log-likelihood (gam#2765).
    pub fn coefficient_covariance_scale(&self) -> Result<f64, EstimationError> {
        let Some((likelihood, dispersion)) = self.likelihood_and_dispersion()? else {
            return Ok(1.0);
        };
        // A family without a dispersion has the unit scale that its likelihood states (gam#3568).
        let phi = dispersion.map_or(1.0, |dispersion| dispersion.phi());
        Ok(likelihood.coefficient_covariance_scale(phi)?)
    }

    /// Whether this fit selected any smoothing coordinate. `lambdas` doesn't say so: a
    /// joint-penalty family leaves it empty (#2898).
    pub fn has_smoothing_coordinate(&self) -> bool {
        !has_no_smoothing_coordinate(&self.log_lambdas, &self.artifacts)
    }

    /// The covariance `Vp` that also holds the uncertainty of `λ̂`, **the one to use wherever the
    /// smoothing parameters were estimated**, and what `predict()` uses. Without smoothing
    /// coordinates it is [`Self::beta_covariance`].
    ///
    /// By the law of total covariance
    ///
    /// ```text
    /// Var(β|y) = E_ρ[φ·H(ρ)⁻¹] + Cov_ρ[β̂(ρ)],
    /// ```
    ///
    /// which is `Vb + J V_ρ Jᵀ` to first order at `ρ̂` (Wood, Pya & Säfken 2016), with `J = ∂β̂/∂ρ`
    /// and `V_ρ` the inverse outer Hessian on its identified subspace.
    /// [`Self::smoothing_correction_method`] says how this fit formed it.
    pub fn beta_covariance_corrected(&self) -> Option<&Array2<f64>> {
        self.covariance_corrected.as_ref().or_else(|| {
            has_no_smoothing_coordinate(&self.log_lambdas, &self.artifacts)
                .then(|| self.beta_covariance())
                .flatten()
        })
    }

    /// Conditional standard errors: `sqrt(diag)` of [`Self::beta_covariance`],
    /// the one store (#2955), or the factorized branch's solved diagonal when
    /// the fit publishes no covariance (#2960).
    pub fn beta_standard_errors(&self) -> Option<Array1<f64>> {
        match self.beta_covariance() {
            Some(covariance) => Some(standard_errors_of_published_covariance(covariance)),
            None => self
                .inference
                .as_ref()
                .and_then(|inf| inf.factorized_standard_errors.clone()),
        }
    }

    /// Smoothing-corrected standard errors: `sqrt(diag)` of
    /// [`Self::beta_covariance_corrected`], with its exact identity form for a
    /// fit that has no smoothing coordinate, whose standard errors are then the
    /// conditional ones.
    pub fn beta_standard_errors_corrected(&self) -> Option<Array1<f64>> {
        match self.covariance_corrected.as_ref() {
            Some(covariance) => Some(standard_errors_of_published_covariance(covariance)),
            None => match self.smoothing_correction_factorized() {
                // The factorized branch's corrected standard errors (#3283).
                Some(factorized) => Some(factorized.standard_errors.clone()),
                None => has_no_smoothing_coordinate(&self.log_lambdas, &self.artifacts)
                    .then(|| self.beta_standard_errors())
                    .flatten(),
            },
        }
    }

    /// The smoothing correction of a fit whose inference stayed factorized, as
    /// factors, and the corrected standard errors (#3283). A fit that
    /// publishes a covariance returns `None` here and carries
    /// [`Self::beta_covariance_corrected`] instead.
    pub fn smoothing_correction_factorized(&self) -> Option<&FactorizedSmoothingCorrection> {
        self.inference
            .as_ref()
            .and_then(|inference| inference.smoothing_correction_factorized.as_ref())
    }

    /// Add one correction matrix to the published conditional and corrected covariances, the
    /// only store of each (#2955), whose standard errors then derive from the corrected
    /// matrices. The frequentist covariance and the smoothing-correction matrix are separate
    /// estimators and stay as they are. A fit that publishes standard errors without a
    /// covariance is refused, because no correction can reach a diagonal alone.
    pub fn add_coefficient_covariance_correction(
        &mut self,
        correction: &Array2<f64>,
    ) -> Result<(), EstimationError> {
        if self
            .inference
            .as_ref()
            .is_some_and(|inf| inf.factorized_standard_errors.is_some())
        {
            crate::bail_invalid_estim!(
                "a covariance correction cannot reach standard errors published without their covariance"
            );
        }
        if self.posterior_root(InferenceCovarianceMode::Conditional).is_some() {
            crate::bail_invalid_estim!(
                "a covariance correction cannot reach the posterior's nearest normal"
            );
        }
        type Covariance = Option<Array2<f64>>;
        let corrected = |label: &str, published: &Covariance| -> Result<Covariance, _> {
            let Some(covariance) = published else {
                return Ok(None);
            };
            if covariance.dim() != correction.dim() {
                crate::bail_invalid_estim!(
                    "covariance correction of shape {:?} does not match the {label} covariance of \
                     shape {:?}",
                    correction.dim(),
                    covariance.dim()
                );
            }
            let corrected = covariance + correction;
            match gam_problem::dispersion_cov::se_from_covariance(&corrected) {
                Ok(_) => Ok(Some(corrected)),
                Err(reason) => Err(EstimationError::InvalidInput(format!(
                    "corrected {label} covariance has an invalid diagonal: {reason}"
                ))),
            }
        };
        // Both are judged before either is assigned, so a refused correction leaves the fit as it
        // was (gam#2929).
        let conditional = corrected("conditional", &self.covariance_conditional)?;
        let averaged = corrected("smoothing-corrected", &self.covariance_corrected)?;
        // What is added comes from beside the smoothing parameters. It widens the average over them
        // and leaves its mean.
        if let PosteriorCenter::Beside { corrected: Some(law), .. } =
            &mut self.artifacts.posterior_center
            && let Some(root) = law.root.as_mut()
        {
            *root = root_of(&(root.dot(&root.t()) + correction))
                .map_err(EstimationError::InvalidInput)?;
        }
        self.covariance_corrected = averaged;
        self.covariance_conditional = conditional;
        self.artifacts.covariance_roots = CovarianceRoots::default();
        Ok(())
    }

    /// Takes the covariances away, with every law and standard error made of them, and says why.
    pub fn withhold_covariance(&mut self, declined: CovarianceDeclined) {
        self.covariance_conditional = None;
        self.covariance_corrected = None;
        if let Some(inference) = self.inference.as_mut() {
            inference.factorized_standard_errors = None;
            inference.smoothing_correction_factorized = None;
        }
        self.artifacts.posterior_center = PosteriorCenter::default();
        self.artifacts.covariance_declined = Some(declined);
    }

    /// Move the whole fit from the solver's frame θ to the saved frame `β = J·θ + a` of `frame`
    /// (gam#3021). A family that fits on a reparameterized design `X_fit = X_saved·J` reports in
    /// the saved frame, and a fit of which only a part moved describes two models at once.
    ///
    /// - The coefficients, the block states' copies of them and the centre of the posterior move by
    ///   `J`. The linear predictors stay, `X_saved·Jθ = X_fit·θ`.
    /// - The covariances and the smoothing corrections become `JΣJᵀ`.
    /// - The penalized Hessian, `XᵀWX` and the identified subspace stay in their active frame,
    ///   whose gauge becomes `J∘gauge`. [`Self::saved_frame_penalized_hessian`] and
    ///   [`Self::saved_frame_weighted_gram`] read them beside the rest (gam#3346).
    ///
    /// What has no unique form through a `J` that is not square is refused, and a refused lift
    /// leaves the fit as it was.
    pub fn lift_to_saved_frame(
        &mut self,
        frame: &gam_problem::gauge::Gauge,
    ) -> Result<(), EstimationError> {
        frame.validate().map_err(|reason| {
            EstimationError::InvalidInput(format!("saved-frame lift is invalid: {reason}"))
        })?;
        // Every covariance and root below then has one row for each coefficient of the blocks.
        self.validate_numeric_finiteness()?;
        let betas: Vec<_> = self.blocks.iter().map(|block| block.beta.clone()).collect();
        let states = self.block_states.iter();
        let state_betas: Vec<_> = states.map(|state| state.beta.clone()).collect();
        let starts = &frame.block_starts_reduced;
        if [&betas, &state_betas].iter().any(|betas| {
            betas.iter().map(Array1::len).ne(starts.windows(2).map(|pair| pair[1] - pair[0]))
        }) {
            crate::bail_invalid_estim!(
                "saved-frame lift: the fitted blocks or their states are not the blocks of the \
                 solver frame, which start at {starts:?}"
            );
        }
        if let Some(inference) = self.inference.as_ref() {
            for (present, what) in [
                (
                    inference.factorized_standard_errors.is_some(),
                    "standard errors without their covariance",
                ),
                (inference.coefficient_influence.is_some(), "a coefficient influence matrix"),
                (self.geometry.is_none(), "a penalized Hessian without its coefficient geometry"),
            ] {
                if present {
                    crate::bail_invalid_estim!(
                        "saved-frame lift: the fit carries {what}, which has no unique form in the \
                         saved frame"
                    );
                }
            }
        }

        let mut lifted = self.clone();
        for (block, beta) in lifted.blocks.iter_mut().zip(frame.lift_block_betas(&betas)) {
            block.beta = beta;
        }
        let states = lifted.block_states.iter_mut();
        for (state, beta) in states.zip(frame.lift_block_betas(&state_betas)) {
            state.beta = beta;
        }
        lifted.beta = flatten_block_betas(&lifted.blocks);
        let lift = |root: &Array2<f64>| frame.t_full.dot(root);
        lifted.artifacts.posterior_center.carry(|shift| frame.t_full.dot(shift), lift);
        lifted.artifacts.covariance_roots.carry(lift);
        let of_inference = lifted.inference.as_mut().map(|inference| {
            [
                &mut inference.beta_covariance_frequentist,
                &mut inference.smoothing_correction,
                &mut inference.smoothing_correction_first_order,
            ]
        });
        let published = [&mut lifted.covariance_conditional, &mut lifted.covariance_corrected];
        for covariance in published.into_iter().chain(of_inference.into_iter().flatten()).flatten()
        {
            *covariance = frame.lift_covariance(covariance);
        }
        if let Some(geometry) = lifted.geometry.as_mut() {
            geometry.coefficient_gauge =
                geometry.coefficient_gauge.left_compose(frame).map_err(|reason| {
                    EstimationError::InvalidInput(format!(
                        "saved-frame lift cannot compose with the active geometry: {reason}"
                    ))
                })?;
        }
        lifted.validate_numeric_finiteness()?;
        *self = lifted;
        Ok(())
    }

    /// The covariance definition this fit publishes, and the one every default uncertainty
    /// surface uses when the caller names none (gam#2779, #2296): smoothing-corrected whenever
    /// the fit carries that matrix, its factorized form (#3283), or its exact identity form for
    /// a fit with no smoothing coordinates; conditional otherwise. An explicit request for the
    /// corrected definition is a requirement and refuses when the matrix is absent.
    pub fn published_covariance_mode(&self) -> InferenceCovarianceMode {
        if self.beta_covariance_corrected().is_some()
            || self.smoothing_correction_factorized().is_some()
            || has_no_smoothing_coordinate(&self.log_lambdas, &self.artifacts)
        {
            InferenceCovarianceMode::SmoothingCorrected
        } else {
            InferenceCovarianceMode::Conditional
        }
    }

    pub fn display_coefficient_uncertainty(&self) -> Option<DisplayCoefficientUncertainty<'_>> {
        if let Some(standard_errors) = self.beta_standard_errors_corrected() {
            return Some(DisplayCoefficientUncertainty {
                definition: InferenceCovarianceMode::SmoothingCorrected,
                standard_errors,
                covariance: self.beta_covariance_corrected(),
            });
        }
        self.beta_standard_errors()
            .map(|standard_errors| DisplayCoefficientUncertainty {
                definition: InferenceCovarianceMode::Conditional,
                standard_errors,
                covariance: self.beta_covariance(),
            })
    }

    /// The penalized Hessian, if available, in the active geometry coordinate frame when
    /// [`Self::geometry`] is present, so it may be smaller than the saved beta vector. Pair it
    /// with `geometry.coefficient_gauge`; only an identity gauge makes this a
    /// saved/raw-coordinate Hessian.
    pub fn penalized_hessian(&self) -> Option<&Array2<f64>> {
        self.inference
            .as_ref()
            .map(|inf| inf.penalized_hessian.as_array())
            .or_else(|| {
                self.geometry
                    .as_ref()
                    .map(|geom| geom.penalized_hessian.as_array())
            })
    }

    /// The saved penalized precision of `coefficients` coefficients and, when it lives on the active
    /// coordinates of `β = T·θ + a` (`FitGeometry`), the section `T` that lifts it: the covariance
    /// of the coefficients is then `T·Cov(θ)·Tᵀ` (gam#1561).
    pub fn coefficient_precision(
        &self,
        coefficients: usize,
    ) -> Result<(&Array2<f64>, Option<&Array2<f64>>), String> {
        let precision = self
            .penalized_hessian()
            .ok_or_else(|| "the fit saved no penalized precision".to_string())?;
        let gauge = self
            .geometry
            .as_ref()
            .map(|geometry| &geometry.coefficient_gauge)
            .filter(|gauge| !gauge.is_identity());
        let (active, lift) = match gauge {
            Some(gauge) => {
                gauge.validate()?;
                if gauge.raw_total() != coefficients {
                    return Err(format!(
                        "the coefficient gauge lifts to {} coefficients instead of {coefficients}",
                        gauge.raw_total()
                    ));
                }
                (gauge.reduced_total(), Some(&gauge.t_full))
            }
            None => (coefficients, None),
        };
        if precision.dim() != (active, active) {
            return Err(format!(
                "the saved penalized precision is {}x{} for {active} active coefficients",
                precision.nrows(),
                precision.ncols()
            ));
        }
        if precision.iter().all(|&value| value == 0.0) {
            return Err("the saved penalized precision is zero".to_string());
        }
        Ok((precision, lift))
    }

    /// What the uncertainty of the smoothing parameters adds to the conditional covariance
    /// `Vb = φ·H⁻¹`, on the same scale. [`Self::smoothing_correction_method`] says how.
    pub fn smoothing_correction(&self) -> Option<&Array2<f64>> {
        self.inference
            .as_ref()
            .and_then(|inf| inf.smoothing_correction.as_ref())
    }

    /// `J·V_ρ·Jᵀ`, `J = ∂β̂/∂ρ`, which divided by `φ` gives the corrected degrees of freedom of
    /// Wood, Pya and Säfken: kept beside an averaged correction, and else the published one.
    pub fn smoothing_correction_first_order(&self) -> Option<&Array2<f64>> {
        let inference = self.inference.as_ref()?;
        inference
            .smoothing_correction_first_order
            .as_ref()
            .or(inference.smoothing_correction.as_ref())
    }

    pub fn smoothing_correction_method(&self) -> Option<SmoothingCorrectionMethod> {
        self.inference
            .as_ref()
            .and_then(|inference| inference.smoothing_correction_method)
    }

    /// The typed reason this fit retains no smoothing correction, minted at fit time (#2677).
    pub fn smoothing_correction_absence(&self) -> Option<&SmoothingCorrectionAbsence> {
        self.inference
            .as_ref()
            .and_then(|inference| inference.smoothing_correction_absence.as_ref())
    }

    /// Total effective degrees of freedom.
    pub fn edf_total(&self) -> Option<f64> {
        self.inference.as_ref().map(|inf| inf.edf_total)
    }

    /// EDF by block.
    pub fn edf_by_block(&self) -> &[f64] {
        self.inference
            .as_ref()
            .map(|inf| inf.edf_by_block.as_slice())
            .unwrap_or(&[])
    }

    /// Raw per-penalty-block trace `tr_kk = λ_kk·tr(H⁻¹ S_kk)`, aligned 1:1 with
    /// `lambdas` (#1219). Empty when the fit carries no inference block.
    pub fn penalty_block_trace(&self) -> &[f64] {
        self.inference
            .as_ref()
            .map(|inf| inf.penalty_block_trace.as_slice())
            .unwrap_or(&[])
    }

    /// Per-block rank-bound status aligned 1:1 with `penalty_block_trace` (#2901).
    /// Empty when the producing path recorded none.
    pub fn edf_rank_bound(&self) -> &[crate::estimate::EdfRankBound] {
        self.inference
            .as_ref()
            .map(|inf| inf.edf_rank_bound.as_slice())
            .unwrap_or(&[])
    }

    /// Effective degrees of freedom of a smooth/random-effect term: the trace of the influence
    /// matrix `F = H⁻¹X'WX` over the term's coefficient block,
    ///
    /// ```text
    /// edf_term = Σ_{j ∈ coeff_range} F[j,j]
    ///          = |coeff_range| − Σ_{kk ∈ term} tr_kk,   tr_kk = λ_kk·tr(H⁻¹ S_kk).
    /// ```
    ///
    /// It is additive across terms and sums to `edf_total = p − Σ_all tr_kk` (#1219, #1277).
    ///
    /// `penalty_cursor` is the index of the term's first penalty block in the flat `lambdas` /
    /// `penalty_block_trace` / `edf_by_block` layout, and `k` is the number of penalty blocks
    /// the term owns (`0` for an unpenalised term). `0.0` when the fit carries no inference
    /// block.
    pub fn per_term_edf(
        &self,
        coeff_range: std::ops::Range<usize>,
        penalty_cursor: usize,
        k: usize,
    ) -> f64 {
        let dim = coeff_range.len() as f64;
        if let Some(f) = self.coefficient_influence()
            && coeff_range.end <= f.nrows()
            && coeff_range.end <= f.ncols()
        {
            let tr = coeff_range.clone().map(|j| f[[j, j]]).sum::<f64>();
            return tr.clamp(0.0, dim);
        }
        if k == 0 {
            return dim;
        }
        // A large model never materialises `F`; the recorded traces give the same number.
        self.penalty_block_trace()
            .get(penalty_cursor..penalty_cursor + k)
            .map_or(0.0, |block| (dim - block.iter().sum::<f64>()).clamp(0.0, dim))
    }

    /// Find a block by role.
    pub fn block_by_role(&self, role: BlockRole) -> Option<&FittedBlock> {
        self.blocks.iter().find(|b| b.role == role)
    }

    /// Flat coefficient vector (all blocks concatenated).
    /// This is equivalent to `self.beta.clone()`.
    pub fn beta_flat(&self) -> Array1<f64> {
        self.beta.clone()
    }

    fn of_role(&self, role: BlockRole, field: fn(&FittedBlock) -> &Array1<f64>) -> Array1<f64> {
        self.block_by_role(role).map_or_else(|| Array1::zeros(0), |block| field(block).clone())
    }

    /// Time/baseline-hazard coefficients (survival location-scale).
    pub fn beta_time(&self) -> Array1<f64> {
        self.of_role(BlockRole::Time, |block| &block.beta)
    }

    /// Threshold coefficients (survival location-scale).
    pub fn beta_threshold(&self) -> Array1<f64> {
        self.of_role(BlockRole::Threshold, |block| &block.beta)
    }

    /// Log-sigma coefficients (survival location-scale).
    pub fn beta_log_sigma(&self) -> Array1<f64> {
        self.of_role(BlockRole::Scale, |block| &block.beta)
    }

    /// Link-wiggle coefficients (survival location-scale, optional).
    pub fn beta_link_wiggle(&self) -> Option<Array1<f64>> {
        self.block_by_role(BlockRole::LinkWiggle)
            .map(|b| b.beta.clone())
    }

    /// Smoothing parameters for threshold block.
    pub fn lambdas_threshold(&self) -> Array1<f64> {
        self.of_role(BlockRole::Threshold, |block| &block.lambdas)
    }

    /// Smoothing parameters for log-sigma block.
    pub fn lambdas_log_sigma(&self) -> Array1<f64> {
        self.of_role(BlockRole::Scale, |block| &block.lambdas)
    }

    /// Number of coefficient blocks.
    pub fn n_blocks(&self) -> usize {
        self.blocks.len()
    }

    /// The fitted state of the family's link. Most links have none, and the family itself says
    /// which link it is (#2158). The state of a beta-logistic, mixture or latent cloglog link must
    /// match the family.
    pub fn fitted_link_state(
        &self,
        family: &gam_problem::LikelihoodSpec,
    ) -> Result<FittedLinkState, EstimationError> {
        let ResponseFamily::Binomial = family.response else {
            return Ok(FittedLinkState::Standard(None));
        };
        let refused = match (&family.link, &self.fitted_link) {
            // The log link is the relative risk, where the linear predictor stays below zero. The
            // identity link is no binomial model.
            (
                InverseLink::Standard(
                    StandardLink::Logit
                    | StandardLink::Probit
                    | StandardLink::CLogLog
                    | StandardLink::LogLog
                    | StandardLink::Cauchit
                    | StandardLink::Log,
                ),
                _,
            ) => return Ok(FittedLinkState::Standard(None)),
            (InverseLink::LatentCLogLog(_), state @ FittedLinkState::LatentCLogLog { .. })
            | (InverseLink::BetaLogistic(_), state @ FittedLinkState::BetaLogistic { .. })
            | (InverseLink::Mixture(_), state @ FittedLinkState::Mixture { .. }) => {
                return Ok(state.clone());
            }
            (InverseLink::LatentCLogLog(_), _) => {
                "BinomialLatentCLogLog requires fixed latent cloglog state"
            }
            (InverseLink::BetaLogistic(_), _) => {
                "BinomialBetaLogistic requires fitted beta-logistic link parameters"
            }
            (InverseLink::Mixture(_), _) => {
                "BinomialMixture requires fitted mixture link parameters"
            }
            (InverseLink::Standard(_), _) => "unsupported (binomial, link) combination",
        };
        Err(EstimationError::InvalidInput(refused.to_string()))
    }
}

#[cfg(test)]
mod tests;
