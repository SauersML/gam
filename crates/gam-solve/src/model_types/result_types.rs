use faer::Side;
use ndarray::{Array1, Array2};
use serde::{Deserialize, Serialize};

use crate::model_types::{Dispersion, EstimationError};
use gam_linalg::faer_ndarray::FaerCholesky;
use gam_linalg::utils::stack_offsets;
use gam_terms::inference::smooth_score_test::WorkingModel;
use gam_problem::{
    FitStationarityEvidence, GlmLikelihoodSpec, InverseLink, LatentCLogLogState,
    LikelihoodScaleMetadata, LikelihoodSpec, LogLikelihoodNormalization, MixtureLinkSpec,
    MixtureLinkState, ResponseFamily, SasLinkSpec, SasLinkState, StandardLink, StationarityRung,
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
    let known = |phi| Dispersion::known(phi).map_err(|err| invalid(err.to_string()));
    let estimated_dispersion =
        |phi| Dispersion::estimated(phi).map_err(|err| invalid(err.to_string()));
    let reciprocal = |value, is_estimated| {
        Dispersion::from_reciprocal(value, is_estimated).map_err(|err| invalid(err.to_string()))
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
            estimated_dispersion(phi)
        }
        Scale::FixedGaussian { phi } => known(phi.value()),
        Scale::Unit | Scale::NegativeBinomial { .. } => Ok(Dispersion::UNIT),
        Scale::Gamma {
            scale: gam_problem::ResolvedGammaScale::Shape(shape),
            estimated: is_estimated,
        } => reciprocal(shape.value(), is_estimated),
        Scale::Gamma {
            scale: gam_problem::ResolvedGammaScale::Dispersion(phi),
            estimated,
        } => {
            if estimated {
                estimated_dispersion(phi.value())
            } else {
                known(phi.value())
            }
        }
        Scale::Tweedie { phi, estimated } | Scale::Dispersion { phi, estimated } => {
            if estimated {
                estimated_dispersion(phi.value())
            } else {
                known(phi.value())
            }
        }
        Scale::BetaPrecision {
            precision,
            estimated: is_estimated,
        } => {
            let precision = precision.value();
            let beta_dispersion = if precision >= 1.0 {
                let inv_precision = 1.0 / precision;
                inv_precision / (1.0 + inv_precision)
            } else {
                1.0 / (1.0 + precision)
            };
            if is_estimated {
                estimated_dispersion(beta_dispersion)
            } else {
                known(beta_dispersion)
            }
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

/// One outer smoothing coordinate certified stationary-at-asymptote: it has no
/// interior optimum (its gradient never clears the fixed bound), but the fitted
/// model has provably reached its rail limit to within tolerance along it
/// (#2348 Inc 1 / #2299 layer 3, #2337 Thm 2.1). The certified facts are the
/// per-coordinate outputs of
/// `crate::rho_optimizer::asymptote_certificate::assess_coordinate`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RailCoordinate {
    /// The ρ-block index of the railed coordinate.
    pub index: usize,
    /// Which rail (`λ → ∞` upper, `λ → 0` lower) it is approaching.
    pub side: crate::rho_optimizer::asymptote_certificate::AsymptoteSide,
    /// The pencil constant `ĉ` of the tail law `∂V/∂ρ = −ĉ·e^{−ρ}`: either the
    /// settled limit measured by probing back from the rail, or — when the
    /// objective can form its λ=∞ limit exactly — the analytic constant
    /// `½tr((QᵀS_kQ)⁻¹QᵀCQ)` of the face proof (#2348 Inc 5). A face
    /// coordinate the rest of the face has already pinned reports `0`: the
    /// criterion does not depend on its smoothing parameter at all.
    pub tail_constant: f64,
    /// The exact remaining criterion value-gap to the rail, `|∂V/∂ρ| = ĉ·e^{−ρ}`.
    pub value_gap: f64,
    /// The bound on remaining coefficient travel to the rail limit.
    pub estimand_travel_bound: f64,
    /// Which route established the tail, and the standard that route applied.
    /// The well-formedness rule for `tail_constant` comes from here, because
    /// the two routes genuinely differ about what a valid constant is.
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
        /// Which rung produced `bound` (#2530). Beside it inside the variant,
        /// not as a sibling field on the certificate, so the two cannot be read
        /// apart — the bound alone spans nine orders across this subsystem and
        /// says nothing about which standard it came from.
        rung: CertifiedRung,
    },
    /// Stationary-at-asymptote (#2348 Inc 1): the interior (non-railed)
    /// coordinates are gradient-stationary, and every coordinate whose gradient
    /// stays above the fixed bound all the way to a box rail is certified on a
    /// confirmed exponential tail whose fitted model already equals the rail
    /// limit to within the estimand tolerance. `interior_projected_grad_norm`
    /// is the KKT-projected gradient with the railed coordinates removed; it is
    /// the quantity compared against `bound`.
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
            // The load-bearing residual is the interior (non-railed) projected
            // gradient; the railed coordinates are certified by their tails, not
            // by a vanishing residual.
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

/// The gradient-residue floor's verdict on the interior curvature, beside the raw
/// [`OuterCriterionCertificate::hessian_psd`] measurement.
///
/// Two questions are asked of the same matrix. Whether the interior sub-block is positive
/// semidefinite as assembled is the measured fact, which reports and any consumer demanding a
/// genuine PSD certificate receive unchanged. Whether its most negative direction is distinguishable from zero by the
/// instrument that produced it is the verdict that may admit a minted optimum.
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
/// Box-KKT certifies only at a face that belongs to the model. A ρ bound does
/// when the route derives it from the term's limit model: past a #2812
/// resolvability edge every direction's effective degrees of freedom are at
/// their λ → ∞ (null-space fit) or λ → 0 (unpenalized fit) value to within the
/// criterion gradient's resolution, so the bound is where that limit holds,
/// not where a search was stopped. Any other bound (the representable
/// log-strength range, the precision box a term without penalty geometry falls
/// back to, a box a route declares without deriving it) is a representability
/// face, and projection-only stationarity there says nothing about the data.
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

/// The rung a CERTIFICATE was decided against, in owned form (#2530).
///
/// [`StationarityRung::label`] is a `&'static str` — a fixed in-process
/// vocabulary — and a certificate is a PERSISTED artifact: it round-trips
/// through `Serialize`/`Deserialize` from stored fits, where a borrowing
/// deserializer cannot produce a `'static` label. So the certificate owns its
/// label while the in-process refusal carrier keeps the static form. One
/// allocation per minted certificate, which is once per fit.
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
    /// A zero-dimensional outer problem: no estimand, so no curvature exists
    /// to be admissible or otherwise. Distinct from [`Self::NotAvailable`],
    /// which means a curvature question existed and could not be answered.
    NoEstimand,
    /// A Hessian was measured and reported a negative direction, and the criterion, evaluated
    /// along it, did not fall (#2612).
    ///
    /// The escape steps `ρ ± αv` along the minimum eigenvector, from one e-fold down to the
    /// step at which the model's own predicted decrease `½|λ_min|α²` reaches the criterion's
    /// resolution, so it covers every step at which the claim predicts something the criterion
    /// can represent. This is a statement about the matrix and not about the point: nothing
    /// established a minimum, so it is not [`Self::Measured`] with `psd: true`. Reachable only
    /// where an analytic Hessian exists and the objective can be evaluated at trial points.
    CriterionContradicted,
    /// A Hessian was measured and reported a negative direction whose claim the criterion
    /// cannot resolve at any step the adjudication may take (#3036): even the largest predicts
    /// a decrease `½|λ_min|·α_max²` under the criterion's resolution, so no trial was
    /// evaluated. Admissible, like a direction inside the gradient-residue floor.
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

    /// Whether the criterion's adjudication withdrew a measured negative
    /// direction: it contradicted the claim over its falsifiable range
    /// (#2612), or that range is empty (#3036). Either way the matrix is wrong
    /// along that direction by at least `|λ_min|` at the criterion's
    /// resolution.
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
    /// A Hessian was measured and reported a negative direction, and the criterion did not fall
    /// anywhere along it ([`CurvatureEvidence::CriterionContradicted`], #2612). Nothing showed
    /// that the point is a minimum, and the evidence that would refuse it has been
    /// contradicted.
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
    /// The gradient-residue floor's verdict on that same curvature, when it was
    /// computed. `hessian_psd` above stays the raw measurement; this records
    /// whether the most negative interior direction is below the instrument's
    /// own resolution, and by how much.
    pub curvature_floor: Option<CurvatureFloorClearance>,
    /// The Newton steps the mint took from the point the search handed over
    /// before this certificate judged it (#2954). `None` when none were taken.
    pub newton_polish: Option<NewtonPolishRecord>,
    /// How far the reported criterion value can sit from the criterion's true
    /// minimum, when the certificate's own evidence bounds it (#3331). `Some`
    /// only when a Newton decrement was formed at the point: it is the one
    /// verdict that bounds the decrease left to the minimum, also where the
    /// value's own rounding is above what the data can resolve. A first-order
    /// (gradient-band) certificate bounds the slope, not the value, so it
    /// carries `None`.
    pub criterion_error: Option<CriterionErrorBound>,
    /// The rounding band of the reported criterion value at the certified
    /// point, whatever verdict the point earned. It bounds the point's true
    /// criterion value from both sides, so the returned value plus this band is
    /// an upper bound on the criterion's minimum even where no decrement
    /// verdict bounds the decrease left. `None` where the producer measured no
    /// band.
    pub value_band: Option<f64>,
}

/// The error the certified criterion value carries (#3331), in the
/// criterion's own units.
///
/// Two independent parts. `decrease_left` is `λ̂² + band_λ²`, the Newton
/// decrement's bound on `V(ρ̂) − min V` together with the decrement's own
/// propagated rounding: the reported value can sit this far ABOVE the minimum.
/// `value_band` is the rounding band of the evaluation of `V(ρ̂)` itself: the
/// reported value can sit this far from the exact `V(ρ̂)` in either direction.
/// Comparing two fits' criteria is decided only outside the sum of both fits'
/// bounds; inside it the arithmetic has not separated them.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CriterionErrorBound {
    /// `λ̂² + band_λ²` at the certified point.
    pub decrease_left: f64,
    /// The rounding band of the criterion value at the certified point.
    pub value_band: f64,
}

/// The Newton polish a mint took before certifying (#2954).
///
/// The mint's Newton-decrement verdict is stricter than any search stop, so the
/// point a search hands over can still buy a decrease the arithmetic resolves.
/// The mint takes Newton steps on the free coordinates while each lowers the
/// criterion by more than its band and the decrement contracts, and judges the
/// point they reach. Where only the decrease left is resolvable, not a step's,
/// the last step is a settling step whose point must certify. A coordinate
/// whose Newton steps contract slower than Newton's quadratic rate toward the
/// box bound they head to is railed there when that lowers the criterion by
/// more than its band (projected Newton), and the coordinates left free are
/// polished on their own face.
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
                // Only a measured `false` consults the floor, and then only to
                // ask whether that negative direction was distinguishable from
                // zero at all.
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
        let curvature_source = match self.curvature {
            CurvatureEvidence::Measured { .. } => "terminal-analytic",
            CurvatureEvidence::NotSpent => "screening-not-spent",
            CurvatureEvidence::NotAvailable => "unavailable",
            CurvatureEvidence::NoEstimand => "no-estimand",
            // The SOURCE is still the terminal analytic Hessian — that is where
            // the (withdrawn) verdict came from. Naming the adjudication here
            // keeps the source honest while `hessian_psd=criterion-contradicted`
            // beside it carries what happened to it.
            CurvatureEvidence::CriterionContradicted => "terminal-analytic-contradicted",
            CurvatureEvidence::CriterionUnresolvable => "terminal-analytic-unresolvable",
            CurvatureEvidence::Incomplete { .. } => "terminal-analytic-incomplete",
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
            "{stationarity} hessian_psd={}{curvature_detail} curvature_source={curvature_source} railed={} → {verdict}",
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

/// Sealed proof that both optimization layers supporting a fitted model
/// reached certified optima.
///
/// The fields are private and deserialization revalidates them, so downstream
/// code cannot manufacture this proof from status booleans.  A
/// [`UnifiedFitResult`] owns one of these proofs; therefore the existence of a
/// fitted result is itself the convergence verdict.
#[derive(Clone, Debug, Serialize)]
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

impl FitConvergenceEvidence {
    fn from_serialized(raw: SerializedFitConvergenceEvidence) -> Result<Self, String> {
        // Deserialization cannot weaken the live fit-minting contract. A
        // stalled checkpoint remains diagnostic state, not a fitted model.
        if !raw.inner_status.is_converged() {
            return Err(format!(
                "inner optimizer status {:?} is not converged",
                raw.inner_status
            ));
        }
        match &raw.outer {
            FitOuterConvergenceEvidence::Fixed => {
                if raw.outer_iterations != 0 {
                    return Err(format!(
                        "fixed-outer convergence evidence cannot carry {} outer iterations",
                        raw.outer_iterations
                    ));
                }
            }
            FitOuterConvergenceEvidence::Analytic(certificate) => {
                if !certificate.certifies() {
                    return Err(format!(
                        "analytic outer convergence evidence does not certify: {}",
                        certificate.summary()
                    ));
                }
            }
        }
        Ok(Self {
            inner_status: raw.inner_status,
            outer_iterations: raw.outer_iterations,
            outer: raw.outer,
        })
    }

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

impl<'de> Deserialize<'de> for FitConvergenceEvidence {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = SerializedFitConvergenceEvidence::deserialize(deserializer)?;
        Self::from_serialized(raw).map_err(serde::de::Error::custom)
    }
}

#[derive(Clone, Debug)]
pub struct FitOptions {
    /// Resource contract used by every basis realization and spatial
    /// hyperparameter rebuild belonging to this fit. Keeping it on the fit
    /// lifecycle prevents a policy used during formula lowering from being
    /// silently replaced by the library default when the design is built.
    pub resource_policy: gam_runtime::resource::ResourcePolicy,
    pub latent_cloglog: Option<LatentCLogLogState>,
    pub mixture_link: Option<MixtureLinkSpec>,
    pub optimize_mixture: bool,
    pub sas_link: Option<SasLinkSpec>,
    pub optimize_sas: bool,
    pub compute_inference: bool,
    pub max_iter: usize,
    pub tol: f64,
    pub nullspace_dims: Vec<usize>,
    pub linear_constraints: Option<crate::pirls::LinearInequalityConstraints>,
    /// Use Jeffreys/Firth bias reduction for supported likelihoods.
    ///
    /// Model-fitting paths must pass this explicitly through every objective
    /// evaluator so baseline fits, spatial hyperparameter evaluations, outer
    /// line searches, final refits, and inference all optimize the same target.
    pub firth_bias_reduction: bool,
    /// Prior on the smoothing parameters, added to the criterion. `Flat` leaves
    /// it plain REML/LAML.
    pub rho_prior: gam_problem::RhoPrior,
    /// Fit for the evidence alone: the search ends at its certified Laplace
    /// optimum and admits no block correction there. A fit under inequality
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
    /// The fit is only where another search starts. Its own search stops at the first
    /// certified point. It admits no block correction there and does not follow the
    /// criterion along level smoothing parameters: the later search does that at its own
    /// end, on the model that is published.
    pub preliminary: bool,
}

impl Default for FitOptions {
    fn default() -> Self {
        Self {
            resource_policy: gam_runtime::resource::ResourcePolicy::default_library(),
            latent_cloglog: None,
            mixture_link: None,
            optimize_mixture: false,
            sas_link: None,
            optimize_sas: false,
            compute_inference: true,
            max_iter: 100,
            tol: 1e-6,
            nullspace_dims: Vec::new(),
            linear_constraints: None,
            firth_bias_reduction: false,
            rho_prior: gam_problem::RhoPrior::default(),
            evidence_only: false,
            start_log_strengths: None,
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
    /// Bernoulli marginal-slope with conditional latent-z calibration, a second-stage latent
    /// measure that is not `StandardNormal`, and no channel for a row's dependence on the other
    /// rows' `zeta_j` (gam#2484).
    ///
    /// A `global-empirical` fit has that channel in closed form, because the
    /// equal-mass bins are cut by cumulative weight and the allocation is constant in `zeta`;
    /// its covariance is corrected and published. Without one are a
    /// `local-empirical` measure (per-row grids, only reachable by deserializing a saved model,
    /// so there is no fit-time allocation record) and data on which the compression is not
    /// differentiable (a tied `zeta` group that a bin boundary cuts, where the left and right
    /// derivatives differ).
    ///
    /// Point estimation is unaffected and IS published; only the second-stage covariance and
    /// its standard errors are withheld.
    BmsGeneratedRegressorLatentMeasureNotStandardNormal {
        /// The measure the adequacy gate selected instead, as named by
        /// `LatentMeasureKind`: `global-empirical` or `local-empirical`.
        latent_measure: String,
        /// Which channel this fit's shape or data could not supply. Not named
        /// `reason`: that is this enum's serde tag.
        unavailable_channel: String,
    },
    /// Survival marginal-slope, conditional latent-z calibration active, and a
    /// fit shape whose per-row `d(score_beta,i)/d(zeta_i)` channel the family
    /// cannot supply (gam#2768).
    ///
    /// Same contract as the variant above and for the same reason: the naive
    /// covariance treats the generated regressor `zeta` as known, so it omits
    /// the first-stage uncertainty and is too narrow. What reaches this is `K > 1`
    /// (the shared-slope kernel sees only `z_sum`, so a per-coordinate sensitivity
    /// is not separable) and a law of the scores without a derivative in them.
    ///
    /// Point estimation is unaffected and IS published.
    SurvivalMarginalSlopeGeneratedRegressorSensitivityUnavailable {
        /// The family's own account of which channel it could not produce.
        /// Not named `reason`: that is this enum's serde tag.
        unavailable_channel: String,
        /// The coefficient covariance given the fitted first stage. A
        /// posterior-mean point integrates it; an interval must not.
        given_first_stage: Array2<f64>,
    },
    /// Bernoulli marginal-slope, conditional latent-z calibration active, and a
    /// gam#2924 residual repair block whose joint `(z, r)` covariance escalated
    /// to the conditional `Σ(a)` (gam#2985).
    ///
    /// Whatever the latent measure: `Σ(a)` is an M-estimate fitted on the
    /// calibrated score, so every `zeta_j` moves every row's anchor through it,
    /// and that implicit derivative is not supplied. Under the pooled joint
    /// covariance the block's channels are carried and the covariance IS
    /// corrected.
    ///
    /// Point estimation is unaffected and IS published.
    BmsGeneratedRegressorResidualRepairChannelUnavailable {
        /// Which channel is missing. Not named `reason`: that is this enum's
        /// serde tag.
        unavailable_channel: String,
    },
    /// Expectile (LAWS) fit whose inner solve published no dense covariance —
    /// the memory governor refused it and only a factorized diagonal of the
    /// Gaussian working-model `Vb` exists, or inference was not computed.
    ///
    /// The expectile's covariance is the penalized Newey–Powell sandwich
    /// `H⁻¹(c·Xᵀdiag(w²r²)X + φ̂S_λ)H⁻¹`, a correction of the FULL `Vb`; a
    /// diagonal alone cannot carry it, and publishing the working-model
    /// diagonal under the expectile's name is the under-coverage the sandwich
    /// exists to remove. Point estimation is unaffected and IS published.
    ExpectileSandwichRequiresDenseCovariance {
        /// Coefficient count whose dense covariance was not admitted.
        coefficients: usize,
    },
}

impl CovarianceDeclined {
    /// One-paragraph explanation suitable for a CLI line or an error surface.
    /// Kept beside the variant so every consumer renders the same sentence.
    pub fn explain(&self) -> String {
        match self {
            Self::BmsGeneratedRegressorLatentMeasureNotStandardNormal {
                latent_measure,
                unavailable_channel,
            } => {
                format!(
                    "no coefficient covariance was published for this bernoulli marginal-slope \
                     fit: the conditional latent-z location-scale calibration fired, its \
                     calibrated residual then failed the standard-normal adequacy gate, and the \
                     second-stage latent measure is therefore `{latent_measure}`. The \
                     Murphy-Topel generated-regressor correction needs the TOTAL derivative of \
                     the score in the latent coordinate, which for a measure built from the \
                     whole calibrated-residual vector includes a cross-row channel through the \
                     grid. gam#2484 derived that channel and a global-empirical fit publishes \
                     the corrected covariance; this fit cannot, because \
                     {unavailable_channel}. Publishing the UNCORRECTED covariance instead is not \
                     admissible: it omits the first-stage uncertainty the correction exists to \
                     add, so the intervals would be too narrow and, on the wire, \
                     indistinguishable from corrected ones. The point estimates are unaffected \
                     and are published. See gam#2484 for the channel and gam#2718 for this \
                     contract."
                )
            }
            Self::SurvivalMarginalSlopeGeneratedRegressorSensitivityUnavailable {
                unavailable_channel,
                ..
            } => {
                format!(
                    "no coefficient covariance was published for this survival marginal-slope \
                     fit: the conditional latent-z location-scale calibration fired, so the \
                     fitted score is a GENERATED regressor whose first stage was estimated from \
                     the same data, and the Murphy-Topel correction for that needs a per-row \
                     mixed derivative of the score in the latent coordinate which this fit's \
                     shape cannot supply -- {unavailable_channel}. Publishing the UNCORRECTED \
                     covariance instead is not admissible: it omits the first-stage uncertainty \
                     the correction exists to add, so the intervals would be too narrow and, on \
                     the wire, indistinguishable from corrected ones. The point estimates are \
                     unaffected and are published. See gam#2768."
                )
            }
            Self::BmsGeneratedRegressorResidualRepairChannelUnavailable {
                unavailable_channel,
            } => {
                format!(
                    "no coefficient covariance was published for this bernoulli marginal-slope \
                     fit: the conditional latent-z location-scale calibration fired, so the \
                     fitted score is a GENERATED regressor whose first stage was estimated from \
                     the same data, and the fit carries a gam#2924 residual repair block. The \
                     Murphy-Topel correction needs the total derivative of every coefficient's \
                     score in the latent coordinate, and this block's is missing one channel: \
                     {unavailable_channel}. Publishing the UNCORRECTED covariance \
                     instead is not admissible: it omits the first-stage uncertainty the \
                     correction exists to add, so the intervals would be too narrow and, on the \
                     wire, indistinguishable from corrected ones. The point estimates are \
                     unaffected and are published. See gam#2985."
                )
            }
            Self::ExpectileSandwichRequiresDenseCovariance { coefficients } => {
                format!(
                    "no coefficient covariance was published for this expectile fit: its inner \
                     solve published no dense {coefficients}-coefficient covariance (the memory \
                     governor did not admit it, or inference was not computed), and the \
                     expectile's Newey-Powell sandwich covariance is a correction of that full \
                     matrix which a factorized diagonal or a bare Hessian cannot carry. \
                     Publishing the Gaussian working-model standard errors instead is not \
                     admissible: the asymmetric weights are not inverse variances, so those \
                     intervals under-cover wherever the noise is large. The point estimates are \
                     unaffected and are published."
                )
            }
        }
    }
}

/// A check for a basin lower than the one a certified outer search reached
/// (#1561, #1464), run by [`crate::rho_optimizer::probe_face_for_a_lower_basin`].
///
/// A certified optimum is a local minimum of its criterion. The criterion is
/// read once, one inner solve, at a face of the search box: the standard REML
/// path's least-penalized face, or the face opposite a railed curvature κ̂. A
/// face value strictly below the certified optimum's is a point of the same
/// criterion lower than a local minimum, so a lower basin exists, and a second
/// certified search then runs from the face. The two certified optima are
/// compared by the multistart's keep-best rule, and the lower is published.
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

/// The normal law that stands for the posterior of the coefficients. The published coefficients are
/// the mode of a fit without inequality constraints and the published covariances have its curvature.
/// Under a curved link the mode of a skewed posterior is not its mean, and the nearest normal
/// has another width.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum PosteriorCenter {
    /// At the published coefficients.
    #[default]
    AtCoefficients,
    /// This far from the published coefficients.
    Shifted {
        shift: Array1<f64>,
        /// Of its covariances, `None` where the published ones are near enough. The corrected one is
        /// the published one, moved by what moves the conditional one.
        roots: Option<CovarianceRoots>,
    },
    /// Nowhere that could be found, for this reason: the data say too little for a posterior mean.
    NotFound(String),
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
    /// Read through [`UnifiedFitResult::posterior_shift`].
    pub posterior_center: PosteriorCenter,
    /// Read through [`UnifiedFitResult::beta_covariance_root`] and
    /// [`UnifiedFitResult::beta_covariance_corrected_root`].
    pub covariance_roots: CovarianceRoots,
    pub null_space_logdet: Option<f64>,
    pub null_space_dim: Option<usize>,
    /// Deviance `D₀` of the intercept-only model on the training rows, weights
    /// and family, the denominator of the reported deviance explained
    /// `1 − D/D₀`. Recorded at fit time because a saved model keeps no response.
    /// `None` when the fit has no single intercept or carries an offset (the
    /// intercept-only reference would then not be nested in the fitted model).
    pub null_deviance: Option<f64>,
    /// Whether this binomial fit read its prior weights as trial counts: the
    /// response carried a proportion strictly inside `(0, 1)`, so a row with
    /// weight `m` is `Binomial(m, p)/m` and a new row's weight is its own trial
    /// count. `false` for every other family and for a 0/1 response, whose
    /// weights are case weights on a Bernoulli row. Recorded at fit time because
    /// a saved model keeps no response; the observation band and generative
    /// draws read it to pick the predictive law.
    pub binomial_trial_counts: bool,
    pub survival_link_wiggle_knots: Option<Array1<f64>>,
    pub survival_link_wiggle_degree: Option<usize>,
    /// First-order optimality certificate from the outer smoothing-parameter
    /// optimization (#934): gradient-vs-objective FD audit at the returned
    /// optimum, Hessian-PD probe, λ-rail flags. `None` when the outer ran
    /// gradient-free or an audit probe could not evaluate.
    pub criterion_certificate: Option<OuterCriterionCertificate>,
    /// What the standard REML path's lower-face probe found after its first
    /// certified search (#1561): the criterion at the least-penalized face of the
    /// ρ domain, and whether a second search ran from there and which optimum was
    /// published. `None` on every other route, and on a model that predates it.
    pub lower_face_probe: Option<FaceProbe>,
    /// Regularized inverse REML/LAML outer Hessian over `rho = log(lambda)`,
    /// aligned with [`UnifiedFitResult::lambdas`]. This is the narrow #740
    /// handoff consumed by estimated-lambda Lawley LR corrections; it is
    /// computed from the same path as smoothing-parameter uncertainty and is
    /// re-derivable, so it is not serialized.
    #[serde(default, skip_serializing, skip_deserializing)]
    pub rho_covariance: Option<Array2<f64>>,
    /// Selected per-component log-smoothing parameters of the full-width JOINT
    /// penalty (gam#1587/#561). Families whose smoothing is carried by a joint
    /// penalty (the multinomial centered `Σ_t λ_t (M ⊗ S_t)` metric) leave their
    /// per-block penalty lists — and hence [`UnifiedFitResult::lambdas`] — empty,
    /// so the only place the converged `ρ_t` survives is here. `None` for every
    /// per-block-only family. Re-derivable from a refit, so not serialized; it is
    /// consumed by the multinomial reporting path to reconstruct per-(class,term)
    /// λ, per-class EDF, and the influence matrix `F = I − H⁻¹ S_λ`.
    #[serde(default, skip_serializing, skip_deserializing)]
    pub joint_log_lambdas: Option<Array1<f64>>,
    /// Whether the fit optimized the Firth/Jeffreys-adjusted likelihood.
    /// Persisted (serialized) so saved-model posterior sampling reconstructs
    /// the SAME target the fit optimized — dropping the Jeffreys term Φ(β)
    /// from the sampled log-posterior silently samples a different model
    /// (#2245 finding 16). `false` for fits that never engaged Firth.
    pub firth_bias_reduction: bool,
    /// The typed evidence on which the custom-family arming lifecycle armed this
    /// fit's Jeffreys/Firth prior (#979). `None` when the lifecycle did not arm
    /// it, either because the unarmed objective certified or because the fit
    /// did not run through the lifecycle. Serialized, so a saved model says
    /// which objective its coefficients are the mode of, and why.
    pub jeffreys_arming_evidence: Option<gam_problem::jeffreys_arming::JeffreysArmingEvidence>,
    /// Set when this fit certified an unarmed, unconstrained mode whose
    /// penalized information is singular on the directions no smoothing
    /// parameter reaches (#3164): its Laplace posterior is improper, which is
    /// the evidence the custom-family arming lifecycle arms on. The terminal
    /// posterior assembly measures it from the same precision it publishes.
    /// Re-derivable from that precision and consumed only by the lifecycle, so
    /// not serialized.
    #[serde(default, skip_serializing, skip_deserializing)]
    pub improper_penalty_null_posterior:
        Option<gam_problem::jeffreys_arming::JeffreysArmingEvidence>,
    /// Why this fit withheld a coefficient covariance it could have published (gam#2718), see
    /// [`CovarianceDeclined`]. `None` makes no claim: a covariance may be there, or absent because
    /// nobody asked for it. Serialized, because whoever reads a saved model's standard errors would
    /// otherwise misread the absence.
    ///
    /// Nothing forces a consumer to read this field. That is safe as long as every consumer of
    /// `covariance_conditional` and of the `beta_covariance` and `beta_standard_errors` accessors
    /// passes an absence on. One that puts a zero or an identity in its place would need the
    /// `Option` to become an enum. [`UnifiedFitResult::beta_covariance_corrected`] returns `Vb` for
    /// `Vp` only without smoothing coordinates, where the two are equal.
    ///
    /// What is withheld can still be computed: [`UnifiedFitResult::penalized_hessian`] stays,
    /// because degrees of freedom, whitening and prediction read it, and `φ·H⁻¹` is the covariance
    /// that leaves the first-stage uncertainty out and is too narrow. It is only never shipped
    /// under the name of the corrected one. Implementing that correction (gam#2484) ends the
    /// withholding.
    ///
    /// A new producer must persist the whole fit result, so that the reason reaches the saved
    /// model.
    pub covariance_declined: Option<CovarianceDeclined>,
    /// The certified outer point of the published search, in the outer
    /// optimizer's own coordinates, when the route that fitted the model records
    /// one: `gamfit.fit(..., warm_start_from=model)` offers it to a new fit
    /// (gam#3002, `OuterProblem::with_warm_start`), whose searches accept it only
    /// where it is certified for their own criterion. `None` on a route that
    /// records none and on a model saved before it was recorded.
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
/// A custom family whose inner coefficient objective is nonconvex can hold
/// several modes at one ρ, and the profiled criterion `V(ρ)` is a function of
/// ρ only once a rule names which mode the fit reports. The #2661 anchored
/// continuation from maximal smoothing is that rule, and a family-owned
/// objective homotopy is the stronger one where a family declares it. When
/// the continuation declines, the fit proceeds from the caller's seed and its
/// mode is a functional of that seed. This records which of these happened, so
/// a consumer reads it from the fit and can refuse a seed-selected mode
/// ([`Self::require_rule_selected`]) instead of finding it in a log.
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

impl CoefficientModeSelection {
    /// Refuse a mode no rule selected: a seed-selected mode, naming the
    /// continuation's refusal, and an unrecorded one.
    pub fn require_rule_selected(&self, context: &str) -> Result<(), String> {
        match self {
            Self::UniqueMode
            | Self::ObjectiveHomotopy { .. }
            | Self::AnchoredContinuation { .. } => Ok(()),
            Self::SeedSelected { reason } => Err(format!(
                "{context}: the coefficient mode is the one the caller's seed reached, because the \
                 selection rule did not apply: {reason}"
            )),
            Self::NotRecorded => Err(format!(
                "{context}: no rule selecting the coefficient mode was recorded"
            )),
        }
    }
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
    AveragedOverStrengths { rho_dimension: usize, first_order: usize },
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
    /// The family's derivative policy exposes first-order calculus only.
    FirstOrderCapability,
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
            Self::FirstOrderCapability => "the family exposes first-order outer calculus only",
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
    /// Raw per-penalty-block trace `tr_kk = λ_kk·tr(H⁻¹ S_kk)`, one entry per smoothing
    /// parameter (aligned 1:1 with `lambdas`, like `edf_by_block`). Unclamped, in either
    /// coefficient basis (the trace of a matrix product is basis-invariant). The EDF of a term
    /// is `|coeff_range| − Σ_{kk∈term} tr_kk`, the trace of the influence matrix `F = H⁻¹X'WX`
    /// over the term's coefficient block, which is additive across terms and sums to
    /// `edf_total`. A sum of `edf_by_block` is not a term's EDF where several penalties share
    /// one coefficient range (`te`/`ti`, anisotropic, adaptive): it can exceed the model total
    /// (#1219).
    pub penalty_block_trace: Vec<f64>,
    /// Why each block's trace is confined to `[0, rank_k]`, or that it is not
    /// certified (#2901), aligned 1:1 with `penalty_block_trace`. An
    /// `Uncertified` block publishes its raw trace and an unclamped
    /// `edf_by_block` entry, and `edf_total` is unclamped whenever any block is not
    /// certified. Empty for paths that record no rank bound.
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
    /// Penalised Hessian `H = X'W_HX + S(λ)` with NO dispersion scaling.
    /// When [`UnifiedFitResult::geometry`] is present, this matrix shares its
    /// exact active coefficient frame and therefore has dimension
    /// `geometry.coefficient_gauge.reduced_total()`. Without saved geometry it
    /// is in the saved/raw coefficient frame.
    /// Stored as `UnscaledPrecision` so callers that need the φ-scaled
    /// covariance `Vb` know they must pair this with [`Self::dispersion`].
    pub penalized_hessian: gam_problem::dispersion_cov::UnscaledPrecision,
    /// Dispersion/scale used to scale all coefficient covariance matrices.
    /// [`Dispersion`] is a validated newtype with no meaningful default (its
    /// source tag and φ are always established by the fit).
    pub dispersion: Dispersion,
    /// Marginal standard errors published WITHOUT a coefficient covariance: the standard
    /// optimizer's factorized branch solves `diag(M·Σ·Mᵀ)` through the Hessian factor when the
    /// resource governor refuses the dense bundle (#2960).
    ///
    /// Every other fit publishes its covariance in [`UnifiedFitResult::covariance_conditional`]
    /// and [`UnifiedFitResult::covariance_corrected`], the only store of each, and
    /// [`UnifiedFitResult::beta_standard_errors`] derives the standard errors from it (#2955).
    /// [`UnifiedFitResult::try_from_parts`] refuses a fit that carries both.
    pub factorized_standard_errors: Option<Array1<f64>>,
    /// The factorized branch's smoothing correction and corrected standard
    /// errors (#3283). `Some` only beside [`Self::factorized_standard_errors`]:
    /// a fit that publishes a covariance carries its correction in
    /// [`Self::smoothing_correction`] and its corrected covariance in
    /// [`UnifiedFitResult::covariance_corrected`].
    pub smoothing_correction_factorized: Option<FactorizedSmoothingCorrection>,
    /// Frequentist covariance Ve = H⁻¹ X'WX H⁻¹ * φ̂.
    pub beta_covariance_frequentist: Option<Array2<f64>>,
    /// Coefficient-space influence matrix F = H⁻¹ X'WX. Its trace is the total EDF.
    /// Where inequality constraints bind, it is the mode's influence on its active
    /// face, `Z(ZᵀHZ)⁻¹Zᵀ·X'WX`.
    pub coefficient_influence: Option<Array2<f64>>,
    /// Weighted Gram `X'WX = H − S(λ)`, in the penalized Hessian's frame (the coefficient
    /// gauge's active frame when geometry is present; read it in the saved frame through
    /// [`UnifiedFitResult::saved_frame_weighted_gram`], gam#3346). Symmetric PSD by
    /// construction on the GLM lanes, which the corrected-EDF correction `tr(X'WX·Σ_ρ)` needs:
    /// `H·F` equals it only where the stored Hessian satisfies `H·F = X'WX` (#1027).
    ///
    /// A blockwise custom-family fit publishes its likelihood curvature `H − S(λ)` here, the
    /// observed information of an arbitrary likelihood, which is PSD only at a likelihood
    /// maximum. The smooth score test refuses a term whose score covariance it leaves indefinite.
    /// The corrected-EDF correction of a fit whose criterion reads another curvature takes that
    /// one ([`FitArtifacts::criterion_correction_trace`]).
    pub weighted_gram: Option<Array2<f64>>,
    /// The penalized Hessian's identified coefficient subspace at the fitted
    /// smoothing parameters (#2901 V22): its rank, the directions no observation
    /// and no penalty pins down, and whether that rank was certified constant
    /// over the outer certificate's Newton step. `None` where the criterion did
    /// not price `½log|H|₊` on a band-identified subspace: a Firth fit's
    /// structural rank, a sparse Hessian's strict factorization, or a route that
    /// does not form this Hessian.
    pub identified_subspace: Option<IdentifiedCoefficientSubspace>,
}

/// The coefficient directions the REML criterion scored `½log|H|₊` over at the
/// fitted smoothing parameters, and the ones it dropped (#2901 V22).
///
/// `H = XᵀWX + S_λ` is priced over its eigenvalues above the rounding band
/// `p·ε·‖H‖₂`, never fewer than `rank(S_λ)`. The dropped directions lie in
/// `null(X) ∩ null(S_λ)` to that resolution: no observation and no penalty pins
/// the coefficients along them, and the fit reports the minimum-norm solution
/// there.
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
    Sas {
        state: SasLinkState,
        covariance: Option<Array2<f64>>,
    },
    BetaLogistic {
        state: SasLinkState,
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
            InverseLink::Sas(state) => Self::Sas { state, covariance },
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

pub fn saved_sas_state_from_fit(fit: &UnifiedFitResult) -> Option<SasLinkState> {
    match &fit.fitted_link {
        FittedLinkState::Sas { state, .. } | FittedLinkState::BetaLogistic { state, .. } => {
            Some(*state)
        }
        _ => None,
    }
}

pub(crate) fn validate_fitted_link_estimation(
    fitted_link: &FittedLinkState,
) -> Result<(), EstimationError> {
    match fitted_link {
        FittedLinkState::Standard(_) => Ok(()),
        FittedLinkState::LatentCLogLog { state } => {
            ensure_finite_scalar_estimation("fit_result.latent_cloglog.latent_sd", state.latent_sd)
        }
        FittedLinkState::Mixture { state, covariance } => {
            validate_all_finite_estimation(
                "fit_result.mixture_link_rho",
                state.rho.iter().copied(),
            )?;
            validate_all_finite_estimation(
                "fit_result.mixture_linkweights",
                state.pi.iter().copied(),
            )?;
            if let Some(v) = covariance.as_ref() {
                validate_all_finite_estimation(
                    "fit_result.mixture_link_param_covariance",
                    v.iter().copied(),
                )?;
            }
            Ok(())
        }
        FittedLinkState::Sas { state, covariance }
        | FittedLinkState::BetaLogistic { state, covariance } => {
            ensure_finite_scalar_estimation("fit_result.sas_epsilon", state.epsilon)?;
            ensure_finite_scalar_estimation("fit_result.sas_log_delta", state.log_delta)?;
            ensure_finite_scalar_estimation("fit_result.sas_delta", state.delta)?;
            if let Some(v) = covariance.as_ref() {
                validate_all_finite_estimation(
                    "fit_result.sas_param_covariance",
                    v.iter().copied(),
                )?;
            }
            Ok(())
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

/// Owned diagonal working-set evidence at convergence.
///
/// This evidence is distinct from coefficient geometry: Exact-Newton and
/// multi-parameter fits can retain an exact coefficient gauge and penalized
/// Hessian without having a single row-wise IRLS representation. Consumers
/// that mathematically require row evidence (currently ALO and constrained
/// Gaussian centering) must explicitly require this value.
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
    /// Exact affine lift from the active geometry coordinates (the columns of
    /// `T`) to the saved/raw coefficient blocks (the rows of `T`). This field is
    /// intentionally required on the wire: models saved before the active-frame
    /// schema must be regenerated rather than guessed as identity.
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
    pub outer_converged: bool,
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
    pub constraint_kkt: Option<crate::pirls::ConstraintKktDiagnostics>,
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
            // The solver exports no accepted-step residual on this path, so
            // there is no step comparison to report either.
            step: FitStationarityEvidence::NoComparison,
            rho_checkpoint: parts.log_lambdas.to_vec(),
        }
    }

    fn try_from_parts(parts: &UnifiedFitResultParts) -> Result<Self, EstimationError> {
        // Inner and outer stationarity are independent obligations. An outer
        // envelope certificate cannot prove that the coefficient mode
        // converged, so every diagnostic stalled/exhausted checkpoint remains
        // non-minting. A final-state gate that truly discharges convergence
        // must promote the status to `Converged` before assembly; constructors
        // never reinterpret a non-converged status as a model (SPEC rule 20).
        if !parts.pirls_status.is_converged() {
            return Err(Self::assembly_error(
                parts,
                "outer evidence was not considered because the inner mode did not report convergence"
                    .to_string(),
            ));
        }
        if !parts.outer_converged {
            return Err(Self::assembly_error(
                parts,
                "optimizer reported non-convergence".to_string(),
            ));
        }

        let no_smoothing_coordinate =
            has_no_smoothing_coordinate(&parts.log_lambdas, &parts.artifacts);
        let (outer_iterations, outer) = if no_smoothing_coordinate {
            // A zero-dimensional analytic certificate (|g|=|Pg|=bound=0) proves no equation:
            // there was no smoothing coordinate to optimize, whatever the outer driver counted.
            (0, FitOuterConvergenceEvidence::Fixed)
        } else {
            let outer = match parts.artifacts.criterion_certificate.as_ref() {
                Some(certificate) if certificate.certifies() => {
                    FitOuterConvergenceEvidence::Analytic(certificate.clone())
                }
                Some(certificate) => {
                    return Err(Self::assembly_error(
                        parts,
                        format!("analytic certificate failed: {}", certificate.summary()),
                    ));
                }
                None if parts.outer_iterations == 0 => FitOuterConvergenceEvidence::Fixed,
                None => {
                    return Err(Self::assembly_error(
                        parts,
                        "outer iterations ran without an analytic stationarity certificate"
                            .to_string(),
                    ));
                }
            };
            (parts.outer_iterations, outer)
        };

        Ok(Self {
            inner_status: parts.pirls_status,
            outer_iterations,
            outer,
        })
    }
}

/// Whether a fit had no smoothing coordinate to select: no per-block log-precision and no
/// joint-penalty log-precision.
///
/// A joint-penalty family attaches every smoothing coordinate to
/// `FitArtifacts::joint_log_lambdas` and leaves the per-block vector empty (the multinomial
/// per-class carrier, gam#1587), so an empty `log_lambdas` alone is not a zero-dimensional
/// outer problem (#2898).
fn has_no_smoothing_coordinate(log_lambdas: &Array1<f64>, artifacts: &FitArtifacts) -> bool {
    log_lambdas.is_empty()
        && artifacts
            .joint_log_lambdas
            .as_ref()
            .is_none_or(|joint| joint.is_empty())
}

/// Exact coefficient-covariance definition (#2296).
///
/// This is the canonical vocabulary for "which covariance was used": the
/// conditional-on-λ̂ Bayesian `Vb`, the smoothing-parameter-corrected `Vp`
/// (`Vb + J·Var(ρ̂)·Jᵀ`), or the frequentist sandwich `Ve`. Any surface that
/// reports coefficient uncertainty must carry one of these values resolved
/// from the matrices it actually consumed, never from the caller's request.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum CoefficientCovarianceDefinition {
    /// Conditional Bayesian covariance with smoothing parameters fixed (`Vb`).
    Conditional,
    /// Bayesian covariance including smoothing-parameter uncertainty (`Vp`).
    SmoothingCorrected,
    /// Frequentist sandwich covariance (`Ve`).
    FrequentistSandwich,
}

impl CoefficientCovarianceDefinition {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Conditional => "conditional",
            Self::SmoothingCorrected => "smoothing-corrected",
            Self::FrequentistSandwich => "frequentist-sandwich",
        }
    }
}

impl std::fmt::Display for CoefficientCovarianceDefinition {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// A definition-consistent coefficient-uncertainty view (#2296): standard
/// errors and (optional) covariance from the SAME definition, tagged with
/// that definition. Produced by
/// [`UnifiedFitResult::display_coefficient_uncertainty`].
#[derive(Clone, Debug)]
pub struct DisplayCoefficientUncertainty<'a> {
    pub definition: CoefficientCovarianceDefinition,
    /// Derived from the covariance of the same definition (#2955).
    pub standard_errors: Array1<f64>,
    /// The covariance matrix of the same definition, when the fit persists
    /// it. `None` here never falls back to another definition's matrix.
    pub covariance: Option<&'a Array2<f64>>,
}

/// `sqrt(diag)` of a published covariance, by `se_from_covariance`'s rule.
///
/// [`UnifiedFitResult::try_from_parts`] and
/// [`UnifiedFitResult::add_coefficient_covariance_correction`] refuse a store
/// whose diagonal that rule refuses, so it cannot refuse a minted store. A store
/// mutated past those checks reads back `NaN` on a materially negative
/// coordinate, never a fabricated standard error.
fn standard_errors_of_published_covariance(covariance: &Array2<f64>) -> Array1<f64> {
    match gam_problem::dispersion_cov::se_from_covariance(covariance) {
        Ok(standard_errors) => standard_errors,
        Err(_) => covariance.diag().mapv(f64::sqrt),
    }
}

/// The identity of the data a fit was trained on: the columns its likelihood reads, by value
/// (#4556 P3).
///
/// A model comparison is an evidence ratio only between two fits of one experiment. Equal row
/// counts, families and intercept-only deviances are necessary for that and do not establish
/// it. Two fits whose fingerprints agree read the same values in the same order, up to the
/// hash's collision probability.
///
/// EVERY column the likelihood reads is absorbed: a standard fit passes its response and prior
/// weights; a survival transformation fit passes the entry time, the exit time, the event code
/// and the weights. [`gam_linalg::matrix::array2_bits_fingerprint`] absorbs the column and row
/// counts before any value, so identities over different column sets never collide.
///
/// It is a value identity, not a provenance token: two runs over the same file agree, and a
/// change to one observation does not. An empty column set identifies nothing.
pub fn training_response_fingerprint(columns: &[ndarray::ArrayView1<'_, f64>]) -> u64 {
    // One matrix over every column, with each column's own length absorbed as
    // the matrix's first row. A fit's columns have one length, and a view that
    // does not is not one of them; absorbing every length makes such a set its
    // own identity rather than a panic on a total function or a column silently
    // dropped, and it is what keeps a shorter column padded with zeros from
    // colliding with a genuine zero value.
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
    /// Number of training rows that carry weight.
    ///
    /// This required wire field is the sole authority for sample-size-based
    /// post-fit inference. It deliberately cannot be reconstructed from
    /// optional IRLS evidence, a synthetic prediction grid, or the number of
    /// response coordinates.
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
    /// Complete REML/LAML objective value used for smoothing selection, when the fit has one.
    ///
    /// `None` states that **no finite criterion value exists at this fit**. The one state that
    /// produces it is the exact-fit Gaussian boundary: when the fitted mean reproduces the
    /// response to floating-point resolution the profiled scale `φ̂` is zero, the restricted
    /// likelihood is unbounded, and every quantity derived from the criterion is undefined
    /// rather than large. Consumers that rank, compare, or normalize must refuse `None` by
    /// name; the field is private so that none can read a criterion the fit never had (#2595).
    /// `log_likelihood = 0.0` tagged [`LogLikelihoodNormalization::UserProvided`] states the
    /// same at the same boundary.
    reml_score: Option<f64>,
    /// The quadratic penalty `βᵀSβ` of the published coefficients.
    pub stable_penalty_term: f64,
    /// Public objective value reported for the fit. For REML/LAML fits this is
    /// the same complete objective as `reml_score`, not `-ℓ + penalty + reml_score`,
    /// and it is absent on exactly the fits whose criterion is absent.
    penalized_objective: Option<f64>,
    /// Number of outer (smoothing parameter) iterations.
    pub outer_iterations: usize,
    /// Sealed proof that the inner and outer optimization layers converged.
    /// Private so struct literals and deserialization cannot bypass the checked
    /// constructor; inspect it through [`Self::convergence_evidence`].
    convergence: FitConvergenceEvidence,
    /// Final gradient norm of the outer optimization. `None` when no
    /// gradient was measured at termination — cache-hit short-circuit
    /// (the prior fit's converged ρ was loaded from disk), gradient-free
    /// solver, or a degenerate early-exit path where no outer ran.
    /// Fit existence is the authoritative convergence signal.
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
    /// Fitted link parameters (SAS, BetaLogistic, Mixture).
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
    /// Constraint KKT diagnostics (monotone-constrained fits).
    pub constraint_kkt: Option<crate::pirls::ConstraintKktDiagnostics>,
    /// Solver artifacts (e.g. cached PIRLS result for ALO).
    pub artifacts: FitArtifacts,
    /// Inner iterations of the final certified inner solve at the reported
    /// smoothing parameters: P-IRLS iterations on the standard path, blockwise
    /// cycles on the custom-family path.
    pub inner_cycles: usize,
    /// Number of outer REML cost-only evaluations the fit executed (each
    /// trust-region / line-search probe drives one, paying an inner P-IRLS
    /// solve). Diagnostic only — guards regressions in outer work (#1575) and
    /// is not part of the statistical contract. Zero for paths that do not run
    /// the standard external REML optimizer.
    pub outer_cost_evals: usize,
    /// Number of *actual* full-n inner P-IRLS solves the fit performed (the
    /// cache-missing solves across the seed-grid prepass, screening, multistart,
    /// and finalize). This is the true #1575 cost metric — distinct from, and
    /// typically ~2× larger than, `outer_cost_evals`, which counts outer
    /// requests including single-slot cache hits. Diagnostic only; not part of
    /// the statistical contract. Zero for paths that do not run the standard
    /// external REML optimizer.
    pub inner_pirls_solves: usize,
}

pub(crate) use gam_problem::ensure_finite_scalar_estimation;

fn validate_likelihood_scale_estimation(
    scale: LikelihoodScaleMetadata,
) -> Result<(), EstimationError> {
    match scale {
        LikelihoodScaleMetadata::ProfiledGaussian | LikelihoodScaleMetadata::Unspecified => Ok(()),
        LikelihoodScaleMetadata::FixedDispersion { phi }
        | LikelihoodScaleMetadata::EstimatedBetaPhi { phi }
        | LikelihoodScaleMetadata::FixedBetaPhi { phi }
        | LikelihoodScaleMetadata::EstimatedTweediePhi { phi }
        | LikelihoodScaleMetadata::EstimatedDispersion { phi } => {
            ensure_finite_scalar_estimation("fit_result.likelihood_scale.phi", phi)?;
            if phi > 0.0 {
                Ok(())
            } else {
                Err(EstimationError::InvalidInput(format!(
                    "fit_result.likelihood_scale.phi must be > 0, got {phi}"
                )))
            }
        }
        LikelihoodScaleMetadata::FixedGammaShape { shape }
        | LikelihoodScaleMetadata::EstimatedGammaShape { shape } => {
            ensure_finite_scalar_estimation("fit_result.likelihood_scale.shape", shape)?;
            if shape > 0.0 {
                Ok(())
            } else {
                Err(EstimationError::InvalidInput(format!(
                    "fit_result.likelihood_scale.shape must be > 0, got {shape}"
                )))
            }
        }
        // A user-fixed θ (#983) carries the identical positivity contract as an
        // estimated one — only the PIRLS refresh gate differs, not the validity
        // of the recorded value.
        LikelihoodScaleMetadata::EstimatedNegBinTheta { theta }
        | LikelihoodScaleMetadata::FixedNegBinTheta { theta } => {
            ensure_finite_scalar_estimation("fit_result.likelihood_scale.theta", theta)?;
            if theta > 0.0 {
                Ok(())
            } else {
                Err(EstimationError::InvalidInput(format!(
                    "fit_result.likelihood_scale.theta must be > 0, got {theta}"
                )))
            }
        }
    }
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
        validate_all_finite_estimation(
            "fit_result.geometry.penalized_hessian",
            self.penalized_hessian.iter().copied(),
        )?;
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
        validate_all_finite_estimation(
            "fit_result.geometry.working.weights",
            self.weights.iter().copied(),
        )?;
        validate_all_finite_estimation(
            "fit_result.geometry.working.response",
            self.response.iter().copied(),
        )?;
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
        ensure_finite_scalar_estimation("fit_result.edf_total", self.edf_total)?;
        validate_all_finite_estimation(
            "fit_result.edf_by_block",
            self.edf_by_block.iter().copied(),
        )?;
        validate_all_finite_estimation(
            "fit_result.penalty_block_trace",
            self.penalty_block_trace.iter().copied(),
        )?;
        validate_all_finite_estimation(
            "fit_result.penalized_hessian",
            self.penalized_hessian.iter().copied(),
        )?;
        if let Some(v) = self.factorized_standard_errors.as_ref() {
            validate_all_finite_estimation(
                "fit_result.factorized_standard_errors",
                v.iter().copied(),
            )?;
        }
        if let Some(factorized) = self.smoothing_correction_factorized.as_ref() {
            let SmoothingFactors { noise, narrowing, spread } = &factorized.factors;
            validate_all_finite_estimation(
                "fit_result.smoothing_correction_factorized.factors",
                narrowing.iter().chain(spread).copied().chain([*noise]),
            )?;
            validate_all_finite_estimation(
                "fit_result.smoothing_correction_factorized.standard_errors",
                factorized.standard_errors.iter().copied(),
            )?;
        }
        // These three are INFERENCE-ONLY objects derived from `H⁻¹` at the
        // fitted mode, not the fitted mean coefficients. They go non-finite
        // when the curvature at THIS rho is singular or unstable, which is a
        // property of the trial point, so they refuse with the variant that
        // says so (#2593). The message text is unchanged.
        if let Some(v) = self.beta_covariance_frequentist.as_ref() {
            gam_problem::validate_all_finite_trial_point(
                "fit_result.beta_covariance_frequentist",
                v.iter().copied(),
            )?;
        }
        if let Some(v) = self.coefficient_influence.as_ref() {
            gam_problem::validate_all_finite_trial_point(
                "fit_result.coefficient_influence",
                v.iter().copied(),
            )?;
        }
        if let Some(subspace) = self.identified_subspace.as_ref() {
            validate_all_finite_estimation(
                "fit_result.identified_subspace.unidentified_basis",
                subspace.unidentified_basis.iter().copied(),
            )?;
        }
        if let Some(v) = self.weighted_gram.as_ref() {
            gam_problem::validate_all_finite_trial_point(
                "fit_result.weighted_gram",
                v.iter().copied(),
            )?;
        }
        if let Some(v) = self.beta_covariance_frequentist.as_ref() {
            validate_all_finite_estimation(
                "fit_result.beta_covariance_frequentist",
                v.iter().copied(),
            )?;
        }
        if let Some(v) = self.smoothing_correction.as_ref() {
            validate_all_finite_estimation("fit_result.smoothing_correction", v.iter().copied())?;
        }
        if let Some(v) = self.smoothing_correction_first_order.as_ref() {
            validate_all_finite_estimation(
                "fit_result.smoothing_correction_first_order",
                v.iter().copied(),
            )?;
        }
        Ok(())
    }
}

/// Validate the *structural integrity* of an exported penalized Hessian: shape, finiteness,
/// non-zero (no placeholder), and symmetry, at `O(p²)` once at construction.
///
/// **Does not** check positive definiteness: a legitimate fit can export a positive
/// *semi*-definite Hessian. Boundary-projected coefficients in structurally constrained blocks
/// lose curvature in active directions, and a rank-deficient penalty subspace needs an LM
/// δ-ridge that the inner solver applies during the fit but that is not baked into the exported
/// `H + Σ λ_k S_k`. A consumer that needs strict definiteness checks it itself; see
/// [`validate_explicit_dense_hessian_for_whitening`] for the HMC-side gate.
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

/// Validate that a saved penalized Hessian is an explicit dense precision matrix suitable for
/// HMC whitening.
///
/// The structural gate of [`validate_dense_hessian_export`] and a bare Cholesky without a
/// δ-ridge, because the whitening Jacobian is sensitive to any artificial floor. Call it from
/// the HMC entry and not from `try_from_parts`: a boundary-projected fit fails it and is fine
/// for everything else.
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
    log_lambdas
        .iter()
        .zip(lambdas.iter())
        .all(
            |(&log_lam, &lam)| match gam_problem::checked_exp_log_strength(log_lam) {
                Ok(expected) => lam.to_bits() == expected.to_bits(),
                Err(_) => false,
            },
        )
}

/// Vertically stack a per-block `Array1<f64>` field (selected by `field`) into
/// one contiguous vector, in block order. Single helper shared by the β and λ
/// flatteners, routed through the canonical [`stack_offsets`] concatenation.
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

/// The exact-fit Gaussian boundary, from the three quantities that define it.
///
/// A free function rather than a method so the ONE definition serves the
/// accessor on a built fit, the constructor gate (which runs before a `self`
/// exists), and any reconstruction that assembles those three quantities from a
/// persisted payload. Two copies of this predicate is precisely how a fit could
/// come to report a criterion the accessor then refuses to read.
pub fn is_zero_dispersion_boundary(
    likelihood_family: Option<&LikelihoodSpec>,
    likelihood_scale: LikelihoodScaleMetadata,
    standard_deviation: f64,
) -> bool {
    likelihood_family.is_some_and(|family| family.is_gaussian_identity())
        && matches!(likelihood_scale, LikelihoodScaleMetadata::ProfiledGaussian)
        && standard_deviation == 0.0
}

/// Refuse a fit result that violates its own consistency contract. These
/// checks describe the engine's assembly, not the caller's data, so they carry
/// [`EstimationError::FitResultInvariantViolated`] rather than `InvalidInput`
/// (#2937).
macro_rules! bail_fit_result_invariant {
    ($fmt:literal $(, $($arg:tt)*)?) => {
        return Err(EstimationError::FitResultInvariantViolated(format!($fmt $(, $($arg)*)?)))
    };
    ($msg:expr $(,)?) => {
        return Err(EstimationError::FitResultInvariantViolated($msg))
    };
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
    /// Proof carried by every fitted model. Callers never need to re-check a
    /// convergence boolean; construction has already consumed and validated
    /// the inner and outer evidence.
    pub fn convergence_evidence(&self) -> &FitConvergenceEvidence {
        &self.convergence
    }

    /// The log smoothing strengths another search seeded from this fit starts
    /// at (#2954). A coordinate the certificate's Newton polish carried onto a
    /// box face, by a rail or a clamped step, is a fact about this fit's
    /// criterion, not a place to start another one: it seeds from the interior
    /// value the search handed the polish. Every other coordinate seeds from
    /// the fit's own `λ`.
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

    /// Denominator degrees of freedom for estimated-scale Wald/F references.
    ///
    /// Both in-process and persisted-model summaries call this method so the
    /// definition cannot drift between presentation surfaces.
    pub fn wald_residual_degrees_of_freedom(&self) -> Option<f64> {
        self.edf_total().and_then(|edf| {
            let residual_df = self.training_sample_size.get() as f64 - edf;
            (edf.is_finite() && residual_df.is_finite() && residual_df > 0.0).then_some(residual_df)
        })
    }

    /// Typed reason the saved coefficient vector is a constrained optimizer
    /// mode rather than the posterior mean required by the public estimand.
    pub fn posterior_moment_decline(
        &self,
    ) -> Option<&crate::constrained_posterior::ConePosteriorMomentDecline> {
        self.geometry
            .as_ref()
            .and_then(|geometry| geometry.constrained_posterior.as_ref())
            .and_then(crate::constrained_posterior::ConstrainedPosteriorGeometry::decline)
    }

    /// Refuse any operation that would label a constrained mode as a posterior
    /// mean. Keeping the converged low-level fit is valid; building a predictive
    /// model from an estimand whose moments were declined is not.
    pub fn require_posterior_mean(&self, operation: &str) -> Result<(), EstimationError> {
        if let Some(decline) = self.posterior_moment_decline() {
            return Err(EstimationError::InvalidInput(format!(
                "{operation} requires posterior-mean coefficients, but this converged constrained fit stores its optimizer mode under a typed posterior-moment decline: {}",
                decline.summary(),
            )));
        }
        Ok(())
    }

    /// The centre of the posterior less the published coefficients, `None` where they are the
    /// centre. A fit whose posterior has no centre refuses, with the reason.
    pub fn posterior_shift(&self) -> Result<Option<&Array1<f64>>, EstimationError> {
        match &self.artifacts.posterior_center {
            PosteriorCenter::AtCoefficients => Ok(None),
            PosteriorCenter::Shifted { shift, .. } => Ok(Some(shift)),
            PosteriorCenter::NotFound(reason) => {
                Err(EstimationError::InvalidInput(reason.clone()))
            }
        }
    }

    /// Roots of the covariances of the posterior's nearest normal, `None` where the published ones
    /// are its own.
    pub fn nearest_normal(&self) -> Option<&CovarianceRoots> {
        match &self.artifacts.posterior_center {
            PosteriorCenter::Shifted { roots, .. } => roots.as_ref(),
            PosteriorCenter::AtCoefficients | PosteriorCenter::NotFound(_) => None,
        }
    }

    pub fn try_from_parts(parts: UnifiedFitResultParts) -> Result<Self, EstimationError> {
        let convergence = FitConvergenceEvidence::try_from_parts(&parts)?;
        let UnifiedFitResultParts {
            blocks,
            training_sample_size,
            training_response_fingerprint,
            log_lambdas,
            lambdas,
            likelihood_family,
            likelihood_scale,
            log_likelihood_normalization,
            log_likelihood,
            deviance,
            reml_score,
            stable_penalty_term,
            penalized_objective,
            outer_iterations,
            outer_converged: _,
            outer_gradient_norm,
            standard_deviation,
            covariance_conditional,
            covariance_corrected,
            inference,
            fitted_link,
            geometry,
            block_states,
            pirls_status: _,
            max_abs_eta,
            constraint_kkt,
            artifacts,
            inner_cycles,
        } = parts;
        let mut artifacts = artifacts;
        let no_smoothing_coordinate = has_no_smoothing_coordinate(&log_lambdas, &artifacts);
        let outer_iterations = if no_smoothing_coordinate {
            0
        } else {
            outer_iterations
        };
        let outer_gradient_norm = if no_smoothing_coordinate {
            // Keep the stored artifacts in the same semantic frame as the
            // sealed evidence. A zero-length gradient/certificate is vacuous,
            // not a measured stationary outer equation.
            artifacts.criterion_certificate = None;
            None
        } else {
            outer_gradient_norm
        };

        let training_sample_size =
            std::num::NonZeroUsize::new(training_sample_size).ok_or_else(|| {
                EstimationError::FitResultInvariantViolated(
                    "UnifiedFitResult training_sample_size must be positive".to_string(),
                )
            })?;
        if blocks.is_empty() {
            bail_fit_result_invariant!("UnifiedFitResult requires at least one coefficient block");
        }
        if log_lambdas.len() != lambdas.len() {
            bail_fit_result_invariant!(
                "UnifiedFitResult lambda mismatch: log_lambdas={}, lambdas={}",
                log_lambdas.len(),
                lambdas.len()
            );
        }
        for (idx, block) in blocks.iter().enumerate() {
            validate_all_finite_estimation(
                &format!("fit_result.blocks[{idx}].beta"),
                block.beta.iter().copied(),
            )?;
            ensure_finite_scalar_estimation(&format!("fit_result.blocks[{idx}].edf"), block.edf)?;
            validate_all_finite_estimation(
                &format!("fit_result.blocks[{idx}].lambdas"),
                block.lambdas.iter().copied(),
            )?;
        }
        let beta = flatten_block_betas(&blocks);
        if let PosteriorCenter::Shifted { shift, roots } = &artifacts.posterior_center {
            validate_all_finite_estimation("fit_result.posterior_center", shift.iter().copied())?;
            if let Some(CovarianceRoots { conditional, corrected }) = roots {
                for root in [conditional, corrected].into_iter().flatten() {
                    validate_all_finite_estimation(
                        "fit_result.posterior_center",
                        root.iter().copied(),
                    )?;
                    if root.nrows() != beta.len() {
                        bail_fit_result_invariant!(
                            "UnifiedFitResult has a nearest normal of {} coefficients for {}",
                            root.nrows(),
                            beta.len()
                        );
                    }
                }
                if conditional.is_none() || (covariance_corrected.is_some() && corrected.is_none()) {
                    bail_fit_result_invariant!(
                        "UnifiedFitResult has a nearest normal without one of its covariances"
                    );
                }
            }
            if shift.len() != beta.len() {
                bail_fit_result_invariant!(
                    "UnifiedFitResult posterior centre has {} coordinates for {} coefficients",
                    shift.len(),
                    beta.len()
                );
            }
        }
        let roots = &artifacts.covariance_roots;
        for (label, root, covariance) in [
            ("conditional", &roots.conditional, &covariance_conditional),
            ("corrected", &roots.corrected, &covariance_corrected),
        ] {
            let Some(root) = root else { continue };
            validate_all_finite_estimation("fit_result.covariance_roots", root.iter().copied())?;
            if covariance.is_none() || root.nrows() != beta.len() {
                bail_fit_result_invariant!(
                    "UnifiedFitResult has a root of its {label} covariance with {} rows for {} \
                     coefficients, and the covariance itself is {}",
                    root.nrows(),
                    beta.len(),
                    if covariance.is_some() { "there" } else { "missing" }
                );
            }
        }
        let block_lambdas = flatten_block_lambdas(&blocks);
        if block_lambdas != lambdas {
            bail_fit_result_invariant!("UnifiedFitResult top-level lambdas must match block lambdas concatenated in block order"
                    .to_string(),);
        }
        validate_all_finite_estimation("fit_result.log_lambdas", log_lambdas.iter().copied())?;
        validate_all_finite_estimation("fit_result.lambdas", lambdas.iter().copied())?;
        if !log_lambdas_match_lambdas(&log_lambdas, &lambdas) {
            bail_fit_result_invariant!(
                "UnifiedFitResult log_lambdas must equal ln(lambdas) elementwise"
            );
        }
        validate_likelihood_scale_estimation(likelihood_scale)?;
        if let Some(spec) = likelihood_family.as_ref() {
            GlmLikelihoodSpec {
                spec: spec.clone(),
                scale: likelihood_scale,
            }
            .resolved_scale()
            .map_err(|error| EstimationError::InvalidInput(error.to_string()))?;
        }
        ensure_finite_scalar_estimation("fit_result.log_likelihood", log_likelihood)?;
        ensure_finite_scalar_estimation("fit_result.deviance", deviance)?;
        // A criterion that is PRESENT must still be finite: `None` is the only
        // legal way to report "no criterion", and `inf`/`NaN` remain rejected.
        if let Some(reml_score) = reml_score {
            ensure_finite_scalar_estimation("fit_result.reml_score", reml_score)?;
        }
        ensure_finite_scalar_estimation("fit_result.stable_penalty_term", stable_penalty_term)?;
        if let Some(penalized_objective) = penalized_objective {
            ensure_finite_scalar_estimation("fit_result.penalized_objective", penalized_objective)?;
        }
        // The two are the same objective under different names for every REML /
        // LAML fit, so one cannot exist without the other. Allowing the pair to
        // disagree on presence would let a consumer that reads only one of them
        // silently recover the value the other declined to state.
        if reml_score.is_none() != penalized_objective.is_none() {
            bail_fit_result_invariant!(
                "UnifiedFitResult reml_score and penalized_objective must be present or absent \
                 together; got reml_score={reml_score:?}, penalized_objective={penalized_objective:?}"
            );
        }
        // The exact-fit Gaussian boundary is not a place a criterion can exist:
        // `φ̂ = 0` makes the profiled restricted likelihood unbounded, so any
        // number offered here is a stand-in for `−∞`. Enforcing it at the ONE
        // constructor means no present or future route can reintroduce the
        // placeholder that #2595 traced `Summary.raw_reml_score = 0.0` to,
        // whether it arrives from a fast path, a saved payload, or a re-stamp.
        let at_boundary = is_zero_dispersion_boundary(
            likelihood_family.as_ref(),
            likelihood_scale,
            standard_deviation,
        );
        if at_boundary && let Some(reml_score) = reml_score {
            bail_fit_result_invariant!(
                "UnifiedFitResult reports a REML/LAML criterion {reml_score} at the exact-fit \
                 Gaussian boundary (profiled scale sigma_hat = 0), where the restricted \
                 likelihood is unbounded and no finite criterion exists; report `None`"
            );
        }
        if let Some(g) = outer_gradient_norm {
            ensure_finite_scalar_estimation("fit_result.outer_gradient_norm", g)?;
        }
        ensure_finite_scalar_estimation("fit_result.standard_deviation", standard_deviation)?;
        if let Some(v) = covariance_conditional.as_ref() {
            validate_all_finite_estimation("fit_result.beta_covariance", v.iter().copied())?;
        }
        if let Some(v) = covariance_corrected.as_ref() {
            validate_all_finite_estimation(
                "fit_result.beta_covariance_corrected",
                v.iter().copied(),
            )?;
        }
        // The published standard errors derive from these stores (#2955), so a
        // store whose diagonal `se_from_covariance` refuses is refused here, by
        // name, and the derived standard errors need no `Result`.
        for (label, covariance) in [
            ("conditional", covariance_conditional.as_ref()),
            ("smoothing-corrected", covariance_corrected.as_ref()),
        ] {
            if let Some(covariance) = covariance {
                gam_problem::dispersion_cov::se_from_covariance(covariance).map_err(|reason| {
                    EstimationError::InvalidInput(format!(
                        "UnifiedFitResult {label} covariance has an invalid diagonal: {reason}"
                    ))
                })?;
            }
        }
        if let Some(inf) = inference.as_ref() {
            inf.validate_numeric_finiteness()?;
        }
        if let Some(geom) = geometry.as_ref() {
            geom.validate_numeric_finiteness()?;
            if let Some(working) = geom.working.as_ref()
                && working.response.len() < training_sample_size.get()
            {
                bail_fit_result_invariant!(
                    "UnifiedFitResult has {} working rows for a training_sample_size of {}",
                    working.response.len(),
                    training_sample_size.get()
                );
            }
        }
        for (idx, state) in block_states.iter().enumerate() {
            validate_all_finite_estimation(
                &format!("fit_result.block_states[{idx}].beta"),
                state.beta.iter().copied(),
            )?;
            validate_all_finite_estimation(
                &format!("fit_result.block_states[{idx}].eta"),
                state.eta.iter().copied(),
            )?;
        }
        validate_fitted_link_estimation(&fitted_link)?;

        let p = beta.len();
        if let Some(cov) = covariance_conditional.as_ref()
            && (cov.nrows() != p || cov.ncols() != p)
        {
            bail_fit_result_invariant!(
                "UnifiedFitResult conditional covariance shape mismatch: got {}x{}, expected {}x{}",
                cov.nrows(),
                cov.ncols(),
                p,
                p
            );
        }
        if let Some(cov) = covariance_corrected.as_ref()
            && (cov.nrows() != p || cov.ncols() != p)
        {
            bail_fit_result_invariant!(
                "UnifiedFitResult corrected covariance shape mismatch: got {}x{}, expected {}x{}",
                cov.nrows(),
                cov.ncols(),
                p,
                p
            );
        }
        let penalized_hessian_dim = if let Some(geom) = geometry.as_ref() {
            let gauge = &geom.coefficient_gauge;
            if gauge.n_blocks() != blocks.len() {
                bail_fit_result_invariant!(
                    "UnifiedFitResult geometry coefficient gauge block count mismatch: gauge={}, fitted blocks={}",
                    gauge.n_blocks(),
                    blocks.len(),
                );
            }
            for (block_index, (raw_width, block)) in gauge
                .raw_widths()
                .into_iter()
                .zip(blocks.iter())
                .enumerate()
            {
                if raw_width != block.beta.len() {
                    bail_fit_result_invariant!(
                        "UnifiedFitResult geometry coefficient gauge raw block {block_index} has width {raw_width}, expected saved beta width {}",
                        block.beta.len(),
                    );
                }
            }
            let active_dim = gauge.reduced_total();
            validate_dense_hessian_export(
                "UnifiedFitResult geometry active-coordinate penalized Hessian",
                &geom.penalized_hessian,
                active_dim,
            )?;
            active_dim
        } else {
            p
        };
        if let Some(inf) = inference.as_ref() {
            if inf.edf_by_block.len() != lambdas.len() {
                bail_fit_result_invariant!(
                    "UnifiedFitResult EDF smoothing-parameter count mismatch: edf_by_block={}, lambdas={}",
                    inf.edf_by_block.len(),
                    lambdas.len()
                );
            }
            if inf.penalty_block_trace.len() != lambdas.len() {
                bail_fit_result_invariant!(
                    "UnifiedFitResult EDF smoothing-parameter count mismatch: penalty_block_trace={}, lambdas={}",
                    inf.penalty_block_trace.len(),
                    lambdas.len()
                );
            }
            validate_dense_hessian_export(
                "UnifiedFitResult inference penalized Hessian",
                &inf.penalized_hessian,
                penalized_hessian_dim,
            )?;
            if let Some(se) = inf.factorized_standard_errors.as_ref() {
                if se.len() != p {
                    bail_fit_result_invariant!(
                        "UnifiedFitResult factorized standard error length mismatch: got {}, expected {}",
                        se.len(),
                        p
                    );
                }
                if let Some((index, value)) = se.iter().copied().enumerate().find(|&(_, v)| v < 0.0) {
                    bail_fit_result_invariant!(
                        "UnifiedFitResult factorized standard error {index} is negative: {value:?}"
                    );
                }
                // The standard errors of a published covariance derive from it;
                // a second diagonal beside it is a copy that can go stale (#2955).
                if covariance_conditional.is_some() {
                    bail_fit_result_invariant!(
                        "UnifiedFitResult carries factorized standard errors beside a conditional \
                         covariance; the standard errors of a published covariance derive from it"
                    );
                }
            }
            if let Some(factorized) = inf.smoothing_correction_factorized.as_ref() {
                // #3283: the factorized branch's correction is solved with the
                // standard errors beside it; a fit that publishes a covariance
                // carries its correction and corrected covariance instead.
                if inf.factorized_standard_errors.is_none() || covariance_corrected.is_some() {
                    bail_fit_result_invariant!(
                        "UnifiedFitResult carries a factorized smoothing correction beside a \
                         published covariance; it exists only beside factorized standard errors"
                    );
                }
                let SmoothingFactors { noise, narrowing, spread } = &factorized.factors;
                if spread.nrows() != p
                    || factorized.standard_errors.len() != p
                    || narrowing.nrows() != penalized_hessian_dim
                {
                    bail_fit_result_invariant!(
                        "UnifiedFitResult factorized smoothing correction shape mismatch: spread \
                         {:?}, standard errors {}, expected {p} coefficients; narrowing {:?}, \
                         expected {penalized_hessian_dim} rows",
                        spread.dim(),
                        factorized.standard_errors.len(),
                        narrowing.dim()
                    );
                }
                if !(*noise > 0.0) {
                    bail_fit_result_invariant!(
                        "UnifiedFitResult factorized smoothing correction scales the noise by \
                         {noise:?}"
                    );
                }
                if let Some((index, value)) = factorized
                    .standard_errors
                    .iter()
                    .copied()
                    .enumerate()
                    .find(|&(_, v)| v < 0.0)
                {
                    bail_fit_result_invariant!(
                        "UnifiedFitResult factorized corrected standard error {index} is negative: \
                         {value:?}"
                    );
                }
            }
            if let Some(cov) = inf.beta_covariance_frequentist.as_ref()
                && (cov.nrows() != p || cov.ncols() != p)
            {
                bail_fit_result_invariant!(
                    "UnifiedFitResult frequentist covariance shape mismatch: got {}x{}, expected {}x{}",
                    cov.nrows(),
                    cov.ncols(),
                    p,
                    p
                );
            }
            // `X'WX` is a covariant quadratic form exactly like `H`, so it lives
            // in `H`'s active frame (gam#3346).
            if let Some(gram) = inf.weighted_gram.as_ref()
                && gram.dim() != (penalized_hessian_dim, penalized_hessian_dim)
            {
                bail_fit_result_invariant!(
                    "UnifiedFitResult weighted Gram shape mismatch: got {}x{}, expected the \
                     penalized Hessian's active frame {}x{}",
                    gram.nrows(),
                    gram.ncols(),
                    penalized_hessian_dim,
                    penalized_hessian_dim
                );
            }
            if let Some(f_mat) = inf.coefficient_influence.as_ref()
                && (f_mat.nrows() != p || f_mat.ncols() != p)
            {
                bail_fit_result_invariant!(
                    "UnifiedFitResult coefficient influence shape mismatch: got {}x{}, expected {}x{}",
                    f_mat.nrows(),
                    f_mat.ncols(),
                    p,
                    p
                );
            }
            if let Some(corr) = inf.smoothing_correction.as_ref()
                && (corr.nrows() != p || corr.ncols() != p)
            {
                bail_fit_result_invariant!(
                    "UnifiedFitResult smoothing correction shape mismatch: got {}x{}, expected {}x{}",
                    corr.nrows(),
                    corr.ncols(),
                    p,
                    p
                );
            }
        }
        if let Some(geom) = geometry.as_ref() {
            if let Some(inf) = inference.as_ref() {
                if geom.penalized_hessian != inf.penalized_hessian {
                    bail_fit_result_invariant!("UnifiedFitResult geometry penalized Hessian must match inference.penalized_hessian"
                            .to_string(),);
                }
            }
        }
        if !block_states.is_empty() && block_states.len() != blocks.len() {
            bail_fit_result_invariant!(
                "UnifiedFitResult block state count mismatch: blocks={}, block_states={}",
                blocks.len(),
                block_states.len()
            );
        }

        Ok(Self {
            blocks,
            training_sample_size,
            training_response_fingerprint,
            log_lambdas,
            lambdas,
            likelihood_family,
            likelihood_scale,
            log_likelihood_normalization,
            log_likelihood,
            deviance,
            reml_score,
            stable_penalty_term,
            penalized_objective,
            outer_iterations,
            convergence,
            outer_gradient_norm,
            standard_deviation,
            covariance_conditional,
            covariance_corrected,
            inference,
            fitted_link,
            geometry,
            block_states,
            beta,
            max_abs_eta,
            constraint_kkt,
            artifacts,
            inner_cycles,
            // Populated post-construction by the external REML fit path
            // (`fit.rs`) from the optimizer's outer cost-eval counter. The
            // parts builder does not carry it, so it defaults to 0 here.
            outer_cost_evals: 0,
            // Likewise populated post-construction from the optimizer's inner
            // P-IRLS solve counter (#1575); defaults to 0 here.
            inner_pirls_solves: 0,
        })
    }
    pub fn validate_numeric_finiteness(&self) -> Result<(), EstimationError> {
        if self.outer_iterations != self.convergence.outer_iterations() {
            bail_fit_result_invariant!(
                "UnifiedFitResult outer iteration count does not match its sealed convergence evidence"
            );
        }
        let expected_beta = flatten_block_betas(&self.blocks);
        if self.beta != expected_beta {
            bail_fit_result_invariant!("UnifiedFitResult decoded beta must match coefficient blocks concatenated in block order"
                    .to_string(),);
        }
        let reconstructed = Self::try_from_parts(UnifiedFitResultParts {
            blocks: self.blocks.clone(),
            training_sample_size: self.training_sample_size.get(),
            training_response_fingerprint: self.training_response_fingerprint,
            log_lambdas: self.log_lambdas.clone(),
            lambdas: self.lambdas.clone(),
            likelihood_family: self.likelihood_family.clone(),
            likelihood_scale: self.likelihood_scale,
            log_likelihood_normalization: self.log_likelihood_normalization,
            log_likelihood: self.log_likelihood,
            deviance: self.deviance,
            reml_score: self.reml_score,
            stable_penalty_term: self.stable_penalty_term,
            penalized_objective: self.penalized_objective,
            outer_iterations: self.outer_iterations,
            outer_converged: true,
            outer_gradient_norm: self.outer_gradient_norm,
            standard_deviation: self.standard_deviation,
            covariance_conditional: self.covariance_conditional.clone(),
            covariance_corrected: self.covariance_corrected.clone(),
            inference: self.inference.clone(),
            fitted_link: self.fitted_link.clone(),
            geometry: self.geometry.clone(),
            block_states: self.block_states.clone(),
            pirls_status: self.convergence.inner_status(),
            max_abs_eta: self.max_abs_eta,
            constraint_kkt: self.constraint_kkt.clone(),
            artifacts: self.artifacts.clone(),
            inner_cycles: self.inner_cycles,
        })?;
        if self.convergence.outer_certificate().is_some()
            != reconstructed.convergence.outer_certificate().is_some()
        {
            bail_fit_result_invariant!(
                "UnifiedFitResult convergence evidence kind does not match its smoothing-coordinate geometry"
            );
        }
        Ok(())
    }
}

impl UnifiedFitResult {
    /// Get the conditional Bayesian covariance matrix (`Vb`) in the saved/raw
    /// coefficient frame, if available.
    ///
    /// Contract: for an active geometry gauge `β = Tθ + a`,
    /// `Vb_raw = T H_active^{-1} Tᵀ * phi`. For an identity gauge this
    /// reduces to `H^{-1} * phi`. This is the Wood/mgcv `Vb`
    /// (Bayesian/conditional) covariance.
    ///
    /// # Which of the two published covariances to use
    ///
    /// This one treats `λ̂` as KNOWN. It is the right object when the
    /// smoothing parameters are fixed by the caller rather than estimated, and
    /// it is the reference against which
    /// [`Self::beta_covariance_corrected`] is judged: for a Gaussian identity
    /// fit with `W = I` the trace identity `E_x[xᵀVb x] = φ·edf/n` pins its
    /// size exactly, with no Monte Carlo and no truth involved.
    ///
    /// It is NOT the same as the frequentist sampling covariance `Vf`: they
    /// differ by `Vb − Vf = φ·H⁻¹SH⁻¹ ⪰ 0`, the smoothing bias term, which is
    /// exactly why a Bayesian interval built from `Vb` attains its nominal
    /// frequentist coverage across the function (Nychka 1988, Marra & Wood
    /// 2012) while an interval built from `Vf` does not.
    ///
    /// When `λ̂` was ESTIMATED — the default — the interval a user wants is
    /// [`Self::beta_covariance_corrected`], which additionally propagates the
    /// uncertainty in `λ̂` itself. `predict()` defaults to that one.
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

    /// Get the frequentist sandwich covariance (`Ve`) if available.
    ///
    /// Wood/mgcv `Ve = H⁻¹ X'WX H⁻¹ * φ̂`.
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

    /// The weighted Gram `X'WX = H − S(λ)` in the saved coefficient frame, the
    /// frame of `beta`, the covariances and the smoothing corrections — the
    /// matrix the Wood–Pya–Säfken corrected-EDF correction pairs with the
    /// smoothing-parameter uncertainty covariance (issue #1027).
    ///
    /// `X'WX` is stored beside the penalized Hessian in its active frame, so
    /// it is pushed forward through the coefficient gauge exactly like
    /// [`Self::saved_frame_penalized_hessian`] (gam#3346). `Ok(None)` when the
    /// fit carries no Gram; `Err` when it does but the gauge is rectangular,
    /// so the Gram has no unique saved-frame form.
    pub fn saved_frame_weighted_gram(
        &self,
    ) -> Result<Option<std::borrow::Cow<'_, Array2<f64>>>, String> {
        self.inference
            .as_ref()
            .and_then(|inf| inf.weighted_gram.as_ref())
            .map(|gram| self.active_quadratic_form_in_saved_frame(gram))
            .transpose()
    }

    /// The penalized Hessian in the saved coefficient frame. The stored
    /// Hessian ([`Self::penalized_hessian`]) lives in the active frame of the
    /// coefficient gauge; under a square gauge `β = Tθ + a` its saved-frame
    /// form is `T⁻ᵀ H_θ T⁻¹`, and under a rectangular one it has none, which
    /// is an `Err` rather than a Hessian of the wrong frame (gam#3346).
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

    /// Dispersion used to scale covariance matrices.
    pub fn dispersion(&self) -> Option<Dispersion> {
        self.inference.as_ref().map(|inf| inf.dispersion)
    }

    /// Canonical residual dispersion `φ̂`, the response-level observation noise (Gaussian
    /// `σ̂²`, Gamma `1/shape`, Beta `1/(1+φ)`, fixed-scale families `1`). It widens prediction
    /// *observation* intervals; it is NOT the coefficient-covariance scale (see
    /// [`Self::coefficient_covariance_scale`]). For families whose IRLS working weight already
    /// carries `1/φ`, the two differ: the coefficient covariance is `H⁻¹` (scale `1`) while
    /// this dispersion stays `1/shape` (#679).
    ///
    /// Unlike [`Self::dispersion`], which reads the `inference` block, this is computed from
    /// `likelihood_family`, `likelihood_scale` and `standard_deviation`, so it also answers for
    /// a saved fit without an inference block. A dispersion in that block must agree with it
    /// exactly. Families without a scalar response scale return an error.
    pub fn dispersion_phi(&self) -> Result<f64, EstimationError> {
        let spec = self.likelihood_family.as_ref().ok_or_else(|| {
            EstimationError::InvalidInput(
                "this fit has no engine-level family and therefore no scalar response dispersion"
                    .to_string(),
            )
        })?;
        let glm = GlmLikelihoodSpec {
            spec: spec.clone(),
            scale: self.likelihood_scale,
        };
        let profiled_standard_deviation = matches!(
            glm.resolved_scale()
                .map_err(|error| EstimationError::InvalidInput(error.to_string()))?,
            gam_problem::ResolvedLikelihoodScale::ProfiledGaussian
        )
        .then_some(self.standard_deviation);
        let resolved = dispersion_from_likelihood(&glm, profiled_standard_deviation)?;
        if let Some(cached) = self.dispersion()
            && cached != resolved
        {
            return Err(EstimationError::InvalidInput(format!(
                "cached inference dispersion {:?} disagrees with family-resolved dispersion {:?}",
                cached, resolved
            )));
        }
        Ok(resolved.phi())
    }

    /// [`Self::dispersion_phi`] when the fit's scale contract has a scalar
    /// response dispersion, and `None` exactly when it has none: a fit with no
    /// engine-level family (a custom family), or a family whose resolved scale
    /// is [`gam_problem::ResolvedLikelihoodScale::Unspecified`] (Royston-Parmar
    /// survival). The answer is read from the resolved scale, so every other
    /// dispersion failure is still an error (gam#3297).
    pub fn scalar_dispersion_phi(&self) -> Result<Option<f64>, EstimationError> {
        let Some(spec) = self.likelihood_family.as_ref() else {
            return Ok(None);
        };
        let glm = GlmLikelihoodSpec {
            spec: spec.clone(),
            scale: self.likelihood_scale,
        };
        match glm
            .resolved_scale()
            .map_err(|error| EstimationError::InvalidInput(error.to_string()))?
        {
            gam_problem::ResolvedLikelihoodScale::Unspecified => Ok(None),
            _ => self.dispersion_phi().map(Some),
        }
    }

    /// Multiplier that turns the stored unscaled inverse penalized Hessian `H⁻¹` into the
    /// reported coefficient covariance `Vb = H⁻¹·scale`: the counterpart of
    /// `GlmLikelihoodSpec::coefficient_covariance_scale` for a saved model whose `Vb` must be
    /// reconstructed from the factorized Hessian.
    ///
    /// It is the profiled residual variance `σ̂²` for the profiled Gaussian and `1.0` for every
    /// family whose IRLS working weight already carries the dispersion / full Fisher
    /// information (Gamma, Tweedie, Beta, Negative-Binomial, Poisson, Binomial; #679). A fit
    /// with no engine-level family is a custom-family fit whose objective is its complete
    /// negative log-likelihood, so its scale is `1.0` too (gam#2765).
    pub fn coefficient_covariance_scale(&self) -> Result<f64, EstimationError> {
        match &self.likelihood_family {
            Some(spec) => {
                let glm = GlmLikelihoodSpec {
                    spec: spec.clone(),
                    scale: self.likelihood_scale.clone(),
                };
                let resolved = glm
                    .resolved_scale()
                    .map_err(|error| EstimationError::InvalidInput(error.to_string()))?;
                // A family with no GLM dispersion has no dispersion to resolve, and
                // its covariance scale is the unit the spec states (gam#3568).
                if matches!(resolved, gam_problem::ResolvedLikelihoodScale::Unspecified) {
                    return glm
                        .coefficient_covariance_scale(1.0)
                        .map_err(|error| EstimationError::InvalidInput(error.to_string()));
                }
                let profiled_standard_deviation =
                    matches!(resolved, gam_problem::ResolvedLikelihoodScale::ProfiledGaussian)
                        .then_some(self.standard_deviation);
                let dispersion =
                    dispersion_from_likelihood(&glm, profiled_standard_deviation)?;
                glm.coefficient_covariance_scale(dispersion.phi())
                    .map_err(|error| EstimationError::InvalidInput(error.to_string()))
            }
            None => Ok(1.0),
        }
    }

    /// Whether this fit selected any smoothing coordinate, per-block or joint.
    ///
    /// `lambdas` holds only the per-block precisions. A joint-penalty family
    /// carries its smoothing coordinates in `artifacts.joint_log_lambdas` and
    /// leaves `lambdas` empty (the multinomial per-class carrier), so
    /// `lambdas.is_empty()` does not answer this question (#2898).
    pub fn has_smoothing_coordinate(&self) -> bool {
        !has_no_smoothing_coordinate(&self.log_lambdas, &self.artifacts)
    }

    /// The smoothing-parameter-corrected covariance `Vp` (Wood/mgcv), if available. With no
    /// smoothing coordinates the correction `J Var(rho) Jᵀ` is zero and the conditional
    /// covariance is `Vp`.
    ///
    /// # Which of the two published covariances to use
    ///
    /// **This one, whenever the smoothing parameters were estimated**, which is the default,
    /// and what `predict()` uses. It is [`Self::beta_covariance`] plus the propagated
    /// uncertainty in `λ̂` itself, by the law of total covariance
    ///
    /// ```text
    /// Var(β|y) = E_ρ[φ·H(ρ)⁻¹] + Cov_ρ[β̂(ρ)],
    /// ```
    ///
    /// evaluated to first order at `ρ̂` (Wood, Pya & Säfken 2016): `Vp = Vβ + J V_ρ Jᵀ`, with
    /// `J = ∂β̂/∂ρ` from the implicit function theorem and `V_ρ` the inverse outer Hessian on
    /// its identified subspace. Use [`Self::beta_covariance`] only when `λ` is fixed by the
    /// caller, or for the conditional-on-`λ̂` object itself.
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
        for (label, covariance) in [
            ("conditional", self.covariance_conditional.as_ref()),
            ("corrected", self.covariance_corrected.as_ref()),
        ] {
            if let Some(covariance) = covariance
                && covariance.dim() != correction.dim()
            {
                crate::bail_invalid_estim!(
                    "covariance correction of shape {:?} does not match the {label} covariance of shape {:?}",
                    correction.dim(),
                    covariance.dim()
                );
            }
        }
        if self
            .inference
            .as_ref()
            .is_some_and(|inf| inf.factorized_standard_errors.is_some())
        {
            crate::bail_invalid_estim!(
                "a covariance correction cannot reach standard errors published without their covariance"
            );
        }
        if self.nearest_normal().is_some() {
            crate::bail_invalid_estim!(
                "a covariance correction cannot reach the posterior's nearest normal"
            );
        }
        // Both corrected matrices are formed and judged before either is assigned,
        // so a refused correction leaves the fit as it was (gam-2929).
        let conditional = self
            .covariance_conditional
            .as_ref()
            .map(|covariance| covariance + correction);
        let corrected = self
            .covariance_corrected
            .as_ref()
            .map(|covariance| covariance + correction);
        for (label, covariance) in [
            ("conditional", conditional.as_ref()),
            ("smoothing-corrected", corrected.as_ref()),
        ] {
            if let Some(covariance) = covariance {
                gam_problem::dispersion_cov::se_from_covariance(covariance).map_err(|reason| {
                    EstimationError::InvalidInput(format!(
                        "corrected {label} covariance has an invalid diagonal: {reason}"
                    ))
                })?;
            }
        }
        self.covariance_conditional = conditional;
        self.covariance_corrected = corrected;
        self.artifacts.covariance_roots = CovarianceRoots::default();
        Ok(())
    }

    /// Carry the whole fit from the solver's coefficient frame θ to the saved
    /// frame `β = J·θ + a` through one exact lift `frame` (gam#3021).
    ///
    /// A family that fits on a reparameterized design (`X_fit = X_saved·J`)
    /// reports in the saved frame, and every coefficient-indexed quantity moves
    /// together or the fit describes two models at once:
    ///
    /// * the block coefficients, their block states' copies and the flat β are
    ///   lifted by `J`; the linear predictors are unchanged, `X_saved·Jθ = X_fit·θ`;
    /// * the covariances (conditional, corrected, frequentist) and both
    ///   smoothing-parameter corrections push forward as `JΣJᵀ`;
    /// * the penalized Hessian, the weighted Gram `XᵀWX` and the identified
    ///   subspace are covariant and stay in their active frame, whose
    ///   coefficient gauge becomes `J∘gauge`; a consumer that pairs them with
    ///   saved-frame objects reads them through
    ///   [`Self::saved_frame_penalized_hessian`] and
    ///   [`Self::saved_frame_weighted_gram`] (gam#3346).
    ///
    /// A quantity with no unique lift through a non-square `J` is refused, not
    /// dropped: standard errors published without their covariance, the
    /// influence matrix `H⁻¹XᵀWX`, and a stored reparameterization basis. The fit
    /// is rebuilt through the constructor's invariants before it replaces
    /// `self`, so a refused lift leaves the fit as it was.
    pub fn lift_to_saved_frame(
        &mut self,
        frame: &gam_problem::gauge::Gauge,
    ) -> Result<(), EstimationError> {
        frame.validate().map_err(|reason| {
            EstimationError::InvalidInput(format!("saved-frame lift is invalid: {reason}"))
        })?;
        let active_widths: Vec<usize> = self.blocks.iter().map(|block| block.beta.len()).collect();
        let frame_active_widths: Vec<usize> = frame
            .block_starts_reduced
            .windows(2)
            .map(|pair| pair[1] - pair[0])
            .collect();
        if active_widths != frame_active_widths {
            crate::bail_invalid_estim!(
                "saved-frame lift expects fitted block widths {frame_active_widths:?}, the fit has {active_widths:?}"
            );
        }
        if self.block_states.len() != self.blocks.len() {
            crate::bail_invalid_estim!(
                "saved-frame lift needs one block state per fitted block, got {} for {}",
                self.block_states.len(),
                self.blocks.len()
            );
        }
        if self.beta != flatten_block_betas(&self.blocks) {
            crate::bail_invalid_estim!(
                "saved-frame lift: the flat coefficients disagree with the fitted blocks before the lift"
            );
        }
        let active_total = frame.reduced_total();
        let push_forward = |matrix: &Array2<f64>, label: &str| -> Result<Array2<f64>, EstimationError> {
            if matrix.dim() != (active_total, active_total) {
                crate::bail_invalid_estim!(
                    "saved-frame lift: the {label} is {}x{}, the solver frame is {active_total}x{active_total}",
                    matrix.nrows(),
                    matrix.ncols()
                );
            }
            Ok(frame.lift_covariance(matrix))
        };

        let mut lifted = self.clone();
        let block_betas: Vec<Array1<f64>> = self.blocks.iter().map(|b| b.beta.clone()).collect();
        for (block, beta) in lifted.blocks.iter_mut().zip(frame.lift_block_betas(&block_betas)) {
            block.beta = beta;
        }
        let state_betas: Vec<Array1<f64>> =
            self.block_states.iter().map(|s| s.beta.clone()).collect();
        if state_betas.iter().map(Array1::len).ne(active_widths.iter().copied()) {
            crate::bail_invalid_estim!(
                "saved-frame lift: the block states are not at the fitted block widths {active_widths:?}"
            );
        }
        for (state, beta) in lifted
            .block_states
            .iter_mut()
            .zip(frame.lift_block_betas(&state_betas))
        {
            state.beta = beta;
        }
        lifted.beta = flatten_block_betas(&lifted.blocks);
        let lift = |root: &Array2<f64>| frame.t_full.dot(root);
        if let PosteriorCenter::Shifted { shift, roots } = &mut lifted.artifacts.posterior_center {
            *shift = frame.t_full.dot(shift);
            if let Some(roots) = roots {
                roots.carry(lift);
            }
        }
        lifted.artifacts.covariance_roots.carry(lift);
        lifted.covariance_conditional = self
            .covariance_conditional
            .as_ref()
            .map(|v| push_forward(v, "conditional covariance"))
            .transpose()?;
        lifted.covariance_corrected = self
            .covariance_corrected
            .as_ref()
            .map(|v| push_forward(v, "corrected covariance"))
            .transpose()?;
        if let Some(inference) = lifted.inference.as_mut() {
            for (present, label) in [
                (
                    inference.factorized_standard_errors.is_some(),
                    "standard errors published without their covariance",
                ),
                (
                    inference.coefficient_influence.is_some(),
                    "coefficient influence matrix",
                ),
            ] {
                if present {
                    crate::bail_invalid_estim!(
                        "saved-frame lift: the fit carries a {label}, which has no unique lift to the saved frame"
                    );
                }
            }
            for (slot, label) in [
                (
                    &mut inference.beta_covariance_frequentist,
                    "frequentist covariance",
                ),
                (&mut inference.smoothing_correction, "smoothing correction"),
                (
                    &mut inference.smoothing_correction_first_order,
                    "first-order smoothing correction",
                ),
            ] {
                if let Some(matrix) = slot.take() {
                    *slot = Some(push_forward(&matrix, label)?);
                }
            }
        }
        match lifted.geometry.as_mut() {
            Some(geometry) => {
                geometry.coefficient_gauge =
                    geometry.coefficient_gauge.left_compose(frame).map_err(|reason| {
                        EstimationError::InvalidInput(format!(
                            "saved-frame lift cannot compose with the active geometry: {reason}"
                        ))
                    })?;
            }
            None if lifted.inference.is_some() => {
                crate::bail_invalid_estim!(
                    "saved-frame lift: a penalized Hessian without its coefficient geometry is in the \
                     solver frame and has no pushforward to the saved frame"
                );
            }
            None => {}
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
                definition: CoefficientCovarianceDefinition::SmoothingCorrected,
                standard_errors,
                covariance: self.beta_covariance_corrected(),
            });
        }
        self.beta_standard_errors()
            .map(|standard_errors| DisplayCoefficientUncertainty {
                definition: CoefficientCovarianceDefinition::Conditional,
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
    /// The traces give it wherever each of the `p` coefficients counts: the columns of a smooth
    /// kernel are nearly dependent, and there the diagonal of `F` is large numbers that cancel to
    /// nothing but rounding. A binding constraint and a direction that the data do not identify
    /// take coefficients away, and only `F` says from which term.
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
        let traces = self.penalty_block_trace();
        let counted = self.edf_total().map(|total| total + traces.iter().sum::<f64>());
        let every_one_counts = counted.is_some_and(|p| p > self.beta.len() as f64 - 0.5);
        let own = traces.get(penalty_cursor..penalty_cursor + k);
        let influence = self
            .coefficient_influence()
            .filter(|f| coeff_range.end <= f.nrows().min(f.ncols()));
        let edf = match (own, influence) {
            (Some(own), influence) if every_one_counts || influence.is_none() => {
                dim - own.iter().sum::<f64>()
            }
            (_, Some(f)) => coeff_range.map(|j| f[[j, j]]).sum(),
            (_, None) if k == 0 => dim,
            (_, None) => 0.0,
        };
        edf.clamp(0.0, dim)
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

    /// Time/baseline-hazard coefficients (survival location-scale).
    pub fn beta_time(&self) -> Array1<f64> {
        self.block_by_role(BlockRole::Time)
            .map(|b| b.beta.clone())
            .unwrap_or_else(|| Array1::zeros(0))
    }

    /// Threshold coefficients (survival location-scale).
    pub fn beta_threshold(&self) -> Array1<f64> {
        self.block_by_role(BlockRole::Threshold)
            .map(|b| b.beta.clone())
            .unwrap_or_else(|| Array1::zeros(0))
    }

    /// Log-sigma coefficients (survival location-scale).
    pub fn beta_log_sigma(&self) -> Array1<f64> {
        self.block_by_role(BlockRole::Scale)
            .map(|b| b.beta.clone())
            .unwrap_or_else(|| Array1::zeros(0))
    }

    /// Link-wiggle coefficients (survival location-scale, optional).
    pub fn beta_link_wiggle(&self) -> Option<Array1<f64>> {
        self.block_by_role(BlockRole::LinkWiggle)
            .map(|b| b.beta.clone())
    }

    /// Smoothing parameters for threshold block.
    pub fn lambdas_threshold(&self) -> Array1<f64> {
        self.block_by_role(BlockRole::Threshold)
            .map(|b| b.lambdas.clone())
            .unwrap_or_else(|| Array1::zeros(0))
    }

    /// Smoothing parameters for log-sigma block.
    pub fn lambdas_log_sigma(&self) -> Array1<f64> {
        self.block_by_role(BlockRole::Scale)
            .map(|b| b.lambdas.clone())
            .unwrap_or_else(|| Array1::zeros(0))
    }

    /// Number of coefficient blocks.
    pub fn n_blocks(&self) -> usize {
        self.blocks.len()
    }

    /// Resolve the fitted link state for a given family.
    ///
    /// For standard (non-adaptive) link families, no extra state is fitted, so
    /// this returns the bare `FittedLinkState::Standard(None)` payload — the
    /// concrete `LinkFunction` lives on the family/spec and is not duplicated
    /// into the fitted-link record.  For adaptive links (SAS, BetaLogistic,
    /// Mixture, LatentCLogLog) it validates that the stored state matches the
    /// family and clones it out.
    pub fn fitted_link_state(
        &self,
        family: &gam_problem::LikelihoodSpec,
    ) -> Result<FittedLinkState, EstimationError> {
        match (&family.response, &family.link) {
            (ResponseFamily::Gaussian, _) | (ResponseFamily::StudentT { .. }, _) => {
                Ok(FittedLinkState::Standard(None))
            }
            // Every state-less binomial link decodes to the bare `Standard(None)` payload: the
            // concrete `StandardLink` lives on the family/spec (#2158). The log link is the
            // relative-risk cell, with the feasibility set η < 0; the identity link is not a
            // legal binomial cell and falls to the catch-all.
            (
                ResponseFamily::Binomial,
                InverseLink::Standard(
                    StandardLink::Logit
                    | StandardLink::Probit
                    | StandardLink::CLogLog
                    | StandardLink::LogLog
                    | StandardLink::Cauchit
                    | StandardLink::Log,
                ),
            ) => Ok(FittedLinkState::Standard(None)),
            (ResponseFamily::Binomial, InverseLink::LatentCLogLog(_)) => match &self.fitted_link {
                FittedLinkState::LatentCLogLog { state } => {
                    Ok(FittedLinkState::LatentCLogLog { state: *state })
                }
                _ => Err(EstimationError::InvalidInput(
                    "BinomialLatentCLogLog requires fixed latent cloglog state".to_string(),
                )),
            },
            (ResponseFamily::Binomial, InverseLink::Sas(_)) => match &self.fitted_link {
                FittedLinkState::Sas { state, covariance } => Ok(FittedLinkState::Sas {
                    state: *state,
                    covariance: covariance.clone(),
                }),
                _ => Err(EstimationError::InvalidInput(
                    "BinomialSas requires fitted SAS link parameters".to_string(),
                )),
            },
            (ResponseFamily::Binomial, InverseLink::BetaLogistic(_)) => match &self.fitted_link {
                FittedLinkState::BetaLogistic { state, covariance } => {
                    Ok(FittedLinkState::BetaLogistic {
                        state: *state,
                        covariance: covariance.clone(),
                    })
                }
                _ => Err(EstimationError::InvalidInput(
                    "BinomialBetaLogistic requires fitted beta-logistic link parameters"
                        .to_string(),
                )),
            },
            (ResponseFamily::Binomial, InverseLink::Mixture(_)) => match &self.fitted_link {
                FittedLinkState::Mixture { state, covariance } => Ok(FittedLinkState::Mixture {
                    state: state.clone(),
                    covariance: covariance.clone(),
                }),
                _ => Err(EstimationError::InvalidInput(
                    "BinomialMixture requires fitted mixture link parameters".to_string(),
                )),
            },
            (ResponseFamily::Binomial, _) => Err(EstimationError::InvalidInput(
                "unsupported (binomial, link) combination".to_string(),
            )),
            (ResponseFamily::Poisson, _)
            | (ResponseFamily::Tweedie { .. }, _)
            | (ResponseFamily::NegativeBinomial { .. }, _)
            | (ResponseFamily::Gamma, _)
            | (ResponseFamily::InverseGaussian, _) => Ok(FittedLinkState::Standard(None)),
            (ResponseFamily::Beta { .. }, _) => Ok(FittedLinkState::Standard(None)),
            (ResponseFamily::RoystonParmar, _) => Ok(FittedLinkState::Standard(None)),
        }
    }
}

#[cfg(test)]
mod tests;
