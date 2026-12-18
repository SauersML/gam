//! The bands a Newton-decrement stationarity verdict is decided against, the
//! face it is taken on, and the gradient bound it publishes (#2954).

use super::native_coordinate;
use super::run::{OuterConfig, StationarityBoundSource};
use crate::estimate::outer_eval_capture::{CertificateEvidence, RhoGradientParts};
use crate::model_types::{CurvatureEvidence, OuterCriterionCertificate};
use ndarray::{Array1, Array2};

/// The gradient parts of the coordinate this run calls `k`. An evaluation
/// publishes its parts under the caller's index, and a canonical run
/// ([`OuterConfig::native_coordinate_order`]) names coordinates by their slot.
pub(crate) fn coordinate_parts<'e>(
    config: &OuterConfig,
    parts: &'e [RhoGradientParts],
    k: usize,
) -> Option<&'e RhoGradientParts> {
    let native = native_coordinate(config.native_coordinate_order.as_deref(), k);
    parts.iter().find(|part| part.index == native)
}

/// The error bands by which a Newton decrement certifies a stationary point (#2954), over
/// `coordinates` components of the gradient, and the band of the objective by term.
///
/// Each is the forward error of what it bands. It is charged with `γ_m = m·u/(1 − m·u)`
/// (`accumulation_growth`) for `m = n + p²` operations over the declared `n` rows and `p`
/// coefficients, the most that any sum here has.
///
/// - A component of the gradient has
///   `γ_m·(|fixed_beta_k| + |logdet_h_k| + |logdet_s_k|) + |kkt_k|`, from the evaluation's own
///   [`RhoGradientParts`](crate::estimate::outer_eval_capture::RhoGradientParts), where `kkt_k` is
///   the correction for the inner residual. The sum `|g_k|` itself would understate the band where
///   the parts cancel, and certify more.
/// - The Hessian has `γ_m·‖H‖_F`.
/// - The value has `band_f = B_channels + B_factor + |E_r| + B_quadrature`. The evaluation can't
///   resolve a smaller decrease, and to demand one would refuse points that the criterion can't
///   tell apart.
///
/// The four terms of `band_f`:
///
/// - `B_channels = γ_m·(|fixed_beta| + |logdet_h| + |logdet_s| + |kkt|)` charges each part of `V`
///   on its own size ([`CertificateCriterion`]), again because parts cancel. Without published
///   parts it is `γ_1·|V|`.
/// - `B_factor = ½·(δ_logdet + δ_penalty)` is what the backward errors of the two factorizations do
///   to `½·log|H_β|` and `½·log|S_λ|₊`, to first order ([`InnerFactorCondition`]). Each kind of
///   factor derives its own. A symmetric eigensolver has `‖E‖₂ ≤ p·ε·‖H‖₂`, so
///   `δ_logdet = p·ε·‖H‖₂·Σ 1/σ_i` over the active and regularized eigenvalues; equilibration can't
///   tighten that. The singular values of a root with band `b` give `2b·Σ 1/√σ_i`. Cholesky's error
///   is bounded entry by entry (Higham, Theorem 10.3), so `δ_logdet = p·γ_(p+1)·‖H̃⁻¹‖_F` for the
///   equilibrated `H̃ = D⁻¹HD⁻¹`, `D = diag(H)^(1/2)`. A factor without a bound beside a part that
///   isn't zero takes no verdict.
/// - `B_quadrature` is the certified error of the block-local correction `Δ_b`
///   ([`QuadratureCharge`], #784). The nodes are chosen to resolve just `band_f` (#3004), so it is
///   as large as the rest. It is zero without a correction.
/// - `E_r = ½·rᵀH_β⁻¹r` is what the residual `r` of the inner mode does to `V`
///   ([`InnerResidualCharge`]): the last penalized gradient of the inner Newton, or
///   `(XᵀWX + S_λ)β̂ − XᵀWz` of a direct solve, with the response of the log-determinant where the
///   correction formed it. The deviance read off a direct solve's factorization adds its own
///   rounding, which grows with the coefficients and which `B_channels` doesn't see. Without a
///   residual there is no verdict.
///
/// `Err` says why there are no bands, and the first-order tests of the caller decide: no declared
/// problem size, no published parts for a coordinate, a factor without a bound for `log|H_β|`, or
/// no inner residual.
///
/// The verdict's tolerance is [`DecrementTolerance::value`], `max(τ_stat − band_f, band_f)` with
/// the statistical resolution `τ_stat = 1/(2·n_eff)`. It depends neither on the units of `y` nor on
/// a constant added to `V`.
pub(crate) fn outer_decrement_bands(
    config: &OuterConfig,
    hessian: &Array2<f64>,
    coordinates: usize,
    cost: f64,
    evidence: &CertificateEvidence,
) -> Result<(opt::DecrementBands, ObjectiveBand, DecrementTolerance), DecrementVerdictNotTaken> {
    let size = &config.problem_size;
    let (Some(n_obs), Some(p_coefficients)) = (size.n_obs, size.p_coefficients) else {
        return Err(DecrementVerdictNotTaken::NoProblemSize);
    };
    let growth = gam_linalg::roundoff::accumulation_growth(n_obs + p_coefficients * p_coefficients);
    let mut gradient_band = Array1::<f64>::zeros(coordinates);
    for (k, band) in gradient_band.iter_mut().enumerate() {
        let Some(part) = coordinate_parts(config, &evidence.parts, k) else {
            return Err(DecrementVerdictNotTaken::NoGradientParts { coordinate: k });
        };
        let envelope = part.fixed_beta + part.logdet_h + part.logdet_s;
        let channels = part.fixed_beta.abs() + part.logdet_h.abs() + part.logdet_s.abs();
        *band = growth * channels + (part.total - envelope).abs();
    }
    let frobenius = hessian
        .iter()
        .map(|value| value * value)
        .sum::<f64>()
        .sqrt();
    let objective_band = outer_objective_band(config, cost, evidence)?;
    let Some(tau_stat) = size.statistical_resolution() else {
        return Err(DecrementVerdictNotTaken::NoProblemSize);
    };
    // The decrease the certificate may leave is the statistical resolution
    // less the error `V` itself carries, `τ_stat − band_f`: `λ̂² + band_λ² ≤
    // τ_stat − band_f` bounds the true decrease left, rounding included, by
    // `τ_stat`. Where `½τ_stat < band_f ≤ τ_stat` the arithmetic cannot
    // resolve that standard, and the verdict decides at the arithmetic's own
    // resolution `band_f`, the tightest decidable one, as the per-coordinate
    // band decides at `max(ε, τ − ε)` (#2954); the two meet at `band_f =
    // ½τ_stat`, and the decrease a certificate leaves stays within `τ_stat`.
    let tolerance = DecrementTolerance {
        tau_stat,
        band_f: objective_band.total(),
    };
    // Two quantities, two fields (#3012): the verdict's bar is the tolerance,
    // and `objective` is the rounding band, which opt echoes as the evidence's
    // `band_f` for every reader that asks whether a change in `V` is real.
    let bands = opt::DecrementBands {
        objective: objective_band.total(),
        tolerance: tolerance.value(),
        gradient: gradient_band,
        hessian: growth * frobenius,
    };
    Ok((bands, objective_band, tolerance))
}

/// The error `band_f` the evaluated `V` carries, by term (#2954), formed from
/// the evaluation's own [`CertificateEvidence`] exactly as
/// [`outer_decrement_bands`] forms it, without the gradient and Hessian bands or
/// the certificate's tolerance.
///
/// This is the band a comparison of two evaluated values needs (#3018): two
/// values differ resolvably exactly when they are further apart than the sum of
/// their bands. The count `m = n + p²` is needed only to charge published
/// channels; a route that publishes none is charged `γ_1·|V|`. `Err` names why
/// no band can be formed: channels on a route that declares no size, a nonzero
/// `log|H_β|` channel whose factor derives no forward error, or no inner residual.
pub(crate) fn outer_objective_band(
    config: &OuterConfig,
    cost: f64,
    evidence: &CertificateEvidence,
) -> Result<ObjectiveBand, DecrementVerdictNotTaken> {
    let criterion = evidence.criterion;
    // A `log|H_β|` channel whose factor derives no forward error would be
    // charged nothing for it, so no band is formed there.
    if criterion.is_some_and(|criterion| criterion.logdet_h != 0.0)
        && evidence.inner_factor.is_none()
    {
        return Err(DecrementVerdictNotTaken::NoLogdetForwardError);
    }
    // An inner mode whose residual the evaluation cannot form carries an error
    // the band would charge nothing for, so no band is formed there.
    let Some(inner_residual) = evidence
        .inner_residual
        .map(|charge| charge.energy.abs())
        .filter(|energy| energy.is_finite())
    else {
        return Err(DecrementVerdictNotTaken::NoInnerResidual);
    };
    let channels = match criterion {
        None => gam_linalg::roundoff::accumulation_growth(1) * cost.abs(),
        Some(criterion) => {
            let size = &config.problem_size;
            let (Some(n_obs), Some(p_coefficients)) = (size.n_obs, size.p_coefficients) else {
                return Err(DecrementVerdictNotTaken::NoProblemSize);
            };
            gam_linalg::roundoff::accumulation_growth(n_obs + p_coefficients * p_coefficients)
                * (criterion.fixed_beta.abs()
                    + criterion.logdet_h.abs()
                    + criterion.logdet_s.abs()
                    + criterion.kkt.abs())
        }
    };
    Ok(ObjectiveBand {
        channels,
        factor: criterion
            .filter(|criterion| criterion.logdet_h != 0.0)
            .zip(evidence.inner_factor)
            .map(|(_, factor)| 0.5 * (factor.logdet_forward_error + factor.penalty_forward_error))
            .filter(|band| band.is_finite())
            .unwrap_or(0.0),
        inner_residual,
        // An evaluation with no #784 splice publishes no charge, and the exact
        // error of a correction that was not taken is zero. An evaluation whose
        // splice engaged always publishes one, from the single seam every
        // spliced evaluation passes through, so "absent" never means "unmeasured"
        // here (#3004).
        quadrature: evidence
            .quadrature
            .map(|charge| charge.error.abs())
            .filter(|error| error.is_finite())
            .unwrap_or(0.0),
    })
}

/// The Newton-decrement stationarity verdict at a point whose curvature is in hand, decided against
/// the bands [`outer_decrement_bands`] forms (#2954): [`opt::newton_decrement_verdict`] certifies
/// iff `λ̂² + band_λ² ≤ max(τ_stat − band_f, band_f)` ([`DecrementTolerance::value`]).
///
/// The decrement bounds the decrease left to the minimum in the criterion's own units. Judged
/// against `τ_stat = 1/(2·n_eff)` it depends neither on `outer_tol`, nor on the units of `y`, nor
/// on an additive constant in `V`. A bound on the gradient would have to grow with `n` and certify
/// a start of a large fit without a step.
///
/// Railed coordinates go in the active set, where the projected gradient's sign decides them: one
/// stays on the face only while its projected gradient, the inward component the box projection
/// keeps, is within its own band. One whose inward descent the arithmetic resolves fails its
/// bound's KKT condition, so it is released and judged free with the rest.
///
/// `Err` is [`outer_decrement_bands`]'s, or `band_f` past `τ_stat`: there the evaluator can't
/// resolve a statistically meaningful decrease, so no verdict is taken (#3192).
pub(crate) fn outer_decrement_verdict(
    config: &OuterConfig,
    hessian: &Array2<f64>,
    projected_gradient: &Array1<f64>,
    railed: &[usize],
    cost: f64,
    evidence: &CertificateEvidence,
) -> Result<OuterDecrementDecision, DecrementVerdictNotTaken> {
    let decision =
        decrement_at_own_resolution(config, hessian, projected_gradient, railed, cost, evidence)?;
    let DecrementTolerance { tau_stat, band_f } = decision.tolerance;
    if band_f <= tau_stat {
        Ok(decision)
    } else {
        Err(DecrementVerdictNotTaken::ObjectiveNotResolvable { band_f, tau_stat })
    }
}

/// [`outer_decrement_verdict`] however large `band_f` is. Past `τ_stat` it is no standard
/// to stop at, but `λ̂² + band_λ²` still bounds the decrease left at a point another rung
/// certified.
pub(crate) fn decrement_at_own_resolution(
    config: &OuterConfig,
    hessian: &Array2<f64>,
    projected_gradient: &Array1<f64>,
    railed: &[usize],
    cost: f64,
    evidence: &CertificateEvidence,
) -> Result<OuterDecrementDecision, DecrementVerdictNotTaken> {
    let (bands, objective_band, tolerance) =
        outer_decrement_bands(config, hessian, projected_gradient.len(), cost, evidence)?;
    let mut face = Vec::new();
    let mut released = Vec::new();
    for &k in railed {
        if k >= projected_gradient.len() || face.contains(&k) || released.contains(&k) {
            continue;
        }
        if projected_gradient[k].abs() <= bands.gradient[k] {
            face.push(k);
        } else {
            released.push(k);
        }
    }
    let mut active = vec![false; projected_gradient.len()];
    for &k in &face {
        active[k] = true;
    }
    Ok(OuterDecrementDecision {
        verdict: opt::newton_decrement_verdict(hessian, projected_gradient, Some(&active), &bands),
        face,
        released,
        objective_band,
        tolerance,
    })
}

/// Why no Newton-decrement verdict is taken at a point (#2954). The caller's
/// first-order ladder decides there instead.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum DecrementVerdictNotTaken {
    /// The route declares no problem size, so there is no formation count to
    /// charge the bands at.
    NoProblemSize,
    /// The evaluation published no gradient parts for `coordinate`, so its band
    /// has no term magnitudes to charge.
    NoGradientParts { coordinate: usize },
    /// The criterion's `log|H_β|` channel came from an inner factor that derives
    /// no forward error for its log-determinant.
    NoLogdetForwardError,
    /// The evaluation formed no residual for its inner mode, so the error its
    /// value carries from stopping short of the exact mode is unknown.
    NoInnerResidual,
    /// The objective band `band_f` exceeds the statistical resolution
    /// `τ_stat = 1/(2·n_eff)` (or is not finite): the evaluator cannot resolve a
    /// decrease the data could distinguish, so a verdict at `band_f` would
    /// certify a point the criterion cannot tell from a better one (T1, #3192).
    ObjectiveNotResolvable { band_f: f64, tau_stat: f64 },
}

impl std::fmt::Display for DecrementVerdictNotTaken {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoProblemSize => f.write_str("the route declares no problem size"),
            Self::NoGradientParts { coordinate } => write!(
                f,
                "the evaluation published no gradient parts for coordinate {coordinate}"
            ),
            Self::NoLogdetForwardError => {
                f.write_str("the inner factor derives no forward error for its log-determinant")
            }
            Self::NoInnerResidual => {
                f.write_str("the evaluation formed no residual for its inner mode")
            }
            Self::ObjectiveNotResolvable { band_f, tau_stat } => write!(
                f,
                "objective not resolvable: band_f {band_f:.3e} exceeds the statistical \
                 resolution τ_stat {tau_stat:.3e}"
            ),
        }
    }
}

/// The objective band a decrement verdict was decided against, by term (#2954).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ObjectiveBand {
    /// `γ_m·(|fixed_beta| + |logdet_h| + |logdet_s| + |kkt|)`, the rounding of
    /// `V`'s channels (`γ_1·|V|` where the route publishes none).
    pub(crate) channels: f64,
    /// `½·(δ_logdet + δ_penalty)`, the forward errors of the factors behind `½·log|H_β|` and
    /// `½·log|S_λ|₊`.
    pub(crate) factor: f64,
    /// `|½·rᵀH_β⁻¹r|`, the error the inner mode's residual leaves in `V`.
    pub(crate) inner_residual: f64,
    /// The #784 block-local quadrature's certified error in `Δ_b`, which `V`
    /// carries as `−Δ_b`. Exactly zero where no correction is spliced (#3004).
    pub(crate) quadrature: f64,
}

impl ObjectiveBand {
    pub(crate) fn total(self) -> f64 {
        self.channels + self.factor + self.inner_residual + self.quadrature
    }
}

/// The decrease a decrement verdict may leave to the minimum (C3,
/// boundary-probability §3.6): the statistical resolution less the objective
/// band, `max(τ_stat − band_f, band_f)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct DecrementTolerance {
    /// `τ_stat = 1/(2·n_eff)` ([`OuterProblemSize::statistical_resolution`]).
    ///
    /// [`OuterProblemSize::statistical_resolution`]: super::run::OuterProblemSize::statistical_resolution
    pub(crate) tau_stat: f64,
    /// [`ObjectiveBand::total`], the error the evaluated `V` carries.
    pub(crate) band_f: f64,
}

impl DecrementTolerance {
    /// The tolerance the verdict certifies `λ̂² + band_λ²` against.
    pub(crate) fn value(self) -> f64 {
        (self.tau_stat - self.band_f).max(self.band_f)
    }

    /// Whether the arithmetic cannot resolve the statistical resolution, so the
    /// verdict decides at `band_f` instead (#3192).
    pub(crate) fn arithmetic_limited(self) -> bool {
        2.0 * self.band_f > self.tau_stat
    }
}

/// How large a decrease between two values matters, if their bands add up to `band` (#3286, #3192):
/// [`DecrementTolerance::value`], `max(τ_stat − band, band)`, over the statistical resolution
/// `tau_stat` ([`outer_criterion_resolution`]).
///
/// A measured decrease `d` proves no true one above `τ_stat` if `d + band ≤ τ_stat`, which is the
/// first arm. No comparison resolves more than its own arithmetic, which is the second. Whoever
/// asks whether a decrease matters reads this one number.
///
/// A route that declares no number of observations has `τ_stat = 0` and decides at `band`. With
/// `τ_stat` alone every difference counted as resolved, which switched both of ARC's stops off
/// (#3286).
pub(crate) fn outer_resolution(tau_stat: f64, band: f64) -> f64 {
    DecrementTolerance {
        tau_stat,
        band_f: band,
    }
    .value()
}

/// The evaluation band `b` of a computed criterion value (#3286): the objective
/// band `band_f` its evaluation's evidence forms ([`outer_objective_band`]), or,
/// where that evidence forms none, the value's own representation error
/// ([`value_representation_band`]).
pub(crate) fn outer_value_band(
    config: &OuterConfig,
    cost: f64,
    evidence: Option<&CertificateEvidence>,
) -> f64 {
    evidence
        .and_then(|evidence| outer_objective_band(config, cost, evidence).ok())
        .map(ObjectiveBand::total)
        .filter(|band| band.is_finite())
        .unwrap_or_else(|| value_representation_band(cost))
}

/// `γ₁·|V|`, the representation error every computed criterion value carries: the
/// band of a value whose evaluation publishes no evidence (#3286).
pub(crate) fn value_representation_band(cost: f64) -> f64 {
    gam_linalg::roundoff::accumulation_growth(1) * cost.abs()
}

/// A Newton-decrement verdict with the face it was taken on (#2954).
#[derive(Debug, Clone)]
pub(crate) struct OuterDecrementDecision {
    pub(crate) verdict: opt::DecrementVerdict,
    /// The railed coordinates held on the face: each one's projected gradient
    /// is within its own band, so its bound's KKT condition holds.
    pub(crate) face: Vec<usize>,
    /// The railed coordinates released from the face because their inward
    /// descent is resolvable. The verdict judged them free.
    pub(crate) released: Vec<usize>,
    pub(crate) objective_band: ObjectiveBand,
    pub(crate) tolerance: DecrementTolerance,
}

/// The bound on the gradient that a decrement's verdict publishes, with its rung (#2954).
///
/// A certificate shows a bound beside `|Pg|`. So the verdict is told as the size of the gradient
/// along the measured direction at which the decrement reaches its tolerance, with the rounding
/// held fixed: `|Pg|·√((tol − band_λ²)/λ̂²)`, where `tol` is the evidence's `tolerance`. It is
/// above `|Pg|` exactly when the verdict certifies. A verdict that can't decide publishes `0`, and
/// the point is refused unless its flat coordinates can be taken out and a second verdict
/// certifies.
///
/// `None` at a saddle: there the first-order tests decide on stationarity, so that the negative
/// curvature is still looked at.
pub(crate) fn decrement_stationarity_bound(
    projected_grad_norm: f64,
    verdict: &opt::DecrementVerdict,
) -> Option<(f64, StationarityBoundSource)> {
    let along_direction = |evidence: &opt::DecrementEvidence| {
        let headroom = evidence.tolerance - evidence.band_lambda_sq;
        if !(headroom > 0.0) {
            0.0
        } else if evidence.lambda_sq > 0.0 {
            projected_grad_norm * (headroom / evidence.lambda_sq).sqrt()
        } else {
            projected_grad_norm
        }
    };
    match verdict {
        opt::DecrementVerdict::Certified(evidence) => Some((
            along_direction(evidence).max(projected_grad_norm),
            StationarityBoundSource::NewtonDecrement,
        )),
        opt::DecrementVerdict::DecrementAboveTolerance(evidence) => Some((
            along_direction(evidence).min(projected_grad_norm.next_down()),
            StationarityBoundSource::NewtonDecrement,
        )),
        opt::DecrementVerdict::NotPositiveDefinite { .. } => None,
        _ => Some((0.0, StationarityBoundSource::NewtonDecrementUndecided)),
    }
}

/// Mark the curvature of a certificate as not checked where the outer Hessian lacks terms the
/// model does not publish, and say whether it was marked. Such a Hessian settles nothing by
/// itself: a positive one shows no minimum and a negative one refuses no point. The caller keeps
/// the verdict where the criterion itself fell along the negative direction.
pub(crate) fn withhold_unchecked_curvature(
    context: &str,
    evidence: &CertificateEvidence,
    certificate: &mut OuterCriterionCertificate,
) -> bool {
    let Some(&missing) = evidence.missing_curvature.get() else {
        return false;
    };
    log::warn!(
        "{context}: the curvature at the optimum was not checked, because the model does not \
         publish {missing}"
    );
    certificate.curvature = CurvatureEvidence::Incomplete { missing };
    certificate.curvature_floor = None;
    true
}
