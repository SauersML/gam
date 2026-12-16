//! Exact PIRLS rows of the Bernoulli and Beta families,
//! together with the response validators and the special functions they need.

use super::*;
use gam_math::edm_row::EdmVariance;

#[inline]
pub(crate) fn finite_row_value(row: usize, quantity: &'static str, eta: f64, value: f64) -> Result<f64, EstimationError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(EstimationError::pirls_row_geometry_unrepresentable(row, quantity, eta, value))
    }
}

#[inline]
pub(crate) fn positive_row_value(row: usize, quantity: &'static str, eta: f64, value: f64) -> Result<f64, EstimationError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(EstimationError::pirls_row_geometry_unrepresentable(row, quantity, eta, value))
    }
}

/// Refuse a non-finite `eta` under a link defined on the whole line.
#[inline]
pub(crate) fn require_finite_eta(link: &'static str, eta: f64) -> Result<(), EstimationError> {
    if eta.is_finite() {
        return Ok(());
    }
    Err(EstimationError::InverseLinkDomainViolation {
        link,
        eta,
        lower: -f64::MAX,
        upper: f64::MAX,
    })
}

/// Canonical-logit row: at prior weight one `W = mu'`, so `c` and `d` are the
/// next two derivatives of the inverse link.
#[inline]
pub(crate) fn bernoulli_logit_row(
    row: usize,
    eta: f64,
    y: f64,
    prior_weight: f64,
) -> Result<WorkingRow, EstimationError> {
    require_finite_eta("standard logit inverse link", eta)?;
    let jet = logit_inverse_link_jet5(eta);
    let link = [jet.d1, jet.d2, jet.d3];
    if prior_weight == 0.0 {
        return Ok(WorkingRow::weightless(eta, jet.mu, link));
    }
    certify_edm_response(EdmVariance::Bernoulli, row, eta, y)?;
    let residual = canonical_logit_residual(eta, y);
    if jet.d1 == 0.0 {
        // Past `|eta|` about 745.13 `mu'` rounds to zero. The residual of a
        // response on the saturated boundary rounds to zero with it, which is the
        // zero-weight limit. Any other response keeps a unit-order score that no
        // working response can carry.
        if residual == 0.0 {
            return Ok(WorkingRow::weightless(eta, jet.mu, link));
        }
        return Err(EstimationError::pirls_row_geometry_unrepresentable(
            row,
            "saturated canonical-logit row inconsistent with response",
            eta,
            y,
        ));
    }
    Ok(WorkingRow {
        mu: jet.mu,
        weight: positive_row_value(row, "canonical-logit Fisher weight", eta, prior_weight * jet.d1)?,
        z: finite_row_value(row, "canonical-logit working response", eta, eta + residual / jet.d1)?,
        c: finite_row_value(row, "canonical-logit dW/deta", eta, prior_weight * jet.d2)?,
        d: finite_row_value(row, "canonical-logit d2W/deta2", eta, prior_weight * jet.d3)?,
        link,
    })
}

/// Canonical-logit residual `y - mu`, taken from the tail complement
/// `e^{-|eta|}/(1+e^{-|eta|})` on the side where `mu` rounds to its boundary.
#[inline]
fn canonical_logit_residual(eta: f64, y: f64) -> f64 {
    let tail = (-eta.abs()).exp();
    if eta >= 0.0 {
        let one_minus_mu = tail / (1.0 + tail);
        if y == 1.0 {
            one_minus_mu
        } else {
            (y - 1.0) + one_minus_mu
        }
    } else {
        let mu = tail / (1.0 + tail);
        y - mu
    }
}

/// Row of a Bernoulli family under a noncanonical link.
///
/// `omm` is the complement `1 - mu` evaluated directly from `eta`
/// ([`crate::mixture_link::inverse_link_complement_for_inverse_link`]). Where
/// `mu` rounds to one, `1.0 - mu` is a hard zero and takes the variance and the
/// residual with it.
///
/// Once the complement itself underflows the observation is predicted with
/// certainty. A response on the saturated boundary is the `eta -> ±inf` limit of
/// the weight, a zero-weight row. Any other response has `-inf` log-likelihood
/// and is refused.
#[inline]
pub(crate) fn bernoulli_row_from_jet(
    row: usize,
    eta: f64,
    y: f64,
    prior_weight: f64,
    jet: MixtureInverseLinkJet,
    omm: f64,
) -> Result<WorkingRow, EstimationError> {
    let mu = jet.mu;
    if !((0.0..=1.0).contains(&mu)
        && (0.0..=1.0).contains(&omm)
        && jet.d1.is_finite()
        && jet.d1 >= 0.0
        && jet.d2.is_finite()
        && jet.d3.is_finite())
    {
        return Err(EstimationError::pirls_row_geometry_unrepresentable(row, "inverse-link jet", eta, mu));
    }
    let link = [jet.d1, jet.d2, jet.d3];
    if prior_weight == 0.0 {
        return Ok(WorkingRow::weightless(eta, mu, link));
    }
    certify_edm_response(EdmVariance::Bernoulli, row, eta, y)?;
    if mu * omm == 0.0 || jet.d1 == 0.0 {
        let boundary = if mu >= 0.5 { 1.0 } else { 0.0 };
        if y == boundary {
            return Ok(WorkingRow::weightless(eta, mu, link));
        }
        return Err(EstimationError::pirls_row_geometry_unrepresentable(
            row,
            "saturated Bernoulli row inconsistent with response",
            eta,
            y,
        ));
    }
    // Fisher weight and its eta-derivatives in a pair-then-multiply factoring that
    // stays representable through the saturating band where `d1^2` underflows
    // before the division (cloglog `eta` 5.9-6.61, probit ~24-27): each `mu'`
    // factor is paired with one variance factor before multiplying. With
    // `a = mu'/mu` and `b = mu'/(1-mu)`,
    //   W   = mu'^2 / (mu (1-mu)) = a b,
    //   a'  = mu''/mu   - a^2,          b'  = mu''/(1-mu)   + b^2,
    //   a'' = mu'''/mu   - (mu''/mu) a   - 2 a a',
    //   b'' = mu'''/(1-mu) + (mu''/(1-mu)) b + 2 b b',
    //   W' = a'b + a b',    W'' = a''b + 2 a'b' + a b''.
    // No intermediate underflows while `mu'` and the complement are representable.
    let a = jet.d1 / mu;
    let b = jet.d1 / omm;
    let a1 = jet.d2 / mu - a * a;
    let b1 = jet.d2 / omm + b * b;
    let a2 = jet.d3 / mu - (jet.d2 / mu) * a - 2.0 * a * a1;
    let b2 = jet.d3 / omm + (jet.d2 / omm) * b + 2.0 * b * b1;
    // On the upper side the residual comes from the complement, on the lower
    // side `mu` is itself the small, exactly evaluated value.
    let residual = if mu >= 0.5 { (y - 1.0) + omm } else { y - mu };
    Ok(WorkingRow {
        mu,
        weight: positive_row_value(row, "Bernoulli Fisher weight", eta, prior_weight * (a * b))?,
        z: finite_row_value(row, "Bernoulli working response", eta, eta + residual / jet.d1)?,
        c: finite_row_value(row, "dW/deta", eta, prior_weight * (a1 * b + a * b1))?,
        d: finite_row_value(
            row,
            "d2W/deta2",
            eta,
            prior_weight * (a2 * b + 2.0 * a1 * b1 + a * b2),
        )?,
        link,
    })
}

/// The reciprocal-power link carried by `inverse_link`, with its exponent `a`
/// in `μ = η^(−a)` (the inverse link `a = 1`, the inverse-squared link
/// `a = ½`), or `None` for every other link.
#[inline]
pub fn reciprocal_power_link(inverse_link: &InverseLink) -> Option<(StandardLink, f64)> {
    match inverse_link {
        InverseLink::Standard(StandardLink::Inverse) => Some((StandardLink::Inverse, 1.0)),
        InverseLink::Standard(StandardLink::InverseSquared) => {
            Some((StandardLink::InverseSquared, 0.5))
        }
        _ => None,
    }
}

/// A reciprocal-power link is defined only on `η > 0` (where `μ > 0`).
///
/// Outside it the row reports [`EstimationError::InverseLinkDomainViolation`].
/// The inner solver classifies that error as an infeasible trial step
/// (`is_lm_retriable_candidate_error`) and damps the step — step-halving back
/// to feasibility — instead of projecting `η` or flooring `μ`, so every
/// accepted iterate evaluates the exact likelihood.
#[inline]
pub fn require_reciprocal_link_domain(
    link: StandardLink,
    eta: f64,
) -> Result<(), EstimationError> {
    if eta.is_finite() && eta > 0.0 {
        return Ok(());
    }
    Err(EstimationError::InverseLinkDomainViolation {
        link: link.name(),
        eta,
        lower: 0.0,
        upper: f64::MAX,
    })
}

#[inline]
pub(crate) fn valid_negbin_theta(theta: f64) -> bool {
    theta.is_finite() && theta > 0.0
}

/// Name the first positive-weight row whose response `admits` refuses, after the
/// `contract` it breaks. A zero weight excludes a row from the likelihood, so its
/// response is not judged.
pub(crate) fn certify_responses(
    y: &ArrayView1<'_, f64>,
    weights: &ArrayView1<'_, f64>,
    contract: &str,
    admits: impl Fn(f64) -> bool,
) -> Result<(), String> {
    for (i, (&yi, &wi)) in y.iter().zip(weights.iter()).enumerate() {
        if wi > 0.0 && !admits(yi) {
            return Err(format!("{contract}; positive-weight row {i} has y = {yi}"));
        }
    }
    Ok(())
}

/// Certify a whole count response against [`gam_problem::is_count_value`]. The
/// message is untyped so that callers in other crates wrap it in their own error.
pub fn certify_count_responses(
    y: &ArrayView1<'_, f64>,
    weights: &ArrayView1<'_, f64>,
    family: &str,
) -> Result<(), String> {
    let contract =
        format!("{family} response requires {}", gam_problem::COUNT_RESPONSE_SUPPORT_REQUIREMENT);
    certify_responses(y, weights, &contract, gam_problem::is_count_value)
}

#[inline]
pub(crate) fn valid_beta_phi(phi: f64) -> bool {
    phi.is_finite() && phi > 0.0
}

#[inline]
pub(crate) fn valid_beta_response(y: f64) -> bool {
    y.is_finite() && y > 0.0 && y < 1.0
}

#[inline]
pub(crate) fn valid_tweedie_response(y: f64) -> bool {
    y.is_finite() && y >= 0.0
}

pub(crate) use gam_math::special::trigamma;
pub(crate) use gam_math::special::{pentagamma as polygamma3, tetragamma as polygamma2};

/// Fisher `dW/dη` and `d²W/dη²` of a Beta(μφ, (1−μ)φ) row under the logit link,
/// where `W = ω φ² q² (ψ₁(a) + ψ₁(b))`, `a = μφ`, `b = (1−μ)φ` and `q = μ(1−μ)`.
///
/// Each unshifted polygamma carries a pole `k!/x^{k+1}`, and the logit
/// identities make `φ²q²(1/a² + 1/b²) = μ² + (1−μ)²` exactly O(1). So in either
/// tail the unshifted terms of `c` and `d` are each O(1) and cancel down to an
/// O(q) answer: the condition number of the sum is 6e3 at |η| = 8 and 2e13 at
/// |η| = 30. Shifting every polygamma by one argument through
/// `ψ_k(x) = ψ_k(x+1) + (−1)^{k+1} k!/x^{k+1}` carries the poles analytically:
///
/// ```text
///   W = ω[φ²q²T₁ + μ² + (1−μ)²]
///   c = ω[φ²(2qq′T₁ + φq³P₂) − 2q′]
///   d = ω[φ²(2(q′² + qq″)T₁ + 5φq²q′P₂ + φ²q⁴P₃) − 2q″]
/// ```
///
/// with `T₁ = ψ₁(a+1) + ψ₁(b+1)`, `P₂ = ψ₂(a+1) − ψ₂(b+1)`,
/// `P₃ = ψ₃(a+1) + ψ₃(b+1)`, and `q′`, `q″` the η-derivatives of the logistic
/// density. The pole parts `μ² + (1−μ)²`, `−2q′` and `−2q″` are successive
/// η-derivatives of one another, and the shifted polygammas are bounded on
/// `(0, ∞)`, so every sum stays well conditioned in both tails. The shapes `a`
/// and `b` must come from the exact logit pair, not from `1 − μ`.
#[inline]
pub(crate) fn beta_logit_working_curvature_eta_derivatives(
    prior_weight: f64,
    phi: f64,
    q: f64,
    q_prime: f64,
    q_double_prime: f64,
    a: f64,
    b: f64,
) -> (f64, f64) {
    let shifted_trigamma_sum = trigamma(a + 1.0) + trigamma(b + 1.0);
    let shifted_psi2_diff = polygamma2(a + 1.0) - polygamma2(b + 1.0);
    let shifted_psi3_sum = polygamma3(a + 1.0) + polygamma3(b + 1.0);
    let phi_sq = phi * phi;
    let q_sq = q * q;
    let c = prior_weight
        * (phi_sq
            * (2.0 * q * q_prime * shifted_trigamma_sum + phi * q_sq * q * shifted_psi2_diff)
            - 2.0 * q_prime);
    let d = prior_weight
        * (phi_sq
            * (2.0 * (q_prime * q_prime + q * q_double_prime) * shifted_trigamma_sum
                + 5.0 * phi * q_sq * q_prime * shifted_psi2_diff
                + phi_sq * q_sq * q_sq * shifted_psi3_sum)
            - 2.0 * q_double_prime);
    (c, d)
}

/// `[W, W′, W″, W‴]` of the observed information `W = −ℓ″` of a
/// Beta(μφ, (1−μ)φ) row under the logit link, at prior weight one.
///
/// With `a = μφ`, `b = (1−μ)φ`, `y* = log y − log(1−y)` and `q = h′(η)`,
///
/// ```text
/// W = φ² q² (ψ₁(a) + ψ₁(b)) − φ q′ (y* − ψ(a) + ψ(b)).
/// ```
///
/// In either tail the two terms are each `≈ 1` and cancel to an `O(μ)` weight.
/// Shifting every polygamma by one argument removes their poles, and the logit
/// identities `q = μ(1−μ)`, `q′ = q(1−2μ)` collect the pole parts into exactly
/// `2q`:
///
/// ```text
/// T₁ = ψ₁(a+1) + ψ₁(b+1),   r₁ = y* − ψ(a+1) + ψ(b+1),   Pₖ = ψₖ(a+1) ± ψₖ(b+1)
/// W  = φ² q² T₁ + 2q − φ q′ r₁,
/// W′ = φ² (3 q q′ T₁ + φ q³ P₂) + 2q′ − φ q″ r₁,
/// W″ = φ² ((3q′² + 4 q q″) T₁ + 6 φ q² q′ P₂ + φ² q⁴ P₃) + 2q″ − φ q‴ r₁,
/// W‴ = φ² ((10 q′q″ + 5 q q‴) T₁ + φ q (15 q′² + 10 q q″) P₂ + 10 φ² q³ q′ P₃ + φ³ q⁵ P₄)
///      + 2q‴ − φ q⁗ r₁,
/// ```
///
/// by `dT₁/dη = φ q P₂`, `dP₂/dη = φ q P₃`, `dP₃/dη = φ q P₄` and
/// `dr₁/dη = −φ q T₁`.
pub(crate) fn beta_logit_observed_information(y: f64, eta: f64, phi: f64) -> [f64; 4] {
    let jet = logit_inverse_link_jet5(eta);
    let (q, q1, q2, q3, q4) = (jet.d1, jet.d2, jet.d3, jet.d4, jet.d5);
    let (mu, one_minus_mu) = logit_probability_pair(eta);
    let psi_a = gam_math::special::polygamma_stack(mu * phi + 1.0, 5);
    let psi_b = gam_math::special::polygamma_stack(one_minus_mu * phi + 1.0, 5);
    let r1 = (y.ln() - (-y).ln_1p()) - psi_a[0] + psi_b[0];
    let t1 = psi_a[1] + psi_b[1];
    let p2 = psi_a[2] - psi_b[2];
    let p3 = psi_a[3] + psi_b[3];
    let p4 = psi_a[4] - psi_b[4];
    let phi_sq = phi * phi;
    let q_sq = q * q;
    [
        phi_sq * q_sq * t1 + 2.0 * q - phi * q1 * r1,
        phi_sq * (3.0 * q * q1 * t1 + phi * q_sq * q * p2) + 2.0 * q1 - phi * q2 * r1,
        phi_sq
            * ((3.0 * q1 * q1 + 4.0 * q * q2) * t1
                + 6.0 * phi * q_sq * q1 * p2
                + phi_sq * q_sq * q_sq * p3)
            + 2.0 * q2
            - phi * q3 * r1,
        phi_sq
            * ((10.0 * q1 * q2 + 5.0 * q * q3) * t1
                + phi * q * (15.0 * q1 * q1 + 10.0 * q * q2) * p2
                + 10.0 * phi_sq * q_sq * q * q1 * p3
                + phi_sq * phi * q_sq * q_sq * q * p4)
            + 2.0 * q3
            - phi * q4 * r1,
    ]
}

/// Fisher row of `Beta(μφ, (1−μ)φ)` under the logit link.
#[inline]
pub(crate) fn exact_beta_logit_row(
    row: usize,
    eta: f64,
    y: f64,
    prior_weight: f64,
    phi: f64,
) -> Result<WorkingRow, EstimationError> {
    require_finite_eta("standard logit inverse link", eta)?;
    let jet = logit_inverse_link_jet5(eta);
    let q = positive_row_value(row, "beta-logit inverse-link jet", eta, jet.d1)?;
    let link = [q, jet.d2, jet.d3];
    if prior_weight == 0.0 {
        return Ok(WorkingRow::weightless(eta, jet.mu, link));
    }
    // The exact logit pair, as the Beta deviance forms it. `1.0 - jet.mu` would
    // carry relative error ε·e^η in the upper tail (6e-4 at η = 30) and vanish
    // once μ rounds to 1, while the mirrored lower-tail row stays exact.
    let (mu, one_minus_mu) = logit_probability_pair(eta);
    let a = positive_row_value(row, "beta shape a", eta, mu * phi)?;
    let b = positive_row_value(row, "beta shape b", eta, one_minus_mu * phi)?;
    let info_mu =
        positive_row_value(row, "beta mean information", eta, phi * phi * (trigamma(a) + trigamma(b)))?;
    let score_mu = phi * (digamma(b) - digamma(a) + y.ln() - (-y).ln_1p());
    let (c, d) =
        beta_logit_working_curvature_eta_derivatives(prior_weight, phi, q, jet.d2, jet.d3, a, b);
    Ok(WorkingRow {
        mu,
        weight: positive_row_value(row, "beta Fisher weight", eta, prior_weight * q * q * info_mu)?,
        z: finite_row_value(row, "beta working response", eta, eta + score_mu / (q * info_mu))?,
        c: finite_row_value(row, "beta dW/deta", eta, c)?,
        d: finite_row_value(row, "beta d2W/deta2", eta, d)?,
        link,
    })
}
