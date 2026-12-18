use crate::estimate::EstimationError;
use crate::quadrature::{latent_cloglog_d6, latent_cloglog_jet5};
use gam_math::{
    jet_tower::Tower2,
    probability::{normal_cdf, normal_pdf},
    special::{digamma, trigamma},
};
use gam_math::special::stable_polynomial_times_exp_neg as stable_nonnegative_poly_times_exp_neg;
use gam_problem::{
    InverseLink, LatentCLogLogState, LikelihoodSpec, LinkComponent, MixtureLinkSpec,
    MixtureLinkState, ResponseFamily, SasLinkSpec, SasLinkState, StandardLink,
};
use ndarray::{Array1, Array2};
use std::sync::OnceLock;

/// The half-width of the sinh-arcsinh latent's own domain: the largest `|u|`
/// at which this link's published arithmetic exists (#2902).
///
/// `z = sinh(u)` and `dz/du = cosh(u)` are each bounded below by `e^{|u|}/2 − 1`,
/// and the jet this link publishes runs to `μ⁽⁶⁾`, whose leading factors are
/// their sixth powers (`cosh⁶` from the chain and `sinh⁶` from the probit
/// polynomial). The composition is therefore evaluable exactly while
/// `e^{6|u|} ≤ f64::MAX`, and not at all beyond it — this is a property of the
/// parameterization and binary64, not a box chosen for a search. Past it
/// `smooth_bound_jet`'s compact support makes the saturated branch exact, with
/// every derivative identically zero, so the `0·∞` an overflowing `sinh` would
/// inject is annihilated rather than clamped away.
#[inline]
pub fn sas_latent_domain_bound() -> f64 {
    f64::MAX.ln() / 6.0
}

/// Inclusive eta domain for the solver's standard log inverse-link derivative
/// seams. Within this conservative IEEE-754-safe interval, `exp(eta)` is finite,
/// positive, and normal, so the value and every analytic derivative are exactly
/// the same operation. Solver callers must reject steps outside this domain;
/// silently projecting eta would define a different, nonsmooth link.
pub(crate) const LOG_LINK_SOLVER_ETA_MIN: f64 = -700.0;
/// Inclusive upper endpoint of the standard log-link solver domain.
pub(crate) const LOG_LINK_SOLVER_ETA_MAX: f64 = 700.0;
/// Bound B used by the bounded sinh-arcsinh log-delta parameterisation:
/// `delta = exp(g(raw_log_delta))` with `g = smooth_bound_jet(·, B)`. Exposed
/// so the outer optimizer can search raw log δ over the support of this map
/// (`smooth_bound_support`).
///
/// `log δ` is a log-scale shape coordinate with no penalty spectrum, so its
/// domain is the one `gam_problem::precision_box` gives every such coordinate:
/// `ln(1/√ε)` e-folds either side of unit scale, the point past which a
/// criterion gradient read through a scale ratio holds no digits (#2812). The
/// standardized beta-logistic link's `[ε, log δ]` pair already takes exactly
/// this domain. It is a bound on the chart's resolution, not a box chosen for
/// the search: `δ = exp(g)` is representable far past it, and unresolvable far
/// inside it.
#[inline]
pub fn sas_log_delta_domain_bound() -> f64 {
    -gam_problem::log_gradient_resolution()
}

/// The raw interval on which `smooth_bound_jet(·, bound)` still depends on its
/// argument (#2902 row 8). At `|x| = a + 2·(B − a)`, `a = SPLICE_INTERIOR_FRAC·B`,
/// the map reaches `±B` with every derivative exactly zero and stays there, so a
/// point outside the interval moves nothing a point on its edge does not. The
/// edge is formed with the same operations `smooth_bound_jet` compares against,
/// so the saturated branch holds exactly at it.
pub(crate) fn smooth_bound_support(bound: f64) -> (f64, f64) {
    let interior = SPLICE_INTERIOR_FRAC * bound;
    let edge = interior + 2.0 * (bound - interior);
    (-edge, edge)
}

#[inline]
fn latent_cloglog_quadctx() -> &'static crate::quadrature::QuadratureContext {
    static QUADCTX: OnceLock<crate::quadrature::QuadratureContext> = OnceLock::new();
    QUADCTX.get_or_init(crate::quadrature::QuadratureContext::new)
}

#[inline]
fn latent_cloglog_point_jet(
    state: &LatentCLogLogState,
    eta: f64,
) -> Result<InverseLinkJet, EstimationError> {
    let jet = latent_cloglog_jet5(latent_cloglog_quadctx(), eta, state.latent_sd)?;
    Ok(InverseLinkJet {
        mu: jet.mean,
        d1: jet.d1,
        d2: jet.d2,
        d3: jet.d3,
    })
}

#[inline]
pub(crate) fn log_link_solver_exp(eta: f64) -> Result<f64, EstimationError> {
    if !(LOG_LINK_SOLVER_ETA_MIN..=LOG_LINK_SOLVER_ETA_MAX).contains(&eta) {
        return Err(EstimationError::InverseLinkDomainViolation {
            link: "standard log inverse link",
            eta,
            lower: LOG_LINK_SOLVER_ETA_MIN,
            upper: LOG_LINK_SOLVER_ETA_MAX,
        });
    }
    Ok(eta.exp())
}

/// `[h, h′, …, h⁽ᴺ⁻¹⁾]` at `η` for the inverse links of the power/log ladder
/// (identity, log, sqrt, `1/μ`, `1/μ²`), `None` for the probability links.
///
/// The square root and the reciprocal powers map only `η > 0` onto `μ > 0`. An
/// `η` outside a link's domain is refused through
/// [`EstimationError::InverseLinkDomainViolation`], which the inner step search
/// treats as an infeasible trial and damps; it is never projected.
pub(crate) fn standard_ladder_link_jet6<const N: usize>(
    link: StandardLink,
    eta: f64,
) -> Option<Result<[f64; N], EstimationError>> {
    let positive_eta = || {
        if eta > 0.0 && eta.is_finite() {
            Ok(eta)
        } else {
            Err(EstimationError::InverseLinkDomainViolation {
                link: link.name(),
                eta,
                lower: 0.0,
                upper: f64::MAX,
            })
        }
    };
    // `μ = η⁻ᵃ`, `h⁽ᵏ⁾ = c_k·η⁻ᵃ⁻ᵏ` with `c_{k+1} = c_k·(−a − k)`.
    let reciprocal_power = |exponent: f64| {
        positive_eta().map(|eta| {
            let mut coefficient = 1.0;
            std::array::from_fn(|k| {
                let value = coefficient * eta.powf(-exponent - k as f64);
                coefficient *= -exponent - k as f64;
                value
            })
        })
    };
    match link {
        StandardLink::Identity => Some(finite_inverse_link_eta(link.name(), eta).map(|eta| {
            std::array::from_fn(|k| match k {
                0 => eta,
                1 => 1.0,
                _ => 0.0,
            })
        })),
        StandardLink::Log => Some(log_link_solver_exp(eta).map(|e| [e; N])),
        StandardLink::Sqrt => Some(positive_eta().map(|eta| {
            std::array::from_fn(|k| match k {
                0 => eta * eta,
                1 => 2.0 * eta,
                2 => 2.0,
                _ => 0.0,
            })
        })),
        StandardLink::Inverse => Some(reciprocal_power(1.0)),
        StandardLink::InverseSquared => Some(reciprocal_power(0.5)),
        StandardLink::Logit
        | StandardLink::Probit
        | StandardLink::CLogLog
        | StandardLink::LogLog
        | StandardLink::Cauchit => None,
    }
}

/// The probability distribution whose CDF a standard link inverts, `None` on the
/// power/log ladder.
fn standard_component(link: StandardLink) -> Option<LinkComponent> {
    match link {
        StandardLink::Logit => Some(LinkComponent::Logit),
        StandardLink::Probit => Some(LinkComponent::Probit),
        StandardLink::CLogLog => Some(LinkComponent::CLogLog),
        StandardLink::LogLog => Some(LinkComponent::LogLog),
        StandardLink::Cauchit => Some(LinkComponent::Cauchit),
        StandardLink::Identity
        | StandardLink::Log
        | StandardLink::Sqrt
        | StandardLink::Inverse
        | StandardLink::InverseSquared => None,
    }
}

#[inline]
fn finite_inverse_link_eta(link: &'static str, eta: f64) -> Result<f64, EstimationError> {
    if !eta.is_finite() {
        return Err(EstimationError::InverseLinkDomainViolation {
            link,
            eta,
            lower: -f64::MAX,
            upper: f64::MAX,
        });
    }
    Ok(eta)
}

#[derive(Clone, Copy)]
struct AsinhJet6 {
    value: f64,
    d1: f64,
    d2: f64,
    d3: f64,
    d4: f64,
    d5: f64,
    d6: f64,
}

/// Exact eta derivatives of `asinh(eta)`, factored through `hypot` so powers
/// of a large finite eta never form `inf * 0` in the derivative tails.
#[inline]
fn asinh_jet6(eta: f64) -> AsinhJet6 {
    let q = eta.hypot(1.0);
    let inv_q = q.recip();
    let inv_q2 = inv_q * inv_q;
    let inv_q3 = inv_q2 * inv_q;
    let inv_q4 = inv_q2 * inv_q2;
    let inv_q5 = inv_q4 * inv_q;
    let inv_q6 = inv_q3 * inv_q3;
    let t = eta / q;
    let t2 = t * t;
    let t4 = t2 * t2;
    // `f64::asinh` computes `ln(x + sqrt(x*x + 1))`, whose `x*x` overflows to
    // `inf` near `±f64::MAX` even though `asinh(±f64::MAX) ≈ ±710.48` is finite
    // and well inside range. An `inf` value here would poison the far-tail SAS
    // jet with `0·∞` once the bounded map saturates (`g^(k)=0 · inf`), so fall
    // back to the overflow-free asymptotic `sign(x)·(ln|x| + ln 2)` — exact to
    // full f64 precision wherever `x*x` overflows — when the library result is
    // non-finite. In the finite region this is bit-identical to `asinh`.
    let value = {
        let v = eta.asinh();
        if v.is_finite() {
            v
        } else {
            eta.signum() * (eta.abs().ln() + std::f64::consts::LN_2)
        }
    };
    AsinhJet6 {
        value,
        d1: inv_q,
        d2: -t * inv_q2,
        d3: (2.0 * t2 - inv_q2) * inv_q3,
        d4: t * (9.0 * inv_q2 - 6.0 * t2) * inv_q4,
        d5: (9.0 * inv_q4 - 72.0 * t2 * inv_q2 + 24.0 * t4) * inv_q5,
        // -15 eta (8 eta^4 - 40 eta^2 + 15) / (1 + eta^2)^(11/2).
        d6: -15.0 * t * (8.0 * t4 - 40.0 * t2 * inv_q2 + 15.0 * inv_q4) * inv_q6,
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct InverseLinkJet {
    pub mu: f64,
    pub d1: f64,
    pub d2: f64,
    pub d3: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LogitJet5 {
    pub mu: f64,
    pub d1: f64,
    pub d2: f64,
    pub d3: f64,
    pub d4: f64,
    pub d5: f64,
}

#[inline]
fn canonicalzero(v: f64) -> f64 {
    // Normalize the two IEEE zero encodings for deterministic jets without
    // changing their mathematical support. A nonzero subnormal is still a
    // representable derivative and must survive: replacing it by zero creates
    // an artificial constant tail and a kink at MIN_POSITIVE.
    if v == 0.0 { 0.0 } else { v }
}

#[inline]
fn cauchit_rational_factors(eta: f64) -> (f64, f64) {
    // q = 1/(1+eta^2), r = eta/(1+eta^2). Both are bounded, including
    // at infinite eta, so derivatives need no overflowing denominator powers.
    if eta.abs() > 1.0 {
        let inv = eta.recip();
        let inv2 = inv * inv;
        let den = 1.0 + inv2;
        (inv2 / den, inv / den)
    } else {
        let q = (1.0 + eta * eta).recip();
        (q, eta * q)
    }
}

/// `−log π − log(1+η²)`.
#[inline]
fn cauchit_log_density(eta: f64) -> f64 {
    -std::f64::consts::PI.ln() - 2.0 * eta.hypot(1.0).ln()
}

/// Multiply a degree-at-most-five Hermite factor by the normal density.
/// A subnormal density can regain representable digits after multiplication;
/// include the factor before exponentiation in that tail.
#[inline]
fn probit_density_product(x: f64, density: f64, polynomial: f64) -> f64 {
    if density >= f64::MIN_POSITIVE {
        return polynomial * density;
    }
    if x.abs() > 40.0 {
        // Even the fifth-degree factor times phi(40), about 1.5e-340, is below
        // half the smallest subnormal. Larger finite arguments also round to zero.
        return 0.0;
    }
    if polynomial == 0.0 {
        return 0.0;
    }
    polynomial.signum()
        * (polynomial.abs().ln() - 0.5 * x * x - gam_math::special::HALF_LN_TWO_PI).exp()
}

/// `A_k` in the logistic CDF's `F⁽ᵏ⁾(η) = z·A_k(z)/(1 + z)ᵏ⁺¹`, `z = e^η`, `η ≤ 0`.
const LOGISTIC_POLYNOMIALS: [&[f64]; 6] = [
    &[1.0],
    &[1.0, -1.0],
    &[1.0, -4.0, 1.0],
    &[1.0, -11.0, 11.0, -1.0],
    &[1.0, -26.0, 66.0, -26.0, 1.0],
    &[1.0, -57.0, 302.0, -302.0, 57.0, -1.0],
];

/// `P_k` in the cloglog CDF's `F⁽ᵏ⁾(η) = P_k(t)·e⁻ᵗ`, `t = e^η`.
pub(crate) const CLOGLOG_POLYNOMIALS: [&[f64]; 6] = [
    &[0.0, 1.0],
    &[0.0, 1.0, -1.0],
    &[0.0, 1.0, -3.0, 1.0],
    &[0.0, 1.0, -7.0, 6.0, -1.0],
    &[0.0, 1.0, -15.0, 25.0, -10.0, 1.0],
    &[0.0, 1.0, -31.0, 90.0, -65.0, 15.0, -1.0],
];

#[inline]
fn polynomial(coefficients: &[f64], x: f64) -> f64 {
    coefficients.iter().rev().fold(0.0, |sum, &c| sum * x + c)
}

/// `F⁽ᵏ⁾/F′`, `k = 1..=6`, of the normal CDF: `(−1)ᵏ⁻¹·He_{k−1}(x)`.
#[inline]
fn normal_density_ratios(x: f64) -> [f64; 6] {
    let x2 = x * x;
    [
        1.0,
        -x,
        x2 - 1.0,
        -x * (x2 - 3.0),
        x2 * x2 - 6.0 * x2 + 3.0,
        -x * (x2 * x2 - 10.0 * x2 + 15.0),
    ]
}

/// `F⁽ᵏ⁾/F′`, `k = 1..=6`, of the Cauchy CDF, from [`cauchit_rational_factors`].
#[inline]
fn cauchit_density_ratios(q: f64, r: f64) -> [f64; 6] {
    let (q2, r2) = (q * q, r * r);
    [
        1.0,
        -2.0 * r,
        6.0 * r2 - 2.0 * q2,
        24.0 * r * (q2 - r2),
        24.0 * q2 * q2 - 240.0 * q2 * r2 + 120.0 * r2 * r2,
        -240.0 * r * (3.0 * q2 * q2 - 10.0 * q2 * r2 + 3.0 * r2 * r2),
    ]
}

/// `F⁽ᵏ⁾/F′ = P_k(t)/t`, `k = 1..=6`, of the cloglog CDF.
#[inline]
fn cloglog_density_ratios(t: f64) -> [f64; 6] {
    std::array::from_fn(|k| polynomial(&CLOGLOG_POLYNOMIALS[k][1..], t))
}

/// `μ(η)` of a probability link. Each form keeps the digits of a small mean.
#[inline]
pub(crate) fn component_mean(component: LinkComponent, eta: f64) -> f64 {
    if eta.is_nan() {
        return f64::NAN;
    }
    if eta.is_infinite() {
        return if eta > 0.0 { 1.0 } else { 0.0 };
    }
    match component {
        LinkComponent::Logit => {
            let z = (-eta.abs()).exp();
            if eta >= 0.0 { 1.0 / (1.0 + z) } else { z / (1.0 + z) }
        }
        LinkComponent::Probit => normal_cdf(eta),
        LinkComponent::CLogLog => -(-eta.exp()).exp_m1(),
        LinkComponent::LogLog => (-(-eta).exp()).exp(),
        // The reciprocal reflection keeps the small CDF that `½ + atan(η)/π` cancels.
        LinkComponent::Cauchit => {
            if eta < -1.0 {
                (-eta.recip()).atan() / std::f64::consts::PI
            } else if eta > 1.0 {
                1.0 - eta.recip().atan() / std::f64::consts::PI
            } else {
                0.5 + eta.atan() / std::f64::consts::PI
            }
        }
    }
}

/// `1 − μ(η)`, as the mean of the reflected distribution at `−η`: it keeps its
/// digits where the mean rounds to one.
#[inline]
pub(crate) fn component_complement(component: LinkComponent, eta: f64) -> f64 {
    let reflected = match component {
        LinkComponent::CLogLog => LinkComponent::LogLog,
        LinkComponent::LogLog => LinkComponent::CLogLog,
        symmetric => symmetric,
    };
    component_mean(reflected, -eta)
}

/// `μ′, …, μ⁽ᴺ⁾` of a probability link at `η`, `N ≤ 6`. Each keeps a value that is
/// representable although one of its factors is not.
#[inline]
pub(crate) fn component_derivatives<const N: usize>(component: LinkComponent, eta: f64) -> [f64; N] {
    if eta.is_nan() {
        return [f64::NAN; N];
    }
    if eta.is_infinite() {
        return [0.0; N];
    }
    // `1 − F(−η)` has the derivatives of `F` at `−η`, the even orders negated.
    let reflect = |k: usize, value: f64| if k % 2 == 1 { -value } else { value };
    let derivatives: [f64; N] = match component {
        LinkComponent::Logit => {
            let z = (-eta.abs()).exp();
            let mut denominator = 1.0 + z;
            std::array::from_fn(|k| {
                denominator *= 1.0 + z;
                let value = z * polynomial(LOGISTIC_POLYNOMIALS[k], z) / denominator;
                if eta >= 0.0 { reflect(k, value) } else { value }
            })
        }
        LinkComponent::Probit => {
            let density = normal_pdf(eta);
            let ratios = normal_density_ratios(eta);
            std::array::from_fn(|k| probit_density_product(eta, density, ratios[k]))
        }
        LinkComponent::CLogLog => {
            let t = eta.exp();
            std::array::from_fn(|k| {
                stable_nonnegative_poly_times_exp_neg(t, CLOGLOG_POLYNOMIALS[k])
            })
        }
        LinkComponent::LogLog => {
            let t = (-eta).exp();
            std::array::from_fn(|k| {
                reflect(k, stable_nonnegative_poly_times_exp_neg(t, CLOGLOG_POLYNOMIALS[k]))
            })
        }
        LinkComponent::Cauchit => {
            let (q, r) = cauchit_rational_factors(eta);
            let ratios = cauchit_density_ratios(q, r);
            std::array::from_fn(|k| ratios[k] * (q / std::f64::consts::PI))
        }
    };
    derivatives.map(canonicalzero)
}

#[inline]
pub fn logit_inverse_link_jet5(eta: f64) -> LogitJet5 {
    let [d1, d2, d3, d4, d5] = component_derivatives(LinkComponent::Logit, eta);
    LogitJet5 {
        mu: component_mean(LinkComponent::Logit, eta),
        d1,
        d2,
        d3,
        d4,
        d5,
    }
}

/// Multiply two 5-term truncated Taylor series (coefficients `a_k = g^(k)/k!`,
/// `k = 0..=4`) and return the truncated product coefficients.
#[inline]
fn taylor5_mul(a: &[f64; 5], b: &[f64; 5]) -> [f64; 5] {
    let mut c = [0.0_f64; 5];
    for i in 0..5 {
        let ai = a[i];
        if ai == 0.0 {
            continue;
        }
        for j in 0..(5 - i) {
            c[i + j] += ai * b[j];
        }
    }
    c
}

/// Reciprocal of a 5-term truncated Taylor series with nonzero constant term.
#[inline]
fn taylor5_inv(a: &[f64; 5]) -> [f64; 5] {
    let mut b = [0.0_f64; 5];
    b[0] = 1.0 / a[0];
    for k in 1..5 {
        let mut s = 0.0_f64;
        for j in 1..=k {
            s += a[j] * b[k - j];
        }
        b[k] = -s * b[0];
    }
    b
}

/// The GLM Fisher working weight `W(η) = μ′(η)²/V(μ(η))` of a Bernoulli link and its
/// first four η-derivatives, zero for a link that is not one.
///
/// Logit is canonical: `W = μ′`, so `W⁽ᵏ⁾ = μ⁽ᵏ⁺¹⁾`. The other links form a
/// normalized Taylor quotient times a separately evaluated log weight, which keeps
/// the variance after the mean rounds to an endpoint and each derivative after `W`
/// itself underflows.
pub fn fisher_weight_jet5(link: StandardLink, eta: f64) -> (f64, f64, f64, f64, f64) {
    standard_component(link).map_or((0.0, 0.0, 0.0, 0.0, 0.0), |component| {
        component_fisher_weight_jet5(component, eta)
    })
}

pub(crate) fn fisher_weight_jet5_for_inverse_link(
    link: &InverseLink,
    eta: f64,
) -> Result<(f64, f64, f64, f64, f64), EstimationError> {
    if let InverseLink::Standard(link) = link {
        return Ok(fisher_weight_jet5(*link, eta));
    }
    let mu = link.jet(eta)?.mu;
    let complement = inverse_link_complement_for_inverse_link(link, eta, mu);
    let derivatives: [f64; 5] = inverse_link_derivatives(link, eta)?;
    if mu.is_nan() || complement.is_nan() || derivatives.iter().any(|v| v.is_nan()) {
        return Ok((f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN));
    }
    let density = derivatives[0];
    if !(mu > 0.0 && complement > 0.0 && density > 0.0) {
        return Ok((0.0, 0.0, 0.0, 0.0, 0.0));
    }
    Ok(normalized_fisher_weight_jet5(
        2.0 * density.ln() - mu.ln() - complement.ln(),
        &derivatives.map(|derivative| derivative / density),
        density / mu,
        density / complement,
    ))
}

fn component_fisher_weight_jet5(component: LinkComponent, eta: f64) -> (f64, f64, f64, f64, f64) {
    match component {
        LinkComponent::Logit => component_derivatives::<5>(component, eta).into(),
        LinkComponent::Probit => probit_fisher_weight_jet5(eta),
        LinkComponent::CLogLog => cloglog_fisher_weight_jet5(eta),
        LinkComponent::LogLog => {
            let (w, d1, d2, d3, d4) = cloglog_fisher_weight_jet5(-eta);
            (w, -d1, d2, -d3, d4)
        }
        LinkComponent::Cauchit => {
            if eta.is_nan() {
                return (f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN);
            }
            if !eta.is_finite() {
                return (0.0, 0.0, 0.0, 0.0, 0.0);
            }
            let log_p = component_mean(component, eta).ln();
            let log_q = component_complement(component, eta).ln();
            let (q, r) = cauchit_rational_factors(eta);
            let log_density = -std::f64::consts::PI.ln() - 2.0 * eta.hypot(1.0).ln();
            normalized_fisher_weight_jet5(
                2.0 * log_density - log_p - log_q,
                &cauchit_density_ratios(q, r),
                (log_density - log_p).exp(),
                (log_density - log_q).exp(),
            )
        }
    }
}

/// Form the Taylor quotient after dividing each of f=mu', p=mu and q=1-mu
/// by its own value. The ratios stay representable when f² or p*q do not.
fn normalized_fisher_weight_jet5(
    log_weight: f64,
    density_ratios: &[f64],
    density_over_p: f64,
    density_over_q: f64,
) -> (f64, f64, f64, f64, f64) {
    let factorial = [1.0_f64, 1.0, 2.0, 6.0, 24.0];
    let mut f = [1.0; 5];
    let mut p = [1.0; 5];
    let mut q = [1.0; 5];
    for k in 1..5 {
        f[k] = density_ratios[k] / factorial[k];
        p[k] = density_over_p * density_ratios[k - 1] / factorial[k];
        q[k] = -density_over_q * density_ratios[k - 1] / factorial[k];
    }
    let normalized = taylor5_mul(
        &taylor5_mul(&f, &f),
        &taylor5_inv(&taylor5_mul(&p, &q)),
    );
    let mut derivatives = [0.0; 5];
    for k in 0..5 {
        let multiplier = normalized[k] * factorial[k];
        if multiplier != 0.0 {
            derivatives[k] = multiplier.signum() * (log_weight + multiplier.abs().ln()).exp();
        }
    }
    (derivatives[0], derivatives[1], derivatives[2], derivatives[3], derivatives[4])
}

fn cloglog_fisher_weight_jet5(eta: f64) -> (f64, f64, f64, f64, f64) {
    if eta.is_nan() {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }
    let a = eta.exp();
    if (-a).exp() == 0.0 {
        // W=a² sum_{m>=1} exp(-m*a). Once exp(-a) underflows, every
        // m>=2 contribution to orders 0..4 is also below representability.
        // Evaluate the m=1 polynomials in log scale: a derivative can still
        // be representable when both exp(-a) and W have rounded to zero.
        let eval = |coefficients: &[f64]| stable_nonnegative_poly_times_exp_neg(a, coefficients);
        return (
            eval(&[0.0, 0.0, 1.0]),
            eval(&[0.0, 0.0, 2.0, -1.0]),
            eval(&[0.0, 0.0, 4.0, -5.0, 1.0]),
            eval(&[0.0, 0.0, 8.0, -19.0, 9.0, -1.0]),
            eval(&[0.0, 0.0, 16.0, -65.0, 55.0, -14.0, 1.0]),
        );
    }
    // W=a/exprel(a), f/p=1/exprel(a), f/q=a. These expressions also
    // retain the exact small-a limit without dividing two subnormal tails.
    let log_exprel = gam_math::special::log_exprel(a);
    normalized_fisher_weight_jet5(
        eta - log_exprel,
        &cloglog_density_ratios(a),
        (-log_exprel).exp(),
        a,
    )
}

#[cfg(test)]
mod fisher_tail_tests {
    use super::*;

    fn entries(jet: (f64, f64, f64, f64, f64)) -> [f64; 5] {
        [jet.0, jet.1, jet.2, jet.3, jet.4]
    }

    #[test]
    fn cauchit_fisher_derivatives_survive_rounded_endpoint_means() {
        // W(x)~1/(pi*x³). At these x the relative correction is below one ulp,
        // so derivatives have coefficients [1,-3,12,-60,360]/(pi*x^(3+k)).
        let coefficients = [1.0, -3.0, 12.0, -60.0, 360.0];
        for x in [1e20_f64, 1e100] {
            let positive = entries(component_fisher_weight_jet5(LinkComponent::Cauchit, x));
            let negative = entries(component_fisher_weight_jet5(LinkComponent::Cauchit, -x));
            for k in 0..5 {
                let expected = coefficients[k] / std::f64::consts::PI * x.recip().powi(k as i32 + 3);
                if expected == 0.0 {
                    assert_eq!(positive[k], 0.0);
                    assert_eq!(negative[k], 0.0);
                } else {
                    assert!((positive[k] / expected - 1.0).abs() < 3e-12);
                    let reflected = if k % 2 == 0 { expected } else { -expected };
                    assert!((negative[k] / reflected - 1.0).abs() < 3e-12);
                }
            }
        }
    }

    #[test]
    fn cloglog_fisher_keeps_derivatives_after_the_weight_underflows() {
        for a in [750.0_f64, 780.0] {
            let eta = a.ln();
            let a = eta.exp();
            let jet = entries(component_fisher_weight_jet5(LinkComponent::CLogLog, eta));
            let reflected = entries(component_fisher_weight_jet5(LinkComponent::LogLog, -eta));
            let expected_weight = (2.0 * a.ln() - a).exp();
            let expected_fourth = (6.0 * a.ln() - a
                + (-14.0 / a + 55.0 / a.powi(2) - 65.0 / a.powi(3)
                    + 16.0 / a.powi(4)).ln_1p()).exp();
            let ulp = f64::from_bits(1);
            assert!((jet[0] - expected_weight).abs() <= 2.0 * ulp);
            assert!((jet[4] - expected_fourth).abs() <= expected_fourth * 1e-12 + 2.0 * ulp);
            assert!(jet[4] > 0.0);
            if a > 770.0 {
                assert_eq!(jet[0], 0.0);
            }
            for k in 0..5 {
                assert_eq!(reflected[k], if k % 2 == 0 { jet[k] } else { -jet[k] });
            }
        }
    }

    #[test]
    fn probit_fisher_tail_jets_match_high_precision_reference_values() {
        // Independently differentiated at 100 decimal digits on the cluster, using
        // the exact binary64 arguments and direct erfc probabilities.
        let cases: [(f64, [f64; 5]); 3] = [
            (30.0, [
                4.425_839_702_671_741e-195,
                -1.326_279_891_235_266e-193,
                3.969_997_786_076_700_5e-192,
                -1.187_023_436_924_559e-190,
                3.545_199_141_911_902_5e-189,
            ]),
            (38.6, [
                4.436_957_158_657_313e-323,
                -1.711_517_530_278_145_3e-321,
                6.597_589_692_438_285e-320,
                -2.541_537_363_017_449_5e-318,
                9.783_952_718_564_348e-317,
            ]),
            (39.0, [0.0, 0.0, 0.0, 0.0, 1.873_718_168_939_258_4e-323]),
        ];
        for (eta, expected) in cases {
            let actual = entries(probit_fisher_weight_jet5(eta));
            for k in 0..5 {
                let tolerance = expected[k].abs() * 3e-12 + 2.0 * f64::from_bits(1);
                assert!(
                    (actual[k] - expected[k]).abs() <= tolerance,
                    "eta={eta}, derivative={k}: {} vs {}",
                    actual[k], expected[k],
                );
            }
        }
    }
}

/// Probit Bernoulli Fisher-weight 5-jet `W = phi^2 / (Phi (1 - Phi))` and its
/// first four eta-derivatives. See [`fisher_weight_jet5`].
#[inline]
fn probit_fisher_weight_jet5(eta: f64) -> (f64, f64, f64, f64, f64) {
    if eta.is_nan() {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }
    if !eta.is_finite() {
        return (0.0, 0.0, 0.0, 0.0, 0.0);
    }
    let x = eta;
    let x2 = x * x;
    // Protect the normalized Hermite arithmetic only at |x|>1e76, where
    // exp(-x²/2) times every polynomial through the required order rounds zero.
    if x2 * x2 > f64::MAX / 256.0 {
        return (0.0, 0.0, 0.0, 0.0, 0.0);
    }
    let (log_p, density_over_p) =
        gam_math::probability::signed_probit_logcdf_and_mills_ratio(x);
    let (log_q, density_over_q) =
        gam_math::probability::signed_probit_logcdf_and_mills_ratio(-x);
    let log_density = -0.5 * x2 - 0.5 * (2.0 * std::f64::consts::PI).ln();
    // Pair the density with the SMALL-tail Mills ratio, avoiding cancellation
    // between two nearly equal negative log-density terms.
    let log_weight = if x >= 0.0 {
        log_density + density_over_q.ln() - log_p
    } else {
        log_density + density_over_p.ln() - log_q
    };
    normalized_fisher_weight_jet5(
        log_weight,
        &normal_density_ratios(x),
        density_over_p,
        density_over_q,
    )
}

/// The outcome of a Bernoulli row: its probability is `μ(η)` or `1 − μ(η)`.
#[derive(Clone, Copy, Debug)]
pub enum BernoulliSide {
    Success,
    Failure,
}

/// The first six η-derivatives of the log-probability of one side of a Bernoulli row
/// (#3317).
///
/// The row's log-likelihood is `y·log μ + (1−y)·log(1−μ)`, so its observed information and
/// every η-derivative of it are linear in the two jets. Nothing here divides by the
/// variance `μ(1−μ)`: each side is normalized by its OWN probability. The series
/// `μ(η+t)/μ(η)` has coefficients `(μ'/μ)·(μ^(m)/μ')/m!` and `(1−μ)(η+t)/(1−μ)(η)` has
/// `−(μ'/(1−μ))·(μ^(m)/μ')/m!`, the reverse hazard and the hazard times the density ratios,
/// and the jet is the Taylor logarithm of each. Both stay representable where `μ'` and
/// `1−μ` underflow together, as in a `y = 1` cloglog row at `η = 6.65`.
///
/// Accuracy is relative wherever a side's probability is not small, everywhere for logit and
/// the cloglog/loglog side `−e^{±η}`, for probit from four deviations out, where its
/// continued fraction starts, and for a cloglog probability below a hundredth, which has a
/// series. Elsewhere the higher derivatives are small differences of terms of size `ρ^m`,
/// `ρ` the side's first derivative, so the error there is absolute, `~ε·ρ^m`.
pub fn bernoulli_log_jet6_for_inverse_link(
    link: &InverseLink,
    eta: f64,
    side: BernoulliSide,
) -> Result<[f64; 6], EstimationError> {
    if eta.is_nan() {
        return Ok([f64::NAN; 6]);
    }
    let symmetric = |cdf| symmetric_log_jet6(cdf, eta, side);
    Ok(match (link, side) {
        (InverseLink::Standard(StandardLink::Logit), _) => {
            symmetric(SymmetricBernoulliCdf::Logistic)
        }
        (InverseLink::Standard(StandardLink::Probit), _) => {
            symmetric(SymmetricBernoulliCdf::Normal)
        }
        (InverseLink::Standard(StandardLink::Cauchit), _) => {
            symmetric(SymmetricBernoulliCdf::Cauchy)
        }
        (InverseLink::Standard(StandardLink::CLogLog), BernoulliSide::Success) => {
            cloglog_log_mean_jet6(eta)
        }
        // log(1 − μ) = −e^η: every derivative is −e^η.
        (InverseLink::Standard(StandardLink::CLogLog), BernoulliSide::Failure) => [-eta.exp(); 6],
        // loglog μ(η) = 1 − cloglog μ(−η): the two sides trade places.
        (InverseLink::Standard(StandardLink::LogLog), BernoulliSide::Success) => {
            reflect_log_jet6([-(-eta).exp(); 6])
        }
        (InverseLink::Standard(StandardLink::LogLog), BernoulliSide::Failure) => {
            reflect_log_jet6(cloglog_log_mean_jet6(-eta))
        }
        (InverseLink::Sas(state), _) => {
            sas_log_jet6(eta, state.epsilon, state.log_delta, side)?
        }
        (InverseLink::BetaLogistic(state), _) => {
            beta_logistic_log_jet6(eta, state.log_delta, state.epsilon, side)
        }
        _ => bernoulli_log_jet6_from_inverse_link_jet(link, eta, side)?,
    })
}

/// The link-generic construction behind [`bernoulli_log_jet6_for_inverse_link`], from the
/// inverse link and its first six derivatives.
pub(crate) fn bernoulli_log_jet6_from_inverse_link_jet(
    link: &InverseLink,
    eta: f64,
    side: BernoulliSide,
) -> Result<[f64; 6], EstimationError> {
    let mu = link.jet(eta)?.mu;
    let probability = match side {
        BernoulliSide::Success => mu,
        BernoulliSide::Failure => -inverse_link_complement_for_inverse_link(link, eta, mu),
    };
    let mut series: [f64; 6] = inverse_link_derivatives(link, eta)?;
    for (coefficient, factorial) in series.iter_mut().zip(SERIES_FACTORIALS6) {
        *coefficient /= factorial * probability;
    }
    Ok(log_of_normalized_series6(series))
}

/// `log μ′(η)` and its first five derivatives: a law's log-density, for the likelihood
/// of an observed time or value.
///
/// The probability links and the SAS link have forms of their own, which stay representable
/// where `μ′` underflows; every other link takes the logarithm of its derivatives. Where the
/// density is zero the jet isn't finite.
pub fn log_density_jet_for_inverse_link(
    link: &InverseLink,
    eta: f64,
) -> Result<[f64; 6], EstimationError> {
    let standard = match link {
        InverseLink::Standard(standard) => standard_component(*standard),
        InverseLink::Sas(state) => {
            return sas_log_density_jet(eta, state.epsilon, state.log_delta);
        }
        _ => None,
    };
    Ok(match standard {
        Some(LinkComponent::Probit) => normal_log_density_jet(eta),
        Some(LinkComponent::Logit) => {
            // μ′ = μ(1−μ), so (log μ′)′ = (1−μ) − μ.
            let [d1, d2, d3, d4] = component_derivatives(LinkComponent::Logit, eta);
            let first = component_complement(LinkComponent::Logit, eta)
                - component_mean(LinkComponent::Logit, eta);
            let value = -gam_math::special::softplus(eta) - gam_math::special::softplus(-eta);
            [value, first, -2.0 * d1, -2.0 * d2, -2.0 * d3, -2.0 * d4]
        }
        Some(LinkComponent::CLogLog) => {
            let t = eta.exp();
            [eta - t, 1.0 - t, -t, -t, -t, -t]
        }
        Some(LinkComponent::LogLog) => {
            let t = (-eta).exp();
            [-eta - t, t - 1.0, -t, t, -t, t]
        }
        Some(LinkComponent::Cauchit) => {
            // log(1+η²) = 2·Re log(η+i), whose m-th derivative is
            // 2·(−1)^(m−1)·(m−1)!·Re z^m with z = 1/(η+i) = r − i·q.
            let (q, r) = cauchit_rational_factors(eta);
            let mut jet = [cauchit_log_density(eta); 6];
            let (mut re, mut im) = (1.0, 0.0);
            let mut factor = -2.0;
            for (m, derivative) in jet.iter_mut().enumerate().skip(1) {
                (re, im) = (re * r + im * q, im * r - re * q);
                *derivative = factor * re;
                factor *= -(m as f64);
            }
            jet
        }
        None => log_slope_jet(inverse_link_derivatives(link, eta)?),
    })
}

/// `log φ(z)` and its first five derivatives.
fn normal_log_density_jet(z: f64) -> [f64; 6] {
    let log_normalizer = 0.5 * (2.0 * std::f64::consts::PI).ln();
    [-0.5 * z * z - log_normalizer, -z, -1.0, 0.0, 0.0, 0.0]
}

/// `log h′` and its first five derivatives from `h′, …, h⁽⁶⁾`: the Taylor logarithm of
/// `h′(x+t)/h′(x) = Σ h⁽ᵐ⁺¹⁾/(m!·h′)·tᵐ`.
fn log_slope_jet([slope, higher @ ..]: [f64; 6]) -> [f64; 6] {
    let mut series = [0.0; 6];
    for (m, derivative) in higher.into_iter().enumerate() {
        series[m] = derivative / (SERIES_FACTORIALS6[m] * slope);
    }
    let [d1, d2, d3, d4, d5, _] = log_of_normalized_series6(series);
    [slope.ln(), d1, d2, d3, d4, d5]
}

/// `f(−η)`'s derivative jet from `f`'s jet evaluated at `−η`:
/// order `m` picks up `(−1)^m`.
#[inline]
fn reflect_log_jet6(jet: [f64; 6]) -> [f64; 6] {
    [-jet[0], jet[1], -jet[2], jet[3], -jet[4], jet[5]]
}

/// `m!` for `m = 1..=6`, the Taylor normalizers of the six-term log-jet series.
const SERIES_FACTORIALS6: [f64; 6] = [1.0, 2.0, 6.0, 24.0, 120.0, 720.0];

/// Derivatives of `log P(t)` at `t = 0` for `P(t) = 1 + Σ_{m=1}^{6} p_m t^m`,
/// given `p_m` as `series[m-1]`. From `P' = (log P)'·P`, the Taylor coefficients
/// `l_m` of `log P` obey `l_m = p_m − (1/m) Σ_{j=1}^{m-1} j l_j p_{m-j}`.
#[inline]
fn log_of_normalized_series6(series: [f64; 6]) -> [f64; 6] {
    let factorial = SERIES_FACTORIALS6;
    let mut log_coefficients = [0.0_f64; 6];
    for m in 1..=6 {
        let mut convolution = 0.0;
        for j in 1..m {
            let p = series[m - j - 1];
            if p != 0.0 {
                convolution += j as f64 * log_coefficients[j - 1] * p;
            }
        }
        log_coefficients[m - 1] = series[m - 1] - convolution / m as f64;
    }
    let mut derivatives = [0.0; 6];
    for m in 0..6 {
        derivatives[m] = canonicalzero(log_coefficients[m] * factorial[m]);
    }
    derivatives
}

/// `p_m = ratio·density_ratios[m-1]/m!`; a zero ratio is an exactly zero series
/// whatever the polynomials' size.
#[inline]
fn density_ratio_series6(ratio: f64, density_ratios: [f64; 6]) -> [f64; 6] {
    let factorial = SERIES_FACTORIALS6;
    let mut series = [0.0; 6];
    if ratio != 0.0 {
        for m in 0..6 {
            series[m] = ratio * density_ratios[m] / factorial[m];
        }
    }
    series
}

/// The inverse-link CDFs symmetric about zero, `1 − F(x) = F(−x)`.
#[derive(Clone, Copy)]
enum SymmetricBernoulliCdf {
    Logistic,
    Normal,
    Cauchy,
}

/// One side of a symmetric link: `1 − F(η) = F(−η)`, so a failure's jet is a success's at
/// `−η`, reflected.
fn symmetric_log_jet6(cdf: SymmetricBernoulliCdf, eta: f64, side: BernoulliSide) -> [f64; 6] {
    match side {
        BernoulliSide::Success => symmetric_log_cdf_jet6(cdf, eta),
        BernoulliSide::Failure => reflect_log_jet6(symmetric_log_cdf_jet6(cdf, -eta)),
    }
}

/// Derivatives of `log F(x)` for a symmetric Bernoulli CDF `F`.
fn symmetric_log_cdf_jet6(cdf: SymmetricBernoulliCdf, x: f64) -> [f64; 6] {
    match cdf {
        SymmetricBernoulliCdf::Logistic => {
            // (log F)' = 1 − F and (1 − F)' = −F', so order m ≥ 2 is −F^(m−1).
            let [d1, d2, d3, d4, d5] = component_derivatives(LinkComponent::Logit, x);
            [component_complement(LinkComponent::Logit, x), -d1, -d2, -d3, -d4, -d5]
        }
        SymmetricBernoulliCdf::Normal => {
            let [_, jet @ ..] = gam_math::probability::normal_logcdf_derivatives_through_sixth(x);
            jet
        }
        SymmetricBernoulliCdf::Cauchy => {
            let (q, r) = cauchit_rational_factors(x);
            let log_mean = component_mean(LinkComponent::Cauchit, x).ln();
            let ratio = (cauchit_log_density(x) - log_mean).exp();
            log_of_normalized_series6(density_ratio_series6(ratio, cauchit_density_ratios(q, r)))
        }
    }
}

/// Derivatives of `log μ(η)` for `μ = 1 − exp(−e^η)`.
fn cloglog_log_mean_jet6(eta: f64) -> [f64; 6] {
    let u = eta.exp();
    if u <= 0.01 {
        // log(1 − e^{−u}) = log u − u/2 + u²/24 − u⁴/2880 + u⁶/181440 − …, and every
        // η-derivative multiplies the term in u^k by k. The first term left out is below
        // rounding here, where the density ratios cancel `−u/2` out of terms of size one.
        let terms = [
            (1.0_f64, -u / 2.0),
            (2.0, u.powi(2) / 24.0),
            (4.0, -u.powi(4) / 2880.0),
            (6.0, u.powi(6) / 181_440.0),
        ];
        return std::array::from_fn(|m| {
            let log_u = if m == 0 { 1.0 } else { 0.0 };
            log_u + terms.iter().map(|(k, term)| k.powi(m as i32 + 1) * term).sum::<f64>()
        });
    }
    let survival = (-u).exp();
    let series = if 1.0 - survival == 1.0 {
        // μ rounds to 1, so dividing by it is exact to rounding and each
        // coefficient is μ^(m)/m! = u·dr_{m−1}(u)·e^{−u}/m!, evaluated without
        // underflowing e^{−u} or overflowing the polynomial.
        std::array::from_fn(|k| {
            stable_nonnegative_poly_times_exp_neg(u, CLOGLOG_POLYNOMIALS[k]) / SERIES_FACTORIALS6[k]
        })
    } else {
        // μ'/μ = 1/exprel(u), with the exact u → 0 limit.
        density_ratio_series6(
            (-gam_math::special::log_exprel(u)).exp(),
            cloglog_density_ratios(u),
        )
    };
    log_of_normalized_series6(series)
}

#[derive(Clone, Debug, PartialEq)]
pub struct MixtureJetWithRhoPartials {
    pub jet: InverseLinkJet,
    /// Partial derivatives wrt free logits rho_j, j in [0, K-2].
    /// Each entry stores derivatives of (mu, d1, d2, d3) wrt one rho_j.
    pub djet_drho: Vec<InverseLinkJet>,
    /// Exact symmetric Hessian of `mu` in the free-logit coordinates.
    pub d2mu_drho2: Array2<f64>,
    /// Exact symmetric Hessian of `d1 = dmu/deta` in the free-logit coordinates.
    pub d2d1_drho2: Array2<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SasJetWithParamPartials {
    pub jet: InverseLinkJet,
    pub djet_depsilon: InverseLinkJet,
    pub djet_dlog_delta: InverseLinkJet,
    /// Exact symmetric Hessian of `mu` in `(epsilon, raw_log_delta)` order.
    /// For Beta-Logistic the second coordinate is its unbounded
    /// `log_shape_center`, matching the shared optimizer state field.
    pub d2mu_dparams2: Array2<f64>,
    /// Exact symmetric Hessian of `d1 = dmu/deta` in the same parameter order.
    pub d2d1_dparams2: Array2<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum LinkParamPartials {
    Mixture(MixtureJetWithRhoPartials),
    Sas(SasJetWithParamPartials),
}

/// Pointwise evaluation of an inverse link and, for a link with shape parameters, of
/// its partials in them.
pub trait InverseLinkKernel {
    fn jet(&self, eta: f64) -> Result<InverseLinkJet, EstimationError>;

    fn param_partials(&self, eta: f64) -> Result<Option<LinkParamPartials>, EstimationError>;
}

/// Construct SAS state from raw optimizer parameters using the same bounded
/// transform used everywhere in fitting/evaluation.
///
/// A free function rather than an inherent `SasLinkState::new` because the
/// bounded `delta` transform is solver-side math, so the constructor is hosted
/// here next to the transform rather than on the type. `SasLinkState`'s fields
/// are `pub`, so it builds directly.
pub fn sas_link_state_from_raw(
    raw_epsilon: f64,
    raw_log_delta: f64,
) -> Result<SasLinkState, String> {
    if !raw_epsilon.is_finite() || !raw_log_delta.is_finite() {
        return Err("SAS link parameters must be finite".to_string());
    }
    Ok(SasLinkState {
        epsilon: raw_epsilon,
        log_delta: raw_log_delta,
        delta: sas_delta_from_raw_log_delta(raw_log_delta),
    })
}

pub fn state_from_sasspec(spec: SasLinkSpec) -> Result<SasLinkState, String> {
    sas_link_state_from_raw(spec.initial_epsilon, spec.initial_log_delta)
}

pub fn state_from_beta_logisticspec(spec: SasLinkSpec) -> Result<SasLinkState, String> {
    if !spec.initial_epsilon.is_finite() || !spec.initial_log_delta.is_finite() {
        return Err("Beta-Logistic link parameters must be finite".to_string());
    }
    // For Beta-Logistic, `log_delta` is the unconstrained log geometric-mean beta
    // shape (the kernels' `log_shape_center`). Evaluation consumes `log_delta`,
    // never `delta`, but keep the shared `SasLinkState::delta` field on the same
    // bounded SAS parameterization used by `state_from_sasspec` so constructing a
    // state from a large finite raw log-delta cannot overflow this derived field.
    let log_shape_center = spec.initial_log_delta;
    Ok(SasLinkState {
        epsilon: spec.initial_epsilon,
        log_delta: log_shape_center,
        delta: sas_delta_from_raw_log_delta(log_shape_center),
    })
}

/// Interior half-width fraction of the bounded latent map. The map is the EXACT
/// identity on `|x| <= SPLICE_INTERIOR_FRAC * B`; the compact-support saturation
/// splice then runs from there to `±B` at `(2 - SPLICE_INTERIOR_FRAC) * B`.
const SPLICE_INTERIOR_FRAC: f64 = 0.8;

/// Value and first six derivatives of the bounded latent map `g` at one point.
#[derive(Clone, Copy, Debug)]
struct SmoothBoundJet {
    g: f64,
    d1: f64,
    d2: f64,
    d3: f64,
    d4: f64,
    d5: f64,
    d6: f64,
}

/// Interior-exact bounded latent map for the sinh-arcsinh link, replacing the
/// everywhere-soft `B·tanh(x/B)`.
///
/// `tanh` distorts *every* interior point by a relative `(x/B)²/3` — at the mild
/// SAS point `η=−1, ε=0, δ=1` that is a `~1e-4` perturbation of the latent, which
/// (a) breaks the `SAS(ε=0, δ=1) ≡ probit` reduction identity by `~2e-4` in `μ`
/// and (b) leaves a spurious optimizer-visible kink where the fast probit path
/// (`|ε|<1e-12 ∧ |δ−1|<1e-12`) meets the full composition. This map removes both:
/// it is the exact identity on the whole interior, so the reduction is exact and
/// the surfaces agree bitwise across `ε=0`.
///
/// Three regions (odd in `x`; `B = bound`, `a = 0.8B`, `c = 1.2B`):
///
///   |x| ≤ a:      g(x) = x            (exact identity — every g^(k≥2) is 0)
///   a < |x| < c:  C⁶ splice of x → ±B
///   |x| ≥ c:      g(x) = ±B           (compact support — every g^(k≥1) is 0)
///
/// On the splice `g'(x) = 1 − S(w)`, `w = (|x|−a)/(c−a)`, with `S` the order-5
/// smoothstep `462w⁶−1980w⁷+3465w⁸−3080w⁹+1386w¹⁰−252w¹¹` (its first five
/// derivatives vanish at `w = 0, 1`), so `g` is C⁶ at both seams — the order the
/// SAS jet tower needs: the Bernoulli observed information's third η-derivative,
/// which the exact outer ρ-Hessian reads, is `μ⁽⁶⁾`.
/// `S` is symmetric with `∫₀¹S = ½`, so matching `g(c)=B` fixes `c = 2B − a` with
/// no free constant and keeps `g` non-expansive (`0 ≤ g′ ≤ 1`) and monotone.
///
/// Compact support (rather than an asymptotic `tanh` tail) makes the fully
/// saturated regime *exact*: `g ≡ ±B` with every derivative identically zero, so
/// a saturated row contributes exactly zero Fisher weight and, crucially, the
/// `g^(k)=0` factors annihilate the `0·∞` that an overflowing `asinh(±f64::MAX)`
/// would otherwise inject into the far-tail jet.
#[inline]
fn smooth_bound_jet(value: f64, bound: f64) -> SmoothBoundJet {
    // Every caller passes a named positive bound constant.
    let b = bound;
    let a = SPLICE_INTERIOR_FRAC * b; // interior half-width
    let l = 2.0 * (b - a); // splice width; c = a + l = (2 - frac) * b
    let ax = value.abs();
    if ax <= a {
        // Interior: exact identity. The value carries the sign of `value`.
        return SmoothBoundJet {
            g: value,
            d1: 1.0,
            d2: 0.0,
            d3: 0.0,
            d4: 0.0,
            d5: 0.0,
            d6: 0.0,
        };
    }
    let sign = if value < 0.0 { -1.0 } else { 1.0 };
    if ax >= a + l {
        // Compact-support saturation: g ≡ ±B, every derivative exactly zero.
        return SmoothBoundJet {
            g: sign * b,
            d1: 0.0,
            d2: 0.0,
            d3: 0.0,
            d4: 0.0,
            d5: 0.0,
            d6: 0.0,
        };
    }
    // Splice seam. `w ∈ (0, 1)`; `S` is the order-5 smoothstep and `s1..s5`
    // its w-derivatives (all vanish at the endpoints, giving C⁶ seams).
    let w = (ax - a) / l;
    let w2 = w * w;
    let w3 = w2 * w;
    let w4 = w3 * w;
    let w5 = w4 * w;
    let w6 = w5 * w;
    let w7 = w6 * w;
    let w8 = w7 * w;
    let w9 = w8 * w;
    let w10 = w9 * w;
    let w11 = w10 * w;
    let w12 = w11 * w;
    let s = 462.0 * w6 - 1980.0 * w7 + 3465.0 * w8 - 3080.0 * w9 + 1386.0 * w10 - 252.0 * w11;
    let s1 = 2772.0 * w5 - 13860.0 * w6 + 27720.0 * w7 - 27720.0 * w8 + 13860.0 * w9
        - 2772.0 * w10;
    let s2 = 13860.0 * w4 - 83160.0 * w5 + 194040.0 * w6 - 221760.0 * w7 + 124740.0 * w8
        - 27720.0 * w9;
    let s3 = 55440.0 * w3 - 415800.0 * w4 + 1164240.0 * w5 - 1552320.0 * w6 + 997920.0 * w7
        - 249480.0 * w8;
    let s4 = 166320.0 * w2 - 1663200.0 * w3 + 5821200.0 * w4 - 9313920.0 * w5
        + 6985440.0 * w6
        - 1995840.0 * w7;
    let s5 = 332640.0 * w - 4989600.0 * w2 + 23284800.0 * w3 - 46569600.0 * w4
        + 41912640.0 * w5
        - 13970880.0 * w6;
    // `I(w) = ∫₀ʷ (1 − S)` is the nonneg-branch value offset above `a`.
    let iw = w - 66.0 * w7 + 247.5 * w8 - 385.0 * w9 + 308.0 * w10 - 126.0 * w11 + 21.0 * w12;
    let g0 = a + l * iw;
    // `g'(x) = 1 − S(w)`; higher x-orders differentiate `−S(w)` through the `1/l`
    // chain, then odd symmetry sets the parities (value/d2/d4/d6 odd; d1/d3/d5 even).
    let l2 = l * l;
    let l4 = l2 * l2;
    SmoothBoundJet {
        g: sign * g0,
        d1: 1.0 - s,
        d2: sign * (-s1 / l),
        d3: -s2 / l2,
        d4: sign * (-s3 / (l2 * l)),
        d5: -s4 / l4,
        d6: sign * (-s5 / (l4 * l)),
    }
}

#[inline]
fn sas_delta_from_raw_log_delta(raw_log_delta: f64) -> f64 {
    smooth_bound_jet(raw_log_delta, sas_log_delta_domain_bound()).g.exp()
}

pub(crate) fn validate_mixturespec(spec: &MixtureLinkSpec) -> Result<(), String> {
    if spec.components.is_empty() {
        return Err("mixture link requires at least 1 component".to_string());
    }
    if spec.initial_rho.len() + 1 != spec.components.len() {
        return Err(format!(
            "mixture link rho length mismatch: expected {}, got {}",
            spec.components.len() - 1,
            spec.initial_rho.len()
        ));
    }
    for i in 0..spec.components.len() {
        for j in (i + 1)..spec.components.len() {
            if spec.components[i] == spec.components[j] {
                return Err("mixture link components must be unique".to_string());
            }
        }
    }
    // `LinkComponent` admits two variants (Cauchit, LogLog) that have no matching
    // `LinkFunction` entry. When two or more components are *blended*, the mixture-link
    // pipeline projects the blend back onto a single `LinkFunction` value for downstream
    // solver/IO bookkeeping (see `InverseLink::link_function`), so a multi-component blend
    // composed solely of components without a LinkFunction representative would silently
    // lie about its projected link. We therefore require any genuine *blend* (two or more
    // components) to contain at least one Logit/Probit/CLogLog "anchor" so the projection
    // is meaningful, and reject e.g. a blend of only {Cauchit, LogLog}.
    //
    // A *single-component* spec is not a blend at all: it is that one link, with weight
    // 1.0 and no free mixing logits. `LinkComponent::LogLog` / `LinkComponent::Cauchit`
    // implement their inverse link and derivative jets exactly, so a single-component
    // `{LogLog}` / `{Cauchit}` spec is a fully-defined standalone link and is accepted
    // here (this is how survival `--link loglog` / `--link cauchit` are represented).
    let has_anchor = spec.components.iter().any(|component| {
        matches!(
            component,
            LinkComponent::Logit | LinkComponent::Probit | LinkComponent::CLogLog
        )
    });
    if !has_anchor && spec.components.len() > 1 {
        let unsupported: Vec<&str> = spec
            .components
            .iter()
            .map(|component| component.name())
            .collect();
        return Err(format!(
            "mixture link components {{{}}} are unsupported: at least one component \
             must map to a LinkFunction variant (logit/probit/cloglog) so the mixture's \
             projected LinkFunction is well defined; cauchit and loglog have no \
             LinkFunction representative",
            unsupported.join(", ")
        ));
    }
    Ok(())
}

pub(crate) fn softmax_last_fixedzero(rho: &Array1<f64>) -> Array1<f64> {
    let k = rho.len() + 1;
    let mut logits = Vec::with_capacity(k);
    let mut maxv = 0.0_f64;
    for &v in rho {
        maxv = maxv.max(v);
        logits.push(v);
    }
    maxv = maxv.max(0.0);
    logits.push(0.0);

    let mut sum = 0.0_f64;
    let mut exps = vec![0.0_f64; k];
    for i in 0..k {
        let e = (logits[i] - maxv).exp();
        exps[i] = e;
        sum += e;
    }
    if !sum.is_finite() || sum <= 0.0 {
        return Array1::from_elem(k, 1.0 / k as f64);
    }
    let inv = 1.0 / sum;
    Array1::from_iter(exps.into_iter().map(|v| v * inv))
}

pub fn state_fromspec(spec: &MixtureLinkSpec) -> Result<MixtureLinkState, String> {
    validate_mixturespec(spec)?;
    let pi = softmax_last_fixedzero(&spec.initial_rho);
    Ok(MixtureLinkState {
        components: spec.components.clone(),
        rho: spec.initial_rho.clone(),
        pi,
    })
}

#[inline]
pub fn component_inverse_link_jet(component: LinkComponent, eta: f64) -> InverseLinkJet {
    let [d1, d2, d3] = component_derivatives(component, eta);
    InverseLinkJet {
        mu: component_mean(component, eta),
        d1,
        d2,
        d3,
    }
}

impl InverseLinkKernel for InverseLink {
    fn jet(&self, eta: f64) -> Result<InverseLinkJet, EstimationError> {
        match self {
            InverseLink::Standard(link) => match standard_ladder_link_jet6(*link, eta) {
                Some(jet) => jet.map(|[mu, d1, d2, d3]| InverseLinkJet { mu, d1, d2, d3 }),
                None => Ok(component_inverse_link_jet(
                    standard_component(*link).expect("a link off the ladder is a probability link"),
                    eta,
                )),
            },
            InverseLink::LatentCLogLog(state) => latent_cloglog_point_jet(state, eta),
            InverseLink::Sas(state) => sas_inverse_link_jet(eta, state.epsilon, state.log_delta),
            InverseLink::BetaLogistic(state) => {
                Ok(beta_logistic_inverse_link_jet(eta, state.log_delta, state.epsilon))
            }
            InverseLink::Mixture(state) => Ok(mixture_inverse_link_jet(state, eta)),
        }
    }

    fn param_partials(&self, eta: f64) -> Result<Option<LinkParamPartials>, EstimationError> {
        Ok(match self {
            InverseLink::Standard(_) | InverseLink::LatentCLogLog(_) => None,
            InverseLink::Sas(state) => Some(LinkParamPartials::Sas(
                sas_inverse_link_jetwith_param_partials(eta, state.epsilon, state.log_delta)?,
            )),
            InverseLink::BetaLogistic(state) => Some(LinkParamPartials::Sas(
                beta_logistic_inverse_link_jetwith_param_partials(
                    eta,
                    state.log_delta,
                    state.epsilon,
                ),
            )),
            InverseLink::Mixture(state) => Some(LinkParamPartials::Mixture(
                mixture_inverse_link_jetwith_rho_partials(state, eta),
            )),
        })
    }
}

/// Central family-aware inverse-link jet dispatch.
///
/// For `BinomialSas` and `BinomialMixture`, required state must be provided.
/// The standard log link is defined here only on the inclusive solver domain
/// `LOG_LINK_SOLVER_ETA_MIN` through `LOG_LINK_SOLVER_ETA_MAX`; inputs
/// outside it return [`EstimationError::InverseLinkDomainViolation`].
pub fn inverse_link_jet_for_inverse_link(
    link: &InverseLink,
    eta: f64,
) -> Result<InverseLinkJet, EstimationError> {
    link.jet(eta)
}

/// `(μ, μ′)` at `η`, the first two entries of the jet.
pub fn inverse_link_mu_d1_for_inverse_link(
    link: &InverseLink,
    eta: f64,
) -> Result<(f64, f64), EstimationError> {
    if let InverseLink::Standard(standard) = link
        && let Some(component) = standard_component(*standard)
    {
        let [d1] = component_derivatives(component, eta);
        return Ok((component_mean(component, eta), d1));
    }
    let jet = link.jet(eta)?;
    Ok((jet.mu, jet.d1))
}

/// `μ′, …, μ⁽ᴺ⁾` at `η`, `N ≤ 6`.
fn inverse_link_derivatives<const N: usize>(
    link: &InverseLink,
    eta: f64,
) -> Result<[f64; N], EstimationError> {
    match link {
        InverseLink::Standard(link) => match standard_ladder_link_jet6::<7>(*link, eta) {
            Some(jet) => jet.map(|jet| std::array::from_fn(|k| jet[k + 1])),
            None => Ok(component_derivatives(
                standard_component(*link).expect("a link off the ladder is a probability link"),
                eta,
            )),
        },
        InverseLink::LatentCLogLog(state) => {
            let context = latent_cloglog_quadctx();
            let jet = latent_cloglog_jet5(context, eta, state.latent_sd)?;
            let d6 = if N > 5 {
                latent_cloglog_d6(context, eta, state.latent_sd)?
            } else {
                0.0
            };
            let derivatives = [jet.d1, jet.d2, jet.d3, jet.d4, jet.d5, d6];
            Ok(std::array::from_fn(|k| derivatives[k]))
        }
        InverseLink::Sas(state) => {
            sas_inverse_link_derivatives(eta, state.epsilon, state.log_delta)
        }
        InverseLink::BetaLogistic(state) => {
            let derivatives =
                beta_logistic_inverse_link_derivatives(eta, state.log_delta, state.epsilon);
            Ok(std::array::from_fn(|k| derivatives[k]))
        }
        InverseLink::Mixture(state) => Ok(mixture_sum(state, |component| {
            component_derivatives(component, eta)
        })),
    }
}

/// Stable complement `1 - mu(eta)` for a Bernoulli inverse link, evaluated
/// directly from `eta` rather than as `1.0 - mu`.
///
/// The forward `mu` rounds to exactly `1.0` in f64 far inside the tail — cloglog
/// at `eta ≈ 3.62`, probit at `eta ≈ 8.29` — after which the naive `1.0 - mu` is
/// a hard zero even though the true complement is a representable quantity down
/// to `~1e-300`. Both the Bernoulli variance `mu(1-mu)` and the working residual
/// `y - mu` depend on that complement, so recovering it exactly is what lets a
/// saturating cloglog/probit row proceed instead of being refused. This mirrors
/// the tail-complement already carried on the canonical logit path.
///
/// Each Bernoulli link has a cancellation-free form for `1 - mu`; the identity,
/// square-root and reciprocal links return `1.0 - mu`. The complement is
/// clamped into `[0, 1]` only against round-off just past the boundary.
pub fn inverse_link_complement_for_inverse_link(
    link: &InverseLink,
    eta: f64,
    mu: f64,
) -> f64 {
    let raw = match link {
        // Relative risk: `1 − e^η` keeps its digits as `η → 0⁻`.
        InverseLink::Standard(StandardLink::Log) => -eta.exp_m1(),
        InverseLink::Standard(link) => standard_component(*link)
            .map_or(1.0 - mu, |component| component_complement(component, eta)),
        InverseLink::Sas(state) => sas_link_complement(eta, state.epsilon, state.log_delta, mu),
        InverseLink::BetaLogistic(state) => {
            beta_logistic_link_complement(eta, state.log_delta, state.epsilon)
        }
        // `Σπ_j(1 − μ_j)`: a mixture whose components all saturate keeps the sum of
        // their tails. The rounding of `Σπ_j = 1` is larger than such a tail.
        InverseLink::Mixture(state) => {
            let [complement] = mixture_sum(state, |component| [component_complement(component, eta)]);
            complement
        }
        // The latent-cloglog mean is `1 − S(eta, σ_L)` with the lognormal-Laplace
        // survival `S(m, σ) = E[exp(−exp η)]`, `η ~ N(m, σ²)`
        // (`latent_cloglog_jet5` forms it as `−expm1(ln S)`). Its complement is
        // `S` itself, read from the same log-space survival surface, so it keeps
        // its digits where the mean rounds to one.
        InverseLink::LatentCLogLog(state) => {
            if eta.is_nan() {
                f64::NAN
            } else {
                crate::quadrature::survival_posterior_mean(
                    latent_cloglog_quadctx(),
                    eta,
                    state.latent_sd,
                )
            }
        }
    };
    if raw.is_nan() {
        raw
    } else {
        raw.clamp(0.0, 1.0)
    }
}

/// Cancellation-free `1 - mu(eta)` for the beta-logistic inverse link.
pub(crate) fn beta_logistic_link_complement(eta: f64, log_shape_center: f64, epsilon: f64) -> f64 {
    let (a, b) = beta_logistic_shapes(log_shape_center, epsilon);
    let (x, _) = beta_logistic_latent_argument(eta, a, b);
    beta_logistic_latent_probabilities(x, a, b)[1]
}

/// Cancellation-free `1 - mu` for the SAS inverse link. `mu = Phi(z)` with
/// `z = sinh(smooth_bound(delta*asinh(eta) + epsilon, the latent domain))`, so the exact
/// complement is `Phi(-z)`, mirroring the forward map.
/// `Phi(-z)` keeps the tiny upper-tail mass that `1 - Phi(z)` cancels; it
/// underflows to `0` only once the row is genuinely fully saturated (`z` at the
/// latent domain's sinh scale), which is the correct value there. `Phi(-z)` is
/// always in `[0, 1]`, so no clamp is needed.
///
/// The latent `asinh(eta)` is taken through the overflow-free [`asinh_jet6`]
/// value, exactly as the forward map does, NOT the raw `f64::asinh`.
/// The library `asinh` forms `x·x` internally, which overflows to `±∞` for
/// `|eta| > 1.34e154` even though `asinh(±f64::MAX) ≈ ±710` is finite and well
/// inside range. With a compressing `delta < 1` the true latent `delta·asinh`
/// then stays in the map's identity interior (finite, unsaturated `mu`), so an
/// overflowing complement would saturate to `±B` and return `Phi(∓sinh B) ∈
/// {0,1}` — disagreeing with the forward `1 - mu` by up to ~0.15 and poisoning
/// any `log(1 - mu)` tail term at extreme eta (#2389).
#[inline]
pub(crate) fn sas_link_complement(eta: f64, epsilon: f64, log_delta: f64, mu: f64) -> f64 {
    match sas_latent_probit_argument(eta, epsilon, log_delta) {
        Ok((z, _)) => normal_cdf(-z),
        Err(_) => 1.0 - mu,
    }
}

/// The SAS link's latent probit argument `z` and its first `eta` derivative.
///
/// `mu = Phi(z)` with `z = sinh(smooth_bound(delta·asinh(eta) + epsilon,
/// the latent domain)`, exactly as [`sas_inverse_link_jet`] evaluates it — this
/// returns the *pre-probit* pair instead of applying `Phi`.
///
/// A consumer that needs `ln mu` or `ln(1 - mu)` must have this pair, not `mu`:
/// past `z ≈ -38` the mean underflows to exactly `0.0` and past `z ≈ +8.3` the
/// complement does, so `mu.ln()` / `(1 - mu).ln()` are `-inf` on a row whose
/// true log-probability is a perfectly ordinary finite number (`ln Phi(-59.45)
/// = -1774.6`). Evaluating `ln Phi(±z)` from `z` keeps the whole saturating
/// band representable, which is what the standard probit link already does
/// through `signed_probit_logcdf_and_mills_ratio` and what SAS — the *same*
/// probit CDF, reparameterized — had no route to.
///
/// The derivative is the chain factor `dz/deta`; a consumer converts a
/// `d/dz` score into a `d/deta` score by multiplying by it. Inside the
/// `smooth_bound` saturation band `dz/deta` is exactly `0`, which is the
/// correct value: `mu` is genuinely constant in `eta` there.
///
/// At `epsilon = 0, delta = 1` this returns `(eta, 1.0)` bitwise, so a SAS link
/// at its identity parameters and the standard probit link produce the *same*
/// geometry rather than two numerically different ones.
pub(crate) fn sas_latent_probit_argument(
    eta: f64,
    epsilon: f64,
    log_delta: f64,
) -> Result<(f64, f64), EstimationError> {
    let eta = finite_inverse_link_eta("SAS inverse link", eta)?;
    let delta = sas_delta_from_raw_log_delta(log_delta);
    // The identity parameters are exact: the bound map fixes 0 and exp(0) = 1 (#2469).
    if epsilon == 0.0 && delta == 1.0 {
        return Ok((eta, 1.0));
    }
    let asinh = asinh_jet6(eta);
    let u_raw = delta * asinh.value + epsilon;
    let sb = smooth_bound_jet(u_raw, sas_latent_domain_bound());
    let u = sb.g;
    let c = u.cosh();
    let r1 = delta * asinh.d1;
    let u1 = sb.d1 * r1;
    Ok((u.sinh(), c * u1))
}

/// `Σ_j π_j·f(component_j)`: a mixture is linear in its components, and its weights
/// do not depend on `η`.
fn mixture_sum<const N: usize>(
    state: &MixtureLinkState,
    f: impl Fn(LinkComponent) -> [f64; N],
) -> [f64; N] {
    let mut total = [0.0; N];
    for (&component, &weight) in state.components.iter().zip(state.pi.iter()) {
        for (sum, value) in total.iter_mut().zip(f(component)) {
            *sum += weight * value;
        }
    }
    total
}

/// Fourth derivative of the inverse-link CDF, the third derivative of its density.
pub fn inverse_link_pdfthird_derivative_for_inverse_link(
    link: &InverseLink,
    eta: f64,
) -> Result<f64, EstimationError> {
    inverse_link_derivatives::<4>(link, eta).map(|derivatives| derivatives[3])
}

/// Fifth derivative of the inverse-link CDF (= fourth derivative of the PDF).
///
/// Extends `inverse_link_pdfthird_derivative_for_inverse_link` by one order.
/// Used for the outer REML Hessian Q[v_k, v_l] term in survival models,
/// specifically the `m1 * u_{abcd}` Arbogast contribution.
/// Standard-log inputs obey the same solver domain as every lower-order seam.
pub fn inverse_link_pdffourth_derivative_for_inverse_link(
    link: &InverseLink,
    eta: f64,
) -> Result<f64, EstimationError> {
    inverse_link_derivatives::<5>(link, eta).map(|derivatives| derivatives[4])
}

/// θ-partials of the inverse-link density's third derivative `f‴ = ∂⁴μ/∂η⁴`,
/// the quantity [`inverse_link_pdfthird_derivative_for_inverse_link`] returns,
/// one per free shape parameter in [`LinkParamPartials`] order: `(ε, log δ)` for
/// SAS and Beta-Logistic, the free logits for a mixture. `None` for a link with
/// no shape parameters. The jet partials stop at `f″`; a survival row program
/// needs this one order further for the mixed information drift of a shape axis
/// (#2904).
pub fn inverse_link_pdfthird_derivative_param_partials(
    link: &InverseLink,
    eta: f64,
) -> Result<Option<Vec<f64>>, EstimationError> {
    match link {
        InverseLink::Standard(_) | InverseLink::LatentCLogLog(_) => Ok(None),
        InverseLink::Sas(state) => Ok(Some(
            sas_inverse_link_pdfthird_derivative_param_partials(eta, state.epsilon, state.log_delta)?
                .to_vec(),
        )),
        InverseLink::BetaLogistic(state) => {
            let [.., fourth] =
                beta_logistic_shape_towers(eta, state.log_delta, state.epsilon);
            Ok(Some(fourth.g.to_vec()))
        }
        InverseLink::Mixture(state) => {
            // `f‴ = Σ_j π_j f_j‴` with softmax weights, so a free logit moves it as
            // `∂f‴/∂ρ_j = π_j (f_j‴ − f‴)`, the rule the jet partials use.
            let k = state.components.len().min(state.pi.len());
            let component_third: Vec<f64> = state.components[..k]
                .iter()
                .map(|&component| component_derivatives::<4>(component, eta)[3])
                .collect();
            let mixed_third: f64 = component_third
                .iter()
                .zip(state.pi.iter())
                .map(|(&third, &weight)| weight * third)
                .sum();
            Ok(Some(
                (0..k.saturating_sub(1))
                    .map(|j| state.pi[j] * (component_third[j] - mixed_third))
                    .collect(),
            ))
        }
    }
}

/// The Royston-Parmar survival `S(η) = exp(−e^η)`, the complement of cloglog, for
/// every finite `η`.
fn royston_parmar_inverse_link_jet(eta: f64) -> Result<InverseLinkJet, EstimationError> {
    let eta = finite_inverse_link_eta("Royston-Parmar survival inverse link", eta)?;
    let [d1, d2, d3] =
        component_derivatives(LinkComponent::CLogLog, eta).map(|value| canonicalzero(-value));
    Ok(InverseLinkJet {
        mu: component_complement(LinkComponent::CLogLog, eta),
        d1,
        d2,
        d3,
    })
}

/// Exact-public log inverse-link jet: `mu = d1 = d2 = d3 = exp(η)` with no
/// solver-domain restriction. The solver-internal sibling evaluates the same
/// exact expression only on `LOG_LINK_SOLVER_ETA_MIN` through
/// `LOG_LINK_SOLVER_ETA_MAX` and returns a typed refusal outside it; see issue
/// #963. Every derivative of `exp` is `exp`, so all four jet slots carry the
/// same value — finite wherever representable, `0.0` on underflow, and `+∞` on
/// overflow.
#[inline]
fn log_inverse_link_jet_exact(eta: f64) -> InverseLinkJet {
    let e = eta.exp();
    InverseLinkJet {
        mu: e,
        d1: e,
        d2: e,
        d3: e,
    }
}

/// EXACT public inverse-link jet for response-scale prediction outputs.
///
/// Identical to the family's standard inverse-link jet for every link EXCEPT the
/// standard `Log` link, where it accepts every IEEE input while the shared
/// solver derivative seam accepts only its declared domain. For example,
/// `eta = 705` remains a valid public prediction (`exp(705) ≈ 1.5e306`) but is
/// a typed solver-domain refusal. Public predictions
/// (`ResolvedFamilyStrategy::inverse_link_jet`/`inverse_link_array`, the predict mean +
/// delta-method SE path) therefore route here. Within the inclusive solver
/// domain the two paths are byte-identical because both evaluate bare
/// `exp(eta)` (issue #963).
pub fn inverse_link_jet_for_family_public(
    spec: &LikelihoodSpec,
    eta: f64,
) -> Result<InverseLinkJet, EstimationError> {
    if matches!(spec.response, ResponseFamily::RoystonParmar) {
        return royston_parmar_inverse_link_jet(eta);
    }
    if let InverseLink::Standard(StandardLink::Log) = spec.link {
        return Ok(log_inverse_link_jet_exact(eta));
    }
    spec.link.jet(eta)
}

#[inline]
pub fn mixture_inverse_link_jet(state: &MixtureLinkState, eta: f64) -> InverseLinkJet {
    let [mu] = mixture_sum(state, |component| [component_mean(component, eta)]);
    let [d1, d2, d3] = mixture_sum(state, |component| component_derivatives(component, eta));
    InverseLinkJet { mu, d1, d2, d3 }
}

/// Computes mixture jet and exact partial derivatives wrt free softmax logits.
///
/// Uses identities:
///   d mu     / d rho_j = pi_j (mu_j     - mu)
///   d mu'    / d rho_j = pi_j (mu_j'    - mu')
///   d mu''   / d rho_j = pi_j (mu_j''   - mu'')
///   d mu'''  / d rho_j = pi_j (mu_j'''  - mu''')
pub(crate) fn mixture_inverse_link_jetwith_rho_partials(
    state: &MixtureLinkState,
    eta: f64,
) -> MixtureJetWithRhoPartials {
    let k = state.components.len().min(state.pi.len());
    let m = k.saturating_sub(1);
    let mut djet_drho = vec![
        InverseLinkJet {
            mu: 0.0,
            d1: 0.0,
            d2: 0.0,
            d3: 0.0,
        };
        m
    ];
    let jet = mixture_inverse_link_jetwith_rho_partials_into(state, eta, &mut djet_drho);
    // If `g_j = pi_j (f_j - f_mix)`, differentiating once more gives
    //
    //   H_jk = (1[j=k] - pi_k) g_j - pi_j g_k.
    //
    // This form reuses the first derivatives already in `djet_drho`, avoids
    // dividing by a possibly tiny mixture weight, and is algebraically
    // symmetric even though floating-point evaluation visits `(j,k)` in one
    // direction. Fill one triangle and mirror it bit-for-bit so downstream PSD
    // certification receives an exactly symmetric matrix.
    let mut d2mu_drho2 = Array2::<f64>::zeros((m, m));
    let mut d2d1_drho2 = Array2::<f64>::zeros((m, m));
    for j in 0..m {
        for k in j..m {
            let diagonal = if j == k { 1.0 } else { 0.0 };
            let mu = (diagonal - state.pi[k]) * djet_drho[j].mu
                - state.pi[j] * djet_drho[k].mu;
            let d1 = (diagonal - state.pi[k]) * djet_drho[j].d1
                - state.pi[j] * djet_drho[k].d1;
            d2mu_drho2[[j, k]] = mu;
            d2mu_drho2[[k, j]] = mu;
            d2d1_drho2[[j, k]] = d1;
            d2d1_drho2[[k, j]] = d1;
        }
    }
    MixtureJetWithRhoPartials {
        jet,
        djet_drho,
        d2mu_drho2,
        d2d1_drho2,
    }
}

/// Computes mixture jet and writes exact rho partial jets into `out` (length >= K-1).
/// This avoids heap allocation in hot loops.
pub fn mixture_inverse_link_jetwith_rho_partials_into(
    state: &MixtureLinkState,
    eta: f64,
    out: &mut [InverseLinkJet],
) -> InverseLinkJet {
    let k = state.components.len().min(state.pi.len());
    let m = k.saturating_sub(1);
    assert!(
        out.len() >= m,
        "rho-partial output buffer too small: got {}, need {}",
        out.len(),
        m
    );
    let mut mixed = InverseLinkJet {
        mu: 0.0,
        d1: 0.0,
        d2: 0.0,
        d3: 0.0,
    };
    for i in 0..k {
        let jet_i = component_inverse_link_jet(state.components[i], eta);
        let w = state.pi[i];
        mixed.mu += w * jet_i.mu;
        mixed.d1 += w * jet_i.d1;
        mixed.d2 += w * jet_i.d2;
        mixed.d3 += w * jet_i.d3;
        // Cache the first K-1 component jets directly in the output buffer so
        // we don't recompute them in the partial loop.
        if i < m {
            out[i] = jet_i;
        }
    }
    for j in 0..m {
        let pi_j = state.pi[j];
        let cj = out[j];
        out[j] = InverseLinkJet {
            mu: pi_j * (cj.mu - mixed.mu),
            d1: pi_j * (cj.d1 - mixed.d1),
            d2: pi_j * (cj.d2 - mixed.d2),
            d3: pi_j * (cj.d3 - mixed.d3),
        };
    }
    mixed
}

#[derive(Clone, Copy)]
struct LogisticU {
    u: f64,
    one_minus_u: f64,
    ln_u: f64,
    ln_one_minus_u: f64,
    du: f64,
}

#[inline]
fn logistic_uwith_derivatives(eta: f64) -> LogisticU {
    let ln_u = -gam_math::special::softplus(-eta);
    let ln_one_minus_u = -gam_math::special::softplus(eta);
    let u = ln_u.exp();
    let one_minus_u = ln_one_minus_u.exp();
    let du = (ln_u + ln_one_minus_u).exp();
    LogisticU {
        u,
        one_minus_u,
        ln_u,
        ln_one_minus_u,
        du,
    }
}

/// The changes of `ln u` and `ln(1 − u)`, `u = logistic(x)`, over a step from `x`.
fn logistic_log_changes(x: f64, u: f64, one_minus_u: f64, step: f64) -> (f64, f64) {
    // `softplus(c) − softplus(c + step)`, with `slope = logistic(c)`.
    let softplus_drop = |c: f64, slope: f64, step: f64| {
        if step.abs() < 1.0 {
            -(slope * step.exp_m1()).ln_1p()
        } else {
            gam_math::special::softplus(c) - gam_math::special::softplus(c + step)
        }
    };
    (softplus_drop(-x, one_minus_u, -step), softplus_drop(x, u, step))
}

/// The tail of the latent kernel `K(x) = I_{logistic(x)}(a, b)` on the side of `x`
/// away from the mode, relative to the density at `x`, with its shape partials.
///
/// Returns whether that is the upper tail `1 − K`, and `∫₀^∞ rʲ·qᵏ·e^{a·r + b·q} dy`
/// for `(j, k)` in the order `(0,0), (1,0), (0,1), (2,0), (1,1), (0,2)`, where `r`
/// and `q` are the changes of `ln u` and `ln(1 − u)` over a step `y` outward from
/// `x`. The tail is `K′(x)` times the first of them, and the others are its partials
/// in `a` and `b`. `r` and `q` each keep one sign, so no sum cancels, at any shapes
/// and in any tail. The continued fraction for `I_u(a, b)` needs `O(√(a + b))` steps
/// near the mode instead.
///
/// `y = w·e^{t − e^{−t}}`, with `w` the decay length at `x`, makes the integrand fall
/// off doubly exponentially at zero and resolves every scale of a skewed tail.
fn beta_logistic_latent_tail<const N: usize>(x: f64, a: f64, b: f64) -> (bool, [f64; N]) {
    /// `e^{−40}` is below the rounding of the sum.
    const NEGLIGIBLE_LOG_MASS: f64 = -40.0;
    /// `e^{t − e^{−t}}·(1 + e^{−t})` is `3e-18` here.
    const LOWEST_NODE: f64 = -3.7;
    let upper = x > (a / b).ln();
    if x.is_infinite() {
        return (upper, [0.0; N]);
    }
    let outward = if upper { 1.0 } else { -1.0 };
    let LogisticU { u, one_minus_u, du, .. } = logistic_uwith_derivatives(x);
    let changes = |y: f64| logistic_log_changes(x, u, one_minus_u, outward * y);
    let log_mass = |(r, q): (f64, f64)| a * r + b * q;
    let width = (a * one_minus_u - b * u)
        .abs()
        .max(((a + b) * du).sqrt())
        .recip();
    let mut reach = width;
    while log_mass(changes(reach)) > NEGLIGIBLE_LOG_MASS {
        reach *= 2.0;
    }
    let moments =
        crate::quadrature::settled_trapezoid(LOWEST_NODE, (reach / width).ln(), |t: f64| {
            let shrink = (-t).exp();
            let y = width * (t - shrink).exp();
            let (r, q) = changes(y);
            let mass = log_mass((r, q)).exp() * y * (1.0 + shrink);
            let powers = [1.0, r, q, r * r, r * q, q * q];
            std::array::from_fn(|k| mass * powers[k])
        });
    (upper, moments)
}

/// `[K, 1 − K]` of the latent kernel. The tail away from the mode is formed and the
/// other is its complement, so neither loses its digits where it is small.
fn beta_logistic_latent_probabilities(x: f64, a: f64, b: f64) -> [f64; 2] {
    let (upper, [mass]) = beta_logistic_latent_tail(x, a, b);
    let tail = beta_logistic_log_d1(a, b, x).exp() * mass;
    if upper { [1.0 - tail, tail] } else { [tail, 1.0 - tail] }
}

/// `(ln K, ln(1 − K), ln K′)` of the latent kernel, without forming `K`, so none
/// saturates when `u` rounds to `1.0` (x > 36.7) or when a tail probability leaves
/// `f64` (#2902 row 34).
pub(crate) fn beta_logistic_latent_log_probabilities(x: f64, a: f64, b: f64) -> (f64, f64, f64) {
    let log_d1 = beta_logistic_log_d1(a, b, x);
    let (upper, [mass]) = beta_logistic_latent_tail(x, a, b);
    let log_tail = log_d1 + mass.ln();
    let log_rest = gam_math::special::log_abs_one_minus_exp(log_tail);
    if upper { (log_rest, log_tail, log_d1) } else { (log_tail, log_rest, log_d1) }
}

/// `(ln μ, ln(1 − μ), ln μ′)` of the beta-logistic inverse link at a link state:
/// [`beta_logistic_latent_log_probabilities`] at the standardized latent argument,
/// with `ln μ′ = ln s + ln K′`.
pub(crate) fn beta_logistic_binomial_log_probabilities(
    eta: f64,
    log_shape_center: f64,
    epsilon: f64,
) -> (f64, f64, f64) {
    let (a, b) = beta_logistic_shapes(log_shape_center, epsilon);
    let (x, s) = beta_logistic_latent_argument(eta, a, b);
    let (log_mu, log_one_minus_mu, log_latent_d1) = beta_logistic_latent_log_probabilities(x, a, b);
    (log_mu, log_one_minus_mu, s.ln() + log_latent_d1)
}

/// `ln K′(x) = a·ln u + b·ln(1 − u) − ln B(a, b)`. Those three are of the size of the
/// shapes and their sum is not, so it is formed from the mode `ln(a/b)`, where `u` is
/// `p = a/(a + b)`: `a·ln(u/p) + b·ln((1 − u)/(1 − p)) + g(a) + g(b) − g(a + b)`, with
/// `g` the Stirling gap.
fn beta_logistic_log_d1(a: f64, b: f64, x: f64) -> f64 {
    use gam_math::special::stirling_gap;
    let (c, mode) = (a + b, (a / b).ln());
    let (r, q) = logistic_log_changes(mode, a / c, b / c, x - mode);
    a * r + b * q + stirling_gap(a) + stirling_gap(b) - stirling_gap(c)
}

/// The beta shapes `a = exp(log_shape_center − epsilon)` and
/// `b = exp(log_shape_center + epsilon)`, the exact exponential.
///
/// No bound: the standardization below removes the scale gauge a bound on the
/// shapes used to hold in place (#2902 row 34).
#[inline]
fn beta_logistic_shapes(log_shape_center: f64, epsilon: f64) -> (f64, f64) {
    ((log_shape_center - epsilon).exp(), (log_shape_center + epsilon).exp())
}

/// The standardization that holds the beta-logistic link at logit's location and
/// scale (#2902 row 34).
///
/// The link is the CDF of `Z = logit(U)`, `U ~ Beta(a, b)`, read through an affine
/// map of `η`: `μ(η) = K(x)` with `K(x) = I_{logistic(x)}(a, b)`, `x = E Z + s·η`,
/// `E Z = ψ(a) − ψ(b)` and `s = √((ψ₁(a) + ψ₁(b))/(2ψ₁(1)))`. `2ψ₁(1) = π²/3` is
/// logit's own variance, so `s = sd Z·√3/π` and `x` keeps logit's location and
/// scale whatever the shapes.
///
/// Unstandardized, the shapes and `β` both carry the scale of `η`. A flatter link
/// lets `β` grow while the observed information collapses, and LAML's `½ log|H|`
/// lowers the criterion along that shared direction although the fit worsens. On
/// the #2685 fixture with the old shape bound lifted, the criterion
/// fell by 3.04 while the deviance rose by 0.82. Max η went from 12.8 to 438.4, and
/// Δ log|H| = −14.35 against 4·ln(438.4/12.8) = 14.13. Standardized, `(ε, log δ)`
/// move only skew and tails.
///
/// At `a = b = 1`, both polygamma pairs are evaluated at one argument, so `E Z`
/// is exactly `0.0` and `s` exactly `1.0`. The standardization is inert there, and
/// the link is the latent kernel itself.
///
/// Returns `(x, s)`.
#[inline]
fn beta_logistic_latent_argument(eta: f64, a: f64, b: f64) -> (f64, f64) {
    let scale = ((trigamma(a) + trigamma(b)) / (2.0 * trigamma(1.0))).sqrt();
    (digamma(a) - digamma(b) + scale * eta, scale)
}

/// `K⁽ᵏ⁾/K′`, `k = 1..=6`, of the latent kernel `K(x) = I_{logistic(x)}(a, b)`, the CDF of
/// `Z = logit(U)`, `U ~ Beta(a, b)`.
///
/// `log K′ = a·log u + b·log(1−u) + const` has x-derivatives `L₁ = a(1−u) − b·u`
/// and `L_{k+1} = −(a+b)·u⁽ᵏ⁾`, so `K⁽ⁿ⁺¹⁾ = K′·Y_n(L₁..L_n)` with the complete
/// Bell polynomials `Y_n`.
fn beta_logistic_density_ratios(x: f64, a: f64, b: f64) -> [f64; 6] {
    let logistic = logistic_uwith_derivatives(x);
    let c = a + b;
    let one_minus_2u = logistic.one_minus_u - logistic.u;
    let u1 = logistic.du;
    let u2 = u1 * one_minus_2u;
    let u3 = u2 * one_minus_2u - 2.0 * u1 * u1;
    let u4 = u3 * one_minus_2u - 6.0 * u1 * u2;
    let l1 = a * logistic.one_minus_u - b * logistic.u;
    let (l2, l3, l4, l5) = (-c * u1, -c * u2, -c * u3, -c * u4);
    let l1_2 = l1 * l1;
    [
        1.0,
        l1,
        l1_2 + l2,
        l1_2 * l1 + 3.0 * l1 * l2 + l3,
        l1_2 * l1_2 + 6.0 * l1_2 * l2 + 4.0 * l1 * l3 + 3.0 * l2 * l2 + l4,
        l1_2 * l1_2 * l1
            + 10.0 * l1_2 * l1 * l2
            + 15.0 * l1 * l2 * l2
            + 10.0 * l1_2 * l3
            + 10.0 * l2 * l3
            + 5.0 * l1 * l4
            + l5,
    ]
}

/// The log-probability jet of the beta-logistic link. In a far tail `K′` and the tail
/// underflow together; their ratio, formed from the logarithms, does not.
fn beta_logistic_log_jet6(
    eta: f64,
    log_shape_center: f64,
    epsilon: f64,
    side: BernoulliSide,
) -> [f64; 6] {
    let (a, b) = beta_logistic_shapes(log_shape_center, epsilon);
    let (x, scale) = beta_logistic_latent_argument(eta, a, b);
    let (log_mu, log_complement, log_d1) = beta_logistic_latent_log_probabilities(x, a, b);
    let ratio = match side {
        BernoulliSide::Success => (log_d1 - log_mu).exp(),
        BernoulliSide::Failure => -(log_d1 - log_complement).exp(),
    };
    let series = density_ratio_series6(ratio, beta_logistic_density_ratios(x, a, b));
    let mut power = 1.0;
    log_of_normalized_series6(series).map(|derivative| {
        power *= scale;
        power * derivative
    })
}

/// `dᵏμ/dηᵏ = sᵏ·K⁽ᵏ⁾(x)`, `k = 1..=6`, with `x = E Z + s·η` (see
/// [`beta_logistic_latent_argument`]).
fn beta_logistic_inverse_link_derivatives(
    eta: f64,
    log_shape_center: f64,
    epsilon: f64,
) -> [f64; 6] {
    let (a, b) = beta_logistic_shapes(log_shape_center, epsilon);
    let (x, scale) = beta_logistic_latent_argument(eta, a, b);
    let d1 = beta_logistic_log_d1(a, b, x).exp();
    let mut power = 1.0;
    beta_logistic_density_ratios(x, a, b).map(|ratio| {
        power *= scale;
        d1 * ratio * power
    })
}

/// Beta-logistic inverse-link jet, `μ = K(x)`.
pub fn beta_logistic_inverse_link_jet(
    eta: f64,
    log_shape_center: f64,
    epsilon: f64,
) -> InverseLinkJet {
    let (a, b) = beta_logistic_shapes(log_shape_center, epsilon);
    let (x, _) = beta_logistic_latent_argument(eta, a, b);
    let [d1, d2, d3, ..] = beta_logistic_inverse_link_derivatives(eta, log_shape_center, epsilon);
    InverseLinkJet {
        mu: beta_logistic_latent_probabilities(x, a, b)[0],
        d1,
        d2,
        d3,
    }
}

/// `μ` and its first four `η`-derivatives, each with its first and second partials in
/// `(epsilon, log_shape_center)`.
///
/// `μ = K(x; a, b)` with `x = E Z + s·η` (see [`beta_logistic_latent_argument`]), so
/// `dᵏμ/dηᵏ = sᵏ·K⁽ᵏ⁾(x)`, and `K⁽ᵏ⁾` is `K′` times a polynomial in
/// `a(1 − u) − b·u` and the derivatives of `u` (see
/// [`beta_logistic_density_ratios`]).
fn beta_logistic_shape_towers(eta: f64, log_shape_center: f64, epsilon: f64) -> [Tower2<2>; 5] {
    let negated = |tower: Tower2<2>| tower.scale(-1.0);
    let epsilon = Tower2::variable(epsilon, 0);
    let center = Tower2::variable(log_shape_center, 1);
    let a = (center + negated(epsilon)).exp();
    let b = (center + epsilon).exp();
    let c = a + b;
    // Entry `k` of `[lnΓ, ψ, ψ₁, ψ₂, ψ₃]` at a shape.
    let gamma = |shape: Tower2<2>| {
        let [psi, psi1, psi2, psi3, _] = gam_math::special::polygamma_stack(shape.v, 4);
        let stack = [statrs::function::gamma::ln_gamma(shape.v), psi, psi1, psi2, psi3];
        move |k: usize| shape.compose_unary([stack[k], stack[k + 1], stack[k + 2]])
    };
    let (gamma_a, gamma_b) = (gamma(a), gamma(b));
    let minus_log_beta = gamma(c)(0) + negated(gamma_a(0) + gamma_b(0));
    let scale = ((gamma_a(2) + gamma_b(2)) * (0.5 / trigamma(1.0))).sqrt();
    let latent = gamma_a(1) + negated(gamma_b(1)) + scale * eta;

    let LogisticU { u, one_minus_u, ln_u, ln_one_minus_u, du: u1 } =
        logistic_uwith_derivatives(latent.v);
    let one_minus_2u = one_minus_u - u;
    let u2 = u1 * one_minus_2u;
    let u3 = u2 * one_minus_2u - 2.0 * u1 * u1;
    let u4 = u3 * one_minus_2u - 6.0 * u1 * u2;
    let of_latent = |stack: [f64; 3]| latent.compose_unary(stack);
    let log_d1 = beta_logistic_log_d1(a.v, b.v, latent.v);
    let exp_from = |mut log_density: Tower2<2>| {
        log_density.v = log_d1;
        log_density.exp()
    };
    let density = exp_from(
        a * of_latent([ln_u, one_minus_u, -u1])
            + b * of_latent([ln_one_minus_u, -u, -u1])
            + minus_log_beta,
    );
    let slope = a * of_latent([one_minus_u, -u1, -u2]) + negated(b * of_latent([u, u1, u2]));
    let slope_squared = slope * slope;
    let curvature = c * of_latent([u1, u2, u3]);
    let third = c * of_latent([u2, u3, u4]);

    // `K` at a fixed `x`, then the motion of `x`.
    let fixed_density = exp_from(a * ln_u + b * ln_one_minus_u + minus_log_beta);
    let (upper, [mass, by_a, by_b, by_aa, by_ab, by_bb]) =
        beta_logistic_latent_tail(latent.v, a.v, b.v);
    let mut tail = Tower2::constant(mass);
    for i in 0..2 {
        tail.g[i] = by_a * a.g[i] + by_b * b.g[i];
        for j in 0..2 {
            tail.h[i][j] = by_a * a.h[i][j]
                + by_b * b.h[i][j]
                + by_aa * a.g[i] * a.g[j]
                + by_ab * (a.g[i] * b.g[j] + b.g[i] * a.g[j])
                + by_bb * b.g[i] * b.g[j];
        }
    }
    tail = fixed_density * tail;
    let mut mean = if upper { negated(tail) + 1.0 } else { tail };
    for i in 0..2 {
        mean.g[i] += density.v * latent.g[i];
        for j in i..2 {
            mean.h[i][j] += fixed_density.g[i] * latent.g[j]
                + density.g[j] * latent.g[i]
                + density.v * latent.h[i][j];
            mean.h[j][i] = mean.h[i][j];
        }
    }
    let scale_squared = scale * scale;
    [
        mean,
        scale * density,
        scale_squared * (density * slope),
        scale_squared * scale * (density * (slope_squared + negated(curvature))),
        scale_squared
            * scale_squared
            * (density * (slope * (slope_squared + curvature * -3.0) + negated(third))),
    ]
}

/// Beta-logistic inverse-link jet with its exact parameter partials.
pub fn beta_logistic_inverse_link_jetwith_param_partials(
    eta: f64,
    log_shape_center: f64,
    epsilon: f64,
) -> SasJetWithParamPartials {
    let [mu, d1, d2, d3, _] = beta_logistic_shape_towers(eta, log_shape_center, epsilon);
    let partial = |axis: usize| InverseLinkJet {
        mu: mu.g[axis],
        d1: d1.g[axis],
        d2: d2.g[axis],
        d3: d3.g[axis],
    };
    SasJetWithParamPartials {
        jet: InverseLinkJet {
            mu: mu.v,
            d1: d1.v,
            d2: d2.v,
            d3: d3.v,
        },
        djet_depsilon: partial(0),
        djet_dlog_delta: partial(1),
        d2mu_dparams2: ndarray::arr2(&mu.h),
        d2d1_dparams2: ndarray::arr2(&d1.h),
    }
}

/// Derivatives `1..=N ≤ 6` of a composition `f(h(η))` from the outer derivatives
/// `outer[k-1] = f⁽ᵏ⁾(h(η))` and the inner derivatives `inner[j-1] = h⁽ʲ⁾(η)`
/// (Faà di Bruno): `(f∘h)⁽ⁿ⁾ = Σ_k f⁽ᵏ⁾·B_{n,k}`, with the partial Bell polynomials
/// from `B_{n,k} = Σ_j C(n−1, j−1)·h⁽ʲ⁾·B_{n−j,k−1}`.
fn compose_derivatives<const N: usize>(outer: [f64; N], inner: [f64; N]) -> [f64; N] {
    const BINOMIAL: [[f64; 5]; 6] = [
        [1.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 0.0, 0.0, 0.0],
        [1.0, 2.0, 1.0, 0.0, 0.0],
        [1.0, 3.0, 3.0, 1.0, 0.0],
        [1.0, 4.0, 6.0, 4.0, 1.0],
        [1.0, 5.0, 10.0, 10.0, 5.0],
    ];
    // `bell[n-1] = B_{n,k}`.
    let mut bell = inner;
    let mut out = [0.0_f64; N];
    for k in 1..=N {
        for n in k..=N {
            out[n - 1] += outer[k - 1] * bell[n - 1];
        }
        let mut next = [0.0_f64; N];
        for n in k + 1..=N {
            for j in 1..=n - k {
                next[n - 1] += BINOMIAL[n - 1][j - 1] * inner[j - 1] * bell[n - j - 1];
            }
        }
        bell = next;
    }
    out
}

/// The sinh-arcsinh link as `μ(η) = F(r(η))`, to `N ≤ 6` orders:
///
/// ```text
///   r = δ·asinh(η) + ε,   F(r) = Φ(sinh(g(r))),   δ = exp(g_δ(log_delta)),
/// ```
///
/// `g` and `g_δ` the interior-exact bounded maps of [`smooth_bound_jet`]. Both
/// parameters enter through `r` alone, and `δ·asinh(η) = r − ε`, so every
/// parameter derivative of `μ` is again a function of `r`: it has the same
/// η-chain as `μ` with another outer function. With `κ = g_δ'`, `A = r − ε`:
///
/// ```text
///   μ_ε  = F',    μ_ρ  = κ A F',
///   μ_εε = F'',   μ_ερ = κ A F'',   μ_ρρ = κ² A² F'' + (κ² + κ') A F'.
/// ```
struct SasChain<const N: usize> {
    /// `F(r)`.
    mu: f64,
    /// `F', …, F⁽ᴺ⁾` at `r`.
    outer: [f64; N],
    /// The probit argument `z = sinh(g(r))`.
    z: f64,
    /// `z', …, z⁽ᴺ⁾` at `r`.
    latent: [f64; N],
    /// `r', …, r⁽ᴺ⁾` at `η`.
    inner: [f64; N],
    /// `A = δ·asinh(η)`.
    core: f64,
    log_delta: SmoothBoundJet,
}

impl<const N: usize> SasChain<N> {
    /// Defined for every finite `eta`; a non-finite one returns
    /// [`EstimationError::InverseLinkDomainViolation`].
    fn at(eta: f64, epsilon: f64, log_delta: f64) -> Result<Self, EstimationError> {
        let asinh = asinh_jet6(finite_inverse_link_eta("SAS inverse link", eta)?);
        let log_delta = smooth_bound_jet(log_delta, sas_log_delta_domain_bound());
        let delta = log_delta.g.exp();
        let core = delta * asinh.value;
        let g = smooth_bound_jet(core + epsilon, sas_latent_domain_bound());
        let bounded = [g.d1, g.d2, g.d3, g.d4, g.d5, g.d6];
        let (sinh, cosh) = (g.g.sinh(), g.g.cosh());
        let latent = compose_derivatives(
            std::array::from_fn(|k| if k % 2 == 0 { cosh } else { sinh }),
            std::array::from_fn(|k| bounded[k]),
        );
        let slopes = [asinh.d1, asinh.d2, asinh.d3, asinh.d4, asinh.d5, asinh.d6];
        Ok(Self {
            mu: component_mean(LinkComponent::Probit, sinh),
            outer: compose_derivatives(component_derivatives(LinkComponent::Probit, sinh), latent),
            z: sinh,
            latent,
            inner: std::array::from_fn(|k| delta * slopes[k]),
            core,
            log_delta,
        })
    }

    /// `F⁽ᵏ⁾(r)`, `k ≤ N`.
    fn f(&self, k: usize) -> f64 {
        if k == 0 { self.mu } else { self.outer[k - 1] }
    }

    /// `(A·F⁽ᵖ⁾)⁽ᵏ⁾` in `r`.
    fn core_times(&self, p: usize, k: usize) -> f64 {
        self.core * self.f(p + k) + k as f64 * self.f(p + k - 1)
    }

    /// η-derivatives `1..=M` of the function of `r` whose `k`-th derivative is
    /// `outer(k)`.
    fn along_eta<const M: usize>(&self, outer: impl Fn(usize) -> f64) -> [f64; M] {
        let derivatives: [f64; M] = compose_derivatives(
            std::array::from_fn(|k| outer(k + 1)),
            std::array::from_fn(|k| self.inner[k]),
        );
        derivatives.map(canonicalzero)
    }

    fn jet(&self, outer: impl Fn(usize) -> f64) -> InverseLinkJet {
        let [d1, d2, d3] = self.along_eta(&outer);
        InverseLinkJet {
            mu: outer(0),
            d1,
            d2,
            d3,
        }
    }
}

/// SAS inverse-link jet, [`SasChain`]. At `epsilon = 0, delta = 1` it is the
/// probit jet exactly.
pub fn sas_inverse_link_jet(
    eta: f64,
    epsilon: f64,
    log_delta: f64,
) -> Result<InverseLinkJet, EstimationError> {
    // The identity parameters are exact: the bound map fixes 0 and exp(0) = 1 (#2469).
    if epsilon == 0.0 && sas_delta_from_raw_log_delta(log_delta) == 1.0 {
        let eta = finite_inverse_link_eta("SAS inverse link", eta)?;
        return Ok(component_inverse_link_jet(LinkComponent::Probit, eta));
    }
    let chain = SasChain::<3>::at(eta, epsilon, log_delta)?;
    Ok(chain.jet(|k| chain.f(k)))
}

/// `μ⁽¹⁾..μ⁽ᴺ⁾` of the SAS inverse link.
fn sas_inverse_link_derivatives<const N: usize>(
    eta: f64,
    epsilon: f64,
    log_delta: f64,
) -> Result<[f64; N], EstimationError> {
    if epsilon == 0.0 && sas_delta_from_raw_log_delta(log_delta) == 1.0 {
        let eta = finite_inverse_link_eta("SAS inverse link", eta)?;
        return Ok(component_derivatives(LinkComponent::Probit, eta));
    }
    let chain = SasChain::<N>::at(eta, epsilon, log_delta)?;
    Ok(chain.along_eta(|k| chain.f(k)))
}

/// The log-probability jet of the SAS link: probit's at `z`, taken along `η`.
fn sas_log_jet6(
    eta: f64,
    epsilon: f64,
    log_delta: f64,
    side: BernoulliSide,
) -> Result<[f64; 6], EstimationError> {
    let chain = SasChain::<6>::at(eta, epsilon, log_delta)?;
    let probit = symmetric_log_jet6(SymmetricBernoulliCdf::Normal, chain.z, side);
    let outer = compose_derivatives(probit, chain.latent);
    Ok(chain.along_eta(|k| outer[k - 1]))
}

/// The log-density jet of the SAS link, `log φ(z) + log z′(r) + log r′(η)`: probit's at `z`,
/// taken along `η`, and the slopes of the two maps in between. Its terms are of the size of
/// the result, where those in the logarithm of `μ′, …, μ⁽⁶⁾` are of the size of `z⁵`, and
/// cancel.
fn sas_log_density_jet(
    eta: f64,
    epsilon: f64,
    log_delta: f64,
) -> Result<[f64; 6], EstimationError> {
    let chain = SasChain::<6>::at(eta, epsilon, log_delta)?;
    let [normal, normal_slopes @ ..] = normal_log_density_jet(chain.z);
    let [d1, d2, d3, d4, d5] = normal_slopes;
    let normal_slopes = compose_derivatives([d1, d2, d3, d4, d5, 0.0], chain.latent);
    let [latent, latent_slopes @ ..] = log_slope_jet(chain.latent);
    let [inner, inner_slopes @ ..] = log_slope_jet(chain.inner);
    let outer: [f64; 5] = chain.along_eta(|k| normal_slopes[k - 1] + latent_slopes[k - 1]);
    let [d1, d2, d3, d4, d5] = std::array::from_fn(|k| outer[k] + inner_slopes[k]);
    Ok([normal + latent + inner, d1, d2, d3, d4, d5])
}

/// `(∂f‴/∂ε, ∂f‴/∂log δ)` of the SAS density's third derivative `f‴ = μ⁗`
/// (#2904).
pub(crate) fn sas_inverse_link_pdfthird_derivative_param_partials(
    eta: f64,
    epsilon: f64,
    log_delta: f64,
) -> Result<[f64; 2], EstimationError> {
    let chain = SasChain::<5>::at(eta, epsilon, log_delta)?;
    let [.., epsilon_partial] = chain.along_eta::<4>(|k| chain.f(k + 1));
    let [.., log_delta_partial] =
        chain.along_eta::<4>(|k| chain.log_delta.d1 * chain.core_times(1, k));
    Ok([epsilon_partial, log_delta_partial])
}

/// SAS eta jet plus its first and second derivatives in
/// `(epsilon, raw_log_delta)`, for every finite `eta`.
pub fn sas_inverse_link_jetwith_param_partials(
    eta: f64,
    epsilon: f64,
    log_delta: f64,
) -> Result<SasJetWithParamPartials, EstimationError> {
    let chain = SasChain::<4>::at(eta, epsilon, log_delta)?;
    let kappa = chain.log_delta.d1;
    let kappa_squared = kappa * kappa;
    // `(A²·F'')⁽ᵏ⁾ = A²F⁽ᵏ⁺²⁾ + 2kA·F⁽ᵏ⁺¹⁾ + k(k−1)F⁽ᵏ⁾`.
    let core_squared = |k: usize| {
        chain.core * chain.core_times(2, k) + k as f64 * chain.core_times(1, k)
            - k as f64 * chain.f(k)
    };
    // The outer functions of `μ_εε`, `μ_ερ`, `μ_ρρ`.
    let second = |pair: usize, k: usize| match pair {
        0 => chain.f(k + 2),
        1 => kappa * chain.core_times(2, k),
        _ => {
            kappa_squared * core_squared(k)
                + (kappa_squared + chain.log_delta.d2) * chain.core_times(1, k)
        }
    };
    let mut hessians: [Array2<f64>; 2] = std::array::from_fn(|_| Array2::zeros((2, 2)));
    for (pair, (row, column)) in [(0, 0), (0, 1), (1, 1)].into_iter().enumerate() {
        let [d1] = chain.along_eta(|k| second(pair, k));
        for (hessian, value) in hessians.iter_mut().zip([second(pair, 0), d1]) {
            hessian[[row, column]] = value;
            hessian[[column, row]] = value;
        }
    }
    let [d2mu_dparams2, d2d1_dparams2] = hessians;
    Ok(SasJetWithParamPartials {
        jet: chain.jet(|k| chain.f(k)),
        djet_depsilon: chain.jet(|k| chain.f(k + 1)),
        djet_dlog_delta: chain.jet(|k| kappa * chain.core_times(1, k)),
        d2mu_dparams2,
        d2d1_dparams2,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use gam_problem::{InverseLink, LikelihoodSpec, LinkComponent, MixtureLinkSpec, SasLinkSpec};

    fn sas(epsilon: f64, log_delta: f64) -> InverseLink {
        let spec = SasLinkSpec { initial_epsilon: epsilon, initial_log_delta: log_delta };
        InverseLink::Sas(state_from_sasspec(spec).expect("a SAS state"))
    }

    fn beta_logistic(epsilon: f64, log_shape: f64) -> InverseLink {
        let spec = SasLinkSpec { initial_epsilon: epsilon, initial_log_delta: log_shape };
        InverseLink::BetaLogistic(state_from_beta_logisticspec(spec).expect("a state"))
    }

    fn mixture(components: &[LinkComponent], rho: &[f64]) -> InverseLink {
        let spec = MixtureLinkSpec {
            components: components.to_vec(),
            initial_rho: Array1::from_vec(rho.to_vec()),
        };
        InverseLink::Mixture(state_fromspec(&spec).expect("a mixture state"))
    }

    const COMPONENTS: [LinkComponent; 5] = [
        LinkComponent::Probit,
        LinkComponent::Logit,
        LinkComponent::CLogLog,
        LinkComponent::LogLog,
        LinkComponent::Cauchit,
    ];

    /// Every derivative of every link is the slope of the one below it, through the sixth,
    /// which the exact outer Hessian reads (#3203), and the jet holds the first three. So is
    /// every derivative of the log-density.
    #[test]
    fn each_derivative_of_a_link_is_the_slope_of_the_one_below_it_3203() {
        let latent = gam_problem::types::LatentCLogLogState::new(0.4).expect("valid latent SD");
        let mut links = vec![
            (InverseLink::LatentCLogLog(latent), 1e-4, 6_usize),
            (mixture(&COMPONENTS, &[0.35, -0.45, 0.2, -0.1]), 1e-4, 6),
            (sas(-0.25, 0.35), 1e-4, 6),
            (sas(0.4, -0.3), 1e-4, 5),
            (sas(0.0, 0.0), 1e-4, 5),
            (beta_logistic(0.18, -0.22), 1e-4, 6),
            // Far from the logit's shapes the standardized link bends within a few hundredths.
            (beta_logistic(0.8, -2.5), 1e-5, 5),
            (beta_logistic(-1.0, 3.0), 1e-5, 5),
            (beta_logistic(0.55, 0.6), 1e-5, 5),
        ];
        for link in [
            StandardLink::Log,
            StandardLink::Logit,
            StandardLink::Probit,
            StandardLink::CLogLog,
            StandardLink::LogLog,
            StandardLink::Cauchit,
        ] {
            links.push((InverseLink::Standard(link), 1e-4, 6));
        }
        let mut failures = Vec::new();
        for (link, h, top) in links {
            let ladder = |eta: f64| {
                let mu = link.jet(eta).expect("a jet").mu;
                let [d1, d2, d3, d4, d5, d6] =
                    inverse_link_derivatives::<6>(&link, eta).expect("derivatives");
                [mu, d1, d2, d3, d4, d5, d6]
            };
            let log_density = |eta: f64| {
                log_density_jet_for_inverse_link(&link, eta).expect("a log-density")
            };
            let step = h / 10.0;
            for eta in [-2.3, -1.1, -0.2, 0.35, 0.6, 1.7] {
                let (below, at, above) = (ladder(eta - h), ladder(eta), ladder(eta + h));
                let jet = link.jet(eta).expect("a jet");
                let slopes = (1..=top).map(|k| (k, (above[k - 1] - below[k - 1]) / (2.0 * h), 1e-6));
                let held = [(1, jet.d1, 1e-12), (2, jet.d2, 1e-12), (3, jet.d3, 1e-12)];
                let [low, density, high] = [eta - step, eta, eta + step].map(log_density);
                let mut density_checks = vec![(0, at[1].ln(), 1e-12)];
                density_checks.extend(
                    (1..top).map(|k| (k, (high[k - 1] - low[k - 1]) / (2.0 * step), 1e-6)),
                );
                for (order, other, share) in density_checks {
                    if !((density[order] - other).abs() <= share * (1.0 + density[order].abs())) {
                        failures.push(format!(
                            "{link:?} at {eta}, log-density order {order}: {:e} against {other:e}",
                            density[order]
                        ));
                    }
                }
                for (order, other, share) in slopes.chain(held) {
                    if !((at[order] - other).abs() <= share * (1.0 + at[order].abs())) {
                        failures.push(format!(
                            "{link:?} at {eta}, order {order}: {:e} against {other:e}",
                            at[order]
                        ));
                    }
                }
            }
        }
        assert!(failures.is_empty(), "{failures:#?}");
    }

    /// The first partials in the shape parameters, of the jet and of the density's third
    /// derivative (#2904), and the second ones of `μ` and `d1` (#2665), are the slopes of
    /// what they are partials of. A link without shape parameters has none.
    #[test]
    fn the_shape_partials_of_a_link_are_slopes_2665() {
        type Family<'a> = &'a dyn Fn(&[f64]) -> InverseLink;
        let blend = [
            LinkComponent::Probit,
            LinkComponent::Logit,
            LinkComponent::CLogLog,
            LinkComponent::Cauchit,
        ];
        let sas_at = |theta: &[f64]| sas(theta[0], theta[1]);
        let beta_at = |theta: &[f64]| beta_logistic(theta[0], theta[1]);
        let blend_at = |theta: &[f64]| mixture(&blend, theta);
        let cases: [(&str, Family<'_>, Vec<f64>); 6] = [
            ("sas", &sas_at, vec![-0.12, 0.21]),
            ("beta-logistic", &beta_at, vec![-0.17, 0.23]),
            ("beta-logistic", &beta_at, vec![0.8, -2.5]),
            ("beta-logistic", &beta_at, vec![-1.0, 3.0]),
            ("beta-logistic", &beta_at, vec![0.55, 0.6]),
            ("mixture", &blend_at, vec![0.3, -0.6, 0.2]),
        ];
        let values = |link: &InverseLink, eta: f64| -> [f64; 5] {
            let jet = link.jet(eta).expect("a jet");
            let fourth =
                inverse_link_pdfthird_derivative_for_inverse_link(link, eta).expect("finite eta");
            [jet.mu, jet.d1, jet.d2, jet.d3, fourth]
        };
        let partials = |link: &InverseLink, eta: f64| -> (Vec<[f64; 5]>, [Array2<f64>; 2]) {
            let (first, second) =
                match link.param_partials(eta).expect("finite eta").expect("shape parameters") {
                    LinkParamPartials::Sas(out) => (
                        vec![out.djet_depsilon, out.djet_dlog_delta],
                        [out.d2mu_dparams2, out.d2d1_dparams2],
                    ),
                    LinkParamPartials::Mixture(out) => {
                        (out.djet_drho, [out.d2mu_drho2, out.d2d1_drho2])
                    }
                };
            let fourth = inverse_link_pdfthird_derivative_param_partials(link, eta)
                .expect("finite eta")
                .expect("shape parameters");
            assert_eq!(first.len(), fourth.len());
            let first = first
                .iter()
                .zip(&fourth)
                .map(|(jet, &fourth)| [jet.mu, jet.d1, jet.d2, jet.d3, fourth])
                .collect();
            (first, second)
        };
        let h = 1e-5;
        for (name, family, theta) in &cases {
            for eta in [-3.0, -0.4, 0.37, 1.7] {
                let (first, second) = partials(&family(theta), eta);
                assert_eq!(first.len(), theta.len(), "{name}");
                for axis in 0..theta.len() {
                    let moved = |step: f64| {
                        let mut theta = theta.clone();
                        theta[axis] += step;
                        family(&theta)
                    };
                    let (above, below) = (moved(h), moved(-h));
                    let slope = |up: f64, down: f64| (up - down) / (2.0 * h);
                    let (up, down) = (values(&above, eta), values(&below, eta));
                    let mut pairs: Vec<(f64, f64)> =
                        (0..5).map(|q| (first[axis][q], slope(up[q], down[q]))).collect();
                    let (up, down) = (partials(&above, eta).0, partials(&below, eta).0);
                    for other in 0..theta.len() {
                        for (q, second) in second.iter().enumerate() {
                            pairs.push((second[[other, axis]], slope(up[other][q], down[other][q])));
                        }
                    }
                    for (entry, (exact, slope)) in pairs.into_iter().enumerate() {
                        let band = 1.0e-9 + 1.0e-6 * exact.abs().max(slope.abs());
                        assert!(
                            (exact - slope).abs() <= band,
                            "{name} {theta:?} at {eta}, axis {axis}, entry {entry}: {exact:e} \
                             against {slope:e}"
                        );
                    }
                }
            }
        }
        let probit = InverseLink::Standard(StandardLink::Probit);
        assert!(probit.param_partials(0.3).expect("finite eta").is_none());
        let third = inverse_link_pdfthird_derivative_param_partials(&probit, 0.3);
        assert!(third.expect("finite eta").is_none());
    }

    /// The SAS link takes every finite predictor and refuses any other.
    #[test]
    fn the_sas_link_takes_every_finite_predictor_and_no_other() {
        let link = sas(0.25, -0.35);
        for eta in [-f64::MAX, f64::MAX] {
            let Some(LinkParamPartials::Sas(partials)) =
                link.param_partials(eta).expect("finite eta")
            else {
                panic!("a SAS link has shape partials");
            };
            let derivatives = inverse_link_derivatives::<6>(&link, eta).expect("finite eta");
            let finite = [partials.jet, partials.djet_depsilon, partials.djet_dlog_delta]
                .iter()
                .flat_map(|jet| [jet.mu, jet.d1, jet.d2, jet.d3])
                .chain(derivatives)
                .all(f64::is_finite);
            assert!(finite, "at {eta}: {partials:?}, {derivatives:?}");
        }
        for eta in [f64::NEG_INFINITY, f64::INFINITY, f64::NAN] {
            for error in [
                link.jet(eta).err(),
                link.param_partials(eta).err(),
                inverse_link_mu_d1_for_inverse_link(&link, eta).err(),
                inverse_link_derivatives::<5>(&link, eta).err(),
            ] {
                assert!(
                    matches!(
                        error,
                        Some(EstimationError::InverseLinkDomainViolation {
                            link: "SAS inverse link",
                            ..
                        })
                    ),
                    "at {eta}: {error:?}"
                );
            }
        }
    }

    /// At `ε = 0` and `δ = 1` the SAS link is the probit link, and nothing jumps beside it: a
    /// bounded latent map that bends everywhere put it `2e-4` away (#2389).
    #[test]
    fn the_sas_link_is_probit_at_its_centre_2389() {
        for eta in [-3.0, -1.2, -0.3, 0.0, 0.4, 1.7, 3.0] {
            let probit = component_inverse_link_jet(LinkComponent::Probit, eta);
            let centre = sas_inverse_link_jet(eta, 0.0, 0.0).expect("finite eta");
            assert_eq!(
                [centre.mu, centre.d1, centre.d2, centre.d3],
                [probit.mu, probit.d1, probit.d2, probit.d3]
            );
            for epsilon in [-1e-11, 1e-11] {
                let beside = sas_inverse_link_jet(eta, epsilon, 0.0).expect("finite eta");
                assert!((beside.mu - probit.mu).abs() < 1e-11, "mean at {eta}, epsilon {epsilon}");
                assert!((beside.d1 - probit.d1).abs() < 1e-10, "slope at {eta}, epsilon {epsilon}");
            }
        }
    }

    /// The bounded map is the identity inside, `±B` with zero slopes from the end of its support
    /// on (#2902), and in between each derivative is the slope of the one below it (#2389). The
    /// links reach the part in between only near `η = 1e17`.
    #[test]
    fn the_bounded_map_joins_the_identity_and_its_bound_smoothly_2389() {
        for bound in [sas_log_delta_domain_bound(), sas_latent_domain_bound()] {
            let jet = |x: f64| {
                let jet = smooth_bound_jet(x, bound);
                [jet.g, jet.d1, jet.d2, jet.d3, jet.d4, jet.d5, jet.d6]
            };
            let inner = SPLICE_INTERIOR_FRAC * bound;
            let (lower, outer) = smooth_bound_support(bound);
            assert_eq!(lower, -outer);
            for x in [0.0, 0.3 * inner, inner, -inner] {
                assert_eq!(jet(x), [x, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], "bound {bound}");
            }
            assert!(jet(0.99 * outer)[1] > 0.0, "bound {bound}");
            for x in [outer, 1.5 * outer, f64::MAX] {
                assert_eq!(jet(x), [bound, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "bound {bound}");
                assert_eq!(jet(-x)[0], -bound);
            }
        }

        let bound = sas_latent_domain_bound();
        let inner = SPLICE_INTERIOR_FRAC * bound;
        let outer = (2.0 - SPLICE_INTERIOR_FRAC) * bound;
        let h = 0.02;
        let bands = [2e-6, 2e-5, 2e-4, 2e-3, 2e-2, 2e-1];
        for fraction in [0.25, 0.375, 0.5, 0.625, 0.75] {
            for sign in [-1.0, 1.0] {
                let x = sign * (inner + fraction * (outer - inner));
                let jet = |x: f64| {
                    let jet = smooth_bound_jet(x, bound);
                    [jet.g, jet.d1, jet.d2, jet.d3, jet.d4, jet.d5, jet.d6]
                };
                let (below, at, above) = (jet(x - h), jet(x), jet(x + h));
                for (k, band) in bands.into_iter().enumerate() {
                    let slope = (above[k] - below[k]) / (2.0 * h);
                    assert!(
                        (at[k + 1] - slope).abs() < band * (1.0 + at[k + 1].abs()),
                        "order {} at {x}: {:e} against {slope:e}",
                        k + 1,
                        at[k + 1]
                    );
                }
            }
        }
    }

    /// The complement lies on the surface of the mean over the whole domain. Its own `asinh`
    /// overflowed past `1.3e154`, and a compressed link's upper tail was 0 there (#2389).
    #[test]
    fn a_sas_mean_and_its_complement_sum_to_one_2389() {
        for (epsilon, log_delta) in [(0.0, 0.0), (0.25, -0.35), (0.0, -6.0), (-0.5, -6.0), (0.3, 6.0)] {
            for size in [0.0, 0.2, 0.4, 3.0, 1e6, 1e160, f64::MAX] {
                for eta in [-size, size] {
                    let mu = sas_inverse_link_jet(eta, epsilon, log_delta).expect("finite eta").mu;
                    let complement = sas_link_complement(eta, epsilon, log_delta, mu);
                    assert!((0.0..=1.0).contains(&complement), "{complement} at {eta}");
                    assert!(
                        (mu + complement - 1.0).abs() < 1e-12,
                        "{mu} and {complement} at {eta}, ({epsilon}, {log_delta})"
                    );
                }
            }
        }
    }

    /// With `z = e^{−η}` the derivatives of the logit are `z·P(z)/(1 + z)^{k+1}`. They keep
    /// their digits at 50, and near 743 the last digits a subnormal number has.
    #[test]
    fn logit_derivatives_keep_the_far_tail() {
        let logit = InverseLink::Standard(StandardLink::Logit);
        let derivatives =
            |eta: f64| inverse_link_derivatives::<5>(&logit, eta).expect("finite eta");
        let z = (-50.0_f64).exp();
        let polynomials = [
            1.0,
            z - 1.0,
            z * z - 4.0 * z + 1.0,
            z.powi(3) - 11.0 * z * z + 11.0 * z - 1.0,
            z.powi(4) - 26.0 * z.powi(3) + 66.0 * z * z - 26.0 * z + 1.0,
        ];
        for (k, (value, polynomial)) in derivatives(50.0).into_iter().zip(polynomials).enumerate() {
            let exact = z * polynomial / (1.0 + z).powi(k as i32 + 2);
            assert!((value - exact).abs() < 1e-30, "order {}: {value:e}, not {exact:e}", k + 1);
        }
        let subnormal = |value: f64| value > 0.0 && value < f64::MIN_POSITIVE;
        for (k, (left, right)) in
            derivatives(-743.0).into_iter().zip(derivatives(743.0)).enumerate()
        {
            let right = if k % 2 == 0 { right } else { -right };
            assert!(subnormal(left) && subnormal(right), "order {}: {left:e}, {right:e}", k + 1);
        }
    }

    /// Where a link saturates, its derivatives and its Fisher weight are finite.
    #[test]
    fn a_saturated_link_has_finite_derivatives() {
        let blend = mixture(&[LinkComponent::LogLog, LinkComponent::Probit], &[12.0]);
        for eta in [-f64::MAX, -800.0, 800.0, f64::MAX] {
            for component in COMPONENTS {
                let derivatives = component_derivatives::<5>(component, eta);
                let (w, w1, w2, w3, w4) = component_fisher_weight_jet5(component, eta);
                assert!(
                    derivatives.into_iter().chain([w, w1, w2, w3, w4]).all(f64::is_finite),
                    "{component:?} at {eta}: {derivatives:?}, {w}, {w1}, {w2}, {w3}, {w4}"
                );
            }
            let derivatives = inverse_link_derivatives::<4>(&blend, eta).expect("finite eta");
            assert!(derivatives.into_iter().all(f64::is_finite), "at {eta}: {derivatives:?}");
        }
    }

    /// The Royston-Parmar survival is finite for every finite predictor, and its slope doesn't
    /// end before the numbers do.
    #[test]
    fn the_royston_parmar_slope_keeps_both_tails() {
        let jet = |eta: f64| royston_parmar_inverse_link_jet(eta).expect("finite eta");
        for eta in [-f64::MAX, -40.0, -30.0, 0.0, 7.0, 30.0, 40.0, f64::MAX] {
            let jet = jet(eta);
            assert!([jet.mu, jet.d1, jet.d2, jet.d3].into_iter().all(f64::is_finite), "at {eta}");
        }
        for eta in [-40.0_f64, -30.0, 0.5] {
            let exact = -(eta - eta.exp()).exp();
            assert!((jet(eta).d1 / exact - 1.0).abs() < 1e-12, "at {eta}: {:e}", jet(eta).d1);
        }
        let last = jet(735.0_f64.ln()).d1;
        assert!(last < 0.0 && -last < f64::MIN_POSITIVE, "{last:e}");
    }

    #[test]
    fn beta_logistic_is_the_logit_at_equal_unit_shapes() {
        for eta in [-40.0, -30.0, -5.0, 0.42, 5.0, 30.0, 40.0] {
            let link = beta_logistic_inverse_link_jet(eta, 0.0, 0.0);
            let logit = component_inverse_link_jet(LinkComponent::Logit, eta);
            for (value, exact) in
                [(link.mu, logit.mu), (link.d1, logit.d1), (link.d2, logit.d2), (link.d3, logit.d3)]
            {
                assert!((value - exact).abs() <= 1e-11 * exact.abs(), "{value:e}, {exact:e} at {eta}");
            }
        }
    }

    /// Deep in the left tail the mean is the incomplete beta function at `e^x`, where `x` is
    /// the standardized predictor (#2902).
    #[test]
    fn the_beta_logistic_left_tail_is_an_incomplete_beta_function() {
        let (eta, delta, epsilon) = (-40.0_f64, 0.2_f64, -0.1_f64);
        let (a, b) = ((delta - epsilon).exp(), (delta + epsilon).exp());
        let (x, _) = beta_logistic_latent_argument(eta, a, b);
        assert!(x < -30.0, "the predictor must lie deep in the left tail: {x}");
        let exact = statrs::function::beta::beta_reg(a, b, x.exp());
        let out = beta_logistic_inverse_link_jet(eta, delta, epsilon);
        assert!((out.mu / exact - 1.0).abs() <= 1e-12, "{:e}, not {exact:e}", out.mu);
        assert!(out.d1 > 0.0 && out.d2 > 0.0 && out.d3 > 0.0, "{out:?}");
    }

    /// The complement of the latent cloglog mean is the survival itself, not `1 − μ`: at `(8,
    /// 0.5)` the mean is 1 and `ln S = −70.98` (#2714). Elsewhere the two sum to 1.
    #[test]
    fn latent_cloglog_complement_keeps_the_survival_tail_2714() {
        let latent = gam_problem::types::LatentCLogLogState::new(0.5).expect("valid latent SD");
        let link = InverseLink::LatentCLogLog(latent);
        let both = |eta: f64| {
            let mu = link.jet(eta).expect("a jet").mu;
            (mu, inverse_link_complement_for_inverse_link(&link, eta, mu))
        };
        let (mu, complement) = both(8.0);
        assert_eq!(mu, 1.0);
        let exact = -7.097_988_851_759_84e1;
        assert!((complement.ln() / exact - 1.0).abs() <= 1.0e-12, "{}", complement.ln());
        let (mu, complement) = both(0.35);
        assert!((mu + complement - 1.0).abs() <= 4.0 * f64::EPSILON, "{mu} and {complement}");
    }

    /// The Fisher weight is `μ′²/(μ(1 − μ))`, and each of its four derivatives is the slope of
    /// the one below it, for the links Firth's penalty reads it from.
    #[test]
    fn fisher_weight_derivatives_are_slopes() {
        let blend = mixture(
            &[LinkComponent::CLogLog, LinkComponent::LogLog, LinkComponent::Cauchit],
            &[0.3, -0.2],
        );
        assert!(LikelihoodSpec::new(ResponseFamily::Binomial, blend.clone()).supports_firth());
        let h = 1.0e-4;
        for (link, etas) in [
            (InverseLink::Standard(StandardLink::Logit), [-3.0, -0.7, 0.6, 3.0]),
            (InverseLink::Standard(StandardLink::Probit), [-3.0, -0.5, 0.3, 1.5]),
            (InverseLink::Standard(StandardLink::CLogLog), [-3.0, -0.5, 0.4, 1.5]),
            (InverseLink::Standard(StandardLink::LogLog), [-1.5, -0.4, 0.5, 3.0]),
            (InverseLink::Standard(StandardLink::Cauchit), [-3.0, -0.7, 0.6, 3.0]),
            (blend, [-2.0, -0.25, 0.75, 2.5]),
        ] {
            let weights = |eta: f64| -> [f64; 5] {
                fisher_weight_jet5_for_inverse_link(&link, eta).expect("a weight").into()
            };
            for eta in etas {
                let (below, at, above) = (weights(eta - h), weights(eta), weights(eta + h));
                let jet = link.jet(eta).expect("a jet");
                let weight = jet.d1 * jet.d1 / (jet.mu * (1.0 - jet.mu));
                assert!((at[0] / weight - 1.0).abs() < 1.0e-12, "{link:?} at {eta}");
                for order in 1..5 {
                    let slope = (above[order - 1] - below[order - 1]) / (2.0 * h);
                    assert!(
                        (at[order] - slope).abs() <= 1.0e-6 * (1.0 + at[order].abs()),
                        "{link:?} at {eta}, order {order}: {:e} against {slope:e}",
                        at[order]
                    );
                }
            }
        }
    }

    /// Reference values of 60 digits, the second where the density has underflowed to zero. The
    /// logarithm of `μ′, …, μ⁽⁶⁾` had seven digits of the fifth derivative in the first, and no
    /// value in the second.
    #[test]
    fn the_sas_log_density_keeps_its_digits_and_its_tail_932() {
        for (eta, expected) in [
            (
                -2.3,
                [
                    -1.62930021107241032e1,
                    1.99101279347706708e1,
                    -1.54869389424641390e1,
                    5.58044207322013541,
                    3.25206659825121758e-1,
                    8.95824676285878196e-2,
                ],
            ),
            (
                -9.5,
                [
                    -8.82489160732212440e2,
                    2.62770273796864728e2,
                    -5.07279588604699754e1,
                    4.47623040423085872,
                    7.62306935264741997e-2,
                    9.28525571574938258e-3,
                ],
            ),
            (
                0.4,
                [
                    2.73668623038905989e-1,
                    -3.81677008929803330e-1,
                    -1.09183647715565946,
                    -2.20964304603901640,
                    -8.82595544608508220,
                    5.01502964122523736e1,
                ],
            ),
        ] {
            let jet = log_density_jet_for_inverse_link(&sas(-0.25, 0.35), eta).expect("a jet");
            for (order, (value, expected)) in jet.iter().zip(expected).enumerate() {
                assert!(
                    (value - expected).abs() <= 1e-12 * (1.0 + expected.abs()),
                    "order {order} at {eta}: {value:e} against {expected:e}"
                );
            }
        }
    }

    /// The outer search takes both shape parameters to the ends of their ranges, where one side
    /// of the link saturates in every row.
    #[test]
    fn every_derivative_of_the_sas_link_is_finite_over_its_range() {
        let mut bad = Vec::new();
        for eta in [-764.0, -40.0, -2.5, -0.3, 0.0, 1e-9, 0.7, 2.5, 40.0, 764.0] {
            for epsilon in [-300.0, -118.0, -60.0, -5.0, -0.4, 0.0, 0.4, 5.0, 60.0, 118.0, 300.0] {
                for log_delta in [-40.0, -18.0, -3.0, 0.0, 3.0, 18.0, 40.0] {
                    let at = format!("eta {eta}, epsilon {epsilon}, log delta {log_delta}");
                    for side in [BernoulliSide::Success, BernoulliSide::Failure] {
                        let jet = sas_log_jet6(eta, epsilon, log_delta, side).expect("a jet");
                        if !jet.iter().all(|value| value.is_finite()) {
                            bad.push(format!("{at}, {side:?}: {jet:?}"));
                        }
                    }
                    let link = sas_inverse_link_jetwith_param_partials(eta, epsilon, log_delta)
                        .expect("a jet");
                    let first = [link.jet, link.djet_depsilon, link.djet_dlog_delta];
                    let second = [&link.d2mu_dparams2, &link.d2d1_dparams2];
                    let third =
                        sas_inverse_link_pdfthird_derivative_param_partials(eta, epsilon, log_delta)
                            .expect("the partials");
                    let finite = first
                        .iter()
                        .flat_map(|jet| [jet.mu, jet.d1, jet.d2, jet.d3])
                        .chain(second.iter().flat_map(|matrix| matrix.iter().copied()))
                        .chain(third)
                        .all(f64::is_finite);
                    if !finite {
                        bad.push(format!("{at}: a partial in the parameters"));
                    }
                }
            }
        }
        assert!(bad.is_empty(), "{} places, the first: {:#?}", bad.len(), &bad[..bad.len().min(12)]);
    }

    /// With `δ` at its largest, `(δ·cosh u)⁶` overflows inside the latent's own
    /// domain while every density factor has underflowed to zero, and their
    /// product was NaN. The latent powers alone stay finite there.
    #[test]
    fn sas_derivatives_stay_finite_at_the_largest_delta() {
        let log_delta = 22.0;
        let delta = sas_delta_from_raw_log_delta(log_delta);
        for core in [90.0_f64, 100.0, 110.0, 118.0, 130.0, 145.0] {
            let eta = (core / delta).sinh();
            assert_eq!(
                sas_inverse_link_derivatives::<6>(eta, 0.0, log_delta).expect("finite eta"),
                [0.0; 6],
                "latent {core}"
            );
        }
    }

    #[test]
    fn cauchit_derivatives_preserve_representable_extreme_tails() {
        // At these eta values the denominator powers in the unscaled formulas
        // overflow, although every listed derivative remains representable.
        let cases = [
            (1_u32, 1.0e150_f64, 1.0),
            (1, 1.0e155, 1.0),
            (2, 1.0e100, -2.0),
            (3, 1.0e80, 6.0),
            (4, 1.0e64, -24.0),
            (5, 1.0e52, 120.0),
        ];
        for (order, eta, coefficient) in cases {
            // The leading tail derivative is (-1)^(order-1) order! /
            // (pi eta^(order+1)); corrections here are far below one ulp.
            let expected = (0..=order)
                .fold(coefficient / std::f64::consts::PI, |value, _| value / eta);
            for sign in [-1.0, 1.0] {
                let x = sign * eta;
                let jet = component_inverse_link_jet(LinkComponent::Cauchit, x);
                let actual = match order {
                    1 => jet.d1,
                    2 => jet.d2,
                    3 => jet.d3,
                    4 => component_derivatives::<4>(LinkComponent::Cauchit, x)[3],
                    5 => component_derivatives::<5>(LinkComponent::Cauchit, x)[4],
                    _ => unreachable!(),
                };
                let expected = if order % 2 == 0 { sign * expected } else { expected };
                assert!(actual.is_finite() && actual != 0.0, "order={order}, eta={x}: {actual}");
                let tolerance = 4.0 * f64::from_bits(1) + 3.0e-14 * expected.abs();
                assert!((actual - expected).abs() <= tolerance,
                    "order={order}, eta={x}: actual={actual}, expected={expected}");
            }
        }
    }

    /// At equal shapes the link is symmetric, and as they grow it tends to
    /// `Φ(η·√3/π)` with an error of the order of the inverse shape. A continued
    /// fraction stopped at 140 steps gave a mean of `0.4866` at `η = 0` and
    /// `log_shape_center = 14`, and `-0.76` at `18`.
    #[test]
    fn beta_logistic_tends_to_probit_at_large_shapes() {
        let slope = 3.0_f64.sqrt() / std::f64::consts::PI;
        for log_shape_center in [0.0_f64, 8.0, 12.0, 14.0, 18.0] {
            let at = |eta| {
                beta_logistic_inverse_link_jetwith_param_partials(eta, log_shape_center, 0.0)
            };
            let centre = at(0.0);
            assert!(
                (centre.jet.mu - 0.5).abs() <= 1e-11,
                "log shape {log_shape_center}: mean {} at eta 0",
                centre.jet.mu
            );
            if log_shape_center < 12.0 {
                continue;
            }
            for eta in [-2.5_f64, -0.4, 0.3, 1.9] {
                let out = at(eta);
                let probit = normal_cdf(slope * eta);
                assert!(
                    (out.jet.mu - probit).abs() <= 1e-5,
                    "log shape {log_shape_center}, eta {eta}: mean {}, probit {probit}",
                    out.jet.mu
                );
                assert!(
                    out.djet_dlog_delta.mu.abs() <= 1e-5,
                    "log shape {log_shape_center}, eta {eta}: the shape has no effect left, \
                     got {}",
                    out.djet_dlog_delta.mu
                );
            }
        }
    }

    #[test]
    fn beta_logistic_mu_is_symmetric_in_logistic_tails() {
        let delta = 0.2;
        let epsilon = -0.35;
        let etas = [-40.0, -30.0, -5.0, -0.42, 0.0, 0.42, 5.0, 30.0, 40.0];
        for eta in etas {
            let left = beta_logistic_inverse_link_jet(eta, delta, epsilon).mu;
            let right = 1.0 - beta_logistic_inverse_link_jet(-eta, delta, -epsilon).mu;
            assert!(
                (left - right).abs() <= 1e-14,
                "symmetry mismatch at eta={eta}: left={left}, right={right}"
            );
        }
    }

    /// Far out the logit component carries all of a mixture's upper tail:
    /// `1 − μ = μ′ = π·e^{−η}`, so `W = π·e^{−η}` and each derivative changes sign.
    /// The mean is one to working precision there.
    #[test]
    fn a_saturated_mixture_keeps_its_complement_and_fisher_weight() {
        let state = state_fromspec(&MixtureLinkSpec {
            components: vec![LinkComponent::Logit, LinkComponent::Probit],
            initial_rho: Array1::from_vec(vec![0.4]),
        })
        .expect("mixture state");
        let (eta, weight) = (40.0_f64, state.pi[0]);
        let link = InverseLink::Mixture(state);
        let mu = link.jet(eta).expect("mixture jet").mu;
        assert_eq!(mu, 1.0);
        let tail = weight * (-eta).exp();
        let complement = inverse_link_complement_for_inverse_link(&link, eta, mu);
        let close = |actual: f64, expected: f64| {
            assert!((actual / expected - 1.0).abs() < 1e-12, "{actual:e} vs {expected:e}");
        };
        close(complement, tail);
        let (w, w1, w2, w3, w4) = fisher_weight_jet5_for_inverse_link(&link, eta).expect("W");
        for (actual, sign) in [(w, 1.0), (w1, -1.0), (w2, 1.0), (w3, -1.0), (w4, 1.0)] {
            close(actual, sign * tail);
        }
    }
}

#[cfg(test)]
mod probit_density_tail_tests {
    use super::*;

    #[test]
    fn probit_derivatives_survive_underflow_of_the_unweighted_density() {
        for x in [-38.6_f64, 38.6] {
            assert_eq!(normal_pdf(x), 0.0);
            let jet = component_inverse_link_jet(LinkComponent::Probit, x);
            let actual = [jet.d2, jet.d3, component_derivatives::<4>(LinkComponent::Probit, x)[3], component_derivatives::<5>(LinkComponent::Probit, x)[4]];
            let factors = [-x, x * x - 1.0, -x * (x * x - 3.0), x.powi(4) - 6.0 * x * x + 3.0];
            for (&derivative, &factor) in actual.iter().zip(&factors) {
                let expected = factor.signum()
                    * ((factor.abs() / std::f64::consts::TAU.sqrt()).ln() - x * (0.5 * x)).exp();
                assert!(derivative != 0.0 && derivative.is_finite());
                assert!((derivative - expected).abs() <= f64::from_bits(2));
            }
        }
        for x in [-f64::MAX, f64::MAX] {
            let jet = component_inverse_link_jet(LinkComponent::Probit, x);
            assert_eq!([jet.d1, jet.d2, jet.d3], [0.0; 3]);
            assert_eq!(component_derivatives::<4>(LinkComponent::Probit, x)[3], 0.0);
            assert_eq!(component_derivatives::<5>(LinkComponent::Probit, x)[4], 0.0);
        }
    }
}
