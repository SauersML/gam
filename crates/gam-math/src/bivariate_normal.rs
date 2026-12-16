//! The bivariate standard normal distribution function
//! `Φ₂(h, k; ρ) = P(X ≤ h, Y ≤ k)`, for standard normal `X, Y` with correlation
//! `ρ`.
//!
//! # One route
//!
//! Every value of `Φ₂` comes from the apex tree of `apex_form` (#3158, #3253): exact branches for infinite bounds and
//! `ρ ∈ {−1, 0, 1}`, then an exact reduction onto leaves `Φ₂ = c·φ₂·K` whose integrands never cancel. Each value
//! carries an a-priori bound on its error at the computed arguments, so [`bivariate_normal_cdf`] and
//! [`bivariate_normal_interval_probability`] return a [`BoundedProbability`].
//!
//! # Contract
//!
//! - **Error bound.** The bound scales with the value however small it is (#3226). The tree's `exp`, Mills-ratio and
//!   `Φ` contracts, and the one difference it takes, at `ρ > 0` with its minuend below twice the value, are stated in
//!   `apex_form`. It does not include the caller's own argument error.
//! - **Rounding model.** Under round-to-nearest every `+ − × ÷ √` errs by at most `u = ε/2` of its result. The
//!   density adds one ulp, `2u`, for libm's `exp`, which is assumed of the platform's libm. A count of `k`
//!   rounded operations is carried as Wilkinson's `γ_k` ([`accumulation_growth`]), which sits above the first-order
//!   `k·u` and agrees with it to `O(u²)`.
//! - **Exact branches.** Infinite bounds and `ρ ∈ {−1, 0, 1}` are exact special cases.
//! - **Correlation input.** `1 − ρ² = (1 − ρ)(1 + ρ)` is formed in binary64, and the bound charges that rounding.
//! - **Projection.** Every result is projected onto `[0, 1]`, which contains the truth, so the projection never
//!   increases the error.

mod apex_form;

use crate::double_double::SMALLEST_SUBNORMAL;
use crate::roundoff::{UNIT_ROUNDOFF, accumulation_growth};
use std::f64::consts::PI;
use std::fmt;

/// A bivariate normal argument outside the distribution's domain.
#[derive(Clone, Debug, PartialEq)]
pub enum BivariateNormalError {
    /// A bound was `NaN`. Both infinities are admissible bounds.
    NanBound { name: &'static str },
    /// The correlation was `NaN` or outside `[−1, 1]`.
    CorrelationOutsideUnitInterval { rho: f64 },
}

impl fmt::Display for BivariateNormalError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NanBound { name } => {
                write!(formatter, "bivariate normal bound {name} is NaN")
            }
            Self::CorrelationOutsideUnitInterval { rho } => write!(
                formatter,
                "bivariate normal correlation must lie in [-1, 1], got {rho}"
            ),
        }
    }
}

impl std::error::Error for BivariateNormalError {}

impl From<BivariateNormalError> for String {
    fn from(error: BivariateNormalError) -> Self {
        error.to_string()
    }
}

/// A probability with a bound on its error at the computed arguments.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoundedProbability {
    pub value: f64,
    /// A bound on `|value − Φ₂|`.
    pub rounding: f64,
}

fn validate(bounds: &[(&'static str, f64)], rho: f64) -> Result<(), BivariateNormalError> {
    if let Some(bound) = bounds.iter().find(|bound| bound.1.is_nan()) {
        return Err(BivariateNormalError::NanBound { name: bound.0 });
    }
    if !(-1.0..=1.0).contains(&rho) {
        return Err(BivariateNormalError::CorrelationOutsideUnitInterval { rho });
    }
    Ok(())
}

/// A correlation with its singular factors `1 − ρ` and `1 + ρ`, each exact near its own singular end, and their product
/// `1 − ρ²`, which rounds three times and so is within `γ₃` of `1 − ρ²` at the stored `ρ`.
#[derive(Clone, Copy)]
struct Correlation {
    rho: f64,
    one_minus: f64,
    one_plus: f64,
    complement: f64,
}

impl Correlation {
    fn from_rho(rho: f64) -> Self {
        let (one_minus, one_plus) = (1.0 - rho, 1.0 + rho);
        Self {
            rho,
            one_minus,
            one_plus,
            complement: one_minus * one_plus,
        }
    }

    fn negated(self) -> Self {
        Self {
            rho: -self.rho,
            one_minus: self.one_plus,
            one_plus: self.one_minus,
            ..self
        }
    }
}

/// `Φ₂(h, k; ρ) = P(X ≤ h, Y ≤ k)` through the apex tree, with a bound on its error at the computed arguments. Bounds
/// may be infinite, and `ρ ∈ [−1, 1]`. The bound charges the rounding of `1 − ρ²` formed from `ρ` (module docs).
pub fn bivariate_normal_cdf(h: f64, k: f64, rho: f64) -> Result<BoundedProbability, BivariateNormalError> {
    validate(&[("h", h), ("k", k)], rho)?;
    Ok(apex_form::orthant(h, k, Correlation::from_rho(rho)))
}

/// `P(X ≤ h, lower ≤ Y ≤ upper)`, with a bound on its error at the computed arguments.
///
/// A finite interval is a difference of two orthants of the apex tree taken on the tail side of zero: the reflection
/// `Y → −Y` when `lower ≥ 0`. So a small interval in the upper tail keeps its mass instead of being subtracted from
/// `Φ(h)`. A half-infinite interval is one orthant, with the bound of [`bivariate_normal_cdf`]. A difference's bound is
/// the sum of its orthants' plus the subtraction's rounding.
pub fn bivariate_normal_interval_probability(
    h: f64,
    lower: f64,
    upper: f64,
    rho: f64,
) -> Result<BoundedProbability, BivariateNormalError> {
    validate(&[("h", h), ("lower", lower), ("upper", upper)], rho)?;
    if !(lower < upper) {
        return Ok(BoundedProbability {
            value: 0.0,
            rounding: 0.0,
        });
    }
    let correlation = Correlation::from_rho(rho);
    let reflected = correlation.negated();
    let difference = |minuend: BoundedProbability, subtrahend: BoundedProbability| {
        let value = minuend.value - subtrahend.value;
        BoundedProbability {
            value: value.clamp(0.0, 1.0),
            rounding: minuend.rounding + subtrahend.rounding + UNIT_ROUNDOFF * value.abs(),
        }
    };
    Ok(if lower == f64::NEG_INFINITY {
        apex_form::orthant(h, upper, correlation)
    } else if upper == f64::INFINITY {
        apex_form::orthant(h, -lower, reflected)
    } else if lower >= 0.0 {
        difference(
            apex_form::orthant(h, -lower, reflected),
            apex_form::orthant(h, -upper, reflected),
        )
    } else {
        difference(
            apex_form::orthant(h, upper, correlation),
            apex_form::orthant(h, lower, correlation),
        )
    })
}

/// `φ₂(h, k; ρ) = exp(−E)/(2π√(1 − ρ²))` for `|ρ| < 1`, with its rounding bound. The quadratic form
/// `E = a/(1 − ρ²) + b/(1 + σρ)` has non-negative terms, `a = (|h| − |k|)²/2` and `b = |hk|` with `σ = sign(hk)`, so it
/// never cancels and never forms `∞ − ∞`.
/// - `E` errs by `8uE`: `a` by `3u`, `b` by `u`, `1 − ρ²` by `3u`, the factor by `2u`, the quotients and the addition.
/// - `exp` adds `2u`, the scale `4.5u` and the division `u`, so the bound is `u·φ₂·(8 + 8E)`.
/// - Gradual underflow quantizes the result by at most the smallest subnormal `2^−1074`, and a vanished `exp(−E)` by
///   that over the scale. The bound adds both.
fn density(h: f64, k: f64, correlation: Correlation) -> (f64, f64) {
    if h.is_infinite() || k.is_infinite() {
        return (0.0, 0.0);
    }
    let determinant = correlation.complement;
    let a = 0.5 * (h.abs() - k.abs()).powi(2);
    let b = (h * k).abs();
    // `1 + σρ` is the factor `1 + ρ` when `hk ≥ 0` and the factor `1 − ρ` when `hk < 0`.
    let signed_factor = if h * k < 0.0 {
        correlation.one_minus
    } else {
        correlation.one_plus
    };
    let exponent = a / determinant + b / signed_factor;
    let scale = 2.0 * PI * determinant.sqrt();
    let value = (-exponent).exp() / scale;
    // A positive value has a finite exponent. A vanished one errs by at most the smallest subnormal over the scale.
    let relative = if value > 0.0 {
        accumulation_growth(8) * value * (1.0 + exponent)
    } else {
        0.0
    };
    (value, relative + SMALLEST_SUBNORMAL * (1.0 + scale.recip()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::double_double::DoubleDouble;
    use crate::probability::{
        NORMAL_CDF_RELATIVE_ERROR, NORMAL_CDF_UNDERFLOW_FLOOR, normal_cdf, normal_cdf_and_pdf, normal_pdf_bounded,
    };
    use crate::special::gauss_legendre;
    use std::f64::consts::TAU;

    /// `(h, k, ρ, Φ₂)` with both constraints active at `ρ ≤ 0`, where nothing cancels: `Φ₂` from 10⁻²⁸³ to 0.23 and `ρ` to
    /// `−(1 − 2⁻²⁰)`. The values are `φ₂·∫₀^{π/2} N(A/√B)/B dθ` over the angle about the apex, `N(z) = 1 − z·R(z)` with
    /// Mills' `R`, at 60 digits. They agree with the same integral at 40 digits within 8e−39.
    const REFERENCES: &[(f64, f64, f64, f64)] = &[
        (-3.0, -3.0, -0.9, 3.269436016883910729583269e-43),
        (-3.0, -3.0, -0.5, 7.147502181270789972727562e-11),
        (-5.0, -5.0, -0.5, 3.432573480035108395745147e-25),
        (-5.0, -5.0, -0.9, 3.874806403645786240613379e-113),
        (-8.0, -8.0, -0.9, 6.40858386024772904391029e-283),
        (-8.0, -8.0, -0.5, 1.822994799115843598842091e-59),
        (-6.0, 1.0, -0.8, 4.915404365687094306588655e-20),
        (-2.1213203435596424, -2.1213203435596424, -0.4499999999999999, 0.000002824828911581415154655137),
        (-2.1213203435596424, -2.1213203435596424, -0.24999999999999994, 0.00004038751556712353431887849),
        (-3.5355339059327373, -3.5355339059327373, -0.4499999999999999, 5.427585456102467196119415e-13),
        (-3.5355339059327373, -3.5355339059327373, -0.24999999999999994, 3.880210803103823873157458e-10),
        (-5.65685424949238, -5.65685424949238, -0.4499999999999999, 8.836551294977451106681253e-29),
        (-5.65685424949238, -5.65685424949238, -0.24999999999999994, 8.192900472692605917746837e-22),
        (-4.242640687119285, 0.7071067811865475, -0.3999999999999999, 0.00000133819440443039165197172),
        (-0.07071067811865475, -0.07071067811865477, 0.0, 0.2226084610716785195505632),
        (-0.7071067811865475, -0.7071067811865476, 0.0, 0.05748009179432582607233821),
        (-7.071067811865475, -7.0710678118654755, 0.0, 5.90945654870675352221836e-25),
        (-0.019866933079506124, -0.09800665778412417, 0.0, 0.2268285060840146675217905),
        (-0.19866933079506122, -0.9800665778412416, 0.0, 0.06888734303308200621694888),
        (-1.9866933079506122, -9.800665778412416, 0.0, 1.312971034525271658290848e-24),
        (-0.0019998666693333083, -0.09998000066665778, 0.0, 0.2297229048827058579763947),
        (-0.01999866669333308, -0.9998000066665778, 0.0, 0.07808572253262010208341956),
        (-0.1999866669333308, -9.998000066665778, 0.0, 3.27141784560058206997374e-24),
        (-0.03535533905932737, -0.03535533905932739, -0.5, 0.1529092303189264771823167),
        (-0.3535533905932737, -0.35355339059327384, -0.5, 0.06091110402609455890653886),
        (-3.535533905932737, -3.535533905932738, -0.5, 4.79732813743937939265979e-14),
        (-14.142135623730947, -14.142135623730953, -0.5, 4.381330415995519399874518e-178),
        (0.02913639581255596, -0.0880731912443711, -0.5, 0.1548560552134127555335868),
        (0.2913639581255596, -0.880731912443711, -0.5, 0.06036490361454385725362012),
        (2.9136395812555955, -8.80731912443711, -0.5, 2.399897393813549822009433e-20),
        (11.654558325022382, -35.22927649774844, -0.5, 9.42101222435047345595731e-284),
        (0.047990133663995585, -0.09898006733199113, -0.5, 0.1562075060690998935110428),
        (0.4799013366399558, -0.9898006733199112, -0.5, 0.06103588079274596242648163),
        (4.799013366399558, -9.898006733199113, -0.5, 8.685425776607361207765002e-24),
        (-0.008838834764831834, -0.008838834764831854, -0.875, 0.07695263522584738693237734),
        (-0.08838834764831838, -0.0883883476483186, -0.875, 0.04997453892520629328487762),
        (-0.8838834764831835, -0.8838834764831853, -0.875, 0.0000104166417332957010934838),
        (-3.535533905932734, -3.5355339059327413, -0.875, 1.505852693080382092701864e-47),
        (0.06588889248160251, -0.08062309133955631, -0.875, 0.07731262180522052625428407),
        (0.6588889248160252, -0.8062309133955631, -0.875, 0.04126335651070971027015134),
        (6.588889248160251, -8.06230913395563, -0.875, 4.644503247137468248306677e-17),
        (26.355556992641002, -32.24923653582252, -0.875, 8.750618674217942718184707e-233),
        (0.08548263391399225, -0.09823011733099114, -0.875, 0.07757754644192469746442788),
        (0.8548263391399225, -0.9823011733099113, -0.875, 0.03727044648979818222493337),
        (8.548263391399225, -9.823011733099113, -0.875, 1.761220941861926798807014e-23),
        (-0.004419417382415913, -0.004419417382415941, -0.9375, 0.05482126082916888175565239),
        (-0.04419417382415913, -0.044194173824159355, -0.9375, 0.04066307181674537693561862),
        (-0.44194173824159133, -0.4419417382415931, -0.9375, 0.000286428351546224434968987),
        (-1.7677669529663653, -1.7677669529663724, -0.9375, 1.070813419334029402694757e-25),
        (0.07201430859311028, -0.07938140802208718, -0.9375, 0.05495015455897372657171033),
        (0.7201430859311028, -0.7938140802208717, -0.9375, 0.03222019995793202794013565),
        (7.201430859311027, -7.938140802208717, -0.9375, 1.695481475701880661439378e-16),
        (28.805723437244108, -31.752563208834868, -0.9375, 3.289205327406240826238164e-224),
        (0.09173138395565836, -0.09810512566415781, -0.9375, 0.05505338932474612821028315),
        (0.9173138395565836, -0.981051256641578, -0.9375, 0.02835687868719278843577421),
        (9.173138395565836, -9.810512566415781, -0.9375, 1.8927969827920183217224e-23),
        (-6.743495760408447e-08, -6.743495763184004e-08, -0.9999990463256836, 0.0002197769039850678399824443),
        (-6.743495760686002e-07, -6.743495762906448e-07, -0.9999990463256836, 0.000219534883845604394422168),
        (-6.743495760908047e-06, -6.743495762684404e-06, -0.9999990463256836, 0.0002171240209912400198497796),
        (-2.6973983043632188e-05, -2.6973983050737615e-05, -0.9999990463256836, 0.0002092104189070752842026982),
        (0.07813963123818567, -0.07813974365120187, -0.9999990463256836, 0.0002191114344607616549259628),
        (0.7813963123818568, -0.7813974365120187, -0.9999990463256836, 0.0001618102635827044333501329),
        (7.813963123818566, -7.8139743651201865, -0.9999990463256836, 1.199485054094102574371211e-17),
        (31.255852495274265, -31.255897460480746, -0.9999990463256836, 1.536572807519442832567512e-216),
        (0.09798003864896568, -0.09798013590454595, -0.9999990463256836, 0.000218731958345036925494093),
        (0.9798003864896568, -0.9798013590454595, -0.9999990463256836, 0.0001358902632114275035899176),
        (9.798003864896568, -9.798013590454595, -0.9999990463256836, 3.103457587841605118742749e-25),
        (2.0, -4.0, -0.5, 0.00001421363540820410034036554),
        (10.0, -20.0, -0.5, 1.345282423548078274910184e-89),
        (1.5, -4.0, -0.375, 0.00001469085271207348992920217),
        (0.0, -3.0, 0.0, 0.0006749490158150472633259074),
        (-0.001, -0.001, -0.9999990463256836, 0.00001815382887394531657418327),
        (-0.01, -0.01, -0.9999990463256836, 2.986869434678768811981115e-52),
    ];

    #[test]
    fn the_bound_covers_the_references_and_keeps_twelve_digits() {
        for &(h, k, rho, reference) in REFERENCES {
            let result = bivariate_normal_cdf(h, k, rho).unwrap();
            let error = (result.value - reference).abs();
            assert!(
                error <= result.rounding && result.rounding <= 1.0e-12 * result.value,
                "({h}, {k}, {rho}): {:e} ± {:e} against {reference:e} (error {error:e})",
                result.value,
                result.rounding
            );
        }
    }

    /// Neumaier's compensated sum, returned with `Σ|term|`. The rounding left over is the terms' own,
    /// at most a few ε of that magnitude.
    fn compensated_sum(terms: impl IntoIterator<Item = f64>) -> (f64, f64) {
        let (mut sum, mut compensation, mut magnitude) = (0.0_f64, 0.0_f64, 0.0_f64);
        for term in terms {
            let next = sum + term;
            compensation += if sum.abs() >= term.abs() {
                (sum - next) + term
            } else {
                (term - next) + sum
            };
            sum = next;
            magnitude += term.abs();
        }
        (sum + compensation, magnitude)
    }

    /// An independent reference: the conditional form `∫_{−40}^{h} φ(x) Φ((k − ρx)/√(1 − ρ²)) dx`, with its value, the
    /// magnitude of its terms, and a first-order bound on its evaluation error. It shares no step with the apex tree but
    /// the certified Gauss-Legendre nodes.
    ///
    /// - Panels: in the distance `v = h − x` from the upper limit, unit panels in `x`, plus panels graded geometrically
    ///   about the conditional step `x = k/ρ`, of width `√(1 − ρ²)/|ρ|`. So the step is resolved however close `|ρ|` is
    ///   to 1. Every break is on the grid `2⁻⁴⁰` and `v = 0` is one, so with `v ≤ 128` every panel's midpoint and
    ///   half-width are exact and the panels tile `[0, V]` exactly.
    /// - Truncation: the mass below −40 is `Φ(−40)`, which is zero in binary64 (asserted by the caller). The rule's own
    ///   truncation is the caller's, from the same panels at half the order.
    /// - Evaluation: the certified rule's node and weight errors; `φ(x)` within `normal_pdf_bounded`'s bound; `Φ(t)` within
    ///   the table route's, and `t` within `δn/s + γ₄|t|` (the numerator's three roundings and one in `1 ∓ ρ`, then `√`,
    ///   the complement's `γ₃` and the quotient), which moves `Φ` by `φ(t)` per unit; a node's position error moves the
    ///   integrand `f` by `|f′| ≤ |x| f + φ(x)φ(t)|ρ|/s` per unit; the product and the compensated sum.
    fn conditional_reference(h: f64, k: f64, rho: f64, order: usize) -> (f64, f64, f64) {
        let (lower, upper) = (-40.0, h.min(40.0));
        if upper <= lower {
            return (0.0, 0.0, 0.0);
        }
        let s = Correlation::from_rho(rho).complement.sqrt();
        let grid = 2.0_f64.powi(40);
        let distance = |x: f64| ((upper - x) * grid).round() / grid;
        let mut breaks = vec![0.0, distance(lower)];
        let mut unit = lower + 1.0;
        while unit < upper {
            breaks.push(distance(unit));
            unit += 1.0;
        }
        let (centre, width) = (k / rho, s / rho.abs());
        let mut offset = width;
        while offset < 80.0 {
            breaks.extend([distance(centre - offset), distance(centre + offset)]);
            offset *= 2.0;
        }
        breaks.push(distance(centre));
        let far = distance(lower);
        breaks.retain(|point| *point >= 0.0 && *point <= far);
        breaks.sort_by(f64::total_cmp);
        breaks.dedup();
        let rule = apex_form::rule_of_order(order);
        let (one_minus, one_plus) = (1.0 - rho, 1.0 + rho);
        let mut terms = Vec::with_capacity(breaks.len() * order);
        let mut error = 0.0;
        for panel in breaks.windows(2) {
            let (middle, half) = (0.5 * (panel[0] + panel[1]), 0.5 * (panel[1] - panel[0]));
            for (&node, &weight) in rule.nodes.iter().zip(&rule.weights) {
                let v = middle + half * node;
                let x = upper - v;
                let (gap, lean) = if rho >= 0.0 { (k - x, x * one_minus) } else { (k + x, -(x * one_plus)) };
                let numerator = gap + lean;
                let numerator_error = UNIT_ROUNDOFF * (gap.abs() + 2.0 * lean.abs() + numerator.abs());
                let t = numerator / s;
                let t_error = numerator_error / s + accumulation_growth(4) * t.abs();
                let (cdf, cdf_density) = normal_cdf_and_pdf(t);
                let cdf_error = NORMAL_CDF_RELATIVE_ERROR * cdf + NORMAL_CDF_UNDERFLOW_FLOOR + cdf_density * t_error;
                let (pdf, pdf_error) = normal_pdf_bounded(x);
                let value = pdf * cdf;
                let scale = half * weight;
                let slope = x.abs() * value + pdf * cdf_density * rho.abs() / s;
                let position = half * rule.node_error + accumulation_growth(2) * (v.abs() + x.abs());
                terms.push(scale * value);
                error += scale * (pdf_error * cdf + pdf * cdf_error + slope * position + 2.0 * UNIT_ROUNDOFF * value);
            }
        }
        let (sum, magnitude) = compensated_sum(terms);
        let error = error + (rule.weight_relative_error + 4.0 * f64::EPSILON) * magnitude;
        (sum, magnitude, error)
    }

    /// The fixed-order Drezner-Wesolowsky rule on `θ ∈ [0, asin ρ]`, a form that loses digits as `|ρ| → 1`. It is
    /// the positive control of the reference comparison.
    fn fixed_order_drezner_wesolowsky(h: f64, k: f64, rho: f64, order: usize) -> f64 {
        let (nodes, weights) = gauss_legendre(order);
        let alpha = rho.asin();
        let sum = nodes.iter().zip(weights.iter()).fold(0.0, |acc, (&node, &weight)| {
            let sine = (0.5 * alpha * (1.0 + node)).sin();
            acc + weight * ((sine * h * k - 0.5 * (h * h + k * k)) / (1.0 - sine * sine)).exp()
        });
        normal_cdf(h) * normal_cdf(k) + alpha * sum / (4.0 * PI)
    }

    #[test]
    fn cdf_matches_an_independent_conditional_reference_for_every_correlation() {
        assert_eq!(normal_cdf(-40.0), 0.0);
        let bounds = [-9.0, -8.0, -4.0, -1.5, -0.3, 0.0, 0.3, 0.7, 2.0, 5.0, 9.0];
        let rhos = [
            -(1.0 - 1.0e-12),
            -(1.0 - 1.0e-6),
            -0.999_999,
            -0.99,
            -0.925,
            -0.7,
            -0.5000001,
            -0.5,
            -0.3,
            -1.0e-12,
            1.0e-12,
            0.3,
            0.5,
            0.5000001,
            0.7,
            0.925,
            0.99,
            0.999_999,
            1.0 - 1.0e-6,
            1.0 - 1.0e-12,
        ];
        // The reference errs by its evaluation bound and by its truncation, which the gap to the same panels at half the
        // order bounds. The production value errs by its own per-call bound.
        let check = |h: f64, k: f64, rho: f64| {
            let (reference, _, evaluation) = conditional_reference(h, k, rho, 40);
            let coarse = conditional_reference(h, k, rho, 20).0;
            let production = bivariate_normal_cdf(h, k, rho).unwrap();
            let allowance = production.rounding + evaluation + (reference - coarse).abs();
            ((production.value - reference).abs(), allowance, reference)
        };
        for &h in &bounds {
            for &k in &bounds {
                for &rho in &rhos {
                    let (error, allowance, reference) = check(h, k, rho);
                    assert!(
                        error <= allowance,
                        "h={h} k={k} rho={rho} reference={reference:e} error={error:e} allowance={allowance:e}"
                    );
                }
            }
        }
        // Positive control: a nearly singular correlation with a nearly equal pair. There, the fixed
        // 20-point rule on θ misses the boundary layer at θ = π/2, while the apex tree does not.
        let (h, k, rho) = (0.25, 0.2505, 1.0 - 1.0e-12);
        let (error, allowance, reference) = check(h, k, rho);
        assert!(error <= allowance, "production error={error:e}");
        let fixed = fixed_order_drezner_wesolowsky(h, k, rho, 20);
        assert!(
            (fixed - reference).abs() > allowance,
            "the fixed 20-point rule must fail here: fixed={fixed:e} reference={reference:e}"
        );
    }

    #[test]
    fn near_singular_correlation_approaches_the_limit_at_the_derived_rate() {
        // |Φ₂(ρ) − Φ₂(±1)| ≤ ∫ dr/(2π√(1 − r²)) = acos|ρ|/2π, and Φ₂ is non-decreasing in ρ.
        for &(h, k) in &[(0.4, 0.4), (-1.0, 2.0), (1.3, -0.2), (-2.5, -2.4), (2.0, -2.0)] {
            let upper = bivariate_normal_cdf(h, k, 1.0).unwrap();
            let lower = bivariate_normal_cdf(h, k, -1.0).unwrap();
            for gap in [1.0e-2_f64, 1.0e-6, 1.0e-10, 1.0e-14] {
                let rho = 1.0 - gap;
                let rate = rho.acos() / TAU;
                let near_upper = bivariate_normal_cdf(h, k, rho).unwrap();
                let near_lower = bivariate_normal_cdf(h, k, -rho).unwrap();
                let (upper_slack, lower_slack) =
                    (upper.rounding + near_upper.rounding, lower.rounding + near_lower.rounding);
                assert!(
                    near_upper.value <= upper.value + upper_slack && upper.value - near_upper.value <= rate + upper_slack,
                    "h={h} k={k} gap={gap}"
                );
                assert!(
                    near_lower.value >= lower.value - lower_slack && near_lower.value - lower.value <= rate + lower_slack,
                    "h={h} k={k} gap={gap}"
                );
            }
        }
    }

    #[test]
    fn domain_errors_and_exact_branches() {
        assert_eq!(
            bivariate_normal_cdf(f64::NAN, 0.0, 0.1),
            Err(BivariateNormalError::NanBound { name: "h" })
        );
        assert!(matches!(
            bivariate_normal_cdf(0.0, 0.0, 1.01),
            Err(BivariateNormalError::CorrelationOutsideUnitInterval { .. })
        ));
        assert!(bivariate_normal_cdf(0.0, 0.0, f64::NAN).is_err());
        assert!(bivariate_normal_interval_probability(0.0, f64::NAN, 1.0, 0.2).is_err());
        let (h, k) = (-0.35, 0.8);
        let phi = |x: f64| normal_cdf_and_pdf(x).0;
        assert_eq!(bivariate_normal_cdf(h, k, 0.0).unwrap().value, phi(h) * phi(k));
        assert_eq!(bivariate_normal_cdf(h, f64::INFINITY, 0.7).unwrap().value, phi(h));
        assert_eq!(
            bivariate_normal_cdf(f64::NEG_INFINITY, k, -0.7).unwrap(),
            BoundedProbability { value: 0.0, rounding: 0.0 }
        );
        // Sheppard's closed form at the origin. The reference `¼ + asin(ρ)/2π` errs by the one-ulp `asin`, `2π` and the
        // quotient, `4u` of the quotient, and by the addition's `u`.
        for rho in [-(1.0_f64 - 1.0e-13), -0.7, -0.2, 0.45, 0.8, 1.0 - 1.0e-13] {
            let quotient = rho.asin() / TAU;
            let expected = 0.25 + quotient;
            let reference_rounding = 4.0 * UNIT_ROUNDOFF * quotient.abs() + UNIT_ROUNDOFF * expected;
            let actual = bivariate_normal_cdf(0.0, 0.0, rho).unwrap();
            assert!(
                (actual.value - expected).abs() <= actual.rounding + reference_rounding,
                "rho={rho} actual={actual:?} expected={expected:e}"
            );
        }
    }

    #[test]
    fn interval_probability_retains_upper_tail_mass() {
        // `Φ(−10) − Φ(−12)` at 40 digits (mpmath).
        let truth = 7.619_853_022_384_043_953_895_664e-24;
        for (h, rho, fraction) in [(f64::INFINITY, 0.3, 1.0), (0.0, 0.0, 0.5), (12.0, 1.0, 1.0), (0.0, -1.0, 1.0)] {
            let actual = bivariate_normal_interval_probability(h, 10.0, 12.0, rho).unwrap();
            let target = fraction * truth;
            assert!(
                (actual.value - target).abs() <= actual.rounding + f64::EPSILON * target,
                "h={h} rho={rho} {actual:?} truth={target:e}"
            );
            assert!(actual.rounding <= 1.0e-13 * actual.value, "h={h} rho={rho} {actual:?}");
        }
        let semi_infinite = bivariate_normal_interval_probability(0.0, 10.0, f64::INFINITY, 0.0).unwrap();
        // `Φ(−10)/2` at 40 digits (mpmath).
        let half_tail = 0.5 * 7.619_853_024_160_526_065_973_343e-24;
        assert!((semi_infinite.value - half_tail).abs() <= semi_infinite.rounding + f64::EPSILON * half_tail);
        // The singular orthant is the same mass, `P(−k ≤ X ≤ h)`, taken on the tail side of zero.
        let singular = bivariate_normal_cdf(12.0, -10.0, -1.0).unwrap();
        assert!((singular.value - truth).abs() <= singular.rounding, "{singular:?} truth={truth:e}");
        assert!(singular.rounding <= 1.0e-13 * singular.value, "{singular:?}");
        for &(h, lower, upper, rho) in &[(0.3, -1.0, 0.5, 0.6), (-0.4, 0.2, 2.5, -0.8), (1.1, -3.0, -0.5, 0.95)] {
            let actual = bivariate_normal_interval_probability(h, lower, upper, rho).unwrap();
            let (above, below) = (bivariate_normal_cdf(h, upper, rho).unwrap(), bivariate_normal_cdf(h, lower, rho).unwrap());
            let difference = above.value - below.value;
            let allowed = actual.rounding + above.rounding + below.rounding + UNIT_ROUNDOFF * difference.abs();
            assert!((actual.value - difference).abs() <= allowed, "h={h} [{lower}, {upper}] rho={rho}");
        }
    }

    #[test]
    fn bounds_cover_the_complementary_orthant_identity() {
        // Φ₂(h, k; ρ) + Φ₂(h, −k; −ρ) = Φ(h). A constraint active in one orthant is inactive in the other, so the two take
        // different branches of the tree and their errors do not cancel by construction.
        let bounds = [-8.0_f64, -3.0, -0.7, 0.0, 0.4, 2.0, 6.0];
        let rhos = [
            -(1.0 - 1.0e-15),
            -0.999,
            -0.6,
            -0.2,
            0.2,
            0.500_000_1,
            0.9,
            0.999,
            1.0 - 1.0e-9,
            1.0 - 1.0e-15,
        ];
        // `sign` is the second orthant's correlation over `−ρ`: 1 is the identity, −1 its positive control.
        let violation = |h: f64, k: f64, rho: f64, sign: f64| {
            let first = bivariate_normal_cdf(h, k, rho).unwrap();
            let second = bivariate_normal_cdf(h, -k, -sign * rho).unwrap();
            let total = DoubleDouble::two_sum(first.value, second.value);
            let marginal = normal_cdf_and_pdf(h).0;
            let gap = ((total.high - marginal) + total.low).abs();
            let allowance = first.rounding
                + second.rounding
                + NORMAL_CDF_RELATIVE_ERROR * marginal
                + NORMAL_CDF_UNDERFLOW_FLOOR;
            (gap, allowance)
        };
        let mut control_fails = false;
        for &h in &bounds {
            for &k in &bounds {
                for &rho in &rhos {
                    let (gap, allowance) = violation(h, k, rho, 1.0);
                    assert!(gap <= allowance, "h={h} k={k} rho={rho} gap={gap:e} allowance={allowance:e}");
                    let (gap, allowance) = violation(h, k, rho, -1.0);
                    control_fails |= gap > allowance;
                }
            }
        }
        // Laws whose density `φ₂` at the apex is below the normal range.
        for (h, k, rho) in [
            (-28.2842712474619, -28.284271247461902, 0.0),
            (-7.946773231802449, -39.20266311364966, 0.0),
            (19.196053465598233, -39.59202693279645, -0.5),
            (34.1930535655969, -39.29204693239645, -0.875),
            (39.19201545958627, -39.19205436181838, -0.9999990463256836),
            (-0.03, -0.03, -0.9999990463256836),
        ] {
            let (gap, allowance) = violation(h, k, rho, 1.0);
            assert!(gap <= allowance, "h={h} k={k} rho={rho} gap={gap:e} allowance={allowance:e}");
        }
        assert!(control_fails, "the identity with the second correlation's sign dropped must fail somewhere");
    }
}
