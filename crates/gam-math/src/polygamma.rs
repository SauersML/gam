//! `ln Γ`'s derivative family: the polygamma functions, their shifted gaps, and
//! Stirling's formula with its remainder.
//!
//! Every kernel here has one shape: walk a unit-step recurrence up to
//! `ASYMPTOTIC_MIN_X`, then sum a Bernoulli series. Where a caller needs a
//! difference of two such functions (a shifted gap, `x ln x − x − lnΓ(x)`), the
//! difference is taken in closed form term by term, so nothing cancels in floating
//! point.

use crate::roundoff::UNIT_ROUNDOFF;
use crate::special::atanh_excess;

/// Derivative orders the kernels carry: `ψ` through `ψ₄`.
const STACK_ORDERS: usize = 5;

/// `B₂, B₄, …, B₂₀`.
const BERNOULLI_EVEN: [f64; 10] = [
    1.0 / 6.0,
    -1.0 / 30.0,
    1.0 / 42.0,
    -1.0 / 30.0,
    5.0 / 66.0,
    -691.0 / 2730.0,
    7.0 / 6.0,
    -3617.0 / 510.0,
    43867.0 / 798.0,
    -174611.0 / 330.0,
];

/// `B₂₂`, the first Bernoulli number the series leave out.
const BERNOULLI_OMITTED: f64 = 854513.0 / 138.0;

/// The least integer from which every kernel's Bernoulli series, cut after `B₂₀`,
/// is exact to rounding.
///
/// The series envelop their functions, so each error is below the first omitted
/// term, `|B₂₂| (22)(23)⋯(21+k)/22 · x^{−(k+22)}` at order `k`. The smallest
/// quantity an order-`k` series is measured against is the Stirling gap's
/// derivative, which leads with `(k!/2) x^{−(k+1)}`, and Binet's remainder, which
/// leads with `1/(12x)`. From here on both ratios are below one unit roundoff.
const ASYMPTOTIC_MIN_X: f64 = {
    let mut x = 1.0_f64;
    loop {
        let mut power_20 = 1.0;
        let mut factor = 0;
        while factor < 20 {
            power_20 *= x;
            factor += 1;
        }
        let mut resolved =
            12.0 * BERNOULLI_OMITTED / (22.0 * 21.0) <= UNIT_ROUNDOFF * power_20;
        let mut order = 0;
        while order < STACK_ORDERS {
            let omitted = BERNOULLI_OMITTED * rising_factorial(22, order) / 22.0;
            resolved = resolved
                && omitted <= UNIT_ROUNDOFF * (0.5 * factorial(order)) * (power_20 * x);
            order += 1;
        }
        if resolved {
            break x;
        }
        x += 1.0;
    }
};

/// `(−1)^{k+1} k!`: the recurrence coefficient of `x^{−(k+1)}` in `ψ_k`.
const RECURRENCE: [f64; STACK_ORDERS] = {
    let mut coefficients = [0.0; STACK_ORDERS];
    let mut order = 0;
    while order < STACK_ORDERS {
        coefficients[order] = polygamma_sign(order) * factorial(order);
        order += 1;
    }
    coefficients
};

/// `(−1)^{k+1} (k − 1)!`: the coefficient of `x^{−k}` in the asymptotic `ψ_k`,
/// `k ≥ 1`. `ψ` leads with `ln x`, so its entry is zero.
const LEADING: [f64; STACK_ORDERS] = {
    let mut coefficients = [0.0; STACK_ORDERS];
    let mut order = 1;
    while order < STACK_ORDERS {
        coefficients[order] = polygamma_sign(order) * factorial(order - 1);
        order += 1;
    }
    coefficients
};

/// `(−1)^{k+1} k!/2`: the coefficient of `x^{−(k+1)}` in the asymptotic `ψ_k`.
const HALF_TERM: [f64; STACK_ORDERS] = {
    let mut coefficients = [0.0; STACK_ORDERS];
    let mut order = 0;
    while order < STACK_ORDERS {
        coefficients[order] = 0.5 * RECURRENCE[order];
        order += 1;
    }
    coefficients
};

/// `(−1)^{k+1} B_{2j} (2j)(2j+1)⋯(2j+k−1)/(2j)`, `j = 1, …, 10`: the Bernoulli
/// tail of the asymptotic `ψ_k` is `x^{−k} Σ_j c_j x^{−2j}`.
const TAIL: [[f64; BERNOULLI_EVEN.len()]; STACK_ORDERS] = {
    let mut coefficients = [[0.0; BERNOULLI_EVEN.len()]; STACK_ORDERS];
    let mut order = 0;
    while order < STACK_ORDERS {
        let mut index = 0;
        while index < BERNOULLI_EVEN.len() {
            let power = 2 * (index + 1);
            coefficients[order][index] =
                polygamma_sign(order) * BERNOULLI_EVEN[index] * rising_factorial(power, order)
                    / power as f64;
            index += 1;
        }
        order += 1;
    }
    coefficients
};

/// `B_{2j}/(2j(2j − 1))`, `j = 1, …, 10`: the tail of `ln Γ` is
/// `x^{−1} Σ_j b_j x^{−2(j−1)}`.
const BINET_TAIL: [f64; BERNOULLI_EVEN.len()] = {
    let mut coefficients = [0.0; BERNOULLI_EVEN.len()];
    let mut index = 0;
    while index < BERNOULLI_EVEN.len() {
        let power = 2 * (index + 1);
        coefficients[index] = BERNOULLI_EVEN[index] / (power * (power - 1)) as f64;
        index += 1;
    }
    coefficients
};

/// `½ ln 2π`, the constant of Stirling's formula.
const HALF_LN_TWO_PI: f64 = 0.918_938_533_204_672_8;

const fn polygamma_sign(order: usize) -> f64 {
    if order % 2 == 1 { 1.0 } else { -1.0 }
}

const fn factorial(n: usize) -> f64 {
    rising_factorial(1, n)
}

const fn rising_factorial(start: usize, len: usize) -> f64 {
    let mut product = 1.0;
    let mut offset = 0;
    while offset < len {
        product *= (start + offset) as f64;
        offset += 1;
    }
    product
}

/// `Σ_j c_j z^{j−1}`.
#[inline(always)]
fn horner(coefficients: &[f64; BERNOULLI_EVEN.len()], z: f64) -> f64 {
    let mut sum = 0.0;
    for coefficient in coefficients.iter().rev() {
        sum = sum * z + coefficient;
    }
    sum
}

/// An `orders`-entry stack of `NaN`, zero past them: every kernel's answer outside
/// its domain.
fn undefined_stack(orders: usize) -> [f64; STACK_ORDERS] {
    std::array::from_fn(|order| if order < orders { f64::NAN } else { 0.0 })
}

/// Digamma `ψ(x) = d/dx ln Γ(x)`, for `x > 0`; `NaN` otherwise.
///
/// Each polygamma function is an entry of [`polygamma_stack`], bit for bit.
#[inline]
pub fn digamma(x: f64) -> f64 {
    polygamma_stack(x, 1)[0]
}

/// Trigamma `ψ₁(x) = d²/dx² ln Γ(x)`, for `x > 0`; `NaN` otherwise.
#[inline]
pub fn trigamma(x: f64) -> f64 {
    polygamma_stack(x, 2)[1]
}

/// Tetragamma `ψ₂(x) = d³/dx³ ln Γ(x)`, for `x > 0`; `NaN` otherwise.
#[inline]
pub fn tetragamma(x: f64) -> f64 {
    polygamma_stack(x, 3)[2]
}

/// Pentagamma `ψ₃(x) = d⁴/dx⁴ ln Γ(x)`, for `x > 0`; `NaN` otherwise.
#[inline]
pub fn pentagamma(x: f64) -> f64 {
    polygamma_stack(x, 4)[3]
}

/// `[ln Γ(x), ψ(x), ψ₁(x), ψ₂(x), ψ₃(x)]`.
pub(crate) fn ln_gamma_derivative_stack(x: f64) -> [f64; 5] {
    let [digamma, trigamma, tetragamma, pentagamma, _] = polygamma_stack(x, 4);
    [
        statrs::function::gamma::ln_gamma(x),
        digamma,
        trigamma,
        tetragamma,
        pentagamma,
    ]
}

/// `[ψ(x), ψ₁(x), …]` through the first `orders` entries (at most five), zero past
/// them; for `x ≤ 0` or non-finite `x` those entries are `NaN`.
///
/// One walk of the recurrence serves every order: a step costs one division
/// whatever the number of orders, and the asymptotic tail is one division and a
/// Horner polynomial in `x⁻²`. A row that needs several derivatives of `ln Γ` at one
/// argument reads them here. The arithmetic of entry `k` does not depend on
/// `orders`.
#[inline(always)]
pub fn polygamma_stack(mut x: f64, orders: usize) -> [f64; 5] {
    let orders = orders.min(STACK_ORDERS);
    if !(x.is_finite() && x > 0.0) {
        return undefined_stack(orders);
    }
    let mut out = [0.0; STACK_ORDERS];
    // ψ_k(x) = ψ_k(x + 1) − (−1)^k k! x^{−(k+1)}.
    while x < ASYMPTOTIC_MIN_X {
        let inverse = 1.0 / x;
        let mut power = inverse;
        for (entry, coefficient) in out[..orders].iter_mut().zip(RECURRENCE) {
            *entry += coefficient * power;
            power *= inverse;
        }
        x += 1.0;
    }
    let inverse = 1.0 / x;
    let inverse_squared = inverse * inverse;
    let mut power = 1.0;
    for (order, entry) in out[..orders].iter_mut().enumerate() {
        let tail = inverse_squared * horner(&TAIL[order], inverse_squared);
        *entry += if order == 0 {
            x.ln() - 0.5 * inverse + tail
        } else {
            power *= inverse;
            power * (LEADING[order] + HALF_TERM[order] * inverse + tail)
        };
    }
    out
}

/// `[ψ(x+s) − ψ(x), ψ₁(x+s) − ψ₁(x), …]` through the first `orders` entries (at
/// most five), zero past them; for `x ≤ 0`, non-finite `x`, or a shift that is
/// negative or non-finite those entries are `NaN`.
///
/// Each gap is correct to a few ulps relative at every `x` and shift, where the
/// difference of two [`polygamma_stack`] values loses about `log₂(x/s)` bits.
/// Integer shifts give the `θ`-derivatives of the negative-binomial normalizer
/// `ln Γ(θ + y) − ln Γ(θ)`, which cancel toward the Poisson limit; the half shift
/// gives the `ν`-derivatives of the Student-t normalizer.
///
/// With `v = 1/x`, `w = 1/(x + s)` and `d = v − w = v·(s w)`, every power
/// difference is `v^n − w^n = d·Q_n`, `Q_n = v Q_{n−1} + w^{n−1}`, a sum of positive
/// terms. The recurrence terms and the two leading asymptotic terms of one order
/// are multiples of `d·Q_n` with the gap's own sign. The Bernoulli tail, below
/// `x^{−2}` of them, is differenced through its divided difference in `x^{−2}`.
#[inline(always)]
pub fn polygamma_shift_gap_stack(mut x: f64, shift: f64, orders: usize) -> [f64; 5] {
    let orders = orders.min(STACK_ORDERS);
    if !(x.is_finite() && x > 0.0 && shift.is_finite() && shift >= 0.0) {
        return undefined_stack(orders);
    }
    let mut out = [0.0; STACK_ORDERS];
    if shift == 0.0 {
        return out;
    }
    // gap_k(x) = gap_k(x + 1) − (−1)^{k+1} k! (v^{k+1} − w^{k+1}).
    while x < ASYMPTOTIC_MIN_X {
        let near = 1.0 / x;
        let far = 1.0 / (x + shift);
        let difference = near * (shift * far);
        let mut far_power = 1.0;
        let mut quotient = 1.0;
        for (entry, coefficient) in out[..orders].iter_mut().zip(RECURRENCE) {
            *entry -= coefficient * (difference * quotient);
            far_power *= far;
            quotient = near * quotient + far_power;
        }
        x += 1.0;
    }
    let (ratio, fraction) = shift_fractions(x, shift);
    let near = 1.0 / x;
    let far = ratio * near;
    let difference = fraction * near;
    let near_squared = near * near;
    let far_squared = far * far;
    let mut far_power = 1.0;
    // `Q_k` and `Q_{k+1}`.
    let mut quotient = 0.0;
    let mut next_quotient = 1.0;
    for (order, entry) in out[..orders].iter_mut().enumerate() {
        // `tail = F(v²)` and `slope = (F(w²) − F(v²))/(w² − v²)` for the order's
        // Bernoulli tail `F(z) = Σ_j c_j z^j`.
        let mut tail = 0.0;
        let mut slope = 0.0;
        for coefficient in TAIL[order].iter().rev() {
            slope = slope * far_squared + tail;
            tail = tail * near_squared + coefficient;
        }
        slope = slope * far_squared + tail;
        tail *= near_squared;
        let tail_gap = far_power * (near + far) * slope;
        *entry += if order == 0 {
            (shift * near).ln_1p() - difference * (HALF_TERM[0] + tail_gap)
        } else {
            -difference
                * ((LEADING[order] + tail) * quotient
                    + HALF_TERM[order] * next_quotient
                    + tail_gap)
        };
        far_power *= far;
        quotient = next_quotient;
        next_quotient = near * quotient + far_power;
    }
    out
}

/// `(x/(x + s), s/(x + s))` without forming a sum that could overflow. The
/// smaller-to-larger ratio is at most one, so both fractions stay resolved.
#[inline(always)]
fn shift_fractions(x: f64, shift: f64) -> (f64, f64) {
    if shift <= x {
        let ratio = shift / x;
        let denominator = 1.0 + ratio;
        (1.0 / denominator, ratio / denominator)
    } else {
        let ratio = x / shift;
        let denominator = 1.0 + ratio;
        (ratio / denominator, 1.0 / denominator)
    }
}

/// `ln Γ(x + s) − ln Γ(x)` for `x > 0` and finite `s ≥ 0`, `NaN` otherwise: the
/// value above [`polygamma_shift_gap_stack`]'s digamma gap.
///
/// Two separate `ln Γ` values of size `x ln x` leave an absolute error of about
/// `x ln x · ε` on an `s ln x` difference (`2·10⁻⁸` at `x = 10⁸, s = 3`). Past the
/// asymptotic switch Stirling's series is differenced in closed form,
/// `s ln x + (x + s − ½) ln(1 + s/x) − s + Σ_j B_{2j}/(2j(2j−1)) x^{1−2j} δ_{2j−1}`
/// with `δ_m = (1 + s/x)^{−m} − 1`, which is within a few ulps of
/// `max(|gap|, 1)`. Below it the recurrence removes `ln(1 + s/x_k)` per unit
/// step: steps with `s/x_k < 1` are multiplied together as `Π(1 + t_k) − 1`
/// and taken through one `ln_1p`, the rest are summed as `ln_1p(t_k)` (or
/// `ln s − ln x_k` once `s/x_k` overflows). That subtraction can cancel against
/// the Stirling part, so there the error is about `10⁻¹⁴ · max(|gap|, 1)`.
#[inline]
pub fn ln_gamma_shift_gap(x: f64, shift: f64) -> f64 {
    ln_gamma_shift_gap_with_error(x, shift).0
}

/// [`ln_gamma_shift_gap`] with a bound on its error: the first-omitted Stirling
/// remainder and an arithmetic allowance based on the uncancelled terms. This is
/// used when a root residual must account for its normalization rather than treating
/// a log-gamma difference as one correctly rounded logarithm. The analytic
/// remainder is the sum of the first omitted alternating Stirling terms,
/// bounded at the smaller argument x. The arithmetic allowance uses the
/// uncancelled magnitude and 256 roundings: at most `ASYMPTOTIC_MIN_X` recurrence
/// steps (five operations each), 20 two-operation delta updates, 10 three-operation
/// tail updates, logarithms, products and compensated final assembly. libm 0.2.16
/// log.rs and log1p.rs document errors below one ulp; two unit roundoffs per
/// logarithm are included. This is a floating-point allowance, not interval
/// arithmetic with directed rounding of the allowance itself.
pub(crate) fn ln_gamma_shift_gap_with_error(mut x: f64, shift: f64) -> (f64, f64) {
    if !(x.is_finite() && x > 0.0 && shift.is_finite() && shift >= 0.0) {
        return (f64::NAN, f64::NAN);
    }
    if shift == 0.0 {
        return (0.0, 0.0);
    }
    let mut recurrence = 0.0;
    let mut small_product_minus_one: f64 = 0.0;
    while x < ASYMPTOTIC_MIN_X {
        let t = shift / x;
        if t < 1.0 {
            small_product_minus_one += (1.0 + small_product_minus_one) * t;
        } else if t.is_finite() {
            recurrence += libm::log1p(t);
        } else {
            recurrence += libm::log(shift) - libm::log(x);
        }
        x += 1.0;
    }
    recurrence += libm::log1p(small_product_minus_one);
    let mut delta = [0.0; 2 * BERNOULLI_EVEN.len()];
    let (ratio, fraction) = shift_fractions(x, shift);
    for m in 1..delta.len() {
        delta[m] = ratio * delta[m - 1] - fraction;
    }
    let inverse = 1.0 / x;
    let inverse_squared = inverse * inverse;
    let mut tail = 0.0;
    for (index, coefficient) in BINET_TAIL.iter().enumerate().rev() {
        tail = tail * inverse_squared + coefficient * delta[2 * index + 1];
    }
    let terms = [
        shift * libm::log(x),
        // x+shift can overflow although the gap is finite (MAX, 1e292).
        (x - 0.5) * libm::log1p(shift * inverse),
        shift * libm::log1p(shift * inverse),
        -shift,
        inverse * tail,
        -recurrence,
    ];
    let mut sum = crate::sparse_grid::CompensatedSum::default();
    for term in terms {
        sum.add(term);
    }
    let magnitude = terms.iter().map(|x| x.abs()).sum::<f64>();
    let remainder = 2.0 * (BERNOULLI_OMITTED / (22.0 * 21.0)) * inverse.powi(21);
    (
        sum.value(),
        remainder
            + crate::roundoff::accumulation_growth(256) * magnitude
            + 256.0 * crate::double_double::SMALLEST_SUBNORMAL,
    )
}

/// Binet's remainder `r(x) = lnΓ(x) − (x − ½) ln x + x − ½ ln 2π` of Stirling's
/// formula, for `x > 0`; `NaN` otherwise. Correct to a few ulps relative from
/// `x = 1` on and to about 17 ulps just below it, where the formula cancels
/// `O(x ln x)` magnitudes down to `r(x) ≈ 1/(12x)`.
#[inline]
pub fn ln_gamma_binet_remainder(x: f64) -> f64 {
    binet_walk(x, 0).0
}

/// The Stirling gap `g(x) = x ln x − x − lnΓ(x) = ½ ln x − ½ ln 2π − r(x)` for
/// `x > 0`, `NaN` otherwise; correct to a few ulps of `½|ln x| + ½ ln 2π + r(x)`,
/// where forming it from `lnΓ` cancels `O(x ln x)` magnitudes. The three terms
/// cancel only where `g` crosses zero, near `x = 2π`.
#[inline]
pub fn stirling_gap(x: f64) -> f64 {
    stirling_gap_stack(x, 0).0
}

/// [`stirling_gap`] and its derivatives `[g′(x), g″(x), …]` through the first
/// `orders` entries (at most five), zero past them; for `x ≤ 0` or non-finite `x`
/// the value and those entries are `NaN`. Entry `m` is `D^m ln x − ψ_m(x)`, laid out
/// as [`polygamma_stack`] lays out `ψ_m`.
///
/// Where a likelihood carries `x ln x − x − lnΓ(x)` (the Gamma shape, the Beta
/// precision), its derivatives formed from [`polygamma_stack`] cancel
/// `O(x^{−m})` magnitudes down to `O(x^{−m−1})`; here every entry is correct to
/// a few ulps relative. The entries come from one walk, and none depends on
/// `orders`.
#[inline(always)]
pub fn stirling_gap_stack(x: f64, orders: usize) -> (f64, [f64; 5]) {
    let (remainder, derivatives) = binet_walk(x, orders);
    (0.5 * x.ln() - HALF_LN_TWO_PI - remainder, derivatives)
}

/// Binet's remainder `r(x)` and the first `orders` derivatives of
/// `½ ln x − r(x)`, which are the Stirling gap's.
///
/// `r` is completely monotone and satisfies `r(x) = r(x + 1) + t(x)` with
/// `t(x) = (x + ½) ln(1 + 1/x) − 1`. In `u = 1/(2x + 1)`, `v = 1/x`,
/// `v′ = 1/(x + 1)`, `p = v v′` and `s = v + v′`,
///
/// - `t = atanh(u)/u − 1` ([`atanh_excess`] at `u²`) and `t′ = −2u(p/4 − t)`, where
///   `p/4 = u²/(1 − u²)` is about three times `t`;
/// - `t″ = p²/2`, `t‴ = −p² s`, `t⁗ = p²(3v² + 4p + 3v′²)` and
///   `t⁽⁵⁾ = −6 p² s (2v² + p + 2v′²)`, each one product of positive terms.
///
/// Below `x = 1`, where `u²` leaves the series' range, `t` and `t′` are formed from
/// `ln(1 + 1/x) = −ln(x v′)` itself (finite down to the smallest subnormal `x`).
/// Next to `x = 1` that `t` cancels to a twenty-fifth of its terms, which costs
/// `r` about 17 ulps there; the derivatives' `1/(2x)` keeps them to a few.
///
/// From the asymptotic switch on, `r` is its Bernoulli series. The derivatives of
/// `½ ln x`, of every step and of the series' leading term share the sign
/// `(−1)^m` at entry `m`, so the sums do not cancel.
#[inline(always)]
fn binet_walk(x: f64, orders: usize) -> (f64, [f64; STACK_ORDERS]) {
    let orders = orders.min(STACK_ORDERS);
    if !(x.is_finite() && x > 0.0) {
        return (f64::NAN, undefined_stack(orders));
    }
    let mut remainder = 0.0;
    let mut out = [0.0; STACK_ORDERS];
    let inverse = 1.0 / x;
    let mut shifted = x;
    let mut near = inverse;
    while shifted < ASYMPTOTIC_MIN_X {
        let next = shifted + 1.0;
        let twice_middle = shifted + next;
        // One division for both reciprocals.
        let reciprocal = 1.0 / (next * twice_middle);
        let far = reciprocal * twice_middle;
        let product = near * far;
        let sum = near + far;
        let (step, slope) = if shifted < 1.0 {
            let log_ratio = -(shifted * far).ln();
            ((shifted + 0.5) * log_ratio - 1.0, 0.5 * sum - log_ratio)
        } else {
            let u = reciprocal * next;
            let step = atanh_excess(u * u);
            (step, 2.0 * u * (0.25 * product - step))
        };
        remainder += step;
        if orders > 0 {
            out[0] += slope;
        }
        if orders > 1 {
            let product_squared = product * product;
            out[1] -= 0.5 * product_squared;
            if orders > 2 {
                out[2] += product_squared * sum;
            }
            if orders > 3 {
                let squares = near * near + far * far;
                out[3] -= product_squared * (3.0 * squares + 4.0 * product);
                if orders > 4 {
                    out[4] += 6.0 * product_squared * sum * (2.0 * squares + product);
                }
            }
        }
        shifted = next;
        near = far;
    }
    let near_squared = near * near;
    remainder += near * horner(&BINET_TAIL, near_squared);
    let mut tail_power = near_squared;
    let mut inverse_power = inverse;
    for (order, entry) in out[..orders].iter_mut().enumerate() {
        *entry -= tail_power * horner(&TAIL[order], near_squared);
        *entry -= HALF_TERM[order] * inverse_power;
        tail_power *= near;
        inverse_power *= inverse;
    }
    (remainder, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ln_gamma_derivative_stack_known_values_at_1() {
        let s = ln_gamma_derivative_stack(1.0);
        // ln Γ(1) = 0; statrs uses Lanczos so the result is within ULP noise
        assert!(s[0].abs() < 1e-14, "ln_gamma(1) must be ~0, got {}", s[0]);
        // ψ₀(1) = -γ  (Euler–Mascheroni)
        let euler_mascheroni = 0.577_215_664_901_532_9_f64;
        assert!(
            (s[1] + euler_mascheroni).abs() < 1e-10,
            "digamma(1) ≈ -{euler_mascheroni:.6}, got {}",
            s[1]
        );
        // ψ₁(1) = π²/6
        let pi2_6 = std::f64::consts::PI * std::f64::consts::PI / 6.0;
        assert!(
            (s[2] - pi2_6).abs() < 1e-10,
            "trigamma(1) ≈ {pi2_6:.6}, got {}",
            s[2]
        );
    }

    #[test]
    fn ln_gamma_derivative_stack_known_values_at_2() {
        let s = ln_gamma_derivative_stack(2.0);
        // ln Γ(2) = ln(1) = 0 exactly
        assert!(s[0].abs() < 1e-14, "ln_gamma(2) must be 0, got {}", s[0]);
        // ψ₀(2) = 1 − γ (recurrence: ψ₀(x+1) = ψ₀(x) + 1/x)
        let euler_mascheroni = 0.577_215_664_901_532_9_f64;
        let digamma_2 = 1.0 - euler_mascheroni;
        assert!(
            (s[1] - digamma_2).abs() < 1e-10,
            "digamma(2) ≈ {digamma_2:.6}, got {}",
            s[1]
        );
    }

    /// `ψ_k(x+s) − ψ_k(x)` against 60-digit `mpmath` values across the
    /// recurrence/asymptotic switch, for shifts below, near and far above `x`, deep
    /// in the Student-t Gaussian limit (`x = ν/2`, half shift; `ln ν = 17.70` is
    /// `x = 2.44·10⁷`) and deep in the negative-binomial Poisson limit (`x = θ = 10⁸` with a
    /// count `s = y = 3`), where the difference of two digammas keeps about
    /// eight digits.
    #[test]
    fn polygamma_shift_gap_matches_high_precision_references() {
        const REFERENCES: [(f64, f64, [f64; 5]); 24] = [
            (0.03, 0.5, [3.203962927515465354e1, -1.108216193141883652e3, 7.4062072095399956908e4, -7.4073358559239705465e6, 9.8765376546290203606e8]),
            (0.5, 0.5, [1.3862943611198906188, -3.2898681336964528729, 1.4424682837915131425e1, -9.0915151631735608087e1, 7.4658798370322634696e2]),
            (1.0, 0.5, [6.1370563888010938117e-1, -7.1013186630354712706e-1, 1.5753171620848685752, -5.0848483682643919127, 2.1412016296773653041e1]),
            (3.7, 0.5, [1.4418535192508819002e-1, -4.1372916938637520346e-2, 2.3630458175422828735e-2, -2.0153376495578495503e-2, 2.281893286763947146e-2]),
            (19.75, 0.5, [2.5636814596444142669e-2, -1.3142768926585609018e-3, 1.347313104225428014e-4, -2.0714308420636192681e-5, 4.245611132991352318e-6]),
            (20.0, 0.5, [2.5312402465497531231e-2, -1.2812305052421270327e-3, 1.296826299469204848e-4, -1.9686040254261824038e-5, 3.9838645959225312368e-6]),
            (20.5, 0.5, [2.4687597534502468769e-2, -1.2187694947578729673e-3, 1.203173700530795152e-4, -1.7813959745738175962e-5, 3.5161354040774687632e-6]),
            (137.25, 0.5, [3.6496228835637444387e-3, -2.6639405679585358511e-5, 3.8889254842790333176e-7, -8.5157817978979074043e-9, 2.4863182550889251633e-10]),
            (2.5e7, 0.5, [2.00000002e-8, -8.00000016e-16, 6.400000192e-23, -7.6800003072e-30, 1.22880006144e-36]),
            (2.4411730862068e7, 0.5, [2.0481956316231987033e-8, -8.3902106908007068881e-16, 6.8739171541185058233e-23, -8.4474762523231734664e-30, 1.3841667166599221186e-36]),
            (1.0e12, 0.5, [5.00000000000125e-13, -5.0000000000025e-25, 1.00000000000075e-36, -3.000000000003e-48, 1.2000000000015e-59]),
            (1.0e100, 0.5, [4.9999999999999999205e-101, -4.999999999999999841e-201, 9.9999999999999995229e-301, 0.0, 0.0]),
            (12.75, 0.5, [3.9984031845237976839e-2, -3.1961727135537681175e-3, 5.1077728883217712234e-4, -1.2239188104451383656e-4, 3.9087840842694281873e-5]),
            (13.0, 0.5, [3.9200637965766698079e-2, -3.0722038257455758623e-3, 4.8136137580326374164e-4, -1.1308857430556897264e-4, 3.5411210831751721029e-5]),
            (13.5, 3.0, [2.0755572034771144894e-1, -1.4405541923609371719e-2, 2.0059926280344770313e-3, -4.2032198823000318260e-4, 1.1779209580488804116e-4]),
            (12.75, 40.0, [1.4502518756312861577, -6.2449253797903777262e-2, 6.2865725843239870417e-3, -1.0703597060592771024e-3, 2.6417210745913359824e-4]),
            (0.03, 1.0, [3.3333333333333334567e1, -1.1111111111111111933e3, 7.4074074074074082298e4, -7.4074074074074085039e6, 9.8765432098765450374e8]),
            (1.0, 3.0, [1.8333333333333333333, -1.3611111111111111111, 2.3240740740740740741, -6.4490740740740740741, 2.4848765432098765432e1]),
            (3.7, 17.0, [1.8386311354792204527, -2.6054300883356516719e-1, 9.2946067996035776598e-2, -5.803686711730261023e-2, 5.3002647722389986814e-2]),
            (19.75, 2.0, [9.8825682476742412689e-2, -4.8862349008584845848e-3, 4.8347393507043446939e-4, -7.1800332361523576081e-5, 1.4225936548352248144e-5]),
            (137.25, 40.0, [2.5658096912712086343e-1, -1.6548881373862945753e-3, 2.1464201686552508135e-5, -4.1985640675823273367e-7, 1.1008708911580509542e-8]),
            (5.0, 1.0e6, [1.2309397389522390328e1, -2.2132195574161530519e-1, 4.8789732244114505725e-2, -2.1427828192755073022e-2, 1.4063191342112799854e-2]),
            (1.0e8, 3.0, [2.9999999700000005e-8, -2.9999999400000015e-16, 5.999999820000006e-24, -1.799999928000003e-31, 7.199999640000018e-39]),
            (1.0e12, 250.0, [2.4999999996887500001e-10, -2.4999999993775000002e-22, 4.9999999981325000006e-34, -1.4999999992530000003e-45, 5.9999999962650000019e-57]),
        ];
        let mut worst = 0.0_f64;
        for (x, shift, reference) in REFERENCES {
            let gaps = polygamma_shift_gap_stack(x, shift, STACK_ORDERS);
            for order in 0..STACK_ORDERS {
                if reference[order] == 0.0 {
                    // Below the f64 range: the gap underflows with its reference.
                    assert_eq!(gaps[order], 0.0, "x={x:e} s={shift:e} order={order}");
                    continue;
                }
                let relative = (gaps[order] - reference[order]).abs() / reference[order].abs();
                worst = worst.max(relative);
                assert!(
                    relative <= 8.0 * f64::EPSILON,
                    "x={x:e} s={shift:e} order={order}: gap={:+.17e} reference={:+.17e} relative error {relative:e}",
                    gaps[order],
                    reference[order]
                );
            }
            assert_eq!(polygamma_shift_gap_stack(x, shift, 1)[0], gaps[0]);
        }
        eprintln!("shift polygamma gap: worst relative error {worst:e}");
        // A zero count is an exact zero gap at every order.
        assert!(polygamma_shift_gap_stack(7.0, 0.0, STACK_ORDERS).iter().all(|&g| g == 0.0));
        // The cancelling difference this kernel replaces, at the NB Poisson limit.
        let naive = polygamma_stack(1.0e8 + 3.0, 1)[0] - polygamma_stack(1.0e8, 1)[0];
        assert!(
            ((naive - 2.9999999700000005e-8) / 2.9999999700000005e-8).abs() > 1.0e-10,
            "the direct digamma difference was expected to cancel: {naive:e}"
        );
        assert!(polygamma_shift_gap_stack(1.0, -1.0, 2)[..2].iter().all(|g| g.is_nan()));
        assert!(polygamma_shift_gap_stack(1.0, f64::NAN, 2)[..2].iter().all(|g| g.is_nan()));
        assert!(polygamma_shift_gap_stack(0.0, 1.0, 2)[..2].iter().all(|g| g.is_nan()));
    }

    #[test]
    fn ln_gamma_shift_gap_preserves_finite_results_when_argument_sum_overflows() {
        // mpmath at 400 digits and exact binary64 input arguments.
        for (x, shift, expected) in [
            (f64::MAX, 1.0e292, 7.09782712893384e294),
            (f64::MAX, 0.5, 354.891356446692),
            (f64::MAX, 1.0, 709.782712893384),
            (1.0e300, 1.0e285, 6.907755278982137e287),
        ] {
            let (value, error) = ln_gamma_shift_gap_with_error(x, shift);
            assert!((value-expected).abs() <= 8.0 * f64::EPSILON * expected.abs(),
                "x={x}, shift={shift}: {value} vs {expected}");
            assert!((value-expected).abs() <= error);
            assert_eq!(ln_gamma_shift_gap(x, shift), value);
        }
    }

    /// `ln Γ(x + s) − ln Γ(x)` against 50-digit references (mpmath `loggamma`),
    /// to a few ulps of `max(|gap|, 1)`, including the NB Poisson limit where two
    /// separate `ln Γ` values of size `x ln x` would leave a `10⁻⁸`–`10⁻³` error.
    #[test]
    fn ln_gamma_shift_gap_matches_high_precision_references() {
        const REFERENCES: [(f64, f64, f64); 10] = [
            (0.03, 1.0, -3.5065578973199817136),
            (1.0, 3.0, 1.7917594692280550008),
            (3.7, 17.0, 40.00359240394925555),
            (19.75, 2.0, 6.01569973802383818),
            (137.25, 40.0, 202.07709097510874743),
            (5.0, 1.0e6, 12815570.468656571118),
            (1.0e8, 3.0, 55.262042261857096166),
            (1.0e12, 250.0, 6907.7552790132620521),
            (1.0, 1.0, 0.0),
            // `s/x` overflows on the first recurrence step.
            (1.0e-300, 1.0e10, 220258508598.03505357),
        ];
        for (x, shift, reference) in REFERENCES {
            let gap = ln_gamma_shift_gap(x, shift);
            let error = (gap - reference).abs() / reference.abs().max(1.0);
            assert!(
                error <= 8.0 * f64::EPSILON,
                "x={x:e} s={shift:e}: gap={gap:+.17e} reference={reference:+.17e} error {error:e}"
            );
        }
        assert_eq!(ln_gamma_shift_gap(7.0, 0.0), 0.0);
        assert!(ln_gamma_shift_gap(1.0, -1.0).is_nan());
        assert!(ln_gamma_shift_gap(0.0, 1.0).is_nan());
        assert!(ln_gamma_shift_gap(1.0, f64::INFINITY).is_nan());
    }

    /// `g(x) = x ln x − x − lnΓ(x)` and `g⁽ᵐ⁺¹⁾ = D^m ln x − ψ_m` against
    /// 450-digit `mpmath` values, on both sides of the recurrence/asymptotic
    /// switch and at the large shapes of the Gamma/Beta σ → 0 limit (#4252).
    /// `g` itself is the sum `½ ln x − ½ ln 2π − r(x)`, which crosses zero near
    /// `x = 2π`, so its error is bounded against the magnitudes of those three
    /// terms; every derivative and Binet's remainder `r` are bounded relative.
    #[test]
    fn stirling_gap_matches_high_precision_references() {
        const REFERENCES: [(f64, f64, [f64; 5], f64); 15] = [
            (12.75, 3.4729249273219005793e-1, [3.9727995203079684102e-2, -3.1560531068831242886e-3, 5.0135082960621120701e-4, -1.1943981412719651259e-4, 3.7932628832253555201e-5], 6.5346098653547766990e-3),
            (13.0, 3.5712715133809141918e-1, [3.8954344152391385982e-2, -3.0343515042470232289e-3, 4.7263819827789506508e-4, -1.1040910793995727742e-4, 3.4382755429673350472e-5], 6.4089941880042070684e-3),
            (13.5, 3.7623459725447968296e-1, [3.7494034169471716618e-2, -2.8111505275042963695e-3, 4.2146813585682789652e-4, -9.4768590108751383799e-5, 2.8407285962130662739e-5], 6.1717122630394576475e-3),
            (0.03, -3.6251677803620114007, [3.0355696523298783357e1, -1.079353402693146266e3, 7.2965182931559237228e4, -7.3333391325171916858e6, 9.802469351093043739e8], 9.5295029849734780211e-1),
            (0.5, -1.4189385332046727418, [1.27036284546147817, -2.9348022005446793094, 1.2828796644234319996e1, -8.1409091034002437236e1, 6.7547424982666722519e2], 1.5342640972002734529e-1),
            (1.0, -1.0, [5.7721566490153286061e-1, -6.4493406684822643647e-1, 1.4041138063191885708, -4.4939394022668291491, 1.8886266123440878232e1], 8.106146679532725822e-2),
            (3.7, -2.872408939597264835e-1, [1.4117928028866736741e-1, -3.9767587399768044864e-2, 2.2349289736589102586e-2, -1.8794883366312302016e-2, 2.1024285764506951045e-2], 2.2468770580143145898e-2),
            (19.75, 5.6841916349807022895e-1, [2.5530041968267203351e-2, -1.3034693146732710269e-3, 1.3309063195433357712e-4, -2.0382266546174915078e-5, 4.1616249281983902554e-6], 4.219048970822466934e-3),
            (20.0, 5.7476128388032583248e-1, [2.5208281311841942558e-2, -1.2708229352031198315e-3, 1.2812240231465459343e-4, -1.9374221339638914594e-5, 3.9059777263966684707e-6], 4.1663196919969224575e-3),
            (20.5, 5.8720919142863302644e-1, [2.4588491436715912341e-2, -1.2091046250829440184e-3, 1.1890378188587807055e-4, -1.753832835543991611e-5, 3.4489639504833312174e-6], 4.0647184388754790051e-3),
            (137.25, 1.5413563435229264444, [3.6474110114281494126e-3, -2.6607174691048028222e-5, 3.8818805467203232613e-7, -8.4952504216075415771e-9, 2.4788388398388202731e-10], 6.0716346722082022302e-4),
            (2.5e7, 7.5982546548782313515, [2.0000000133333333333e-8, -8.0000001066666666667e-16, 6.400000128e-23, -7.6800002048e-30, 1.22880004096e-36], 3.3333333333333331556e-9),
            (1.0e10, 1.0593986931757222345e1, [5.0000000000833333333e-11, -5.0000000001666666667e-21, 1.00000000005e-30, -3.0000000002e-40, 1.2000000001e-49], 8.3333333333333333333e-12),
            (1.0e12, 1.2896572024759518029e1, [5.0000000000008333333e-13, -5.0000000000016666667e-25, 1.0000000000005e-36, -3.000000000002e-48, 1.200000000001e-59], 8.3333333333333333333e-14),
            (1.0e100, 1.1421031611649761147e2, [4.9999999999999999205e-101, -4.999999999999999841e-201, 9.9999999999999995229e-301, 0.0, 0.0], 8.3333333333333332008e-102),
        ];
        let mut worst = 0.0_f64;
        for (x, gap, derivatives, binet) in REFERENCES {
            let remainder = ln_gamma_binet_remainder(x);
            let relative = ((remainder - binet) / binet).abs();
            worst = worst.max(relative);
            assert!(
                relative <= 8.0 * f64::EPSILON,
                "x={x:e}: Binet remainder {remainder:+.17e} reference {binet:+.17e}"
            );
            let value = stirling_gap(x);
            let magnitude = 0.5 * x.ln().abs() + HALF_LN_TWO_PI + binet;
            assert!(
                (value - gap).abs() <= 8.0 * f64::EPSILON * magnitude,
                "x={x:e}: g={value:+.17e} reference={gap:+.17e}"
            );
            let (stack_value, stack) = stirling_gap_stack(x, STACK_ORDERS);
            assert_eq!(stack_value, value, "x={x:e}: the stack carries the gap itself");
            for order in 0..STACK_ORDERS {
                if derivatives[order] == 0.0 {
                    // Below the f64 range: the entry underflows with its reference.
                    assert_eq!(stack[order], 0.0, "x={x:e} order={order}");
                    continue;
                }
                let relative =
                    (stack[order] - derivatives[order]).abs() / derivatives[order].abs();
                worst = worst.max(relative);
                assert!(
                    relative <= 8.0 * f64::EPSILON,
                    "x={x:e} order={order}: g={:+.17e} reference={:+.17e} relative error {relative:e}",
                    stack[order],
                    derivatives[order]
                );
            }
            for orders in 1..STACK_ORDERS {
                let (_, partial) = stirling_gap_stack(x, orders);
                assert_eq!(partial[..orders], stack[..orders], "x={x:e} orders={orders}");
                assert!(partial[orders..].iter().all(|&entry| entry == 0.0));
            }
        }
        eprintln!("Stirling gap: worst relative error {worst:e}");
        // The cancelling forms this kernel replaces, at a Gamma shape of 1e10.
        let x = 1.0e10_f64;
        let naive_first = x.ln() - digamma(x);
        assert!(
            ((naive_first - 5.0000000000833333333e-11) / 5.0000000000833333333e-11).abs() > 1.0e-9,
            "ln x − ψ(x) was expected to cancel at x={x:e}: {naive_first:e}"
        );
        assert!(stirling_gap_stack(0.0, 2).1[..2].iter().all(|g| g.is_nan()));
        assert!(stirling_gap_stack(f64::INFINITY, 2).1[..2].iter().all(|g| g.is_nan()));
        assert!(stirling_gap(0.0).is_nan());
        assert!(ln_gamma_binet_remainder(-1.0).is_nan());
    }

    #[test]
    fn finite_arguments_keep_the_gap_when_their_sum_overflows() {
        let gap = polygamma_shift_gap_stack(1.0e308, 1.0e308, 2);
        assert!((gap[0] - 2.0_f64.ln()).abs() < 1.0e-14);
        // At this scale the asymptotic remainder is unrepresentably small:
        // psi_1(2x)-psi_1(x) = -1/(2x) to f64 rounding.
        assert!((gap[1] / -5.0e-309 - 1.0).abs() < 1.0e-14, "{gap:?}");
    }

    #[test]
    fn zero_shift_is_exact_even_at_subnormal_arguments() {
        for x in [f64::from_bits(1), f64::MIN_POSITIVE, 1.0, 1.0e308] {
            assert_eq!(polygamma_shift_gap_stack(x, 0.0, STACK_ORDERS), [0.0; STACK_ORDERS]);
            assert_eq!(ln_gamma_shift_gap(x, 0.0), 0.0);
        }
    }

    /// The switch is where the first omitted Bernoulli term falls below rounding at
    /// every order, and one unit earlier some order is not yet resolved.
    #[test]
    fn asymptotic_switch_is_the_least_resolved_integer() {
        let resolved = |x: f64| {
            (0..STACK_ORDERS).all(|order| {
                BERNOULLI_OMITTED * rising_factorial(22, order) / 22.0 / x.powi(21)
                    <= UNIT_ROUNDOFF * 0.5 * factorial(order)
            }) && 12.0 * BERNOULLI_OMITTED / (22.0 * 21.0) / x.powi(20) <= UNIT_ROUNDOFF
        };
        assert!(resolved(ASYMPTOTIC_MIN_X));
        assert!(!resolved(ASYMPTOTIC_MIN_X - 1.0));
    }
}
