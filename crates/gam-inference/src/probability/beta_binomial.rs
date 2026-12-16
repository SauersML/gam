//! Tails of the binomial and beta-binomial counts at a cost that does not grow
//! with the number of trials, and of the negative-binomial count.
//!
//! For `K | p ~ Binomial(m, p)` the event `K ≤ k` has probability
//! `P(B > p)` with `B ~ Beta(k + 1, m − k)`, so with an independent
//! `p ~ Beta(a, b)` the beta-binomial tail is the sign of one difference,
//!
//! `P(K ≤ k) = P(D > 0)`, `D = logit B − logit p`.
//!
//! A logit-beta variable is a difference of two log-gamma variables, so the
//! characteristic function `φ` of `D` is a product of ratios
//! `Γ(x + it)/Γ(x)`, and the sign probability is the sum
//!
//! `P(D > 0) = ½ + (1/π) Σ_{j≥0} Im φ((j + ½)h)/(j + ½)`,
//!
//! whose error is at most `P(|D| > 2π/h)`. Fifteen terms reach rounding for a
//! nearly normal `D`, whatever `m` is.

use faer::c64;
use gam_linalg::roundoff::UNIT_ROUNDOFF;
use gam_math::probability::standard_normal_quantile;
use gam_math::special::{ln_gamma_binet_remainder, ln_gamma_shift_gap};
use std::f64::consts::{PI, TAU};

use super::count_quantile_bracket_bisect;

/// What is known about the success probability `p` of a binomial row.
#[derive(Clone, Copy, Debug)]
pub(super) enum SuccessLaw {
    /// `p` is known, with odds `p/(1 − p)`.
    Known { odds: f64 },
    /// `p ~ Beta(a, b)`.
    Beta { a: f64, b: f64 },
}

/// Where Stirling's series through `B₁₄` leaves less than a rounding of
/// `ln Γ`: the first omitted term is `0.03 x⁻¹⁵`.
const STIRLING_FROM: f64 = 10.0;

/// `B_{2j}/(2j(2j − 1))` for `j = 1..=7`.
const STIRLING: [f64; 7] = [
    1.0 / 12.0,
    -1.0 / 360.0,
    1.0 / 1260.0,
    -1.0 / 1680.0,
    1.0 / 1188.0,
    -691.0 / 360_360.0,
    1.0 / 156.0,
];

/// `ln Γ(x + it) − ln Γ(x) − it ln x` for `x > 0`, up to a multiple of `2πi`.
fn ln_gamma_turn(x: f64, t: f64) -> c64 {
    let mut base = x;
    let mut recurrence = c64::new(1.0, 0.0);
    while base < STIRLING_FROM {
        recurrence *= c64::new(1.0, t / base);
        base += 1.0;
    }
    let u = t / base;
    let log_modulus = 0.5 * (u * u).ln_1p();
    let angle = u.atan();
    let leading = c64::new(
        base * (log_modulus - u * angle) - 0.5 * log_modulus,
        base * (angle + u * log_modulus - u) - 0.5 * angle + t * (base / x).ln(),
    );
    let remainder = |inverse: c64| {
        let square = inverse * inverse;
        STIRLING
            .iter()
            .rev()
            .fold(c64::new(0.0, 0.0), |tail, &term| tail * square + term)
            * inverse
    };
    leading + remainder(c64::new(1.0, u).inv() / base) - remainder(c64::new(1.0 / base, 0.0))
        - recurrence.ln()
}

/// `(P(D < 0), P(D > 0))` for `D = shift + Σ_rising G(x) − Σ_falling G(x)`,
/// where `G(x)` are independent, each the logarithm of a unit-scale gamma
/// variable of shape `x` minus `ln x`. Both tails are correct to a few
/// roundings of one.
///
/// The sum wraps `D` onto a circle of circumference `2π/h`, so its error is the
/// mass of `D` past `±2π/h`. Chernoff's bound
/// `ln P(D > L) ≤ ln E[e^{sD}] − sL` holds for every `s` below the smallest
/// falling shape and gives an `L` past which that mass is under one rounding.
/// The `s` used is the best one for a normal `D`, or for an exponential tail
/// where that shape comes first.
fn sign_tails(rising: &[f64], falling: &[f64], shift: f64) -> (f64, f64) {
    let digits = -UNIT_ROUNDOFF.ln();
    let variance: f64 = rising
        .iter()
        .chain(falling)
        .map(|x| (1.0 + 0.5 / x) / x)
        .sum();
    let reach = |rising: &[f64], falling: &[f64], shift: f64| {
        let pole = falling.iter().copied().fold(f64::INFINITY, f64::min);
        let tilt = (2.0 * digits / variance)
            .sqrt()
            .min(pole * (1.0 - 1.0 / digits));
        let up: f64 = rising
            .iter()
            .map(|&x| ln_gamma_shift_gap(x, tilt) - tilt * x.ln())
            .sum();
        let down: f64 = falling
            .iter()
            .map(|&x| tilt * x.ln() - ln_gamma_shift_gap(x - tilt, tilt))
            .sum();
        shift + (up + down + digits) / tilt
    };
    let step = TAU / reach(rising, falling, shift).max(reach(falling, rising, -shift));
    let mut sum = 0.0;
    let mut node = 0.5;
    loop {
        let t = node * step;
        let mut exponent = c64::new(0.0, t * shift);
        for &x in rising {
            exponent += ln_gamma_turn(x, t);
        }
        for &x in falling {
            exponent += ln_gamma_turn(x, t).conj();
        }
        let characteristic = exponent.exp();
        sum += characteristic.im / node;
        // `|φ|` falls with `t`; a `NaN` ends the sum too and reaches the caller.
        if !(characteristic.norm() > UNIT_ROUNDOFF) {
            break;
        }
        node += 1.0;
    }
    (0.5 - sum / PI, 0.5 + sum / PI)
}

/// `P(p < B)` for `p ~ Beta(a, b)` minus the same for `p ~ Beta(a + 1, b)`,
/// with `B ~ Beta(c, d)`: the mean of `B^a (1 − B)^b / (a·B(a, b))`.
///
/// The gamma functions of `b`, `c` and `d` are paired so that their logarithms
/// cancel in closed form, and only the shifts by `a ≤ 1` are left to evaluate.
fn lift(a: f64, b: f64, c: f64, d: f64) -> f64 {
    let trials = c + d;
    let all = trials + b;
    let paired = (d - 0.5) * (b * (c / d) / all).ln_1p()
        + b * (-c / all).ln_1p()
        + c * (-b / all).ln_1p()
        + ln_gamma_binet_remainder(d + b)
        + ln_gamma_binet_remainder(trials)
        - ln_gamma_binet_remainder(d)
        - ln_gamma_binet_remainder(all);
    (paired + ln_gamma_shift_gap(c, a) - ln_gamma_shift_gap(all, a) - ln_gamma_shift_gap(1.0, a)
        + ln_gamma_shift_gap(b, a))
    .exp()
}

/// `(P(K ≤ k), P(K > k))` for the count `K` of `trials` with success law `law`,
/// at an integer `0 ≤ k`.
fn count_tails(k: f64, trials: f64, law: SuccessLaw) -> (f64, f64) {
    if k >= trials {
        return (1.0, 0.0);
    }
    let (c, d) = (k + 1.0, trials - k);
    match law {
        SuccessLaw::Known { odds } => {
            let (above, below) = sign_tails(&[c], &[d], (c / d / odds).ln());
            (below, above)
        }
        SuccessLaw::Beta { mut a, mut b } => {
            // A shape under one gives `D` a tail so long that the sum would need
            // `1/shape` terms, so it is raised by one and the difference added.
            let mut lifted = 0.0;
            if a < 1.0 {
                lifted += lift(a, b, c, d);
                a += 1.0;
            }
            if b < 1.0 {
                lifted -= lift(b, a, d, c);
                b += 1.0;
            }
            let (above, below) = sign_tails(&[c, b], &[d, a], (c / d / (a / b)).ln());
            (below + lifted, above - lifted)
        }
    }
}

/// `P(K ≤ k)` for a negative-binomial count with mean `mu` and dispersion `theta`:
/// the probability that a `Beta(theta, k + 1)` variable is below
/// `x = theta/(theta + mu)`.
///
/// A dispersion under one is raised by one, as in [`count_tails`], and
/// `x^θ (1 − x)^(k+1) / (θ·B(θ, k + 1))` added.
pub(super) fn negative_binomial_cdf(k: f64, mu: f64, theta: f64) -> f64 {
    let c = k + 1.0;
    if theta >= 1.0 {
        return sign_tails(&[c], &[theta], (c / mu).ln()).1;
    }
    let lifted = (ln_gamma_shift_gap(c, theta)
        - ln_gamma_shift_gap(1.0, theta)
        - theta * (mu / theta).ln_1p()
        - c * (theta / mu).ln_1p())
    .exp();
    let raised = theta + 1.0;
    sign_tails(&[c], &[raised], (c / mu * (theta / raised)).ln()).1 + lifted
}

/// The smallest `k` with `P(K ≤ k) ≥ p_lo` and the smallest with
/// `P(K > k) ≤ 1 − p_hi`, for a count of `trials ≥ 1` with the given mean and
/// variance. `None` when a tail does not evaluate.
pub(super) fn count_band(
    trials: f64,
    law: SuccessLaw,
    mean: f64,
    variance: f64,
    p_lo: f64,
    p_hi: f64,
) -> Option<(f64, f64)> {
    let smallest = |reached: &dyn Fn(f64) -> f64, p: f64, level: f64| {
        let z = standard_normal_quantile(p).ok()?;
        let seed = (mean + z * variance.sqrt()).floor().clamp(1.0, trials);
        if reached(seed).is_nan() {
            return None;
        }
        let k = count_quantile_bracket_bisect(reached, seed, level);
        // The search takes zero to fall short; only a result of one can hide
        // that it does not.
        Some(if k == 1.0 && reached(0.0) >= level { 0.0 } else { k })
    };
    let lower = if p_lo <= 0.0 {
        0.0
    } else {
        smallest(&|k| count_tails(k, trials, law).0, p_lo, p_lo)?
    };
    let upper = if p_hi >= 1.0 {
        trials
    } else {
        smallest(&|k| -count_tails(k, trials, law).1, p_hi, p_hi - 1.0)?
    };
    Some((lower, upper))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::probability::walked_count_band;

    /// Success laws from well determined to nearly all or nothing.
    fn laws() -> Vec<(f64, f64)> {
        let mut laws = Vec::new();
        for mu in [1.0e-5_f64, 0.003, 0.2, 0.5, 0.93] {
            for share in [0.0, 1.0e-9, 1.0e-4, 0.02, 0.3, 0.9] {
                laws.push((mu, share * mu * (1.0 - mu)));
            }
        }
        laws
    }

    fn success_law(mu: f64, v: f64) -> SuccessLaw {
        if v == 0.0 {
            return SuccessLaw::Known { odds: mu / (1.0 - mu) };
        }
        let precision = mu * (1.0 - mu) / v - 1.0;
        SuccessLaw::Beta { a: mu * precision, b: (1.0 - mu) * precision }
    }

    fn band(m: f64, mu: f64, v: f64, p_lo: f64, p_hi: f64) -> Option<(f64, f64)> {
        let variance = m * mu * (1.0 - mu) + v * m * (m - 1.0);
        count_band(m, success_law(mu, v), m * mu, variance, p_lo, p_hi)
    }

    #[test]
    fn the_sum_gives_the_band_of_the_exact_walk() {
        for m in [1.0, 2.0, 17.0, 300.0, 4000.0] {
            for (mu, v) in laws() {
                for (p_lo, p_hi) in [(0.025, 0.975), (0.21, 0.79), (0.0, 1.0)] {
                    assert_eq!(
                        band(m, mu, v, p_lo, p_hi),
                        walked_count_band(m, success_law(mu, v), p_lo, p_hi),
                        "m = {m}, μ = {mu}, v = {v}, levels {p_lo} and {p_hi}"
                    );
                }
            }
        }
    }

    /// With a uniform `p` every count from zero to `m` is equally likely, and
    /// with `p ~ Beta(1, 2)` the tail is `(m − k)(m − k + 1)/((m + 1)(m + 2))`,
    /// at any number of trials.
    #[test]
    fn tails_match_closed_forms_up_to_the_largest_trial_count() {
        for m in [1.0_f64, 10.0, 1.0e4, 1.0e9, 9.0e15] {
            for share in [0.0, 0.03, 0.5, 0.98] {
                let k = (share * m).floor();
                let rest = (m - k) / (m + 1.0);
                let (_, above) = count_tails(k, m, SuccessLaw::Beta { a: 1.0, b: 1.0 });
                assert!((above - rest).abs() < 1.0e-14, "uniform, m = {m}, k = {k}: {above}");
                let (_, above) = count_tails(k, m, SuccessLaw::Beta { a: 1.0, b: 2.0 });
                let want = rest * ((m - k + 1.0) / (m + 2.0));
                assert!((above - want).abs() < 1.0e-14, "ramp, m = {m}, k = {k}: {above}");
            }
        }
    }

    /// `K > k` when fewer than `theta` of the first `k + theta` trials succeed.
    #[test]
    fn negative_binomial_tails_match_closed_forms() {
        for mu in [3.0_f64, 1.0e4, 1.0e9] {
            for share in [0.1, 1.0, 4.0] {
                let count = (share * mu).floor() + 1.0;
                let geometric = (-count * mu.recip().ln_1p()).exp();
                let got = negative_binomial_cdf(count - 1.0, mu, 1.0);
                assert!((got - (1.0 - geometric)).abs() < 1.0e-13, "θ = 1, μ = {mu}: {got}");
                let missed = (-count * (2.0 / mu).ln_1p()).exp();
                let above = missed * (1.0 + count * (2.0 / (2.0 + mu)));
                let got = negative_binomial_cdf(count - 1.0, mu, 2.0);
                assert!((got - (1.0 - above)).abs() < 1.0e-13, "θ = 2, μ = {mu}: {got}");
            }
        }
    }

    /// `P(K = 0) = (θ/(θ + μ))^θ` at every dispersion, and for `θ = ½` and a large
    /// mean `K/μ` is the square of a normal variable, up to a relative `1/μ`.
    #[test]
    fn negative_binomial_tails_hold_at_every_dispersion() {
        for theta in [1.0e-12_f64, 1.0e-3, 0.3, 0.999, 1.0, 7.0, 1.0e3, 1.0e7, 1.0e15] {
            for mu in [1.0e-3_f64, 0.4, 3.0, 100.0, 1.0e6, 1.0e12] {
                let want = (-theta * (mu / theta).ln_1p()).exp();
                let got = negative_binomial_cdf(0.0, mu, theta);
                assert!((got - want).abs() < 1.0e-14, "θ = {theta}, μ = {mu}: {got} vs {want}");
            }
        }
        for share in [1.0e-3_f64, 0.1, 1.0, 5.0] {
            let got = negative_binomial_cdf((share * 1.0e12).floor(), 1.0e12, 0.5);
            let want = statrs::function::erf::erf((0.5 * share).sqrt());
            assert!((got - want).abs() < 1.0e-10, "share {share}: {got} vs {want}");
        }
    }

    /// With no successes the tail is `P(K = 0) = Γ(b + m)Γ(a + b)/(Γ(b)Γ(a + b + m))`,
    /// which for `b = 1` is `Γ(1 + m)Γ(1 + a)/Γ(1 + a + m)`: shapes far under one
    /// go through the lifted term.
    #[test]
    fn a_shape_far_under_one_keeps_the_atom_at_zero() {
        for a in [1.0e-12_f64, 1.0e-4, 0.3] {
            for m in [1.0_f64, 1.0e3, 1.0e12] {
                let (below, _) = count_tails(0.0, m, SuccessLaw::Beta { a, b: 1.0 });
                let want = (ln_gamma_shift_gap(1.0, a) - ln_gamma_shift_gap(m + 1.0, a)).exp();
                assert!((below - want).abs() < 1.0e-13, "a = {a}, m = {m}: {below} vs {want}");
            }
        }
    }
}
