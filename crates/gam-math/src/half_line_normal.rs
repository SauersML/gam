//! Posterior moments of a mean whose linear predictor is confined to a half-line.
//!
//! `1/η` and `η^{-1/2}` are means for `η > 0` only, and `e^η` is a probability for
//! `η < 0` only. A normal posterior `N(m, s²)` crosses that boundary: `1/η` then has
//! no mean, and `E[e^η]` can exceed one. The law used here stays inside:
//!
//! ```text
//! p(x) = [φ_s(x − m) − φ_s(x + m)] / erf(m/(√2 s)),   x > 0, m > 0,
//! ```
//!
//! with `x` the distance of `η` from the boundary. It is the law at time `s²` of a
//! Brownian motion that starts at `m`, is killed at zero, and survived. It is the
//! normal density times `1 − e^{−2mx/s²}`, normalised, so it differs from the normal by
//! terms of order `e^{−m²/2s²}` and every moment keeps the normal's expansion in `s/m`.
//! At `s = 0` each moment is the plug-in.
//!
//! The density falls to zero at the boundary, as a likelihood does that rules the
//! boundary out: the gamma's at `η = 0`, and the binomial's at `μ = 1` once a trial has
//! failed. The likelihood of an inverse Gaussian, and of trials that all succeeded, stays
//! positive there, and the law puts too little mass beside the boundary.
//!
//! Every routine requires `m > 0` and `s ≥ 0`.

use std::f64::consts::{FRAC_1_SQRT_2, SQRT_2};

use crate::gaussian_reciprocal::{
    gaussian_window_half_width, positive_part_inverse_sqrt_normal_jet,
    principal_value_inverse_normal_jet, window_rule,
};
use crate::probability::{erfcx_nonnegative, normal_cdf, normal_pdf};

/// From this `m/s` on the law is the normal to double precision:
/// `erfc(m/(√2 s)) < 5·10⁻²³`.
const CLEAR_OF_BOUNDARY: f64 = 7.0 * SQRT_2;

/// `E[1/x]` and its first three `m`-derivatives.
///
/// The odd extension of `1/x` is `1/x`, so the integral over the law is the principal
/// value over the whole normal, divided by the law's mass.
pub fn inverse_mean_jet(m: f64, s: f64) -> [f64; 4] {
    per_mass(principal_value_inverse_normal_jet(m, s), m, s)
}

/// `E[x^{-1/2}]` and its first three `m`-derivatives.
pub fn inverse_sqrt_mean_jet(m: f64, s: f64) -> [f64; 4] {
    let direct = positive_part_inverse_sqrt_normal_jet(m, s);
    let mirrored = positive_part_inverse_sqrt_normal_jet(-m, s);
    let sign = [-1.0, 1.0, -1.0, 1.0];
    per_mass(std::array::from_fn(|j| direct[j] + sign[j] * mirrored[j]), m, s)
}

/// The `m`-jet of `n(m)/erf(m/(√2 s))` from the jet of `n`.
fn per_mass(n: [f64; 4], m: f64, s: f64) -> [f64; 4] {
    if m >= CLEAR_OF_BOUNDARY * s {
        return n;
    }
    let t = m / s;
    let mass = libm::erf(t * FRAC_1_SQRT_2);
    let d1 = 2.0 * normal_pdf(t) / s;
    let d2 = -t * d1 / s;
    let d3 = (t * t - 1.0) * d1 / (s * s);
    let q0 = n[0] / mass;
    let q1 = (n[1] - q0 * d1) / mass;
    let q2 = (n[2] - 2.0 * q1 * d1 - q0 * d2) / mass;
    let q3 = (n[3] - 3.0 * q2 * d1 - 3.0 * q1 * d2 - q0 * d3) / mass;
    [q0, q1, q2, q3]
}

/// The variance of `1/x`.
///
/// `E[1/x²]` diverges at the boundary for every `s > 0`, however little mass is there.
/// The value is the moment expansion of a posterior clear of the boundary, continued by
/// the finite part of the integral. All terms of that expansion are positive, so it
/// exceeds its first, `s²/m⁴`. Where the continuation no longer does (`m/s` below about
/// 2.7) the posterior reaches the pole, and the variance is `+∞`.
pub fn inverse_variance(m: f64, s: f64) -> f64 {
    if m >= CLEAR_OF_BOUNDARY * s {
        return expanded_variance(1.0, m, s);
    }
    let [mean, slope, ..] = principal_value_inverse_normal_jet(m, s);
    let variance = -slope - mean * mean;
    let first_term = (s / (m * m)).powi(2);
    if variance < first_term { f64::INFINITY } else { variance }
}

/// The variance of `x^{-1/2}`, finite for every `m > 0`.
pub fn inverse_sqrt_variance(m: f64, s: f64) -> f64 {
    if m >= CLEAR_OF_BOUNDARY * s {
        return expanded_variance(0.5, m, s);
    }
    inverse_mean_jet(m, s)[0] - inverse_sqrt_mean_jet(m, s)[0].powi(2)
}

/// `Var[x^{-p}]` for `m ≥ CLEAR_OF_BOUNDARY·s`, from the excesses of `E[(x/m)^{-2p}]` and
/// `E[(x/m)^{-p}]` over one, so nothing cancels at a small `s/m`.
fn expanded_variance(p: f64, m: f64, s: f64) -> f64 {
    let first = power_moment_excess(p, s / m);
    (power_moment_excess(2.0 * p, s / m) - first * (2.0 + first)) * m.powf(-2.0 * p)
}

/// `E[(1 + ρz)^{-p}] − 1` over a standard normal `z`: `Σ_k p(p+1)…(p+2k−1)·ρ^{2k}/(2k)!!`.
///
/// The series is asymptotic, with its smallest term of order `e^{-1/(2ρ²)}`. At
/// `ρ ≤ 1/CLEAR_OF_BOUNDARY` its terms fall below rounding long before that.
fn power_moment_excess(p: f64, rho: f64) -> f64 {
    let ratio = rho * rho;
    let (mut term, mut sum, mut order) = (1.0, 0.0, 2.0);
    loop {
        term *= (p + order - 2.0) * (p + order - 1.0) / order * ratio;
        sum += term;
        if !(term > f64::EPSILON * sum) {
            return sum;
        }
        order += 2.0;
    }
}

/// Moments of the probability `e^{−x}`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExponentialMoments {
    pub mean: f64,
    pub variance: f64,
    /// `E[1 − e^{−x}]`, accurate where the mean rounds to one.
    pub complement: f64,
}

/// The moments of `e^{−x}`, the mean of a log-link probability at `η = −x`.
pub fn exponential_moments(m: f64, s: f64) -> ExponentialMoments {
    let t = m / s;
    if s < 1.0 {
        // Moments of the departure `e^{−x}/e^{−m} − 1`, so nothing cancels at a small `s`.
        let (mut shift, mut square) = (0.0, 0.0);
        if s > 0.0 {
            let l = gaussian_window_half_width();
            let low = (-t).max(-l);
            let (half, middle) = (0.5 * (l - low), 0.5 * (l + low));
            let mass = libm::erf(t * FRAC_1_SQRT_2);
            let (nodes, weights) = window_rule();
            for (&node, &weight) in nodes.iter().zip(weights) {
                let z = middle + half * node;
                let inside = -libm::expm1(-2.0 * t * (t + z));
                let density = half * weight * normal_pdf(z) * inside / mass;
                let departure = libm::expm1(-s * z);
                shift += density * departure;
                square += density * departure * departure;
            }
        }
        let point = (-m).exp();
        return ExponentialMoments {
            mean: point + point * shift,
            variance: point * point * (square - shift * shift),
            complement: -libm::expm1(-m) - point * shift,
        };
    }
    // `∫₀^∞ e^{−kx} φ_s(x ∓ m) dx`. Where the shifted centre is past the boundary the
    // exponential and the normal tail are one scaled complementary error function.
    let tail = |distance: f64| {
        0.5 * (-0.5 * t * t).exp() * erfcx_nonnegative(distance * FRAC_1_SQRT_2)
    };
    let mass = libm::erf(t * FRAC_1_SQRT_2);
    let moment = |k: f64| {
        let shift = k * s;
        let direct = if t > shift {
            (shift * (0.5 * shift - t)).exp() * normal_cdf(t - shift)
        } else {
            tail(shift - t)
        };
        (direct - tail(shift + t)) / mass
    };
    let mean = moment(1.0);
    ExponentialMoments {
        mean,
        variance: moment(2.0) - mean * mean,
        complement: 1.0 - mean,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(label: &str, got: f64, want: f64, relative: f64) {
        assert!(
            (got - want).abs() <= relative * want.abs(),
            "{label}: got {got:.17e}, want {want:.17e}"
        );
    }

    /// Integrals over the density itself, by mpmath `quad` at 40 digits.
    #[test]
    fn reciprocal_moments_match_the_integral_over_the_law() {
        let reference = [
            (
                (1.0, 0.3),
                [1.1371593767239200323, -1.5261523670536116442, 4.3535546607224572961, -14.897261517130223259],
                [1.043610429222996012, -0.62477069223271940581, 1.1569195062743993751, -2.6086334562335918266],
                0.048036648740914063815,
            ),
            (
                (2.0, 1.0),
                [0.67049581090289340499, -0.36917514960940536691, 0.15138357642830344904, 0.22482352817482704807],
                [0.76773919852103036887, -0.18794667223523708356, 0.034548314272033557609, 0.11514660835135831598],
                0.081072333957179325668,
            ),
            (
                (0.5, 2.0),
                [0.62016337824836559518, -0.025838859057907326193, -0.050590899175060293631, 0.0065157837628837463889],
                [0.72485600610613889647, -0.015068960016860369248, -0.029692854079273090595, 0.0026793376144631045181],
                0.09474714866022272602,
            ),
            (
                (3.0, 0.05),
                [0.33342600319379600914, -0.11120383255521096487, 0.074197788734754186468, -0.074280437536251867239],
                [0.57741044642841008324, -0.096275216982430609068, 0.048171093234713431857, -0.040181692197751315503],
                0.000023179549140178484118,
            ),
        ];
        for ((m, s), inverse, inverse_sqrt, variance) in reference {
            let (got, got_sqrt) = (inverse_mean_jet(m, s), inverse_sqrt_mean_jet(m, s));
            for j in 0..4 {
                assert_close(&format!("1/x, order {j}, m={m} s={s}"), got[j], inverse[j], 1e-10);
                assert_close(&format!("x^-1/2, order {j}, m={m} s={s}"), got_sqrt[j], inverse_sqrt[j], 1e-10);
            }
            assert_close(&format!("Var x^-1/2, m={m} s={s}"), inverse_sqrt_variance(m, s), variance, 1e-10);
        }
    }

    #[test]
    fn exponential_moments_match_the_integral_over_the_law() {
        let reference = [
            (0.1, 1.0, 0.3438017538766819148, 0.038706018423978640953, 0.6561982461233180852),
            (1.0, 1.0, 0.29487243391610644714, 0.037489424896537936288, 0.70512756608389355286),
            (3.0, 0.999, 0.079328209772454561674, 0.0082696048553874745665, 0.92067179022754543833),
            (0.02, 0.01, 0.97930550248975046124, 0.000079955310499984565598, 0.020694497510249538756),
            (5.0, 4.0, 0.033225263925639221383, 0.0077433899799752420576, 0.96677473607436077862),
            (1e-3, 1e-6, 0.99900049983387449192, 9.9800199866883006975e-13, 0.00099950016612550808203),
            (0.5, 30.0, 0.001107325628405582284, 0.00027629477069051794953, 0.99889267437159441772),
        ];
        for (m, s, mean, variance, complement) in reference {
            let got = exponential_moments(m, s);
            assert_close(&format!("mean, m={m} s={s}"), got.mean, mean, 1e-13);
            assert_close(&format!("variance, m={m} s={s}"), got.variance, variance, 1e-10);
            assert_close(&format!("complement, m={m} s={s}"), got.complement, complement, 1e-13);
        }
    }

    /// The variance of `1/x` is never below the delta method's, and infinite near the pole.
    #[test]
    fn the_inverse_variance_exceeds_the_delta_method_or_is_infinite() {
        assert_close("m=1 s=0.3", inverse_variance(1.0, 0.3), 0.22223755603050609358, 1e-10);
        assert_close("m=3 s=0.05", inverse_variance(3.0, 0.05), 0.000030932949421698382234, 1e-12);
        assert_eq!(inverse_variance(2.0, 1.0), f64::INFINITY);
        assert_eq!(inverse_variance(2.65, 1.0), f64::INFINITY);
        for t in [2.7, 3.0, 5.0, 9.89, 9.91, 1e3, 1e9] {
            let ratio = inverse_variance(t, 1.0) * t.powi(4);
            assert!((1.0..3.0).contains(&ratio), "m/s={t}: ratio {ratio}");
        }
    }

    #[test]
    fn each_moment_is_the_plug_in_at_zero_spread() {
        let m = 1.7_f64;
        assert_close("1/x", inverse_mean_jet(m, 0.0)[0], 1.0 / m, 1e-15);
        assert_close("x^-1/2", inverse_sqrt_mean_jet(m, 0.0)[0], 1.0 / m.sqrt(), 1e-15);
        assert_eq!((inverse_variance(m, 0.0), inverse_sqrt_variance(m, 0.0)), (0.0, 0.0));
        let plug_in = exponential_moments(m, 0.0);
        assert_eq!((plug_in.mean, plug_in.variance), ((-m).exp(), 0.0));
    }
}
