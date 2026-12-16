//! Analytic Pólya–Gamma moments for deterministic gate-block evidence
//! approximations (#1016).
//!
//! Evidence ranking uses deterministic approximations, so this module carries no
//! RNG: the closed-form moments are pure functions of `(b, c)`.
//!
//! ## Why a PG channel exists
//!
//! For a Bernoulli/binomial logit gate term with linear predictor
//! `ψ_i = x_iᵀγ + o_i`, shape `b_i`, and `κ_i = y_i − b_i/2`, the PSW (2013)
//! identity is
//!
//! ```text
//! exp(κ_i ψ_i) / (1 + exp ψ_i)^{b_i}
//!   = 2^{−b_i} · E_{ω_i ~ PG(b_i, 0)} exp(κ_i ψ_i − ½ ω_i ψ_i²).
//! ```
//!
//! Conditional on `ω`, the gate contribution is exactly Gaussian in the gate
//! coordinates, so the gate sub-block can be Schur-eliminated with a *true*
//! quadratic instead of a local logistic Hessian whose third/fourth-order skew
//! hides inside the Laplace error. Near a birth event the new atom's gate
//! logits sit near zero, which is exactly where the logistic block is least
//! Gaussian and a plain Laplace gate block mis-prices both sides of the
//! `K` vs `K+1` comparison.

/// Closed-form moments of `PG(b, c)`.
///
/// `mean = E[PG(b, c)] = b · tanh(c/2) / (2c)` with the removable `c → 0`
/// limit `b/4`; `variance = b · (sinh c − c) / (2 c³ (1 + cosh c))` with the
/// `c → 0` limit `b/24` (Polson, Scott & Windle 2013, eq. 4 and its second
/// cumulant). Both are even in `c`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PgMoments {
    /// `E[PG(b, c)]`.
    pub mean: f64,
    /// `Var[PG(b, c)]`.
    pub variance: f64,
}

/// Mean of `PG(b, c)` (PSW 2013, eq. 4): `E = b · tanh(c/2)/(2c)`, limit `b/4`.
#[inline]
pub fn pg_mean(b: f64, c: f64) -> f64 {
    let c_abs = c.abs();
    if c_abs < pg_mean_limit_tilt() {
        0.25 * b
    } else {
        b * (0.5 * c_abs).tanh() / (2.0 * c_abs)
    }
}

/// `|c|` below which [`pg_mean`]'s limit `b/4` is at least as accurate as the
/// closed form (#2469). The limit's relative truncation error is `c²/12`, and the
/// closed form's four rounded operations carry `γ₄` with no cancellation, so the
/// two agree once `c² ≤ 12·γ₄`.
pub fn pg_mean_limit_tilt() -> f64 {
    (12.0 * gam_linalg::roundoff::accumulation_growth(4)).sqrt()
}

/// `|c|` below which [`pg_variance`]'s limit `b/24` is at least as accurate as the
/// closed form (#2469). `tanh(c/2) − c/(1 + cosh c)` cancels two `≈ c/2` terms
/// formed by about six rounded operations: an absolute error of `γ₆·c` against a
/// true value of `c³/12`, a relative error of `12·γ₆/c²`. The limit's relative
/// truncation error is `c²/5`, and the two cross at `c⁴ = 60·γ₆`.
pub fn pg_variance_limit_tilt() -> f64 {
    (60.0 * gam_linalg::roundoff::accumulation_growth(6)).sqrt().sqrt()
}

/// Variance of `PG(b, c)`: `Var = b · (sinh c − c)/(2 c³ (1 + cosh c))`, limit `b/24`.
#[inline]
pub fn pg_variance(b: f64, c: f64) -> f64 {
    let c_abs = c.abs();
    if c_abs < pg_variance_limit_tilt() {
        b / 24.0
    } else {
        // (sinh c − c)/(1 + cosh c) ≡ tanh(c/2) − c/(1 + cosh c): the raw form
        // is inf/inf = NaN once sinh/cosh overflow (|c| ≳ 710, reachable from
        // large logits in the normal-approximation regime); the identity is unconditionally
        // stable — tanh saturates to 1 and c/(1+cosh c) underflows to 0, giving
        // the correct b/(2c³) asymptote.
        let ratio = (0.5 * c_abs).tanh() - c_abs / (1.0 + c_abs.cosh());
        b * ratio / (2.0 * c_abs * c_abs * c_abs)
    }
}

/// Both closed-form moments of `PG(b, c)` in one call.
#[inline]
pub fn pg_moments(b: f64, c: f64) -> PgMoments {
    PgMoments {
        mean: pg_mean(b, c),
        variance: pg_variance(b, c),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn variance_scales_linearly_in_shape() {
        assert!((pg_variance(2.0, 0.0) - 1.0 / 12.0).abs() < 1e-15);
    }
}
