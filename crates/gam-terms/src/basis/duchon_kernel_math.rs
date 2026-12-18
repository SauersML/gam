use super::*;
use crate::smooth::center_aniso_log_scales;

/// Chebyshev coefficients for `√x·e^x·K₀(x)` on `x ≥ 2`, in ascending powers of `y = 2/x`.
///
/// The function is analytic for `y` in `[0, 1]`, so the series converges geometrically: 24 terms
/// leave `8e−18`, and the error is the `3e−16` of the evaluation. The seven terms of Abramowitz &
/// Stegun 9.8.6 / 9.8.8 are right to `1.6e−7` only, and where they met the series below `x = 2` the
/// kernel had a step of `2.9e−9`.
///
/// With 40 digits in mpmath, and then reversed:
///
/// ```text
/// f = lambda y: sqrt(2/y) * e**(2/y) * besselk(nu, 2/y)   # f(0) := sqrt(pi/2)
/// chebyfit(f, [0, 1], 24, error=False)
/// ```
const SCALED_BESSEL_K0_CHEBYSHEV: [f64; 24] = [
    1.2533141373155003,
    -0.07833213358220663,
    0.02203091256764185,
    -0.011474433446088833,
    0.008785105521551262,
    -0.008894725254872692,
    0.011207719358405647,
    -0.01687069932280815,
    0.0292835658778568,
    -0.05619383717311583,
    0.11288530340577708,
    -0.22351971988707764,
    0.4132521698842443,
    -0.6841363697170683,
    0.9837481719941347,
    -1.2010795750851755,
    1.2217566634595598,
    -1.0164713197726316,
    0.6772223712126879,
    -0.3515643114800813,
    0.13672561929586632,
    -0.03741713905236645,
    0.00641841764170551,
    -0.0005187103462358833,
];

/// The same for `K₁`.
const SCALED_BESSEL_K1_CHEBYSHEV: [f64; 24] = [
    1.2533141373155003,
    0.23499640074664313,
    -0.03671818761410955,
    0.01606420688270234,
    -0.011295137230303733,
    0.010871358854537931,
    -0.01324584075315714,
    0.019469483748136365,
    -0.03321119404885756,
    0.06293088720301371,
    -0.12530769564341018,
    0.24664898892370152,
    -0.4542359642973804,
    0.7500446332432126,
    -1.0766417854892274,
    1.3129047408768328,
    -1.3343491820484357,
    1.1094354121788925,
    -0.7388012080869869,
    0.38338722849862483,
    -0.14905729821792707,
    0.0407820842387012,
    -0.006994249846147938,
    0.000565154088568589,
];

/// `e^{−x}/√x · Σ_k c_k y^k` with `y = 2/x`, for arguments above 2. `K₀` and `K₁` differ only in
/// their coefficients.
#[inline(always)]
fn scaled_bessel_k_large(x: f64, coefficients: &[f64; 24]) -> f64 {
    let y = 2.0 / x;
    let series = coefficients.iter().rev().fold(0.0, |acc, &c| acc * y + c);
    (-x).exp() / x.sqrt() * series
}

// At 0 these are infinite, as `K_ν` is. A value there that is large but finite would be the kernel
// of no distance (#2469). Whoever needs a kernel at a center has its limit.
#[inline(always)]
pub(crate) fn bessel_k0_stable(x: f64) -> f64 {
    if x <= 2.0 {
        return bessel_k0_k1_small_series(x).0;
    }
    scaled_bessel_k_large(x, &SCALED_BESSEL_K0_CHEBYSHEV)
}

#[inline(always)]
pub(crate) fn bessel_k1_stable(x: f64) -> f64 {
    if x <= 2.0 {
        return bessel_k0_k1_small_series(x).1;
    }
    scaled_bessel_k_large(x, &SCALED_BESSEL_K1_CHEBYSHEV)
}

#[inline(always)]
pub(crate) fn bessel_k0_k1_small_series(x: f64) -> (f64, f64) {
    let y = 0.25 * x * x;
    // From `x` and not from `y`, which is 0 for `x < 3e−162`, where the series is still right
    // (#4291).
    let log_half_plus_gamma = x.ln() + (EULER_MASCHERONI - std::f64::consts::LN_2);
    let mut i0 = 1.0;
    let mut i1 = 0.5 * x;
    let mut harmonic = 0.0;
    let mut y_power_over_fact_sq = 1.0;
    let mut k0_series = 0.0;
    let mut k0_series_y_derivative_times_y = 0.0;
    for k in 1..=256 {
        let kf = k as f64;
        harmonic += 1.0 / kf;
        y_power_over_fact_sq *= y / (kf * kf);
        let k0_term = harmonic * y_power_over_fact_sq;
        k0_series += k0_term;
        k0_series_y_derivative_times_y += kf * k0_term;
        i0 += y_power_over_fact_sq;
        i1 += 0.5 * x * y_power_over_fact_sq / (kf + 1.0);
        if k0_term.abs() <= f64::EPSILON * i0.abs().max(k0_series.abs()).max(1.0) {
            break;
        }
    }

    let k0 = -log_half_plus_gamma * i0 + k0_series;
    let k1 = i0 / x + log_half_plus_gamma * i1 - (2.0 / x) * k0_series_y_derivative_times_y;
    (k0, k1)
}

pub(crate) const DUCHON_DERIVATIVE_R_FLOOR_REL: f64 = 1e-5;

/// From this many pairs of a row and a center on, a [`radial_profile::RadialProfile`] is made,
/// which costs some hundred exact values.
pub(crate) const RADIAL_PROFILE_MIN_PAIRS: usize = 16_384;

/// The null space for the spline order `m`, which is mgcv's: the polynomials of degree below `m`.
/// The inverse of [`duchon_p_from_nullspace_order`].
#[inline(always)]
pub fn duchon_nullspace_order_from_m(m: usize) -> DuchonNullspaceOrder {
    match m {
        1 => DuchonNullspaceOrder::Zero,
        2 => DuchonNullspaceOrder::Linear,
        other => DuchonNullspaceOrder::Degree(other - 1),
    }
}

#[inline(always)]
pub(crate) fn duchon_p_from_nullspace_order(order: DuchonNullspaceOrder) -> usize {
    match order {
        DuchonNullspaceOrder::Zero => 1,
        DuchonNullspaceOrder::Linear => 2,
        DuchonNullspaceOrder::Degree(degree) => degree + 1,
    }
}

/// Whether the scales of the axes can be searched for: whether
/// [`build_duchon_basis_log_kappa_aniso_derivatives`] has the derivatives by them (gam#2735).
pub(crate) fn duchon_spec_supports_axis_psi(spec: &DuchonBasisSpec, dim: usize) -> bool {
    if dim <= 1 || spec.length_scale.is_none() || spec.periodic.is_some() {
        return false;
    }
    match spec.aniso_log_scales.as_deref() {
        Some(eta) if eta.len() == dim => {}
        _ => return false,
    }
    spec.hybrid_s_order().is_ok()
}

/// `n!`, rounded once for `n ≤ 34` and once more for each factor beyond.
///
/// Terms with this factor cancel in the partial fractions, and the bound on what is left counts
/// their roundings. [`gamma_lanczos`] is off by a few more that no count has.
pub(crate) fn factorial_f64(n: usize) -> f64 {
    let mut exact: u128 = 1;
    let mut k = 2usize;
    while k <= n {
        match exact.checked_mul(k as u128) {
            Some(product) => exact = product,
            None => break,
        }
        k += 1;
    }
    let mut value = exact as f64;
    while k <= n {
        value *= k as f64;
        k += 1;
    }
    value
}

/// Euler-Mascheroni constant γ ≈ 0.5772.
const EULER_MASCHERONI: f64 = 0.577_215_664_901_532_9;

/// The digamma function `ψ(n) = −γ + Σ_{j=1}^{n−1} 1/j` of a positive integer.
fn digamma_pos_int(n: usize) -> f64 {
    assert!(n >= 1, "digamma_pos_int requires n >= 1: n={n}");
    let mut h = 0.0_f64;
    for j in 1..n {
        h += 1.0 / j as f64;
    }
    -EULER_MASCHERONI + h
}

#[inline(always)]
pub(crate) fn gamma_lanczos(x: f64) -> f64 {
    // Numerical Recipes / Lanczos approximation with reflection formula.
    const G: f64 = 7.0;
    const P: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_571e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x < 0.5 {
        let pix = std::f64::consts::PI * x;
        return std::f64::consts::PI / (pix.sin() * gamma_lanczos(1.0 - x));
    }
    let z = x - 1.0;
    let mut a = P[0];
    for (i, coeff) in P.iter().enumerate().skip(1) {
        a += coeff / (z + i as f64);
    }
    let t = z + G + 0.5;
    (2.0 * std::f64::consts::PI).sqrt() * t.powf(z + 0.5) * (-t).exp() * a
}

#[inline(always)]
pub(crate) fn bessel_k_integer_order(n: usize, z: f64) -> f64 {
    if n == 0 {
        return bessel_k0_stable(z);
    }
    if n == 1 {
        return bessel_k1_stable(z);
    }
    let mut km1 = bessel_k0_stable(z);
    let mut k = bessel_k1_stable(z);
    for m in 1..n {
        let kp1 = km1 + 2.0 * (m as f64) * k / z;
        km1 = k;
        k = kp1;
    }
    k
}

#[inline(always)]
pub(crate) fn bessel_k_half_integer_order(l: usize, z: f64) -> f64 {
    // `K_{ν+1} = K_{ν−1} + (2ν/z)·K_ν` upwards from `K_{1/2} = √(π/(2z))·e^{−z}` and
    // `K_{3/2} = K_{1/2}·(1 + 1/z)`. Its coefficients are exact, those of the closed sum are not,
    // and derivatives of `r^μ K_μ(κr)` magnify the difference. The [`BesselKLadder`] has the same
    // values to the last bit.
    let k_half = (std::f64::consts::PI / (2.0 * z)).sqrt() * (-z).exp();
    if l == 0 {
        return k_half;
    }
    let mut km1 = k_half;
    let mut k = k_half * (1.0 + 1.0 / z);
    for m in 1..l {
        let nu = m as f64 + 0.5;
        let kp1 = km1 + 2.0 * nu * k / z;
        km1 = k;
        k = kp1;
    }
    k
}

#[inline(always)]
pub(crate) fn bessel_k_real_half_integer_or_integer(
    nu_abs: f64,
    z: f64,
) -> Result<f64, BasisError> {
    let two_nu = (2.0 * nu_abs).round();
    if two_nu != 2.0 * nu_abs {
        crate::bail_invalid_basis!(
            "unsupported Bessel-K order ν={nu_abs}; only integer/half-integer orders are supported"
        );
    }
    let two_nu_i = two_nu as i64;
    if two_nu_i % 2 == 0 {
        let n = (two_nu_i / 2).max(0) as usize;
        Ok(bessel_k_integer_order(n, z))
    } else {
        let l = ((two_nu_i - 1) / 2).max(0) as usize;
        Ok(bessel_k_half_integer_order(l, z))
    }
}

/// `(c, logarithmic)` of the solution `(−Δ)^m φ = δ` in `R^d`: `φ(r) = c·r^{2m−d}`, or
/// `c·r^{2m−d}·ln r` when `logarithmic`.
///
/// ```text
/// c = Γ(d/2 − m) / (4^m π^{d/2} Γ(m))
/// ```
///
/// has a pole where `2m − d = 2n` for an integer `n ≥ 0`. There `r^{2n}` is a polynomial, and up to
/// a multiple of it the solution has the logarithm and
///
/// ```text
/// c = (−1)^{n+1} / (2^{2m−1} π^{d/2} Γ(m) n!).
/// ```
///
/// At a pole `m` is a multiple of 1/2, so `m − d/2` is exact and the test needs no slack.
pub(crate) fn polyharmonic_constant(m: f64, k_dim: usize) -> (f64, bool) {
    assert!(
        m.is_finite() && m > 0.0,
        "polyharmonic order must be finite and > 0, got {m}"
    );
    let half_d = 0.5 * k_dim as f64;
    let gamma_m = if m.fract() == 0.0 {
        factorial_f64(m as usize - 1)
    } else {
        gamma_lanczos(m)
    };
    let common = std::f64::consts::PI.powf(half_d) * gamma_m;
    let n = m - half_d;
    if n >= 0.0 && n.fract() == 0.0 {
        let n = n as usize;
        let sign = if n.is_multiple_of(2) { -1.0 } else { 1.0 };
        let power_of_two = 2.0_f64.powi((k_dim + 2 * n) as i32 - 1);
        (sign / (power_of_two * common * factorial_f64(n)), true)
    } else {
        (gamma_lanczos(-n) / (4.0_f64.powf(m) * common), false)
    }
}

/// `c·r^α·(log·ln r + pure)`. Its derivative and its quotient by `r` have the same form.
#[derive(Clone, Copy, Debug)]
pub struct LogPower {
    c: f64,
    /// `α = power − lowered`.
    power: f64,
    lowered: i32,
    /// `power`, if it is a whole number: `powi` is faster than `powf`.
    whole: Option<i32>,
    log: f64,
    pure: f64,
}

impl LogPower {
    /// The solution of `(−Δ)^m φ = δ` in `R^d` ([`polyharmonic_constant`]).
    pub(crate) fn polyharmonic(m: f64, k_dim: usize) -> Self {
        let (c, logarithmic) = polyharmonic_constant(m, k_dim);
        let (log, pure) = if logarithmic { (1.0, 0.0) } else { (0.0, 1.0) };
        let power = 2.0 * m - k_dim as f64;
        let whole = Some(power as i32).filter(|&whole| f64::from(whole) == power);
        Self { c, power, lowered: 0, whole, log, pure }
    }

    fn of_whole_power(power: i32, log: f64, pure: f64) -> Self {
        Self { c: 1.0, power: f64::from(power), lowered: 0, whole: Some(power), log, pure }
    }

    #[inline(always)]
    fn exponent(&self) -> f64 {
        self.power - f64::from(self.lowered)
    }

    /// `α`, and whether there is a logarithm.
    pub(crate) fn exponent_and_log(&self) -> (f64, bool) {
        (self.exponent(), self.log != 0.0)
    }

    #[inline(always)]
    fn derivative(self) -> Self {
        let exponent = self.exponent();
        Self {
            lowered: self.lowered + 1,
            log: exponent * self.log,
            pure: exponent * self.pure + self.log,
            ..self
        }
    }

    #[inline(always)]
    fn over_r(self) -> Self {
        Self { lowered: self.lowered + 1, ..self }
    }

    /// The value at the distance `r`, or its limit at 0.
    #[inline(always)]
    pub(crate) fn value(&self, r: f64) -> f64 {
        if r <= 0.0 {
            return log_power_origin_limit(self.c, self.exponent(), self.log, self.pure);
        }
        let radial_power = match self.whole {
            Some(whole) => r.powi(whole - self.lowered),
            None => r.powf(self.exponent()),
        };
        let logarithm = if self.log == 0.0 { 0.0 } else { self.log * r.ln() };
        self.c * radial_power * (logarithm + self.pure)
    }

    /// The value and the first `N − 1` derivatives at `r`.
    #[inline]
    pub(crate) fn derivatives<const N: usize>(&self, r: f64) -> Result<[f64; N], BasisError> {
        require_distance(r)?;
        let mut next = *self;
        Ok(std::array::from_fn(|_| {
            let value = next.value(r);
            next = next.derivative();
            value
        }))
    }
}

pub(crate) fn polyharmonic_kernel(r: f64, m: f64, k_dim: usize) -> f64 {
    LogPower::polyharmonic(m, k_dim).value(r)
}

/// The limit of `coeff · r^exponent · (log_coeff · ln r + pure_coeff)` at `r = 0`.
#[inline(always)]
pub(crate) fn log_power_origin_limit(
    coeff: f64,
    exponent: f64,
    log_coeff: f64,
    pure_coeff: f64,
) -> f64 {
    if exponent > 0.0 || (log_coeff == 0.0 && pure_coeff == 0.0) {
        0.0
    } else if log_coeff != 0.0 {
        f64::INFINITY.copysign(-coeff * log_coeff)
    } else if exponent == 0.0 {
        coeff * pure_coeff
    } else {
        f64::INFINITY.copysign(coeff * pure_coeff)
    }
}

#[inline(always)]
pub(crate) fn duchon_matern_block(
    r: f64,
    kappa: f64,
    n_order: usize,
    k_dim: usize,
) -> Result<f64, BasisError> {
    let n = n_order as f64;
    let k_half = 0.5 * k_dim as f64;
    let nu = n - k_half;
    let nu_abs = nu.abs();
    let c = kappa.powf(k_half - n)
        / ((2.0 * std::f64::consts::PI).powf(k_half) * 2.0_f64.powf(n - 1.0) * gamma_lanczos(n));
    if r <= 0.0 {
        if nu > 0.0 {
            // r^ν K_ν(κr) → 2^(ν−1) Γ(ν) κ^(−ν) as r→0+.
            return Ok(c * 2.0_f64.powf(nu - 1.0) * gamma_lanczos(nu) * kappa.powf(-nu));
        }
        // Infinite. Where the whole kernel is finite, [`duchon_center_expansion`] has its value.
        crate::bail_invalid_basis!(
            "Duchon Matérn block at r=0 with ν={nu} ≤ 0 is divergent; \
             evaluate the hybrid kernel diagonal via the collision routine"
        );
    }
    let z = kappa * r;
    let k_nu = bessel_k_real_half_integer_or_integer(nu_abs, z)?;
    Ok(c * r.powf(nu) * k_nu)
}

/// `q = φ'/r` and `t = q'/r` of the polyharmonic part of order `m`.
#[inline(always)]
pub(crate) fn polyharmonic_quotients(r: f64, m: usize, k_dim: usize) -> [f64; 2] {
    let q = LogPower::polyharmonic(m as f64, k_dim).derivative().over_r();
    let t = q.derivative().over_r();
    [q.value(r), t.value(r)]
}

/// Refuse a distance that is negative or not finite.
#[inline(always)]
pub(crate) fn require_distance(r: f64) -> Result<(), BasisError> {
    if !r.is_finite() || r < 0.0 {
        crate::bail_invalid_basis!("a kernel's distance must be finite and non-negative, got {r}");
    }
    Ok(())
}

/// `K_ν(z)` for the orders `ν = 0, 1, 2, …` or `½, 3/2, 5/2, …` at one `z = κr`: what all Matérn
/// parts of a kernel and their derivatives read. The recurrence `K_{ν+1} = K_{ν−1} + (2ν/z)·K_ν` is
/// stable upwards, because `K` grows with `ν`. One for every term was most of the time of a Duchon
/// fit (#979).
pub(crate) struct BesselKLadder {
    /// `values[i] = K_{base + i}(z)` with `base ∈ {0, ½}`.
    pub(crate) values: SmallVec<[f64; 16]>,
    pub(crate) half_integer: bool,
}

impl BesselKLadder {
    pub(crate) fn build(z: f64, half_integer: bool, max_order_steps: usize) -> Self {
        let mut values: SmallVec<[f64; 16]> = SmallVec::with_capacity(max_order_steps + 2);
        if half_integer {
            let k_half = (std::f64::consts::PI / (2.0 * z)).sqrt() * (-z).exp();
            values.push(k_half);
            values.push(k_half * (1.0 + 1.0 / z));
        } else {
            values.push(bessel_k0_stable(z));
            values.push(bessel_k1_stable(z));
        }
        let base = if half_integer { 0.5 } else { 0.0 };
        for i in 1..max_order_steps {
            let nu = base + i as f64;
            let next = values[i - 1] + 2.0 * nu * values[i] / z;
            values.push(next);
        }
        Self {
            values,
            half_integer,
        }
    }

    /// `K_{|order|}(z)` from the ladder (`K_{−ν} = K_ν`).
    #[inline]
    pub(crate) fn k_abs(&self, order_abs: f64) -> f64 {
        let base = if self.half_integer { 0.5 } else { 0.0 };
        let idx = (order_abs - base).round() as usize;
        self.values[idx]
    }
}

/// How far a [`BesselKLadder`] has to go for [`matern_quotients`].
pub(crate) fn matern_quotient_ladder_steps(n_order: usize, k_dim: usize) -> usize {
    let nu = n_order as f64 - 0.5 * k_dim as f64;
    (nu - 1.0).abs().max((nu - 2.0).abs()).floor() as usize + 1
}

/// `q = φ'/r` and `t = q'/r` of the Matérn part `φ = c·r^ν·K_ν(κr)`, `ν = n − d/2`, for `r > 0`.
/// From `d/dr[r^ν K_ν(κr)] = −κ r^ν K_{ν−1}(κr)` they are `−cκ·r^{ν−1} K_{ν−1}(κr)` and
/// `cκ²·r^{ν−2} K_{ν−2}(κr)`.
pub(crate) fn matern_quotients(
    r: f64,
    kappa: f64,
    n_order: usize,
    k_dim: usize,
    ladder: &BesselKLadder,
) -> [f64; 2] {
    let n = n_order as f64;
    let k_half = 0.5 * k_dim as f64;
    let nu = n - k_half;
    let c = kappa.powf(k_half - n)
        / ((2.0 * std::f64::consts::PI).powf(k_half) * 2.0_f64.powf(n - 1.0) * gamma_lanczos(n));
    let part = |coeff: f64, order: f64| coeff * r.powf(order) * ladder.k_abs(order.abs());
    [part(-c * kappa, nu - 1.0), part(c * kappa * kappa, nu - 2.0)]
}

#[inline(always)]
pub(crate) fn pure_duchon_block_order(p_order: usize, s_order: f64) -> f64 {
    p_order as f64 + s_order
}

pub(crate) fn validate_duchon_kernel_orders(
    length_scale: Option<f64>,
    p_order: usize,
    s_order: f64,
    k_dim: usize,
) -> Result<(), BasisError> {
    if k_dim == 0 {
        crate::bail_invalid_basis!("Duchon basis requires at least one covariate dimension");
    }
    if let Some(scale) = length_scale
        && (!scale.is_finite() || scale <= 0.0)
    {
        crate::bail_invalid_basis!("Duchon hybrid length_scale must be finite and positive");
    }
    // Without a length scale the kernel `r^{2m−d}`, `m = p + s`, has to be conditionally positive
    // definite of an order up to `p`, or the matrix between the centers is not positive on the
    // constrained coefficients. The order is `⌈(2m−d)/2⌉`, and with a logarithm `(2m−d)/2 + 1`
    // (Wendland 2005, theorems 8.17 and 8.18). Both conditions are `2s < d`, whatever `p` is
    // (#2278). So `r² ln r` in two dimensions needs the lines free, and not the constants alone.
    //
    // With a length scale the Matérn part is positive definite by itself, and any `p` will do. That
    // kernel exists for a whole `s` only (#3541).
    //
    // In both cases the inverse transform of `|ξ|^{−2(p+s)}` has values at points only if
    // `2(p + s) > d`.
    if !s_order.is_finite() || s_order < 0.0 {
        crate::bail_invalid_basis!("Duchon spectral power must be finite and ≥ 0; got s={s_order}");
    }
    if length_scale.is_some() {
        crate::basis::duchon_hybrid_s_order(s_order)?;
    }
    if length_scale.is_none() && 2.0 * s_order >= k_dim as f64 {
        crate::bail_invalid_basis!(
            "pure Duchon requires spectral power < dimension/2 (2s < d), independent of nullspace degree; got power={s_order}, dimension={k_dim}"
        );
    }
    let spectral_order = 2.0 * (p_order as f64 + s_order);
    if spectral_order <= k_dim as f64 {
        return Err(BasisError::DuchonSmoothnessInsufficient {
            dimension: k_dim,
            nullspace_order: p_order,
            power: s_order,
        });
    }
    Ok(())
}

/// The inverse length scale `κ = 1/ℓ` of a Matérn / hybrid-Duchon kernel.
///
/// A length scale of 0 is no kernel with a huge `κ`: the density `1/(ρ^{2p}(κ²+ρ²)^s)` has no
/// limit there, and the kernel without a scale is `length_scale = None`. So a scale that is not
/// finite and positive, or whose inverse is not finite, is refused and never lifted (#2469).
#[inline]
pub(crate) fn duchon_inverse_length_scale(
    length_scale: f64,
    context: &str,
) -> Result<f64, BasisError> {
    let kappa = 1.0 / length_scale;
    if !(length_scale.is_finite() && length_scale > 0.0 && kappa.is_finite()) {
        crate::bail_invalid_basis!(
            "{context}: kernel length_scale must be finite and positive with a finite \
             inverse; got {length_scale}"
        );
    }
    Ok(kappa)
}

#[derive(Debug, Clone)]
pub struct DuchonPartialFractionCoeffs {
    pub(crate) a: Vec<f64>,
    pub(crate) b: Vec<f64>,
}

impl DuchonPartialFractionCoeffs {
    /// The parts `a·ρ^{−2m}` as `(m, a)`.
    pub(crate) fn powers(&self) -> impl Iterator<Item = (usize, f64)> + '_ {
        nonzero_parts(&self.a)
    }

    /// The parts `b·(κ² + ρ²)^{−n}` as `(n, b)`.
    pub(crate) fn materns(&self) -> impl Iterator<Item = (usize, f64)> + '_ {
        nonzero_parts(&self.b)
    }
}

fn nonzero_parts(coefficients: &[f64]) -> impl Iterator<Item = (usize, f64)> + '_ {
    coefficients.iter().copied().enumerate().skip(1).filter(|&(_, coefficient)| coefficient != 0.0)
}

#[inline(always)]
pub(crate) fn duchon_partial_fraction_coeffs(
    p_order: usize,
    s_order: usize,
    kappa: f64,
) -> DuchonPartialFractionCoeffs {
    let mut a = vec![0.0_f64; p_order + 1]; // 1-based m
    let mut b = vec![0.0_f64; s_order + 1]; // 1-based n
    if s_order == 0 {
        if p_order > 0 {
            // Pure intrinsic polyharmonic case: no Matérn tail remains, so the
            // spectrum is exactly 1 / ρ^(2p).
            a[p_order] = 1.0;
        }
        return DuchonPartialFractionCoeffs { a, b };
    }
    for m in 1..=p_order {
        let sign = if (p_order - m).is_multiple_of(2) {
            1.0
        } else {
            -1.0
        };
        let expo = -2.0 * (s_order + p_order - m) as f64;
        let comb = binomial_f64(s_order + p_order - m - 1, p_order - m);
        a[m] = sign * kappa.powf(expo) * comb;
    }
    for n in 1..=s_order {
        let sign = if p_order.is_multiple_of(2) { 1.0 } else { -1.0 };
        let expo = -2.0 * (p_order + s_order - n) as f64;
        let comb = if p_order == 0 && n == s_order {
            // p=0 reduces to the pure Matérn block 1/(κ²+ρ²)^s.
            1.0
        } else {
            let top = p_order + s_order - n - 1;
            binomial_f64(top, s_order - n)
        };
        b[n] = sign * kappa.powf(expo) * comb;
    }
    DuchonPartialFractionCoeffs { a, b }
}

/// The hybrid Duchon–Matérn kernel `φ = F⁻¹[ρ^{−2p} (κ²+ρ²)^{−s}]` of one shape at one length
/// scale, as a single integral without cancellation (gam#1424).
///
/// The partial fractions `Σ a_m/ρ^{2m} + Σ b_n/(κ²+ρ²)^n` are an alternating sum of large
/// polyharmonic and Matérn blocks whose singular parts cancel. At `d = 16, p = 2, s = 7` the
/// largest block is about `1e3` and the kernel `1e−13`: no digit is left, and the Gram matrix has
/// negative eigenvalues. With the Schwinger form of both factors the inverse transform of the
/// Gaussian is known, and
///
/// ```text
///   φ(r) = (4π)^{-d/2} / (Γ(p)Γ(s))
///          · ∫₀¹ (1-w)^{p-1} w^{s-1} · 2(B/A)^{b/2} K_b(2√(AB)) dw,
///   with  b = p + s − d/2,  A = w κ²,  B = r²/4.
/// ```
///
/// With `ρ = κr` no `κ` is left in the integrand: `φ(r) = pref · κ^{−2b} · G(κr)` for the profile
/// `G` of `(p, s, d)`, which [`duchon_radial_profile`] makes once per process and certifies
/// against its own adaptive integral. A design or a ψ sweep reads all its pairs at one shape and
/// `κ`. Finding the profile again for every pair took 37 % of a fit in 6 dimensions (gam#2735).
///
/// The integral converges for `b > 0` and `2p < d` ([`duchon_hybrid_stable_integral_applies`]).
#[derive(Clone, Copy, Debug)]
pub(crate) struct DuchonHybridEvaluator {
    profile: &'static DuchonRadialProfile,
    p_order: usize,
    s_order: usize,
    k_dim: usize,
    kappa: f64,
    /// `pref · κ^{-2b}`.
    scale: f64,
}

impl DuchonHybridEvaluator {
    /// The orders have to pass [`duchon_hybrid_stable_integral_applies`].
    pub(crate) fn new(
        kappa: f64,
        p_order: usize,
        s_order: usize,
        k_dim: usize,
    ) -> Result<Self, BasisError> {
        assert!(
            duchon_hybrid_stable_integral_applies(p_order, s_order, k_dim),
            "DuchonHybridEvaluator precondition violated: 2(p+s) > d and 2p < d required (p={p_order}, s={s_order}, d={k_dim})"
        );
        let profile = duchon_radial_profile(p_order, s_order, k_dim)?;
        let scale = profile.kappa_scale(kappa);
        Ok(Self {
            profile,
            p_order,
            s_order,
            k_dim,
            kappa,
            scale,
        })
    }

    /// `φ(r) − φ(0)`. A kernel that is infinite at its center has none at 0.
    ///
    /// The side conditions take the constant `φ(0)` out of the penalty and of every row of the
    /// design. At a long length scale it is all of the kernel's size, and leaving it in costs about
    /// `2b·log₁₀ ℓ` digits: with `d = 6`, `p = s = 2` and `ℓ = 2e7` the kernel was 1e11, the
    /// penalty 1e−2, and that had negative eigenvalues (gam#2735). The law `φ_ψ = δφ + rφ_r` holds
    /// without the constant too.
    pub(crate) fn value(&self, r: f64) -> Result<f64, BasisError> {
        require_distance(r)?;
        if r == 0.0 {
            return self.profile.origin_value().map(|_| 0.0);
        }
        self.scaled(self.profile.origin_reduced_value(self.kappa * r), r)
    }

    /// `pref · κ^{-2b}` times what the profile gives for the distance `r`.
    #[inline]
    fn scaled(&self, shape: f64, r: f64) -> Result<f64, BasisError> {
        let value = self.scale * shape;
        if !value.is_finite() {
            crate::bail_invalid_basis!(
                "non-finite Duchon hybrid value at r={r}, p={}, s={}, d={}",
                self.p_order,
                self.s_order,
                self.k_dim
            );
        }
        Ok(value)
    }

    /// `φ(r)`, which is the better one far from the center: there `φ(r) − φ(0)` is about `−φ(0)`,
    /// and what the side conditions keep has lost `φ(0)/φ(r)` of its precision (gam#4588).
    pub(crate) fn value_with_origin(&self, r: f64) -> Result<f64, BasisError> {
        require_distance(r)?;
        let shape = if r == 0.0 {
            self.profile.origin_value()?
        } else {
            self.profile.value(self.kappa * r)
        };
        self.scaled(shape, r)
    }

    /// Whether the values of a row with distances from `r_min` to `r_max` are smaller with `φ(0)`
    /// than without. `φ` falls with the distance, so the largest are `φ(r_min)` and
    /// `φ(0) − φ(r_max)` (gam#4588).
    pub(crate) fn row_keeps_origin(&self, r_min: f64, r_max: f64) -> Result<bool, BasisError> {
        let Ok(origin) = self.profile.origin_value().map(|g0| self.scale * g0) else {
            return Ok(false);
        };
        let nearest = self.value_with_origin(r_min)?;
        let farthest = self.value_with_origin(r_max)?;
        Ok(nearest.abs() < (origin - farthest).abs())
    }

    /// `q = φ′/r` and `t = q′/r` for `r > 0`, from the derivatives of the profile:
    /// `φ⁽ᵐ⁾(r) = pref · κ^{m−2b} · G⁽ᵐ⁾(κr)`. The sum of the parts would leave them two digits at
    /// `d = 16`, `p = 1`, `s = 9` (gam#1453).
    pub(crate) fn quotients(&self, r: f64) -> [f64; 2] {
        assert!(r > 0.0 && r.is_finite(), "the quotients of a kernel need r > 0, got r={r}");
        let kappa = self.kappa;
        let g = self.profile.derivatives(kappa * r);
        let phi1 = self.scale * kappa * g[1];
        let phi2 = self.scale * kappa * kappa * g[2];
        let inv_r = 1.0 / r;
        let q_r = phi2 * inv_r - phi1 * inv_r * inv_r;
        [phi1 * inv_r, q_r * inv_r]
    }
}

/// Whether the single integral of [`DuchonHybridEvaluator`] exists for these orders: a genuine
/// Matérn blend (`s ≥ 1`) with an integrable `w → 0` endpoint (`2p < d`).
///
/// The others keep the partial fractions: `s = 0` is one polyharmonic block and `p = 0` one
/// Matérn block (the integral carries `1/Γ(p)`), and `2p ≥ d` is only reached in low dimensions,
/// where the blocks do not cancel.
#[inline]
pub(crate) fn duchon_hybrid_stable_integral_applies(
    p_order: usize,
    s_order: usize,
    k_dim: usize,
) -> bool {
    p_order >= 1 && s_order >= 1 && 2 * p_order < k_dim
}

/// `φ` and its derivatives `(1/r · d/dr)^k φ`, one for each slot of `out`, near a center.
///
/// `φ` has the transform `ρ^{−2p} (κ² + ρ²)^{−s}`. With `b = p + s − d/2 > 0` it is
///
/// ```text
/// φ(r) = Σ_j A_j r^{2j} + Σ_i B_i r^{2b+2i},
/// A_j = (−1)^j κ^{2j−2b} Γ(d/2+j−p) Γ(b−j) / (2^d π^{d/2} 4^j j! Γ(d/2+j) Γ(s)),
/// B_i = C(−s, i) κ^{2i} Γ(−b−i) / (4^{p+s+i} π^{d/2} Γ(p+s+i)).
/// ```
///
/// Every coefficient is a single product, so no digits are lost, unlike in the sum of the
/// partial fractions. In even dimensions some `Γ` have a pole. Then `(−1)^n/n!` takes the
/// place of `Γ(−n)`, and `A_j` gets one of two factors, with `ψ` for the digamma function:
///
/// ```text
/// j ≥ b:        ψ(j−b+1) + ψ(j+1) + ψ(d/2+j) − ψ(d/2+j−p) − 2 ln(κr/2),   with all of B in it
/// j ≤ p − d/2:  ψ(p−d/2−j+1) − ψ(b−j) − ψ(j+1) − ψ(d/2+j) + 2 ln(κ/2).
/// ```
///
/// The second one belongs to partial fractions `r^{2n} ln r` without a term `r^{2n}`. `r` may
/// be 0 for the orders `k < b`; the others have no value there, and what `out` then holds for
/// them is not finite. The terms grow until `j ≈ κr/2` and cancel: the sum has all its digits
/// for `κr ≤ 1` and loses at most two of them up to `κr = 6`.
pub(crate) fn duchon_center_expansion(
    r: f64,
    kappa: f64,
    p_order: usize,
    s_order: usize,
    k_dim: usize,
    out: &mut [f64],
) {
    duchon_center_expansion_past(0, r, kappa, p_order, s_order, k_dim, out);
}

/// [`duchon_center_expansion`] without its polynomials `r^{2j}`, `j < head`.
pub(crate) fn duchon_center_expansion_past(
    head: usize,
    r: f64,
    kappa: f64,
    p_order: usize,
    s_order: usize,
    k_dim: usize,
    out: &mut [f64],
) {
    out.fill(0.0);
    let add = |out: &mut [f64], mut term: LogPower, z: f64| {
        for sum in out.iter_mut() {
            if term.log == 0.0 && term.pure == 0.0 {
                break;
            }
            *sum += term.value(z);
            term = term.derivative().over_r();
        }
    };
    let twice_b = 2 * (p_order + s_order) as i32 - k_dim as i32;
    if s_order == 0 {
        // Without a Matérn factor the kernel is its first power alone, in any unit of length.
        add(out, LogPower::polyharmonic(p_order as f64, k_dim), r);
        return;
    }
    let z = kappa * r;
    let mut before = [f64::NAN; 5];
    for (step, term) in duchon_center_terms(kappa, p_order, s_order, k_dim).enumerate() {
        let exponent = 2 * step as i32;
        // The logarithm that stays is `ln r = ln z − ln κ`.
        let pure = if step < head { -term.log * kappa.ln() } else { term.pure };
        add(out, LogPower::of_whole_power(exponent, term.log, pure), z);
        add(out, LogPower::of_whole_power(twice_b + exponent, 0.0, term.odd), z);
        // Past `p + s` the terms fall like those of an exponential series. An order without a
        // value at the center adds up infinities of both signs, and `NaN` equals nothing.
        let settled = out.iter().zip(&before).all(|(now, then)| now == then || !now.is_finite());
        if step > p_order + s_order && settled {
            break;
        }
        before[..out.len()].copy_from_slice(out);
    }
    for (order, sum) in out.iter_mut().enumerate() {
        *sum *= kappa.powf(2.0 * order as f64 - f64::from(twice_b));
    }
}

/// `z^{2j} (log · ln z + pure) + odd · z^{2b+2j}` with `z = κr`: the terms `A_j` and `B_j` of
/// [`duchon_center_expansion`] in units of `κ^{−2b}`.
struct DuchonCenterTerm {
    log: f64,
    pure: f64,
    odd: f64,
}

/// The terms for `j = 0, 1, 2, …` of a kernel with `s ≥ 1`.
fn duchon_center_terms(
    kappa: f64,
    p_order: usize,
    s_order: usize,
    k_dim: usize,
) -> impl Iterator<Item = DuchonCenterTerm> {
    let half_d = 0.5 * k_dim as f64;
    let (p, s) = (p_order as f64, s_order as f64);
    let b = p + s - half_d;
    assert!(b > 0.0, "a kernel with 2(p+s) <= d has no value at its center");
    let (first_power, logarithm) = polyharmonic_constant(p + s, k_dim);
    let low = half_d - p;
    let gamma_low = if logarithm && low <= 0.0 {
        let n = (-low) as usize;
        (if n.is_multiple_of(2) { 1.0 } else { -1.0 }) / factorial_f64(n)
    } else {
        gamma_lanczos(low)
    };
    let mut even = gamma_low * gamma_lanczos(b)
        / ((4.0 * std::f64::consts::PI).powf(half_d) * gamma_lanczos(half_d) * gamma_lanczos(s));
    let mut odd = if logarithm { 0.0 } else { first_power };
    let digamma = |x: f64| digamma_pos_int(x as usize);
    let or_one = |factor: f64| if factor == 0.0 { 1.0 } else { factor };
    (0_u32..).map(move |step| {
        let j = f64::from(step);
        let (from_pole, to_pole) = (low + j, b - j);
        let (log, pure) = if !logarithm || (from_pole > 0.0 && to_pole > 0.0) {
            (0.0, even)
        } else if to_pole <= 0.0 {
            let digammas = digamma(1.0 - to_pole) + digamma(j + 1.0) + digamma(half_d + j)
                - digamma(from_pole);
            (-2.0 * even, even * (digammas + 2.0 * std::f64::consts::LN_2))
        } else {
            let digammas = digamma(1.0 - from_pole)
                - digamma(to_pole)
                - digamma(j + 1.0)
                - digamma(half_d + j);
            (0.0, even * (digammas + 2.0 * (0.5 * kappa).ln()))
        };
        let term = DuchonCenterTerm { log, pure, odd };
        even *= -or_one(from_pole) / (4.0 * (j + 1.0) * (half_d + j) * or_one(to_pole - 1.0));
        odd *= (s + j) / (4.0 * (j + 1.0) * (p + s + j) * (b + j + 1.0));
        term
    })
}

/// The polynomials `r^{2j}`, `j < p`, of [`duchon_center_expansion`].
pub(crate) fn duchon_center_polynomial(
    r: f64,
    kappa: f64,
    p_order: usize,
    s_order: usize,
    k_dim: usize,
) -> f64 {
    if s_order == 0 {
        return 0.0;
    }
    let mut sum = 0.0;
    let terms = duchon_center_terms(kappa, p_order, s_order, k_dim).take(p_order);
    for (j, term) in terms.enumerate() {
        sum += (term.pure + term.log * kappa.ln()) * (kappa * r).powi(2 * j as i32);
    }
    sum * kappa.powi(k_dim as i32 - 2 * (p_order + s_order) as i32)
}

#[inline(always)]
pub(crate) fn stable_euclidean_norm<I>(components: I) -> f64
where
    I: IntoIterator<Item = f64>,
    I::IntoIter: Clone,
{
    let components = components.into_iter();
    // The plain sum of squares is right unless it overflows or underflows, and then the sum itself
    // shows it. The scaled form below has a division for each component, and this runs for every
    // pair of a row and a center in every design.
    let mut plain = 0.0_f64;
    let mut any_nonzero = false;
    for component in components.clone() {
        if component != 0.0 {
            any_nonzero = true;
        }
        plain += component * component;
    }
    if plain.is_finite() && (plain >= f64::MIN_POSITIVE / f64::EPSILON || !any_nonzero) {
        return plain.sqrt();
    }
    let mut scale = 0.0_f64;
    let mut sumsq = 1.0_f64;
    let mut has_nonzero = false;
    for component in components {
        let abs = component.abs();
        if abs == 0.0 {
            continue;
        }
        if !abs.is_finite() {
            return f64::INFINITY;
        }
        if !has_nonzero {
            scale = abs;
            has_nonzero = true;
            continue;
        }
        if scale < abs {
            let ratio = scale / abs;
            sumsq = 1.0 + sumsq * ratio * ratio;
            scale = abs;
        } else {
            let ratio = abs / scale;
            sumsq += ratio * ratio;
        }
    }
    if has_nonzero {
        scale * sumsq.sqrt()
    } else {
        0.0
    }
}

#[inline]
pub(crate) fn centered_aniso_log_scale_mean(eta: &[f64]) -> f64 {
    if eta.len() <= 1 {
        0.0
    } else {
        eta.iter().sum::<f64>() / eta.len() as f64
    }
}

/// The scale `exp(ψ)` of an axis, for the contrast `ψ = value − mean`.
///
/// The contrast is never pinned to a box: `set_spatial_aniso_log_scales` refuses one whose weight
/// `exp(2ψ)` is not a positive finite double, and one from any other route reaches the finiteness
/// checks of the design and the penalties as it is.
#[inline]
pub(crate) fn aniso_axis_scale(value: f64, mean: f64) -> f64 {
    (value - mean).exp()
}

/// The weight `exp(2ψ)` of an axis in the squared distance.
#[inline]
pub(crate) fn aniso_metric_weight(value: f64, mean: f64) -> f64 {
    (2.0 * (value - mean)).exp()
}

pub(crate) fn centered_aniso_metric_weights(eta: &[f64]) -> Vec<f64> {
    let mean = centered_aniso_log_scale_mean(eta);
    eta.iter()
        .map(|&value| aniso_metric_weight(value, mean))
        .collect()
}

/// The distance `√(Σ_a exp(2ψ_a)·(x_a − c_a)²)`, with the scales `exp(ψ_a)` computed once by
/// [`aniso_axis_scales`]. Computing them for every `(row, center)` pair took 2.6–3.8 %
/// of a Duchon fit at `n = 50,000`, `k = 500`, `d = 6`.
#[inline]
pub(crate) fn aniso_distance_with_scales(data_row: &[f64], center: &[f64], scales: &[f64]) -> f64 {
    assert_eq!(data_row.len(), center.len());
    assert_eq!(data_row.len(), scales.len());
    stable_euclidean_norm((0..data_row.len()).map(|a| scales[a] * (data_row[a] - center[a])))
}

#[inline(always)]
pub(crate) fn euclidean_distance_rows(
    lhs: ArrayView2<'_, f64>,
    lhs_row: usize,
    rhs: ArrayView2<'_, f64>,
    rhs_row: usize,
) -> f64 {
    assert_eq!(lhs.ncols(), rhs.ncols());
    stable_euclidean_norm((0..lhs.ncols()).map(|axis| lhs[[lhs_row, axis]] - rhs[[rhs_row, axis]]))
}

#[inline(always)]
pub(crate) fn aniso_axis_scales(eta: &[f64]) -> Vec<f64> {
    let eta_mean = centered_aniso_log_scale_mean(eta);
    eta.iter()
        .map(|&value| aniso_axis_scale(value, eta_mean))
        .collect()
}

#[inline(always)]
pub(crate) fn aniso_distance_rows_with_scales(
    lhs: ArrayView2<'_, f64>,
    lhs_row: usize,
    rhs: ArrayView2<'_, f64>,
    rhs_row: usize,
    axis_scales: &[f64],
) -> f64 {
    assert_eq!(lhs.ncols(), rhs.ncols());
    assert_eq!(lhs.ncols(), axis_scales.len());
    stable_euclidean_norm(
        (0..lhs.ncols())
            .map(|axis| axis_scales[axis] * (lhs[[lhs_row, axis]] - rhs[[rhs_row, axis]])),
    )
}

pub(crate) fn fill_symmetric_from_row_kernel<F>(
    matrix: &mut Array2<f64>,
    kernel: F,
) -> Result<(), BasisError>
where
    F: Fn(usize, usize) -> Result<f64, BasisError> + Sync,
{
    assert_eq!(matrix.nrows(), matrix.ncols());
    let k = matrix.nrows();
    // The kernels passed here are pure functions of the (symmetric) pairwise
    // center distance, so `kernel(i, j) == kernel(j, i)`. Evaluate only the
    // upper triangle (including the diagonal) in parallel — each row task
    // touches only its own `j >= i` cells, so the borrows stay disjoint — then
    // mirror into the lower triangle. This halves the (sqrt + special-function)
    // kernel evaluations relative to filling every cell independently, with no
    // change to the resulting matrix (still exactly symmetric).
    matrix
        .axis_iter_mut(Axis(0))
        .into_par_iter()
        .enumerate()
        .try_for_each(|(i, mut row)| {
            for j in i..k {
                row[j] = kernel(i, j)?;
            }
            Ok::<(), BasisError>(())
        })?;
    for i in 1..k {
        for j in 0..i {
            matrix[[i, j]] = matrix[[j, i]];
        }
    }
    Ok(())
}

/// The points with each axis times its scale `exp(ψ_a)`, so that their Euclidean distances are the
/// distances of the anisotropic kernel. Bounds on `κ` must come from these.
pub(crate) fn points_in_aniso_y_space(points: ArrayView2<'_, f64>, eta: &[f64]) -> Array2<f64> {
    assert_eq!(points.ncols(), eta.len());
    &points * &Array1::from(aniso_axis_scales(eta))
}

/// Compute per-axis standard deviations of knot center coordinates.
///
/// Returns σ_a for each axis column of `centers`. An axis whose spread is inside
/// the rounding of its own mean (a constant column) carries no shape
/// information, so it takes the geometric mean of the informative axes' σ, which
/// gives it a zero contrast in [`initial_aniso_contrasts`]; with no informative
/// axis every σ is 1. Nothing is clamped: rescaling the centers rescales every σ
/// alike and leaves the contrasts unchanged. A non-finite spread is kept, so it
/// reaches the contrasts' consumers as it is.
pub(crate) fn knot_cloud_axis_scales(centers: ArrayView2<'_, f64>) -> Vec<f64> {
    let k = centers.nrows();
    let d = centers.ncols();
    if k < 2 || d == 0 {
        return vec![1.0; d];
    }
    let n = k as f64;
    let spread: Vec<Option<f64>> = (0..d)
        .map(|a| {
            let col = centers.column(a);
            let mean = col.sum() / n;
            let var = col.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0);
            let sigma = var.sqrt();
            // A constant column's deviations are the rounding of its k-term mean.
            let max_abs = col.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
            let band = gam_linalg::roundoff::accumulation_band(k, max_abs);
            (!(sigma <= band)).then_some(sigma)
        })
        .collect();
    let informative: Vec<f64> = spread.iter().flatten().copied().collect();
    let neutral = if informative.is_empty() {
        1.0
    } else {
        (informative.iter().map(|s| s.ln()).sum::<f64>() / informative.len() as f64).exp()
    };
    spread
        .into_iter()
        .map(|sigma| sigma.unwrap_or(neutral))
        .collect()
}

/// Compute initial anisotropy contrasts η_a from knot center geometry.
///
/// Returns η_a = −ln(σ_a) + (1/d) Σ_b ln(σ_b), which satisfies Ση_a = 0
/// by construction. Axes with more spread get negative η_a (smaller κ_a,
/// longer correlation range), axes with less spread get positive η_a.
///
/// If d ≤ 1, returns an empty vector (anisotropy is meaningless for 1-D).
pub fn initial_aniso_contrasts(centers: ArrayView2<'_, f64>) -> Vec<f64> {
    let d = centers.ncols();
    if d <= 1 {
        return Vec::new();
    }
    let scales = knot_cloud_axis_scales(centers);
    let mean_neg_log: f64 = scales.iter().map(|&s| -s.ln()).sum::<f64>() / d as f64;
    scales
        .iter()
        .map(|&scale| -scale.ln() - mean_neg_log)
        .collect()
}

/// The contrasts `η` minus their mean. `None` means no anisotropy.
///
/// All-zero contrasts stay zero, the isotropic metric, and the design is continuous in `η` there
/// (#1042). Contrasts from the centers are [`auto_seed_aniso_contrasts`].
pub(crate) fn centered_aniso_contrasts(aniso: Option<&[f64]>) -> Option<Vec<f64>> {
    aniso.map(center_aniso_log_scales)
}

/// [`centered_aniso_contrasts`], except that all-zero contrasts ask for those of the centers
/// ([`initial_aniso_contrasts`]).
pub(crate) fn auto_seed_aniso_contrasts(
    centers: ArrayView2<'_, f64>,
    aniso: Option<&[f64]>,
) -> Option<Vec<f64>> {
    let eta = aniso?;
    if eta.len() > 1 && centers.ncols() > 1 && eta.iter().all(|&e| e == 0.0) {
        return Some(center_aniso_log_scales(&initial_aniso_contrasts(centers)));
    }
    Some(center_aniso_log_scales(eta))
}

/// What all-zero `aniso_log_scales` mean to the design of a Matérn smooth.
///
/// The centers do not tell the two apart: when the search over `κ` builds a design again, a rule
/// for the centers has become a list of them, as in a request that names its centers. So the
/// caller says which it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AnisoSeedMode {
    /// "Start from the centers" ([`auto_seed_aniso_contrasts`]). The search over `κ` takes its
    /// gradient at the same start.
    AutoSeedFromGeometry,
    /// The isotropic kernel ([`centered_aniso_contrasts`]), as `matern_basis` of the Python
    /// module and its derivatives promise (#1042).
    Literal,
}

/// The contrasts a Matérn design is built with.
pub(crate) fn resolve_matern_forward_aniso(
    mode: AnisoSeedMode,
    centers: ArrayView2<'_, f64>,
    aniso: Option<&[f64]>,
) -> Option<Vec<f64>> {
    match mode {
        AnisoSeedMode::Literal => centered_aniso_contrasts(aniso),
        AnisoSeedMode::AutoSeedFromGeometry => auto_seed_aniso_contrasts(centers, aniso),
    }
}

pub(crate) fn pairwise_distance_bounds(points: ArrayView2<'_, f64>) -> Option<(f64, f64)> {
    let n = points.nrows();
    let d = points.ncols();
    if n < 2 || d == 0 {
        return None;
    }
    let mut r_min = f64::INFINITY;
    let mut r_max = 0.0_f64;
    for i in 0..n {
        for j in (i + 1)..n {
            let r = stable_euclidean_norm((0..d).map(|c| points[[i, c]] - points[[j, c]]));
            if r.is_finite() && r > 0.0 {
                r_min = r_min.min(r);
                r_max = r_max.max(r);
            }
        }
    }
    if r_min.is_finite() && r_max.is_finite() && r_min > 0.0 && r_max > 0.0 {
        Some((r_min, r_max))
    } else {
        None
    }
}

/// [`pairwise_distance_bounds`] of at most 1024 of the points.
///
/// The largest distance of a sample is at most the true one, and the smallest at least the true
/// one. So the window for `κ` that `spatial_term_psi_bounds` makes of them can only be narrower,
/// by the ratios of the distances, and it is made again from all distances of the centers once
/// these are known.
///
/// The rows are spread evenly over all of them, the first and the last included. A sample of the
/// first rows would see less of the cloud the more rows there are, and the search over `κ` would
/// depend on `n` (#1033).
pub(crate) fn pairwise_distance_bounds_sampled(points: ArrayView2<'_, f64>) -> Option<(f64, f64)> {
    const SAMPLE: usize = 1024;
    let n = points.nrows();
    if n <= SAMPLE {
        return pairwise_distance_bounds(points);
    }
    let (span, steps) = ((n - 1) as f64, (SAMPLE - 1) as f64);
    let rows: Vec<usize> =
        (0..SAMPLE).map(|step| (step as f64 * span / steps).round() as usize).collect();
    pairwise_distance_bounds(points.select(Axis(0), &rows).view())
}
