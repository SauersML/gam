//! The hybrid Duchon–Matérn kernel as one function of one variable.
//!
//! The kernel with the spectrum `|ω|^{-2p} (κ² + |ω|²)^{-s}` in `d` dimensions is (#1424)
//!
//! ```text
//! φ(r; κ) = pref · κ^{-2b} · G(κ r),   b = p + s − d/2,   pref = (4π)^{-d/2} / (Γ(p) Γ(s)),
//! G(ρ)    = ∫₀¹ (1−w)^{p−1} w^{s−1} · 2 (ρ/(2√w))^b K_b(ρ √w) dw.
//! ```
//!
//! Every length scale and every radial derivative, `φ^{(m)}(r) = pref κ^{m−2b} G^{(m)}(κ r)`, comes
//! from `G … G⁗`. They are tabulated once per `(p, s, d)` and process, and every pair of points
//! reads the table. No fixed quadrature rule per pair does: for half-integer `b` the integrand has
//! a fractional power of `w` at 0, and for a large `ρ` all of it lies in a peak of width `1/ρ²`
//! there, while the kernel still has its polyharmonic tail `ρ^{-(d−2p)}`.
//!
//! ## The integral
//!
//! In `v = √w` it is
//!
//! ```text
//! G^{(m)}(ρ) = 2^{2−b} ∫₀¹ v^{d−2p−1+m} (1−v²)^{p−1} T_m(ρ v) dv,   T_m(z) = ∂_z^m [z^b K_b(z)],
//! ```
//!
//! with an integer power of `v` at 0. The tanh–sinh rule resolves that end and the `z^{2b} ln z`
//! of an integer `b`. It halves its step until two levels agree to [`REFERENCE_RTOL`] of the
//! absolute sum. A panel where they don't is bisected, and one that stays unresolved is an error.
//!
//! ## The table
//!
//! `S_m(u) = G^{(m)}(e^u) · (1 + e^{2u})^{(d−2p+m)/2}` goes to a constant for large `ρ`. All five are
//! interpolated in `u = ln ρ` on the same Chebyshev panels, which are bisected until
//! 1. the last two coefficients of each are below [`chebyshev_tail_tolerance`] of its largest (the
//!    nearest singularity is at `Im u = ±π`, so they fall geometrically), and
//! 2. `S_0`, which is positive, spans at most a factor `e` on a panel. Its absolute bound there is
//!    then a relative one. The derivatives cross zero, where no relative bound can hold.
//!
//! One more point in each panel is compared with the integral, and
//! [`DuchonRadialProfile::resolution`] says how far the two may be apart.
//!
//! Below [`rho_value_floor`] the value is `G(0) = Γ(b) B(s−b, p)`, and above [`rho_ceiling`] the
//! last panel's value times the exact envelope, both to `ε`. The derivatives go down to
//! [`rho_derivative_floor`].

use super::*;
use gam_math::sparse_grid::CompensatedSum;
use std::sync::OnceLock;

/// Chebyshev coefficients per panel. A panel narrower than one e-fold whose
/// interpoland is analytic in a strip of half-width `π` converges faster than
/// `4^{-k}`, so 32 coefficients reach `f64` resolution with margin; wider
/// panels bisect until they do.
const PANEL_ORDER: usize = 32;

/// Highest radial derivative order the profile carries (`φ⁗` feeds `t_rr`).
pub(crate) const MAX_DERIVATIVE_ORDER: usize = 4;
const CHANNELS: usize = MAX_DERIVATIVE_ORDER + 1;
const ORDER_SHIFTS: usize = 2 * MAX_DERIVATIVE_ORDER + 1;

/// Relative agreement of two successive tanh–sinh levels, against the sum of
/// the absolute contributions. A converged level's own rounding is bounded by
/// `n · ε · Σ|terms|` for its 100–300 nodes, and the term evaluations feeding
/// it carry up to two lost digits at the series/recurrence crossover of
/// [`TermEvaluator`]; 256ε covers both.
pub(crate) const REFERENCE_RTOL: f64 = 256.0 * f64::EPSILON;

/// `z` below which an integer-order `z^b K_b(z)` and its derivatives are
/// taken from the ascending series (exact rational coefficients, no
/// cancellation) and above which from the Bessel recurrence term lists. At
/// this point each form loses at most two digits: the series' logarithmic
/// and regular parts cancel by a factor `~10` (`z^n I_n(z) ln(z/2)` against
/// `z^n K_n(z)`), and the recurrence's largest term `z^{b−4} K_{b+4}(z)`
/// exceeds `T_4(z)` by a factor `~70` for `b = 1`.
const SERIES_CROSSOVER_Z: f64 = 2.5;

/// Terms of the ascending Bessel series kept below the crossover: at
/// `z = 2.5` the `k`-th term `(z²/4)^k / (k! (n+k)!)` is under `ε` of the
/// first for `k ≥ 14`.
const SERIES_TERMS: usize = 20;

/// Euler–Mascheroni constant, `ψ(1) = −γ`.
const EULER_MASCHERONI: f64 = 0.577_215_664_901_532_9;

/// Bisection depth of the adaptive reference: `2^6` slivers of a panel that
/// is itself already the peak's own width leave nothing for a bisection to
/// resolve, so a failure past it is reported, not halved again.
const REFERENCE_MAX_BISECTIONS: u32 = 6;

/// One tanh–sinh panel's outcome. Only a converged panel carries values a
/// caller may use; an unresolved one carries the numbers its convergence test
/// saw, which the caller bisects on or reports.
enum PanelEstimate {
    Converged([f64; CHANNELS]),
    Unresolved {
        values: [f64; CHANNELS],
        abs_sums: [f64; CHANNELS],
        last_delta: [f64; CHANNELS],
    },
}

/// Ceiling on the last two Chebyshev coefficients relative to the largest: the
/// sampled values carry [`REFERENCE_RTOL`], and a 32-point cosine transform of
/// values with that noise cannot resolve a tail below a few multiples of it.
pub(crate) fn chebyshev_tail_tolerance() -> f64 {
    4.0 * REFERENCE_RTOL
}

/// Largest ratio `max|S| / min|S|` a sign-definite panel may span, so that the
/// certified absolute bound is at most `e` times a relative one anywhere in it.
const PANEL_DYNAMIC_RANGE: f64 = std::f64::consts::E;

/// tanh–sinh abscissa cut: at `|t| = 3` the node sits `5e-14` of the panel
/// width from its end and its weight is below the sum's resolution. Levels
/// halve the step from `1/8` down to `1/256`.
const TANH_SINH_T_MAX: f64 = 3.0;
const TANH_SINH_FIRST_LEVEL: u32 = 3;
const TANH_SINH_LAST_LEVEL: u32 = 8;

/// Below this `ρ` the deviation `G(ρ) − G(0)` is under `ε · G(0)`, so the
/// closed-form origin value is the profile. The deviation's leading power is
/// `ρ^{min(2, d−2p)}`: the analytic `ρ²` term, or the polyharmonic `ρ^{d−2p}`
/// branch when that is lower — a `d − 2p = 1` kernel has a linear cusp at
/// the origin, and its floor is `ε`, not `√ε`.
pub(crate) fn rho_value_floor(d: usize, p: usize) -> f64 {
    let leading = (d - 2 * p).min(2) as f64;
    0.1 * f64::EPSILON.powf(1.0 / leading)
}

/// The derivative channels' lower edge: two decades under the collision floor
/// every operator consumer applies (`DUCHON_DERIVATIVE_R_FLOOR_REL · ℓ`, i.e.
/// `ρ = 1e-5`), so that floor sits inside the certified range with margin.
pub(crate) fn rho_derivative_floor() -> f64 {
    DUCHON_DERIVATIVE_R_FLOOR_REL * 1e-2
}

/// The profile's upper edge. Past it the scaled channels are their limits up
/// to a relative `O(ρ^{-2})` remainder, which is `ε` at `ρ = 1/√ε`.
pub(crate) fn rho_ceiling() -> f64 {
    1.0 / f64::EPSILON.sqrt()
}

/// `z^b` for integer or half-integer `b` and `z > 0`.
fn pow_b(z: f64, b: f64) -> f64 {
    let two_b = (2.0 * b).round() as i32;
    if two_b % 2 == 0 {
        z.powi(two_b / 2)
    } else {
        z.powi(two_b / 2) * z.sqrt()
    }
}

/// One Chebyshev panel of the scaled channels on `u ∈ [u_lo, u_hi]`.
#[derive(Clone, Debug)]
struct Panel {
    u_lo: f64,
    u_hi: f64,
    coeff: [[f64; PANEL_ORDER]; CHANNELS],
    /// Largest `|S_m|` sampled on the panel, per channel: the scale the tail
    /// certificate is stated against.
    scale: [f64; CHANNELS],
}

impl Panel {
    /// Clenshaw evaluation of channel `m` at `u` (inside the panel).
    fn eval(&self, m: usize, u: f64) -> f64 {
        let x = (2.0 * u - (self.u_lo + self.u_hi)) / (self.u_hi - self.u_lo);
        let x2 = 2.0 * x;
        let coeff = &self.coeff[m];
        let mut b1 = 0.0_f64;
        let mut b2 = 0.0_f64;
        for &c in coeff.iter().skip(1).rev() {
            let b0 = c + x2 * b1 - b2;
            b2 = b1;
            b1 = b0;
        }
        0.5 * coeff[0] + x * b1 - b2
    }
}

/// The derivative-order term lists `T_m(z) = Σ_{k,j} coef[m][k][j] · z^{b−k} ·
/// K_{|b+j−4|}(z)`: `k` = number of power-lowering steps, `j − 4` = order
/// shift, produced by `∂_z [c z^a K_ν] = c a z^{a−1} K_ν − (c/2) z^a (K_{ν−1}
/// + K_{ν+1})`. After `m` steps the shifts stay within `±m`, so the index
/// arithmetic never leaves the table.
#[derive(Clone, Debug)]
struct TermTable {
    coef: [[[f64; ORDER_SHIFTS]; CHANNELS]; CHANNELS],
}

impl TermTable {
    fn new(b: f64) -> Self {
        let mut coef = [[[0.0_f64; ORDER_SHIFTS]; CHANNELS]; CHANNELS];
        coef[0][0][MAX_DERIVATIVE_ORDER] = 1.0;
        for m in 0..MAX_DERIVATIVE_ORDER {
            for k in 0..=m {
                let a = b - k as f64;
                for j in 1..ORDER_SHIFTS - 1 {
                    let c = coef[m][k][j];
                    if c == 0.0 {
                        continue;
                    }
                    if a != 0.0 {
                        coef[m + 1][k + 1][j] += c * a;
                    }
                    coef[m + 1][k][j - 1] -= 0.5 * c;
                    coef[m + 1][k][j + 1] -= 0.5 * c;
                }
            }
        }
        Self { coef }
    }

    /// `T_0(z) … T_4(z)` from `z`, `z^b` and the Bessel ladder
    /// `k[j] = K_{|b + j − 4|}(z)`.
    fn evaluate(&self, z: f64, z_pow_b: f64, k: &[f64; ORDER_SHIFTS]) -> [f64; CHANNELS] {
        let inv_z = 1.0 / z;
        let mut z_pow = [0.0_f64; CHANNELS];
        z_pow[0] = z_pow_b;
        for k_idx in 1..CHANNELS {
            z_pow[k_idx] = z_pow[k_idx - 1] * inv_z;
        }
        let mut out = [0.0_f64; CHANNELS];
        for (m, slot) in out.iter_mut().enumerate() {
            let mut acc = CompensatedSum::default();
            for (k_idx, row) in self.coef[m].iter().enumerate().take(m + 1) {
                for (j, &c) in row.iter().enumerate() {
                    if c != 0.0 {
                        acc.add(c * z_pow[k_idx] * k[j]);
                    }
                }
            }
            *slot = acc.value();
        }
        out
    }
}

/// `K_{|b + j − 4|}(z)` for `j = 0..9`, from two seeds and the upward
/// recurrence `K_{ν+1} = K_{ν−1} + (2ν/z) K_ν` (stable for `K`), for integer
/// or half-integer `b > 0`.
fn bessel_k_ladder(b: f64, z: f64) -> [f64; ORDER_SHIFTS] {
    let half_integer = (2.0 * b).round() as i64 % 2 != 0;
    let lowest = if half_integer { 0.5 } else { 0.0 };
    let orders: [f64; ORDER_SHIFTS] =
        std::array::from_fn(|j| (b + j as f64 - MAX_DERIVATIVE_ORDER as f64).abs());
    let index = |order: f64| (order - lowest).round() as usize;
    let mut ladder = if half_integer {
        let first = bessel_k_half_integer_order(0, z);
        vec![first, first * (1.0 + 1.0 / z)]
    } else {
        vec![bessel_k_integer_order(0, z), bessel_k_integer_order(1, z)]
    };
    for idx in 2..=index(orders.iter().copied().fold(0.0, f64::max)) {
        let nu = (idx - 1) as f64 + lowest;
        ladder.push(ladder[idx - 2] + 2.0 * nu * ladder[idx - 1] / z);
    }
    orders.map(|order| ladder[index(order)])
}

/// tanh–sinh nodes of one refinement level on `(-1, 1)`: the abscissae NEW to
/// that level (every abscissa at the first level, the odd multiples of the
/// step afterwards), each as `(offset from the nearer endpoint in units of the
/// half-width, endpoint is the left one, weight including the step)`. The
/// offset `1 − |x| = 2 / (e^{2|y|} + 1)` is formed directly, so a node
/// `1e-14` from an endpoint keeps its full relative precision — that is what
/// resolves the endpoint power.
fn tanh_sinh_level(level: u32) -> Vec<(f64, bool, f64)> {
    let h = 2.0_f64.powi(-(level as i32));
    let first = level == TANH_SINH_FIRST_LEVEL;
    let max_k = (TANH_SINH_T_MAX / h).floor() as i64;
    let mut nodes = Vec::new();
    let mut k: i64 = if first { 0 } else { 1 };
    while k <= max_k {
        for sign in [-1.0_f64, 1.0] {
            if k == 0 && sign > 0.0 {
                continue;
            }
            let t = sign * k as f64 * h;
            let y = std::f64::consts::FRAC_PI_2 * t.sinh();
            let offset_unit = 2.0 / ((2.0 * y.abs()).exp() + 1.0);
            let weight_unit = std::f64::consts::FRAC_PI_2 * t.cosh() / (y.cosh() * y.cosh());
            nodes.push((offset_unit, t < 0.0, weight_unit * h));
        }
        k += if first { 1 } else { 2 };
    }
    nodes
}

fn tanh_sinh_levels() -> &'static [Vec<(f64, bool, f64)>] {
    static LEVELS: OnceLock<Vec<Vec<(f64, bool, f64)>>> = OnceLock::new();
    LEVELS.get_or_init(|| {
        (TANH_SINH_FIRST_LEVEL..=TANH_SINH_LAST_LEVEL)
            .map(tanh_sinh_level)
            .collect()
    })
}

/// A monomial `c · z^q`, optionally times `ln(z/2)`.
#[derive(Clone, Copy, Debug)]
struct Monomial {
    coef: f64,
    power: i32,
    logged: bool,
}

/// Merge like terms (same power, same log flag) and drop the zeros, so a
/// cancellation such as `1 − z − 1` is performed on the exact coefficients
/// and never at evaluation time — where it would leave an absolute `ε` on a
/// value of order `z`.
fn normalize_monomials(mut terms: Vec<Monomial>) -> Vec<Monomial> {
    terms.sort_by(|a, b| (a.logged, a.power).cmp(&(b.logged, b.power)));
    let mut out: Vec<Monomial> = Vec::with_capacity(terms.len());
    for term in terms {
        match out.last_mut() {
            Some(last) if last.logged == term.logged && last.power == term.power => {
                last.coef += term.coef;
            }
            _ => out.push(term),
        }
    }
    out.retain(|term| term.coef != 0.0);
    out
}

/// One derivative of a monomial list: `∂[c z^q] = c q z^{q−1}` and
/// `∂[c z^q ln(z/2)] = c q z^{q−1} ln(z/2) + c z^{q−1}`, merged.
fn differentiate_monomials(terms: &[Monomial]) -> Vec<Monomial> {
    let mut out = Vec::with_capacity(2 * terms.len());
    for &Monomial {
        coef,
        power,
        logged,
    } in terms
    {
        if power != 0 {
            out.push(Monomial {
                coef: coef * power as f64,
                power: power - 1,
                logged,
            });
        }
        if logged {
            out.push(Monomial {
                coef,
                power: power - 1,
                logged: false,
            });
        }
    }
    normalize_monomials(out)
}

fn evaluate_monomials(terms: &[Monomial], z: f64, ln_half_z: f64) -> f64 {
    let mut plain = CompensatedSum::default();
    let mut logged = CompensatedSum::default();
    for &Monomial {
        coef,
        power,
        logged: is_logged,
    } in terms
    {
        let value = coef * z.powi(power);
        if is_logged {
            logged.add(value);
        } else {
            plain.add(value);
        }
    }
    plain.value() + ln_half_z * logged.value()
}

/// `T_m(z) = ∂_z^m [z^b K_b(z)]`, `m = 0..=4`, evaluated without the
/// cancellation that any combination of Bessel values suffers at small `z`
/// once `m > 2b` (the leading `z^{-k-j}` orders of the recurrence terms
/// cancel exactly, leaving `T_m ~ z^{2b−m}` from terms `z^{-(2b+4)}` larger).
///
/// * Half-integer `|b| = n + ½`: `z^b K_{|b|}(z) = √(π/2) e^{-z} Σ_j
///   (n+j)!/(j!(n−j)!) 2^{-j} z^{b−½−j}` — a Laurent polynomial times
///   `e^{-z}`, differentiated exactly, valid at every `z` and for negative
///   `b` (a pure Matérn block, `2(p+s) ≤ d`, has `b ≤ 0`: the kernel is
///   singular at the origin but every `T_m(z)` is finite for `z > 0`).
/// * Integer `|b| = n`: below [`SERIES_CROSSOVER_Z`] the ascending series
///   (times `z^{-2n}` when `b < 0`)
///   `z^n K_n(z) = 2^{n−1} Σ_{k<n} (n−k−1)!/k! (−z²/4)^k + (−1)^{n+1} ln(z/2)
///   z^n I_n(z) + (−1)^n 2^{-n-1} z^{2n} Σ_k [ψ(k+1) + ψ(n+k+1)] (z²/4)^k /
///   (k!(n+k)!)`, differentiated term by term as monomials with and without
///   `ln(z/2)`; above it the Bessel recurrence term lists, where the terms
///   are comparable to the result.
#[derive(Clone, Debug)]
struct TermEvaluator {
    b: f64,
    recurrence: TermTable,
    mode: TermMode,
}

#[derive(Clone, Debug)]
enum TermMode {
    /// `T_m = √(π/2) e^{-z} Σ c z^q`: the Laurent polynomial of
    /// `z^b K_{|b|}(z) / (√(π/2) e^{-z})`, differentiated with
    /// `∂[e^{-z} z^q] = e^{-z} (q z^{q−1} − z^q)`. Valid at every `z` and for
    /// negative `b` (powers then run negative).
    HalfInteger {
        laurent: [Vec<Monomial>; CHANNELS],
    },
    Integer {
        series: [Vec<Monomial>; CHANNELS],
    },
}

impl TermEvaluator {
    fn new(b: f64) -> Self {
        let two_b = (2.0 * b).round() as i64;
        let recurrence = TermTable::new(b);
        let mode = if two_b % 2 != 0 {
            // |b| = n + ½: z^b K_{|b|}(z) = √(π/2) e^{-z} Σ_j (n+j)!/(j!(n−j)!) 2^{-j} z^{b−½−j}.
            let n = ((two_b.abs() - 1) / 2) as usize;
            let base_power = (two_b - 1) / 2; // b − ½ as an integer
            let mut base: Vec<Monomial> = Vec::with_capacity(n + 1);
            for j in 0..=n {
                let num: f64 = (1..=(n + j)).map(|k| k as f64).product();
                let den_j: f64 = (1..=j).map(|k| k as f64).product();
                let den_nj: f64 = (1..=(n - j)).map(|k| k as f64).product();
                base.push(Monomial {
                    coef: num / (den_j * den_nj * 2.0_f64.powi(j as i32)),
                    power: base_power as i32 - j as i32,
                    logged: false,
                });
            }
            let mut laurent: [Vec<Monomial>; CHANNELS] = Default::default();
            laurent[0] = normalize_monomials(base);
            for m in 1..CHANNELS {
                // ∂[e^{-z} Q] = e^{-z} (Q′ − Q), merged so the cancellations
                // happen on the exact coefficients.
                let mut next = differentiate_monomials(&laurent[m - 1]);
                next.extend(laurent[m - 1].iter().map(|t| Monomial {
                    coef: -t.coef,
                    power: t.power,
                    logged: false,
                }));
                laurent[m] = normalize_monomials(next);
            }
            TermMode::HalfInteger { laurent }
        } else {
            // |b| = n: the ascending series of z^n K_n(z); a negative `b`
            // is `z^{-2n}` times it, a shift of every power.
            let n = (two_b.abs() / 2) as usize;
            let power_shift: i32 = if two_b < 0 { -2 * n as i32 } else { 0 };
            let factorial = |k: usize| -> f64 { (1..=k).map(|i| i as f64).product() };
            let digamma_int = |k: usize| -> f64 {
                // ψ(k) = −γ + Σ_{i<k} 1/i for k ≥ 1.
                -EULER_MASCHERONI + (1..k).map(|i| 1.0 / i as f64).sum::<f64>()
            };
            let mut base: Vec<Monomial> = Vec::new();
            for k in 0..n {
                base.push(Monomial {
                    coef: 2.0_f64.powi(n as i32 - 1) * factorial(n - k - 1) / factorial(k)
                        * (-0.25_f64).powi(k as i32),
                    power: 2 * k as i32,
                    logged: false,
                });
            }
            let sign_n = if n % 2 == 0 { 1.0 } else { -1.0 };
            for k in 0..SERIES_TERMS {
                let shared = 0.25_f64.powi(k as i32) / (factorial(k) * factorial(n + k));
                base.push(Monomial {
                    coef: -sign_n * 2.0_f64.powi(-(n as i32)) * shared,
                    power: 2 * (n + k) as i32,
                    logged: true,
                });
                base.push(Monomial {
                    coef: sign_n
                        * 2.0_f64.powi(-(n as i32) - 1)
                        * (digamma_int(k + 1) + digamma_int(n + k + 1))
                        * shared,
                    power: 2 * (n + k) as i32,
                    logged: false,
                });
            }
            for term in &mut base {
                term.power += power_shift;
            }
            let mut series: [Vec<Monomial>; CHANNELS] = Default::default();
            series[0] = normalize_monomials(base);
            for m in 1..CHANNELS {
                series[m] = differentiate_monomials(&series[m - 1]);
            }
            TermMode::Integer { series }
        };
        Self {
            b,
            recurrence,
            mode,
        }
    }

    /// `[T_0, …, T_4](z)` for `z > 0`.
    fn evaluate(&self, z: f64) -> [f64; CHANNELS] {
        match &self.mode {
            TermMode::HalfInteger { laurent } => {
                let scale = std::f64::consts::FRAC_PI_2.sqrt() * (-z).exp();
                std::array::from_fn(|m| scale * evaluate_monomials(&laurent[m], z, 0.0))
            }
            TermMode::Integer { series } => {
                if z <= SERIES_CROSSOVER_Z {
                    let ln_half_z = (0.5 * z).ln();
                    std::array::from_fn(|m| evaluate_monomials(&series[m], z, ln_half_z))
                } else {
                    let ladder = bessel_k_ladder(self.b, z);
                    self.recurrence.evaluate(z, pow_b(z, self.b), &ladder)
                }
            }
        }
    }
}

/// `G(ρ) − G(0)` as `Σ c · ρ^q · ln(ρ/2)^{0|1}`, valid for `ρ ≤` [`SERIES_CROSSOVER_Z`].
///
/// The ascending series of `T_0(z) = z^b K_b(z)` (for half-integer `b`, the
/// Laurent polynomial with `e^{-z}` expanded until `SERIES_CROSSOVER_Z^k / k!`
/// falls under `ε`) is integrated term by term against the reference weight
/// `2^{2−b} v^{d−2p−1} (1−v²)^{p−1}`, with `z = ρ v`, `ln(ρ v/2) = ln(ρ/2) + ln v` and
///
/// ```text
/// ∫₀¹ v^{2a−1} (1−v²)^{p−1} dv       = ½ B(a, p),
/// ∫₀¹ v^{2a−1} (1−v²)^{p−1} ln v dv  = ¼ B(a, p) (ψ(a) − ψ(a + p)),   a = (d − 2p + q)/2.
/// ```
///
/// Every power `q ≥ 0`, so `a ≥ d/2 − p > 0`. The plain `q = 0` term integrates to
/// `Γ(b) B(s − b, p) = G(0)` and is dropped: the deviation from the origin value
/// is summed directly, not formed as the difference of two numbers that agree
/// to every digit at small `ρ` (gam#2735). `z ≤ ρ` on the whole weight, so the
/// integrated series has the integrand series' own validity range.
fn integrated_origin_series(shape: &ProfileShape) -> Vec<Monomial> {
    let integrand = match &shape.terms.mode {
        TermMode::Integer { series } => series[0].clone(),
        TermMode::HalfInteger { laurent } => {
            let mut expansion_terms = 1usize;
            let mut tail = SERIES_CROSSOVER_Z;
            while tail > f64::EPSILON {
                expansion_terms += 1;
                tail *= SERIES_CROSSOVER_Z / expansion_terms as f64;
            }
            let mut expanded = Vec::with_capacity(laurent[0].len() * (expansion_terms + 1));
            for monomial in &laurent[0] {
                let mut coef = std::f64::consts::FRAC_PI_2.sqrt() * monomial.coef;
                for k in 0..=expansion_terms {
                    expanded.push(Monomial {
                        coef,
                        power: monomial.power + k as i32,
                        logged: false,
                    });
                    coef *= -1.0 / (k + 1) as f64;
                }
            }
            normalize_monomials(expanded)
        }
    };
    let p = shape.p as f64;
    let weight = 2.0_f64.powf(2.0 - shape.b);
    let mut integrated = Vec::with_capacity(2 * integrand.len());
    for monomial in &integrand {
        let a = 0.5 * (shape.d as f64 - 2.0 * p + monomial.power as f64);
        let beta = gamma_lanczos(a) * gamma_lanczos(p) / gamma_lanczos(a + p);
        let scaled = weight * monomial.coef * beta;
        if monomial.logged {
            integrated.push(Monomial {
                coef: 0.5 * scaled,
                power: monomial.power,
                logged: true,
            });
            integrated.push(Monomial {
                coef: 0.25
                    * scaled
                    * (gam_math::special::digamma(a) - gam_math::special::digamma(a + p)),
                power: monomial.power,
                logged: false,
            });
        } else if monomial.power != 0 {
            integrated.push(Monomial {
                coef: 0.5 * scaled,
                power: monomial.power,
                logged: false,
            });
        }
    }
    normalize_monomials(integrated)
}

/// The reference integrand's shape parameters.
#[derive(Clone, Debug)]
struct ProfileShape {
    p: usize,
    s: usize,
    d: usize,
    b: f64,
    terms: TermEvaluator,
}

impl ProfileShape {
    /// `(1 + ρ²)^{(d−2p+m)/2}`, which turns `G^{(m)}` into a bounded channel.
    fn envelope(&self, m: usize, rho: f64) -> f64 {
        (1.0 + rho * rho).sqrt().powi(self.d as i32 - 2 * self.p as i32 + m as i32)
    }

    /// `f_m(v)` for the first `channels` orders at once:
    /// `2^{2−b} v^{d−2p−1+m} (1−v²)^{p−1} T_m(ρ v)`.
    fn integrand(&self, rho: f64, v: f64) -> [f64; CHANNELS] {
        let z = rho * v;
        let t = self.terms.evaluate(z);
        let weight = (1.0 - v * v).powi(self.p as i32 - 1) * 2.0_f64.powf(2.0 - self.b);
        let mut v_pow = v.powi(self.d as i32 - 2 * self.p as i32 - 1);
        let mut out = [0.0_f64; CHANNELS];
        for (m, slot) in out.iter_mut().enumerate() {
            *slot = weight * v_pow * t[m];
            v_pow *= v;
        }
        out
    }

    /// tanh–sinh over `[a, b] ⊂ [0, 1]` of the first `channels` orders,
    /// refined until two successive levels agree to [`REFERENCE_RTOL`] of the
    /// absolute sum (or of `scale_floor`, whichever is larger) in every one of
    /// them. Reports whether that happened; the caller bisects otherwise.
    fn integrate_panel(
        &self,
        rho: f64,
        a: f64,
        b: f64,
        channels: usize,
        scale_floor: &[f64; CHANNELS],
    ) -> Result<PanelEstimate, BasisError> {
        let half = 0.5 * (b - a);
        let mut sums: [CompensatedSum; CHANNELS] = Default::default();
        let mut abs_sums = [0.0_f64; CHANNELS];
        let mut previous: Option<[f64; CHANNELS]> = None;
        let mut last_delta = [f64::NAN; CHANNELS];
        for (level_idx, level) in tanh_sinh_levels().iter().enumerate() {
            if level_idx > 0 {
                // Halving the step halves every earlier node's weight.
                for m in 0..channels {
                    let s = sums[m].value();
                    sums[m] = CompensatedSum::default();
                    sums[m].add(0.5 * s);
                    abs_sums[m] *= 0.5;
                }
            }
            for &(offset_unit, left, weight_unit) in level {
                let v = if left {
                    a + half * offset_unit
                } else {
                    b - half * offset_unit
                };
                if v <= 0.0 || v >= 1.0 {
                    continue;
                }
                let f = self.integrand(rho, v);
                let w = half * weight_unit;
                for m in 0..channels {
                    if !f[m].is_finite() {
                        crate::bail_invalid_basis!(
                            "Duchon radial profile reference integrand is not finite at rho={rho:e}, \
                             v={v:e} (p={}, s={}, d={}, derivative order {m})",
                            self.p,
                            self.s,
                            self.d
                        );
                    }
                    let term = w * f[m];
                    sums[m].add(term);
                    abs_sums[m] += term.abs();
                }
            }
            let current: [f64; CHANNELS] = std::array::from_fn(|m| sums[m].value());
            if let Some(prev) = previous {
                for m in 0..channels {
                    last_delta[m] = (current[m] - prev[m]).abs()
                        / abs_sums[m].max(scale_floor[m]).max(f64::MIN_POSITIVE);
                }
                if (0..channels).all(|m| last_delta[m] <= REFERENCE_RTOL) {
                    return Ok(PanelEstimate::Converged(current));
                }
            }
            previous = Some(current);
        }
        Ok(PanelEstimate::Unresolved {
            values: std::array::from_fn(|m| sums[m].value()),
            abs_sums,
            last_delta,
        })
    }

    /// Adaptive tanh–sinh over `[a, b]`: a panel whose levels do not agree is
    /// bisected, and its halves are judged on the parent's absolute scale (so
    /// the criterion stays "the whole integral to [`REFERENCE_RTOL`]", not
    /// "each sliver to its own"). An entire integrand such as `e^{-z}` over
    /// many decay lengths is where the double-exponential rule is slowest —
    /// halving the range is what restores its rate. Refuses past
    /// [`REFERENCE_MAX_BISECTIONS`] with the last level's measured deltas.
    fn integrate_adaptive(
        &self,
        rho: f64,
        a: f64,
        b: f64,
        channels: usize,
        scale_floor: &[f64; CHANNELS],
        depth: u32,
    ) -> Result<[f64; CHANNELS], BasisError> {
        let (values, abs_sums, last_delta) =
            match self.integrate_panel(rho, a, b, channels, scale_floor)? {
                PanelEstimate::Converged(values) => return Ok(values),
                PanelEstimate::Unresolved {
                    values,
                    abs_sums,
                    last_delta,
                } => (values, abs_sums, last_delta),
            };
        if depth >= REFERENCE_MAX_BISECTIONS {
            let report: Vec<String> = (0..channels)
                .map(|m| {
                    format!(
                        "m={m}: |Δ|/scale={:.2e} at the last level (value {:e}, Σ|terms| {:e})",
                        last_delta[m], values[m], abs_sums[m]
                    )
                })
                .collect();
            crate::bail_invalid_basis!(
                "Duchon radial profile reference integral did not converge at rho={rho:e} on \
                 [{a:e}, {b:e}] after {depth} bisections (p={}, s={}, d={}; bar {:.2e}): {}",
                self.p,
                self.s,
                self.d,
                REFERENCE_RTOL,
                report.join("; ")
            );
        }
        let floor: [f64; CHANNELS] = std::array::from_fn(|m| scale_floor[m].max(abs_sums[m]));
        let mid = 0.5 * (a + b);
        let left = self.integrate_adaptive(rho, a, mid, channels, &floor, depth + 1)?;
        let right = self.integrate_adaptive(rho, mid, b, channels, &floor, depth + 1)?;
        Ok(std::array::from_fn(|m| left[m] + right[m]))
    }

    /// `G^{(m)}(ρ)` for `m < channels` by the reference integral.
    fn reference(&self, rho: f64, channels: usize) -> Result<[f64; CHANNELS], BasisError> {
        // The large-ρ integrand is `z^a e^{-z}` in `z = ρ v` with `a = d − 2p
        // − 1 + m` (the endpoint power): it peaks at `z = a` and has fallen to
        // `ε` of that peak by `z = a + ln(2/ε) + 2a` (`(z/a)^a e^{a−z}` is
        // under `ε` there for every `a ≥ 1`). Splitting there gives the peak a
        // panel of its own width, spanning no more decades than a double
        // resolves (a panel spanning `e^{-73}` converged only to `9e-14` at
        // `ρ = 1/√ε`, twice the bar), while the remainder — integrated too,
        // on the whole integral's scale — is below `ε` of the whole.
        let largest_power =
            (self.d as i32 - 2 * self.p as i32 - 1 + MAX_DERIVATIVE_ORDER as i32) as f64;
        let cut = (2.0 / f64::EPSILON).ln() + 3.0 * largest_power;
        let v_star = (cut / rho).min(1.0);
        let mut total = self.integrate_adaptive(rho, 0.0, v_star, channels, &[0.0; CHANNELS], 0)?;
        if v_star < 1.0 {
            // The remainder is under `ε` of the peak's contribution; its
            // convergence is judged on the scale of the whole integral, not
            // of its own (astronomically small, exponentially varying) sum.
            let floor: [f64; CHANNELS] = std::array::from_fn(|m| total[m].abs());
            let tail = self.integrate_adaptive(rho, v_star, 1.0, channels, &floor, 0)?;
            for m in 0..channels {
                total[m] += tail[m];
            }
        }
        Ok(total)
    }
}

/// Certified representation of `G, G′, …, G⁗` for one `(p, s, d)`.
#[derive(Clone, Debug)]
pub(crate) struct DuchonRadialProfile {
    shape: ProfileShape,
    /// `(4π)^{-d/2} / (Γ(p) Γ(s))`, the `κ`-free prefactor of
    /// `φ(r) = pref · κ^{-2b} · G(κ r)`. Formed once at build time so that
    /// evaluating the kernel does not repeat two `Γ` evaluations and a `powf`
    /// at every pair of a design build.
    prefactor: f64,
    /// `G(0) = Γ(b) B(s − b, p)` and [`integrated_origin_series`]; `None` for `b ≤ 0`, where the
    /// kernel is singular at the origin.
    origin: Option<(f64, Vec<Monomial>)>,
    u_value_lo: f64,
    u_lo: f64,
    u_hi: f64,
    /// Value-only panels on `[u_value_lo, u_lo]`.
    low: Vec<Panel>,
    /// All-channel panels on `[u_lo, u_hi]`.
    main: Vec<Panel>,
}

impl DuchonRadialProfile {
    /// Build and certify the profile for `(p, s, d)`.
    pub(crate) fn build(p: usize, s: usize, d: usize) -> Result<Self, BasisError> {
        if !(p >= 1 && s >= 1 && 2 * p < d) {
            // `p = 0` is a bare Matérn kernel, and the integral has a factor `1/Γ(p)`.
            crate::bail_invalid_basis!(
                "Duchon radial profile requires p ≥ 1, s ≥ 1 and 2p < d; got p={p}, s={s}, d={d}"
            );
        }
        let b = p as f64 + s as f64 - 0.5 * d as f64;
        let shape = ProfileShape {
            p,
            s,
            d,
            b,
            terms: TermEvaluator::new(b),
        };
        let origin = (b > 0.0).then(|| {
            let at_origin = gamma_lanczos(b) * gamma_lanczos(s as f64 - b) * gamma_lanczos(p as f64)
                / gamma_lanczos(s as f64 - b + p as f64);
            (at_origin, integrated_origin_series(&shape))
        });
        let prefactor = (4.0 * std::f64::consts::PI).powf(-0.5 * d as f64)
            / (gamma_lanczos(p as f64) * gamma_lanczos(s as f64));
        let u_value_lo = rho_value_floor(d, p).ln();
        let u_lo = rho_derivative_floor().ln();
        let u_hi = rho_ceiling().ln();
        let build_start = std::time::Instant::now();
        let low = build_panels(&shape, 1, u_value_lo, u_lo)?;
        let main = build_panels(&shape, CHANNELS, u_lo, u_hi)?;
        let profile = Self {
            shape,
            prefactor,
            origin,
            u_value_lo,
            u_lo,
            u_hi,
            low,
            main,
        };
        profile.spot_check()?;
        log::debug!(
            "[duchon-profile] (p={p}, s={s}, d={d}): {} value-only + {} all-channel panels \
             certified in {:.3}s",
            profile.low.len(),
            profile.main.len(),
            build_start.elapsed().as_secs_f64()
        );
        Ok(profile)
    }

    /// Off-node certification: one interior point per panel (at 37 % of its
    /// width, never a Chebyshev node), every covered channel against the
    /// reference integral, within [`Self::resolution`]. The coefficient-tail
    /// test is a statement about the interpolant's own convergence; this is
    /// the independent check that the interpolant reproduces the reference
    /// off the grid it was built from.
    fn spot_check(&self) -> Result<(), BasisError> {
        let sets: [(&[Panel], usize); 2] = [(&self.low, 1), (&self.main, CHANNELS)];
        for (set, channels) in sets {
            for panel in set {
                let u = panel.u_lo + 0.37 * (panel.u_hi - panel.u_lo);
                let rho = u.exp();
                let reference = self.shape.reference(rho, channels)?;
                for m in 0..channels {
                    let got = self.derivative(m, rho);
                    let bar = self.resolution(m, rho);
                    if !((got - reference[m]).abs() <= bar) {
                        crate::bail_invalid_basis!(
                            "Duchon radial profile (p={}, s={}, d={}) channel {m} misses its reference at \
                             rho={rho:e}: {got:e} vs {:e}, |Δ|={:e} > {bar:e}",
                            self.shape.p,
                            self.shape.s,
                            self.shape.d,
                            reference[m],
                            (got - reference[m]).abs()
                        );
                    }
                }
            }
        }
        Ok(())
    }

    /// `G(0)`, the closed-form origin value, or an error for a kernel that
    /// is singular there (`2(p+s) ≤ d`).
    pub(crate) fn origin_value(&self) -> Result<f64, BasisError> {
        self.origin.as_ref().map(|(at_origin, _)| *at_origin).ok_or_else(|| {
            BasisError::InvalidInput(format!(
                "the hybrid Duchon kernel is singular at the origin for 2(p+s) ≤ d (p={}, s={}, d={})",
                self.shape.p, self.shape.s, self.shape.d
            ))
        })
    }

    /// `G(ρ) − G(0)` for `ρ > 0`, the profile with its origin value removed; `G(ρ)`
    /// for a kernel singular at the origin, which has no origin value.
    ///
    /// Below [`rho_value_floor`] the profile IS `G(0)`, and well above it the
    /// deviation is still under `ε · G(0)` for the smallest radii a long length
    /// scale produces, so `value(ρ) − G(0)` returns roundoff where the kernel
    /// carries all of its projected content. Up to [`SERIES_CROSSOVER_Z`] the
    /// deviation is instead summed from [`integrated_origin_series`], whose
    /// terms start at `ρ²` (or `ρ^{2b}`) and do not cancel. Past it, `G(ρ) − G(0)`
    /// is a large fraction of `G(0)`, and the certified profile's absolute bound
    /// is a relative bound on the difference.
    pub(crate) fn origin_reduced_value(&self, rho: f64) -> f64 {
        match &self.origin {
            Some((_, series)) if rho <= SERIES_CROSSOVER_Z => {
                evaluate_monomials(series, rho, (0.5 * rho).ln())
            }
            Some((at_origin, _)) => self.value(rho) - at_origin,
            None => self.value(rho),
        }
    }

    /// The panel holding `u` for channel `m` and the abscissa to evaluate it
    /// at (clamped into the covered range).
    fn locate(&self, m: usize, u: f64) -> (&Panel, f64) {
        let (set, lo) = if m == 0 && u < self.u_lo {
            (&self.low, self.u_value_lo)
        } else {
            (&self.main, self.u_lo)
        };
        let u_eval = u.clamp(lo, self.u_hi);
        let idx = set
            .partition_point(|panel| panel.u_hi < u_eval)
            .min(set.len() - 1);
        (&set[idx], u_eval)
    }

    /// `G^{(m)}(ρ)` from an already-formed `u = ln ρ`.
    #[inline]
    fn channel(&self, m: usize, rho: f64, u: f64) -> f64 {
        if m == 0
            && u < self.u_value_lo
            && let Some((at_origin, _)) = &self.origin
        {
            return *at_origin;
        }
        let (panel, u_eval) = self.locate(m, u);
        panel.eval(m, u_eval) / self.shape.envelope(m, rho)
    }

    /// `G^{(m)}(ρ)` for `ρ > 0`.
    pub(crate) fn derivative(&self, m: usize, rho: f64) -> f64 {
        assert!(
            m <= MAX_DERIVATIVE_ORDER,
            "Duchon radial profile carries derivatives up to order {MAX_DERIVATIVE_ORDER}, asked {m}"
        );
        assert!(
            rho > 0.0 && rho.is_finite(),
            "Duchon radial profile needs a finite positive rho, got {rho}"
        );
        self.channel(m, rho, rho.ln())
    }

    /// `G(ρ)`.
    pub(crate) fn value(&self, rho: f64) -> f64 {
        self.derivative(0, rho)
    }

    /// `[G, G′, G″, G‴, G⁗](ρ)`.
    ///
    /// Every derivative channel lives in the same all-channel panel set, so
    /// the logarithm and the panel search are formed once for the whole jet
    /// rather than once per channel (this is the per-pair call of the ψ
    /// sweeps).
    pub(crate) fn derivatives(&self, rho: f64) -> [f64; CHANNELS] {
        assert!(
            rho > 0.0 && rho.is_finite(),
            "Duchon radial profile needs a finite positive rho, got {rho}"
        );
        let u = rho.ln();
        let (panel, u_eval) = self.locate(1, u);
        std::array::from_fn(|m| {
            if m == 0 {
                self.channel(0, rho, u)
            } else {
                panel.eval(m, u_eval) / self.shape.envelope(m, rho)
            }
        })
    }

    /// `pref · κ^{-2b}`: the whole `κ`-fixed factor of `φ(r) = scale · G(κ r)`.
    pub(crate) fn kappa_scale(&self, kappa: f64) -> f64 {
        self.prefactor * kappa.powf(-2.0 * self.shape.b)
    }

    /// The absolute error the certificate guarantees for `G^{(m)}(ρ)`, on the
    /// panel's scale and mapped through the envelope: the Chebyshev
    /// truncation (a tail of `tol · scale` in the last two coefficients bounds
    /// the neglected remainder by about twice that) plus the reference noise
    /// the interpolant inherits from its samples and the reference carries at
    /// the point compared against (twice [`REFERENCE_RTOL`]).
    pub(crate) fn resolution(&self, m: usize, rho: f64) -> f64 {
        let (panel, _) = self.locate(m, rho.ln());
        2.0 * (chebyshev_tail_tolerance() + REFERENCE_RTOL) * panel.scale[m]
            / self.shape.envelope(m, rho)
    }
}

/// Chebyshev-of-the-first-kind abscissae on `[-1, 1]`, cached.
fn chebyshev_nodes() -> &'static [f64; PANEL_ORDER] {
    static NODES: OnceLock<[f64; PANEL_ORDER]> = OnceLock::new();
    NODES.get_or_init(|| {
        std::array::from_fn(|i| {
            (std::f64::consts::PI * (i as f64 + 0.5) / PANEL_ORDER as f64).cos()
        })
    })
}

/// Coefficients of the interpolant through the samples at [`chebyshev_nodes`].
fn chebyshev_coefficients(values: &[f64; PANEL_ORDER]) -> [f64; PANEL_ORDER] {
    let n = PANEL_ORDER as f64;
    std::array::from_fn(|k| {
        let mut acc = CompensatedSum::default();
        for (i, &v) in values.iter().enumerate() {
            acc.add(v * (std::f64::consts::PI * k as f64 * (i as f64 + 0.5) / n).cos());
        }
        2.0 * acc.value() / n
    })
}

enum PanelVerdict {
    Certified(Panel),
    /// Not certified: per channel `(tail / largest coefficient, max / min of a
    /// sign-definite panel or 0)`, the numbers the certificate measured.
    Split([(f64, f64); CHANNELS]),
}

fn sample_panel(
    shape: &ProfileShape,
    channels: usize,
    u_lo: f64,
    u_hi: f64,
) -> Result<PanelVerdict, BasisError> {
    // The 32 reference integrals of a panel are independent: sample them
    // across the pool (the first bisection rounds have few panels to spread).
    let sampled: Vec<Result<[f64; CHANNELS], BasisError>> = chebyshev_nodes()
        .par_iter()
        .map(|&x| {
            let u = 0.5 * (u_lo + u_hi) + 0.5 * (u_hi - u_lo) * x;
            let rho = u.exp();
            let g = shape.reference(rho, channels)?;
            Ok(std::array::from_fn(|m| g[m] * shape.envelope(m, rho)))
        })
        .collect();
    let mut values = [[0.0_f64; PANEL_ORDER]; CHANNELS];
    for (i, node) in sampled.into_iter().enumerate() {
        let node = node?;
        for m in 0..channels {
            values[m][i] = node[m];
        }
    }
    let mut coeff = [[0.0_f64; PANEL_ORDER]; CHANNELS];
    let mut scale = [0.0_f64; CHANNELS];
    let mut certified = true;
    let mut measured = [(0.0_f64, 0.0_f64); CHANNELS];
    for m in 0..channels {
        let samples = &values[m];
        scale[m] = samples.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
        if !scale[m].is_finite() {
            crate::bail_invalid_basis!(
                "Duchon radial profile channel {m} is not finite on u ∈ [{u_lo:.3}, {u_hi:.3}] \
                 (p={}, s={}, d={})",
                shape.p,
                shape.s,
                shape.d
            );
        }
        coeff[m] = chebyshev_coefficients(samples);
        let largest = coeff[m].iter().fold(0.0_f64, |acc, c| acc.max(c.abs()));
        let tail = coeff[m][PANEL_ORDER - 1]
            .abs()
            .max(coeff[m][PANEL_ORDER - 2].abs());
        let tail_ok = tail <= chebyshev_tail_tolerance() * largest;
        // The value channel is positive everywhere, so its per-panel absolute
        // bound is made a relative one by capping the panel's dynamic range.
        // A derivative channel crosses zero, and on the approach to a zero a
        // relative bound is not a meaningful demand: there the certificate is
        // the absolute bound on the panel's scale, which `resolution` reports.
        let sign_definite =
            m == 0 && (samples.iter().all(|v| *v > 0.0) || samples.iter().all(|v| *v < 0.0));
        let range = if sign_definite {
            let smallest = samples
                .iter()
                .fold(f64::INFINITY, |acc, v| acc.min(v.abs()));
            scale[m] / smallest
        } else {
            0.0
        };
        let range_ok = range <= PANEL_DYNAMIC_RANGE;
        measured[m] = (if largest > 0.0 { tail / largest } else { 0.0 }, range);
        certified &= tail_ok && range_ok;
    }
    if certified {
        Ok(PanelVerdict::Certified(Panel {
            u_lo,
            u_hi,
            coeff,
            scale,
        }))
    } else {
        Ok(PanelVerdict::Split(measured))
    }
}

/// Adaptive bisection of `[u_lo, u_hi]` until every panel certifies for the
/// first `channels` channels; the frontier of one round is sampled in
/// parallel.
fn build_panels(
    shape: &ProfileShape,
    channels: usize,
    u_lo: f64,
    u_hi: f64,
) -> Result<Vec<Panel>, BasisError> {
    // A panel narrower than this has been bisected far past what any analytic
    // interpoland needs (a width under one e-fold already converges faster
    // than `4^{-k}`): the certificate is then failing on something else, which
    // is an error to report with the numbers it measured, not a width to
    // keep halving.
    let min_width = (u_hi - u_lo) * 2.0_f64.powi(-10);
    let mut certified: Vec<Panel> = Vec::new();
    let mut frontier = vec![(u_lo, u_hi)];
    while !frontier.is_empty() {
        let verdicts: Vec<Result<(f64, f64, PanelVerdict), BasisError>> = frontier
            .par_iter()
            .map(|&(a, b)| sample_panel(shape, channels, a, b).map(|v| (a, b, v)))
            .collect();
        let mut next = Vec::new();
        for verdict in verdicts {
            let (a, b, verdict) = verdict?;
            match verdict {
                PanelVerdict::Certified(panel) => certified.push(panel),
                PanelVerdict::Split(measured) => {
                    if b - a < min_width {
                        let report: Vec<String> = measured
                            .iter()
                            .take(channels)
                            .enumerate()
                            .map(|(m, (tail, range))| {
                                format!("m={m}: tail/largest={tail:.2e} range={range:.2e}")
                            })
                            .collect();
                        crate::bail_invalid_basis!(
                            "Duchon radial profile does not certify on u ∈ [{a:.6}, {b:.6}] \
                             (p={}, s={}, d={}; bars tail ≤ {:.2e}, range ≤ {:.3}): {}",
                            shape.p,
                            shape.s,
                            shape.d,
                            chebyshev_tail_tolerance(),
                            PANEL_DYNAMIC_RANGE,
                            report.join("; ")
                        );
                    }
                    let mid = 0.5 * (a + b);
                    next.push((a, mid));
                    next.push((mid, b));
                }
            }
        }
        frontier = next;
    }
    certified.sort_by(|x, y| x.u_lo.total_cmp(&y.u_lo));
    Ok(certified)
}

/// The profiles of this process, in the order they were built. They are lent out for its whole
/// life, once per pair of points of a design, so a lookup takes no lock and counts no reference
/// (#2735: a lock here was 37 % of a fit in six dimensions). A fit has one shape per Duchon term.
static PROFILES: [OnceLock<DuchonRadialProfile>; 64] = [const { OnceLock::new() }; 64];

/// The process-wide profile for `(p, s, d)`, built on first use.
pub(crate) fn duchon_radial_profile(
    p: usize,
    s: usize,
    d: usize,
) -> Result<&'static DuchonRadialProfile, BasisError> {
    let is_wanted = |profile: &DuchonRadialProfile| {
        let shape = &profile.shape;
        (shape.p, shape.s, shape.d) == (p, s, d)
    };
    let mut built = PROFILES.iter().map_while(OnceLock::get);
    if let Some(profile) = built.find(|profile| is_wanted(profile)) {
        return Ok(profile);
    }
    // Two threads may build the same profile. Both then look at the places in the same order, so
    // the second one finds the profile of the first and drops its own.
    let mut new = Some(DuchonRadialProfile::build(p, s, d)?);
    for place in &PROFILES {
        let profile = place.get_or_init(|| new.take().expect("only one place takes the profile"));
        if is_wanted(profile) {
            return Ok(profile);
        }
    }
    crate::bail_invalid_basis!(
        "this process already has {} different Duchon kernels, and (p={p}, s={s}, d={d}) is one \
         more; start a new process for it",
        PROFILES.len()
    )
}

#[cfg(test)]
mod tests;
