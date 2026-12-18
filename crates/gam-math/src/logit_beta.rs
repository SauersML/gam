//! The law of `Z = ln(U/(1 − U))` for `U ~ Beta(a, b)`: its density and both its tails, at any two
//! shapes.
//!
//! `P(Z ≤ x) = I_{logistic(x)}(a, b)`. The tail on the side of `x` away from the mode is formed
//! relative to the density at `x`, and the other tail is its complement, so neither loses its
//! digits where it is small. With `p` the shape of the side that is formed, `q` the other one, `v`
//! the probability coordinate that vanishes far out on that side and `w = 1 − v`, that ratio is
//! `₂F₁(p + q, 1; p + 1; v)/p`. Away from the mode means `p·w ≥ q·v`.

use crate::jet_scalar::{JetField, JetScalar, Order2};
use crate::quadrature::settled_trapezoid;
use crate::special::{
    digamma, gauss_legendre, log_abs_one_minus_exp, polygamma_stack, softplus, stirling_gap,
    trigamma,
};

/// `u = 1/(1 + e^{−x})`, its complement, their logarithms and the slope `u(1 − u)`.
#[derive(Debug, Clone, Copy)]
pub struct LogisticPoint {
    pub u: f64,
    pub one_minus_u: f64,
    pub ln_u: f64,
    pub ln_one_minus_u: f64,
    pub du: f64,
}

impl LogisticPoint {
    #[inline]
    #[must_use]
    pub fn at(x: f64) -> Self {
        let (ln_u, ln_one_minus_u) = (-softplus(-x), -softplus(x));
        Self {
            u: ln_u.exp(),
            one_minus_u: ln_one_minus_u.exp(),
            ln_u,
            ln_one_minus_u,
            du: (ln_u + ln_one_minus_u).exp(),
        }
    }
}

/// The changes of `ln u` and `ln(1 − u)`, `u = logistic(x)`, over a step from `x`.
fn logistic_log_changes(x: f64, u: f64, one_minus_u: f64, step: f64) -> (f64, f64) {
    // `softplus(c) − softplus(c + step)`, with `slope = logistic(c)`.
    let softplus_drop = |c: f64, slope: f64, step: f64| {
        if step.abs() < 1.0 {
            -(slope * step.exp_m1()).ln_1p()
        } else {
            softplus(c) - softplus(c + step)
        }
    };
    (softplus_drop(-x, one_minus_u, -step), softplus_drop(x, u, step))
}

/// The law of `ln(U/(1 − U))`, `U ~ Beta(a, b)`, with what its density and its tails need of the two
/// shapes, so that a point costs no gamma function.
#[derive(Debug, Clone, Copy)]
pub struct LogitBeta {
    a: f64,
    b: f64,
    /// `ψ(a) − ψ(b)`.
    mean: f64,
    /// The standard deviation, over that of the standard logistic law, which is `a = b = 1`.
    scale: f64,
    /// `ln(a/b)`.
    mode: f64,
    /// The Stirling gaps of `a` and `b` less that of `a + b`: the log density at the mode.
    log_height: f64,
    /// [`flat_constant`] of the larger and the smaller shape.
    flat: Order2<2>,
}

impl LogitBeta {
    #[must_use]
    pub fn new(a: f64, b: f64) -> Self {
        Self {
            a,
            b,
            mean: digamma(a) - digamma(b),
            scale: ((trigamma(a) + trigamma(b)) / (2.0 * trigamma(1.0))).sqrt(),
            mode: (a / b).ln(),
            log_height: stirling_gap(a) + stirling_gap(b) - stirling_gap(a + b),
            flat: flat_constant(a.max(b), a.min(b)),
        }
    }

    /// The standard deviation, over that of the standard logistic law. Exactly one at unit shapes.
    #[inline]
    #[must_use]
    pub fn scale(&self) -> f64 {
        self.scale
    }

    /// The point `eta` [scales](Self::scale) above the mean. `eta` itself at unit shapes.
    #[inline]
    #[must_use]
    pub fn standardized(&self, eta: f64) -> f64 {
        self.mean + self.scale * eta
    }

    /// The `eta` halfway between `x = 0` and the mode. The logarithms of both probabilities turn from
    /// one straight line to another between those two, and nowhere within much less than a unit of `x`.
    #[must_use]
    pub fn middle_of_the_bends(&self) -> f64 {
        (0.5 * self.mode - self.mean) / self.scale
    }

    /// The log density at `x`, `a·ln u + b·ln(1 − u) − ln B(a, b)`. Those three are of the size of
    /// the shapes and their sum is not, so it is formed from the mode, where `u` is
    /// `m = a/(a + b)`: `a·ln(u/m) + b·ln((1 − u)/(1 − m))` and the height there.
    #[inline]
    #[must_use]
    pub fn log_density(&self, x: f64) -> f64 {
        let c = self.a + self.b;
        let (r, q) = logistic_log_changes(self.mode, self.a / c, self.b / c, x - self.mode);
        self.a * r + self.b * q + self.log_height
    }

    /// `[P(Z ≤ x), P(Z > x)]`.
    #[must_use]
    pub fn probabilities(&self, x: f64) -> [f64; 2] {
        let (upper, ratio) = self.tail(x);
        let tail = self.log_density(x).exp() * ratio;
        if upper { [1.0 - tail, tail] } else { [tail, 1.0 - tail] }
    }

    /// `(ln P(Z ≤ x), ln P(Z > x), log density)`. None saturates where `u` rounds to one, above
    /// `x = 36.7`, or where a tail leaves `f64`.
    #[must_use]
    pub fn log_probabilities(&self, x: f64) -> (f64, f64, f64) {
        let log_density = self.log_density(x);
        let (upper, ratio) = self.tail(x);
        let log_tail = log_density + ratio.ln();
        let log_rest = log_abs_one_minus_exp(log_tail);
        if upper {
            (log_rest, log_tail, log_density)
        } else {
            (log_tail, log_rest, log_density)
        }
    }

    /// The derivatives of `P(Z ≤ x)` in `x`, orders one to six, over the density.
    ///
    /// The log density has the derivatives `L₁ = a(1 − u) − b·u` and `L_{k+1} = −(a + b)·u⁽ᵏ⁾`, so
    /// order `n + 1` is the complete Bell polynomial `Y_n(L₁, …, L_n)`.
    #[must_use]
    pub fn density_ratios(&self, x: f64) -> [f64; 6] {
        let (a, b, c) = (self.a, self.b, self.a + self.b);
        let point = LogisticPoint::at(x);
        let one_minus_2u = point.one_minus_u - point.u;
        let u1 = point.du;
        let u2 = u1 * one_minus_2u;
        let u3 = u2 * one_minus_2u - 2.0 * u1 * u1;
        let u4 = u3 * one_minus_2u - 6.0 * u1 * u2;
        let l1 = a * point.one_minus_u - b * point.u;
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

    /// Whether `x` lies above the mode, and the probability beyond `x` on that side, over the
    /// density at `x`.
    fn tail(&self, x: f64) -> (bool, f64) {
        let (upper, p, q, toward_mode) = self.outward(x);
        let point = LogisticPoint::at(toward_mode);
        let ratio = if is_flat(p, &point) {
            flat_tail(p, q, self.flat.v, &point)
        } else {
            tail_fraction(p, q, &point)
                .unwrap_or_else(|| tail_integrals::<1>(p, q, toward_mode, &point)[0])
        };
        (upper, ratio)
    }

    /// [`Self::tail`] with the partials of the ratio at a fixed `x`, in the order value, `a`, `b`,
    /// `aa`, `ab`, `bb`.
    #[must_use]
    pub fn tail_with_shape_partials(&self, x: f64) -> (bool, [f64; 6]) {
        let (upper, p, q, toward_mode) = self.outward(x);
        let point = LogisticPoint::at(toward_mode);
        let [ratio, by_p, by_q, by_pp, by_pq, by_qq] = if is_flat(p, &point) {
            let (value, g, h) =
                flat_tail(Order2::variable(p, 0), Order2::variable(q, 1), self.flat, &point)
                    .into_channels();
            [value, g[0], g[1], h[0][0], h[0][1], h[1][1]]
        } else {
            tail_integrals(p, q, toward_mode, &point)
        };
        let partials = if upper {
            [ratio, by_q, by_p, by_qq, by_pq, by_pp]
        } else {
            [ratio, by_p, by_q, by_pp, by_pq, by_qq]
        };
        (upper, partials)
    }

    /// Whether `x` lies above the mode, the shape of that side, the other shape, and `x` turned so
    /// that the mode lies above it.
    #[inline]
    fn outward(&self, x: f64) -> (bool, f64, f64, f64) {
        if x > self.mode {
            (true, self.b, self.a, -x)
        } else {
            (false, self.a, self.b, x)
        }
    }
}

/// Whether the density hardly falls before `v` leaves one: about two units of `x` or more lie before
/// that, and `p·w ≤ 1`. Only then is a tail not one smooth fall from `x` on, and only then is
/// [`tail_fraction`] long at small shapes.
#[inline]
fn is_flat(p: f64, point: &LogisticPoint) -> bool {
    point.one_minus_u <= 0.125 && p * point.one_minus_u <= 1.0
}

/// `(ln Γ(p + q) − ln Γ(p) − ln Γ(1 + q))/q`, as `∫₀¹ ψ(p + q·s) − ψ(1 + q·s) ds`, which has its limit
/// and all its digits as `q → 0`, with its partials in `(p, q)`.
///
/// [`flat_tail`] needs it where `q·v ≤ p·w ≤ 1` and `v ≥ 7/8`, so at `q ≤ 8/7` and `q ≤ p/7`. The nearest
/// pole of the integrand then lies `1 + 2/q ≥ 2.75` half lengths from the middle, and twelve points
/// leave out less than `1e-16` of it.
fn flat_constant(p: f64, q: f64) -> Order2<2> {
    let (nodes, weights) = gauss_legendre(12);
    let mut constant = Order2::constant(0.0);
    for (node, weight) in nodes.iter().zip(&weights) {
        let (s, weight) = (0.5 * (1.0 + node), 0.5 * weight);
        let [p0, p1, p2, ..] = polygamma_stack(p + q * s, 3);
        let [one0, one1, one2, ..] = polygamma_stack(1.0 + q * s, 3);
        constant.v += weight * (p0 - one0);
        constant.g[0] += weight * p1;
        constant.g[1] += weight * s * (p1 - one1);
        constant.h[0][0] += weight * p2;
        constant.h[0][1] += weight * s * p2;
        constant.h[1][1] += weight * s * s * (p2 - one2);
    }
    constant.h[1][0] = constant.h[0][1];
    constant
}

/// The tail over the density where [`is_flat`], from the expansion of the other tail in powers of
/// `w`: `v^{−p}·((e^{qΔ} − 1)/q + T)` with `Δ = −ln w − D`, `D` the [`flat_constant`] and
/// `T = −Σ_{n≥1} (1 − p)_n·wⁿ/(n!·(n + q))`.
///
/// It is one less the other tail, with the terms of order one cancelled by hand, so it keeps its
/// digits as `q → 0`. As `p·w ≤ 1`, the terms of `T` fall like `1/n!` up to `n = p` and by `w` each
/// from there on. Over numbers it is the tail, over jets in `(p, q)` also its partials.
fn flat_tail<T: JetField>(p: T, q: T, constant: T, point: &LogisticPoint) -> T {
    let w = point.one_minus_u;
    let mut power = p.constant_like(1.0);
    let mut sum = p.constant_like(0.0);
    // Bounds the term, and up to a small factor its partials, which outlive it at a whole `p`.
    let mut bound = 1.0;
    let mut n = 0.0;
    while bound > 1e-3 * f64::EPSILON {
        n += 1.0;
        let past = p.value() - n;
        power = power.mul(&p.with_value(past)).scale(-w / n);
        bound *= past.abs().max(1.0) * w / n;
        let inverse = 1.0 / (n + q.value());
        let square = inverse * inverse;
        let weight = q.compose_unary([inverse, -square, 2.0 * square * inverse, 0.0, 0.0]);
        sum = sum.sub(&power.mul(&weight));
    }
    let lead = constant.neg().add(&constant.constant_like(-point.ln_one_minus_u));
    let growth = lead.mul(&q);
    let bracket = lead.mul(&growth.compose_unary(exponential_moments(growth.value()))).add(&sum);
    let front = p.scale(-point.ln_u);
    let height = front.value().exp();
    front.compose_unary([height, height, height, 0.0, 0.0]).mul(&bracket)
}

/// `∫₀¹ sᵏ·e^{z·s} ds` for `k = 0, 1, 2`: `(eᶻ − 1)/z` and its first two derivatives, for `|z| ≤ 2`.
///
/// Order `k − 1` is `(eᶻ − z·[order k])/k`. Downward, a step divides the error by `k/|z|`, so the
/// start may be zero.
fn exponential_moments(z: f64) -> [f64; 5] {
    let height = z.exp();
    let mut moments = [0.0; 5];
    let mut moment = 0.0;
    for k in (1..=24_u32).rev() {
        moment = (height - z * moment) / f64::from(k);
        if k <= 3 {
            moments[k as usize - 1] = moment;
        }
    }
    moments
}

/// Steps of [`tail_fraction`] that take as long as [`tail_integrals`] does.
const FRACTION_STEPS: u32 = 256;

/// The tail over the density as Gauss's continued fraction, two of whose steps are taken as one:
/// `1/(b₀ + a₁/(b₁ + a₂/(b₂ + …)))`. `None` where it needs more than [`FRACTION_STEPS`]: near the
/// mode of two large shapes, where their square root counts the steps.
///
/// It is summed from its first value by the changes from one convergent to the next. The ratio of
/// two changes tends to `((1 − √w)/(1 + √w))²`, which bounds what is left out.
fn tail_fraction(p: f64, q: f64, point: &LogisticPoint) -> Option<f64> {
    let (v, w, c) = (point.u, point.one_minus_u, p + q);
    let root = w.sqrt();
    let last_ratio = ((1.0 - root) / (1.0 + root)).powi(2);
    let settled = 0.5 * f64::EPSILON * (1.0 - last_ratio);
    let above = p * w - q * v + 1.0;
    let mut below = 1.0 / (p + 1.0);
    let mut denominator = 1.0 / (p * above * below);
    let mut change = denominator;
    let mut sum = change;
    for m in 1..=FRACTION_STEPS {
        let m = f64::from(m);
        let next_below = 1.0 / (p + 2.0 * m + 1.0);
        let odd = m * (q - m) * v * below;
        let numerator = odd * v * (p + m - 1.0) * ((c + m - 1.0) * below);
        let partial = m + odd + (p + m) * (above + m * (1.0 + w)) * next_below;
        let next = 1.0 / (partial + numerator * denominator);
        change *= -numerator * denominator * next;
        sum += change;
        if change.abs() <= settled * sum {
            return Some(sum);
        }
        denominator = next;
        below = next_below;
    }
    None
}

/// The tail over the density as an integral, with its partials in the shapes: `∫₀^∞ rʲ·sᵏ·e^{p·r + q·s} dy`
/// for `(j, k)` in the order `(0,0), (1,0), (0,1), (2,0), (1,1), (0,2)`, where `r` and `s` are the
/// changes of `ln v` and `ln w` over a step `y` outward from `x`. `r` and `s` each keep one sign, so
/// no sum cancels.
///
/// `y = d·e^{t − e^{−t}}`, with `d` the decay length at `x`, makes the integrand fall off doubly
/// exponentially at zero and resolves every scale of a skewed tail. A bend far beyond `x`, where
/// [`is_flat`], would be sharp in `t`.
fn tail_integrals<const N: usize>(p: f64, q: f64, x: f64, point: &LogisticPoint) -> [f64; N] {
    /// `e^{−40}` is below the rounding of the sum.
    const NEGLIGIBLE_LOG_MASS: f64 = -40.0;
    /// `e^{t − e^{−t}}·(1 + e^{−t})` is `3e-18` here.
    const LOWEST_NODE: f64 = -3.7;
    if x.is_infinite() {
        return [0.0; N];
    }
    let (v, w) = (point.u, point.one_minus_u);
    let changes = |y: f64| logistic_log_changes(x, v, w, -y);
    let log_mass = |(r, s): (f64, f64)| p * r + q * s;
    let width = (p * w - q * v).abs().max(((p + q) * point.du).sqrt()).recip();
    let mut reach = width;
    while log_mass(changes(reach)) > NEGLIGIBLE_LOG_MASS {
        reach *= 2.0;
    }
    settled_trapezoid(LOWEST_NODE, (reach / width).ln(), |t: f64| {
        let shrink = (-t).exp();
        let y = width * (t - shrink).exp();
        let (r, s) = changes(y);
        let mass = log_mass((r, s)).exp() * y * (1.0 + shrink);
        let powers = [1.0, r, s, r * r, r * s, s * s];
        std::array::from_fn(|k| mass * powers[k])
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The other tail over the density, by its series of positive terms: `₂F₁(p + q, 1; q + 1; w)/q`.
    fn other_tail(p: f64, q: f64, w: f64) -> f64 {
        let (mut term, mut sum, mut n) = (1.0_f64, 1.0_f64, 0.0_f64);
        while n < 1e6 && (term > 1e-18 * sum || n < p * w) {
            term *= w * (p + q + n) / (q + 1.0 + n);
            sum += term;
            n += 1.0;
        }
        sum / q
    }

    fn assert_close(value: f64, wanted: f64, relative: f64, what: std::fmt::Arguments<'_>) {
        assert!(
            (value - wanted).abs() <= relative * wanted.abs(),
            "{what}: {value:e} where {wanted:e} is right"
        );
    }

    /// At `p = 1` and `p = 2` the tail is elementary: `1 − w^q` and `1 − w^q·(1 + q·v)`. The smallest
    /// `q` is one that a search over the shapes reached.
    #[test]
    fn a_flat_tail_is_the_elementary_one_at_shapes_one_and_two() {
        let mut compared = 0;
        for q in [2.2e-16_f64, 1e-9, 1e-4, 0.03, 0.4, 1.3] {
            for x in [2.0_f64, 3.0, 5.0, 9.0, 20.0, 33.0] {
                let point = LogisticPoint::at(x);
                let (v, w) = (point.u, point.one_minus_u);
                let gone = (-q * point.ln_one_minus_u).exp_m1();
                for (p, wanted) in
                    [(1.0, gone / (q * v)), (2.0, (gone - q * v) / (v * v * q * (1.0 + q)))]
                {
                    if p * w < q * v || !is_flat(p, &point) {
                        continue;
                    }
                    compared += 1;
                    let (upper, ratio) = LogitBeta::new(p, q).tail(x);
                    assert!(!upper);
                    assert_close(ratio, wanted, 1e-13, format_args!("({p}, {q}) at {x}"));
                    let (upper, turned) = LogitBeta::new(q, p).tail(-x);
                    assert!(upper);
                    assert_eq!(turned.to_bits(), ratio.to_bits());
                }
            }
        }
        assert!(compared >= 30, "{compared} points lie in the flat part");
    }

    /// The two tails add up to one, though one of them comes from the other's own series. The first
    /// pair is where a fit to rare events stopped moving, because the tail was wrong by 1e-7.
    #[test]
    fn both_tails_add_up_to_one_at_shapes_far_apart() {
        for (a, b) in [
            (1.8e3, 0.03),
            (1.8e3, 1.7),
            (0.046, 5.6e-4),
            (1e-9, 2e-13),
            (1e8, 1e-8),
            (30.0, 0.5),
            (0.9, 0.01),
            (6e4, 2.2),
        ] {
            let law = LogitBeta::new(a, b);
            let (mut flat, mut points) = (false, 0);
            for step in 0..60 {
                let x = law.mode - 0.25 * f64::from(step);
                let point = LogisticPoint::at(x);
                if point.one_minus_u > 0.5 || a * point.one_minus_u > 30.0 {
                    break;
                }
                points += 1;
                flat |= is_flat(a, &point);
                let (_, ratio) = law.tail(x);
                let total =
                    law.log_density(x).exp() * (ratio + other_tail(a, b, point.one_minus_u));
                assert!((total - 1.0).abs() < 1e-12, "({a}, {b}) at {x}: the tails add up to {total}");
            }
            assert!(points >= 8 && flat == (b < 1.0), "({a}, {b}): {points} points, flat: {flat}");
        }
    }

    /// The fraction is a second way to the number that the expansion of a flat tail gives where `w` is
    /// small, a little past the flat part, and that the integral gives elsewhere: at shapes far below
    /// one, near one, large and far apart. Near the flat part the integrand bends sharply, and the
    /// integral is good to about `1e-10` there.
    #[test]
    fn the_fraction_of_a_tail_is_its_expansion_and_its_integral() {
        let (mut expanded, mut integrated) = (0, 0);
        for (p, q) in [
            (1.0, 1.0),
            (0.046, 5.6e-4),
            (0.3, 7.0),
            (7.0, 0.3),
            (40.0, 2.5),
            (900.0, 1100.0),
            (1e-9, 3.0),
            (1.8e3, 0.03),
            (20.0, 0.03),
            (1e9, 0.5),
        ] {
            for x in [-700.0_f64, -30.0, -3.0, -0.5, 0.0, 0.7, 2.0, 4.0, 7.4, 20.7] {
                let point = LogisticPoint::at(x);
                if p * point.one_minus_u < q * point.u || is_flat(p, &point) {
                    continue;
                }
                let Some(ratio) = tail_fraction(p, q, &point) else {
                    continue;
                };
                if point.one_minus_u <= 0.125 && p * point.one_minus_u <= 4.0 {
                    expanded += 1;
                    let wanted = flat_tail(p, q, flat_constant(p, q).v, &point);
                    assert_close(ratio, wanted, 1e-12, format_args!("({p}, {q}) at {x}"));
                } else {
                    integrated += 1;
                    let [wanted] = tail_integrals::<1>(p, q, x, &point);
                    assert_close(ratio, wanted, 1e-10, format_args!("({p}, {q}) at {x}"));
                }
            }
        }
        assert!(expanded >= 2 && integrated >= 40, "{expanded} and {integrated} points compared");
        let centre = LogisticPoint::at(0.0);
        assert!(tail_fraction(1e8, 1e8, &centre).is_none(), "the root of 1e8 counts the steps");
    }

    /// The partials of a flat tail are the slopes of the tail, and at the edge of the flat part they
    /// are those of the integral. The tail is `1/p` and more at small `p`, and what `q` changes in it is
    /// small beside that: its partials keep the digits that the tail itself has, and no more.
    #[test]
    fn the_partials_of_a_flat_tail_are_its_slopes() {
        for (p, q) in [(0.3_f64, 0.01), (1.0, 0.02), (2.0, 0.1), (6.0, 0.4), (1.8e3, 0.03), (1e-6, 3e-8)] {
            for x in [2.0_f64, 3.0, 8.0] {
                let point = LogisticPoint::at(x);
                if p * point.one_minus_u < q * point.u || !is_flat(p, &point) {
                    continue;
                }
                let at = |p: f64, q: f64| LogitBeta::new(p, q).tail_with_shape_partials(x).1;
                let [_, by_p, by_q, by_pp, by_pq, by_qq] = at(p, q);
                let (dp, dq) = (1e-5 * p, 1e-5 * q);
                let whole = at(p, q)[0] / p;
                let (up, down) = (at(p + dp, q), at(p - dp, q));
                let along_p = |k: usize| (up[k] - down[k]) / (2.0 * dp);
                let (more, less) = (at(p, q + dq), at(p, q - dq));
                let along_q = |k: usize| (more[k] - less[k]) / (2.0 * dq);
                for (what, exact, slope, size, step) in [
                    ("p", by_p, along_p(0), up[0] / p, dp),
                    ("q", by_q, along_q(0), up[0] / q, dq),
                    ("pp", by_pp, along_p(1), by_p / p, dp),
                    ("pq", by_pq, along_q(1), by_p / q, dq),
                    ("qp", by_pq, along_p(2), by_q / p, dp),
                    ("qq", by_qq, along_q(2), by_q / q, dq),
                ] {
                    let rounding = 1e-15 * whole / step;
                    assert!(
                        (exact - slope).abs() <= 1e-8 * (exact.abs() + size.abs()) + rounding,
                        "{what} at ({p}, {q}), {x}: {exact:e} against {slope:e}"
                    );
                }
                if x == 2.0 {
                    let wanted = tail_integrals::<6>(p, q, x, &point);
                    let orders = [0, 1, 1, 2, 2, 2];
                    for (k, (value, wanted)) in at(p, q).into_iter().zip(wanted).enumerate() {
                        let rounding = 1e-15 * at(p, q)[0] * p.powi(-orders[k]);
                        assert!(
                            (value - wanted).abs() <= 1e-9 * wanted.abs() + rounding,
                            "{k} at ({p}, {q}): {value:e} where the integral is {wanted:e}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn unit_shapes_are_the_logistic_law() {
        let law = LogitBeta::new(1.0, 1.0);
        assert_eq!((law.standardized(0.7), law.scale()), (0.7, 1.0));
        for x in [-40.0, -3.0, -0.2, 0.0, 0.9, 6.0, 40.0] {
            let point = LogisticPoint::at(x);
            let [below, above] = law.probabilities(x);
            assert_close(below, point.u, 5e-14, format_args!("below {x}"));
            assert_close(above, point.one_minus_u, 5e-14, format_args!("above {x}"));
            let log_density = point.ln_u + point.ln_one_minus_u;
            assert_close(law.log_density(x), log_density, 1e-14, format_args!("at {x}"));
        }
    }
}
