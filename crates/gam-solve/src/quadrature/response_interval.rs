//! The central interval of a response `g(X)` of a small Gaussian vector `X ~ N(mu, Σ)` (gam#3560).
//!
//! It is the pair `(s_lo, s_hi)` with `F(s_lo) = (1 − level)/2` and `F(s_hi) = (1 + level)/2` for
//! `F(s) = P(g(X) ≤ s)`. Both ends are values of the response, so nothing is clamped.
//! `mean ± z·sd` is no interval of that law: where the response is bounded and skewed it misses on
//! one side only.
//!
//! One coordinate is resolved exactly. Put it last and take `Σ = L Lᵀ`, `X = mu + L Z`: given the
//! others, it is normal with the standard deviation `L[D-1][D-1]`. With `T` its standard normal
//! and `V` the rest of `Z`,
//!
//! ```text
//!   F(s) = E_V[ P( h_V(T) ≤ s ) ],     h_V(t) = g(x(V, t)).
//! ```
//!
//! The outer expectation runs on the Gauss–Hermite rule of the mean, one dimension lower. For a
//! monotone `h_V` the inner probability is one `Φ`, at the `t` where `h_V` crosses `s`. The
//! quantiles of the rule's own `D`-dimensional nodes would not do: the 2.5% level lies between two
//! nodes 0.9 standard deviations apart.

use super::{QuadratureContext, cholesky_static, for_each_tensor_node, lower_times};
use gam_linalg::roundoff::accumulation_band;
use gam_math::probability::{normal_cdf, normal_pdf};

/// The response is tabulated at `(j − 64)/8` standard deviations. The normal law has `1.2e-15` of
/// its mass outside `±8`, which moves no level.
const POINTS: usize = 129;
const SPACING: f64 = 0.125;

fn offset(point: usize) -> f64 {
    SPACING * (point as f64 - 64.0)
}

/// The response along the resolved axis at one node of the outer rule.
struct Line<const D: usize> {
    weight: f64,
    /// The point in the middle of the line.
    centre: [f64; D],
    /// The response at each [`offset`].
    values: Vec<f64>,
    /// `1` where the response rises with the axis, `−1` where it falls.
    sign: f64,
}

/// The two points of a table between which a response crosses `s`, or the end of the axis that all
/// of it lies beyond.
enum Crossing {
    Between(usize, usize),
    Beyond(f64),
}

impl<const D: usize> Line<D> {
    fn crossing(&self, s: f64) -> Crossing {
        let before = |point: usize| (self.values[point] <= s) == (self.sign > 0.0);
        let (mut low, mut high) = (0, POINTS - 1);
        if !before(low) {
            return Crossing::Beyond(f64::NEG_INFINITY);
        }
        if before(high) {
            return Crossing::Beyond(f64::INFINITY);
        }
        while high - low > 1 {
            let middle = low + (high - low) / 2;
            if before(middle) { low = middle } else { high = middle }
        }
        Crossing::Between(low, high)
    }

    /// `P(h(T) ≤ s)` for a response that crosses `s` at `t`.
    fn mass(&self, t: f64) -> f64 {
        self.weight * normal_cdf(self.sign * t)
    }
}

/// What the choice of one axis gave.
#[derive(Debug, PartialEq)]
enum AlongAxis {
    Interval(f64, f64),
    /// The coordinate has no spread given the others.
    NoSpread,
    /// The response turns over, so no half line of the axis lies below a level.
    TurnsOver,
}

/// Where a continuous function changes sign between `low` and `high`, given with its values there.
///
/// False position with Illinois' halving: an end that stays a second time counts half, so that
/// both ends move. The count is only reached where the function is flat to its rounding.
fn sign_change<E>(
    mut low: (f64, f64),
    mut high: (f64, f64),
    f: impl Fn(f64) -> Result<f64, E>,
) -> Result<f64, E> {
    if low.1 == 0.0 {
        return Ok(low.0);
    }
    if high.1 == 0.0 {
        return Ok(high.0);
    }
    let (mut kept_low, mut kept_high) = (false, false);
    let mut found = low.0;
    for _ in 0..64 {
        let mut t = (low.0 * high.1 - high.0 * low.1) / (high.1 - low.1);
        if !(t > low.0 && t < high.0) {
            t = 0.5 * (low.0 + high.0);
        }
        if !(t > low.0 && t < high.0) {
            break;
        }
        found = t;
        let value = f(t)?;
        if value == 0.0 {
            break;
        }
        if (value < 0.0) == (low.1 < 0.0) {
            low = (t, value);
            if kept_high {
                high.1 *= 0.5;
            }
            (kept_low, kept_high) = (false, true);
        } else {
            high = (t, value);
            if kept_low {
                low.1 *= 0.5;
            }
            (kept_low, kept_high) = (true, false);
        }
    }
    Ok(found)
}

/// The interval with the coordinate `axis` resolved.
///
/// The table of each line gives a first estimate of a level. The secant method then brings `F` to
/// it, with every crossing solved on the response: crossings read off the table would leave
/// `1.4e-5` on the uniform law of the tests.
fn interval_along_axis<const D: usize, F, E>(
    ctx: &QuadratureContext,
    mu: [f64; D],
    cov: [[f64; D]; D],
    axis: usize,
    max_n: usize,
    level: f64,
    g: &F,
) -> Result<AlongAxis, E>
where
    F: Fn([f64; D]) -> Result<f64, E>,
    E: From<String>,
{
    let order: [usize; D] =
        std::array::from_fn(|i| if i + 1 == D { axis } else { i + usize::from(i >= axis) });
    let mut turned = order.map(|i| order.map(|j| cov[i][j]));
    let mut outer_variance = 0.0_f64;
    for i in 0..D {
        turned[i][i] = turned[i][i].max(0.0);
        if i + 1 < D {
            outer_variance = outer_variance.max(turned[i][i]);
        }
    }
    let Some(factor) = cholesky_static(&turned) else {
        return Ok(AlongAxis::NoSpread);
    };
    let sd = factor[D - 1][D - 1];
    if sd == 0.0 {
        return Ok(AlongAxis::NoSpread);
    }
    let response = |centre: &[f64; D], t: f64| -> Result<f64, E> {
        let mut x = *centre;
        x[axis] += sd * t;
        let value = g(x)?;
        if value.is_finite() {
            return Ok(value);
        }
        Err(E::from(format!(
            "central response interval: the response is {value} at a node of its own posterior \
             law, {t} standard deviations along coordinate {axis}"
        )))
    };

    let outer = D - 1;
    let scale = std::f64::consts::PI.powf(-0.5 * outer as f64);
    let mut lines: Vec<Line<D>> = Vec::new();
    let mut turns_over = false;
    let rule = ctx.gauss_hermite(outer_variance.sqrt(), max_n);
    for_each_tensor_node::<D, E>(rule, outer, |weight, z| {
        if turns_over {
            return Ok(());
        }
        let mut centre = mu;
        for (moved, &i) in lower_times(&factor, z).iter().zip(&order) {
            centre[i] += moved;
        }
        let values = (0..POINTS)
            .map(|point| response(&centre, offset(point)))
            .collect::<Result<Vec<f64>, E>>()?;
        // A step inside the rounding of its two values has no direction.
        let steps = |sign: f64| {
            values.windows(2).any(|pair| {
                sign * (pair[1] - pair[0]) > accumulation_band(2, pair[0].abs() + pair[1].abs())
            })
        };
        let falls = steps(-1.0);
        turns_over = falls && steps(1.0);
        let sign = if falls { -1.0 } else { 1.0 };
        lines.push(Line { weight: scale * weight, centre, values, sign });
        Ok(())
    })?;
    if turns_over {
        return Ok(AlongAxis::TurnsOver);
    }

    let values = || lines.iter().flat_map(|line| line.values.iter().copied());
    let lowest = values().fold(f64::INFINITY, f64::min);
    let highest = values().fold(f64::NEG_INFINITY, f64::max);
    let estimated = |s: f64| -> f64 {
        lines
            .iter()
            .map(|line| {
                line.mass(match line.crossing(s) {
                    Crossing::Beyond(end) => end,
                    Crossing::Between(low, high) => {
                        let (from, to) = (line.values[low], line.values[high]);
                        offset(low) + SPACING * ((s - from) / (to - from))
                    }
                })
            })
            .sum()
    };
    // `F(s)` and its slope. The slope only starts the secant method, so that of the table will do.
    let exact = |s: f64| -> Result<(f64, f64), E> {
        let (mut value, mut slope) = (0.0, 0.0);
        for line in &lines {
            let t = match line.crossing(s) {
                Crossing::Beyond(end) => end,
                Crossing::Between(low, high) => {
                    let (from, to) = (line.values[low], line.values[high]);
                    let t = sign_change((offset(low), from - s), (offset(high), to - s), |t| {
                        response(&line.centre, t).map(|value| value - s)
                    })?;
                    slope += line.weight * normal_pdf(t) * SPACING / (to - from).abs();
                    t
                }
            };
            value += line.mass(t);
        }
        Ok((value, slope))
    };
    let quantile = |target: f64| -> Result<f64, E> {
        let (mut low, mut high) = (lowest, highest);
        // As many halvings as an `f64` has digits.
        for _ in 0..f64::MANTISSA_DIGITS {
            let middle = 0.5 * (low + high);
            if estimated(middle) < target { low = middle } else { high = middle }
        }
        let mut s = 0.5 * (low + high);
        let (value, slope) = exact(s)?;
        let mut miss = value - target;
        let mut step = -miss / slope;
        // The order is 1.6, so a few steps reach the rounding of `F`, where `s` stops moving.
        for _ in 0..8 {
            let next = (s + step).clamp(lowest, highest);
            if !step.is_finite() || next == s {
                break;
            }
            let next_miss = exact(next)?.0 - target;
            step = -next_miss * ((next - s) / (next_miss - miss));
            (s, miss) = (next, next_miss);
        }
        Ok(s)
    };
    let tail = 0.5 * (1.0 - level);
    Ok(AlongAxis::Interval(quantile(tail)?, quantile(1.0 - tail)?))
}

/// The coordinates with spread, those that move the response most first: by the change of `g` over
/// one standard deviation about `mu`. Every order gives the same interval; this one puts the exact
/// treatment where it counts most.
fn axes_by_motion<const D: usize, F, E>(
    mu: [f64; D],
    cov: [[f64; D]; D],
    g: &F,
) -> Result<Vec<usize>, E>
where
    F: Fn([f64; D]) -> Result<f64, E>,
{
    let mut motions = Vec::with_capacity(D);
    for axis in (0..D).filter(|&axis| cov[axis][axis] > 0.0) {
        let mut ends = [mu; 2];
        ends[0][axis] -= 0.5 * cov[axis][axis].sqrt();
        ends[1][axis] += 0.5 * cov[axis][axis].sqrt();
        motions.push((axis, (g(ends[1])? - g(ends[0])?).abs()));
    }
    motions.sort_by(|left, right| right.1.total_cmp(&left.1));
    Ok(motions.into_iter().map(|(axis, _)| axis).collect())
}

/// The central interval of `g(X)`, `X ~ N(mu, cov)`, at `level`, with at most `max_n` nodes per
/// axis of the outer rule. The module says how.
///
/// The axis resolved is the one that moves the response most among those along which it is
/// monotone. A response can be monotone in one coordinate and not in another: a window survival
/// clamped at the boundary of a cone turns over only in the coordinate that the clamp moves.
///
/// `Ok(None)` where no coordinate has spread, and the law is a point. An error where the response
/// turns over along every coordinate that has some.
pub fn central_response_interval<const D: usize, F, E>(
    ctx: &QuadratureContext,
    mu: [f64; D],
    cov: [[f64; D]; D],
    max_n: usize,
    level: f64,
    g: F,
) -> Result<Option<(f64, f64)>, E>
where
    F: Fn([f64; D]) -> Result<f64, E>,
    E: From<String>,
{
    if !(level > 0.0 && level < 1.0) {
        return Err(E::from(format!(
            "central response interval: level {level} is not a probability strictly inside (0, 1)"
        )));
    }
    let mut turned_over = Vec::new();
    for axis in axes_by_motion(mu, cov, &g)? {
        match interval_along_axis(ctx, mu, cov, axis, max_n, level, &g)? {
            AlongAxis::Interval(low, high) => return Ok(Some((low, high))),
            AlongAxis::NoSpread => {}
            AlongAxis::TurnsOver => turned_over.push(axis),
        }
    }
    if turned_over.is_empty() {
        return Ok(None);
    }
    Err(E::from(format!(
        "central response interval: the response turns over along every coordinate of its \
         posterior law that carries spread ({turned_over:?}), so its sub-level set is a half line \
         in none of them"
    )))
}

/// Against laws whose quantiles have a closed form.
#[cfg(test)]
mod tests {
    use super::*;
    use gam_math::probability::standard_normal_quantile;
    use std::f64::consts::SQRT_2;

    const LEVEL: f64 = 0.95;

    fn interval<const D: usize>(
        mu: [f64; D],
        cov: [[f64; D]; D],
        g: impl Fn([f64; D]) -> f64,
    ) -> Result<Option<(f64, f64)>, String> {
        central_response_interval(&QuadratureContext::new(), mu, cov, 31, LEVEL, |x| Ok(g(x)))
    }

    fn along<const D: usize>(
        cov: [[f64; D]; D],
        axis: usize,
        g: impl Fn([f64; D]) -> f64,
    ) -> Result<AlongAxis, String> {
        let ctx = QuadratureContext::new();
        interval_along_axis(&ctx, [0.0; D], cov, axis, 31, LEVEL, &|x| Ok(g(x)))
    }

    /// One coordinate and a monotone response: the interval is the image of the coordinate's own,
    /// with its ends swapped where the response decreases. The symmetric band around the mean of
    /// such a skewed law would leave its range.
    #[test]
    fn one_coordinate_gives_the_image_of_its_own_interval_3560() {
        let z = standard_normal_quantile(0.5 + 0.5 * LEVEL).expect("normal quantile");
        let probability: fn(f64) -> f64 = normal_cdf;
        let survival: fn(f64) -> f64 = |x| (-x.exp()).exp();
        for (response, mu, sd) in [
            (probability, 0.0_f64, 1.0_f64),
            (probability, -2.3, 0.7),
            (probability, 1.4, 2.5),
            (survival, -0.8, 0.9),
            (survival, -4.0, 1.0),
        ] {
            let (lo, hi) = interval([mu], [[sd * sd]], |x| response(x[0]))
                .expect("a finite response")
                .expect("a coordinate with spread");
            let ends = [response(mu - z * sd), response(mu + z * sd)];
            assert!(
                (lo - ends[0].min(ends[1])).abs() <= 1e-10
                    && (hi - ends[0].max(ends[1])).abs() <= 1e-10,
                "mu={mu} sd={sd}: got ({lo}, {hi}), the image is {ends:?}"
            );
        }
    }

    /// With covariance `[[1, r], [r, 1]]` the drive `(x₀ + x₁)/√2` has variance `1 + r`, so the
    /// response `Φ(drive)` has the level `p` at `Φ(√(1 + r)·Φ⁻¹(p))`. Read off the table by
    /// interpolation, the crossing misses these levels by `1e-5`. With `r ≠ 0` the outer rule's
    /// own truncation is what is left.
    #[test]
    fn two_coordinates_give_the_exact_levels_of_their_law_3560() {
        let z = standard_normal_quantile(0.5 + 0.5 * LEVEL).expect("normal quantile");
        for (r, axis, tolerance) in
            [(0.0_f64, 0, 1e-10), (0.0, 1, 1e-10), (-0.6, 1, 1e-9), (0.4, 1, 1e-9)]
        {
            let found = along([[1.0, r], [r, 1.0]], axis, |x| normal_cdf((x[0] + x[1]) / SQRT_2));
            let Ok(AlongAxis::Interval(lo, hi)) = found else {
                panic!("correlation {r}, axis {axis}: {found:?}");
            };
            let far = z * (1.0 + r).sqrt();
            assert!(
                (lo - normal_cdf(-far)).abs() <= tolerance
                    && (hi - normal_cdf(far)).abs() <= tolerance,
                "correlation {r}, axis {axis}: got ({lo}, {hi})"
            );
        }
    }

    /// A response that turns over along every axis leaves none to resolve.
    #[test]
    fn a_response_that_turns_over_everywhere_is_refused_3560() {
        let one = interval([0.0], [[1.0]], |x| x[0] * x[0]);
        assert!(one.expect_err("must be refused").contains("turns over"));
        let two = interval([0.0; 2], [[1.0, 0.0], [0.0, 1.0]], |x| x[0] * x[0] + x[1] * x[1]);
        assert!(two.expect_err("must be refused").contains("[0, 1]"));
    }

    /// `Φ(0.3·x₁ + x₀ − 0.8·x₀²)` moves most along `x₀`, where it turns over, and is monotone
    /// along `x₁`. Resolving `x₁` describes the same law.
    #[test]
    fn an_axis_that_turns_over_is_passed_over_for_a_monotone_one_3560() {
        let response = |x: [f64; 2]| normal_cdf(0.3 * x[1] + x[0] - 0.8 * x[0] * x[0]);
        let cov = [[1.0, 0.0], [0.0, 1.0]];
        let order = axes_by_motion::<2, _, String>([0.0; 2], cov, &|x| Ok(response(x)));
        assert_eq!(order, Ok(vec![0, 1]));
        assert_eq!(along(cov, 0, response), Ok(AlongAxis::TurnsOver));
        let (lo, hi) = interval([0.0; 2], cov, response)
            .expect("one coordinate is monotone")
            .expect("both have spread");
        assert_eq!(along(cov, 1, response), Ok(AlongAxis::Interval(lo, hi)));
    }

    /// A coordinate without spread is not resolved, and a law without any is a point.
    #[test]
    fn a_coordinate_without_spread_is_not_resolved_3560() {
        let response = |x: [f64; 2]| normal_cdf(x[0] + x[1]);
        let flat = [[1.0, 0.0], [0.0, 0.0]];
        assert_eq!(along(flat, 1, response), Ok(AlongAxis::NoSpread));
        assert_eq!(interval([0.0; 2], [[0.0; 2]; 2], response), Ok(None));
    }
}
