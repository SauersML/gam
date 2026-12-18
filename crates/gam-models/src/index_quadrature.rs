//! The Gauss–Legendre rule for `∫ φ(z)·Φ(η(z)) dz` and its derivatives on a cell of the score axis: a
//! stretch on which the index `η` is one polynomial. A flexible marginal-slope row has one between any
//! two neighbouring breakpoints of its deviations. The cell itself fixes how many nodes it needs for
//! every integral to be exact to rounding, and weights are held as logarithms, so nothing underflows.

use gam_math::probability::{normal_logcdf, signed_probit_logcdf_and_mills_ratio};
use gam_math::roundoff::UNIT_ROUNDOFF;
use gam_math::special::{CertifiedGaussLegendreRule, gauss_legendre_certified, logaddexp};

/// The largest Gauss–Legendre rule a cell is integrated with.
pub const TERMINAL_GL_ORDER: usize = 384;

/// Node counts go in steps of this, so that few rules are built.
const NODE_STEP: usize = 2;

/// The Gauss–Legendre rule on `[-1, 1]` with `order` nodes, a multiple of [`NODE_STEP`] up to
/// [`TERMINAL_GL_ORDER`], built once per process by gam-math's certified construction. Its node and
/// weight errors are the residual certificate's (about one ulp each), so the rule itself contributes
/// nothing above rounding (#3315).
fn gl_rule(order: usize) -> &'static Rule {
    static RULES: [std::sync::OnceLock<Rule>; TERMINAL_GL_ORDER / NODE_STEP] =
        [const { std::sync::OnceLock::new() }; TERMINAL_GL_ORDER / NODE_STEP];
    RULES[order / NODE_STEP - 1].get_or_init(|| {
        let certified = gauss_legendre_certified(order);
        let log_weights = certified.weights.iter().map(|weight| weight.ln()).collect();
        Rule { certified, log_weights }
    })
}

/// A rule with the logarithms of its weights.
struct Rule {
    certified: CertifiedGaussLegendreRule,
    log_weights: Vec<f64>,
}

/// A point inside the interval. An infinite side is entered by a step that rounding keeps.
#[inline]
pub fn interval_probe_point(left: f64, right: f64) -> Result<f64, String> {
    if !(left < right) {
        return Err(format!("interval probe requires ordered bounds, got [{left}, {right}]"));
    }
    if left.is_finite() && right.is_finite() {
        Ok(0.5 * (left + right))
    } else if left == f64::NEG_INFINITY && right == f64::INFINITY {
        Ok(0.0)
    } else if left == f64::NEG_INFINITY && right.is_finite() {
        Ok(right - right.abs().max(1.0))
    } else if left.is_finite() && right == f64::INFINITY {
        Ok(left + left.abs().max(1.0))
    } else {
        Err(format!(
            "interval probe requires finite bounds or full infinities, got [{left}, {right}]"
        ))
    }
}

/// The polynomial `Σ_k c_k·xᵏ` as `Σ_k d_k·(x − by)ᵏ`.
pub fn shifted_polynomial<const TERMS: usize>(mut c: [f64; TERMS], by: f64) -> [f64; TERMS] {
    for first in 0..TERMS {
        for k in (first..TERMS - 1).rev() {
            c[k] += by * c[k + 1];
        }
    }
    c
}

/// The nodes a finite cell needs, for an index of degree five at most: with them, or with
/// [`TERMINAL_GL_ORDER`] where that is fewer, Gauss–Legendre gives `V = ∫ e^{−z²/2}·Φ(η) dz` within one
/// unit roundoff of itself, and every moment `M_k = ∫ zᵏ·e^{−q} dz`, `k ≤ max_degree`, within one unit
/// roundoff of `σᵏ·M_0`. The scale `σ = min(max|z|, max(1, min|z|))`, over the cell, is at most the
/// moment's own.
///
/// **The rule's error.** Let `z = c + h·t` map `[−1, 1]` onto the cell. If `|f| ≤ M` for `t` inside the
/// Bernstein ellipse of radius `ρ > 1`, the rule with `m` nodes errs by at most
/// `h·(64/15)·M·ρ^{−2m}/(1 − ρ^{−2})` (Trefethen, Approximation Theory and Approximation Practice,
/// theorem 19.3). On the ellipse `|Re(z − c)| ≤ X = h(ρ + 1/ρ)/2` and `|Im z| ≤ Y = h(ρ − 1/ρ)/2`.
///
/// **The integrand on the ellipse.** Its largest modulus is on the boundary, at `z = c + X·cos θ +
/// iY·sin θ`. Write `w` for `e^{−η²/2}` or `Φ`. Both satisfy `|w(s + iy)| ≤ e^{y²/2}·w(s)`: for `Φ`
/// because it integrates `φ` along a horizontal line. With `x = Re z`, `y = Im z` and `T_k` a bound on
/// `|η⁽ᵏ⁾|/k!` over `|x − c| ≤ X|cos θ|`, Taylor's formula at `x` gives `|Re η(z) − η(x)| ≤ S = y²T₂ +
/// y⁴T₄` and `|Im η(z)| ≤ I = |y|T₁ + |y|³T₃ + |y|⁵T₅` for an index of degree five at most. So
/// `|f(z)| ≤ |z|ᵏ·e^{½y² + ½I²}·e^{−x²/2}·w(Re η)`, and there are two bounds on the last two factors:
///
/// * Let `H = T₀ + S` bound `|Re η|`. As `|(log w)′(s)| ≤ |s| + 1`, they are at most `F(x)·e^{(H + 1)S}`
///   with `F(x) = e^{−x²/2}·w(η(x))`. Beyond an edge of the cell `F` grows by at most
///   `exp(g·Δ + ½Δ²·max(0, 2(H + 1)T₂ − 1))`, `Δ = |x − c| − h`, where `g ≥ 0` bounds the slope of
///   `log F` outward at that edge, because `(log F)″ ≤ −1 + 2(H + 1)T₂`: `log w` is concave. At the
///   edge itself `(log Φ)′(s)` lies between `max(0, −s)` and `max(0, −s) + 1`.
/// * As `w ≤ 1`, they are at most `e^{−x²/2}`, and so at most `F(c)·e^{D − x²/2}` with
///   `D = ½c² + ½η(c)² + log(√τ(|η(c)| + 1))`: Mills' ratio is at least `1/(s + 1)`. Where the index
///   bends or is steep this is far less than the first.
///
/// Where the ellipse is high it is not far from `c`, and the other way round. So each half of
/// [`SECTORS`] is bounded by itself, and the larger bound counts.
///
/// **The integral from below.** The maximum of `F` on the cell has at least `h` of it on one side, and
/// `|(log F)′| ≤ Λ = |c| + h + (T₀ + 1)T₁` there, with `T_k` over the cell, so
/// `∫F ≥ max F·h/(1 + hΛ)`.
///
/// Every `ρ` gives a sufficient count. The radii go down from the one that suits a narrow cell, and
/// the search ends where the count grows again.
fn finite_cell_order<const TERMS: usize>(
    [left, right]: [f64; 2],
    index: &[f64; TERMS],
    max_degree: usize,
) -> usize {
    const RADII: [f64; 9] = [64.0, 32.0, 16.0, 8.0, 4.0, 2.0, 1.5, 1.25, 1.125];
    /// Bounds on `|cos θ|` and `|sin θ|`: one of the two holds at every `θ`, as `0.7² + 0.7142² ≥ 1`.
    const SECTORS: [[f64; 2]; 2] = [[0.7, 1.0], [1.0, 0.7142]];
    let center = 0.5 * (left + right);
    let half_width = 0.5 * (right - left);
    // The bound on the outward slope of `log F` at an edge, for both weights.
    let outward = |z: f64, side: f64| {
        let about = shifted_polynomial(*index, z);
        let (eta, slope) = (about[0], side * about[1]);
        let lower = (-eta).max(0.0);
        let probability = (lower * slope).max((lower + 1.0) * slope);
        (probability.max(-eta * slope) - side * z).max(0.0)
    };
    let edge_slope = outward(left, -1.0).max(outward(right, 1.0));
    let sizes = shifted_polynomial(*index, center).map(f64::abs);
    // The bounds `T_k` up to a distance from the center.
    let within = |distance: f64| {
        let bounds = shifted_polynomial(sizes, distance);
        move |k: usize| bounds.get(k).copied().unwrap_or(0.0)
    };
    let farthest = center.abs() + half_width;
    let nearest = (center.abs() - half_width).max(0.0);
    let scale = farthest.min(nearest.max(1.0));
    let on_cell = within(half_width);
    let share = 1.0 + half_width * (farthest + (on_cell(0) + 1.0) * on_cell(1));
    let depth = 0.5 * (center * center + sizes[0] * sizes[0])
        + ((sizes[0] + 1.0) * std::f64::consts::TAU.sqrt()).ln();
    let mut fewest = f64::INFINITY;
    for radius in RADII {
        let inverse = 1.0 / radius;
        let growth = SECTORS.map(|[cosine, sine]| {
            let reach = 0.5 * half_width * (radius + inverse) * cosine;
            let rise = 0.5 * half_width * (radius - inverse) * sine;
            let bound = within(reach);
            let square = rise * rise;
            let shift = square * (bound(2) + square * bound(4));
            let imaginary = rise * (bound(1) + square * (bound(3) + square * bound(5)));
            let steepest = bound(0) + shift + 1.0;
            let beyond = (reach - half_width).max(0.0);
            let followed = steepest * shift
                + beyond * (edge_slope + 0.5 * beyond * (2.0 * steepest * bound(2) - 1.0).max(0.0));
            let closest = (center.abs() - reach).max(0.0);
            let below_one = depth - 0.5 * closest * closest;
            0.5 * (square + imaginary * imaginary)
                + followed.min(below_one)
                + max_degree as f64 * ((center.abs() + reach).hypot(rise) / scale).ln()
        });
        let constant = 64.0 / 15.0 * share / (UNIT_ROUNDOFF * (1.0 - inverse * inverse));
        let nodes = (constant.ln() + growth[0].max(growth[1])) / (2.0 * radius.ln());
        if nodes < fewest {
            fewest = nodes;
        } else if fewest < f64::INFINITY {
            break;
        }
    }
    if fewest < TERMINAL_GL_ORDER as f64 {
        (fewest as usize / NODE_STEP + 1) * NODE_STEP
    } else {
        TERMINAL_GL_ORDER
    }
}

/// The quadrature window `(l, r, log dropped)` of a curved cell: the cell clipped to `[−R, R]`, outside
/// of which `φ(z)·Φ(η) ≤ φ(z)`. A link knot that a flat slope puts far away would else stretch a cell
/// until all its nodes miss the Gaussian mass.
///
/// Let `p` be the cell's point nearest zero, `F = φ·Φ(η)`, and `k` the largest degree.
///
/// * The value from below. On the stretch of width `d ≤ 1` from `p` into the cell, `|(log F)′| ≤ Λ =
///   |p| + d + (T₀ + 1)T₁`, where `T_j` bounds `|η⁽ʲ⁾|`. With `δ = min(d, 1/Λ)` the value is at least
///   `δ·F(p)/e`.
/// * What is outside. As `log(zᵏ·e^{−z²/2})` is concave beyond `√k`, its tangent at `R` bounds the
///   integral of `(|z|/σ)ᵏ·φ(z)` over both tails by `2(R/σ)ᵏ·φ(R)/(R − k/R)`, which is at most
///   `(R/σ)ᵏ·φ(R)` from `R = 1 + √(1 + k)` on. Here `σ = max(1, |p|)`, the scale of
///   [`finite_cell_order`] for a cell that is clipped.
///
/// So what is dropped is at most one unit roundoff `u` of the value if `½R² − k·log(R/σ) ≥ L`, with
/// `L = −log u − log δ + 1 + ½p² − log Φ(η(p))`. The logarithm lies below its tangent at `R₀ = √(2L)`,
/// which leaves a quadratic equation; its root is at least `R₀`, and `R₀ > |p|`.
fn curved_window<const TERMS: usize>(
    [left, right]: [f64; 2],
    index: &[f64; TERMS],
    max_degree: usize,
) -> (f64, f64, f64) {
    // `R₀` is never smaller.
    if left.abs().max(right.abs()) <= (-2.0 * UNIT_ROUNDOFF.ln()).sqrt() {
        return (left, right, f64::NEG_INFINITY);
    }
    let nearest = 0.0_f64.clamp(left, right);
    let about = shifted_polynomial(*index, nearest);
    let width = (nearest - left).max(right - nearest).min(1.0);
    let bounds = shifted_polynomial(about.map(f64::abs), width);
    let steepest = nearest.abs() + width + (bounds[0] + 1.0) * bounds[1];
    let step = width.min(1.0 / steepest);
    let depth = 1.0 - UNIT_ROUNDOFF.ln() - step.ln() + 0.5 * nearest * nearest - normal_logcdf(about[0]);
    let (degree, first) = (max_degree as f64, (2.0 * depth).sqrt());
    let tangent = degree / first;
    let grown = 2.0 * degree * (first / nearest.abs().max(1.0)).ln();
    let radius = (tangent + ((first - tangent) * (first - tangent) + grown).sqrt())
        .max(1.0 + (1.0 + degree).sqrt());
    if -radius <= left && right <= radius {
        return (left, right, f64::NEG_INFINITY);
    }
    (left.max(-radius), right.min(radius), std::f64::consts::LN_2 + normal_logcdf(-radius))
}

/// Visits `(z_j, log ω_j)` for the nodes of the cell on `[left, right]` whose index is `Σ_k c_k·zᵏ`, of
/// degree five at most. The nodes are those of the Gauss–Legendre rule of [`finite_cell_order`] on a
/// window `[l, r]` of the cell, halved while the largest rule is too small for it, and
/// `log ω_j = log(w_j·(r − l)/2) − ½log τ − z_j²/2`. The cell's value `∫φ(z)·Φ(η(z)) dz` is
/// `Σ_j ω_j·Φ(η(z_j))` to rounding. The integral of `φ(z)·φ(η)` times a polynomial of degree
/// `max_degree` at most is the same sum over `φ(η)` times that polynomial, as exact as the value. A
/// cell below `f64::MIN_POSITIVE` keeps its logarithm and its ratios (gam#4504).
///
/// The window follows the integrand, so on the survival side the caller hands in `−η`. Returns the
/// log of a bound on the mass outside the window (`−∞` where the window is the whole cell), which the
/// caller charges to the tail's rounding.
///
/// An affine cell, finite or not, takes the window of [`affine_log_window`], and a curved one, which is
/// finite, that of [`curved_window`]. Either drops at most one unit roundoff of the cell's value.
pub fn visit_polynomial_log_quadrature<const TERMS: usize>(
    [left, right]: [f64; 2],
    index: [f64; TERMS],
    max_degree: usize,
    mut visit: impl FnMut(f64, f64),
) -> Result<f64, String> {
    let affine = index[2..].iter().all(|&c| c == 0.0);
    if !(left < right && index.iter().all(|c| c.is_finite()))
        || !(affine || left.is_finite() && right.is_finite())
    {
        return Err(format!(
            "a cell needs finite coefficients on an interval, and finite ends unless it is affine; \
             got [{left}, {right}] with {index:?}"
        ));
    }
    let (left, right, log_dropped) = if affine {
        affine_log_window([left, right], [index[0], index[1]])?
    } else {
        curved_window([left, right], &index, max_degree)
    };
    if !(left < right) {
        return Ok(log_dropped);
    }
    visit_nodes([left, right], &index, max_degree, HALVINGS, &mut visit);
    Ok(log_dropped)
}

/// How often a cell is halved. A window is some twenty wide, and wider only deep in a tail or for
/// moments of a high degree, so its smallest parts are about 0.3 wide, on which the largest rule
/// resolves an index of slope 400.
const HALVINGS: u32 = 6;

/// Visits the nodes of a finite cell: those of its rule, or of its two halves where the largest rule
/// is too small.
fn visit_nodes<const TERMS: usize, F: FnMut(f64, f64)>(
    [left, right]: [f64; 2],
    index: &[f64; TERMS],
    max_degree: usize,
    halvings: u32,
    visit: &mut F,
) {
    let center = 0.5 * (left + right);
    let order = finite_cell_order([left, right], index, max_degree);
    if order == TERMINAL_GL_ORDER && halvings > 0 {
        visit_nodes([left, center], index, max_degree, halvings - 1, visit);
        visit_nodes([center, right], index, max_degree, halvings - 1, visit);
        return;
    }
    let half_width = 0.5 * (right - left);
    let log_scale = half_width.ln() - 0.5 * std::f64::consts::TAU.ln();
    let rule = gl_rule(order);
    for (&node, &log_weight) in rule.certified.nodes.iter().zip(&rule.log_weights) {
        let z = center + half_width * node;
        visit(z, log_weight + log_scale - 0.5 * z * z);
    }
}

/// The quadrature window `(l, r, log dropped)` of an affine cell in log units (gam#4504).
///
/// The cell's integrand is `e^{g(z)}/√τ` with `g(z) = −z²/2 + log Φ(h)`, `h = c0 + c1·z`. With the
/// Mills ratio `λ = φ/Φ` its slope is `g′ = c1·λ(h) − z`, and `g″ = −1 − c1²·λ·(λ + h)` lies in
/// `(−κ, −1)`, `κ = 1 + c1²`: `g` is concave. Let `p` be any point of the cell.
///
/// * Lower bound. Stepping `t ≤ δ` into the cell from `p`, `g ≥ g(p) − |g′(p)|·t − κt²/2`. With
///   `δ = min(w, 1/(|g′(p)| + √κ))` and `w` the cell's width on the wider side of `p`, that is at
///   least `g(p) − 3/2`, so the value is at least `δ·e^{g(p) − 3/2}/√τ`.
/// * Upper bound on what the window drops. Past an edge `e` where `g(e) ≤ ℓ < g(p)`, `g′` points back
///   toward `p` and `g″ < −1`, so `g ≤ g(e) − t²/2`. The mass beyond `e` is then at most
///   `e^{g(e)}/2`, and both sides together are at most `e^ℓ`.
///
/// With the level `ℓ = g(p) − L` and `L = −log u − log δ + 3/2 + ½log τ`, the dropped mass is at most
/// `u` times the value. The returned bound is the computed `e^{g(e)}/2` at each clipped edge, not this
/// worst case.
///
/// **The point.** `p` is where Newton's steps on `g′` have made `|g′| ≤ √κ/8`, from the cell's point
/// nearest zero. There `g′` has the sign of `c1` or points out of the cell, and `λ` is convex, so the
/// steps approach the maximizer from one side; one that leaves the cell ends at its edge, where `g` is
/// largest.
fn affine_log_window(
    [left, right]: [f64; 2],
    [c0, c1]: [f64; 2],
) -> Result<(f64, f64, f64), String> {
    let log_integrand = |z: f64| {
        let h = c0 + c1 * z;
        let (log_cdf, mills) = signed_probit_logcdf_and_mills_ratio(h);
        let curvature = -1.0 - c1 * c1 * (mills * (mills + h)).clamp(0.0, 1.0);
        [log_cdf - 0.5 * z * z, c1 * mills - z, curvature]
    };
    let steepness = c1.hypot(1.0);
    let mut peak = 0.0_f64.clamp(left, right);
    let mut side = 0.0;
    let (log_peak, slope) = loop {
        let [value, slope, curvature] = log_integrand(peak);
        let next = (peak - slope / curvature).clamp(left, right);
        // A step back is rounding's: the maximizer lies between the last two points.
        if !(slope.abs() > 0.125 * steepness) || next == peak || slope * side < 0.0 {
            break (value, slope);
        }
        (peak, side) = (next, slope.signum());
    };
    if !(log_peak.is_finite() && slope.is_finite()) {
        return Err(format!(
            "affine cell [{left}, {right}] with c0={c0:.6e}, c1={c1:.6e} has no finite log \
             integrand at z={peak:e}: log value {log_peak:e}, slope {slope:e}"
        ));
    }
    let inward_width = (peak - left).max(right - peak);
    let step = inward_width.min(1.0 / (slope.abs() + steepness));
    let depth = -UNIT_ROUNDOFF.ln() - step.ln() + 1.5 + 0.5 * std::f64::consts::TAU.ln();
    let edge = |cell_edge: f64, direction: f64| {
        affine_log_window_edge(cell_edge, peak, direction * slope, direction, log_peak, depth, |z| {
            let [value, slope, _] = log_integrand(z);
            [value, slope]
        })
    };
    let ((left, left_dropped), (right, right_dropped)) = (edge(left, -1.0), edge(right, 1.0));
    Ok((left, right, logaddexp(left_dropped, right_dropped)))
}

/// One edge of [`affine_log_window`], `direction` from the point `peak` where `g` is `log_peak` and
/// rises outward at the rate `outward`, with the log of the mass it drops: the cell's own edge where
/// `g` is there no more than `depth` below `log_peak`, dropping nothing, else a point just past where
/// `g` is, with `g(e) − log 2`.
///
/// `g ≤ g(p) + outward·t − t²/2`, so `g` is that deep at the root `t` of the right-hand side, if not
/// before. From there, or from the cell's edge if that is nearer, Newton's steps stay outside: `g` is
/// concave, so its tangent lies above it and reaches the level first. They end when one gains less than
/// a sixteenth of the window, which costs the rule less than the next step would.
fn affine_log_window_edge(
    cell_edge: f64,
    peak: f64,
    outward: f64,
    direction: f64,
    log_peak: f64,
    depth: f64,
    log_integrand: impl Fn(f64) -> [f64; 2],
) -> (f64, f64) {
    let level = log_peak - depth;
    if cell_edge.is_finite() && log_integrand(cell_edge)[0] >= level {
        return (cell_edge, f64::NEG_INFINITY);
    }
    let reach = outward + (outward * outward + 2.0 * depth).sqrt();
    let mut edge = peak + direction * reach.min((cell_edge - peak).abs());
    loop {
        let [value, slope] = log_integrand(edge);
        let next = edge + (level - value) / slope;
        if !((edge - next).abs() > 0.0625 * (edge - peak).abs()) {
            return (edge, value - std::f64::consts::LN_2);
        }
        edge = next;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gam_math::probability::normal_cdf;
    use gam_math::roundoff::accumulation_growth;

    /// #3315: the largest rule's certificate bounds every node within a few ulps
    /// of the true root and every weight within a few ulps relative of the true
    /// weight, and it integrates `z^{2k}` exactly through the rule's degree
    /// `2·384 − 1` to that same rounding level.
    #[test]
    fn terminal_rule_is_the_certified_gauss_legendre_rule_3315() {
        let rule = &gl_rule(TERMINAL_GL_ORDER).certified;
        assert_eq!(rule.nodes.len(), TERMINAL_GL_ORDER);
        assert_eq!(rule.weights.len(), TERMINAL_GL_ORDER);
        let certified = gauss_legendre_certified(TERMINAL_GL_ORDER);
        assert_eq!(rule, &certified);
        let ulp_budget = 8.0 * f64::EPSILON;
        assert!(
            rule.node_error <= ulp_budget,
            "certified node error {:e}",
            rule.node_error
        );
        assert!(
            rule.weight_relative_error <= ulp_budget,
            "certified weight relative error {:e}",
            rule.weight_relative_error
        );
        // ∫_{-1}^{1} z^{2k} dz = 2/(2k+1), exact for 2k ≤ 2·384 − 1. The sum of
        // positive terms carries relative rounding ≤ n·u, the weights their
        // certificate, and each `z^{2k}` (|z| ≤ 1) moves by at most `2k` times
        // the node error plus its own rounding, which the weights (summing to
        // 2) carry to `2k(2k+1)` of that relative to `2/(2k+1)`.
        let summation = TERMINAL_GL_ORDER as f64 * f64::EPSILON;
        for k in [0usize, 1, 5, 50, 200] {
            let power = (2 * k * (2 * k + 1)) as f64 * (rule.node_error + f64::EPSILON);
            let quad: f64 = rule
                .nodes
                .iter()
                .zip(&rule.weights)
                .map(|(&z, &w)| w * z.powi(2 * k as i32))
                .sum();
            let exact = 2.0 / (2 * k + 1) as f64;
            assert!(
                ((quad - exact) / exact).abs() <= summation + rule.weight_relative_error + power,
                "∫z^{} : {quad:e} vs {exact:e}",
                2 * k
            );
        }
    }

    /// An affine index's cells sum to `Φ(c0/√(1 + c1²))`, flat or steep, near or far beyond where the
    /// probability itself underflows, whether the line is one cell or cut into three: to what the
    /// windows declare they drop, and the rounding of the sum and of its logarithms.
    #[test]
    fn the_cells_of_an_affine_index_sum_to_its_probability_4504() {
        for slope in [0.0_f64, 0.35, -1.0, 3.0, -20.0, 200.0] {
            for h in [-60.0_f64, -40.0, -20.0, -8.0, -1.0, 0.0, 2.0, 9.0] {
                let index = [h * slope.hypot(1.0), slope, 0.0, 0.0];
                let (want, _) = signed_probit_logcdf_and_mills_ratio(h);
                for splits in [vec![], vec![-0.8, 1.3]] {
                    let mut edges = vec![f64::NEG_INFINITY];
                    edges.extend(&splits);
                    edges.push(f64::INFINITY);
                    let (mut share, mut dropped, mut nodes) = (0.0, f64::NEG_INFINITY, 0);
                    for ends in edges.windows(2) {
                        let left_out =
                            visit_polynomial_log_quadrature([ends[0], ends[1]], index, 9, |z, log_weight| {
                                let eta = index[0] + index[1] * z;
                                share += (log_weight + normal_logcdf(eta) - want).exp();
                                nodes += 1;
                            })
                            .expect("affine cell");
                        dropped = logaddexp(dropped, left_out);
                    }
                    let rounding = f64::EPSILON * (nodes as f64 + 8.0 * (1.0 + want.abs()));
                    let band = (dropped - want).exp() + rounding;
                    assert!(
                        (share - 1.0_f64).abs() <= band,
                        "slope {slope}, h {h}, cut at {splits:?}: {share} of the probability, band {band:e}"
                    );
                }
            }
        }
    }

    /// The window of an affine cell drops at most one unit roundoff of the cell, and is no wider than
    /// the Gaussian weight alone needs.
    #[test]
    fn an_affine_window_is_tight() {
        for slope in [0.0_f64, 0.35, -1.0, 3.0, -20.0] {
            for h in [-40.0_f64, -8.0, 0.0, 9.0] {
                let index = [h * slope.hypot(1.0), slope];
                let (left, right, dropped) =
                    affine_log_window([f64::NEG_INFINITY, f64::INFINITY], index).expect("window");
                let (value, _) = signed_probit_logcdf_and_mills_ratio(h);
                assert!(dropped - value <= UNIT_ROUNDOFF.ln(), "slope {slope}, h {h}: {dropped} of {value}");
                assert!(right - left <= 20.0, "slope {slope}, h {h}: [{left}, {right}]");
            }
        }
    }

    /// The window of a curved cell drops at most one unit roundoff of the cell and holds the rest,
    /// however far the cell reaches and however far below the normal numbers it is.
    #[test]
    fn a_curved_window_drops_nothing_of_the_cell_979() {
        for (ends, index) in [
            ([-60.0, 60.0], [-64.0, 0.35, 1e-3, -1e-5]),
            ([-185.0, -180.0], [1.0, 0.35, 1e-3, 0.0]),
            ([30.0, 60.0], [-20.0, -0.3, 2e-3, 1e-5]),
            ([-400.0, 250.0], [0.4, 0.01, 1e-5, 0.0]),
        ] {
            let log_value = |ends: [f64; 2]| {
                let mut sum = f64::NEG_INFINITY;
                visit_nodes(ends, &index, 9, HALVINGS, &mut |z: f64, log_weight: f64| {
                    sum = logaddexp(sum, log_weight + normal_logcdf(polynomial_value(&index, z)));
                });
                sum
            };
            let (left, right, dropped) = curved_window(ends, &index, 9);
            let value = log_value([left, right]);
            assert!(
                dropped - value <= UNIT_ROUNDOFF.ln(),
                "{ends:?}: exp({dropped}) dropped of exp({value})"
            );
            let whole = log_value(ends);
            assert!(
                (value - whole).abs() <= 1e-9,
                "{ends:?}: exp({value}) on [{left}, {right}], exp({whole}) on the cell"
            );
        }
        let (left, right, _) = curved_window([-400.0, 250.0], &[0.4, 0.01, 1e-5], 9);
        assert!(right - left <= 24.0, "[{left}, {right}] for a cell of ordinary size");
    }

    /// A finite cell with the index `Σ_k local_k·δᵏ`, `δ = z − center`.
    #[derive(Clone, Copy, Debug)]
    struct Cell {
        ends: [f64; 2],
        index: [f64; 4],
    }

    fn cell_about(center: f64, half_width: f64, local: [f64; 4]) -> Cell {
        Cell {
            ends: [center - half_width, center + half_width],
            index: shifted_polynomial(local, -center),
        }
    }

    impl Cell {
        fn order(self, max_degree: usize) -> usize {
            finite_cell_order(self.ends, &self.index, max_degree)
        }

        /// The value `∫φ(z)·Φ(η) dz` and the moments `∫ zᵏ·e^{−(z² + η²)/2} dz` by `rule`.
        fn integrals(self, max_degree: usize, rule: &CertifiedGaussLegendreRule) -> (f64, Vec<f64>) {
            let [left, right] = self.ends;
            let half_width = 0.5 * (right - left);
            let (mut value, mut moments) = (0.0, vec![0.0; max_degree + 1]);
            for (node, weight) in rule.nodes.iter().zip(&rule.weights) {
                let z = 0.5 * (left + right) + half_width * node;
                let eta = polynomial_value(&self.index, z);
                let mass = half_width * weight * (-0.5 * z * z).exp();
                value += mass * normal_cdf(eta) / std::f64::consts::TAU.sqrt();
                let mut term = mass * (-0.5 * eta * eta).exp();
                for moment in &mut moments {
                    *moment += term;
                    term *= z;
                }
            }
            (value, moments)
        }
    }

    fn polynomial_value(coefficients: &[f64], z: f64) -> f64 {
        coefficients.iter().rev().fold(0.0, |sum, &c| sum * z + c)
    }

    /// The largest error of the rule with `order` nodes on `cell`, over what [`finite_cell_order`]
    /// promises plus the rounding of both sums: one unit roundoff of the value, and of `σᵏ·M_0` for
    /// every moment. The reference takes eight panels of the cell, each with the largest rule.
    fn error_over_promise(cell: Cell, max_degree: usize, order: usize) -> f64 {
        const PANELS: usize = 8;
        /// Rounded operations in one node term of the value beyond its accumulation: the node map (2),
        /// the cubic (6), `exp` (1), `Φ` (under 9), the two products (2), `half_width` and `√τ` (2),
        /// and the unit roundoff the rule itself may be off by (1).
        const VALUE_TERM_OPERATIONS: usize = 23;
        let [left, right] = cell.ends;
        let largest = &gl_rule(TERMINAL_GL_ORDER).certified;
        let edge = |k: usize| match k {
            PANELS => right,
            _ => left + (right - left) * k as f64 / PANELS as f64,
        };
        let mut moments = vec![0.0; max_degree + 1];
        let mut value = 0.0;
        let mut rounding = vec![0.0; max_degree + 1];
        let mut value_rounding = 0.0;
        for panel in 0..PANELS {
            let ends = [edge(panel), edge(panel + 1)];
            let part = Cell { ends, ..cell }.integrals(max_degree, largest);
            value += part.0;
            for (sum, moment) in moments.iter_mut().zip(part.1) {
                *sum += moment;
            }
            // Each term's own rounding: its sums and products, and the exponent, which magnifies the
            // rounding of the node and of the cubic.
            let half_width = 0.5 * (ends[1] - ends[0]);
            for (node, weight) in largest.nodes.iter().zip(&largest.weights) {
                let z = 0.5 * (ends[0] + ends[1]) + half_width * node;
                let eta = polynomial_value(&cell.index, z);
                let cubic = polynomial_value(&cell.index.map(f64::abs), z.abs());
                let sums = accumulation_growth(TERMINAL_GL_ORDER + VALUE_TERM_OPERATIONS + max_degree);
                let exponent = accumulation_growth(16) * (z * z + (eta.abs() + 1.0) * cubic);
                let mass = half_width * weight * (sums + exponent) * (-0.5 * z * z).exp();
                value_rounding += mass * normal_cdf(eta) / std::f64::consts::TAU.sqrt();
                let mut term = mass * (-0.5 * eta * eta).exp();
                for slot in &mut rounding {
                    *slot += term;
                    term *= z.abs();
                }
            }
        }
        let farthest = left.abs().max(right.abs());
        let nearest = 0.0_f64.clamp(left, right).abs();
        let scale = farthest.min(nearest.max(1.0));
        let (value_by_rule, by_rule) = cell.integrals(max_degree, &gl_rule(order).certified);
        // Below the normal numbers a relative promise says nothing.
        let over = |error: f64, promised: f64| error.abs() / (promised + f64::MIN_POSITIVE);
        let mut errors = vec![over(value_by_rule - value, UNIT_ROUNDOFF * value + 2.0 * value_rounding)];
        for (degree, moment) in moments.iter().enumerate() {
            let promised = UNIT_ROUNDOFF * scale.powi(degree as i32) * moments[0];
            errors.push(over(by_rule[degree] - moment, promised + 2.0 * rounding[degree]));
        }
        // `f64::max` would drop a value that isn't a number.
        errors.into_iter().fold(0.0, |worst, error| if error <= worst { worst } else { error })
    }

    /// A quintic index's rule, against eight panels of the cell with the largest rule: the probability
    /// and the first and last moments a flexible row reads.
    #[test]
    fn a_quintic_index_is_integrated_to_rounding_979() {
        const DEGREE: i32 = 24;
        const PANELS: usize = 8;
        let mut state = 0x0979_0000_0005_u64;
        let mut unit = || (gam_linalg::utils::splitmix64(&mut state) >> 11) as f64 / (1_u64 << 53) as f64;
        let mut fewer = 0;
        for _ in 0..200 {
            let mut between = |low: f64, high: f64| low + (high - low) * unit();
            let half_width = between(0.02_f64.ln(), 2.0_f64.ln()).exp();
            let center = between(-4.0, 4.0);
            let local = [4.0, 2.0, 1.0, 0.5, 0.25, 0.1].map(|bound: f64| between(-bound, bound));
            let integrals = |left: f64, right: f64, order: usize| {
                let rule = &gl_rule(order).certified;
                let mut sums = [0.0; 3];
                for (node, weight) in rule.nodes.iter().zip(&rule.weights) {
                    let z = 0.5 * (left + right) + 0.5 * (right - left) * node;
                    let eta = shifted_polynomial(local, z - center)[0];
                    let mass = 0.5 * (right - left) * weight * (-0.5 * z * z).exp();
                    let density = mass * (-0.5 * eta * eta).exp();
                    for (sum, term) in
                        sums.iter_mut().zip([mass * normal_cdf(eta), density, density * z.powi(DEGREE)])
                    {
                        *sum += term;
                    }
                }
                sums
            };
            let (left, right) = (center - half_width, center + half_width);
            let index = shifted_polynomial(local, -center);
            let order = finite_cell_order([left, right], &index, DEGREE as usize);
            if order < TERMINAL_GL_ORDER {
                fewer += 1;
            }
            let mut reference = [0.0; 3];
            for panel in 0..PANELS {
                let edge = |k: usize| left + (right - left) * k as f64 / PANELS as f64;
                let part = integrals(edge(panel), edge(panel + 1), TERMINAL_GL_ORDER);
                for (sum, term) in reference.iter_mut().zip(part) {
                    *sum += term;
                }
            }
            let nearest = 0.0_f64.clamp(left, right).abs();
            let scale = left.abs().max(right.abs()).min(nearest.max(1.0));
            let sizes = [reference[0], reference[1], reference[1] * scale.powi(DEGREE)];
            for ((got, want), size) in integrals(left, right, order).iter().zip(reference).zip(sizes) {
                // A moment far above the cell's scale is only as exact as its own sum.
                let rounding = accumulation_growth(TERMINAL_GL_ORDER + DEGREE as usize) * want;
                assert!(
                    (got - want).abs() <= 1e-11 * size + rounding.abs() + f64::MIN_POSITIVE,
                    "{got:e} against {want:e} with {order} nodes on [{left}, {right}], index {index:?}"
                );
            }
        }
        assert!(fewer >= 150, "only {fewer} of 200 cells take fewer nodes than the largest rule");
    }

    /// The node count of [`finite_cell_order`] keeps its promise on cells of every width, place and
    /// steepness a flexible row meets, and on wider and steeper ones. Half the nodes break it, so the
    /// count is not a loose one.
    #[test]
    fn finite_cell_order_keeps_its_promise_and_half_of_it_does_not_979() {
        let mut state = 0x0979_0000_0384_u64;
        let mut unit = || (gam_linalg::utils::splitmix64(&mut state) >> 11) as f64 / (1_u64 << 53) as f64;
        let mut worst = (0.0_f64, String::new());
        let mut broken_by_half = 0;
        let mut orders = Vec::new();
        for case in 0..400 {
            let max_degree = [0, 9, 16, 34][case % 4];
            let mut between = |low: f64, high: f64| low + (high - low) * unit();
            let half_width = between(0.02_f64.ln(), 4.0_f64.ln()).exp();
            let center = between(-6.0, 6.0);
            let cubic = [between(-8.0, 8.0), between(-4.0, 4.0), between(-1.0, 1.0), between(-0.5, 0.5)];
            let cell = cell_about(center, half_width, cubic);
            let order = cell.order(max_degree);
            orders.push(order);
            if order == TERMINAL_GL_ORDER {
                continue;
            }
            let ratio = error_over_promise(cell, max_degree, order);
            if !(ratio <= worst.0) {
                worst = (ratio, format!("{cell:?}, degree {max_degree}, {order} nodes"));
            }
            let half = (order / 2).next_multiple_of(NODE_STEP);
            if half < order && !(error_over_promise(cell, max_degree, half) <= 1.0) {
                broken_by_half += 1;
            }
        }
        orders.sort_unstable();
        eprintln!(
            "nodes: median {}, nine in ten at most {}, largest {}; largest error over the promise {:.3} at {}; \
             half the nodes break it on {broken_by_half} of {} cells",
            orders[orders.len() / 2],
            orders[orders.len() * 9 / 10],
            orders[orders.len() - 1],
            worst.0,
            worst.1,
            orders.len()
        );
        assert!(worst.0 <= 1.0, "error over the promise {} at {}", worst.0, worst.1);
        assert!(4 * broken_by_half >= orders.len(), "half the nodes break only {broken_by_half} cells");
    }

    /// A flexible row integrates some twenty cells of about one knot spacing, several times for each of
    /// its two times. They must stay cheap: a fixed rule of 384 nodes was most of a fit (#979).
    #[test]
    fn a_cell_of_one_knot_spacing_takes_few_nodes_979() {
        for center in [-2.5, -1.0, 0.0, 0.4, 1.5, 3.0] {
            for slope in [-1.5, 0.3, 1.0] {
                let cell = cell_about(center, 0.25, [slope * center, slope, 0.1, -0.05]);
                let orders = [9, 16].map(|degree| cell.order(degree));
                assert!(orders[0] <= 14 && orders[1] <= 16, "{orders:?} nodes for {cell:?}");
            }
        }
    }
}
