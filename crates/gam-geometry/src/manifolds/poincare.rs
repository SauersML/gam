//! Hyperbolic geometry in the Poincaré ball model.
//!
//! Inside this disc there is *room to spare*: volume grows exponentially with
//! radius, so a tree's worth of children fits near the rim with distances
//! barely distorted. That is exactly why hyperbolic embeddings flatter
//! hierarchies — the boundary is infinitely far away even though it looks a
//! finger's width off. Mind the rim: every point with `k |y|² → 1` is racing
//! off to infinity, which is why we project strictly *inside* the ball and
//! never let a coordinate touch the edge.
//!
//! This module holds Möbius addition, geodesic distance, ball projection, and the
//! exponential and logarithm maps, one point or one batch at a time.
//!
//! Conventions
//! -----------
//! * Curvature `c < 0` is the *sectional curvature*. We write `k = -c > 0`
//!   throughout. The Poincaré ball is `B = { y in R^d : k |y|^2 < 1 }`, i.e.
//!   the open ball of radius `1/sqrt(k)`.
//! * For `c = -1` (the default exposed to Python) the ball is the open
//!   Euclidean unit ball and all formulas collapse to the textbook
//!   `1 - |y|^2` form.
//!
//! Numerical safeguards (artanh clamping, ball projection epsilon) are applied
//! inside these primitives, so callers do not repeat them.
//!
//! References
//! ----------
//! * Nickel, Kiela. *Poincaré Embeddings for Learning Hierarchical
//!   Representations.* NeurIPS 2017. arXiv:1705.08039.
//! * Ganea, Bécigneul, Hofmann. *Hyperbolic Neural Networks.* NeurIPS 2018.
//!   arXiv:1805.09112.
//! * Hyperbolic-Mamba, arXiv:2505.18973 (2025).

use ndarray::{Array1, Array2, Array3, ArrayView1, ArrayView2};

use crate::manifold::{GeometryError, GeometryResult};

/// Numerical floor for denominators that vanish only when a point sits on
/// the ball boundary. Anything inside the ball satisfies
/// `1 - k |y|^2 >= BOUNDARY_EPS` after [`project_into_ball`].
pub(crate) const BOUNDARY_EPS: f64 = 1.0e-5;

/// Poincaré exp radial coefficient `tanh(s)/s` with the open-ball boundary
/// clamp baked in. Because `sqrt(k)|exp_0(v)| = tanh(s)`, clamping `tanh(s)`
/// to `1 - BOUNDARY_EPS` makes the output norm exactly `max_norm`, i.e.
/// strictly interior and consistent with [`project_into_ball`]. Callers must
/// guard `s > 0` before calling (a zero tangent short-circuits to the
/// identity), so no divide-by-zero is introduced.
fn exp_coeff(s: f64) -> f64 {
    (s.tanh().min(1.0 - BOUNDARY_EPS)) / s
}

fn require_negative_curvature(curvature: f64) -> GeometryResult<f64> {
    if !(curvature < 0.0) || !curvature.is_finite() {
        return Err(GeometryError::InvalidPoint(
            "Poincaré curvature must be a finite c < 0",
        ));
    }
    Ok((-curvature).sqrt())
}

fn check_same_len(a: ArrayView1<'_, f64>, b: ArrayView1<'_, f64>) -> GeometryResult<()> {
    if a.len() != b.len() {
        return Err(GeometryError::DimensionMismatch {
            context: "Poincaré vector",
            expected: a.len(),
            got: b.len(),
        });
    }
    if a.is_empty() {
        return Err(GeometryError::InvalidPoint(
            "Poincaré vector must have at least one component",
        ));
    }
    Ok(())
}

fn dot(a: ArrayView1<'_, f64>, b: ArrayView1<'_, f64>) -> f64 {
    let mut acc = 0.0;
    for i in 0..a.len() {
        acc += a[i] * b[i];
    }
    acc
}

/// Reject points that are not in the open Poincaré ball `{x : √k·|x| < 1}`.
///
/// The closed forms below (`distance`, `mobius_add`, `log_origin`) are only
/// defined on the open ball; for a point outside it the denominators
/// `1 + c|x|²` go non-positive and the closed forms would turn an
/// off-manifold input into a finite but meaningless number. Callers that
/// genuinely need to accept arbitrary coordinates must
/// [`project_into_ball`] first. Tangent maps
/// such as [`exp_origin`] take an unbounded tangent vector, not a ball point,
/// and so must NOT use this check.
fn require_in_ball(point: ArrayView1<'_, f64>, sqrt_negc: f64) -> GeometryResult<()> {
    let mut norm_sq = 0.0_f64;
    for v in point.iter() {
        if !v.is_finite() {
            return Err(GeometryError::InvalidPoint(
                "Poincaré point contains NaN or infinity",
            ));
        }
        norm_sq += v * v;
    }
    if sqrt_negc * norm_sq.sqrt() >= 1.0 {
        return Err(GeometryError::InvalidPoint(
            "Poincaré point lies outside the open ball (√k·|x| ≥ 1)",
        ));
    }
    Ok(())
}

/// Project a point into the open ball so `sqrt(k) |y| <= 1 - BOUNDARY_EPS`.
///
/// Returns `y` unchanged when it is already strictly inside; otherwise it is
/// rescaled along the radial direction. The output is always finite and never
/// NaN — which requires rejecting a non-finite *input* up front, since a NaN or
/// infinite coordinate cannot be radially rescaled into the ball (a `NaN` norm
/// fails the `is_finite` guard and would otherwise pass straight through).
pub fn project_into_ball(
    point: ArrayView1<'_, f64>,
    curvature: f64,
) -> GeometryResult<Array1<f64>> {
    let sqrt_negc = require_negative_curvature(curvature)?;
    if !point.iter().all(|v| v.is_finite()) {
        return Err(GeometryError::InvalidPoint(
            "Poincaré projection input contains NaN or infinity",
        ));
    }
    let mut out = point.to_owned();
    let norm = out.iter().map(|v| v * v).sum::<f64>().sqrt();
    let max_norm = (1.0 - BOUNDARY_EPS) / sqrt_negc;
    if norm > max_norm {
        let scale = max_norm / norm;
        for v in out.iter_mut() {
            *v *= scale;
        }
    }
    Ok(out)
}

/// Möbius addition `u ⊕_c v` on the Poincaré ball for curvature `c < 0`.
///
/// With `k = -c`, this evaluates the closed-form
///
/// ```text
/// (1 + 2 k <u,v> + k |v|^2) u + (1 - k |u|^2) v
/// -----------------------------------------------
///     1 + 2 k <u,v> + k^2 |u|^2 |v|^2
/// ```
///
/// (Ganea et al. 2018 with their `c > 0` mapped to our `k = -c`).
pub fn mobius_add(
    u: ArrayView1<'_, f64>,
    v: ArrayView1<'_, f64>,
    curvature: f64,
) -> GeometryResult<Array1<f64>> {
    check_same_len(u, v)?;
    let sqrt_negc = require_negative_curvature(curvature)?;
    require_in_ball(u, sqrt_negc)?;
    require_in_ball(v, sqrt_negc)?;
    let k = -curvature;
    let uv = dot(u, v);
    let uu = dot(u, u);
    let vv = dot(v, v);
    let coeff_u = 1.0 + 2.0 * k * uv + k * vv;
    let coeff_v = 1.0 - k * uu;
    // For in-ball `u`, `v` the denominator is at least `(1 − k|u||v|)² > 0`; it reaches
    // zero only inside the rounding band of its three inner products, product and sums.
    let denom = 1.0 + 2.0 * k * uv + k * k * uu * vv;
    let denom_band = gam_linalg::roundoff::accumulation_band(
        2 * u.len() + 3,
        1.0 + (2.0 * k * uv).abs() + k * k * uu * vv,
    );
    if denom <= denom_band {
        return Err(GeometryError::Singular(
            "Poincaré Möbius addition with its denominator inside its rounding band",
        ));
    }
    let mut out = Array1::<f64>::zeros(u.len());
    for i in 0..u.len() {
        out[i] = (coeff_u * u[i] + coeff_v * v[i]) / denom;
    }
    Ok(out)
}

/// Poincaré-ball geodesic distance `d_c(a, b)` for `c < 0`.
///
/// Uses the standard closed form
///
/// ```text
/// d_c(a, b) = (1/sqrt(-c)) * arccosh(
///                 1 + 2(-c) |a-b|^2
///                 / ((1 + c|a|^2)(1 + c|b|^2))
///             ).
/// ```
pub fn poincare_distance(
    a: ArrayView1<'_, f64>,
    b: ArrayView1<'_, f64>,
    curvature: f64,
) -> GeometryResult<f64> {
    check_same_len(a, b)?;
    let sqrt_negc = require_negative_curvature(curvature)?;
    require_in_ball(a, sqrt_negc)?;
    require_in_ball(b, sqrt_negc)?;
    let mut diff_sq = 0.0;
    let mut a_sq = 0.0;
    let mut b_sq = 0.0;
    for i in 0..a.len() {
        let d = a[i] - b[i];
        diff_sq += d * d;
        a_sq += a[i] * a[i];
        b_sq += b[i] * b[i];
    }
    let denom_a = 1.0 + curvature * a_sq;
    let denom_b = 1.0 + curvature * b_sq;
    // An in-ball point has `1 + c|x|² > 0`. Inside the rounding band of its `d`-term
    // `|x|²`, the product and the sum it is on the boundary to precision.
    let rounding = gam_linalg::roundoff::accumulation_growth(a.len() + 2);
    if denom_a <= rounding * (1.0 - curvature * a_sq)
        || denom_b <= rounding * (1.0 - curvature * b_sq)
    {
        return Err(GeometryError::InvalidPoint(
            "Poincaré point on the ball boundary to precision",
        ));
    }
    // Geodesic distance via the cosh half-angle identity
    //   arccosh(1 + 2δ) = 2·arcsinh(√δ),
    //   δ = (-c)|a-b|² / ((1 + c|a|²)(1 + c|b|²)).
    // The textbook `arccosh(1 + 2δ)` form cancels catastrophically for nearby
    // points: `1 + 2δ` rounds away everything in δ below ~1e-16 relative to 1,
    // and since arccosh(1+2δ) ≈ 2√δ at the branch point, a relative argument
    // perturbation ~eps/(2δ) becomes a ~eps/δ ~ eps/sep² error in the distance
    // (≈4% at sep=1e-8). Forming √δ straight from |a-b|² and applying arcsinh
    // (which does not cancel for small argument) keeps full relative accuracy.
    // δ ≥ 0 always (−c>0, |a-b|²≥0, denoms>0); arcsinh(0)=0 still gives exact
    // zero for identical points, so the self-distance contract is preserved
    // without any near-1 clamp.
    let delta = (-curvature) * diff_sq / (denom_a * denom_b);
    Ok(2.0 * delta.max(0.0).sqrt().asinh() / sqrt_negc)
}

/// Poincaré logarithm at the origin: `log_0(y) = artanh(sqrt(k)|y|) / (sqrt(k)|y|) * y`.
pub fn log_origin(y: ArrayView1<'_, f64>, curvature: f64) -> GeometryResult<Array1<f64>> {
    let sqrt_negc = require_negative_curvature(curvature)?;
    require_in_ball(y, sqrt_negc)?;
    let mut out = y.to_owned();
    let norm = y.iter().map(|v| v * v).sum::<f64>().sqrt();
    if sqrt_negc * norm == 0.0 {
        // log_0(0) = 0 in the tangent space; preserve the input shape. Any
        // positive `√k|y|` takes `artanh(t)/t`, which is 1 to rounding at small t.
        return Ok(out);
    }
    // `require_in_ball` refused `√k·|y| ≥ 1` computed from the same sum in the
    // same order, so `arg < 1` and `artanh(arg)` is finite on the whole open
    // ball. No clamp: shortening `arg` would return a tangent whose length is
    // not the distance `poincare_distance` reports for the same point.
    let arg = sqrt_negc * norm;
    let coeff = arg.atanh() / arg;
    for v in out.iter_mut() {
        *v *= coeff;
    }
    Ok(out)
}

/// Poincaré exponential at the origin: `exp_0(v) = tanh(sqrt(k)|v|) / (sqrt(k)|v|) * v`.
pub fn exp_origin(v: ArrayView1<'_, f64>, curvature: f64) -> GeometryResult<Array1<f64>> {
    let sqrt_negc = require_negative_curvature(curvature)?;
    let mut out = v.to_owned();
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    let s = sqrt_negc * norm;
    if s == 0.0 {
        return Ok(out);
    }
    let coeff = exp_coeff(s);
    for x in out.iter_mut() {
        *x *= coeff;
    }
    Ok(out)
}

/// Conformal factor `lambda_p = 2 / (1 + curvature * |p|^2)` of the Poincaré
/// ball at base point `p` (curvature `< 0`, so the denominator is `1 - |c||p|^2`).
///
/// The metric is the closed-form diagonal `g_p = lambda_p^2 I`; this is the
/// single source of truth for that factor across all front-ends.
pub fn conformal_factor(p: ArrayView1<'_, f64>, curvature: f64) -> GeometryResult<f64> {
    let sqrt_negc = require_negative_curvature(curvature)?;
    require_in_ball(p, sqrt_negc)?;
    let sq = p.iter().map(|x| x * x).sum::<f64>();
    Ok(2.0 / (1.0 + curvature * sq))
}

/// Poincaré exponential map at an arbitrary base point `p`:
/// `exp_p(v) = p ⊕ exp_0(0.5 * lambda_p * v)`.
///
/// This is the single source of truth for the gyrovector composition of the
/// conformal factor with the origin-anchored map; front-ends (CLI, library,
/// `gamfit`) must call it rather than recomposing `lambda_p` themselves.
pub fn exp_map(
    p: ArrayView1<'_, f64>,
    v: ArrayView1<'_, f64>,
    curvature: f64,
) -> GeometryResult<Array1<f64>> {
    check_same_len(p, v)?;
    let lam = conformal_factor(p, curvature)?;
    let scaled = v.mapv(|x| 0.5 * lam * x);
    let exp0 = exp_origin(scaled.view(), curvature)?;
    mobius_add(p, exp0.view(), curvature)
}

/// Poincaré logarithm map at an arbitrary base point `p`:
/// `log_p(q) = (2 / lambda_p) * log_0((-p) ⊕ q)`.
///
/// Inverse of [`exp_map`] and the single source of truth for the base-point
/// logarithm; front-ends must call it rather than recomposing `lambda_p`.
pub fn log_map(
    p: ArrayView1<'_, f64>,
    q: ArrayView1<'_, f64>,
    curvature: f64,
) -> GeometryResult<Array1<f64>> {
    check_same_len(p, q)?;
    let lam = conformal_factor(p, curvature)?;
    let neg_p = p.mapv(|x| -x);
    let shifted = mobius_add(neg_p.view(), q, curvature)?;
    let log0 = log_origin(shifted.view(), curvature)?;
    Ok(log0.mapv(|x| (2.0 / lam) * x))
}

fn require_batch_width(
    values: ArrayView2<'_, f64>,
    expected_dim: usize,
    context: &'static str,
) -> GeometryResult<()> {
    if expected_dim == 0 {
        return Err(GeometryError::InvalidPoint(
            "Poincaré batch dimension must be at least one",
        ));
    }
    if values.ncols() != expected_dim {
        return Err(GeometryError::DimensionMismatch {
            context,
            expected: expected_dim,
            got: values.ncols(),
        });
    }
    Ok(())
}

fn require_same_batch_shape(
    left: ArrayView2<'_, f64>,
    right: ArrayView2<'_, f64>,
    expected_dim: usize,
    context: &'static str,
) -> GeometryResult<()> {
    require_batch_width(left, expected_dim, context)?;
    require_batch_width(right, expected_dim, context)?;
    if left.nrows() != right.nrows() {
        return Err(GeometryError::DimensionMismatch {
            context,
            expected: left.nrows(),
            got: right.nrows(),
        });
    }
    Ok(())
}

/// Batched Poincaré exponential map.  Each output row is exactly
/// `exp_map(points.row(i), tangents.row(i), curvature)`, with descriptor width
/// and row alignment validated once at the core boundary.
pub fn exp_map_batch(
    points: ArrayView2<'_, f64>,
    tangents: ArrayView2<'_, f64>,
    expected_dim: usize,
    curvature: f64,
) -> GeometryResult<Array2<f64>> {
    require_same_batch_shape(
        points,
        tangents,
        expected_dim,
        "Poincaré batched exponential",
    )?;
    let mut out = Array2::zeros(points.raw_dim());
    for row in 0..points.nrows() {
        let value = exp_map(points.row(row), tangents.row(row), curvature)?;
        out.row_mut(row).assign(&value);
    }
    Ok(out)
}

/// Batched Poincaré logarithm map, paired row-for-row.
pub fn log_map_batch(
    points: ArrayView2<'_, f64>,
    targets: ArrayView2<'_, f64>,
    expected_dim: usize,
    curvature: f64,
) -> GeometryResult<Array2<f64>> {
    require_same_batch_shape(points, targets, expected_dim, "Poincaré batched logarithm")?;
    let mut out = Array2::zeros(points.raw_dim());
    for row in 0..points.nrows() {
        let value = log_map(points.row(row), targets.row(row), curvature)?;
        out.row_mut(row).assign(&value);
    }
    Ok(out)
}

/// Batched paired geodesic distances, one scalar per aligned row.
pub fn distance_batch(
    left: ArrayView2<'_, f64>,
    right: ArrayView2<'_, f64>,
    expected_dim: usize,
    curvature: f64,
) -> GeometryResult<Array1<f64>> {
    require_same_batch_shape(left, right, expected_dim, "Poincaré batched distance")?;
    let mut out = Array1::zeros(left.nrows());
    for row in 0..left.nrows() {
        out[row] = poincare_distance(left.row(row), right.row(row), curvature)?;
    }
    Ok(out)
}

/// Project every row into the open Poincaré ball in one core call.
pub fn project_into_ball_batch(
    points: ArrayView2<'_, f64>,
    expected_dim: usize,
    curvature: f64,
) -> GeometryResult<Array2<f64>> {
    require_batch_width(points, expected_dim, "Poincaré batched ball projection")?;
    let mut out = Array2::zeros(points.raw_dim());
    for row in 0..points.nrows() {
        let value = project_into_ball(points.row(row), curvature)?;
        out.row_mut(row).assign(&value);
    }
    Ok(out)
}

/// Batched conformal metric tensors, shape `(n, dim, dim)`.  Metric assembly
/// lives here with the validated conformal factor; front-ends never reconstruct
/// `lambda² I` themselves.
pub fn metric_tensor_batch(
    points: ArrayView2<'_, f64>,
    expected_dim: usize,
    curvature: f64,
) -> GeometryResult<Array3<f64>> {
    require_batch_width(points, expected_dim, "Poincaré batched metric")?;
    let mut out = Array3::zeros((points.nrows(), expected_dim, expected_dim));
    for row in 0..points.nrows() {
        let lambda = conformal_factor(points.row(row), curvature)?;
        let diagonal = lambda * lambda;
        for axis in 0..expected_dim {
            out[[row, axis, axis]] = diagonal;
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    const TOL: f64 = 1.0e-10;

    #[test]
    fn distance_self_is_zero() {
        let a = array![0.1, -0.2, 0.05];
        let d = poincare_distance(a.view(), a.view(), -1.0).expect("distance");
        assert_eq!(d, 0.0, "self-distance must be exactly 0.0, got {d:e}");
    }

    #[test]
    fn mobius_add_zero_is_identity_on_either_side() {
        let v = array![0.2, -0.1, 0.05];
        let zero = Array1::<f64>::zeros(3);
        let left = mobius_add(zero.view(), v.view(), -1.0).expect("0+v");
        let right = mobius_add(v.view(), zero.view(), -1.0).expect("v+0");
        for i in 0..3 {
            assert!((left[i] - v[i]).abs() < TOL, "left mismatch at {i}");
            assert!((right[i] - v[i]).abs() < TOL, "right mismatch at {i}");
        }
    }

    #[test]
    fn distance_matches_textbook_formula_unit_curvature() {
        let a = array![0.3_f64, 0.1];
        let b = array![-0.2_f64, 0.4];
        let diff_sq: f64 = (0..2).map(|i| (a[i] - b[i]).powi(2)).sum();
        let a_sq: f64 = a.iter().map(|v| v * v).sum();
        let b_sq: f64 = b.iter().map(|v| v * v).sum();
        let expected = (1.0 + 2.0 * diff_sq / ((1.0 - a_sq) * (1.0 - b_sq))).acosh();
        let got = poincare_distance(a.view(), b.view(), -1.0).expect("distance");
        assert!(
            (got - expected).abs() < 1.0e-12,
            "got {got}, expected {expected}"
        );
    }

    /// A point inside the ball but within `BOUNDARY_EPS` of its rim is a
    /// valid point: its logarithm's length must be half its distance from the
    /// origin, as it is everywhere else, not `artanh(1 − BOUNDARY_EPS)`.
    #[test]
    fn log_origin_is_exact_between_the_projection_radius_and_the_rim() {
        for &(curvature, gap) in &[(-1.0, 1.0e-8), (-1.0, 1.0e-12), (-2.5, 1.0e-9)] {
            let sqrt_k = f64::sqrt(-curvature);
            let radius = (1.0 - gap) / sqrt_k;
            let y = array![0.6 * radius, -0.8 * radius];
            let v = log_origin(y.view(), curvature).expect("an in-ball point has a logarithm");
            let tangent_norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            let origin = Array1::<f64>::zeros(2);
            let distance = poincare_distance(origin.view(), y.view(), curvature).expect("distance");
            // `d(0, y) = 2|log_0(y)|`. Both sides read `√k|y|` to a few ulps,
            // and `2·artanh` turns a move `δs` into `2δs/(1 − s²) ≈ δs/gap`,
            // so each carries an absolute error of a few `ε/(gap·√k)`.
            let band = 32.0 * f64::EPSILON / (gap * sqrt_k);
            assert!(
                (distance - 2.0 * tangent_norm).abs() <= band,
                "c={curvature}, gap={gap}: d={distance}, 2|log|={}",
                2.0 * tangent_norm
            );
            assert!(
                sqrt_k * tangent_norm > (1.0 - BOUNDARY_EPS).atanh() + 1.0,
                "the logarithm was shortened to the projection radius: {tangent_norm}"
            );
        }
    }

    #[test]
    fn log_exp_origin_round_trips() {
        let y = array![0.2, -0.15, 0.05, 0.1];
        let v = log_origin(y.view(), -1.0).expect("log");
        let back = exp_origin(v.view(), -1.0).expect("exp");
        for i in 0..4 {
            assert!(
                (back[i] - y[i]).abs() < 1.0e-12,
                "round trip mismatch at {i}: {} vs {}",
                back[i],
                y[i]
            );
        }
    }

    #[test]
    fn project_into_ball_clamps_near_boundary() {
        let raw = array![0.999, 0.0];
        let proj = project_into_ball(raw.view(), -1.0).expect("project");
        let norm = (proj[0] * proj[0] + proj[1] * proj[1]).sqrt();
        assert!(norm < 1.0, "norm {} should be inside ball", norm);
        assert!(norm <= 1.0 - BOUNDARY_EPS + 1e-12);
    }

    #[test]
    fn exp_origin_large_tangent_stays_strictly_interior() {
        // Regression for #354: a large tangent must not saturate ONTO the ball
        // boundary. `tanh(s)` rounds to exactly 1.0 for s ≳ 19, so the
        // unclamped map would land |x| == 1; the clamp keeps it interior.
        for curvature in [-1.0_f64, -0.25, -4.0] {
            let sqrt_negc = (-curvature).sqrt();
            let max_norm = (1.0 - BOUNDARY_EPS) / sqrt_negc;
            let v = array![1.0e3, -5.0e2, 2.0e2, 7.0e1];
            let x = exp_origin(v.view(), curvature).expect("exp");
            assert!(x.iter().all(|q| q.is_finite()), "exp must be finite: {x:?}");
            let norm = x.iter().map(|q| q * q).sum::<f64>().sqrt();
            assert!(
                sqrt_negc * norm <= 1.0 - BOUNDARY_EPS + 1.0e-12,
                "exp must stay strictly interior (curvature {curvature}): \
                 sqrt(k)|x| = {}",
                sqrt_negc * norm
            );
            assert!(
                (norm - max_norm).abs() < 1.0e-9,
                "saturated exp must sit at max_norm {max_norm}, got {norm}"
            );
            // log/distance must remain finite for the clamped point.
            let origin = Array1::<f64>::zeros(x.len());
            let dist = poincare_distance(origin.view(), x.view(), curvature).expect("dist");
            assert!(dist.is_finite(), "distance must be finite, got {dist}");
        }
    }

    #[test]
    fn exp_origin_is_radial_isometry_in_riemannian_metric() {
        // The origin exp map is a radial isometry w.r.t. the RIEMANNIAN metric,
        // not the bare Euclidean tangent norm. With the conformal factor
        // λ_x = 2/(1 - k|x|²), the tangent norm at the origin is λ_0·|v| = 2|v|
        // (λ_0 = 2 since |0| = 0), and the geodesic distance to exp_0(v) equals
        // that Riemannian norm:
        //
        //     |y| = tanh(s), δ = k|y|²/(1-k|y|²) = sinh²(s), s = √k·|v|
        //     d_c(0, y) = 2·asinh(√δ)/√k = 2s/√k = 2|v|.
        //
        // This pins exp_origin, poincare_distance and the metric together
        // against the independently-known scalar 2|v|. The factor of 2 is the
        // standard Poincaré-ball convention `acosh(1 + 2δ)` (matches geomstats'
        // `PoincareBallMetric.dist` and `distance_matches_textbook_formula_*`);
        // a missing/extra √k or a tanh/atanh swap (errors of order 0.1–1) trips
        // this bound.
        for &curvature in &[-1.0_f64, -0.25, -4.0] {
            let sqrt_k = (-curvature).sqrt();
            for &target_norm in &[1.0e-6_f64, 1.0e-3, 1.0e-2, 0.1, 0.5, 0.9] {
                // A fixed direction scaled to the prescribed Euclidean norm.
                let raw = array![0.3_f64, -0.5, 0.7, 0.2];
                let raw_norm = raw.iter().map(|x| x * x).sum::<f64>().sqrt();
                let v: Array1<f64> = raw.mapv(|x| x * target_norm / raw_norm);
                let vnorm = v.iter().map(|x| x * x).sum::<f64>().sqrt();

                let y = exp_origin(v.view(), curvature).expect("exp");
                let origin = Array1::<f64>::zeros(v.len());
                let d = poincare_distance(origin.view(), y.view(), curvature).expect("dist");
                // Riemannian isometry: d_c(0, exp_0(v)) == λ_0·|v| == 2|v|.
                assert!(
                    (d - 2.0 * vnorm).abs() < 1.0e-12,
                    "radial isometry d_c(0,exp(v))==2|v| broke (c={curvature}, |v|={vnorm}): \
                     d={d}, 2|v|={}",
                    2.0 * vnorm
                );

                // Internal consistency cross-check: |y| == tanh(√k|v|)/√k.
                let ynorm = y.iter().map(|x| x * x).sum::<f64>().sqrt();
                let expected_ynorm = (sqrt_k * vnorm).tanh() / sqrt_k;
                assert!(
                    (ynorm - expected_ynorm).abs() < 1.0e-13,
                    "exp norm |y| must be tanh(√k|v|)/√k (c={curvature}): \
                     |y|={ynorm}, expected={expected_ynorm}"
                );

                // Round-trip log_0(exp_0(v)) == v to f64 precision.
                let back = log_origin(y.view(), curvature).expect("log");
                for i in 0..v.len() {
                    assert!(
                        (back[i] - v[i]).abs() < 1.0e-12,
                        "log∘exp round-trip broke at {i} (c={curvature}): {} vs {}",
                        back[i],
                        v[i]
                    );
                }
            }
        }
    }

    #[test]
    fn batched_primitives_match_scalar_core_row_for_row() {
        let points = array![[0.0, 0.0], [0.1, -0.2], [-0.15, 0.05]];
        let tangents = array![[0.2, 0.1], [-0.05, 0.08], [0.03, -0.07]];
        let curvature = -1.0;
        let exp = exp_map_batch(points.view(), tangents.view(), 2, curvature).unwrap();
        let log = log_map_batch(points.view(), exp.view(), 2, curvature).unwrap();
        let distance = distance_batch(points.view(), exp.view(), 2, curvature).unwrap();
        let projected = project_into_ball_batch(points.view(), 2, curvature).unwrap();
        let metric = metric_tensor_batch(points.view(), 2, curvature).unwrap();

        for row in 0..points.nrows() {
            let scalar_exp = exp_map(points.row(row), tangents.row(row), curvature).unwrap();
            let scalar_log = log_map(points.row(row), exp.row(row), curvature).unwrap();
            let scalar_distance =
                poincare_distance(points.row(row), exp.row(row), curvature).unwrap();
            let scalar_project = project_into_ball(points.row(row), curvature).unwrap();
            let lambda = conformal_factor(points.row(row), curvature).unwrap();
            assert_eq!(exp.row(row), scalar_exp.view());
            assert_eq!(log.row(row), scalar_log.view());
            assert_eq!(distance[row], scalar_distance);
            assert_eq!(projected.row(row), scalar_project.view());
            for i in 0..2 {
                for j in 0..2 {
                    assert_eq!(
                        metric[[row, i, j]],
                        if i == j { lambda * lambda } else { 0.0 }
                    );
                }
            }
        }
    }

    #[test]
    fn batched_primitives_enforce_descriptor_width_and_row_alignment() {
        let two_rows = array![[0.0, 0.0], [0.1, 0.2]];
        let one_row = array![[0.0, 0.0]];
        assert!(exp_map_batch(two_rows.view(), one_row.view(), 2, -1.0).is_err());
        assert!(distance_batch(two_rows.view(), two_rows.view(), 3, -1.0).is_err());
        assert!(metric_tensor_batch(two_rows.view(), 0, -1.0).is_err());
    }

    #[test]
    fn conformal_factor_rejects_nonfinite_and_out_of_ball_points() {
        assert!(conformal_factor(array![f64::NAN, 0.0].view(), -1.0).is_err());
        assert!(conformal_factor(array![1.0, 0.0].view(), -1.0).is_err());
        assert!(conformal_factor(array![2.0, 0.0].view(), -1.0).is_err());
    }

    #[test]
    fn rejects_nonnegative_curvature() {
        let v = array![0.1, 0.2];
        assert!(log_origin(v.view(), 0.0).is_err());
        assert!(log_origin(v.view(), 0.5).is_err());
        assert!(mobius_add(v.view(), v.view(), 0.0).is_err());
    }

    // ---- Mobius gyrogroup laws and numerical regressions ----
    //
    // G1 is covered above by `mobius_add_zero_is_identity_on_either_side`.
    // This block covers G2-G6, selected derived gyration laws, a
    // nonassociativity witness, closure, and curvature homothety/flat-limit
    // regressions. These are fixed deterministic cases, not an exhaustive
    // property-based audit over dimensions, curvatures, or the ball boundary.

    /// Compute the Möbius gyration `gyr[u,v]w = -(u⊕v) ⊕ (u ⊕ (v ⊕ w))`.
    ///
    /// This is the gyroautomorphism that compensates for the associativity defect
    /// and is the defining operation of a gyrogroup.
    fn gyr(
        u: ArrayView1<'_, f64>,
        v: ArrayView1<'_, f64>,
        w: ArrayView1<'_, f64>,
        curvature: f64,
    ) -> Array1<f64> {
        let uv = mobius_add(u, v, curvature).expect("u⊕v");
        let vw = mobius_add(v, w, curvature).expect("v⊕w");
        let u_vw = mobius_add(u, vw.view(), curvature).expect("u⊕(v⊕w)");
        let neg_uv = uv.mapv(|x| -x);
        mobius_add(neg_uv.view(), u_vw.view(), curvature).expect("gyr")
    }

    #[test]
    fn mobius_add_inverse_cancels_to_origin() {
        // Both left and right inverse: a ⊕ (-a) = 0 AND (-a) ⊕ a = 0.
        // G2 is the left-inverse law; the right-inverse law is a derived gyrogroup identity.
        let pts = [
            array![0.3, -0.1, 0.05],
            array![0.5, 0.2, -0.3],
            array![-0.15, 0.4, 0.1],
        ];
        for a in &pts {
            let neg_a = a.mapv(|x| -x);
            let right = mobius_add(a.view(), neg_a.view(), -1.0).expect("a ⊕ (-a)");
            let left = mobius_add(neg_a.view(), a.view(), -1.0).expect("(-a) ⊕ a");
            for i in 0..a.len() {
                assert!(right[i].abs() < 1.0e-14, "a ⊕ (-a) = {right:?}, expected zero");
                assert!(left[i].abs() < 1.0e-14, "(-a) ⊕ a = {left:?}, expected zero");
            }
        }
    }

    #[test]
    fn mobius_add_satisfies_left_gyroassociative_law() {
        // a ⊕ (b ⊕ c) = (a ⊕ b) ⊕ gyr[a,b](c) — the fundamental gyrogroup identity.
        let a = array![0.3, -0.1, 0.05];
        let b = array![0.15, 0.2, -0.1];
        let c = array![0.1, -0.05, 0.2];
        let left = {
            let bc = mobius_add(b.view(), c.view(), -1.0).expect("b⊕c");
            mobius_add(a.view(), bc.view(), -1.0).expect("a⊕(b⊕c)")
        };
        let right = {
            let ab = mobius_add(a.view(), b.view(), -1.0).expect("a⊕b");
            let gyr_c = gyr(a.view(), b.view(), c.view(), -1.0);
            mobius_add(ab.view(), gyr_c.view(), -1.0).expect("(a⊕b)⊕gyr[a,b]c")
        };
        for i in 0..a.len() {
            assert!(
                (left[i] - right[i]).abs() < 1.0e-12,
                "gyrogroup identity failed at {i}: {left:?} vs {right:?}"
            );
        }
    }

    #[test]
    fn gyration_is_automorphism_of_addition() {
        // gyr[a,b](x ⊕ y) = gyr[a,b](x) ⊕ gyr[a,b](y)
        // — the gyration is an automorphism of the gyrogroup operation.
        // This is axiom G4: every gyration is a bijection that preserves ⊕.
        let a = array![0.3, -0.1, 0.05];
        let b = array![0.15, 0.2, -0.1];
        let x = array![0.1, -0.05, 0.2];
        let y = array![0.08, 0.12, -0.03];

        let xy = mobius_add(x.view(), y.view(), -1.0).expect("x⊕y");
        let gyr_xy = gyr(a.view(), b.view(), xy.view(), -1.0);
        let gyr_x = gyr(a.view(), b.view(), x.view(), -1.0);
        let gyr_y = gyr(a.view(), b.view(), y.view(), -1.0);
        let gyr_x_plus_gyr_y = mobius_add(gyr_x.view(), gyr_y.view(), -1.0).expect("gyr_x⊕gyr_y");

        for i in 0..gyr_xy.len() {
            assert!(
                (gyr_xy[i] - gyr_x_plus_gyr_y[i]).abs() < 1.0e-11,
                "gyration automorphism failed at {i}: \
                 gyr(x⊕y)={gyr_xy:?}, gyr(x)⊕gyr(y)={gyr_x_plus_gyr_y:?}"
            );
        }
    }

    #[test]
    fn gyration_left_loop_property() {
        // gyr[a⊕b, b] = gyr[a, b] — the left loop property (axiom G5).
        // The gyration of a composed sum with its second argument
        // collapses to the original gyration.
        let a = array![0.3, -0.1, 0.05];
        let b = array![0.15, 0.2, -0.1];
        let w = array![0.1, -0.05, 0.2];

        let ab = mobius_add(a.view(), b.view(), -1.0).expect("a⊕b");
        let gyr_ab_b = gyr(ab.view(), b.view(), w.view(), -1.0);
        let gyr_a_b = gyr(a.view(), b.view(), w.view(), -1.0);

        for i in 0..w.len() {
            assert!(
                (gyr_ab_b[i] - gyr_a_b[i]).abs() < 1.0e-11,
                "left loop property failed at {i}: \
                 gyr[a⊕b,b](w)={gyr_ab_b:?}, gyr[a,b](w)={gyr_a_b:?}"
            );
        }
    }

    #[test]
    fn mobius_add_is_gyrocommutative() {
        // a ⊕ b = gyr[a,b](b ⊕ a) — the gyrocommutative law.
        // Möbius addition is NOT commutative, but the gyration exactly
        // relates the two orderings (Ungar §2.2).
        let a = array![0.3, -0.1, 0.05];
        let b = array![0.15, 0.2, -0.1];
        let ab = mobius_add(a.view(), b.view(), -1.0).expect("a⊕b");
        let ba = mobius_add(b.view(), a.view(), -1.0).expect("b⊕a");
        let gyr_ba = gyr(a.view(), b.view(), ba.view(), -1.0);
        for i in 0..a.len() {
            assert!(
                (ab[i] - gyr_ba[i]).abs() < 1.0e-12,
                "gyrocommutative law failed at {i}: a⊕b={ab:?}, gyr[a,b](b⊕a)={gyr_ba:?}"
            );
        }
    }

    #[test]
    fn mobius_add_left_cancellation_law() {
        let a = array![0.3, -0.1, 0.05];
        let b = array![0.15, 0.2, -0.1];
        let ab = mobius_add(a.view(), b.view(), -1.0).expect("a⊕b");
        let neg_a = a.mapv(|x| -x);
        let recovered = mobius_add(neg_a.view(), ab.view(), -1.0).expect("(-a)⊕(a⊕b)");
        for i in 0..b.len() {
            assert!(
                (recovered[i] - b[i]).abs() < 1.0e-13,
                "left-cancellation: expected {b:?}, got {recovered:?}"
            );
        }
    }

    #[test]
    fn gyration_inverse_is_reversed_gyration() {
        // gyr[a,b]⁻¹ = gyr[b,a] — the gyration inversion law.
        // Not a defining axiom but a derived property of gyrogroups.
        let a = array![0.3, -0.1, 0.05];
        let b = array![0.15, 0.2, -0.1];
        let w = array![0.1, -0.05, 0.2];

        let once = gyr(a.view(), b.view(), w.view(), -1.0);
        let recovered = gyr(b.view(), a.view(), once.view(), -1.0);
        for i in 0..w.len() {
            assert!(
                (recovered[i] - w[i]).abs() < 1.0e-12,
                "gyr[b,a](gyr[a,b](w)) should recover w at {i}"
            );
        }
    }

    #[test]
    fn gyration_is_identity_when_either_generator_is_zero() {
        // gyr[a,0] = gyr[0,a] = I (see Ungar 2008, Theorem 2.34).
        let b = array![0.15, 0.2, -0.1];
        let w = array![0.1, -0.05, 0.2];
        let zero = Array1::<f64>::zeros(3);
        let gyr_0b = gyr(zero.view(), b.view(), w.view(), -1.0);
        let gyr_b0 = gyr(b.view(), zero.view(), w.view(), -1.0);
        for i in 0..w.len() {
            assert!((gyr_0b[i] - w[i]).abs() < 1.0e-13, "gyr[0,b] should be id");
            assert!((gyr_b0[i] - w[i]).abs() < 1.0e-13, "gyr[b,0] should be id");
        }
    }

    #[test]
    fn mobius_add_is_not_associative() {
        let a = array![0.3, -0.1, 0.05];
        let b = array![0.15, 0.2, -0.1];
        let c = array![0.1, -0.05, 0.2];
        let left = {
            let ab = mobius_add(a.view(), b.view(), -1.0).expect("a⊕b");
            mobius_add(ab.view(), c.view(), -1.0).expect("(a⊕b)⊕c")
        };
        let right = {
            let bc = mobius_add(b.view(), c.view(), -1.0).expect("b⊕c");
            mobius_add(a.view(), bc.view(), -1.0).expect("a⊕(b⊕c)")
        };
        let max_diff = (0..a.len()).map(|i| (left[i] - right[i]).abs()).fold(0.0, f64::max);
        assert!(
            max_diff > 1.0e-6,
            "Möbius add should be non-associative, associator = {max_diff:.3e}"
        );
    }

    #[test]
    fn mobius_add_stays_inside_ball_for_interior_points() {
        let pts = [
            array![0.5, 0.3],
            array![-0.4, 0.2],
            array![0.1, -0.6],
            array![0.35, -0.35],
        ];
        for a in &pts {
            for b in &pts {
                let sum = mobius_add(a.view(), b.view(), -1.0).expect("a⊕b");
                let norm: f64 = sum.iter().map(|v| v * v).sum::<f64>().sqrt();
                assert!(norm < 1.0, "Möbius sum escaped ball: norm {norm:.6e}");
            }
        }
    }

    #[test]
    fn mobius_add_curvature_scaling_relation() {
        // Exact scaling: x ⊕_{-K} y = (1/√K)·((√K·x) ⊕_{-1} (√K·y)).
        // This is a homothety (scaling equivalence) of the Möbius operation:
        // the ball of radius 1/√K at curvature -K maps to the unit ball at
        // -1 under x ↦ √K·x, but distances scale by √K so the spaces are
        // not isometric when K ≠ 1.
        let a = array![0.1, 0.05];
        let b = array![0.03, -0.02];
        let k = 4.0_f64;
        let sqrt_k = k.sqrt();

        // Scale into the unit ball, add there, scale back.
        let a_scaled = a.mapv(|v| sqrt_k * v);
        let b_scaled = b.mapv(|v| sqrt_k * v);
        let unit_sum = mobius_add(a_scaled.view(), b_scaled.view(), -1.0).expect("unit ball");
        let scaled_back = unit_sum.mapv(|v| v / sqrt_k);

        // Direct sum at curvature -K.
        let direct = mobius_add(a.view(), b.view(), -k).expect("curvature -K");

        for i in 0..2 {
            assert!(
                (scaled_back[i] - direct[i]).abs() < 1.0e-12,
                "curvature scaling failed at {i}: scaled={scaled_back:?}, direct={direct:?}"
            );
        }

        // Near-flat limit: Möbius → Euclidean vector addition.
        let euclidean = &a + &b;
        let near_flat = mobius_add(a.view(), b.view(), -1.0e-8).expect("near-flat");
        for i in 0..2 {
            assert!(
                (near_flat[i] - euclidean[i]).abs() < 1.0e-10,
                "near-flat Möbius should ≈ Euclidean"
            );
        }
    }

}
